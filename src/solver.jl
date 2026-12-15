# MadSDP interior-point driver, modelled on MadIPM's `MPCSolver`.
# We do NOT subtype `MadNLP.AbstractMadNLPSolver`: the solver state is
# matrix-block-valued and doesn't naturally fit MadNLP's scalar
# `PrimalVector`. The algorithm is assembled from the components of
# `components.jl`; this file contains what all algorithms share.

mutable struct MadSDPSolver{
    T,
    M,
    B<:SDPBlock{T},
    A<:AbstractAlgorithm,
    AS,
    I,
    SW,
    V<:AbstractVector{T},
    SC,
}
    model::M                            # LRO.ModelWorkspace
    algorithm::A
    state::AS                           # see `algorithm_state`
    initial_point::I
    schur::SW                           # workspace of the Schur solver
    blocks::Vector{B}
    y::V                        # native free-variable iterate
    dely::V
    Rp::V                       # negative Lagrangian gradient
    # Scalar (LP) block — possibly empty (n_scalar == 0).
    n_scalar::Int
    x::Vector{T}                        # scalar cone multipliers x ≥ 0
    z::Vector{T}                        # primal scalar slacks z ≥ 0
    delx::Vector{T}
    delz::Vector{T}
    Rd_lin::Vector{T}                   # primal residual d_lin - z - C_lin' y
    zinv::Vector{T}                     # 1 ./ z
    corr_lin::Vector{T}                 # Mehrotra second-order correction
    work_scalar::Vector{T}              # scratch buffer of length n_scalar
    work_m::V                   # scratch buffer of length m
    rd_nonzero::Vector{Bool}            # whether `Rd` is above roundoff
    cnorm::Vector{T}                    # ‖C_i‖_∞
    # Schur complement scalings `⟨Aⱼ, L Aₖ R⟩`; their scalar parts are `x`
    # and `1 ./ z` so that their product is `x ./ z`.
    L::SC
    R::SC
    opt::MadSDPOptions{T}
    m::Int
    nblocks::Int
    # Iteration data
    mu::T
    sigma::T
    alpha::T
    beta::T
    inf_pr::T
    inf_du::T
    inf_compl::T
    obj_val::T
    iter::Int
    status::MadNLP.Status
    start_time::Float64
end

# Original `LRO.Model` — the source of truth for `C`, `b`, `C_lin` and `d_lin`.
_inner(m::LRO.ModelWorkspace) = m.model
_inner(m::LRO.Model) = m

"""
    MadSDPSolver(
        model::LRO.Model;
        array_type = Array,
        coefficient_type = nothing,
        algorithm::AbstractAlgorithm = PrimalDual(direction, step, centering),
        direction::AbstractDirection = NT(),
        step::AbstractStepLength = EigenStep(),
        centering::AbstractCentering = Mehrotra(),
        initial_point::AbstractInitialPoint = default_initial_point(algorithm),
        schur::AbstractSchurSolver = DenseCholesky(),
        dense_condition = LRO.default_dense_condition(),
        options...,
    )

Interior-point solver for the problem encoded in `model`, assembled from
the given components. The keyword arguments `direction`, `step` and
`centering` configure the default [`PrimalDual`](@ref) algorithm and are
ignored if `algorithm` is given. The `dense_condition` selects the constraint
matrices whose Schur complement contribution uses dense products, see
`LRO.ModelWorkspace`. The remaining keyword arguments are the fields of
[`MadSDPOptions`](@ref).

The model may also be given as its `LRO.DualModel` adapter or as an
`LRO.ModelWorkspace`. CPU storage reuses the workspace buffers.

With CUDA.jl loaded, `array_type = CUDA.CuArray` selects device storage,
`CholeskyBacktrack()` and dense `QRSchur()` for Float64 PSD models.
Pass `coefficient_type = CUDA.cuSPARSE.CuSparseMatrixCSC` to keep the
unscaled coefficient columns sparse on the GPU. With
`schur = DenseCholesky()`, CUDA uses sparse coefficients by default and
assembles the dense Schur complement directly.

For instance, the algorithm of `mc_psd` [HRVW96] for the max-cut
relaxation is
```julia
MadSDPSolver(
    model;
    direction = HKM(),
    step = CholeskyBacktrack(),
    centering = AdaptiveMu(),
    initial_point = InitialPoint([I(n)], -(1 .+ vec(sum(abs, L, dims = 1)))),
)
```
and the dual method of [Nes25] is `MadSDPSolver(model; algorithm =
DualCentering())`.
"""
function MadSDPSolver(
    model::Union{LRO.Model{T},LRO.ModelWorkspace{T}};
    array_type = Array,
    coefficient_type = nothing,
    direction::AbstractDirection = NT(),
    step::AbstractStepLength = default_step(array_type),
    centering::AbstractCentering = Mehrotra(),
    algorithm::AbstractAlgorithm = PrimalDual(direction, step, centering),
    initial_point::AbstractInitialPoint = default_initial_point(algorithm),
    schur::AbstractSchurSolver = default_schur(array_type),
    dense_condition = LRO.default_dense_condition(),
    options...,
) where {T}
    opt = MadSDPOptions{T}(; options...)
    input = _inner(model)
    if !isempty(input.d_eq)
        throw(ArgumentError("MadSDP does not support scalar equalities."))
    end
    nblocks = LRO.num_matrices(model)
    n_scalar = LRO.num_scalars(model)
    if nblocks == 0 && n_scalar == 0
        error("MadSDP: model has no variables.")
    end
    check_model(algorithm, model)
    check_schur(schur, algorithm)
    model, blocks, workspace = solver_storage(
        array_type,
        model,
        algorithm,
        schur,
        dense_condition,
        coefficient_type,
    )
    m = input.meta.nvar
    vec_m() = fill!(similar(_inner(model).b, T, m), zero(T))
    vec_s() = zeros(T, n_scalar)
    x, zinv = vec_s(), vec_s()
    L = LRO.ShapedConeVector(
        x,
        [schur_scaling(algorithm, b)[1] for b in blocks],
    )
    R = LRO.ShapedConeVector(
        zinv,
        [schur_scaling(algorithm, b)[2] for b in blocks],
    )
    cnorm = T[LinearAlgebra.norm(input.C[i], Inf) for i in 1:nblocks]
    return MadSDPSolver(
        model,
        algorithm,
        algorithm_state(algorithm, T, m),
        initial_point,
        workspace,
        blocks,
        vec_m(),
        vec_m(),
        vec_m(),
        n_scalar,
        x,
        vec_s(),
        vec_s(),
        vec_s(),
        vec_s(),
        zinv,
        vec_s(),
        vec_s(),
        vec_m(),
        trues(nblocks) |> Vector{Bool},
        cnorm,
        L,
        R,
        opt,
        m,
        nblocks,
        zero(T),
        zero(T),
        zero(T),
        zero(T),
        zero(T),
        zero(T),
        zero(T),
        zero(T),
        0,
        MadNLP.INITIAL,
        time(),
    )
end

default_step(::Type{Array}) = EigenStep()
default_schur(::Type{Array}) = DenseCholesky()

function solver_storage(
    ::Type{Array},
    model,
    algorithm,
    schur,
    dense_condition,
    coefficient_type,
)
    if !isnothing(coefficient_type)
        throw(ArgumentError("coefficient_type is only supported on the GPU."))
    end
    input = _inner(model)
    T = eltype(input.b)
    workspace = LRO.ModelWorkspace(
        model;
        dense_condition,
        schur = needs_schur_buffer(schur),
    )
    B = typeof(SDPBlock{T}(algorithm, 1))
    blocks = B[
        SDPBlock{T}(algorithm, LRO.side_dimension(input, idx)) for
        idx in LRO.matrix_indices(input)
    ]
    return workspace, blocks, schur_workspace(schur, T, input.meta.nvar)
end

check_model(::AbstractAlgorithm, _) = nothing

# Primal objective ⟨C, X⟩ summed over blocks + d_lin' x.
function primal_objective(solver::MadSDPSolver{T}) where {T}
    s = zero(T)
    for (i, b) in enumerate(solver.blocks)
        s += LinearAlgebra.dot(_inner(solver.model).C[i], b.X)
    end
    if solver.n_scalar > 0
        s += LinearAlgebra.dot(_inner(solver.model).d_lin, solver.x)
    end
    return s
end

function dual_objective(solver::MadSDPSolver{T}) where {T}
    return LinearAlgebra.dot(_inner(solver.model).b, solver.y)
end

# Barrier parameter ν = Σ n_i + n_scalar.
_barrier_dim(solver) = total_dim(solver.blocks) + solver.n_scalar

# Σ tr(X_i S_i) + dot(x, z).
function total_complementarity(solver::MadSDPSolver{T}) where {T}
    s = trace_XS(solver.blocks)
    if solver.n_scalar > 0
        s += LinearAlgebra.dot(solver.x, solver.z)
    end
    return s
end

# `out = C_i - A*_i(y)`, where `LRO.unsafe_jprod` gives `-A*_i(y)`.
function _slack!(out::Matrix{T}, model, y::Vector{T}, i::Integer) where {T}
    _copy_to_dense!(out, _inner(model).C[i])
    J_y = LRO.unsafe_jprod(model, y, LRO.MatrixIndex(i))
    _axpy_sparse_dense!(out, one(T), J_y)
    return _symmetrize!(out)
end

# Sets the primal cone slacks `S = C - A*(y)` and `z = d - C_lin' y`.
function _set_dual_slacks!(solver::MadSDPSolver)
    for (i, b) in enumerate(solver.blocks)
        _slack!(b.S, solver.model, solver.y, i)
    end
    if solver.n_scalar > 0
        inner = _inner(solver.model)
        LinearAlgebra.mul!(solver.z, inner.C_lin', solver.y)
        solver.z .= inner.d_lin .- solver.z
    end
    return
end

# Initial point : X = S = β I per block,  y = 0,  x = z = β ones.
function initial_point!(solver::MadSDPSolver{T}, p::ScaledIdentity) where {T}
    model = solver.model
    inner = _inner(model)
    bscale = LinearAlgebra.norm(inner.b, Inf)
    cscale = maximum(solver.cnorm; init = zero(T))
    if solver.n_scalar > 0
        cscale = max(cscale, LinearAlgebra.norm(inner.d_lin, Inf))
    end
    β = if isnothing(p.scale)
        max(
            T(10),
            sqrt(max(bscale, one(T)) * max(cscale, one(T))) *
            sqrt(T(_barrier_dim(solver))),
        )
    else
        T(p.scale)
    end
    for b in solver.blocks
        copyto!(b.X, β * LinearAlgebra.I)
        copyto!(b.S, β * LinearAlgebra.I)
    end
    fill!(solver.y, zero(T))
    fill!(solver.x, β)
    fill!(solver.z, β)
    return
end

function initial_point!(solver::MadSDPSolver{T}, p::InitialPoint) where {T}
    copyto!(solver.y, p.y)
    for (i, b) in enumerate(solver.blocks)
        copyto!(b.X, p.X[i])
    end
    if isnothing(p.x)
        fill!(solver.x, one(T))
    else
        copyto!(solver.x, p.x)
    end
    _set_dual_slacks!(solver)
    return
end

# Whether the primal cone slacks are strictly feasible, also factorizing them.
function _dual_interior(solver::MadSDPSolver{T}) where {T}
    all(b -> _cholesky_factor!(b.Ls, b.S), solver.blocks) || return false
    return all(>(zero(T)), solver.z)
end

function initial_point!(solver::MadSDPSolver{T}, p::DualShift) where {T}
    for b in solver.blocks
        copyto!(b.X, LinearAlgebra.I)
    end
    fill!(solver.x, one(T))
    ρ = zero(T)
    while ρ <= p.max_shift
        fill!(solver.y, -ρ)
        _set_dual_slacks!(solver)
        if _dual_interior(solver)
            # The first `ρ > 0` for which the Cholesky factorization succeeds
            # may give a numerically singular `S`, so we double it once more.
            if !iszero(ρ)
                fill!(solver.y, -2ρ)
                _set_dual_slacks!(solver)
            end
            return
        end
        ρ = iszero(ρ) ? T(p.initial_shift) : 2ρ
    end
    return error(
        "MadSDP: could not find a primal interior point `y = -ρ 1` with ρ ≤ $(p.max_shift); " *
        "use `InitialPoint` to give one.",
    )
end

function initialize!(solver::MadSDPSolver)
    initial_point!(solver, solver.initial_point)
    solver.iter = 0
    solver.status = MadNLP.REGULAR
    solver.start_time = time()
    initialize_algorithm!(solver, solver.algorithm)
    return
end

function _factorize_schur!(solver::MadSDPSolver)
    return factorize_schur!(solver.schur, solver)
end

function factorize_schur!(workspace, solver::MadSDPSolver{T}) where {T}
    opt = solver.opt
    H = workspace.H
    reg = opt.regularize_schur
    for _ in 1:(opt.max_schur_reg)
        LRO.schur_complement!(solver.model, solver.L, solver.R, H)
        if reg > zero(T)
            view(H, LinearAlgebra.diagind(H)) .+= reg
        end
        factorize!(workspace) && return true
        reg = iszero(reg) ? T(1e-12) : 10 * reg
    end
    return false
end

iterate!(solver::MadSDPSolver) = iterate!(solver, solver.algorithm)

# Relative stationarity and primal infeasibility from `Rp`, `Rd` and `Rd_lin`.
function _update_infeasibilities!(solver::MadSDPSolver{T}) where {T}
    solver.inf_du =
        LinearAlgebra.norm(solver.Rp, Inf) /
        max(T(1), LinearAlgebra.norm(_inner(solver.model).b, Inf))
    Rd_norm = zero(T)
    for b in solver.blocks
        Rd_norm = max(Rd_norm, LinearAlgebra.norm(b.Rd, Inf))
    end
    cnorm = maximum(solver.cnorm; init = zero(T))
    if solver.n_scalar > 0
        Rd_norm = max(Rd_norm, LinearAlgebra.norm(solver.Rd_lin, Inf))
        cnorm = max(cnorm, LinearAlgebra.norm(_inner(solver.model).d_lin, Inf))
    end
    solver.inf_pr = Rd_norm / max(T(1), cnorm)
    return
end

# Sets the status from `converged` and the iteration and time limits.
function _update_status!(solver::MadSDPSolver, converged::Bool)
    opt = solver.opt
    if converged
        solver.status = MadNLP.SOLVE_SUCCEEDED
    elseif solver.iter >= opt.max_iter
        solver.status = MadNLP.MAXIMUM_ITERATIONS_EXCEEDED
    elseif time() - solver.start_time >= opt.max_wall_time
        solver.status = MadNLP.MAXIMUM_WALLTIME_EXCEEDED
    end
    return
end

function update_termination!(solver::MadSDPSolver)
    return update_termination!(solver, solver.algorithm)
end

function print_header()
    @printf(
        "%4s %14s %14s %9s %9s %9s %9s %9s\n",
        "iter",
        "p_obj",
        "d_obj",
        "inf_pr",
        "inf_du",
        "gap",
        "mu",
        "α/β"
    )
end

function print_iter(solver::MadSDPSolver)
    if solver.iter % 10 == 0
        print_header()
    end
    @printf(
        "%4d %14.6e %14.6e %9.2e %9.2e %9.2e %9.2e %4.2f/%4.2f\n",
        solver.iter,
        primal_objective(solver),
        dual_objective(solver),
        solver.inf_pr,
        solver.inf_du,
        solver.inf_compl,
        solver.mu,
        solver.alpha,
        solver.beta,
    )
end

function solve!(solver::MadSDPSolver{T}; verbose::Bool = true) where {T}
    initialize!(solver)
    update_termination!(solver)
    verbose && print_iter(solver)
    while solver.status == MadNLP.REGULAR
        iterate!(solver)
        solver.status == MadNLP.REGULAR || break
        update_termination!(solver)
        verbose && print_iter(solver)
    end
    return solver
end

"""
    madsdp(model::LRO.Model; kwargs...)

Solve the (possibly mixed LP + SDP) problem encoded as a LowRankOpt model
with [`MadSDPSolver`](@ref). Returns the populated `MadSDPSolver`.
"""
madsdp(model; kwargs...) = solve!(MadSDPSolver(model; kwargs...))

# The kernel reads the coefficients of the cone-variable adapter from its
# original model so they must be shared.
function MadSDPSolver(model::LRO.DualModel; options...)
    parent = LRO.primal_model(model)
    if model.C !== parent.C ||
       model.A !== parent.A ||
       model.d_lin !== parent.d_lin ||
       model.C_lin !== parent.C_lin
        throw(ArgumentError("MadSDP requires the `LRO.dual_model` adapter."))
    end
    return MadSDPSolver(parent; options...)
end
