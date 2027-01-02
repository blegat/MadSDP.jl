# MadSDP interior-point driver, modelled on MadIPM's `MPCSolver`.
# We do NOT subtype `MadNLP.AbstractMadNLPSolver`: the solver state is
# matrix-block-valued and doesn't naturally fit MadNLP's scalar
# `PrimalVector`. The algorithm is assembled from the components of
# `components.jl`; this file contains what all algorithms share.

mutable struct MadSDPSolver{
    T,
    M,
    W,
    B<:SDPBlock{T},
    C<:SOCBlock{T},
    A<:AbstractAlgorithm,
    AS,
    I,
    SW,
}
    model::M                            # original native NLPModels model
    workspace::W                        # transformed maps and buffers
    algorithm::A
    state::AS                           # see `algorithm_state`
    initial_point::I
    schur::SW                           # workspace of the Schur solver
    blocks::Vector{B}
    soc::Vector{C}
    equality::EqualityBlock{T}
    y::Vector{T}                        # native free-variable iterate
    dely::Vector{T}
    Rp::Vector{T}                       # negative Lagrangian gradient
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
    work_m::Vector{T}                   # scratch buffer of length m
    rd_nonzero::Vector{Bool}            # whether `Rd` is above roundoff
    cnorm::Vector{T}                    # ‖C_i‖_∞
    # Schur complement scalings `⟨Aⱼ, L Aₖ R⟩`; their scalar parts are `x`
    # and `1 ./ z` so that their product is `x ./ z`.
    L::LRO.ShapedConeVector{T,Matrix{T}}
    R::LRO.ShapedConeVector{T,Matrix{T}}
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

function _default_schur(algorithm, direction)
    if algorithm isa DualCentering
        return DenseCholesky()
    elseif algorithm isa PrimalDual
        direction = algorithm.direction
    end
    return direction isa NT ? RootKKT() : AugmentedKKT()
end

"""
    MadSDPSolver(
        model::LRO.Model;
        algorithm::AbstractAlgorithm = PrimalDual(direction, step, centering),
        direction::AbstractDirection = NT(),
        step::AbstractStepLength = EigenStep(),
        centering::AbstractCentering = Mehrotra(),
        initial_point::AbstractInitialPoint = default_initial_point(algorithm),
        schur = nothing,
        dense_condition = LRO.default_dense_condition(),
        options...,
    )

Interior-point solver for the problem encoded in `model`, assembled from
the given components. The keyword arguments `direction`, `step` and
`centering` configure the default [`PrimalDual`](@ref) algorithm and are
ignored if `algorithm` is given. The default Schur component is `RootKKT()`
for NT, `AugmentedKKT()` for HKM, and `DenseCholesky()` for `DualCentering`.
The `dense_condition` selects the constraint matrices whose Schur complement
contribution uses dense products, see `LRO.ModelWorkspace`. The remaining
keyword arguments are the fields of [`MadSDPOptions`](@ref).

The model may also be given as its `LRO.DualModel` adapter or as an
`LRO.ModelWorkspace`, whose buffers are then reused.

The solver starts from `model.meta.x0`, `model.meta.y0` and `model.slack_start`, which
are set by `MOI.VariablePrimalStart`, `MOI.ConstraintDualStart` and
`MOI.ConstraintPrimalStart`, if they are not all zero. They must be strictly inside
the cones. Otherwise, `initial_point` chooses the starting point.

For instance, the algorithm of `mc_psd` [HRVW96] for the max-cut
relaxation is
```julia
model.meta.x0 .= -(1 .+ vec(sum(abs, L, dims = 1)))
MadSDPSolver(
    model;
    direction = HKM(),
    step = CholeskyBacktrack(),
    centering = AdaptiveMu(),
)
```
and the dual method of [Nes25] is `MadSDPSolver(model; algorithm =
DualCentering())`.
"""
function MadSDPSolver(
    input::Union{LRO.Model{T},LRO.ModelWorkspace{T}};
    direction::AbstractDirection = NT(),
    step::AbstractStepLength = EigenStep(),
    centering::AbstractCentering = Mehrotra(),
    algorithm::AbstractAlgorithm = PrimalDual(direction, step, centering),
    initial_point::AbstractInitialPoint = default_initial_point(algorithm),
    schur = nothing,
    dense_condition = LRO.default_dense_condition(),
    options...,
) where {T}
    opt = MadSDPOptions{T}(; options...)
    model = input isa LRO.ModelWorkspace ? input.model : input
    if isnothing(schur)
        schur = _default_schur(algorithm, direction)
    end
    _check_cones(model, schur)
    workspace = LRO.ModelWorkspace(
        input;
        dense_condition,
        schur = needs_schur_buffer(schur),
        dense_columns = needs_dense_columns(schur),
    )
    nblocks = LRO.num_matrices(model)
    n_scalar = length(model.d_lin)
    check_model(algorithm, model)
    check_schur(schur, algorithm)
    B = typeof(SDPBlock{T}(algorithm, 1))
    blocks = B[
        SDPBlock{T}(algorithm, LRO.side_dimension(model, LRO.MatrixIndex(i))) for i in 1:nblocks
    ]
    soc_direction = _soc_direction(algorithm)
    soc = SOCBlock{T,typeof(soc_direction)}[
        SOCBlock(model, i, soc_direction) for
        i in LRO.second_order_indices(model)
    ]
    m = model.meta.nvar
    vec_m() = zeros(T, m)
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
    cnorm = T[LinearAlgebra.norm(model.C[i], Inf) for i in 1:nblocks]
    return MadSDPSolver(
        model,
        workspace,
        algorithm,
        algorithm_state(algorithm, T, m),
        initial_point,
        schur_workspace(schur, T, m, workspace),
        blocks,
        soc,
        EqualityBlock{T}(length(model.d_eq)),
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

check_model(::AbstractAlgorithm, _) = nothing

# Only `PrimalDual` supports second-order cones.
_soc_direction(::AbstractAlgorithm) = NT()
_soc_direction(algorithm::PrimalDual) = algorithm.direction

# Constant part of the Lagrangian paired with positive cone multipliers.
function _cone_objective(solver::MadSDPSolver{T}) where {T}
    s = zero(T)
    for (i, b) in enumerate(solver.blocks)
        s += LinearAlgebra.dot(solver.workspace.model.C[i], b.X)
    end
    if solver.n_scalar > 0
        s += LinearAlgebra.dot(solver.workspace.model.d_lin, solver.x)
    end
    for b in solver.soc
        s += LinearAlgebra.dot(b.constant, b.X)
    end
    return s + cone_objective(solver.equality, solver.workspace.model)
end

function _linear_objective(solver::MadSDPSolver)
    return -LinearAlgebra.dot(solver.model.b, solver.y)
end

function primal_objective(solver::MadSDPSolver)
    return _linear_objective(solver) + solver.model.objective_constant
end

function dual_objective(solver::MadSDPSolver)
    return -_cone_objective(solver) + solver.model.objective_constant
end

# Barrier parameter ν = Σ n_i + n_scalar + 2 n_soc.
function _barrier_dim(solver)
    return total_dim(solver.blocks) + solver.n_scalar + 2length(solver.soc)
end

# Σ tr(X_i S_i) + dot(x, z).
function total_complementarity(solver::MadSDPSolver{T}) where {T}
    s = trace_XS(solver.blocks)
    if solver.n_scalar > 0
        s += LinearAlgebra.dot(solver.x, solver.z)
    end
    for b in solver.soc
        s += LinearAlgebra.dot(b.X, b.S)
    end
    return s
end

# `out = C_i - A*_i(y)`, where `LRO.unsafe_jprod` gives `-A*_i(y)`.
function _slack!(out::Matrix{T}, workspace, y::Vector{T}, i::Integer) where {T}
    _copy_to_dense!(out, workspace.model.C[i])
    J_y = LRO.unsafe_jprod(workspace, y, LRO.MatrixIndex(i))
    _axpy_sparse_dense!(out, one(T), J_y)
    return _symmetrize!(out)
end

# Sets the primal cone slacks `S = C - A*(y)` and `z = d - C_lin' y`.
function _set_dual_slacks!(solver::MadSDPSolver)
    for (i, b) in enumerate(solver.blocks)
        _slack!(b.S, solver.workspace, solver.y, i)
    end
    for (i, b) in enumerate(solver.soc)
        LRO.cons!(solver.workspace, solver.y, b.S, LRO.SOCIndex(i))
    end
    LRO.cons!(solver.workspace, solver.y, solver.z, LRO.NonnegativesIndex)
    return
end

# Multiple `√2 scale e` of the identity `e = (1, 0, …, 0)` of the Lorentz
# cones, which is `(scale, scale, 0, …, 0)` for rotated cones: for a 2 × 2 PSD
# block, it corresponds to `scale * I`.
function _soc_identity!(solver::MadSDPSolver{T}, X, scale) where {T}
    for b in solver.soc
        fill!(X(b), zero(T))
        if b.rotated
            X(b)[1] = X(b)[2] = scale
        else
            X(b)[1] = sqrt(T(2)) * scale
        end
    end
    return
end

# Initial point : X = S = β I per block,  y = 0,  x = z = β ones.
function initial_point!(solver::MadSDPSolver{T}, p::ScaledIdentity) where {T}
    model = solver.model
    data = solver.workspace.model
    bscale = LinearAlgebra.norm(model.b, Inf)
    cscale = maximum(solver.cnorm; init = zero(T))
    if solver.n_scalar > 0
        cscale = max(cscale, LinearAlgebra.norm(data.d_lin, Inf))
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
    _soc_identity!(solver, b -> b.X, β)
    _soc_identity!(solver, b -> b.S, β)
    fill!(solver.y, zero(T))
    fill!(solver.x, β)
    fill!(solver.z, β)
    return
end

# Whether the primal cone slacks are strictly feasible, also factorizing them.
function _dual_interior(solver::MadSDPSolver{T}) where {T}
    all(b -> _cholesky_factor!(b.Ls, b.S), solver.blocks) || return false
    return all(b -> _soc_interior(b.S, b.rotated), solver.soc) &&
           all(>(zero(T)), solver.z)
end

# Starts from the starting values of the model and returns whether these are given and
# strictly inside the cones. They are zero if they are not given. In that case, the
# slacks of a cone are computed from `y` and its multipliers are the identity.
function _starting_values!(solver::MadSDPSolver{T}) where {T}
    meta = solver.model.meta
    slack_start = solver.model.slack_start
    if iszero(meta.x0) && iszero(meta.y0) && iszero(slack_start)
        return false
    end
    copyto!(solver.y, meta.x0)
    _set_dual_slacks!(solver)
    slacks = LRO.VectorizedConeVector(slack_start, solver.model.dim)
    multipliers = LRO.VectorizedConeVector(meta.y0, solver.model.dim)
    for (i, b) in enumerate(solver.blocks)
        _set_if_given!(b.S, slacks[LRO.MatrixIndex(i)], 1)
        copyto!(b.X, LinearAlgebra.I)
        _set_if_given!(b.X, multipliers[LRO.MatrixIndex(i)], -1)
    end
    _soc_identity!(solver, b -> b.X, one(T))
    for (i, b) in enumerate(solver.soc)
        _set_if_given!(b.S, slacks[LRO.SOCIndex(i)], 1)
        _set_if_given!(b.X, multipliers[LRO.SOCIndex(i)], -1)
    end
    fill!(solver.x, one(T))
    for k in eachindex(solver.x)
        _set_if_given!(view(solver.z, k), view(slack_start, k), 1)
        _set_if_given!(view(solver.x, k), view(meta.y0, k), -1)
    end
    solver.equality.eta .= multipliers[LRO.ScalarIndex][(solver.n_scalar+1):end]
    if !(_dual_interior(solver) && _multipliers_interior(solver))
        @warn(
            "The starting values are ignored because they are not strictly " *
            "inside the cones.",
        )
        return false
    end
    return true
end

function _set_if_given!(x, start, scale)
    if !iszero(start)
        x .= scale .* start
    end
    return
end

function _multipliers_interior(solver::MadSDPSolver{T}) where {T}
    return all(b -> _cholesky_factor!(b.Ls, b.X), solver.blocks) &&
           all(b -> _soc_interior(b.X, b.rotated), solver.soc) &&
           all(>(zero(T)), solver.x)
end

function initial_point!(solver::MadSDPSolver{T}, p::DualShift) where {T}
    for b in solver.blocks
        copyto!(b.X, LinearAlgebra.I)
    end
    fill!(solver.x, one(T))
    _soc_identity!(solver, b -> b.X, one(T))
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
        "give one as starting values.",
    )
end

function initialize!(solver::MadSDPSolver)
    if !_starting_values!(solver)
        initial_point!(solver, solver.initial_point)
        fill!(solver.equality.eta, 0)
    end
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
        LRO.schur_complement!(solver.workspace, solver.L, solver.R, H)
        if reg > zero(T)
            @inbounds for i in axes(H, 1)
                H[i, i] += reg
            end
        end
        factorize!(workspace) && return true
        reg = iszero(reg) ? T(1e-12) : 10 * reg
    end
    return false
end

iterate!(solver::MadSDPSolver) = iterate!(solver, solver.algorithm)

# Relative stationarity and primal infeasibility in the constraint units.
function _update_infeasibilities!(solver::MadSDPSolver{T}) where {T}
    solver.inf_du =
        LinearAlgebra.norm(solver.Rp, Inf) /
        max(T(1), LinearAlgebra.norm(solver.model.b, Inf))
    Rd_norm = zero(T)
    for b in solver.blocks
        Rd_norm = max(Rd_norm, LinearAlgebra.norm(b.Rd, Inf))
    end
    for b in solver.soc
        Rd_norm = max(Rd_norm, LinearAlgebra.norm(b.Rd, Inf))
    end
    if solver.n_scalar > 0
        Rd_norm = max(Rd_norm, LinearAlgebra.norm(solver.Rd_lin, Inf))
    end
    solver.inf_pr =
        max(Rd_norm, LinearAlgebra.norm(solver.equality.residual, Inf))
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

function _check_cones(model::LRO.Model, schur)
    if !iszero(LRO.num_second_order_cones(model)) &&
       !LRO.support_cone(typeof(schur), MOI.SecondOrderCone)
        throw(
            ArgumentError(
                "$(typeof(schur)) does not support second-order cones.",
            ),
        )
    end
    if !isempty(model.d_eq) && !LRO.support_cone(typeof(schur), MOI.Zeros)
        throw(ArgumentError("$(typeof(schur)) does not support equalities."))
    end
    if iszero(LRO.num_matrices(model)) &&
       iszero(LRO.num_scalars(model)) &&
       iszero(LRO.num_second_order_cones(model))
        error("MadSDP: model has no cone constraints.")
    end
    return
end
