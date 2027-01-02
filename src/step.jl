# Residuals, right-hand sides, search directions and step lengths, generic
# over the components.
#
# Convention for the primal cone slack:  S_i := C_i - Σ_j y_j A_{i,j}.  We do
# NOT enforce this exactly across iterations; instead we track the primal
# residual
#     R_d[i]    = C_i - S_i - Σ_j y_j A_{i,j}                       (matrix block)
#     R_d_lin   = d_lin - z - C_lin' y                              (scalar block)
# and a step of length 1 eliminates them.

# R_p[j] = b_j − Σ_i ⟨A_{i,j}, X_i⟩ − (C_lin x)_j ;
# R_d[i] = C_i − S_i − A^*(y)_i  ;   R_d_lin = d_lin − z − C_lin' y.
function update_residuals!(solver)
    workspace = solver.workspace
    T = eltype(solver.Rp)
    # Stationarity: -∇f + J'X, where NLPModels multipliers are -X.
    copyto!(solver.Rp, solver.model.b)
    for (i, b) in enumerate(solver.blocks)
        LRO.add_jtprod!(workspace, b.X, solver.Rp, LRO.MatrixIndex(i))
    end
    for (i, b) in enumerate(solver.soc)
        LRO.add_jtprod!(workspace, b.X, solver.Rp, LRO.SOCIndex(i))
    end
    if solver.n_scalar > 0
        LRO.jtprod!(workspace, solver.x, solver.work_m, LRO.NonnegativesIndex)
        solver.Rp .+= solver.work_m
    end
    update_residuals!(solver.equality, solver)
    for (i, b) in enumerate(solver.blocks)
        _slack!(b.Rd, workspace, solver.y, i)
        b.Rd .-= b.S
        # Drop a primal residual at roundoff when applying the scaling map.
        threshold = 100 * eps(T) * max(one(T), solver.cnorm[i])
        solver.rd_nonzero[i] = LinearAlgebra.norm(b.Rd, Inf) > threshold
    end
    for (i, b) in enumerate(solver.soc)
        LRO.cons!(workspace, solver.y, b.Rd, LRO.SOCIndex(i))
        b.Rd .-= b.S
    end
    if solver.n_scalar > 0
        LRO.cons!(workspace, solver.y, solver.Rd_lin, LRO.NonnegativesIndex)
        solver.Rd_lin .-= solver.z
    end
    return
end

# `out = E(M)` where `M` may be the `FillArrays.Zeros` returned by
# `LRO.unsafe_jprod` if no constraint involves the block.
function _apply_E!(out, ws, b, M)
    if M isa LRO.FillArrays.Zeros
        fill!(out, zero(eltype(out)))
        return out
    end
    return apply_E!(out, ws, b, M)
end

# Right-hand side `h` of the Schur system `H Δy = h` targeting `μ S⁻¹`:
#   h = R_p + Σ_i A_i(X − μ S⁻¹ + E(R_d) − corr)
#           + C_lin (x − μ ./ z + (x ./ z) .* R_d_lin − corr_lin)
# where the corrections are only included if `corrected`.
function rhs!(h::AbstractVector{T}, solver, μ::T, corrected::Bool) where {T}
    workspace = solver.workspace
    # `LRO.add_jtprod!` subtracts `A_i(buf)` so we accumulate `-h`.
    @. h = -solver.Rp
    for (i, b) in enumerate(solver.blocks)
        @. b.buf = b.X - μ * b.Si
        if solver.rd_nonzero[i]
            _apply_E!(b.buf2, b.work.dir, b, b.Rd)
            b.buf .+= b.buf2
        end
        if corrected
            b.buf .-= b.work.corr
        end
        LRO.add_jtprod!(workspace, b.buf, h, LRO.MatrixIndex(i))
    end
    if solver.n_scalar > 0
        @inbounds for k in 1:(solver.n_scalar)
            x, zinv = solver.x[k], solver.zinv[k]
            v = x - μ * zinv + x * zinv * solver.Rd_lin[k]
            if corrected
                v -= solver.corr_lin[k]
            end
            solver.work_scalar[k] = v
        end
        LRO.jtprod!(
            workspace,
            solver.work_scalar,
            solver.work_m,
            LRO.NonnegativesIndex,
        )
        h .+= solver.work_m
    end
    h .*= -one(T)
    return h
end

# Directions from the solution `Δy` of the Schur system:
#   ΔS = R_d − A*(Δy),   ΔX = μ S⁻¹ − X − E(R_d) + E(A*(Δy)) + corr
#   Δz = R_d_lin − C_lin' Δy,   Δx = μ ./ z − x − (x ./ z) .* Δz + corr_lin
function directions!(solver, dely::Vector{T}, μ::T, corrected::Bool) where {T}
    workspace = solver.workspace
    for (i, b) in enumerate(solver.blocks)
        # `LRO.unsafe_jprod` gives `-A*(Δy)`.
        J_dy = LRO.unsafe_jprod(workspace, dely, LRO.MatrixIndex(i))
        copyto!(b.work.delS, b.Rd)
        _axpy_sparse_dense!(b.work.delS, one(T), J_dy)
        _symmetrize!(b.work.delS)
        _apply_E!(b.buf2, b.work.dir, b, J_dy)
        @. b.work.delX = μ * b.Si - b.X - b.buf2
        if solver.rd_nonzero[i]
            _apply_E!(b.buf2, b.work.dir, b, b.Rd)
            b.work.delX .-= b.buf2
        end
        if corrected
            b.work.delX .+= b.work.corr
        end
        _symmetrize!(b.work.delX)
    end
    if solver.n_scalar > 0
        LRO.jprod!(workspace, dely, solver.delz, LRO.NonnegativesIndex)
        @inbounds for k in 1:(solver.n_scalar)
            solver.delz[k] += solver.Rd_lin[k]
            x, zinv = solver.x[k], solver.zinv[k]
            solver.delx[k] = μ * zinv - x - x * zinv * solver.delz[k]
            if corrected
                solver.delx[k] += solver.corr_lin[k]
            end
        end
    end
    return
end

# Second-order corrections from the affine-scaling directions currently
# stored in `delX`, `delS`, `delx` and `delz`.
function correction!(solver)
    for b in solver.blocks
        correction!(
            b.work.corr,
            b.work.dir,
            b,
            needs_normal_equations(solver.schur),
        )
    end
    @inbounds for k in 1:(solver.n_scalar)
        solver.corr_lin[k] = -solver.delx[k] * solver.delz[k] * solver.zinv[k]
    end
    for b in solver.soc
        soc_correction!(b)
    end
    return
end

# Largest `α ≤ 1` such that `x + α Δx ≥ 0`.
function _max_scalar_step(x::Vector{T}, dx::Vector{T}) where {T}
    α = typemax(T)
    @inbounds for k in eachindex(x)
        if dx[k] < zero(T)
            α = min(α, -x[k] / dx[k])
        end
    end
    return α
end

# `L⁻¹ Δ L⁻ᵀ` given by its products so that the step length does not form it
# with triangular solves of matrices.
struct _CongruenceInverse{T}
    L::Matrix{T}
    Δ::Matrix{T}
    tmp::Vector{T}
end

function LinearAlgebra.mul!(
    w::AbstractVector,
    A::_CongruenceInverse,
    v::AbstractVector,
)
    L = LinearAlgebra.LowerTriangular(A.L)
    copyto!(A.tmp, v)
    LinearAlgebra.ldiv!(L', A.tmp)
    LinearAlgebra.mul!(w, LinearAlgebra.Symmetric(A.Δ, :U), A.tmp)
    LinearAlgebra.ldiv!(L, w)
    return w
end

struct _EigenStepWorkspace{T}
    eigen::LRO.EigenWorkspace{T}
    tmp::Vector{T}
end

# The Lanczos iterations reuse their workspace so that the step lengths do not
# allocate.
function step_workspace(::EigenStep, ::Type{T}, n) where {T}
    return _EigenStepWorkspace(LRO.EigenWorkspace(zeros(T, n, n)), zeros(T, n))
end

prepare_step!(::EigenStep, b::SDPBlock) = _cholesky_factor!(b.work.Lx, b.X)

# Fraction `τ` of the largest step keeping `L L' + α Δ` positive definite.
function _eigen_step(
    workspace::_EigenStepWorkspace{T},
    L,
    Δ,
    τ,
    dense_size,
) where {T}
    λ = if size(L, 1) <= dense_size
        matrix = workspace.eigen.scratch
        copyto!(matrix, Δ)
        factor = LinearAlgebra.LowerTriangular(L)
        LinearAlgebra.ldiv!(factor, matrix)
        LinearAlgebra.rdiv!(matrix, factor')
        _symmetrize!(matrix)
        LRO.eigmin!(workspace.eigen, matrix)
    else
        A = _CongruenceInverse(L, Δ, workspace.tmp)
        LRO.lanczos_eigmin!(workspace.eigen, A)
    end
    return λ > -sqrt(eps(T)) ? one(T) : min(one(T), -T(τ) / λ)
end

# Smallest of `bound` and the step of `_eigen_step`. The eigenvalue is only
# needed if the block restricts the step further than `bound`, that is, if
# `X + bound / τ * Δ` is not positive definite. With many small blocks, few of
# them do and this Cholesky factorization is much cheaper than the eigenvalue.
function _screened_eigen_step(b::SDPBlock, X, L, Δ, s::EigenStep, bound)
    if b.n <= s.dense_size && _is_add_mul_posdef(b.buf, X, bound / s.τ, Δ)
        return bound
    end
    return min(bound, _eigen_step(b.work.step, L, Δ, s.τ, s.dense_size))
end

# Reduces the step lengths `α` and `β` to keep the block `b` positive definite.
function block_step_lengths(s::EigenStep, b::SDPBlock, _, α, β)
    return (
        _screened_eigen_step(b, b.X, b.work.Lx, b.work.delX, s, α),
        _screened_eigen_step(b, b.S, b.Ls, b.work.delS, s, β),
    )
end

# Fraction `τ` of the largest steps keeping the scalar and second-order cone
# iterates in their cones.
function _vector_step_lengths(solver, α::T, β::T, τ) where {T}
    α = min(α, T(τ) * _max_scalar_step(solver.x, solver.delx))
    β = min(β, T(τ) * _max_scalar_step(solver.z, solver.delz))
    for b in solver.soc
        α = min(α, T(τ) * _soc_max_step(b.X, b.delX, b.rotated))
        β = min(β, T(τ) * _soc_max_step(b.S, b.delS, b.rotated))
    end
    return α, β
end

function step_lengths(s::EigenStep, solver)
    T = eltype(solver.y)
    α = β = one(T)
    for b in solver.blocks
        α, β = block_step_lengths(s, b, solver.schur, α, β)
    end
    return _vector_step_lengths(solver, α, β, s.τ)
end

step_workspace(::CholeskyBacktrack, ::Type, _) = nothing

prepare_step!(::CholeskyBacktrack, ::SDPBlock) = true

function _backtrack(s::CholeskyBacktrack, ::Type{T}, blocks, X, ΔX) where {T}
    α = one(T)
    for b in blocks
        while !_is_add_mul_posdef(b.buf, X(b), α, ΔX(b))
            α *= T(s.shrink)
            if α < eps(T)
                return zero(T)
            end
        end
    end
    if !isone(α)
        α *= T(s.boundary)
    end
    return α
end

function step_lengths(s::CholeskyBacktrack, solver)
    T = eltype(solver.y)
    α = _backtrack(s, T, solver.blocks, b -> b.X, b -> b.work.delX)
    β = _backtrack(s, T, solver.blocks, b -> b.S, b -> b.work.delS)
    return _vector_step_lengths(solver, α, β, s.boundary)
end

# Complementarity at the trial point `(X + α ΔX, S + β ΔS)`.
function affine_complementarity(solver, α::T, β::T) where {T}
    s = zero(T)
    for b in solver.blocks
        s += LinearAlgebra.dot(b.X, b.S)
        s += β * LinearAlgebra.dot(b.X, b.work.delS)
        s += α * LinearAlgebra.dot(b.work.delX, b.S)
        s += α * β * LinearAlgebra.dot(b.work.delX, b.work.delS)
    end
    @inbounds for k in 1:(solver.n_scalar)
        s +=
            (solver.x[k] + α * solver.delx[k]) *
            (solver.z[k] + β * solver.delz[k])
    end
    for b in solver.soc
        s += LinearAlgebra.dot(b.X, b.S)
        s += β * LinearAlgebra.dot(b.X, b.delS)
        s += α * LinearAlgebra.dot(b.delX, b.S)
        s += α * β * LinearAlgebra.dot(b.delX, b.delS)
    end
    return s / max(_barrier_dim(solver), 1)
end
