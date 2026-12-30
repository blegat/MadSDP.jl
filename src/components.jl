# Algorithmic components of the interior-point methods.
#
# `MadSDPSolver` is parametrized by one value of each of the following
# abstract types. The solver specializes on their types, so choosing a
# component has no runtime cost, and a new variant only needs a new
# subtype and the methods documented with its abstract type.

"""
    AbstractAlgorithm

Interior-point method. The other components (initial point, Schur solver)
are shared by all algorithms. A subtype `A` implements
* `block_workspace(A, T, n)`, stored in `block.work`,
* `schur_scaling(A, block)` returning the `(L, R)` of the Schur complement
  `⟨Aⱼ, L Aₖ R⟩`,
* `default_initial_point(A)`,
* `initialize_algorithm!(solver, A)`, called after the initial point is set,
* `iterate!(solver, A)`,
* `update_termination!(solver, A)`.
"""
abstract type AbstractAlgorithm end

"""
    PrimalDual(direction = NT(), step = EigenStep(), centering = Mehrotra())

Infeasible primal-dual path-following method on `(X, y, S)`, configured by
an [`AbstractDirection`](@ref), an [`AbstractStepLength`](@ref) and an
[`AbstractCentering`](@ref).
"""
struct PrimalDual{D,S,C} <: AbstractAlgorithm
    direction::D
    step::S
    centering::C
end
function PrimalDual(;
    direction = NT(),
    step = EigenStep(),
    centering = Mehrotra(),
)
    return PrimalDual(direction, step, centering)
end

"""
    DualCentering(; β = 0.2, δ = 1.0, A = 2.0, centering_max_iter = 50)

Dual predictor-corrector method of [Nes25, Algorithm (7.13)]. It only
carries `y` and `S = C - A*(y)` which stay feasible. Each iteration is
either a damped Newton step on `ψₜ(y) = -log det S - t⟨b, y⟩` with `t` fixed,
if the Newton decrement is larger than `β`, or a predictor step increasing
`t`. The cone multiplier `X` is estimated after each predictor step.
If `A` is `nothing`, it is set to the value `δ + ω*(2β / (1 - β)²)` of
[Nes25, (7.11)] for which the theoretical guarantee holds; the default
values `β = 0.2` and `A = 2` are the ones of the experiments of [Nes25, §9].

The method needs a strictly feasible native iterate such as [`DualShift`](@ref),
the default, or an [`InitialPoint`](@ref) whose `y` gives `S ≻ 0`. Scalar (LP)
blocks are not supported yet.

[Nes25] Nesterov, Yurii. "Asymmetric Long-Step Primal-Dual Interior-Point
Methods with Dual Centering." arXiv:2503.10155 (2025).
"""
struct DualCentering{T} <: AbstractAlgorithm
    β::T
    δ::T
    A::Union{Nothing,T}
    centering_max_iter::Int
end
function DualCentering(; β = 0.2, δ = 1.0, A = 2.0, centering_max_iter = 50)
    return DualCentering(β, δ, A, centering_max_iter)
end

"""
    AbstractDirection

Search direction, i.e., how the complementarity `X S = μ I` is linearized.
With `K = μ S⁻¹`, every direction computes
```
ΔS = Rd - A*(Δy)
ΔX = K - X - E(ΔS) + corr
```
for a linear operator `E` and a second-order (Mehrotra) correction `corr`.
The Schur complement is then `H[j, k] = ⟨Aⱼ, L Aₖ R⟩` for the matrices
`(L, R)` such that `⟨A, E(B)⟩ = ⟨A, L B R⟩` for symmetric `A`, `B`.

A subtype `D` implements
* `direction_workspace(D, T, n)`,
* `prepare_direction!(workspace, block)` returning `false` on failure,
* `schur_scaling(workspace, block)` returning `(L, R)`,
* `apply_E!(out, workspace, block, M)`,
* `correction!(corr, workspace, block)` from `block.delX` and
  `block.delS`, which hold the affine-scaling direction.
"""
abstract type AbstractDirection end

"""
    NT(; svd = false)

Nesterov-Todd direction: `E(M) = W M W` where `W S W = X`. With
`X = Lx Lxᵀ` and `S = Ls Lsᵀ`, `W` is computed from the singular value
decomposition of `Lsᵀ Lx` per PSD block and per iteration. By default, it is computed from the
eigenvalue decomposition of `Lxᵀ S Lx`, which squares the condition number so
it loses accuracy near the boundary of the cone and fails when the smallest
singular value falls below about `√eps` times the largest one. With `svd`, it
is computed directly by LAPACK's `gesdd`, which keeps the accuracy but is
slower, by about 20% per iteration on max-cut with `n = 1000`.
"""
struct NT{SVD} <: AbstractDirection end
NT(; svd::Bool = false) = NT{svd}()

"""
    HKM()

Helmberg-Kojima-Monteiro direction, also known as the HRVW/KSH/M direction:
`E(M) = (X M S⁻¹ + S⁻¹ M X) / 2`. It only needs `S⁻¹`, so it is cheaper
than [`NT`](@ref) per iteration, and its Schur complement for one-hot
constraints is the Hadamard product `S⁻¹ ∘ X` used by `mc_psd` [HRVW96].

[HRVW96] Helmberg, Christoph, Franz Rendl, Robert J. Vanderbei, and Henry
Wolkowicz. "An interior-point method for semidefinite programming." SIAM
Journal on Optimization 6, no. 2 (1996): 342-361.
"""
struct HKM <: AbstractDirection end

"""
    AbstractStepLength

How the step lengths `α` (cone multipliers) and `β` (free variables and
primal slacks) are computed. A subtype `S`
implements
* `step_workspace(S, T, n)`, stored in `block.step`,
* `prepare_step!(S, block)` called once per iteration,
* `step_lengths(S, solver)` returning `(α, β)`.
"""
abstract type AbstractStepLength end

"""
    EigenStep(τ = 0.95; τ_min = τ, dense_size = 32)

Takes the fraction `τ` of the maximal step keeping `X` and `S` positive
definite, computed from the smallest eigenvalue of `L⁻¹ ΔX L⁻ᵀ` where
`X = L Lᵀ`, capped at `1`. For blocks of size at most `dense_size`, the
matrix is formed and its eigenvalues are computed densely. For larger blocks,
the eigenvalue is estimated by `LowRankOpt.lanczos_eigmin!` with products by
`L⁻¹ ΔX L⁻ᵀ`, without forming it. The dense computation is exact and faster
for small blocks; the default threshold is well below the size at which
Lanczos becomes faster on a desktop computer, between 64 and 128.

If `τ_min < τ`, the corrector of [`Mehrotra`](@ref) takes instead the fraction
`τ_min + (τ - τ_min) * α` where `α` is the smallest of the two step lengths of
the predictor, so it only gets close to the boundary if the predictor is
accurate. SDPT3 uses `EigenStep(0.99; τ_min = 0.9)`.
"""
struct EigenStep{T} <: AbstractStepLength
    τ::T
    τ_min::T
    dense_size::Int
end
function EigenStep(τ = 0.95; τ_min = τ, dense_size::Integer = 32)
    return EigenStep(promote(τ, τ_min)..., Int(dense_size))
end

"""
    corrector_step(step::AbstractStepLength, α)

Step-length rule of the corrector given the smallest step length `α` of the
predictor. It is `step` by default.
"""
corrector_step(step::AbstractStepLength, _) = step
function corrector_step(s::EigenStep, α)
    τ = s.τ_min + (s.τ - s.τ_min) * α
    return EigenStep(τ; dense_size = s.dense_size)
end

"""
    CholeskyBacktrack(shrink = 0.8, boundary = 0.95)

Starts from a step of `1` and multiplies it by `shrink` until `X + α ΔX`
has a Cholesky factorization. If the step was shortened, it is multiplied
by `boundary` to stay away from the boundary. This is the line search of
`mc_psd` [HRVW96]. It needs no eigenvalue decomposition, so it is cheaper
than [`EigenStep`](@ref) when few factorizations are needed.
"""
struct CholeskyBacktrack{T} <: AbstractStepLength
    shrink::T
    boundary::T
end
CholeskyBacktrack() = CholeskyBacktrack(0.8, 0.95)

"""
    AbstractCentering

How the barrier parameter is chosen and how many linear systems are solved
per iteration. A subtype `C` implements `iterate!(solver, C)` and
`initialize_centering!(solver, C)`.
"""
abstract type AbstractCentering end

"""
    Mehrotra(σ_exponent = 3; corrections = 0, scale_residuals = false)

Mehrotra predictor-corrector: an affine-scaling predictor gives the
centering parameter `σ = (μ_aff / μ)^σ_exponent` and a second-order
correction for the corrector. Two linear solves per iteration with the same
factorization.

As long as the smallest step length of the corrector is below `0.9`, the
second-order correction is computed again from the direction of the corrector,
at most `corrections` times. The new direction is only kept if it increases the
smallest step length by at least `0.01`. Each of these corrections costs one
more linear solve with the same factorization, so it is useful if it is cheap
compared to the factorization.

With `scale_residuals`, the corrector only eliminates a fraction `1 - σ` of the
residuals, as Clarabel and CVXOPT do, so that they decrease at the same rate as
the complementarity. With `σ_exponent = 2`, it can save iterations but it can
also stall on problems that are difficult to solve accurately.
"""
struct Mehrotra{T} <: AbstractCentering
    σ_exponent::T
    corrections::Int
    scale_residuals::Bool
end
function Mehrotra(
    σ_exponent = 3.0;
    corrections::Integer = 0,
    scale_residuals::Bool = false,
)
    return Mehrotra(σ_exponent, Int(corrections), scale_residuals)
end

"""
    AdaptiveMu(initial_ratio = 1/4, ratio = 1/2; mehrotra_below = 0)

One linear solve per iteration targeting `μ`, which is updated after each
step from `ratio * ⟨X, S⟩ / N` and the step lengths. This is the strategy
of `mc_psd` [HRVW96], `N` being the sum of the sizes of the blocks. The
initial `μ` is `initial_ratio * ⟨X, S⟩ / N`.

It is designed for a feasible start such as the [`InitialPoint`](@ref) of
`mc_psd`. From an infeasible start, the step lengths may stay below `1` so
`μ` only decreases linearly, and the Schur complement can become too
ill-conditioned to reach a tight tolerance; [`Mehrotra`](@ref) is more
robust in that case.

An iteration following a step length smaller than `mehrotra_below` is one of
[`Mehrotra`](@ref). Its second-order correction gives longer steps far from the
solution, while one linear solve is enough once the full step can be taken.
"""
struct AdaptiveMu{T} <: AbstractCentering
    initial_ratio::T
    ratio::T
    mehrotra_below::T
end
function AdaptiveMu(initial_ratio = 0.25, ratio = 0.5; mehrotra_below = 0.0)
    return AdaptiveMu(promote(initial_ratio, ratio, mehrotra_below)...)
end

"""
    AbstractInitialPoint

Starting point. A subtype `I` implements `initial_point!(solver, I)`.
"""
abstract type AbstractInitialPoint end

"""
    ScaledIdentity()
    ScaledIdentity(β)

`X = S = β I`, `x = z = β` and `y = 0`. The second-order cones start at
`√2 β (1, 0, …, 0)`. With no argument, choose `β` from the norms of the data.
An explicit scale must be finite and positive.
"""
struct ScaledIdentity{T} <: AbstractInitialPoint
    scale::T
    ScaledIdentity() = new{Nothing}(nothing)
    function ScaledIdentity(scale::T) where {T<:Real}
        if !isfinite(scale) || scale <= 0
            throw(
                ArgumentError(
                    "The identity scale must be finite and positive.",
                ),
            )
        end
        return new{T}(scale)
    end
end

"""
    LeastSquaresPoint(margin = 1.0)

Starts from the free variables `y` satisfying the equalities and minimizing the
norm of the cone slacks `S = C - A*(y)`, and from the cone multipliers `X` of
minimum norm satisfying `A(X) = b`. If the smallest eigenvalue over the cones
of `X` (resp. `S`) is smaller than the maximum of `margin` and a tenth of the
average positive one, a multiple of the identity is added so that it is equal
to it. This is the initial point of CVXOPT [Van10].

It costs one factorization and two solves with the Schur component, i.e., about
one iteration. It requires a [`PrimalDual`](@ref) algorithm.

[Van10] Vandenberghe, Lieven. "The CVXOPT linear and quadratic cone program
solvers." (2010).
"""
struct LeastSquaresPoint{T} <: AbstractInitialPoint
    margin::T
    function LeastSquaresPoint(margin::T = 1.0) where {T<:Real}
        if !isfinite(margin) || margin <= 0
            throw(ArgumentError("The margin must be finite and positive."))
        end
        return new{T}(margin)
    end
end

"""
    DualShift(initial_shift = 1.0, max_shift = 1e10)

Strictly feasible native iterate `y = -ρ 1` with `X = I` and `x = 1`.
If `S = C ≻ 0`, `ρ = 0`. Otherwise, `ρ` is twice the first value of
`initial_shift, 2 initial_shift, 4 initial_shift, ...` such that
`S = C - A*(y)` has a Cholesky factorization, to stay away from the
boundary. Errors if `ρ` exceeds `max_shift`.
"""
struct DualShift{T} <: AbstractInitialPoint
    initial_shift::T
    max_shift::T
end
DualShift() = DualShift(1.0, 1e10)

"""
    InitialPoint(X, y; x = nothing)

Starts from the PSD multipliers `X`, free variables `y` and primal slacks
`S = C - A*(y)`, so the primal residual is zero if `S` is positive definite.
The scalar multipliers `x` default to ones and `z = d - C_linᵀ y`.
For instance, `X = I` and `y = -(1 .+ vec(sum(abs, L, dims = 1)))` is a
feasible start for the max-cut bound `min -sum(y), -L-Diagonal(y) ⪰ 0`.
"""
struct InitialPoint{T,V} <: AbstractInitialPoint
    X::Vector{Matrix{T}}
    y::Vector{T}
    x::V
end
function InitialPoint(X::Vector{<:AbstractMatrix}, y; x = nothing)
    T = eltype(y)
    return InitialPoint(Matrix{T}.(X), collect(y), x)
end

"""
    AbstractSchurSolver

Factorization of the Schur complement. A subtype `S` implements
`schur_workspace(S, T, m)`. Set `needs_schur_buffer(S) = false` for a
component that does not use LRO Schur-assembly workspaces. By default,
the driver assembles the normal matrix in `workspace.H`, calls
`factorize!(workspace) -> Bool`, and solves
with `schur_solve!(workspace, rhs)`.

A component that avoids the normal matrix can instead implement
`factorize_schur!(workspace, solver) -> Bool` and
`solve_directions!(workspace, solver, μ, corrected)`, as [`QRSchur`](@ref)
does for NT-scaled orthogonal projections.
"""
abstract type AbstractSchurSolver end

"""
    DenseCholesky()

LAPACK Cholesky factorization of the dense Schur complement.
"""
struct DenseCholesky <: AbstractSchurSolver end

"""
    MadNLPSchur(linear_solver = MadNLP.LapackCPUSolver)

Factorization with a MadNLP linear solver, e.g., to use a GPU.
"""
struct MadNLPSchur <: AbstractSchurSolver
    linear_solver::Type
end
MadNLPSchur() = MadNLPSchur(MadNLP.LapackCPUSolver)

"""
    QRSchur()

Sparse QR of the NT-scaled constraint matrix, without forming the normal
matrix. Recover cone-multiplier directions by orthogonal projection to avoid
cancellation in `μ S⁻¹ - X + W A*(Δy) W`.

Requires a `PrimalDual` algorithm with `NT()`, Float64 data, and linearly
independent constraints. Unlike the dense Schur solvers, this component
allocates while assembling and factoring the sparse matrix. It does not
use `regularize_schur`. For example:
```julia
MadSDPSolver(model; schur = QRSchur(),
    initial_point = ScaledIdentity(10.0), step = CholeskyBacktrack())
```
"""
struct QRSchur <: AbstractSchurSolver end

function _check_regularization(regularization)
    if !isnothing(regularization) &&
       !(isfinite(regularization) && regularization >= 0)
        throw(
            ArgumentError("The regularization must be finite and nonnegative"),
        )
    end
    return regularization
end

"""
    AugmentedKKT(;
        linear_solver = MadNLP.MumpsSolver,
        regularization = nothing,
        hessian_regularization = nothing,
        options...,
    )

Normal equations of the PSD and nonnegative cones with the equality and
second-order cone rows of the model kept explicit, solved with a sparse
symmetric indefinite factorization by `linear_solver`, a MadNLP linear solver.
The remaining keywords are options of `linear_solver`.

In the equilibrated system, the rows of the free variables and equalities are
regularized by `hessian_regularization`, `eps(T)` by default, if their diagonal
is nonzero and by `regularization`, `√eps(T)` by default, otherwise. The steps
stall if `hessian_regularization` is much larger than the smallest eigenvalues of
the normal equations. The rows with a zero diagonal, i.e., the equalities and the
free variables that are not in the normal equations, hide no small eigenvalue but
they make the system singular if, e.g., the equalities are linearly dependent.
"""
struct AugmentedKKT <: AbstractSchurSolver
    linear_solver::Type
    regularization::Union{Nothing,Float64}
    hessian_regularization::Union{Nothing,Float64}
    options::NamedTuple
end
function AugmentedKKT(;
    linear_solver = MadNLP.MumpsSolver,
    regularization = nothing,
    hessian_regularization = nothing,
    options...,
)
    return AugmentedKKT(
        linear_solver,
        _check_regularization(regularization),
        _check_regularization(hessian_regularization),
        NamedTuple(options),
    )
end

"""
    RootKKT(;
        linear_solver = MadNLP.MumpsSolver,
        cone_hessian = false,
        regularization = nothing,
        options...,
    )

Sparse KKT system with the NT-scaled square roots of the cones, see
`root_kkt.jl`, solved with a sparse symmetric indefinite factorization by
`linear_solver`, a MadNLP linear solver. With `cone_hessian`, each
PSD block whose NT Hessian `H` has fewer structural nonzeros contributes
`[0 Aᵀ; A -H⁻¹]` instead, keeping the sparsity of its coefficients `A`. The
equality rows of the model are kept explicit. The remaining keywords are
options of `linear_solver`.

In the equilibrated system, the free variables and the equalities are regularized
by `regularization`, `√eps(T)` by default. Unlike for `AugmentedKKT`, their
diagonal is zero so it hides no small eigenvalue. With a much smaller value, the
factorization by MUMPS can be a lot slower.
"""
struct RootKKT <: AbstractSchurSolver
    linear_solver::Type
    cone_hessian::Bool
    regularization::Union{Nothing,Float64}
    options::NamedTuple
end
function RootKKT(;
    linear_solver = MadNLP.MumpsSolver,
    cone_hessian = false,
    regularization = nothing,
    options...,
)
    return RootKKT(
        linear_solver,
        cone_hessian,
        _check_regularization(regularization),
        NamedTuple(options),
    )
end
