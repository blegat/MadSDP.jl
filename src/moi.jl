# SolverCore / MOI plumbing.  We don't implement an MOI optimiser from scratch
# — we reuse `LowRankOpt.Optimizer`, which already handles MOI vectorised PSD
# constraints, nonnegative cones, low-rank constraints, and the dual /
# objective bookkeeping.  We just need to:
#
#   * wrap our IPM in a `SolverCore.AbstractOptimizationSolver` exposing
#     `.stats` of type `SolverCore.GenericExecutionStats`;
#   * implement `SolverCore.solve!` so the LRO optimiser can drive us;
#   * implement `MOI.get` for `LRO.DualSolution` (cone multipliers X / x)
#     and `MOI.SolverName`.
#
# Then `MadSDP.Optimizer()` returns a pre-configured `LRO.Optimizer`.

import SolverCore
import MathOptInterface as MOI

const MOI_STATUS = Dict(
    MadNLP.SOLVE_SUCCEEDED => :first_order,
    MadNLP.SOLVED_TO_ACCEPTABLE_LEVEL => :acceptable,
    MadNLP.SEARCH_DIRECTION_BECOMES_TOO_SMALL => :small_step,
    MadNLP.MAXIMUM_ITERATIONS_EXCEEDED => :max_iter,
    MadNLP.MAXIMUM_WALLTIME_EXCEEDED => :max_time,
    MadNLP.INFEASIBLE_PROBLEM_DETECTED => :infeasible,
    MadNLP.ERROR_IN_STEP_COMPUTATION => :exception,
    MadNLP.USER_REQUESTED_STOP => :user,
    MadNLP.INITIAL => :unknown,
    MadNLP.REGULAR => :unknown,
)

_solvercore_status(s::MadNLP.Status) = get(MOI_STATUS, s, :unknown)

"""
    Solver(model::LRO.Model; kws...)

Thin `SolverCore.AbstractOptimizationSolver` wrapper around `MadSDPSolver` so
that `LowRankOpt.Optimizer` can drive the IPM and expose the result through
MathOptInterface.

`LowRankOpt.Optimizer` gives its `dense_condition` to this constructor and
its solver options to `SolverCore.solve!` so the `MadSDPSolver` is created
there. This allows to choose the components from JuMP, e.g., with
`set_attribute(model, "direction", MadSDP.HKM())`.
"""
mutable struct Solver{T,M,D} <: SolverCore.AbstractOptimizationSolver
    model::M
    dense_condition::D
    inner::Any
    stats::SolverCore.GenericExecutionStats{T,Vector{T},Vector{T},Any}
end

function LRO.cone_solver(::Type{Solver}, options)
    algorithm = get(options, "algorithm", nothing)
    if algorithm isa DualCentering
        return typeof(algorithm)
    end
    schur = get(options, "schur", nothing)
    if isnothing(schur)
        schur = _default_schur(algorithm, get(options, "direction", NT()))
    end
    return typeof(schur)
end

function LRO.support_cone(::Type{Solver}, S)
    return LRO.support_cone(typeof(_default_schur(nothing, NT())), S)
end
function LRO.support_cone(
    ::Type{<:Union{RootKKT,AugmentedKKT}},
    ::Type{MOI.Zeros},
)
    return true
end
function LRO.support_cone(::Type{RootKKT}, ::Type{MOI.SecondOrderCone})
    return true
end
LRO.support_cone(::Type{<:DualCentering}, ::Type{MOI.Nonnegatives}) = false

function Solver(
    src::Union{LRO.Model{T},LRO.AbstractDualModel{T}};
    dense_condition = LRO.default_dense_condition(),
    kws...,
) where {T}
    model = LRO.primal_model(src)
    stats = SolverCore.GenericExecutionStats(model)
    return Solver{T,typeof(model),typeof(dense_condition)}(
        model,
        dense_condition,
        nothing,
        stats,
    )
end

function SolverCore.solve!(
    s::Solver{T},
    ::NLPModels.AbstractNLPModel;   # the LRO model — already cached in `s.model`
    verbose::Int = 1,
    kws...,
) where {T}
    SolverCore.set_solver_specific!(s.stats, :dual_certificate, false)
    SolverCore.set_solver_specific!(s.stats, :primal_certificate, false)
    if iszero(s.model.meta.nvar)
        return _constant_problem!(s; tol = get(kws, :tol, T(1e-7)))
    end
    s.inner = MadSDPSolver(s.model; dense_condition = s.dense_condition, kws...)
    solve!(s.inner; verbose = verbose > 0)
    # Populate the stats fields LRO.Optimizer reads from.
    stats = s.stats
    SolverCore.set_status!(stats, _solvercore_status(s.inner.status))
    SolverCore.set_objective!(stats, NLPModels.obj(s.model, s.inner.y))
    SolverCore.set_solver_specific!(
        stats,
        :dual_objective,
        -_cone_objective(s.inner),
    )
    SolverCore.set_solution!(stats, s.inner.y)
    _constraint_multipliers!(s)
    SolverCore.set_constraint_multipliers!(stats, stats.multipliers)
    if stats.status ∉ (:first_order, :acceptable) &&
       LRO.constraint_violation(s.model, stats.solution) > s.inner.opt.tol
        scale = LRO.infeasibility_certificate(s.model, -stats.multipliers)
        if !isnothing(scale)
            stats.multipliers ./= scale
            SolverCore.set_status!(stats, :infeasible)
            SolverCore.set_solver_specific!(stats, :dual_certificate, true)
            SolverCore.set_solver_specific!(stats, :dual_objective, one(T))
        end
    end
    if stats.status ∉ (:first_order, :acceptable, :infeasible)
        for candidate in (stats.solution, s.inner.dely)
            scale = LRO.recession_certificate(s.model, candidate)
            if !isnothing(scale)
                SolverCore.set_solution!(stats, candidate/scale)
                SolverCore.set_objective!(stats, -one(T))
                SolverCore.set_status!(stats, :unbounded)
                SolverCore.set_solver_specific!(
                    stats,
                    :primal_certificate,
                    true,
                )
                break
            end
        end
    end
    SolverCore.set_residuals!(stats, s.inner.inf_pr, s.inner.inf_du)
    SolverCore.set_iter!(stats, s.inner.iter)
    SolverCore.set_time!(stats, time() - s.inner.start_time)
    return stats
end

# Cone multipliers exposed as an LRO `ShapedConeVector` so the MOI wrapper can
# index it with `sol[ScalarIndex]` / `sol[MatrixIndex(i)]`.
function MOI.get(s::Solver, ::LRO.DualSolution)
    return LRO.VectorizedConeVector(-s.stats.multipliers, s.model.dim)
end

MOI.get(::Solver, ::MOI.SolverName) = "MadSDP"

"""
    Optimizer()

Returns an `MOI.AbstractOptimizer` that solves SDPs (and mixed SDP + LP) by
combining `LowRankOpt.Optimizer`'s MOI plumbing with the MadSDP primal-dual NT
interior-point solver.
"""
function Optimizer()
    opt = LRO.Optimizer{Float64}()
    MOI.set(opt, MOI.RawOptimizerAttribute("solver"), Solver)
    return opt
end

function _constant_problem!(s::Solver{T}; tol = T(1e-7)) where {T}
    model, stats = s.model, s.stats
    feasible = LRO.constraint_violation(model, T[]) <= tol
    SolverCore.set_status!(stats, feasible ? :first_order : :infeasible)
    SolverCore.set_solution!(stats, T[])
    SolverCore.set_objective!(stats, model.objective_constant)
    SolverCore.set_solver_specific!(stats, :dual_objective, zero(T))
    SolverCore.set_constraint_multipliers!(stats, zeros(T, model.meta.ncon))
    SolverCore.set_residuals!(stats, feasible ? zero(T) : T(Inf), zero(T))
    SolverCore.set_iter!(stats, 0)
    SolverCore.set_time!(stats, 0.0)
    return stats
end

function _constraint_multipliers!(s::Solver{T}) where {T}
    multipliers = LRO.VectorizedConeVector(s.stats.multipliers, s.model.dim)
    scalar = multipliers[LRO.ScalarIndex]
    n = length(s.inner.x)
    scalar[1:n] .= .-s.inner.x
    scalar[(n+1):end] .= s.inner.equality.eta
    for (i, block) in enumerate(s.inner.soc)
        multipliers[LRO.SOCIndex(i)] .= .-block.X
    end
    for idx in LRO.matrix_indices(s.model)
        multipliers[idx] .= .-s.inner.blocks[idx.value].X
    end
    return
end
