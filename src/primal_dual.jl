# The primal-dual path-following algorithm `PrimalDual`, see also `step.jl`
# and `directions.jl`.

# Directions saved by the corrections of `Mehrotra`
algorithm_state(::PrimalDual, ::Type{T}, _) where {T} = T[]

default_initial_point(::PrimalDual) = ScaledIdentity()

schur_scaling(::PrimalDual, b::SDPBlock) = schur_scaling(b.work.dir, b)

function initialize_centering!(solver, c::Mehrotra)
    if c.corrections > 0
        count(_, offset, v) = offset + length(v)
        resize!(solver.state, _foldl_directions(count, solver))
    end
    solver.mu = total_complementarity(solver) / max(_barrier_dim(solver), 1)
    return
end

function initialize_centering!(solver, c::AdaptiveMu)
    solver.mu =
        c.initial_ratio * total_complementarity(solver) /
        max(_barrier_dim(solver), 1)
    return
end

function initialize_algorithm!(solver::MadSDPSolver{T}, a::PrimalDual) where {T}
    # The iterates may be infeasible so the scalar slacks of a given initial
    # point are moved inside their cone as MadNLP does with its bounds.
    MadNLP.initialize_variables!(
        solver.z,
        LRO.FillArrays.Fill(zero(T), solver.n_scalar),
        LRO.FillArrays.Fill(T(Inf), solver.n_scalar),
        T(0.01),
        T(0.01),
    )
    update_residuals!(solver)
    initialize_centering!(solver, a.centering)
    return
end

# Computes everything that depends only on the current iterate: the
# factorizations of the blocks and the scalings of the Schur complement.
function _prepare!(solver::MadSDPSolver{T}, a::PrimalDual) where {T}
    for b in solver.blocks
        prepare_block!(b, needs_normal_equations(solver.schur)) || return false
        prepare_direction!(
            b.work.dir,
            b,
            needs_normal_equations(solver.schur),
        ) || return false
        prepare_step!(a.step, b, solver.schur) || return false
    end
    solver.zinv .= inv.(solver.z)
    return all(prepare_soc!, solver.soc)
end

# Solves the Schur system targeting `μ S⁻¹` and computes the directions.
function _solve_directions!(
    solver::MadSDPSolver{T},
    μ::T,
    corrected::Bool,
) where {T}
    return solve_directions!(solver.schur, solver, μ, corrected)
end

function solve_directions!(
    workspace,
    solver::MadSDPSolver{T},
    μ::T,
    corrected::Bool,
) where {T}
    rhs!(solver.dely, solver, μ, corrected)
    schur_solve!(workspace, solver.dely)
    directions!(solver, solver.dely, μ, corrected)
    return
end

function _take_step!(solver::MadSDPSolver{T}, α::T, β::T) where {T}
    solver.alpha, solver.beta = α, β
    for b in solver.blocks
        @. b.X += α * b.work.delX
        _symmetrize!(b.X)
        @. b.S += β * b.work.delS
        _symmetrize!(b.S)
    end
    @. solver.y += β * solver.dely
    if solver.n_scalar > 0
        @. solver.x += α * solver.delx
        @. solver.z += β * solver.delz
    end
    for b in solver.soc
        @. b.X += α * b.delX
        @. b.S += β * b.delS
    end
    @. solver.equality.eta += α * solver.equality.delta_eta
    solver.iter += 1
    update_residuals!(solver)
    return
end

function _start_iteration!(solver, a::PrimalDual)
    if !_prepare!(solver, a) || !_factorize_schur!(solver)
        solver.status = MadNLP.ERROR_IN_STEP_COMPUTATION
        return false
    end
    return true
end

iterate!(solver::MadSDPSolver, a::PrimalDual) = iterate!(solver, a, a.centering)

# The residuals are recomputed after the step.
function _scale_residuals!(solver, scale)
    solver.Rp .*= scale
    solver.Rd_lin .*= scale
    solver.equality.residual .*= scale
    for b in solver.blocks
        b.Rd .*= scale
    end
    for b in solver.soc
        b.Rd .*= scale
    end
    return
end

# Calls `offset = f(solver.state, offset, v)` for each array `v` of the
# directions, starting with a zero `offset`, and returns the last one.
function _foldl_directions(f::F, solver) where {F}
    saved, offset = solver.state, 0
    for b in solver.blocks
        offset = f(saved, offset, b.work.delX)
        offset = f(saved, offset, b.work.delS)
    end
    for b in solver.soc
        offset = f(saved, offset, b.delX)
        offset = f(saved, offset, b.delS)
    end
    offset = f(saved, offset, solver.dely)
    offset = f(saved, offset, solver.delx)
    offset = f(saved, offset, solver.delz)
    return f(saved, offset, solver.equality.delta_eta)
end

function _save!(saved, offset, v)
    copyto!(saved, offset + 1, v, 1, length(v))
    return offset + length(v)
end

function _restore!(saved, offset, v)
    copyto!(v, 1, saved, offset + 1, length(v))
    return offset + length(v)
end

# One Mehrotra predictor-corrector iteration.
function iterate!(solver::MadSDPSolver{T}, a::PrimalDual, c::Mehrotra) where {T}
    _start_iteration!(solver, a) || return
    μ = total_complementarity(solver) / max(_barrier_dim(solver), 1)
    solver.mu = μ
    # Predictor
    _solve_directions!(solver, zero(T), false)
    α_aff, β_aff = step_lengths(a.step, solver)
    μ_aff = affine_complementarity(solver, α_aff, β_aff)
    σ = clamp((μ_aff / max(μ, eps(T)))^T(c.σ_exponent), T(1e-8), one(T))
    solver.sigma = σ
    correction!(solver)
    if c.scale_residuals
        _scale_residuals!(solver, 1 - σ)
    end
    # Corrector
    _solve_directions!(solver, σ * μ, true)
    step = corrector_step(a.step, min(α_aff, β_aff))
    α, β = step_lengths(step, solver)
    for _ in 1:c.corrections
        if min(α, β) >= T(0.9)
            break
        end
        _foldl_directions(_save!, solver)
        correction!(solver)
        _solve_directions!(solver, σ * μ, true)
        α_new, β_new = step_lengths(step, solver)
        if !(min(α_new, β_new) >= min(α, β) + T(0.01))
            _foldl_directions(_restore!, solver)
            break
        end
        α, β = α_new, β_new
    end
    _take_step!(solver, α, β)
    return
end

# One iteration of `mc_psd` [HRVW96], or of `Mehrotra` after a short step.
function iterate!(
    solver::MadSDPSolver{T},
    a::PrimalDual,
    c::AdaptiveMu,
) where {T}
    if solver.iter > 0 && min(solver.alpha, solver.beta) < c.mehrotra_below
        iterate!(solver, a, Mehrotra())
        solver.status == MadNLP.REGULAR || return
    else
        _start_iteration!(solver, a) || return
        _solve_directions!(solver, solver.mu, false)
        _take_step!(solver, step_lengths(a.step, solver)...)
    end
    α, β = solver.alpha, solver.beta
    μ = c.ratio * total_complementarity(solver) / max(_barrier_dim(solver), 1)
    if min(α, β) < T(0.5)
        μ *= T(1.5)
    end
    if α + β > T(1.6)
        μ *= T(0.75)
    end
    if α + β > T(1.9)
        μ /= 1 + T(0.1) * solver.iter
    end
    solver.mu = μ
    return
end

function update_termination!(solver::MadSDPSolver{T}, ::PrimalDual) where {T}
    pobj = _linear_objective(solver)
    dobj = -_cone_objective(solver)
    solver.obj_val = pobj + solver.model.objective_constant
    _update_infeasibilities!(solver)
    solver.inf_compl = abs(pobj - dobj) / max(T(1), abs(pobj) + abs(dobj))
    converged =
        max(solver.inf_pr, solver.inf_du, solver.inf_compl) <= solver.opt.tol
    _update_status!(solver, converged)
    if solver.status == MadNLP.REGULAR &&
       _barrier_dim(solver) > 0 &&
       solver.mu < solver.opt.mu_min
        solver.status = MadNLP.SEARCH_DIRECTION_BECOMES_TOO_SMALL
    end
    return
end

needs_normal_equations(_) = true

prepare_step!(step, b, workspace) = prepare_step!(step, b)
