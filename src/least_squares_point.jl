# Initial point `LeastSquaresPoint`.
#
# With `X = S = I` and `μ = 1`, the scaling is the identity and the directions
# satisfy
#     ΔX + ΔS = 0,  ΔS = Rd - A*(Δy),  C_eqᵀ Δy = r_eq,  A(ΔX) + C_eq Δη = Rp.
# These are the optimality conditions of the least squares problem minimizing
# `‖ΔS‖` if `Rp = 0` and of the one minimizing `‖ΔX‖` if `Rd = 0` and `r_eq = 0`.

function initial_point!(::MadSDPSolver, algorithm, ::LeastSquaresPoint)
    return throw(
        ArgumentError(
            "`LeastSquaresPoint` requires `PrimalDual`, not `$(nameof(typeof(algorithm)))`.",
        ),
    )
end

function initial_point!(solver::MadSDPSolver, p::LeastSquaresPoint)
    return initial_point!(solver, solver.algorithm, p)
end

function _set_cones!(solver::MadSDPSolver, scale)
    for b in solver.blocks
        copyto!(b.X, scale * LinearAlgebra.I)
        copyto!(b.S, scale * LinearAlgebra.I)
    end
    _soc_identity!(solver, b -> b.X, scale)
    _soc_identity!(solver, b -> b.S, scale)
    fill!(solver.x, scale)
    fill!(solver.z, scale)
    return
end

function initial_point!(
    solver::MadSDPSolver{T},
    algorithm::PrimalDual,
    p::LeastSquaresPoint,
) where {T}
    # Constant terms `b`, `C` and `d_eq` as the residuals at zero
    _set_cones!(solver, zero(T))
    fill!(solver.y, zero(T))
    update_residuals!(solver)
    _set_cones!(solver, one(T))
    if !_start_iteration!(solver, algorithm)
        return
    end
    fill!(solver.Rp, zero(T))
    _solve_directions!(solver, one(T), false)
    copyto!(solver.y, solver.dely)
    copyto!(solver.Rp, solver.model.b)
    fill!(solver.equality.residual, zero(T))
    for b in solver.blocks
        fill!(b.Rd, zero(T))
    end
    fill!(solver.rd_nonzero, false)
    for b in solver.soc
        fill!(b.Rd, zero(T))
    end
    fill!(solver.Rd_lin, zero(T))
    _solve_directions!(solver, one(T), false)
    copyto!(solver.equality.eta, solver.equality.delta_eta)
    for b in solver.blocks
        copyto!(b.X, b.work.delX)
    end
    for b in solver.soc
        copyto!(b.X, b.delX)
    end
    copyto!(solver.x, solver.delx)
    _set_dual_slacks!(solver)
    _shift_to_interior!(solver, b -> b.X, solver.x, T(p.margin))
    _shift_to_interior!(solver, b -> b.S, solver.z, T(p.margin))
    return
end

# Adds a multiple of the identity to the element of the cones given by
# `get_block` for the PSD and second-order cone blocks and by `scalars`.
function _shift_to_interior!(solver, get_block, scalars, margin::T) where {T}
    smallest, positive = typemax(T), zero(T)
    function add_eigenvalue(λ)
        smallest = min(smallest, λ)
        return positive += max(λ, zero(T))
    end
    for b in solver.blocks
        foreach(
            add_eigenvalue,
            LinearAlgebra.eigvals(LinearAlgebra.Symmetric(get_block(b))),
        )
    end
    for b in solver.soc
        v = get_block(b)
        add_eigenvalue(v[1] - LinearAlgebra.norm(view(v, 2:length(v))))
    end
    foreach(add_eigenvalue, scalars)
    target = max(margin, positive / (10 * _barrier_dim(solver)))
    shift = max(target - smallest, zero(T))
    for b in solver.blocks, i in 1:b.n
        get_block(b)[i, i] += shift
    end
    for b in solver.soc
        get_block(b)[1] += shift
    end
    scalars .+= shift
    return
end
