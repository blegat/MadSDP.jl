# Equality rows `d_eq - C_eq' y = 0` stay outside the barrier: they enter the
# KKT system of `RootKKT` and `AugmentedKKT` with free multipliers `eta`.
struct EqualityBlock{T}
    eta::Vector{T}
    delta_eta::Vector{T}
    residual::Vector{T}                 # d_eq - C_eq' y
end

function EqualityBlock{T}(n::Integer) where {T}
    return EqualityBlock(zeros(T, n), zeros(T, n), zeros(T, n))
end

Base.length(eq::EqualityBlock) = length(eq.eta)

# Adds the multipliers to `Rp` and computes the residual.
function update_residuals!(eq::EqualityBlock, solver)
    if iszero(length(eq))
        return
    end
    LRO.jtprod!(solver.workspace, eq.eta, solver.work_m, LRO.ZerosIndex)
    solver.Rp .-= solver.work_m
    LRO.cons!(solver.workspace, solver.y, eq.residual, LRO.ZerosIndex)
    return
end

# Contribution `-⟨d_eq, eta⟩` to the cone objective.
function cone_objective(eq::EqualityBlock, model)
    return -LinearAlgebra.dot(model.d_eq, eq.eta)
end
