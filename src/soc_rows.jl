# Rows of one second-order cone in the sparse system of `RootKKT` and
# `AugmentedKKT`. With the coefficients `A` of `c - A y` and the NT scaling
# `G`, the cone contributes
#     [ 0      (G A)ᵀ ] [Δy]
#     [ G A     -I    ] [ v]
# and its directions are recovered from `v`. Its normal equations `Aᵀ G² A`
# are not formed since the condition number of `G²` grows like `1/μ²`.
struct SOCRows{T}
    offset::Int                         # rows `offset .+ (1:size(A, 1))`
    columns::Vector{Int}                # nonzero columns of `A`
    A::Matrix{T}
    GA::Matrix{T}
    positions::Matrix{Int}              # position of each entry of `G A`
end

# Rows of the second-order cones of `model`, starting after `offset`. Adds
# their pattern to `rows` and `cols`; `set_positions!` completes them once the
# system is created.
function soc_rows!(rows, cols, offset, model::LRO.Model{T}) where {T}
    cone = LRO.VectorizedConeVector(model.constant, model.dim)
    result = SOCRows{T}[]
    for i in LRO.second_order_indices(model)
        J = model.jacobian[Base.to_index(cone, i), :]
        columns = findall(j -> !isempty(SparseArrays.nzrange(J, j)), axes(J, 2))
        A = -Matrix{T}(J[:, columns])
        for j in columns, r in axes(A, 1)
            push!(rows, offset + r)
            push!(cols, j)
        end
        push!(
            result,
            SOCRows(offset, columns, A, similar(A), zeros(Int, size(A))),
        )
        offset += size(A, 1)
    end
    return result
end

function set_positions!(cone::SOCRows, system)
    for (c, j) in enumerate(cone.columns), r in axes(cone.A, 1)
        cone.positions[r, c] = position(system, cone.offset + r, j)
    end
    return
end

function _assemble!(system, cone::SOCRows, b::SOCBlock)
    for r in axes(cone.A, 1)
        system.matrix.nzval[system.diagonal[cone.offset+r]] = -1
    end
    LinearAlgebra.mul!(cone.GA, b.G, cone.A)
    for (index, value) in zip(cone.positions, cone.GA)
        system.matrix.nzval[index] = value
    end
    return
end

function _rhs!(rhs, cone::SOCRows, b::SOCBlock, mu, corrected)
    _soc_inverse!(b.work1, b.lambda)
    @. b.work1 = 2mu * b.work1 - b.lambda
    LinearAlgebra.mul!(b.work1, b.G, b.Rd, -1, true)
    if corrected
        b.work1 .+= b.correction
    end
    for r in eachindex(b.work1)
        rhs[cone.offset+r] = -b.work1[r]
    end
    return
end

function _recover!(cone::SOCRows, b::SOCBlock, i, solver, rhs)
    LinearAlgebra.mul!(b.delX, b.G, view(rhs, cone.offset .+ eachindex(b.X)))
    LRO.jprod!(solver.workspace, solver.dely, b.delS, LRO.SOCIndex(i))
    b.delS .+= b.Rd
    return
end
