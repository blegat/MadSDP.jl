# Primal-dual vectors of the linearized KKT system, following MadNLP's
# `UnreducedKKTVector`.
#
# For the PSD blocks `Xᵢ`, the scalar variables `x`, the multipliers `y` of
# the equality constraints and the dual slacks `(Sᵢ, z)`, the values are stored
# contiguously as
#     [vec(X₁), …, vec(X_N), x | y | vec(S₁), …, vec(S_N), z]
# so that `MadNLP.full` gives all of them to BLAS-1 operations (`norm`, `dot`,
# `axpy!`) and to iterative refinement. The PSD blocks are stored in full,
# not as `svec`, so that each block is a `Matrix` and the dense kernels of the
# blocks apply directly.
#
# The parts are `unsafe_wrap`s of `values`, as in `MadNLP.UnreducedKKTVector`,
# so they are plain `Matrix{T}` and `Vector{T}`; they are only valid while
# the `SDPKKTVector` is reachable.
#
# In MadNLP's terminology, `(X, x)` is the primal part, `y` the dual part and
# `(S, z)` plays the role of the duals of the bounds: `dual_lb` returns it
# and `dual_ub` is empty.
struct SDPKKTVector{T} <: MadNLP.AbstractKKTVector{T,Vector{T}}
    values::Vector{T}
    xp::Vector{T}            # (vec(X₁), …, vec(X_N), x)
    X::Vector{Matrix{T}}
    x::Vector{T}
    y::Vector{T}
    xs::Vector{T}            # (vec(S₁), …, vec(S_N), z)
    S::Vector{Matrix{T}}
    z::Vector{T}
end

# Array of size `dims` sharing the entries of `values` from `offset + 1`.
function _wrap(values::Vector{T}, offset::Integer, dims::Dims) where {T}
    @assert offset + prod(dims) <= length(values)
    return unsafe_wrap(Array, pointer(values, offset + 1), dims)
end

function SDPKKTVector{T}(block_sizes::AbstractVector{<:Integer}, n_scalar::Integer, m::Integer) where {T}
    nmat = sum(n -> n^2, block_sizes; init = 0)
    np = nmat + n_scalar
    values = zeros(T, 2np + m)
    function blocks(offset)
        mats = Matrix{T}[]
        for n in block_sizes
            push!(mats, _wrap(values, offset, (n, n)))
            offset += n^2
        end
        return mats
    end
    return SDPKKTVector{T}(
        values,
        _wrap(values, 0, (np,)),
        blocks(0),
        _wrap(values, nmat, (n_scalar,)),
        _wrap(values, np, (m,)),
        _wrap(values, np + m, (np,)),
        blocks(np + m),
        _wrap(values, np + m + nmat, (n_scalar,)),
    )
end

MadNLP.full(v::SDPKKTVector) = v.values
MadNLP.primal(v::SDPKKTVector) = v.xp
MadNLP.dual(v::SDPKKTVector) = v.y
MadNLP.primal_dual(v::SDPKKTVector) = view(v.values, 1:(length(v.xp)+length(v.y)))
MadNLP.dual_lb(v::SDPKKTVector) = v.xs
MadNLP.dual_ub(v::SDPKKTVector{T}) where {T} = view(v.values, 1:0)
