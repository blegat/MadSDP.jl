# Lorentz-cone Jordan algebra, with e = (1,0,...) and Euclidean pairing.
# The barrier `-log(x₁² - ‖x₂‖²)` has degree 2, like a 2 × 2 PSD block or two
# nonnegative scalars. Its central path has s ∘ z = 2μe and dot(s,z) = 2μ.
function _soc_det(x)
    return (x[1]-LinearAlgebra.norm(view(x, 2:length(x))))*(
        x[1]+LinearAlgebra.norm(view(x, 2:length(x)))
    )
end
_soc_interior(x) = x[1] > LinearAlgebra.norm(view(x, 2:length(x)))

function _soc_power!(out, x, inverse::Bool)
    radius = LinearAlgebra.norm(view(x, 2:length(x)))
    plus, minus = sqrt(x[1]+radius), sqrt(x[1]-radius)
    out[1] = inverse ? (inv(plus)+inv(minus))/2 : (plus+minus)/2
    coefficient = inverse ? -inv(plus*minus*(plus+minus)) : inv(plus+minus)
    for i in 2:length(x)
        out[i] = coefficient*x[i]
    end
    return out
end
function _soc_inverse!(out, x)
    determinant = _soc_det(x)
    out[1] = x[1]/determinant
    for i in 2:length(x)
        out[i] = -x[i]/determinant
    end
    return out
end
function _soc_product!(out, x, y)
    head = LinearAlgebra.dot(x, y)
    for i in 2:length(x)
        out[i] = x[1]*y[i]+y[1]*x[i]
    end
    out[1] = head
    return out
end
function _soc_ldiv!(out, x, y)
    head =
        (
            x[1]*y[1]-LinearAlgebra.dot(
                view(x, 2:length(x)),
                view(y, 2:length(y)),
            )
        )/_soc_det(x)
    for i in 2:length(x)
        out[i] = (y[i]-x[i]*head)/x[1]
    end
    out[1] = head
    return out
end
function _soc_quadratic_mul!(out, w, x)
    tail_dot = LinearAlgebra.dot(view(w, 2:length(w)), view(x, 2:length(x)))
    determinant = _soc_det(w)
    head = (2w[1]^2-determinant)*x[1]+2w[1]*tail_dot
    factor = 2*(w[1]*x[1]+tail_dot)
    for i in 2:length(x)
        out[i] = determinant*x[i]+factor*w[i]
    end
    out[1] = head
    return out
end
function _soc_quadratic_matrix!(matrix, w)
    determinant = _soc_det(w)
    for j in eachindex(w), i in eachindex(w)
        matrix[i, j] = 2w[i]*w[j]
    end
    matrix[1, 1] -= determinant
    for i in 2:length(w)
        matrix[i, i] += determinant
    end
    return matrix
end

# State of one Lorentz cone: multipliers `X` and slacks `S = c - A y`. Its
# directions satisfy `ΔX = 2μ S⁻¹ - X - Gᵀ G ΔS + correction`, where the scaling
# `G` depends on the direction `D`.
struct SOCBlock{T,D<:AbstractDirection}
    direction::D
    constant::Vector{T}
    X::Vector{T}
    S::Vector{T}
    Rd::Vector{T}
    delX::Vector{T}
    delS::Vector{T}
    correction::Vector{T}               # in scaled coordinates
    G::Matrix{T}
    Gi::Matrix{T}                       # inverse of `G`, only for `NT`
    lambda::Vector{T}                   # scaled `X`
    work1::Vector{T}
    work2::Vector{T}
    work3::Vector{T}
end
function SOCBlock(
    model::LRO.Model{T},
    index::LRO.SOCIndex,
    direction::AbstractDirection = NT(),
) where {T}
    constant =
        collect(LRO.VectorizedConeVector(model.constant, model.dim)[index])
    n = length(constant)
    vector() = zeros(T, n)
    return SOCBlock(
        direction,
        constant,
        vector(),
        vector(),
        vector(),
        vector(),
        vector(),
        vector(),
        zeros(T, n, n),
        zeros(T, n, n),
        vector(),
        vector(),
        vector(),
        vector(),
    )
end

# NT scaling: `G` is symmetric and `G⁻¹ X = G S = λ`.
function prepare_soc!(b::SOCBlock{T,<:NT}) where {T}
    if !_soc_interior(b.X) || !_soc_interior(b.S)
        return false
    end
    _soc_power!(b.work1, b.X, false)
    _soc_quadratic_mul!(b.work2, b.work1, b.S)
    if !_soc_interior(b.work2)
        return false
    end
    _soc_power!(b.work3, b.work2, true)
    _soc_quadratic_mul!(b.work2, b.work1, b.work3)
    _soc_power!(b.work1, b.work2, false)
    _soc_quadratic_matrix!(b.G, b.work1)
    _soc_power!(b.work1, b.work2, true)
    _soc_quadratic_matrix!(b.Gi, b.work1)
    LinearAlgebra.mul!(b.lambda, b.G, b.S)
    # Roundoff can put `λ` on the boundary, where its inverse is not finite.
    return _soc_interior(b.lambda)
end
function soc_correction!(b::SOCBlock{T,<:NT}) where {T}
    LinearAlgebra.mul!(b.work1, b.Gi, b.delX)
    LinearAlgebra.mul!(b.work2, b.G, b.delS)
    _soc_product!(b.work3, b.work1, b.work2)
    _soc_ldiv!(b.correction, b.lambda, b.work3)
    b.correction .*= -1
    return
end
# `G⁻ᵀ (2μ S⁻¹ - X + correction)`
function _soc_target!(out, b::SOCBlock{T,<:NT}, mu, corrected) where {T}
    _soc_inverse!(out, b.lambda)
    @. out = 2mu * out - b.lambda
    if corrected
        out .+= b.correction
    end
    return out
end

# HKM scaling: the quadratic representation `P(S^½)` maps `S⁻¹` to `e` and `X`
# to `λ`. Linearizing `X ∘ S = 2μe` in these coordinates gives
#     ΔX = 2μe - λ - λ ∘ ΔS - ΔX ∘ ΔS.
# The matrix of `λ ∘ ⋅` is `U Uᵀ` with the upper triangular
#     U = [√(det(λ) / λ₁)  λ₂ᵀ / √λ₁]
#         [       0          √λ₁ I  ]
# so `G = Uᵀ P(S^-½)`. For a 2 × 2 PSD block, it is the same as `HKMWorkspace`.
function prepare_soc!(b::SOCBlock{T,HKM}) where {T}
    if !_soc_interior(b.X) || !_soc_interior(b.S)
        return false
    end
    _soc_power!(b.work1, b.S, false)
    _soc_quadratic_mul!(b.lambda, b.work1, b.X)
    if !_soc_interior(b.lambda)
        return false
    end
    _soc_power!(b.work1, b.S, true)
    _soc_quadratic_matrix!(b.G, b.work1)
    root = sqrt(b.lambda[1])
    head = sqrt(_soc_det(b.lambda)) / root
    for j in axes(b.G, 2)
        first = b.G[1, j]
        for i in 2:size(b.G, 1)
            b.G[i, j] = root * b.G[i, j] + b.lambda[i] / root * first
        end
        b.G[1, j] = head * first
    end
    return true
end
function soc_correction!(b::SOCBlock{T,HKM}) where {T}
    _soc_power!(b.work3, b.S, false)
    _soc_quadratic_mul!(b.work1, b.work3, b.delX)
    _soc_power!(b.work3, b.S, true)
    _soc_quadratic_mul!(b.work2, b.work3, b.delS)
    _soc_product!(b.correction, b.work1, b.work2)
    b.correction .*= -1
    return
end
function _soc_target!(out, b::SOCBlock{T,HKM}, mu, corrected) where {T}
    @. out = -b.lambda
    out[1] += 2mu
    if corrected
        out .+= b.correction
    end
    # out = U⁻¹ out
    root = sqrt(b.lambda[1])
    for i in 2:length(out)
        out[i] /= root
        out[1] -= b.lambda[i] / root * out[i]
    end
    out[1] *= root / sqrt(_soc_det(b.lambda))
    return out
end

# First positive determinant root, also respecting the head coordinate.
function _soc_max_step(x, dx)
    T = eltype(x)
    bound = dx[1] < 0 ? -x[1]/dx[1] : T(Inf)
    a =
        dx[1]^2-LinearAlgebra.dot(
            view(dx, 2:length(dx)),
            view(dx, 2:length(dx)),
        )
    b =
        2*(
            x[1]*dx[1]-LinearAlgebra.dot(
                view(x, 2:length(x)),
                view(dx, 2:length(dx)),
            )
        )
    c = _soc_det(x)
    if iszero(a)
        return b < 0 ? min(bound, -c/b) : bound
    end
    discriminant = b*b-4a*c
    if discriminant >= 0
        q = -(b+copysign(sqrt(discriminant), b))/2
        for root in (q/a, iszero(q) ? T(Inf) : c/q)
            if root > 0
                bound = min(bound, root)
            end
        end
    end
    return bound
end
