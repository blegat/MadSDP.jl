# Second-order cones with the Euclidean pairing. A cone is either the Lorentz
# cone, in standard coordinates, or `rotated`, i.e., the vectors `(t, u, x)` with
# `2tu ≥ ‖x‖²`. The orthogonal map
#     (t, u, x) -> ((t + u) / √2, (t - u) / √2, x)
# between them loses the smallest of `t` and `u` to roundoff if their
# magnitudes differ. Hence, the iterates remain in the coordinates of the model
# and only the scaled vectors, which are well balanced, use standard coordinates.
#
# The barrier `-log(det(x))` has degree 2, like a 2 × 2 PSD block or two
# nonnegative scalars. With the Jordan algebra of unit e = (1,0,...) in standard
# coordinates, its central path has s ∘ z = 2μe and dot(s,z) = 2μ.
function _soc_det(x, rotated::Bool = false)
    n = length(x)
    if rotated
        return 2x[1] * x[2] - sum(abs2, view(x, 3:n))
    end
    radius = LinearAlgebra.norm(view(x, 2:n))
    return (x[1] - radius) * (x[1] + radius)
end
function _soc_interior(x, rotated::Bool = false)
    if rotated
        return x[1] > 0 && x[2] > 0 && _soc_det(x, true) > 0
    end
    return x[1] > LinearAlgebra.norm(view(x, 2:length(x)))
end

# `out = α x + β J y` where `J y = det(y) y⁻¹`
function _soc_reflect_add!(out, α, x, β, y, rotated::Bool)
    for i in eachindex(out)
        out[i] = α * x[i] - β * y[i]
    end
    if rotated
        out[1] = α * x[1] + β * y[2]
        out[2] = α * x[2] + β * y[1]
    else
        out[1] = α * x[1] + β * y[1]
    end
    return out
end

function _soc_inverse!(out, x, rotated::Bool = false)
    return _soc_reflect_add!(
        out,
        false,
        x,
        inv(_soc_det(x, rotated)),
        x,
        rotated,
    )
end

# Square root of `x` given `root_det = √det(x)`, which is the determinant of `out`
function _soc_sqrt!(out, x, root_det, rotated::Bool = false)
    T = eltype(x)
    half_trace = rotated ? (x[1] + x[2]) / sqrt(T(2)) : x[1]
    copyto!(out, x)
    if rotated
        out[1] += root_det / sqrt(T(2))
        out[2] += root_det / sqrt(T(2))
    else
        out[1] += root_det
    end
    out ./= sqrt(2 * (half_trace + root_det))
    return out
end

# Quadratic representation `P(w) = 2wwᵀ - det(w) J` from the coordinates of `w`
# to standard coordinates
function _soc_quadratic_matrix!(matrix, w, determinant, rotated::Bool = false)
    for j in eachindex(w), i in eachindex(w)
        matrix[i, j] = 2w[i] * w[j]
    end
    for i in 2:length(w)
        matrix[i, i] += determinant
    end
    if rotated
        # Without the cancellation of `2w[1] * w[2] - determinant`
        matrix[2, 2] = 2w[2]^2
        matrix[1, 2] = matrix[2, 1] = sum(abs2, view(w, 3:length(w)))
        for j in axes(matrix, 2)
            t, u = matrix[1, j], matrix[2, j]
            matrix[1, j] = (t + u) / sqrt(eltype(w)(2))
            matrix[2, j] = (t - u) / sqrt(eltype(w)(2))
        end
    else
        matrix[1, 1] -= determinant
    end
    return matrix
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
# State of one second-order cone: multipliers `X` and slacks `S = c - A y`, in
# the coordinates of the model. Its directions satisfy
# `ΔX = 2μ S⁻¹ - X - Gᵀ G ΔS + correction`, where the scaling `G` depends on the
# direction `D`.
struct SOCBlock{T,D<:AbstractDirection}
    direction::D
    rotated::Bool
    constant::Vector{T}
    X::Vector{T}
    S::Vector{T}
    Rd::Vector{T}
    delX::Vector{T}
    delS::Vector{T}
    correction::Vector{T}               # in scaled coordinates
    G::Matrix{T}                        # scaling of `S`
    F::Matrix{T}                        # scaling of `X`
    lambda::Vector{T}                   # `F X`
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
        LRO.is_rotated(model, index),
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

# NT scaling: with the scaling point `w` such that `P(w) S = X`, `G = P(w^½)`
# and `F = G⁻ᵀ`, so `G S = F X = λ`. As `w` is the sum of multiples of `X` and
# `S⁻¹`, its small entries are accurate.
function prepare_soc!(b::SOCBlock{T,<:NT}) where {T}
    if !_soc_interior(b.X, b.rotated) || !_soc_interior(b.S, b.rotated)
        return false
    end
    x, s = sqrt(_soc_det(b.X, b.rotated)), sqrt(_soc_det(b.S, b.rotated))
    # `det(w) = x / s` and `det(w^½) = √(x / s)`
    determinant = sqrt(x / s)
    scale = determinant / sqrt(2 * (1 + LinearAlgebra.dot(b.X, b.S) / (x * s)))
    _soc_reflect_add!(b.work1, scale / x, b.X, scale / s, b.S, b.rotated)
    _soc_sqrt!(b.work2, b.work1, determinant, b.rotated)
    _soc_quadratic_matrix!(b.G, b.work2, determinant, b.rotated)
    _soc_reflect_add!(
        b.work1,
        false,
        b.work2,
        inv(determinant),
        b.work2,
        b.rotated,
    )
    _soc_quadratic_matrix!(b.F, b.work1, inv(determinant), b.rotated)
    LinearAlgebra.mul!(b.lambda, b.G, b.S)
    # Roundoff can put `λ` on the boundary, where its inverse is not finite.
    return _soc_interior(b.lambda)
end
function soc_correction!(b::SOCBlock{T,<:NT}) where {T}
    LinearAlgebra.mul!(b.work1, b.F, b.delX)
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

# HKM scaling: `F = P(S^½)` maps `S⁻¹` to `e` and `X` to `λ`. Linearizing
# `X ∘ S = 2μe` in these coordinates gives
#     ΔX = 2μe - λ - λ ∘ ΔS - ΔX ∘ ΔS.
# The matrix of `λ ∘ ⋅` is `U Uᵀ` with the upper triangular
#     U = [√(det(λ) / λ₁)  λ₂ᵀ / √λ₁]
#         [       0          √λ₁ I  ]
# so `G = Uᵀ P(S^-½)`. For a 2 × 2 PSD block, it is the same as `HKMWorkspace`.
function prepare_soc!(b::SOCBlock{T,HKM}) where {T}
    if !_soc_interior(b.X, b.rotated) || !_soc_interior(b.S, b.rotated)
        return false
    end
    s = sqrt(_soc_det(b.S, b.rotated))
    _soc_sqrt!(b.work1, b.S, s, b.rotated)
    _soc_quadratic_matrix!(b.F, b.work1, s, b.rotated)
    LinearAlgebra.mul!(b.lambda, b.F, b.X)
    if !_soc_interior(b.lambda)
        return false
    end
    _soc_reflect_add!(b.work2, false, b.work1, inv(s), b.work1, b.rotated)
    _soc_quadratic_matrix!(b.G, b.work2, inv(s), b.rotated)
    head, root = _soc_factor(b.lambda)
    for j in axes(b.G, 2)
        first = b.G[1, j]
        for i in 2:size(b.G, 1)
            b.G[i, j] = root * b.G[i, j] + b.lambda[i] / root * first
        end
        b.G[1, j] = head * first
    end
    return true
end
# Diagonal of `U`
function _soc_factor(lambda)
    root = sqrt(lambda[1])
    return sqrt(_soc_det(lambda)) / root, root
end
function soc_correction!(b::SOCBlock{T,HKM}) where {T}
    LinearAlgebra.mul!(b.work1, b.F, b.delX)
    LinearAlgebra.mul!(b.work2, b.G, b.delS)
    # work2 = U⁻ᵀ work2
    head, root = _soc_factor(b.lambda)
    b.work2[1] /= head
    for i in 2:length(b.work2)
        b.work2[i] = (b.work2[i] - b.lambda[i] / root * b.work2[1]) / root
    end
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
    head, root = _soc_factor(b.lambda)
    for i in 2:length(out)
        out[i] /= root
        out[1] -= b.lambda[i] / root * out[i]
    end
    out[1] /= head
    return out
end

# First positive determinant root, also respecting the sign of the head
# coordinates. The coefficients of the determinant of `x + α dx` are
# `det(dx) α² + b α + det(x)`.
function _soc_max_step(x, dx, rotated::Bool = false)
    T = eltype(x)
    bound = T(Inf)
    for i in 1:(rotated ? 2 : 1)
        if dx[i] < 0
            bound = min(bound, -x[i] / dx[i])
        end
    end
    n = length(x)
    tail(i) = LinearAlgebra.dot(view(x, i:n), view(dx, i:n))
    a, b = if rotated
        _soc_det(dx, true), 2 * (x[1] * dx[2] + x[2] * dx[1] - tail(3))
    else
        dx[1]^2 - sum(abs2, view(dx, 2:n)), 2 * (x[1] * dx[1] - tail(2))
    end
    c = _soc_det(x, rotated)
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
