# Augmented KKT system with NT-scaled cone rows instead of normal equations.
# The rows are the free variables `Δy`, the equality multipliers, then each
# cone. A cone with coefficients `A` contributes
#     [ 0   Bᵀ ] [Δy]
#     [ B   -I ] [ v]
# with `B = svec(Gᵀ A G)` for PSD blocks, `G A` for SOC blocks and
# `√(x/z) C_linᵀ` for the nonnegative rows; the cone directions are recovered
# from `v`. With `cone_hessian`, a PSD block may instead contribute
# `[0 Aᵀ; A -H⁻¹]` where `H` is its NT Hessian. It is chosen for the blocks
# where it has fewer structural nonzeros since it keeps the sparsity of `A`.
# The SOC blocks keep the square root form: the condition number of their
# Hessian grows like `1/μ²`.

needs_schur_buffer(::RootKKT) = false
needs_dense_columns(::RootKKT) = true
function check_schur(::RootKKT, ::AbstractAlgorithm)
    return throw(ArgumentError("RootKKT requires PrimalDual with NT scaling."))
end
check_schur(::RootKKT, ::PrimalDual{<:NT}) = nothing

# Rows `offset+1:offset+nrows` of one cone.
struct RootCone
    offset::Int
    hessian::Bool
    # Position of each coefficient, 0 if it is not stored
    coefficients::Matrix{Int}
    # Positions of the lower triangle of `-H⁻¹`, empty without `hessian`
    hessian_positions::Matrix{Int}
end

struct RootKKTWorkspace{T,S}
    system::S
    psd::Vector{RootCone}
    soc::Vector{RootCone}
    # SOC coefficients `A` of `c - A y` on their nonzero columns, and `G A`
    soc_coefficients::Vector{Matrix{T}}
    soc_weighted::Vector{Matrix{T}}
    scalar_offset::Int
    scalar_positions::Vector{Int}       # one per nonzero of `C_lin`
    equality_positions::Vector{Int}     # one per nonzero of `C_eq`
end

needs_normal_equations(::RootKKTWorkspace) = false

# Row `r` of the triangular coordinates is the entry `(p, q)`, `p ≤ q`.
_svec_entries(n) = ((p, q) for q in 1:n for p in 1:q)
_svec_length(n) = n * (n + 1) ÷ 2

# Adds the pattern of a cone to `rows` and `cols` and returns whether it uses
# the Hessian form.
function _cone_pattern!(rows, cols, offset, nonzero, columns, cone_hessian)
    nrows, ncols = size(nonzero)
    hessian =
        cone_hessian &&
        nrows * (nrows + 1) ÷ 2 + count(nonzero) < nrows * (ncols + 1)
    for (c, j) in enumerate(columns), r in 1:nrows
        if !hessian || nonzero[r, c]
            push!(rows, offset + r)
            push!(cols, j)
        end
    end
    if hessian
        for c in 1:nrows, r in c:nrows
            push!(rows, offset + r)
            push!(cols, offset + c)
        end
    end
    return hessian
end

function RootCone(system, offset, nrows, columns, hessian)
    coefficients =
        [position(system, offset + r, j) for r in 1:nrows, j in columns]
    hessian_positions = if hessian
        [
            r >= c ? position(system, offset + r, offset + c) : 0 for
            r in 1:nrows, c in 1:nrows
        ]
    else
        zeros(Int, 0, 0)
    end
    return RootCone(offset, hessian, coefficients, hessian_positions)
end

function schur_workspace(
    component::RootKKT,
    ::Type{T},
    m,
    workspace::LRO.ModelWorkspace,
) where {T}
    model = workspace.model
    C, E = model.C_lin, model.C_eq
    rows, cols = Int[], Int[]
    offset = m + size(E, 2)
    psd = Tuple{Int,Int,Bool}[]
    for i in LRO.matrix_indices(model)
        J = LRO.dense_columns(workspace, i)
        d = LRO.side_dimension(model, i)
        entries = collect(_svec_entries(d))
        nonzero = [
            !iszero(J.A[p+(q-1)*d, c]) for
            (p, q) in entries, c in eachindex(J.columns)
        ]
        hessian = _cone_pattern!(
            rows,
            cols,
            offset,
            nonzero,
            J.columns,
            component.cone_hessian,
        )
        push!(psd, (offset, _svec_length(d), hessian))
        offset += _svec_length(d)
    end
    cone = LRO.VectorizedConeVector(model.constant, model.dim)
    soc = Int[]
    soc_columns, soc_coefficients = Vector{Int}[], Matrix{T}[]
    for i in LRO.second_order_indices(model)
        J = model.jacobian[Base.to_index(cone, i), :]
        columns = findall(j -> !isempty(SparseArrays.nzrange(J, j)), axes(J, 2))
        A = -Matrix{T}(J[:, columns])
        _cone_pattern!(rows, cols, offset, .!iszero.(A), columns, false)
        push!(soc, offset)
        push!(soc_columns, columns)
        push!(soc_coefficients, A)
        offset += size(A, 1)
    end
    scalar_offset = offset
    for k in axes(C, 2), p in SparseArrays.nzrange(C, k)
        push!(rows, scalar_offset + k)
        push!(cols, C.rowval[p])
    end
    for k in axes(E, 2), p in SparseArrays.nzrange(E, k)
        push!(rows, m + k)
        push!(cols, E.rowval[p])
    end
    # The free variables and the equalities all have a zero diagonal.
    regularization = something(component.regularization, sqrt(eps(T)))
    system = SparseKKTSystem{T}(
        rows,
        cols,
        scalar_offset + size(C, 2),
        m,
        m + size(E, 2),
        regularization,
        regularization,
        component.linear_solver,
        component.options,
    )
    psd_cones = map(LRO.matrix_indices(model), psd) do i, (o, n, h)
        return RootCone(system, o, n, LRO.dense_columns(workspace, i).columns, h)
    end
    soc_cones = map(soc, soc_columns, soc_coefficients) do o, c, A
        return RootCone(system, o, size(A, 1), c, false)
    end
    return RootKKTWorkspace(
        system,
        psd_cones,
        soc_cones,
        soc_coefficients,
        map(similar, soc_coefficients),
        scalar_offset,
        [
            position(system, scalar_offset + k, C.rowval[p]) for k in
                                                                 axes(C, 2) for
            p in SparseArrays.nzrange(C, k)
        ],
        [
            position(system, m + k, E.rowval[p]) for k in axes(E, 2) for
            p in SparseArrays.nzrange(E, k)
        ],
    )
end

function _set_identity!(system, cone::RootCone, nrows)
    for r in 1:nrows
        system.matrix.nzval[system.diagonal[cone.offset+r]] = -1
    end
    return
end

function _assemble!(system, cone::RootCone, b::SDPBlock{T}, J) where {T}
    K, dir = system.matrix, b.work.dir
    entries = _svec_entries(b.n)
    if cone.hessian
        LinearAlgebra.mul!(dir.W, dir.Gi', dir.Gi)
        _set_psd_hessian!(K, cone.hessian_positions, dir.W)
    else
        _set_identity!(system, cone, _svec_length(b.n))
    end
    for c in eachindex(J.columns)
        A = reshape(view(J.A, :, c), b.n, b.n)
        if cone.hessian
            copyto!(b.buf2, A)
        else
            LinearAlgebra.mul!(b.buf, A, dir.G)
            LinearAlgebra.mul!(b.buf2, dir.G', b.buf)
        end
        for (r, (p, q)) in enumerate(entries)
            index = cone.coefficients[r, c]
            if !iszero(index)
                K.nzval[index] = b.buf2[p, q] * (p == q ? one(T) : sqrt(T(2)))
            end
        end
    end
    return
end

function _assemble!(system, cone::RootCone, b::SOCBlock, A, weighted)
    _set_identity!(system, cone, length(b.X))
    LinearAlgebra.mul!(weighted, b.G, A)
    for (index, value) in zip(cone.coefficients, weighted)
        system.matrix.nzval[index] = value
    end
    return
end

function factorize_schur!(
    ws::RootKKTWorkspace{T},
    solver::MadSDPSolver,
) where {T}
    system = ws.system
    K = system.matrix
    fill!(K.nzval, zero(T))
    for (i, (cone, b)) in enumerate(zip(ws.psd, solver.blocks))
        J = LRO.dense_columns(solver.workspace, LRO.MatrixIndex(i))
        _assemble!(system, cone, b, J)
    end
    for (i, (cone, b)) in enumerate(zip(ws.soc, solver.soc))
        _assemble!(system, cone, b, ws.soc_coefficients[i], ws.soc_weighted[i])
    end
    C = solver.workspace.model.C_lin
    for k in axes(C, 2)
        K.nzval[system.diagonal[ws.scalar_offset+k]] = -1
        weight = sqrt(solver.x[k] * solver.zinv[k])
        for p in SparseArrays.nzrange(C, k)
            K.nzval[ws.scalar_positions[p]] = weight * C.nzval[p]
        end
    end
    E = solver.workspace.model.C_eq
    for (p, index) in enumerate(ws.equality_positions)
        K.nzval[index] = -E.nzval[p]
    end
    equilibrate!(system)
    return factorize!(system, solver.opt)
end

# Negative scaled complementarity direction before the `B Δy` term.
function _rhs!(
    rhs,
    cone::RootCone,
    b::SDPBlock{T},
    rd_nonzero,
    mu,
    corrected,
) where {T}
    dir = b.work.dir
    fill!(b.buf2, zero(T))
    for k in 1:b.n
        b.buf2[k, k] = dir.D[k] - mu / dir.D[k]
    end
    if rd_nonzero
        LinearAlgebra.mul!(b.buf, b.Rd, dir.G)
        LinearAlgebra.mul!(b.buf2, dir.G', b.buf, true, true)
    end
    if corrected
        b.buf2 .-= dir.RNT
    end
    if cone.hessian
        LinearAlgebra.mul!(b.buf, dir.Gi', b.buf2)
        LinearAlgebra.mul!(b.buf2, b.buf, dir.Gi)
        _symmetrize!(b.buf2)
    end
    for (r, (p, q)) in enumerate(_svec_entries(b.n))
        rhs[cone.offset+r] = b.buf2[p, q] * (p == q ? one(T) : sqrt(T(2)))
    end
    return
end

function _rhs!(rhs, cone::RootCone, b::SOCBlock, mu, corrected)
    _soc_inverse!(b.work1, b.lambda)
    @. b.work1 = mu * b.work1 - b.lambda
    LinearAlgebra.mul!(b.work1, b.G, b.Rd, -1, true)
    if corrected
        b.work1 .+= b.correction
    end
    for r in eachindex(b.work1)
        rhs[cone.offset+r] = -b.work1[r]
    end
    return
end

# Recovers `ΔX` directly from the cone rows without subtracting large
# matrices, and `ΔS = Rd - A Δy`.
function _recover!(cone::RootCone, b::SDPBlock{T}, i, solver, rhs) where {T}
    dir = b.work.dir
    J_dy = LRO.unsafe_jprod(solver.workspace, solver.dely, LRO.MatrixIndex(i))
    copyto!(b.work.delS, b.Rd)
    _axpy_sparse_dense!(b.work.delS, one(T), J_dy)
    _symmetrize!(b.work.delS)
    for (r, (p, q)) in enumerate(_svec_entries(b.n))
        value = rhs[cone.offset+r] / (p == q ? one(T) : sqrt(T(2)))
        b.buf[p, q] = b.buf[q, p] = value
    end
    if cone.hessian
        copyto!(b.work.delX, b.buf)
        LinearAlgebra.mul!(b.buf2, dir.Gi, b.buf)
        LinearAlgebra.mul!(dir.M, b.buf2, dir.Gi')
    else
        copyto!(dir.M, b.buf)
        LinearAlgebra.mul!(b.buf2, dir.G, b.buf)
        LinearAlgebra.mul!(b.work.delX, b.buf2, dir.G')
    end
    _symmetrize!(b.work.delX)
    # NT coordinates of `ΔS` for the corrector and the step length
    LinearAlgebra.mul!(b.buf2, b.work.delS, dir.G)
    LinearAlgebra.mul!(dir.tmp, dir.G', b.buf2)
    return
end

function _recover!(cone::RootCone, b::SOCBlock, i, solver, rhs)
    LinearAlgebra.mul!(b.delX, b.G, view(rhs, cone.offset .+ eachindex(b.X)))
    LRO.jprod!(solver.workspace, solver.dely, b.delS, LRO.SOCIndex(i))
    b.delS .+= b.Rd
    return
end

function solve_directions!(
    ws::RootKKTWorkspace,
    solver::MadSDPSolver{T},
    mu::T,
    corrected::Bool,
) where {T}
    rhs = ws.system.rhs
    m, eq = solver.m, solver.equality
    rhs[1:m] .= solver.Rp
    rhs[m .+ eachindex(eq.residual)] .= .-eq.residual
    for (i, (cone, b)) in enumerate(zip(ws.psd, solver.blocks))
        _rhs!(rhs, cone, b, solver.rd_nonzero[i], mu, corrected)
    end
    for (cone, b) in zip(ws.soc, solver.soc)
        _rhs!(rhs, cone, b, mu, corrected)
    end
    for k in 1:solver.n_scalar
        x, zinv = solver.x[k], solver.zinv[k]
        q = mu * zinv - x - x * zinv * solver.Rd_lin[k]
        if corrected
            q += solver.corr_lin[k]
        end
        rhs[ws.scalar_offset+k] = -q / sqrt(x * zinv)
    end
    solve!(ws.system, solver.opt)
    solver.dely .= view(rhs, 1:m)
    eq.delta_eta .= view(rhs, m .+ eachindex(eq.delta_eta))
    for (i, (cone, b)) in enumerate(zip(ws.psd, solver.blocks))
        _recover!(cone, b, i, solver, rhs)
    end
    for (i, (cone, b)) in enumerate(zip(ws.soc, solver.soc))
        _recover!(cone, b, i, solver, rhs)
    end
    LRO.jprod!(
        solver.workspace,
        solver.dely,
        solver.delz,
        LRO.NonnegativesIndex,
    )
    solver.delz .+= solver.Rd_lin
    for k in 1:solver.n_scalar
        solver.delx[k] =
            sqrt(solver.x[k] * solver.zinv[k]) * rhs[ws.scalar_offset+k]
    end
    return
end

# NT coordinates already have X = S = Diagonal(D). Reuse the scaled
# directions of the solve instead of factoring X and solving with Lx.
prepare_step!(::EigenStep, ::SDPBlock, ::RootKKTWorkspace) = true
# As in `_screened_eigen_step`, the eigenvalue is only computed if the block
# restricts the step further than `bound`.
function _nt_step_bound!(b::SDPBlock{T}, direction, tau::T, bound::T) where {T}
    D = b.work.dir.D
    @. b.buf = bound / tau * direction
    for i in eachindex(D)
        b.buf[i, i] += D[i]
    end
    F = LinearAlgebra.cholesky!(
        LinearAlgebra.Hermitian(b.buf, :L);
        check = false,
    )
    if LinearAlgebra.issuccess(F)
        return bound
    end
    workspace = b.work.step
    matrix = workspace.eigen.scratch
    for j in axes(matrix, 2), i in axes(matrix, 1)
        matrix[i, j] = direction[i, j] / sqrt(D[i] * D[j])
    end
    lambda = LRO.eigmin!(workspace.eigen, matrix)
    return lambda >= 0 ? bound : min(bound, -tau / lambda)
end
function block_step_lengths(
    s::EigenStep,
    b::SDPBlock{T},
    ::RootKKTWorkspace,
    α,
    β,
) where {T}
    dir = b.work.dir
    return (
        _nt_step_bound!(b, dir.M, T(s.τ), α),
        _nt_step_bound!(b, dir.tmp, T(s.τ), β),
    )
end

# svec(H*X*H) as a symmetric operator on the triangular coordinates of X.
function _set_psd_hessian!(matrix, indices, H)
    T = eltype(H)
    entries = _svec_entries(size(H, 1))
    for (row, (p, q)) in enumerate(entries),
        (column, (r, s)) in enumerate(entries)

        if row < column
            continue
        end
        value = H[p, r] * H[q, s]
        if r != s
            value = (value + H[p, s] * H[q, r]) / sqrt(T(2))
        end
        if p != q
            value *= sqrt(T(2))
        end
        matrix.nzval[indices[row, column]] = -value
    end
    return
end
