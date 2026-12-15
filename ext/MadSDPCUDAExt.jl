module MadSDPCUDAExt

import CUDA
import LinearAlgebra as LA
import LowRankOpt as LRO
import MadSDP
import SparseArrays as SA

MadSDP._inner(model::LRO.ArrayModelWorkspace) = model
MadSDP._host_array(x::CUDA.CuArray) = Array(x)
MadSDP.default_schur(::Type{CUDA.CuArray}) = MadSDP.QRSchur()
MadSDP.default_step(::Type{CUDA.CuArray}) = MadSDP.CholeskyBacktrack()

struct CuNTScaling{M,V}
    G::M
    Gi::M
    W::M
    RNT::M
    D::V
end

function cu_block(::Type{T}, n) where {T}
    mat() = CUDA.zeros(T, n, n)
    dir = CuNTScaling(mat(), mat(), mat(), mat(), CUDA.zeros(T, n))
    work = MadSDP.PrimalDualBlock(mat(), mat(), mat(), mat(), dir, nothing)
    return MadSDP.SDPBlock(
        n,
        mat(),
        mat(),
        mat(),
        mat(),
        mat(),
        mat(),
        mat(),
        work,
    )
end

mutable struct CuQRWorkspace{T,M<:AbstractMatrix{T},V<:AbstractVector{T}}
    B::M
    scale::V
    base::V
    factor::Union{Nothing,LA.QR{T,M,V}}
end

function MadSDP.solver_storage(
    ::Type{CUDA.CuArray},
    model,
    algorithm,
    schur,
    dense_condition,
    coefficient_type,
)
    input = MadSDP._inner(model)
    T = eltype(input.b)
    if !(
        algorithm isa MadSDP.PrimalDual{<:MadSDP.NT,<:MadSDP.CholeskyBacktrack}
    ) || !(schur isa Union{MadSDP.QRSchur,MadSDP.DenseCholesky})
        throw(
            ArgumentError(
                "CUDA requires NT, CholeskyBacktrack and QRSchur or DenseCholesky.",
            ),
        )
    end
    if !iszero(LRO.num_scalars(input)) || isempty(input.b) || T !== Float64
        throw(
            ArgumentError(
                "CUDA requires a Float64 PSD model with free variables and no scalar cones.",
            ),
        )
    end
    m = length(input.b)
    if isnothing(coefficient_type)
        coefficient_type =
            schur isa MadSDP.DenseCholesky ? CUDA.cuSPARSE.CuSparseMatrixCSC :
            CUDA.CuArray
    elseif coefficient_type !== CUDA.CuArray &&
           coefficient_type !== CUDA.cuSPARSE.CuSparseMatrixCSC
        throw(
            ArgumentError(
                "Use CuArray or CuSparseMatrixCSC for GPU coefficients.",
            ),
        )
    end
    if schur isa MadSDP.DenseCholesky && coefficient_type === CUDA.CuArray
        throw(
            ArgumentError(
                "GPU DenseCholesky requires CuSparseMatrixCSC coefficients.",
            ),
        )
    end
    data = LRO.ArrayModelWorkspace(input, CUDA.CuArray; coefficient_type)
    blocks = [cu_block(T, size(c, 1)) for c in data.C]
    if schur isa MadSDP.DenseCholesky
        H = CUDA.zeros(T, m, m)
        workspace = MadSDP.DenseCholeskyWorkspace(H, LA.Cholesky(H, 'L', 0))
        return data, blocks, workspace
    end
    rows = sum(length, data.C)
    workspace = CuQRWorkspace(
        CUDA.zeros(T, rows, m),
        CUDA.ones(T, m),
        CUDA.zeros(T, rows),
        nothing,
    )
    return data, blocks, workspace
end

function MadSDP._symmetrize!(M::CUDA.CuMatrix)
    # Broadcast makes a copy of the aliased transpose before writing to M.
    M .= (M .+ transpose(M)) ./ 2
    return M
end

function MadSDP._cholesky_factor!(L::CUDA.CuMatrix, M::CUDA.CuMatrix)
    copyto!(L, M)
    F = LA.cholesky!(LA.Hermitian(L, :L); check = false)
    if !LA.issuccess(F)
        return false
    end
    LA.tril!(L)
    return true
end

function MadSDP._inverse_from_cholesky!(Si::CUDA.CuMatrix, Ls::CUDA.CuMatrix)
    copyto!(Si, Ls)
    CUDA.cuSOLVER.potri!('L', Si)
    return LA.copytri!(Si, 'L')
end

MadSDP.schur_scaling(d::CuNTScaling, ::MadSDP.SDPBlock) = (d.W, d.W)

function MadSDP.prepare_direction!(d::CuNTScaling, b::MadSDP.SDPBlock)
    Lx = b.work.Lx
    if !MadSDP._cholesky_factor!(Lx, b.X)
        return false
    end
    LA.mul!(b.buf, b.Ls', Lx)
    # One ordinary cuSOLVER SVD per block, including blocks of order > 32.
    F = LA.svd!(b.buf; alg = CUDA.cuSOLVER.QRAlgorithm())
    copyto!(d.D, F.S)
    if !(minimum(d.D) > 0)
        return false
    end
    scale = sqrt.(d.D)
    LA.mul!(d.G, Lx, F.V)
    d.G ./= transpose(scale)
    d.Gi .= scale .* F.Vt
    LA.rdiv!(d.Gi, LA.LowerTriangular(Lx))
    LA.mul!(d.W, d.G, d.G')
    return true
end

function MadSDP.correction!(corr, d::CuNTScaling, b::MadSDP.SDPBlock)
    LA.mul!(b.buf, d.Gi, b.work.delX)
    LA.mul!(b.buf2, b.buf, b.work.delS)
    LA.mul!(b.buf, b.buf2, d.G)
    d.RNT .= .-(b.buf .+ transpose(b.buf)) ./ (d.D .+ transpose(d.D))
    LA.mul!(b.buf, d.G, d.RNT)
    LA.mul!(corr, b.buf, d.G')
    return MadSDP._symmetrize!(corr)
end

function MadSDP._slack!(out::CUDA.CuMatrix, model, y, i)
    return LRO.cons!(model, y, out, LRO.MatrixIndex(i))
end

function MadSDP.update_residuals!(
    solver::MadSDP.MadSDPSolver{T,<:LRO.ArrayModelWorkspace},
) where {T}
    model = solver.model
    copyto!(solver.Rp, model.b)
    for (i, b) in enumerate(solver.blocks)
        idx = LRO.MatrixIndex(i)
        LRO.add_jtprod!(model, b.X, solver.Rp, idx)
        LRO.cons!(model, solver.y, b.Rd, idx)
        b.Rd .-= b.S
    end
    return
end

function MadSDP.solve_directions!(
    ws::MadSDP.DenseCholeskyWorkspace{T,<:CUDA.CuMatrix},
    solver::MadSDP.MadSDPSolver{T},
    μ::T,
    corrected::Bool,
) where {T}
    # ΔX = base + W A*(Δy) W, where base = μ S⁻¹ - X - W Rd W + corr.
    copyto!(solver.dely, solver.Rp)
    for (i, b) in enumerate(solver.blocks)
        W = b.work.dir.W
        LA.mul!(b.buf, W, b.Rd)
        LA.mul!(b.work.delX, b.buf, W)
        @. b.work.delX = μ * b.Si - b.X - b.work.delX
        if corrected
            b.work.delX .+= b.work.corr
        end
        LRO.add_jtprod!(
            solver.model,
            b.work.delX,
            solver.dely,
            LRO.MatrixIndex(i),
        )
    end
    MadSDP.schur_solve!(ws, solver.dely)
    for (i, b) in enumerate(solver.blocks)
        W = b.work.dir.W
        LRO.jprod!(solver.model, solver.dely, b.work.delS, LRO.MatrixIndex(i))
        LA.mul!(b.buf, W, b.work.delS)
        LA.mul!(b.work.delX, b.buf, W, -one(T), one(T))
        MadSDP._symmetrize!(b.work.delX)
        b.work.delS .+= b.Rd
    end
    return
end

function scaled_columns!(B, offset, A::CUDA.CuMatrix, G)
    n = size(G, 1)
    columns = reshape(A, n, n, :)
    factor = reshape(G, n, n, 1)
    AG = CUDA.cuBLAS.gemm_strided_batched(
        'N',
        'N',
        one(eltype(A)),
        columns,
        factor,
    )
    scaled =
        CUDA.cuBLAS.gemm_strided_batched('T', 'N', one(eltype(A)), factor, AG)
    rows = offset .+ (1:(n^2))
    B[rows, :] .= reshape(scaled, n^2, :)
    return
end

# Column j of A stores vec(Aⱼ). Each thread computes one entry of G' Aⱼ G
# directly from that column's nonzeros and writes into the dense QR buffer.
function sparse_columns_kernel!(B, offset, pointers, rows, values, G, n)
    k = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x
    if k <= n * n
        col, row = divrem(Int32(k - 1), n)
        for j in CUDA.blockIdx().y:CUDA.gridDim().y:size(B, 2)
            acc = zero(eltype(B))
            @inbounds for p in pointers[j]:(pointers[j+1]-1)
                c, r = divrem(Int32(rows[p] - 1), n)
                acc += G[r+1, row+1] * values[p] * G[c+1, col+1]
            end
            @inbounds B[offset+k, j] = acc
        end
    end
    return
end

function scaled_columns!(B, offset, A::CUDA.cuSPARSE.CuSparseMatrixCSC, G)
    n = size(G, 1)
    threads = min(n^2, 256)
    blocks = (cld(n^2, threads), min(size(A, 2), 65535))
    CUDA.@cuda threads = threads blocks = blocks sparse_columns_kernel!(
        B,
        offset,
        SA.getcolptr(A),
        SA.rowvals(A),
        SA.nonzeros(A),
        G,
        Int32(n),
    )
    return
end

function MadSDP.factorize_schur!(ws::CuQRWorkspace, solver::MadSDP.MadSDPSolver)
    if solver.m > sum(b -> b.n * (b.n + 1) ÷ 2, solver.blocks)
        return false
    end
    offset = 0
    for (i, b) in enumerate(solver.blocks)
        n = b.n
        A = LRO.buffer_for_coefficients(solver.model, LRO.MatrixIndex(i))
        scaled_columns!(ws.B, offset, A, b.work.dir.G)
        offset += n^2
    end
    ws.scale .= vec(sqrt.(sum(abs2, ws.B; dims = 1)))
    if !all(v -> isfinite(v) && v > 0, ws.scale)
        return false
    end
    ws.scale .= inv.(ws.scale)
    ws.B .*= transpose(ws.scale)
    ws.factor = LA.qr!(ws.B)
    return minimum(abs, LA.diag(ws.factor.R)) >
           eps(eltype(ws.B)) * maximum(size(ws.B))
end

function MadSDP.solve_directions!(
    ws::CuQRWorkspace,
    solver::MadSDP.MadSDPSolver{T},
    μ::T,
    corrected::Bool,
) where {T}
    offset = 0
    for b in solver.blocks
        d = b.work.dir
        LA.mul!(b.buf, b.Rd, d.G)
        LA.mul!(b.buf2, d.G', b.buf, -one(T), zero(T))
        b.buf2[LA.diagind(b.buf2)] .+= μ ./ d.D .- d.D
        if corrected
            b.buf2 .+= d.RNT
        end
        ws.base[offset .+ (1:(b.n^2))] .= vec(b.buf2)
        offset += b.n^2
    end
    # In scaled coordinates, ΔX̂ = base + BΔy and B'ΔX̂ = Rp.
    F = ws.factor
    R = LA.UpperTriangular(F.R)
    qbase = copy(ws.base)
    CUDA.cuSOLVER.ormqr!('L', 'T', F.factors, F.τ, qbase)
    c = R' \ (ws.scale .* solver.Rp)
    qbase[1:solver.m] .= c .- view(qbase, 1:solver.m)
    fill!(view(qbase, (solver.m+1):length(qbase)), zero(T))
    solver.dely .= ws.scale .* (R \ qbase[1:solver.m])
    CUDA.cuSOLVER.ormqr!('L', 'N', F.factors, F.τ, qbase)
    ws.base .+= qbase
    offset = 0
    for (i, b) in enumerate(solver.blocks)
        G = b.work.dir.G
        b.buf2 .= reshape(view(ws.base, offset .+ (1:(b.n^2))), b.n, b.n)
        LA.mul!(b.buf, G, b.buf2)
        LA.mul!(b.work.delX, b.buf, G')
        MadSDP._symmetrize!(b.work.delX)
        copyto!(b.work.delS, b.Rd)
        LRO.jprod!(
            solver.model,
            solver.dely,
            b.work.delS,
            LRO.MatrixIndex(i),
            true,
        )
        offset += b.n^2
    end
    return
end

end
