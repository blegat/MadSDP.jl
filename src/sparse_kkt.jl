# Sparse symmetric quasi-definite KKT systems of `RootKKT` and `AugmentedKKT`,
# factorized with a MadNLP linear solver. The first `npositive` rows are the
# free variables with a positive semidefinite diagonal block; the other rows
# have a negative semidefinite one. Only the lower triangle is stored. The
# first `nregularized` rows, the free variables and the equalities, have a
# diagonal block that may be singular: they are regularized if the
# factorization fails.
mutable struct SparseKKTSystem{T,LS}
    matrix::SparseArrays.SparseMatrixCSC{T,Int32}
    # Same pattern as `matrix`, with the index of each entry in `matrix.nzval`
    positions::SparseArrays.SparseMatrixCSC{Int,Int32}
    diagonal::Vector{Int}
    npositive::Int
    nregularized::Int
    linear_solver::LS
    rhs::Vector{T}
    scale::Vector{T}
    level::Vector{Int}
    saved_rhs::Vector{T}
    refinement::Vector{T}
    trial::Vector{T}
    regularization::T
end

# `rows[k] ≥ cols[k]` are the structural nonzeros below the diagonal; the
# diagonal is always part of the pattern.
function SparseKKTSystem{T}(
    rows::Vector{Int},
    cols::Vector{Int},
    n::Integer,
    npositive::Integer,
    nregularized::Integer,
    linear_solver::Type,
    options::NamedTuple,
) where {T}
    I = Int32[rows; 1:n]
    J = Int32[cols; 1:n]
    matrix = SparseArrays.sparse(I, J, ones(T, length(I)), n, n)
    positions = SparseArrays.SparseMatrixCSC(
        n,
        n,
        matrix.colptr,
        matrix.rowval,
        collect(1:SparseArrays.nnz(matrix)),
    )
    diagonal = [positions[i, i] for i in 1:n]
    # MadNLP's constructors may factorize the matrix: a signed identity
    # preserves the pattern and is nonsingular.
    fill!(matrix.nzval, zero(T))
    for i in 1:n
        matrix.nzval[diagonal[i]] = i <= npositive ? one(T) : -one(T)
    end
    vector() = zeros(T, n)
    return SparseKKTSystem(
        matrix,
        positions,
        diagonal,
        Int(npositive),
        Int(nregularized),
        _linear_solver(linear_solver, matrix; options...),
        vector(),
        ones(T, n),
        zeros(Int, n),
        vector(),
        vector(),
        vector(),
        zero(T),
    )
end

# Index in `matrix.nzval` of the entry `(i, j)`, or 0 if it is not stored.
position(sys::SparseKKTSystem, i, j) = sys.positions[max(i, j), min(i, j)]

# Symmetric scaling `D K D`. A row with a nonzero diagonal gets `1/√|Kᵢᵢ|`.
# A row with a zero diagonal gets the inverse norm of its scaled entries in
# rows that were scaled in earlier passes: in `RootKKT`, the free variables
# from the cone rows and then the equalities from the free variables.
function equilibrate!(sys::SparseKKTSystem{T}) where {T}
    K, scale, level, sums = sys.matrix, sys.scale, sys.level, sys.trial
    fill!(level, 0)
    for i in eachindex(scale)
        d = K.nzval[sys.diagonal[i]]
        if !iszero(d)
            scale[i] = inv(sqrt(abs(d)))
            level[i] = 1
        end
    end
    for pass in 2:3
        fill!(sums, zero(T))
        for j in axes(K, 2), p in SparseArrays.nzrange(K, j)
            i = K.rowval[p]
            if level[j] == 0 && 0 < level[i] < pass
                sums[j] += abs2(K.nzval[p] * scale[i])
            elseif level[i] == 0 && 0 < level[j] < pass
                sums[i] += abs2(K.nzval[p] * scale[j])
            end
        end
        for i in eachindex(scale)
            if level[i] == 0 && !iszero(sums[i])
                scale[i] = inv(sqrt(sums[i]))
                level[i] = pass
            end
        end
    end
    for i in eachindex(scale)
        if level[i] == 0
            scale[i] = one(T)
        end
    end
    for j in axes(K, 2), p in SparseArrays.nzrange(K, j)
        K.nzval[p] *= scale[K.rowval[p]] * scale[j]
    end
    return
end

# Factorizes with an increasing regularization of the `nregularized` rows until
# the factorization succeeds with the inertia of a quasi-definite matrix.
function factorize!(sys::SparseKKTSystem{T}, opt::MadSDPOptions) where {T}
    sys.regularization = zero(T)
    n, npositive = length(sys.diagonal), sys.npositive
    for _ in 1:(opt.max_schur_reg)
        if _factorize!(sys.linear_solver) && (
            !MadNLP.is_inertia(sys.linear_solver) ||
            MadNLP.inertia(sys.linear_solver) == (npositive, 0, n - npositive)
        )
            return true
        end
        old = sys.regularization
        sys.regularization =
            iszero(old) ? max(eps(T), opt.regularize_schur) : 10old
        for i in 1:sys.nregularized
            sys.matrix.nzval[sys.diagonal[i]] +=
                (i <= npositive ? 1 : -1) * (sys.regularization - old)
        end
    end
    return false
end

# Residual of the unregularized scaled system, measured in the original units.
function _residual!(sys::SparseKKTSystem, x)
    copyto!(sys.refinement, sys.saved_rhs)
    LinearAlgebra.mul!(
        sys.refinement,
        LinearAlgebra.Symmetric(sys.matrix, :L),
        x,
        -1,
        true,
    )
    for i in 1:sys.nregularized
        sys.refinement[i] +=
            (i <= sys.npositive ? 1 : -1) * sys.regularization * x[i]
    end
    return maximum(
        abs(sys.refinement[i] / sys.scale[i]) for i in eachindex(x);
        init = zero(eltype(x)),
    )
end

# Solves `K Δ = rhs` in place in `sys.rhs` with iterative refinement, which
# stops when the residual stagnates without accepting worse updates.
function solve!(sys::SparseKKTSystem{T}, opt::MadSDPOptions) where {T}
    sys.rhs .*= sys.scale
    copyto!(sys.saved_rhs, sys.rhs)
    MadNLP.solve_linear_system!(sys.linear_solver, sys.rhs)
    residual = _residual!(sys, sys.rhs)
    rhs_norm = maximum(
        abs(sys.saved_rhs[i] / sys.scale[i]) for i in eachindex(sys.rhs);
        init = zero(T),
    )
    tolerance = max(10eps(T), opt.tol * T(1e-3)) * max(one(T), rhs_norm)
    for _ in 1:5
        if residual <= tolerance
            break
        end
        MadNLP.solve_linear_system!(sys.linear_solver, sys.refinement)
        sys.trial .= sys.rhs .+ sys.refinement
        next = _residual!(sys, sys.trial)
        if next >= residual
            break
        end
        copyto!(sys.rhs, sys.trial)
        stagnated = next >= residual / 2
        residual = next
        if stagnated
            break
        end
    end
    sys.rhs .*= sys.scale
    return
end

# TODO: MadNLP has no uniform way to construct a linear solver with keyword
# options and to tell whether its factorization succeeded, so we handle each
# solver. Simplify once MadNLP provides one.
function _linear_solver(constructor::Type, matrix; options...)
    opt = MadNLP.default_options(constructor)
    for (key, value) in options
        setproperty!(opt, key, value)
    end
    return constructor(matrix; opt)
end

function _factorize!(linear_solver)
    try
        MadNLP.factorize!(linear_solver)
    catch err
        if err isa MadNLP.FactorizationException
            return false
        end
        rethrow()
    end
    return _factorization_succeeded(linear_solver)
end

_factorization_succeeded(::MadNLP.AbstractLinearSolver) = true
function _factorization_succeeded(solver::MadNLP.UmfpackSolver)
    return SparseArrays.UMFPACK.issuccess(solver.inner)
end
function _factorization_succeeded(solver::MadNLP.LDLSolver)
    return MadNLP.LDLF.factorized(solver.inner) && all(isfinite, solver.inner.d)
end
_factorization_succeeded(solver::MadNLP.MumpsSolver) = !solver.is_singular
