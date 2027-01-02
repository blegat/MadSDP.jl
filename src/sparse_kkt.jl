# Sparse symmetric quasi-definite KKT systems of `RootKKT` and `AugmentedKKT`,
# factorized with a MadNLP linear solver. The first `npositive` rows are the
# free variables with a positive semidefinite diagonal block; the other rows
# have a negative semidefinite one. Only the lower triangle is stored. The
# first rows, the free variables and the equalities, have a diagonal block that
# may be singular so they are regularized.
mutable struct SparseKKTSystem{T,LS}
    matrix::SparseArrays.SparseMatrixCSC{T,Int32}
    # Same pattern as `matrix`, with the index of each entry in `matrix.nzval`
    positions::SparseArrays.SparseMatrixCSC{Int,Int32}
    diagonal::Vector{Int}
    npositive::Int
    linear_solver::LS
    rhs::Vector{T}
    scale::Vector{T}
    saved_rhs::Vector{T}
    refinement::Vector{T}
    trial::Vector{T}
    initial_regularization::T           # of the rows with a zero diagonal
    hessian_regularization::T           # of the rows with a nonzero one
    regularization::Vector{T}           # of the last factorization
end

# `rows[k] ≥ cols[k]` are the structural nonzeros below the diagonal; the
# diagonal is always part of the pattern.
function SparseKKTSystem{T}(
    rows::Vector{Int},
    cols::Vector{Int},
    n::Integer,
    npositive::Integer,
    nregularized::Integer,
    regularization::Real,
    hessian_regularization::Real,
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
    opt = MadNLP.default_options(linear_solver)
    ignored = MadNLP.set_options!(opt, pairs(options))
    if !isempty(ignored)
        MadNLP.print_ignored_options(MadNLP.MadNLPLogger(), ignored)
    end
    vector() = zeros(T, n)
    return SparseKKTSystem(
        matrix,
        positions,
        diagonal,
        Int(npositive),
        MadNLP.create_linear_solver(linear_solver, matrix; opt),
        vector(),
        ones(T, n),
        vector(),
        vector(),
        vector(),
        T(regularization),
        T(hessian_regularization),
        zeros(T, nregularized),
    )
end

# Index in `matrix.nzval` of the entry `(i, j)`, or 0 if it is not stored.
position(sys::SparseKKTSystem, i, j) = sys.positions[max(i, j), min(i, j)]

# Symmetric scaling `D K D` by Ruiz's algorithm: every row is repeatedly divided
# by the square root of its largest entry so that these all converge to one. It
# stops once they are between 1/2 and 2 since only their order of magnitude
# matters for the regularization of `factorize!` to be small compared to them.
# The matrix is only scaled at the end so that each iteration reads it once.
function equilibrate!(sys::SparseKKTSystem{T}; iterations = 10) where {T}
    K, scale, largest = sys.matrix, sys.scale, sys.trial
    rows, values = SparseArrays.rowvals(K), SparseArrays.nonzeros(K)
    fill!(scale, one(T))
    for _ in 1:iterations
        fill!(largest, zero(T))
        @inbounds for j in axes(K, 2)
            column = zero(T)
            for p in SparseArrays.nzrange(K, j)
                i = rows[p]
                value = abs(values[p]) * scale[i] * scale[j]
                largest[i] = max(largest[i], value)
                column = max(column, value)
            end
            largest[j] = max(largest[j], column)
        end
        if all(x -> iszero(x) || one(T) / 2 <= x <= 2, largest)
            break
        end
        for i in eachindex(scale, largest)
            if !iszero(largest[i])
                scale[i] /= sqrt(largest[i])
            end
        end
    end
    @inbounds for j in axes(K, 2), p in SparseArrays.nzrange(K, j)
        values[p] *= scale[rows[p]] * scale[j]
    end
    return
end

# Factorizes with an increasing regularization until the factorization succeeds
# with the inertia of a quasi-definite matrix. The first one is given by the
# options of the component. It should be large enough for the matrix not to be
# singular since linear solvers may not detect it but small enough for the
# iterative refinement of `solve!` to correct its effect. Only the rows with a
# nonzero diagonal can have small eigenvalues that the regularization would hide.
function factorize!(sys::SparseKKTSystem{T}, opt::MadSDPOptions) where {T}
    fill!(sys.regularization, zero(T))
    n, npositive = length(sys.diagonal), sys.npositive
    for attempt in 1:(opt.max_schur_reg)
        for (i, old) in enumerate(sys.regularization)
            new = if attempt > 1
                max(eps(T), 10old)
            elseif iszero(sys.matrix.nzval[sys.diagonal[i]])
                sys.initial_regularization
            else
                sys.hessian_regularization
            end
            sys.matrix.nzval[sys.diagonal[i]] +=
                (i <= npositive ? 1 : -1) * (new - old)
            sys.regularization[i] = new
        end
        MadNLP.factorize!(sys.linear_solver)
        if MadNLP.is_factorized(sys.linear_solver) && (
            !MadNLP.is_inertia(sys.linear_solver) ||
            MadNLP.inertia(sys.linear_solver) == (npositive, 0, n - npositive)
        )
            return true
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
    for (i, regularization) in enumerate(sys.regularization)
        sys.refinement[i] +=
            (i <= sys.npositive ? 1 : -1) * regularization * x[i]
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
