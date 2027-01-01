# Normal equations of the PSD and nonnegative cones with the equality and
# second-order cone rows kept explicit:
#     [ H     C_eq  Bᵀ ] [Δy]
#     [ C_eqᵀ   0   0  ] [Δη]
#     [ B       0  -I  ] [ v]
# where `H` is the Schur complement of the PSD and nonnegative cones and `B`
# is given by `SOCRows`. The second-order cones always use their NT scaling.

needs_schur_buffer(::AugmentedKKT) = false
needs_dense_columns(::AugmentedKKT) = true
function check_schur(::AugmentedKKT, ::AbstractAlgorithm)
    return throw(ArgumentError("AugmentedKKT requires PrimalDual."))
end
check_schur(::AugmentedKKT, ::PrimalDual) = nothing

struct AugmentedKKTWorkspace{T,S}
    system::S
    soc::Vector{SOCRows{T}}
    # Positions of the lower triangle of `Aᵀ E(A)` of each PSD block
    psd_positions::Vector{Matrix{Int}}
    # `E(A)` and `Aᵀ E(A)` of each PSD block
    scaled::Vector{Matrix{T}}
    products::Vector{Matrix{T}}
    # Positions of `C_lin[:, k] C_lin[:, k]ᵀ` for each nonzero pair of `C_lin`
    scalar_positions::Vector{Int}
    equality_positions::Vector{Int}     # one per nonzero of `C_eq`
end

function _scalar_pairs(C)
    return (
        (k, p, q) for k in axes(C, 2) for q in SparseArrays.nzrange(C, k) for
        p in q:last(SparseArrays.nzrange(C, k))
    )
end

function schur_workspace(
    component::AugmentedKKT,
    ::Type{T},
    m,
    workspace::LRO.ModelWorkspace,
) where {T}
    model = workspace.model
    C, E = model.C_lin, model.C_eq
    rows, cols = Int[], Int[]
    for i in LRO.matrix_indices(model)
        columns = LRO.dense_columns(workspace, i).columns
        for c in columns, r in columns
            push!(rows, r)
            push!(cols, c)
        end
    end
    for (_, p, q) in _scalar_pairs(C)
        push!(rows, C.rowval[p])
        push!(cols, C.rowval[q])
    end
    for k in axes(E, 2), p in SparseArrays.nzrange(E, k)
        push!(rows, m + k)
        push!(cols, E.rowval[p])
    end
    offset = m + size(E, 2)
    soc = soc_rows!(rows, cols, offset, model)
    # `SparseKKTSystem` only stores the lower triangle.
    lower = rows .>= cols
    system = SparseKKTSystem{T}(
        rows[lower],
        cols[lower],
        offset + sum(c -> size(c.A, 1), soc; init = 0),
        m,
        m + size(E, 2),
        something(component.regularization, sqrt(eps(T))),
        something(component.hessian_regularization, eps(T)),
        component.linear_solver,
        component.options,
    )
    foreach(cone -> set_positions!(cone, system), soc)
    J = [LRO.dense_columns(workspace, i) for i in LRO.matrix_indices(model)]
    return AugmentedKKTWorkspace(
        system,
        soc,
        Matrix{Int}[
            [position(system, i, j) for i in J.columns, j in J.columns] for
            J in J
        ],
        [similar(J.A) for J in J],
        [zeros(T, length(J.columns), length(J.columns)) for J in J],
        [
            position(system, C.rowval[p], C.rowval[q]) for
            (_, p, q) in _scalar_pairs(C)
        ],
        [
            position(system, m + k, E.rowval[p]) for k in axes(E, 2) for
            p in SparseArrays.nzrange(E, k)
        ],
    )
end

function factorize_schur!(
    ws::AugmentedKKTWorkspace{T},
    solver::MadSDPSolver,
) where {T}
    K = ws.system.matrix
    fill!(K.nzval, zero(T))
    for (i, b) in enumerate(solver.blocks)
        J = LRO.dense_columns(solver.workspace, LRO.MatrixIndex(i))
        EA, H = ws.scaled[i], ws.products[i]
        for k in eachindex(J.columns)
            apply_E!(
                reshape(view(EA, :, k), b.n, b.n),
                b.work.dir,
                b,
                reshape(view(J.A, :, k), b.n, b.n),
            )
        end
        LinearAlgebra.mul!(H, J.A', EA)
        positions = ws.psd_positions[i]
        for c in axes(H, 2), r in c:size(H, 1)
            K.nzval[positions[r, c]] += H[r, c]
        end
    end
    for (cone, b) in zip(ws.soc, solver.soc)
        _assemble!(ws.system, cone, b)
    end
    C = solver.workspace.model.C_lin
    for ((k, p, q), index) in zip(_scalar_pairs(C), ws.scalar_positions)
        weight = solver.x[k] * solver.zinv[k]
        K.nzval[index] += weight * C.nzval[p] * C.nzval[q]
    end
    E = solver.workspace.model.C_eq
    for (p, index) in enumerate(ws.equality_positions)
        K.nzval[index] = -E.nzval[p]
    end
    equilibrate!(ws.system)
    return factorize!(ws.system, solver.opt)
end

function solve_directions!(
    ws::AugmentedKKTWorkspace,
    solver::MadSDPSolver{T},
    mu::T,
    corrected::Bool,
) where {T}
    rhs, m, eq = ws.system.rhs, solver.m, solver.equality
    rhs!(view(rhs, 1:m), solver, mu, corrected)
    rhs[m .+ eachindex(eq.residual)] .= .-eq.residual
    for (cone, b) in zip(ws.soc, solver.soc)
        _rhs!(rhs, cone, b, mu, corrected)
    end
    solve!(ws.system, solver.opt)
    solver.dely .= view(rhs, 1:m)
    eq.delta_eta .= view(rhs, m .+ eachindex(eq.delta_eta))
    directions!(solver, solver.dely, mu, corrected)
    for (i, (cone, b)) in enumerate(zip(ws.soc, solver.soc))
        _recover!(cone, b, i, solver, rhs)
    end
    return
end
