# The SDPLIB problems as JuMP models. The families for which the SDPA file hides
# the structure of the problem are modelled from its data, exposing the structure
# with `LowRankOpt`. The other ones are read as they are.
#
# This is about the performance of MadSDP on well-written models. A problem
# needing a reformulation should be reformulated here or by an MOI layer, whose
# time is not counted, see `run.jl`.

import Downloads
import JuMP
import LinearAlgebra
import LowRankOpt as LRO
import MathOptInterface as MOI

const URL = "https://raw.githubusercontent.com/vsdp/SDPLIB/master/data"

function sdpa_file(name)
    path = joinpath(@__DIR__, "data", "$name.dat-s")
    if !isfile(path)
        mkpath(dirname(path))
        Downloads.download("$URL/$name.dat-s", path)
    end
    return path
end

# The matrix `F₀` of an SDPA file with a single block.
function constant_matrix(name)
    lines = filter(line -> !(line[1] in "\"*"), readlines(sdpa_file(name)))
    n = parse(Int, match(r"\d+", lines[3]).match)
    C = zeros(n, n)
    for line in lines[5:end]
        entry = split(line)
        if length(entry) == 5 && entry[1] == "0"
            i, j = parse.(Int, entry[3:4])
            C[i, j] = C[j, i] = parse(Float64, entry[5])
        end
    end
    return C
end

# `∑ y[i] * factors[i] * factors[i]' - C ⪰ 0`
function rank_one_lmi(model, y, factors, C)
    n = LinearAlgebra.checksquare(C)
    set = LRO.LinearCombinationInSet{LRO.WITH_SET}(
        MOI.PositiveSemidefiniteConeTriangle(n),
        LRO.TriangleVectorization.(
            LRO.positive_semidefinite_factorization.(factors),
        ),
    )
    constant = [-C[i, j] for j in 1:n for i in 1:j]
    return JuMP.@constraint(model, JuMP.AffExpr[y; constant] in set)
end

one_hots(n) = [LRO.one_hot(Float64, i, n) for i in 1:n]

# Max-cut: `max ⟨C, X⟩ s.t. diag(X) = 1, X ⪰ 0`. An isolated vertex `i`
# contributes the constant `C[i, i]`.
function maxcut(name)
    C = constant_matrix(name)
    n = size(C, 1)
    connected = [any(j -> j != i && !iszero(C[i, j]), 1:n) for i in 1:n]
    isolated = sum(C[i, i] for i in 1:n if !connected[i]; init = 0.0)
    C = C[connected, connected]
    model = JuMP.Model()
    JuMP.@variable(model, y[1:size(C, 1)])
    JuMP.@objective(model, Min, sum(y) + isolated)
    rank_one_lmi(model, y, one_hots(length(y)), C)
    return model
end

# Box-constrained quadratic problem: the second half of the PSD block of the
# SDPA file is diagonal, these are lower bounds.
function box_qp(name)
    C = constant_matrix(name)
    n = size(C, 1) ÷ 2
    model = JuMP.Model()
    JuMP.@variable(model, y[1:n])
    JuMP.@objective(model, Min, sum(y))
    JuMP.@constraint(model, [i in 1:n], y[i] >= C[n+i, n+i])
    rank_one_lmi(model, y, one_hots(n), C[1:n, 1:n])
    return model
end

# Graph partitioning: `max ⟨C, X⟩ s.t. diag(X) = 1, ⟨e * e', X⟩ = 0, X ⪰ 0`.
# No `X ≻ 0` is feasible but `X = N * Z * N'` with `Z ≻ 0` is, where the columns
# `N[:, i] = e_i - e_n` for `i < n` span the orthogonal complement of `e`. Then
# `X[i, i] = Z[i, i]` for `i < n` and `X[n, n] = ⟨e * e', Z⟩`.
function graph_partitioning(name)
    return graph_partitioning(constant_matrix(name))
end

function graph_partitioning(C::Matrix)
    n = size(C, 1)
    reduced =
        [C[i, j] - C[i, n] - C[n, j] + C[n, n] for i in 1:(n-1), j in 1:(n-1)]
    model = JuMP.Model()
    JuMP.@variable(model, y[1:n])
    JuMP.@objective(model, Min, sum(y))
    rank_one_lmi(model, y, [one_hots(n - 1); [ones(n - 1)]], reduced)
    return model
end

# Graph partitioning where the SDPA file has a penalty on `⟨e * e', X⟩` instead of
# a constraint, with an additional row in the PSD block for the bound on its
# multiplier. The solution of the penalized problem satisfies the constraint.
function equipartition(name)
    C = constant_matrix(name)
    return graph_partitioning(C[1:(end-1), 1:(end-1)])
end

const FAMILIES = [
    "mcp" => maxcut,
    "maxG" => maxcut,
    "qpG" => box_qp,
    "equalG" => equipartition,
    "gpp" => graph_partitioning,
]

function build(name)
    for (prefix, model) in FAMILIES
        if startswith(name, prefix)
            return model(name)
        end
    end
    return JuMP.read_from_file(sdpa_file(name))
end
