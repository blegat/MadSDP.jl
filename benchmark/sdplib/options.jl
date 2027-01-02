# The option sets that are benchmarked. The results of `name` are in
# `results/name.csv`. Only add options here: the results of an option set are
# only comparable over time if its options do not change. An option set using the
# data of the problem is a function of the JuMP model returning `nothing` for the
# problems it does not apply to.

import LDLFactorizations
import MadNLP
import MadSDP

# The algorithm of `mc_psd`, which MCPSD hardcodes for max-cut, see
# `../maxcut.jl`. It needs a strictly feasible start, which is known for max-cut
# and graph partitioning.
function mc_psd(model)
    if !haskey(model.ext, :feasible_start)
        return nothing
    end
    return (;
        direction = MadSDP.HKM(),
        schur = MadSDP.DenseCholesky(),
        step = MadSDP.CholeskyBacktrack(),
        centering = MadSDP.AdaptiveMu(),
        initial_point = MadSDP.InitialPoint(model.ext[:feasible_start]...),
    )
end

const OPTIONS = [
    # What users get without setting any option
    "default" => (;),
    "RootKKT" => (; schur = MadSDP.RootKKT()),
    "RootKKT-LDL" =>
        (; schur = MadSDP.RootKKT(linear_solver = MadNLP.LDLSolver)),
    "DenseCholesky" => (; schur = MadSDP.DenseCholesky()),
    "HKM-DenseCholesky" =>
        (; direction = MadSDP.HKM(), schur = MadSDP.DenseCholesky()),
    "mc_psd" => mc_psd,
]
