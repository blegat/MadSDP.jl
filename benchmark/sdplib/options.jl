# The option sets that are benchmarked. The results of `name` are in
# `results/name.csv`. Only add options here: the results of an option set are
# only comparable over time if its options do not change.

import LDLFactorizations
import MadNLP
import MadSDP

const OPTIONS = [
    # What users get without setting any option
    "default" => (;),
    "RootKKT" => (; schur = MadSDP.RootKKT()),
    "RootKKT-LDL" =>
        (; schur = MadSDP.RootKKT(linear_solver = MadNLP.LDLSolver)),
    "DenseCholesky" => (; schur = MadSDP.DenseCholesky()),
    "HKM-DenseCholesky" =>
        (; direction = MadSDP.HKM(), schur = MadSDP.DenseCholesky()),
]
