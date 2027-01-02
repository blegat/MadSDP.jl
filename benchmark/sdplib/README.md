# SDPLIB benchmark

Tracks the results of several option sets of MadSDP on
[SDPLIB](https://github.com/vsdp/SDPLIB) to catch regressions and to choose the
default options.

* `models.jl`: the problems as JuMP models. The SDPA files hide some of the
  structure, e.g., low-rank matrices, some have redundant constraints and some have
  no strictly feasible solution. This benchmark is about
  well-written models so these are remodelled with
  [LowRankOpt](https://github.com/blegat/LowRankOpt.jl).
* `options.jl`: the option sets. `mc_psd` is the algorithm of MCPSD: it is only run
  on max-cut and graph partitioning, for which a strictly feasible start is known.
* `results/`: one CSV file per option set, with the status, the residuals, the
  relative objective gap, the iterations and the time of each problem. All of them
  use the default tolerance.
* `problems.csv`: the size of the models and the published objective values.

```sh
# Run an option set, possibly only on some problems, and print what changed
julia --project=benchmark/sdplib benchmark/sdplib/run.jl default
julia --project=benchmark/sdplib benchmark/sdplib/run.jl default mcp124-1 gpp100
# Compare the option sets
julia --project=benchmark/sdplib benchmark/sdplib/best.jl
```

The time is the one of MadSDP only, with one BLAS thread: a facial reduction or a
presolve can be added as an MOI layer without being counted. The limit is 30
seconds per solve. `TOO_LARGE` means that the option set was not run because it
stores the coefficients of the blocks densely.

`INTERRUPTED` means that the computation of a step failed before reaching the
tolerance: see the residuals and the gap for the accuracy that was reached.

The reference of `qpG51` is 11818: the README of SDPLIB has 1.181e3, which misses a
digit.

Not included: `hinf*` (ill-posed), `infd*` and `infp*` (infeasible), `qap*` (need
a facial reduction), `maxG55` and `maxG60` (too large).
