# Benchmarks

* [`sdplib`](sdplib/README.md): several option sets on SDPLIB.
* `maxcut.jl`: comparison with MCPSD on random max-cut instances.

## Guidelines

- Treat SDPLIB files as a source of problem data. When an SDPA encoding
  hides structure, write an equivalent JuMP model in a `.jl` file. For
  example, represent scalar nonnegativity directly instead of embedding
  it in a diagonal PSD block.
- Time MadSDP on the prepared model. Exclude model construction, facial
  reduction, presolve and other upstream transformations from solver time.
- Compare configurations at the same target accuracy. Record the formulation,
  options, status, residuals, objective gap, iterations and solve time per
  problem. Keep the best known settings with the benchmark or tutorial.
  Use these results to spot regressions and, later, to evaluate defaults.
