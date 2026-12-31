# Working on MadSDP

Read [Design and performance](README.md#design-and-performance) first.
MadSDP is a malleable SDP solver. Expect users to choose a formulation,
modeling layers and solver options for their problem.

**One well-formulated problem can justify a new solver option.** Look for
improvements in speed, accuracy or robustness that remain useful after
the model and the relevant modeling layers have done their part.

## Find the right layer

1. Use application knowledge in the model. For example, choose an appropriate
   SumOfSquares certificate or basis and fix duplicate constraints where they
   are generated.
2. Use MathOptInterface (MOI) layers for transformations such as facial
   reduction (`SumOfSquares.FacialReduction`) and presolve (`MathOptPresolve`).
   If a layer falls short, prefer improving it upstream.
3. Give MadSDP as much structure as possible through JuMP and MOI. Use
   LowRankOpt to pass structured matrices and check that bridges preserve
   them with `print_active_bridges(model)`.
4. For issues that remain in the interior-point algorithm or its linear
   algebra, try existing options, then extend the relevant component.
   Keep problem-specific choices in the calling code.

## Separate options from defaults

When adding an option, preserve the current behavior by default. Test the
option on the motivating problem, document when to use it and select it
explicitly in the benchmark or tutorial. That completes the task. Leave
the choice of a new default or an automatic selection rule for a separate
change. There is no need to run all of SDPLIB to justify an option.

For example, if AC-OPF benefits from choosing between `eps(T)` and
`sqrt(eps(T))` row by row in the KKT system, expose that regularization
rule and select it explicitly in the tutorial. Other problems can keep
using a uniform value. To measure the effect of native cone support,
hold the regularization rule fixed.

## Benchmark MadSDP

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
