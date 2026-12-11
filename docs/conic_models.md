# Conic model interface

`LowRankOpt.Model` uses ordinary free scalar decision variables. Its
NLPModels constraint outputs contain nonnegative rows, equality rows,
SOC vectors, and full column-major PSD matrices, in that order.

With JuMP, `RootKKT`, `AugmentedKKT`, and `SparseKKT` accept vector
affine functions in `MOI.Zeros`. MOI vectorizes scalar equalities first.
All equality rows enter the same KKT block with one free multiplier per row.
`DenseCholesky` declines `MOI.Zeros`. A direct `LowRankOpt.Model` with
equality rows requires a KKT component that accepts them. In JuMP, use
`JuMP.print_active_bridges(model)` to inspect MOI’s reformulations.
MadSDP selects the KKT component from `schur`, `algorithm`, and `direction`
before MOI queries `LowRankOpt.support_cone`. The `DualCentering` algorithm
requires PSD blocks and opts out of nonnegative and equality rows.

MadSDP keeps equality multipliers outside the barrier calculation. The
default NT method uses `RootKKT()`: a sparse augmented system containing
scaled cone directions and equality rows. It avoids normal equations and
recovers the cone directions directly. `AugmentedKKT()` assembles the
weighted Schur block instead and also supports HKM directions. Both reuse
MadNLP's sparse UMFPACK solver and bound initialization routine. KKT
regularization is applied when a root system is singular; iterative
refinement checks equations in their original units.

All components retain the original `LowRankOpt.Model`. A separate
`LowRankOpt.ModelWorkspace` caches constraint coefficients and numerical
buffers. Its Jacobian products map free-variable directions to constraint
outputs; transpose products map cone multipliers back to free variables.
The native derivative of `C - sum(A[j] * y[j])` is `-A`.

## Native SOC blocks

`RootKKT()` and `SparseKKT()` handle Lorentz cones directly with NT
scaling, Lorentz Jordan products, and analytic boundary steps. The SOC
barrier degree is one with the Euclidean pairing. MOI can bridge a rotated
cone to a standard Lorentz cone and map its dual back.

For primal-dual solves with `DenseCholesky()`, `MadNLPSchur()`,
`QRSchur()`, or `AugmentedKKT()`, JuMP can bridge an SOC to PSD before
MadSDP receives the model. Use `JuMP.print_active_bridges(model)` to
inspect the reformulation.

`DualCentering()` accepts only PSD blocks. MOI’s default rotated-SOC-to-PSD
bridge requires support for nonnegative constraints to handle dimension two.
For this configuration, register the direct SOC-to-PSD bridge in JuMP
before adding the constraint.

```julia
JuMP.add_bridge(model, MOI.Bridges.Constraint.SOCtoPSDBridge)
```
