# Conic model interface

`LowRankOpt.Model` uses ordinary free scalar decision variables. Its
NLPModels constraint outputs contain nonnegative rows, equality rows,
SOC vectors, and full column-major PSD matrices, in that order.

With JuMP, `RootKKT` and `AugmentedKKT` accept vector
affine functions in `MOI.Zeros`. MOI vectorizes scalar equalities first.
All equality rows enter the same KKT block with one free multiplier per row.
`DenseCholesky` declines `MOI.Zeros`. A direct `LowRankOpt.Model` with
equality rows requires a KKT component that accepts them. In JuMP, use
`JuMP.print_active_bridges(model)` to inspect MOI’s reformulations.
MadSDP selects the KKT component from `schur`, `algorithm`, and `direction`
before MOI queries `LowRankOpt.support_cone`. The `DualCentering` algorithm
requires PSD blocks and opts out of nonnegative and equality rows.

MadSDP keeps equality multipliers outside the barrier calculation. The
default method uses `RootKKT()` with NT if the model has equality rows or
SOC blocks. Otherwise, it uses `DenseCholesky()` with HKM unless the
estimated cost of `RootKKT()` is less than half of it. `RootKKT()` solves a
sparse augmented system containing
scaled cone directions and equality rows. It avoids normal equations and
recovers the cone directions directly. `AugmentedKKT()` assembles the
weighted Schur block of the PSD and nonnegative cones instead and also
supports HKM directions. Both
factorize with a MadNLP linear solver, MUMPS by default, and share the
assembly, equilibration, regularization and iterative refinement of the
sparse system. The regularization grows until the factorization has the
inertia of a quasi-definite matrix; iterative refinement checks equations
in their original units. `RootKKT(cone_hessian = true)` uses the NT Hessian
of a PSD block instead of its square root when it has fewer structural
nonzeros, which keeps the sparsity of the constraint coefficients. Both
components use the square root form for the SOC blocks since the condition
number of their Hessian grows like `1/μ²`.

All components retain the original `LowRankOpt.Model`. A separate
`LowRankOpt.ModelWorkspace` caches constraint coefficients and numerical
buffers. The sparse KKT components store the PSD coefficients densely on
their nonzero columns and read them from the workspace. Its Jacobian products map free-variable directions to constraint
outputs; transpose products map cone multipliers back to free variables.
The native derivative of `C - sum(A[j] * y[j])` is `-A`.

## Native SOC blocks

`RootKKT()` and `AugmentedKKT()` handle Lorentz cones directly with the
same direction as the PSD blocks, Lorentz Jordan products, and analytic
boundary steps. As for PSD blocks, HKM requires `AugmentedKKT()`. The barrier of a SOC has degree two
whatever its dimension, like a `2 × 2` PSD block or two nonnegative scalars:
the central path has `dot(X, S) = 2μ` with the Euclidean pairing. Rotated
cones are not bridged: their iterates `(t, u, x)` remain in the coordinates of
the model since the rotation to a standard cone loses the small entries to
roundoff when `t` and `u` have different magnitudes.

For primal-dual solves with `DenseCholesky()`, `MadNLPSchur()`, or
`QRSchur()`, JuMP can bridge an SOC to PSD before MadSDP receives the
model. Use `JuMP.print_active_bridges(model)` to
inspect the reformulation.

`DualCentering()` accepts only PSD blocks. MOI’s default rotated-SOC-to-PSD
bridge requires support for nonnegative constraints to handle dimension two.
For this configuration, register the direct SOC-to-PSD bridge in JuMP
before adding the constraint.

```julia
JuMP.add_bridge(model, MOI.Bridges.Constraint.SOCtoPSDBridge)
```
