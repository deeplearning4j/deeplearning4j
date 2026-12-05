# ADR 0157: Delegation completions and parity bound classes

## Status

**Amended (2026-11-25, user ruling):** the pre-call softmax domain admission `delegationDomainRejection` is removed from
`DelegationCompletion.h/.cpp` and `DelegationBackend.cpp`. A vendor softmax runs on every row; its difference from the
central softmax policy on non-finite or underflowing rows is a parity tolerance, never a decline. The completion registry
(constant-output fill) is unchanged.

Implemented (`libnd4j/include/graph/kernelspec/DelegationCompletion.h`, `impl/DelegationCompletion.cpp`) and amended by
ADR-0184 (user ruling, 2026-11-18). The amendment withdrew the parity bound classes and the row-softmax and
batchnorm-moment-gradient completions; this document records the registry as it is.

- A delegation backend is the vendor's op list plus the translation of an op call to the vendor call. A vendor result is
  never repaired by native code: an op whose vendor result needs a native fix-up is not on that vendor's list, and a call
  whose operands the vendor cannot reproduce declines before the vendor runs.
- Parity is bit-exact. The only tolerances a parity test may use are the two declared centrally:
  `TranscendentalUlpBounds.h` for a transcendental a vendor evaluates with its own library, and
  `MatmulContractionBound` for a vendor GEMM's own K order. ADR-0184 decision 5 names these special cases and states how
  a vendor contraction's bound is declared: the translation sets the accumulator and strict-accumulation knobs the
  vendor exposes, and the ULP that remains is a central per-(lane, dtype) declaration. No per-op or per-attribute bound
  class exists.

Extends ADR-0155 (Derived registration for delegation backends) Section 9 and ADR-0158 (NORM region for delegation
backends), whose resolved-call attributes `constant_outputs` and `softmax_policy` select the two mechanisms below.

## Context

A central region can define a result that no vendor primitive computes or reproduces:

- batchnorm_bp's `dLdMean` and `dLdVariance` are the constant zero (`NormContract.h`: scratch storage during the native
  computation, never real gradients). The region still declares them as outputs of the resolved call, and an eager
  helper replaces the whole op, so every declared output must be written.
- The softmax row policy is the bounded exponential: a row holding a non-finite element, or a finite one whose shift
  from the row maximum falls below `sd_exp`'s domain edge, is where a conventional vendor softmax differs from the
  policy (`SoftmaxNumerics.h`, `rowHasBoundedExponential`).

Stating each answer once, centrally, instead of inside the file of every vendor that needs it, is what derived
registration exists for (ADR-0155).

## Decision

### One generic registry keyed by attribute name

`DelegationCompletion.h` is generic over `ResolvedProgramCall` / `ProgramAttribute` and depends on no region header.
Each entry names a resolved-call attribute (matched on presence alone, or on a TEXT value) and a
`DelegationCompletionFn`, which returns an empty string on success and otherwise why the completion itself failed. A
registered completion that cannot run is a defect, never a silent skip.

### Constant outputs: the one completion

`completeConstantOutputs` reacts to the `constant_outputs` attribute NORM/1 projects (`NormRegion.cpp`: the member-local
ordinals of the constant-zero parameter gradients, which stay in the call's output list). It zero-fills each named
output after the vendor call returned `Status::OK`. It reads no vendor result and rewrites none.
`DerivedDelegationHelper.cpp` (`executeWithCompletions`) runs `applyDelegationCompletions` once per call, after
`executeMappedCall` returned OK, and throws when a completion fails.

### Softmax row policy: a pre-call admission

`delegationDomainRejection` is read by the delegation backend's `capabilityRejection` (`DelegationBackend.cpp`), after the
vendor's own `capability` and before the vendor runs. For a call whose `softmax_policy` is `kRowSoftmaxBoundedPolicy` or
`kLogSoftmaxBoundedPolicy` it scans the input rows along the call's single axis, in parallel across TADs, and declines
the whole call when any row holds a non-finite element or a shift below `sd_exp`'s domain edge; the native op then
computes the call. It also declines when the call has more than one axis, no input, a storage type without a native
float instantiation, or an operand that cannot be read without a device synchronization. It reads host values only and
never synchronizes. A call whose attributes name no checked policy returns an empty string.

### Numerics

Neither mechanism decides whether an approximation is permitted. That stays `ProgramApiMapping::approximateTranscendental`
(`NumericsPermission.h`), read once at resolution, together with the bounded-numerics admission of ADR-0141
(`transcendentalDeviationRejection(kernel, declaredUlpBound, narrowStorage)`).

**Vendor transcendental evaluators (amended 2026-11-25).** An approximate eager mapping also names who evaluates its
transcendental leaves (`ProgramApiMapping::transcendentalEvaluator`, `TranscendentalUlpBounds.h`). The row's
`COVERAGE_DELEGATION_ULP` is that evaluator's declared per-leaf bounds scaled by the row's output sensitivity
(`delegationVendorUlpBound`), not the shared compositions' `exprCompositionApproximateUlpBound`: a vendor runs none of
those compositions. oneDNN's activation and activation-gradient rows name `ONEDNN_ELTWISE` (exp, log, log1p, tanh from
its JIT injector, and elu's `exp(x) - 1`). Each such row prints `COVERAGE_DELEGATION_TRANSCENDENTAL_EVALUATOR <device> <row> <evaluator>`, and
each figure prints a `TRANSCENDENTAL_ULP` line with its source token, so every vendor allowance stays an inventoried gap,
not an absorbed one. The known gaps:

- oneDNN exp, `onednn-3.8.1-exp-ln2f-reduction`: the range reduction uses one float `ln2f`, so the error grows with
  `n = round(x / ln2)`: up to 4.09 ULP for `n <= 128`, declared 2 + 4 ULP against native's correctly rounded `expf`.
  Measured 3 ULP at x = 87. A two-constant (hi + lo) `ln2` reduction closes it.
- oneDNN tanh, log, log1p: the policy default (2 ULP); tanh measured 1 ULP. A measured figure replaces the default.
- Leaves behind a hard boundary of the sensitivity walk (the softplus inside mish's tanh, the exp inside log_sigmoid's
  log1p) are not counted, and `1 + tanh` in the tanh GELU cancels for negative x beyond unit gain. The bound
  under-counts there, so a vendor miss fails the comparison instead of being admitted.
- oneDNN elu, `onednn-3.8.1-elu-exp-minus-one-below-minus-one`: `exp(x) - 1` cancels near zero where native calls
  `expm1`, so no flat ULP bound holds on all of x < 0. The eager ELU row keeps the vendor's value only on x <= -1, where
  `exp(x) < 1/2` makes exp's figure at most half as many ULP of the result: `EXPM1` is declared (2 + 4) / 2 + 0.5 =
  3.5 ULP there. `onednnPrimitives.cpp` `eluFixup` recomputes natively every x in (-1, 0), both zeros, the subnormals
  and NaN, and `eluBpFixup` the gradient's zero tie (the vendor's `s > 0` against native's `x >= 0`). Measured 1 ULP at
  x = -1 and 2 ULP at x = -0.5 (inside the recomputed band). A vendor `expm1` closes it.
- cuDNN and MIOpen (amended 2026-11-25): every approximate cuDNN / MIOpen row (activations and their gradients,
  softmax / log_softmax, MIOpen's log_softmax backward, LRN, cuDNN's recurrence gates) evaluates its leaves with the
  vendor's own kernels and names `CUDNN` / `MIOPEN`. Until then they named no evaluator, so the census stated the
  shared compositions' figure for kernels that never run them. Neither declares a bound. MIOpen follows the user's
  ACL ruling (no ROCm runner: delegated, `COVERAGE_DELEGATION_UNTESTED`). cuDNN is UNTESTED only until its measurement
  test on the CUDA host states a figure, which then becomes its declared bound, measured and not guessed.

## Consequences

- A hybrid vendor correction does not exist in the lane: a vendor either computes an op exactly or the op is not on its
  list. A new region that needs a constant output or a domain check adds a registry entry or a policy case here, not a
  per-vendor fix-up.
- The registry is a flat table scanned linearly per call; it has one entry, so the scan costs nothing on the decode path.
- The row scan of `delegationDomainRejection` is O(elements) per softmax call of that policy: the price of declining
  before the vendor instead of repairing after it.
