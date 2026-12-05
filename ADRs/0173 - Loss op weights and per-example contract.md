# ADR 0173: Loss op weights and per-example contract

## Status

Accepted (2026-11-12, working tree, not committed): implemented and measured on CPU and CUDA, nothing
pending. The weights contract, the types, the
pairwise loss and the Java second-order ops are built and measured on CPU (builds 34, 35 and 36):
`LossGradientContractRegressionTest` went from 86 errors to 9 on CPU build 36 and
`SecondOrderGradientTestLoss` stays 87 of 87. The whole decision, including the device-side mean
reductions, is built and passes on CPU build 38b: 243 of 243, 87 of 87 and the weighted-loss DSP
test 90 run, 0 failures, 30 skipped (CUDA_GRAPHS). On CUDA build 8 the weighted-loss test passes in
every mode, CUDA_GRAPHS included: 90 run, 0 failures, 0 errors (build 5: 29 failures, 3 errors), and
`LossGradientContractRegressionTest` (486) and `SecondOrderGradientTestLoss` (172) pass with no
failure or error.

## Context

Ten native ops share one weights contract: `mean_sqerr_loss`, `absolute_difference_loss`,
`cosine_distance_loss`, `hinge_loss`, `huber_loss`, `log_loss`, `log_poisson_loss`,
`mean_pairwssqerr_loss`, `sigm_cross_entropy_loss`, `softmax_cross_entropy_loss`, each with a `_grad`
op. Each computes a per-element or per-example loss `E`, multiplies it by `weights`, and reduces
(none, sum, mean by weight sum, mean by count of non-zero weights). The Java second-order ops
(`org.nd4j.linalg.api.ops.impl.loss.bp`) rebuild the same arithmetic as a graph.

`LossGradientContractRegressionTest` showed that the ten ops did not agree on what a weights array
may be, and three further defects:

- **One element, any rank.** Each op accepted a rank-0 weight, and otherwise required the weights to
  have the rank of the labels (or of the per-example loss). `shape::isScalar` is true for rank 0
  only, so `[1]` and `[1, 1]` weights against rank-3 data were rejected by all ten
  ("weights array should be scalar or have the same rank"), although a one-element array broadcasts
  to every shape and the Java side routinely passes `[1, 1]`.
- **Softmax denominator.** For "mean by non-zero weight count" a `[1]` weight against `N` losses is
  tiled to `N` elements before the count, and the count was then multiplied by `N` again: the loss
  was `N` times too small and the analytic gradient `N` times the numeric one.
- **Softmax operand types.** `softmax_cross_entropy_loss` cast the labels to the type of the
  weights and then multiplied them with terms held in the type of the logits; weights of another
  floating type failed in a same-type kernel, and the descriptor rejected integer weights. The other
  nine ops take weights of any type.
- **Softmax unreduced mode.** The forward op with reduction "none" required the weights to have the
  rank of the output and so rejected `[1]` and the per-example vector `[N]`; its reduced modes do
  not validate the rank and the gradient op accepts every shape that broadcasts to the loss.
- **Pairwise loss above rank 2.** `mean_pairwssqerr_loss` sums over every axis but the batch axis
  and took the number of elements per example from `sizeAt(1)`; the shape function of the unreduced
  mode dropped only the last axis; the Java second-order op summed axis 1 only. The three agree for
  rank-2 data. For `[2, 2, 3]` data the reduced modes used the wrong pair count and the unreduced
  mode failed ("bad length of new shape"). No compiled lane has a row for this op.
- **Shapes unknown while the graph is built.** `BaseLossBp` decided how to reshape the weights from
  `SDVariable.getShape()`, which is null for an op output, and threw for softmax predictions that
  are an op output.

## Decision

### Weights

A weights array is one of:

- one element, of any rank (`[]`, `[1]`, `[1, 1]`, ...): one weight shared by every loss;
- an array of the rank of the per-example loss that broadcasts to it;
- for `softmax_cross_entropy_loss` and its gradient, any array that broadcasts to the per-example
  loss (the shape of the logits without the class axis), in every reduction mode.

An op works on a one-element weight as a rank-0 scalar: `helpers::lossScalarWeights`
(`helpers/LossReduceFold.h`) returns the weights unchanged, or a new rank-0 array with the same value
when they hold one element at a higher rank. A gradient op then accumulates `dL/dweights` in a rank-0
array and assigns it to its output, which keeps the shape the weights were passed in.

A one-element weight stands for one copy per loss in both mean reductions: the weight sum is
`w * N` and the non-zero count is `N` when `w` is not zero. An op counts or sums either the single
element (times `N`) or the weights after tiling to the losses, never both.

### Types

The loss is held in the floating type of the predictions (logits). Labels and weights of another
type are converted to it before they meet the loss terms. Every op accepts weights of any type.

### mean_pairwssqerr_loss

The data is `[batch, d0, ..., dN]`. The loss of one example is the mean, over the unordered pairs
`i < j` of its `n = d0 * ... * dN` elements, of `((p_i - p_j) - (l_i - l_j))^2`, computed as
`(n * sum(d^2) - sum(d)^2) * 2 / (n * (n - 1))` with `d = p - l` and both sums over every axis but
the batch axis. The unreduced output and the per-example loss have shape `[batch, 1, ..., 1]`
(the rank of the data), which is what the op already produced for rank-2 data.

An example of one element (`n = 1`) has no pair: its loss and every derivative are 0, as TF's
`div_no_nan` gives. The pair scale is `2 / (n * (n - 1))` for `n > 1` and 0 otherwise, in the
forward op, the gradient op and the Java second-order op (`DivideNoNan`); before, the scale was +inf
and the loss and gradients were NaN. Rank-1 data has no example axis; the forward op returns 0 and
the gradient op now returns zero derivatives.

### Java second-order ops

Decisions that depend on a rank or a shape are graph operations (`rank`, `shape`, `size`, `range`,
`gather`, a reduction with its axes as a variable) whenever the static shape is unknown;
`BaseLossBp.weightsAtLossShape` and `MeanPairwiseSquaredErrorLossBp` follow this.

### Mean reductions on the device

The two mean reductions (by the weight sum, by the count of non-zero weights) compute their
denominator, the division, the scaling of the derivatives and `dL/dweights` on the device. A zero
denominator gives zero through `DivideNoNan`, which replaces the host branch on `sum == 0`. One
backend-neutral implementation serves every op: `helpers::lossMeanDenominator`,
`helpers::lossWeightedMean` (forward) and `helpers::lossMeanGradient` (the derivatives and
`dL/dweights`), declared in `helpers/LossReduceFold.h` and implemented in
`helpers/impl/LossMeanReduction.cpp`. The divisions run in `DataTypeUtils::accumulatorType` of the
loss type; the scale is converted to each derivative's type before the broadcast, because the
broadcast executor needs operands of the same type. `softmax_cross_entropy_loss` and
`mean_sqerr_loss` keep their own gradient arithmetic and take their denominator from
`lossMeanDenominator`.

## Measured

CPU build 35 (before): `LossGradientContractRegressionTest` 231 run, 86 errors (65 one-element
weights, 16 weight types, 2 pairwise rank 3 and 4, 2 softmax unreduced rank-1 weights, 1 OpenVINO
concat). CPU build 36 (weights contract, types, pairwise loss): 231 run, 0 failures, 9 errors:

- 8: `mean_pairwssqerr_loss` with DOUBLE or INT32 weights beside FLOAT data, four reductions. The
  op multiplies its FLOAT losses by the weights in their own type, which the broadcast executor
  rejects; unlike its siblings it never widens the weights to the loss type.
- 1: softmax with rank-1 logits that are an op output: the OpenVINO lane admits an INT64 `concat`
  that its CPU plugin cannot compile ("CPU plugin does not support i64 for use with oneDNN"). Owned
  by the OpenVINO lane.

`DspHostReadbackGapContractTest#testWeightedLossMatchesSlotBySlotEveryStep` on CUDA build 5: 90
run, 29 failures, 3 errors. Every failure is a mean reduction of `absolute_difference`,
`cosine_distance`, `hinge`, `huber`, `log`, `log_poisson`, `mean_pairwssqerr` or
`sigm_cross_entropy`; from step 2 on the loss is 0. These ops read the weight sum, the non-zero
count and the loss sum on the host (`e<double>(0)`); inside a capture the host copy is stale, the
`sum == 0` branch is recorded and every replay returns 0. In CUDA_GRAPHS mode all eight fail; in
AUTO and TRITON the four with a KernelSpec row (`absolute_difference`, `hinge`, `huber`, `log`).
`mean_sqerr_loss` and `softmax_cross_entropy_loss`, which already divide on the device, pass in every
mode, as does the sum reduction of all ten. On CPU build 35 the test passes (90 run, 0 failures,
30 skipped: CUDA_GRAPHS needs the CUDA backend).

CPU build 38b (everything in this ADR: device-side means, pairwise weight widening, one-element pair
scale; head `ec04a748-b38`, nd4j-native):

- `LossGradientContractRegressionTest`: 243 run, 0 failures, 0 errors (231 plus the 12 one-element
  pairwise cases). The 8 pairwise type errors are gone; the OpenVINO `concat` error is gone with
  the OpenVINO lane fix in the same build.
- `SecondOrderGradientTestLoss`: 87 run, 0 failures, 0 errors.
- `DspHostReadbackGapContractTest#testWeightedLossMatchesSlotBySlotEveryStep`: 90 run, 0 failures,
  0 errors, 30 skipped (CUDA_GRAPHS needs the CUDA backend).

CUDA build 8 (the same native change; head `d289aa8a`, nd4j-cuda-12.9):

- `DspHostReadbackGapContractTest#testWeightedLossMatchesSlotBySlotEveryStep`: 90 run, 0 failures,
  0 errors, 0 skipped. Every mean reduction of the eight ops that failed on build 5 now matches
  SLOT_BY_SLOT at every step under CUDA_GRAPHS, AUTO and TRITON.
- `LossGradientContractRegressionTest`: 486 run, 0 failures, 0 errors (the 243 cases once per
  backend entry the CUDA classpath provides).
- `SecondOrderGradientTestLoss`: 172 run, 0 failures, 0 errors.

## Consequences

- Inputs that were rejected are accepted; no accepted input changes its result, except
  `mean_pairwssqerr_loss` on data above rank 2 (reduced modes used the wrong pair count) and softmax
  "mean by non-zero weight count" with a `[1]` weight (`N` times too small).
- `LossReduceFold.h` changes: the twelve translation units that include it recompile.
- An op-output `softmax` prediction of rank 1 with a rank-0 weight builds an INT64 `concat`; the
  OpenVINO lane admits that signature and its CPU plugin cannot compile it. The lane is fixed
  separately.

## Tests

`LossGradientContractRegressionTest` (CPU; the same class runs on CUDA):

- one-element weights `[1]` and `[1, 1]` against the rank-0 weight, ten ops, four reductions: loss,
  prediction gradient, weight gradient and its shape;
- DOUBLE and INT32 weights against FLOAT weights beside FLOAT data, ten ops, four reductions;
- `mean_pairwssqerr_loss` against a brute-force sum over pairs at rank 2, 3 and 4, with first- and
  second-order gradient checks;
- `mean_pairwssqerr_loss` with one-element examples (`[3, 1]`, `[2, 1, 1]`) and rank-1 data, four
  reductions: loss, first-order and (rank 2 and above) second-order gradients are exactly 0;
- the softmax unreduced loss for eight weight forms against loss times example weight;
- softmax second-order checks with rank-1 logits as a variable and as an op output.

`SecondOrderGradientTestLoss` covers the second-order ops (87 cases, all passing on CPU builds 35
and 36).

`DspHostReadbackGapContractTest#testWeightedLossMatchesSlotBySlotEveryStep`: ten ops, three
reductions (sum and the two means), CUDA_GRAPHS, AUTO and TRITON; device-produced predictions and
weights that change every step (two to four zero weights); the loss and the chain behind it are
compared with SLOT_BY_SLOT execution at each of 12 steps.
