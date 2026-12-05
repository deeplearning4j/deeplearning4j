/*
 * ******************************************************************************
 * *
 * *
 * * This program and the accompanying materials are made available under the
 * * terms of the Apache License, Version 2.0 which is available at
 * * https://www.apache.org/licenses/LICENSE-2.0.
 * *
 * *  See the NOTICE file distributed with this work for additional
 * *  information regarding copyright ownership.
 * * Unless required by applicable law or agreed to in writing, software
 * * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * * License for the specific language governing permissions and limitations
 * * under the License.
 * *
 * * SPDX-License-Identifier: Apache-2.0
 * *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.linalg.cpu;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.SRU;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.SRUBp;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.SRUWeights;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Einsum;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Regression coverage for the "wrap a pointer-returning call in {@code new NDArray(...)}" caller
 * misuse pattern, run in pure eager execution (no SameDiff, no DynamicShapePlan / DSP).
 *
 * <p>Background: {@code NDArray::NDArray(NDArray *other, const bool copyStrides, LaunchContext *context)}
 * (the "other-pointer" constructor, ctor 4) was fixed to restore its documented semantics -
 * allocate NEW, UNINITIALIZED storage with {@code other}'s shape/dtype, and never copy
 * {@code other}'s elements. From commit {@code 4608fae71b} until that fix it instead ALIASED
 * {@code other}'s buffer, which let call sites of the shape {@code new NDArray(somePtrReturningExpr)}
 * (where {@code somePtrReturningExpr} is itself an already-owned, already-populated
 * {@code NDArray*} from {@code ->dup(...)}, {@code ->permute(...)}, {@code operator()(idx)}, or a
 * factory method) "accidentally work": the wrapper aliased the real data while the real returned
 * object leaked. Once ctor 4 was fixed to its documented (non-aliasing) semantics, every one of
 * those call sites started handing back independent, UNINITIALIZED (effectively zero-filled)
 * storage instead of the real result - and the real result still leaks.
 *
 * <p>This class exercises the production call sites that were fixed to take ownership of the
 * pointer-returning expression directly instead of wrapping it:
 * <ul>
 *   <li>{@code libnd4j/include/ops/declarable/platform/mkldnn/matmul.cpp} (rank &gt; 3 batched
 *       matmul, non-contiguous x/y dup-before-reshape branch; this is the exact root cause of the
 *       ADR-0135 Phase 0 {@code DspOpenVinoAttentionBisectionTest} piece-a all-zero regression)</li>
 *   <li>{@code libnd4j/include/ops/declarable/platform/mkldnn/layer_norm.cpp} (non-contiguous
 *       input/output dup branch)</li>
 *   <li>{@code libnd4j/include/ops/declarable/platform/mkldnn/onednnLayoutPrimitives.cpp}'s splitCopy
 *       (non-contiguous input dup branch; the derived reorder_split row, formerly mkldnn/split.cpp)</li>
 *   <li>{@code libnd4j/include/helpers/impl/MmulHelper.cpp}'s {@code tensorDot(a,b,c,axes_a,axes_b,permutForC)}
 *       overload (backs {@code Nd4j.tensorMmul(a,b,axes)} and the {@code tensormmul} custom op)</li>
 *   <li>{@code libnd4j/include/ops/declarable/helpers/impl/einsum.cpp} (permute+dup branch, which
 *       fires unconditionally whenever the equation requires any non-trivial permutation - i.e.
 *       this bug was NOT limited to non-contiguous *input* views; any einsum call with a
 *       non-trivial equation on a CPU build was affected)</li>
 *   <li>{@code sru.cpp}'s {@code sru_bp} backward loop (the {@code ct_1 = (*c)(idx)} fix site,
 *       hit at every {@code t != 0} regardless of input contiguity - i.e. unconditionally broken
 *       pre-fix, same severity class as einsum)</li>
 *   <li>{@code deformable_conv2d.cpp}'s NHWC-to-NCHW permute branch (gated on the {@code isNCHW}
 *       int arg, line ~133-147)</li>
 * </ul>
 *
 * <p>Deliberately NOT covered here (each was also fixed in production code, but is excluded from
 * this automated regression file for the reasons below - see the coordinator hand-off notes for
 * the full before/after diff of each site; these remain on A's CUDA queue):
 * <ul>
 *   <li>{@code dot_product_attention_v2.cpp}'s prefill-bias-slice branch (line ~349) and
 *       {@code mkldnn/sdpa.cpp}'s matching branch - narrow GGUF-prefill-decode-specific scenario
 *       requiring KV-cache inputs present-but-empty plus a cachePosition plus an attentionBias
 *       whose last dim exceeds the KV sequence dim; constructing a minimal, reliable eager
 *       repro without iteration capacity was judged too high-risk/low-value for this pass.</li>
 *   <li>The generic (non-platform-helper) {@code nn/layer_norm.cpp} fast path is gated behind
 *       {@code sd::graph::dspIsCudaBuild()} and is therefore unreachable/dead code on a CPU
 *       build - it cannot be exercised here at all; it can only be tested on CUDA.</li>
 *   <li>{@code NDArrayList::stack()}'s empty-array return and
 *       {@code NnapiGraphBackend.cpp}'s packed-weight snapshot copy - both are copy/ownership
 *       fixes with no numeric divergence visible from a simple INDArray-level eager call
 *       (the bug would only have manifested as a leak/UB, not a wrong value, on the paths
 *       reachable from Java).</li>
 * </ul>
 *
 * <p>Three different verification strategies are used depending on whether the production op
 * gates its internal dup()-before-reshape call on the ACTUAL contiguity of its input, and on
 * whether existing coverage anchors a self-comparison at all:
 * <ul>
 *   <li><b>Self-comparison</b> (matmul, layer_norm, split, deformable_conv2d): these ops only
 *       take the buggy dup()-wrap branch under a specific caller-controlled condition (an
 *       actually non-contiguous input for matmul/layer_norm/split; {@code isNCHW=false} for
 *       deformable_conv2d). Feeding the same logical data through both the buggy-branch and
 *       non-buggy-branch configuration and comparing outputs directly catches the regression.
 *       deformable_conv2d is additionally cross-checked against a third, independent op
 *       ({@code conv2d} with zero offsets and a unit mask - equivalent to deformable_conv2d by
 *       definition in that degenerate configuration).</li>
 *   <li><b>Ground truth via manual reference</b> (tensorMmul, einsum): these helpers permute
 *       based on the contraction axes/equation independently of whether the caller's input was
 *       already contiguous, so both a raw view and a pre-{@code dup('c')}'d copy can hit the
 *       identical buggy line - self comparison would not reliably differentiate bug-present from
 *       bug-fixed. A manual nested-loop reference (reading values through the view's own correct
 *       {@code getDouble(...)}, which is unaffected by the native op's internal copy bug) is
 *       used instead.</li>
 *   <li><b>Ground truth via finite differences</b> (sru_bp): the buggy site fires unconditionally
 *       on every backward step, so there is no non-buggy branch to self-compare against, and no
 *       pre-existing test anchors a usage pattern. Central finite differences of {@code sru}'s
 *       forward output (loss = sum(h)) against {@code sru_bp}'s analytic gradients provide an
 *       independent reference that does not depend on the backward loop at all. A second variant
 *       (loss = sum(h) + sum(c[:,:,interior time step])) exercises {@code sru_bp}'s rank-3
 *       inGradCt contract, which folds a per-timestep cotangent of c into the backward
 *       cell-state accumulator instead of only ever accepting the last time step's cotangent.</li>
 * </ul>
 */
public class NDArrayOtherCtorOwnershipRegressionTest {

    static Stream<String> caseNames() {
        return Stream.of(
                "matmulRank4PermutedView",
                "layerNormOneDnnPermutedView",
                "splitOneDnnNonContiguousView",
                "tensorMmulGroundTruth",
                "einsumBatchMatmulGroundTruth",
                "sruBpGroundTruth_bS1_unmasked",
                "sruBpGroundTruth_bS1_masked",
                "sruBpGroundTruth_bS2_unmasked",
                "sruBpGroundTruth_bS2_masked",
                "sruBpGroundTruthRank3InteriorC_bS1_unmasked",
                "sruBpGroundTruthRank3InteriorC_bS1_masked",
                "sruBpGroundTruthRank3InteriorC_bS2_unmasked",
                "sruBpGroundTruthRank3InteriorC_bS2_masked",
                "deformableConv2dDataFormatSelfCompare"
        );
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("caseNames")
    public void runCase(String caseName) {
        switch (caseName) {
            case "matmulRank4PermutedView":
                matmulRank4PermutedView();
                break;
            case "layerNormOneDnnPermutedView":
                layerNormOneDnnPermutedView();
                break;
            case "splitOneDnnNonContiguousView":
                splitOneDnnNonContiguousView();
                break;
            case "tensorMmulGroundTruth":
                tensorMmulGroundTruth();
                break;
            case "einsumBatchMatmulGroundTruth":
                einsumBatchMatmulGroundTruth();
                break;
            case "sruBpGroundTruth_bS1_unmasked":
                sruBpGroundTruth(1, false);
                break;
            case "sruBpGroundTruth_bS1_masked":
                sruBpGroundTruth(1, true);
                break;
            case "sruBpGroundTruth_bS2_unmasked":
                sruBpGroundTruth(2, false);
                break;
            case "sruBpGroundTruth_bS2_masked":
                sruBpGroundTruth(2, true);
                break;
            case "sruBpGroundTruthRank3InteriorC_bS1_unmasked":
                sruBpGroundTruthRank3InteriorC(1, false);
                break;
            case "sruBpGroundTruthRank3InteriorC_bS1_masked":
                sruBpGroundTruthRank3InteriorC(1, true);
                break;
            case "sruBpGroundTruthRank3InteriorC_bS2_unmasked":
                sruBpGroundTruthRank3InteriorC(2, false);
                break;
            case "sruBpGroundTruthRank3InteriorC_bS2_masked":
                sruBpGroundTruthRank3InteriorC(2, true);
                break;
            case "deformableConv2dDataFormatSelfCompare":
                deformableConv2dDataFormatSelfCompare();
                break;
            default:
                throw new IllegalArgumentException("Unknown case: " + caseName);
        }
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Case 1: mkldnn/matmul.cpp - rank-4 batched matmul, non-contiguous x AND y.
    // Exercises both the xT and the yT dup-before-reshape branches (the latter also carries
    // the independent "yRank > 3" vs the old, wrong "xRank > 3" latent-bug fix).
    // ─────────────────────────────────────────────────────────────────────────────
    private static void matmulRank4PermutedView() {
        // base [3,2,4,5] C-contiguous (strides [40,20,5,1]); permute(1,0,2,3) -> shape [2,3,4,5]
        // with strides [20,40,5,1] - dim0 stride (20) < dim1 stride (40), breaking descending-C
        // order, so this is genuinely non-contiguous.
        INDArray xBase = Nd4j.linspace(DataType.FLOAT, 1, 3 * 2 * 4 * 5, 1).reshape(3, 2, 4, 5);
        INDArray xPermuted = xBase.permute(1, 0, 2, 3); // [2,3,4,5]
        assertNonContiguous(xPermuted, "xPermuted");

        INDArray yBase = Nd4j.linspace(DataType.FLOAT, 1, 3 * 2 * 5 * 4, 1).reshape(3, 2, 5, 4);
        INDArray yPermuted = yBase.permute(1, 0, 2, 3); // [2,3,5,4]
        assertNonContiguous(yPermuted, "yPermuted");

        INDArray[] retPermuted = Nd4j.exec(DynamicCustomOp.builder("matmul")
                .addInputs(xPermuted, yPermuted)
                .build());

        INDArray xContig = xPermuted.dup('c');
        INDArray yContig = yPermuted.dup('c');
        INDArray[] retContig = Nd4j.exec(DynamicCustomOp.builder("matmul")
                .addInputs(xContig, yContig)
                .build());

        assertViewMatchesContiguous(retPermuted[0], retContig[0],
                "matmul (oneDNN) rank-4 non-contiguous x/y regression");
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Case 2: mkldnn/layer_norm.cpp - non-contiguous input dup branch.
    // ─────────────────────────────────────────────────────────────────────────────
    private static void layerNormOneDnnPermutedView() {
        long B = 1L, C = 4L, H = 8L;
        float[] data = new float[(int) (B * C * H)];
        for (int i = 0; i < data.length; i++) data[i] = (i + 1) * 0.1f;
        INDArray base = Nd4j.create(data, new long[]{B, C, H}, DataType.FLOAT);

        INDArray permuted = base.permute(0, 2, 1); // [1,8,4], non-contiguous
        assertNonContiguous(permuted, "permuted");
        INDArray contiguous = permuted.dup('c');

        INDArray gain = Nd4j.ones(DataType.FLOAT, C);
        INDArray bias = Nd4j.zeros(DataType.FLOAT, C);

        // Pre-allocate outputs (matching the proven DynamicCustomOp.builder("layer_norm") idiom
        // used elsewhere in platform-tests) rather than relying on implicit shape inference.
        INDArray outPermuted = Nd4j.create(DataType.FLOAT, permuted.shape());
        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("layer_norm")
                .addInputs(permuted, gain, bias)
                .addOutputs(outPermuted)
                .addIntegerArguments(2)
                .addBooleanArguments(false) // NHWC: gain/bias follow the last dimension
                .build());

        INDArray outContig = Nd4j.create(DataType.FLOAT, contiguous.shape());
        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("layer_norm")
                .addInputs(contiguous, gain, bias)
                .addOutputs(outContig)
                .addIntegerArguments(2)
                .addBooleanArguments(false)
                .build());

        assertViewMatchesContiguous(outPermuted, outContig,
                "layer_norm (oneDNN) non-contiguous-view regression");
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Case 3: oneDNN split (onednnLayoutPrimitives.cpp splitCopy) - non-contiguous input dup branch.
    // ─────────────────────────────────────────────────────────────────────────────
    private static void splitOneDnnNonContiguousView() {
        INDArray base = Nd4j.linspace(DataType.FLOAT, 1, 2 * 4 * 6, 1).reshape(2, 4, 6);
        INDArray permuted = base.permute(0, 2, 1); // [2,6,4], non-contiguous
        assertNonContiguous(permuted, "permuted");
        INDArray contiguous = permuted.dup('c');

        // numSplits=3, axis=1 (size 6 -> three pieces of size 2): [2,2,4] each.
        INDArray[] outPermuted = {
                Nd4j.create(DataType.FLOAT, 2, 2, 4),
                Nd4j.create(DataType.FLOAT, 2, 2, 4),
                Nd4j.create(DataType.FLOAT, 2, 2, 4)
        };
        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("split")
                .addInputs(permuted)
                .addOutputs(outPermuted)
                .addIntegerArguments(3, 1)
                .build());

        INDArray[] outContig = {
                Nd4j.create(DataType.FLOAT, 2, 2, 4),
                Nd4j.create(DataType.FLOAT, 2, 2, 4),
                Nd4j.create(DataType.FLOAT, 2, 2, 4)
        };
        Nd4j.getExecutioner().exec(DynamicCustomOp.builder("split")
                .addInputs(contiguous)
                .addOutputs(outContig)
                .addIntegerArguments(3, 1)
                .build());

        for (int i = 0; i < outContig.length; i++) {
            assertViewMatchesContiguous(outPermuted[i], outContig[i],
                    "split (oneDNN) non-contiguous-view regression, output #" + i);
        }
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Case 4: MmulHelper::tensorDot (Nd4j.tensorMmul) - ground truth, not self-comparison.
    //
    // a is itself fed as a non-contiguous permuted view whose contracted axes (1,2) are already
    // the view's own trailing axes in order, so MmulHelper::tensorDot's permutAt is empty and
    // aP == a directly: whether the subsequent reshape-as-view succeeds depends solely on a's
    // actual memory layout. For the permuted (non-contiguous) view the reshape-as-view fails and
    // the buggy dup() line fires; for a dup('c')'d contiguous copy it would not. A manual
    // nested-loop reference (reading through the view's own correct getDouble) is used instead of
    // comparing the two, since the point here is independent verification, not relying on that
    // distinction alone.
    // ─────────────────────────────────────────────────────────────────────────────
    private static void tensorMmulGroundTruth() {
        int I = 4, J = 5, K = 3, N = 2;
        INDArray aBase = Nd4j.linspace(DataType.DOUBLE, 1, (long) I * K * J, 1).reshape(I, K, J); // [4,3,5]
        INDArray aView = aBase.permute(0, 2, 1); // [4,5,3] = [I,J,K], non-contiguous
        assertNonContiguous(aView, "aView");

        INDArray b = Nd4j.linspace(DataType.DOUBLE, 1, (long) J * K * N, 1).reshape(J, K, N); // [5,3,2]

        INDArray result = Nd4j.tensorMmul(aView, b, new int[][]{{1, 2}, {0, 1}}); // contract (J,K) -> [I,N]

        INDArray expected = Nd4j.create(DataType.DOUBLE, I, N);
        for (int i = 0; i < I; i++) {
            for (int n = 0; n < N; n++) {
                double sum = 0.0;
                for (int j = 0; j < J; j++) {
                    for (int k = 0; k < K; k++) {
                        sum += aView.getDouble(i, j, k) * b.getDouble(j, k, n);
                    }
                }
                expected.putScalar(new int[]{i, n}, sum);
            }
        }

        assertGroundTruthMatches(result, expected,
                "Nd4j.tensorMmul (MmulHelper::tensorDot) on a permuted-view operand");
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Case 5: einsum.cpp - ground truth. The permute+dup() branch fires UNCONDITIONALLY
    // whenever the equation requires a non-trivial permutation, regardless of whether the
    // caller's inputs are contiguous - so this is a plain batched-matmul equation on two
    // freshly allocated, already-contiguous arrays. Pre-fix, this scenario alone (no views
    // involved at all) was already broken on CPU.
    // ─────────────────────────────────────────────────────────────────────────────
    private static void einsumBatchMatmulGroundTruth() {
        int Bsz = 2, I = 3, J = 4, K = 5;
        INDArray a = Nd4j.linspace(DataType.DOUBLE, 1, (long) Bsz * I * J, 1).reshape(Bsz, I, J);
        INDArray b = Nd4j.linspace(DataType.DOUBLE, 1, (long) Bsz * J * K, 1).reshape(Bsz, J, K);

        INDArray[] ret = Nd4j.exec(new Einsum(new INDArray[]{a, b}, "bij,bjk->bik"));
        INDArray result = ret[0];

        INDArray expected = Nd4j.create(DataType.DOUBLE, Bsz, I, K);
        for (int bIdx = 0; bIdx < Bsz; bIdx++) {
            for (int i = 0; i < I; i++) {
                for (int k = 0; k < K; k++) {
                    double sum = 0.0;
                    for (int j = 0; j < J; j++) {
                        sum += a.getDouble(bIdx, i, j) * b.getDouble(bIdx, j, k);
                    }
                    expected.putScalar(new int[]{bIdx, i, k}, sum);
                }
            }
        }

        assertGroundTruthMatches(result, expected,
                "einsum (\"bij,bjk->bik\") batched matmul on plain contiguous inputs");
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Case 6: sru.cpp's sru_bp backward loop - ground truth via central finite
    // differences, at bS=1 and bS=2, each masked and unmasked (unmasked = the op's actual
    // minimum input count: 4 for sru, 7 for sru_bp, now that the mask is truly optional -
    // see the CUSTOM_OP_IMPL count fix in the lane-release notes). The fixed site
    // (ct_1 = (*c)(idx) at t != 0) is hit on EVERY backward time step regardless of input
    // contiguity, so this was unconditionally broken pre-fix - there is no non-buggy branch
    // to self-compare against, only an independent reference. Loss is L(x,w,b,c0) = sum(h)
    // where h is sru's forward output 0 (inGradH = ones, inGradCt = zeros, so the only
    // cotangent path into the backward pass is through h); analytic gradients come from
    // sru_bp, numeric gradients from central differences of repeated sru forward calls.
    // gradW ([3K x K]) and gradB ([2K]) are parameter-shaped directly from the op now
    // (summed over bS internally), for any bS, so this test never reduces over the batch
    // dimension itself.
    //
    // sru and sru_bp both have typed Java op classes
    // (org.nd4j.linalg.api.ops.impl.layers.recurrent.SRU / SRUBp) and are invoked through them
    // below.
    // ─────────────────────────────────────────────────────────────────────────────
    private static void sruBpGroundTruth(int bS, boolean masked) {
        final int K = 2, N = 3;
        final double eps = 1e-4;
        final double relTol = 1e-3;
        final double absFloor = 1e-6;

        INDArray xBase = seqArray(new long[]{bS, K, N}, 0.3, -0.07);
        INDArray wBase = seqArray(new long[]{3L * K, K}, 0.1, -0.045);
        INDArray bBase = seqArray(new long[]{2L * K}, 0.1, -0.05);
        INDArray c0Base = seqArray(new long[]{bS, K}, 0.2, -0.09);

        INDArray[] analytic = computeAnalyticSruBpGradients(xBase, wBase, bBase, c0Base, masked);
        INDArray gradXAnalytic = analytic[0];
        INDArray gradWAnalytic = analytic[1];   // already [3K x K] -- no batch dim to squeeze
        INDArray gradBAnalytic = analytic[2];   // already [2K]
        INDArray gradInitAnalytic = analytic[3];

        INDArray gradXNumeric = numericSruGrad(xBase, wBase, bBase, c0Base, 0, eps, masked);
        INDArray gradWNumeric = numericSruGrad(xBase, wBase, bBase, c0Base, 1, eps, masked);
        INDArray gradBNumeric = numericSruGrad(xBase, wBase, bBase, c0Base, 2, eps, masked);
        INDArray gradInitNumeric = numericSruGrad(xBase, wBase, bBase, c0Base, 3, eps, masked);

        String tag = "bS=" + bS + " masked=" + masked;
        assertGradientMatches(gradXAnalytic, gradXNumeric, relTol, absFloor, "sru_bp gradX " + tag);
        assertGradientMatches(gradWAnalytic, gradWNumeric, relTol, absFloor, "sru_bp gradW " + tag);
        assertGradientMatches(gradBAnalytic, gradBNumeric, relTol, absFloor, "sru_bp gradB " + tag);
        assertGradientMatches(gradInitAnalytic, gradInitNumeric, relTol, absFloor, "sru_bp gradInit " + tag);
    }

    private static INDArray seqArray(long[] shape, double start, double step) {
        long len = 1;
        for (long d : shape) len *= d;
        double[] data = new double[(int) len];
        for (int i = 0; i < len; i++) data[i] = start + i * step;
        return Nd4j.create(data, shape, DataType.DOUBLE);
    }

    private static double sruForwardSumH(INDArray x, INDArray w, INDArray b, INDArray c0, boolean masked) {
        SRUWeights weights = SRUWeights.builder().iWeights(w).iBias(b).build();
        // sru's typed Java op class. masked=false exercises the op's true minimum input
        // count (4: x, w, b, c0) now that the mask is genuinely optional; masked=true passes
        // an explicit all-ones mask (a multiplicative no-op: xm = x * 1 = x) so the masked
        // code path is exercised too without changing the numeric result.
        INDArray[] out = masked
                ? Nd4j.exec(new SRU(x, c0, Nd4j.ones(DataType.DOUBLE, c0.size(0), c0.size(1)), weights))
                : Nd4j.exec(new SRU(x, c0, weights));
        return out[0].sumNumber().doubleValue();
    }

    /**
     * Analytic gradients from sru_bp for loss L = sum(sru_forward(x,w,b,c0).h):
     * inGradH = ones_like(h) (dL/dh = 1 everywhere), inGradCt = zeros_like(c0) (no
     * extra direct dependency of L on the final cell state beyond what flows through h).
     * Also directly regression-tests the production input-mutation fix: sru_bp used to
     * mutate x in place (mask multiply, then a trailing permutei while building gradW) and
     * ran its reverse-time accumulation directly on top of the inGradCt input instead of an
     * owned temporary. xBp/cBp/inGradCtBp are snapshotted immediately before the sru_bp call
     * and compared against themselves afterward so a regression here fails loudly instead of
     * silently corrupting a caller-visible array.
     */
    private static INDArray[] computeAnalyticSruBpGradients(INDArray xParam, INDArray wParam,
                                                              INDArray bParam, INDArray c0Param, boolean masked) {
        INDArray x = xParam.dup();
        INDArray w = wParam.dup();
        INDArray b = bParam.dup();
        INDArray c0 = c0Param.dup();
        SRUWeights weights = SRUWeights.builder().iWeights(w).iBias(b).build();

        INDArray mask = masked ? Nd4j.ones(DataType.DOUBLE, c0.size(0), c0.size(1)) : null;
        INDArray[] fwd = masked
                ? Nd4j.exec(new SRU(x, c0, mask, weights))
                : Nd4j.exec(new SRU(x, c0, weights));
        INDArray h = fwd[0];
        INDArray c = fwd[1];

        INDArray inGradH = Nd4j.onesLike(h);
        INDArray inGradCt = Nd4j.zerosLike(c0);

        INDArray xBp = x.dup();
        INDArray cBp = c.dup();
        INDArray inGradCtBp = inGradCt.dup();
        INDArray xBefore = xBp.dup();
        INDArray cBefore = cBp.dup();
        INDArray inGradCtBefore = inGradCtBp.dup();

        // Invoked through the typed SRUBp op class (mirrors SRU's own forward call above).
        INDArray[] grads = masked
                ? Nd4j.exec(new SRUBp(xBp, w, b, c0, cBp, inGradCtBp, inGradH, mask))
                : Nd4j.exec(new SRUBp(xBp, w, b, c0, cBp, inGradCtBp, inGradH)); // [gradX, gradW, gradB, gradInit]

        assertEquals(xBefore, xBp, "sru_bp must not mutate its x input");
        assertEquals(cBefore, cBp, "sru_bp must not mutate its c input");
        assertEquals(inGradCtBefore, inGradCtBp, "sru_bp must not mutate its inGradCt input");

        return grads;
    }

    private static INDArray numericSruGrad(INDArray xBase, INDArray wBase, INDArray bBase,
                                            INDArray c0Base, int whichParam, double eps, boolean masked) {
        INDArray target = pickSruParam(xBase, wBase, bBase, c0Base, whichParam);
        INDArray grad = Nd4j.create(DataType.DOUBLE, target.shape());
        long len = target.length();
        for (long i = 0; i < len; i++) {
            INDArray xP = xBase.dup(), wP = wBase.dup(), bP = bBase.dup(), c0P = c0Base.dup();
            INDArray tgtP = pickSruParam(xP, wP, bP, c0P, whichParam);
            double orig = tgtP.getDouble(i);
            tgtP.putScalar(i, orig + eps);
            double fPlus = sruForwardSumH(xP, wP, bP, c0P, masked);

            INDArray xM = xBase.dup(), wM = wBase.dup(), bM = bBase.dup(), c0M = c0Base.dup();
            INDArray tgtM = pickSruParam(xM, wM, bM, c0M, whichParam);
            tgtM.putScalar(i, orig - eps);
            double fMinus = sruForwardSumH(xM, wM, bM, c0M, masked);

            grad.putScalar(i, (fPlus - fMinus) / (2.0 * eps));
        }
        return grad;
    }

    private static INDArray pickSruParam(INDArray x, INDArray w, INDArray b, INDArray c0, int whichParam) {
        switch (whichParam) {
            case 0: return x;
            case 1: return w;
            case 2: return b;
            case 3: return c0;
            default: throw new IllegalArgumentException("Unknown param index: " + whichParam);
        }
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Case 6b: sru_bp's dual-rank inGradCt contract. Historically sru_bp only ever accepted a
    // rank-2 [bS,K] inGradCt (the cotangent of only the LAST time step of c), so SRU#doDiff had
    // to slice grads.get(1) down to its last time step before calling SRUBp - silently dropping
    // the cotangent of c at any interior time step a graph might consume it at. sru_bp now also
    // accepts a rank-3 [bS,K,N] inGradCt (the full per-timestep cotangent of c), folding each
    // time step's own slice into the backward cell-state accumulator as the reverse-time loop
    // reaches it. This exercises that path directly (bypassing SRU#doDiff, same as
    // sruBpGroundTruth above) with a loss that depends on c at an INTERIOR time step
    // (L = sum(h) + sum(c[:,:,1]), N=3 so index 1 is neither the first nor the last step):
    // dL/dc is zero everywhere except that one interior slice, so a correct implementation must
    // fold the interior contribution in at exactly that time step, not just at the last one.
    // Before the native fix, this is unreachable from the Java side: SRU#doDiff passed the full
    // rank-3 grads.get(1) through once the native op accepted it, and a rank-3 inGradCt that is
    // NOT all zero outside the last time step is exactly the case the old rank-2-only contract
    // could not represent at all.
    // ─────────────────────────────────────────────────────────────────────────────
    private static void sruBpGroundTruthRank3InteriorC(int bS, boolean masked) {
        final int K = 2, N = 3, interiorT = 1; // N=3 -> index 1 is the only true interior step
        final double eps = 1e-4;
        final double relTol = 1e-3;
        final double absFloor = 1e-6;

        INDArray xBase = seqArray(new long[]{bS, K, N}, 0.3, -0.07);
        INDArray wBase = seqArray(new long[]{3L * K, K}, 0.1, -0.045);
        INDArray bBase = seqArray(new long[]{2L * K}, 0.1, -0.05);
        INDArray c0Base = seqArray(new long[]{bS, K}, 0.2, -0.09);

        INDArray[] analytic = computeAnalyticSruBpGradientsRank3InteriorC(xBase, wBase, bBase, c0Base, masked,
                interiorT);
        INDArray gradXAnalytic = analytic[0];
        INDArray gradWAnalytic = analytic[1];
        INDArray gradBAnalytic = analytic[2];
        INDArray gradInitAnalytic = analytic[3];

        INDArray gradXNumeric = numericSruGradInteriorC(xBase, wBase, bBase, c0Base, 0, eps, masked, interiorT);
        INDArray gradWNumeric = numericSruGradInteriorC(xBase, wBase, bBase, c0Base, 1, eps, masked, interiorT);
        INDArray gradBNumeric = numericSruGradInteriorC(xBase, wBase, bBase, c0Base, 2, eps, masked, interiorT);
        INDArray gradInitNumeric = numericSruGradInteriorC(xBase, wBase, bBase, c0Base, 3, eps, masked, interiorT);

        String tag = "bS=" + bS + " masked=" + masked + " rank3InteriorC";
        assertGradientMatches(gradXAnalytic, gradXNumeric, relTol, absFloor, "sru_bp gradX " + tag);
        assertGradientMatches(gradWAnalytic, gradWNumeric, relTol, absFloor, "sru_bp gradW " + tag);
        assertGradientMatches(gradBAnalytic, gradBNumeric, relTol, absFloor, "sru_bp gradB " + tag);
        assertGradientMatches(gradInitAnalytic, gradInitNumeric, relTol, absFloor, "sru_bp gradInit " + tag);
    }

    private static double sruForwardLossWithInteriorC(INDArray x, INDArray w, INDArray b, INDArray c0,
                                                        boolean masked, int interiorT) {
        SRUWeights weights = SRUWeights.builder().iWeights(w).iBias(b).build();
        INDArray[] out = masked
                ? Nd4j.exec(new SRU(x, c0, Nd4j.ones(DataType.DOUBLE, c0.size(0), c0.size(1)), weights))
                : Nd4j.exec(new SRU(x, c0, weights));
        INDArray h = out[0];
        INDArray c = out[1];
        INDArray cInterior = c.get(NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.point(interiorT));
        return h.sumNumber().doubleValue() + cInterior.sumNumber().doubleValue();
    }

    /**
     * Analytic gradients from sru_bp for loss L = sum(h) + sum(c[:,:,interiorT]): inGradH =
     * ones_like(h) as before, but inGradCt is now rank 3 [bS,K,N] -- zero everywhere except the
     * interiorT slice, which is 1 (dL/dc at that one time step). Invoked through the same typed
     * SRUBp op class as computeAnalyticSruBpGradients; the op itself decides how to fold a rank-3
     * inGradCt into its backward loop.
     */
    private static INDArray[] computeAnalyticSruBpGradientsRank3InteriorC(INDArray xParam, INDArray wParam,
                                                                           INDArray bParam, INDArray c0Param,
                                                                           boolean masked, int interiorT) {
        INDArray x = xParam.dup();
        INDArray w = wParam.dup();
        INDArray b = bParam.dup();
        INDArray c0 = c0Param.dup();
        SRUWeights weights = SRUWeights.builder().iWeights(w).iBias(b).build();

        INDArray mask = masked ? Nd4j.ones(DataType.DOUBLE, c0.size(0), c0.size(1)) : null;
        INDArray[] fwd = masked
                ? Nd4j.exec(new SRU(x, c0, mask, weights))
                : Nd4j.exec(new SRU(x, c0, weights));
        INDArray h = fwd[0];
        INDArray c = fwd[1];

        INDArray inGradH = Nd4j.onesLike(h);
        INDArray inGradCt = Nd4j.zeros(DataType.DOUBLE, c0.size(0), c0.size(1), h.size(2));
        inGradCt.put(new INDArrayIndex[]{NDArrayIndex.all(), NDArrayIndex.all(), NDArrayIndex.point(interiorT)},
                Nd4j.ones(DataType.DOUBLE, c0.size(0), c0.size(1)));

        INDArray xBp = x.dup();
        INDArray cBp = c.dup();
        INDArray inGradCtBp = inGradCt.dup();
        INDArray xBefore = xBp.dup();
        INDArray cBefore = cBp.dup();
        INDArray inGradCtBefore = inGradCtBp.dup();

        INDArray[] grads = masked
                ? Nd4j.exec(new SRUBp(xBp, w, b, c0, cBp, inGradCtBp, inGradH, mask))
                : Nd4j.exec(new SRUBp(xBp, w, b, c0, cBp, inGradCtBp, inGradH));

        assertEquals(xBefore, xBp, "sru_bp must not mutate its x input");
        assertEquals(cBefore, cBp, "sru_bp must not mutate its c input");
        assertEquals(inGradCtBefore, inGradCtBp, "sru_bp must not mutate its rank-3 inGradCt input");

        return grads;
    }

    private static INDArray numericSruGradInteriorC(INDArray xBase, INDArray wBase, INDArray bBase,
                                                      INDArray c0Base, int whichParam, double eps, boolean masked,
                                                      int interiorT) {
        INDArray target = pickSruParam(xBase, wBase, bBase, c0Base, whichParam);
        INDArray grad = Nd4j.create(DataType.DOUBLE, target.shape());
        long len = target.length();
        for (long i = 0; i < len; i++) {
            INDArray xP = xBase.dup(), wP = wBase.dup(), bP = bBase.dup(), c0P = c0Base.dup();
            INDArray tgtP = pickSruParam(xP, wP, bP, c0P, whichParam);
            double orig = tgtP.getDouble(i);
            tgtP.putScalar(i, orig + eps);
            double fPlus = sruForwardLossWithInteriorC(xP, wP, bP, c0P, masked, interiorT);

            INDArray xM = xBase.dup(), wM = wBase.dup(), bM = bBase.dup(), c0M = c0Base.dup();
            INDArray tgtM = pickSruParam(xM, wM, bM, c0M, whichParam);
            tgtM.putScalar(i, orig - eps);
            double fMinus = sruForwardLossWithInteriorC(xM, wM, bM, c0M, masked, interiorT);

            grad.putScalar(i, (fPlus - fMinus) / (2.0 * eps));
        }
        return grad;
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Case 7: deformable_conv2d.cpp - self-comparison across data formats, cross-checked
    // against regular conv2d. Line ~133-147's permute branch (NHWC -> NCHW for internal
    // processing) is gated by isNCHW (iarg 10): isNCHW=1 skips the branch entirely;
    // isNCHW=0 takes it. Feeding the identical data once as NCHW and once as NHWC
    // (permuted accordingly) exercises the buggy branch in only the NHWC call, so
    // comparing the two outputs (permuted back to a common layout) catches the
    // regression. With offset=0 and mask=1, deformable_conv2d degenerates by
    // definition to a regular convolution, so the NCHW call is additionally checked
    // against conv2d (same [outChannels,inChannels,kH,kW] weight layout, wFormat=1).
    // ─────────────────────────────────────────────────────────────────────────────
    private static void deformableConv2dDataFormatSelfCompare() {
        int batch = 1, inChannels = 2, outChannels = 2, H = 5, W = 5;
        int kH = 3, kW = 3, sH = 1, sW = 1, pH = 0, pW = 0, dH = 1, dW = 1, groups = 1, offsetGroups = 1;
        int outH = (H + 2 * pH - dH * (kH - 1) - 1) / sH + 1;
        int outW = (W + 2 * pW - dW * (kW - 1) - 1) / sW + 1;

        INDArray inputNCHW = Nd4j.linspace(DataType.FLOAT, 1, (long) batch * inChannels * H * W, 1)
                .reshape(batch, inChannels, H, W).div(50.0); // keep values modest
        INDArray inputNHWC = inputNCHW.permute(0, 2, 3, 1).dup('c'); // [batch,H,W,inChannels]

        INDArray weights = Nd4j.linspace(DataType.FLOAT, 1, (long) outChannels * inChannels * kH * kW, 1)
                .reshape(outChannels, inChannels, kH, kW).div(100.0);
        INDArray biasZeros = Nd4j.zeros(DataType.FLOAT, outChannels);
        INDArray offsetZeros = Nd4j.zeros(DataType.FLOAT, batch, 2 * kH * kW * offsetGroups, outH, outW);
        INDArray maskOnes = Nd4j.ones(DataType.FLOAT, batch, kH * kW * offsetGroups, outH, outW);

        INDArray outDeformNCHW = Nd4j.exec(DynamicCustomOp.builder("deformable_conv2d")
                .addInputs(inputNCHW.dup(), weights.dup(), offsetZeros.dup(), biasZeros.dup(), maskOnes.dup())
                .addIntegerArguments(kH, kW, sH, sW, pH, pW, dH, dW, groups, offsetGroups, 1 /* isNCHW=true */)
                .build())[0];

        INDArray outDeformNHWCRaw = Nd4j.exec(DynamicCustomOp.builder("deformable_conv2d")
                .addInputs(inputNHWC.dup(), weights.dup(), offsetZeros.dup(), biasZeros.dup(), maskOnes.dup())
                .addIntegerArguments(kH, kW, sH, sW, pH, pW, dH, dW, groups, offsetGroups, 0 /* isNCHW=false */)
                .build())[0]; // [batch,outH,outW,outChannels]
        INDArray outDeformNHWCAsNCHW = outDeformNHWCRaw.permute(0, 3, 1, 2).dup('c');

        assertViewMatchesContiguous(outDeformNHWCAsNCHW, outDeformNCHW,
                "deformable_conv2d NHWC-vs-NCHW data-format self-comparison");

        INDArray outConv2d = Nd4j.exec(DynamicCustomOp.builder("conv2d")
                .addInputs(inputNCHW.dup(), weights.dup(), biasZeros.dup())
                .addIntegerArguments(kH, kW, sH, sW, pH, pW, dH, dW,
                        0 /* sameMode=false */, 0 /* dataFormat=NCHW */, 1 /* weightsFormat=[oC,iC,kH,kW] */)
                .build())[0];

        assertViewMatchesContiguous(outDeformNCHW, outConv2d,
                "deformable_conv2d (zero offset, unit mask) vs. regular conv2d");
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Shared assertions
    // ─────────────────────────────────────────────────────────────────────────────

    private static void assertNonContiguous(INDArray arr, String name) {
        INDArray copy = arr.dup('c');
        assertFalse(Arrays.equals(arr.stride(), copy.stride()) && arr.offset() == 0,
                name + " must be a non-contiguous view for this test to be meaningful");
    }

    /** Self-comparison: view-fed output vs. dup('c')-fed output must match, and neither may be
     *  all-zero (the exact symptom of the ctor-4 ownership regression). */
    private static void assertViewMatchesContiguous(INDArray viewOut, INDArray contigOut, String what) {
        double maxAbs = contigOut.dup().amaxNumber().doubleValue();
        double maxAbsDiff = viewOut.dup().sub(contigOut.dup()).amaxNumber().doubleValue();
        double relErr = maxAbs > 1e-8 ? maxAbsDiff / maxAbs : maxAbsDiff;
        assertTrue(maxAbs > 1e-6, what + ": contiguous reference output was unexpectedly all-zero");
        assertTrue(relErr < 1e-4, what + ": view-fed output diverged from contiguous-fed output, relErr=" + relErr);
    }

    /** Ground-truth comparison: op output vs. manual nested-loop reference. */
    private static void assertGroundTruthMatches(INDArray actual, INDArray expected, String what) {
        double maxAbs = expected.dup().amaxNumber().doubleValue();
        double maxAbsDiff = actual.dup().sub(expected.dup()).amaxNumber().doubleValue();
        double relErr = maxAbs > 1e-8 ? maxAbsDiff / maxAbs : maxAbsDiff;
        assertTrue(maxAbs > 1e-6, what + ": ground-truth reference was unexpectedly all-zero");
        assertTrue(relErr < 1e-6, what + ": op output diverged from manual ground truth, relErr=" + relErr);
    }

    /** Analytic gradient vs. central-finite-difference numeric gradient, element-by-element.
     *  Combines a relative and an absolute-floor tolerance since central differences are
     *  inherently less precise than the ground-truth comparisons used elsewhere in this file,
     *  and some gradient elements are legitimately close to zero. */
    private static void assertGradientMatches(INDArray analytic, INDArray numeric, double relTol,
                                                double absFloor, String what) {
        INDArray analyticFlat = analytic.dup().reshape(analytic.length());
        INDArray numericFlat = numeric.dup().reshape(numeric.length());
        assertTrue(analyticFlat.length() == numericFlat.length(),
                what + ": analytic/numeric gradient length mismatch");
        for (long i = 0; i < analyticFlat.length(); i++) {
            double a = analyticFlat.getDouble(i);
            double n = numericFlat.getDouble(i);
            double absDiff = Math.abs(a - n);
            double tol = Math.max(absFloor, relTol * Math.abs(a));
            assertTrue(absDiff <= tol,
                    what + ": element " + i + " analytic=" + a + " numeric=" + n
                            + " absDiff=" + absDiff + " tol=" + tol);
        }
    }
}
