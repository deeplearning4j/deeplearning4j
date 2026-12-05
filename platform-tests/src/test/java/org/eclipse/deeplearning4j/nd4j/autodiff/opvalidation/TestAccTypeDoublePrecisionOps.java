/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MoeWeightedSum;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Double-precision correctness gate for the CUDA op helpers converted to the AccType
 * accumulation pattern (accumulate in double when the element type is double, float
 * otherwise) during the 2026-07-14 reduce-consolidation / AccType campaign.
 *
 * Two flavours:
 *  - PURE-ACCUMULATION ops (moe_weighted_sum, segment_gemm) have no internal
 *    float-only state, so a double run is checked against an exact double reference.
 *    Without AccType these accumulate long inner products in float and drift from the
 *    reference; with AccType a double input accumulates in double and matches tightly.
 *  - linear_attention_decode keeps its state in the type it is given and computes in the
 *    accumulator of the types of its operands (double if any is double, float otherwise),
 *    so it is checked against an exact double reference for every combination of types.
 *  - MIXED-PRECISION ops (causal_conv1d, lightning_attention)
 *    keep a float32 recurrent/conv state BY DESIGN, so the meaningful gate is that the
 *    double execution path runs, produces finite output of the right shape, and stays
 *    close to the float path. This catches double-path buffer-overruns/crashes — the
 *    class of bug that a float-only pass silently hides (cf. center_and_sharpen_bp,
 *    where a FLOAT32 scratch buffer reinterpreted as double overran and only failed
 *    once a double test exercised it).
 */
@Slf4j
@NativeTag
public class TestAccTypeDoublePrecisionOps extends BaseOpValidation {

    /** Assert every element is finite. Uses min/max rather than sum(x^2): filter ops mask
     *  tokens to -DataTypeUtils::max (a huge but FINITE sentinel, e.g. -DBL_MAX) whose square
     *  overflows to +Inf — so a sum-of-squares check would spuriously fail. min/max finite
     *  correctly treats the sentinel as finite while still catching a real Inf/NaN. */
    private static void assertAllFinite(INDArray x, String msg) {
        double mn = x.minNumber().doubleValue();
        double mx = x.maxNumber().doubleValue();
        assertTrue(Double.isFinite(mn) && Double.isFinite(mx), msg + " (min=" + mn + ", max=" + mx + ")");
    }

    // ── moe_weighted_sum (dense): out[t][d] = Σ_k weights[t][k] * expertOutputs[t][k][d] ──
    @Test
    public void testMoeWeightedSumDoubleReference() {
        int T = 6, topK = 8, D = 512;   // large topK*... to make float accumulation drift visible
        Nd4j.getRandom().setSeed(4242L);

        INDArray eo = Nd4j.rand(DataType.DOUBLE, T, topK, D);
        INDArray w  = Nd4j.rand(DataType.DOUBLE, T, topK);
        w = w.div(w.sum(true, 1));       // normalise per-token weights to sum 1

        INDArray[] outs = Nd4j.exec(new MoeWeightedSum(eo, w));
        INDArray result = outs[0];
        assertArrayEquals(new long[]{T, D}, result.shape(), "moe_weighted_sum output shape");
        assertAllFinite(result, "moe_weighted_sum double output must be finite");

        // Exact double reference: einsum over topK.
        INDArray ref = Nd4j.create(DataType.DOUBLE, T, D);
        for (int t = 0; t < T; t++) {
            for (int k = 0; k < topK; k++) {
                double wk = w.getDouble(t, k);
                for (int d = 0; d < D; d++) {
                    ref.putScalar(new int[]{t, d}, ref.getDouble(t, d) + wk * eo.getDouble(t, k, d));
                }
            }
        }
        double maxDiff = Transforms.abs(result.sub(ref)).maxNumber().doubleValue();
        log.info("moe_weighted_sum double maxDiff vs reference = {}", maxDiff);
        assertTrue(maxDiff < 1e-12, "double moe_weighted_sum must match double reference (maxDiff=" + maxDiff + ")");
    }

    // ── segment_gemm: per-expert matmul, out[t] = input[t] @ weights[expert(t)] ──
    @Test
    public void testSegmentGemmDoubleReference() {
        int inDim = 4, outDim = 3;
        // 2 experts: tokens 0..2 -> expert 0, tokens 3..4 -> expert 1
        long[] offsetsArr = {0, 3};
        long[] sizesArr   = {3, 2};
        int totalTokens = 5, numExperts = 2;
        Nd4j.getRandom().setSeed(909L);

        INDArray input   = Nd4j.rand(DataType.DOUBLE, totalTokens, inDim);
        INDArray weights = Nd4j.rand(DataType.DOUBLE, numExperts, inDim, outDim);
        INDArray offsets = Nd4j.createFromArray(offsetsArr);   // INT64
        INDArray sizes   = Nd4j.createFromArray(sizesArr);     // INT64
        INDArray output  = Nd4j.create(DataType.DOUBLE, totalTokens, outDim);

        Nd4j.exec(DynamicCustomOp.builder("segment_gemm")
                .addInputs(input, weights, offsets, sizes)
                .addOutputs(output)
                .build());
        assertAllFinite(output, "segment_gemm double output must be finite");

        // Exact double reference: per-segment matmul.
        INDArray ref = Nd4j.create(DataType.DOUBLE, totalTokens, outDim);
        for (int e = 0; e < numExperts; e++) {
            long off = offsetsArr[e], sz = sizesArr[e];
            INDArray rows = input.get(org.nd4j.linalg.indexing.NDArrayIndex.interval(off, off + sz),
                                      org.nd4j.linalg.indexing.NDArrayIndex.all());
            INDArray we = weights.get(org.nd4j.linalg.indexing.NDArrayIndex.point(e),
                                      org.nd4j.linalg.indexing.NDArrayIndex.all(),
                                      org.nd4j.linalg.indexing.NDArrayIndex.all());
            INDArray seg = rows.mmul(we);   // [sz, outDim]
            ref.put(new org.nd4j.linalg.indexing.INDArrayIndex[]{
                    org.nd4j.linalg.indexing.NDArrayIndex.interval(off, off + sz),
                    org.nd4j.linalg.indexing.NDArrayIndex.all()}, seg);
        }
        double maxDiff = Transforms.abs(output.sub(ref)).maxNumber().doubleValue();
        log.info("segment_gemm double maxDiff vs reference = {}", maxDiff);
        assertTrue(maxDiff < 1e-10, "double segment_gemm must match per-segment matmul (maxDiff=" + maxDiff + ")");
    }

    /**
     * Double reference of segment_gemm for a token-to-expert table: row t is input[t] @ weights[owner[t]], or a
     * zero row for owner[t] < 0.
     */
    private static double[][] segmentGemmReference(INDArray input, INDArray weights, int[] owner, int outDim) {
        int totalTokens = (int) input.size(0);
        int inDim = (int) input.size(1);
        double[][] ref = new double[totalTokens][outDim];
        for (int t = 0; t < totalTokens; t++) {
            if (owner[t] < 0) {
                continue;
            }
            for (int j = 0; j < outDim; j++) {
                double sum = 0.0;
                for (int k = 0; k < inDim; k++) {
                    sum += input.getDouble(t, k) * weights.getDouble(owner[t], k, j);
                }
                ref[t][j] = sum;
            }
        }
        return ref;
    }

    // ── segment_gemm: a segment is [offset, offset + size) clipped to [0, totalTokens); the first expert whose
    //    segment holds a token owns it; a token no segment holds gets a zero row (the op is FULLY_WRITING) ──
    @Test
    public void testSegmentGemmClipsSegmentsFirstExpertWinsAndZeroesUncoveredRows() {
        int inDim = 4, outDim = 3, totalTokens = 8, numExperts = 4;
        Nd4j.getRandom().setSeed(7001L);

        INDArray input   = Nd4j.rand(DataType.DOUBLE, totalTokens, inDim);
        INDArray weights = Nd4j.rand(DataType.DOUBLE, numExperts, inDim, outDim);
        // Expert 0 holds rows 0..1. Expert 1 asks for rows 1..3, but row 1 is expert 0's. Expert 2 starts below 0
        // and ends inside expert 0's segment, so it holds nothing new. Expert 3 runs past the end of the tokens
        // (6..105 clipped to 6..7). Rows 4 and 5 belong to no segment.
        long[] offsetsArr = {0, 1, -2, 6};
        long[] sizesArr   = {2, 3, 4, 100};
        int[] owner = {0, 0, 1, 1, -1, -1, 3, 3};

        // The output starts with stale content: every element must be written, uncovered rows as zeros.
        INDArray output = Nd4j.valueArrayOf(new long[]{totalTokens, outDim}, 123.0, DataType.DOUBLE);
        Nd4j.exec(DynamicCustomOp.builder("segment_gemm")
                .addInputs(input, weights, Nd4j.createFromArray(offsetsArr), Nd4j.createFromArray(sizesArr))
                .addOutputs(output)
                .build());

        double[][] ref = segmentGemmReference(input, weights, owner, outDim);
        for (int t = 0; t < totalTokens; t++) {
            for (int j = 0; j < outDim; j++) {
                assertEquals(ref[t][j], output.getDouble(t, j), 1e-12,
                        "segment_gemm row " + t + " col " + j + " (owner expert " + owner[t] + ")");
            }
        }
    }

    // ── segment_gemm: HALF operands accumulate in float and round once at the store ──
    @Test
    public void testSegmentGemmHalfAccumulatesInFloat() {
        // 4096 products of values in [0, 1) sum to about 1024, where a HALF accumulator (ulp 0.5-1.0) loses whole
        // units to rounding; a float accumulator and one rounding into HALF stays within half an ulp.
        int inDim = 4096, outDim = 4, totalTokens = 6, numExperts = 2;
        Nd4j.getRandom().setSeed(7002L);

        INDArray input   = Nd4j.rand(DataType.FLOAT, totalTokens, inDim).castTo(DataType.HALF);
        INDArray weights = Nd4j.rand(DataType.FLOAT, numExperts, inDim, outDim).castTo(DataType.HALF);
        long[] offsetsArr = {0, 3};
        long[] sizesArr   = {3, 3};
        int[] owner = {0, 0, 0, 1, 1, 1};

        INDArray output = Nd4j.create(DataType.HALF, totalTokens, outDim);
        Nd4j.exec(DynamicCustomOp.builder("segment_gemm")
                .addInputs(input, weights, Nd4j.createFromArray(offsetsArr), Nd4j.createFromArray(sizesArr))
                .addOutputs(output)
                .build());

        // The reference runs on the values the HALF operands really hold.
        double[][] ref = segmentGemmReference(input.castTo(DataType.DOUBLE), weights.castTo(DataType.DOUBLE), owner, outDim);
        for (int t = 0; t < totalTokens; t++) {
            for (int j = 0; j < outDim; j++) {
                double got = output.getDouble(t, j);
                assertEquals(ref[t][j], got, 2e-3 * Math.abs(ref[t][j]) + 1e-3,
                        "HALF segment_gemm must accumulate in float: row " + t + " col " + j);
            }
        }
    }

    // ── segment_gemm: INT32 segment tables and weights of another floating type than the input ──
    @Test
    public void testSegmentGemmInt32TablesAndWeightsOfAnotherType() {
        int inDim = 8, outDim = 5, totalTokens = 7, numExperts = 3;
        Nd4j.getRandom().setSeed(7003L);

        INDArray input   = Nd4j.rand(DataType.FLOAT, totalTokens, inDim);
        INDArray weights = Nd4j.rand(DataType.DOUBLE, numExperts, inDim, outDim);   // another type than the input
        int[] offsetsArr = {0, 2, 5};
        int[] sizesArr   = {2, 3, 2};
        int[] owner = {0, 0, 1, 1, 1, 2, 2};

        INDArray output = Nd4j.create(DataType.FLOAT, totalTokens, outDim);
        Nd4j.exec(DynamicCustomOp.builder("segment_gemm")
                .addInputs(input, weights, Nd4j.createFromArray(offsetsArr), Nd4j.createFromArray(sizesArr))
                .addOutputs(output)
                .build());

        double[][] ref = segmentGemmReference(input.castTo(DataType.DOUBLE), weights, owner, outDim);
        for (int t = 0; t < totalTokens; t++) {
            for (int j = 0; j < outDim; j++) {
                assertEquals(ref[t][j], output.getDouble(t, j), 1e-5 * Math.abs(ref[t][j]) + 1e-6,
                        "segment_gemm with INT32 tables: row " + t + " col " + j);
            }
        }
    }

    // ── causal_conv1d: double path runs, finite, correct shape, close to float path ──
    @Test
    public void testCausalConv1dDoublePathRunsAndConsistent() {
        int B = 2, L = 7, D = 8, K = 4;
        Nd4j.getRandom().setSeed(77L);
        INDArray xD = Nd4j.rand(DataType.DOUBLE, B, L, D);
        INDArray wD = Nd4j.rand(DataType.DOUBLE, D, K);

        INDArray outD   = Nd4j.create(DataType.DOUBLE, B, L, D);
        INDArray stateD = Nd4j.create(DataType.DOUBLE, B, D, K - 1);
        Nd4j.exec(DynamicCustomOp.builder("causal_conv1d")
                .addInputs(xD, wD).addOutputs(outD, stateD).build());
        assertAllFinite(outD, "causal_conv1d double output must be finite");
        assertArrayEquals(new long[]{B, L, D}, outD.shape(), "causal_conv1d output shape");

        INDArray outF   = Nd4j.create(DataType.FLOAT, B, L, D);
        INDArray stateF = Nd4j.create(DataType.FLOAT, B, D, K - 1);
        Nd4j.exec(DynamicCustomOp.builder("causal_conv1d")
                .addInputs(xD.castTo(DataType.FLOAT), wD.castTo(DataType.FLOAT))
                .addOutputs(outF, stateF).build());

        double maxDiff = Transforms.abs(outD.sub(outF.castTo(DataType.DOUBLE))).maxNumber().doubleValue();
        log.info("causal_conv1d double-vs-float maxDiff = {}", maxDiff);
        assertTrue(maxDiff < 1e-3, "causal_conv1d double path must track float within tol (maxDiff=" + maxDiff + ")");
    }

    // ── linear_attention_decode: decode-step; the state and decay keep the types they are given ──
    // Double query/key/value over a float32 state and decay: the update and the q·state dot run
    // in double and the state is rounded to float when it is stored. The run must be finite
    // with the right output shape.
    @Test
    public void testLinearAttentionDecodeDoublePathRuns() {
        int B = 2, H = 2, dk = 4, dv = 4;
        Nd4j.getRandom().setSeed(31L);
        INDArray q = Nd4j.rand(DataType.DOUBLE, B, 1, H, dk);
        INDArray k = Nd4j.rand(DataType.DOUBLE, B, 1, H, dk);
        INDArray v = Nd4j.rand(DataType.DOUBLE, B, 1, H, dv);
        INDArray decay = Nd4j.rand(DataType.FLOAT, H).addi(0.1f);
        INDArray state = Nd4j.rand(DataType.FLOAT, B, H, dv, dk);
        INDArray out = Nd4j.create(DataType.DOUBLE, B, 1, H, dv);

        Nd4j.exec(DynamicCustomOp.builder("linear_attention_decode")
                .addInputs(q, k, v, decay, state).addOutputs(out).build());
        assertAllFinite(out, "linear_attention_decode double output must be finite");
        assertArrayEquals(new long[]{B, 1, H, dv}, out.shape(), "linear_attention_decode output shape");
    }

    /** The types of the query/key/value/output, the state and the decay rates. */
    static Stream<Arguments> linearAttentionDecodeTypes() {
        return Stream.of(
                Arguments.of(DataType.HALF, DataType.HALF, DataType.HALF),
                Arguments.of(DataType.BFLOAT16, DataType.BFLOAT16, DataType.BFLOAT16),
                Arguments.of(DataType.FLOAT, DataType.FLOAT, DataType.FLOAT),
                Arguments.of(DataType.DOUBLE, DataType.DOUBLE, DataType.DOUBLE),
                Arguments.of(DataType.HALF, DataType.FLOAT, DataType.FLOAT),
                Arguments.of(DataType.BFLOAT16, DataType.FLOAT, DataType.FLOAT),
                Arguments.of(DataType.DOUBLE, DataType.FLOAT, DataType.FLOAT),
                Arguments.of(DataType.FLOAT, DataType.DOUBLE, DataType.DOUBLE));
    }

    /** Tolerance relative to a value: one rounding of the result to the type, doubled. */
    private static double linearAttentionRelativeTolerance(DataType type) {
        switch (type) {
            case HALF:
                return 1e-3;
            case BFLOAT16:
                return 4e-3;
            case FLOAT:
                return 1e-5;
            default:
                return 1e-11;
        }
    }

    /** Values uniform in [lo, hi), rounded to the type: the reference reads the rounded values. */
    private static INDArray linearAttentionValues(DataType type, long seed, double lo, double hi, long... shape) {
        Nd4j.getRandom().setSeed(seed);
        return Nd4j.rand(DataType.DOUBLE, shape).muli(hi - lo).addi(lo).castTo(type);
    }

    private static double[] linearAttentionDoubles(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    // state' = exp(-decay) * state + v (x) k and out = q . state': the arithmetic runs in double if any of the
    // types is double and in float otherwise; the output is rounded to the type of the query, the state to its own.
    @ParameterizedTest(name = "q/k/v/out {0}, state {1}, decay {2}")
    @MethodSource("linearAttentionDecodeTypes")
    public void testLinearAttentionDecodeMatchesDoubleReference(DataType type, DataType stateType,
                                                                DataType decayType) {
        int B = 2, H = 2, dk = 5, dv = 4;
        INDArray q = linearAttentionValues(type, 601, -1, 1, B, 1, H, dk);
        INDArray k = linearAttentionValues(type, 602, -1, 1, B, 1, H, dk);
        INDArray v = linearAttentionValues(type, 603, -1, 1, B, 1, H, dv);
        INDArray decay = linearAttentionValues(decayType, 604, 0.1, 1.1, H);
        INDArray state = linearAttentionValues(stateType, 605, -1, 1, B, H, dv, dk);
        double[] stateBefore = linearAttentionDoubles(state);
        INDArray out = Nd4j.create(type, B, 1, H, dv);

        Nd4j.exec(DynamicCustomOp.builder("linear_attention_decode")
                .addInputs(q, k, v, decay, state).addOutputs(out).build());

        double[] qv = linearAttentionDoubles(q);
        double[] kv = linearAttentionDoubles(k);
        double[] vv = linearAttentionDoubles(v);
        double[] dv0 = linearAttentionDoubles(decay);
        double[] outValues = linearAttentionDoubles(out);
        double[] stateValues = linearAttentionDoubles(state);
        boolean doubleAccumulator = type == DataType.DOUBLE || stateType == DataType.DOUBLE
                || decayType == DataType.DOUBLE;
        double absolute = doubleAccumulator ? 1e-11 : 1e-5;
        for (int b = 0; b < B; b++) {
            for (int h = 0; h < H; h++) {
                double scale = Math.exp(-dv0[h]);
                for (int row = 0; row < dv; row++) {
                    double sum = 0;
                    for (int col = 0; col < dk; col++) {
                        int at = ((b * H + h) * dv + row) * dk + col;
                        double updated = scale * stateBefore[at] + vv[(b * H + h) * dv + row] * kv[(b * H + h) * dk + col];
                        sum += qv[(b * H + h) * dk + col] * updated;
                        assertEquals(updated, stateValues[at],
                                linearAttentionRelativeTolerance(stateType) * Math.abs(updated) + absolute,
                                "state [" + b + "," + h + "," + row + "," + col + "] of " + stateType);
                    }
                    assertEquals(sum, outValues[(b * H + h) * dv + row],
                            linearAttentionRelativeTolerance(type) * Math.abs(sum) + absolute,
                            "output [" + b + ",0," + h + "," + row + "] of " + type);
                }
            }
        }
    }

    // The CPU helper kept a fixed 512-element row buffer and refused a wider head, which no contract states; the CUDA
    // kernel loops over any width. A 600-wide key runs and matches the double reference.
    @Test
    public void testLinearAttentionDecodeOfAKeyWiderThan512() {
        int B = 1, H = 2, dk = 600, dv = 3;
        INDArray q = linearAttentionValues(DataType.FLOAT, 611, -1, 1, B, 1, H, dk);
        INDArray k = linearAttentionValues(DataType.FLOAT, 612, -1, 1, B, 1, H, dk);
        INDArray v = linearAttentionValues(DataType.FLOAT, 613, -1, 1, B, 1, H, dv);
        INDArray decay = linearAttentionValues(DataType.FLOAT, 614, 0.1, 1.1, H);
        INDArray state = linearAttentionValues(DataType.FLOAT, 615, -1, 1, B, H, dv, dk);
        double[] stateBefore = linearAttentionDoubles(state);
        INDArray out = Nd4j.create(DataType.FLOAT, B, 1, H, dv);

        Nd4j.exec(DynamicCustomOp.builder("linear_attention_decode")
                .addInputs(q, k, v, decay, state).addOutputs(out).build());

        double[] qv = linearAttentionDoubles(q);
        double[] kv = linearAttentionDoubles(k);
        double[] vv = linearAttentionDoubles(v);
        double[] decayValues = linearAttentionDoubles(decay);
        double[] outValues = linearAttentionDoubles(out);
        for (int b = 0; b < B; b++) {
            for (int h = 0; h < H; h++) {
                double scale = Math.exp(-decayValues[h]);
                for (int row = 0; row < dv; row++) {
                    double sum = 0;
                    for (int col = 0; col < dk; col++) {
                        int at = ((b * H + h) * dv + row) * dk + col;
                        double updated = scale * stateBefore[at] + vv[(b * H + h) * dv + row] * kv[(b * H + h) * dk + col];
                        sum += qv[(b * H + h) * dk + col] * updated;
                    }
                    assertEquals(sum, outValues[(b * H + h) * dv + row], 1e-3,
                            "output [" + b + ",0," + h + "," + row + "] of a " + dk + "-wide key");
                }
            }
        }
    }

    // ── lightning_attention: prefill linear attention; state float32 by design ──
    @Test
    public void testLightningAttentionDoublePathRuns() {
        int B = 2, seq = 5, H = 2, d = 4;
        Nd4j.getRandom().setSeed(52L);
        INDArray q = Nd4j.rand(DataType.DOUBLE, B, seq, H, d);
        INDArray k = Nd4j.rand(DataType.DOUBLE, B, seq, H, d);
        INDArray v = Nd4j.rand(DataType.DOUBLE, B, seq, H, d);
        INDArray decay = Nd4j.rand(DataType.FLOAT, H).addi(0.1f);
        INDArray state = Nd4j.zeros(DataType.FLOAT, B, H, d, d);
        INDArray out = Nd4j.create(DataType.DOUBLE, B, seq, H, d);

        Nd4j.exec(DynamicCustomOp.builder("lightning_attention")
                .addInputs(q, k, v, decay, state).addOutputs(out).build());
        assertAllFinite(out, "lightning_attention double output must be finite");
        assertArrayEquals(new long[]{B, seq, H, d}, out.shape(), "lightning_attention output shape");
    }

    // The helpers walk key, value, the state, the decay rates and the output with the query's [batch, seqLen, numHeads,
    // headDim] and rewrite the state in place: an operand with smaller extents was read (and the state written) past its
    // end, so it is rejected.
    @Test
    public void testLightningAttentionRejectsOperandsOfOtherExtents() {
        int B = 2, seq = 5, H = 2, d = 4;
        Nd4j.getRandom().setSeed(53L);
        INDArray q = Nd4j.rand(DataType.FLOAT, B, seq, H, d);
        INDArray k = Nd4j.rand(DataType.FLOAT, B, seq, H, d);
        INDArray v = Nd4j.rand(DataType.FLOAT, B, seq, H, d);
        INDArray decay = Nd4j.rand(DataType.FLOAT, H).addi(0.1f);
        INDArray state = Nd4j.zeros(DataType.FLOAT, B, H, d, d);
        INDArray out = Nd4j.create(DataType.FLOAT, B, seq, H, d);

        // the well-formed call runs
        Nd4j.exec(DynamicCustomOp.builder("lightning_attention")
                .addInputs(q, k, v, decay, state).addOutputs(out).build());

        INDArray shortKey = Nd4j.rand(DataType.FLOAT, B, seq - 1, H, d);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("lightning_attention")
                .addInputs(q, shortKey, v, decay, state).addOutputs(out).build()));
        INDArray narrowValue = Nd4j.rand(DataType.FLOAT, B, seq, H, d - 1);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("lightning_attention")
                .addInputs(q, k, narrowValue, decay, state).addOutputs(out).build()));
        INDArray fewDecays = Nd4j.rand(DataType.FLOAT, H - 1).addi(0.1f);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("lightning_attention")
                .addInputs(q, k, v, fewDecays, state).addOutputs(out).build()));
        INDArray otherBatchState = Nd4j.zeros(DataType.FLOAT, B + 1, H, d, d);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("lightning_attention")
                .addInputs(q, k, v, decay, otherBatchState).addOutputs(out).build()));
        INDArray narrowState = Nd4j.zeros(DataType.FLOAT, B, H, d, d - 1);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("lightning_attention")
                .addInputs(q, k, v, decay, narrowState).addOutputs(out).build()));
        INDArray shortOut = Nd4j.create(DataType.FLOAT, B, seq - 1, H, d);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("lightning_attention")
                .addInputs(q, k, v, decay, state).addOutputs(shortOut).build()));
    }

    // The helpers walk every operand with the query's batch / numHeads / headDimK and the value's headDimV and rewrite
    // the state in place: an operand with smaller extents was read, and the state written, past its end.
    @Test
    public void testLinearAttentionDecodeRejectsOperandsOfOtherExtents() {
        int B = 2, H = 2, dk = 4, dv = 3;
        Nd4j.getRandom().setSeed(32L);
        INDArray q = Nd4j.rand(DataType.FLOAT, B, 1, H, dk);
        INDArray k = Nd4j.rand(DataType.FLOAT, B, 1, H, dk);
        INDArray v = Nd4j.rand(DataType.FLOAT, B, 1, H, dv);
        INDArray decay = Nd4j.rand(DataType.FLOAT, H).addi(0.1f);
        INDArray state = Nd4j.rand(DataType.FLOAT, B, H, dv, dk);
        INDArray out = Nd4j.create(DataType.FLOAT, B, 1, H, dv);

        // the well-formed call runs (the value width differs from the key's: headDimV != headDimK)
        Nd4j.exec(DynamicCustomOp.builder("linear_attention_decode")
                .addInputs(q, k, v, decay, state).addOutputs(out).build());

        INDArray narrowKey = Nd4j.rand(DataType.FLOAT, B, 1, H, dk - 1);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("linear_attention_decode")
                .addInputs(q, narrowKey, v, decay, state).addOutputs(out).build()));
        INDArray twoStepKey = Nd4j.rand(DataType.FLOAT, B, 2, H, dk);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("linear_attention_decode")
                .addInputs(q, twoStepKey, v, decay, state).addOutputs(out).build()));
        INDArray otherBatchValue = Nd4j.rand(DataType.FLOAT, B + 1, 1, H, dv);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("linear_attention_decode")
                .addInputs(q, k, otherBatchValue, decay, state).addOutputs(out).build()));
        INDArray fewDecays = Nd4j.rand(DataType.FLOAT, H - 1).addi(0.1f);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("linear_attention_decode")
                .addInputs(q, k, v, fewDecays, state).addOutputs(out).build()));
        // a state laid out [.., headDimK, headDimV] instead of [.., headDimV, headDimK]
        INDArray transposedState = Nd4j.rand(DataType.FLOAT, B, H, dk, dv);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("linear_attention_decode")
                .addInputs(q, k, v, decay, transposedState).addOutputs(out).build()));
        INDArray wideOut = Nd4j.create(DataType.FLOAT, B, 1, H, dv + 1);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("linear_attention_decode")
                .addInputs(q, k, v, decay, state).addOutputs(wideOut).build()));
    }

    // Key and value of other floating types than the query are converted to the query's, and an output of another type
    // receives the result converted; the state and the decay rates keep their own types.
    @Test
    public void testLinearAttentionDecodeKeyValueAndOutputOfOtherTypes() {
        int B = 2, H = 2, dk = 5, dv = 4;
        INDArray q = linearAttentionValues(DataType.DOUBLE, 611, -1, 1, B, 1, H, dk);
        INDArray k = linearAttentionValues(DataType.FLOAT, 612, -1, 1, B, 1, H, dk);
        INDArray v = linearAttentionValues(DataType.HALF, 613, -1, 1, B, 1, H, dv);
        INDArray decay = linearAttentionValues(DataType.FLOAT, 614, 0.1, 1.1, H);
        INDArray state = linearAttentionValues(DataType.FLOAT, 615, -1, 1, B, H, dv, dk);
        double[] stateBefore = linearAttentionDoubles(state);
        INDArray out = Nd4j.create(DataType.FLOAT, B, 1, H, dv);

        Nd4j.exec(DynamicCustomOp.builder("linear_attention_decode")
                .addInputs(q, k, v, decay, state).addOutputs(out).build());

        double[] qv = linearAttentionDoubles(q);
        double[] kv = linearAttentionDoubles(k);
        double[] vv = linearAttentionDoubles(v);
        double[] decayValues = linearAttentionDoubles(decay);
        double[] outValues = linearAttentionDoubles(out);
        double[] stateValues = linearAttentionDoubles(state);
        for (int b = 0; b < B; b++) {
            for (int h = 0; h < H; h++) {
                double scale = Math.exp(-decayValues[h]);
                for (int row = 0; row < dv; row++) {
                    double sum = 0;
                    for (int col = 0; col < dk; col++) {
                        int at = ((b * H + h) * dv + row) * dk + col;
                        double updated = scale * stateBefore[at]
                                + vv[(b * H + h) * dv + row] * kv[(b * H + h) * dk + col];
                        sum += qv[(b * H + h) * dk + col] * updated;
                        assertEquals(updated, stateValues[at], 1e-5 * Math.abs(updated) + 1e-6,
                                "state [" + b + "," + h + "," + row + "," + col + "]");
                    }
                    assertEquals(sum, outValues[(b * H + h) * dv + row], 1e-5 * Math.abs(sum) + 1e-6,
                            "output [" + b + ",0," + h + "," + row + "]");
                }
            }
        }
    }

    // ── top_k_renorm: softmax -> keep top-k -> renormalize; deterministic ──
    // Double path (AccType softmax/renorm accumulation) must run finite, renormalize each row
    // to 1, and track the float path. Gates the sampling-op AccType conversion.
    @Test
    public void testTopKRenormDoublePathRunsAndConsistent() {
        int B = 3, V = 128, k = 10;
        Nd4j.getRandom().setSeed(123L);
        INDArray logitsD = Nd4j.randn(DataType.DOUBLE, B, V);

        INDArray outD = Nd4j.create(DataType.DOUBLE, B, V);
        Nd4j.exec(DynamicCustomOp.builder("top_k_renorm")
                .addInputs(logitsD).addOutputs(outD).addIntegerArguments(k).build());
        assertAllFinite(outD, "top_k_renorm double output must be finite");
        for (int b = 0; b < B; b++)
            assertEquals(1.0, outD.getRow(b).sumNumber().doubleValue(), 1e-9,
                    "top_k_renorm row " + b + " must renormalize to 1");

        INDArray outF = Nd4j.create(DataType.FLOAT, B, V);
        Nd4j.exec(DynamicCustomOp.builder("top_k_renorm")
                .addInputs(logitsD.castTo(DataType.FLOAT)).addOutputs(outF).addIntegerArguments(k).build());
        double maxDiff = Transforms.abs(outD.sub(outF.castTo(DataType.DOUBLE))).maxNumber().doubleValue();
        log.info("top_k_renorm double-vs-float maxDiff = {}", maxDiff);
        assertTrue(maxDiff < 1e-3, "top_k_renorm double path must track float within tol (maxDiff=" + maxDiff + ")");
    }

    // ── top_p_renorm: softmax -> nucleus (cumprob >= p) -> renormalize; deterministic ──
    @Test
    public void testTopPRenormDoublePathRunsAndConsistent() {
        int B = 3, V = 128;
        double p = 0.9;
        Nd4j.getRandom().setSeed(321L);
        INDArray logitsD = Nd4j.randn(DataType.DOUBLE, B, V);

        INDArray outD = Nd4j.create(DataType.DOUBLE, B, V);
        Nd4j.exec(DynamicCustomOp.builder("top_p_renorm")
                .addInputs(logitsD).addOutputs(outD).addFloatingPointArguments(p).build());
        assertAllFinite(outD, "top_p_renorm double output must be finite");
        for (int b = 0; b < B; b++)
            assertEquals(1.0, outD.getRow(b).sumNumber().doubleValue(), 1e-9,
                    "top_p_renorm row " + b + " must renormalize to 1");

        INDArray outF = Nd4j.create(DataType.FLOAT, B, V);
        Nd4j.exec(DynamicCustomOp.builder("top_p_renorm")
                .addInputs(logitsD.castTo(DataType.FLOAT)).addOutputs(outF).addFloatingPointArguments(p).build());
        double maxDiff = Transforms.abs(outD.sub(outF.castTo(DataType.DOUBLE))).maxNumber().doubleValue();
        log.info("top_p_renorm double-vs-float maxDiff = {}", maxDiff);
        assertTrue(maxDiff < 1e-3, "top_p_renorm double path must track float within tol (maxDiff=" + maxDiff + ")");
    }

    /** top_k_renorm over one logits row of {@code type}: the row of probabilities, as doubles. */
    private static double[] topKRenormRow(DataType type, double[] logits, int k) {
        INDArray out = Nd4j.create(type, logits.length);
        Nd4j.exec(DynamicCustomOp.builder("top_k_renorm")
                .addInputs(Nd4j.createFromArray(logits).castTo(type)).addOutputs(out)
                .addIntegerArguments(k).build());
        return out.castTo(DataType.DOUBLE).toDoubleVector();
    }

    /** top_p_renorm over one logits row of {@code type}: the row of probabilities, as doubles. */
    private static double[] topPRenormRow(DataType type, double[] logits, double p) {
        INDArray out = Nd4j.create(type, logits.length);
        Nd4j.exec(DynamicCustomOp.builder("top_p_renorm")
                .addInputs(Nd4j.createFromArray(logits).castTo(type)).addOutputs(out)
                .addFloatingPointArguments(p).build());
        return out.castTo(DataType.DOUBLE).toDoubleVector();
    }

    // Every token tied with the K-th largest probability is kept (so more than K survive), on CPU and CUDA: which of
    // several equal probabilities an unstable sort happened to order before the K-th must not decide which is kept.
    @Test
    public void testTopKRenormKeepsEveryTokenTiedWithTheKthProbability() {
        // three logits tie for the maximum, so the 2nd largest probability equals the largest one
        double[] logits = {3.0, 3.0, 3.0, 1.0, 0.0, -1.0};
        double third = 1.0 / 3.0;
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT, DataType.HALF}) {
            double tol = type == DataType.HALF ? 1e-3 : 1e-6;
            assertArrayEquals(new double[]{third, third, third, 0.0, 0.0, 0.0}, topKRenormRow(type, logits, 2), tol,
                    "top_k_renorm " + type + " k=2 over a three-way tie for the maximum");
        }
    }

    // The nucleus keeps every token tied with its boundary token (the one at which the cumulative probability reaches
    // p), on CPU and CUDA, whatever order equal probabilities sort in.
    @Test
    public void testTopPRenormKeepsEveryTokenTiedWithTheBoundaryToken() {
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT, DataType.HALF}) {
            double tol = type == DataType.HALF ? 1e-3 : 1e-6;
            // the first of two tied maxima already reaches p = 0.4, and its twin ties with it
            assertArrayEquals(new double[]{0.5, 0.5, 0.0, 0.0, 0.0},
                    topPRenormRow(type, new double[]{2.0, 2.0, 0.0, -5.0, -5.0}, 0.4), tol,
                    "top_p_renorm " + type + " p=0.4 over two tied maxima");
            // four equal probabilities of 0.25: the nucleus ends at the second token and the others tie with it
            assertArrayEquals(new double[]{0.25, 0.25, 0.25, 0.25},
                    topPRenormRow(type, new double[]{0.0, 0.0, 0.0, 0.0}, 0.3), tol,
                    "top_p_renorm " + type + " p=0.3 over equal logits");
        }
    }

    // A -inf logit has probability exactly 0. sd_exp clamps its argument to [-88, 88], so exp(-inf - max) used to weigh
    // exp(-88): a tiny non-zero probability that a k reaching into the -inf tokens (or a k >= vocab, which only takes
    // the softmax) kept and renormalized.
    @Test
    public void testRenormMinusInfinityLogitsHaveProbabilityZero() {
        double minusInfinity = Double.NEGATIVE_INFINITY;
        double e = Math.exp(1.0);
        double high = e / (1.0 + e);      // softmax over the two finite logits (1, 2)
        double low = 1.0 / (1.0 + e);
        double[] logits = {1.0, 2.0, minusInfinity, minusInfinity};
        for (DataType type : new DataType[]{DataType.DOUBLE, DataType.FLOAT}) {
            for (int k : new int[]{3, 4, 9}) {      // 3: the K-th token is -inf; 4 and 9: k >= vocab, no filtering
                assertArrayEquals(new double[]{low, high, 0.0, 0.0}, topKRenormRow(type, logits, k), 1e-6,
                        "top_k_renorm " + type + " k=" + k + " over -inf logits");
            }
            assertArrayEquals(new double[]{low, high, 0.0, 0.0}, topPRenormRow(type, logits, 1.0), 1e-6,
                    "top_p_renorm " + type + " p=1 over -inf logits");
            // exact zero, not merely small: the whole point of the weight rule
            assertEquals(0.0, topKRenormRow(type, logits, 4)[2], "top_k_renorm " + type + " -inf logit, softmax only");
            assertEquals(0.0, topKRenormRow(type, logits, 3)[3], "top_k_renorm " + type + " -inf logit, K-th token");
        }
    }

    // The probabilities stay in the accumulator type until the row is stored: rounding them to a narrow type between
    // passes moves the kept set. Two probabilities (0.500025 and 0.499975) that both round to 0.5 in HALF and BFLOAT16
    // are still told apart, so k=1 keeps only the larger.
    @Test
    public void testTopKRenormNarrowTypesOrderProbabilitiesInTheAccumulator() {
        double[] logits = {0.0, -1.0e-4, -20.0, -20.0};
        for (DataType type : new DataType[]{DataType.HALF, DataType.BFLOAT16}) {
            assertArrayEquals(new double[]{1.0, 0.0, 0.0, 0.0}, topKRenormRow(type, logits, 1), 1e-3,
                    "top_k_renorm " + type + " k=1 over two near-equal probabilities");
        }
    }

    // The descriptor admits any floating output type: the helpers write the logits' type, so an output of another
    // type receives the row converted (float logits into a double output, double logits into a half output).
    @Test
    public void testTopKTopPRenormOutputOfAnotherFloatingType() {
        double[] logits = {3.0, 3.0, 1.0, 0.0};
        double[] expectedTopK = {0.5, 0.5, 0.0, 0.0};
        // p = 0.4: the first of the two tied maxima (probability ~0.47) reaches it, and its twin ties with it
        double[] expectedTopP = {0.5, 0.5, 0.0, 0.0};
        INDArray floatLogits = Nd4j.createFromArray(logits).castTo(DataType.FLOAT);
        INDArray doubleLogits = Nd4j.createFromArray(logits);

        INDArray topKDouble = Nd4j.create(DataType.DOUBLE, 4);
        Nd4j.exec(DynamicCustomOp.builder("top_k_renorm").addInputs(floatLogits).addOutputs(topKDouble)
                .addIntegerArguments(2).build());
        assertArrayEquals(expectedTopK, topKDouble.toDoubleVector(), 1e-6, "top_k_renorm float logits, double output");

        INDArray topKHalf = Nd4j.create(DataType.HALF, 4);
        Nd4j.exec(DynamicCustomOp.builder("top_k_renorm").addInputs(doubleLogits).addOutputs(topKHalf)
                .addIntegerArguments(2).build());
        assertArrayEquals(expectedTopK, topKHalf.castTo(DataType.DOUBLE).toDoubleVector(), 1e-3,
                "top_k_renorm double logits, half output");

        INDArray topPDouble = Nd4j.create(DataType.DOUBLE, 4);
        Nd4j.exec(DynamicCustomOp.builder("top_p_renorm").addInputs(floatLogits).addOutputs(topPDouble)
                .addFloatingPointArguments(0.4).build());
        assertArrayEquals(expectedTopP, topPDouble.toDoubleVector(), 1e-6, "top_p_renorm float logits, double output");

        INDArray topPHalf = Nd4j.create(DataType.HALF, 4);
        Nd4j.exec(DynamicCustomOp.builder("top_p_renorm").addInputs(doubleLogits).addOutputs(topPHalf)
                .addFloatingPointArguments(0.4).build());
        assertArrayEquals(expectedTopP, topPHalf.castTo(DataType.DOUBLE).toDoubleVector(), 1e-3,
                "top_p_renorm double logits, half output");
    }

    // The op rejects an output of another shape (the helpers write one probability per logit).
    @Test
    public void testRenormRejectsAnOutputOfAnotherShape() {
        INDArray logits = Nd4j.createFromArray(new double[]{3.0, 3.0, 1.0, 0.0}).castTo(DataType.FLOAT);
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("top_k_renorm")
                .addInputs(logits).addOutputs(Nd4j.create(DataType.FLOAT, 8)).addIntegerArguments(2).build()));
        assertThrows(RuntimeException.class, () -> Nd4j.exec(DynamicCustomOp.builder("top_p_renorm")
                .addInputs(logits).addOutputs(Nd4j.create(DataType.FLOAT, 8)).addFloatingPointArguments(0.4).build()));
    }

    // ── sampling_penalties (applyPenaltiesKernel): repetition/freq/presence penalties ──
    // minP=0 so only the deterministic penalty kernel runs; double path must track float.
    @Test
    public void testSamplingPenaltiesDoublePathConsistent() {
        int V = 96;
        Nd4j.getRandom().setSeed(11L);
        INDArray logitsD = Nd4j.randn(DataType.DOUBLE, 1, V);
        INDArray inputIds = Nd4j.createFromArray(new long[]{3L, 3L, 7L, 15L}).reshape(1, 4);  // token 3 repeated

        INDArray outD = Nd4j.create(DataType.DOUBLE, 1, V);
        Nd4j.exec(DynamicCustomOp.builder("sampling_penalties")
                .addInputs(logitsD, inputIds).addOutputs(outD)
                .addFloatingPointArguments(1.5, 0.1, 0.05, 0.0).build());   // rep, freq, pres, minP=0
        assertAllFinite(outD, "sampling_penalties double output must be finite");

        INDArray outF = Nd4j.create(DataType.FLOAT, 1, V);
        Nd4j.exec(DynamicCustomOp.builder("sampling_penalties")
                .addInputs(logitsD.castTo(DataType.FLOAT), inputIds).addOutputs(outF)
                .addFloatingPointArguments(1.5, 0.1, 0.05, 0.0).build());
        double maxDiff = Transforms.abs(outD.sub(outF.castTo(DataType.DOUBLE))).maxNumber().doubleValue();
        log.info("sampling_penalties double-vs-float maxDiff = {}", maxDiff);
        assertTrue(maxDiff < 1e-3, "sampling_penalties double path must track float within tol (maxDiff=" + maxDiff + ")");
    }

    // ── token_sample greedy (greedyArgmaxKernel): CANARY for the float-narrowing bug ──
    // idx 7 is the strict max only in DOUBLE (5.0 + 1e-9 rounds to 5.0 in float, tying idx 3).
    // An AccType (double) argmax returns 7; a float argmax would not resolve the tie to 7.
    @Test
    public void testTokenSampleGreedyDoubleArgmaxCanary() {
        int V = 64;
        INDArray logits = Nd4j.valueArrayOf(new long[]{1, V}, -10.0, DataType.DOUBLE);
        logits.putScalar(0, 3, 5.0);           // float-indistinguishable runner-up (earlier index)
        logits.putScalar(0, 7, 5.0 + 1e-9);    // true double max
        INDArray out = Nd4j.create(DataType.INT64, 1);

        Nd4j.exec(DynamicCustomOp.builder("token_sample")
                .addInputs(logits).addOutputs(out)
                .addFloatingPointArguments(0.0, 0.0)     // temperature=0 -> greedy
                .addIntegerArguments(0, 0).build());      // topK=0, seed=0
        long picked = out.getLong(0);
        log.info("token_sample greedy argmax picked idx {}", picked);
        assertEquals(7L, picked, "greedy argmax must resolve the double-only max at idx 7");
    }

    // ── token_sample sampling (tempTopKTopPSampleKernel): output stays in the top-k set ──
    @Test
    public void testTokenSampleTopKStaysInKeptSet() {
        int V = 64;
        INDArray logits = Nd4j.valueArrayOf(new long[]{1, V}, -20.0, DataType.DOUBLE);
        logits.putScalar(0, 3, 8.0);   // only idx 3 and 7 have meaningful mass
        logits.putScalar(0, 7, 7.5);
        for (int seed = 1; seed <= 40; seed++) {
            INDArray out = Nd4j.create(DataType.INT64, 1);
            Nd4j.exec(DynamicCustomOp.builder("token_sample")
                    .addInputs(logits).addOutputs(out)
                    .addFloatingPointArguments(1.0, 1.0)      // temperature=1, topP=1
                    .addIntegerArguments(2, seed).build());    // topK=2, seed
            long picked = out.getLong(0);
            assertTrue(picked == 3 || picked == 7,
                    "token_sample topK=2 must pick from {3,7}, got " + picked + " (seed " + seed + ")");
        }
    }

    // ── typical_p_filter (new op): deterministic entropy-deviation filter ──
    // Runs the double AccType path: no-op at 1.0, masks a proper subset at 0.5, output finite.
    @Test
    public void testTypicalPFilterDoublePath() {
        int V = 128;
        Nd4j.getRandom().setSeed(7L);
        INDArray logitsD = Nd4j.randn(DataType.DOUBLE, 1, V);

        INDArray noop = Nd4j.create(DataType.DOUBLE, 1, V);
        Nd4j.exec(DynamicCustomOp.builder("typical_p_filter")
                .addInputs(logitsD).addOutputs(noop).addFloatingPointArguments(1.0).build());
        assertTrue(Transforms.abs(noop.sub(logitsD)).maxNumber().doubleValue() < 1e-12,
                "typical_p_filter typicalP=1.0 must be an exact no-op");

        INDArray outD = Nd4j.create(DataType.DOUBLE, 1, V);
        Nd4j.exec(DynamicCustomOp.builder("typical_p_filter")
                .addInputs(logitsD).addOutputs(outD).addFloatingPointArguments(0.5).build());
        // masked tokens are -inf (generation masking convention); kept tokens are finite.
        assertTrue(outD.minNumber().doubleValue() < -1e30, "typical_p_filter must mask some tokens (-inf)");
        assertTrue(outD.maxNumber().doubleValue() > -1e30, "typical_p_filter must keep some tokens");
    }

    // ── xtc_filter (new op): Exclude Top Choices; xtcProbability=1.0 forces deterministic apply ──
    // Among above-threshold tokens {3,7,11}, XTC masks all but the lowest-probability one (11).
    @Test
    public void testXtcFilterDoublePathForceApply() {
        int V = 64;
        INDArray logits = Nd4j.valueArrayOf(new long[]{1, V}, -20.0, DataType.DOUBLE);
        logits.putScalar(0, 3, 5.0);    // p ~ 0.66
        logits.putScalar(0, 7, 4.0);    // p ~ 0.24
        logits.putScalar(0, 11, 3.0);   // p ~ 0.09  (lowest above-threshold -> kept)
        INDArray outD = Nd4j.create(DataType.DOUBLE, 1, V);

        Nd4j.exec(DynamicCustomOp.builder("xtc_filter")
                .addInputs(logits).addOutputs(outD)
                .addFloatingPointArguments(1.0, 0.05)   // xtcProbability=1 (force), xtcThreshold=0.05
                .addIntegerArguments(42).build());        // seed
        // excluded tokens are masked to -inf; the kept token stays finite.
        assertTrue(outD.getDouble(0, 3) < -1e30, "xtc_filter must exclude the top choice (idx 3)");
        assertTrue(outD.getDouble(0, 7) < -1e30, "xtc_filter must exclude idx 7");
        assertEquals(3.0, outD.getDouble(0, 11), 1e-12, "xtc_filter must keep the lowest above-threshold token (idx 11)");
    }
}
