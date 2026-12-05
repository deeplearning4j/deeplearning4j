/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.frameworks.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DoraMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DoraMatMulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FlashAttentionBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGemmSwigluBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GgmlQMatMulLoraBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GroupedQueryAttentionBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LohaMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LohaMatMulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LokrMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LokrMatMulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LoraMatMul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LoraMatMulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MultiLoraMatmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MultiLoraMatmulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.XwPlusBBp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Second-order gradient checks for the matmul/LoRA-family and attention Bp ops: {@code
 * doDiff} on each differentiates that op's own (already-backward) computation a second time,
 * given fixed per-output weights, and verifies the analytic result against GradCheckUtil's
 * numerical second derivative. Every case builds {@code loss = sum_i(bpOp.outputs()[i] *
 * w_i)} and calls {@code markAsLoss()}. Inputs are fixed, reproducible pseudo-random values
 * (never exactly zero) so the smooth matmul/softmax/sqrt formulas involved never hit a
 * singular point (e.g. DoRA's column norm, Softmax's row sum).
 */
public class SecondOrderGradientTestMatmulAttention extends BaseNd4jTestWithBackends {

    private DataType initialType;

    @BeforeEach
    public void before() {
        initialType = Nd4j.dataType();
        Nd4j.setDataType(DataType.DOUBLE);
    }

    @AfterEach
    public void after() {
        Nd4j.setDataType(initialType);
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("secondOrderOps")
    public void testSecondOrderGradient(Nd4jBackend backend, String opName, OpCase.Check check) {
        SameDiff sd = check.sdSupplier.get();
        assertTrue(check.run(sd), "Second-order gradient check failed for " + opName);
    }

    private static Stream<Arguments> secondOrderOps() {
        List<OpCase> cases = opCases();
        return BACKENDS.stream().flatMap(backend ->
                cases.stream().map(c -> Arguments.of(backend, c.name, c.check)));
    }

    private static final class OpCase {
        final String name;
        final Check check;

        OpCase(String name, Supplier<SameDiff> sdSupplier) {
            this.name = name;
            this.check = new Check(sdSupplier, false);
        }

        OpCase(String name, Supplier<SameDiff> sdSupplier, boolean looseTolerance) {
            this.name = name;
            this.check = new Check(sdSupplier, looseTolerance);
        }

        static final class Check {
            final Supplier<SameDiff> sdSupplier;
            final boolean looseTolerance;

            Check(Supplier<SameDiff> sdSupplier, boolean looseTolerance) {
                this.sdSupplier = sdSupplier;
                this.looseTolerance = looseTolerance;
            }

            boolean run(SameDiff sd) {
                if (looseTolerance) {
                    // GGML activations/LoRA side run in FLOAT (the op's own output dtype is
                    // hardcoded FLOAT regardless of input dtype), so finite differences need a
                    // bigger step and looser thresholds than the DOUBLE-precision default.
                    return GradCheckUtil.checkGradients(sd, null, 1e-3, 1e-2, 1e-4, false, false);
                }
                return GradCheckUtil.checkGradients(sd, null);
            }
        }
    }

    // ───────────────────────────── deterministic fixtures ─────────────────────────────

    private static INDArray rnd(DataType dtype, long seed, long... shape) {
        Random r = new Random(seed);
        long len = 1;
        for (long d : shape) {
            len *= d;
        }
        double[] data = new double[(int) len];
        for (int i = 0; i < data.length; i++) {
            double mag = 0.15 + r.nextDouble() * 0.55;
            data[i] = r.nextBoolean() ? mag : -mag;
        }
        INDArray arr = Nd4j.create(data, shape);
        return dtype == DataType.DOUBLE ? arr : arr.castTo(dtype);
    }

    /**
     * Wraps a constant as the output of a {@code reshape-to-its-own-shape}, so it is
     * {@code VariableType.ARRAY} (an op output) rather than {@code VariableType.VARIABLE} (a
     * bound leaf), exactly like a real model's bp-op inputs being earlier layers' outputs.
     * {@code SDVariable.getShape()} returns null for ARRAY type, so this is what actually
     * exercises the dynamic-shape code paths in each op's {@code doDiff} - a plain {@code
     * sd.var(...)} never triggers it since its shape is statically attached. Reshape (not an
     * arbitrary math op like tanh) preserves the exact value and dtype, so it is safe for
     * every input including integral/packed ones (e.g. adapterIds, GGML packed weights).
     */
    private static SDVariable av(SameDiff sd, String name, INDArray value) {
        SDVariable v = sd.var(name, value);
        return sd.reshape(v, v.shape());
    }

    private static final int Q8_0_BLOCK = 34;
    private static final int Q8_0_ELEMS = 32;

    /** Valid Q8_0 packed byte buffer for a logical [N, K] weight matrix (K % 32 == 0). */
    private static INDArray packedQ8_0(int n, int k, long seed) {
        int blocksPerRow = k / Q8_0_ELEMS;
        byte[] packed = new byte[n * blocksPerRow * Q8_0_BLOCK];
        Random r = new Random(seed);
        for (int row = 0; row < n; row++) {
            for (int b = 0; b < blocksPerRow; b++) {
                int off = (row * blocksPerRow + b) * Q8_0_BLOCK;
                float d = (r.nextFloat() * 0.4f + 0.1f) * (r.nextBoolean() ? 1 : -1);
                short dFp16 = floatToFp16(d);
                packed[off] = (byte) (dFp16 & 0xFF);
                packed[off + 1] = (byte) ((dFp16 >> 8) & 0xFF);
                for (int i = 0; i < Q8_0_ELEMS; i++) {
                    packed[off + 2 + i] = (byte) (r.nextInt(256) - 128);
                }
            }
        }
        INDArray arr = Nd4j.create(DataType.BYTE, packed.length);
        for (int i = 0; i < packed.length; i++) {
            arr.putScalar(i, packed[i]);
        }
        return arr;
    }

    private static short floatToFp16(float f) {
        int bits = Float.floatToIntBits(f);
        int sign = (bits >> 31) & 1;
        int exp = (bits >> 23) & 0xFF;
        int mant = bits & 0x7FFFFF;
        int fp16Exp = exp - 127 + 15;
        int fp16Mant = mant >> 13;
        if (fp16Exp <= 0) return (short) (sign << 15);
        if (fp16Exp >= 31) return (short) ((sign << 15) | 0x7C00);
        return (short) ((sign << 15) | (fp16Exp << 10) | fp16Mant);
    }

    private static SDVariable lossOf(SameDiff sd, SDVariable[] outs, long[]... weightShapes) {
        SDVariable loss = null;
        for (int i = 0; i < outs.length; i++) {
            SDVariable w = sd.var("w" + i, rnd(DataType.DOUBLE, 900 + i, weightShapes[i]));
            SDVariable term = outs[i].mul(w).sum();
            loss = loss == null ? term : loss.add(term);
        }
        loss.markAsLoss();
        return loss;
    }

    private static SDVariable dynamicLossOf(SameDiff sd, SDVariable[] outs) {
        SDVariable loss = null;
        for (SDVariable out : outs) {
            SDVariable positions = sd.range(sd.constant(0.0), sd.size(out).castTo(DataType.DOUBLE),
                    sd.constant(1.0), DataType.DOUBLE);
            SDVariable weights = positions.mul(0.017).add(0.15).reshape(sd.shape(out));
            SDVariable term = out.mul(weights).sum();
            loss = loss == null ? term : loss.add(term);
        }
        loss.markAsLoss();
        return loss;
    }

    // ───────────────────────────── op cases ─────────────────────────────

    private static List<OpCase> opCases() {
        List<OpCase> cases = new ArrayList<>();

        cases.add(new OpCase("XwPlusBBp", SecondOrderGradientTestMatmulAttention::buildXwPlusBBp));
        cases.add(new OpCase("LoraMatMulBp", SecondOrderGradientTestMatmulAttention::buildLoraMatMulBp));
        cases.add(new OpCase("LokrMatMulBp", SecondOrderGradientTestMatmulAttention::buildLokrMatMulBp));
        cases.add(new OpCase("LohaMatMulBp", SecondOrderGradientTestMatmulAttention::buildLohaMatMulBp));
        cases.add(new OpCase("DoraMatMulBp", SecondOrderGradientTestMatmulAttention::buildDoraMatMulBp));
        cases.add(new OpCase("FusedGemmSwigluBp", SecondOrderGradientTestMatmulAttention::buildFusedGemmSwigluBp));
        cases.add(new OpCase("MultiLoraMatmulBp", SecondOrderGradientTestMatmulAttention::buildMultiLoraMatmulBp));
        cases.add(new OpCase("GgmlQMatMulBp", SecondOrderGradientTestMatmulAttention::buildGgmlQMatMulBp, true));
        cases.add(new OpCase("GgmlQMatMulLoraBp", SecondOrderGradientTestMatmulAttention::buildGgmlQMatMulLoraBp, true));

        cases.add(new OpCase("FlashAttentionBp_causal", () -> buildFlashAttentionBp(true, 2, 2)));
        cases.add(new OpCase("FlashAttentionBp_nonCausal", () -> buildFlashAttentionBp(false, 2, 2)));
        cases.add(new OpCase("FlashAttentionBp_gqaShapes", () -> buildFlashAttentionBp(true, 4, 2)));

        cases.add(new OpCase("GroupedQueryAttentionBp_equalHeads_causal",
                () -> buildGroupedQueryAttentionBp(2, 2, true, 2, 2)));
        cases.add(new OpCase("GroupedQueryAttentionBp_fewerKvHeads_causal",
                () -> buildGroupedQueryAttentionBp(4, 2, true, 2, 2)));
        cases.add(new OpCase("GroupedQueryAttentionBp_fewerKvHeads_nonCausal",
                () -> buildGroupedQueryAttentionBp(4, 2, false, 2, 2)));
        cases.add(new OpCase("GroupedQueryAttentionBp_seqQNeSeqKV",
                () -> buildGroupedQueryAttentionBp(2, 2, true, 2, 3)));

        // ARRAY-typed inputs (every bp-op input is the output of an earlier op, not a bound
        // leaf var) - SDVariable.getShape() returns null for these, so these exercise the
        // dynamic-shape (sd.shape/sizeAt-based) code paths fixed in each op's doDiff.
        cases.add(new OpCase("XwPlusBBp_arrayInputs", SecondOrderGradientTestMatmulAttention::buildXwPlusBBpArrayInputs));
        cases.add(new OpCase("LoraMatMulBp_arrayInputs", SecondOrderGradientTestMatmulAttention::buildLoraMatMulBpArrayInputs));
        cases.add(new OpCase("LokrMatMulBp_arrayInputs", SecondOrderGradientTestMatmulAttention::buildLokrMatMulBpArrayInputs));
        cases.add(new OpCase("LohaMatMulBp_arrayInputs", SecondOrderGradientTestMatmulAttention::buildLohaMatMulBpArrayInputs));
        cases.add(new OpCase("DoraMatMulBp_arrayInputs", SecondOrderGradientTestMatmulAttention::buildDoraMatMulBpArrayInputs));
        cases.add(new OpCase("FusedGemmSwigluBp_arrayInputs", SecondOrderGradientTestMatmulAttention::buildFusedGemmSwigluBpArrayInputs));
        cases.add(new OpCase("MultiLoraMatmulBp_arrayInputs", SecondOrderGradientTestMatmulAttention::buildMultiLoraMatmulBpArrayInputs));
        cases.add(new OpCase("GgmlQMatMulBp_arrayInputs", SecondOrderGradientTestMatmulAttention::buildGgmlQMatMulBpArrayInputs, true));
        cases.add(new OpCase("GgmlQMatMulLoraBp_arrayInputs", SecondOrderGradientTestMatmulAttention::buildGgmlQMatMulLoraBpArrayInputs, true));
        cases.add(new OpCase("FlashAttentionBp_arrayInputs", SecondOrderGradientTestMatmulAttention::buildFlashAttentionBpArrayInputs));
        cases.add(new OpCase("GroupedQueryAttentionBp_arrayInputs", SecondOrderGradientTestMatmulAttention::buildGroupedQueryAttentionBpArrayInputs));

        return cases;
    }

    private static SameDiff buildXwPlusBBp() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", rnd(DataType.DOUBLE, 1, 2, 3));
        SDVariable weights = sd.var("weights", rnd(DataType.DOUBLE, 2, 2, 3));
        SDVariable bias = sd.var("bias", rnd(DataType.DOUBLE, 3, 2));
        SDVariable dldX = sd.var("dldX", rnd(DataType.DOUBLE, 4, 2, 2));
        XwPlusBBp op = new XwPlusBBp(sd, input, weights, bias, dldX, false, true);
        SDVariable[] outs = op.outputVariables();
        lossOf(sd, outs, new long[]{2, 3}, new long[]{2, 3}, new long[]{2}, new long[]{2, 2});
        return sd;
    }

    private static SameDiff buildLoraMatMulBp() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", rnd(DataType.DOUBLE, 10, 2, 3));
        SDVariable weight = sd.var("weight", rnd(DataType.DOUBLE, 11, 2, 3));
        SDVariable loraA = sd.var("loraA", rnd(DataType.DOUBLE, 12, 1, 3));
        SDVariable loraB = sd.var("loraB", rnd(DataType.DOUBLE, 13, 2, 1));
        SDVariable dOut = sd.var("dOut", rnd(DataType.DOUBLE, 14, 2, 2));
        LoraMatMulBp op = new LoraMatMulBp(sd, input, weight, loraA, loraB, dOut, 0.5, true);
        SDVariable[] outs = op.outputVariables();
        lossOf(sd, outs, new long[]{2, 3}, new long[]{2, 3}, new long[]{1, 3}, new long[]{2, 1}, new long[]{2, 2});
        return sd;
    }

    private static SameDiff buildLokrMatMulBp() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", rnd(DataType.DOUBLE, 20, 2, 4));
        SDVariable weight = sd.var("weight", rnd(DataType.DOUBLE, 21, 2, 4));
        SDVariable lokrC = sd.var("lokrC", rnd(DataType.DOUBLE, 22, 2, 2));
        SDVariable lokrA = sd.var("lokrA", rnd(DataType.DOUBLE, 23, 1, 2));
        SDVariable lokrB = sd.var("lokrB", rnd(DataType.DOUBLE, 24, 1, 1));
        SDVariable dOut = sd.var("dOut", rnd(DataType.DOUBLE, 25, 2, 2));
        LokrMatMulBp op = new LokrMatMulBp(sd, input, weight, lokrC, lokrA, lokrB, dOut, 0.5, 2, 2, true);
        SDVariable[] outs = op.outputVariables();
        lossOf(sd, outs, new long[]{2, 4}, new long[]{2, 4}, new long[]{2, 2}, new long[]{1, 2}, new long[]{1, 1}, new long[]{2, 2});
        return sd;
    }

    private static SameDiff buildLohaMatMulBp() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", rnd(DataType.DOUBLE, 30, 2, 3));
        SDVariable weight = sd.var("weight", rnd(DataType.DOUBLE, 31, 2, 3));
        SDVariable lohaA1 = sd.var("lohaA1", rnd(DataType.DOUBLE, 32, 1, 3));
        SDVariable lohaB1 = sd.var("lohaB1", rnd(DataType.DOUBLE, 33, 2, 1));
        SDVariable lohaA2 = sd.var("lohaA2", rnd(DataType.DOUBLE, 34, 1, 3));
        SDVariable lohaB2 = sd.var("lohaB2", rnd(DataType.DOUBLE, 35, 2, 1));
        SDVariable dOut = sd.var("dOut", rnd(DataType.DOUBLE, 36, 2, 2));
        LohaMatMulBp op = new LohaMatMulBp(sd, input, weight, lohaA1, lohaB1, lohaA2, lohaB2, dOut, 0.5, true);
        SDVariable[] outs = op.outputVariables();
        lossOf(sd, outs, new long[]{2, 3}, new long[]{2, 3}, new long[]{1, 3}, new long[]{2, 1}, new long[]{1, 3}, new long[]{2, 1}, new long[]{2, 2});
        return sd;
    }

    private static SameDiff buildDoraMatMulBp() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", rnd(DataType.DOUBLE, 40, 2, 3));
        SDVariable weight = sd.var("weight", rnd(DataType.DOUBLE, 41, 2, 3));
        SDVariable loraA = sd.var("loraA", rnd(DataType.DOUBLE, 42, 1, 3));
        SDVariable loraB = sd.var("loraB", rnd(DataType.DOUBLE, 43, 2, 1));
        SDVariable magnitude = sd.var("magnitude", rnd(DataType.DOUBLE, 44, 2));
        SDVariable dOut = sd.var("dOut", rnd(DataType.DOUBLE, 45, 2, 2));
        DoraMatMulBp op = new DoraMatMulBp(sd, input, weight, loraA, loraB, magnitude, dOut, 0.5, 1e-8);
        SDVariable[] outs = op.outputVariables();
        lossOf(sd, outs, new long[]{2, 3}, new long[]{2, 3}, new long[]{1, 3}, new long[]{2, 1}, new long[]{2}, new long[]{2, 2});
        return sd;
    }

    private static SameDiff buildFusedGemmSwigluBp() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.var("x", rnd(DataType.DOUBLE, 50, 2, 3));
        SDVariable wGate = sd.var("wGate", rnd(DataType.DOUBLE, 51, 3, 2));
        SDVariable wUp = sd.var("wUp", rnd(DataType.DOUBLE, 52, 3, 2));
        SDVariable gradOut = sd.var("gradOut", rnd(DataType.DOUBLE, 53, 2, 2));
        FusedGemmSwigluBp op = new FusedGemmSwigluBp(sd, x, wGate, wUp, gradOut);
        SDVariable[] outs = op.outputVariables();
        lossOf(sd, outs, new long[]{2, 3}, new long[]{3, 2}, new long[]{3, 2}, new long[]{2, 2});
        return sd;
    }

    private static SameDiff buildMultiLoraMatmulBp() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", rnd(DataType.DOUBLE, 60, 3, 2));
        SDVariable baseWeight = sd.var("baseWeight", rnd(DataType.DOUBLE, 61, 2, 2));
        SDVariable loraAWeights = sd.var("loraAWeights", rnd(DataType.DOUBLE, 62, 2, 2, 1));
        SDVariable loraBWeights = sd.var("loraBWeights", rnd(DataType.DOUBLE, 63, 2, 1, 2));
        SDVariable adapterIds = sd.var("adapterIds", Nd4j.createFromArray(new long[]{0L, 1L, 0L}));
        SDVariable gradOut = sd.var("gradOut", rnd(DataType.DOUBLE, 64, 3, 2));
        MultiLoraMatmulBp op = new MultiLoraMatmulBp(sd, input, baseWeight, loraAWeights, loraBWeights, adapterIds, gradOut, 0.5f);
        SDVariable[] outs = op.outputVariables();
        lossOf(sd, outs, new long[]{3, 2}, new long[]{2, 2}, new long[]{2, 2, 1}, new long[]{2, 1, 2}, new long[]{3}, new long[]{3, 2});
        return sd;
    }

    private static SameDiff buildGgmlQMatMulBp() {
        SameDiff sd = SameDiff.create();
        int m = 2;
        int n = 2;
        int k = 32;
        SDVariable activations = sd.var("activations", rnd(DataType.FLOAT, 70, m, k));
        SDVariable packedWeights = sd.var("packedWeights", packedQ8_0(n, k, 71));
        SDVariable gradOut = sd.var("gradOut", rnd(DataType.FLOAT, 72, m, n));
        GgmlQMatMulBp op = new GgmlQMatMulBp(sd, activations, packedWeights, gradOut, GgmlQMatMul.GGML_QUANT_Q8_0, n, k);
        SDVariable[] outs = op.outputVariables();
        dynamicLossOf(sd, outs);
        return sd;
    }

    private static SameDiff buildGgmlQMatMulLoraBp() {
        SameDiff sd = SameDiff.create();
        int m = 2;
        int n = 2;
        int k = 32;
        int rank = 1;
        SDVariable activations = sd.var("activations", rnd(DataType.FLOAT, 80, m, k));
        SDVariable packedWeights = sd.var("packedWeights", packedQ8_0(n, k, 81));
        SDVariable loraA = sd.var("loraA", rnd(DataType.FLOAT, 82, rank, k));
        SDVariable loraB = sd.var("loraB", rnd(DataType.FLOAT, 83, n, rank));
        SDVariable gradOut = sd.var("gradOut", rnd(DataType.FLOAT, 84, m, n));
        GgmlQMatMulLoraBp op = new GgmlQMatMulLoraBp(sd, activations, packedWeights, loraA, loraB, gradOut,
                0.5, GgmlQMatMul.GGML_QUANT_Q8_0, n, k);
        SDVariable[] outs = op.outputVariables();
        dynamicLossOf(sd, outs);
        return sd;
    }

    private static SameDiff buildFlashAttentionBp(boolean causal, int numHeads, int numKvHeads) {
        SameDiff sd = SameDiff.create();
        long batch = 1;
        long seqQ = 2;
        long seqKV = 2;
        long headDim = 2;
        SDVariable query = sd.var("query", rnd(DataType.DOUBLE, 100, batch, seqQ, numHeads, headDim));
        SDVariable key = sd.var("key", rnd(DataType.DOUBLE, 101, batch, seqKV, numKvHeads, headDim));
        SDVariable value = sd.var("value", rnd(DataType.DOUBLE, 102, batch, seqKV, numKvHeads, headDim));
        SDVariable gradOutput = sd.var("gradOutput", rnd(DataType.DOUBLE, 103, batch, seqQ, numHeads, headDim));
        FlashAttentionBp op = new FlashAttentionBp(sd, query, key, value, gradOutput, causal, 0.0);
        SDVariable[] outs = op.outputVariables();
        lossOf(sd, outs,
                new long[]{batch, seqQ, numHeads, headDim},
                new long[]{batch, seqKV, numKvHeads, headDim},
                new long[]{batch, seqKV, numKvHeads, headDim});
        return sd;
    }

    private static SameDiff buildGroupedQueryAttentionBp(int numHeads, int numKvHeads, boolean causal,
                                                           long seqQ, long seqKV) {
        SameDiff sd = SameDiff.create();
        long batch = 1;
        long headDim = 2;
        SDVariable query = sd.var("query", rnd(DataType.DOUBLE, 110, batch, seqQ, numHeads, headDim));
        SDVariable key = sd.var("key", rnd(DataType.DOUBLE, 111, batch, seqKV, numKvHeads, headDim));
        SDVariable value = sd.var("value", rnd(DataType.DOUBLE, 112, batch, seqKV, numKvHeads, headDim));
        SDVariable gradOutput = sd.var("gradOutput", rnd(DataType.DOUBLE, 113, batch, seqQ, numHeads, headDim));
        GroupedQueryAttentionBp op = new GroupedQueryAttentionBp(sd, query, key, value, gradOutput,
                numHeads, numKvHeads, causal, 0.0);
        SDVariable[] outs = op.outputVariables();
        lossOf(sd, outs,
                new long[]{batch, seqQ, numHeads, headDim},
                new long[]{batch, seqKV, numKvHeads, headDim},
                new long[]{batch, seqKV, numKvHeads, headDim});
        return sd;
    }

    // ───────────────────── ARRAY-typed-input variants (see av()) ─────────────────────

    private static SameDiff buildXwPlusBBpArrayInputs() {
        SameDiff sd = SameDiff.create();
        SDVariable input = av(sd, "input", rnd(DataType.DOUBLE, 1, 2, 3));
        SDVariable weights = av(sd, "weights", rnd(DataType.DOUBLE, 2, 2, 3));
        SDVariable bias = av(sd, "bias", rnd(DataType.DOUBLE, 3, 2));
        SDVariable dldX = av(sd, "dldX", rnd(DataType.DOUBLE, 4, 2, 2));
        XwPlusBBp op = new XwPlusBBp(sd, input, weights, bias, dldX, false, true);
        SDVariable[] outs = op.outputVariables();
        lossOf(sd, outs, new long[]{2, 3}, new long[]{2, 3}, new long[]{2}, new long[]{2, 2});
        return sd;
    }

    private static SameDiff buildLoraMatMulBpArrayInputs() {
        SameDiff sd = SameDiff.create();
        SDVariable input = av(sd, "input", rnd(DataType.DOUBLE, 10, 2, 3));
        SDVariable weight = av(sd, "weight", rnd(DataType.DOUBLE, 11, 2, 3));
        SDVariable loraA = av(sd, "loraA", rnd(DataType.DOUBLE, 12, 1, 3));
        SDVariable loraB = av(sd, "loraB", rnd(DataType.DOUBLE, 13, 2, 1));
        SDVariable dOut = av(sd, "dOut", rnd(DataType.DOUBLE, 14, 2, 2));
        LoraMatMulBp op = new LoraMatMulBp(sd, input, weight, loraA, loraB, dOut, 0.5, true);
        SDVariable[] outs = op.outputVariables();
        lossOf(sd, outs, new long[]{2, 3}, new long[]{2, 3}, new long[]{1, 3}, new long[]{2, 1}, new long[]{2, 2});
        return sd;
    }

    private static SameDiff buildLokrMatMulBpArrayInputs() {
        SameDiff sd = SameDiff.create();
        SDVariable input = av(sd, "input", rnd(DataType.DOUBLE, 20, 2, 4));
        SDVariable weight = av(sd, "weight", rnd(DataType.DOUBLE, 21, 2, 4));
        SDVariable lokrC = av(sd, "lokrC", rnd(DataType.DOUBLE, 22, 2, 2));
        SDVariable lokrA = av(sd, "lokrA", rnd(DataType.DOUBLE, 23, 1, 2));
        SDVariable lokrB = av(sd, "lokrB", rnd(DataType.DOUBLE, 24, 1, 1));
        SDVariable dOut = av(sd, "dOut", rnd(DataType.DOUBLE, 25, 2, 2));
        LokrMatMulBp op = new LokrMatMulBp(sd, input, weight, lokrC, lokrA, lokrB, dOut, 0.5, 2, 2, true);
        SDVariable[] outs = op.outputVariables();
        lossOf(sd, outs, new long[]{2, 4}, new long[]{2, 4}, new long[]{2, 2}, new long[]{1, 2}, new long[]{1, 1}, new long[]{2, 2});
        return sd;
    }

    private static SameDiff buildLohaMatMulBpArrayInputs() {
        SameDiff sd = SameDiff.create();
        SDVariable input = av(sd, "input", rnd(DataType.DOUBLE, 30, 2, 3));
        SDVariable weight = av(sd, "weight", rnd(DataType.DOUBLE, 31, 2, 3));
        SDVariable lohaA1 = av(sd, "lohaA1", rnd(DataType.DOUBLE, 32, 1, 3));
        SDVariable lohaB1 = av(sd, "lohaB1", rnd(DataType.DOUBLE, 33, 2, 1));
        SDVariable lohaA2 = av(sd, "lohaA2", rnd(DataType.DOUBLE, 34, 1, 3));
        SDVariable lohaB2 = av(sd, "lohaB2", rnd(DataType.DOUBLE, 35, 2, 1));
        SDVariable dOut = av(sd, "dOut", rnd(DataType.DOUBLE, 36, 2, 2));
        LohaMatMulBp op = new LohaMatMulBp(sd, input, weight, lohaA1, lohaB1, lohaA2, lohaB2, dOut, 0.5, true);
        SDVariable[] outs = op.outputVariables();
        lossOf(sd, outs, new long[]{2, 3}, new long[]{2, 3}, new long[]{1, 3}, new long[]{2, 1}, new long[]{1, 3}, new long[]{2, 1}, new long[]{2, 2});
        return sd;
    }

    private static SameDiff buildDoraMatMulBpArrayInputs() {
        SameDiff sd = SameDiff.create();
        SDVariable input = av(sd, "input", rnd(DataType.DOUBLE, 40, 2, 3));
        SDVariable weight = av(sd, "weight", rnd(DataType.DOUBLE, 41, 2, 3));
        SDVariable loraA = av(sd, "loraA", rnd(DataType.DOUBLE, 42, 1, 3));
        SDVariable loraB = av(sd, "loraB", rnd(DataType.DOUBLE, 43, 2, 1));
        SDVariable magnitude = av(sd, "magnitude", rnd(DataType.DOUBLE, 44, 2));
        SDVariable dOut = av(sd, "dOut", rnd(DataType.DOUBLE, 45, 2, 2));
        DoraMatMulBp op = new DoraMatMulBp(sd, input, weight, loraA, loraB, magnitude, dOut, 0.5, 1e-8);
        SDVariable[] outs = op.outputVariables();
        lossOf(sd, outs, new long[]{2, 3}, new long[]{2, 3}, new long[]{1, 3}, new long[]{2, 1}, new long[]{2}, new long[]{2, 2});
        return sd;
    }

    private static SameDiff buildFusedGemmSwigluBpArrayInputs() {
        SameDiff sd = SameDiff.create();
        SDVariable x = av(sd, "x", rnd(DataType.DOUBLE, 50, 2, 3));
        SDVariable wGate = av(sd, "wGate", rnd(DataType.DOUBLE, 51, 3, 2));
        SDVariable wUp = av(sd, "wUp", rnd(DataType.DOUBLE, 52, 3, 2));
        SDVariable gradOut = av(sd, "gradOut", rnd(DataType.DOUBLE, 53, 2, 2));
        FusedGemmSwigluBp op = new FusedGemmSwigluBp(sd, x, wGate, wUp, gradOut);
        SDVariable[] outs = op.outputVariables();
        lossOf(sd, outs, new long[]{2, 3}, new long[]{3, 2}, new long[]{3, 2}, new long[]{2, 2});
        return sd;
    }

    private static SameDiff buildMultiLoraMatmulBpArrayInputs() {
        SameDiff sd = SameDiff.create();
        SDVariable input = av(sd, "input", rnd(DataType.DOUBLE, 60, 3, 2));
        SDVariable baseWeight = av(sd, "baseWeight", rnd(DataType.DOUBLE, 61, 2, 2));
        SDVariable loraAWeights = av(sd, "loraAWeights", rnd(DataType.DOUBLE, 62, 2, 2, 1));
        SDVariable loraBWeights = av(sd, "loraBWeights", rnd(DataType.DOUBLE, 63, 2, 1, 2));
        SDVariable adapterIds = av(sd, "adapterIds", Nd4j.createFromArray(new long[]{0L, 1L, 0L}));
        SDVariable gradOut = av(sd, "gradOut", rnd(DataType.DOUBLE, 64, 3, 2));
        MultiLoraMatmulBp op = new MultiLoraMatmulBp(sd, input, baseWeight, loraAWeights, loraBWeights, adapterIds, gradOut, 0.5f);
        SDVariable[] outs = op.outputVariables();
        lossOf(sd, outs, new long[]{3, 2}, new long[]{2, 2}, new long[]{2, 2, 1}, new long[]{2, 1, 2}, new long[]{3}, new long[]{3, 2});
        return sd;
    }

    private static SameDiff buildGgmlQMatMulBpArrayInputs() {
        SameDiff sd = SameDiff.create();
        int m = 2;
        int n = 2;
        int k = 32;
        SDVariable activations = av(sd, "activations", rnd(DataType.FLOAT, 70, m, k));
        INDArray packedWeightsArr = packedQ8_0(n, k, 71);
        SDVariable packedWeights = av(sd, "packedWeights", packedWeightsArr);
        SDVariable gradOut = av(sd, "gradOut", rnd(DataType.FLOAT, 72, m, n));
        GgmlQMatMulBp op = new GgmlQMatMulBp(sd, activations, packedWeights, gradOut, GgmlQMatMul.GGML_QUANT_Q8_0, n, k);
        SDVariable[] outs = op.outputVariables();
        lossOf(sd, outs, new long[]{m, k}, new long[]{packedWeightsArr.length()}, new long[]{m, n});
        return sd;
    }

    private static SameDiff buildGgmlQMatMulLoraBpArrayInputs() {
        SameDiff sd = SameDiff.create();
        int m = 2;
        int n = 2;
        int k = 32;
        int rank = 1;
        SDVariable activations = av(sd, "activations", rnd(DataType.FLOAT, 80, m, k));
        INDArray packedWeightsArr = packedQ8_0(n, k, 81);
        SDVariable packedWeights = av(sd, "packedWeights", packedWeightsArr);
        SDVariable loraA = av(sd, "loraA", rnd(DataType.FLOAT, 82, rank, k));
        SDVariable loraB = av(sd, "loraB", rnd(DataType.FLOAT, 83, n, rank));
        SDVariable gradOut = av(sd, "gradOut", rnd(DataType.FLOAT, 84, m, n));
        GgmlQMatMulLoraBp op = new GgmlQMatMulLoraBp(sd, activations, packedWeights, loraA, loraB, gradOut,
                0.5, GgmlQMatMul.GGML_QUANT_Q8_0, n, k);
        SDVariable[] outs = op.outputVariables();
        lossOf(sd, outs, new long[]{m, k}, new long[]{packedWeightsArr.length()}, new long[]{rank, k}, new long[]{n, rank}, new long[]{m, n});
        return sd;
    }

    private static SameDiff buildFlashAttentionBpArrayInputs() {
        SameDiff sd = SameDiff.create();
        long batch = 1;
        long seqQ = 2;
        long seqKV = 2;
        long headDim = 2;
        int numHeads = 2;
        int numKvHeads = 2;
        SDVariable query = av(sd, "query", rnd(DataType.DOUBLE, 100, batch, seqQ, numHeads, headDim));
        SDVariable key = av(sd, "key", rnd(DataType.DOUBLE, 101, batch, seqKV, numKvHeads, headDim));
        SDVariable value = av(sd, "value", rnd(DataType.DOUBLE, 102, batch, seqKV, numKvHeads, headDim));
        SDVariable gradOutput = av(sd, "gradOutput", rnd(DataType.DOUBLE, 103, batch, seqQ, numHeads, headDim));
        FlashAttentionBp op = new FlashAttentionBp(sd, query, key, value, gradOutput, true, 0.0);
        SDVariable[] outs = op.outputVariables();
        lossOf(sd, outs,
                new long[]{batch, seqQ, numHeads, headDim},
                new long[]{batch, seqKV, numKvHeads, headDim},
                new long[]{batch, seqKV, numKvHeads, headDim});
        return sd;
    }

    private static SameDiff buildGroupedQueryAttentionBpArrayInputs() {
        SameDiff sd = SameDiff.create();
        long batch = 1;
        long seqQ = 2;
        long seqKV = 2;
        long headDim = 2;
        int numHeads = 4;
        int numKvHeads = 2;
        SDVariable query = av(sd, "query", rnd(DataType.DOUBLE, 110, batch, seqQ, numHeads, headDim));
        SDVariable key = av(sd, "key", rnd(DataType.DOUBLE, 111, batch, seqKV, numKvHeads, headDim));
        SDVariable value = av(sd, "value", rnd(DataType.DOUBLE, 112, batch, seqKV, numKvHeads, headDim));
        SDVariable gradOutput = av(sd, "gradOutput", rnd(DataType.DOUBLE, 113, batch, seqQ, numHeads, headDim));
        GroupedQueryAttentionBp op = new GroupedQueryAttentionBp(sd, query, key, value, gradOutput,
                numHeads, numKvHeads, true, 0.0);
        SDVariable[] outs = op.outputVariables();
        lossOf(sd, outs,
                new long[]{batch, seqQ, numHeads, headDim},
                new long[]{batch, seqKV, numKvHeads, headDim},
                new long[]{batch, seqKV, numKvHeads, headDim});
        return sd;
    }

    // ───────────────── lokr_matmul first-order gradcheck (forward op's own doDiff) ─────────────────

    /**
     * {@code LokrMatMul.doDiff} delegates to {@code LokrMatMulBp} (this family's own op, with the
     * real Kronecker-product gradients, the real base-weight gradient, and transposeWeight
     * honoured throughout), so this builds an actual SameDiff graph through {@code LokrMatMul}
     * itself and gradchecks it - including {@code weight} - for both {@code transposeWeight}
     * values. {@code input} stays a graph constant (an activation, not an adapter parameter) so
     * it is not itself gradchecked; keeping the base weight frozen during training is a
     * training-configuration choice (excluding it from the trainable-variable set), not a
     * property of this op's math.
     */
    private static SameDiff buildLokrMatMulFirstOrder(boolean transposeWeight) {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.constant("input", rnd(DataType.DOUBLE, 70, 2, 4));
        SDVariable weight = sd.var("weight", transposeWeight
                ? rnd(DataType.DOUBLE, 71, 2, 4)   // [out_features=2, in_features=4]
                : rnd(DataType.DOUBLE, 71, 4, 2)); // [in_features=4, out_features=2]
        SDVariable lokrC = sd.var("lokrC", rnd(DataType.DOUBLE, 72, 2, 2));
        SDVariable lokrA = sd.var("lokrA", rnd(DataType.DOUBLE, 73, 1, 2));
        SDVariable lokrB = sd.var("lokrB", rnd(DataType.DOUBLE, 74, 1, 1));
        LokrMatMul op = new LokrMatMul(sd, input, weight, lokrC, lokrA, lokrB, 2, 2, 0.5, transposeWeight);
        SDVariable out = op.outputVariable();
        SDVariable lossWeight = sd.constant("lossWeight", rnd(DataType.DOUBLE, 75, 2, 2));
        SDVariable loss = out.mul(lossWeight).sum();
        loss.markAsLoss();
        return sd;
    }

    @Test
    public void testLokrMatmulFirstOrderGradient() {
        for (boolean transposeWeight : new boolean[]{true, false}) {
            SameDiff sdCheck = buildLokrMatMulFirstOrder(transposeWeight);
            boolean ok = GradCheckUtil.checkGradients(sdCheck, null);
            assertTrue(ok, "LokrMatMul first-order gradcheck failed for weight/lokrA/lokrB/lokrC, transposeWeight="
                    + transposeWeight);
        }
    }

    // ───────────── loha_matmul / dora_matmul first-order gradcheck (forward ops' own doDiff) ─────────────

    /**
     * Gradchecks {@code LohaMatMul.doDiff} through the forward op for both weight layouts
     * ([out, in] when transposeWeight, [in, out] otherwise; in != out so a layout mix-up cannot
     * pass), including {@code weight} itself - freezing the base weight during training is a
     * training-configuration choice, not a property of this op's math.
     */
    private static SameDiff buildLohaMatMulFirstOrder(boolean transposeWeight) {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", rnd(DataType.DOUBLE, 80, 2, 3));
        SDVariable weight = sd.var("weight", transposeWeight
                ? rnd(DataType.DOUBLE, 81, 2, 3)
                : rnd(DataType.DOUBLE, 81, 3, 2));
        SDVariable lohaA1 = sd.var("lohaA1", rnd(DataType.DOUBLE, 82, 1, 3));
        SDVariable lohaB1 = sd.var("lohaB1", rnd(DataType.DOUBLE, 83, 2, 1));
        SDVariable lohaA2 = sd.var("lohaA2", rnd(DataType.DOUBLE, 84, 1, 3));
        SDVariable lohaB2 = sd.var("lohaB2", rnd(DataType.DOUBLE, 85, 2, 1));
        SDVariable out = new LohaMatMul(sd, input, weight, lohaA1, lohaB1, lohaA2, lohaB2, 0.5, transposeWeight)
                .outputVariable();
        SDVariable lossWeight = sd.constant("lossWeight", rnd(DataType.DOUBLE, 86, 2, 2));
        out.mul(lossWeight).sum().markAsLoss();
        return sd;
    }

    @Test
    public void testLohaMatmulFirstOrderGradient() {
        for (boolean transposeWeight : new boolean[]{true, false}) {
            SameDiff sd = buildLohaMatMulFirstOrder(transposeWeight);
            boolean ok = GradCheckUtil.checkGradients(sd, null);
            assertTrue(ok, "LohaMatMul first-order gradcheck failed, transposeWeight=" + transposeWeight);
        }
    }

    /**
     * Gradchecks {@code DoraMatMul.doDiff} through the forward op, including {@code weight}
     * itself (dLdWeight = dLdW_eff since W_eff = weight + scaling*(B@A) makes dWeff/dWeight the
     * identity) - freezing the base weight during training is a training-configuration choice,
     * not a property of this op's math.
     */
    private static SameDiff buildDoraMatMulFirstOrder() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", rnd(DataType.DOUBLE, 90, 2, 3));
        SDVariable weight = sd.var("weight", rnd(DataType.DOUBLE, 91, 2, 3));
        SDVariable loraA = sd.var("loraA", rnd(DataType.DOUBLE, 92, 1, 3));
        SDVariable loraB = sd.var("loraB", rnd(DataType.DOUBLE, 93, 2, 1));
        SDVariable magnitude = sd.var("magnitude", rnd(DataType.DOUBLE, 94, 2));
        SDVariable out = new DoraMatMul(sd, input, weight, loraA, loraB, magnitude, 0.5).outputVariable();
        SDVariable lossWeight = sd.constant("lossWeight", rnd(DataType.DOUBLE, 95, 2, 2));
        out.mul(lossWeight).sum().markAsLoss();
        return sd;
    }

    @Test
    public void testDoraMatmulFirstOrderGradient() {
        boolean ok = GradCheckUtil.checkGradients(buildDoraMatMulFirstOrder(), null);
        assertTrue(ok, "DoraMatMul first-order gradcheck failed for input/weight/loraA/loraB/magnitude");
    }

    // ───────────── lora_matmul first-order gradcheck (forward op's own unfused doDiff) ─────────────

    /**
     * Gradchecks {@code LoraMatMul.doDiff} through the forward op for both weight layouts
     * ([out, in] when transposeWeight, [in, out] otherwise; in=3 != out=2 so a layout mix-up
     * cannot pass), including {@code weight} itself - freezing the base weight during training
     * is a training-configuration choice, not a property of this op's math. Unlike the LoHa/LoKr/
     * DoRA forward ops, {@code LoraMatMul.doDiff} does not delegate to {@code LoraMatMulBp}; it
     * rebuilds the backward math directly with {@code sameDiff.mmul}/{@code transpose}, so this
     * exercises that unfused path specifically.
     */
    private static SameDiff buildLoraMatMulFirstOrder(boolean transposeWeight) {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", rnd(DataType.DOUBLE, 200, 2, 3));
        SDVariable weight = sd.var("weight", transposeWeight
                ? rnd(DataType.DOUBLE, 201, 2, 3)   // [out_features=2, in_features=3]
                : rnd(DataType.DOUBLE, 201, 3, 2)); // [in_features=3, out_features=2]
        SDVariable loraA = sd.var("loraA", rnd(DataType.DOUBLE, 202, 1, 3));
        SDVariable loraB = sd.var("loraB", rnd(DataType.DOUBLE, 203, 2, 1));
        SDVariable out = new LoraMatMul(sd, input, weight, loraA, loraB, 0.5, transposeWeight).outputVariable();
        SDVariable lossWeight = sd.constant("lossWeight", rnd(DataType.DOUBLE, 204, 2, 2));
        out.mul(lossWeight).sum().markAsLoss();
        return sd;
    }

    @Test
    public void testLoraMatmulFirstOrderGradient() {
        for (boolean transposeWeight : new boolean[]{true, false}) {
            SameDiff sd = buildLoraMatMulFirstOrder(transposeWeight);
            boolean ok = GradCheckUtil.checkGradients(sd, null);
            assertTrue(ok, "LoraMatMul first-order gradcheck failed, transposeWeight=" + transposeWeight);
        }
    }

    /**
     * Rank-3 {@code [B, S, in_features]} activation case for {@code LoraMatMul.doDiff}'s own
     * flatten-to-2D/reshape-back path (default {@code transposeWeight=true}; the transposeWeight
     * branch itself is already covered at rank 2 above), including {@code weight} itself.
     */
    private static SameDiff buildLoraMatMulFirstOrderRank3() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", rnd(DataType.DOUBLE, 210, 2, 2, 3)); // [B=2, S=2, in=3]
        SDVariable weight = sd.var("weight", rnd(DataType.DOUBLE, 211, 2, 3));  // [out=2, in=3]
        SDVariable loraA = sd.var("loraA", rnd(DataType.DOUBLE, 212, 1, 3));
        SDVariable loraB = sd.var("loraB", rnd(DataType.DOUBLE, 213, 2, 1));
        SDVariable out = new LoraMatMul(sd, input, weight, loraA, loraB, 0.5).outputVariable();
        SDVariable lossWeight = sd.constant("lossWeight", rnd(DataType.DOUBLE, 214, 2, 2, 2));
        out.mul(lossWeight).sum().markAsLoss();
        return sd;
    }

    @Test
    public void testLoraMatmulFirstOrderGradientRank3() {
        boolean ok = GradCheckUtil.checkGradients(buildLoraMatMulFirstOrderRank3(), null);
        assertTrue(ok, "LoraMatMul first-order gradcheck failed for rank-3 input");
    }

    // ───────────── multi_lora_matmul first-order gradcheck (forward op's own doDiff) ─────────────

    /**
     * Gradchecks {@code MultiLoraMatmul.doDiff} through the forward op, including
     * {@code baseWeight} itself. {@code multi_lora_matmul_bp} has only 3 outputs (dX, dLoraA,
     * dLoraB) and no dBase, so {@code MultiLoraMatmul.doDiff} computes dBase directly from the
     * base path ({@code input^T@gradOut}, since the forward is a plain {@code Y=X@W} with no
     * transposeWeight option) - freezing baseWeight during training is a training-configuration
     * choice (excluding it from the trainable-variable set), not a property of this op's math.
     * adapterIds is discrete (INT64) and is automatically excluded by GradCheckUtil, the same way
     * it already is for the {@code MultiLoraMatmulBp} second-order case above.
     */
    private static SameDiff buildMultiLoraMatmulFirstOrder() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.var("input", rnd(DataType.DOUBLE, 220, 3, 3));          // [B=3, I=3]
        SDVariable baseWeight = sd.var("baseWeight", rnd(DataType.DOUBLE, 221, 3, 2)); // [I=3, O=2]
        SDVariable loraA = sd.var("loraA", rnd(DataType.DOUBLE, 222, 2, 3, 1));        // [A=2, I=3, R=1]
        SDVariable loraB = sd.var("loraB", rnd(DataType.DOUBLE, 223, 2, 1, 2));        // [A=2, R=1, O=2]
        SDVariable adapterIds = sd.var("adapterIds", Nd4j.createFromArray(new long[]{0L, 1L, 0L}));
        SDVariable out = new MultiLoraMatmul(sd, input, baseWeight, loraA, loraB, adapterIds, 0.5).outputVariable();
        SDVariable lossWeight = sd.constant("lossWeight", rnd(DataType.DOUBLE, 224, 3, 2));
        out.mul(lossWeight).sum().markAsLoss();
        return sd;
    }

    @Test
    public void testMultiLoraMatmulFirstOrderGradient() {
        boolean ok = GradCheckUtil.checkGradients(buildMultiLoraMatmulFirstOrder(), null);
        assertTrue(ok, "MultiLoraMatmul first-order gradcheck failed for input/baseWeight/loraA/loraB");
    }
}
