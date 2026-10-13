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
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.backends;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Op-level coverage for {@code VulkanKernelRecipe::GENERAL_DOT_PRODUCT_ATTENTION_V2_BP}: the
 * Vulkan general stages 26-29 (DPA2_ROWS, DPA2_DQ, DPA2_DKV, DPA2_DBIAS) that lower
 * {@code dot_product_attention_v2_bp} (admission in {@code VulkanSegmentRecorder.cpp}
 * buildDotProductAttentionV2Bp, kernels in {@code VulkanOpLowerings.cpp}).
 *
 * <p>Every case runs the op eagerly on the Vulkan backend - an inadmissible call fails at the
 * recordability boundary, there is no host fallback - and compares dq / dv / dk / dBias with a
 * pure-Java port of the CPU helper {@code FlashAttentionHelper::backward4D} (the "manual CPU
 * oracle" convention of the other Vulkan op suites): the forward's logits or the recomputed
 * {@code scale * q.k + bias + exclusion(valueMask)} with the right-aligned causal bound, the
 * masked softmax (a fully excluded row is all zero), the replayed keep mask scaled by
 * {@code 1 / (1 - p)}, {@code dL = P * (dP - rowsum(dP * P))}, the GQA head-group sums for dk / dv
 * and dBias summed over the bias's broadcast dimensions.</p>
 *
 * <p>Covered: ranks 2, 3 and 4 (rank 2 is the batch-1 lift, rank 3 the unit head axis), GQA,
 * value width != key width, value masks (BOOL, INT32, a fully masked batch), biases (rank 4
 * broadcast over the batch, the flipped ONNX {@code [seqKV, seqQ]} form, a key extent wider than
 * seqKV whose unread columns get zero gradient, rank 0), training dropout with a BOOL or float
 * keep mask, the forward's logits present (with excluded entries) or absent, causal with
 * seqQ &lt; seqKV and seqQ == seqKV, FLOAT (f32 accumulation) and DOUBLE (f64 accumulation; skipped on a
 * selected device that does not enable shaderFloat64/shaderInt64, see {@link VulkanTestDevices#assumeFp64}).</p>
 */
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan dot_product_attention_v2_bp: parity with the CPU backward")
public class VulkanDotProductAttentionV2BpTest {

    private static final String VULKAN_BINDINGS_CLASS = "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan";
    private static final double FLOAT_TOLERANCE = 2e-4;
    private static final double DOUBLE_TOLERANCE = 1e-9;

    /** The device every case runs on; DOUBLE cases are gated on its enabled fp64 features. */
    private static VulkanTestDevices.Selection selection;

    @BeforeAll
    static void setup() {
        assertNotNull(Nd4j.getBackend(), "The Vulkan test profile did not initialize an ND4J backend");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "The Vulkan test profile did not initialize NativeOps");
        assertEquals(VULKAN_BINDINGS_CLASS, activeOps.getClass().getName(),
                "This suite must run through the Vulkan backend");
        NativeOps nativeOps = MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertSame(activeOps, nativeOps,
                "NativeOpsHolder and the multi-backend registry must share one Vulkan binding");
        selection = VulkanTestDevices.select(nativeOps);
        assertNotNull(selection, "This suite requires an enumerated Vulkan device");
        selection.activate();
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Cases
    // ─────────────────────────────────────────────────────────────────────────────

    /**
     * Rank 4, GQA (4 query heads over 2 kv heads), value width 3 != key width 4, recomputed logits
     * with right-aligned causal (seqQ 3 &lt; seqKV 5), a BOOL value mask that excludes batch 1
     * entirely, a [1, H, Sq, KV] bias (dBias sums over the batch) and training dropout replaying a
     * BOOL keep mask. FLOAT.
     */
    @Test
    @DisplayName("rank 4 GQA, Dv != D, causal, value mask, batch-broadcast bias, dropout (FLOAT)")
    void testRank4GqaRecomputedLogits() {
        Geometry g = new Geometry(2, 3, 5, 4, 2, 4, 3);
        DataType dt = DataType.FLOAT;
        Random rng = new Random(271828L);
        double[] q = values(rng, g.batch * g.querySteps * g.heads * g.headDim, dt);
        double[] k = values(rng, g.batch * g.kvSteps * g.kvHeads * g.headDim, dt);
        double[] v = values(rng, g.batch * g.kvSteps * g.kvHeads * g.valueDim, dt);
        double[] eps = values(rng, g.batch * g.querySteps * g.heads * g.valueDim, dt);
        double[] bias = values(rng, g.heads * g.querySteps * g.kvSteps, dt);
        boolean[] mask = new boolean[g.batch * g.kvSteps];
        for (int kv = 0; kv < g.kvSteps; kv++) mask[kv] = kv != 1;   // batch 0: key 1 excluded
        // batch 1: every key excluded (fully masked rows)
        boolean[] keep = keepMask(rng, g.aux());
        double p = 0.25;
        double scaleArg = 0.7;

        Oracle oracle = new Oracle(g, q, k, v, eps, effectiveScale(scaleArg, g.headDim));
        oracle.causal = true;
        oracle.keep = toDouble(keep);
        oracle.dropout = true;
        oracle.keepScale = 1.0 / (1.0 - p);
        oracle.kept = (b, h, qi, kv) -> mask[b * g.kvSteps + kv];
        oracle.bias = bias;
        oracle.biasIndex = (b, h, qi, kv) -> (h * g.querySteps + qi) * g.kvSteps + kv;
        double[][] expected = oracle.run();

        try (INDArray qa = Nd4j.create(q, new long[]{g.batch, g.querySteps, g.heads, g.headDim}, dt);
             INDArray ka = Nd4j.create(k, new long[]{g.batch, g.kvSteps, g.kvHeads, g.headDim}, dt);
             INDArray va = Nd4j.create(v, new long[]{g.batch, g.kvSteps, g.kvHeads, g.valueDim}, dt);
             INDArray ea = Nd4j.create(eps, new long[]{g.batch, g.querySteps, g.heads, g.valueDim}, dt);
             INDArray keepArr = Nd4j.createFromArray(keep).reshape(g.batch, g.heads, g.querySteps, g.kvSteps);
             INDArray maskArr = Nd4j.createFromArray(mask).reshape(g.batch, g.kvSteps);
             INDArray biasArr = Nd4j.create(bias, new long[]{1, g.heads, g.querySteps, g.kvSteps}, dt)) {
            INDArray[] grads = execBp(qa, va, ka, null, ea, keepArr, maskArr, biasArr, scaleArg, p, true, true);
            assertGradients(expected, grads, qa, va, ka, biasArr, FLOAT_TOLERANCE, "rank-4 GQA recomputed");
            for (int i = 0; i < 3; i++) {
                double[] got = grads[i].get(NDArrayIndex.point(1)).dup().toDoubleVector();
                for (double x : got) assertEquals(0.0, x, 0.0, "fully masked batch must have zero gradient " + i);
            }
        }
    }

    /**
     * Rank 4, DOUBLE: the forward's logits (with excluded -inf entries and a fully excluded row) are
     * input 5, so neither the causal mask nor the bias is re-applied, while the flipped ONNX
     * [seqKV, seqQ] bias still receives dBias (summed over batch and heads). Dropout replays a
     * DOUBLE keep mask. GQA with value width == key width.
     */
    @Test
    @DisplayName("rank 4 forward logits, flipped ONNX bias gradient, float keep mask (DOUBLE)")
    void testRank4ForwardLogitsFlippedBias() {
        Geometry g = new Geometry(2, 3, 5, 2, 1, 3, 3);
        DataType dt = DataType.DOUBLE;
        VulkanTestDevices.assumeFp64For(selection, dt);
        Random rng = new Random(314159L);
        double[] q = values(rng, g.batch * g.querySteps * g.heads * g.headDim, dt);
        double[] k = values(rng, g.batch * g.kvSteps * g.kvHeads * g.headDim, dt);
        double[] v = values(rng, g.batch * g.kvSteps * g.kvHeads * g.valueDim, dt);
        double[] eps = values(rng, g.batch * g.querySteps * g.heads * g.valueDim, dt);
        double[] logits = values(rng, g.aux(), dt);
        for (int n = 0; n < logits.length; n += 7) logits[n] = Double.NEGATIVE_INFINITY;
        for (int kv = 0; kv < g.kvSteps; kv++) logits[kv] = Double.NEGATIVE_INFINITY;   // row (0, 0, 0)
        double[] bias = values(rng, g.kvSteps * g.querySteps, dt);
        double[] keep = toDouble(keepMask(rng, g.aux()));
        double p = 0.4;
        double scaleArg = 0.0;   // 1 / sqrt(headDim); unused with forward logits

        Oracle oracle = new Oracle(g, q, k, v, eps, effectiveScale(scaleArg, g.headDim));
        oracle.logits = logits;
        oracle.keep = keep;
        oracle.dropout = true;
        oracle.keepScale = 1.0 / (1.0 - p);
        oracle.bias = bias;
        oracle.biasApplied = false;
        oracle.biasIndex = (b, h, qi, kv) -> kv * g.querySteps + qi;
        double[][] expected = oracle.run();

        try (INDArray qa = Nd4j.create(q, new long[]{g.batch, g.querySteps, g.heads, g.headDim}, dt);
             INDArray ka = Nd4j.create(k, new long[]{g.batch, g.kvSteps, g.kvHeads, g.headDim}, dt);
             INDArray va = Nd4j.create(v, new long[]{g.batch, g.kvSteps, g.kvHeads, g.valueDim}, dt);
             INDArray ea = Nd4j.create(eps, new long[]{g.batch, g.querySteps, g.heads, g.valueDim}, dt);
             INDArray logitsArr = Nd4j.create(logits, new long[]{g.batch, g.heads, g.querySteps, g.kvSteps}, dt);
             INDArray keepArr = Nd4j.create(keep, new long[]{g.batch, g.heads, g.querySteps, g.kvSteps}, dt);
             INDArray biasArr = Nd4j.create(bias, new long[]{g.kvSteps, g.querySteps}, dt)) {
            INDArray[] grads = execBp(qa, va, ka, logitsArr, ea, keepArr, null, biasArr, scaleArg, p, true, true);
            assertGradients(expected, grads, qa, va, ka, biasArr, DOUBLE_TOLERANCE, "rank-4 forward logits");
        }
    }

    /**
     * Rank 3 [batch, seq, features] (unit head axis), value width 2 != key width 4, causal with
     * seqQ == seqKV, an INT32 value mask, a rank-0 bias (dBias is the sum of every dL), no dropout,
     * the default scale. FLOAT.
     */
    @Test
    @DisplayName("rank 3, causal seqQ == seqKV, INT32 value mask, rank-0 bias (FLOAT)")
    void testRank3ScalarBias() {
        Geometry g = new Geometry(2, 4, 4, 1, 1, 4, 2);
        DataType dt = DataType.FLOAT;
        Random rng = new Random(161803L);
        double[] q = values(rng, g.batch * g.querySteps * g.headDim, dt);
        double[] k = values(rng, g.batch * g.kvSteps * g.headDim, dt);
        double[] v = values(rng, g.batch * g.kvSteps * g.valueDim, dt);
        double[] eps = values(rng, g.batch * g.querySteps * g.valueDim, dt);
        double biasValue = (float) 0.375;
        int[] mask = new int[g.batch * g.kvSteps];
        for (int i = 0; i < mask.length; i++) mask[i] = (i % 3 == 2) ? 0 : 5;
        double scaleArg = 0.0;

        Oracle oracle = new Oracle(g, q, k, v, eps, effectiveScale(scaleArg, g.headDim));
        oracle.causal = true;
        oracle.kept = (b, h, qi, kv) -> mask[b * g.kvSteps + kv] != 0;
        oracle.bias = new double[]{biasValue};
        oracle.biasIndex = (b, h, qi, kv) -> 0;
        double[][] expected = oracle.run();

        try (INDArray qa = Nd4j.create(q, new long[]{g.batch, g.querySteps, g.headDim}, dt);
             INDArray ka = Nd4j.create(k, new long[]{g.batch, g.kvSteps, g.headDim}, dt);
             INDArray va = Nd4j.create(v, new long[]{g.batch, g.kvSteps, g.valueDim}, dt);
             INDArray ea = Nd4j.create(eps, new long[]{g.batch, g.querySteps, g.valueDim}, dt);
             INDArray maskArr = Nd4j.createFromArray(mask).reshape(g.batch, g.kvSteps);
             INDArray biasArr = Nd4j.scalar(dt, biasValue)) {
            INDArray[] grads = execBp(qa, va, ka, null, ea, null, maskArr, biasArr, scaleArg, 0.0, true, false);
            assertGradients(expected, grads, qa, va, ka, biasArr, FLOAT_TOLERANCE, "rank-3 scalar bias");
        }
    }

    /**
     * Rank 2 [seq, features] (the batch-1 lift), DOUBLE, right-aligned causal (seqQ 3 &lt; seqKV 4),
     * a [seqQ, seqKV + 2] bias whose key extent is wider than seqKV (only the first seqKV columns
     * are read; the others get zero gradient), training dropout with a DOUBLE keep mask, value
     * width 5 != key width 2.
     */
    @Test
    @DisplayName("rank 2, wider bias, causal, dropout (DOUBLE)")
    void testRank2WiderBias() {
        Geometry g = new Geometry(1, 3, 4, 1, 1, 2, 5);
        DataType dt = DataType.DOUBLE;
        VulkanTestDevices.assumeFp64For(selection, dt);
        Random rng = new Random(141421L);
        double[] q = values(rng, g.querySteps * g.headDim, dt);
        double[] k = values(rng, g.kvSteps * g.headDim, dt);
        double[] v = values(rng, g.kvSteps * g.valueDim, dt);
        double[] eps = values(rng, g.querySteps * g.valueDim, dt);
        int keyExtent = g.kvSteps + 2;
        double[] bias = values(rng, g.querySteps * keyExtent, dt);
        double[] keep = toDouble(keepMask(rng, g.aux()));
        double p = 0.3;
        double scaleArg = 1.25;

        Oracle oracle = new Oracle(g, q, k, v, eps, effectiveScale(scaleArg, g.headDim));
        oracle.causal = true;
        oracle.keep = keep;
        oracle.dropout = true;
        oracle.keepScale = 1.0 / (1.0 - p);
        oracle.bias = bias;
        oracle.biasIndex = (b, h, qi, kv) -> qi * keyExtent + kv;
        double[][] expected = oracle.run();
        for (int qi = 0; qi < g.querySteps; qi++) {
            for (int kv = g.kvSteps; kv < keyExtent; kv++) {
                assertEquals(0.0, expected[3][qi * keyExtent + kv], 0.0, "oracle: unread bias column");
            }
        }

        try (INDArray qa = Nd4j.create(q, new long[]{g.querySteps, g.headDim}, dt);
             INDArray ka = Nd4j.create(k, new long[]{g.kvSteps, g.headDim}, dt);
             INDArray va = Nd4j.create(v, new long[]{g.kvSteps, g.valueDim}, dt);
             INDArray ea = Nd4j.create(eps, new long[]{g.querySteps, g.valueDim}, dt);
             INDArray keepArr = Nd4j.create(keep, new long[]{g.querySteps, g.kvSteps}, dt);
             INDArray biasArr = Nd4j.create(bias, new long[]{g.querySteps, keyExtent}, dt)) {
            INDArray[] grads = execBp(qa, va, ka, null, ea, keepArr, null, biasArr, scaleArg, p, true, true);
            assertGradients(expected, grads, qa, va, ka, biasArr, DOUBLE_TOLERANCE, "rank-2 wider bias");
        }
    }

    /**
     * Inference (training false) ignores the dropout probability and the keep mask: the backward
     * is the plain softmax gradient. Rank 4, GQA, no bias (three outputs). FLOAT.
     */
    @Test
    @DisplayName("inference ignores dropout; three outputs without a bias (FLOAT)")
    void testInferenceIgnoresDropout() {
        Geometry g = new Geometry(1, 2, 3, 4, 2, 2, 3);
        DataType dt = DataType.FLOAT;
        Random rng = new Random(577215L);
        double[] q = values(rng, g.batch * g.querySteps * g.heads * g.headDim, dt);
        double[] k = values(rng, g.batch * g.kvSteps * g.kvHeads * g.headDim, dt);
        double[] v = values(rng, g.batch * g.kvSteps * g.kvHeads * g.valueDim, dt);
        double[] eps = values(rng, g.batch * g.querySteps * g.heads * g.valueDim, dt);
        double scaleArg = 0.5;

        Oracle oracle = new Oracle(g, q, k, v, eps, effectiveScale(scaleArg, g.headDim));
        double[][] expected = oracle.run();

        try (INDArray qa = Nd4j.create(q, new long[]{g.batch, g.querySteps, g.heads, g.headDim}, dt);
             INDArray ka = Nd4j.create(k, new long[]{g.batch, g.kvSteps, g.kvHeads, g.headDim}, dt);
             INDArray va = Nd4j.create(v, new long[]{g.batch, g.kvSteps, g.kvHeads, g.valueDim}, dt);
             INDArray ea = Nd4j.create(eps, new long[]{g.batch, g.querySteps, g.heads, g.valueDim}, dt)) {
            INDArray[] grads = execBp(qa, va, ka, null, ea, null, null, null, scaleArg, 0.5, false, false);
            assertEquals(3, grads.length, "dq, dv, dk without a bias");
            assertGradients(expected, grads, qa, va, ka, null, FLOAT_TOLERANCE, "inference");
        }
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Execution and assertions
    // ─────────────────────────────────────────────────────────────────────────────

    /**
     * dot_product_attention_v2_bp inputs: 0 q, 1 v, 2 k, 3 forward output, 4 forward weights,
     * 5 logits, 6 eps, 7 keep mask, 8 query mask, 9 value mask, 10 bias; T {scale, p};
     * B {causal, training}. Unused optional slots are empty arrays.
     */
    private static INDArray[] execBp(INDArray q, INDArray v, INDArray k, INDArray logits, INDArray eps,
                                     INDArray keep, INDArray vMask, INDArray bias, double scale, double p,
                                     boolean causal, boolean training) {
        DataType dt = q.dataType();
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("dot_product_attention_v2_bp")
                .addInputs(q, v, k, Nd4j.empty(dt), Nd4j.empty(dt),
                        logits == null ? Nd4j.empty(dt) : logits, eps,
                        keep == null ? Nd4j.empty(dt) : keep, Nd4j.empty(dt),
                        vMask == null ? Nd4j.empty(dt) : vMask)
                .addFloatingPointArguments(scale, p)
                .addBooleanArguments(causal, training);
        if (bias != null) builder.addInputs(bias);
        return Nd4j.exec(builder.build());
    }

    private static void assertGradients(double[][] expected, INDArray[] grads, INDArray q, INDArray v,
                                        INDArray k, INDArray bias, double tolerance, String label) {
        assertEquals(bias == null ? 3 : 4, grads.length, label + ": output count");
        assertArrayEquals(q.shape(), grads[0].shape(), label + ": dq shape");
        assertArrayEquals(v.shape(), grads[1].shape(), label + ": dv shape");
        assertArrayEquals(k.shape(), grads[2].shape(), label + ": dk shape");
        assertEquals(q.dataType(), grads[0].dataType(), label + ": dq dtype");
        assertClose(expected[0], grads[0], tolerance, label + " dq");
        assertClose(expected[1], grads[1], tolerance, label + " dv");
        assertClose(expected[2], grads[2], tolerance, label + " dk");
        if (bias != null) {
            assertArrayEquals(bias.shape(), grads[3].shape(), label + ": dBias shape");
            assertClose(expected[3], grads[3], tolerance, label + " dBias");
        }
    }

    private static void assertClose(double[] expected, INDArray actual, double tolerance, String label) {
        double[] got = actual.dup().toDoubleVector();
        assertEquals(expected.length, got.length, label + ": length");
        for (int i = 0; i < expected.length; i++) {
            final int index = i;
            double bound = tolerance * Math.max(1.0, Math.abs(expected[i]));
            assertTrue(Math.abs(expected[i] - got[i]) <= bound,
                    () -> label + ": index " + index + " expected=" + expected[index] + " actual=" + got[index]);
        }
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // Data
    // ─────────────────────────────────────────────────────────────────────────────

    /** Values in [-1, 1), rounded to FLOAT when the operands are FLOAT so both sides see one value. */
    private static double[] values(Random rng, int count, DataType dt) {
        double[] out = new double[count];
        for (int i = 0; i < count; i++) {
            double x = rng.nextDouble() * 2.0 - 1.0;
            out[i] = dt == DataType.FLOAT ? (double) (float) x : x;
        }
        return out;
    }

    private static boolean[] keepMask(Random rng, int count) {
        boolean[] keep = new boolean[count];
        for (int i = 0; i < count; i++) keep[i] = rng.nextDouble() >= 0.3;
        return keep;
    }

    private static double[] toDouble(boolean[] mask) {
        double[] out = new double[mask.length];
        for (int i = 0; i < mask.length; i++) out[i] = mask[i] ? 1.0 : 0.0;
        return out;
    }

    /**
     * FlashAttentionHelper::Config::scale is a float (a positive tArg rounded to float); a
     * non-positive one resolves to 1 / sqrt(headDim) in double.
     */
    private static double effectiveScale(double scaleArg, int headDim) {
        return scaleArg > 0.0 ? (double) (float) scaleArg : 1.0 / Math.sqrt(headDim);
    }

    // ─────────────────────────────────────────────────────────────────────────────
    // CPU reference: FlashAttentionHelper::backward4D in double
    // ─────────────────────────────────────────────────────────────────────────────

    /** Lifted [B, S, heads, width] geometry. */
    private static final class Geometry {
        final int batch, querySteps, kvSteps, heads, kvHeads, headDim, valueDim;

        Geometry(int batch, int querySteps, int kvSteps, int heads, int kvHeads, int headDim, int valueDim) {
            this.batch = batch;
            this.querySteps = querySteps;
            this.kvSteps = kvSteps;
            this.heads = heads;
            this.kvHeads = kvHeads;
            this.headDim = headDim;
            this.valueDim = valueDim;
        }

        int aux() {
            return batch * heads * querySteps * kvSteps;
        }
    }

    /** (batch, head, query, key) -> boolean / index over the [B, H, Sq, KV] scores. */
    private interface ScoreIndex {
        int at(int b, int h, int q, int k);
    }

    private interface ScoreTest {
        boolean at(int b, int h, int q, int k);
    }

    private static final class Oracle {
        final Geometry g;
        final double[] q, k, v, eps;
        final double scale;
        boolean causal;
        double[] logits;
        double[] keep;
        boolean dropout;
        double keepScale = 1.0;
        ScoreTest kept;
        double[] bias;
        boolean biasApplied = true;
        ScoreIndex biasIndex;

        Oracle(Geometry g, double[] q, double[] k, double[] v, double[] eps, double scale) {
            this.g = g;
            this.q = q;
            this.k = k;
            this.v = v;
            this.eps = eps;
            this.scale = scale;
        }

        private int qIndex(int b, int s, int h, int d) {
            return ((b * g.querySteps + s) * g.heads + h) * g.headDim + d;
        }

        private int kIndex(int b, int s, int h, int d) {
            return ((b * g.kvSteps + s) * g.kvHeads + h) * g.headDim + d;
        }

        private int vIndex(int b, int s, int h, int f) {
            return ((b * g.kvSteps + s) * g.kvHeads + h) * g.valueDim + f;
        }

        private int eIndex(int b, int s, int h, int f) {
            return ((b * g.querySteps + s) * g.heads + h) * g.valueDim + f;
        }

        /** {dq, dv, dk, dBias (null without a bias)}. */
        double[][] run() {
            double[] dq = new double[q.length];
            double[] dk = new double[k.length];
            double[] dv = new double[v.length];
            double[] dBias = bias == null ? null : new double[bias.length];
            int headsPerKv = g.heads / g.kvHeads;
            int offset = g.kvSteps > g.querySteps ? g.kvSteps - g.querySteps : 0;
            double[] s = new double[g.kvSteps];
            double[] weights = new double[g.kvSteps];
            double[] dWeights = new double[g.kvSteps];
            double[] keepScaled = new double[g.kvSteps];
            for (int b = 0; b < g.batch; b++) {
                for (int h = 0; h < g.heads; h++) {
                    int kvh = h / headsPerKv;
                    for (int qi = 0; qi < g.querySteps; qi++) {
                        int row = ((b * g.heads + h) * g.querySteps + qi) * g.kvSteps;
                        int bound = Math.min(qi + offset + 1, g.kvSteps);
                        for (int kv = 0; kv < g.kvSteps; kv++) {
                            double value;
                            if (logits != null) {
                                value = logits[row + kv];
                            } else {
                                double dot = 0.0;
                                for (int d = 0; d < g.headDim; d++) {
                                    dot += q[qIndex(b, qi, h, d)] * k[kIndex(b, kv, kvh, d)];
                                }
                                value = g.headDim > 0 ? scale * dot : 0.0;
                                if (bias != null && biasApplied) value += bias[biasIndex.at(b, h, qi, kv)];
                                if (kept != null && !kept.at(b, h, qi, kv)) value += Double.NEGATIVE_INFINITY;
                                if (causal && kv >= bound) value = Double.NEGATIVE_INFINITY;
                            }
                            s[kv] = value;
                        }
                        double max = Double.NEGATIVE_INFINITY;
                        for (int kv = 0; kv < g.kvSteps; kv++) if (s[kv] > max) max = s[kv];
                        double sum = 0.0;
                        for (int kv = 0; kv < g.kvSteps; kv++) {
                            weights[kv] = s[kv] == Double.NEGATIVE_INFINITY ? 0.0 : Math.exp(s[kv] - max);
                            sum += weights[kv];
                        }
                        double inverse = sum > 0.0 ? 1.0 / sum : 0.0;
                        double rowSum = 0.0;
                        for (int kv = 0; kv < g.kvSteps; kv++) {
                            weights[kv] *= inverse;
                            keepScaled[kv] = dropout ? keep[row + kv] * keepScale : 1.0;
                            double dot = 0.0;
                            for (int f = 0; f < g.valueDim; f++) {
                                dot += eps[eIndex(b, qi, h, f)] * v[vIndex(b, kv, kvh, f)];
                            }
                            dWeights[kv] = dot * keepScaled[kv];
                            rowSum += dWeights[kv] * weights[kv];
                        }
                        for (int kv = 0; kv < g.kvSteps; kv++) {
                            double dLogit = (dWeights[kv] - rowSum) * weights[kv];
                            double dropped = weights[kv] * keepScaled[kv];
                            for (int d = 0; d < g.headDim; d++) {
                                dq[qIndex(b, qi, h, d)] += scale * dLogit * k[kIndex(b, kv, kvh, d)];
                                dk[kIndex(b, kv, kvh, d)] += scale * dLogit * q[qIndex(b, qi, h, d)];
                            }
                            for (int f = 0; f < g.valueDim; f++) {
                                dv[vIndex(b, kv, kvh, f)] += dropped * eps[eIndex(b, qi, h, f)];
                            }
                            if (dBias != null) dBias[biasIndex.at(b, h, qi, kv)] += dLogit;
                        }
                    }
                }
            }
            return new double[][]{dq, dv, dk, dBias};
        }
    }
}
