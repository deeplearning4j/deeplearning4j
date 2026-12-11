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
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ACosh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.ASinh;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.nativeblas.MultiBackendNativeOpsHolder;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;
import org.nd4j.nativeblas.VulkanNativeOps;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * BFLOAT16 coverage on the Vulkan device path.
 *
 * <p>BF16 follows the Triton/CUDA contract: carriers keep {@code memref<...xbf16>}, every
 * kernel computes in an f32 accumulator and rounds to nearest-even once at the store, and
 * {@code VulkanBf16StoragePass} (VulkanPipelineCache.cpp) legalizes the storage to its raw
 * 16-bit pattern before GPU-&gt;SPIR-V, so the device only needs storageBuffer16BitAccess
 * plus Int16. The Vulkan backend has no host fallback: every op here either runs as a
 * device kernel or fails at admission, so a passing case is device-path evidence.</p>
 *
 * <p>Each case feeds inputs that are already exactly representable in bf16 (rounded in
 * Java with the same RNE rule as {@code types/bfloat16.h}) and compares against a pure-Java
 * f32/f64 reference rounded to bf16, with a relative tolerance of 1e-2 (bf16 has an 8-bit
 * significand, so one ulp is at most 2^-7 relative). Conversions are compared exactly.</p>
 */
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan BFLOAT16 coverage: f32 accumulation, RNE store, i16 storage")
public class VulkanBf16CoverageTest {

    private static final String VULKAN_BINDINGS_CLASS = "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan";
    private static final double RTOL = 1e-2;
    /** Replayed this many times per DSP-compiled bit-exact case so a replay-stale/pointer
     *  instability regression cannot hide behind a single first-pass execution (mirrors
     *  MomentsVarianceStdevBitParityTest's REPLAY_STEPS). */
    private static final int REPLAY_STEPS = 3;

    private static VulkanNativeOps nativeOps;
    private static VulkanTestDevices.Selection selection;

    @BeforeAll
    static void setup() {
        assertNotNull(Nd4j.getBackend(), "The Vulkan test profile did not initialize an ND4J backend");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "The Vulkan test profile did not initialize NativeOps");
        assertEquals(VULKAN_BINDINGS_CLASS, activeOps.getClass().getName(),
                "This suite must run through the Vulkan backend");
        nativeOps = VulkanNativeOps.of(MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU));
        assertSame(activeOps, nativeOps,
                "NativeOpsHolder and the multi-backend registry must share one Vulkan binding");
        selection = VulkanTestDevices.select(nativeOps);
        assertNotNull(selection, "No Vulkan device enumerated; this suite must run on a Vulkan device");
        selection.activate();
    }

    // ── bf16 helpers ────────────────────────────────────────────────────────

    /** f32 -&gt; bf16 round-to-nearest-even (NaN -&gt; quiet NaN), the types/bfloat16.h rule. */
    private static float bf16(float value) {
        if (Float.isNaN(value)) {
            return Float.intBitsToFloat(0x7FC00000);
        }
        int bits = Float.floatToRawIntBits(value);
        int lsb = (bits >>> 16) & 1;
        bits += 0x7FFF + lsb;
        return Float.intBitsToFloat(bits & 0xFFFF0000);
    }

    private static float bf16(double value) {
        // CPU bfloat16(double) narrows through float first (types/bfloat16.h).
        return bf16((float) value);
    }

    private static float[] bf16Values(Random random, int count, float lo, float hi) {
        float[] out = new float[count];
        for (int i = 0; i < count; i++) {
            out[i] = bf16(lo + (hi - lo) * random.nextFloat());
        }
        return out;
    }

    /** A BFLOAT16 device array holding exactly {@code values} (already bf16-representable). */
    private static INDArray bf16Array(float[] values, long... shape) {
        return Nd4j.create(values, shape).castTo(DataType.BFLOAT16);
    }

    private static void assertBf16(INDArray actual, String what) {
        assertNotNull(actual, what + ": no output");
        assertEquals(DataType.BFLOAT16, actual.dataType(), what + ": output dtype");
    }

    private static void assertClose(float[] expected, float[] actual, String what) {
        assertEquals(expected.length, actual.length, what + ": length mismatch");
        for (int i = 0; i < expected.length; i++) {
            final int idx = i;
            double tol = RTOL * Math.max(1.0, Math.abs(expected[i]));
            assertTrue(Math.abs(expected[i] - actual[i]) <= tol,
                    () -> what + ": index " + idx + " expected=" + expected[idx] + " actual=" + actual[idx]);
        }
    }

    private static void assertExact(float[] expected, float[] actual, String what) {
        assertEquals(expected.length, actual.length, what + ": length mismatch");
        for (int i = 0; i < expected.length; i++) {
            final int idx = i;
            boolean same = Float.isNaN(expected[i])
                    ? Float.isNaN(actual[i])
                    : Float.floatToRawIntBits(expected[i]) == Float.floatToRawIntBits(actual[i]);
            assertTrue(same, () -> what + ": index " + idx + " expected=" + expected[idx]
                    + " actual=" + actual[idx]);
        }
    }

    /**
     * Raw-bit (IEEE-754 binary64) equality -- the DOUBLE counterpart of {@link
     * #assertExact(float[], float[], String)}. Sound in exactly two situations: (1) the
     * expected value was derived through exact arithmetic (integer-valued doubles small
     * enough that every partial sum stays exactly representable, or an op whose result is
     * fold-order-invariant such as max), or (2) both operands are genuine device executions
     * of the identical kernel -- e.g. eager Vulkan dispatch of an op vs the same op replayed
     * through a DSP-compiled plan (see {@link #widenToDouble} and its call sites) -- so there
     * is no independently-derived reference whose last bit could legitimately disagree.
     * Never use this when the reference is computed from an irrational function (sqrt, exp,
     * ...) via Java's {@code Math} library, whose last bit is implementation-defined relative
     * to the Vulkan spec's GLSL.std.450 ULP bounds -- that case belongs in {@link
     * #assertCloseDouble}.
     */
    private static void assertExact(double[] expected, double[] actual, String what) {
        assertEquals(expected.length, actual.length, what + ": length mismatch");
        for (int i = 0; i < expected.length; i++) {
            final int idx = i;
            boolean same = Double.isNaN(expected[i])
                    ? Double.isNaN(actual[i])
                    : Double.doubleToLongBits(expected[i]) == Double.doubleToLongBits(actual[i]);
            assertTrue(same, () -> what + ": index " + idx + " expected=" + expected[idx]
                    + " actual=" + actual[idx]);
        }
    }

    /**
     * Widens any dtype to a DOUBLE {@code double[]} (lossless for FLOAT/HALF/BFLOAT16/DOUBLE
     * -- every value representable in a narrower IEEE-754-ish storage type has an exact
     * double representation) so {@link #assertExact(double[], double[], String)} can compare
     * two executions of the same op at a common width regardless of their declared dtype.
     * Not an independently-derived reference by itself -- see the call sites below, which
     * compare two genuine device executions of the identical kernel (eager Vulkan dispatch
     * vs the DSP-compiled replay of the same op), not a Java-computed irrational-function
     * reference, which is the case {@link #assertExact(double[], double[], String)}'s class
     * doc comment warns against.
     */
    private static double[] widenToDouble(INDArray arr) {
        INDArray widened = arr.dataType() == DataType.DOUBLE ? arr : arr.castTo(DataType.DOUBLE);
        double[] values = widened.dup().data().asDouble();
        if (widened != arr) {
            widened.close();
        }
        return values;
    }

    /**
     * Relative-tolerance DOUBLE comparison with a caller-supplied tolerance, for references
     * that are mathematically correct but not guaranteed bit-identical to the device (any
     * reference built from {@code Math.sqrt}/{@code Math.exp}/etc., since the GLSL.std.450
     * {@code Sqrt}/{@code InverseSqrt} instructions the Vulkan NORM lane lowers to carry an
     * ULP bound, not a bit-exact-with-libm guarantee).
     */
    private static void assertCloseDouble(double[] expected, double[] actual, double rtol, String what) {
        assertEquals(expected.length, actual.length, what + ": length mismatch");
        for (int i = 0; i < expected.length; i++) {
            final int idx = i;
            double tol = rtol * Math.max(1.0, Math.abs(expected[i]));
            assertTrue(Math.abs(expected[i] - actual[i]) <= tol,
                    () -> what + ": index " + idx + " expected=" + expected[idx] + " actual=" + actual[idx]);
        }
    }

    // ── cases ───────────────────────────────────────────────────────────────

    @Test
    @DisplayName("Elementwise add and mul keep bf16 storage and match the f32 reference")
    void testElementwiseAddMul() {
        Random random = new Random(11);
        int rows = 7;
        int cols = 37;
        float[] a = bf16Values(random, rows * cols, -8f, 8f);
        float[] b = bf16Values(random, rows * cols, -8f, 8f);
        INDArray x = bf16Array(a, rows, cols);
        INDArray y = bf16Array(b, rows, cols);

        INDArray sum = x.add(y);
        INDArray product = x.mul(y);
        assertBf16(sum, "add");
        assertBf16(product, "mul");

        float[] expectedSum = new float[a.length];
        float[] expectedProduct = new float[a.length];
        for (int i = 0; i < a.length; i++) {
            expectedSum[i] = bf16(a[i] + b[i]);
            expectedProduct[i] = bf16(a[i] * b[i]);
        }
        assertClose(expectedSum, sum.toFloatVector(), "add");
        assertClose(expectedProduct, product.toFloatVector(), "mul");
    }

    @Test
    @DisplayName("Unary exp and tanh compute in f32 and round once at the bf16 store")
    void testUnaryExpTanh() {
        Random random = new Random(12);
        float[] a = bf16Values(random, 5 * 41, -3f, 3f);
        INDArray x = bf16Array(a, 5, 41);

        INDArray exp = Transforms.exp(x, true);
        INDArray tanh = Transforms.tanh(x, true);
        assertBf16(exp, "exp");
        assertBf16(tanh, "tanh");

        float[] expectedExp = new float[a.length];
        float[] expectedTanh = new float[a.length];
        for (int i = 0; i < a.length; i++) {
            expectedExp[i] = bf16(Math.exp(a[i]));
            expectedTanh[i] = bf16(Math.tanh(a[i]));
        }
        assertClose(expectedExp, exp.toFloatVector(), "exp");
        assertClose(expectedTanh, tanh.toFloatVector(), "tanh");
    }

    @Test
    @DisplayName("Sum and mean reductions accumulate bf16 rows in f32")
    void testSumAndMean() {
        Random random = new Random(13);
        int rows = 6;
        int cols = 129;
        float[] a = bf16Values(random, rows * cols, -2f, 2f);
        INDArray x = bf16Array(a, rows, cols);

        INDArray rowSums = x.sum(1);
        INDArray rowMeans = x.mean(1);
        INDArray total = x.sum();
        assertBf16(rowSums, "sum(1)");
        assertBf16(rowMeans, "mean(1)");
        assertBf16(total, "sum()");

        float[] expectedSums = new float[rows];
        float[] expectedMeans = new float[rows];
        double grand = 0.0;
        for (int r = 0; r < rows; r++) {
            double acc = 0.0;
            for (int c = 0; c < cols; c++) {
                acc += a[r * cols + c];
            }
            grand += acc;
            expectedSums[r] = bf16(acc);
            expectedMeans[r] = bf16(acc / cols);
        }
        assertClose(expectedSums, rowSums.toFloatVector(), "sum(1)");
        assertClose(expectedMeans, rowMeans.toFloatVector(), "mean(1)");
        assertClose(new float[]{bf16(grand)}, new float[]{total.getFloat(0)}, "sum()");
    }

    @Test
    @DisplayName("Softmax over bf16 logits matches a max-subtract f32 reference")
    void testSoftmax() {
        Random random = new Random(14);
        int rows = 4;
        int cols = 33;
        float[] a = bf16Values(random, rows * cols, -6f, 6f);
        INDArray x = bf16Array(a, rows, cols);

        INDArray softmax = Nd4j.nn.softmax(x, 1);
        assertBf16(softmax, "softmax");

        float[] expected = new float[a.length];
        for (int r = 0; r < rows; r++) {
            double max = Double.NEGATIVE_INFINITY;
            for (int c = 0; c < cols; c++) {
                max = Math.max(max, a[r * cols + c]);
            }
            double denom = 0.0;
            for (int c = 0; c < cols; c++) {
                denom += Math.exp(a[r * cols + c] - max);
            }
            for (int c = 0; c < cols; c++) {
                expected[r * cols + c] = bf16(Math.exp(a[r * cols + c] - max) / denom);
            }
        }
        assertClose(expected, softmax.toFloatVector(), "softmax");
    }

    @Test
    @DisplayName("bf16 matmul accumulates the dot products in f32")
    void testMatmul() {
        Random random = new Random(15);
        int m = 9;
        int k = 24;
        int n = 13;
        float[] a = bf16Values(random, m * k, -1f, 1f);
        float[] b = bf16Values(random, k * n, -1f, 1f);
        INDArray x = bf16Array(a, m, k);
        INDArray y = bf16Array(b, k, n);

        INDArray product = x.mmul(y);
        assertBf16(product, "mmul");
        assertArrayEquals(new long[]{m, n}, product.shape(), "mmul shape");

        float[] expected = new float[m * n];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double acc = 0.0;
                for (int p = 0; p < k; p++) {
                    acc += (double) a[i * k + p] * b[p * n + j];
                }
                expected[i * n + j] = bf16(acc);
            }
        }
        assertClose(expected, product.toFloatVector(), "mmul");
    }

    @Test
    @DisplayName("rms_norm with a bf16 gamma matches x * rsqrt(mean(x^2) + eps) * gamma")
    void testRmsNorm() {
        Random random = new Random(16);
        int rows = 5;
        int cols = 48;
        double eps = 1e-5;
        float[] a = bf16Values(random, rows * cols, -3f, 3f);
        float[] g = bf16Values(random, cols, 0.5f, 1.5f);
        INDArray x = bf16Array(a, rows, cols);
        INDArray gamma = bf16Array(g, cols);

        INDArray normalized = Nd4j.nn.rmsNorm(x, gamma, eps);
        assertBf16(normalized, "rms_norm");

        float[] expected = new float[a.length];
        for (int r = 0; r < rows; r++) {
            double squares = 0.0;
            for (int c = 0; c < cols; c++) {
                squares += (double) a[r * cols + c] * a[r * cols + c];
            }
            double inv = 1.0 / Math.sqrt(squares / cols + eps);
            for (int c = 0; c < cols; c++) {
                expected[r * cols + c] = bf16(a[r * cols + c] * inv * g[c]);
            }
        }
        assertClose(expected, normalized.toFloatVector(), "rms_norm");
    }

    @Test
    @DisplayName("f32 <-> bf16 casts round to nearest-even and widen exactly")
    void testCastFloatBf16() {
        float[] source = {
                1.0f,
                1.00390625f,              // halfway 1.0 / 1.0078125 -> even 1.0
                1.01171875f,              // halfway 1.0078125 / 1.015625 -> even 1.015625
                Math.nextUp(1.00390625f), // one f32 ulp above halfway -> 1.0078125
                -2.7182817f,
                3.1415927f,
                65504f,                   // rounds up to 65536
                1.0e-3f,
                -0.0f,
                Float.POSITIVE_INFINITY,
                Float.NEGATIVE_INFINITY,
                Float.NaN
        };
        float[] expected = new float[source.length];
        for (int i = 0; i < source.length; i++) {
            expected[i] = bf16(source[i]);
        }
        INDArray f32 = Nd4j.create(source, new long[]{source.length});
        INDArray narrowed = f32.castTo(DataType.BFLOAT16);
        assertBf16(narrowed, "f32->bf16");
        assertExact(expected, narrowed.toFloatVector(), "f32->bf16");

        INDArray widened = narrowed.castTo(DataType.FLOAT);
        assertEquals(DataType.FLOAT, widened.dataType(), "bf16->f32 dtype");
        assertExact(expected, widened.toFloatVector(), "bf16->f32");
    }

    @Test
    @DisplayName("f16 <-> bf16 casts go through f32 (Triton castTo) and round to nearest-even")
    void testCastHalfBf16() {
        // Every value is exactly representable in f16, so the f32 -> f16 setup cast is exact.
        float[] halfValues = {
                1.0f,
                1.0009765625f,            // 1 + 2^-10 -> bf16 1.0
                1.00390625f,              // halfway -> even 1.0
                1.01171875f,              // halfway -> even 1.015625
                -2.5f,
                65504f,                   // f16 max -> bf16 65536
                6.103515625e-05f,         // 2^-14, f16 min normal, exact in bf16
                -0.0f
        };
        float[] expectedBf16 = new float[halfValues.length];
        for (int i = 0; i < halfValues.length; i++) {
            expectedBf16[i] = bf16(halfValues[i]);
        }
        INDArray half = Nd4j.create(halfValues, new long[]{halfValues.length}).castTo(DataType.HALF);
        assertExact(halfValues, half.toFloatVector(), "f32->f16 setup");
        INDArray asBf16 = half.castTo(DataType.BFLOAT16);
        assertBf16(asBf16, "f16->bf16");
        assertExact(expectedBf16, asBf16.toFloatVector(), "f16->bf16");

        // Every value is exactly representable in both bf16 and f16, so bf16 -> f16 is exact.
        float[] shared = {1.5f, -0.375f, 3.0f, 1.0078125f, -96.0f, 0.0f};
        INDArray fromBf16 = bf16Array(shared, shared.length).castTo(DataType.HALF);
        assertEquals(DataType.HALF, fromBf16.dataType(), "bf16->f16 dtype");
        assertExact(shared, fromBf16.toFloatVector(), "bf16->f16");
    }

    @Test
    @DisplayName("gather copies bf16 rows bit-exactly")
    void testGather() {
        Random random = new Random(17);
        int rows = 6;
        int cols = 11;
        float[] a = bf16Values(random, rows * cols, -100f, 100f);
        INDArray x = bf16Array(a, rows, cols);
        int[] indices = {4, 0, 2, 2, 5};

        INDArray gathered = Nd4j.base.gather(x, indices, 0);
        assertBf16(gathered, "gather");
        assertArrayEquals(new long[]{indices.length, cols}, gathered.shape(), "gather shape");

        float[] expected = new float[indices.length * cols];
        for (int i = 0; i < indices.length; i++) {
            System.arraycopy(a, indices[i] * cols, expected, i * cols, cols);
        }
        assertExact(expected, gathered.toFloatVector(), "gather");
    }

    @Test
    @DisplayName("Greedy token_sample over bf16 logits returns the f32 argmax per row")
    void testGreedyTokenSampleBf16Logits() {
        int batch = 3;
        int vocab = 257;
        // k * 2^-4 for k in [-128, 128]: 257 distinct values, all exact in bf16, so the
        // argmax is unique (k = 128, logit 8.0) and no tie-breaking rule is involved.
        Random random = new Random(18);
        float[] logits = new float[batch * vocab];
        long[] expected = new long[batch];
        for (int r = 0; r < batch; r++) {
            int[] permutation = new int[vocab];
            for (int i = 0; i < vocab; i++) {
                permutation[i] = i;
            }
            for (int i = vocab - 1; i > 0; i--) {
                int j = random.nextInt(i + 1);
                int tmp = permutation[i];
                permutation[i] = permutation[j];
                permutation[j] = tmp;
            }
            for (int i = 0; i < vocab; i++) {
                int k = permutation[i] - 128;
                logits[r * vocab + i] = k * 0.0625f;
                if (k == 128) {
                    expected[r] = i;
                }
            }
        }
        INDArray x = bf16Array(logits, batch, vocab);
        assertExact(logits, x.toFloatVector(), "bf16 logits are exact");

        INDArray tokens = Nd4j.nn.tokenSample(x);
        assertNotNull(tokens, "token_sample produced no output");
        assertEquals(DataType.LONG, tokens.dataType(), "token_sample output dtype");
        assertArrayEquals(expected, tokens.toLongVector(), "greedy token_sample argmax");
    }

    @Test
    @DisplayName("argMax/argMin reduce bf16 rows to the exact extremum position")
    void testArgMaxArgMin() {
        int rows = 5;
        int cols = 41;
        // k * 2^-4 for a permutation of cols distinct consecutive integers: every value is
        // exactly representable in bf16 (8-bit significand, |k| well under 2^8), so the
        // row's max/min position is unique and no tie-breaking rule is exercised.
        Random random = new Random(19);
        float[] a = new float[rows * cols];
        long[] expectedMax = new long[rows];
        long[] expectedMin = new long[rows];
        for (int r = 0; r < rows; r++) {
            int[] permutation = new int[cols];
            for (int i = 0; i < cols; i++) {
                permutation[i] = i;
            }
            for (int i = cols - 1; i > 0; i--) {
                int j = random.nextInt(i + 1);
                int tmp = permutation[i];
                permutation[i] = permutation[j];
                permutation[j] = tmp;
            }
            for (int c = 0; c < cols; c++) {
                int k = permutation[c] - cols / 2;
                a[r * cols + c] = k * 0.0625f;
                if (permutation[c] == cols - 1) {
                    expectedMax[r] = c;
                }
                if (permutation[c] == 0) {
                    expectedMin[r] = c;
                }
            }
        }
        INDArray x = bf16Array(a, rows, cols);
        assertExact(a, x.toFloatVector(), "bf16 argmax/argmin inputs are exact");

        INDArray rowArgMax = x.argMax(1);
        INDArray rowArgMin = Nd4j.argMin(x, 1);
        assertEquals(DataType.LONG, rowArgMax.dataType(), "argMax(1) dtype");
        assertEquals(DataType.LONG, rowArgMin.dataType(), "argMin(1) dtype");
        assertArrayEquals(expectedMax, rowArgMax.toLongVector(), "argMax(1)");
        assertArrayEquals(expectedMin, rowArgMin.toLongVector(), "argMin(1)");

        // Native ties to the lowest position (ReduceContract.h); a strict left-to-right
        // scan replicates that rule exactly even though every row reuses the same
        // multiset of values, just permuted, so cross-row duplicates are expected.
        int globalMaxIndex = 0;
        int globalMinIndex = 0;
        for (int i = 1; i < a.length; i++) {
            if (a[i] > a[globalMaxIndex]) globalMaxIndex = i;
            if (a[i] < a[globalMinIndex]) globalMinIndex = i;
        }
        INDArray totalArgMax = x.argMax();
        INDArray totalArgMin = Nd4j.argMin(x);
        assertEquals(globalMaxIndex, totalArgMax.getLong(0), "argMax() flat index");
        assertEquals(globalMinIndex, totalArgMin.getLong(0), "argMin() flat index");
    }

    @Test
    @DisplayName("Unary asinh, acosh and atanh compute in f32 and round once at the bf16 store")
    void testUnaryAsinhAcoshAtanh() {
        Random random = new Random(20);
        float[] a = bf16Values(random, 5 * 23, -4f, 4f);          // asinh: defined on all reals
        float[] b = bf16Values(random, 5 * 23, 1.01f, 5f);        // acosh: defined on [1, inf)
        float[] c = bf16Values(random, 5 * 23, -0.95f, 0.95f);    // atanh: defined on (-1, 1)
        INDArray xa = bf16Array(a, 5, 23);
        INDArray xb = bf16Array(b, 5, 23);
        INDArray xc = bf16Array(c, 5, 23);

        INDArray asinh = Nd4j.getExecutioner().exec(new ASinh(xa, xa.ulike()));
        INDArray acosh = Nd4j.getExecutioner().exec(new ACosh(xb, xb.ulike()));
        INDArray atanh = Transforms.atanh(xc, true);
        assertBf16(asinh, "asinh");
        assertBf16(acosh, "acosh");
        assertBf16(atanh, "atanh");

        float[] expectedAsinh = new float[a.length];
        float[] expectedAcosh = new float[b.length];
        float[] expectedAtanh = new float[c.length];
        for (int i = 0; i < a.length; i++) {
            expectedAsinh[i] = bf16(Math.log(a[i] + Math.sqrt((double) a[i] * a[i] + 1.0)));
            expectedAcosh[i] = bf16(Math.log(b[i] + Math.sqrt((double) b[i] * b[i] - 1.0)));
            expectedAtanh[i] = bf16(0.5 * Math.log((1.0 + c[i]) / (1.0 - c[i])));
        }
        assertClose(expectedAsinh, asinh.toFloatVector(), "asinh");
        assertClose(expectedAcosh, acosh.toFloatVector(), "acosh");
        assertClose(expectedAtanh, atanh.toFloatVector(), "atanh");
    }

    // ── KernelSpec MOMENTS/NORM bridge (ADR-0141) ──────────────────────────

    @Test
    @DisplayName("Multi-axis layer_norm (blocks>1, constant-producer axes) matches the native "
            + "two-pass population-variance formula, DSP and helpers off")
    void testLayerNormMultiAxisConstantProducerAxes() {
        boolean prevHelpers = Nd4j.getEnvironment().helpersAllowed();
        boolean prevDsp = InferenceSession.isDynamicShapePlanEnabled();
        Nd4j.getEnvironment().allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            // Reduced axes {2, 3}: rank-4 input, d2*d3 = 17*29 = 493 elements per
            // normalization group -- large enough that a Vulkan NORM kernel needs more
            // than one workgroup for the reduction ("blocks>1"), not a single-subgroup
            // shortcut. The channel axis (1, channelsFirst default) is disjoint from the
            // reduced axes so gain stays a plain per-channel scale.
            int d0 = 3, d1 = 2, d2 = 17, d3 = 29;
            long[] shape = {d0, d1, d2, d3};
            int group = d2 * d3;

            Random random = new Random(21);
            float[] x = new float[d0 * d1 * d2 * d3];
            for (int i = 0; i < x.length; i++) {
                x[i] = (random.nextFloat() - 0.5f) * 8f;
            }

            SameDiff sd = SameDiff.create();
            SDVariable input = sd.var("input", Nd4j.create(x, shape));
            // The reduce axes themselves come from an actual sd.constant(...) graph
            // producer, not a bare Java literal: LayerNorm has no SDVariable-axes
            // overload (dimensions are always iArgs -- see LayerNorm.setDimensions), so
            // reading the axes back once from a real constant node is the honest way to
            // make this op's "axes" originate from a constant producer.
            SDVariable axesConst = sd.constant("norm_axes", Nd4j.createFromArray(2, 3));
            long[] axes = sd.getConstantArrays().getArray(axesConst.name()).toLongVector();
            SDVariable gain = sd.var("gain", Nd4j.ones(d1));
            SDVariable out = sd.nn().layerNorm(input, gain, true, axes);

            INDArray result = out.eval();
            assertEquals(DataType.FLOAT, result.dataType(), "layer_norm output dtype");
            assertArrayEquals(shape, result.shape(), "layer_norm output shape");

            float[] actual = result.dup('c').data().asFloat();
            float[] expected = new float[x.length];
            for (int i0 = 0; i0 < d0; i0++) {
                for (int i1 = 0; i1 < d1; i1++) {
                    int base = (i0 * d1 + i1) * group;
                    double sum = 0.0;
                    for (int j = 0; j < group; j++) {
                        sum += x[base + j];
                    }
                    double mean = sum / group;
                    double sqDev = 0.0;
                    for (int j = 0; j < group; j++) {
                        double d = x[base + j] - mean;
                        sqDev += d * d;
                    }
                    double variance = sqDev / group;
                    double stdev = Math.sqrt(variance + 1e-5);
                    for (int j = 0; j < group; j++) {
                        expected[base + j] = (float) ((x[base + j] - mean) / stdev);
                    }
                }
            }
            assertClose(expected, actual, "layer_norm multi-axis constant-producer-axes");

            // A genuine constant-producer-axes REDUCE check on the same data: unlike
            // layer_norm/variance/standardDeviation, sd.mean's SDVariable-dimensions
            // overload keeps the axes as a live graph producer through to execution, so
            // this exercises the KernelSpec REDUCE dynamic-axes path directly rather than
            // just reading a constant back into a Java long[].
            SameDiff sdMean = SameDiff.create();
            SDVariable meanInput = sdMean.var("input", Nd4j.create(x, shape));
            SDVariable meanAxes = sdMean.constant("mean_axes", Nd4j.createFromArray(2, 3));
            SDVariable meanOut = sdMean.mean(meanInput, meanAxes, true);
            float[] actualMean = meanOut.eval().dup('c').data().asFloat();
            float[] expectedMean = new float[d0 * d1];
            for (int i0 = 0; i0 < d0; i0++) {
                for (int i1 = 0; i1 < d1; i1++) {
                    int base = (i0 * d1 + i1) * group;
                    double sum = 0.0;
                    for (int j = 0; j < group; j++) {
                        sum += x[base + j];
                    }
                    expectedMean[i0 * d1 + i1] = (float) (sum / group);
                }
            }
            assertClose(expectedMean, actualMean, "mean multi-axis constant-producer-axes");
        } finally {
            Nd4j.getEnvironment().allowHelpers(prevHelpers);
            InferenceSession.setDynamicShapePlanEnabled(prevDsp);
        }
    }

    /**
     * Runs one (shape, axes) variance/standardDeviation case across BF16/HALF/FLOAT/DOUBLE and
     * both biasCorrected settings. Oracle = eager Vulkan execution of {@code x.var}/
     * {@code x.std} (helpers off) -- the literal native Vulkan dispatch of the shared
     * {@code ReduceMonoid::MOMENTS} kernel (ReduceContract.cpp/KernelTemplates.h's
     * momentsUpdateMean/momentsUpdateM2/momentsFinalize, gridPass for the multi-block
     * cases). Candidate = the same op compiled into a SameDiff plan and replayed under
     * {@link GraphExecutionMode#AUTO} (DSP's own lifecycle -- never a forced non-AUTO mode,
     * see AGENTS.md's banned-GraphExecutionMode-hardcoding rule). Both sides execute the
     * identical kernel code, so raw-bit equality is sound here even though variance/stdev's
     * Welford merge is itself association-order sensitive (unlike the exact-integer SUM
     * trick {@link #testReduceDoubleSumMeanMaxBitExact} uses): a genuine accumulation-order
     * bug -- e.g. gridPass's per-block write mask (SimtTokens.h's {@code belowDynamic})
     * picking the wrong padded-row slot -- shows up as a real bit mismatch against the
     * eager dispatch of the same kernel, not as a false pass from two independently-rounded
     * formulas.
     *
     * <p>{@code vulkanGetEagerReplayCount()} must advance across the replay loop, proving
     * the compiled plan actually dispatched through Vulkan's eager/DSP replay machinery
     * rather than silently falling back; {@link DspPlanAssertions#assertAllSegmentsCompiledWith}
     * then proves every segment sealed onto {@code "Vulkan"} rather than slot-by-slot.
     */
    private static void runVarianceStdBitExactCase(String label, long[] shape, long[] axes) {
        int total = 1;
        for (long d : shape) {
            total *= (int) d;
        }
        int outer = 1;
        outerDims:
        for (int i = 0; i < shape.length; i++) {
            for (long a : axes) {
                if (a == i) {
                    continue outerDims;
                }
            }
            outer *= (int) shape[i];
        }

        Random random = new Random(label.hashCode());
        float[] raw = new float[total];
        for (int i = 0; i < raw.length; i++) {
            raw[i] = (random.nextFloat() - 0.5f) * 6f;
        }
        INDArray source = Nd4j.create(raw, shape);
        try {
            for (DataType dtype : new DataType[]{DataType.BFLOAT16, DataType.HALF, DataType.FLOAT,
                    DataType.DOUBLE}) {
                if (dtype == DataType.DOUBLE) {
                    VulkanTestDevices.assumeFp64For(selection, DataType.DOUBLE);
                }
                if (dtype == DataType.HALF) {
                    VulkanTestDevices.assumeFp16(selection);
                }
                // castTo(dtype) is a no-op returning `source` itself when dtype already
                // matches source's dtype (BaseNDArray#castTo) -- only close `x` below when
                // it is a genuinely separate array, or the FLOAT iteration (source's own
                // dtype, since source is built from a float[]) would close `source` itself
                // and crash every later dtype in this loop.
                INDArray x = source.castTo(dtype);
                try {
                    for (boolean biasCorrected : new boolean[]{false, true}) {
                        String what = label + " dtype=" + dtype + " biasCorrected=" + biasCorrected;

                        INDArray oracleVar = x.var(biasCorrected, axes);
                        INDArray oracleStd = x.std(biasCorrected, axes);
                        try {
                            assertEquals(dtype, oracleVar.dataType(), what + ": var dtype");
                            assertEquals(dtype, oracleStd.dataType(), what + ": std dtype");
                            assertEquals(outer, oracleVar.length(), what + ": var length");
                            assertEquals(outer, oracleStd.length(), what + ": std length");

                            double[] expectedVar = widenToDouble(oracleVar);
                            double[] expectedStd = widenToDouble(oracleStd);

                            try (SameDiff sd = SameDiff.create()) {
                                SDVariable ph = sd.placeHolder("input", dtype, shape);
                                SDVariable varOut = sd.variance(ph, biasCorrected, false, axes);
                                SDVariable stdOut = sd.standardDeviation(ph, biasCorrected, false, axes);
                                sd.setOutputs(varOut.name(), stdOut.name());
                                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

                                Map<String, INDArray> placeholders = new LinkedHashMap<>();
                                placeholders.put("input", x);

                                long before = nativeOps.vulkanGetEagerReplayCount();
                                for (int step = 0; step < REPLAY_STEPS; step++) {
                                    Map<String, INDArray> out = sd.output(placeholders, varOut.name(), stdOut.name());
                                    assertExact(expectedVar, widenToDouble(out.get(varOut.name())),
                                            what + ": variance step=" + step);
                                    assertExact(expectedStd, widenToDouble(out.get(stdOut.name())),
                                            what + ": standardDeviation step=" + step);
                                }
                                long after = nativeOps.vulkanGetEagerReplayCount();
                                assertTrue(after > before, what + ": vulkanGetEagerReplayCount() did not "
                                        + "advance -- DSP never replayed through Vulkan");
                                DspPlanAssertions.assertAllSegmentsCompiledWith(sd, "Vulkan", what);
                            }
                        } finally {
                            oracleVar.close();
                            oracleStd.close();
                        }
                    }
                } finally {
                    if (x != source) {
                        x.close();
                    }
                }
            }
        } finally {
            source.close();
        }
    }

    @Test
    @DisplayName("variance/standardDeviation bit-parity: biasCorrected true/false, "
            + "BF16/HALF/FLOAT/DOUBLE, single-block and multi-block (16384 cols, an uneven "
            + "block count, and 16M elements hitting the padded > lanes tier), plus a "
            + "dims-of-size-1 group forced to the native literal 0.0 -- DSP-compiled Vulkan "
            + "replay vs eager Vulkan, bit-exact")
    void testVarianceStandardDeviationMultiAxisBitParity() {
        boolean prevHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            // Single-block, multi-axis: axes {1, 2, 3} are the three trailing, contiguous
            // dims, one of which (d2) has length 1 -- a size-1 dimension folded into a
            // larger (n = 55) multi-axis reduction group, well within one Vulkan workgroup.
            runVarianceStdBitExactCase("singleBlock(outer=4,inner=55)",
                    new long[]{4, 11, 1, 5}, new long[]{1, 2, 3});

            // Multi-block, clean division of the reduced extent across blocks*threads.
            runVarianceStdBitExactCase("multiBlockClean(outer=2,inner=16384)",
                    new long[]{2, 16384}, new long[]{1});

            // Multi-block, extent does NOT divide evenly across blocks (16411 is prime, so
            // no block/thread tiling of this length can land on an exact multiple).
            runVarianceStdBitExactCase("multiBlockUneven(outer=3,inner=16411)",
                    new long[]{3, 16411}, new long[]{1});

            // 16M elements: ReduceBlock.cpp's reduceKernelBlock() tier table caps lanes at
            // 256 and blocks at 512 once length exceeds lanes*maxBlocks (256*512 = 131072),
            // so nextPow2(blocks) = 512 > lanes (256) here -- this forces gridPass's
            // padded > lanes pre-fold tier (the e.reshape/e.halves/foldMerge path down to a
            // lanes-wide row before the final foldTrees), not just the padded <= lanes tier
            // the smaller multi-block cases above exercise.
            runVarianceStdBitExactCase("multiBlockPaddedGtLanes(outer=1,inner=16777216)",
                    new long[]{1, 16_777_216}, new long[]{1});

            // Degenerate: every reduced axis has length 1, so n == 1 for every group.
            // momentsFinalize's n < 1.5 branch returns the literal 0.0 for variance BEFORE
            // the (n - 1) divisor is ever evaluated, so biasCorrected must not matter and
            // must not produce NaN/Inf from a 1/0 division -- checked directly against the
            // literal value here (the eager path itself must not be the regression), and via
            // the generic DSP-compiled-vs-eager bit-exact case right after.
            long[] singletonShape = {5, 1, 1, 9};
            long[] singletonAxes = {1, 2};
            Random singletonRandom = new Random(25);
            float[] singletonRaw = new float[5 * 9];
            for (int i = 0; i < singletonRaw.length; i++) {
                singletonRaw[i] = (singletonRandom.nextFloat() - 0.5f) * 4f;
            }
            INDArray singleton = Nd4j.create(singletonRaw, singletonShape).castTo(DataType.FLOAT);
            try {
                for (boolean biasCorrected : new boolean[]{false, true}) {
                    INDArray varEager = singleton.var(biasCorrected, singletonAxes);
                    INDArray stdEager = singleton.std(biasCorrected, singletonAxes);
                    float[] varVals = varEager.toFloatVector();
                    float[] stdVals = stdEager.toFloatVector();
                    varEager.close();
                    stdEager.close();
                    for (int i = 0; i < varVals.length; i++) {
                        final int idx = i;
                        final boolean bc = biasCorrected;
                        assertEquals(0.0f, varVals[idx], 0.0f,
                                () -> "size-1 group variance (biasCorrected=" + bc + ") index " + idx);
                        assertEquals(0.0f, stdVals[idx], 0.0f,
                                () -> "size-1 group standardDeviation (biasCorrected=" + bc + ") index " + idx);
                    }
                }
            } finally {
                singleton.close();
            }
            // axes {1, 2} only reduce the two size-1 middle dims, so dims 0 (5) and 3 (9)
            // both survive un-reduced -- outer = 5 * 9 = 45 groups, each of size n = 1.
            runVarianceStdBitExactCase("singletonGroups(outer=45,inner=1,n=1)", singletonShape, singletonAxes);
        } finally {
            Nd4j.getEnvironment().allowHelpers(prevHelpers);
        }
    }

    @Test
    @DisplayName("REDUCE SUM/MEAN/MAX in DOUBLE are raw-bit exact vs an exact-arithmetic reference, "
            + "DSP and helpers off")
    void testReduceDoubleSumMeanMaxBitExact() {
        // SUM and MEAN: every value is a small integer (|x| <= 9), so every partial sum of
        // a row (16 of them, <= 144 in magnitude) stays exactly representable in a double's
        // 53-bit mantissa -- exact integer arithmetic has no association order at all, so the
        // result cannot depend on whatever fold tree/workgroup split the Vulkan kernel chose
        // for this row, unlike a general floating reduction. 16 is also a power of two, so
        // sum / 16 is an exact power-of-two division (a pure exponent shift), never a rounded
        // one. This is what makes raw-bit equality a sound claim here, not a hopeful guess.
        VulkanTestDevices.assumeFp64For(selection, DataType.DOUBLE);
        boolean prevHelpers = Nd4j.getEnvironment().helpersAllowed();
        boolean prevDsp = InferenceSession.isDynamicShapePlanEnabled();
        Nd4j.getEnvironment().allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            int rows = 5;
            int cols = 16;
            Random random = new Random(31);
            double[] raw = new double[rows * cols];
            for (int i = 0; i < raw.length; i++) {
                raw[i] = random.nextInt(19) - 9;
            }
            INDArray x = Nd4j.create(raw, new long[]{rows, cols}).castTo(DataType.DOUBLE);

            INDArray sum = x.sum(1);
            INDArray mean = x.mean(1);
            assertEquals(DataType.DOUBLE, sum.dataType(), "sum dtype");
            assertEquals(DataType.DOUBLE, mean.dataType(), "mean dtype");

            double[] expectedSum = new double[rows];
            double[] expectedMean = new double[rows];
            for (int r = 0; r < rows; r++) {
                double acc = 0.0;
                for (int c = 0; c < cols; c++) {
                    acc += raw[r * cols + c];
                }
                expectedSum[r] = acc;
                expectedMean[r] = acc / cols;
            }
            assertExact(expectedSum, sum.toDoubleVector(), "reduce_sum DOUBLE");
            assertExact(expectedMean, mean.toDoubleVector(), "reduce_mean DOUBLE");

            // MAX: a total order over non-NaN finite reals is fold-order-invariant by
            // construction (sd_max<X>(opOutput, old) never introduces rounding), so unlike
            // SUM/MEAN this is safe at a size deliberately NOT chosen to fit one workgroup --
            // 257 elements forces the REDUCE lane's GRID launch through a genuine multi-block
            // reduction, which is exactly the path that would expose a real association-order
            // dependency in SUM but cannot in MAX.
            int maxRows = 3;
            int maxCols = 257;
            double[] maxRaw = new double[maxRows * maxCols];
            for (int i = 0; i < maxRaw.length; i++) {
                maxRaw[i] = (random.nextDouble() - 0.5) * 2000.0;
            }
            INDArray xMax = Nd4j.create(maxRaw, new long[]{maxRows, maxCols}).castTo(DataType.DOUBLE);
            INDArray max = xMax.max(1);
            assertEquals(DataType.DOUBLE, max.dataType(), "max dtype");
            double[] expectedMax = new double[maxRows];
            for (int r = 0; r < maxRows; r++) {
                double m = Double.NEGATIVE_INFINITY;
                for (int c = 0; c < maxCols; c++) {
                    m = Math.max(m, maxRaw[r * maxCols + c]);
                }
                expectedMax[r] = m;
            }
            assertExact(expectedMax, max.toDoubleVector(), "reduce_max DOUBLE");
        } finally {
            Nd4j.getEnvironment().allowHelpers(prevHelpers);
            InferenceSession.setDynamicShapePlanEnabled(prevDsp);
        }
    }

    @Test
    @DisplayName("NORM rms_norm/layer_norm in DOUBLE match the native two-pass formula to double "
            + "precision, DSP and helpers off")
    void testNormDoubleRmsNormLayerNorm() {
        // Not raw-bit equality: rms_norm/layer_norm both finish with a sqrt/rsqrt
        // (KernelSpecFusedMembers.cpp's RSqrt body is 1.0 / storageRound(sqrt(x))), and the
        // GLSL.std.450 Sqrt/InverseSqrt instructions the Vulkan NORM lane lowers to carry an
        // ULP bound in the Vulkan spec, not a bit-exact-with-libm guarantee -- the same reason
        // testRmsNorm/testLayerNormMultiAxisConstantProducerAxes above compare with tolerance,
        // not assertExact, at FLOAT. DOUBLE_RTOL is still seven orders of magnitude tighter
        // than this file's bf16/float RTOL, reflecting a handful of ULPs at double precision
        // rather than the single-pass rounding budget of a narrow storage format.
        final double DOUBLE_RTOL = 1e-9;
        VulkanTestDevices.assumeFp64For(selection, DataType.DOUBLE);
        boolean prevHelpers = Nd4j.getEnvironment().helpersAllowed();
        boolean prevDsp = InferenceSession.isDynamicShapePlanEnabled();
        Nd4j.getEnvironment().allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            // rms_norm.
            int rows = 4;
            int cols = 32;
            double eps = 1e-5;
            Random random = new Random(32);
            double[] a = new double[rows * cols];
            for (int i = 0; i < a.length; i++) {
                a[i] = (random.nextDouble() - 0.5) * 6.0;
            }
            double[] g = new double[cols];
            for (int i = 0; i < g.length; i++) {
                g[i] = 0.5 + random.nextDouble();
            }
            INDArray x = Nd4j.create(a, new long[]{rows, cols}).castTo(DataType.DOUBLE);
            INDArray gamma = Nd4j.create(g, new long[]{cols}).castTo(DataType.DOUBLE);

            INDArray normalized = Nd4j.nn.rmsNorm(x, gamma, eps);
            assertEquals(DataType.DOUBLE, normalized.dataType(), "rms_norm DOUBLE dtype");

            double[] expectedRms = new double[a.length];
            for (int r = 0; r < rows; r++) {
                double squares = 0.0;
                for (int c = 0; c < cols; c++) {
                    squares += a[r * cols + c] * a[r * cols + c];
                }
                double inv = 1.0 / Math.sqrt(squares / cols + eps);
                for (int c = 0; c < cols; c++) {
                    expectedRms[r * cols + c] = a[r * cols + c] * inv * g[c];
                }
            }
            assertCloseDouble(expectedRms, normalized.toDoubleVector(), DOUBLE_RTOL, "rms_norm DOUBLE");

            // layer_norm: single trailing reduced axis, channelsFirst gain on axis 1.
            int d0 = 5, d1 = 4, d2 = 20;
            long[] shape = {d0, d1, d2};
            Random layerRandom = new Random(33);
            double[] xl = new double[d0 * d1 * d2];
            for (int i = 0; i < xl.length; i++) {
                xl[i] = (layerRandom.nextDouble() - 0.5) * 6.0;
            }
            double[] gl = new double[d1];
            for (int i = 0; i < gl.length; i++) {
                gl[i] = 0.5 + layerRandom.nextDouble();
            }

            SameDiff sd = SameDiff.create();
            SDVariable input = sd.var("input", Nd4j.create(xl, shape).castTo(DataType.DOUBLE));
            SDVariable gain = sd.var("gain", Nd4j.create(gl, new long[]{d1}).castTo(DataType.DOUBLE));
            SDVariable out = sd.nn().layerNorm(input, gain, true, new long[]{2});
            INDArray result = out.eval();
            assertEquals(DataType.DOUBLE, result.dataType(), "layer_norm DOUBLE dtype");
            assertArrayEquals(shape, result.shape(), "layer_norm DOUBLE shape");

            double[] actual = result.dup('c').data().asDouble();
            double[] expected = new double[xl.length];
            double layerEps = 1e-5;
            for (int i0 = 0; i0 < d0; i0++) {
                for (int i1 = 0; i1 < d1; i1++) {
                    int base = (i0 * d1 + i1) * d2;
                    double sum = 0.0;
                    for (int j = 0; j < d2; j++) {
                        sum += xl[base + j];
                    }
                    double mean = sum / d2;
                    double sqDev = 0.0;
                    for (int j = 0; j < d2; j++) {
                        double d = xl[base + j] - mean;
                        sqDev += d * d;
                    }
                    double variance = sqDev / d2;
                    double stdev = Math.sqrt(variance + layerEps);
                    for (int j = 0; j < d2; j++) {
                        expected[base + j] = ((xl[base + j] - mean) / stdev) * gl[i1];
                    }
                }
            }
            assertCloseDouble(expected, actual, DOUBLE_RTOL, "layer_norm DOUBLE");
        } finally {
            Nd4j.getEnvironment().allowHelpers(prevHelpers);
            InferenceSession.setDynamicShapePlanEnabled(prevDsp);
        }
    }

    @Test
    @DisplayName("A wired empty-axes input composes as identity (reduce_mean) vs all-axes "
            + "(reduce_sum), matching native's noop_with_empty_axes contract, DSP and helpers off")
    void testReduceEmptyAxesIdentityAndAllAxes() {
        boolean prevHelpers = Nd4j.getEnvironment().helpersAllowed();
        boolean prevDsp = InferenceSession.isDynamicShapePlanEnabled();
        Nd4j.getEnvironment().allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            long[] shape = {3, 4};
            double[] raw = new double[]{
                    1, -2, 3, -4,
                    5, -6, 7, -8,
                    9, -10, 11, -12
            };

            // reduce_mean custom op's row (KernelSpecPilots.cpp) sets emptyAxesIsIdentity = true: a
            // wired axes input with zero values returns the data operand unchanged, composed
            // through KernelExprReduceToSpirv's identity branch as a flat elementwise copy.
            try (INDArray input = Nd4j.create(raw, shape).castTo(DataType.DOUBLE);
                 INDArray emptyAxes = Nd4j.empty(DataType.INT)) {
                INDArray meanResult = Nd4j.exec(DynamicCustomOp.builder("reduce_mean")
                        .addInputs(input, emptyAxes)
                        .addBooleanArguments(false)
                        .build())[0];
                try {
                    assertArrayEquals(shape, meanResult.shape(), "reduce_mean empty-axes identity shape");
                    assertEquals(DataType.DOUBLE, meanResult.dataType(), "reduce_mean empty-axes identity dtype");
                    assertExact(raw, meanResult.dup('c').data().asDouble(), "reduce_mean empty-axes identity");
                } finally {
                    meanResult.close();
                }

                // reduce_sum custom op's row has no emptyAxesIsIdentity override (defaults to false,
                // matching reduce_sum.cpp): the same wired-empty-axes-input shape reduces every axis
                // instead, exercising the "else" contract branch.
                INDArray sumResult = Nd4j.exec(DynamicCustomOp.builder("reduce_sum")
                        .addInputs(input, emptyAxes)
                        .addBooleanArguments(false)
                        .build())[0];
                try {
                    assertEquals(1, sumResult.length(), "reduce_sum empty-axes all-axes length");
                    assertEquals(DataType.DOUBLE, sumResult.dataType(), "reduce_sum empty-axes all-axes dtype");
                    double expectedTotal = 0.0;
                    for (double v : raw) {
                        expectedTotal += v;
                    }
                    assertExact(new double[]{expectedTotal}, new double[]{sumResult.getDouble(0)},
                            "reduce_sum empty-axes all-axes");
                } finally {
                    sumResult.close();
                }
            }
        } finally {
            Nd4j.getEnvironment().allowHelpers(prevHelpers);
            InferenceSession.setDynamicShapePlanEnabled(prevDsp);
        }
    }

    /**
     * Runs one (shape, axes) {@code reduce_sum} case across BF16/HALF/FLOAT/DOUBLE on general
     * (non-integer) data. Oracle = eager Vulkan {@code x.sum(axes)}, helpers off -- the
     * literal native Vulkan REDUCE dispatch (KernelTemplates.h's streamedFold/foldTrees,
     * gridPass for the multi-block cases). Candidate = the same op compiled into a SameDiff
     * plan and replayed under {@link GraphExecutionMode#AUTO}. Both sides run the identical
     * kernel, so raw-bit equality holds regardless of SUM's association-order sensitivity on
     * general data: unlike {@link #testReduceDoubleSumMeanMaxBitExact}'s exact-integer trick,
     * this does not avoid the row's fold order (ADR-0141:146, "Accumulation order is part of
     * the definition") -- it compares two executions that must share it exactly.
     */
    private static void runReduceSumBitExactCase(String label, long[] shape, long[] axes) {
        int total = 1;
        for (long d : shape) {
            total *= (int) d;
        }
        Random random = new Random(label.hashCode());
        float[] raw = new float[total];
        for (int i = 0; i < raw.length; i++) {
            raw[i] = (random.nextFloat() - 0.5f) * 20f;
        }
        INDArray source = Nd4j.create(raw, shape);
        try {
            for (DataType dtype : new DataType[]{DataType.BFLOAT16, DataType.HALF, DataType.FLOAT,
                    DataType.DOUBLE}) {
                if (dtype == DataType.DOUBLE) {
                    VulkanTestDevices.assumeFp64For(selection, DataType.DOUBLE);
                }
                if (dtype == DataType.HALF) {
                    VulkanTestDevices.assumeFp16(selection);
                }
                // See runVarianceStdBitExactCase's identical cast/close for why `x` is only
                // closed below when it is not `source` itself (castTo(dtype) is a no-op
                // returning `source` on the FLOAT iteration, since source is built from a
                // float[]).
                INDArray x = source.castTo(dtype);
                try {
                    String what = label + " dtype=" + dtype;
                    INDArray oracle = x.sum(axes);
                    try {
                        assertEquals(dtype, oracle.dataType(), what + ": sum dtype");
                        double[] expected = widenToDouble(oracle);

                        try (SameDiff sd = SameDiff.create()) {
                            SDVariable ph = sd.placeHolder("input", dtype, shape);
                            SDVariable sumOut = sd.sum(ph, false, axes);
                            sd.setOutputs(sumOut.name());
                            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);

                            Map<String, INDArray> placeholders = new LinkedHashMap<>();
                            placeholders.put("input", x);

                            long before = nativeOps.vulkanGetEagerReplayCount();
                            for (int step = 0; step < REPLAY_STEPS; step++) {
                                INDArray actual = sd.output(placeholders, sumOut.name()).get(sumOut.name());
                                assertExact(expected, widenToDouble(actual), what + ": reduce_sum step=" + step);
                            }
                            long after = nativeOps.vulkanGetEagerReplayCount();
                            assertTrue(after > before, what + ": vulkanGetEagerReplayCount() did not "
                                    + "advance -- DSP never replayed through Vulkan");
                            DspPlanAssertions.assertAllSegmentsCompiledWith(sd, "Vulkan", what);
                        }
                    } finally {
                        oracle.close();
                    }
                } finally {
                    if (x != source) {
                        x.close();
                    }
                }
            }
        } finally {
            source.close();
        }
    }

    @Test
    @DisplayName("REDUCE SUM in BF16/HALF/FLOAT/DOUBLE on general (non-integer) data, "
            + "single-block and multi-block (16384 cols, an uneven block count, and 16M "
            + "elements hitting the padded > lanes tier): DSP-compiled Vulkan replay vs "
            + "eager Vulkan, bit-exact")
    void testReduceSumFloatDoubleGeneralData() {
        // testReduceDoubleSumMeanMaxBitExact above deliberately uses integer-exact DOUBLE data,
        // where every partial sum stays exactly representable and exact arithmetic has no
        // association order at all -- raw-bit equality is sound there regardless of whatever
        // fold tree the Vulkan REDUCE lane chose, but that is precisely why it is NOT a test of
        // the row's accumulation order (ADR-0141:146: "Accumulation order is part of the
        // definition"). It is a test that carefully avoids ever exercising it. The cases below
        // use general (non-integer) data instead, and get a sound raw-bit comparison a
        // different way: both operands are genuine Vulkan device executions of the identical
        // reduce_sum kernel (eager dispatch vs the DSP-compiled replay of the same op), not an
        // independently-derived Java reference, so there is no association-order mismatch to
        // tolerate in the first place. See runReduceSumBitExactCase's doc comment.
        boolean prevHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            // 257 columns: not a power of two, not a single-workgroup size -- forces the
            // REDUCE lane's grid launch through a real (small) multi-block fold, the same
            // shape choice testReduceDoubleSumMeanMaxBitExact uses for its MAX case.
            runReduceSumBitExactCase("smallMultiBlock(rows=3,cols=257)", new long[]{3, 257}, new long[]{1});

            // Multi-block, clean division of the reduced extent across blocks*threads.
            runReduceSumBitExactCase("multiBlockClean(rows=2,cols=16384)", new long[]{2, 16384}, new long[]{1});

            // Multi-block, extent does NOT divide evenly across blocks (16411 is prime).
            runReduceSumBitExactCase("multiBlockUneven(rows=3,cols=16411)", new long[]{3, 16411}, new long[]{1});

            // 16M elements: forces gridPass's padded > lanes pre-fold tier -- see
            // runVarianceStdBitExactCase's comment on the identical size for the tiering math
            // (ReduceBlock.cpp's reduceKernelBlock() caps lanes at 256 and blocks at 512).
            runReduceSumBitExactCase("multiBlockPaddedGtLanes(rows=1,cols=16777216)",
                    new long[]{1, 16_777_216}, new long[]{1});
        } finally {
            Nd4j.getEnvironment().allowHelpers(prevHelpers);
        }
    }
}
