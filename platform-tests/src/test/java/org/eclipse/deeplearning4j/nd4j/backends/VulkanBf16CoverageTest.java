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
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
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

    private static NativeOps nativeOps;

    @BeforeAll
    static void setup() {
        assertNotNull(Nd4j.getBackend(), "The Vulkan test profile did not initialize an ND4J backend");
        NativeOps activeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
        assertNotNull(activeOps, "The Vulkan test profile did not initialize NativeOps");
        assertEquals(VULKAN_BINDINGS_CLASS, activeOps.getClass().getName(),
                "This suite must run through the Vulkan backend");
        nativeOps = MultiBackendNativeOpsHolder.getInstance().getOpsForDeviceType(DeviceType.VULKAN_GPU);
        assertSame(activeOps, nativeOps,
                "NativeOpsHolder and the multi-backend registry must share one Vulkan binding");
        VulkanTestDevices.Selection selection = VulkanTestDevices.select(nativeOps);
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
}
