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
package org.eclipse.deeplearning4j.nd4j.linalg.ops;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * With K == 1, a GEMM/GEMV/batched-GEMM whose single product is (+0) * (-0) == -0 (IEEE 754) must
 * still report +0, because the mathematically correct sum over K == 1 is 0 + (-0) == +0, not the
 * raw product. The native accumulators (usualGemm/usualGemv/batchedGemm on CPU, usualCudaGemm/
 * usualCudaGemv/batchedCudaGemm on CUDA — see libnd4j/include/helpers/{cpu,cuda}/MmulHelper.{cpp,cu})
 * must zero-initialize their running sum rather than seed it with the first product: seeding with
 * the first product would return the sign of the raw product (-0) instead of the sign of the
 * zero-initialized sum (+0) that every other K and every row-major fast path produces, and would
 * read A/B out of bounds for K == 0. The accumulators zero-initialize and keep the k >= 0
 * read/accumulate order unchanged.
 *
 * <p>This class proves +0 by raw bits (never by magnitude: {@code assertEquals(0.0, x)} is true
 * for -0 too), across every memory layout a view can present, for every float storage type, for
 * the mixed-type fallback, and confirms K == 0 still returns an empty result without touching the
 * fixed accumulators at all.
 */
@Tag(TagNames.CUSTOM_FUNCTIONALITY)
@NativeTag
public class MatmulSignOfZeroTest extends BaseNd4jTestWithBackends {

    private static final DataType[] FLOAT_TYPES = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF};

    private static final int M = 4;
    private static final int N = 3;
    private static final int BATCH = 2;

    /** How an operand sits in memory; TRANSPOSED and STRIDED exercise the general (non-BLAS-row-major) path. */
    enum Layout { C, F, TRANSPOSED, STRIDED }

    public static Stream<Arguments> dtypeConfigs() {
        return configs().flatMap(backend -> Arrays.stream(FLOAT_TYPES)
                .map(type -> Arguments.of(backend.get()[0], type)));
    }

    public static Stream<Arguments> dtypeLayoutConfigs() {
        return configs().flatMap(backend -> Arrays.stream(FLOAT_TYPES)
                .flatMap(type -> Arrays.stream(Layout.values())
                        .map(layout -> Arguments.of(backend.get()[0], type, layout))));
    }

    /**
     * [M,1] x [1,N], K == 1: usualGemm's general strided path is forced whenever the layout isn't
     * plain row-major 'c' on both operands (TRANSPOSED/STRIDED), and HALF forces usualGemm
     * regardless of layout because MmulHelper's BLAS fast path only covers FLOAT/DOUBLE.
     */
    @ParameterizedTest
    @MethodSource("dtypeLayoutConfigs")
    public void gemmAllNegativeZeroProductSign(Nd4jBackend backend, DataType type, Layout layout) {
        INDArray a = zerosMatrix(type, M, 1, false, layout);
        INDArray b = zerosMatrix(type, 1, N, true, layout);
        String label = type + " " + layout + " GEMM [M,1]x[1,N], K=1, (+0)*(-0)";
        INDArray[] out = Nd4j.exec(new Mmul(a, b, false, false, false));
        assertEquals(type, out[0].dataType(), label);
        assertAllPositiveZero(out[0], label);
    }

    /**
     * [M,1] x [1] (a rank-1 vector), K == 1: the GEMV path (usualGemv on CPU; on CUDA, GEMV has no
     * same-type-HALF cuBLAS branch at all, so usualCudaGemv runs for HALF regardless of layout).
     */
    @ParameterizedTest
    @MethodSource("dtypeLayoutConfigs")
    public void gemvAllNegativeZeroProductSign(Nd4jBackend backend, DataType type, Layout layout) {
        INDArray a = zerosMatrix(type, M, 1, false, layout);
        INDArray x = zerosFlat(type, 1, true).reshape(1);
        String label = type + " " + layout + " GEMV [M,1]x[1], K=1, (+0)*(-0)";
        INDArray[] out = Nd4j.exec(new Mmul(a, x, false, false, false));
        assertEquals(type, out[0].dataType(), label);
        assertAllPositiveZero(out[0], label);
    }

    /**
     * [M,1] x [batch,1,N]: an ONNX-broadcast matmul (mismatched ranks, the 2D side applied to every
     * batch entry of the 3D side) that matmul.cpp's shape function routes to MmulHelper::mmulNxN,
     * which calls batchedGemm/batchedCudaGemm unconditionally for every dtype on both backends —
     * no BLAS/cuBLAS gate exists for this path, so it is deterministic independent of GPU arch.
     */
    @ParameterizedTest
    @MethodSource("dtypeLayoutConfigs")
    public void batchedAllNegativeZeroProductSign(Nd4jBackend backend, DataType type, Layout layout) {
        INDArray x = zerosMatrix(type, M, 1, false, layout);
        INDArray y = zerosFlat(type, BATCH * N, true).reshape(BATCH, 1, N);
        String label = type + " " + layout + " batched [M,1]x[batch,1,N], K=1, (+0)*(-0)";
        INDArray[] out = Nd4j.exec(new Mmul(x, y, false, false, false));
        assertEquals(type, out[0].dataType(), label);
        assertAllPositiveZero(out[0], label);
    }

    /**
     * A transpose flag on a same-rank (2D, or 3D batched) K == 1 GEMM: on CUDA, MmulHelper::matmul
     * hands transposed operands to cuBLAS strided-batched GEMM before mmulMxM's zero-seeded guard,
     * which is how matmul_bp's vector gradients (eps column x transposed y column) reach the GEMM.
     */
    @ParameterizedTest
    @MethodSource("dtypeConfigs")
    public void transposedFlagAllNegativeZeroProductSign(Nd4jBackend backend, DataType type) {
        INDArray aT = zerosMatrix(type, 1, M, false);
        INDArray bT = zerosMatrix(type, N, 1, true);
        String label = type + " GEMM op([1,M])^T x op([N,1])^T, K=1, (+0)*(-0)";
        INDArray[] out = Nd4j.exec(new Mmul(aT, bT, true, true, false));
        assertEquals(type, out[0].dataType(), label);
        assertArrayEquals(new long[] {M, N}, out[0].shape(), label);
        assertAllPositiveZero(out[0], label);

        INDArray xT = zerosFlat(type, BATCH * M, false).reshape(BATCH, 1, M);
        INDArray y = zerosFlat(type, BATCH * N, true).reshape(BATCH, 1, N);
        String batchedLabel = type + " batched GEMM op([batch,1,M])^T x [batch,1,N], K=1, (+0)*(-0)";
        INDArray[] batched = Nd4j.exec(new Mmul(xT, y, true, false, false));
        assertEquals(type, batched[0].dataType(), batchedLabel);
        assertArrayEquals(new long[] {BATCH, M, N}, batched[0].shape(), batchedLabel);
        assertAllPositiveZero(batched[0], batchedLabel);
    }

    /**
     * HALF x BFLOAT16 hits MmulHelper's mixed-type fallback: mixedGemmComputeType upcasts both
     * operands (and a transient copy of the output) to FLOAT32 to compute, then narrows the FLOAT32
     * result back into the output buffer — narrowing +0 never changes its sign. The op itself
     * allocates the output as HALF: matmulOutputType ties same-byte-width float types to the first
     * operand (HALF here), it does not promote the tie to FLOAT32.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void mixedDtypeFallbackAllNegativeZeroProductSign(Nd4jBackend backend) {
        INDArray a = zerosMatrix(DataType.HALF, M, 1, false);
        INDArray b = zerosMatrix(DataType.BFLOAT16, 1, N, true);
        String label = "HALF x BFLOAT16 mixed-type GEMM [M,1]x[1,N], K=1, (+0)*(-0)";
        INDArray[] out = Nd4j.exec(new Mmul(a, b, false, false, false));
        assertEquals(DataType.HALF, out[0].dataType(), label);
        assertAllPositiveZero(out[0], label);
    }

    /**
     * HALF x HALF into a caller-provided FLOAT output is CUDA's mixed-output cuBLAS branch
     * (cublasGemmEx 16F x 16F -> 32F for both GEMM and GEMV), whose K == 1 rank-1 shortcut kept the
     * raw -0 product (#306b). It must reach the zero-seeded FLOAT32 route like every same-type case.
     * The output starts as a nonzero sentinel so a kernel that never writes it cannot pass.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void halfIntoFloatOutputAllNegativeZeroProductSign(Nd4jBackend backend) {
        INDArray a = zerosMatrix(DataType.HALF, M, 1, false);
        INDArray b = zerosMatrix(DataType.HALF, 1, N, true);
        INDArray z = Nd4j.create(DataType.FLOAT, M, N).assign(7.0);
        Nd4j.exec(new Mmul(a, b, z, 1.0, 0.0, MMulTranspose.allFalse()));
        assertAllPositiveZero(z, "HALF x HALF -> FLOAT GEMM [M,1]x[1,N], K=1, (+0)*(-0)");

        INDArray x = zerosFlat(DataType.HALF, 1, true).reshape(1);
        INDArray y = Nd4j.create(DataType.FLOAT, M).assign(7.0);
        Nd4j.exec(new Mmul(a, x, y, 1.0, 0.0, MMulTranspose.allFalse()));
        assertAllPositiveZero(y, "HALF x HALF -> FLOAT GEMV [M,1]x[1], K=1, (+0)*(-0)");
    }

    /**
     * K == 0 never reaches any MmulHelper kernel: matmul.cpp short-circuits on an empty input for
     * both arithmetic == 0 (the legacy path) and arithmetic == 1 (SERIAL_FMA), and its shape
     * function forces the allocated output to be genuinely empty (0 elements) whenever either input
     * is empty. This is a non-conflicting, higher-priority layer above the K == 0 OOB read the
     * zero-init fix also eliminated inside the kernels themselves.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void kEqualsZeroReturnsEmptyWithoutCrashing(Nd4jBackend backend) {
        for (Mmul.Arithmetic arithmetic : Mmul.Arithmetic.values()) {
            INDArray x = Nd4j.create(DataType.FLOAT, M, 0);
            INDArray y = Nd4j.create(DataType.FLOAT, 0, N);
            String label = "K=0 arithmetic=" + arithmetic;
            INDArray[] out = Nd4j.exec(new Mmul(x, y, null, 1.0, 0.0, MMulTranspose.allFalse(), arithmetic));
            assertTrue(out[0].isEmpty(), label + ": output should be empty");
            assertEquals(DataType.FLOAT, out[0].dataType(), label);
        }
    }

    /** A flat array of {@code type}, every element the zero of the given sign, built from raw bits. */
    private static INDArray zerosFlat(DataType type, int length, boolean negative) {
        switch (type) {
            case DOUBLE: {
                long[] bits = new long[length];
                Arrays.fill(bits, negative ? Long.MIN_VALUE : 0L);
                INDArray out = Nd4j.create(DataType.DOUBLE, length);
                Nd4j.exec(new BitCast(Nd4j.createFromArray(bits), DataType.DOUBLE, out));
                return out;
            }
            case FLOAT: {
                int[] bits = new int[length];
                Arrays.fill(bits, negative ? Integer.MIN_VALUE : 0);
                INDArray out = Nd4j.create(DataType.FLOAT, length);
                Nd4j.exec(new BitCast(Nd4j.createFromArray(bits), DataType.FLOAT, out));
                return out;
            }
            case HALF:
            case BFLOAT16: {
                long[] bits = new long[length];
                Arrays.fill(bits, negative ? 0x8000L : 0L);
                INDArray out = Nd4j.create(type, length);
                try (INDArray raw = Nd4j.createFromArray(bits).castTo(DataType.UINT16)) {
                    Nd4j.exec(new BitCast(raw, type, out));
                }
                return out;
            }
            default:
                throw new IllegalArgumentException("unsupported float type " + type);
        }
    }

    /** A [rows, cols] matrix of {@code type}, every element the zero of the given sign, row-major. */
    private static INDArray zerosMatrix(DataType type, long rows, long cols, boolean negative) {
        return zerosFlat(type, (int) (rows * cols), negative).reshape(rows, cols);
    }

    /** As above, laid out in memory as {@code layout}; every layout keeps shape [rows, cols]. */
    private static INDArray zerosMatrix(DataType type, long rows, long cols, boolean negative, Layout layout) {
        switch (layout) {
            case F:
                return zerosMatrix(type, rows, cols, negative).dup('f');
            case TRANSPOSED:
                return zerosMatrix(type, cols, rows, negative).transpose();
            case STRIDED:
                INDArray wide = zerosFlat(type, (int) ((rows + 3) * (2 * cols + 1)), negative)
                        .reshape(rows + 3, 2 * cols + 1);
                return wide.get(NDArrayIndex.interval(2, rows + 2), NDArrayIndex.interval(1, 2, 2 * cols + 1));
            default:
                return zerosMatrix(type, rows, cols, negative);
        }
    }

    /**
     * Every element of {@code out} must be exactly +0 by raw bits — {@code assertEquals(0.0, x)}
     * would also pass for -0, so this widens (HALF/BFLOAT16/FLOAT to FLOAT32; DOUBLE stays DOUBLE,
     * read directly) and compares {@link Float#floatToRawIntBits}/{@link Double#doubleToRawLongBits}
     * to 0 exactly. Widening or narrowing a zero never changes its sign (IEEE 754), so this is a
     * faithful check of the original output's sign regardless of storage width.
     */
    private static void assertAllPositiveZero(INDArray out, String label) {
        INDArray flat = out.reshape(out.length());
        boolean isDouble = out.dataType() == DataType.DOUBLE;
        for (long i = 0; i < flat.length(); i++) {
            if (isDouble) {
                long bits = Double.doubleToRawLongBits(flat.getDouble(i));
                assertEquals(0L, bits, label + " index " + i + " bits=0x" + Long.toHexString(bits));
            } else {
                int bits = Float.floatToRawIntBits(flat.getFloat(i));
                assertEquals(0, bits, label + " index " + i + " bits=0x" + Integer.toHexString(bits));
            }
        }
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
