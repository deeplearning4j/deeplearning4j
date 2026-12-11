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

package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Named;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The cuBLAS reduced-precision-reduction contract (ADR-0184 §5) for a HALF/BF16-output GEMM on CUDA, the
 * exposed case: with CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION OR'd into the handle's math mode
 * ({@code zluda::cublasHandleMathMode}, every cublasSetMathMode site), the split-K partials reduce in the
 * FP32 compute type, never in the 16-bit output type — the narrower intermediate the rule forbids.
 *
 * <p>Two assertions per case:
 * <ul>
 *   <li><b>Repeat-run bitwise determinism</b> — the same call twice produces the identical bits (the
 *       fixed reduction order the flag guarantees; a 16-bit reduction would drift run to run).</li>
 *   <li><b>Accumulator width vs an FP32 reference rounded once</b> — the output sits within the central
 *       contraction envelope computed at the output store's roundoff ({@code u = HALF/BFLOAT16}), whose
 *       gamma term the helper always takes at FLOAT32's roundoff: the width a reduction-in-FP32 contract
 *       admits. A 16-bit partial reduction stalls far past this bound (the u-cublas-knobs margin model:
 *       28x to 55x it on the K = 2^17 probe), so the check discriminates the knob without needing the
 *       device to have split this particular call.</li>
 * </ul>
 *
 * <p>The shapes aim at the split-K regime (K several multiples of the MMA's K, M decode-small), which also
 * serves the vocab-projection shapes ({@code M = 1..16, N >= 1024}) where the Lt gap window chooses split-K.
 */
public class CublasReducedPrecisionReductionDeterminismTest extends BaseNd4jTestWithBackends {

    @Override
    public char ordering() {
        return 'c';
    }

    private boolean isCudaBackend() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA;
    }

    static List<Named<Case>> cases() {
        final List<Named<Case>> cases = List.of(
                Named.of("HALF/1x8192x2048", new Case(DataType.HALF, 1, 8192, 2048, 0)),
                Named.of("HALF/8x4096x1024", new Case(DataType.HALF, 8, 4096, 1024, 1)),
                Named.of("HALF/1x131072x64", new Case(DataType.HALF, 1, 131072, 64, 2)),
                Named.of("BFLOAT16/1x8192x2048", new Case(DataType.BFLOAT16, 1, 8192, 2048, 3)),
                Named.of("BFLOAT16/8x4096x1024", new Case(DataType.BFLOAT16, 8, 4096, 1024, 4)));
        return cases;
    }

    static final class Case {
        final DataType dtype;
        final int m;
        final int k;
        final int n;
        final int seed;

        Case(DataType dtype, int m, int k, int n, int seed) {
            this.dtype = dtype;
            this.m = m;
            this.k = k;
            this.n = n;
            this.seed = seed;
        }
    }

    /** Seeded mid-binade values of {@code dtype}; scaled for large K on HALF so the exact dot stays below 65504. */
    private static INDArray midBinade(DataType dtype, int rows, int cols, float lo, float span, Random rng) {
        final float[] values = new float[rows * cols];
        for (int i = 0; i < values.length; i++) values[i] = lo + span * rng.nextFloat();
        return Nd4j.createFromArray(values).reshape(rows, cols).castTo(dtype);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void halfWidthOutputGemmReducesInTheAccumulatorType(Case c) {
        // The knob is a cuBLAS one; the CPU backends have no cuBLAS handle to set
        Assumptions.assumeTrue(isCudaBackend(), "the reduced-precision-reduction flag is a cuBLAS handle knob");

        final Random rng = new Random(c.seed);
        // Values in [0.5, 1.5) (or [0.25, 0.75) for HALF K > 32768 where mean 1.0 * K = 131072 overflows FP16's
        // 65504 max finite): every product lands mid-binade, so the 16-bit partial reduction's stall behaviour
        // (half an ulp of the running sum absorbing the chunk sums) is exercised while FP32 accumulation stays finite.
        final float lo = (c.dtype == DataType.HALF && c.k > 32768) ? 0.25f : 0.5f;
        final float span = (c.dtype == DataType.HALF && c.k > 32768) ? 0.5f : 1.0f;
        final INDArray x = midBinade(c.dtype, c.m, c.k, lo, span, rng);
        final INDArray y = midBinade(c.dtype, c.k, c.n, lo, span, rng);

        // The exact reference: the same stored operands contracted in DOUBLE
        final INDArray expected = Nd4j.matmul(x.castTo(DataType.DOUBLE), y.castTo(DataType.DOUBLE));

        // The composed bound: the envelope at the output store's roundoff (gamma stays at FLOAT32's — the
        // accumulator width under test) plus one more roundoff of the magnitude for the final store
        final double u = MatmulContractionBound.unitRoundoff(c.dtype);
        final INDArray magnitude = MatmulContractionBound.magnitude(x, y, false, false, false, 1.0);
        final INDArray bound = MatmulContractionBound.boundFromMagnitude(magnitude, c.k, u).addi(magnitude.mul(u));

        // Repeat-run bitwise determinism
        final INDArray first = Nd4j.matmul(x, y);
        final INDArray second = Nd4j.matmul(x, y);
        assertArrayEquals(new long[]{c.m, c.n}, first.shape(), "the GEMM output is [M, N]");
        assertTrue(Arrays.equals(first.castTo(DataType.DOUBLE).dup('c').data().asDouble(),
                        second.castTo(DataType.DOUBLE).dup('c').data().asDouble()),
                "the same HALF-output GEMM call twice must be bit-identical (the flag pins the reduction "
                        + "to the FP32 compute type in a fixed order; a 16-bit partial reduction drifts)");

        // Accumulator width: the FP32-reduced output sits within the envelope of a FLOAT32-accumulating
        // contraction stored once into the output type
        MatmulContractionBound.assertWithin(c.dtype + "/" + c.m + "x" + c.k + "x" + c.n
                + ": the HALF-output GEMM must reduce its partials in the FP32 compute type (the central "
                + "envelope at the store's roundoff; a 16-bit partial reduction stalls 28x-55x past it)",
                expected, first.castTo(DataType.DOUBLE), bound);
    }
}
