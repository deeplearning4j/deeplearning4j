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
import org.nd4j.linalg.api.ops.impl.transforms.custom.MarlinMatmul;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * {@code marlin_matmul} parity: the output of the fused INT4 dequantize + GEMM against an exact DOUBLE
 * reference, within the central contraction envelope (MatmulContractionBound) — NOT bit-exact, because
 * cuBLAS's fixed accumulation order differs from the CPU reference's ascending-k order while both are
 * FP32 accumulators (the design report's test-parity ruling; the op registers no KernelSpec row, so
 * there is no second lane and ADR-0184's bit-exact lane parity does not apply).
 *
 * <p>The composed bound, per element: the envelope {@code boundFromMagnitude(M, K, u)} with
 * {@code M = sum_k |x_k||W_k|} of the EXACT dequantized weight (both sides' contraction operands) and
 * {@code u} the output storage's roundoff, plus one more {@code u * M}: each dequantized weight rounds
 * once into the op's storage dtype before the contraction (the DOUBLE reference uses the exact value),
 * a relative {@code u} on every product, which the envelope's own addend roundings do not cover.
 *
 * <p>Run-to-run determinism is asserted too: the CUDA path is one cuBLAS GemmEx call with no split-K
 * atomics, the CPU path sequential loops — both fixed-order, so repeating the call reproduces the
 * output bit for bit.
 */
public class MarlinMatmulParityTest extends BaseNd4jTestWithBackends {

    @Override
    public char ordering() {
        return 'c';
    }

    private boolean isCudaBackend() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA;
    }

    static List<Named<Case>> cases() {
        final List<Named<Case>> cases = new ArrayList<>();
        final int[][] shapes = {{1, 64, 8}, {5, 130, 128}, {16, 64, 512}};
        final int[] groups = {64, 128, -1};
        int seed = 0;
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.HALF}) {
            for (int[] shape : shapes) {
                for (int groupSize : groups) {
                    cases.add(Named.of(dtype + "/" + shape[0] + "x" + shape[1] + "x" + shape[2]
                            + "/groupSize=" + groupSize,
                            new Case(dtype, shape[0], shape[1], shape[2], groupSize, seed++)));
                }
            }
        }
        return cases;
    }

    static final class Case {
        final DataType dtype;
        final int m;
        final int k;
        final int n;
        final int groupSize;
        final int seed;

        Case(DataType dtype, int m, int k, int n, int groupSize, int seed) {
            this.dtype = dtype;
            this.m = m;
            this.k = k;
            this.n = n;
            this.groupSize = groupSize;
            this.seed = seed;
        }

        int numGroups() {
            return groupSize > 0 ? (k + groupSize - 1) / groupSize : 1;
        }

        int effectiveGroup() {
            return groupSize > 0 ? groupSize : k;
        }
    }

    // Seeded manual generators: no RNG interplay, every case reproducible from its seed
    private static INDArray packedOf(Case c, Random rng) {
        final byte[] bytes = new byte[c.k * (c.n / 2)];
        rng.nextBytes(bytes);
        return Nd4j.createFromArray(bytes).reshape(c.k, c.n / 2).castTo(DataType.UINT8);
    }

    private static INDArray scalesOf(Case c, Random rng) {
        final float[] values = new float[c.numGroups() * c.n];
        for (int i = 0; i < values.length; i++) values[i] = 0.25f + 0.75f * rng.nextFloat();
        return Nd4j.createFromArray(values).reshape(c.numGroups(), c.n).castTo(c.dtype);
    }

    private static INDArray activationsOf(Case c, Random rng) {
        final float[] values = new float[c.m * c.k];
        for (int i = 0; i < values.length; i++) values[i] = 2.0f * (rng.nextFloat() - 0.5f);
        return Nd4j.createFromArray(values).reshape(c.m, c.k).castTo(c.dtype);
    }

    /**
     * The parity of every case within the composed envelope, and the bit-exact repeat run.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void matmulMatchesTheExactDoubleReferenceWithinTheCentralEnvelope(Case c) {
        final Random rng = new Random(c.seed);
        final INDArray packed = packedOf(c, rng);
        final INDArray scales = scalesOf(c, rng);
        final INDArray x = activationsOf(c, rng);

        // The exact reference: dequantize in DOUBLE, contract in DOUBLE
        final double[] expected = new double[c.m * c.n];
        final double[] magnitudeValues = new double[c.m * c.n];
        final double[] xValues = x.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final double[] scaleValues = scales.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        final int[] packedValues = packed.toIntVector();
        for (int mi = 0; mi < c.m; mi++) {
            for (int ni = 0; ni < c.n; ni++) {
                double sum = 0.0;
                double magnitude = 0.0;
                for (int ki = 0; ki < c.k; ki++) {
                    final long flat = (long) ki * c.n + ni;
                    final int code = (packedValues[(int) (flat / 2)] >> ((int) (flat % 2)) * 4) & 0xF;
                    final double w = (code - 8) * scaleValues[(ki / c.effectiveGroup()) * c.n + ni];
                    final double product = xValues[mi * c.k + ki] * w;
                    sum += product;
                    magnitude += Math.abs(product);
                }
                expected[mi * c.n + ni] = sum;
                magnitudeValues[mi * c.n + ni] = magnitude;
            }
        }
        final INDArray expectedRef = Nd4j.createFromArray(expected).reshape(c.m, c.n);
        final INDArray magnitude = Nd4j.createFromArray(magnitudeValues).reshape(c.m, c.n);

        // The composed bound: the envelope at the output storage's roundoff, plus one more roundoff of
        // the magnitude (each dequantized weight rounds once into the op's storage dtype)
        final double u = MatmulContractionBound.unitRoundoff(c.dtype);
        final INDArray bound = MatmulContractionBound.boundFromMagnitude(magnitude, c.k, u)
                .addi(magnitude.mul(u));

        final INDArray first = Nd4j.exec(new MarlinMatmul(x, packed, scales, c.groupSize))[0];
        assertArrayEquals(new long[]{c.m, c.n}, first.shape(), "the output is [M, N] in the input's type");
        assertEquals(c.dtype, first.dataType(), "the output takes the input's data type");
        MatmulContractionBound.assertWithin(c.dtype + "/" + c.m + "x" + c.k + "x" + c.n + "/groupSize="
                + c.groupSize + ": the fused INT4 GEMM matches the exact DOUBLE reference within the "
                + "central envelope", expectedRef, first.castTo(DataType.DOUBLE), bound);

        // Determinism: the same call again reproduces the output bit for bit
        final INDArray second = Nd4j.exec(new MarlinMatmul(x, packed, scales, c.groupSize))[0];
        assertTrue(Arrays.equals(first.castTo(DataType.DOUBLE).dup('c').data().asDouble(),
                        second.castTo(DataType.DOUBLE).dup('c').data().asDouble()),
                "the fixed-order accumulation is run-to-run deterministic");
    }

    /**
     * Every rejection names its own rule: the packed rows, the scales' shape and type, the group size,
     * and the dense-row-major admission (an F-ordered operand is declined, never silently misread).
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("rejections")
    void theOpDeclinesWhatItsContractCannotHold(Runnable rejection) {
        rejection.run();
    }

    static List<Named<Runnable>> rejections() {
        final float[] xValues = new float[2 * 64];
        final Random rng = new Random(42);
        for (int i = 0; i < xValues.length; i++) xValues[i] = 2.0f * (rng.nextFloat() - 0.5f);
        final INDArray x = Nd4j.createFromArray(xValues).reshape(2, 64);
        final byte[] packedBytes = new byte[64 * 4];
        rng.nextBytes(packedBytes);
        final INDArray packedOk = Nd4j.createFromArray(packedBytes).reshape(64, 4).castTo(DataType.UINT8);
        final float[] scaleValues = new float[1 * 8];
        for (int i = 0; i < scaleValues.length; i++) scaleValues[i] = 0.25f + 0.75f * rng.nextFloat();
        final INDArray scalesOk = Nd4j.createFromArray(scaleValues).reshape(1, 8);
        final List<Named<Runnable>> rejections = new ArrayList<>();
        rejections.add(Named.of("packed rows != K",
                (Runnable) () -> assertThrows(RuntimeException.class,
                        () -> Nd4j.exec(new MarlinMatmul(x, Nd4j.createFromArray(packedBytes).reshape(63, 4)
                                .castTo(DataType.UINT8), scalesOk, 64)),
                        "X has 64 input channels, so the packed weights must have 64 rows")));
        rejections.add(Named.of("scales of the wrong shape",
                (Runnable) () -> assertThrows(RuntimeException.class,
                        () -> Nd4j.exec(new MarlinMatmul(x, packedOk,
                                Nd4j.createFromArray(scaleValues).reshape(2, 8), 64)),
                        "the scales must hold one value per group of 64 channels and output channel, [1, 8]")));
        rejections.add(Named.of("scales of another dtype than the input",
                (Runnable) () -> assertThrows(RuntimeException.class,
                        () -> Nd4j.exec(new MarlinMatmul(x, packedOk, scalesOk.castTo(DataType.HALF), 64)),
                        "the scales must have the input's data type FLOAT")));
        rejections.add(Named.of("groupSize neither positive nor -1",
                (Runnable) () -> assertThrows(RuntimeException.class,
                        () -> Nd4j.exec(new MarlinMatmul(x, packedOk, scalesOk, 0)),
                        "groupSize must be positive or -1 for one per-channel group, got 0")));
        rejections.add(Named.of("an F-ordered input matches dense row-major",
                (Runnable) () -> {
                    final INDArray ref = Nd4j.exec(new MarlinMatmul(x, packedOk, scalesOk, 64))[0];
                    final INDArray got = Nd4j.exec(new MarlinMatmul(x.dup('f'), packedOk, scalesOk, 64))[0];
                    assertEquals(ref, got, "F-ordered input must match dense row-major output");
                }));
        rejections.add(Named.of("a stepped view of the input matches dense row-major",
                (Runnable) () -> {
                    final float[] wide = new float[2 * 128];
                    for (int r = 0; r < 2; r++) {
                        for (int c = 0; c < 64; c++) {
                            wide[r * 128 + c * 2] = xValues[r * 64 + c];
                            wide[r * 128 + c * 2 + 1] = -999.0f;
                        }
                    }
                    final INDArray strided = Nd4j.createFromArray(wide).reshape(2, 128)
                            .get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 128));
                    final INDArray ref = Nd4j.exec(new MarlinMatmul(x, packedOk, scalesOk, 64))[0];
                    final INDArray got = Nd4j.exec(new MarlinMatmul(strided, packedOk, scalesOk, 64))[0];
                    assertEquals(ref, got, "stepped view input must match dense row-major output");
                }));
        return rejections;
    }
}
