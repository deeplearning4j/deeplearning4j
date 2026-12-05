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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.MatmulContractionBound;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.List;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The oneDNN eager contraction through the composed delegation backend (ADR-0159 Section 3a): matmul's
 * CONTRACT/1 region with the central {@code contract_presentation} fold, transposed operands as strided views,
 * and the batch-shared weight case that the deleted {@code platform/mkldnn/matmul.cpp} used to cover. Every
 * case proves the helper actually executed (native op timing records a helper run for the op), then compares
 * against the generic op body with helpers disabled.
 */
@Isolated("Toggles the process-wide helper switch and op timing")
public class OneDnnContractParityTest {

    private static boolean cpuWithOnednn() {
        return Nd4j.getEnvironment().isCPU()
                && Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN");
    }

    private static <T> T withHelpers(boolean helpers, Supplier<T> body) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        env.allowHelpers(helpers);
        try {
            return body.get();
        } finally {
            env.allowHelpers(previous);
        }
    }

    /** Runs {@code body} with native op timing and returns whether a oneDNN-engine helper executed for {@code op}. */
    private static boolean helperRan(String op, Runnable body) {
        return HelperEngineTiming.helperRanOn(op, HelperEngineTiming.ONEDNN, body);
    }

    private static INDArray sequence(DataType type, long... shape) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] values = new float[(int) n];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 37) % 23) / 8.0f - 1.25f;
        return Nd4j.create(values, shape).castTo(type);
    }

    private static INDArray exec(boolean helpers, String op, INDArray[] inputs, long[] iArgs, long[] outShape) {
        return withHelpers(helpers, () -> {
            INDArray out = Nd4j.create(inputs[0].dataType(), outShape);
            DynamicCustomOp.DynamicCustomOpsBuilder builder =
                    DynamicCustomOp.builder(op).addInputs(inputs).addOutputs(out);
            if (iArgs.length > 0) builder.addIntegerArguments(iArgs);
            Nd4j.exec(builder.build());
            return out.dup();
        });
    }

    /**
     * A vendor contraction's summation order is not exposed by the API, so it is held to the contraction envelope
     * ({@link MatmulContractionBound}, ADR-0184 decision 5) instead of to the native fold; shape and dtype stay
     * exact and NaN and infinity must agree exactly.
     */
    private static void assertWithinContraction(INDArray expected, INDArray actual, INDArray bound, String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape mismatch");
        assertEquals(expected.dataType(), actual.dataType(), what + ": dtype mismatch");
        MatmulContractionBound.assertWithin(what, expected, actual, bound);
    }

    /** The envelope of {@code matmul(x, y)} under the op's transpose iArgs, rounded at the output type. */
    private static INDArray matmulBound(INDArray x, INDArray y, long[] iArgs, DataType outputType) {
        return MatmulContractionBound.bound(x, y, iArgs[0] == 1, iArgs[1] == 1, iArgs[2] == 1, 1.0,
                MatmulContractionBound.unitRoundoff(outputType));
    }

    private static INDArray absoluteDouble(INDArray arr) {
        return Transforms.abs(arr.castTo(DataType.DOUBLE), true);
    }

    /** helpers on must run the oneDNN helper and stay inside the matmul contraction envelope of helpers off. */
    private static void assertDelegatedParity(String op, INDArray[] inputs, long[] iArgs, long[] outShape,
                                              String what) {
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = exec(true, op, inputs, iArgs, outShape));
        assertTrue(ran, what + ": the oneDNN helper did not execute (the derived row declined)");
        INDArray nativeOut = exec(false, op, inputs, iArgs, outShape);
        assertWithinContraction(nativeOut, helperOut[0],
                matmulBound(inputs[0], inputs[1], iArgs, nativeOut.dataType()), what);
    }

    static Stream<Arguments> matmulCases() {
        // left shape, right shape, transX, transY, output shape
        return Stream.of(
                Arguments.of("plain", new long[]{5, 7}, new long[]{7, 3}, 0, 0, new long[]{5, 3}),
                Arguments.of("transposeA", new long[]{7, 5}, new long[]{7, 3}, 1, 0, new long[]{5, 3}),
                Arguments.of("transposeB", new long[]{5, 7}, new long[]{3, 7}, 0, 1, new long[]{5, 3}),
                Arguments.of("transposeBoth", new long[]{7, 5}, new long[]{3, 7}, 1, 1, new long[]{5, 3}),
                Arguments.of("batched", new long[]{2, 5, 7}, new long[]{2, 7, 3}, 0, 0, new long[]{2, 5, 3}),
                Arguments.of("sharedWeight", new long[]{2, 5, 7}, new long[]{7, 3}, 0, 0, new long[]{2, 5, 3}),
                Arguments.of("sharedWeightTransposed", new long[]{2, 5, 7}, new long[]{3, 7}, 0, 1,
                        new long[]{2, 5, 3}),
                Arguments.of("batchedRank4", new long[]{2, 2, 5, 7}, new long[]{2, 2, 7, 3}, 0, 0,
                        new long[]{2, 2, 5, 3}));
    }

    /**
     * helpers on runs the oneDNN helper iff {@code admitted}. A declined row runs the generic body twice and is
     * bit-exact; an admitted row is a vendor contraction held to the matmul envelope, unless {@code exactSums}:
     * integer operands whose every partial sum both accumulators hold exactly, which no summation order changes.
     */
    private static void assertParityAdmittedIff(boolean admitted, boolean exactSums, String op, INDArray[] inputs,
                                                long[] iArgs, INDArray out, String what) {
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = execInto(true, op, inputs, iArgs, out.dup()));
        assertEquals(admitted, ran, what + ": oneDNN helper " + (ran ? "ran" : "did not run"));
        INDArray nativeOut = execInto(false, op, inputs, iArgs, out.dup());
        if (!admitted || exactSums) {
            KernelCatalogComparison.assertBitExact(what, nativeOut, helperOut[0]);
        } else {
            assertWithinContraction(nativeOut, helperOut[0],
                    matmulBound(inputs[0], inputs[1], iArgs, nativeOut.dataType()), what);
        }
    }

    private static void assertParityAdmittedIff(boolean admitted, String op, INDArray[] inputs, long[] iArgs,
                                                INDArray out, String what) {
        assertParityAdmittedIff(admitted, false, op, inputs, iArgs, out, what);
    }

    private static INDArray execInto(boolean helpers, String op, INDArray[] inputs, long[] iArgs, INDArray out) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp.DynamicCustomOpsBuilder builder =
                    DynamicCustomOp.builder(op).addInputs(inputs).addOutputs(out);
            if (iArgs.length > 0) builder.addIntegerArguments(iArgs);
            Nd4j.exec(builder.build());
            return out.dup();
        });
    }

    private static INDArray integers(DataType type, boolean unsigned, long... shape) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] values = new float[(int) n];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 37) % 23) - (unsigned ? 0 : 11);
        return Nd4j.create(values, shape).castTo(type);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("matmulCases")
    void matmulIsDelegatedAndAgrees(String name, long[] left, long[] right, int transX, int transY, long[] out) {
        assumeTrue(cpuWithOnednn());
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            INDArray x = sequence(type, left);
            INDArray y = sequence(type, right);
            // Eager oneDNN matmul checks platform::has_data_type_support only, hence DATA_TYPE.
            assertParityAdmittedIff(OneDnnIsa.computes(type, OneDnnIsa.TypeCheck.DATA_TYPE), "matmul",
                    new INDArray[]{x, y},
                    new long[]{transX, transY, 0}, Nd4j.create(type, out), "matmul " + name + " " + type);
        }
    }

    /**
     * Values at both ends of the stored range ({@code 255, 0, 254, 1, 253} for UBYTE, {@code 127, -128, 1, -1,
     * 126} for BYTE, repeating): the products where a 16-bit intermediate saturates and where a halved weight
     * rounds to zero, which small values never reach.
     */
    private static INDArray rangeEnds(DataType type, long... shape) {
        float[] cycle = type == DataType.UBYTE ? new float[]{255, 0, 254, 1, 253} : new float[]{127, -128, 1, -1, 126};
        long n = 1;
        for (long d : shape) n *= d;
        float[] values = new float[(int) n];
        for (int i = 0; i < values.length; i++) values[i] = cycle[i % cycle.length];
        return Nd4j.create(values, shape).castTo(type);
    }

    /**
     * Mixed storage into FLOAT (the cases the deleted matmul.cpp admitted): 16-bit floating pairs on the ISA that
     * computes them, and u8/s8 x s8 where oneDNN's byte product is exact ({@link OneDnnIsa#int8ProductExact()}:
     * with VNNI it accumulates exactly in s32 below the saturation bound; without it the row is not registered
     * and the generic op runs). Both small values and the ends of the stored range. An integer result stays
     * native (native wraps same-type integer accumulation; oneDNN saturates).
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("matmulCases")
    void mixedStorageMatmulIsDelegatedAndAgrees(String name, long[] left, long[] right, int transX, int transY,
                                                long[] out) {
        assumeTrue(cpuWithOnednn());
        long[] iArgs = {transX, transY, 0};
        for (DataType half : new DataType[]{DataType.HALF, DataType.BFLOAT16}) {
            assertParityAdmittedIff(OneDnnIsa.computes(half, OneDnnIsa.TypeCheck.DATA_TYPE), "matmul",
                    new INDArray[]{sequence(half, left), sequence(half, right)}, iArgs,
                    Nd4j.create(DataType.FLOAT, out), "matmul " + name + " " + half + " -> FLOAT");
        }
        for (DataType quantized : new DataType[]{DataType.BYTE, DataType.UBYTE}) {
            assertParityAdmittedIff(OneDnnIsa.int8ProductExact(), true, "matmul",
                    new INDArray[]{integers(quantized, quantized == DataType.UBYTE, left),
                            integers(DataType.BYTE, false, right)},
                    iArgs, Nd4j.create(DataType.FLOAT, out), "matmul " + name + " " + quantized + " x BYTE -> FLOAT");
            assertParityAdmittedIff(OneDnnIsa.int8ProductExact(), true, "matmul",
                    new INDArray[]{rangeEnds(quantized, left), rangeEnds(DataType.BYTE, right)},
                    iArgs, Nd4j.create(DataType.FLOAT, out),
                    "matmul " + name + " " + quantized + " x BYTE -> FLOAT at the range ends");
        }
        assertParityAdmittedIff(false, "matmul",
                new INDArray[]{integers(DataType.BYTE, false, left), integers(DataType.BYTE, false, right)}, iArgs,
                Nd4j.create(DataType.INT, out), "matmul " + name + " BYTE -> INT stays native");
    }

    @Test
    void matmulOnNonContiguousLeftIsGatheredAndAgrees() {
        assumeTrue(cpuWithOnednn());
        // [2, 7, 5] permuted to a [2, 5, 7] view: not dense C, so the presentation gathers it.
        INDArray x = sequence(DataType.FLOAT, 2, 7, 5).permute(0, 2, 1);
        INDArray y = sequence(DataType.FLOAT, 7, 3);
        assertDelegatedParity("matmul", new INDArray[]{x, y}, new long[]{0, 0, 0}, new long[]{2, 5, 3},
                "matmul non-contiguous left");
    }

    @Test
    void xwPlusBStillAgreesWithNative() {
        assumeTrue(cpuWithOnednn());
        // xw_plus_b keeps its hand helper until the derived CONTRACT_EPILOGUE row is proven on every shape
        // (ADR-0159 G10); this pins its parity on the rank-2 and folded rank-3 activations either way.
        INDArray w = sequence(DataType.FLOAT, 7, 3);
        INDArray b = sequence(DataType.FLOAT, 3);
        INDArray rank2 = sequence(DataType.FLOAT, 5, 7);
        assertWithinContraction(exec(false, "xw_plus_b", new INDArray[]{rank2, w, b}, new long[]{}, new long[]{5, 3}),
                exec(true, "xw_plus_b", new INDArray[]{rank2, w, b}, new long[]{}, new long[]{5, 3}),
                xwPlusBBound(rank2, w, b, new long[]{5, 3}), "xw_plus_b rank 2");
        INDArray rank3 = sequence(DataType.FLOAT, 2, 5, 7);
        assertWithinContraction(exec(false, "xw_plus_b", new INDArray[]{rank3, w, b}, new long[]{}, new long[]{2, 5, 3}),
                exec(true, "xw_plus_b", new INDArray[]{rank3, w, b}, new long[]{}, new long[]{2, 5, 3}),
                xwPlusBBound(rank3, w, b, new long[]{2, 5, 3}), "xw_plus_b rank 3");
    }

    /**
     * The envelope of {@code xw_plus_b}: the helpers-off op over the absolute operands in DOUBLE is the magnitude
     * {@code sum |x||w| + |b|}, and the bias is one more rounded term of the accumulation.
     */
    private static INDArray xwPlusBBound(INDArray x, INDArray w, INDArray b, long[] outShape) {
        INDArray magnitude = exec(false, "xw_plus_b",
                new INDArray[]{absoluteDouble(x), absoluteDouble(w), absoluteDouble(b)}, new long[]{}, outShape);
        return MatmulContractionBound.boundFromMagnitude(magnitude, x.size(x.rank() - 1) + 1,
                MatmulContractionBound.unitRoundoff(x.dataType()));
    }

    private static INDArray[] execXwPlusBBackward(boolean helpers, INDArray x, INDArray w, INDArray b,
                                                   INDArray gradOut, long wTranspose, long[] dLdxShape,
                                                   long[] dLdwShape) {
        return withHelpers(helpers, () -> {
            INDArray dLdx = Nd4j.create(x.dataType(), dLdxShape);
            INDArray dLdw = Nd4j.create(w.dataType(), dLdwShape);
            INDArray dLdb = Nd4j.create(b.dataType(), b.shape());
            DynamicCustomOp op = DynamicCustomOp.builder("xw_plus_b_bp")
                    .addInputs(x, w, b, gradOut)
                    .addOutputs(dLdx, dLdw, dLdb)
                    .addIntegerArguments(0L, wTranspose)
                    .build();
            Nd4j.exec(op);
            return new INDArray[]{dLdx.dup(), dLdw.dup(), dLdb.dup()};
        });
    }

    /**
     * {@code xw_plus_b_bp} is two {@code CONTRACT/1} GEMMs (dLdx, dLdw) plus one {@code REDUCE/1} SUM (dLdb): no
     * single oneDNN op computes it, so delegation has no row for it (ADR-0184: a delegation row is an op a vendor
     * implements plus the translation of the op call to that vendor op, never a chain of vendor calls). Covers both
     * weight storage layouts ({@code wTranspose} 0/1, "transposed weights" iArg(1)) at batch 1 and batch > 1,
     * proving no oneDNN helper replaces the op (native op timing) and that all three gradients agree with the
     * helpers-off result.
     */
    @ParameterizedTest(name = "wTranspose={0} batch={1}")
    @MethodSource("xwPlusBBackwardCases")
    void xwPlusBBackwardHasNoOneDnnRowAndAgrees(int wTranspose, int batch) {
        assumeTrue(cpuWithOnednn());
        final int inFeatures = 5, outFeatures = 3;
        INDArray x = sequence(DataType.FLOAT, batch, inFeatures);
        INDArray w = wTranspose == 1 ? sequence(DataType.FLOAT, outFeatures, inFeatures)
                                     : sequence(DataType.FLOAT, inFeatures, outFeatures);
        INDArray b = sequence(DataType.FLOAT, outFeatures);
        INDArray gradOut = sequence(DataType.FLOAT, batch, outFeatures);
        long[] dLdxShape = {batch, inFeatures};
        long[] dLdwShape = wTranspose == 1 ? new long[]{outFeatures, inFeatures} : new long[]{inFeatures, outFeatures};

        INDArray[][] both = new INDArray[2][];
        boolean ran = helperRan("xw_plus_b_bp",
                () -> both[0] = execXwPlusBBackward(true, x, w, b, gradOut, wTranspose, dLdxShape, dLdwShape));
        assertFalse(ran, "xw_plus_b_bp wTranspose=" + wTranspose + " batch=" + batch
                + ": a oneDNN helper replaced the op, but no oneDNN op implements it (ADR-0184)");
        both[1] = execXwPlusBBackward(false, x, w, b, gradOut, wTranspose, dLdxShape, dLdwShape);

        String what = "xw_plus_b_bp wTranspose=" + wTranspose + " batch=" + batch;
        // No helper replaced the op, so both runs are the same generic body and must agree to the bit.
        KernelCatalogComparison.assertBitExact(what + " dLdx", both[1][0], both[0][0]);
        KernelCatalogComparison.assertBitExact(what + " dLdw", both[1][1], both[0][1]);
        KernelCatalogComparison.assertBitExact(what + " dLdb", both[1][2], both[0][2]);
    }

    static Stream<Arguments> xwPlusBBackwardCases() {
        return Stream.of(
                Arguments.of(0, 1), Arguments.of(0, 4),
                Arguments.of(1, 1), Arguments.of(1, 4));
    }
}
