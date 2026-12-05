/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.factory.Nd4j;

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * {@code deconv3d_tf} is conv3d's input gradient. Native ({@code deconv3d_tf.cpp}) contracts the weights with gradO
 * over the output channels only ({@code MmulHelper::tensorDot}) into a {@code columns} array that has gradO's type T,
 * then {@code ConvolutionUtils::col2vol} sums, for every gradient element, the columns of the windows that cover it.
 * Both stages accumulate in {@code simdOps::AggregateType<T>} (INT8 and INT16 in INT32, UINT8 and UINT16 in UINT32,
 * every other integer in its own type, HALF and BFLOAT16 in FLOAT32) and narrow to T once each: the contraction into a
 * column, the window sum into the gradient element. Unsigned accumulation and every narrowing store are modular. A
 * signed 32 or 64 bit accumulation that overflows is undefined behaviour in the C++ (libnd4j builds without
 * {@code -fwrapv}), so no operand below makes one happen: INT32 and INT64 are held to a range their sums stay inside,
 * and the test asserts that range rather than assuming it.
 *
 * <p>Reduction modulo 2^N is a ring homomorphism, so narrowing every column and then the window sum gives the same
 * element as accumulating exactly (or in the wider accumulator) and narrowing once. {@link Reference} states that
 * argument as an executable one: it computes both and every proof asserts they agree for its operands, so a lane that
 * folds in one wider accumulator and a lane that narrows twice, as native and the shared convolution schedule do, are
 * held to the same bits.
 *
 * <p>Two properties are proven for every dtype native admits as a uniform tuple (weights, gradO and gradI the same
 * type): FLOAT, DOUBLE, HALF, BFLOAT16, INT8, UINT8, INT16, UINT16, INT32, UINT32, INT64 and UINT64.
 * <ul>
 *   <li>{@link #nativeAccumulatesAsDocumented}: native (helpers off, the oracle of the lane harness) equals the exact
 *       integer model bit for bit, on every backend this JVM loads. It reaches dtypes no lane takes, and it is the
 *       statement of what the row has to reproduce.</li>
 *   <li>{@link #laneMatchesNativeBitForBit}: every lane the live census says takes the row at a dtype
 *       ({@link LaneUnderTest#takes}) returns native's bits, and is proven to have emitted the row. A cell the census
 *       does not admit (a decline, a native supply, no cell) runs the native op and carries no lane assertion, so
 *       those dtypes have no lane case; a lane that later admits one is picked up with no change here.</li>
 * </ul>
 *
 * <p>The operands are built to overflow. For every type that wraps (INT8, UINT8, INT16, UINT16, UINT32, UINT64) a
 * column's contraction does not fit the type and neither does a window's sum of narrowed columns, so both narrowings
 * wrap and the second wraps values the first already wrapped; UINT8, UINT16 and UINT32 take their whole range, INT8
 * its whole range, INT16 the widest range whose products the INT32 accumulator holds, UINT64 values to 2^40. INT32 and
 * INT64 take the widest range whose sums stay inside the type: they prove exact large-magnitude accumulation, not a
 * wrap. Every proof asserts all of this about its own operands. The float types hold {@code -2, -1, 1, 2}: every
 * product and partial sum is a small integer, exact in every type, so no accumulation order can change a bit. A float
 * contraction large enough to round a HALF or BFLOAT16 column is not covered here.
 *
 * <p>Outside the dtype list: BOOL (the join of two BOOL value inputs is the default floating type, native supplies it
 * and the shared schedule rejects BOOL; NonFloatingValueInputTest covers it natively). INT8 has a native case here but
 * no lane case today: INT8 data with INT8 weights is classified as a quantized convolution pair, which the contract
 * declines for this row's rank-3 gradient, so no lane takes it and native runs it. A lane that starts to take INT8 is
 * picked up by {@link #laneMatchesNativeBitForBit} unchanged.
 */
class Deconv3dTfIntegerLaneParityTest {
    private static final String ROW = "deconv3d_tf";

    private static final List<DataType> DTYPES = Arrays.asList(
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
            DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16,
            DataType.INT, DataType.UINT32, DataType.LONG, DataType.UINT64);

    /** The float operands: every product is at most 4 and every window sum at most 128, exact down to BFLOAT16. */
    private static final long[] FLOAT_ELEMENTS = {-2, -1, 1, 2};
    /** An integer window sum of this magnitude or less is exact in every float type under test. */
    private static final BigInteger FLOAT_EXACT_LIMIT = BigInteger.valueOf(256);

    // NCDHW, the row's default layout (iArg 13 absent), weights [kD, kH, kW, iC, oC] (iArg 14 absent). The batch,
    // channel and spatial extents all differ, so no axis can stand in for another. The window is the row's own
    // default: 2x2x2, unit stride and dilation, no padding, so up to eight columns land on one gradient element.
    private static final long BATCH = 2;
    private static final long IN_CHANNELS = 3;
    private static final long OUT_CHANNELS = 4;
    private static final long IN_D = 5;
    private static final long IN_H = 6;
    private static final long IN_W = 7;
    private static final long KERNEL = 2;
    private static final long STRIDE = 1;
    private static final long PAD = 0;
    private static final long DILATION = 1;
    private static final long OUT_D = (IN_D + 2 * PAD - ((KERNEL - 1) * DILATION + 1)) / STRIDE + 1;
    private static final long OUT_H = (IN_H + 2 * PAD - ((KERNEL - 1) * DILATION + 1)) / STRIDE + 1;
    private static final long OUT_W = (IN_W + 2 * PAD - ((KERNEL - 1) * DILATION + 1)) / STRIDE + 1;

    private static final long[] GRAD_I_SHAPE = {BATCH, IN_CHANNELS, IN_D, IN_H, IN_W};
    private static final long[] WEIGHTS_SHAPE = {KERNEL, KERNEL, KERNEL, IN_CHANNELS, OUT_CHANNELS};
    private static final long[] GRAD_O_SHAPE = {BATCH, OUT_CHANNELS, OUT_D, OUT_H, OUT_W};
    private static final int CELLS = (int) (BATCH * IN_CHANNELS * IN_D * IN_H * IN_W);

    /** kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW, isSameMode (0: VALID): the row's iArgs 0..12. */
    private static final long[] IARGS = {KERNEL, KERNEL, KERNEL, STRIDE, STRIDE, STRIDE, PAD, PAD, PAD,
            DILATION, DILATION, DILATION, 0};

    private static final int WEIGHTS_SEED = 1;
    private static final int GRAD_O_SEED = 2;

    /** One proof of a case; it may throw whatever the lane execution throws. */
    interface Proof {
        void run() throws Exception;
    }

    static Stream<Arguments> nativeCases() {
        return BaseNd4jTestWithBackends.configs().flatMap(backend -> {
            String backendName = backend.get()[0].getClass().getSimpleName();
            List<Arguments> cases = new ArrayList<>();
            for (DataType dtype : DTYPES) {
                String label = "native/" + dtype + "/" + backendName;
                cases.add(Arguments.of(label, nativeProof(dtype, label)));
            }
            return cases.stream();
        });
    }

    static Stream<Arguments> laneCases() {
        return BaseNd4jTestWithBackends.configs().flatMap(backend -> {
            String backendName = backend.get()[0].getClass().getSimpleName();
            List<Arguments> cases = new ArrayList<>();
            for (LaneUnderTest lane : LaneUnderTest.values())
                for (DataType dtype : DTYPES) {
                    if (!lane.takes(ROW, dtype)) continue;
                    String label = lane + "/" + ROW + "/" + dtype + "/" + backendName;
                    cases.add(Arguments.of(label, laneProof(lane, dtype, label)));
                }
            return orAbsentNotice(cases, backendName);
        });
    }

    /** JUnit rejects an empty source as a configuration error, so an artifact whose census admits no cell reports one skip. */
    private static Stream<Arguments> orAbsentNotice(List<Arguments> cases, String backendName) {
        if (!cases.isEmpty()) return cases.stream();
        Proof absent = () -> assumeTrue(false, backendName + ": this artifact's census admits no lane for " + ROW);
        return Stream.of(Arguments.of("lanes-absent/" + backendName, absent));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("nativeCases")
    void nativeAccumulatesAsDocumented(String label, Proof proof) throws Exception {
        proof.run();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("laneCases")
    void laneMatchesNativeBitForBit(String label, Proof proof) throws Exception {
        proof.run();
    }

    /** Native against the exact integer model, for operands that wrap every narrow type. */
    private static Proof nativeProof(DataType dtype, String context) {
        return () -> {
            long[] weights = elements(dtype, WEIGHTS_SEED, lengthOf(WEIGHTS_SHAPE));
            long[] gradO = elements(dtype, GRAD_O_SEED, lengthOf(GRAD_O_SHAPE));
            Reference reference = Reference.of(dtype, weights, gradO);
            reference.assertOperandsExerciseTheContract(context);
            reference.assertMatches(context, nativeResult(operands(dtype, weights, gradO), dtype), "model");
        };
    }

    /** {@code lane} forced onto the row at {@code dtype}, held to native for the same operands. */
    private static Proof laneProof(LaneUnderTest lane, DataType dtype, String context) {
        return () -> {
            lane.requireRunnable();
            long[] weights = elements(dtype, WEIGHTS_SEED, lengthOf(WEIGHTS_SHAPE));
            long[] gradO = elements(dtype, GRAD_O_SEED, lengthOf(GRAD_O_SHAPE));
            Reference.of(dtype, weights, gradO).assertOperandsExerciseTheContract(context);
            INDArray[] inputs = operands(dtype, weights, gradO);
            INDArray expected = nativeResult(inputs, dtype);
            assertLaneMatchesNative(lane, inputs, dtype, expected, context);
        };
    }

    // ---------------------------------------------------------------------------------------------------- operands

    private static int lengthOf(long[] shape) {
        long length = 1;
        for (long extent : shape) length *= extent;
        return (int) length;
    }

    /** The inclusive range the integer operands of {@code dtype} are drawn from. */
    private static long[] integerRange(DataType dtype) {
        switch (dtype) {
            case BYTE:
                // |product| <= 2^14, four of them < 2^31: the INT32 accumulator never overflows, the INT8 column does.
                return new long[] {-128, 127};
            case UBYTE:
                return new long[] {0, 255};
            case SHORT:
                // 4 * 20000^2 = 1.6e9 < 2^31: the INT32 accumulator never overflows, the INT16 column does.
                return new long[] {-20000, 20000};
            case UINT16:
                return new long[] {0, 65535};
            case INT:
                // Eight windows of four products of at most 7000^2 stay below 2^31: nothing overflows or wraps.
                return new long[] {-7000, 7000};
            case UINT32:
                return new long[] {0, 4294967295L};
            case LONG:
                // Eight windows of four products of at most 2^56 stay below 2^63: nothing overflows or wraps.
                return new long[] {-(1L << 28), 1L << 28};
            case UINT64:
                // Products reach 2^80 and wrap in the UINT64 accumulator; every operand is below 2^53, exact in any cast.
                return new long[] {0, 1L << 40};
            default:
                throw new IllegalArgumentException("no integer operand range for " + dtype);
        }
    }

    /** Deterministic elements of {@code dtype}'s operand range, with its extremes, 0 and 1 overlaid at seed-set places. */
    private static long[] elements(DataType dtype, int seed, int length) {
        long[] values = new long[length];
        long state = 0x2545F4914F6CDD1DL * (seed + 1);
        if (dtype.isFPType()) {
            for (int i = 0; i < length; i++) {
                state = state * 6364136223846793005L + 1442695040888963407L;
                values[i] = FLOAT_ELEMENTS[(int) ((state >>> 33) & 3)];
            }
            return values;
        }
        long[] range = integerRange(dtype);
        long low = range[0];
        long high = range[1];
        long span = high - low + 1;
        for (int i = 0; i < length; i++) {
            state = state * 6364136223846793005L + 1442695040888963407L;
            values[i] = low + (state >>> 11) % span;
        }
        long[] edges = {low, high, 0, 1, low < 0 ? -1 : high - 1};
        for (int e = 0; e < edges.length; e++) values[(e * 7 + seed * 3) % length] = edges[e];
        return values;
    }

    private static INDArray tensor(DataType dtype, long[] values, long[] shape) {
        return Nd4j.createFromArray(values).reshape('c', shape).castTo(dtype);
    }

    /** gradIShape (INT32, the row's literal operand 0, its values name the output shape), weights, gradO. */
    private static INDArray[] operands(DataType dtype, long[] weights, long[] gradO) {
        int[] gradIShape = new int[GRAD_I_SHAPE.length];
        for (int i = 0; i < gradIShape.length; i++) gradIShape[i] = (int) GRAD_I_SHAPE[i];
        return new INDArray[] {Nd4j.createFromArray(gradIShape), tensor(dtype, weights, WEIGHTS_SHAPE),
                tensor(dtype, gradO, GRAD_O_SHAPE)};
    }

    // ------------------------------------------------------------------------------------------- execution

    /** The native op with helpers off, the oracle of the lane parity harness. */
    private static INDArray nativeResult(INDArray[] inputs, DataType dtype) throws Exception {
        INDArray result = Nd4j.create(dtype, GRAD_I_SHAPE);
        DynamicCustomOp op = DynamicCustomOp.builder(ROW).addInputs(inputs).build();
        op.addIArgument(IARGS);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(inputs);
            ctx.setOutputArrays(result);
            ctx.setIArguments(IARGS);
            Nd4j.exec(op, ctx);
        }
        return result;
    }

    /** The row forced into {@code lane}, bit-equal to {@code expected}, and proven to have been emitted there. */
    private static void assertLaneMatchesNative(LaneUnderTest lane, INDArray[] inputs, DataType dtype,
                                                INDArray expected, String context) throws Exception {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
        Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create(); DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                        | DspDiagnostics.FUSION | DspDiagnostics.GRAPH_REPLAY)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));
            SDVariable[] variables = new SDVariable[inputs.length];
            Map<String, INDArray> feeds = new LinkedHashMap<>();
            for (int i = 0; i < inputs.length; i++) {
                // Operand 0 is the INT32 gradIShape: a placeholder whose values key the segment, as the census samples it.
                variables[i] = sd.placeHolder("in" + i, inputs[i].dataType(), inputs[i].shape());
                feeds.put(variables[i].name(), inputs[i]);
            }
            DynamicCustomOp graphOp = new DynamicCustomOp(ROW, sd, variables, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return Collections.singletonList(dtype);
                }
            };
            graphOp.addIArgument(IARGS);
            String output = graphOp.outputVariable().name();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            INDArray actual = lane.executeInLane(sd, () -> sd.output(feeds, output).get(output), context);
            KernelCatalogComparison.assertBitExact(context + ": native/lane values differ", expected, actual);
            lane.assertEmittedInLane(sd.dsp(), ROW, DspDiagnostics.getJsonReport(), context);
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ------------------------------------------------------------------------------------------------ the model

    /** The types whose narrowing stores wrap here: a type narrower than its INT32 accumulator, and every unsigned type. */
    private static boolean wraps(DataType dtype) {
        return dtype.isIntType() && (dtype.width() < 4 || dtype.isUnsigned());
    }

    /** {@code value} stored as {@code dtype}: two's-complement narrowing for an integer type, itself for a float. */
    private static BigInteger narrow(BigInteger value, DataType dtype) {
        if (!dtype.isIntType()) return value;
        int bits = dtype.width() * 8;
        BigInteger modulus = BigInteger.ONE.shiftLeft(bits);
        BigInteger stored = value.mod(modulus);
        if (dtype.isSigned() && stored.testBit(bits - 1)) stored = stored.subtract(modulus);
        return stored;
    }

    private static int weightIndex(long kd, long kh, long kw, long ic, long oc) {
        return (int) ((((kd * KERNEL + kh) * KERNEL + kw) * IN_CHANNELS + ic) * OUT_CHANNELS + oc);
    }

    private static int gradOIndex(long b, long oc, long od, long oh, long ow) {
        return (int) ((((b * OUT_CHANNELS + oc) * OUT_D + od) * OUT_H + oh) * OUT_W + ow);
    }

    private static int gradIIndex(long b, long ic, long id, long ih, long iw) {
        return (int) ((((b * IN_CHANNELS + ic) * IN_D + id) * IN_H + ih) * IN_W + iw);
    }

    /**
     * deconv3d_tf over exact integers, in native's own structure: column [b, ic, kd, kh, kw, od, oh, ow] is the sum
     * over oc of weights[kd, kh, kw, ic, oc] * gradO[b, oc, od, oh, ow], narrowed to the dtype; gradI [b, ic, id, ih,
     * iw] is the sum of the columns with id = od * stride - pad + kd * dilation (and alike in h and w), narrowed
     * again. {@link #oneStep} is the same sum of the exact columns narrowed once.
     */
    private static final class Reference {
        final DataType dtype;
        /** Native's structure: the window sum of narrowed columns, narrowed. */
        final BigInteger[] twoStep = new BigInteger[CELLS];
        /** The exact window sum, narrowed once. */
        final BigInteger[] oneStep = new BigInteger[CELLS];
        /** Columns whose exact contraction does not fit the dtype. */
        long wrappedColumns;
        /** Gradient elements whose window sum of narrowed columns does not fit the dtype. */
        long wrappedWindows;
        /** Gradient elements at which narrowing twice and narrowing once differ. */
        long unequalCells;
        /** The largest sum of absolute products one column accumulates: an accumulator's intermediate bound. */
        BigInteger largestColumnTerms = BigInteger.ZERO;
        /** The largest sum of absolute narrowed columns one window accumulates. */
        BigInteger largestWindowTerms = BigInteger.ZERO;

        private Reference(DataType dtype) {
            this.dtype = dtype;
        }

        static Reference of(DataType dtype, long[] weights, long[] gradO) {
            Reference reference = new Reference(dtype);
            BigInteger[] exactSum = new BigInteger[CELLS];
            BigInteger[] narrowedSum = new BigInteger[CELLS];
            BigInteger[] narrowedTerms = new BigInteger[CELLS];
            Arrays.fill(exactSum, BigInteger.ZERO);
            Arrays.fill(narrowedSum, BigInteger.ZERO);
            Arrays.fill(narrowedTerms, BigInteger.ZERO);
            for (long b = 0; b < BATCH; b++)
                for (long ic = 0; ic < IN_CHANNELS; ic++)
                    for (long od = 0; od < OUT_D; od++)
                        for (long oh = 0; oh < OUT_H; oh++)
                            for (long ow = 0; ow < OUT_W; ow++)
                                for (long kd = 0; kd < KERNEL; kd++)
                                    for (long kh = 0; kh < KERNEL; kh++)
                                        for (long kw = 0; kw < KERNEL; kw++) {
                                            long id = od * STRIDE - PAD + kd * DILATION;
                                            long ih = oh * STRIDE - PAD + kh * DILATION;
                                            long iw = ow * STRIDE - PAD + kw * DILATION;
                                            if (id < 0 || id >= IN_D || ih < 0 || ih >= IN_H || iw < 0 || iw >= IN_W)
                                                continue;
                                            BigInteger column = BigInteger.ZERO;
                                            BigInteger terms = BigInteger.ZERO;
                                            for (long oc = 0; oc < OUT_CHANNELS; oc++) {
                                                BigInteger product = BigInteger
                                                        .valueOf(weights[weightIndex(kd, kh, kw, ic, oc)])
                                                        .multiply(BigInteger.valueOf(
                                                                gradO[gradOIndex(b, oc, od, oh, ow)]));
                                                column = column.add(product);
                                                terms = terms.add(product.abs());
                                            }
                                            BigInteger narrowedColumn = narrow(column, dtype);
                                            int cell = gradIIndex(b, ic, id, ih, iw);
                                            exactSum[cell] = exactSum[cell].add(column);
                                            narrowedSum[cell] = narrowedSum[cell].add(narrowedColumn);
                                            narrowedTerms[cell] = narrowedTerms[cell].add(narrowedColumn.abs());
                                            if (!narrowedColumn.equals(column)) reference.wrappedColumns++;
                                            reference.largestColumnTerms = reference.largestColumnTerms.max(terms);
                                        }
            for (int cell = 0; cell < CELLS; cell++) {
                reference.twoStep[cell] = narrow(narrowedSum[cell], dtype);
                reference.oneStep[cell] = narrow(exactSum[cell], dtype);
                if (!reference.twoStep[cell].equals(reference.oneStep[cell])) reference.unequalCells++;
                if (!reference.twoStep[cell].equals(narrowedSum[cell])) reference.wrappedWindows++;
                reference.largestWindowTerms = reference.largestWindowTerms.max(narrowedTerms[cell]);
            }
            return reference;
        }

        /**
         * The operands do what the proof needs of them: the two narrowings agree (the homomorphism argument), the
         * types that wrap do wrap in both stages, and nothing reaches the undefined behaviour of a signed
         * accumulator overflow or a float rounding.
         */
        void assertOperandsExerciseTheContract(String context) {
            assertEquals(0, unequalCells, context + ": narrowing every column and the window sum differs from narrowing "
                    + "the exact sum once at this many gradient elements");
            if (dtype.isFPType()) {
                assertEquals(0, wrappedColumns + wrappedWindows, context + ": a float operand set must not narrow");
                assertTrue(largestColumnTerms.compareTo(FLOAT_EXACT_LIMIT) <= 0
                                && largestWindowTerms.compareTo(FLOAT_EXACT_LIMIT) <= 0,
                        context + ": a column or window sum is not exact in every float type under test");
                return;
            }
            if (wraps(dtype)) {
                assertTrue(wrappedColumns > 0, context + ": no column's contraction overflows " + dtype);
                assertTrue(wrappedWindows > 0, context + ": no window's sum of narrowed columns overflows " + dtype);
            } else {
                assertEquals(0, wrappedColumns, context + ": a column wraps in " + dtype);
                assertEquals(0, wrappedWindows, context + ": a window wraps in " + dtype);
            }
            if (dtype.isSigned()) {
                // Signed accumulation overflow is undefined behaviour in native: keep every partial sum inside.
                BigInteger limit = BigInteger.ONE.shiftLeft(Math.max(32, dtype.width() * 8) - 1)
                        .subtract(BigInteger.ONE);
                assertTrue(largestColumnTerms.compareTo(limit) <= 0,
                        context + ": a column's accumulator can overflow (" + largestColumnTerms + " > " + limit + ")");
                assertTrue(largestWindowTerms.compareTo(limit) <= 0,
                        context + ": a window's accumulator can overflow (" + largestWindowTerms + " > " + limit + ")");
            }
        }

        /** {@code actual} has this model's shape, dtype and, element for element, its stored bits. */
        void assertMatches(String context, INDArray actual, String expectedLabel) {
            assertArrayEquals(GRAD_I_SHAPE, actual.shape(), context + ": gradI shape");
            assertEquals(dtype, actual.dataType(), context + ": gradI dtype");
            int mismatches = 0;
            StringBuilder report = new StringBuilder();
            if (dtype.isFPType()) {
                double[] values = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
                for (int cell = 0; cell < CELLS; cell++) {
                    double expected = twoStep[cell].doubleValue();
                    if (Double.compare(values[cell], expected) != 0 && !(values[cell] == 0 && expected == 0)) {
                        if (mismatches++ < 8)
                            report.append("\n  [").append(cell).append("] ").append(expectedLabel).append('=')
                                    .append(expected).append(" native=").append(values[cell]);
                    }
                }
            } else {
                long[] bits = actual.dup('c').data().asLong();
                int width = dtype.width() * 8;
                long mask = width == 64 ? -1L : (1L << width) - 1;
                for (int cell = 0; cell < CELLS; cell++) {
                    long expected = twoStep[cell].longValue();
                    if ((bits[cell] & mask) != (expected & mask)) {
                        if (mismatches++ < 8)
                            report.append("\n  [").append(cell).append("] ").append(expectedLabel).append('=')
                                    .append(twoStep[cell]).append(" native=").append(bits[cell]);
                    }
                }
            }
            if (mismatches > 0)
                fail(context + ": native deviates from the " + expectedLabel + " in " + mismatches + "/" + CELLS
                        + " elements:" + report);
        }
    }
}
