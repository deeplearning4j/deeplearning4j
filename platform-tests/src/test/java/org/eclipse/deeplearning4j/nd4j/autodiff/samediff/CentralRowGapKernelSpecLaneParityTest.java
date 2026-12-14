/* ******************************************************************************
 * Copyright (c) Eclipse Deeplearning4j contributors.
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.bytedeco.javacpp.DoublePointer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Central row gaps (ADR-0184, P1 small rows) whose declines were identical on every compiled lane, because the
 * row's central program or contract could not state the call, not because a lane lacked a primitive:
 * <ul>
 *   <li>{@code maxpool2d} / {@code maxpool2d_bp}: a BOOL window folds as the 0/1 UINT8 it holds (native's
 *       {@code cand > cur} over a predicate is OR), and no integer storage needs a seed constant (the first
 *       in-range tap seeds the fold, ADR 0181 rule 5), so INT64 and BOOL no longer decline on "no native seed" /
 *       "no exact FILL constant";</li>
 *   <li>{@code deconv2d} at INT8: the quantized transposed convolution is scheduled (INT32 accumulation, one
 *       conversion to FLOAT32), and {@code deconv3d} reads a BOOL input like every other integral input;</li>
 *   <li>{@code linear_copy}: two packed same-dtype arrays of one order and length make the buffer-start memcpy
 *       the logical element-sequence copy, which the LAYOUT family emits (views and short buffers stay
 *       byte-copy transports);</li>
 *   <li>{@code xw_plus_b_bp}: the dLdb REDUCE_SUM part joins the composed program (its single reduce entry used
 *       to be rejected as "not a plain single-input REDUCE_SUM");</li>
 *   <li>{@code lrn} / {@code lrn_bp}: a WINDOWED normalization program (NormProgram::windowed) states each
 *       position's own clipped window, folded in ascending order, instead of an empty program whose epilogue
 *       graph no lane could validate; the streamed lanes run it as two window stages, a whole-space lane
 *       declines it with the exact missing primitive;</li>
 *   <li>{@code distillation_kl_loss} / {@code distillation_kl_loss_grad}: a row-statistics normalization program
 *       (NormExpansion::DISTILLATION_KL on the REDUCTION row, DISTILLATION_KL_BP on the FUSED_LLM row) states
 *       each row's student and teacher statistics through the declared class tree, the loss's rows fold and the
 *       hard label's gathered class term, and the gradient's per-element read-back with its student and teacher
 *       outputs, instead of a row with no reduction triple and a row with no program at all; the streamed lanes
 *       run its stages, a whole-space lane declines it with the exact missing primitive.</li>
 * </ul>
 * The first group of tests reads the lane-independent central derivation, so it holds on every artifact; the
 * rest run each row through the lanes this artifact carries and compare bit for bit with the native op. A call
 * a lane does not take runs the native op and carries no lane assertion (ADR-0168 section 8).
 */
class CentralRowGapKernelSpecLaneParityTest {
    private static final DataType[] FLOATS = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16};
    private static final DataType[] INTEGERS = {DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16,
            DataType.INT, DataType.UINT32, DataType.LONG};
    private static final DataType[] LINEAR_COPY_TYPES = {DataType.BOOL, DataType.BYTE, DataType.UBYTE,
            DataType.SHORT, DataType.UINT16, DataType.INT, DataType.UINT32, DataType.LONG, DataType.UINT64,
            DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
    private static final List<LaneUnderTest> LANES = Arrays.asList(LaneUnderTest.CPU_MLIR, LaneUnderTest.MLX,
            LaneUnderTest.OPENVINO, LaneUnderTest.TRITON, LaneUnderTest.VULKAN, LaneUnderTest.NVRTC,
            LaneUnderTest.PTX);

    private static Set<DataType> setOf(DataType... types) {
        return new HashSet<>(Arrays.asList(types));
    }

    private static boolean isFloating(DataType dtype) {
        return dtype == DataType.FLOAT || dtype == DataType.DOUBLE || dtype == DataType.HALF
                || dtype == DataType.BFLOAT16;
    }

    // ---- 1. The retired central declines never return (lane-independent) -------------------------------------

    /** (row, dtype, text of the decline the row used to carry on every lane). */
    static Stream<Arguments> retiredCentralDeclines() {
        List<Arguments> cases = new ArrayList<>();
        cases.add(Arguments.of("maxpool2d", DataType.BOOL, "no native seed"));
        cases.add(Arguments.of("maxpool2d", DataType.LONG, "no exact FILL constant"));
        cases.add(Arguments.of("maxpool2d_bp", DataType.LONG, "no exact FILL constant"));
        cases.add(Arguments.of("deconv2d", DataType.BYTE,
                "a quantized transposed convolution (int32 accumulation into FLOAT32) is not scheduled yet"));
        cases.add(Arguments.of("deconv3d", DataType.BOOL, "reads a numeric input and float weights"));
        for (DataType dtype : LINEAR_COPY_TYPES)
            cases.add(Arguments.of("linear_copy", dtype, "byte-copy or descriptor-mutation ownership"));
        for (DataType dtype : FLOATS)
            cases.add(Arguments.of("xw_plus_b_bp", dtype, "dLdb part is not a plain single-input REDUCE_SUM"));
        for (DataType dtype : FLOATS) {
            cases.add(Arguments.of("lrn", dtype, "expression graph is empty"));
            cases.add(Arguments.of("lrn_bp", dtype, "expression graph is empty"));
            // The loss was a REDUCTION row with no reduction triple, its gradient a FUSED_LLM row with no program.
            cases.add(Arguments.of("distillation_kl_loss", dtype, "has no reduction triple or expansion"));
            cases.add(Arguments.of("distillation_kl_loss_grad", dtype, "declares no primitive program"));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("retiredCentralDeclines")
    void retiredCentralDeclineNeverReturns(String row, DataType dtype, String retiredReason) {
        int cells = 0;
        for (LaneUnderTest lane : LaneUnderTest.values()) {
            if (lane.coverageEngineName == null) continue;
            KernelSpecContract.CoverageCell cell = KernelSpecContract.coverage(row, lane.coverageEngineName, dtype);
            if (cell == null) continue;
            cells++;
            String text = cell.getCause() + ' ' + cell.getDetail();
            assertFalse(text.contains(retiredReason), lane + "/" + row + "/" + dtype
                    + " still declines for the reason the central program used to state: " + text);
        }
        assumeTrue(cells > 0, "this artifact's census carries no cell of " + row + "/" + dtype);
    }

    // ---- 2. The row facts derive a program for them (lane-independent) ---------------------------------------

    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {"linear_copy", "xw_plus_b_bp", "lrn", "lrn_bp", "distillation_kl_loss",
            "distillation_kl_loss_grad"})
    void rowFactsDeriveAProgram(String row) {
        String report = Nd4j.getNativeOps().kernelSpecPrimitiveDeclarationReport();
        assertTrue(report != null && !report.isEmpty(), "kernelSpecPrimitiveDeclarationReport() returned nothing");
        String lines = "\n" + report;
        int underived = lines.indexOf("\nROWUNDERIVED " + row + " ");
        if (underived >= 0) {
            int end = lines.indexOf('\n', underived + 1);
            fail(row + " still has no derived program: "
                    + lines.substring(underived + 1, end < 0 ? lines.length() : end));
        }
        assertTrue(lines.contains("\nROWFACT " + row + " "), row + " carries no ROWFACT line");
    }

    static Stream<Arguments> factTuples() {
        return Stream.of(Arguments.of("deconv2d", "I8"), Arguments.of("deconv3d", "BOOL"),
                Arguments.of("maxpool2d", "BOOL"), Arguments.of("maxpool2d", "I64"),
                Arguments.of("maxpool2d_bp", "I64"));
    }

    @ParameterizedTest(name = "{0}/{1}")
    @MethodSource("factTuples")
    void rowFactIsNotDispatchDeclined(String row, String dtypeCode) {
        String report = Nd4j.getNativeOps().kernelSpecPrimitiveDeclarationReport();
        assertTrue(report != null && !report.isEmpty(), "kernelSpecPrimitiveDeclarationReport() returned nothing");
        Pattern declined = Pattern.compile("^ROWFACT " + Pattern.quote(row) + " (?:\\S*,)?"
                + Pattern.quote(dtypeCode) + "(?:,\\S*)? \\S+ DISPATCH_DECLINED\\s*$", Pattern.MULTILINE);
        assertFalse(declined.matcher(report).find(), row + " at " + dtypeCode + " still derives DISPATCH_DECLINED");
    }

    // ---- 3. Every cell of the rows, through every lane this artifact carries, matches native -------------------

    static Stream<Object[]> centralGapRowCases() {
        Map<String, Set<DataType>> rows = new LinkedHashMap<>();
        rows.put("maxpool2d", setOf(DataType.BOOL, DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16,
                DataType.INT, DataType.UINT32, DataType.LONG, DataType.UINT64));
        rows.put("maxpool2d_bp", setOf(DataType.LONG));
        rows.put("deconv2d", setOf(DataType.BYTE));
        rows.put("deconv3d", setOf(DataType.BOOL));
        rows.put("linear_copy", setOf(LINEAR_COPY_TYPES));
        rows.put("xw_plus_b_bp", setOf(FLOATS));
        rows.put("lrn", setOf(FLOATS));
        rows.put("lrn_bp", setOf(FLOATS));
        rows.put("distillation_kl_loss", setOf(FLOATS));
        rows.put("distillation_kl_loss_grad", setOf(FLOATS));
        return KernelSpecLaneRowParityTest.primitiveConformanceCases(rows,
                new TreeSet<>(Arrays.asList(LaneUnderTest.values())));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("centralGapRowCases")
    void centralGapRowParity(String label, Runnable assertion) {
        assertion.run();
    }

    // ---- 4. maxpool2d: the window fold's values, extreme and non-finite ---------------------------------------

    // NCHW [1, 1, 3, 3]; {kH, kW, sH, sW, pH, pW, dH, dW, isSameMode}.
    private static final long[][] POOL_GEOMETRIES = {
            {2, 2, 1, 1, 0, 0, 1, 1, 0},   // overlapping 2x2 windows, VALID
            {2, 2, 2, 2, 1, 1, 1, 1, 0},   // padded: the corner window holds exactly one in-range tap
            {3, 3, 1, 1, 1, 1, 1, 1, 0}};  // 3x3 windows over padding 1
    private static final long[][] POOL_OUTPUT_SHAPES = {{1, 1, 2, 2}, {1, 1, 2, 2}, {1, 1, 3, 3}};

    private static long[] integerRange(DataType dtype) {
        switch (dtype) {
            case BYTE: return new long[] {Byte.MIN_VALUE, Byte.MAX_VALUE};
            case UBYTE: return new long[] {0, 255};
            case SHORT: return new long[] {Short.MIN_VALUE, Short.MAX_VALUE};
            case UINT16: return new long[] {0, 65535};
            case INT: return new long[] {Integer.MIN_VALUE, Integer.MAX_VALUE};
            case UINT32: return new long[] {0, 4294967295L};
            case LONG: return new long[] {Long.MIN_VALUE, Long.MAX_VALUE};
            default: throw new IllegalArgumentException("no integer range for " + dtype);
        }
    }

    /**
     * The 3x3 window values per storage: a predicate pattern for BOOL; for floats a NaN beside signed zeros and
     * infinities (NaN is the first fold value it meets, a tie keeps the first tap's zero sign); for every integer
     * width its own minimum (the value a seed constant would collide with) and maximum, so a window holding only
     * the minimum, or a single in-range tap equal to it, must still return it.
     */
    private static INDArray poolInput(DataType dtype) {
        double[] values;
        if (dtype == DataType.BOOL) {
            values = new double[] {0, 1, 0, 1, 0, 0, 0, 0, 0};
        } else if (isFloating(dtype)) {
            values = new double[] {-0.0, 0.0, Double.NaN, 0.0, -0.0, Double.NEGATIVE_INFINITY,
                    Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY};
        } else {
            long[] range = integerRange(dtype);
            long min = range[0], max = range[1];
            return Nd4j.createFromArray(new long[] {min, min + 1, min, max, min, max - 1, min, min, min})
                    .castTo(dtype).reshape(1, 1, 3, 3);
        }
        return Nd4j.createFromArray(values).castTo(dtype).reshape(1, 1, 3, 3);
    }

    static Stream<Arguments> poolingValueCases() {
        List<Arguments> cases = new ArrayList<>();
        List<DataType> storages = new ArrayList<>();
        storages.add(DataType.BOOL);
        storages.addAll(Arrays.asList(INTEGERS));
        storages.addAll(Arrays.asList(FLOATS));
        for (LaneUnderTest lane : LANES)
            for (DataType dtype : storages) {
                // OpenVINO's pooling is a vendor primitive with its own NaN and signed-zero ordering, and only its
                // FLOAT32 storage is a lane claim: the central window program is not what runs there.
                if (lane == LaneUnderTest.OPENVINO && isFloating(dtype)) continue;
                for (int geometry = 0; geometry < POOL_GEOMETRIES.length; ++geometry)
                    cases.add(Arguments.of(lane, dtype, geometry));
            }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/maxpool2d/{1}/geometry={2}")
    @MethodSource("poolingValueCases")
    void maxPoolWindowFoldMatchesNativeBitForBit(LaneUnderTest lane, DataType dtype, int geometry) throws Exception {
        lane.requireRunnable();
        assumeTrue(lane.takes("maxpool2d", dtype),
                lane + " does not take maxpool2d at " + dtype + ": " + lane.coverageCause("maxpool2d", dtype));
        assertLaneMatchesNative(lane, "maxpool2d", new INDArray[] {poolInput(dtype)}, false, POOL_GEOMETRIES[geometry],
                POOL_OUTPUT_SHAPES[geometry], dtype, 'c', lane + "/maxpool2d/" + dtype + "/" + geometry);
    }

    // ---- 5. linear_copy over dense arrays: the logical copy equals the buffer-start copy ----------------------

    private static INDArray payload(DataType dtype, int length) {
        double[] values = new double[length];
        double[] special = {-0.0, 0.0, Double.longBitsToDouble(0x7ff8000000000123L), Double.POSITIVE_INFINITY,
                Double.NEGATIVE_INFINITY, Double.MIN_VALUE, -Double.MIN_VALUE, 1.0000000000000002, -3.25,
                0.333251953125};
        for (int i = 0; i < length; ++i) {
            if (dtype == DataType.BOOL) values[i] = i % 3 == 0 ? 1.0 : 0.0;
            else if (isFloating(dtype)) values[i] = special[i % special.length];
            else values[i] = ((i * 37) % 101) - 50;
        }
        return Nd4j.createFromArray(values).castTo(dtype);
    }

    static Stream<Arguments> denseLinearCopyCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType dtype : new DataType[] {DataType.BOOL, DataType.BYTE, DataType.INT, DataType.LONG,
                    DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE})
                for (char order : new char[] {'c', 'f'})
                    for (boolean reshape : new boolean[] {false, true}) {
                        // Under 'f' the target shape would reorder the logical elements, so the one-order copy
                        // is the same-shape one; the reshaping copy is the C-order one.
                        if (order == 'f' && reshape) continue;
                        cases.add(Arguments.of(lane, dtype, order, reshape));
                    }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/linear_copy/{1}/order={2}/reshape={3}")
    @MethodSource("denseLinearCopyCases")
    void denseLinearCopyMatchesNativeBitForBit(LaneUnderTest lane, DataType dtype, char order, boolean reshape)
            throws Exception {
        lane.requireRunnable();
        assumeTrue(lane.takes("linear_copy", dtype),
                lane + " does not take linear_copy at " + dtype + ": " + lane.coverageCause("linear_copy", dtype));
        INDArray dense = payload(dtype, 24).reshape(2, 3, 4);
        INDArray x = dense.dup(order);
        long[] target = reshape ? new long[] {4, 6} : new long[] {2, 3, 4};
        assertLaneMatchesNative(lane, "linear_copy", new INDArray[] {x, Nd4j.createFromArray(target)}, true,
                new long[0], target, dtype, order, lane + "/linear_copy/" + dtype + "/" + order + "/" + reshape);
    }

    // ---- 6. lrn / lrn_bp: each position's own clipped window, folded in ascending order ----------------------

    // {channels, depth}: no clipping (depth 0), a window clipped at the lower edge only, at both edges, and a window
    // wider than the whole axis (depth 4 over 2 channels, 6 over 13).
    private static final int[][] LRN_GEOMETRIES = {{1, 0}, {1, 2}, {2, 1}, {2, 4}, {5, 0}, {5, 2}, {9, 3}, {13, 6}};
    // {channels, depthBefore, depthAfter}: the two-iArg form native reads (generic/nn/lrn.cpp's lrnValidateWindow,
    // INT_ARG(0) = depthBefore, INT_ARG(1) = depthAfter), never exercised by the symmetric single-iArg geometries
    // above: the lower-edge-only and upper-edge-only clips of each half (lrn's window [j - before, j + after]) and
    // lrn_bp's mirrored window [j - after, j + before], whose asymmetric form is the one thing that distinguishes
    // the backward row's span.
    private static final int[][] LRN_ASYMMETRIC_GEOMETRIES = {{5, 0, 2}, {5, 2, 0}, {9, 1, 3}, {9, 4, 1}};
    // bias, alpha, beta (the row's own sample arguments).
    private static final double[] LRN_TARGS = {1.0, 1e-4, 0.75};
    // More (bias, alpha, beta) shapes the two-rounding `bias + alpha * window` must keep: the row's own sample,
    // alpha 0 (the window's sum never reaches the round), beta 0.5 and 1 (the exact and near-trivial powers), and
    // bias 0 (the window's sum is the only rounding source of f).
    private static final double[][] LRN_TARG_SETS = {{1.0, 1e-4, 0.75}, {0.0, 1.0, 0.5}, {2.0, 0.5, 1.0}, {1.0, 0.0, 0.75}};

    /**
     * [1, 2, 2, channels] operand values. Variant 0 is a spread of mixed-sign values; variant 1 plants the taps a
     * per-position window must keep inside its own window: a NaN, an infinity of each sign, and a magnitude whose
     * square overflows the FLOAT32 accumulator (a running add-enter / subtract-leave window, or a prefix sum,
     * would carry such a tap past the positions it belongs to).
     */
    private static INDArray lrnValues(DataType dtype, int channels, int variant, int salt) {
        double[] values = new double[4 * channels];
        for (int i = 0; i < values.length; ++i) values[i] = (((i + salt) * 37) % 23 - 11) * 0.37;
        if (variant == 1) {
            values[1 * channels + channels / 2] = Double.NaN;
            values[2 * channels + channels - 1] = Double.POSITIVE_INFINITY;
            values[2 * channels] = channels > 1 ? Double.NEGATIVE_INFINITY : 0.0;
            values[3 * channels + channels / 2] = 3.0e19;
        }
        return Nd4j.createFromArray(values).castTo(dtype).reshape(1, 2, 2, channels);
    }

    static Stream<Arguments> lrnWindowCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType dtype : FLOATS)
                for (int geometry = 0; geometry < LRN_GEOMETRIES.length; ++geometry)
                    for (int variant = 0; variant < 2; ++variant) cases.add(Arguments.of(lane, dtype, geometry, variant));
        return cases.stream();
    }

    static Stream<Arguments> lrnAsymmetricWindowCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType dtype : FLOATS)
                for (int geometry = 0; geometry < LRN_ASYMMETRIC_GEOMETRIES.length; ++geometry)
                    for (int variant = 0; variant < 2; ++variant)
                        cases.add(Arguments.of(lane, dtype, geometry, variant));
        return cases.stream();
    }

    /** The (bias, alpha, beta) axis over the symmetric single-iArg geometries: one geometry that clips at an edge
     *  ({@code {2, 1}}), one that is wider than the axis ({@code {5, 2}} over channels 5), variant 0 (finite taps). */
    static Stream<Arguments> lrnArgumentCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType dtype : FLOATS)
                for (int targs = 0; targs < LRN_TARG_SETS.length; ++targs)
                    for (int geometry : new int[] {2, 5}) cases.add(Arguments.of(lane, dtype, targs, geometry));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/lrn/{1}/geometry={2}/variant={3}")
    @MethodSource("lrnWindowCases")
    void lrnWindowFoldMatchesNative(LaneUnderTest lane, DataType dtype, int geometry, int variant) throws Exception {
        lane.requireRunnable();
        assumeTrue(lane.takes("lrn", dtype), lane + " does not take lrn at " + dtype + ": "
                + lane.coverageCause("lrn", dtype));
        INDArray x = lrnValues(dtype, LRN_GEOMETRIES[geometry][0], variant, 0);
        assertLaneMatchesNative(lane, "lrn", new INDArray[] {x}, false, new long[] {LRN_GEOMETRIES[geometry][1]},
                LRN_TARGS, x.shape(), dtype, 'c', lane + "/lrn/" + dtype + "/" + geometry + "/" + variant);
    }

    @ParameterizedTest(name = "{0}/lrn_bp/{1}/geometry={2}/variant={3}")
    @MethodSource("lrnWindowCases")
    void lrnBackwardWindowFoldMatchesNative(LaneUnderTest lane, DataType dtype, int geometry, int variant)
            throws Exception {
        lane.requireRunnable();
        assumeTrue(lane.takes("lrn_bp", dtype), lane + " does not take lrn_bp at " + dtype + ": "
                + lane.coverageCause("lrn_bp", dtype));
        int channels = LRN_GEOMETRIES[geometry][0];
        INDArray x = lrnValues(dtype, channels, variant, 0);
        INDArray gradO = lrnValues(dtype, channels, 0, 7);
        if (variant == 1) {
            // A non-finite upstream gradient too: it enters the staged term of its own position only, and the
            // mirrored windows that hold that position.
            double[] g = gradO.castTo(DataType.DOUBLE).dup('c').data().asDouble();
            g[0] = Double.NaN;
            g[2 * channels + channels - 1] = Double.NEGATIVE_INFINITY;
            gradO = Nd4j.createFromArray(g).castTo(dtype).reshape(1, 2, 2, channels);
        }
        assertLaneMatchesNative(lane, "lrn_bp", new INDArray[] {x, gradO}, false,
                new long[] {LRN_GEOMETRIES[geometry][1]}, LRN_TARGS, x.shape(), dtype, 'c',
                lane + "/lrn_bp/" + dtype + "/" + geometry + "/" + variant);
    }

    /**
     * The forward row at the two-iArg form: the window [j - depthBefore, j + depthAfter] clips at the edge the
     * asymmetric half names, native's exact rule (generic/nn/lrn.cpp's lrnValidateWindow), which the symmetric
     * single-iArg geometries above can never distinguish from its mirror.
     */
    @ParameterizedTest(name = "{0}/lrn/asym-geometry={1}/variant={2}")
    @MethodSource("lrnAsymmetricWindowCases")
    void lrnAsymmetricWindowFoldMatchesNative(LaneUnderTest lane, DataType dtype, int geometry, int variant)
            throws Exception {
        lane.requireRunnable();
        assumeTrue(lane.takes("lrn", dtype), lane + " does not take lrn at " + dtype + ": "
                + lane.coverageCause("lrn", dtype));
        INDArray x = lrnValues(dtype, LRN_ASYMMETRIC_GEOMETRIES[geometry][0], variant, 0);
        assertLaneMatchesNative(lane, "lrn", new INDArray[] {x}, false,
                new long[] {LRN_ASYMMETRIC_GEOMETRIES[geometry][1], LRN_ASYMMETRIC_GEOMETRIES[geometry][2]},
                LRN_TARGS, x.shape(), dtype, 'c',
                lane + "/lrn/asym/" + dtype + "/" + geometry + "/" + variant);
    }

    /**
     * The backward row at the two-iArg form: the mirrored window [j - depthAfter, j + depthBefore] the forward's
     * asymmetric halves swap, so the same call with swapped halves exercises a different span per position (the
     * discrimination assert below proves native's outputs change when they do).
     */
    @ParameterizedTest(name = "{0}/lrn_bp/asym-geometry={1}/variant={2}")
    @MethodSource("lrnAsymmetricWindowCases")
    void lrnBackwardAsymmetricWindowFoldMatchesNative(LaneUnderTest lane, DataType dtype, int geometry, int variant)
            throws Exception {
        lane.requireRunnable();
        assumeTrue(lane.takes("lrn_bp", dtype), lane + " does not take lrn_bp at " + dtype + ": "
                + lane.coverageCause("lrn_bp", dtype));
        int channels = LRN_ASYMMETRIC_GEOMETRIES[geometry][0];
        INDArray x = lrnValues(dtype, channels, variant, 0);
        INDArray gradO = lrnValues(dtype, channels, 0, 7);
        assertLaneMatchesNative(lane, "lrn_bp", new INDArray[] {x, gradO}, false,
                new long[] {LRN_ASYMMETRIC_GEOMETRIES[geometry][1], LRN_ASYMMETRIC_GEOMETRIES[geometry][2]},
                LRN_TARGS, x.shape(), dtype, 'c',
                lane + "/lrn_bp/asym/" + dtype + "/" + geometry + "/" + variant);
    }

    /**
     * The argument axis (bias, alpha, beta) over the forward and backward rows: each argument set changes the two
     * rounding points of {@code bias + alpha * window} (alpha 0 skips the window's scale, beta 0.5/1 are exact or
     * near-trivial powers, bias 0 makes the window's sum f's only rounding source).
     */
    @ParameterizedTest(name = "{0}/lrn/targs={1}/geometry={2}")
    @MethodSource("lrnArgumentCases")
    void lrnArgumentSetFoldMatchesNative(LaneUnderTest lane, DataType dtype, int targs, int geometry) throws Exception {
        lane.requireRunnable();
        assumeTrue(lane.takes("lrn", dtype), lane + " does not take lrn at " + dtype + ": "
                + lane.coverageCause("lrn", dtype));
        INDArray x = lrnValues(dtype, LRN_GEOMETRIES[geometry][0], 0, 0);
        assertLaneMatchesNative(lane, "lrn", new INDArray[] {x}, false, new long[] {LRN_GEOMETRIES[geometry][1]},
                LRN_TARG_SETS[targs], x.shape(), dtype, 'c',
                lane + "/lrn/targs/" + dtype + "/" + targs + "/" + geometry);
    }

    @ParameterizedTest(name = "{0}/lrn_bp/targs={1}/geometry={2}")
    @MethodSource("lrnArgumentCases")
    void lrnBackwardArgumentSetFoldMatchesNative(LaneUnderTest lane, DataType dtype, int targs, int geometry)
            throws Exception {
        lane.requireRunnable();
        assumeTrue(lane.takes("lrn_bp", dtype), lane + " does not take lrn_bp at " + dtype + ": "
                + lane.coverageCause("lrn_bp", dtype));
        int channels = LRN_GEOMETRIES[geometry][0];
        INDArray x = lrnValues(dtype, channels, 0, 0);
        INDArray gradO = lrnValues(dtype, channels, 0, 7);
        assertLaneMatchesNative(lane, "lrn_bp", new INDArray[] {x, gradO}, false,
                new long[] {LRN_GEOMETRIES[geometry][1]}, LRN_TARG_SETS[targs], x.shape(), dtype, 'c',
                lane + "/lrn_bp/targs/" + dtype + "/" + targs + "/" + geometry);
    }

    /**
     * The asymmetric halves are not interchangeable: native's forward at (depthBefore 0, depthAfter 2) and at
     * (2, 0) sums a different window per position over the same mixed-sign operand, so at least one element of
     * the two outputs differs. Native only (no lane, no DSP): the property the asymmetric parity cases above
     * hold their windows to.
     */
    @Test
    void nativeAsymmetricHalvesChangeTheForwardOutput() throws Exception {
        INDArray x = lrnValues(DataType.DOUBLE, 5, 0, 0);
        INDArray forwardSwapped = Nd4j.create(DataType.DOUBLE, x.shape());
        INDArray forwardOther = Nd4j.create(DataType.DOUBLE, x.shape());
        try (OpContext first = Nd4j.getExecutioner().buildContext();
             OpContext second = Nd4j.getExecutioner().buildContext()) {
            DynamicCustomOp op0 = DynamicCustomOp.builder("lrn").addInputs(x).build();
            op0.addIArgument(0L, 2L);
            op0.addTArgument(LRN_TARGS);
            first.setInputArrays(new INDArray[] {x});
            first.setOutputArrays(new INDArray[] {forwardSwapped});
            first.setIArguments(new long[] {0, 2});
            first.setTArguments(LRN_TARGS);
            Nd4j.exec(op0, first);
            DynamicCustomOp op1 = DynamicCustomOp.builder("lrn").addInputs(x).build();
            op1.addTArgument(LRN_TARGS);
            second.setInputArrays(new INDArray[] {x});
            second.setOutputArrays(new INDArray[] {forwardOther});
            second.setIArguments(new long[] {2, 0});
            second.setTArguments(LRN_TARGS);
            Nd4j.exec(op1, second);
        }
        INDArray difference = forwardSwapped.sub(forwardOther);
        boolean differs = false;
        for (long i = 0; i < difference.length() && !differs; ++i) differs = difference.getDouble(i) != 0.0;
        assertTrue(differs, "swapping the halves did not change native's forward output");
    }

    // ---- 7. distillation_kl_loss / distillation_kl_loss_grad: row statistics, the rows fold, the class term -----

    private static final int SPREAD = 0, SATURATED = 1, MASKED = 2;

    /**
     * One call of the distillation rows: the logits' shapes and storage, the optional hard labels (their storage,
     * shape and values) and the two arguments, the temperature and alpha. {@code pattern} chooses the logits'
     * values: an ordinary spread ({@link #SPREAD}); rows saturated by a class 800 above the others, so every other
     * weight is exactly 0 and its log-probability stays finite ({@link #SATURATED}); or a teacher with masked
     * classes, whose weight is 0 and log-probability -inf, so its KL term and its gradient are 0
     * ({@link #MASKED}).
     */
    static final class DistillationVariant {
        final String name;
        final long[] studentShape;
        final long[] teacherShape;
        final boolean otherTeacherType;
        final DataType labelType;
        final long[] labelShape;
        final double[] labels;
        final double temperature;
        final double alpha;
        final int pattern;

        DistillationVariant(String name, long[] studentShape, long[] teacherShape, boolean otherTeacherType,
                            DataType labelType, long[] labelShape, double[] labels, double temperature, double alpha,
                            int pattern) {
            this.name = name;
            this.studentShape = studentShape;
            this.teacherShape = teacherShape;
            this.otherTeacherType = otherTeacherType;
            this.labelType = labelType;
            this.labelShape = labelShape;
            this.labels = labels;
            this.temperature = temperature;
            this.alpha = alpha;
            this.pattern = pattern;
        }

        /** The teacher's storage: the student's, or DOUBLE (FLOAT for a DOUBLE student) when the call mixes them,
         *  which makes the program accumulate in DOUBLE for a student that is not. */
        DataType teacherType(DataType studentType) {
            if (!otherTeacherType) return studentType;
            return studentType == DataType.DOUBLE ? DataType.FLOAT : DataType.DOUBLE;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    private static double[] cyclicLabels(int rows, int period, int offset) {
        double[] labels = new double[rows];
        for (int i = 0; i < rows; ++i) labels[i] = i % period + offset;
        return labels;
    }

    // A label is valid inside [0, classes) after truncation toward zero, and applies only when alpha < 1: so the
    // variants hold labels in range, at the class count and far above it, negative, fractional (-0.5 truncates to
    // class 0), NaN, floating and 64-bit integer storage, labels that alpha >= 1 never reads, and no labels at all.
    private static final List<DistillationVariant> DISTILLATION_VARIANTS = Arrays.asList(
            new DistillationVariant("rank2-int-labels", new long[] {5, 7}, new long[] {5, 7}, false, DataType.INT,
                    new long[] {5}, new double[] {1, 6, 0, 3, 2}, 4.0, 0.5, SPREAD),
            new DistillationVariant("invalid-int-labels", new long[] {6, 5}, new long[] {6, 5}, false, DataType.INT,
                    new long[] {6}, new double[] {1, 5, -1, 4, 0, 99}, 2.5, 0.25, SPREAD),
            new DistillationVariant("rank3-float-labels", new long[] {2, 3, 4}, new long[] {2, 3, 4}, false,
                    DataType.FLOAT, new long[] {2, 3}, new double[] {1.7, -0.5, 3.0, Double.NaN, 4.0, -2.5}, 4.0, 0.5,
                    SPREAD),
            new DistillationVariant("alpha-one-labels-unused", new long[] {4, 6}, new long[] {4, 6}, false,
                    DataType.INT, new long[] {4}, new double[] {0, 1, 2, 3}, 4.0, 1.0, SPREAD),
            new DistillationVariant("no-labels", new long[] {3, 9}, new long[] {3, 9}, false, null, null, null, 2.0,
                    0.5, SPREAD),
            new DistillationVariant("alpha-zero", new long[] {4, 6}, new long[] {4, 6}, false, DataType.INT,
                    new long[] {4}, new double[] {5, 0, 3, 3}, 1.0, 0.0, SPREAD),
            new DistillationVariant("teacher-other-shape", new long[] {2, 3, 4}, new long[] {6, 4}, false,
                    DataType.INT, new long[] {6}, new double[] {0, 1, 2, 3, 3, 2}, 4.0, 0.5, SPREAD),
            new DistillationVariant("long-labels", new long[] {3, 5}, new long[] {3, 5}, false, DataType.LONG,
                    new long[] {3}, new double[] {4, 0, 7}, 3.0, 0.7, SPREAD),
            new DistillationVariant("other-teacher-type", new long[] {4, 6}, new long[] {4, 6}, true, DataType.INT,
                    new long[] {4}, new double[] {2, 0, 5, 1}, 4.0, 0.5, SPREAD),
            new DistillationVariant("saturated-rows", new long[] {3, 8}, new long[] {3, 8}, false, DataType.INT,
                    new long[] {3}, new double[] {3, 3, 7}, 1.0, 0.5, SATURATED),
            new DistillationVariant("masked-teacher-classes", new long[] {3, 6}, new long[] {3, 6}, false,
                    DataType.INT, new long[] {3}, new double[] {1, 2, 3}, 4.0, 0.5, MASKED),
            new DistillationVariant("single-class", new long[] {4, 1}, new long[] {4, 1}, false, DataType.INT,
                    new long[] {4}, new double[] {0, 0, 0, 0}, 4.0, 0.5, SPREAD),
            // More classes than one warp and than the narrowest tier, and more rows than the loss fold's 256 threads.
            new DistillationVariant("wide-classes", new long[] {3, 300}, new long[] {3, 300}, false, DataType.INT,
                    new long[] {3}, new double[] {299, 0, 150}, 4.0, 0.5, SPREAD),
            new DistillationVariant("many-rows", new long[] {300, 3}, new long[] {300, 3}, false, DataType.INT,
                    new long[] {300}, cyclicLabels(300, 5, -1), 4.0, 0.5, SPREAD));

    private static INDArray distillationLogits(DataType dtype, long[] shape, int salt, double scale, int pattern,
                                               boolean teacher) {
        long elements = 1;
        for (long extent : shape) elements *= extent;
        long classes = shape[shape.length - 1];
        double[] values = new double[Math.toIntExact(elements)];
        for (int i = 0; i < values.length; ++i) values[i] = (((i + salt) * 37) % 23 - 11) * scale;
        if (pattern == SATURATED) {
            // The student's row 0 and the teacher's row 1 (the last when there is one row) hold a class 800 above
            // the others: at temperature 1 every other weight underflows to exactly 0 in a FLOAT32 and in a DOUBLE
            // accumulator alike, while the row's log-probabilities stay finite.
            long rows = elements / classes;
            long row = teacher ? Math.min(1, rows - 1) : 0;
            values[Math.toIntExact(row * classes + classes / 2)] += 800.0;
        } else if (pattern == MASKED && teacher) {
            values[0] = Double.NEGATIVE_INFINITY;
            values[values.length - 1] = Double.NEGATIVE_INFINITY;
        }
        return Nd4j.createFromArray(values).castTo(dtype).reshape(shape);
    }

    private static INDArray[] distillationOperands(DataType dtype, DistillationVariant variant) {
        List<INDArray> operands = new ArrayList<>();
        operands.add(distillationLogits(dtype, variant.studentShape, 0, 0.7, variant.pattern, false));
        operands.add(distillationLogits(variant.teacherType(dtype), variant.teacherShape, 5, 0.45, variant.pattern,
                true));
        if (variant.labelType != null)
            operands.add(Nd4j.createFromArray(variant.labels).castTo(variant.labelType).reshape(variant.labelShape));
        return operands.toArray(new INDArray[0]);
    }

    /** The lanes that store and convert 64-bit integers (the CPU and the CUDA lanes): an INT64 label array is an
     *  operand they take, which the lanes without 64-bit storage are not asked to. */
    private static boolean wideIntegerLane(LaneUnderTest lane) {
        return lane == LaneUnderTest.CPU_MLIR || lane == LaneUnderTest.NVRTC || lane == LaneUnderTest.PTX
                || lane == LaneUnderTest.TRITON;
    }

    private static void assumeDistillationCall(LaneUnderTest lane, String row, DataType dtype,
                                               DistillationVariant variant) {
        lane.requireRunnable();
        for (DataType stored : new DataType[] {dtype, variant.teacherType(dtype)})
            assumeTrue(lane.takes(row, stored), lane + " does not take " + row + " at " + stored + ": "
                    + lane.coverageCause(row, stored));
        assumeTrue(variant.labelType != DataType.LONG || wideIntegerLane(lane),
                lane + " has no 64-bit integer storage for the labels of " + variant);
    }

    static Stream<Arguments> distillationCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType dtype : FLOATS)
                for (DistillationVariant variant : DISTILLATION_VARIANTS) cases.add(Arguments.of(lane, dtype, variant));
        return cases.stream();
    }

    /**
     * The loss: one scalar in the student's storage from each row's statistics folded through the declared class
     * tree and the rows folded through the declared rows tree, with the hard label's class gathered per row when
     * alpha &lt; 1 and labels are wired. Compared bit for bit with native (within the declared transcendental
     * share where the lane evaluates {@code exp}/{@code log} with its own library).
     */
    @ParameterizedTest(name = "{0}/distillation_kl_loss/{1}/{2}")
    @MethodSource("distillationCases")
    void distillationLossMatchesNative(LaneUnderTest lane, DataType dtype, DistillationVariant variant)
            throws Exception {
        assumeDistillationCall(lane, "distillation_kl_loss", dtype, variant);
        assertLaneMatchesNativeOutputs(lane, "distillation_kl_loss", distillationOperands(dtype, variant),
                new double[] {variant.temperature, variant.alpha}, new long[][] {new long[0]},
                new DataType[] {dtype}, lane + "/distillation_kl_loss/" + dtype + "/" + variant);
    }

    /**
     * The gradient: the student's gradient in the student's shape and storage and the teacher's in the teacher's,
     * each element from its row's statistics read back (the hard label's class position handed to the program as a
     * value). Both outputs are compared bit for bit with native.
     */
    @ParameterizedTest(name = "{0}/distillation_kl_loss_grad/{1}/{2}")
    @MethodSource("distillationCases")
    void distillationGradientMatchesNative(LaneUnderTest lane, DataType dtype, DistillationVariant variant)
            throws Exception {
        assumeDistillationCall(lane, "distillation_kl_loss_grad", dtype, variant);
        assertLaneMatchesNativeOutputs(lane, "distillation_kl_loss_grad", distillationOperands(dtype, variant),
                new double[] {variant.temperature, variant.alpha},
                new long[][] {variant.studentShape, variant.teacherShape},
                new DataType[] {dtype, variant.teacherType(dtype)},
                lane + "/distillation_kl_loss_grad/" + dtype + "/" + variant);
    }

    // Declined calls: the contract's own declines (no native counterpart in the call's shape), whose native
    // fallback the plan executes instead of the lane's compiled body.

    static Stream<Arguments> distillationDeclineCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES) cases.add(Arguments.of(lane));
        return cases.stream();
    }

    /**
     * Calls the contract declines, each held to the central decline form: the outputs still match native bit for
     * bit and the op ran native inside the lane's plan ({@code wasCompiled:false}, {@link
     * LaneUnderTest#assertSuppliedNative}) instead of the lane's compiled body.
     * <p>Case (a): a DOUBLE hard label wider than the FLOAT32 accumulator its class is compared in (native
     * truncates the label in its own storage; the contract's {@code e.widen} read would round it first, so the
     * call declines rather than narrowing). Case (b): more classes than a FLOAT32 accumulator's exact integer
     * range (2^24) with hard labels wired, the accumulator range the class position must be compared within.
     */
    @ParameterizedTest(name = "{0}/distillation_kl_loss/declined")
    @MethodSource("distillationDeclineCases")
    void distillationDeclinedCallsRunNative(LaneUnderTest lane) throws Exception {
        lane.requireRunnable();
        assumeTrue(lane != LaneUnderTest.VULKAN,
                "Vulkan is device-only and has no non-KernelSpec native fallback for intentionally declined calls");
        INDArray student = distillationLogits(DataType.FLOAT, new long[] {3, 7}, 0, 0.7, SPREAD, false);
        INDArray teacher = distillationLogits(DataType.FLOAT, new long[] {3, 7}, 5, 0.45, SPREAD, true);
        INDArray[] wideLabel = new INDArray[] {student, teacher,
                Nd4j.createFromArray(new double[] {2.9999999999, 5.9999999999, 0.0}).castTo(DataType.DOUBLE)
                        .reshape(3)};
        assertLaneDeclinesAndRunsNative(lane, "distillation_kl_loss", wideLabel, new double[] {4.0, 0.5},
                new long[][] {new long[0]}, new DataType[] {DataType.FLOAT},
                lane + "/distillation_kl_loss/wide-double-label");
        long wideClasses = (1L << 24) + 3;
        INDArray[] manyClasses = new INDArray[] {
                distillationLogits(DataType.FLOAT, new long[] {1, wideClasses}, 0, 0.7, SPREAD, false),
                distillationLogits(DataType.FLOAT, new long[] {1, wideClasses}, 5, 0.45, SPREAD, true),
                Nd4j.createFromArray(new double[] {2}).castTo(DataType.INT).reshape(1)};
        assertLaneDeclinesAndRunsNative(lane, "distillation_kl_loss", manyClasses, new double[] {4.0, 0.5},
                new long[][] {new long[0]}, new DataType[] {DataType.FLOAT},
                lane + "/distillation_kl_loss/classes-beyond-float32-range");
    }

    /**
     * A student with no rows is not a lane capability question: native rejects it too (the declared rows tree
     * covers no rows), so the row accepts nothing native rejects and the raise is shared. Asserted on native's
     * own execution and on the lane's plan alike.
     */
    @ParameterizedTest(name = "{0}/distillation_kl_loss/no-rows")
    @MethodSource("distillationDeclineCases")
    void distillationNoRowsRaisesOnNativeAndTheLane(LaneUnderTest lane) throws Exception {
        lane.requireRunnable();
        INDArray[] noRows = new INDArray[] {Nd4j.zeros(0, 7), Nd4j.zeros(0, 7)};
        DynamicCustomOp nativeOp = DynamicCustomOp.builder("distillation_kl_loss").addInputs(noRows).build();
        nativeOp.addTArgument(4.0);
        nativeOp.addTArgument(0.5);
        INDArray expected = Nd4j.scalar(DataType.FLOAT, 0.0);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(noRows);
            ctx.setOutputArrays(expected);
            ctx.setTArguments(new double[] {4.0, 0.5});
            assertThrows(Exception.class, () -> Nd4j.exec(nativeOp, ctx),
                    "native raises on a student with no rows");
        }
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnvironment = lane.applyEnvironment();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            SDVariable[] variables = new SDVariable[noRows.length];
            Map<String, INDArray> feeds = new LinkedHashMap<>();
            for (int i = 0; i < noRows.length; i++) {
                variables[i] = sd.placeHolder("in" + i, noRows[i].dataType(), noRows[i].shape());
                feeds.put(variables[i].name(), noRows[i]);
            }
            DynamicCustomOp graphOp = new DynamicCustomOp("distillation_kl_loss", sd, variables, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return Collections.singletonList(DataType.FLOAT);
                }
            };
            graphOp.addTArgument(4.0);
            graphOp.addTArgument(0.5);
            String output = graphOp.outputVariable().name();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            assertThrows(Exception.class, () -> lane.executeInLane(sd,
                    () -> sd.output(feeds, output).get(output), lane + "/distillation_kl_loss/no-rows"),
                    "the lane's plan raises the shared no-rows rejection");
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ---- mixed-pair lrn_bp: native accepts any float (input, gradO) pair --------------------------------------

    /**
     * lrn_bp's mixed float pairs, which native dispatches over (helpers/cpu/lrn.cpp's
     * {@code BUILD_DOUBLE_SELECTOR(input.dataType(), gradO.dataType(), ...)} over {@code SD_FLOAT_TYPES x
     * SD_FLOAT_TYPES}): gradO in a different floating storage from the input, the program's accumulator the
     * promoted pair's ({@code simdOps::AggregateType<X, Y>}), compared bit for bit with native's own mixed-pair
     * run. Each pair needs the lane's census cell only for the input's dtype; the pair itself is admitted
     * per call, so no {@code takes} assumption is held.
     */
    static Stream<Arguments> lrnMixedPairCases() {
        List<Arguments> cases = new ArrayList<>();
        for (LaneUnderTest lane : LANES)
            for (DataType dtype : FLOATS)
                for (DataType gradOType : new DataType[] {DataType.FLOAT, DataType.DOUBLE, DataType.HALF})
                    cases.add(Arguments.of(lane, dtype, gradOType));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}/lrn_bp/{1}/gradO={2}")
    @MethodSource("lrnMixedPairCases")
    void lrnBackwardMixedFloatPairMatchesNative(LaneUnderTest lane, DataType dtype, DataType gradOType)
            throws Exception {
        lane.requireRunnable();
        assumeTrue(lane.takes("lrn_bp", dtype), lane + " does not take lrn_bp at " + dtype + ": "
                + lane.coverageCause("lrn_bp", dtype));
        assumeTrue(lane.takes("lrn_bp", gradOType), lane + " does not take lrn_bp at gradO=" + gradOType + ": "
                + lane.coverageCause("lrn_bp", gradOType));
        INDArray x = lrnValues(dtype, 5, 0, 0);
        INDArray gradO = lrnValues(gradOType, 5, 0, 7);
        assertLaneMatchesNative(lane, "lrn_bp", new INDArray[] {x, gradO}, false, new long[] {2}, LRN_TARGS,
                x.shape(), dtype, 'c', lane + "/lrn_bp/" + dtype + "/gradO-" + gradOType);
    }

    // ---- 'f'-order inputs: the fold reads the same values through a different layout ---------------------------

    /**
     * One 'f'-order case per row: lrn over a Fortran-ordered operand and distillation over Fortran-ordered
     * logits (same values, different stride), the fold along the last axis unchanged, compared bit for bit.
     */
    @ParameterizedTest(name = "{0}/lrn/f-order/{1}")
    @MethodSource("lrnWindowCases")
    void lrnFortranOrderMatchesNative(LaneUnderTest lane, DataType dtype, int geometry, int variant)
            throws Exception {
        lane.requireRunnable();
        assumeTrue(lane.takes("lrn", dtype), lane + " does not take lrn at " + dtype + ": "
                + lane.coverageCause("lrn", dtype));
        INDArray x = lrnValues(dtype, LRN_GEOMETRIES[geometry][0], variant, 0).dup('f');
        assertLaneMatchesNative(lane, "lrn", new INDArray[] {x}, false, new long[] {LRN_GEOMETRIES[geometry][1]},
                LRN_TARGS, x.shape(), dtype, 'f', lane + "/lrn/f-order/" + dtype + "/" + geometry + "/" + variant);
    }

    @ParameterizedTest(name = "{0}/distillation_kl_loss/f-order/{1}")
    @MethodSource("distillationCases")
    void distillationFortranOrderMatchesNative(LaneUnderTest lane, DataType dtype, DistillationVariant variant)
            throws Exception {
        assumeDistillationCall(lane, "distillation_kl_loss", dtype, variant);
        INDArray[] operands = distillationOperands(dtype, variant);
        INDArray[] fOrder = new INDArray[operands.length];
        for (int i = 0; i < operands.length; i++) fOrder[i] = operands[i].dup('f');
        assertLaneMatchesNativeOutputs(lane, "distillation_kl_loss", fOrder,
                new double[] {variant.temperature, variant.alpha}, new long[][] {new long[0]},
                new DataType[] {dtype}, lane + "/distillation_kl_loss/f-order/" + dtype + "/" + variant);
    }

    // ---- shared helpers --------------------------------------------------------------------------------------

    private static void assertBits(INDArray expected, INDArray actual, String context) {
        // The central bit comparison (ADR-0184 decision 5: canonical NaN, signed zeros distinct), never a
        // reimplementation of it.
        KernelCatalogComparison.assertBitExact(context, expected, actual);
    }

    /**
     * Runs {@code row} natively (platform helpers off, the generic implementation the rows' programs reproduce)
     * and through {@code lane} as a single-op DSP graph, and compares the two bit for bit. {@code structuralSecond}
     * makes operand 1 a graph constant (linear_copy's target shape) rather than a placeholder.
     */
    private static void assertLaneMatchesNative(LaneUnderTest lane, String row, INDArray[] inputs,
                                                boolean structuralSecond, long[] iArgs, long[] outputShape,
                                                DataType outputType, char outputOrder, String context)
            throws Exception {
        assertLaneMatchesNative(lane, row, inputs, structuralSecond, iArgs, new double[0], outputShape, outputType,
                outputOrder, context);
    }

    /**
     * The result of {@code row} on {@code lane} against native's: bit for bit, unless the central tables declare a
     * vendor-transcendental share for the row on the lane's evaluator ({@link TranscendentalUlp#rowBound}), in which
     * case every element must sit inside that many ULP of native's (NaN, infinity and signed zero still exact).
     */
    private static void assertAgainstNative(LaneUnderTest lane, String row, INDArray expected, INDArray actual,
                                            String context) {
        assertAgainstNative(lane, row, null, null, 0, expected, actual, context);
    }

    private static double[] evaluateLeafEnvelope(LaneUnderTest lane, String row, INDArray[] inputs, double[] tArgs,
                                                 DataType[] outputTypes, long[][] outputShapes, int outputIndex,
                                                 INDArray expected) {
        if (inputs == null || lane.coverageEngineName == null || expected.length() == 0) return null;
        DynamicCustomOp op = DynamicCustomOp.builder(row).addInputs(inputs).build();
        if (tArgs != null && tArgs.length > 0) op.addTArgument(tArgs);
        INDArray[] outs = new INDArray[outputTypes.length];
        for (int i = 0; i < outputTypes.length; i++) {
            outs[i] = outputShapes[i].length == 0 ? Nd4j.scalar(outputTypes[i], 0.0)
                    : Nd4j.create(outputTypes[i], outputShapes[i]);
        }
        try (OpContext ctx = Nd4j.getExecutioner().buildContext();
             DoublePointer envelope = new DoublePointer(expected.length())) {
            ctx.setInputArrays(inputs);
            ctx.setOutputArrays(outs);
            if (tArgs != null && tArgs.length > 0) ctx.setTArguments(tArgs);
            String verdict = Nd4j.getNativeOps().evaluateOpLeafEnvelopeOnReferenceLane(
                    null, op.opHash(), ctx.contextPointer(), lane.coverageEngineName, outputIndex, envelope,
                    expected.length());
            if (verdict != null && !verdict.isEmpty()) return null;
            double[] ref = outs[outputIndex].castTo(DataType.DOUBLE).dup('c').data().asDouble();
            double[] exp = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
            double[] radius = new double[Math.toIntExact(expected.length())];
            for (int i = 0; i < radius.length; i++) {
                radius[i] = Double.compare(ref[i], exp[i]) == 0 ? envelope.get(i) : 0.0;
            }
            return radius;
        } catch (Exception e) {
            throw new RuntimeException("evaluateLeafEnvelope failed for " + row, e);
        }
    }

    private static void assertAgainstNative(LaneUnderTest lane, String row, INDArray[] inputs, double[] tArgs,
                                            int outputIndex, INDArray expected, INDArray actual, String context) {
        assertAgainstNative(lane, row, inputs, tArgs, null, null, outputIndex, expected, actual, context);
    }

    private static void assertAgainstNative(LaneUnderTest lane, String row, INDArray[] inputs, double[] tArgs,
                                            DataType[] outputTypes, long[][] outputShapes, int outputIndex,
                                            INDArray expected, INDArray actual, String context) {
        TranscendentalUlp.RowBound bound = lane.coverageEngineName == null
                || !TranscendentalUlp.isLatticeType(expected.dataType()) ? null
                : TranscendentalUlp.rowBound(row, lane.coverageEngineName, expected.dataType(),
                        TranscendentalUlp.inventoryReport());
        if (bound == null) {
            assertBits(expected, actual, context);
            return;
        }
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        if (!bound.leafShaped && inputs != null && outputTypes != null && outputShapes != null) {
            // Check exact leaf-propagated envelope (LeafEnvelope.cpp normRowEnvelope) when flat ULP rejects,
            // preserving exact checks on NaN, +-Inf, and signed zero.
            try {
                TranscendentalUlp.assertWithin(context, expected, actual, bound.ulp, element -> "");
                return;
            } catch (AssertionError flatFailure) {
                double[] radius = evaluateLeafEnvelope(lane, row, inputs, tArgs, outputTypes, outputShapes,
                        outputIndex, expected);
                if (radius == null) throw flatFailure;
                DataType dtype = expected.dataType();
                double[] e = expected.castTo(DataType.DOUBLE).dup('c').data().asDouble();
                double[] a = actual.castTo(DataType.DOUBLE).dup('c').data().asDouble();
                for (int i = 0; i < e.length; i++) {
                    if (Double.isNaN(e[i]) || Double.isNaN(a[i])) {
                        assertEquals(Double.isNaN(e[i]), Double.isNaN(a[i]), context + " [" + i + "] NaN mismatch");
                        continue;
                    }
                    if (Double.isInfinite(e[i]) || Double.isInfinite(a[i])) {
                        assertEquals(e[i], a[i], context + " [" + i + "] Inf mismatch");
                        continue;
                    }
                    if (e[i] == 0.0 || a[i] == 0.0) {
                        assertEquals(Double.doubleToRawLongBits(e[i]), Double.doubleToRawLongBits(a[i]),
                                context + " [" + i + "] signed-zero mismatch");
                        continue;
                    }
                    double allowed = Math.max(bound.ulp * TranscendentalUlp.spacing(e[i], dtype),
                            radius[i] + 0.5 * TranscendentalUlp.spacing(e[i], dtype));
                    double diff = Math.abs(e[i] - a[i]);
                    assertTrue(diff <= allowed, context + " [" + i + "] expected=" + e[i] + " actual=" + a[i]
                            + " diff=" + diff + " allowed=" + allowed + " (flatBound=" + bound.ulp
                            + ", leafRadius=" + radius[i] + ")");
                }
                return;
            }
        }
        TranscendentalUlp.assertWithin(context, expected, actual, bound.ulp, element -> "");
    }

    private static void assertLaneMatchesNative(LaneUnderTest lane, String row, INDArray[] inputs,
                                                boolean structuralSecond, long[] iArgs, double[] tArgs,
                                                long[] outputShape, DataType outputType, char outputOrder,
                                                String context) throws Exception {
        INDArray expected = outputOrder == 'f' ? Nd4j.create(outputType, outputShape).dup('f')
                : Nd4j.create(outputType, outputShape);
        DynamicCustomOp nativeOp = DynamicCustomOp.builder(row).addInputs(inputs).build();
        nativeOp.addIArgument(iArgs);
        if (tArgs.length > 0) nativeOp.addTArgument(tArgs);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(inputs);
            ctx.setOutputArrays(expected);
            ctx.setIArguments(iArgs);
            if (tArgs.length > 0) ctx.setTArguments(tArgs);
            Nd4j.exec(nativeOp, ctx);
        }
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
                variables[i] = structuralSecond && i == 1 ? sd.constant("in" + i, inputs[i])
                        : sd.placeHolder("in" + i, inputs[i].dataType(), inputs[i].shape());
                if (variables[i].isPlaceHolder()) feeds.put(variables[i].name(), inputs[i]);
            }
            DynamicCustomOp graphOp = new DynamicCustomOp(row, sd, variables, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return Collections.singletonList(outputType);
                }
            };
            graphOp.addIArgument(iArgs);
            if (tArgs.length > 0) graphOp.addTArgument(tArgs);
            String output = graphOp.outputVariable().name();
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            INDArray actual = lane.executeInLane(sd, () -> sd.output(feeds, output).get(output), context);
            assertAgainstNative(lane, row, expected, actual, context);
            lane.assertEmittedInLane(sd.dsp(), row, DspDiagnostics.getJsonReport(), context);
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * {@link #assertLaneMatchesNative}'s form for a row that stores several outputs, each of its own shape and
     * storage type ({@code outputShapes} / {@code outputTypes}; an empty shape is a scalar): every operand is a graph
     * placeholder, native runs the op with its platform helpers off, the lane runs it as a single-op DSP graph, and
     * every output of the lane is compared with native's ({@link #assertAgainstNative}).
     */
    private static void assertLaneMatchesNativeOutputs(LaneUnderTest lane, String row, INDArray[] inputs,
                                                       double[] tArgs, long[][] outputShapes, DataType[] outputTypes,
                                                       String context) throws Exception {
        assertLaneMatchesNativeOutputs(lane, row, inputs, tArgs, outputShapes, outputTypes, true, context);
    }

    /**
     * {@link #assertLaneMatchesNativeOutputs}'s form for a call the contract deliberately declines: the row's math
     * runs native inside the lane's plan ({@link LaneUnderTest#assertSuppliedNative}, the audit's
     * {@code wasCompiled:false} for the op), and the outputs are still compared bit for bit with native's own. A
     * {@code DIAGNOSTICS_BACKEND_EVENT} lane (Vulkan) has no per-op audit entry, so only its values are held.
     */
    private static void assertLaneDeclinesAndRunsNative(LaneUnderTest lane, String row, INDArray[] inputs,
                                                        double[] tArgs, long[][] outputShapes, DataType[] outputTypes,
                                                        String context) throws Exception {
        assertLaneMatchesNativeOutputs(lane, row, inputs, tArgs, outputShapes, outputTypes, false, context);
    }

    private static void assertLaneMatchesNativeOutputs(LaneUnderTest lane, String row, INDArray[] inputs,
                                                       double[] tArgs, long[][] outputShapes, DataType[] outputTypes,
                                                       boolean expectEmit, String context) throws Exception {
        INDArray[] expected = new INDArray[outputTypes.length];
        for (int i = 0; i < expected.length; ++i)
            expected[i] = outputShapes[i].length == 0 ? Nd4j.scalar(outputTypes[i], 0.0)
                    : Nd4j.create(outputTypes[i], outputShapes[i]);
        DynamicCustomOp nativeOp = DynamicCustomOp.builder(row).addInputs(inputs).build();
        if (tArgs.length > 0) nativeOp.addTArgument(tArgs);
        try (OpContext ctx = Nd4j.getExecutioner().buildContext()) {
            ctx.allowHelpers(false);
            ctx.setInputArrays(inputs);
            ctx.setOutputArrays(expected);
            if (tArgs.length > 0) ctx.setTArguments(tArgs);
            Nd4j.exec(nativeOp, ctx);
        }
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
                variables[i] = sd.placeHolder("in" + i, inputs[i].dataType(), inputs[i].shape());
                feeds.put(variables[i].name(), inputs[i]);
            }
            DynamicCustomOp graphOp = new DynamicCustomOp(row, sd, variables, false) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                    return Arrays.asList(outputTypes);
                }

                @Override
                public int getNumOutputs() {
                    return outputTypes.length;
                }
            };
            if (tArgs.length > 0) graphOp.addTArgument(tArgs);
            SDVariable[] outputs = graphOp.outputVariables();
            String[] names = new String[outputs.length];
            for (int i = 0; i < names.length; i++) names[i] = outputs[i].name();
            sd.setGraphExecutionMode(expectEmit ? lane.mode : GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            INDArray[] actual;
            if (expectEmit) {
                actual = lane.executeInLane(sd, () -> {
                    Map<String, INDArray> result = sd.output(feeds, names);
                    INDArray[] copies = new INDArray[names.length];
                    for (int i = 0; i < names.length; i++) copies[i] = result.get(names[i]).dup();
                    return copies;
                }, context);
            } else {
                // Declined call: offer to this lane first with native fallback (preferredPin under AUTO,
                // since forced modes like TRITON fail closed when the single segment is declined), and run
                // past warmup/freeze so assertSuppliedNative observes a post-freeze native execution.
                try (LaneUnderTest.LanePin pin = lane.preferredPin(sd, context)) {
                    actual = new INDArray[names.length];
                    for (int call = 0; call < 3; call++) {
                        Map<String, INDArray> result = sd.output(feeds, names);
                        for (int i = 0; i < names.length; i++) actual[i] = result.get(names[i]).dup();
                    }
                }
            }
            assertEquals(expected.length, actual.length, context + ": output count");
            for (int i = 0; i < expected.length; i++)
                assertAgainstNative(lane, row, inputs, tArgs, outputTypes, outputShapes, i, expected[i], actual[i],
                        context + " output#" + i);
            if (expectEmit)
                lane.assertEmittedInLane(sd.dsp(), row, DspDiagnostics.getJsonReport(), context);
            else if (lane != LaneUnderTest.VULKAN)
                lane.assertNotCompiledInLane(sd.dsp(), row, context + ": the declined call runs native");
        } finally {
            restoreEnvironment.run();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
