package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.MatrixBandPart;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * BAND_MASK: opaque storage, layouts, runtime guards and shape-stable bound changes.
 *
 * <p>OpenVINO is a delegation lane (ADR-0184): it lowers the storages whose carrier the CPU plugin executes exactly and
 * declines the rest, supplying no native region for them. The lane's own coverage verdict for the row's cell at each data
 * type says which (the 64-bit integer storages are declined, the plugin executes no 8-byte Eltwise node). A cell the lane
 * takes is pinned, runs five times bit-exact against native and is audited as compiled by OpenVINO; a cell it declines has
 * its pin refused with the central reason, runs as the plan's own mode compiled it, and every run is bit-exact against
 * native all the same, through the same guard and bound-refresh sequence.
 */
class OpenVinoMatrixBandPartLaneTest {
    /** The refusal the lane gives a pin of a slot range it declines. */
    static final String PIN_REFUSAL = "does not admit the segment's slot range";

    private boolean previousDsp;

    @BeforeEach void setUp() {
        assumeTrue(Nd4j.getBackend().getClass().getName().toLowerCase().contains("native"));
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
    }
    @AfterEach void tearDown() { InferenceSession.setDynamicShapePlanEnabled(previousDsp); }

    static Stream<Arguments> cases() {
        DataType[] types = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
                DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16,
                DataType.INT, DataType.UINT32, DataType.LONG, DataType.UINT64, DataType.BOOL};
        return Stream.of(types).flatMap(t -> Stream.of("C", "F", "PERMUTED", "STEPPED", "OFFSET", "EMPTY")
                .flatMap(l -> Stream.of("STATIC", "CONSTANT", "EXTERNAL")
                        .map(b -> Arguments.of(t, l, b))));
    }

    private static INDArray data(DataType type, String layout) {
        if (layout.equals("EMPTY")) return Nd4j.create(type, 2, 0, 4);
        INDArray x;
        if (layout.equals("STEPPED")) {
            x = Nd4j.create(type, 2, 3, 8).get(NDArrayIndex.all(), NDArrayIndex.all(),
                    NDArrayIndex.interval(0, 2, 8));
        } else if (layout.equals("OFFSET")) {
            x = Nd4j.create(type, 2, 3, 10).get(NDArrayIndex.all(), NDArrayIndex.all(),
                    NDArrayIndex.interval(1, 2, 9));
        } else if (layout.equals("PERMUTED")) {
            x = Nd4j.create(type, 2, 4, 3).permute(0, 2, 1);
        } else {
            x = Nd4j.create(type, new long[]{2, 3, 4}, layout.equals("F") ? 'f' : 'c');
        }
        for (int b = 0; b < 2; ++b) for (int r = 0; r < 3; ++r) for (int c = 0; c < 4; ++c) {
            long n = b * 12 + r * 4 + c;
            if (type == DataType.LONG || type == DataType.UINT64) {
                // Values above 2^53 prove that no floating conversion copied this lane.
                long address = x.offset() + b * x.stride(0) + r * x.stride(1) + c * x.stride(2);
                x.data().put(address, (1L << 55) + n * 3 + 1);
            } else if (type.isFPType()) {
                double[] edges = {-0.0, 0.0, Double.longBitsToDouble(0x7ff8000000000123L), Double.POSITIVE_INFINITY,
                        Double.NEGATIVE_INFINITY, 1.0000001192092896, -3.25, Double.MIN_NORMAL};
                x.putScalar(new long[]{b, r, c}, edges[(int)(n % edges.length)]);
            } else {
                x.putScalar(new long[]{b, r, c}, type == DataType.BOOL ? n % 2 : n * 37 - 113);
            }
        }
        return x;
    }

    private static void build(SameDiff sd, DataType type, long[] shape, String form,
                              DataType boundType, long lower, long upper) {
        SDVariable x = sd.placeHolder("x", type, shape);
        SDVariable y;
        if (form.equals("STATIC")) y = new MatrixBandPart(sd, x, (int)lower, (int)upper).outputVariable();
        else {
            SDVariable lo = form.equals("CONSTANT") ? sd.constant("lower", Nd4j.scalar(boundType, lower))
                    : sd.placeHolder("lower", boundType);
            SDVariable hi = form.equals("CONSTANT") ? sd.constant("upper", Nd4j.scalar(boundType, upper))
                    : sd.placeHolder("upper", boundType);
            y = new MatrixBandPart(sd, x, lo, hi).outputVariable();
        }
        sd.updateVariableNameAndReference(y, "out");
        sd.setOutputs("out");
    }

    private static INDArray reference(INDArray x, String form, DataType boundType, long lo, long hi,
                                       Map<String, INDArray> values) {
        Environment env = Nd4j.getEnvironment();
        boolean helpers = env.helpersAllowed();
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        env.allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            build(sd, x.dataType(), x.shape(), form, boundType, lo, hi);
            return sd.output(values, "out").get("out").dup('c');
        } finally {
            env.allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    private static void pin(DspHandle handle) {
        assertTrue(handle.availableBackends().contains("OpenVINO"));
        assertTrue(handle.numSegments() > 0);
        handle.setBackendPriority("OpenVINO");
        for (int s = 0; s < handle.numSegments(); ++s) {
            BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, "OpenVINO");
            handle.invalidateSegmentCache(s);
        }
    }

    private static void exact(INDArray expected, INDArray actual) {
        assertEquals(expected.dataType(), actual.dataType());
        assertArrayEquals(expected.shape(), actual.shape());
        if (expected.isEmpty()) { assertTrue(actual.isEmpty()); return; }
        try (INDArray packed = actual.dup('c')) {
            assertArrayEquals(expected.data().asBytes(), packed.data().asBytes(), "raw storage differs");
        }
    }

    private static void compiled(DspHandle handle) {
        boolean found = false;
        for (int s = 0; s < handle.numSegments(); ++s) {
            String audit = handle.segmentCompilationAudit(s);
            if (audit != null && audit.contains("\"opName\":\"matrix_band_part\"")) {
                assertTrue(handle.segmentCompiledBackend(s).contains("OpenVINO"), audit);
                assertTrue(audit.contains("\"opName\":\"matrix_band_part\",\"wasCompiled\":true"), audit);
                found = true;
            }
        }
        assertTrue(found, "missing matrix_band_part audit");
    }

    /**
     * Whether OpenVINO takes matrix_band_part over {@code type}: the lane's live coverage verdict for the row's cell at
     * that data type. The lane declines what the CPU plugin cannot execute exactly (a 64-bit integer storage), and a
     * declined cell runs as the plan's own mode compiled it.
     */
    static boolean laneTakes(DataType type) {
        return LaneUnderTest.OPENVINO.takes("matrix_band_part", type);
    }

    /**
     * OpenVINO's pin for the plan's FIRST, compiling call: EXCLUSIVE when the lane takes {@code type}
     * ({@link LaneUnderTest#pinBeforeFirstCompile}), PREFERRED -- OpenVINO, then native -- when its census cell
     * declines it ({@link LaneUnderTest#preferBeforeFirstCompile}; a delegation lane has no native supply, so a cell
     * it does not take is a DECLINE). The caller closes it.
     */
    static LaneUnderTest.LanePin lanePin(SameDiff sd, DataType type, String context) {
        return laneTakes(type) ? LaneUnderTest.OPENVINO.pinBeforeFirstCompile(sd, context)
                : LaneUnderTest.OPENVINO.preferBeforeFirstCompile(sd, "matrix_band_part", type, context);
    }

    /** The plan's first, compiling call under {@code pin}: a failure naming another op's pinned rule is that op's red. */
    static void firstCall(LaneUnderTest.LanePin pin, SameDiff sd, Map<String, INDArray> values, String context) {
        try {
            sd.output(values, "out");
        } catch (RuntimeException failure) {
            throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey("matrix_band_part"), context);
        }
    }

    /**
     * Pins every segment to OpenVINO when the lane takes {@code type}; otherwise holds the refusal: the lane declines
     * the segment's slot range ({@link #PIN_REFUSAL}, a capability refusal and never a profitability one) and the plan
     * keeps the backend its own mode chose.
     */
    static void selectLane(DspHandle handle, DataType type, String context) {
        if (laneTakes(type)) {
            pin(handle);
            return;
        }
        assertTrue(handle.numSegments() > 0, context + ": no segment to refuse");
        List<String> refusals = LaneUnderTest.OPENVINO.selectForPlan(handle, context);
        assertFalse(refusals.isEmpty(), context + ": the lane declines " + type + " yet pinned every segment");
        for (String refusal : refusals) assertTrue(refusal.contains(PIN_REFUSAL), context + ": " + refusal);
    }

    /**
     * What the plan shows once it ran: a cell the lane takes is audited as compiled by OpenVINO, a cell it declines is
     * owned by no OpenVINO segment (a delegation lane runs no native region, so a declined op is never inside one).
     */
    static void laneOutcome(DspHandle handle, DataType type, String context) {
        if (laneTakes(type)) {
            compiled(handle);
            return;
        }
        for (int s = 0; s < handle.numSegments(); ++s) {
            String owner = handle.segmentCompiledBackend(s);
            assertFalse(LaneUnderTest.OPENVINO.ownsCompiledSegment(owner),
                    context + ": the lane declines " + type + " yet owns segment " + s + " ('" + owner + "')");
        }
    }

    @ParameterizedTest(name="band_{0}_{1}_{2}") @MethodSource("cases")
    void band(DataType type, String layout, String form) {
        boolean empty = layout.equals("EMPTY");
        long lower = -1, upper = empty ? -1 : 1;
        LaneUnderTest.LanePin pin = null;
        try (INDArray x = data(type, layout); SameDiff sd = SameDiff.create();
             INDArray lo = Nd4j.scalar(DataType.LONG, lower); INDArray hi = Nd4j.scalar(DataType.LONG, upper)) {
            Map<String, INDArray> values = new HashMap<>();
            values.put("x", x);
            if (form.equals("EXTERNAL")) { values.put("lower", lo); values.put("upper", hi); }
            try (INDArray expected = reference(x, form, DataType.LONG, lower, upper, values)) {
                build(sd, type, x.shape(), form, DataType.LONG, lower, upper);
                InferenceSession.setDynamicShapePlanEnabled(true);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                String cell = type + "/" + layout + "/" + form;
                pin = lanePin(sd, type, cell);
                firstCall(pin, sd, values, cell);
                DspHandle handle = sd.dsp();
                selectLane(handle, type, cell);
                for (int run = 0; run < 5; ++run) exact(expected, sd.output(values, "out").get("out"));
                laneOutcome(handle, type, cell);
            }
            if (form.equals("EXTERNAL") && !empty) {
                // Same tensor identities and shape key: guards and normalized controls must refresh.
                lo.assign(0); hi.assign(0);
                try (INDArray expected = reference(x, form, DataType.LONG, 0, 0, values)) {
                    exact(expected, sd.output(values, "out").get("out"));
                }
                lo.assign(Long.MIN_VALUE); hi.assign(1);
                try (INDArray expected = reference(x, form, DataType.LONG, Long.MIN_VALUE, 1, values)) {
                    exact(expected, sd.output(values, "out").get("out"));
                }
                // A bound equal to its extent keeps that whole side (TF's rule); one past it is the guard's error.
                lo.assign(3); hi.assign(4);
                try (INDArray expected = reference(x, form, DataType.LONG, 3, 4, values)) {
                    exact(expected, sd.output(values, "out").get("out"));
                }
                lo.assign(4); hi.assign(0);
                Exception error = assertThrows(Exception.class, () -> sd.output(values, "out"));
                assertTrue(error.toString().contains("lower diagonal count"), error.toString());
                lo.assign(0); hi.assign(5);
                error = assertThrows(Exception.class, () -> sd.output(values, "out"));
                assertTrue(error.toString().contains("upper diagonal count"), error.toString());
            }
        } finally {
            if (pin != null) pin.close();
        }
    }

    static Stream<DataType> boundTypes() {
        return Stream.of(DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16,
                DataType.INT, DataType.UINT32, DataType.LONG, DataType.UINT64);
    }

    /** Every data type the lane holds, against every bound storage. */
    static Stream<Arguments> boundCases() {
        DataType[] types = {DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16,
                DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16,
                DataType.INT, DataType.UINT32, DataType.LONG, DataType.UINT64, DataType.BOOL};
        return boundTypes().flatMap(b -> Stream.of(types).map(t -> Arguments.of(b, t)));
    }

    /**
     * The raw bit patterns a scalar of {@code type} is set to through its DataBuffer: {minimum, maximum}
     * as signed longs. Every unsigned storage holds no negative: a UINT64 pattern above Long.MAX_VALUE
     * saturates to Long.MAX_VALUE (integerScalarAsLong / readHostActualScalarAsLong) and is refused, never
     * read as a negative "keep all" (boundStorage checks it).
     */
    static long[] boundLimits(DataType type) {
        switch (type) {
            case BYTE: return new long[]{Byte.MIN_VALUE, Byte.MAX_VALUE};
            case UBYTE: return new long[]{0, 255};
            case SHORT: return new long[]{Short.MIN_VALUE, Short.MAX_VALUE};
            case UINT16: return new long[]{0, 65535};
            case INT: return new long[]{Integer.MIN_VALUE, Integer.MAX_VALUE};
            case UINT32: return new long[]{0, 4294967295L};
            case LONG: return new long[]{Long.MIN_VALUE, Long.MAX_VALUE};
            case UINT64: return new long[]{0, Long.MAX_VALUE};
            default: throw new IllegalArgumentException("not a bound storage: " + type);
        }
    }

    /** Writes the raw value, never a floating conversion that would round Long.MAX_VALUE. */
    static void setBound(INDArray bound, long value) {
        bound.data().put(0, value);
    }

    /**
     * Valid (lower, upper) pairs for a matrix of 3 rows and 4 columns: every in-range count, then
     * (where the storage holds negatives) the keep-the-whole-side forms up to the storage minimum.
     */
    static long[][] boundSequence(DataType type) {
        long min = boundLimits(type)[0];
        List<long[]> steps = new ArrayList<>();
        steps.add(new long[]{1, 0});
        steps.add(new long[]{0, 0});
        steps.add(new long[]{1, 1});
        steps.add(new long[]{0, 2});
        steps.add(new long[]{2, 0});
        steps.add(new long[]{2, 3});
        // Equal to the extents (TF's rule): both whole sides kept.
        steps.add(new long[]{3, 4});
        if (min < 0) {
            steps.add(new long[]{-1, 1});
            steps.add(new long[]{-1, -1});
            steps.add(new long[]{-2, -3});
            steps.add(new long[]{-1, 3});
            steps.add(new long[]{min, 1});
            steps.add(new long[]{1, min});
            steps.add(new long[]{min, min});
        }
        return steps.toArray(new long[0][]);
    }

    @ParameterizedTest(name="boundStorage_{0}_{1}") @MethodSource("boundCases")
    void boundStorage(DataType boundType, DataType type) {
        long[] limits = boundLimits(boundType);
        long[][] sequence = boundSequence(boundType);
        LaneUnderTest.LanePin pin = null;
        try (INDArray x = data(type, "C"); SameDiff sd = SameDiff.create();
             INDArray lo = Nd4j.scalar(boundType, 0); INDArray hi = Nd4j.scalar(boundType, 0)) {
            Map<String, INDArray> values = new HashMap<>();
            values.put("x", x); values.put("lower", lo); values.put("upper", hi);
            setBound(lo, sequence[0][0]); setBound(hi, sequence[0][1]);
            build(sd, type, x.shape(), "EXTERNAL", boundType, sequence[0][0], sequence[0][1]);
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true); sd.setDspNativeAutoCompileEnabled(true);
            String cell = "boundStorage/" + boundType + "/" + type;
            pin = lanePin(sd, type, cell);
            firstCall(pin, sd, values, cell);
            DspHandle handle = sd.dsp();
            pin(handle);
            // One compiled island, fed every pair in place: each step is bit-exact with native.
            for (long[] step : sequence) {
                setBound(lo, step[0]); setBound(hi, step[1]);
                try (INDArray expected = reference(x, "EXTERNAL", boundType, step[0], step[1], values)) {
                    exact(expected, sd.output(values, "out").get("out"));
                }
            }
            compiled(handle);
            // A count above the extent is the native guard's error, whatever the storage width.
            setBound(lo, limits[1]); setBound(hi, 0);
            Exception error = assertThrows(Exception.class, () -> sd.output(values, "out"));
            assertTrue(error.toString().contains("lower diagonal count"), error.toString());
            setBound(lo, 0); setBound(hi, limits[1]);
            error = assertThrows(Exception.class, () -> sd.output(values, "out"));
            assertTrue(error.toString().contains("upper diagonal count"), error.toString());
            if (boundType == DataType.UINT64) {
                // 2^64 - 1 saturates to Long.MAX_VALUE and is refused; it is never the -1 "keep all".
                setBound(lo, -1L); setBound(hi, 0);
                error = assertThrows(Exception.class, () -> sd.output(values, "out"));
                assertTrue(error.toString().contains("lower diagonal count " + Long.MAX_VALUE), error.toString());
            }
        } finally {
            if (pin != null) pin.close();
        }
    }

    @ParameterizedTest(name="boundConstant_{0}_{1}") @MethodSource("boundCases")
    void boundConstant(DataType boundType, DataType type) {
        // A constant bound is the same runtime operand: the host guard and the INT32 control carry it.
        boolean negatives = boundLimits(boundType)[0] < 0 && boundType != DataType.UINT64;
        long lower = negatives ? -1 : 2, upper = 1;
        LaneUnderTest.LanePin pin = null;
        try (INDArray x = data(type, "C"); SameDiff sd = SameDiff.create()) {
            Map<String, INDArray> values = new HashMap<>();
            values.put("x", x);
            try (INDArray expected = reference(x, "CONSTANT", boundType, lower, upper, values)) {
                build(sd, type, x.shape(), "CONSTANT", boundType, lower, upper);
                InferenceSession.setDynamicShapePlanEnabled(true);
                sd.setDspAutoCompileEnabled(true); sd.setDspNativeAutoCompileEnabled(true);
                String cell = "boundConstant/" + boundType + "/" + type;
                pin = lanePin(sd, type, cell);
                firstCall(pin, sd, values, cell);
                DspHandle handle = sd.dsp();
                pin(handle);
                for (int run = 0; run < 3; ++run) exact(expected, sd.output(values, "out").get("out"));
                compiled(handle);
            }
        } finally {
            if (pin != null) pin.close();
        }
    }
}
