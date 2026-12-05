/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.Roll;
import org.nd4j.linalg.api.ops.impl.transforms.Pad;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Reverse;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.nd4j.enums.PartitionMode;
import org.nd4j.linalg.api.ops.impl.shape.Gather;
import org.nd4j.linalg.api.ops.impl.shape.GatherNd;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.EmbeddingLookup;

/**
 * NVRTC/PTX structural parity for the data-movement families: PERMUTE (single-input form),
 * CONCAT (fixed-axis form), TILE (single-input form), REVERSE (static-iArg and dynamic-axis-tensor
 * forms), ROLL (1/2/3-input arities), PAD (CONSTANT boundary) and FILL (baked-constant form), plus
 * GATHER / GATHER_ND / EMBEDDING_LOOKUP and the narrow-integer MAP and SCATTER_ADD programs. Every
 * one of these moves or wraps storage without floating-point rounding, so parity against native
 * eager execution is required to be bit-exact, never tolerance-based.
 *
 * <p>Each test forces a CUDA JIT backend via {@code SameDiff.setGraphExecutionMode(...)}
 * (NVRTC_JIT / PTX_JIT) and holds every call, before and after the plan seal, to native bit for
 * bit. Which lane runs each slot is the central KernelSpec dispatcher's decision, read back from
 * the registry's live coverage verdict ({@link LaneUnderTest#coverageVerdict}): an EMIT row must
 * run in the lane's compiled body, a DECLINE row must run native
 * ({@link LaneUnderTest#assertCoverageVerdict}). The test never names the path an op takes.
 */
class JitStructuralLaneParityTest {
    private static final int ROWS = 4;
    private static final int COLS = 6;
    /** Calls after the first (warm-up and seal) call; each runs on the frozen plan. */
    private static final int POST_FREEZE_CALLS = 3;

    enum LayoutOp { PERMUTE, CONCAT, TILE, REVERSE_STATIC, REVERSE_DYNAMIC, ROLL1, ROLL2, ROLL3, PAD, FILL }

    static Stream<Arguments> cases() {
        List<Arguments> result = new ArrayList<>();
        DataType[] types = {DataType.FLOAT, DataType.HALF, DataType.BOOL, DataType.INT64};
        for (LaneUnderTest lane : new LaneUnderTest[]{LaneUnderTest.NVRTC, LaneUnderTest.PTX}) {
            for (DataType dtype : types) {
                for (LayoutOp op : LayoutOp.values()) {
                    result.add(Arguments.of(lane, dtype, op));
                }
            }
        }
        return result.stream();
    }

    private static SameDiff buildGraph(DataType dtype, LayoutOp op) {
        SameDiff sd = SameDiff.create();
        SDVariable out;
        switch (op) {
            case PERMUTE: {
                SDVariable x = sd.placeHolder("x", dtype, ROWS, COLS);
                out = sd.permute(x, 1, 0);
                break;
            }
            case CONCAT: {
                SDVariable x = sd.placeHolder("x", dtype, ROWS, COLS);
                SDVariable y = sd.placeHolder("y", dtype, ROWS, COLS);
                out = sd.concat(0, x, y);
                break;
            }
            case TILE: {
                SDVariable x = sd.placeHolder("x", dtype, ROWS, COLS);
                out = sd.tile(x, 2, 1);
                break;
            }
            case REVERSE_STATIC: {
                SDVariable x = sd.placeHolder("x", dtype, ROWS, COLS);
                out = new Reverse(sd, x, 0L).outputVariable();
                break;
            }
            case REVERSE_DYNAMIC: {
                SDVariable x = sd.placeHolder("x", dtype, ROWS, COLS);
                SDVariable axis = sd.constant(Nd4j.createFromArray(0L));
                out = new Reverse(sd, x, axis).outputVariable();
                break;
            }
            case ROLL1: {
                SDVariable x = sd.placeHolder("x", dtype, ROWS, COLS);
                out = new Roll(sd, x, 2).outputVariable();
                break;
            }
            case ROLL2: {
                SDVariable x = sd.placeHolder("x", dtype, ROWS, COLS);
                SDVariable shift = sd.constant(Nd4j.createFromArray(2L));
                out = new Roll(sd, x, shift).outputVariable();
                break;
            }
            case ROLL3: {
                SDVariable x = sd.placeHolder("x", dtype, ROWS, COLS);
                SDVariable shift = sd.constant(Nd4j.createFromArray(2L));
                SDVariable axes = sd.constant(Nd4j.createFromArray(0L));
                out = new Roll(sd, x, shift, axes).outputVariable();
                break;
            }
            case PAD: {
                SDVariable x = sd.placeHolder("x", dtype, ROWS, COLS);
                SDVariable pads = sd.constant(Nd4j.createFromArray(new long[][]{{1, 1}, {1, 1}}));
                out = new Pad(sd, x, pads, Pad.Mode.CONSTANT, 3.0).outputVariable();
                break;
            }
            case FILL: {
                SDVariable shape = sd.constant(Nd4j.createFromArray((long) ROWS, (long) COLS));
                out = sd.fill(shape, dtype, 5.0);
                break;
            }
            default:
                throw new IllegalStateException("Unhandled LayoutOp " + op);
        }
        sd.updateVariableNameAndReference(out, "out");
        sd.setOutputs("out");
        return sd;
    }

    private static Map<String, INDArray> feeds(DataType dtype, LayoutOp op) {
        Map<String, INDArray> feed = new HashMap<>();
        // FILL's graph (buildGraph above) bakes its shape as a constant and never
        // placeholders "x" at all -- feeding one anyway makes BatchOutputConfig.input()
        // throw "Variable x does not exist in this SameDiff graph" (sd.getVariable("x")
        // is null), a misleading NullPointerException that has nothing to do with the
        // lane under test.
        if (op != LayoutOp.FILL) feed.put("x", operand(dtype, 0));
        if (op == LayoutOp.CONCAT) feed.put("y", operand(dtype, 11));
        return feed;
    }

    private static INDArray operand(DataType dtype, long seed) {
        INDArray x = Nd4j.create(dtype, ROWS, COLS);
        for (int r = 0; r < ROWS; r++) {
            for (int c = 0; c < COLS; c++) {
                long v = (r * COLS + c + seed) % 7;
                x.putScalar(new long[]{r, c}, dtype == DataType.BOOL ? (v % 2) : v);
            }
        }
        return x;
    }

    /**
     * Holds the executed plan to the central registry's verdict for {@code opName}'s row at
     * {@code dtype}: EMIT runs in the lane's compiled body, SUPPLY runs native inside the lane's
     * plan, DECLINE is not compiled by the lane.
     */
    private static void assertCentralVerdict(LaneUnderTest lane, DspHandle handle, String opName, DataType dtype,
                                             String context) {
        String verdict = lane.coverageVerdict(opName, dtype);
        lane.assertCoverageVerdict(handle, opName, verdict, null, new ArrayList<>(), DspDiagnostics.getJsonReport(),
                lane.coverageContext(context, opName, dtype, verdict));
    }

    /** Runs the graph eagerly (no DSP plan) as the native reference, and returns the real
     *  producing op's name read from the graph itself -- never a hand-guessed literal. */
    private static Object[] nativeReference(DataType dtype, LayoutOp op) {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = buildGraph(dtype, op)) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            INDArray expected = reference.output(feeds(dtype, op), "out").get("out").dup();
            String opName = reference.getVariableOutputOp("out").opName();
            return new Object[]{expected, opName};
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @ParameterizedTest(name = "{0}-{2}-{1}")
    @MethodSource("cases")
    void jitLayoutLaneIsExact(LaneUnderTest lane, DataType dtype, LayoutOp op) {
        lane.requireRunnable();
        Object[] reference = nativeReference(dtype, op);
        INDArray expected = (INDArray) reference[0];
        String opName = (String) reference[1];

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = buildGraph(dtype, op);
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> feed = feeds(dtype, op);
            INDArray actual = sd.output(feed, "out").get("out");
            String context = lane + ":" + op + ":" + dtype;
            assertEquals(expected.dataType(), actual.dataType(), context);
            assertArrayEquals(expected.shape(), actual.shape(), context);
            try (INDArray ec = expected.dup('c'); INDArray ac = actual.dup('c')) {
                assertArrayEquals(ec.data().asBytes(), ac.data().asBytes(), context + ": raw storage bits");
            }

            // The first call warms the plan up and seals it; every post-freeze call must match
            // eager bit for bit before the plan is held to the registry's verdict.
            for (int i = 0; i < POST_FREEZE_CALLS; i++) {
                INDArray replayed = sd.output(feed, "out").get("out");
                try (INDArray ec = expected.dup('c'); INDArray ac = replayed.dup('c')) {
                    assertArrayEquals(ec.data().asBytes(), ac.data().asBytes(), context + ": replay iteration " + i);
                }
            }
            assertCentralVerdict(lane, sd.dsp(), opName, dtype, context);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ------------------------------------------------------------------
    // The GATHER family (gather, gather_nd, embedding_lookup): a TAKE through an index operand.
    // Every storage type must match native bit for bit on both NVRTC and PTX whichever way the
    // central dispatcher routes the row; an admitted row must build, never decline after
    // admission.
    // ------------------------------------------------------------------

    enum GatherOp { GATHER, GATHER_ND, EMBEDDING_LOOKUP }

    private static final long GATHER_ROWS = 6, GATHER_COLS = 4;

    static Stream<Arguments> gatherCases() {
        List<Arguments> result = new ArrayList<>();
        DataType[] types = {DataType.FLOAT, DataType.DOUBLE, DataType.INT32, DataType.INT64,
                DataType.BOOL, DataType.HALF, DataType.INT8, DataType.UINT8, DataType.INT16,
                DataType.UINT16};
        for (LaneUnderTest lane : new LaneUnderTest[]{LaneUnderTest.NVRTC, LaneUnderTest.PTX}) {
            for (DataType dtype : types) {
                for (GatherOp op : GatherOp.values()) {
                    result.add(Arguments.of(lane, dtype, op));
                }
            }
        }
        return result.stream();
    }

    private static SameDiff buildGatherGraph(DataType dtype, GatherOp op) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, GATHER_ROWS, GATHER_COLS);
        switch (op) {
            case GATHER: {
                SDVariable idx = sd.constant(Nd4j.createFromArray(new int[]{0, 2, 5}).castTo(DataType.INT32));
                Gather gatherOp = new Gather(sd, x, idx, 0, false);
                sd.updateVariableNameAndReference(gatherOp.outputVariable(), "out");
                break;
            }
            case GATHER_ND: {
                SDVariable idx = sd.constant(
                        Nd4j.createFromArray(new int[][]{{0}, {2}, {5}}).castTo(DataType.INT32));
                GatherNd gatherNdOp = new GatherNd(sd, x, idx);
                sd.updateVariableNameAndReference(gatherNdOp.outputVariable(), "out");
                break;
            }
            case EMBEDDING_LOOKUP: {
                SDVariable idx = sd.constant(
                        Nd4j.createFromArray(new int[]{0, 2, 5, 3}).castTo(DataType.INT32));
                EmbeddingLookup lookupOp = new EmbeddingLookup(sd, x, idx, PartitionMode.MOD);
                sd.updateVariableNameAndReference(lookupOp.outputVariable(), "out");
                break;
            }
            default:
                throw new IllegalStateException("Unhandled GatherOp " + op);
        }
        sd.setOutputs("out");
        return sd;
    }

    private static Map<String, INDArray> gatherFeeds(DataType dtype) {
        INDArray x = Nd4j.create(dtype, GATHER_ROWS, GATHER_COLS);
        for (int r = 0; r < GATHER_ROWS; r++) {
            for (int c = 0; c < GATHER_COLS; c++) {
                long v = (r * GATHER_COLS + c) % 7;
                x.putScalar(new long[]{r, c}, dtype == DataType.BOOL ? (v % 2) : v);
            }
        }
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("x", x);
        return feed;
    }

    private static Object[] gatherNativeReference(DataType dtype, GatherOp op) {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = buildGatherGraph(dtype, op)) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            INDArray expected = reference.output(gatherFeeds(dtype), "out").get("out").dup();
            String opName = reference.getVariableOutputOp("out").opName();
            return new Object[]{expected, opName};
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @ParameterizedTest(name = "{0}-{2}-{1}")
    @MethodSource("gatherCases")
    void jitGatherLaneIsExact(LaneUnderTest lane, DataType dtype, GatherOp op) {
        lane.requireRunnable();
        Object[] reference = gatherNativeReference(dtype, op);
        INDArray expected = (INDArray) reference[0];
        String opName = (String) reference[1];

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = buildGatherGraph(dtype, op);
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            Map<String, INDArray> feed = gatherFeeds(dtype);
            INDArray actual = sd.output(feed, "out").get("out");
            String context = lane + ":" + op + ":" + dtype;
            assertEquals(expected.dataType(), actual.dataType(), context);
            assertArrayEquals(expected.shape(), actual.shape(), context);
            try (INDArray ec = expected.dup('c'); INDArray ac = actual.dup('c')) {
                assertArrayEquals(ec.data().asBytes(), ac.data().asBytes(), context + ": raw storage bits");
            }

            for (int i = 0; i < POST_FREEZE_CALLS; i++) {
                INDArray replayed = sd.output(feed, "out").get("out");
                try (INDArray ec = expected.dup('c'); INDArray ac = replayed.dup('c')) {
                    assertArrayEquals(ec.data().asBytes(), ac.data().asBytes(), context + ": replay iteration " + i);
                }
            }
            assertCentralVerdict(lane, sd.dsp(), opName, dtype, context);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ------------------------------------------------------------------
    // Narrow integers (INT8/UINT8/INT16/UINT16). NVRTC computes them as int8_t/uint8_t/int16_t/
    // uint16_t (NvrtcKernelExprLane.h's INTEGRAL compute); PTX computes them in the 16-bit
    // register container PtxKernelExprLane.h promotes INT8/UINT8 into, with the true
    // 1-byte/2-byte ld.global/st.global width and post-op re-sign/zero-extension. This drives
    // values across the true 8/16-bit boundary -- a MAP add and a duplicate-group SCATTER_ADD
    // fold that both wrap (e.g. INT8 100+100 must read back as -56, UINT8 250+10 as 4), plus a
    // MAP bitwise AND and a comparison that exercise sign/zero-extension on the wrapped result --
    // comparing raw storage bits to the native (DSP-disabled) reference on every call, then
    // holding every op to the central registry's verdict on the forced lane (including Vulkan,
    // when LaneUnderTest.VULKAN.available() is true for the active backend): an admitted op runs
    // in the lane, never silently re-routed to native after admission.
    // ------------------------------------------------------------------

    private static final long NARROW_ROWS = 3, NARROW_COLS = 3, NARROW_REF_LEN = 4;

    static Stream<Arguments> narrowIntCases() {
        List<Arguments> result = new ArrayList<>();
        DataType[] types = {DataType.INT8, DataType.UINT8, DataType.INT16, DataType.UINT16};
        for (LaneUnderTest lane : new LaneUnderTest[]{LaneUnderTest.NVRTC, LaneUnderTest.PTX, LaneUnderTest.VULKAN}) {
            for (DataType dtype : types) {
                result.add(Arguments.of(lane, dtype));
            }
        }
        return result.stream();
    }

    // x (seed) + y (addend) must overflow the dtype's TRUE width -- not just the 16-bit PTX
    // register container every narrow int computes in -- so a lane that forgets to re-extend
    // after the raw container add reads back the wrong sign.
    private static long narrowIntSeed(DataType dtype) {
        switch (dtype) {
            case BYTE: return 100;      // 100 + 100 = 200 -> int8 wraps to -56
            case UBYTE: return 250;     // 250 + 10 = 260 -> uint8 wraps to 4
            case SHORT: return 30000;   // 30000 + 30000 = 60000 -> int16 wraps to -5536
            case UINT16: return 65000;  // 65000 + 1000 = 66000 -> uint16 wraps to 464
            default: throw new IllegalStateException("not a narrow-int dtype: " + dtype);
        }
    }

    private static long narrowIntAddend(DataType dtype) {
        switch (dtype) {
            case BYTE: return 100;
            case UBYTE: return 10;
            case SHORT: return 30000;
            case UINT16: return 1000;
            default: throw new IllegalStateException("not a narrow-int dtype: " + dtype);
        }
    }

    private static INDArray narrowIntFilled(DataType dtype, long value, long... shape) {
        INDArray arr = Nd4j.create(dtype, shape);
        arr.assign((double) value);
        return arr;
    }

    private static SameDiff buildNarrowIntGraph(DataType dtype) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, NARROW_ROWS, NARROW_COLS);
        SDVariable y = sd.placeHolder("y", dtype, NARROW_ROWS, NARROW_COLS);
        SDVariable sum = x.add("sumOut", y);
        sd.bitwise().and("maskedOut", sum, x);
        sd.gt("cmpOut", sum, y);

        SDVariable ref = sd.placeHolder("ref", dtype, NARROW_REF_LEN);
        SDVariable updates = sd.placeHolder("upd", dtype, NARROW_REF_LEN);
        // Index 1 is targeted twice: the duplicate-group fold (ScatterUpdateTemplates.h's
        // applyScatterFold, AggregateType<Y> == Y for every narrow int -- op_types.h has no
        // narrower-than-Y specialization for int8_t/uint8_t/int16_t/uint16_t) must accumulate
        // both updates in storage precision before the single truncating store.
        SDVariable idx = sd.constant(Nd4j.createFromArray(new int[]{0, 1, 1, 3}).castTo(DataType.INT32));
        sd.scatterAdd("scatterOut", ref, idx, updates);
        return sd;
    }

    private static Map<String, INDArray> narrowIntFeeds(DataType dtype) {
        long seed = narrowIntSeed(dtype);
        long addend = narrowIntAddend(dtype);
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("x", narrowIntFilled(dtype, seed, NARROW_ROWS, NARROW_COLS));
        feed.put("y", narrowIntFilled(dtype, addend, NARROW_ROWS, NARROW_COLS));
        feed.put("ref", narrowIntFilled(dtype, addend, NARROW_REF_LEN));
        feed.put("upd", narrowIntFilled(dtype, seed, NARROW_REF_LEN));
        return feed;
    }

    private static final String[] NARROW_INT_OUTPUTS = {"sumOut", "maskedOut", "cmpOut", "scatterOut"};

    @ParameterizedTest(name = "{0}-{1}")
    @MethodSource("narrowIntCases")
    void jitNarrowIntLaneIsExact(LaneUnderTest lane, DataType dtype) {
        lane.requireRunnable();
        Map<String, INDArray> feed = narrowIntFeeds(dtype);

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Map<String, INDArray> expected;
        Map<String, String> opNames = new HashMap<>();
        try (SameDiff reference = buildNarrowIntGraph(dtype)) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            expected = reference.output(feed, NARROW_INT_OUTPUTS);
            for (String out : NARROW_INT_OUTPUTS) {
                expected.put(out, expected.get(out).dup('c'));
                opNames.put(out, reference.getVariableOutputOp(out).opName());
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }

        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = buildNarrowIntGraph(dtype);
             DspDiagnostics.Scope diagnostics = DspDiagnostics.scope(
                     DspDiagnostics.COMPILE | DspDiagnostics.BACKEND | DspDiagnostics.JIT)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            sd.setGraphExecutionMode(lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            // The first call warms up and seals; each later call runs after the freeze.
            for (int call = 0; call <= POST_FREEZE_CALLS; call++) {
                Map<String, INDArray> actual = sd.output(feed, NARROW_INT_OUTPUTS);
                for (String out : NARROW_INT_OUTPUTS) {
                    String context = lane + ":" + dtype + ":" + out + ": call " + call;
                    INDArray e = expected.get(out), a = actual.get(out);
                    assertEquals(e.dataType(), a.dataType(), context);
                    assertArrayEquals(e.shape(), a.shape(), context);
                    try (INDArray ec = e.dup('c'); INDArray ac = a.dup('c')) {
                        assertArrayEquals(ec.data().asBytes(), ac.data().asBytes(), context + ": raw storage bits");
                    }
                }
            }
            DspHandle handle = sd.dsp();
            for (String out : NARROW_INT_OUTPUTS) {
                assertCentralVerdict(lane, handle, opNames.get(out), dtype, lane + ":" + dtype + ":" + out);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }
}
