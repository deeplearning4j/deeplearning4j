/*
 * Copyright (c) 2026 Eclipse Foundation
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Raw storage parity with helpers-off native, including ties, NaNs and wide integers. */
@Tag("dsp")
class MlirCpuOrderParityTest {
    private static final String MLIR = "MLIR CPU JIT";
    private static final ObjectMapper JSON = new ObjectMapper();
    private static final DataType[] TYPES = {DataType.BOOL, DataType.BYTE, DataType.UBYTE,
            DataType.SHORT, DataType.UINT16, DataType.INT, DataType.UINT32, DataType.LONG,
            DataType.UINT64, DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
    private static final String[] SORTS = {"legacy_sort", "legacy_sort_tad", "legacy_sort_by_key",
            "legacy_sort_tad_by_key", "legacy_sort_by_value", "legacy_sort_tad_by_value"};

    static final class OrderCase {
        final String op;
        final DataType type, pairType;
        final int layout, k;
        final boolean flag, wiredK;
        OrderCase(String op, DataType type, DataType pairType, int layout, int k, boolean flag, boolean wiredK) {
            this.op = op; this.type = type; this.pairType = pairType; this.layout = layout;
            this.k = k; this.flag = flag; this.wiredK = wiredK;
        }
        boolean pair() { return op.contains("by_"); }
        boolean membership() { return op.equals("in_top_k"); }
        boolean top() { return op.equals("top_k"); }
        long[] shape() { return layout == 3 ? new long[]{2, 2, 9} : new long[]{4, 9}; }
        @Override public String toString() {
            return op + "/" + type + "/" + pairType + "/layout=" + layout + "/k=" + k
                    + "/flag=" + flag + "/wiredK=" + wiredK;
        }
    }

    static Stream<OrderCase> cases() {
        List<OrderCase> result = new ArrayList<>();
        for (int d = 0; d < TYPES.length; ++d) {
            for (int layout = 0; layout < 4; ++layout) {
                for (String op : SORTS) for (boolean descending : new boolean[]{false, true})
                    result.add(new OrderCase(op, TYPES[d], TYPES[(d + 3) % TYPES.length], layout, 0, descending, false));
                for (int k : new int[]{1, 3, 9}) for (boolean sorted : new boolean[]{false, true})
                    result.add(new OrderCase("top_k", TYPES[d], DataType.LONG, layout, k, sorted, k == 3));
            }
        }
        for (DataType type : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE})
            for (DataType targets : new DataType[]{DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16,
                    DataType.INT, DataType.UINT32, DataType.LONG, DataType.UINT64})
                for (int layout = 0; layout < 3; ++layout) for (int k : new int[]{0, 3, 12})
                    result.add(new OrderCase("in_top_k", type, targets, layout, k, true, false));
        return result.stream();
    }

    // Typed op wrapper, not a raw-string DynamicCustomOp builder. Native rows own the shape rules.
    static final class OrderOp extends DynamicCustomOp {
        private final OrderCase c;
        OrderOp(SameDiff sd, OrderCase c, SDVariable... operands) {
            super(c.op, sd, operands, false);
            this.c = c;
            if (c.top()) {
                if (!c.wiredK) addIArgument(c.k);
                addBArgument(c.flag);
            } else if (c.membership()) addIArgument(c.k);
            else {
                addBArgument(c.flag);
                if (c.op.contains("_tad")) {
                    if (c.layout == 3) addIArgument(0, 2);
                    else addIArgument(c.layout == 1 ? 0 : 1);
                }
            }
        }
        @Override public String opName() { return c.op; }
        @Override public List<DataType> calculateOutputDataTypes(List<DataType> types) {
            if (c.top()) return Arrays.asList(types.get(0), DataType.LONG);
            if (c.membership()) return Arrays.asList(DataType.BOOL);
            return c.pair() ? Arrays.asList(types.get(0), types.get(1)) : Arrays.asList(types.get(0));
        }
    }

    private static String[] graph(SameDiff sd, OrderCase c) {
        SDVariable x = sd.placeHolder("x", c.type, c.shape());
        List<SDVariable> operands = new ArrayList<>();
        operands.add(x);
        if (c.pair()) operands.add(sd.placeHolder("y", c.pairType, c.shape()));
        if (c.membership()) operands.add(sd.placeHolder("y", c.pairType, 4));
        if (c.top() && c.wiredK) operands.add(sd.constant("k", Nd4j.scalar(DataType.INT, c.k)));
        SDVariable[] outputs = new OrderOp(sd, c, operands.toArray(new SDVariable[0])).outputVariables();
        String[] names = new String[outputs.length];
        for (int i = 0; i < names.length; ++i) names[i] = sd.updateVariableNameAndReference(outputs[i], "out" + i).name();
        sd.setOutputs(names);
        return names;
    }

    private static INDArray operand(DataType type, int layout, int iteration, boolean payload) {
        // Duplicate keys, NaN payloads, signed zero and extreme values; no floating conversion of integer keys.
        long[] ints = new long[36];
        float[] floats = new float[36];
        double[] doubles = new double[36];
        long[] edge = {Long.MIN_VALUE, Long.MAX_VALUE, 9007199254740993L, 9007199254740992L,
                -1L, 0L, 1L, 5L, 5L};
        float[] fe = {Float.intBitsToFloat(0x7fc00123), Float.NEGATIVE_INFINITY, -0.0f, 0.0f,
                Float.POSITIVE_INFINITY, 5.0f, 5.0f, -4.0f, Float.intBitsToFloat(0xffc00456)};
        double[] de = {Double.longBitsToDouble(0x7ff8000000000123L), Double.NEGATIVE_INFINITY, -0.0, 0.0,
                Double.POSITIVE_INFINITY, 5.0, 5.0, -4.0, Double.longBitsToDouble(0xfff8000000000456L)};
        for (int i = 0; i < 36; ++i) {
            int j = (i * 5 + iteration) % edge.length;
            ints[i] = payload ? i + 100 * iteration : edge[j];
            floats[i] = payload ? i + 100 * iteration : fe[j];
            doubles[i] = payload ? i + 100 * iteration : de[j];
        }
        INDArray dense = type == DataType.DOUBLE ? Nd4j.createFromArray(doubles)
                : type.isFPType() ? Nd4j.createFromArray(floats).castTo(type)
                : Nd4j.createFromArray(ints).castTo(type);
        dense = dense.reshape('c', 4, 9);
        if (layout == 0) return dense;
        if (layout == 1) return dense.dup('f');
        if (layout == 3) {
            INDArray parent3d = Nd4j.create(type, 3, 4, 19);
            INDArray view3d = parent3d.get(NDArrayIndex.interval(1, 3), NDArrayIndex.interval(1, 3),
                    NDArrayIndex.interval(1, 2, 19));
            view3d.assign(dense.reshape('c', 2, 2, 9));
            return view3d;
        }
        INDArray parent = Nd4j.create(type, 6, 21);
        INDArray view = parent.get(NDArrayIndex.interval(1, 5), NDArrayIndex.interval(1, 2, 19));
        view.assign(dense);
        return view;
    }

    private static Map<String, INDArray> inputs(OrderCase c, int iteration) {
        Map<String, INDArray> result = new LinkedHashMap<>();
        result.put("x", operand(c.type, c.layout, iteration, c.op.contains("by_value")));
        if (c.pair()) result.put("y", operand(c.pairType, c.layout == 3 ? 3 : (c.layout + 1) % 3, iteration,
                !c.op.contains("by_value")));
        if (c.membership()) result.put("y", Nd4j.createFromArray(new long[]{0, 4, -1, 12}).castTo(c.pairType));
        return result;
    }

    private static byte[] bits(INDArray a) {
        if (a.length() == 0) return new byte[0];
        return a.dup('c').data().asBytes();
    }
    private static List<INDArray> eager(OrderCase c, Map<String, INDArray> in) {
        final boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        Environment environment = Nd4j.getEnvironment();
        boolean helpers = environment.helpersAllowed();
        environment.allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            String[] names = graph(sd, c);
            Map<String, INDArray> values = sd.output(in, names);
            List<INDArray> result = new ArrayList<>();
            for (String name : names) result.add(values.get(name).dup('c'));
            return result;
        } finally {
            environment.allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    private static void assertOwned(OrderCase c, DspHandle handle) throws Exception {
        int owned = 0;
        for (int i = 0; i < handle.numSegments(); ++i) {
            JsonNode audit = JSON.readTree(handle.segmentCompilationAudit(i));
            JsonNode entries = audit.isArray() ? audit : audit.path("operations");
            for (JsonNode entry : entries) if (c.op.equals(entry.path("opName").asText())) {
                assertTrue(handle.segmentCompiledBackend(i).contains(MLIR), c + ": wrong backend " + audit);
                assertTrue(entry.path("wasCompiled").asBoolean(), c + ": ORDER was not emitted " + audit);
                assertTrue(!entry.path("isNativeHandled").asBoolean(), c + ": native supply hidden in MLIR " + audit);
                ++owned;
            }
        }
        assertEquals(1, owned, c + ": ORDER needs exactly one MLIR audit owner");
        assertEquals(0, handle.lastExecSegmentsFailed(), c + ": compiled segment failed");
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void orderIsNativeBitExact(OrderCase c) throws Exception {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            String[] names = graph(sd, c);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            Map<String, INDArray> first = inputs(c, 0);
            sd.output(first, names);
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, c.toString());
            DspPlanCompilation.requireSegmentBackend(handle, MLIR);
            boolean fOrderSingleSort = c.op.equals("legacy_sort") && c.layout == 1;
            if (fOrderSingleSort) {
                for (int i = 0; i < handle.numSegments(); ++i) {
                    final int seg = i;
                    IllegalStateException ex = assertThrows(IllegalStateException.class,
                            () -> BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), seg, MLIR),
                            c + ": F-ordered multi-axis single-operand sort must be declined by MLIR CPU JIT");
                    assertTrue(String.valueOf(ex.getMessage()).contains("walks an F-ordered line in memory order"),
                            c + ": unexpected decline reason: " + ex.getMessage());
                }
                return;
            }
            for (int i = 0; i < handle.numSegments(); ++i) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR);
                handle.invalidateSegmentCache(i);
            }
            DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(first, names).get(names[0]), c + ": compile ORDER");
            for (int iteration = 0; iteration < 3; ++iteration) {
                Map<String, INDArray> in = inputs(c, iteration);
                List<INDArray> reference = eager(c, in);
                Map<String, INDArray> actual = sd.output(in, names);
                for (int o = 0; o < names.length; ++o) {
                    assertEquals(reference.get(o).dataType(), actual.get(names[o]).dataType(), c + ": dtype");
                    assertArrayEquals(reference.get(o).shape(), actual.get(names[o]).shape(), c + ": shape");
                    assertArrayEquals(bits(reference.get(o)), bits(actual.get(names[o])),
                            c + ": output " + o + ", iteration " + iteration);
                }
                assertOwned(c, handle);
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }
}
