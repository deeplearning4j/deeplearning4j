/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** A native result alone is insufficient: every nonempty case must have a Vulkan wasCompiled audit. */
class VulkanConstantGenerationParityTest {
    private static final DataType[] DTYPES = {DataType.BOOL, DataType.INT8, DataType.UINT8,
            DataType.INT16, DataType.UINT16, DataType.INT32, DataType.UINT32, DataType.INT64,
            DataType.UINT64, DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
    private static final DataType[] INTS = {DataType.INT8, DataType.UINT8, DataType.INT16,
            DataType.UINT16, DataType.INT32, DataType.UINT32, DataType.INT64, DataType.UINT64};
    interface Graph { SDVariable build(SameDiff sd); }
    static final class Case {
        final String name, op;
        final Graph graph;
        Case(String name, String op, Graph graph) { this.name = name; this.op = op; this.graph = graph; }
        public String toString() { return name; }
    }
    // Typed test ops avoid DynamicCustomOp.builder(raw-string), and allow native's argument-only forms
    // which convenience Java wrappers otherwise rewrite into tensor-input forms.
    abstract static class ContractOp extends DynamicCustomOp {
        final DataType dtype;
        ContractOp(SameDiff sd, DataType dtype, SDVariable... inputs) {
            this(sd, dtype, true, inputs);
        }
        ContractOp(SameDiff sd, DataType dtype, boolean dtypeArgument, SDVariable... inputs) {
            super(null, sd, inputs, false);
            this.dtype = dtype;
            if (dtypeArgument) addDArgument(dtype);
        }
        public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
            return Collections.singletonList(dtype);
        }
    }
    static final class EyeOp extends ContractOp {
        EyeOp(SameDiff sd, DataType dt, long[] args, SDVariable... inputs) {
            super(sd, dt, false, inputs); addIArgument(args); addTArgument(dt.toInt());
        }
        public String opName() { return "eye"; }
    }
    static final class RangeOp extends ContractOp {
        RangeOp(SameDiff sd, DataType dt, long[] ints, double[] floats, SDVariable... inputs) {
            super(sd, dt, inputs); addIArgument(ints); addTArgument(floats);
        }
        public String opName() { return "range"; }
    }
    static final class LinOp extends ContractOp {
        LinOp(SameDiff sd, DataType dt, double a, double b, long n, boolean end) {
            super(sd, dt); addTArgument(a, b); addIArgument(n); addBArgument(end);
        }
        LinOp(SameDiff sd, DataType dt, boolean end, SDVariable... inputs) {
            super(sd, dt, inputs); addBArgument(end);
        }
        public String opName() { return "lin_space"; }
    }
    static final class HotOp extends ContractOp {
        HotOp(SameDiff sd, DataType dt, long[] ints, double[] floats, SDVariable... inputs) {
            super(sd, dt, inputs); addIArgument(ints); addTArgument(floats);
        }
        public String opName() { return "onehot"; }
    }
    static final class MaskOp extends ContractOp {
        MaskOp(SameDiff sd, DataType dt, boolean tensorWidth, SDVariable lengths) {
            super(sd, dt, tensorWidth ? new SDVariable[]{lengths, sd.constant(6L)} : new SDVariable[]{lengths});
            if (!tensorWidth) addIArgument(6L);
        }
        public String opName() { return "sequence_mask"; }
    }
    static final class FillOp extends ContractOp {
        FillOp(SameDiff sd, DataType dt, boolean integer) {
            super(sd, dt, sd.constant(Nd4j.createFromArray(2L, 3L)));
            if (integer) addIArgument(9007199254740993L); else addTArgument(0.25);
        }
        FillOp(SameDiff sd, DataType dt, double value) {
            super(sd, dt, sd.constant(Nd4j.createFromArray(2L, 3L))); addTArgument(value);
        }
        public String opName() { return "fill"; }
    }
    static final class FillAsOp extends ContractOp {
        FillAsOp(SameDiff sd, DataType dt, SDVariable donor) {
            super(sd, dt, false, donor); addTArgument(0.25);
        }
        public String opName() { return "fill_as"; }
    }
    static final class ZeroOp extends ContractOp {
        ZeroOp(SameDiff sd, DataType dt, SDVariable donor) { super(sd, dt, false, donor); }
        public String opName() { return "zeros_as"; }
    }
    static final class OneOp extends ContractOp {
        OneOp(SameDiff sd, DataType dt, SDVariable donor) { super(sd, dt, donor); }
        public String opName() { return "ones_as"; }
    }
    static final class CreateOp extends ContractOp {
        CreateOp(SameDiff sd, DataType dt, boolean boolShape) {
            super(sd, dt, false, sd.constant(boolShape ? Nd4j.createFromArray(true, true)
                    : Nd4j.createFromArray(2L, 3L)));
            addIArgument(99L, dt.toInt()); addBArgument(true);
        }
        public String opName() { return "create"; }
    }
    static final class LimitOp extends ContractOp {
        LimitOp(SameDiff sd, DataType dt, int maximum) {
            super(sd, dt, false); addIArgument(dt.toInt(), maximum);
        }
        public String opName() { return "min_max_datatype"; }
    }
    static final class RankOp extends ContractOp {
        RankOp(SameDiff sd, DataType dt, SDVariable input) { super(sd, dt, input); }
        public String opName() { return "rank"; }
    }
    static final class SizeOp extends ContractOp {
        SizeOp(SameDiff sd, DataType dt, SDVariable input) { super(sd, dt, input); }
        public String opName() { return "size"; }
    }
    static final class SizeAtOp extends ContractOp {
        SizeAtOp(SameDiff sd, DataType dt, SDVariable input) { super(sd, dt, input); addIArgument(-1L); }
        public String opName() { return "size_at"; }
    }
    static final class ShapeOp extends ContractOp {
        ShapeOp(SameDiff sd, DataType dt, SDVariable input) { super(sd, dt, false, input); addIArgument(dt.toInt()); }
        public String opName() { return "shape_of"; }
    }
    // Vulkan-recorder fixtures begin
    static final class RecorderSliceOp extends ContractOp {
        RecorderSliceOp(SameDiff sd, DataType dt, SDVariable input) {
            super(sd, dt, false, input);
            // Native masked start/end with a negative step, not an op-name builder.
            addIArgument(1L, 0L, 1L, 0L, 0L, 0L, 0L, -1L);
        }
        public String opName() { return "strided_slice"; }
    }
    static final class RecorderGatherOp extends ContractOp {
        RecorderGatherOp(SameDiff sd, DataType dt, SDVariable input) {
            super(sd, dt, false, input);
            addIArgument(0L, 2L, 0L, 1L);
            addBArgument(true);
        }
        public String opName() { return "gather"; }
    }
    static final class RecorderPadOp extends ContractOp {
        RecorderPadOp(SameDiff sd, DataType dt, SDVariable input) {
            super(sd, dt, false, input, sd.constant(Nd4j.createFromArray(new long[][]{{2L, 3L}})));
            addIArgument(0L);
            addTArgument(7.0);
        }
        public String opName() { return "pad"; }
    }
    static final class RecorderScatterAddOp extends ContractOp {
        RecorderScatterAddOp(SameDiff sd, DataType dt) {
            super(sd, dt, false, sd.constant(Nd4j.createFromArray(new int[][]{{1, 2}, {3, 4}, {5, 6}}).castTo(dt)),
                    sd.constant(Nd4j.createFromArray(2L, 0L, 2L)),
                    sd.constant(Nd4j.createFromArray(new int[][]{{7, 8}, {9, 10}, {11, 12}}).castTo(dt)));
        }
        public String opName() { return "scatter_add"; }
    }
    static final class RecorderRowsBpOp extends ContractOp {
        RecorderRowsBpOp(SameDiff sd, DataType dt) {
            super(sd, dt, false,
                    sd.constant(Nd4j.createFromArray(new int[][]{{7, 8}, {9, 10}, {11, 12}}).castTo(dt)),
                    sd.constant(Nd4j.createFromArray(2L, 0L, 2L)));
            addIArgument(3L);
        }
        public String opName() { return "get_rows_bp"; }
    }
    static final class RecorderSerialOp extends ContractOp {
        RecorderSerialOp(SameDiff sd, DataType inputType, int m, int k, int n) {
            super(sd, DataType.FLOAT, true,
                    sd.constant(Nd4j.arange(m * k).castTo(inputType).reshape(m, k)),
                    sd.constant(Nd4j.arange(n * k).castTo(inputType).reshape(n, k).transpose()));
            addIArgument(0L, 0L, 0L, 1L);
            addTArgument(1.0, 0.0);
        }
        public String opName() { return "matmul"; }
    }
    // Vulkan-recorder fixtures end
    static SDVariable scalar(SameDiff sd, DataType dt, double value) {
        return sd.constant(Nd4j.scalar(dt, value));
    }
    static SDVariable indices(SameDiff sd, DataType dt) {
        return sd.constant(Nd4j.createFromArray(0, 2, 1, 7).castTo(dt));
    }
    static Stream<Case> cases() {
        List<Case> cases = new ArrayList<>();
        for (DataType dt : DTYPES) {
            cases.add(new Case("create_" + dt, "create", sd -> new CreateOp(sd, dt, false).outputVariable()));
            cases.add(new Case("create_bool_shape_" + dt, "create", sd -> new CreateOp(sd, dt, true).outputVariable()));
            for (int maximum : new int[]{0, 1})
                cases.add(new Case("dtype_limit_" + maximum + "_" + dt, "min_max_datatype", sd ->
                        new LimitOp(sd, dt, maximum).outputVariable()));
            if (dt != DataType.BOOL) {
                cases.add(new Case("rank_" + dt, "rank", sd ->
                        new RankOp(sd, dt, indices(sd, DataType.UINT64)).outputVariable()));
                cases.add(new Case("size_" + dt, "size", sd ->
                        new SizeOp(sd, dt, indices(sd, DataType.UINT64)).outputVariable()));
                cases.add(new Case("size_at_" + dt, "size_at", sd ->
                        new SizeAtOp(sd, dt, indices(sd, DataType.UINT64)).outputVariable()));
            }
            cases.add(new Case("fill_fractional_" + dt, "fill", sd -> new FillOp(sd, dt, false).outputVariable()));
            cases.add(new Case("fill_integer_" + dt, "fill", sd -> new FillOp(sd, dt, true).outputVariable()));
            cases.add(new Case("fill_as_fractional_" + dt, "fill_as", sd ->
                    new FillAsOp(sd, dt, indices(sd, dt)).outputVariable()));
            cases.add(new Case("zeros_like_" + dt, "zeros_as", sd ->
                    new ZeroOp(sd, dt, indices(sd, dt)).outputVariable()));
            cases.add(new Case("ones_like_" + dt, "ones_as", sd ->
                    new OneOp(sd, dt, indices(sd, dt)).outputVariable()));
            cases.add(new Case("eye_square_" + dt, "eye", sd ->
                    new EyeOp(sd, dt, new long[]{3}).outputVariable()));
            cases.add(new Case("eye_empty_" + dt, "eye", sd ->
                    new EyeOp(sd, dt, new long[]{0, 5}).outputVariable()));
            for (long order : new long[]{-99L, -102L}) {
                cases.add(new Case("eye_batch_" + order + "_" + dt, "eye", sd ->
                        new EyeOp(sd, dt, new long[]{order, 3, 5, 2, 2}).outputVariable()));
                cases.add(new Case("eye_tensor_" + order + "_" + dt, "eye", sd ->
                        new EyeOp(sd, dt, new long[0],
                                sd.constant(Nd4j.createFromArray(order, 3L)),
                                sd.constant(Nd4j.createFromArray(5L, 2L))).outputVariable()));
            }
            // Native RANGE/LIN_SPACE/ONEHOT advertise ALL_FLOATS|ALL_INTS, not BOOL outputs.
            if (dt != DataType.BOOL) {
            cases.add(new Case("range_iargs_" + dt, "range", sd ->
                    new RangeOp(sd, dt, new long[]{1, 13, 3}, new double[0]).outputVariable()));
            cases.add(new Case("range_targs_" + dt, "range", sd ->
                    new RangeOp(sd, dt, new long[0], new double[]{0.1, 3.7, 0.3}).outputVariable()));
            cases.add(new Case("range_integer_priority_over_float_" + dt, "range", sd ->
                    new RangeOp(sd, dt, new long[]{1, 13, 3}, new double[]{0.25, 2.75, 0.5}).outputVariable()));
            cases.add(new Case("range_mixed_" + dt, "range", sd ->
                    new RangeOp(sd, dt, new long[0], new double[0], scalar(sd, DataType.INT64, 1),
                            scalar(sd, DataType.DOUBLE, 11), scalar(sd, DataType.DOUBLE, 2.75)).outputVariable()));
            cases.add(new Case("range_empty_" + dt, "range", sd ->
                    new RangeOp(sd, dt, new long[]{4, 4, 1}, new double[0]).outputVariable()));
            cases.add(new Case("lin_empty_" + dt, "lin_space", sd ->
                    new LinOp(sd, dt, 0.25, 0.375, 0, false).outputVariable()));
            cases.add(new Case("lin_argument_step_" + dt, "lin_space", sd ->
                    new LinOp(sd, dt, 0.25, 0.375, 9, false).outputVariable()));
            cases.add(new Case("lin_argument_end_" + dt, "lin_space", sd ->
                    new LinOp(sd, dt, 0.1, 4.9, 17, true).outputVariable()));
            cases.add(new Case("lin_three_input_" + dt, "lin_space", sd ->
                    new LinOp(sd, dt, true, scalar(sd, DataType.DOUBLE, 0.25),
                            scalar(sd, DataType.FLOAT, 4.75), scalar(sd, DataType.INT64, 13)).outputVariable()));
            cases.add(new Case("lin_singleton_" + dt, "lin_space", sd ->
                    new LinOp(sd, dt, 0.25, 4.0, 1, true).outputVariable()));
            if (dt.isFPType()) {
                cases.add(new Case("lin_singleton_negative_zero_" + dt, "lin_space", sd ->
                        new LinOp(sd, dt, -0.0, Double.NaN, 1, true).outputVariable()));
                cases.add(new Case("lin_singleton_ignores_infinite_step_" + dt, "lin_space", sd ->
                        new LinOp(sd, dt, 0.25, Double.POSITIVE_INFINITY, 1, false).outputVariable()));
            }
            for (DataType input : DTYPES) {
                cases.add(new Case("onehot_" + input + "_to_" + dt, "onehot", sd ->
                        new HotOp(sd, dt, new long[]{-1, 4}, new double[]{2.75, 0.25},
                                indices(sd, input)).outputVariable()));
            }
            cases.add(new Case("onehot_tensor_controls_" + dt, "onehot", sd ->
                    new HotOp(sd, dt, new long[]{0}, new double[0], indices(sd, DataType.FLOAT),
                            scalar(sd, DataType.INT64, 4), scalar(sd, DataType.DOUBLE, 2.75),
                            scalar(sd, DataType.FLOAT, 0.25)).outputVariable()));
            }
            for (DataType length : INTS) {
                for (boolean tensorWidth : new boolean[]{false, true}) {
                    cases.add(new Case("sequence_mask_" + length + "_to_" + dt + "_" + tensorWidth,
                            "sequence_mask", sd -> new MaskOp(sd, dt, tensorWidth,
                                    sd.constant(Nd4j.createFromArray(0, 1, 4, 2).castTo(length))).outputVariable()));
                }
            }
            if (dt.isFPType() || dt == DataType.BOOL) {
                cases.add(new Case("fill_nan_" + dt, "fill", sd ->
                        new FillOp(sd, dt, Double.NaN).outputVariable()));
                cases.add(new Case("fill_inf_" + dt, "fill", sd ->
                        new FillOp(sd, dt, Double.POSITIVE_INFINITY).outputVariable()));
            }
            if (dt.isFPType()) {
                cases.add(new Case("onehot_nan_inf_" + dt, "onehot", sd ->
                        new HotOp(sd, dt, new long[]{-1, 4},
                                new double[]{Double.NaN, Double.POSITIVE_INFINITY},
                                indices(sd, DataType.INT64)).outputVariable()));
                cases.add(new Case("lin_nan_inf_" + dt, "lin_space", sd ->
                        new LinOp(sd, dt, Double.POSITIVE_INFINITY, 0.5, 3, false).outputVariable()));
            }
        }
        for (DataType dt : INTS)
            cases.add(new Case("shape_of_" + dt, "shape_of", sd ->
                    new ShapeOp(sd, dt, indices(sd, DataType.UINT64)).outputVariable()));
        cases.add(new Case("rank_string_metadata", "rank", sd -> new RankOp(sd, DataType.INT64,
                sd.constant(Nd4j.create("a", "b"))).outputVariable()));
        cases.add(new Case("size_string_metadata", "size", sd -> new SizeOp(sd, DataType.INT64,
                sd.constant(Nd4j.create("a", "b"))).outputVariable()));
        cases.add(new Case("shape_of_string_metadata", "shape_of", sd -> new ShapeOp(sd, DataType.INT64,
                sd.constant(Nd4j.create("a", "b"))).outputVariable()));
        cases.add(new Case("size_empty_input", "size", sd -> new SizeOp(sd, DataType.INT32,
                sd.constant(Nd4j.create(DataType.DOUBLE, 0))).outputVariable()));
        cases.add(new Case("range_large_integer_exact", "range", sd ->
                new RangeOp(sd, DataType.INT64, new long[]{9007199254740993L, 9007199254741003L, 2},
                        new double[0]).outputVariable()));
        // Vulkan-recorder cases begin
        for (DataType dt : new DataType[]{DataType.INT8, DataType.UINT8,
                DataType.INT16, DataType.UINT16, DataType.INT32, DataType.INT64,
                DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE}) {
            cases.add(new Case("recorder_negative_stride_" + dt, "strided_slice", sd ->
                    new RecorderSliceOp(sd, dt,
                            sd.constant(Nd4j.createFromArray(0, 1, 2, 3, 4, 5).castTo(dt))).outputVariable()));
            cases.add(new Case("recorder_gather_iargs_checked_" + dt, "gather", sd ->
                    new RecorderGatherOp(sd, dt,
                            sd.constant(Nd4j.createFromArray(11, 22, 33).castTo(dt))).outputVariable()));
            cases.add(new Case("recorder_pad_empty_input_" + dt, "pad", sd ->
                    new RecorderPadOp(sd, dt, sd.constant(Nd4j.create(dt, 0))).outputVariable()));
            cases.add(new Case("recorder_scatter_duplicate_rows_" + dt, "scatter_add", sd ->
                    new RecorderScatterAddOp(sd, dt).outputVariable()));
            if (dt.isFPType()) {
                cases.add(new Case("recorder_zero_seed_scatter_" + dt, "get_rows_bp", sd ->
                        new RecorderRowsBpOp(sd, dt).outputVariable()));
            }
        }
        for (DataType dt : new DataType[]{DataType.HALF, DataType.BFLOAT16, DataType.FLOAT}) {
            for (int m : new int[]{1, 5}) {
                for (int k : new int[]{33, 65}) {
                    cases.add(new Case("recorder_serial_tile_tail_" + dt + "_" + m + "_" + k, "matmul", sd ->
                            new RecorderSerialOp(sd, dt, m, k, 129).outputVariable()));
                }
            }
        }
        // Vulkan-recorder cases end
        return cases.stream();
    }
    static void build(SameDiff sd, Graph graph) {
        sd.updateVariableNameAndReference(graph.build(sd), "out");
        sd.setOutputs("out");
    }
    static byte[] raw(INDArray x) {
        if (x.isEmpty()) return new byte[0];
        try (INDArray dense = x.dup('c')) {
            return dense.data().asBytes();
        }
    }
    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void nativeParityAndCompiledReplay(Case c) {
        LaneUnderTest.VULKAN.requireRunnable();
        boolean previous = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        boolean previousHelpers = env.helpersAllowed();
        Map<String, INDArray> empty = Collections.emptyMap();
        INDArray expected = null;
        try {
            env.allowHelpers(false);
            InferenceSession.setDynamicShapePlanEnabled(false);
            try (SameDiff nativeGraph = SameDiff.create()) {
                build(nativeGraph, c.graph);
                INDArray nativeOutput = nativeGraph.output(empty, "out").get("out");
                expected = nativeOutput.dup(nativeOutput.ordering());
            }
            InferenceSession.setDynamicShapePlanEnabled(true);
            try (DspDiagnostics.Scope diagScope = DspDiagnostics.scope(DspDiagnostics.GRAPH_REPLAY);
                 SameDiff sd = SameDiff.create()) {
                DspDiagnostics.clear();
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                build(sd, c.graph);
                for (int invocation = 0; invocation < 4; invocation++) {
                    INDArray actual = sd.output(empty, "out").get("out");
                    assertEquals(expected.dataType(), actual.dataType(), c.name);
                    assertArrayEquals(expected.shape(), actual.shape(), c.name);
                    assertEquals(expected.ordering(), actual.ordering(), c.name + " order");
                    assertArrayEquals(raw(expected), raw(actual), c.name + " invocation=" + invocation);
                }
                if (!expected.isEmpty()) {
                    INDArray compiled = DspPlanCompilation.executeUntilLaneExecuted(sd.dsp(),
                            () -> sd.output(empty, "out").get("out"), c.name);
                    assertArrayEquals(raw(expected), raw(compiled), c.name + " compiled result");
                    LaneUnderTest.VULKAN.assertEmittedInLane(sd.dsp(), c.op, DspDiagnostics.getJsonReport(), c.name);
                }
                // Empty extents require a compiled Vulkan no-op contract too;
                // native-only execution must not silently satisfy this suite.
                boolean wasCompiled = false;
                for (int i = 0; i < sd.dsp().numSegments(); i++) {
                    String audit = sd.dsp().segmentCompilationAudit(i);
                    boolean opCompiled = audit != null
                            && audit.contains("\"opName\":\"" + c.op + "\",\"wasCompiled\":true");
                    boolean opVulkanViewAlias = audit != null
                            && audit.contains("\"opName\":\"" + c.op + "\"")
                            && audit.contains("\"isNativeHandled\":true")
                            && audit.contains("metadata alias; no emitted device dispatch")
                            && "Vulkan".equals(sd.dsp().segmentCompiledBackend(i));
                    wasCompiled |= opCompiled || opVulkanViewAlias;
                }
                assertTrue(wasCompiled, c.name + ": native-only execution is not Vulkan parity");
            }
        } finally {
            if (expected != null) expected.close();
            env.allowHelpers(previousHelpers);
            InferenceSession.setDynamicShapePlanEnabled(previous);
        }
    }
}
