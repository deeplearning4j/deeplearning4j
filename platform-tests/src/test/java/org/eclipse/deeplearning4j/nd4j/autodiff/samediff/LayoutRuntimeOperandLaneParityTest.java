/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.enums.Mode;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.custom.Roll;
import org.nd4j.linalg.api.ops.impl.transforms.Pad;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Runtime controls must be device data, not shape-keyed captured constants.
 * The 13 types below are exactly native SD_COMMON_TYPES (FP8 is not instantiated
 * by these native helpers). No tolerance is permitted for storage movement.
 */
@Tag("dsp")
public class LayoutRuntimeOperandLaneParityTest {
    static Stream<DataType> types() {
        return Stream.of(DataType.BOOL, DataType.BYTE, DataType.UBYTE, DataType.SHORT,
                DataType.UINT16, DataType.INT, DataType.UINT32, DataType.LONG,
                DataType.UINT64, DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE);
    }

    @ParameterizedTest(name="runtime-layout-{0}")
    @MethodSource("types")
    void runtimeOperandsAndReplay(DataType dtype) {
        for (DataType indexType : Arrays.asList(DataType.INT, DataType.LONG)) {
            for (char order : new char[]{'c', 'f'}) {
                Map<String, INDArray> reverseFeeds = feeds("x", data(dtype).dup(order),
                        "axes", Nd4j.createFromArray(-1L, 0L, -1L).castTo(indexType));
                check("reverse/" + dtype + "/" + indexType + "/" + order,
                        () -> graph("reverse", dtype, indexType, 0, false), reverseFeeds,
                        () -> reverseFeeds.get("axes").assign(Nd4j.createFromArray(0L, 0L, 0L).castTo(indexType)));

                Map<String, INDArray> rollFeeds = feeds("x", data(dtype).dup(order),
                        "shift", Nd4j.createFromArray(-100003L, 100007L, -3L).castTo(indexType),
                        "axes", Nd4j.createFromArray(-1L, 0L, -1L).castTo(indexType));
                check("roll/" + dtype + "/" + indexType + "/" + order,
                        () -> graph("roll", dtype, indexType, 0, false), rollFeeds, () -> {
                            rollFeeds.get("shift").assign(Nd4j.createFromArray(0L, -100004L, 100009L).castTo(indexType));
                            rollFeeds.get("axes").assign(Nd4j.createFromArray(0L, -1L, 0L).castTo(indexType));
                        });
                Map<String, INDArray> linearFeeds = feeds("x", data(dtype).dup(order),
                        "shift", Nd4j.createFromArray(-100003L).castTo(indexType));
                check("linear-roll/" + dtype + "/" + indexType + "/" + order,
                        () -> graph("roll", dtype, indexType, 0, true), linearFeeds,
                        () -> linearFeeds.get("shift").assign(100004));
            }
        }
        for (int mode = 0; mode < 3; ++mode) {
            final int selectedMode = mode;
            Map<String, INDArray> padFeeds = feeds("x", data(dtype), "value", scalar(dtype, 7));
            check("pad/" + mode + "/" + dtype, () -> graph("pad", dtype, DataType.LONG, selectedMode, false),
                    // BOOL's initial value 7 is true; the changed value must differ, and a
                    // BOOL scalar only takes 0 or 1, so it changes to false.
                    padFeeds, () -> padFeeds.get("value").assign(dtype == DataType.BOOL ? 0 : 3));
        }
        for (boolean broadcast : new boolean[]{false, true}) {
            Map<String, INDArray> fillFeeds = feeds("shape", Nd4j.createFromArray(2L, 3L),
                    "value", broadcast ? Nd4j.createFromArray(-0.0, 3.75, 7.5).reshape(1, 3)
                            : Nd4j.scalar(DataType.DOUBLE, -0.0));
            check("fill-conversion/" + broadcast + "/" + dtype,
                    () -> graph("fill", dtype, DataType.LONG, 0, broadcast), fillFeeds,
                    () -> fillFeeds.get("value").assign(2.75));
        }
    }

    private static SameDiff graph(String kind, DataType dtype, DataType indexType, int mode, boolean variant) {
        SameDiff sd = SameDiff.create();
        SDVariable out;
        if (kind.equals("fill")) {
            SDVariable shape = sd.placeHolder("shape", DataType.LONG, 2);
            SDVariable value = sd.placeHolder("value", DataType.DOUBLE, variant ? new long[]{1, 3} : new long[]{});
            // Generated fill API supplies D_ARG; supported graph rewrite adds the
            // value tensor without a raw-string DynamicCustomOp or generated edit.
            out = sd.fill(shape, dtype, 0.0);
            sd.replaceArgsFor(sd.getVariableOutputOp(out.name()), shape, value);
        } else {
            SDVariable x = sd.placeHolder("x", dtype, 2, 3);
            if (kind.equals("reverse")) {
                SDVariable axes = sd.placeHolder("axes", indexType, 3);
                out = sd.reverse(x);
                sd.replaceArgsFor(sd.getVariableOutputOp(out.name()), x, axes);
            } else if (kind.equals("roll")) {
                SDVariable shift = sd.placeHolder("shift", indexType, variant ? 1 : 3);
                // Roll has no generated SDBaseOps wrapper. Use its existing typed
                // SameDiff constructors, never a raw-string custom-op builder.
                out = variant ? new Roll(sd, x, shift).outputVariable()
                        : new Roll(sd, x, shift, sd.placeHolder("axes", indexType, 3)).outputVariable();
            } else {
                SDVariable pads = sd.constant(Nd4j.createFromArray(new long[][]{{1, 1}, {1, 1}}));
                SDVariable value = sd.placeHolder("value", dtype);
                // The generated image wrapper excludes BOOL despite native ANY.
                out = dtype == DataType.BOOL ? new Pad(sd, x, pads, Pad.Mode.values()[mode], 0.0).outputVariable()
                        : sd.image().pad(x, pads, Mode.values()[mode], 0.0);
                if (mode == 0) sd.replaceArgsFor(sd.getVariableOutputOp(out.name()), x, pads, value);
            }
        }
        sd.updateVariableNameAndReference(out, "out");
        return sd;
    }

    private static void check(String label, Supplier<SameDiff> factory, Map<String, INDArray> feeds, Runnable change) {
        Environment env = Nd4j.getEnvironment();
        boolean dspBefore = InferenceSession.isDynamicShapePlanEnabled();
        boolean helpersBefore = env.helpersAllowed();
        boolean compileBefore = env.tritonCompileAll(), alwaysBefore = env.tritonAlwaysCompile();
        String includeBefore = env.tritonIncludeTypes();
        boolean vulkan = Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
        String lane = env.isCPU() ? "MLIR CPU JIT" : "Triton GPU";
        try {
            INDArray expected = oracle(factory, feeds);
            InferenceSession.setDynamicShapePlanEnabled(!vulkan);
            env.allowHelpers(false);
            if (!vulkan && !env.isCPU()) {
                assertTrue(Nd4j.getNativeOps().isTritonAvailable(), label + ": required GPU lane unavailable");
                env.setTritonCompileAll(true);
                env.setTritonAlwaysCompile(true);
                env.setTritonIncludeTypes("SHAPE_MANIP");
            }
            try (SameDiff sd = factory.get()) {
                if (vulkan) {
                    bits(label, expected, sd.output(feeds, "out").get("out"));
                    change.run();
                    expected = oracle(factory, feeds);
                    bits(label + "/changed", expected, sd.output(feeds, "out").get("out"));
                    return;
                }
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.output(feeds, "out");
                DspHandle h = sd.dsp();
                DspPlanCompilation.requireCompiled(h, label);
                DspPlanCompilation.requireSegmentBackend(h, lane);
                for (int i = 0; i < h.numSegments(); ++i) {
                    BackendPlanManager.setSegmentBackendOverride(h.getNativePlanHandle(), i, lane);
                    h.invalidateSegmentCache(i);
                }
                INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(h,
                        () -> sd.output(feeds, "out").get("out").dup(), label);
                bits(label, expected, actual);
                for (int i = 0; i < 16; ++i) bits(label + "/warm" + i, expected, sd.output(feeds, "out").get("out"));
                DspPlanAssertions.assertAllSegmentsCompiledWith(sd, lane, label);
                if (!env.isCPU()) DspPlanAssertions.assertFullyReplaying(sd, label);
                long plan = h.getNativePlanHandle().address();
                int replays = h.totalGraphReplays();
                change.run(); // identical input objects, addresses, shapes and dtypes
                expected = oracle(factory, feeds);
                for (int i = 0; i < 3; ++i) bits(label + "/changed" + i, expected,
                        sd.output(feeds, "out").get("out"));
                assertEquals(plan, h.getNativePlanHandle().address(), label + ": data value changed plan identity");
                DspPlanAssertions.assertAllSegmentsCompiledWith(sd, lane, label + "/changed");
                if (!env.isCPU()) {
                    DspPlanAssertions.assertFullyReplaying(sd, label + "/changed");
                    assertTrue(h.totalGraphReplays() > replays, label + ": changed value was not replayed");
                }
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(dspBefore);
            env.allowHelpers(helpersBefore);
            env.setTritonCompileAll(compileBefore);
            env.setTritonAlwaysCompile(alwaysBefore);
            env.setTritonIncludeTypes(includeBefore);
        }
    }

    private static INDArray oracle(Supplier<SameDiff> factory, Map<String, INDArray> feeds) {
        Environment env = Nd4j.getEnvironment();
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled(), helpers = env.helpersAllowed();
        try {
            InferenceSession.setDynamicShapePlanEnabled(false);
            env.allowHelpers(false);
            try (SameDiff sd = factory.get()) { return sd.output(feeds, "out").get("out").dup(); }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(dsp);
            env.allowHelpers(helpers);
        }
    }

    private static void bits(String label, INDArray a, INDArray b) {
        assertEquals(a.dataType(), b.dataType(), label);
        assertArrayEquals(a.shape(), b.shape(), label);
        try (INDArray ac = a.dup('c'); INDArray bc = b.dup('c')) {
            assertArrayEquals(ac.data().asBytes(), bc.data().asBytes(), label + ": raw storage bits");
        }
    }
    private static INDArray scalar(DataType dtype, long n) { return Nd4j.scalar(dtype, n); }
    private static INDArray data(DataType dtype) {
        if (dtype.isFPType()) return Nd4j.createFromArray(-0.0, 1.5, -2.25, Double.NaN,
                Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY).reshape(2, 3).castTo(dtype);
        return Nd4j.createFromArray(0L, 1L, 9007199254740993L, -1L, Long.MAX_VALUE, Long.MIN_VALUE)
                .reshape(2, 3).castTo(dtype);
    }
    private static Map<String, INDArray> feeds(Object... entries) {
        Map<String, INDArray> result = new LinkedHashMap<>();
        for (int i = 0; i < entries.length; i += 2) result.put((String) entries[i], (INDArray) entries[i + 1]);
        return result;
    }
}
