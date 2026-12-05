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

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Raw-bit parity gate for {@code unstack} and {@code repeat} (ADR-0141): native CUDA (DSP
 * off, platform helpers off) vs the identical graph under {@code GraphExecutionMode.TRITON},
 * replayed {@link #TRITON_STEPS} times, compared element-by-element on the IEEE-754 bit
 * pattern (FLOAT32) or the exact integer value (INT32) — not a value-level {@code equals}, so
 * a NaN-payload / -0.0 / sign-extension mismatch that a value compare would hide cannot pass
 * silently. Modeled directly on
 * {@link TritonUnsignedIntegerRawBitParityTest#assertActuallyCompiledInTriton}'s harness
 * (oracle = {@code InferenceSession.setDynamicShapePlanEnabled(false)} +
 * {@code Environment.allowHelpers(false)}, actual = {@code tritonCompileAll}/
 * {@code tritonAlwaysCompile} + {@code GraphExecutionMode.TRITON}).
 *
 * <p>Every op under test must have a real Triton compilation audit entry.
 * UNSTACK's squeezed axis and REPEAT's scalar/vector counts come from the
 * shared LayoutContract; a native-only execution is a test failure.
 */
@Slf4j
@Tag("dsp")
@DisplayName("Triton unstack/repeat raw-bit parity against native CUDA (helpers off)")
public class TritonUnstackRepeatRawBitParityTest {

    private static final int TRITON_STEPS = 8;
    private static final String TRITON_INCLUDE_TYPES = "ELEMENTWISE,CONCAT,SPLIT,TILE";

    @BeforeEach
    public void setUp() {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    // ───────────────────────── repeat ─────────────────────────

    static final class RepeatCase {
        final DataType dtype;
        final long[] shape;
        final int axis;
        final long[] repeats;

        RepeatCase(DataType dtype, long[] shape, int axis, long[] repeats) {
            this.dtype = dtype;
            this.shape = shape;
            this.axis = axis;
            this.repeats = repeats;
        }

        @Override
        public String toString() {
            return "repeat[" + dtype + " shape=" + Arrays.toString(shape) + " axis=" + axis
                    + " repeats=" + Arrays.toString(repeats) + "]";
        }
    }

    static Stream<RepeatCase> repeatCases() {
        List<RepeatCase> cases = new ArrayList<>();
        // Uniform scalar repeats (repeats.size() == 1): every output position along axis
        // maps to input position floor(outPos / repeats[0]) -- repeat.cpp / NDArray.cpp's
        // repeat_ kernel, and LayoutContract.cpp's REPEAT case, uniform branch.
        cases.add(new RepeatCase(DataType.FLOAT, new long[]{4, 3}, 0, new long[]{3}));
        cases.add(new RepeatCase(DataType.FLOAT, new long[]{4, 3}, 1, new long[]{2}));
        cases.add(new RepeatCase(DataType.INT32, new long[]{5, 2}, 0, new long[]{3}));
        // Per-position repeats vector (repeats.size() == inShape[axis]): cumulative
        // threshold search -- the non-uniform decode path LayoutContract.h's doc comment
        // calls out as MlxIRBuilder.cpp's known gap (it only ever reads repeats.size() == 1).
        cases.add(new RepeatCase(DataType.FLOAT, new long[]{4, 3}, 0, new long[]{1, 0, 2, 3}));
        cases.add(new RepeatCase(DataType.INT32, new long[]{3, 4}, 1, new long[]{2, 0, 1, 3}));
        cases.add(new RepeatCase(DataType.FLOAT, new long[]{3, 4}, -1, new long[]{2, 0, 1, 3}));
        cases.add(new RepeatCase(DataType.FLOAT, new long[]{3, 4}, -1, new long[]{0, 2, 1, 0}));
        cases.add(new RepeatCase(DataType.INT32, new long[]{3, 4}, 1, new long[]{0}));
        cases.add(new RepeatCase(DataType.FLOAT, new long[]{3, 4}, 1, new long[]{0, 0, 0, 0}));
        return cases.stream();
    }

    private static SameDiff repeatGraph(RepeatCase c) {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", c.dtype, c.shape);
        SDVariable repeatsConst = sd.constant(Nd4j.createFromArray(c.repeats));
        sd.repeat("out", input, repeatsConst, c.axis);
        return sd;
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("repeatCases")
    @DisplayName("repeat: raw-bit exact for uniform and per-position repeats, FLOAT32 + INT32")
    public void testRepeat(RepeatCase c) {
        assumeTriton();
        try (INDArray input = deterministicInput(c.dtype, c.shape)) {
            assertTritonMatchesNative(c.toString(), new String[]{"out"}, () -> repeatGraph(c),
                    () -> singlePlaceholder("input", input), "repeat");
        }
    }

    @Test
    void repeatDynamicShapesAndDistinctSameShapeControlsAreActuallyCompiled() {
        assumeTriton();
        Environment env = Nd4j.getEnvironment();
        boolean compileAll = env.tritonCompileAll();
        boolean alwaysCompile = env.tritonAlwaysCompile();
        String includeTypes = env.tritonIncludeTypes();
        try {
            env.setTritonCompileAll(true);
            env.setTritonAlwaysCompile(true);
            env.setTritonIncludeTypes(TRITON_INCLUDE_TYPES);
            try (SameDiff sd = SameDiff.create()) {
                SDVariable x = sd.placeHolder("input", DataType.FLOAT, -1, 4);
                // Native REPEAT's controls are iArgs, not a runtime tensor ABI.
                // These two controls have equal output shapes but different
                // coordinates, so sharing a shape-specialized formula is wrong.
                sd.repeat("left", x, sd.constant(Nd4j.createFromArray(2L, 0L, 1L, 3L)), -1);
                sd.repeat("right", x, sd.constant(Nd4j.createFromArray(0L, 3L, 2L, 1L)), -1);
                sd.setOutputs("left", "right");
                sd.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int batch : new int[]{2, 5, 2}) {
                    try (INDArray input = deterministicInput(DataType.FLOAT, new long[]{batch, 4});
                         INDArray left = Nd4j.exec(DynamicCustomOp.builder("repeat").addInputs(input)
                                 .addIntegerArguments(2, 0, 1, 3, -1).build())[0];
                         INDArray right = Nd4j.exec(DynamicCustomOp.builder("repeat").addInputs(input)
                                 .addIntegerArguments(0, 3, 2, 1, -1).build())[0]) {
                        for (int replay = 0; replay < TRITON_STEPS; replay++) {
                            Map<String, INDArray> actual = sd.output(Map.of("input", input), "left", "right");
                            for (String name : new String[]{"left", "right"}) {
                                INDArray expected = name.equals("left") ? left : right;
                                INDArray result = actual.get(name);
                                assertArrayEquals(expected.shape(), result.shape(), name + " batch=" + batch);
                                for (long i = 0; i < expected.length(); i++) {
                                    assertEquals(Double.doubleToRawLongBits(expected.getDouble(i)),
                                            Double.doubleToRawLongBits(result.getDouble(i)),
                                            name + " batch=" + batch + " replay=" + replay + " index=" + i);
                                }
                            }
                        }
                        assertRanUnderDsp("dynamic repeat batch=" + batch, sd, "repeat");
                        Pattern entry = Pattern.compile("\"opName\":\"repeat\",\"wasCompiled\":(true|false)");
                        int compiled = 0;
                        for (int segment = 0; segment < sd.dsp().numSegments(); segment++) {
                            Matcher audit = entry.matcher(sd.dsp().segmentCompilationAudit(segment));
                            while (audit.find()) {
                                assertEquals("true", audit.group(1), "repeat must not be native-owned");
                                compiled++;
                            }
                        }
                        assertEquals(2, compiled, "both distinct repeat controls need actual compiled ownership");
                    }
                }
            }
        } finally {
            env.setTritonCompileAll(compileAll);
            env.setTritonAlwaysCompile(alwaysCompile);
            env.setTritonIncludeTypes(includeTypes);
        }
    }

    // ───────────────────────── unstack ─────────────────────────

    static final class UnstackCase {
        final DataType dtype;
        final long[] shape;
        final int axis;

        UnstackCase(DataType dtype, long[] shape, int axis) {
            this.dtype = dtype;
            this.shape = shape;
            this.axis = axis;
        }

        @Override
        public String toString() {
            return "unstack[" + dtype + " shape=" + Arrays.toString(shape) + " axis=" + axis + "]";
        }
    }

    static Stream<UnstackCase> unstackCases() {
        List<UnstackCase> cases = new ArrayList<>();
        cases.add(new UnstackCase(DataType.FLOAT, new long[]{4, 3}, 0));
        cases.add(new UnstackCase(DataType.FLOAT, new long[]{4, 3}, 1));
        cases.add(new UnstackCase(DataType.INT32, new long[]{3, 5}, 0));
        cases.add(new UnstackCase(DataType.INT32, new long[]{2, 3, 4}, 2));
        cases.add(new UnstackCase(DataType.FLOAT, new long[]{2, 3, 4}, -1));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("unstackCases")
    @DisplayName("unstack: raw-bit exact across every output chunk, FLOAT32 + INT32")
    public void testUnstack(UnstackCase c) {
        assumeTriton();
        int num = (int) c.shape[c.axis < 0 ? c.axis + c.shape.length : c.axis];
        String[] names = new String[num];
        for (int i = 0; i < num; i++) names[i] = "out" + i;

        try (INDArray input = deterministicInput(c.dtype, c.shape)) {
            assertTritonMatchesNative(c.toString(), names, () -> {
                        SameDiff sd = SameDiff.create();
                        SDVariable in = sd.placeHolder("input", c.dtype, c.shape);
                        sd.unstack(names, in, c.axis, num);
                        return sd;
                    },
                    () -> singlePlaceholder("input", input), "unstack");
        }
    }

    static Stream<DataType> layoutTypes() {
        return Stream.of(DataType.FLOAT, DataType.INT32);
    }

    @ParameterizedTest(name = "concat_negative_axis_{0}")
    @MethodSource("layoutTypes")
    void concatNegativeAxisUsesSharedContract(DataType dtype) {
        assumeTriton();
        try (INDArray left = deterministicInput(dtype, new long[]{2, 3});
             INDArray right = deterministicInput(dtype, new long[]{2, 4})) {
            assertTritonMatchesNative("concat negative axis " + dtype, new String[]{"out"}, () -> {
                SameDiff sd = SameDiff.create();
                SDVariable a = sd.placeHolder("left", dtype, left.shape());
                SDVariable b = sd.placeHolder("right", dtype, right.shape());
                sd.concat("out", -1, a, b);
                return sd;
            }, () -> {
                Map<String, INDArray> inputs = new LinkedHashMap<>();
                inputs.put("left", left.dup());
                inputs.put("right", right.dup());
                return inputs;
            }, "concat");
        }
    }

    // ───────────────────────── shared harness ─────────────────────────

    private static void assumeTriton() {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "raw-bit parity targets native CUDA — skipping without CUDA");
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton unavailable — skipping");
    }

    private static Map<String, INDArray> singlePlaceholder(String name, INDArray value) {
        Map<String, INDArray> ph = new LinkedHashMap<>();
        ph.put(name, value.dup());
        return ph;
    }

    /** Deterministic input covering both ends of the dtype's range plus, for FLOAT32, NaN /
     *  -0.0 / +-Inf so a bit-exact (not value-level) comparison has something to catch: pure
     *  data movement must preserve the exact bit pattern of every element it copies,
     *  including payload-bearing NaNs and signed zero, which a value-level equals() would not
     *  distinguish. */
    private static INDArray deterministicInput(DataType dtype, long[] shape) {
        long length = 1;
        for (long d : shape) length *= d;
        Random random = new Random(42);
        if (dtype == DataType.FLOAT) {
            float[] data = new float[(int) length];
            for (int i = 0; i < data.length; i++) data[i] = random.nextFloat() * 200f - 100f;
            if (data.length > 0) data[0] = Float.NaN;
            if (data.length > 1) data[1] = -0.0f;
            if (data.length > 2) data[2] = Float.POSITIVE_INFINITY;
            if (data.length > 3) data[3] = Float.NEGATIVE_INFINITY;
            return Nd4j.createFromArray(data).reshape(shape);
        } else {
            int[] data = new int[(int) length];
            for (int i = 0; i < data.length; i++) data[i] = random.nextInt();
            if (data.length > 0) data[0] = Integer.MIN_VALUE;
            if (data.length > 1) data[1] = Integer.MAX_VALUE;
            return Nd4j.createFromArray(data).reshape(shape).castTo(dtype);
        }
    }

    /** Native SLOT_BY_SLOT reference (DSP off, helpers off — ADR-0141's oracle) vs
     *  GraphExecutionMode.TRITON, replayed {@link #TRITON_STEPS} times, over every named
     *  output (unstack's N chunks share one graph/placeholder factory; repeat has exactly
     *  one). Never forces a GraphExecutionMode on the oracle side — that would still route
     *  through DSP, which is not an independent reference (AGENTS.md's banned
     *  "hardcode GraphExecutionMode" pattern). */
    private static void assertTritonMatchesNative(String label, String[] outputNames,
            Supplier<SameDiff> factory, Supplier<Map<String, INDArray>> placeholders, String opName) {
        Environment env = Nd4j.getEnvironment();
        boolean helpersBefore = env.helpersAllowed();
        Map<String, INDArray> reference;
        try {
            env.allowHelpers(false);
            boolean dspBefore = InferenceSession.isDynamicShapePlanEnabled();
            InferenceSession.setDynamicShapePlanEnabled(false);
            try (SameDiff nativeGraph = factory.get()) {
                Map<String, INDArray> raw = nativeGraph.output(placeholders.get(), outputNames);
                reference = new LinkedHashMap<>();
                for (String n : outputNames) reference.put(n, raw.get(n).dup());
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(dspBefore);
            }
        } finally {
            env.allowHelpers(helpersBefore);
        }

        boolean compileAllBefore = env.tritonCompileAll();
        boolean alwaysCompileBefore = env.tritonAlwaysCompile();
        String includeBefore = env.tritonIncludeTypes();
        try {
            env.setTritonCompileAll(true);
            env.setTritonAlwaysCompile(true);
            env.setTritonIncludeTypes(TRITON_INCLUDE_TYPES);
            try (SameDiff tritonGraph = factory.get()) {
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    Map<String, INDArray> actual = tritonGraph.output(placeholders.get(), outputNames);
                    for (String n : outputNames) {
                        INDArray ref = reference.get(n);
                        INDArray act = actual.get(n);
                        assertEquals(ref.dataType(), act.dataType(),
                                label + " output " + n + " TRITON step " + step + " dtype");
                        assertEquals(ref.length(), act.length(),
                                label + " output " + n + " TRITON step " + step + " length");
                        for (long i = 0; i < ref.length(); i++) {
                            if (ref.dataType() == DataType.FLOAT || ref.dataType() == DataType.DOUBLE) {
                                long refBits = Double.doubleToRawLongBits(ref.getDouble(i));
                                long actBits = Double.doubleToRawLongBits(act.getDouble(i));
                                assertEquals(refBits, actBits, label + " output " + n + " step " + step
                                        + " element " + i + ": native=" + ref.getDouble(i)
                                        + " triton=" + act.getDouble(i));
                            } else {
                                assertEquals(ref.getLong(i), act.getLong(i), label + " output " + n + " step " + step
                                        + " element " + i + ": native=" + ref.getLong(i)
                                        + " triton=" + act.getLong(i));
                            }
                        }
                    }
                }
                assertRanUnderDsp(label + " (" + opName + ")", tritonGraph, opName);
            }
        } finally {
            env.setTritonCompileAll(compileAllBefore);
            env.setTritonAlwaysCompile(alwaysCompileBefore);
            env.setTritonIncludeTypes(includeBefore);
        }
    }

    private static void assertRanUnderDsp(String label, SameDiff tritonGraph, String opName) {
        DspPlanAssertions.assertOpPresentInPlan(tritonGraph, opName, label);
        DspPlanAssertions.assertAllSegmentsCompiledWith(tritonGraph, "Triton GPU", label);
        DspPlanAssertions.assertPhaseReached(tritonGraph, PlanPhase.SHAPES_FROZEN, label);
        DspPlanAssertions.assertNoPhaseContractViolations(tritonGraph, label);
    }
}
