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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.MethodOrderer;
import org.junit.jupiter.api.Order;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestMethodOrder;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspDebugger;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Mean;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Norm1;
import org.nd4j.linalg.api.ops.impl.reduce.floating.Norm2;
import org.nd4j.linalg.api.ops.impl.reduce.floating.NormMax;
import org.nd4j.linalg.api.ops.impl.reduce.floating.SquaredNorm;
import org.nd4j.linalg.api.ops.impl.reduce.same.Max;
import org.nd4j.linalg.api.ops.impl.reduce.same.Min;
import org.nd4j.linalg.api.ops.impl.reduce.same.Prod;
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Two closely related KernelSpec/lane parity gates, both scoped to the shared REDUCE-token
 * machinery ({@code ReduceContract} / {@code reduceProgramOf} / {@code KernelTemplates.h}'s
 * {@code admitReduce} family) that every compiled lane consumes instead of reimplementing
 * reduction logic itself:
 *
 * <ul>
 *   <li><b>BOOL same-mode REDUCTION parity.</b> {@code reduce_sum}/{@code
 *       reduce_max} over BOOL storage must behave as the OR monoid and {@code reduce_prod}/
 *       {@code reduce_min} as the AND monoid, matching native {@code AggregateType<bool>}'s
 *       promote-then-truncate semantics. {@code reduceProgramOf(contract)} already resolves this
 *       generically (SUM/MAX -&gt; MAX monoid, PROD/MIN -&gt; MIN monoid, gated on {@code
 *       contract.accumulatorType == DataType::BOOL}), and {@code CpuKernelExprLane.cpp}'s {@code
 *       cpuReduceContractTypeReason} (CPU-MLIR) together with {@code VulkanOpLowerings.cpp}'s
 *       {@code vulkanReduceLaneTypes} (Vulkan) already admit a BOOL accumulator end to end with a
 *       real i1 (CPU-MLIR) / i8 (Vulkan) raw-byte binding. Triton, OpenVINO, MLX, ACL and NNAPI
 *       must reach the same parity; a Triton decline is a lane gap, not an accepted outcome. This
 *       class exercises the CPU-MLIR path (segment-override bit-exact parity against eager native)
 *       and the Triton path (a compiled Triton island plus bit-exact parity) end to end.</li>
 *   <li><b>{@code KernelComputeType::OUTPUT_AGGREGATE} wiring.</b> {@code
 *       reduce_mean}/{@code reduce_norm1}/{@code reduce_norm2}/{@code reduce_sqnorm}/{@code
 *       reduce_norm_max} over an integer or BOOL input compute in {@code AggregateType<Z>}
 *       (FLOAT32, or DOUBLE when the output Z is DOUBLE -- {@code DataTypeUtils::pickFloatingType},
 *       which for any non-real {@code typeX} returns {@code Environment::defaultFloatDataType()},
 *       controlled here with {@code Nd4j#setDefaultDataTypes}), never through integer Z
 *       storage. {@code KernelSpecPilots.cpp}'s {@code reduceFloatFamilyMixedInputSignature()}
 *       describes exactly this contract for all five rows ({@code OUTPUT_AGGREGATE} compute, {@code
 *       ANY_IN_MASK} output rule, {@code KDT_INTEGER_TYPES | KDT_BOOL} input) alongside each row's
 *       existing {@code builtinNativeFloatSignature(1)}. The legacy {@code execReduceFloat}
 *       selectors cover {@code SD_COMMON_TYPES} on CPU and CUDA, so a bool X folds as exact 0/1.
 *       {@code SDValidation.validateNumerical} rejects BOOL in these ops' named Java wrappers, so the
 *       BOOL cases build the op from its {@code reduce.floating} class, like the BOOL same-mode
 *       reduction cases above.
 *       CPU-MLIR's {@code cpuReduceContractTypeReason} branches purely on {@code
 *       contract.accumulatorType}/{@code outputType} (both float here), independent of {@code
 *       contract.inputType}, so the generic fold/widen machinery that already backs {@code
 *       reduce_variance}/{@code reduce_stdev}'s DOUBLE-accumulator integer support carries this
 *       FLOAT32-or-DOUBLE accumulator case. The Triton side must compile these integer/bool-input
 *       rows into a Triton island and match native bit for bit.</li>
 * </ul>
 *
 * <p>Models {@link CpuMlirIntegerReductionParityTest}'s MLIR-CPU-JIT segment-override harness for
 * the CPU side and {@link TritonReduceRawBitParityTest}'s {@code assertIslandExpectation} shape for
 * the CUDA/Triton side.
 *
 * <p><b>Run (CPU, nd4j-native):</b>
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=KernelReduceBoolAndAggregateParityTest#boolSameModeReductionCpuMlirBitExact*+aggregateComputeCpuMlirBitExact*+everyBoolReductionRowLaneRan+everyAggregateReductionRowLaneRan \
 *       -Dbackend.artifactId=nd4j-native \
 *       2&gt;&amp;1 | tee /tmp/kernel-reduce-bool-aggregate-cpu.log
 * </pre>
 *
 * <p><b>Run (CUDA, nd4j-cuda-12.9):</b>
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=KernelReduceBoolAndAggregateParityTest#boolSameModeReductionTritonBitExact*+aggregateComputeTritonBitExact* \
 *       -Dbackend.artifactId=nd4j-cuda-12.9 \
 *       2&gt;&amp;1 | tee /tmp/kernel-reduce-bool-aggregate-cuda.log
 * </pre>
 */
@Tag("dsp")
@DisplayName("BOOL same-mode REDUCTION and OUTPUT_AGGREGATE integer/bool reduce_mean/norm family lane parity")
@TestMethodOrder(MethodOrderer.OrderAnnotation.class)
class KernelReduceBoolAndAggregateParityTest {

    private static final String MLIR_CPU = "MLIR CPU JIT";
    private static final String TRITON_INCLUDE_TYPES = "REDUCTION,ELEMENTWISE";
    /** The compiling call only commits its warmup output; the Triton island executes from the
     *  next call on (same step count as TritonReduceRawBitParityTest). Every step must match. */
    private static final int TRITON_STEPS = 3;
    private static final Pattern LANE_GENERATED = LaneUnderTest.CPU_MLIR.laneGeneratedPattern();

    /** Row names CpuKernelExprLane generated a slot for in at least one case of this run. */
    private static final Set<String> LANE_GENERATED_ROWS = ConcurrentHashMap.newKeySet();

    // ═══════════════════════ BOOL same-mode REDUCTION ═══════════════════════

    enum BoolOp { SUM, PROD, MAX, MIN }

    private static String rowName(BoolOp op) {
        switch (op) {
            case SUM: return "reduce_sum";
            case PROD: return "reduce_prod";
            case MAX: return "reduce_max";
            case MIN: return "reduce_min";
            default: throw new IllegalArgumentException("unhandled op " + op);
        }
    }

    /**
     * Builds the op directly from its {@code reduce.same} implementation class instead of the
     * named {@code SDVariable}/{@code SameDiff} wrapper ({@code x.sum(...)} etc.): those wrappers
     * all call {@code SDValidation.validateNumerical}, which rejects BOOL before the graph is ever
     * built, even though the native op itself (and the whole KernelSpec/lane stack under test) is
     * same-mode and genuinely supports a BOOL accumulator. This mirrors exactly what the generated
     * wrapper does internally, minus that Java-side convenience gate.
     */
    private static SDVariable applyBoolRaw(BoolOp op, SameDiff sd, SDVariable x, boolean keepDims, long[] axes) {
        switch (op) {
            case SUM: return new Sum(sd, x, keepDims, axes).outputVariable();
            case PROD: return new Prod(sd, x, keepDims, axes).outputVariable();
            case MAX: return new Max(sd, x, keepDims, axes).outputVariable();
            case MIN: return new Min(sd, x, keepDims, axes).outputVariable();
            default: throw new IllegalArgumentException("unhandled op " + op);
        }
    }

    private static boolean[] allTrue(int n) {
        boolean[] data = new boolean[n];
        Arrays.fill(data, true);
        return data;
    }

    private static boolean[] allFalse(int n) {
        return new boolean[n];
    }

    private static boolean[] singleTrue(int n, int idx) {
        boolean[] data = new boolean[n];
        data[idx] = true;
        return data;
    }

    /** Deterministic ~40% true pattern, distinct per seed so every op gets its own layout. */
    private static boolean[] mixed(int n, long seed) {
        boolean[] data = new boolean[n];
        for (int i = 0; i < n; i++) data[i] = ((i * 13 + seed) % 5) < 2;
        return data;
    }

    private static INDArray fromBoolData(boolean[] data, long... shape) {
        INDArray flat = Nd4j.createFromArray(data.clone());
        try {
            return flat.reshape(shape).dup();
        } finally {
            flat.close();
        }
    }

    static final class BoolCase {
        final BoolOp op;
        final String scenario;
        final long[] shape;
        final long[] axes;
        final boolean keepDims;
        final boolean[] data;

        BoolCase(BoolOp op, String scenario, long[] shape, long[] axes, boolean keepDims, boolean[] data) {
            this.op = op;
            this.scenario = scenario;
            this.shape = shape;
            this.axes = axes;
            this.keepDims = keepDims;
            this.data = data;
        }

        @Override
        public String toString() {
            return "BOOL_" + op + "_" + scenario + "_axes" + Arrays.toString(axes) + (keepDims ? "_keepDims" : "");
        }
    }

    static Stream<BoolCase> boolCases() {
        List<BoolCase> cases = new ArrayList<>();
        long[] full = {6};
        long[] partial = {2, 3};
        // A reduced length >= 256 exercises CpuExprLane::parallelChunks's chunked-merge
        // path (KernelTemplates.h's nativeCpuReduceOrder resolves order.chunks > 1 for a whole-array
        // reduction once samediff::ThreadsHelper::numberOfThreads picks more than one thread for the
        // count), not just the plain sequential fold the 6-element cases above exercise.
        final int longLen = 300;
        long[] longFull = {longLen};
        long[] longPartial = {2, longLen};
        for (BoolOp op : BoolOp.values()) {
            Map<String, boolean[]> scenarios = new HashMap<>();
            scenarios.put("allTrue", allTrue(6));
            scenarios.put("allFalse", allFalse(6));
            scenarios.put("singleTrue", singleTrue(6, 2));
            scenarios.put("mixed", mixed(6, op.ordinal() * 17L + 3));
            for (Map.Entry<String, boolean[]> e : scenarios.entrySet()) {
                cases.add(new BoolCase(op, e.getKey(), full, new long[] {0}, false, e.getValue()));
                cases.add(new BoolCase(op, e.getKey(), partial, new long[] {1}, true, e.getValue()));
            }

            Map<String, boolean[]> longScenarios = new HashMap<>();
            longScenarios.put("allTrueLong", allTrue(longLen));
            longScenarios.put("allFalseLong", allFalse(longLen));
            longScenarios.put("singleTrueLastLong", singleTrue(longLen, longLen - 1));
            longScenarios.put("mixedLong", mixed(longLen, op.ordinal() * 29L + 11));
            for (Map.Entry<String, boolean[]> e : longScenarios.entrySet()) {
                cases.add(new BoolCase(op, e.getKey(), longFull, new long[] {0}, false, e.getValue()));
                boolean[] rowData = e.getValue();
                boolean[] partialData = new boolean[2 * longLen];
                System.arraycopy(rowData, 0, partialData, 0, longLen);
                System.arraycopy(rowData, 0, partialData, longLen, longLen);
                cases.add(new BoolCase(op, e.getKey(), longPartial, new long[] {1}, true, partialData));
            }
        }
        return cases.stream();
    }

    /**
     * Eager, no-DSP reference with platform helpers disabled: the plain op-by-op native path,
     * built from the same raw {@code reduce.same} class so BOOL input reaches it the same way the
     * compiled graph below does.
     */
    private static INDArray nativeBoolReference(BoolCase c, INDArray input) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        env.allowHelpers(false);
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            SDVariable x = reference.placeHolder("x", DataType.BOOL, c.shape);
            SDVariable out = applyBoolRaw(c.op, reference, x, c.keepDims, c.axes);
            reference.setOutputs(out.name());
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("x", input);
            return reference.output(placeholders, out.name()).get(out.name()).dup();
        } finally {
            env.allowHelpers(helpersWereAllowed);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("boolCases")
    @Order(1)
    void boolSameModeReductionCpuMlirBitExact(BoolCase c) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");

        INDArray input = fromBoolData(c.data, c.shape);
        try {
            INDArray expected = nativeBoolReference(c, input);
            try {
                assertEquals(DataType.BOOL, expected.dataType(), c + ": reference dtype sanity");

                final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
                try (SameDiff sd = SameDiff.create()) {
                    InferenceSession.setDynamicShapePlanEnabled(true);
                    DspDiagnostics.clear();
                    DspDiagnostics.setCategories(DspDiagnostics.COMPILE | DspDiagnostics.FALLBACK);
                    DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

                    sd.setDspAutoCompileEnabled(true);
                    sd.setDspNativeAutoCompileEnabled(true);

                    SDVariable x = sd.placeHolder("x", DataType.BOOL, c.shape);
                    SDVariable out = applyBoolRaw(c.op, sd, x, c.keepDims, c.axes);
                    sd.setOutputs(out.name());

                    Map<String, INDArray> placeholders = new HashMap<>();
                    placeholders.put("x", input);

                    // Warm-up: routes through DSP's native fallback (no MLIR override installed
                    // yet), compiling the plan so its segments can be overridden below.
                    sd.output(placeholders, out.name());

                    DspHandle handle = sd.dsp();
                    DspPlanCompilation.requireCompiled(handle, c + " warm-up before MLIR override");
                    DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
                    for (int i = 0; i < handle.numSegments(); i++) {
                        BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                        handle.invalidateSegmentCache(i);
                    }

                    // The call that first recompiles under the override only warms up and
                    // compiles the segment; it does not itself run the MLIR lane. Settle on a
                    // call proven to have actually executed it before asserting on the output.
                    INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                            () -> sd.output(placeholders, out.name()).get(out.name()), c.toString());

                    assertEquals(DataType.BOOL, actual.dataType(), c + ": dtype");
                    assertArrayEquals(expected.shape(), actual.shape(), c + ": shape");
                    boolean[] expectedBits = expected.data().asBoolean();
                    boolean[] actualBits = actual.dup().data().asBoolean();
                    assertArrayEquals(expectedBits, actualBits,
                            c + ": compiled output is not exact with native. native=" + Arrays.toString(expectedBits)
                                    + " compiled=" + Arrays.toString(actualBits));

                    String diagnostics = DspDiagnostics.getJsonReport();
                    assertLaneGeneratedWhenMlirCompiled(handle, rowName(c.op), c.toString(), diagnostics);
                } finally {
                    InferenceSession.setDynamicShapePlanEnabled(previousDsp);
                }
            } finally {
                expected.close();
            }
        } finally {
            input.close();
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("boolCases")
    @Order(2)
    void boolSameModeReductionTritonBitExact(BoolCase c) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "Triton BOOL reduction parity targets native CUDA");
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton unavailable -- skipping");

        INDArray input = fromBoolData(c.data, c.shape);
        try {
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("x", input);

            boolean[] reference;
            try (INDArray ref = nativeBoolReference(c, input)) {
                assertEquals(DataType.BOOL, ref.dataType(), c + ": reference dtype sanity");
                reference = ref.data().asBoolean();
            }

            Environment env = Nd4j.getEnvironment();
            boolean compileAllBefore = env.tritonCompileAll();
            boolean alwaysCompileBefore = env.tritonAlwaysCompile();
            String includeBefore = env.tritonIncludeTypes();
            try {
                env.setTritonCompileAll(true);
                env.setTritonAlwaysCompile(true);
                env.setTritonIncludeTypes(TRITON_INCLUDE_TYPES);
                try (SameDiff tritonGraph = SameDiff.create()) {
                    SDVariable x = tritonGraph.placeHolder("x", DataType.BOOL, c.shape);
                    SDVariable out = applyBoolRaw(c.op, tritonGraph, x, c.keepDims, c.axes);
                    tritonGraph.setOutputs(out.name());
                    tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);

                    for (int step = 0; step < TRITON_STEPS; step++) {
                        boolean[] actual =
                                tritonGraph.output(placeholders, out.name()).get(out.name()).dup().data().asBoolean();
                        assertArrayEquals(reference, actual,
                                c + " step " + step + ": Triton BOOL reduction must match native bit for bit");
                    }

                    assertTritonIsland(c.toString(), tritonGraph,
                            rowName(c.op) + " over BOOL must compile on the Triton lane (OR monoid for "
                                    + "sum/max, AND monoid for prod/min)");
                }
            } finally {
                env.setTritonCompileAll(compileAllBefore);
                env.setTritonAlwaysCompile(alwaysCompileBefore);
                env.setTritonIncludeTypes(includeBefore);
            }
        } finally {
            input.close();
        }
    }

    @Test
    @Order(5)
    void everyBoolReductionRowLaneRan() {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");
        Set<String> expectedRows = new HashSet<>(Arrays.asList("reduce_sum", "reduce_prod", "reduce_max", "reduce_min"));
        Set<String> missing = new HashSet<>(expectedRows);
        missing.removeAll(LANE_GENERATED_ROWS);
        assertTrue(missing.isEmpty(),
                "BOOL same-mode REDUCTION rows never generated from their KernelSpec by the CPU-MLIR lane "
                        + "(CpuKernelExprLane.cpp) for a BOOL accumulator in any case: " + missing + " -- either "
                        + "MlirCpuGraphBackend never resolved on this build, or those BOOL REDUCTION rows "
                        + "declined.");
    }

    // ═══════════════════ OUTPUT_AGGREGATE integer/bool input ═══════════════════

    enum AggOp { MEAN, NORM1, NORM2, SQNORM, NORM_MAX }

    private static String rowName(AggOp op) {
        switch (op) {
            case MEAN: return "reduce_mean";
            case NORM1: return "reduce_norm1";
            case NORM2: return "reduce_norm2";
            case SQNORM: return "reduce_sqnorm";
            case NORM_MAX: return "reduce_norm_max";
            default: throw new IllegalArgumentException("unhandled op " + op);
        }
    }

    /**
     * Integer input is accepted by {@code SDValidation.validateNumerical}, so the named wrapper
     * methods work directly and exercise the exact same call path a real caller would use. BOOL
     * input is rejected there, so it builds the op from its {@code reduce.floating} class, the same
     * way {@link #applyBoolRaw} does for the BOOL same-mode reduction cases.
     */
    private static SDVariable applyAgg(AggOp op, SameDiff sd, SDVariable x, boolean keepDims, long[] axes) {
        if (x.dataType() == DataType.BOOL) {
            switch (op) {
                case MEAN: return new Mean(sd, x, keepDims, axes).outputVariable();
                case NORM1: return new Norm1(sd, x, keepDims, axes).outputVariable();
                case NORM2: return new Norm2(sd, x, keepDims, axes).outputVariable();
                case SQNORM: return new SquaredNorm(sd, x, keepDims, axes).outputVariable();
                case NORM_MAX: return new NormMax(sd, x, keepDims, axes).outputVariable();
                default: throw new IllegalArgumentException("unhandled op " + op);
            }
        }
        switch (op) {
            case MEAN: return x.mean("out", keepDims, axes);
            case NORM1: return x.norm1("out", keepDims, axes);
            case NORM2: return x.norm2("out", keepDims, axes);
            case SQNORM: return sd.squaredNorm("out", x, keepDims, axes);
            case NORM_MAX: return x.normmax("out", keepDims, axes);
            default: throw new IllegalArgumentException("unhandled op " + op);
        }
    }

    private static final DataType[] AGG_INPUT_DTYPES = {DataType.INT32, DataType.INT64, DataType.UINT32,
            DataType.BOOL};
    private static final DataType[] AGG_OUTPUT_DTYPES = {DataType.FLOAT, DataType.DOUBLE};
    private static final long[] AGG_SHAPE = {2, 3, 5};
    private static final long[] AGG_FULL_AXES = {0, 1, 2};
    private static final long[] AGG_PARTIAL_AXES = {1};

    /** Small-magnitude, deterministic data: every value fits exactly in FLOAT32 and DOUBLE, so an
     *  int-&gt;float cast ahead of the fold introduces no rounding that could make a correct
     *  compiled plan differ from eager native in the last bit. Unsigned dtypes stay non-negative;
     *  BOOL gets a deterministic ~40% 0/1 pattern so mean/norms are neither all-0 nor all-1. */
    private static long[] aggSweepData(DataType dt, long seed) {
        boolean unsigned = dt == DataType.UINT8 || dt == DataType.UINT16 || dt == DataType.UINT32
                || dt == DataType.UINT64;
        long[] data = new long[30];
        for (int i = 0; i < data.length; i++) {
            if (dt == DataType.BOOL) {
                data[i] = ((i * 13 + seed) % 5) < 2 ? 1 : 0;
                continue;
            }
            long v = ((i * 7 + seed) % 41) - 20; // [-20, 20]
            data[i] = unsigned ? Math.abs(v) + 1 : v;
        }
        return data;
    }

    private static INDArray fromAggBits(DataType dt, long[] bits, long... shape) {
        INDArray flat = Nd4j.createFromArray(bits.clone());
        try {
            INDArray shaped = flat.reshape(shape);
            return dt == DataType.LONG ? shaped.dup() : shaped.castTo(dt);
        } finally {
            flat.close();
        }
    }

    static final class AggCase {
        final AggOp op;
        final DataType inputDtype;
        final DataType outputFloatDtype;
        final long[] shape;
        final long[] axes;
        final boolean keepDims;
        final long[] data;

        AggCase(AggOp op, DataType inputDtype, DataType outputFloatDtype, long[] shape, long[] axes,
                boolean keepDims, long[] data) {
            this.op = op;
            this.inputDtype = inputDtype;
            this.outputFloatDtype = outputFloatDtype;
            this.shape = shape;
            this.axes = axes;
            this.keepDims = keepDims;
            this.data = data;
        }

        @Override
        public String toString() {
            return inputDtype + "_" + op + "_out" + outputFloatDtype + "_axes" + Arrays.toString(axes)
                    + (keepDims ? "_keepDims" : "");
        }
    }

    static Stream<AggCase> aggCases() {
        List<AggCase> cases = new ArrayList<>();
        for (DataType dt : AGG_INPUT_DTYPES) {
            for (DataType outDt : AGG_OUTPUT_DTYPES) {
                for (AggOp op : AggOp.values()) {
                    long[] data = aggSweepData(dt, dt.ordinal() * 97L + op.ordinal());
                    cases.add(new AggCase(op, dt, outDt, AGG_SHAPE, AGG_FULL_AXES, false, data));
                    cases.add(new AggCase(op, dt, outDt, AGG_SHAPE, AGG_PARTIAL_AXES, true, data));
                }
            }
        }
        return cases.stream();
    }

    /**
     * Selects FLOAT vs DOUBLE output for an integer or bool input. A non-real input's output type
     * is predicted on the Java side by {@code Nd4j#defaultFloatingPointType} (what SameDiff
     * allocates) and chosen natively by {@code DataTypeUtils::pickFloatingType}; {@code
     * Nd4j#setDefaultDataTypes} sets both. Returns the previous floating type, restored by passing
     * it back.
     */
    private static DataType selectOutputFloat(DataType outputFloat) {
        DataType previous = Nd4j.defaultFloatingPointType();
        Nd4j.setDefaultDataTypes(Nd4j.dataType(), outputFloat);
        return previous;
    }

    /** Eager, no-DSP reference with platform helpers disabled. */
    private static INDArray nativeAggReference(AggCase c, INDArray input) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Environment env = Nd4j.getEnvironment();
        boolean helpersWereAllowed = env.helpersAllowed();
        env.allowHelpers(false);
        DataType previousFloat = selectOutputFloat(c.outputFloatDtype);
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            SDVariable x = reference.placeHolder("x", c.inputDtype, c.shape);
            SDVariable out = applyAgg(c.op, reference, x, c.keepDims, c.axes);
            reference.setOutputs(out.name());
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("x", input);
            return reference.output(placeholders, out.name()).get(out.name()).dup();
        } finally {
            env.allowHelpers(helpersWereAllowed);
            selectOutputFloat(previousFloat);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("aggCases")
    @Order(3)
    void aggregateComputeCpuMlirBitExact(AggCase c) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");

        INDArray input = fromAggBits(c.inputDtype, c.data, c.shape);
        try {
            INDArray expected = nativeAggReference(c, input);
            try {
                assertEquals(c.outputFloatDtype, expected.dataType(),
                        c + ": reference dtype sanity (AggregateType<Z>)");

                final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
                DataType previousFloat = selectOutputFloat(c.outputFloatDtype);
                try (SameDiff sd = SameDiff.create()) {
                    InferenceSession.setDynamicShapePlanEnabled(true);
                    DspDiagnostics.clear();
                    DspDiagnostics.setCategories(DspDiagnostics.COMPILE | DspDiagnostics.FALLBACK);
                    DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

                    sd.setDspAutoCompileEnabled(true);
                    sd.setDspNativeAutoCompileEnabled(true);

                    SDVariable x = sd.placeHolder("x", c.inputDtype, c.shape);
                    SDVariable out = applyAgg(c.op, sd, x, c.keepDims, c.axes);
                    sd.setOutputs(out.name());

                    Map<String, INDArray> placeholders = new HashMap<>();
                    placeholders.put("x", input);

                    sd.output(placeholders, out.name());

                    DspHandle handle = sd.dsp();
                    DspPlanCompilation.requireCompiled(handle, c + " warm-up before MLIR override");
                    DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);
                    for (int i = 0; i < handle.numSegments(); i++) {
                        BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                        handle.invalidateSegmentCache(i);
                    }

                    // The call that first recompiles under the override only warms up and
                    // compiles the segment; it does not itself run the MLIR lane. Settle on a
                    // call proven to have actually executed it before asserting on the output.
                    INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                            () -> sd.output(placeholders, out.name()).get(out.name()), c.toString());

                    assertEquals(c.outputFloatDtype, actual.dataType(), c + ": dtype");
                    assertArrayEquals(expected.shape(), actual.shape(), c + ": shape");

                    if (c.outputFloatDtype == DataType.DOUBLE) {
                        double[] expectedD = expected.data().asDouble();
                        double[] actualD = actual.dup().data().asDouble();
                        assertArrayEquals(expectedD, actualD,
                                c + ": compiled output is not exact with native. native=" + Arrays.toString(expectedD)
                                        + " compiled=" + Arrays.toString(actualD));
                    } else {
                        float[] expectedF = expected.data().asFloat();
                        float[] actualF = actual.dup().data().asFloat();
                        assertArrayEquals(expectedF, actualF,
                                c + ": compiled output is not exact with native. native=" + Arrays.toString(expectedF)
                                        + " compiled=" + Arrays.toString(actualF));
                    }

                    String diagnostics = DspDiagnostics.getJsonReport();
                    assertLaneGeneratedWhenMlirCompiled(handle, rowName(c.op), c.toString(), diagnostics);
                } finally {
                    selectOutputFloat(previousFloat);
                    InferenceSession.setDynamicShapePlanEnabled(previousDsp);
                }
            } finally {
                expected.close();
            }
        } finally {
            input.close();
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("aggCases")
    @Order(4)
    void aggregateComputeTritonBitExact(AggCase c) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "Triton integer-input aggregate parity targets native CUDA");
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton unavailable -- skipping");

        INDArray input = fromAggBits(c.inputDtype, c.data, c.shape);
        Environment env = Nd4j.getEnvironment();
        DataType previousFloat = selectOutputFloat(c.outputFloatDtype);
        try {
            Map<String, INDArray> placeholders = new HashMap<>();
            placeholders.put("x", input);

            float[] referenceF = null;
            double[] referenceD = null;
            try (INDArray ref = nativeAggReference(c, input)) {
                assertEquals(c.outputFloatDtype, ref.dataType(), c + ": reference dtype sanity (AggregateType<Z>)");
                if (c.outputFloatDtype == DataType.DOUBLE) {
                    referenceD = ref.data().asDouble();
                } else {
                    referenceF = ref.data().asFloat();
                }
            }

            boolean compileAllBefore = env.tritonCompileAll();
            boolean alwaysCompileBefore = env.tritonAlwaysCompile();
            String includeBefore = env.tritonIncludeTypes();
            try {
                env.setTritonCompileAll(true);
                env.setTritonAlwaysCompile(true);
                env.setTritonIncludeTypes(TRITON_INCLUDE_TYPES);
                try (SameDiff tritonGraph = SameDiff.create()) {
                    SDVariable x = tritonGraph.placeHolder("x", c.inputDtype, c.shape);
                    SDVariable out = applyAgg(c.op, tritonGraph, x, c.keepDims, c.axes);
                    tritonGraph.setOutputs(out.name());
                    tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);

                    for (int step = 0; step < TRITON_STEPS; step++) {
                        INDArray actual = tritonGraph.output(placeholders, out.name()).get(out.name()).dup();
                        if (c.outputFloatDtype == DataType.DOUBLE) {
                            assertArrayEquals(referenceD, actual.data().asDouble(), c + " step " + step
                                    + ": Triton integer/bool-input aggregate reduction must match native bit for bit");
                        } else {
                            assertArrayEquals(referenceF, actual.data().asFloat(), c + " step " + step
                                    + ": Triton integer/bool-input aggregate reduction must match native bit for bit");
                        }
                    }

                    assertTritonIsland(c.toString(), tritonGraph,
                            rowName(c.op) + " over " + c.inputDtype + " input must compile on the Triton lane "
                                    + "with its OUTPUT_AGGREGATE float accumulator");
                }
            } finally {
                env.setTritonCompileAll(compileAllBefore);
                env.setTritonAlwaysCompile(alwaysCompileBefore);
                env.setTritonIncludeTypes(includeBefore);
            }
        } finally {
            selectOutputFloat(previousFloat);
            input.close();
        }
    }

    @Test
    @Order(6)
    void everyAggregateReductionRowLaneRan() {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR lane targets the native CPU backend");
        Set<String> expectedRows = new HashSet<>(Arrays.asList(
                "reduce_mean", "reduce_norm1", "reduce_norm2", "reduce_sqnorm", "reduce_norm_max"));
        Set<String> missing = new HashSet<>(expectedRows);
        missing.removeAll(LANE_GENERATED_ROWS);
        assertTrue(missing.isEmpty(),
                "OUTPUT_AGGREGATE integer-input REDUCTION rows never generated from their KernelSpec by the "
                        + "CPU-MLIR lane (CpuKernelExprLane.cpp) in any case: " + missing + " -- either "
                        + "MlirCpuGraphBackend never resolved on this build, or those rows declined for every "
                        + "integer input tried.");
    }

    // ── Shared harness ─────────────────────────────────────────────────────────────────

    /**
     * Only when the DSP handle shows "MLIR CPU JIT" actually compiled this op's segment does the
     * CpuKernelExprLane generation diagnostic become mandatory; oneDNN/ACL (or plain native
     * fallback) winning resolution for this op is not a lane failure.
     */
    private static void assertLaneGeneratedWhenMlirCompiled(DspHandle handle, String rowName, String caseLabel,
            String diagnosticJson) {
        boolean mlirCompiledThisOp = false;
        if (handle != null && handle.isCompiled()) {
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                if (backend != null && backend.contains("MLIR")) {
                    mlirCompiledThisOp = true;
                    break;
                }
            }
        }
        if (!mlirCompiledThisOp) return;

        Matcher matcher = LANE_GENERATED.matcher(diagnosticJson == null ? "" : diagnosticJson);
        while (matcher.find()) {
            if (matcher.group(2).equals(rowName)) {
                LANE_GENERATED_ROWS.add(rowName);
                return;
            }
        }
        fail(caseLabel + ": MLIR CPU JIT compiled this op's segment but no slot was generated from KernelSpec "
                + rowName + " through CpuKernelExprLane. Diagnostics: " + diagnosticJson);
    }

    /** Asserts the Triton-mode graph compiled at least one Triton island for the row under test. */
    private static void assertTritonIsland(String label, SameDiff tritonGraph, String reason) {
        int islands = 0;
        DspDebugger.PlanReport report = DspDebugger.attach(tritonGraph).analyzePlan();
        for (int seg = 0; seg < report.numSegments; seg++) {
            islands += DspPlanAssertions.getSegmentIslandUnitCount(tritonGraph, seg);
        }
        assertTrue(islands > 0, label + ": " + reason);
    }
}
