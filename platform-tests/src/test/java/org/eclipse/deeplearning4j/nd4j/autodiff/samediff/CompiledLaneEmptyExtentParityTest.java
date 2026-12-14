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

import java.nio.ByteBuffer;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.function.Supplier;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.enums.Mode;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.RandomOp;
import org.nd4j.linalg.api.ops.ReduceOp;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.reduce.same.Sum;
import org.nd4j.linalg.api.ops.impl.shape.Concat;
import org.nd4j.linalg.api.ops.impl.transforms.Pad;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.AddOp;
import org.nd4j.linalg.api.ops.random.impl.UniformDistribution;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Compiled graph lanes (Triton, Vulkan, CPU-MLIR) must ADMIT zero-element
 * (empty-extent) operands exactly like native CPU/CUDA, rather than declining the op/segment --
 * this is a feature gap being closed, not a decline being justified. No fallback: a lane either
 * compiles the empty-extent case correctly (skipping the kernel launch when there is zero work,
 * never skipping admission), or this test fails.
 *
 * <p>Five scenarios, run once per reachable compiled lane:
 * <ol>
 *   <li>elementwise add of two [3,0] operands -- a zero-element MAP row must be admitted, and
 *       (for a GPU lane) must not launch a kernel over zero elements;</li>
 *   <li>{@code reduce_sum} of a [0,4] input over axis 0 -- a non-empty output ([4]) folded from
 *       an empty axis must come out as the fold identity (zeros), per the shared
 *       {@code kernelspec::admitStreamedReduce}/{@code admitReduce} contract (only an INDEX
 *       monoid with a non-empty output has no native position to report; plain SUM does not);</li>
 *   <li>{@code pad} CONSTANT on a [3,0] input with paddings {@code [[0,0],[1,1]]} -- a non-empty
 *       output ([3,2]) that is entirely the pad value, written without ever reading the empty
 *       input;</li>
 *   <li>{@code concat} of a [2,0] and a [2,3] member along axis 1 -- the empty member
 *       contributes zero elements to the concatenated axis and the result equals the non-empty
 *       member exactly;</li>
 *   <li>{@code random_uniform} of shape {@code [0]} -- draws nothing, so the generator's
 *       {@code rootState()}/{@code nodeState()} must be bit-identical before and after, exactly
 *       like native (ADR-0126): {@code rewindH} is not a no-op for {@code steps == 0}, so the
 *       advance call itself -- not just its argument -- must be skipped.</li>
 * </ol>
 *
 * <p>CPU-MLIR cases follow {@link CpuMlirLayoutContractTest}/{@link CpuMlirParallelLoweringTest}'s
 * established harness exactly: {@code eagerHelpersOff} (oracle = DSP disabled + native helpers
 * disabled) vs {@code compiledMlirCpu} ({@code BackendPlanManager.setSegmentBackendOverride} to
 * "MLIR CPU JIT" after a warm-up execution, verified via {@code DspHandle.segmentCompiledBackend}).
 *
 * <p>Triton cases follow {@link TritonLayoutRowParityTest}'s harness: oracle =
 * {@code InferenceSession.setDynamicShapePlanEnabled(false)} + {@code Environment.allowHelpers(false)},
 * actual = {@code tritonCompileAll}/{@code tritonAlwaysCompile} + an explicit
 * {@code tritonIncludeTypes} token + {@code GraphExecutionMode.TRITON}, verified via
 * {@code DspPlanAssertions.assertAllSegmentsCompiledWith(sd, "Triton GPU", ...)}. Per project
 * convention Triton is multi-backend, not CUDA-only: the only availability gate is
 * {@code NativeOps.isTritonAvailable()}.
 *
 * <p>Vulkan cases follow {@link org.eclipse.deeplearning4j.nd4j.backends.VulkanGeneralOpCoverageTest}'s
 * harness: Vulkan is its own standalone ND4J backend (not a DSP lane layered on top of CPU/CUDA
 * in the same JVM), so its cases run the op directly through {@code Nd4j.getExecutioner()} and are
 * gated on {@code Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN}. Under the
 * two backends this suite is normally run with ({@code nd4j-native}, {@code nd4j-cuda-12.9}) these
 * cases are skipped by that guard; they are exercised by running this class under a Vulkan-backend
 * build.
 */
@Tag("dsp")
public class CompiledLaneEmptyExtentParityTest {

    private static final String MLIR_CPU = "MLIR CPU JIT";
    private static final String TRITON_GPU = "Triton GPU";

    // ───────────────────────── shared helpers ─────────────────────────

    private static Environment env() {
        return Nd4j.getEnvironment();
    }

    /** Oracle: DSP disabled, native platform helpers disabled. Same convention as
     *  {@code CpuMlirLayoutContractTest#eagerHelpersOff} / {@code TritonLayoutRowParityTest}. */
    private static INDArray eagerHelpersOff(Supplier<SameDiff> graphFactory,
                                             Map<String, INDArray> feeds, String outputName) {
        Environment env = env();
        boolean previousHelpersAllowed = env.helpersAllowed();
        boolean previousDspEnabled = InferenceSession.isDynamicShapePlanEnabled();
        env.allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = graphFactory.get()) {
            return sd.output(feeds, outputName).get(outputName).dup();
        } finally {
            env.allowHelpers(previousHelpersAllowed);
            InferenceSession.setDynamicShapePlanEnabled(previousDspEnabled);
        }
    }

    /** Runs {@code graphFactory} through DSP, forces every segment onto the MLIR CPU JIT
     *  backend, and returns the output after the override has taken effect. Identical to
     *  {@code CpuMlirLayoutContractTest#compiledMlirCpu}. */
    private static INDArray compiledMlirCpu(Supplier<SameDiff> graphFactory,
                                             Map<String, INDArray> feeds, String outputName, String context) {
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graphFactory.get()) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            sd.output(feeds, outputName).get(outputName);

            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, context + " warm-up before MLIR override");
            DspPlanCompilation.requireSegmentBackend(handle, MLIR_CPU);

            for (int i = 0; i < handle.numSegments(); i++) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, MLIR_CPU);
                handle.invalidateSegmentCache(i);
            }

            // The call right after override+invalidate only commits the warmup output and
            // defers the MLIR-compiled execution to the next call: DSP applies at most one
            // per-invocation action per call (NativeDynamicShapePlan_segments.cpp's
            // invocationSatisfiedByWarmup). DspPlanCompilation#executeUntilLaneExecuted is the
            // shared (bounded) settle loop that waits for real execution instead of accepting
            // the warmup-only commit.
            INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> sd.output(feeds, outputName).get(outputName).dup(), context);

            boolean compiledByMlir = false;
            StringBuilder backends = new StringBuilder();
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                backends.append(i).append('=').append(backend).append("; ");
                assertEmittedSegment(handle, i);
                compiledByMlir = true;
            }
            assertTrue(compiledByMlir, context + ": segment must be compiled by " + MLIR_CPU
                    + ", not a fallback. Segments: " + backends);
            return actual;
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void assertEmittedSegment(DspHandle handle, int segment) {
        String backend = handle.segmentCompiledBackend(segment);
        String audit = handle.segmentCompilationAudit(segment);
        assertTrue(backend != null && backend.contains(MLIR_CPU),
                "segment " + segment + " did not compile in CPU lane: " + backend + " audit=" + audit);
        assertTrue(audit != null && audit.contains("\"wasCompiled\":true")
                        && !audit.contains("\"wasCompiled\":false"),
                "segment " + segment + " audit does not show a clean compile: " + audit);
    }

    private static void assertRawBitEqual(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        assertEquals(expected.length(), actual.length(), context + ": length");
        // Empty NDArrays legitimately have no DataBuffer. Shape and dtype are
        // their complete value; never dereference or manufacture empty storage.
        if (expected.length() == 0) {
            assertTrue(actual.isEmpty(), context + ": empty result");
            return;
        }
        try (INDArray e = expected.dup('c'); INDArray a = actual.dup('c')) {
            ByteBuffer eb = e.data().asNio();
            ByteBuffer ab = a.data().asNio();
            int bytes = Math.toIntExact(e.length() * e.dataType().width());
            for (int i = 0; i < bytes; ++i) {
                assertEquals(eb.get(i), ab.get(i), context + ": raw storage byte " + i);
            }
        }
    }

    private static void assumeTritonAvailable() {
        // Triton CPU/CUDA lanes are not present on the standalone Vulkan backend.
        assumeTrue(Nd4j.getExecutioner().type() != OpExecutioner.ExecutionerType.VULKAN
                        && Nd4j.getNativeOps().isTritonAvailable(),
                "Triton unavailable -- skipping");
    }

    private static void assumeVulkanActive() {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN,
                "Needs the Vulkan backend");
    }

    /** Native SLOT_BY_SLOT reference (DSP off, helpers off) vs GraphExecutionMode.TRITON.
     *  Never forces a GraphExecutionMode on the oracle side -- that would still route through
     *  DSP, which is not an independent reference. Same convention as
     *  {@code TritonLayoutRowParityTest#assertTritonMatchesNative}. */
    private static void assertTritonMatchesNative(String label, String includeTypes,
            Supplier<SameDiff> factory, Supplier<Map<String, INDArray>> placeholders, String opName,
            boolean requireCompiledOnTriton) {
        Environment env = env();
        INDArray expected = eagerHelpersOff(factory, placeholders.get(), "out");

        boolean compileAllBefore = env.tritonCompileAll();
        boolean alwaysCompileBefore = env.tritonAlwaysCompile();
        String includeBefore = env.tritonIncludeTypes();
        boolean dspBefore = InferenceSession.isDynamicShapePlanEnabled();
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            env.setTritonCompileAll(true);
            env.setTritonAlwaysCompile(true);
            env.setTritonIncludeTypes(includeTypes);
            try (SameDiff tritonGraph = factory.get()) {
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                final int tritonSteps = 4;
                for (int step = 0; step < tritonSteps; step++) {
                    INDArray actual = tritonGraph.output(placeholders.get(), "out").get("out");
                    assertRawBitEqual(expected, actual, label + " step=" + step);
                }
                if (requireCompiledOnTriton) {
                    assertRanUnderDsp(label + " (" + opName + ")", tritonGraph, opName);
                }
            }
        } finally {
            env.setTritonCompileAll(compileAllBefore);
            env.setTritonAlwaysCompile(alwaysCompileBefore);
            env.setTritonIncludeTypes(includeBefore);
            InferenceSession.setDynamicShapePlanEnabled(dspBefore);
        }
    }

    private static void assertRanUnderDsp(String label, SameDiff tritonGraph, String opName) {
        DspPlanAssertions.assertOpPresentInPlan(tritonGraph, opName, label);
        String expectedBackend = Nd4j.backends().isCudaAvailable() ? TRITON_GPU : "Triton CPU";
        DspPlanAssertions.assertAllSegmentsCompiledWith(tritonGraph, expectedBackend, label);
        DspPlanAssertions.assertPhaseReached(tritonGraph, PlanPhase.SHAPES_FROZEN, label);
        DspPlanAssertions.assertNoPhaseContractViolations(tritonGraph, label);
    }

    private static Map<String, INDArray> feeds(String name, INDArray value) {
        Map<String, INDArray> m = new LinkedHashMap<>();
        m.put(name, value.dup());
        return m;
    }

    // ───────────────────────── (1) elementwise add of empty operands ─────────────────────────

    private static SameDiff addEmptyGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 0);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, 3, 0);
        x.add("out", y);
        sd.setOutputs("out");
        return sd;
    }

    private static Map<String, INDArray> addEmptyFeeds() {
        Map<String, INDArray> m = new LinkedHashMap<>();
        m.put("x", Nd4j.create(DataType.FLOAT, 3, 0));
        m.put("y", Nd4j.create(DataType.FLOAT, 3, 0));
        return m;
    }

    @Test
    void cpuMlirElementwiseAddEmptyOperandsIsAdmitted() {
        INDArray expected = eagerHelpersOff(CompiledLaneEmptyExtentParityTest::addEmptyGraph,
                addEmptyFeeds(), "out");
        INDArray actual = compiledMlirCpu(CompiledLaneEmptyExtentParityTest::addEmptyGraph,
                addEmptyFeeds(), "out", "elementwise add of [3,0]+[3,0]");
        assertRawBitEqual(expected, actual, "add[3,0]+[3,0] on " + MLIR_CPU);
        assertEquals(0, actual.length(), "add[3,0]+[3,0] must stay zero-element");
    }

    @Test
    void tritonElementwiseAddEmptyOperandsIsAdmitted() {
        assumeTritonAvailable();
        assertTritonMatchesNative("add[3,0]+[3,0]", "ELEMENTWISE",
                CompiledLaneEmptyExtentParityTest::addEmptyGraph, CompiledLaneEmptyExtentParityTest::addEmptyFeeds,
                "add", true);
    }

    @Test
    void vulkanElementwiseAddEmptyOperandsIsAdmitted() {
        assumeVulkanActive();
        try (INDArray x = Nd4j.create(DataType.FLOAT, 3, 0);
             INDArray y = Nd4j.create(DataType.FLOAT, 3, 0);
             INDArray out = Nd4j.create(DataType.FLOAT, 3, 0)) {
            Nd4j.getExecutioner().exec((CustomOp) new AddOp(x, y, out));
            assertArrayEquals(new long[]{3, 0}, out.shape(), "add[3,0]+[3,0] on Vulkan");
        }
    }

    // ───────────────────────── (2) reduce_sum over an empty axis ─────────────────────────

    private static SameDiff reduceEmptyAxisGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 0, 4);
        x.sum("out", false, 0);
        sd.setOutputs("out");
        return sd;
    }

    private static Map<String, INDArray> reduceEmptyAxisFeeds() {
        return feeds("x", Nd4j.create(DataType.FLOAT, 0, 4));
    }

    @Test
    void cpuMlirReduceSumOverEmptyAxisYieldsZeros() {
        INDArray expected = eagerHelpersOff(CompiledLaneEmptyExtentParityTest::reduceEmptyAxisGraph,
                reduceEmptyAxisFeeds(), "out");
        INDArray actual = compiledMlirCpu(CompiledLaneEmptyExtentParityTest::reduceEmptyAxisGraph,
                reduceEmptyAxisFeeds(), "out", "reduce_sum([0,4], axis=0)");
        assertRawBitEqual(expected, actual, "reduce_sum([0,4], axis=0) on " + MLIR_CPU);
        assertArrayEquals(new long[]{4}, actual.shape(), "reduce_sum([0,4], axis=0) output shape");
        for (long i = 0; i < actual.length(); i++) {
            assertEquals(0.0, actual.getDouble(i), "reduce_sum over an empty axis must fold to zero at " + i);
        }
    }

    @Test
    void tritonReduceSumOverEmptyAxisYieldsZeros() {
        assumeTritonAvailable();
        assertTritonMatchesNative("reduce_sum([0,4], axis=0)", "REDUCTION",
                CompiledLaneEmptyExtentParityTest::reduceEmptyAxisGraph,
                CompiledLaneEmptyExtentParityTest::reduceEmptyAxisFeeds, "reduce_sum", true);
    }

    @Test
    void vulkanReduceSumOverEmptyAxisYieldsZeros() {
        assumeVulkanActive();
        try (INDArray x = Nd4j.create(DataType.FLOAT, 0, 4);
             INDArray out = Nd4j.create(DataType.FLOAT, 4)) {
            Nd4j.getExecutioner().exec((ReduceOp) new Sum(x, out, false, 0));
            assertArrayEquals(new long[]{4}, out.shape(), "reduce_sum([0,4], axis=0) on Vulkan");
            for (long i = 0; i < out.length(); i++) {
                assertEquals(0.0, out.getDouble(i), "reduce_sum over an empty axis on Vulkan at " + i);
            }
        }
    }

    // ───────────────────── (3) PAD CONSTANT: empty input, non-empty output ─────────────────────

    private static final double PAD_VALUE = 7.0;

    private static SameDiff padEmptyInputGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.placeHolder("x", DataType.FLOAT, 3, 0);
        SDVariable padding = sd.constant(Nd4j.createFromArray(new int[][]{{0, 0}, {1, 1}}));
        SDVariable out = new Pad(sd, in, padding, Pad.Mode.CONSTANT, PAD_VALUE).outputVariable();
        sd.updateVariableNameAndReference(out, "out");
        sd.setOutputs("out");
        return sd;
    }

    private static Map<String, INDArray> padEmptyInputFeeds() {
        return feeds("x", Nd4j.create(DataType.FLOAT, 3, 0));
    }

    @Test
    void cpuMlirPadConstantEmptyInputNonEmptyOutputIsAllPadValue() {
        INDArray expected = eagerHelpersOff(CompiledLaneEmptyExtentParityTest::padEmptyInputGraph,
                padEmptyInputFeeds(), "out");
        INDArray actual = compiledMlirCpu(CompiledLaneEmptyExtentParityTest::padEmptyInputGraph,
                padEmptyInputFeeds(), "out", "pad CONSTANT [3,0] -> [3,2]");
        assertRawBitEqual(expected, actual, "pad CONSTANT [3,0]->[3,2] on " + MLIR_CPU);
        assertArrayEquals(new long[]{3, 2}, actual.shape(), "pad CONSTANT [3,0]->[3,2] output shape");
        for (long i = 0; i < actual.length(); i++) {
            assertEquals(PAD_VALUE, actual.getDouble(i), "pad CONSTANT output element " + i + " must be the pad value");
        }
    }

    @Test
    void tritonPadConstantEmptyInputNonEmptyOutputIsAllPadValue() {
        assumeTritonAvailable();
        assertTritonMatchesNative("pad CONSTANT [3,0]->[3,2]", "DATA_MOVEMENT",
                CompiledLaneEmptyExtentParityTest::padEmptyInputGraph,
                CompiledLaneEmptyExtentParityTest::padEmptyInputFeeds, "pad", true);
    }

    @Test
    void vulkanPadConstantEmptyInputNonEmptyOutputIsAllPadValue() {
        assumeVulkanActive();
        try (INDArray x = Nd4j.create(DataType.FLOAT, 3, 0);
             INDArray padding = Nd4j.createFromArray(new int[][]{{0, 0}, {1, 1}})) {
            Pad padOp = new Pad(x, padding, Mode.CONSTANT, PAD_VALUE);
            Nd4j.getExecutioner().exec((CustomOp) padOp);
            INDArray out = padOp.getOutputArgument(0);
            assertArrayEquals(new long[]{3, 2}, out.shape(), "pad CONSTANT [3,0]->[3,2] on Vulkan");
            for (long i = 0; i < out.length(); i++) {
                assertEquals(PAD_VALUE, out.getDouble(i), "pad CONSTANT output element " + i + " on Vulkan");
            }
        }
    }

    // ───────────────────────── (4) concat with an empty member ─────────────────────────

    private static INDArray concatNonEmptyMember() {
        INDArray b = Nd4j.create(DataType.FLOAT, 2, 3);
        for (int r = 0; r < 2; r++) {
            for (int c = 0; c < 3; c++) {
                b.putScalar(r, c, 1.0 + r * 3 + c);
            }
        }
        return b;
    }

    private static SameDiff concatEmptyMemberGraph() {
        SameDiff sd = SameDiff.create();
        SDVariable a = sd.placeHolder("a", DataType.FLOAT, 2, 0);
        SDVariable b = sd.placeHolder("b", DataType.FLOAT, 2, 3);
        sd.concat("out", 1, a, b);
        sd.setOutputs("out");
        return sd;
    }

    private static Map<String, INDArray> concatEmptyMemberFeeds() {
        Map<String, INDArray> m = new LinkedHashMap<>();
        m.put("a", Nd4j.create(DataType.FLOAT, 2, 0));
        m.put("b", concatNonEmptyMember());
        return m;
    }

    @Test
    void cpuMlirConcatWithEmptyMemberEqualsNonEmptyMember() {
        INDArray expected = eagerHelpersOff(CompiledLaneEmptyExtentParityTest::concatEmptyMemberGraph,
                concatEmptyMemberFeeds(), "out");
        INDArray actual = compiledMlirCpu(CompiledLaneEmptyExtentParityTest::concatEmptyMemberGraph,
                concatEmptyMemberFeeds(), "out", "concat([2,0],[2,3], axis=1)");
        assertRawBitEqual(expected, actual, "concat([2,0],[2,3], axis=1) on " + MLIR_CPU);
        try (INDArray b = concatNonEmptyMember()) {
            assertRawBitEqual(b, actual, "concat result must equal the non-empty member exactly");
        }
    }

    @Test
    void tritonConcatWithEmptyMemberEqualsNonEmptyMember() {
        assumeTritonAvailable();
        assertTritonMatchesNative("concat([2,0],[2,3], axis=1)", "CONCAT",
                CompiledLaneEmptyExtentParityTest::concatEmptyMemberGraph,
                CompiledLaneEmptyExtentParityTest::concatEmptyMemberFeeds, "concat", true);
    }

    @Test
    void vulkanConcatWithEmptyMemberEqualsNonEmptyMember() {
        assumeVulkanActive();
        try (INDArray a = Nd4j.create(DataType.FLOAT, 2, 0);
             INDArray b = concatNonEmptyMember()) {
            Concat concatOp = new Concat(new INDArray[]{a, b}, 1);
            Nd4j.getExecutioner().exec((CustomOp) concatOp);
            INDArray out = concatOp.getOutputArgument(0);
            assertArrayEquals(new long[]{2, 3}, out.shape(), "concat([2,0],[2,3]) on Vulkan");
            assertRawBitEqual(b, out, "concat result on Vulkan must equal the non-empty member exactly");
        }
    }

    // ───────────── (5) random_uniform of shape [0]: RNG state unchanged ─────────────

    private static SameDiff randomUniformZeroShapeGraph() {
        SameDiff sd = SameDiff.create();
        sd.random.uniform("out", 0.0, 1.0, DataType.FLOAT, 0L);
        sd.setOutputs("out");
        return sd;
    }

    @Test
    void cpuMlirRandomUniformZeroShapeLeavesRngStateUnchanged() {
        long seed = 12345L;

        Nd4j.getRandom().setSeed(seed);
        long expectedRootBefore = Nd4j.getRandom().rootState();
        long expectedNodeBefore = Nd4j.getRandom().nodeState();
        INDArray expectedOut = eagerHelpersOff(CompiledLaneEmptyExtentParityTest::randomUniformZeroShapeGraph,
                Map.of(), "out");
        long expectedRootAfter = Nd4j.getRandom().rootState();
        long expectedNodeAfter = Nd4j.getRandom().nodeState();
        assertEquals(expectedRootBefore, expectedRootAfter, "native: rootState must be unchanged by a size-0 draw");
        assertEquals(expectedNodeBefore, expectedNodeAfter, "native: nodeState must be unchanged by a size-0 draw");

        Nd4j.getRandom().setSeed(seed);
        long actualRootBefore = Nd4j.getRandom().rootState();
        long actualNodeBefore = Nd4j.getRandom().nodeState();
        INDArray actualOut = compiledMlirCpu(CompiledLaneEmptyExtentParityTest::randomUniformZeroShapeGraph,
                Map.of(), "out", "random_uniform(shape=[0])");
        long actualRootAfter = Nd4j.getRandom().rootState();
        long actualNodeAfter = Nd4j.getRandom().nodeState();

        assertRawBitEqual(expectedOut, actualOut, "random_uniform(shape=[0]) on " + MLIR_CPU);
        assertEquals(actualRootBefore, actualRootAfter,
                MLIR_CPU + ": rootState must be unchanged by a size-0 draw");
        assertEquals(actualNodeBefore, actualNodeAfter,
                MLIR_CPU + ": nodeState must be unchanged by a size-0 draw");
        assertEquals(expectedRootBefore, actualRootBefore, "rootState before must match native (same seed)");
        assertEquals(expectedNodeBefore, actualNodeBefore, "nodeState before must match native (same seed)");
    }

    @Test
    void tritonRandomUniformZeroShapeLeavesRngStateUnchanged() {
        assumeTritonAvailable();
        long seed = 12345L;

        Nd4j.getRandom().setSeed(seed);
        long expectedRootBefore = Nd4j.getRandom().rootState();
        long expectedNodeBefore = Nd4j.getRandom().nodeState();
        INDArray expectedOut = eagerHelpersOff(CompiledLaneEmptyExtentParityTest::randomUniformZeroShapeGraph,
                Map.of(), "out");
        long expectedRootAfter = Nd4j.getRandom().rootState();
        long expectedNodeAfter = Nd4j.getRandom().nodeState();
        assertEquals(expectedRootBefore, expectedRootAfter, "native: rootState must be unchanged by a size-0 draw");
        assertEquals(expectedNodeBefore, expectedNodeAfter, "native: nodeState must be unchanged by a size-0 draw");

        Environment env = env();
        boolean compileAllBefore = env.tritonCompileAll();
        boolean alwaysCompileBefore = env.tritonAlwaysCompile();
        String includeBefore = env.tritonIncludeTypes();
        boolean dspBefore = InferenceSession.isDynamicShapePlanEnabled();
        try {
            InferenceSession.setDynamicShapePlanEnabled(true);
            env.setTritonCompileAll(true);
            env.setTritonAlwaysCompile(true);
            // Broad union: random_uniform's own KernelSectionType is not pinned down by any
            // existing Triton test, so this does not hard-require the op to compile under
            // Triton specifically -- DSP may legitimately route it natively within an otherwise
            // Triton-enabled plan. The assertion that matters here is state/value parity.
            env.setTritonIncludeTypes("ELEMENTWISE,REDUCTION,SHAPE_MANIP,CONCAT,SPLIT,TILE");
            try (SameDiff tritonGraph = randomUniformZeroShapeGraph()) {
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                Nd4j.getRandom().setSeed(seed);
                long actualRootBefore = Nd4j.getRandom().rootState();
                long actualNodeBefore = Nd4j.getRandom().nodeState();
                INDArray actualOut = tritonGraph.output(Map.of(), "out").get("out").dup();
                long actualRootAfter = Nd4j.getRandom().rootState();
                long actualNodeAfter = Nd4j.getRandom().nodeState();

                assertRawBitEqual(expectedOut, actualOut, "random_uniform(shape=[0]) under GraphExecutionMode.TRITON");
                assertEquals(actualRootBefore, actualRootAfter,
                        "Triton-enabled plan: rootState must be unchanged by a size-0 draw");
                assertEquals(actualNodeBefore, actualNodeAfter,
                        "Triton-enabled plan: nodeState must be unchanged by a size-0 draw");
                assertEquals(expectedRootBefore, actualRootBefore, "rootState before must match native (same seed)");
                assertEquals(expectedNodeBefore, actualNodeBefore, "nodeState before must match native (same seed)");
            }
        } finally {
            env.setTritonCompileAll(compileAllBefore);
            env.setTritonAlwaysCompile(alwaysCompileBefore);
            env.setTritonIncludeTypes(includeBefore);
            InferenceSession.setDynamicShapePlanEnabled(dspBefore);
        }
    }

    @Test
    void vulkanRandomUniformZeroShapeLeavesRngStateUnchanged() {
        assumeVulkanActive();
        long seed = 12345L;

        Nd4j.getRandom().setSeed(seed);
        long rootBefore = Nd4j.getRandom().rootState();
        long nodeBefore = Nd4j.getRandom().nodeState();
        try (INDArray z = Nd4j.create(DataType.FLOAT, 0)) {
            Nd4j.getExecutioner().exec((RandomOp) new UniformDistribution(z, 1.0));
            assertEquals(0, z.length(), "random_uniform(shape=[0]) on Vulkan must stay zero-element");
        }
        long rootAfter = Nd4j.getRandom().rootState();
        long nodeAfter = Nd4j.getRandom().nodeState();
        assertEquals(rootBefore, rootAfter, "Vulkan: rootState must be unchanged by a size-0 draw");
        assertEquals(nodeBefore, nodeAfter, "Vulkan: nodeState must be unchanged by a size-0 draw");
    }
}
