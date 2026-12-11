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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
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
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.stream.Stream;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Cross-backend gate for the actual 2-output {@code moments}
 * DynamicCustomOp (org.nd4j.linalg.api.ops.impl.reduce.Moments) riding the shared
 * multi-output REDUCTION row (KernelSpec.reduceOutputRows = {"reduce_mean",
 * "reduce_variance"}). {@link CpuMlirParallelLoweringTest}'s {@code momentsDtypeGraph}
 * family already proves CPU-MLIR EMIT bit-exact parity across dtype/axesMode/keepDims; this
 * class is the GPU-lane sibling and does not repeat the CPU-only forced-backend-override
 * checks there -- it covers three things that file does not:
 * <ul>
 *   <li>{@link #testMomentsGeneralSweepBitExactOnActiveBackend} -- a backend-agnostic
 *       bit-exact correctness sweep (dtype x axesMode x keepDims) that must pass unchanged
 *       on CPU, CUDA, or Vulkan, under {@link GraphExecutionMode#AUTO} (DSP's own lifecycle,
 *       never a forced mode);</li>
 *   <li>{@link #testMomentsCompiledOnTritonForCuda} -- CUDA-only, swept across every dtype in
 *       {@link #DTYPES}: proves the Triton lane actually EMITs both outputs (segment backend
 *       contains NVRTC/PTX/Triton, zero FALLBACK events) rather than silently running native
 *       underneath AUTO. This is the direct regression test for the admission-gate bug where
 *       TritonIRBuilder::isTritonMappable/hasTritonEmissionEntry resolved a multi-output row
 *       (reduceOutputRows non-empty, e.g. moments) by looking up the PARENT row's own name in
 *       getOpTable() -- which has no "moments" entry, only "reduce_mean"/"reduce_variance" do
 *       -- so every dtype always declined in production even though KernelLaneCoverage's typed
 *       probe reported EMIT through a separate, looser per-member check. Both gates resolve
 *       multi-output admission through the same kernelspec::admitReduceOutputMembers helper
 *       keyed on each member's own getOpTable() entry (TritonIRBuilder.cpp's two
 *       isTritonMappable overloads, TritonIRBuilder_module.cpp's hasTritonEmissionEntry), and
 *       TritonKernelExprLane.cpp's tritonTypedProbe delegates its own multi-output branch
 *       to TritonIRBuilder::isTritonMappable (the same buildKernelCoverageProbeSlot pattern the
 *       LayoutExpansion branch uses) rather than an independent structural
 *       check, so probe and production cannot disagree about a multi-output row;</li>
 *   <li>{@link #testMomentsEmitsBothOutputsOnVulkan} -- Vulkan must compile the shared
 *       member programs (sum/n and DOUBLE Welford) with independent schedules and zero fallback.
 *       MomentsMultiOutputEmitterTest additionally checks independent exact bits, GRID/BLOCK,
 *       changed-input replay and module-cache reuse.</li>
 * </ul>
 *
 * <p>"Bit-exact" here means every element widened to {@code DOUBLE} (lossless for
 * FLOAT/HALF/BFLOAT16/integer dtypes in this sweep) and compared via
 * {@code Double.doubleToRawLongBits}, mirroring {@code MomentsVarianceStdevBitParityTest}'s
 * own bit-exact convention.
 */
@Tag("dsp")
public class MomentsGpuLaneParityTest {

    /** moments.cpp's DECLARE_TYPES / Moments#calculateOutputDataTypes admit DataType::ANY on
     *  input (FP passes through, non-FP promotes to Nd4j.defaultFloatingPointType()); this
     *  sweep covers the FP-pass-through path and the integer-promotion path, matching
     *  CpuMlirParallelLoweringTest's own MOMENTS_PARITY_DTYPES. BOOL/UINT8 are
     *  intentionally left to that CPU-focused suite -- this file's purpose is proving the GPU
     *  lanes resolve each member row the same way CPU already does, not re-deriving dtype
     *  edge-case coverage from scratch. */
    private static final DataType[] DTYPES = {
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16, DataType.INT32, DataType.INT64
    };

    /** Mirrors CpuMlirParallelLoweringTest's MomentsAxesMode: IARGS (static iArgs axes, the
     *  data-only constructors), CONST_INPUT (dynamic SDVariable axes input, exercising the
     *  dynamic-axes code path distinct from the static iArgs path), EMPTY (no axes argument
     *  at all -- full-array reduction; Moments#addArgs() only emits an iArg when
     *  dimensions.length &gt; 0, so null and empty-length axes decode identically). */
    private enum AxesMode { IARGS, CONST_INPUT, EMPTY }

    private static final long ROWS = 4;
    private static final long COLS = 8;

    private static Environment env() {
        return Nd4j.getEnvironment();
    }

    private static boolean isVulkanBackend() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
    }

    private static INDArray momentsDtypeInput(DataType dtype, long rows, long cols) {
        INDArray x = Nd4j.create(dtype, rows, cols);
        for (long r = 0; r < rows; r++) {
            for (long c = 0; c < cols; c++) {
                long i = r * cols + c;
                double v = dtype.isFPType()
                        ? 10.0 + ((i * 7) % 11) * 0.0625 + (i % 5) * 0.001
                        : 10.0 + (i % 23);
                x.putScalar(new long[]{r, c}, v);
            }
        }
        return x;
    }

    private static SameDiff momentsGraph(DataType dtype, AxesMode axesMode, boolean keepDims,
            long rows, long cols) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", dtype, rows, cols);
        String[] names = {"mean", "variance"};
        SDVariable[] moments;
        switch (axesMode) {
            case IARGS:
                moments = sd.math().moments(names, x, new long[]{1}, keepDims);
                break;
            case CONST_INPUT: {
                SDVariable axes = sd.constant("axes", Nd4j.createFromArray(new long[]{1}));
                moments = sd.math().moments(names, x, axes, keepDims);
                break;
            }
            case EMPTY:
                moments = sd.math().moments(names, x, new long[0], keepDims);
                break;
            default:
                throw new IllegalArgumentException(axesMode.toString());
        }
        sd.setOutputs(moments[0].name(), moments[1].name());
        return sd;
    }

    /** Independent ground truth: the SAME graph, executed with DSP disabled and native
     *  helpers off, so neither KernelSpec/ReduceContract nor any optional platform helper is
     *  on the path -- exactly {@code CpuMlirParallelLoweringTest#eagerHelpersOff}'s convention,
     *  specialized to two named outputs. */
    private static INDArray[] eagerOracle(DataType dtype, AxesMode axesMode, boolean keepDims,
            INDArray input) {
        Environment environment = env();
        boolean previousHelpersAllowed = environment.helpersAllowed();
        boolean previousDspEnabled = InferenceSession.isDynamicShapePlanEnabled();
        environment.allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = momentsGraph(dtype, axesMode, keepDims, ROWS, COLS)) {
            Map<String, INDArray> feeds = new LinkedHashMap<>();
            feeds.put("x", input);
            Map<String, INDArray> out = sd.output(feeds, "mean", "variance");
            return new INDArray[]{out.get("mean").dup(), out.get("variance").dup()};
        } finally {
            environment.allowHelpers(previousHelpersAllowed);
            InferenceSession.setDynamicShapePlanEnabled(previousDspEnabled);
        }
    }

    private static void assertBitExact(String label, INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), label + ": shape mismatch");
        double[] e = expected.castTo(DataType.DOUBLE).dup().data().asDouble();
        double[] a = actual.castTo(DataType.DOUBLE).dup().data().asDouble();
        assertEquals(e.length, a.length, label + ": length mismatch");
        int mismatchCount = 0;
        String firstMismatch = null;
        for (int i = 0; i < e.length; i++) {
            boolean eNaN = Double.isNaN(e[i]);
            boolean aNaN = Double.isNaN(a[i]);
            boolean equal = (eNaN || aNaN) ? (eNaN == aNaN)
                    : Double.doubleToRawLongBits(e[i]) == Double.doubleToRawLongBits(a[i]);
            if (!equal) {
                mismatchCount++;
                if (firstMismatch == null) {
                    firstMismatch = String.format("index %d: expected=%s actual=%s", i, e[i], a[i]);
                }
            }
        }
        if (mismatchCount > 0) {
            fail(label + ": " + mismatchCount + "/" + e.length + " elements differ bit-exact. First mismatch -- "
                    + firstMismatch);
        }
    }

    private static final Pattern FALLBACK_EVENT = Pattern.compile("\"category\":\\s*\"FALLBACK\"");

    private static int countFallbackEvents() {
        String json = DspDiagnostics.getJsonReport();
        Matcher m = FALLBACK_EVENT.matcher(json == null ? "" : json);
        int count = 0;
        while (m.find()) count++;
        return count;
    }

    private static void beginDiagnostics() {
        DspDiagnostics.clear();
        DspDiagnostics.setCategories(DspDiagnostics.COMPILE | DspDiagnostics.FALLBACK);
        DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
    }

    static Stream<Arguments> generalSweepCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (DataType dtype : DTYPES)
            for (AxesMode axesMode : AxesMode.values())
                for (boolean keepDims : new boolean[]{true, false})
                    cases.add(Arguments.of(dtype, axesMode, keepDims));
        return cases.build();
    }

    // ───────────────────────── backend-agnostic correctness sweep ─────────────────────────

    @ParameterizedTest(name = "dtype={0} axesMode={1} keepDims={2}")
    @MethodSource("generalSweepCases")
    @DisplayName("MOMENTS: mean+variance match eager native bit-exact on whatever backend is active")
    public void testMomentsGeneralSweepBitExactOnActiveBackend(DataType dtype, AxesMode axesMode,
            boolean keepDims) {
        String label = "dtype=" + dtype + " axesMode=" + axesMode + " keepDims=" + keepDims;
        INDArray input = momentsDtypeInput(dtype, ROWS, COLS);
        INDArray[] oracle = eagerOracle(dtype, axesMode, keepDims, input);
        try {
            try (SameDiff sd = momentsGraph(dtype, axesMode, keepDims, ROWS, COLS)) {
                Map<String, INDArray> feeds = new LinkedHashMap<>();
                feeds.put("x", input);
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
                Map<String, INDArray> out = sd.output(feeds, "mean", "variance");
                assertBitExact(label + " mean", oracle[0], out.get("mean"));
                assertBitExact(label + " variance", oracle[1], out.get("variance"));
            }
        } finally {
            input.close();
            oracle[0].close();
            oracle[1].close();
        }
    }

    // ───────────────────────── CUDA: Triton must EMIT, not silently fall back ─────────────

    /** The admission-gate bug this class guards against (TritonIRBuilder::isTritonMappable /
     *  hasTritonEmissionEntry resolving "moments" through getOpTable().count(slot.ident.opName)
     *  -- a meta row with no table entry of its own, only its "reduce_mean"/"reduce_variance"
     *  members do) is dtype-independent: every probed dtype routes through the SAME member-name
     *  lookup. Sweeping the full dtype matrix here (not just FLOAT) is what actually exercises
     *  both signatures the row registers (reduceMomentsFloatSignature / Z == X, and
     *  reduceMomentsMixedInputSignature for the INT32/INT64 integer-input path) through the
     *  real admission gate, not just the structural probe KernelLaneCoverage separately reports. */
    static Stream<Arguments> tritonDtypeCases() {
        Stream.Builder<Arguments> cases = Stream.builder();
        for (DataType dtype : DTYPES) cases.add(Arguments.of(dtype));
        return cases.build();
    }

    @ParameterizedTest(name = "dtype={0}")
    @MethodSource("tritonDtypeCases")
    @DisplayName("MOMENTS: Triton lane EMITs both outputs on CUDA (zero FALLBACK, segment backend proof)")
    public void testMomentsCompiledOnTritonForCuda(DataType dtype) {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "Triton moments parity targets CUDA — skipping without CUDA");
        AxesMode axesMode = AxesMode.IARGS;
        boolean keepDims = false;
        String label = "CUDA Triton dtype=" + dtype;
        INDArray input = momentsDtypeInput(dtype, ROWS, COLS);
        INDArray[] oracle = eagerOracle(dtype, axesMode, keepDims, input);
        try {
            try (SameDiff sd = momentsGraph(dtype, axesMode, keepDims, ROWS, COLS)) {
                Map<String, INDArray> feeds = new LinkedHashMap<>();
                feeds.put("x", input);
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
                beginDiagnostics();
                try (LaneUnderTest.LanePin pin = LaneUnderTest.TRITON.pinOpsToBackend(sd, "Triton GPU", label)) {
                    for (int step = 0; step < 3; step++) {
                        Map<String, INDArray> out = sd.output(feeds, "mean", "variance");
                        assertBitExact(label + " mean step=" + step, oracle[0], out.get("mean"));
                        assertBitExact(label + " variance step=" + step, oracle[1], out.get("variance"));
                    }

                    DspHandle handle = sd.dsp();
                    assertTrue(handle.isCompiled(), label + ": plan was never compiled");
                    boolean foundTriton = false;
                    StringBuilder backends = new StringBuilder();
                    for (int i = 0; i < handle.numSegments(); i++) {
                        assertFalse(handle.isSegmentCaptureFailed(i), label + ": segment " + i + " capture failed");
                        String backend = handle.segmentCompiledBackend(i);
                        backends.append(i == 0 ? "" : ",").append(backend);
                        if (backend != null
                                && (backend.contains("Triton") || backend.contains("NVRTC") || backend.contains("PTX"))) {
                            foundTriton = true;
                        }
                    }
                    assertTrue(foundTriton, label + ": no segment sealed on NVRTC/PTX/Triton; segment backends were ["
                            + backends + "]");
                    assertEquals(0, countFallbackEvents(), label + ": expected zero DSP FALLBACK events");
                }
            }
        } finally {
            input.close();
            oracle[0].close();
            oracle[1].close();
        }
    }

    // ───────────────────────── Vulkan: both member programs must compile ──────────────────

    @Test
    @DisplayName("MOMENTS: Vulkan lane EMITs both independently scheduled outputs")
    public void testMomentsEmitsBothOutputsOnVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan emitter check — skipping on non-Vulkan backend");
        DataType dtype = DataType.FLOAT;
        AxesMode axesMode = AxesMode.IARGS;
        boolean keepDims = false;
        String label = "Vulkan dtype=" + dtype;
        INDArray input = momentsDtypeInput(dtype, ROWS, COLS);
        INDArray[] oracle = eagerOracle(dtype, axesMode, keepDims, input);
        try {
            try (SameDiff sd = momentsGraph(dtype, axesMode, keepDims, ROWS, COLS)) {
                Map<String, INDArray> feeds = new LinkedHashMap<>();
                feeds.put("x", input);
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
                beginDiagnostics();
                Map<String, INDArray> out = sd.output(feeds, "mean", "variance");
                assertBitExact(label + " mean", oracle[0], out.get("mean"));
                assertBitExact(label + " variance", oracle[1], out.get("variance"));

                DspHandle handle = sd.dsp();
                DspPlanCompilation.requireCompiled(handle, label);
                DspPlanCompilation.executeUntilLaneExecuted(handle,
                        () -> sd.output(feeds, "mean", "variance"), label);
                boolean foundVulkan = false;
                for (int s = 0; s < handle.numSegments(); ++s) {
                    assertFalse(handle.isSegmentCaptureFailed(s), label + " segment=" + s);
                    String backend = handle.segmentCompiledBackend(s);
                    String audit = handle.segmentCompilationAudit(s);
                    if (backend != null && backend.contains("Vulkan") && audit != null
                            && audit.contains("\"opName\":\"moments\",\"wasCompiled\":true")) {
                        foundVulkan = true;
                    }
                }
                assertTrue(foundVulkan, label + ": moments did not compile on Vulkan");
                assertEquals(0, countFallbackEvents(), label + ": multi-output REDUCE must not fall back");
            }
        } finally {
            input.close();
            oracle[0].close();
            oracle[1].close();
        }
    }
}
