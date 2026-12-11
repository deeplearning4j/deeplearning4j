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
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Vulkan lane analog of {@code TritonLayoutRowParityTest}'s four {@code matrix_band_part}
 * tensor-bound tests, covering the ADR-0145 three-case host-guard split for the
 * Vulkan backend: a data-dependent tensor bound must never be read back from the
 * device on a replay path, so each bound operand is routed by its
 * {@code slot.wiring.inputSourceTypes} entry into exactly one of:
 *
 * <ul>
 *   <li><b>Case i -- {@code SOURCE_CONSTANT}:</b> validated once, host-side, before the segment's
 *   first recording in {@code VulkanSegmentRecorder::buildMatrixBandPart} (which reuses
 *   {@code kernelspec::layoutRuntimeGuardMessage} for native's exact error text), then baked in
 *   for the plan's life -- never re-checked.</li>
 *   <li><b>Case ii -- {@code SOURCE_VARIABLE}/{@code SOURCE_PLACEHOLDER}:</b> the guard contract is
 *   cached in {@code VulkanSegmentRecorder::bandBoundGuardContracts_} and re-validated, host-side,
 *   on every call to {@code VulkanSegmentRecorder::refreshExternalInputBindings} (the Vulkan
 *   analog of Triton's {@code refreshArgTablesForReplay}, invoked from exactly one site:
 *   {@code graph/vulkan/NativeDynamicShapePlan.cpp:1073}) -- never on the fast-replay path that
 *   skips arg-table refresh.</li>
 *   <li><b>Case iii -- {@code SOURCE_OP_OUTPUT}:</b> declined at Vulkan admission inside
 *   {@code buildMatrixBandPart}'s dry-run ({@code vulkanGeneralOpAdmitted}), so native runs that
 *   op instead of Vulkan -- there is no sync-free way for the Vulkan lane to read a bound
 *   produced on-device by a prior op.</li>
 * </ul>
 *
 * <p>A blocking device status-word readback (D2H copy + {@code stream->synchronize()}) is banned
 * on a replay path; {@code VulkanSegmentRecorder::checkReplayStatus} performs exactly that
 * readback, and three other ops still call it directly (scatter's {@code checkIndices},
 * {@code buildReduceBp}'s axes/gradO geometry check, {@code buildPolygamma}'s domain check).
 * {@code matrix_band_part} instead uses the host-guard design described above, which keeps
 * every check host-side.
 *
 * <p>Oracle = {@code InferenceSession.setDynamicShapePlanEnabled(false)} +
 * {@code Environment.allowHelpers(false)} (forces the bare native op, independent of which lane
 * is active); actual = {@code GraphExecutionMode.VULKAN}. Unlike the Triton sibling test, no
 * {@code tritonCompileAll}/{@code tritonAlwaysCompile}/{@code tritonIncludeTypes} analog exists for
 * Vulkan admission -- {@code VulkanEnvironmentConfig}'s only compile-time knob
 * ({@code vulkanAlwaysCompile}) is a Tier-1 disk-cache bypass, not an admission gate, so setting
 * {@code GraphExecutionMode.VULKAN} is sufficient on its own.</p>
 */
@Slf4j
@Tag("dsp")
@DisplayName("Vulkan matrix_band_part tensor-bound host guards (ADR-0145 case i/ii/iii)")
class VulkanMatrixBandPartRuntimeGuardTest {

    private static final int VULKAN_STEPS = 3;

    private static boolean isVulkanBackend() {
        return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
    }

    private static void assumeVulkan() {
        assumeTrue(isVulkanBackend(), "Vulkan backend not active -- skipping (ADR-0145 Vulkan host-guard gate)");
    }

    static final class TensorBoundCase {
        final DataType dtype;
        final DataType boundDtype;

        TensorBoundCase(DataType dtype, DataType boundDtype) {
            this.dtype = dtype;
            this.boundDtype = boundDtype;
        }

        @Override
        public String toString() {
            return "tensorBound[" + dtype + " bound=" + boundDtype + "]";
        }
    }

    static Stream<TensorBoundCase> tensorBoundCases() {
        List<TensorBoundCase> cases = new ArrayList<>();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.INT}) {
            for (DataType boundDtype : new DataType[]{DataType.INT, DataType.LONG}) {
                cases.add(new TensorBoundCase(dtype, boundDtype));
            }
        }
        return cases.stream();
    }

    private static DynamicCustomOp bandPartTensorBoundOp(SameDiff sd, DataType outType, SDVariable in,
            SDVariable lower, SDVariable upper) {
        return new DynamicCustomOp("matrix_band_part", sd, new SDVariable[]{in, lower, upper}) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                return Collections.singletonList(outType);
            }
        };
    }

    /**
     * Case i: a frozen-constant bound resolves {@code inputSourceTypes} to {@code SOURCE_CONSTANT}
     * for both the lower and upper operand, so {@code buildMatrixBandPart} admits the row, validates
     * both bounds once host-side, and bakes them into the plan. Covers both integer widths
     * {@code matrix_band_part} accepts for the bound tensor (INT, LONG) against both tensor dtypes
     * under test (FLOAT, INT).
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("tensorBoundCases")
    @DisplayName("matrix_band_part (tensor-bound form, frozen constant): raw-bit exact, admitted into Vulkan")
    void testMatrixBandPartConstantBoundInRangeAdmittedIntoVulkan(TensorBoundCase c) {
        assumeVulkan();
        long[] shape = {4, 6}; // ROWS=4, COLS=6
        long lower = 1, upper = 2; // in-range: lower < ROWS(4), upper < COLS(6)
        try (INDArray input = deterministicInput(c.dtype, shape)) {
            Supplier<SameDiff> factory = () -> {
                SameDiff sd = SameDiff.create();
                SDVariable in = sd.placeHolder("input", c.dtype, shape);
                SDVariable lowerC = sd.constant("lower", Nd4j.scalar(c.boundDtype, lower));
                SDVariable upperC = sd.constant("upper", Nd4j.scalar(c.boundDtype, upper));
                SDVariable out = bandPartTensorBoundOp(sd, c.dtype, in, lowerC, upperC).outputVariable();
                sd.updateVariableNameAndReference(out, "out");
                return sd;
            };
            assertVulkanMatchesNative(c + " constant-bound in-range", factory,
                    () -> singlePlaceholder("input", input), "matrix_band_part");
        }
    }

    /**
     * Case i, out-of-range: {@code buildMatrixBandPart}'s one-time host-side check must raise
     * native's exact {@code matrix_band_part.cpp} message and must never admit the row into a
     * replayable Vulkan segment.
     */
    @Test
    @DisplayName("matrix_band_part (tensor-bound form, frozen constant): out-of-range bound throws native's exact message (Vulkan)")
    void testMatrixBandPartConstantBoundOutOfRangeThrows() {
        assumeVulkan();
        long[] shape = {4, 6}; // ROWS=4, COLS=6
        try (SameDiff sd = SameDiff.create();
             INDArray input = deterministicInput(DataType.FLOAT, shape)) {
            SDVariable in = sd.placeHolder("input", DataType.FLOAT, shape);
            SDVariable lowerC = sd.constant("lower", Nd4j.scalar(DataType.INT, 5L)); // ROWS + 1: out of range
            SDVariable upperC = sd.constant("upper", Nd4j.scalar(DataType.INT, 1L));
            SDVariable out = bandPartTensorBoundOp(sd, DataType.FLOAT, in, lowerC, upperC).outputVariable();
            sd.updateVariableNameAndReference(out, "out");
            sd.setGraphExecutionMode(GraphExecutionMode.VULKAN);

            RuntimeException thrown = assertThrows(RuntimeException.class,
                    () -> sd.output(singlePlaceholder("input", input), "out"),
                    "an out-of-range frozen-constant bound must throw, not compute");
            assertTrue(causeChainText(thrown).contains("lower diagonal count"),
                    "expected native's lower-bound message, got: " + causeChainText(thrown));
        }
    }

    /**
     * Case ii: a placeholder-sourced bound resolves {@code inputSourceTypes} to
     * {@code SOURCE_PLACEHOLDER}, so the row is admitted the same way a frozen-constant bound is,
     * but the guard contract is cached in {@code bandBoundGuardContracts_} and re-validated on
     * every {@code refreshExternalInputBindings} call instead of once -- a placeholder's value can
     * legitimately change between calls. The first call (in-range) must compute bit-exact against
     * an independent native reference; the second call, on the same compiled plan, with only the
     * bound changed to out-of-range, must fail that refresh closed with native's exact message and
     * must not compute a (wrong) result by reusing the first call's validated bound.
     */
    @Test
    @DisplayName("matrix_band_part (tensor-bound form, placeholder): in-range then out-of-range across two calls on the same plan (Vulkan)")
    void testMatrixBandPartPlaceholderBoundChangesBetweenCalls() {
        assumeVulkan();
        long[] shape = {4, 6}; // ROWS=4, COLS=6

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable in = sd.placeHolder("input", DataType.FLOAT, shape);
            SDVariable lowerPh = sd.placeHolder("lower", DataType.INT);
            SDVariable upperPh = sd.placeHolder("upper", DataType.INT);
            SDVariable out = bandPartTensorBoundOp(sd, DataType.FLOAT, in, lowerPh, upperPh).outputVariable();
            sd.updateVariableNameAndReference(out, "out");
            return sd;
        };

        try (INDArray input = deterministicInput(DataType.FLOAT, shape)) {
            Map<String, INDArray> firstCall = new LinkedHashMap<>();
            firstCall.put("input", input.dup());
            firstCall.put("lower", Nd4j.scalar(DataType.INT, 1));
            firstCall.put("upper", Nd4j.scalar(DataType.INT, 2));

            INDArray reference = computeNativeReference(factory, firstCall);
            try (INDArray ref = reference; SameDiff vulkanGraph = factory.get()) {
                vulkanGraph.setGraphExecutionMode(GraphExecutionMode.VULKAN);
                Map<String, INDArray> firstResult = vulkanGraph.output(firstCall, "out");
                assertBitExact("placeholder-bound in-range first call", ref, firstResult.get("out"));

                Map<String, INDArray> secondCall = new LinkedHashMap<>();
                secondCall.put("input", input.dup());
                secondCall.put("lower", Nd4j.scalar(DataType.INT, 5)); // ROWS + 1: out of range now
                secondCall.put("upper", Nd4j.scalar(DataType.INT, 2));
                RuntimeException thrown = assertThrows(RuntimeException.class,
                        () -> vulkanGraph.output(secondCall, "out"),
                        "an out-of-range placeholder bound on the second call must throw, not compute");
                assertTrue(causeChainText(thrown).contains("lower diagonal count"),
                        "expected native's lower-bound message on the second call, got: " + causeChainText(thrown));
            }
        }
    }

    /**
     * Case iii: the lower bound is {@code sd.math().abs()} of an upstream placeholder, so
     * {@code inputSourceTypes} resolves to {@code SOURCE_OP_OUTPUT} -- there is no sync-free way
     * for the Vulkan lane to read a bound produced on-device by another op, so
     * {@code buildMatrixBandPart}'s dry-run declines this row before it is ever recorded. The op
     * must still execute correctly (natively) and the end-to-end result must equal the independent
     * native reference exactly; no segment in this plan may report a Vulkan-compiled backend.
     */
    @Test
    @DisplayName("matrix_band_part (tensor-bound form, device-produced bound): Vulkan declines, falls back to native, result still exact")
    void testMatrixBandPartDeviceProducedBoundDeclinedByVulkan() {
        assumeVulkan();
        long[] shape = {4, 6};

        Supplier<SameDiff> factory = () -> {
            SameDiff sd = SameDiff.create();
            SDVariable in = sd.placeHolder("input", DataType.FLOAT, shape);
            SDVariable lowerSeed = sd.placeHolder("lowerSeed", DataType.INT);
            SDVariable lower = sd.math().abs(lowerSeed); // SOURCE_OP_OUTPUT: produced on-device by abs
            SDVariable upper = sd.constant("upper", Nd4j.scalar(DataType.INT, 2L));
            SDVariable out = bandPartTensorBoundOp(sd, DataType.FLOAT, in, lower, upper).outputVariable();
            sd.updateVariableNameAndReference(out, "out");
            return sd;
        };

        try (INDArray input = deterministicInput(DataType.FLOAT, shape)) {
            Map<String, INDArray> placeholders = new LinkedHashMap<>();
            placeholders.put("input", input.dup());
            placeholders.put("lowerSeed", Nd4j.scalar(DataType.INT, 1));

            INDArray reference = computeNativeReference(factory, placeholders);
            try (INDArray ref = reference;
                 SameDiff strictVulkanGraph = factory.get();
                 SameDiff autoGraph = factory.get()) {
                // Under strict GraphExecutionMode.VULKAN (allowsFallback=false), Vulkan declines the
                // device-produced bound via ADR-0145 case (iii) and fails closed naming the guard.
                strictVulkanGraph.setGraphExecutionMode(GraphExecutionMode.VULKAN);
                RuntimeException declined = assertThrows(RuntimeException.class,
                        () -> strictVulkanGraph.output(placeholders, "out"),
                        "strict GraphExecutionMode.VULKAN must decline device-produced matrix_band_part");
                String declinedText = causeChainText(declined);
                assertTrue(declinedText.contains("band bound operand is produced in-plan"),
                        "expected ADR-0145 case (iii) decline reason, got: " + declinedText);

                // Under GraphExecutionMode.AUTO (allowsFallback=true), Vulkan still declines matrix_band_part
                // and DSP executes matrix_band_part natively with bit-exact results. Temporarily clear any
                // process-wide -Dnd4j.dsp.graphExecutionMode=VULKAN override so AUTO is honored.
                String prevModeProp = System.getProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE);
                Map<String, INDArray> actual;
                try {
                    System.clearProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE);
                    autoGraph.setGraphExecutionMode(GraphExecutionMode.AUTO);
                    actual = autoGraph.output(placeholders, "out");
                } finally {
                    if (prevModeProp != null) {
                        System.setProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE, prevModeProp);
                    } else {
                        System.clearProperty(ND4JSystemProperties.DSP_GRAPH_EXECUTION_MODE);
                    }
                }
                assertBitExact("device-produced bound result", ref, actual.get("out"));

                DspHandle h = autoGraph.dsp();
                int numSegments = h.numSegments();
                assertTrue(numSegments > 0, "expected at least one segment");
                String bandPartBackend = h.segmentBackendName(numSegments - 1);
                assertFalse(bandPartBackend != null && bandPartBackend.toLowerCase().contains("vulkan"),
                        "matrix_band_part's device-produced bound must decline Vulkan admission -- "
                                + "the matrix_band_part segment must not report a Vulkan-compiled backend, got: "
                                + bandPartBackend);
            }
        }
    }

    // ───────────────────────── shared harness ─────────────────────────

    private static INDArray computeNativeReference(Supplier<SameDiff> factory, Map<String, INDArray> placeholders) {
        Environment env = Nd4j.getEnvironment();
        boolean helpersBefore = env.helpersAllowed();
        boolean dspBefore = InferenceSession.isDynamicShapePlanEnabled();
        try {
            env.allowHelpers(false);
            InferenceSession.setDynamicShapePlanEnabled(false);
            try (SameDiff nativeGraph = factory.get()) {
                return nativeGraph.output(placeholders, "out").get("out").dup();
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(dspBefore);
            env.allowHelpers(helpersBefore);
        }
    }

    /** Native SLOT_BY_SLOT reference (DSP off, helpers off) vs GraphExecutionMode.VULKAN, replayed
     *  {@link #VULKAN_STEPS} times -- never forces a GraphExecutionMode on the oracle side, since
     *  that would still route through DSP and would not be an independent reference. */
    private static void assertVulkanMatchesNative(String label, Supplier<SameDiff> factory,
            Supplier<Map<String, INDArray>> placeholders, String opName) {
        INDArray reference = computeNativeReference(factory, placeholders.get());
        try (INDArray ref = reference; SameDiff vulkanGraph = factory.get()) {
            vulkanGraph.setGraphExecutionMode(GraphExecutionMode.VULKAN);
            for (int step = 0; step < VULKAN_STEPS; step++) {
                Map<String, INDArray> actual = vulkanGraph.output(placeholders.get(), "out");
                assertBitExact(label + " step " + step, ref, actual.get("out"));
            }
            assertRanOnVulkan(vulkanGraph, opName, label);
        }
    }

    /** Confirms the op under test actually compiled onto the Vulkan lane (not a silent native
     *  fallback) for every segment whose compilation audit names it. */
    private static void assertRanOnVulkan(SameDiff vulkanGraph, String opName, String context) {
        DspHandle handle = vulkanGraph.dsp();
        assertTrue(handle.isCompiled(), context + ": plan never compiled");
        assertEquals(0, handle.lastExecSegmentsFailed(), context);
        boolean sawOp = false;
        for (int i = 0; i < handle.numSegments(); i++) {
            assertFalse(handle.isSegmentCaptureFailed(i), context + " segment " + i);
            String audit = handle.segmentCompilationAudit(i);
            if (audit != null && audit.contains("\"opName\":\"" + opName + "\"")) {
                sawOp = true;
                String backend = handle.segmentCompiledBackend(i);
                assertTrue(backend != null && backend.contains("Vulkan"),
                        context + ": " + opName + " in segment " + i + " was not compiled by Vulkan. Audit: " + audit);
            }
        }
        assertTrue(sawOp, context + ": " + opName + " has no compilation audit entry across "
                + handle.numSegments() + " segments");
    }

    /** Flattens an exception's own message plus every cause's message into one searchable string. */
    private static String causeChainText(Throwable thrown) {
        StringBuilder text = new StringBuilder();
        Throwable current = thrown;
        while (current != null) {
            if (current.getMessage() != null) text.append(current.getMessage()).append(' ');
            current = current.getCause();
        }
        return text.toString();
    }

    private static Map<String, INDArray> singlePlaceholder(String name, INDArray value) {
        Map<String, INDArray> ph = new LinkedHashMap<>();
        ph.put(name, value.dup());
        return ph;
    }

    private static long minValueFor(DataType dtype) {
        return dtype == DataType.INT ? Integer.MIN_VALUE : Long.MIN_VALUE;
    }

    private static long maxValueFor(DataType dtype) {
        return dtype == DataType.INT ? Integer.MAX_VALUE : Long.MAX_VALUE;
    }

    /** Deterministic input covering both ends of the dtype's range plus, for FLOAT, NaN / -0.0 /
     *  +-Inf so a bit-exact (not value-level) comparison has something to catch. */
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
        }
        long[] data = new long[(int) length];
        for (int i = 0; i < data.length; i++) data[i] = random.nextLong();
        if (data.length > 0) data[0] = minValueFor(dtype);
        if (data.length > 1) data[1] = maxValueFor(dtype);
        return Nd4j.createFromArray(data).reshape(shape).castTo(dtype);
    }

    /** Bit-exact comparison: FLOAT via Float.floatToRawIntBits, every other dtype under test
     *  (here, INT) via exact getLong(i) equality. */
    private static void assertBitExact(String label, INDArray ref, INDArray act) {
        assertEquals(ref.dataType(), act.dataType(), label + " dtype");
        assertEquals(ref.length(), act.length(), label + " length");
        if (ref.dataType() == DataType.FLOAT) {
            try (INDArray refC = ref.dup('c'); INDArray actC = act.dup('c')) {
                float[] r = refC.data().asFloat();
                float[] a = actC.data().asFloat();
                for (int i = 0; i < r.length; i++) {
                    assertEquals(Float.floatToRawIntBits(r[i]), Float.floatToRawIntBits(a[i]),
                            label + " element " + i + ": native=" + r[i] + " vulkan=" + a[i]);
                }
            }
        } else {
            for (long i = 0; i < ref.length(); i++) {
                assertEquals(ref.getLong(i), act.getLong(i), label + " element " + i);
            }
        }
    }
}
