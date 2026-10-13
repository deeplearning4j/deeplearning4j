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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Cross-section read-after-write contract of multi-section Triton kernels
 * (TritonIRBuilder::buildSectionedModule): an ELEMENTWISE section that stores an
 * intermediate and a MATMUL section of the same kernel that contracts over it must be
 * separated by a grid-wide barrier (a launch-phase boundary when cooperative launch is
 * off). Every MATMUL program reads the whole contraction row, which the ELEMENTWISE
 * section writes from all programs, so equal produced/consumed element counts do not
 * make the read block-local.
 *
 * <p>This is the LFM2 short-conv tail {@code out_proj(C * conv_out)}: with SERIAL_FMA
 * matmuls admitted to Triton, the multiply and the square {@code [K, K]} out_proj fused
 * into one single-phase kernel and decode turned to garbage after a few tokens.
 *
 * <p>The barrier is asserted structurally from the COMPILE diagnostics ring, then every
 * iteration is compared bit-for-bit against the eager native multiply + SERIAL_FMA
 * matmul. Inputs alternate sign per iteration so a read of a stale intermediate from the
 * previous iteration cannot match the reference.
 */
class TritonCrossSectionMatmulBarrierTest {

    private static final int ITERATIONS = 24;
    private static final Pattern IR_BUILD_OK = Pattern.compile(
            "IR build OK \\[(\\d+)-(\\d+)\\][^\"]*?multiPhase=(\\d)\\((\\d+) phases\\)");
    private static final Pattern COMPILE_DECISION = Pattern.compile(
            "(TritonGraphBackend: (section|range|splitting)|IR build|SECTION\\[)[^\"]*");

    static final class BarrierCase {
        final String name;
        final DataType dtype;
        final int k;
        final int n;
        final boolean graphCapture;

        BarrierCase(String name, DataType dtype, int k, int n, boolean graphCapture) {
            this.name = name + (graphCapture ? "_capture" : "_launch");
            this.dtype = dtype;
            this.k = k;
            this.n = n;
            this.graphCapture = graphCapture;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    static Stream<BarrierCase> barrierCases() {
        return Stream.of(false, true).flatMap(graphCapture -> Stream.of(
                // LFM2-350M out_proj: produced and consumed element counts are both 1024.
                new BarrierCase("half_square_1024", DataType.HALF, 1024, 1024, graphCapture),
                new BarrierCase("float_square_1024", DataType.FLOAT, 1024, 1024, graphCapture),
                // Wide consumer grid: most MATMUL programs never run the ELEMENTWISE section.
                new BarrierCase("half_wide_256x4096", DataType.HALF, 256, 4096, graphCapture),
                new BarrierCase("float_wide_256x4096", DataType.FLOAT, 256, 4096, graphCapture)));
    }

    private static boolean isTritonAvailable() {
        try {
            return Nd4j.backends().isCudaAvailable() && Nd4j.getNativeOps().isTritonAvailable();
        } catch (Throwable t) {
            return false;
        }
    }

    /** Values on a coarse power-of-two grid: products and storage are exact in HALF. */
    private static void fillActivations(INDArray gate, INDArray value, int iteration) {
        float sign = iteration % 2 == 0 ? 1.0f : -1.0f;
        int k = (int) gate.size(1);
        float[] gateValues = new float[k];
        float[] valueValues = new float[k];
        for (int p = 0; p < k; p++) {
            gateValues[p] = sign * ((p + iteration) % 4 + 1) * 0.125f;
            valueValues[p] = ((p * 3 + iteration) % 5 - 2) * 0.25f;
        }
        gate.assign(Nd4j.createFromArray(gateValues).reshape(1, k));
        value.assign(Nd4j.createFromArray(valueValues).reshape(1, k));
    }

    private static INDArray weights(DataType dtype, int k, int n) {
        float[] values = new float[k * n];
        for (int p = 0; p < k; p++) {
            for (int c = 0; c < n; c++) {
                values[p * n + c] = ((p * 7 + c * 3) % 17 - 8) * 0.0625f;
            }
        }
        return Nd4j.createFromArray(values).reshape(k, n).castTo(dtype);
    }

    private static INDArray nativeReference(INDArray gate, INDArray value, INDArray weights) {
        INDArray product = gate.mul(value);
        INDArray out = Nd4j.create(gate.dataType(), 1, weights.size(1));
        Nd4j.exec(new Mmul(product, weights, out, 1.0, 0.0, MMulTranspose.allFalse(), Mmul.Arithmetic.SERIAL_FMA));
        return out;
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("barrierCases")
    void elementwiseProducerAndMatmulConsumerAreSeparatedByABarrier(BarrierCase c) {
        assumeTrue(isTritonAvailable(), "CUDA backend with Triton JIT unavailable on this build");

        NativeOps nativeOps = Nd4j.getNativeOps();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        final boolean previousCompileAll = Nd4j.getEnvironment().tritonCompileAll();
        final boolean previousSectionFusion = Nd4j.getEnvironment().tritonSectionFusion();
        final boolean previousFusionScoring = Nd4j.getEnvironment().tritonFusionScoring();
        final boolean previousGraphCapture = Nd4j.getEnvironment().tritonGraphCapture();
        final int previousMask = nativeOps.dspDiagGetEnabledMask();
        final int previousLevel = nativeOps.dspDiagGetLevel();
        String diagnosticJson;
        try (INDArray gate = Nd4j.create(c.dtype, 1, c.k);
             INDArray value = Nd4j.create(c.dtype, 1, c.k);
             INDArray weights = weights(c.dtype, c.k, c.n);
             SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            Nd4j.getEnvironment().setTritonCompileAll(true);
            Nd4j.getEnvironment().setTritonSectionFusion(true);
            // The LLM decode configuration (Environment.applyOptimalLLMConfig, OPTIMAL):
            // without fusion scoring, an ELEMENTWISE section and the following MATMUL
            // section share one compile range, as the LFM2 short-conv tail did.
            Nd4j.getEnvironment().setTritonFusionScoring(false);
            Nd4j.getEnvironment().setTritonGraphCapture(c.graphCapture);
            // Compile-time categories only, recorded to the ring without echo: the
            // kernel-structure events cannot be evicted by per-iteration execution events.
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(DspDiagnostics.COMPILE | DspDiagnostics.FUSION);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            SDVariable gatePh = sd.placeHolder("gate", c.dtype, 1, c.k);
            SDVariable valuePh = sd.placeHolder("value", c.dtype, 1, c.k);
            SDVariable weightsPh = sd.placeHolder("weights", c.dtype, c.k, c.n);
            SDVariable product = gatePh.mul(valuePh);
            new Mmul(sd, product, weightsPh, MMulTranspose.allFalse(), Mmul.Arithmetic.SERIAL_FMA)
                    .outputVariable().rename("out");
            sd.setOutputs("out");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                fillActivations(gate, value, iteration);
                String context = c.name + " iteration=" + iteration;
                try (INDArray expected = nativeReference(gate, value, weights)) {
                    INDArray actual = sd.output(Map.of("gate", gate, "value", value, "weights", weights), "out")
                            .get("out");
                    assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
                    assertArrayEquals(expected.data().asFloat(), actual.data().asFloat(), 0.0f,
                            context + ": compiled multiply -> SERIAL_FMA matmul diverged from native");
                }
            }

            assertTritonExecution(sd.dsp(), c.name);
            diagnosticJson = DspDiagnostics.getJsonReport();
        } finally {
            DspDiagnostics.setLevel(previousLevel);
            DspDiagnostics.setCategories(previousMask);
            Nd4j.getEnvironment().setTritonGraphCapture(previousGraphCapture);
            Nd4j.getEnvironment().setTritonFusionScoring(previousFusionScoring);
            Nd4j.getEnvironment().setTritonSectionFusion(previousSectionFusion);
            Nd4j.getEnvironment().setTritonCompileAll(previousCompileAll);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }

        assertMultiSectionKernelsArePhased(c.name, diagnosticJson);
    }

    /**
     * The graph has exactly two compute ops, so any multi-slot kernel is the fused
     * multiply + matmul range. It must exist (otherwise this test would not exercise the
     * contract) and it must split at the cross-section dependency.
     */
    private static void assertMultiSectionKernelsArePhased(String context, String diagnosticJson) {
        assertTrue(diagnosticJson != null && !diagnosticJson.isEmpty(), context + ": no COMPILE diagnostics");
        List<String> fusedKernels = new ArrayList<>();
        Matcher matcher = IR_BUILD_OK.matcher(diagnosticJson);
        while (matcher.find()) {
            int start = Integer.parseInt(matcher.group(1));
            int end = Integer.parseInt(matcher.group(2));
            if (start == end) continue;
            fusedKernels.add(matcher.group());
            assertEquals("1", matcher.group(3),
                    context + ": fused kernel without a launch-phase barrier: " + matcher.group());
            assertTrue(Integer.parseInt(matcher.group(4)) >= 2,
                    context + ": fused kernel must have a phase boundary: " + matcher.group());
        }
        assertFalse(fusedKernels.isEmpty(),
                context + ": multiply and SERIAL_FMA matmul were not fused into one Triton kernel, "
                        + "so the cross-section barrier was not exercised. Compile decisions: "
                        + compileDecisions(diagnosticJson));
    }

    private static List<String> compileDecisions(String diagnosticJson) {
        List<String> decisions = new ArrayList<>();
        Matcher matcher = COMPILE_DECISION.matcher(diagnosticJson);
        while (matcher.find()) {
            decisions.add(matcher.group());
        }
        return decisions;
    }

    private static void assertTritonExecution(DspHandle handle, String context) {
        assertTrue(handle.isCompiled(), context + ": plan never compiled");
        assertTrue(handle.lifecycleSnapshot().isShapesFrozenOrReplaying(), context + ": never froze");
        assertTrue(handle.frozenExecCount() > 0, context + ": no post-freeze execution");
        assertEquals(0, handle.lastExecSegmentsFailed(), context);
        boolean tritonExecuted = false;
        for (int i = 0; i < handle.numSegments(); i++) {
            assertFalse(handle.isSegmentCaptureFailed(i), context + " segment " + i);
            if (handle.segmentCompiledBackend(i).contains("Triton")) {
                tritonExecuted = true;
            }
        }
        assertTrue(tritonExecuted, context + ": the multiply/matmul segment must execute in Triton");
    }
}
