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
 * Read-after-write contract between an elementwise producer and a MATMUL consumer of its
 * result in a Triton plan. Every MATMUL program reads the whole contraction row, which the
 * producer writes from all of its programs, so equal produced/consumed element counts do not
 * make the read block-local: the two must be separate launches.
 *
 * <p>This is the LFM2 short-conv tail {@code out_proj(C * conv_out)}: with SERIAL_FMA
 * matmuls admitted to Triton, the multiply and the square {@code [K, K]} out_proj once fused
 * into one single-phase kernel and decode turned to garbage after a few tokens. The central
 * range planner cannot build that kernel any more: every member after a range's producer must
 * be a MAP over the producer's output space (RowDispatchRange.cpp:82-84), so the multiply's
 * range ends before the matmul (TritonGraphBackend_compile.cu:560/568) and each range is its
 * own stage kernel, launched in order on the segment's stream.
 *
 * <p>The separation is asserted from the compilation audit: when both rows' central coverage
 * verdicts are EMIT, the multiply and the matmul must be compiled by Triton in disjoint ranges
 * ({@code "reason":"range [a-b]"}, TritonGraphBackend_compile.cu:753) and each must carry its
 * KernelSpec-generated proof line (RowDispatchTemplates.h:1116); a row whose verdict is not EMIT
 * must not be compiled by Triton. Every iteration is compared bit-for-bit against the eager
 * native multiply + SERIAL_FMA matmul. Inputs alternate sign per iteration so a read of a stale
 * intermediate from the previous iteration cannot match the reference.
 */
class TritonCrossSectionMatmulBarrierTest {

    private static final int ITERATIONS = 24;
    private static final Pattern COMPILE_DECISION = LaneUnderTest.TRITON.compileDecisionPattern();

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
            return Nd4j.getNativeOps().isTritonAvailable();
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
            Nd4j.getEnvironment().setTritonSectionFusion(true);
            // The LLM decode configuration (Environment.applyOptimalLLMConfig, OPTIMAL):
            // without fusion scoring every chainable member joins its range
            // (RowDispatchRange.cpp:163), the configuration in which the LFM2 short-conv
            // tail once fused its multiply into the matmul.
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
                    assertArrayEquals(expected.data().asFloat(), actual.data().asFloat(),
                            context + ": compiled multiply -> SERIAL_FMA matmul diverged from native");
                }
            }

            diagnosticJson = DspDiagnostics.getJsonReport();
            assertProducerAndConsumerSeparated(sd.dsp(), c, diagnosticJson);
        } finally {
            DspDiagnostics.setLevel(previousLevel);
            DspDiagnostics.setCategories(previousMask);
            Nd4j.getEnvironment().setTritonGraphCapture(previousGraphCapture);
            Nd4j.getEnvironment().setTritonFusionScoring(previousFusionScoring);
            Nd4j.getEnvironment().setTritonSectionFusion(previousSectionFusion);
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * Holds the multiply and the matmul to their central coverage verdicts and, when both are
     * EMIT, requires them in disjoint Triton ranges: two launches, so the matmul cannot read the
     * product before every program of the multiply wrote it.
     */
    private static void assertProducerAndConsumerSeparated(DspHandle handle, BarrierCase c, String diagnosticJson) {
        String context = c.name;
        assertTrue(handle.isCompiled(), context + ": plan never compiled");
        assertTrue(handle.lifecycleSnapshot().isShapesFrozenOrReplaying(), context + ": never froze");
        assertTrue(handle.frozenExecCount() > 0, context + ": no post-freeze execution");
        assertEquals(0, handle.lastExecSegmentsFailed(), context);
        List<String> audits = new ArrayList<>();
        for (int i = 0; i < handle.numSegments(); i++) {
            assertFalse(handle.isSegmentCaptureFailed(i), context + " segment " + i);
            audits.add(handle.segmentCompilationAudit(i));
        }
        String detail = " Audits: " + audits + " Compile decisions: " + compileDecisions(diagnosticJson);
        long[] producer = compiledRange(handle, "multiply", c.dtype, diagnosticJson, context, detail);
        long[] consumer = compiledRange(handle, "matmul", c.dtype, diagnosticJson, context, detail);
        if (producer != null && consumer != null) {
            assertTrue(producer[1] < consumer[0] || consumer[1] < producer[0],
                    context + ": multiply range [" + producer[0] + "-" + producer[1] + "] and matmul range ["
                            + consumer[0] + "-" + consumer[1] + "] overlap, so one kernel reads the product it"
                            + " writes." + detail);
        }
    }

    /** The Triton range {@code row} compiled into when its coverage verdict is EMIT; null after
     *  checking that a row with any other verdict was not compiled by Triton. */
    private static long[] compiledRange(DspHandle handle, String row, DataType dtype, String diagnosticJson,
                                        String context, String detail) {
        LaneUnderTest lane = LaneUnderTest.TRITON;
        String verdict = lane.coverageVerdict(row, dtype);
        String cell = lane.coverageContext(context, row, dtype, verdict);
        Pattern entry = Pattern.compile("\"opName\":\"" + Pattern.quote(row)
                + "\",\"wasCompiled\":true,[^{}]*?\"reason\":\"range \\[(\\d+)-(\\d+)\\]\"");
        long[] range = null;
        for (int i = 0; i < handle.numSegments(); i++) {
            String backend = handle.segmentCompiledBackend(i);
            String audit = handle.segmentCompilationAudit(i);
            if (backend == null || audit == null || !backend.contains("Triton")) continue;
            Matcher matcher = entry.matcher(audit);
            if (matcher.find()) range = new long[]{Long.parseLong(matcher.group(1)), Long.parseLong(matcher.group(2))};
        }
        if (!"CENTRAL_TYPED_ADMISSION".equals(verdict)) {
            assertTrue(range == null, cell + ": " + row + " is compiled by Triton without an EMIT verdict." + detail);
            return null;
        }
        assertTrue(range != null, cell + ": " + row + " has no compiled Triton range." + detail);
        assertTrue(generatedFrom(diagnosticJson, row),
                cell + ": no '" + row + " is generated from KernelSpec' line (RowDispatchTemplates.h:1116)." + detail);
        return range;
    }

    private static boolean generatedFrom(String diagnosticJson, String row) {
        Matcher matcher = LaneUnderTest.TRITON.laneGeneratedPattern().matcher(diagnosticJson == null ? "" : diagnosticJson);
        while (matcher.find()) {
            if (matcher.group(2).equals(row)) return true;
        }
        return false;
    }

    private static List<String> compileDecisions(String diagnosticJson) {
        List<String> decisions = new ArrayList<>();
        if (diagnosticJson == null) return decisions;
        Matcher matcher = COMPILE_DECISION.matcher(diagnosticJson);
        while (matcher.find()) {
            decisions.add(matcher.group());
        }
        return decisions;
    }
}
