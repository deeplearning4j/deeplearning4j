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

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.eclipse.deeplearning4j.nd4j.linalg.mixed.OneDnnIsa;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * HALF/BFLOAT16 storage parity for the two CPU KernelSpec graph-fusion lanes this
 * vendor-delegation round touched -- {@code onednn_graph} ({@link LaneUnderTest#ONEDNN_GRAPH})
 * and {@code openvino} ({@link LaneUnderTest#OPENVINO}) -- against native at the SAME storage dtype.
 *
 * <h2>Parity rule (ADR-0184 decision 5)</h2>
 * A lane's result equals native's bit for bit: no per-dtype, per-op or per-lane epsilon exists here.
 * The one special case is a contraction a vendor keeps in its own K order, stated centrally by
 * {@link MatmulContractionBound}: {@code matmul} is held to {@link
 * KernelCatalogComparison#assertContractionBound} over its own operands, and attention's two
 * contractions to {@link MatmulContractionBound#attentionBound} with the lane's declared share of
 * {@code exp} ({@link MatmulContractionBound#vendorExpUlp}). Binary elementwise and reduce rows go
 * through {@link KernelCatalogComparison#assertLaneMatchesNative}: native's bits, or the bound the
 * catalog declares for that row on that lane.
 *
 * <h2>Lane-ran proof ("a pass on a fallback lane doesn't count")</h2>
 * Binary elementwise ({@code add}), reduce ({@code reduce_sum}) and matmul ({@code matmul}) use
 * {@link LaneUnderTest#coverageVerdict} / {@link LaneUnderTest#assertCoverageContract} -- the
 * same live-catalog-driven mechanism {@code KernelSpecLaneRowParityTest} and the NVRTC/PTX/Triton
 * admission-parity tests already use everywhere else in this codebase -- rather than a hand
 * assumption about whether 16-bit storage admits into a generic KernelExpr row on this build:
 * {@code OneDnnGraphOutputStorageAdmissionParityTest} already proved that a HALF/BFLOAT16-storage
 * segment OUTPUT is unconditionally declined for the generic (non-attention) oneDNN Graph
 * emission path regardless of ISA (no probe-proven-exact NARROW form exists), so whether a given
 * row+dtype actually gets a real in-lane compile on a given host is the live registry's verdict,
 * not a static fact this review can assert from source alone without a build. When the verdict
 * is an admission verdict ({@code CENTRAL_TYPED_ADMISSION}), {@link
 * LaneUnderTest#assertCoverageContract} forces the plan onto this lane and {@link
 * org.eclipse.deeplearning4j.nd4j.autodiff.samediff.DspPlanCompilation#executeUntilLaneExecuted}
 * proves the compiled segment's lane actually advanced on the call under test (not merely warmed
 * up) before the comparison with native ever runs -- so a fallback can never masquerade as a
 * pass. When the verdict is {@code DECLINE}, this test instead requires the plan to run natively
 * and match an eager, same-dtype native reference bit for bit (a decline is tested as a decline,
 * not silently accepted as a "pass").
 *
 * <p>Attention ({@code grouped_query_attention}) is tested directly against {@link
 * OpenVinoAttentionParityTest}'s own proven pattern instead of the generic catalog contract: the
 * OpenVINO lane resolves {@code storage} to BFLOAT16/HALF the same ISA-gated way the generic rows
 * do and keeps Q/K/V/output storage at the admitted 16-bit type end to end -- unlike the generic
 * FLOAT32/BOOL-only row-output restriction above, so it is admitted (never just supplied-native)
 * whenever the ISA computes the dtype (the softmax's Exp is on the lane's vendor op list, and no ULP bound against
 * native's libm is declared for it, so the attention bound carries no vendor-exp share). The oneDNN Graph lane carries
 * no attention mapping of its
 * own (ADR-0184: attention is a central composition over primitives, and the lane's op list lacks
 * the exactly-folding ReduceSum and the exactly-evaluating Exp it asks for), so it is not part of
 * the attention sweep here: its HALF/BFLOAT16 attention rows decline, and {@link
 * OneDnnGraphAttentionParityTest} holds that decline contract (strict ONEDNN fails closed, AUTO
 * runs the native op bit for bit).
 *
 * <p>Every case skips only via {@code assumeTrue} on the lane's own native ISA answer being false
 * ({@link #isaComputes(LaneUnderTest, DataType)}: {@code ONEDNN_ISA_HOST <type> DATA_TYPE} for oneDNN Graph,
 * {@code OPENVINO_ISA_HOST <type>} for OpenVINO, both read from the KernelSpec inventory report through
 * {@link OneDnnIsa}), printing which answer it read.
 *
 * <p>Row identities passed to {@link LaneUnderTest#coverageVerdict} follow the one convention
 * confirmed verbatim elsewhere in this test tree ({@code VendorCentralArtifactEvidenceTest}'s
 * {@code "declarable/matmul"} COVERAGE_OBSERVED rows): {@code "declarable/<opName>"} for a
 * DynamicCustomOp. {@code add} ({@code AddOp}) and {@code reduce_sum} are both DynamicCustomOps,
 * not legacy pairwise/scalar ops, so the same convention is used for all three rows here.
 *
 * <p>Run (CPU, nd4j-native):
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=VendorLanePrecisionParityTest \
 *       -Dbackend.artifactId=nd4j-native \
 *       2&gt;&amp;1 | tee /tmp/vendor-lane-precision-parity.log
 * </pre>
 */
@Tag("dsp")
class VendorLanePrecisionParityTest {

    private boolean previousDsp;
    private boolean previousHelpers;

    @BeforeEach
    void setUp() {
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "onednn_graph/openvino are CPU/native-backend lanes");
        Nd4j.getEnvironment().allowHelpers(false);
    }

    @AfterEach
    void tearDown() {
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
    }

    // ── ISA gate ─────────────────────────────────────────────────────────

    /**
     * Whether {@code lane}'s vendor computes {@code type} on this host, by that vendor's own rule as the native
     * library answers it. oneDNN Graph: {@code kernelspec::oneDnnIsaComputes(type, DATA_TYPE)}, the check oneDNN
     * Graph applies to inference-direction partitions (add, reduce_sum, matmul). OpenVINO:
     * {@code kernelspec::openVinoCpuIsaComputes(type)}, the CPU plugin's {@code hasHardwareSupport}, which the
     * OpenVINO lane's {@code openVinoIsaComputes} reads. The two are separate rules that each move with their own
     * vendored source.
     */
    private static boolean isaComputes(LaneUnderTest lane, DataType type) {
        if (lane == LaneUnderTest.ONEDNN_GRAPH) return OneDnnIsa.computes(type, OneDnnIsa.TypeCheck.DATA_TYPE);
        if (lane == LaneUnderTest.OPENVINO) return OneDnnIsa.openVinoComputes(type);
        throw new IllegalArgumentException("no ISA rule for lane " + lane);
    }

    /** Which native answer {@link #isaComputes(LaneUnderTest, DataType)} read, for the skip message. */
    private static String isaAnswer(LaneUnderTest lane, DataType type) {
        return lane == LaneUnderTest.OPENVINO ? "OPENVINO_ISA_HOST " + type : "ONEDNN_ISA_HOST " + type + " DATA_TYPE";
    }

    /** What an admitted (in-lane) output is held to, given the operands the lane was fed and native's result
     *  at the same storage dtype. */
    @FunctionalInterface
    private interface LaneComparison {
        void compare(Map<String, INDArray> inputs, INDArray nativeExpected, INDArray actual);
    }

    /** Native's bits, or the bound the catalog declares for {@code opName} on {@code lane}. */
    private static LaneComparison againstNative(LaneUnderTest lane, String opName, String context) {
        return (inputs, nativeExpected, actual) -> KernelCatalogComparison.assertLaneMatchesNative(lane,
                List.of(opName), context, nativeExpected, actual);
    }

    /** A query/key/value operand {@code [B, S, H, D]} as {@code [B, H, S, D]} in DOUBLE, the layout of
     *  {@link MatmulContractionBound#attentionBound}. */
    private static INDArray headMajor(INDArray bshd) {
        return bshd.castTo(DataType.DOUBLE).permute(0, 2, 1, 3).dup('c');
    }

    // ── fixtures ─────────────────────────────────────────────────────────────────────────────────

    /** Deterministic raw values in [-2, 2), shared by native's reference and the lane's run. */
    private static double[] rawValues(long seed, long length) {
        double[] values = new double[(int) length];
        Random random = new Random(seed);
        for (int i = 0; i < values.length; i++) values[i] = random.nextDouble() * 4.0 - 2.0;
        return values;
    }

    private static INDArray from(double[] raw, DataType type, long... shape) {
        float[] values = new float[raw.length];
        for (int i = 0; i < raw.length; i++) values[i] = (float) raw[i];
        try (INDArray wide = Nd4j.createFromArray(values)) {
            INDArray cast = wide.castTo(type);
            try {
                return cast.reshape(shape).dup();
            } finally {
                if (cast != wide) cast.close();
            }
        }
    }

    // ── shared catalog-driven driver (binary elementwise / reduce / matmul) ────────────────────

    /** The four (lane, dtype) combinations every catalog-driven case below sweeps. */
    static Stream<Arguments> laneDtypeCases() {
        return Stream.of(
                Arguments.of(LaneUnderTest.ONEDNN_GRAPH, DataType.HALF),
                Arguments.of(LaneUnderTest.ONEDNN_GRAPH, DataType.BFLOAT16),
                Arguments.of(LaneUnderTest.OPENVINO, DataType.HALF),
                Arguments.of(LaneUnderTest.OPENVINO, DataType.BFLOAT16));
    }

    private void requireLane(LaneUnderTest lane) {
        lane.requireRunnable();
        if (lane == LaneUnderTest.ONEDNN_GRAPH) {
            assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"), "HAVE_ONEDNN");
        }
    }

    /**
     * Drives one catalog-driven row (binary elementwise, reduce or matmul): builds native's result at
     * {@code dtype} storage from {@code raw}, the lane's graph from the same {@code raw} values, queries
     * {@code lane}'s live coverage verdict for {@code row} at {@code dtype}, and holds the run to whichever
     * outcome that verdict predicts -- see the class javadoc's "Lane-ran proof" section.
     *
     * @param buildGraph   builds a same-shaped graph over placeholders "x" (and "y" if not null)
     *                     at the given storage dtype, naming its output "out"
     * @param comparison   holds an admitted (in-lane) output to native's
     */
    private void runCatalogDrivenCase(LaneUnderTest lane, DataType dtype, String row, String opName,
                                       long[] xShape, long[] yShape, GraphBuilder buildGraph,
                                       LaneComparison comparison, String context) {
        requireLane(lane);
        assumeTrue(isaComputes(lane, dtype), context + ": host ISA does not compute " + dtype
                + " (native " + isaAnswer(lane, dtype) + " = 0)");

        long xLen = 1;
        for (long d : xShape) xLen *= d;
        double[] xRaw = rawValues(11L, xLen);
        double[] yRaw = yShape == null ? null : rawValues(23L, lenOf(yShape));

        INDArray nativeExpected;
        try (SameDiff reference = SameDiff.create()) {
            SDVariable x = reference.placeHolder("x", dtype, xShape);
            SDVariable y = yShape == null ? null : reference.placeHolder("y", dtype, yShape);
            buildGraph.build(reference, x, y, dtype);
            reference.setOutputs("out");
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", from(xRaw, dtype, xShape));
            if (yShape != null) inputs.put("y", from(yRaw, dtype, yShape));
            InferenceSession.setDynamicShapePlanEnabled(false);
            nativeExpected = reference.output(inputs, "out").get("out").dup();
        }

        try (SameDiff sd = SameDiff.create()) {
            SDVariable x = sd.placeHolder("x", dtype, xShape);
            SDVariable y = yShape == null ? null : sd.placeHolder("y", dtype, yShape);
            buildGraph.build(sd, x, y, dtype);
            sd.setOutputs("out");
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", from(xRaw, dtype, xShape));
            if (yShape != null) inputs.put("y", from(yRaw, dtype, yShape));

            String verdict = lane.coverageVerdict(row, dtype);
            if ("DECLINE".equals(verdict)) {
                InferenceSession.setDynamicShapePlanEnabled(true);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setGraphExecutionMode(lane.mode);
                // PREFERRED before the first, compiling call: only the lane is offered, and its decline runs native.
                try (LaneUnderTest.LanePin pin = lane.preferBeforeFirstCompile(sd, row, dtype, context)) {
                    if (lane.declineFailsClosed(row, dtype)) {
                        // A forced complete-lowering mode cannot run the declined cell native: it fails closed.
                        lane.assertDeclineFailsClosed(sd, () -> sd.output(inputs, "out"), row, dtype, opName, context);
                        return;
                    }
                    INDArray actual;
                    try {
                        actual = sd.output(inputs, "out").get("out").dup();
                    } catch (RuntimeException failure) {
                        throw pin.attributed(failure, null, context);
                    }
                    KernelCatalogComparison.assertBitExact(context + " (DECLINE: native fallback)", nativeExpected, actual);
                    lane.assertCoverageVerdict(sd.dsp(), opName, verdict, null, Collections.emptyList(), null, context);
                }
                return;
            }

            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(lane.mode);
            // Pre-warm/compile before assertCoverageContract: its selectForPlan (for an
            // AUTO_MODE_TAGGED_AUDIT lane, e.g. OpenVINO) calls DspPlanCompilation.requireCompiled,
            // which hard-asserts handle.isCompiled() -- the handle is only lazily created by a plan's
            // first sd.output() call, so that first call must happen before assertCoverageContract
            // touches sd.dsp(), exactly as DspPlanCompilation's own "first call warms up and compiles,
            // next call runs" lifecycle documents.
            // EXCLUSIVE before that first call (LaneUnderTest#pinBeforeFirstCompile): the cell is admitted.
            try (LaneUnderTest.LanePin pin = lane.pinBeforeFirstCompile(sd, context)) {
                try {
                    sd.output(inputs, "out");
                } catch (RuntimeException failure) {
                    throw pin.attributed(failure, null, context);
                }
                lane.assertCoverageContract(sd, opName, dtype,
                        () -> sd.output(inputs, "out").get("out"),
                        actual -> comparison.compare(inputs, nativeExpected, actual),
                        context);
            }
        }
    }

    private static long lenOf(long[] shape) {
        long n = 1;
        for (long d : shape) n *= d;
        return n;
    }

    @FunctionalInterface
    private interface GraphBuilder {
        void build(SameDiff sd, SDVariable x, SDVariable y, DataType dtype);
    }

    // ── binary elementwise: add ──────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("laneDtypeCases")
    void binaryElementwisePrecisionParity(LaneUnderTest lane, DataType dtype) {
        long[] shape = {13, 9};
        String context = lane + " add " + dtype;
        runCatalogDrivenCase(lane, dtype, "declarable/add", "add", shape, shape,
                (sd, x, y, t) -> x.add(y).rename("out"),
                againstNative(lane, "add", context), context);
    }

    // ── reduce: reduce_sum over the last axis ───────────────────────────────────────────────────

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("laneDtypeCases")
    void reducePrecisionParity(LaneUnderTest lane, DataType dtype) {
        long[] shape = {7, 11};
        String context = lane + " reduce_sum " + dtype;
        runCatalogDrivenCase(lane, dtype, "declarable/reduce_sum", "reduce_sum", shape, null,
                (sd, x, y, t) -> sd.sum("out", x, false, 1),
                againstNative(lane, "reduce_sum", context), context);
    }

    // ── matmul ───────────────────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("laneDtypeCases")
    void matmulPrecisionParity(LaneUnderTest lane, DataType dtype) {
        long[] xShape = {8, 12};
        long[] yShape = {12, 5};
        String context = lane + " matmul " + dtype;
        runCatalogDrivenCase(lane, dtype, "declarable/matmul", "matmul", xShape, yShape,
                (sd, x, y, t) -> sd.mmul("out", x, y),
                (inputs, nativeExpected, actual) -> KernelCatalogComparison.assertContractionBound(lane, dtype,
                        context, inputs.get("x"), inputs.get("y"), 1.0, nativeExpected, actual),
                context);
    }

    // ── attention: grouped_query_attention (group=1, non-causal, no bias) ─────────────────────

    private static final String OPENVINO_BACKEND_NAME = "OpenVINO";

    /**
     * The attention sweep's (lane, dtype) combinations: OpenVINO alone. The oneDNN Graph lane has no attention
     * mapping (ADR-0184), so its attention rows are not a precision case; {@link
     * OneDnnGraphAttentionParityTest} holds their decline.
     */
    static Stream<Arguments> attentionLaneDtypeCases() {
        return Stream.of(
                Arguments.of(LaneUnderTest.OPENVINO, DataType.HALF),
                Arguments.of(LaneUnderTest.OPENVINO, DataType.BFLOAT16));
    }

    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("attentionLaneDtypeCases")
    void attentionPrecisionParity(LaneUnderTest lane, DataType dtype) {
        requireLane(lane);
        String backendName = OPENVINO_BACKEND_NAME;
        String context = lane + " grouped_query_attention " + dtype;
        assumeTrue(isaComputes(lane, dtype), context + ": host ISA does not compute " + dtype
                + " (native " + isaAnswer(lane, dtype) + " = 0)");
        long[] qkvShape = {1, 4, 2, 8};
        long qkvLen = lenOf(qkvShape);
        double[] qRaw = rawValues(11L, qkvLen);
        double[] kRaw = rawValues(23L, qkvLen);
        double[] vRaw = rawValues(37L, qkvLen);

        INDArray nativeExpected;
        try (SameDiff reference = SameDiff.create()) {
            SDVariable q = reference.placeHolder("q", dtype, qkvShape);
            SDVariable k = reference.placeHolder("k", dtype, qkvShape);
            SDVariable v = reference.placeHolder("v", dtype, qkvShape);
            reference.nn().groupedQueryAttention("out", q, k, v, 0.0, false, 2, 2);
            reference.setOutputs("out");
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("q", from(qRaw, dtype, qkvShape));
            inputs.put("k", from(kRaw, dtype, qkvShape));
            inputs.put("v", from(vRaw, dtype, qkvShape));
            InferenceSession.setDynamicShapePlanEnabled(false);
            nativeExpected = reference.output(inputs, "out").get("out").dup();
        }

        try (SameDiff sd = SameDiff.create()) {
            SDVariable q = sd.placeHolder("q", dtype, qkvShape);
            SDVariable k = sd.placeHolder("k", dtype, qkvShape);
            SDVariable v = sd.placeHolder("v", dtype, qkvShape);
            sd.nn().groupedQueryAttention("out", q, k, v, 0.0, false, 2, 2);
            sd.setOutputs("out");
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("q", from(qRaw, dtype, qkvShape));
            inputs.put("k", from(kRaw, dtype, qkvShape));
            inputs.put("v", from(vRaw, dtype, qkvShape));

            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.compileNativeDynamicShapePlan("out");
            DspHandle handle = sd.dsp();
            handle.setBackendPriority(backendName);

            Map<String, INDArray> result = DspPlanCompilation.executeUntilLaneExecuted(handle,
                    () -> dup(sd.output(inputs, "out")), context);
            INDArray actual = result.get("out");
            assertEquals(dtype, actual.dataType(), context + ": attention storage must stay " + dtype
                    + " end to end (AttentionVendorProfile), not widen to FLOAT32");

            boolean laneClaimedSegment = false;
            boolean compiledAttention = false;
            StringBuilder combinedAudit = new StringBuilder();
            for (int i = 0; i < handle.numSegments(); i++) {
                String backend = handle.segmentCompiledBackend(i);
                String json = handle.segmentCompilationAudit(i);
                if (json != null && !json.isEmpty()) combinedAudit.append(json).append('\n');
                if (backend == null || !backend.contains(lane.tag)) continue;
                laneClaimedSegment = true;
                assertNotNull(json, context + ": segment " + i + " claimed by " + backend
                        + " has no compilation audit");
                JsonObject audit = new JsonParser().parse(json).getAsJsonObject();
                for (JsonElement entry : audit.getAsJsonArray("operations")) {
                    JsonObject op = entry.getAsJsonObject();
                    if (!"grouped_query_attention".equals(op.get("opName").getAsString())) continue;
                    assertTrue(op.get("wasCompiled").getAsBoolean(),
                            context + ": did not lower to a real " + lane + " attention emission: " + json);
                    compiledAttention = true;
                }
            }
            assertTrue(laneClaimedSegment, context + ": no segment was claimed by " + backendName
                    + ". Audit: " + combinedAudit);
            assertTrue(compiledAttention, context + ": no audit entry for grouped_query_attention. Audit: "
                    + combinedAudit);

            // Attention is two contractions (QK^T and softmax * V) around a softmax: the vendor keeps its own K
            // order and its own sum order, so the result is held to the central attention bound over the operands
            // the lane was fed (scale 0 is 1 / sqrt(headDim)), with the lane's declared share of exp.
            INDArray bound = MatmulContractionBound.attentionBound(headMajor(inputs.get("q")),
                    headMajor(inputs.get("k")), headMajor(inputs.get("v")), null, 1.0 / Math.sqrt(qkvShape[3]),
                    MatmulContractionBound.unitRoundoff(dtype),
                    MatmulContractionBound.vendorExpUlp(lane, "grouped_query_attention", dtype))
                    .permute(0, 2, 1, 3).dup('c');
            MatmulContractionBound.assertWithin(context, nativeExpected, actual, bound);
        }
    }

    private static Map<String, INDArray> dup(Map<String, INDArray> outputs) {
        Map<String, INDArray> copy = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> e : outputs.entrySet()) copy.put(e.getKey(), e.getValue().dup());
        return copy;
    }
}
