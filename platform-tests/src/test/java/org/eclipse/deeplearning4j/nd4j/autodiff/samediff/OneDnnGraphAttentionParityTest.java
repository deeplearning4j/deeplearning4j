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

import com.google.gson.JsonElement;
import com.google.gson.JsonParser;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ATTENTION rows on the oneDNN Graph lane (ADR-0184). The lane is a delegation lane: it is the list of ops the
 * library implements plus the central automatic translation, and it carries no attention mapping of its own.
 * Attention is a central composition over primitives ({@code attention_whole},
 * {@code AttentionWholeTemplates.h}) that asks the lane for each step in turn, and the lane answers from its op
 * list. For a row this composition states three steps the oneDNN Graph list does not carry exactly:
 * <ul>
 *   <li>the mass pass folds a floating SUM in ascending key order, as native does. oneDNN Graph's ReduceSum has no
 *   accumulation-order attribute (the library folds in whatever SIMD / thread-block order is fastest), so the lane
 *   declares {@code nativeFoldOrder = false} and the central reduce legality declines the floating SUM;</li>
 *   <li>the softmax weight is an Exp, which the library evaluates with its own vectorized polynomial: measured
 *   unbounded against native (a flushed denormal is a different special-value outcome), so the lane admits it only
 *   under the approximate-transcendental permission;</li>
 *   <li>HALF / BFLOAT16 storage is widened into the compute type with TypeCast, which turns a negative zero into
 *   a positive one, so no exact widening exists for those storages.</li>
 * </ul>
 * The row is therefore declined on this lane for every geometry below, and the lane does not stand in for it: it
 * supplies no native region, carries no native callback and builds no SDPA graph of its own. The vendor's
 * scaled-dot-product partition is a LOWERING rule over consecutive listed ops ({@code oneDnnCountSdpaChains}, ADR-0184
 * decision 2: a vendor fusion recognizes a run of ops the program already names, it never introduces one), so it can
 * only ever apply to a program that names those ops and never to an attention row as such.
 *
 * <p>Each row of the matrix -- grouped-query attention at group 1, 2 and 4, an additive logits bias (per head and
 * broadcast across heads), the implicit causal mask at {@code seqQ == seqK}, {@code seqQ > seqK} and
 * {@code seqK > seqQ}, FLOAT and BFLOAT16 -- is held to the decline contract three ways:
 * <ul>
 *   <li>under the strict {@code GraphExecutionMode.ONEDNN} (an unsupported range fails closed rather than
 *   switching backends) the plan fails with a lowering error;</li>
 *   <li>pinning the segment to the lane ({@code setSegmentBackendOverride}, the production admission) is refused:
 *   the lane does not admit the slot range;</li>
 *   <li>under AUTO the lane owns no segment and the output is a bit copy of the native op's output. (A host that
 *   also builds another vendor lane may hand the row to that lane instead; its output is then held to that lane's
 *   own contract, and only the absence of a oneDNN Graph segment is asserted here.)</li>
 * </ul>
 *
 * <p>Run (CPU, nd4j-native):
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=OneDnnGraphAttentionParityTest \
 *       -Dbackend.artifactId=nd4j-native \
 *       2&gt;&amp;1 | tee /tmp/onednn-graph-attention-parity.log
 * </pre>
 */
@Tag("dsp")
class OneDnnGraphAttentionParityTest {

    private static final String TARGET = "OneDNN Graph";

    /** Calls a strict plan or an AUTO plan is given to compile, replay and reach its steady state. */
    private static final int CALLS = DspPlanCompilation.DEFAULT_MAX_LANE_SETTLE_CALLS;

    private enum Scenario {
        /** {@code GraphExecutionMode.ONEDNN}: a range the lane does not admit fails closed. */
        STRICT_ONEDNN,
        /** Every segment pinned to the lane through the production admission. */
        PIN_TO_LANE,
        /** {@code GraphExecutionMode.AUTO}: the central dispatcher runs the declined row outside the lane. */
        AUTO
    }

    private boolean previousDsp;
    private boolean previousHelpers;
    private DataType savedDefaultType;
    private DataType savedDefaultFloatType;

    @BeforeEach
    void setUp() {
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "oneDNN Graph is a CPU/native-backend lane");
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN"),
                "this build was not compiled with HAVE_ONEDNN");
        LaneUnderTest.ONEDNN_GRAPH.requireRunnable();
        Nd4j.getEnvironment().allowHelpers(false);
        savedDefaultType = Nd4j.dataType();
        savedDefaultFloatType = Nd4j.defaultFloatingPointType();
    }

    @AfterEach
    void tearDown() {
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        if (savedDefaultType != null && savedDefaultFloatType != null) {
            Nd4j.setDefaultDataTypes(savedDefaultType, savedDefaultFloatType);
        }
    }

    // ── fixtures ──────────────────────────────────────────────────────────────────────────────

    /** Deterministic values in [-1, 1), so every attention output is a bounded convex combination. */
    private static INDArray uniform(long seed, DataType type, long... shape) {
        long n = 1;
        for (long d : shape) n *= d;
        double[] values = new double[(int) n];
        Random random = new Random(seed);
        for (int i = 0; i < values.length; i++) values[i] = random.nextDouble() * 2.0 - 1.0;
        try (INDArray wide = Nd4j.createFromArray(values)) {
            INDArray cast = wide.castTo(type);
            try {
                return cast.reshape(shape).dup();
            } finally {
                if (cast != wide) cast.close();
            }
        }
    }

    /**
     * One attention row: {@code grouped_query_attention} without a bias, {@code dot_product_attention_v2} with
     * one, over BSHD query / key / value of the given geometry.
     */
    private static final class AttentionCase {
        final String name;
        final DataType dtype;
        final long batch;
        final long seqQ;
        final long seqK;
        final int qHeads;
        final int kvHeads;
        final long headDim;
        final double scale;
        final boolean causal;
        /** The additive logits bias' shape, or null for no bias. */
        final long[] biasShape;

        AttentionCase(String name, DataType dtype, long batch, long seqQ, long seqK, int qHeads, int kvHeads,
                      long headDim, double scale, boolean causal, long[] biasShape) {
            this.name = name;
            this.dtype = dtype;
            this.batch = batch;
            this.seqQ = seqQ;
            this.seqK = seqK;
            this.qHeads = qHeads;
            this.kvHeads = kvHeads;
            this.headDim = headDim;
            this.scale = scale;
            this.causal = causal;
            this.biasShape = biasShape;
        }

        String opName() {
            return biasShape == null ? "grouped_query_attention" : "dot_product_attention_v2";
        }

        long[] qShape() {
            return new long[]{batch, seqQ, qHeads, headDim};
        }

        long[] kvShape() {
            return new long[]{batch, seqK, kvHeads, headDim};
        }

        /** Declares the row over placeholders q / k / v and names its output "out". */
        void build(SameDiff sd) {
            SDVariable q = sd.placeHolder("q", dtype, qShape());
            SDVariable k = sd.placeHolder("k", dtype, kvShape());
            SDVariable v = sd.placeHolder("v", dtype, kvShape());
            if (biasShape == null) {
                sd.nn().groupedQueryAttention("out", q, k, v, scale, causal, qHeads, kvHeads);
            } else {
                SDVariable bias = sd.var("bias", uniform(53L, dtype, biasShape));
                sd.nn().dotProductAttentionV2("out", q, v, k, null, null, bias, 0.0, 0.0, causal, false);
            }
            sd.setOutputs("out");
        }

        Map<String, INDArray> feed() {
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("q", uniform(11L, dtype, qShape()));
            inputs.put("k", uniform(23L, dtype, kvShape()));
            inputs.put("v", uniform(37L, dtype, kvShape()));
            return inputs;
        }

        @Override
        public String toString() {
            return name;
        }
    }

    /**
     * causal x bias x group (kvHeads fixed at 2, group in {1,2,4} gives qHeads in {2,4,8}, seqQ == seqK == 5; the
     * bias, when on, is {@code [1, qHeads, seqQ, seqK]}), the causal shapes with {@code seqQ != seqK} (the
     * implicit causal mask's right alignment: {@code seqQ=6 > seqK=4}; {@code seqQ=1, seqK=7} is the KV-cache
     * decode shape and {@code seqQ=4, seqK=6} a prefill continuation), a {@code [1, 1, seqQ, seqK]} bias broadcast
     * across every head under GQA, and a batched row beside an explicit scale -- each at FLOAT and BFLOAT16.
     */
    static Stream<Arguments> attentionCases() {
        List<AttentionCase> cases = new ArrayList<>();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.BFLOAT16}) {
            for (boolean causal : new boolean[]{false, true}) {
                for (boolean withBias : new boolean[]{false, true}) {
                    for (int group : new int[]{1, 2, 4}) {
                        int qHeads = 2 * group;
                        cases.add(new AttentionCase(
                                "causal=" + causal + ",bias=" + withBias + ",group=" + group + ",dtype=" + dtype,
                                dtype, 1, 5, 5, qHeads, 2, 8, 0.0, causal,
                                withBias ? new long[]{1, qHeads, 5, 5} : null));
                    }
                }
            }
            cases.add(new AttentionCase("causal,seqQ=6,seqK=4,group=2,dtype=" + dtype, dtype, 1, 6, 4, 4, 2, 8, 0.0,
                    true, null));
            for (long[] shape : new long[][]{{1, 7}, {4, 6}}) {
                for (int group : new int[]{1, 2}) {
                    cases.add(new AttentionCase("causal,seqQ=" + shape[0] + ",seqK=" + shape[1] + ",group=" + group
                            + ",dtype=" + dtype, dtype, 1, shape[0], shape[1], 2 * group, 2, 8, 0.0, true, null));
                }
            }
            cases.add(new AttentionCase("bias-broadcast,group=2,dtype=" + dtype, dtype, 1, 5, 5, 4, 2, 8, 0.0, false,
                    new long[]{1, 1, 5, 5}));
        }
        cases.add(new AttentionCase("batch=2,group=2,dtype=" + DataType.FLOAT, DataType.FLOAT, 2, 6, 6, 4, 2, 8, 0.0,
                false, null));
        cases.add(new AttentionCase("group=4,scale=0.3,dtype=" + DataType.FLOAT, DataType.FLOAT, 1, 5, 5, 8, 2, 8,
                0.3, false, null));
        List<Arguments> arguments = new ArrayList<>();
        for (AttentionCase c : cases) arguments.add(Arguments.of(c));
        return arguments.stream();
    }

    // ── the three scenarios ───────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0}")
    @MethodSource("attentionCases")
    void attentionFailsClosedUnderStrictOneDnn(AttentionCase c) {
        declined(Scenario.STRICT_ONEDNN, c);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("attentionCases")
    void attentionIsNotAdmittedWhenPinnedToTheLane(AttentionCase c) {
        declined(Scenario.PIN_TO_LANE, c);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("attentionCases")
    void attentionRunsOutsideOneDnnBitExactUnderAuto(AttentionCase c) {
        declined(Scenario.AUTO, c);
    }

    // ── harness ───────────────────────────────────────────────────────────────────────────────

    private void declined(Scenario scenario, AttentionCase c) {
        Nd4j.setDefaultDataTypes(c.dtype, c.dtype);
        try (SameDiff sd = SameDiff.create()) {
            c.build(sd);
            Map<String, INDArray> inputs = c.feed();
            Map<String, INDArray> oracle = runEager(sd, inputs, "out");
            InferenceSession.setDynamicShapePlanEnabled(true);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(scenario == Scenario.STRICT_ONEDNN ? GraphExecutionMode.ONEDNN
                    : GraphExecutionMode.AUTO);
            switch (scenario) {
                case STRICT_ONEDNN:
                    assertFailsClosed(sd, inputs, c);
                    break;
                case PIN_TO_LANE:
                    assertPinRefused(sd, inputs, c);
                    break;
                default:
                    assertRunsOutsideTheLane(sd, inputs, oracle.get("out"), c);
                    break;
            }
        }
    }

    /** The native op, run eagerly: slot by slot with the dynamic shape plan off and the helpers off. */
    private Map<String, INDArray> runEager(SameDiff sd, Map<String, INDArray> inputs, String... outputs) {
        GraphExecutionMode savedMode = sd.getGraphExecutionMode();
        boolean savedDsp = InferenceSession.isDynamicShapePlanEnabled();
        sd.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            Map<String, INDArray> result = new LinkedHashMap<>();
            for (Map.Entry<String, INDArray> e : sd.output(inputs, outputs).entrySet())
                result.put(e.getKey(), e.getValue().dup());
            return result;
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(savedDsp);
            sd.setGraphExecutionMode(savedMode);
        }
    }

    /** The messages of {@code failure} and every cause, lowercased, for the fail-closed message guard. */
    private static String failureMessage(Throwable failure) {
        StringBuilder message = new StringBuilder();
        for (Throwable current = failure; current != null; current = current.getCause()) {
            if (current.getMessage() != null) message.append(current.getMessage()).append(' ');
        }
        return message.toString().toLowerCase();
    }

    /**
     * Strict ONEDNN: the row is off the lane's list and the lane supplies no native region for it, so no backend
     * admits its segment and the plan fails with a complete-lowering error instead of running the op natively.
     */
    private static void assertFailsClosed(SameDiff sd, Map<String, INDArray> inputs, AttentionCase c) {
        RuntimeException failure = assertThrows(RuntimeException.class, () -> {
            for (int call = 0; call < CALLS; ++call) sd.output(inputs, "out");
        }, c + ": strict ONEDNN must fail closed for " + c.opName() + " -- the lane has no attention mapping and "
                + "runs no native op in its place");
        String message = failureMessage(failure);
        assertTrue(message.contains("lower") || message.contains("compile") || message.contains("admit"),
                c + ": the failure must identify the missing lowering, not an unrelated error: " + message);
    }

    /** The production admission refuses a pin of every segment of the plan to the lane. */
    private static void assertPinRefused(SameDiff sd, Map<String, INDArray> inputs, AttentionCase c) {
        sd.output(inputs, "out");
        DspHandle handle = sd.dsp();
        assumeTrue(handle.availableBackends().contains(TARGET), "no " + TARGET + " runtime in this artifact");
        handle.setBackendPriority(TARGET);
        assertTrue(handle.numSegments() > 0, c + ": a segment is required");
        for (int segment = 0; segment < handle.numSegments(); ++segment) {
            final int index = segment;
            IllegalStateException refused = assertThrows(IllegalStateException.class,
                    () -> BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), index, TARGET),
                    c + ": segment " + segment + " holds " + c.opName() + ", whose composition the oneDNN Graph list "
                            + "cannot state step by step, which a delegation lane must not admit");
            assertTrue(refused.getMessage() != null && refused.getMessage().contains("does not admit"),
                    c + ": the refusal must say the lane does not admit the slot range: " + refused.getMessage());
        }
    }

    /**
     * AUTO with the lane first in the priority: the lane is asked, declines, and the central dispatcher runs the row
     * on another lane or as the native op. The lane owns no segment; with no other vendor lane involved every
     * call's output is a bit copy of the native op's.
     */
    private void assertRunsOutsideTheLane(SameDiff sd, Map<String, INDArray> inputs, INDArray oracle,
                                          AttentionCase c) {
        sd.compileNativeDynamicShapePlan("out");
        DspHandle handle = sd.dsp();
        handle.setBackendPriority(TARGET);
        List<INDArray> outputs = new ArrayList<>();
        for (int call = 0; call < CALLS; ++call) outputs.add(sd.output(inputs, "out").get("out").dup());

        for (int segment = 0; segment < handle.numSegments(); ++segment) {
            String backend = handle.segmentCompiledBackend(segment);
            assertFalse(backend != null && backend.contains("OneDNN"),
                    c + ": the oneDNN Graph lane has no attention mapping, so it must not own segment " + segment
                            + ": " + backend);
        }
        if (ownedByAnotherVendorLane(handle)) {
            System.out.println("outcome=other-vendor-lane " + c + " (bit-exactness is that lane's own contract)");
            return;
        }
        byte[] expected = bits(oracle);
        for (int call = 0; call < outputs.size(); ++call)
            assertArrayEquals(expected, bits(outputs.get(call)),
                    c + ": call " + call + " output is not a bit copy of native");
    }

    /** Whether a segment of {@code handle} was compiled by one of the plan's vendor lanes (any but "CPU"). */
    private static boolean ownedByAnotherVendorLane(DspHandle handle) {
        Set<String> lanes = new HashSet<>();
        for (JsonElement entry : new JsonParser().parse(handle.availableBackends()).getAsJsonArray()) {
            String name = entry.getAsJsonObject().get("name").getAsString();
            if (!"CPU".equals(name)) lanes.add(name);
        }
        for (int segment = 0; segment < handle.numSegments(); ++segment) {
            String backend = handle.segmentCompiledBackend(segment);
            if (backend != null && lanes.contains(backend)) return true;
        }
        return false;
    }

    private static byte[] bits(INDArray array) {
        try (INDArray dense = array.dup('c')) {
            ByteBuffer buffer = dense.data().asNio();
            byte[] out = new byte[Math.toIntExact(dense.length() * dense.dataType().width())];
            for (int i = 0; i < out.length; ++i) out[i] = buffer.get(i);
            return out;
        }
    }
}
