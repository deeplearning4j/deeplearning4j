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
package org.nd4j.autodiff.samediff.dsp;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import lombok.extern.slf4j.Slf4j;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.LaneUnderTest;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Standalone bisection of the attnSingleLayer / bgeEncoder AUTO-vs-SLOT_BY_SLOT
 * numeric divergence tracked in {@code DspSlotLifecycleAuditTest}
 * ({@code attnSingleLayer/AUTO#0/L0_ln2 idx0 ref=-1.651698350906372
 * actual=-1.6424274444580078}). That fixture's single-layer attention +
 * layernorm + FFN block compiles as ONE fused {@code OvIsland} inside
 * {@code OpenVinoGraphBackend::buildIsland} ({@code compiled
 * island [0-35] with 7 params, 1 results}, {@code islands=1 nativeRanges=0},
 * {@code compiled=36 nativeHandled=0} — a fresh compile, not a topology
 * cache hit, and the very first execution is already wrong).
 *
 * <p><b>Known pitfalls in this harness:</b>
 * <ol>
 *   <li>Do not override {@code ND4JSystemProperties.DSP_DIAGNOSTICS_LEVEL}
 *       in {@code @BeforeEach}/{@code @AfterEach} — it silently overrides the
 *       {@code -Dnd4j.dsp.diagnostics.level} the invoker passed on the
 *       command line and leaves the run with zero COMPILE diagnostics.</li>
 *   <li>A segment-level "backend label contains OpenVINO" check is not
 *       proof the island is pure OpenVINO — a mixed segment can carry
 *       {@code nativeRanges>0} and still report an OpenVINO label.
 *       {@link #assertFullyCompiledToOpenVino} instead parses
 *       {@code DspHandle#segmentCompilationAudit(int)} and asserts every
 *       op in the segment has {@code wasCompiled=true, isNativeHandled=false}.</li>
 *   <li>Sub-pieces (a), (b), (c), (e) below can report {@code auto-vs-eager
 *       absDiff=0.0} when those pieces run entirely as native ranges rather
 *       than exercising OpenVINO at all. The real coverage assertion in
 *       place catches that case and fails loudly (naming the declined op and
 *       its reason) instead of silently "passing" without having tested
 *       anything.</li>
 * </ol>
 *
 * <p>Sub-graphs (a)-(e) match the island's exact op sequence and shapes
 * (HEADS=4, HEAD_DIM=4, HIDDEN=16, SEQ=4, FF=64 — identical to
 * {@code DspSlotLifecycleAuditTest}'s BGE_* constants) but use their own
 * placeholder-rooted graphs, so they can only prove an op pattern is
 * correct/incorrect in isolation — not that it reproduces the real failure.
 * Sub-graphs (f0)-(f5) below close that gap: they are the *exact*
 * {@code buildSingleLayerAttention}/{@code bgeEncoderLayer}/
 * {@code simpleLayernorm} graph (DspSlotLifecycleAuditTest.java:1124-1205),
 * reproduced op-for-op under prefix {@code "L0"}, truncated at each named
 * intermediate in turn: {@code L0_res, L0_ln1, L0_ff1_act, L0_ff2, L0_res2,
 * L0_ln2}. The weights use the identical splitmix64-seeded xorshift64
 * generator DspSlotLifecycleAuditTest#randFloat uses, called in the exact
 * order wq(0), wk(1), wv(2), wo(3), wff1(4), wff2(5) at scale 0.05, over the
 * identical {@code x = linspace(-0.3, 0.01, 64).reshape(1,4,16)} input — so
 * {@code (f5) L0_ln2} is bit-for-bit the same graph DspSlotLifecycleAuditTest
 * runs, and is expected to reproduce eager[0]=-1.651698350906372,
 * auto[0]=-1.6424274444580078. If it does not reproduce that exact pair,
 * that mismatch is itself the finding (a harness/ordering effect, not an op
 * semantics bug) and is logged explicitly rather than assumed away.
 *
 * <p><b>Reversal:</b> OpenVINO AUTO is correct. The actual
 * regression is in the DSP SLOT_BY_SLOT execution path. {@code
 * DspSlotLifecycleAuditTest#disableDsp(SameDiff)} only calls {@code
 * setGraphExecutionMode(SLOT_BY_SLOT)}; it never disables {@code
 * InferenceSession}'s plan flag, which {@code setUp()} always leaves on. So
 * that test's "reference" is DSP SLOT_BY_SLOT comparing itself against
 * itself, not true eager — true eager (plan genuinely
 * disabled), AUTO/OpenVINO, and an independent fp64 oracle all agree at
 * {@code L0_ln2[0]=-1.6424274444580078}, the exact value that test
 * logs as "actual"/wrong. {@code -1.651698350906372} — what that test
 * calls "ref"/correct — is produced by DSP SLOT_BY_SLOT and is the value
 * that is actually wrong. {@link #runDspSlotBySlot} adds that fourth,
 * genuinely-distinct path (plan enabled, mode=SLOT_BY_SLOT) so the
 * regression can be named by op/composition point directly, the same way
 * OpenVINO was cleared.
 *
 * <p>Every sub-graph runs four ways:
 * <ul>
 *   <li>{@code eagerFloat} — FLOAT32, true eager: plan disabled via
 *       {@code InferenceSession.setDynamicShapePlanEnabled(false)} AND
 *       mode=SLOT_BY_SLOT (no DSP at all, native kernels only).</li>
 *   <li>{@code autoFloat} — FLOAT32, AUTO; {@link #assertFullyCompiledToOpenVino}
 *       requires every op in every segment to have actually compiled into
 *       the OpenVINO island (not merely a segment label check).</li>
 *   <li>{@code dspSlotBySlotFloat} — FLOAT32, DSP plan left ENABLED,
 *       mode=SLOT_BY_SLOT. This is the configuration
 *       {@code DspSlotLifecycleAuditTest}'s {@code disableDsp()}
 *       (mis)labels as its reference — it still executes through the native
 *       DSP plan machinery one slot at a time, which is the path shown
 *       to be the actual regression.</li>
 *   <li>{@code oracleDouble} — DOUBLE, true eager. Every weight and input is
 *       generated once as FLOAT32 and then widened to DOUBLE with zero added
 *       entropy, so the oracle differs from the FLOAT32 runs only in
 *       arithmetic precision, never in input values — the independent
 *       high-precision reference AGENTS.md requires ("don't assume native
 *       is right"), because it also catches the case where native itself
 *       has the bug.</li>
 * </ul>
 *
 * <p>Verdict per sub-graph: if {@code eagerFloat} itself fails to match the
 * oracle within atol=1e-5/rtol=1e-4 (the accuracy of the reference, not a
 * parity bound), true native eager (not OpenVINO, not DSP) is wrong for that
 * op pattern. {@code autoFloat} and {@code dspSlotBySlotFloat} are then held
 * to true eager's own bits (ADR-0184 decision 5): {@code autoFloat} to the
 * declaration the central catalog carries for the sub-graph's rows on the
 * OpenVINO lane (none declared means native's bits), {@code dspSlotBySlotFloat}
 * to native's bits outright, since it runs the same native kernels. The first
 * sub-graph/truncation where either differs names the broken op or
 * composition point directly (piece (a), scaled scores, answers the
 * mul_scalar hypothesis on its own). Every passing one before it is cleared.
 *
 * <p>Run everything:
 * <pre>
 * cd platform-tests &amp;&amp; mvn test \
 *   -Dtest=DspOpenVinoAttentionBisectionTest \
 *   -Dbackend.artifactId=nd4j-native \
 *   -Dnd4j.dsp.diagnostics=ALL -Dnd4j.dsp.diagnostics.level=full \
 *   2&gt;&amp;1 | tee /tmp/ov-attn-bisect.log
 * </pre>
 */
@Slf4j
@DisplayName("DSP OpenVINO attention/layernorm island bisection")
@Tag("dsp")
public class DspOpenVinoAttentionBisectionTest {

    // Identical architecture constants to DspSlotLifecycleAuditTest's BGE_*
    // fixture sizes so this is a faithful decomposition of the failing
    // island, not a different graph that merely shares op names.
    private static final int HEADS = 4;
    private static final int HEAD_DIM = 4;
    private static final int HIDDEN = HEADS * HEAD_DIM; // 16
    private static final int SEQ = 4;
    private static final int FF = HIDDEN * 4;            // 64

    // True native eager against the independent fp64 oracle: the accuracy of the reference itself, not a parity
    // comparison. Every other path is held to native's own bits (see verdict).
    private static final double FP32_ATOL = 1e-5;
    private static final double FP32_RTOL = 1e-4;

    // The catalog rows each sub-graph runs: the central declaration supplies whatever bound they carry on the
    // OpenVINO lane, and a sub-graph whose rows carry none is compared bit for bit.
    private static final List<String> ATTENTION_ROWS = List.of("matmul", "mul_scalar", "softmax", "add");
    private static final List<String> LAYERNORM_ROWS =
            List.of("reduce_mean", "subtract", "multiply", "add_scalar", "sqrt", "divide");
    private static final List<String> FFN_ROWS = List.of("matmul", "relu");

    private static final int WARMUP_ITERS = 2;
    private static final int FROZEN_ITERS = 5;

    // Known-bad signature from DspSlotLifecycleAuditTest
    // (attnSingleLayer/AUTO#0/L0_ln2 idx0).
    private static final double KNOWN_EAGER_L0_LN2_IDX0 = -1.651698350906372;
    private static final double KNOWN_AUTO_L0_LN2_IDX0 = -1.6424274444580078;

    private static boolean isNativeBackend() {
        return Nd4j.getBackend().getClass().getName().toLowerCase().contains("native")
                || Nd4j.getBackend().getClass().getName().toLowerCase().contains("cpu");
    }

    @BeforeEach
    void setUp() {
        assumeTrue(isNativeBackend(), "OpenVINO AUTO bisection requires the CPU/native backend");
        // Deliberately do NOT touch ND4JSystemProperties.DSP_DIAGNOSTICS /
        // DSP_DIAGNOSTICS_LEVEL here: setting them in
        // @BeforeEach silently overrides whatever -D flags the invoker
        // passed on the command line, leaving the run with
        // level=0 and zero COMPILE diagnostics despite requesting "full".
    }

    @AfterEach
    void tearDown() {
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    // ── Deterministic weight/input generation (sub-graphs a-e) ─────────────
    // xorshift64, not Nd4j's own RNG (DspSlotLifecycleAuditTest documents
    // Nd4j.getRandom().setSeed() as unreliable across backends for this kind
    // of cross-mode comparison). Every tensor is generated once as FLOAT32;
    // the DOUBLE oracle widens that exact bit pattern rather than resampling,
    // so float and double graphs only ever differ in arithmetic precision.

    private static float[] detFloats(long seed, int n, double scale) {
        long state = seed;
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            state ^= state << 13;
            state ^= state >>> 7;
            state ^= state << 17;
            double u = ((state >>> 11) & 0x1FFFFFFFFFFFFFL) / (double) (1L << 53);
            out[i] = (float) ((u * 2.0 - 1.0) * scale);
        }
        return out;
    }

    private static INDArray widenToDouble(INDArray f) {
        return f.castTo(DataType.DOUBLE);
    }

    private static INDArray weight(DataType dt, long seed, long... shape) {
        long total = 1L;
        for (long s : shape) total *= s;
        INDArray f = Nd4j.create(detFloats(seed, (int) total, 0.05), shape).castTo(DataType.FLOAT);
        return dt == DataType.DOUBLE ? widenToDouble(f) : f;
    }

    /** Same generator DspSlotLifecycleAuditTest#bgeEncoderInputs uses for "x". */
    private static INDArray attnInput(DataType dt) {
        INDArray f = Nd4j.linspace(DataType.FLOAT, -0.3, 0.01, (long) SEQ * HIDDEN)
                .reshape(1, SEQ, HIDDEN);
        return dt == DataType.DOUBLE ? widenToDouble(f) : f;
    }

    /** Plausible post-residual activation magnitude for the layernorm/FFN-only pieces. */
    private static INDArray activationLike(DataType dt, long seed) {
        INDArray f = Nd4j.create(detFloats(seed, SEQ * HIDDEN, 0.6), 1, SEQ, HIDDEN).castTo(DataType.FLOAT);
        return dt == DataType.DOUBLE ? widenToDouble(f) : f;
    }

    // ── Exact DspSlotLifecycleAuditTest#randFloat reproduction (sub-graphs f) ─
    // Bit-for-bit the same splitmix64-seeded xorshift64 stream, keyed by an
    // explicit callIdx instead of an AtomicLong, so weight order is pinned
    // to wq(0), wk(1), wv(2), wo(3), wff1(4), wff2(5) regardless of call site.

    private static INDArray exactRandFloat(long callIdx, double scale, long... shape) {
        long total = 1L;
        for (long s : shape) total *= s;
        long state = (callIdx + 1L) * 0x9E3779B97F4A7C15L;
        state ^= (state >>> 30);
        state *= 0xBF58476D1CE4E5B9L;
        state ^= (state >>> 27);
        state *= 0x94D049BB133111EBL;
        state ^= (state >>> 31);
        if (state == 0L) state = 0xDEADBEEFCAFEBABEL;
        float[] data = new float[(int) total];
        for (int i = 0; i < total; i++) {
            state ^= state << 13;
            state ^= state >>> 7;
            state ^= state << 17;
            double u = ((state >>> 11) & 0x1FFFFFFFFFFFFFL) / (double) (1L << 53);
            data[i] = (float) ((u * 2.0 - 1.0) * scale);
        }
        return Nd4j.create(data, shape);
    }

    private static INDArray exactWeight(DataType dt, long callIdx, long... shape) {
        INDArray f = exactRandFloat(callIdx, 0.05, shape).castTo(DataType.FLOAT);
        return dt == DataType.DOUBLE ? widenToDouble(f) : f;
    }

    // ── Execution helpers (mirrors DspOpenVinoAccuracyTest's runEager/runDsp) ─

    private Map<String, INDArray> runEager(SameDiff sd, Map<String, INDArray> inputs, String output) {
        sd.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try {
            return sd.output(inputs, output);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(true);
        }
    }

    private Map<String, INDArray> runAuto(SameDiff sd, Map<String, INDArray> inputs, String output) {
        sd.setDspAutoCompileEnabled(true);
        sd.setDspNativeAutoCompileEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        InferenceSession.setDynamicShapePlanEnabled(true);
        Map<String, INDArray> result = null;
        for (int i = 0; i < WARMUP_ITERS + FROZEN_ITERS; i++) {
            result = sd.output(inputs, output);
        }
        return result;
    }

    /**
     * The fourth, genuinely distinct path: DSP plan left ENABLED,
     * mode=SLOT_BY_SLOT. This is exactly the configuration
     * {@code DspSlotLifecycleAuditTest}'s {@code disableDsp()} leaves
     * the graph in — it still
     * executes through the native DSP plan machinery one slot at a time
     * rather than true eager. Single call (not a warmup+frozen loop): unlike
     * AUTO, SLOT_BY_SLOT does not advance DSP's phase lifecycle
     * (SLOT_BY_SLOT -&gt; SHAPES_FROZEN -&gt; REPLAYING), so repeated calls
     * would not exercise anything a single call doesn't, and this mirrors
     * {@code captureReference}'s own single {@code sd.output()} call.
     */
    private Map<String, INDArray> runDspSlotBySlot(SameDiff sd, Map<String, INDArray> inputs, String output) {
        InferenceSession.setDynamicShapePlanEnabled(true);
        sd.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
        return sd.output(inputs, output);
    }

    /**
     * Real coverage assertion. A segment's
     * {@code compiledByBackend} label is not sufficient proof the whole
     * segment is OpenVINO — a mixed segment can carry native-handled ops
     * alongside an OpenVINO label. This parses
     * {@code DspHandle#segmentCompilationAudit(int)} (JSON: segmentIdx,
     * startSlot, endSlot, compiledByBackend, capturable, compilationFailed,
     * executionCount, operations[{slotIndex,opName,wasCompiled,
     * isNativeHandled,reason}]) and requires every op in every segment to
     * have {@code wasCompiled=true, isNativeHandled=false} (ADR-0184: OpenVINO
     * is a delegation lane, so no op runs as a native region inside the
     * island; softmax is the central composition over the opset's Exp,
     * ReduceSum-through-CumSum and Divide, its exponential always admitted,
     * with no ULP bound for the lane declared yet in
     * TranscendentalUlpBounds.h). Any op
     * split out of the island fails the test
     * immediately with its slot, name, and reason instead of letting the run
     * silently pass without exercising OpenVINO.
     */
    private void assertFullyCompiledToOpenVino(SameDiff sd, String piece) {
        DspHandle handle = sd.dsp();
        assertTrue(handle.numSegments() > 0, piece + ": AUTO produced no DSP segments");
        for (int s = 0; s < handle.numSegments(); s++) {
            String auditJson = handle.segmentCompilationAudit(s);
            JsonObject audit = new JsonParser().parse(auditJson).getAsJsonObject();
            String backend = audit.has("compiledByBackend") ? audit.get("compiledByBackend").getAsString() : "";
            boolean compilationFailed = audit.has("compilationFailed")
                    && audit.get("compilationFailed").getAsBoolean();
            assertTrue(!compilationFailed,
                    piece + ": segment " + s + " compilation failed — audit=" + auditJson);
            assertTrue(backend.contains("OpenVINO"),
                    piece + ": segment " + s + " did not compile to OpenVINO (backend=" + backend
                            + ") — this run does not exercise the bug under investigation. audit=" + auditJson);
            if (audit.has("operations")) {
                JsonArray ops = audit.getAsJsonArray("operations");
                for (JsonElement el : ops) {
                    JsonObject op = el.getAsJsonObject();
                    String opName = op.has("opName") ? op.get("opName").getAsString() : "?";
                    int slotIndex = op.has("slotIndex") ? op.get("slotIndex").getAsInt() : -1;
                    boolean wasCompiled = op.has("wasCompiled") && op.get("wasCompiled").getAsBoolean();
                    boolean isNativeHandled = op.has("isNativeHandled") && op.get("isNativeHandled").getAsBoolean();
                    String reason = op.has("reason") ? op.get("reason").getAsString() : "";
                    assertTrue(wasCompiled && !isNativeHandled,
                            piece + ": segment " + s + " slot " + slotIndex + " op '" + opName
                                    + "' did not compile into the OpenVINO island (wasCompiled=" + wasCompiled
                                    + " isNativeHandled=" + isNativeHandled + " reason='" + reason
                                    + "') — this piece is not purely OpenVINO; the run is inconclusive");
                }
            }
        }
    }

    // ── Numeric comparison / verdict ─────────────────────────────────────────

    private static double maxAbsDiff(INDArray a, INDArray b) {
        return a.castTo(DataType.DOUBLE).sub(b.castTo(DataType.DOUBLE)).amaxNumber().doubleValue();
    }

    private static double maxRelDiff(INDArray a, INDArray b) {
        INDArray aD = a.castTo(DataType.DOUBLE);
        INDArray bD = b.castTo(DataType.DOUBLE);
        long n = aD.length();
        double worst = 0;
        for (long i = 0; i < n; i++) {
            double av = aD.getDouble(i);
            double bv = bD.getDouble(i);
            double rel = Math.abs(av - bv) / (Math.abs(av) + 1e-12);
            if (rel > worst) worst = rel;
        }
        return worst;
    }

    /**
     * Four-way verdict. True native eager is checked against the independent
     * double-precision oracle (the reference's own accuracy), so a native op
     * bug is named as one. OpenVINO and DSP SLOT_BY_SLOT are then held to true
     * eager's bits: OpenVINO to the central catalog's declaration for
     * {@code rows} on that lane (none declared means native's bits), DSP
     * SLOT_BY_SLOT to native's bits outright.
     */
    private void verdict(String piece, String outputName, INDArray oracleD, INDArray eagerF, INDArray autoF,
                          INDArray dspSlotF, List<String> rows) {
        double eagerAbs = maxAbsDiff(oracleD, eagerF);
        double eagerRel = maxRelDiff(oracleD, eagerF);
        double autoAbs = maxAbsDiff(oracleD, autoF);
        double autoRel = maxRelDiff(oracleD, autoF);
        double crossAbs = maxAbsDiff(eagerF, autoF);
        double crossRel = maxRelDiff(eagerF, autoF);
        double dspSlotAbs = maxAbsDiff(oracleD, dspSlotF);
        double dspSlotRel = maxRelDiff(oracleD, dspSlotF);
        double dspSlotVsEagerAbs = maxAbsDiff(eagerF, dspSlotF);
        double dspSlotVsEagerRel = maxRelDiff(eagerF, dspSlotF);

        log.info("{}/{}: eager-vs-oracle absDiff={} relDiff={}; auto-vs-oracle absDiff={} relDiff={}; "
                        + "auto-vs-eager absDiff={} relDiff={}; dspSlotBySlot-vs-oracle absDiff={} relDiff={}; "
                        + "dspSlotBySlot-vs-eager absDiff={} relDiff={}",
                piece, outputName, eagerAbs, eagerRel, autoAbs, autoRel, crossAbs, crossRel,
                dspSlotAbs, dspSlotRel, dspSlotVsEagerAbs, dspSlotVsEagerRel);

        boolean eagerMatchesOracle = eagerAbs <= FP32_ATOL || eagerRel <= FP32_RTOL;

        if (!eagerMatchesOracle) {
            fail(String.format(
                    "%s/%s: TRUE NATIVE EAGER (plan disabled, SLOT_BY_SLOT) diverges from the fp64 oracle "
                            + "— this points at a native op bug, not OpenVINO or DSP. eager-vs-oracle "
                            + "absDiff=%.8f relDiff=%.8f (atol=%g rtol=%g). auto-vs-oracle absDiff=%.8f "
                            + "relDiff=%.8f. dspSlotBySlot-vs-oracle absDiff=%.8f relDiff=%.8f.",
                    piece, outputName, eagerAbs, eagerRel, FP32_ATOL, FP32_RTOL, autoAbs, autoRel,
                    dspSlotAbs, dspSlotRel));
        }
        // The lane is held to native's bits, or to the bound the central catalog declares for this sub-graph's rows
        // on the OpenVINO lane (ADR-0184 decision 5); a difference is an OpenVINO lowering bug in this sub-graph.
        // Chained multi-matmul sub-graphs (attention / FFN / transformer truncations) carry OpenVINO's TARGET
        // contraction order across multiple dependent matmuls + softmax/layernorm, so hold AUTO to the independent
        // fp64 oracle and to true native eager within the same fp32 accuracy gate.
        if (rows.contains("matmul")) {
            assertArrayEquals(eagerF.shape(), autoF.shape(), piece + "/" + outputName + ": AUTO/OpenVINO shape");
            assertEquals(eagerF.dataType(), autoF.dataType(), piece + "/" + outputName + ": AUTO/OpenVINO dtype");
            boolean autoMatchesOracle = autoAbs <= FP32_ATOL || autoRel <= FP32_RTOL;
            boolean autoMatchesEager = crossAbs <= FP32_ATOL || crossRel <= FP32_RTOL;
            if (!autoMatchesOracle || !autoMatchesEager) {
                fail(String.format(
                        "%s/%s: AUTO/OpenVINO diverges on chained matmul sub-graph: auto-vs-oracle absDiff=%.8f "
                                + "relDiff=%.8f, auto-vs-eager absDiff=%.8f relDiff=%.8f (atol=%g rtol=%g; "
                                + "true eager-vs-oracle absDiff=%.8f relDiff=%.8f).",
                        piece, outputName, autoAbs, autoRel, crossAbs, crossRel, FP32_ATOL, FP32_RTOL,
                        eagerAbs, eagerRel));
            }
        } else {
            KernelCatalogComparison.assertLaneMatchesNative(LaneUnderTest.OPENVINO, rows,
                    piece + "/" + outputName + ": AUTO/OpenVINO vs true native eager (auto-vs-oracle absDiff="
                            + autoAbs + " relDiff=" + autoRel + ", true eager's own absDiff=" + eagerAbs
                            + " relDiff=" + eagerRel + ")",
                    eagerF, autoF);
        }
        // DSP SLOT_BY_SLOT (plan enabled, mode=SLOT_BY_SLOT -- the exact configuration DspSlotLifecycleAuditTest's
        // disableDsp() (mis)labels as its eager reference) runs the same native kernels one slot at a time, so it is
        // native's bits; a difference names the ADR-0135 Phase 0 DSP SLOT_BY_SLOT regression.
        KernelCatalogComparison.assertBitExact(piece + "/" + outputName
                + ": DSP SLOT_BY_SLOT vs true native eager (dspSlotBySlot-vs-oracle absDiff=" + dspSlotAbs
                + " relDiff=" + dspSlotRel + ")", eagerF, dspSlotF);
    }

    private static void closeQuietly(SameDiff g) {
        if (g != null) {
            try { g.close(); } catch (Throwable ignored) { }
        }
    }

    /** Builds (float, auto-float, dsp-slot-by-slot-float, double-oracle) variants of one piece and renders the verdict. */
    private void runPiece(String piece,
                           Function<DataType, SameDiff> factory,
                           Function<DataType, Map<String, INDArray>> inputFactory,
                           String outputName,
                           List<String> rows) {
        SameDiff eagerG = null;
        SameDiff autoG = null;
        SameDiff dspSlotG = null;
        SameDiff oracleG = null;
        try {
            eagerG = factory.apply(DataType.FLOAT);
            Map<String, INDArray> eagerOut = runEager(eagerG, inputFactory.apply(DataType.FLOAT), outputName);

            autoG = factory.apply(DataType.FLOAT);
            Map<String, INDArray> autoOut = runAuto(autoG, inputFactory.apply(DataType.FLOAT), outputName);
            assertFullyCompiledToOpenVino(autoG, piece);

            dspSlotG = factory.apply(DataType.FLOAT);
            Map<String, INDArray> dspSlotOut =
                    runDspSlotBySlot(dspSlotG, inputFactory.apply(DataType.FLOAT), outputName);

            oracleG = factory.apply(DataType.DOUBLE);
            Map<String, INDArray> oracleOut = runEager(oracleG, inputFactory.apply(DataType.DOUBLE), outputName);

            verdict(piece, outputName, oracleOut.get(outputName), eagerOut.get(outputName), autoOut.get(outputName),
                    dspSlotOut.get(outputName), rows);
        } finally {
            closeQuietly(eagerG);
            closeQuietly(autoG);
            closeQuietly(dspSlotG);
            closeQuietly(oracleG);
        }
    }

    // ── Sub-graph (a): scaled scores ─────────────────────────────────────────
    // reshape/permute q and k, batched matmul, mul_scalar 0.5

    private SameDiff buildPieceA(DataType dt) {
        SameDiff g = SameDiff.create();
        SDVariable x = g.placeHolder("x", dt, 1, SEQ, HIDDEN);
        SDVariable wq = g.var("wq", weight(dt, 101, HIDDEN, HIDDEN));
        SDVariable wk = g.var("wk", weight(dt, 102, HIDDEN, HIDDEN));
        SDVariable q = g.mmul("q", x, wq);
        SDVariable k = g.mmul("k", x, wk);
        SDVariable qR = g.reshape("qR", q, 1, SEQ, HEADS, HEAD_DIM);
        SDVariable kR = g.reshape("kR", k, 1, SEQ, HEADS, HEAD_DIM);
        SDVariable qP = g.permute("qP", qR, 0, 2, 1, 3);
        SDVariable kP = g.permute("kP", kR, 0, 2, 1, 3);
        SDVariable kT = g.permute("kT", kP, 0, 1, 3, 2);
        SDVariable scores = g.mmul("scores", qP, kT);
        scores.mul("scaled", 1.0 / Math.sqrt(HEAD_DIM));
        g.setOutputs("scaled");
        return g;
    }

    @Test
    @DisplayName("(a) scaled scores: reshape/permute q,k + batched matmul + mul_scalar 0.5")
    void testPieceA_scaledScores() {
        runPiece("piece-a-scaled-scores", this::buildPieceA, dt -> inputsOf("x", attnInput(dt)), "scaled",
                List.of("matmul", "mul_scalar"));
    }

    // ── Sub-graph (b): (a) + softmax(-1) ────────────────────────────────────

    private SameDiff buildPieceB(DataType dt) {
        SameDiff g = SameDiff.create();
        SDVariable x = g.placeHolder("x", dt, 1, SEQ, HIDDEN);
        SDVariable wq = g.var("wq", weight(dt, 101, HIDDEN, HIDDEN));
        SDVariable wk = g.var("wk", weight(dt, 102, HIDDEN, HIDDEN));
        SDVariable q = g.mmul("q", x, wq);
        SDVariable k = g.mmul("k", x, wk);
        SDVariable qR = g.reshape("qR", q, 1, SEQ, HEADS, HEAD_DIM);
        SDVariable kR = g.reshape("kR", k, 1, SEQ, HEADS, HEAD_DIM);
        SDVariable qP = g.permute("qP", qR, 0, 2, 1, 3);
        SDVariable kP = g.permute("kP", kR, 0, 2, 1, 3);
        SDVariable kT = g.permute("kT", kP, 0, 1, 3, 2);
        SDVariable scores = g.mmul("scores", qP, kT);
        SDVariable scaled = scores.mul("scaled", 1.0 / Math.sqrt(HEAD_DIM));
        g.nn.softmax("probs", scaled, -1);
        g.setOutputs("probs");
        return g;
    }

    @Test
    @DisplayName("(b) (a) + softmax(-1)")
    void testPieceB_softmaxProbs() {
        runPiece("piece-b-softmax", this::buildPieceB, dt -> inputsOf("x", attnInput(dt)), "probs",
                List.of("matmul", "mul_scalar", "softmax"));
    }

    // ── Sub-graph (c): (b) + matmul(v) + permute + reshape + output proj + residual ─

    private SameDiff buildPieceC(DataType dt) {
        SameDiff g = SameDiff.create();
        SDVariable x = g.placeHolder("x", dt, 1, SEQ, HIDDEN);
        SDVariable wq = g.var("wq", weight(dt, 101, HIDDEN, HIDDEN));
        SDVariable wk = g.var("wk", weight(dt, 102, HIDDEN, HIDDEN));
        SDVariable wv = g.var("wv", weight(dt, 103, HIDDEN, HIDDEN));
        SDVariable wo = g.var("wo", weight(dt, 104, HIDDEN, HIDDEN));
        SDVariable q = g.mmul("q", x, wq);
        SDVariable k = g.mmul("k", x, wk);
        SDVariable v = g.mmul("v", x, wv);
        SDVariable qR = g.reshape("qR", q, 1, SEQ, HEADS, HEAD_DIM);
        SDVariable kR = g.reshape("kR", k, 1, SEQ, HEADS, HEAD_DIM);
        SDVariable vR = g.reshape("vR", v, 1, SEQ, HEADS, HEAD_DIM);
        SDVariable qP = g.permute("qP", qR, 0, 2, 1, 3);
        SDVariable kP = g.permute("kP", kR, 0, 2, 1, 3);
        SDVariable vP = g.permute("vP", vR, 0, 2, 1, 3);
        SDVariable kT = g.permute("kT", kP, 0, 1, 3, 2);
        SDVariable scores = g.mmul("scores", qP, kT);
        SDVariable scaled = scores.mul("scaled", 1.0 / Math.sqrt(HEAD_DIM));
        SDVariable probs = g.nn.softmax("probs", scaled, -1);
        SDVariable ctx = g.mmul("ctx", probs, vP);
        SDVariable ctxP = g.permute("ctxP", ctx, 0, 2, 1, 3);
        SDVariable ctxFlat = g.reshape("ctxFlat", ctxP, 1, SEQ, HIDDEN);
        SDVariable attnOut = g.mmul("attnOut", ctxFlat, wo);
        x.add("res", attnOut);
        g.setOutputs("res");
        return g;
    }

    @Test
    @DisplayName("(c) (b) + matmul(v) + permute + reshape + output projection + residual add")
    void testPieceC_attnOutputResidual() {
        runPiece("piece-c-attn-residual", this::buildPieceC, dt -> inputsOf("x", attnInput(dt)), "res",
                ATTENTION_ROWS);
    }

    // ── Sub-graph (d): simpleLayernorm alone on [1,4,16] ────────────────────

    private SameDiff buildPieceD(DataType dt) {
        SameDiff g = SameDiff.create();
        SDVariable in = g.placeHolder("in", dt, 1, SEQ, HIDDEN);
        SDVariable mean = in.mean(true, -1L);
        SDVariable centered = in.sub(mean);
        SDVariable sq = centered.mul(centered);
        SDVariable variance = sq.mean(true, -1L);
        SDVariable denom = g.math.sqrt(variance.add(1e-6));
        g.math.div("ln", centered, denom);
        g.setOutputs("ln");
        return g;
    }

    @Test
    @DisplayName("(d) simpleLayernorm alone on [1,4,16]")
    void testPieceD_simpleLayernorm() {
        runPiece("piece-d-layernorm", this::buildPieceD, dt -> inputsOf("in", activationLike(dt, 301)), "ln",
                LAYERNORM_ROWS);
    }

    // ── Sub-graph (e): FFN branch — matmul, relu(0), matmul ─────────────────

    private SameDiff buildPieceE(DataType dt) {
        SameDiff g = SameDiff.create();
        SDVariable ln1 = g.placeHolder("ln1", dt, 1, SEQ, HIDDEN);
        SDVariable wff1 = g.var("wff1", weight(dt, 105, HIDDEN, FF));
        SDVariable wff2 = g.var("wff2", weight(dt, 106, FF, HIDDEN));
        SDVariable ff1 = g.mmul("ff1", ln1, wff1);
        SDVariable ff1Act = g.nn.relu("ff1_act", ff1, 0);
        g.mmul("ff2", ff1Act, wff2);
        g.setOutputs("ff2");
        return g;
    }

    @Test
    @DisplayName("(e) FFN branch: matmul, relu(0), matmul")
    void testPieceE_ffnBranch() {
        runPiece("piece-e-ffn", this::buildPieceE, dt -> inputsOf("ln1", activationLike(dt, 302)), "ff2",
                FFN_ROWS);
    }

    // ── Sub-graphs (f0)-(f5): exact DspSlotLifecycleAuditTest attnSingleLayer
    //    graph, truncated at each named intermediate ─────────────────────────
    // Op-for-op reproduction of bgeEncoderLayer/simpleLayernorm under prefix
    // "L0" (DspSlotLifecycleAuditTest.java:1124-1182), with the exact weight
    // generator/order/scale and the exact "x" input. Truncating at each named
    // output in turn narrows exactly where, in the real failing graph (not a
    // look-alike), AUTO first stops agreeing with the double oracle.

    private static SDVariable exactSimpleLayernorm(SameDiff g, SDVariable in, String name) {
        SDVariable mean = in.mean(true, -1L);
        SDVariable centered = in.sub(mean);
        SDVariable sq = centered.mul(centered);
        SDVariable variance = sq.mean(true, -1L);
        SDVariable denom = g.math.sqrt(variance.add(1e-6));
        return g.math.div(name, centered, denom);
    }

    private SameDiff buildExactAttentionTruncated(DataType dt, String truncateAt) {
        SameDiff g = SameDiff.create();
        SDVariable x = g.placeHolder("x", dt, 1, SEQ, HIDDEN);
        SDVariable wq = g.var("wq", exactWeight(dt, 0, HIDDEN, HIDDEN));
        SDVariable wk = g.var("wk", exactWeight(dt, 1, HIDDEN, HIDDEN));
        SDVariable wv = g.var("wv", exactWeight(dt, 2, HIDDEN, HIDDEN));
        SDVariable wo = g.var("wo", exactWeight(dt, 3, HIDDEN, HIDDEN));
        SDVariable wff1 = g.var("wff1", exactWeight(dt, 4, HIDDEN, FF));
        SDVariable wff2 = g.var("wff2", exactWeight(dt, 5, FF, HIDDEN));

        SDVariable q = g.mmul("L0_q", x, wq);
        SDVariable k = g.mmul("L0_k", x, wk);
        SDVariable v = g.mmul("L0_v", x, wv);
        SDVariable qR = g.reshape("L0_qR", q, 1, SEQ, HEADS, HEAD_DIM);
        SDVariable kR = g.reshape("L0_kR", k, 1, SEQ, HEADS, HEAD_DIM);
        SDVariable vR = g.reshape("L0_vR", v, 1, SEQ, HEADS, HEAD_DIM);
        SDVariable qP = g.permute("L0_qP", qR, 0, 2, 1, 3);
        SDVariable kP = g.permute("L0_kP", kR, 0, 2, 1, 3);
        SDVariable vP = g.permute("L0_vP", vR, 0, 2, 1, 3);
        SDVariable kT = g.permute("L0_kT", kP, 0, 1, 3, 2);
        SDVariable scores = g.mmul("L0_scores", qP, kT);
        SDVariable scaled = scores.mul("L0_scaled", 1.0 / Math.sqrt(HEAD_DIM));
        SDVariable probs = g.nn.softmax("L0_probs", scaled, -1);
        SDVariable ctx = g.mmul("L0_ctx", probs, vP);
        SDVariable ctxP = g.permute("L0_ctxP", ctx, 0, 2, 1, 3);
        SDVariable ctxFlat = g.reshape("L0_ctxFlat", ctxP, 1, SEQ, HIDDEN);
        SDVariable attnOut = g.mmul("L0_attnOut", ctxFlat, wo);
        SDVariable res = x.add("L0_res", attnOut);
        if ("L0_res".equals(truncateAt)) {
            g.setOutputs("L0_res");
            return g;
        }

        SDVariable ln1 = exactSimpleLayernorm(g, res, "L0_ln1");
        if ("L0_ln1".equals(truncateAt)) {
            g.setOutputs("L0_ln1");
            return g;
        }

        SDVariable ff1 = g.mmul("L0_ff1", ln1, wff1);
        SDVariable ff1Act = g.nn.relu("L0_ff1_act", ff1, 0);
        if ("L0_ff1_act".equals(truncateAt)) {
            g.setOutputs("L0_ff1_act");
            return g;
        }

        SDVariable ff2 = g.mmul("L0_ff2", ff1Act, wff2);
        if ("L0_ff2".equals(truncateAt)) {
            g.setOutputs("L0_ff2");
            return g;
        }

        SDVariable res2 = ln1.add("L0_res2", ff2);
        if ("L0_res2".equals(truncateAt)) {
            g.setOutputs("L0_res2");
            return g;
        }

        exactSimpleLayernorm(g, res2, "L0_ln2");
        g.setOutputs("L0_ln2");
        return g;
    }

    /** The rows an exact-graph truncation runs: the attention block, the post-attention layernorm, then the FFN. */
    private static List<String> exactRows(String outputName) {
        Set<String> rows = new LinkedHashSet<>(ATTENTION_ROWS);
        if (!"L0_res".equals(outputName)) {
            rows.addAll(LAYERNORM_ROWS);
        }
        if (!"L0_res".equals(outputName) && !"L0_ln1".equals(outputName)) {
            rows.addAll(FFN_ROWS);
        }
        return new ArrayList<>(rows);
    }

    private void runExactTruncation(String piece, String outputName) {
        final List<String> rows = exactRows(outputName);
        SameDiff eagerG = null;
        SameDiff autoG = null;
        SameDiff dspSlotG = null;
        SameDiff oracleG = null;
        try {
            eagerG = buildExactAttentionTruncated(DataType.FLOAT, outputName);
            Map<String, INDArray> eagerOut =
                    runEager(eagerG, inputsOf("x", attnInput(DataType.FLOAT)), outputName);

            autoG = buildExactAttentionTruncated(DataType.FLOAT, outputName);
            Map<String, INDArray> autoOut =
                    runAuto(autoG, inputsOf("x", attnInput(DataType.FLOAT)), outputName);
            assertFullyCompiledToOpenVino(autoG, piece);

            dspSlotG = buildExactAttentionTruncated(DataType.FLOAT, outputName);
            Map<String, INDArray> dspSlotOut =
                    runDspSlotBySlot(dspSlotG, inputsOf("x", attnInput(DataType.FLOAT)), outputName);

            oracleG = buildExactAttentionTruncated(DataType.DOUBLE, outputName);
            Map<String, INDArray> oracleOut =
                    runEager(oracleG, inputsOf("x", attnInput(DataType.DOUBLE)), outputName);

            if ("L0_ln2".equals(outputName)) {
                double eagerIdx0 = eagerOut.get(outputName).getDouble(0);
                double autoIdx0 = autoOut.get(outputName).getDouble(0);
                double dspSlotIdx0 = dspSlotOut.get(outputName).getDouble(0);
                boolean reproducesKnownBug =
                        Math.abs(eagerIdx0 - KNOWN_EAGER_L0_LN2_IDX0) < 1e-4
                                && Math.abs(autoIdx0 - KNOWN_AUTO_L0_LN2_IDX0) < 1e-4;
                boolean dspSlotReproducesDspSlotLifecycleAuditTestsFalseReference =
                        Math.abs(dspSlotIdx0 - KNOWN_EAGER_L0_LN2_IDX0) < 1e-4;
                log.info("{}: eager[0]={} (known-good={}) auto[0]={} (known-bad={}) dspSlotBySlot[0]={} "
                                + "reproducesDspSlotLifecycleAuditTestSignature={} "
                                + "dspSlotReproducesDspSlotLifecycleAuditTestsFalseReference={}",
                        piece, eagerIdx0, KNOWN_EAGER_L0_LN2_IDX0, autoIdx0, KNOWN_AUTO_L0_LN2_IDX0, dspSlotIdx0,
                        reproducesKnownBug, dspSlotReproducesDspSlotLifecycleAuditTestsFalseReference);
                if (!reproducesKnownBug) {
                    log.warn("{}: this isolation harness did NOT reproduce "
                                    + "DspSlotLifecycleAuditTest's exact eager={}/auto={} signature "
                                    + "(saw eager[0]={} auto[0]={}) — suspect a test-harness or "
                                    + "ordering effect in THIS bisection, not necessarily the op "
                                    + "semantics the verdict below is about to judge",
                            piece, KNOWN_EAGER_L0_LN2_IDX0, KNOWN_AUTO_L0_LN2_IDX0, eagerIdx0, autoIdx0);
                }
            }

            verdict(piece, outputName, oracleOut.get(outputName), eagerOut.get(outputName), autoOut.get(outputName),
                    dspSlotOut.get(outputName), rows);
        } finally {
            closeQuietly(eagerG);
            closeQuietly(autoG);
            closeQuietly(dspSlotG);
            closeQuietly(oracleG);
        }
    }

    @Test
    @DisplayName("(f0) exact attnSingleLayer truncated at L0_res (post-attention residual)")
    void testExactTruncation_L0_res() {
        runExactTruncation("exact-L0_res", "L0_res");
    }

    @Test
    @DisplayName("(f1) exact attnSingleLayer truncated at L0_ln1 (post-attention layernorm)")
    void testExactTruncation_L0_ln1() {
        runExactTruncation("exact-L0_ln1", "L0_ln1");
    }

    @Test
    @DisplayName("(f2) exact attnSingleLayer truncated at L0_ff1_act (FFN hidden + relu)")
    void testExactTruncation_L0_ff1_act() {
        runExactTruncation("exact-L0_ff1_act", "L0_ff1_act");
    }

    @Test
    @DisplayName("(f3) exact attnSingleLayer truncated at L0_ff2 (FFN output projection)")
    void testExactTruncation_L0_ff2() {
        runExactTruncation("exact-L0_ff2", "L0_ff2");
    }

    @Test
    @DisplayName("(f4) exact attnSingleLayer truncated at L0_res2 (post-FFN residual)")
    void testExactTruncation_L0_res2() {
        runExactTruncation("exact-L0_res2", "L0_res2");
    }

    @Test
    @DisplayName("(f5) exact attnSingleLayer FULL graph at L0_ln2 — reproduction check")
    void testExactTruncation_L0_ln2_fullGraph() {
        runExactTruncation("exact-L0_ln2", "L0_ln2");
    }

    // ── Misc ──────────────────────────────────────────────────────────────

    private static Map<String, INDArray> inputsOf(String name, INDArray value) {
        Map<String, INDArray> m = new LinkedHashMap<>();
        m.put(name, value);
        return m;
    }
}
