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

import org.eclipse.deeplearning4j.nd4j.backends.PjrtCpuOracle;
import org.eclipse.deeplearning4j.nd4j.linalg.mixed.HelperEngineTiming;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.opentest4j.TestAbortedException;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.Random;
import java.util.TreeMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Measures the ULP an engine's contraction leaves after its translation has set every numeric knob the vendor
 * exposes: the residual the user ruling of 2026-11-19 (ADR-0184 decision 5) has declared once per (artifact,
 * registrant, dtype), under the worst-case envelope {@code CONTRACTION_ULP_CEILING}, which is a correctness ceiling
 * only. This test is where those figures come from: each is attributed to its registrant
 * ({@link ContractionUlp#registrant}) and printed as {@code CONTRACTION_ULP_MEASURED_REGISTRANT}. Whether a comparison
 * is bit-exact at all is read off the registrations ({@code ENGINE_CONTRACTION_ORDER},
 * {@code NATIVE_CONTRACTION_ORDER}, via {@link ContractionUlp}).
 *
 * <p><b>Native's fold.</b> The figure is measured against native's own FRAMEWORK fold (the ruling's item 3): BLAS
 * delegation off, so native folds K in libnd4j's ascending chain, never in a BLAS's blocked order. A host build gets
 * there through {@code Environment#setEnableBlas(false)} (the {@code @BeforeEach}); the CUDA artifact's cuBLAS only
 * through {@code SD_BLAS_FALLBACK} at JVM start ({@code -Dsd.blas.fallback=1}). Every case asserts
 * {@code NATIVE_CONTRACTION_ORDER} is FRAMEWORK for its dtype ({@link #requireFrameworkNative}).
 *
 * <p><b>What is measured.</b> For one plain contraction {@code out = x . y} ({@code matmul}, untransposed,
 * {@code alpha = 1}, no addend) native computes {@code out} in its own summation order, with every vendor helper
 * off and DSP off, and the engine under test computes it again from the same operands. Each output element
 * contributes
 *
 * <pre>
 *   |native - engine| / (unit(dtype) * M),   M = sum_k |x_k y_k|
 * </pre>
 *
 * which is the definition the worst-case envelope uses ({@code |native - engine| <= ulp * unit * M}):
 * {@code unit(dtype)} is {@link ContractionUlp#unit} (the output dtype's machine epsilon) and {@code M} is
 * {@link MatmulContractionBound#magnitude}. An element on which both sides agree contributes 0; an element on
 * which either side is not finite, or whose {@code M} is not positive, is counted apart and never scaled.
 *
 * <p><b>The corpus</b> is fixed: operands drawn uniformly from [-2, 2) by {@link Random} with seeds that depend on
 * the shape family and the trial only, rounded once to the dtype under test, so every dtype and every engine sees
 * the same values. Three shape families:
 * <ul>
 *   <li>{@code SQUARE}: {@code [128, 128] . [128, 128]};</li>
 *   <li>{@code SKINNY_K_LARGE}: {@code [16, 4096] . [4096, 16]}, K being the one the catalog's worst-case ceiling is
 *       stated at ({@code CONTRACTION_ULP_CEILING}), the K at which a change of summation order can move a result
 *       the most;</li>
 *   <li>{@code BATCHED}: {@code [4, 32, 256] . [4, 256, 32]}, the rank-3 form of the op.</li>
 * </ul>
 *
 * <p><b>Two kinds of engine</b>, each one case per (engine, dtype, family):
 * <ul>
 *   <li>a compiled lane ({@link LaneUnderTest}, every lane {@link LaneUnderTest#available}): the same graph
 *       through the lane under DSP, held to the lane's own coverage contract
 *       ({@link LaneUnderTest#assertCoverageContract}) on the first trial and to the per-call execution proof
 *       ({@link DspPlanCompilation#executeUntilLaneExecuted}) on every later one, so a figure is never taken from
 *       a run native supplied. A lane that does not take {@code matmul} at the dtype, or declines the plan, is
 *       skipped with the reason;</li>
 *   <li>an eager vendor helper (an engine of {@code Environment#compiledInHelperEngines}): the
 *       op pinned to that engine by the exclusive routing rule {@code declarable/matmul=<engine>}, which fails
 *       closed when the engine cannot realize the call, and the engine's own operation-timing receipt
 *       ({@link HelperEngineTiming}) proves a helper, and no native body, ran.</li>
 * </ul>
 * The TPU artifact has no libnd4j CPU kernels, so a native run there would compare the lane with itself; the
 * native reference of this corpus is produced by an nd4j-native JVM. That reference reaches a TPU-artifact run as
 * <b>the corpus's native receipt</b>, w9's native-reference receipt arrangement
 * ({@link KernelPrimitiveValueTest#writeNativeReferenceReceipt}, {@link NativeReferenceReceipt}): the corpus is
 * fixed by {@link Family#seed}, so an {@code nd4j-native} JVM reconstructs every operand bit for bit, runs the
 * plain native matmul and the magnitude {@code M} with helpers and DSP off (its {@code @BeforeEach}), and writes
 * them per (dtype, family, trial) to a digest-checked file produced only by libnd4j's CPU kernels
 * ({@code ContractionUlpMeasurementTest#writeNativeCorpusReceipt -D}{@value #RECEIPT_PROPERTY}{@code =&lt;file&gt;}).
 * A TPU-artifact run given the same property feeds native's output and {@code M} from the receipt instead of
 * asking its own executioner, so the figure is the lane against libnd4j's CPU and nothing the lane supplies
 * enters it; a run without the receipt keeps the skip with that reason, and a receipt without a corpus key fails
 * as stale (the corpus is fixed, so a missing key means another corpus wrote it).
 *
 * <p>This test measures how far each engine's contraction actually sits from native, in units of the call's
 * magnitude, as a diagnostic next to the worst-case envelope ({@code CONTRACTION_ULP_CEILING}). Whether a comparison
 * is bit-exact or envelope-bound is read off registrations ({@code ENGINE_CONTRACTION_ORDER},
 * {@code NATIVE_CONTRACTION_ORDER}; {@link ContractionUlp}), not off these figures.
 *
 * <p><b>What is printed</b> (the {@code <engine>} token is the engine's registered spelling):
 * <pre>
 *   CONTRACTION_ULP_MEASURED &lt;engine&gt; &lt;dtype&gt; &lt;value&gt;        one per case: the largest ratio of its family
 *   CONTRACTION_ULP_CASE engine=... dtype=... family=... K=... elements=... identical=... worst=&lt;trial:element&gt;
 *                        ceiling=&lt;worst-case envelope in the same unit&gt; order=&lt;engine order&gt; native=&lt;native order&gt;
 *   CONTRACTION_ULP_SKIPPED &lt;engine&gt; &lt;dtype&gt; &lt;family&gt; &lt;reason&gt;
 *   CONTRACTION_ULP_MEASURED_MAX &lt;engine&gt; &lt;dtype&gt; &lt;value&gt; families=&lt;n&gt;     once per (engine, dtype), at the end
 *   CONTRACTION_ULP_MEASURED_REGISTRANT &lt;registrant&gt; &lt;dtype&gt; &lt;value&gt; families=&lt;n&gt; backend=&lt;backend&gt;   at the end
 *   CONTRACTION_ULP_UNATTRIBUTED &lt;engine&gt; &lt;dtype&gt; &lt;value&gt; vendors=[...]   a helper engine several vendors share
 * </pre>
 * A line that is absent is not a zero: an engine this run could not measure (no lane descriptor, a build without
 * the engine, a lane that declines {@code matmul}, the TPU artifact) is reported by a {@code SKIPPED} line instead.
 *
 * <p><b>What is asserted</b> is only that the measurement is of what it claims to be: the engine really ran the
 * call (the lane's coverage contract and per-call execution proof, the helper's timing receipt), its output has
 * the operands' dtype and native's shape, native's fold is FRAMEWORK, and the corpus's largest K is the ceiling's K.
 * No figure is compared with a bound here; the figures are what a bound is declared from.
 *
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-native -Dtest=ContractionUlpMeasurementTest \
 *       2&gt;&amp;1 | tee /tmp/contraction-ulp-measurement-cpu.log
 *   cd platform-tests &amp;&amp; mvn test -Dbackend.artifactId=nd4j-cuda-12.9 -Dsd.blas.fallback=1 \
 *       -Dtest=ContractionUlpMeasurementTest 2&gt;&amp;1 | tee /tmp/contraction-ulp-measurement-cuda.log
 * </pre>
 */
@NativeTag
@Tag("dsp")
@Isolated("Changes the process-wide DSP, vendor-helper and routing-policy switches")
public class ContractionUlpMeasurementTest extends BaseNd4jTestWithBackends {

    /** The op under measurement: the coverage row and the operation-timing row of a matmul. */
    private static final String MATMUL = "matmul";
    private static final DataType[] DTYPES = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
    private static final String MEASURED = "CONTRACTION_ULP_MEASURED";
    /** The system property naming the corpus's native receipt (written by an nd4j-native JVM, read by a TPU artifact). */
    private static final String RECEIPT_PROPERTY = "kernel.contraction.corpus.nativeReceipt";
    /** The receipt producer tag: a receipt of another table is refused, not silently consumed. */
    private static final String RECEIPT_PRODUCER = "contraction-corpus-native-reference-v1";

    /** (engine + ' ' + dtype) -> {largest ratio over the families measured, number of families}. */
    private static final Map<String, double[]> MAXIMA = new ConcurrentHashMap<>();
    /** (registrant + ' ' + dtype) -> {largest ratio over the cases attributed to it, number of cases}. */
    private static final Map<String, double[]> REGISTRANT_MAXIMA = new ConcurrentHashMap<>();

    /** The shape families of the corpus; every one is an untransposed {@code alpha = 1} matmul with no addend. */
    enum Family {
        SQUARE(new long[] {128, 128}, new long[] {128, 128}, 4),
        SKINNY_K_LARGE(new long[] {16, 4096}, new long[] {4096, 16}, 16),
        BATCHED(new long[] {4, 32, 256}, new long[] {4, 256, 32}, 8);

        final long[] xShape;
        final long[] yShape;
        final int trials;

        Family(long[] xShape, long[] yShape, int trials) {
            this.xShape = xShape;
            this.yShape = yShape;
            this.trials = trials;
        }

        /** K: the number of products every output element accumulates. */
        long k() {
            return xShape[xShape.length - 1];
        }

        /** The seed of operand {@code operand} (0 = x, 1 = y) of trial {@code trial}: fixed, dtype-independent. */
        long seed(int trial, int operand) {
            return 1_000_003L * (ordinal() + 1) + 7_919L * trial + operand;
        }
    }

    private boolean captured;
    private boolean previousHelpers;
    private boolean previousDsp;
    private boolean previousBlas;
    private String previousRule;

    /**
     * Native's reference is computed with DSP, every helper and host BLAS off (native's FRAMEWORK fold, the ruling's
     * item 3); a case switches on only what it measures.
     */
    @BeforeEach
    public void captureSwitches() {
        final Environment env = Nd4j.getEnvironment();
        previousHelpers = env.helpersAllowed();
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        previousRule = env.opHelperPriority();
        previousBlas = env.isEnableBlas();
        captured = true;
        env.allowHelpers(false);
        env.setOpHelperPriority("");
        env.setEnableBlas(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
    }

    @AfterEach
    public void restoreSwitches() {
        if (!captured) return;
        final Environment env = Nd4j.getEnvironment();
        env.setOpHelperPriority(previousRule);
        env.allowHelpers(previousHelpers);
        env.setEnableBlas(previousBlas);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        captured = false;
    }

    @Override
    public long getTimeoutMilliseconds() {
        return 3_600_000L;
    }

    // ── cases ────────────────────────────────────────────────────────────────────────────────────

    /**
     * One case per (available lane, dtype, family), labelled with the backend that executes it. A JVM with no
     * available lane gets one placeholder case, which skips with that statement: a parameterized test with no case
     * at all is a configuration error.
     *
     * <p>The label is the active backend, never an entry of {@code BACKENDS}: nothing switches Nd4j to a listed
     * backend, so a case per listed backend (a multi-backend JVM lists its CPU secondary beside the device backend)
     * re-ran the device computation under a second label and published it as that backend's figure.
     */
    static Stream<Arguments> laneCases() {
        final List<Arguments> cases = new ArrayList<>();
        final Nd4jBackend backend = Nd4j.getBackend();
        for (LaneUnderTest lane : LaneUnderTest.values()) {
            if (!lane.available()) continue;
            for (DataType dtype : DTYPES) {
                for (Family family : Family.values()) cases.add(Arguments.of(backend, lane, dtype, family));
            }
        }
        if (cases.isEmpty()) cases.add(Arguments.of(null, null, DataType.FLOAT, Family.SQUARE));
        return cases.stream();
    }

    /**
     * One case per (compiled-in helper engine, dtype, family), labelled with the active backend (laneCases says why);
     * one placeholder case when this artifact compiled in no helper engine. An engine with no matmul helper skips
     * with its routing refusal.
     */
    static Stream<Arguments> helperCases() {
        final List<String> engines = new ArrayList<>();
        for (String name : Nd4j.getEnvironment().compiledInHelperEngines().split(",")) {
            final String engine = name.trim();
            if (!engine.isEmpty() && !engines.contains(engine)) engines.add(engine);
        }
        final List<Arguments> cases = new ArrayList<>();
        final Nd4jBackend backend = Nd4j.getBackend();
        for (String engine : engines) {
            for (DataType dtype : DTYPES) {
                for (Family family : Family.values()) cases.add(Arguments.of(backend, engine, dtype, family));
            }
        }
        if (cases.isEmpty()) cases.add(Arguments.of(null, null, DataType.FLOAT, Family.SQUARE));
        return cases.stream();
    }

    // ── a compiled lane ──────────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{1} {2} {3}")
    @MethodSource("laneCases")
    public void measureLane(Nd4jBackend backend, LaneUnderTest lane, DataType dtype, Family family) {
        if (lane == null) {
            throw skipped("none", dtype, family, "no lane of LaneUnderTest is available on this artifact");
        }
        final String engine = lane.coverageEngineName;
        final String cannotExecute = lane.executionRefusal();
        if (cannotExecute != null) throw skipped(engine, dtype, family, cannotExecute);
        requireIndependentNative(engine, dtype, family);
        requireFrameworkNative(dtype);
        if (!lane.takes(MATMUL, dtype)) {
            throw skipped(engine, dtype, family, "the lane does not take " + MATMUL + " at " + dtype + ": "
                    + lane.coverageVerdict(MATMUL, dtype) + " " + lane.coverageCause(MATMUL, dtype));
        }
        requireCeilingK(dtype, family);

        final String context = engine + " " + MATMUL + " " + dtype + " " + family;
        final Corpus corpus = new Corpus(dtype, family);
        Runnable restoreEnvironment = () -> { };
        try {
            restoreEnvironment = lane.applyEnvironment();
            final Measurement measurement = new Measurement(engine, backend, dtype, family);
            runLane(lane, corpus, measurement, context);
            publish(measurement);
        } finally {
            restoreEnvironment.run();
            corpus.close();
        }
    }

    /**
     * The corpus through {@code lane} under DSP. The plan's first call compiles it (the plan handle exists only
     * after it); trial 0 then runs under the lane's coverage contract, which selects the lane and proves the
     * output came from its compiled body; every later trial is a call of the same plan that is accepted only once
     * every segment's compiled lane executed during it.
     */
    private static void runLane(LaneUnderTest lane, Corpus corpus, Measurement measurement, String context) {
        InferenceSession.setDynamicShapePlanEnabled(true);
        // The lane takes the cell (the caller's lane.takes precondition): pinned EXCLUSIVE before the first, compiling call,
        // closed before the graph.
        try (SameDiff sd = graph(corpus.dtype, corpus.family);
             LaneUnderTest.LanePin pin = lane.pinBeforeFirstCompile(sd, context)) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(lane.mode);
            final int[] trial = {0};
            final Supplier<INDArray> call = () -> sd.output(corpus.inputs.get(trial[0]), "out").get("out").dup();
            try {
                call.get().close();
            } catch (RuntimeException failure) {
                throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey(MATMUL), context);
            }
            final DspHandle handle = sd.dsp();
            // A decline of the admitted cell is a defect, never a skip (fails here).
            lane.declineRoutingCause(MATMUL, corpus.dtype, lane.selectForPlan(handle, context), context);
            lane.assertCoverageContract(sd, MATMUL, corpus.dtype, call,
                    actual -> corpus.accept(measurement, 0, actual, context), context);
            for (int t = 1; t < corpus.family.trials; t++) {
                trial[0] = t;
                final INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(sd.dsp(), call,
                        context + " trial " + t);
                corpus.accept(measurement, t, actual, context);
            }
        }
    }

    // ── an eager vendor helper ───────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{1} {2} {3}")
    @MethodSource("helperCases")
    public void measureHelper(Nd4jBackend backend, String engine, DataType dtype, Family family) {
        if (engine == null) {
            throw skipped("none", dtype, family, "this artifact compiled in no helper engine the table declares");
        }
        requireIndependentNative(engine, dtype, family);
        requireFrameworkNative(dtype);
        requireCeilingK(dtype, family);

        final Environment env = Nd4j.getEnvironment();
        final String rule = "declarable/" + MATMUL + "=" + engine;
        final Corpus corpus = new Corpus(dtype, family);
        try {
            env.allowHelpers(true);
            env.setOpHelperPriority(rule);
            // The exclusive rule fails closed when the engine cannot realize the call; that refusal is asked of the
            // plain call, so it never unwinds through the timing capture below (which leaves timing enabled when its
            // body throws).
            final INDArray first;
            try {
                first = runEager(corpus, 0);
            } catch (RuntimeException failure) {
                final String refusal = ruleRefusal(failure, rule);
                if (refusal == null) throw failure;
                throw skipped(engine, dtype, family, "the exclusive rule '" + rule + "' cannot realize this call: " + refusal);
            }
            final HelperEngineTiming.Row receipt = HelperEngineTiming.observe(MATMUL,
                    () -> runEager(corpus, 0).close());
            if (!ranOn(receipt, engine)) {
                throw skipped(engine, dtype, family, "no '" + engine + "' helper replaced the native body of "
                        + MATMUL + ": " + receipt);
            }
            final String context = engine + " " + MATMUL + " " + dtype + " " + family;
            final Measurement measurement = new Measurement(engine, backend, dtype, family);
            corpus.accept(measurement, 0, first, context);
            for (int t = 1; t < family.trials; t++) corpus.accept(measurement, t, runEager(corpus, t), context);
            publish(measurement);
        } finally {
            env.setOpHelperPriority("");
            env.allowHelpers(false);
            corpus.close();
        }
    }

    private static INDArray runEager(Corpus corpus, int trial) {
        final Map<String, INDArray> inputs = corpus.inputs.get(trial);
        return Nd4j.matmul(inputs.get("x"), inputs.get("y"), false, false, false);
    }

    /** Whether the receipt records a helper of {@code engine} (the table's lower-case spelling) on the op. */
    private static boolean ranOn(HelperEngineTiming.Row receipt, String engine) {
        if (!receipt.helperRan()) return false;
        for (String label : receipt.engines) {
            if (label.equalsIgnoreCase(engine)) return true;
        }
        return false;
    }

    /**
     * The message of {@code failure} or of the first of its causes that carries the text of the routing rule that
     * declined the call (the routing refusal itself, not the wrapper above it); {@code null} when none names it.
     */
    private static String ruleRefusal(Throwable failure, String rule) {
        for (Throwable t = failure; t != null; t = t.getCause()) {
            if (t.getMessage() != null && t.getMessage().contains(rule)) return t.getMessage();
        }
        return null;
    }

    // ── the corpus's native receipt ──────────────────────────────────────────────────────────────

    /**
     * Writes the corpus's native receipt: every (dtype, family, trial) operand pair is reconstructed from
     * {@link Family#seed}, the plain native matmul and the magnitude {@code M} are computed with helpers and DSP off
     * (the {@code @BeforeEach}), and both are written per row to the digest-checked file named by
     * {@code -D}{@value #RECEIPT_PROPERTY}. A producer, not a check, in w9's native-reference receipt arrangement
     * ({@link KernelPrimitiveValueTest#writeNativeReferenceReceipt}): run it once under {@code nd4j-native}, then
     * pass the same property to the TPU-artifact run, whose artifact has no libnd4j CPU kernels of its own and would
     * otherwise compare the lane with itself. Skips when no receipt path is set or the active artifact is not
     * libnd4j's CPU, and refuses to write from any other producer.
     */
    @Test
    @Tag("fast")
    public void writeNativeCorpusReceipt() throws IOException {
        final Optional<Path> target = configuredReceiptPath();
        assumeTrue(target.isPresent(), "set -D" + RECEIPT_PROPERTY
                + "=<file> to write the contraction corpus's native receipt (producer:"
                + " -Dbackend.artifactId=nd4j-native)");
        assumeTrue(NativeReferenceReceipt.CPU_BACKEND.equals(Nd4j.getBackend().getClass().getName())
                        && Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.NATIVE_CPU,
                "the contraction corpus's native receipt is produced only by libnd4j's CPU kernels (nd4j-native);"
                        + " active backend: " + Nd4j.getBackend().getClass().getName() + " / "
                        + Nd4j.getExecutioner().type());
        for (DataType dtype : DTYPES) requireFrameworkNative(dtype);
        final Map<String, NativeReferenceReceipt.Entry> entries = new TreeMap<>();
        for (DataType dtype : DTYPES) {
            for (Family family : Family.values()) {
                for (int trial = 0; trial < family.trials; trial++) {
                    final INDArray x = operand(family.seed(trial, 0), dtype, family.xShape);
                    final INDArray y = operand(family.seed(trial, 1), dtype, family.yShape);
                    try {
                        final INDArray expected = Nd4j.matmul(x, y, false, false, false);
                        try {
                            assertEquals(dtype, expected.dataType(), "native's matmul of " + dtype
                                    + " operands returned " + expected.dataType());
                            entries.put(dtype + " " + family + " " + trial + " native",
                                    new NativeReferenceReceipt.Entry(dtype, doubles(expected), null));
                        } finally {
                            expected.close();
                        }
                        final INDArray magnitude = MatmulContractionBound.magnitude(x, y, false, false, false, 1.0);
                        try {
                            entries.put(dtype + " " + family + " " + trial + " magnitude",
                                    new NativeReferenceReceipt.Entry(DataType.DOUBLE, doubles(magnitude), null));
                        } finally {
                            magnitude.close();
                        }
                    } finally {
                        x.close();
                        y.close();
                    }
                }
            }
        }
        NativeReferenceReceipt.write(target.get(), entries, NativeReferenceReceipt.CPU_BACKEND,
                NativeReferenceReceipt.CPU_EXECUTIONER, RECEIPT_PRODUCER);
        System.out.println("ContractionUlpMeasurementTest: wrote " + entries.size()
                + " contraction corpus reference rows to " + target.get());
    }

    // ── preconditions of a measurement ───────────────────────────────────────────────────────────

    /**
     * A native run in the TPU artifact is the lane itself; a figure measured against it would be zero by construction.
     * The one way past this gate is the corpus's native receipt (w9's native-reference receipt pattern): with
     * {@code -D}{@value #RECEIPT_PROPERTY} set, native's output and magnitude {@code M} arrive from an
     * {@code nd4j-native} JVM's receipt file and the case measures the lane against libnd4j's CPU.
     */
    private static void requireIndependentNative(String engine, DataType dtype, Family family) {
        if (!PjrtCpuOracle.activeArtifactHasNoNativeKernels()) return;
        if (configuredReceiptPath().isPresent()) return;
        throw skipped(engine, dtype, family, "a descriptor artifact (TPU, Vulkan) has no libnd4j CPU kernels, so a native run here "
                + "compares the lane with itself; produce the corpus's native receipt in an nd4j-native JVM with "
                + "ContractionUlpMeasurementTest#writeNativeCorpusReceipt -D" + RECEIPT_PROPERTY + "=<file> and pass "
                + "the same property to this run");
    }

    /**
     * Native's fold of {@code dtype} is the framework's own (the ruling's item 3): with BLAS delegation off, native
     * folds K in libnd4j's ascending chain. A host build reaches it through the {@code @BeforeEach}'s
     * {@code setEnableBlas(false)}; the CUDA artifact's cuBLAS only through {@code -Dsd.blas.fallback=1}. A
     * descriptor artifact's native is the nd4j-native receipt, written under the same assertion. Anything else is a
     * misconfigured run and fails.
     */
    private static void requireFrameworkNative(DataType dtype) {
        if (PjrtCpuOracle.activeArtifactHasNoNativeKernels() && configuredReceiptPath().isPresent()) return;
        final ContractionUlp.Order order = ContractionUlp.nativeOrder(dtype, inventory());
        assertEquals(ContractionUlp.Order.FRAMEWORK, order, "native's " + dtype + " GEMM folds in the " + order
                + " order on this artifact; the contraction residual is measured against native's FRAMEWORK fold"
                + " (ADR-0184 decision 5). Run a CUDA artifact with -Dsd.blas.fallback=1");
    }

    /** The corpus's native receipt path configured for this run, if any. */
    private static Optional<Path> configuredReceiptPath() {
        final String property = System.getProperty(RECEIPT_PROPERTY);
        return property == null || property.trim().isEmpty() ? Optional.empty() : Optional.of(Path.of(property.trim()));
    }

    /**
     * The skinny family's K is the one the catalog states its worst-case ceiling at: the figures printed for it are
     * compared with that ceiling, so the two must agree.
     */
    private static void requireCeilingK(DataType dtype, Family family) {
        if (family != Family.SKINNY_K_LARGE) return;
        assertEquals(ContractionUlp.ceilingK(dtype, inventory()), family.k(),
                "the K of the skinny family must be the K the catalog states CONTRACTION_ULP_CEILING at");
    }

    private static TestAbortedException skipped(String engine, DataType dtype, Family family, String reason) {
        final String line = "CONTRACTION_ULP_SKIPPED " + engine + " " + dtype + " " + family + " " + reason;
        System.out.println(line);
        return new TestAbortedException(line);
    }

    // ── the corpus ───────────────────────────────────────────────────────────────────────────────

    private static SameDiff graph(DataType dtype, Family family) {
        final SameDiff sd = SameDiff.create();
        final SDVariable x = sd.placeHolder("x", dtype, family.xShape);
        final SDVariable y = sd.placeHolder("y", dtype, family.yShape);
        new Mmul(sd, x, y, 1.0, 0.0, false, false).outputVariable().rename("out");
        sd.setOutputs("out");
        return sd;
    }

    /** Operand values drawn uniformly from [-2, 2) and rounded once to {@code dtype}. */
    private static INDArray operand(long seed, DataType dtype, long[] shape) {
        long length = 1;
        for (long extent : shape) length *= extent;
        final double[] raw = new double[Math.toIntExact(length)];
        final Random random = new Random(seed);
        for (int i = 0; i < raw.length; i++) raw[i] = random.nextDouble() * 4.0 - 2.0;
        final INDArray wide = Nd4j.createFromArray(raw);
        final INDArray stored = wide.castTo(dtype);
        final INDArray shaped = stored.reshape(shape).dup('c');
        if (stored != wide) stored.close();
        wide.close();
        return shaped;
    }

    private static double[] doubles(INDArray array) {
        return array.castTo(DataType.DOUBLE).dup('c').data().asDouble();
    }

    /**
     * The operands of every trial of one (dtype, family), native's result for each (eager, helpers and DSP off, as
     * the case is entered) and the magnitude {@code M} of each result element.
     */
    private static final class Corpus {
        final DataType dtype;
        final Family family;
        final List<Map<String, INDArray>> inputs = new ArrayList<>();
        final List<double[]> nativeValues = new ArrayList<>();
        final List<double[]> magnitudes = new ArrayList<>();
        long[] outputShape;

        Corpus(DataType dtype, Family family) {
            this.dtype = dtype;
            this.family = family;
            final Map<String, NativeReferenceReceipt.Entry> receipt = receiptFeed(dtype, family);
            outputShape = outputShape(family);
            for (int trial = 0; trial < family.trials; trial++) {
                final INDArray x = operand(family.seed(trial, 0), dtype, family.xShape);
                final INDArray y = operand(family.seed(trial, 1), dtype, family.yShape);
                final Map<String, INDArray> trialInputs = new LinkedHashMap<>();
                trialInputs.put("x", x);
                trialInputs.put("y", y);
                inputs.add(trialInputs);

                if (receipt != null) {
                    final double[] reference = receiptValues(receipt, dtype, family, trial, "native");
                    final double[] magnitude = receiptValues(receipt, dtype, family, trial, "magnitude");
                    assertEquals(outputElements(family), reference.length, "the receipt's native row of " + dtype
                            + " " + family + " trial " + trial);
                    assertEquals(reference.length, magnitude.length, "the receipt's magnitude row of " + dtype
                            + " " + family + " trial " + trial);
                    nativeValues.add(reference);
                    magnitudes.add(magnitude);
                } else {
                    final INDArray expected = Nd4j.matmul(x, y, false, false, false);
                    assertEquals(dtype, expected.dataType(), "native's matmul of " + dtype + " operands returned "
                            + expected.dataType());
                    nativeValues.add(doubles(expected));
                    expected.close();

                    final INDArray magnitude = MatmulContractionBound.magnitude(x, y, false, false, false, 1.0);
                    magnitudes.add(doubles(magnitude));
                    magnitude.close();
                }
            }
        }

        /** Adds the engine's output of {@code trial} to {@code measurement}, after checking it is a result of the op. */
        void accept(Measurement measurement, int trial, INDArray actual, String context) {
            assertEquals(dtype, actual.dataType(), context + ": the engine's output is not of its operands' dtype");
            assertArrayEquals(outputShape, actual.shape(), context + ": the engine's output has another shape than native's");
            measurement.accept(trial, nativeValues.get(trial), doubles(actual), magnitudes.get(trial));
        }

        void close() {
            for (Map<String, INDArray> trialInputs : inputs) {
                for (INDArray operand : trialInputs.values()) operand.close();
            }
        }
    }

    /** The contraction's output shape: x's shape with its last extent replaced by y's last. */
    private static long[] outputShape(Family family) {
        final long[] shape = family.xShape.clone();
        shape[shape.length - 1] = family.yShape[family.yShape.length - 1];
        return shape;
    }

    private static long outputElements(Family family) {
        long elements = 1;
        for (long extent : outputShape(family)) elements *= extent;
        return elements;
    }

    /**
     * The corpus's native receipt when this artifact has no libnd4j CPU kernels and a receipt was configured
     * ({@code -D}{@value #RECEIPT_PROPERTY}): the reference an nd4j-native JVM produced. Any other artifact computes
     * its reference locally and is its own native; a run without a receipt never reaches here
     * ({@link #requireIndependentNative} skipped it).
     */
    private static Map<String, NativeReferenceReceipt.Entry> receiptFeed(DataType dtype, Family family) {
        if (!PjrtCpuOracle.activeArtifactHasNoNativeKernels()) return null;
        final Path path = configuredReceiptPath()
                .orElseThrow(() -> new IllegalStateException("requireIndependentNative should have skipped"));
        try {
            return NativeReferenceReceipt.read(path, RECEIPT_PRODUCER);
        } catch (IOException failure) {
            throw new AssertionError("The contraction corpus's native receipt could not be read: " + path, failure);
        }
    }

    /** One receipt row's values; a receipt without the corpus key is stale and fails, it never skips. */
    private static double[] receiptValues(Map<String, NativeReferenceReceipt.Entry> receipt, DataType dtype,
                                          Family family, int trial, String part) {
        final String key = dtype + " " + family + " " + trial + " " + part;
        final NativeReferenceReceipt.Entry entry = receipt.get(key);
        if (entry == null) {
            fail("The contraction corpus's native receipt holds no entry for '" + key + "': it was produced from"
                    + " another corpus (it is stale). Regenerate it in an nd4j-native JVM with"
                    + " ContractionUlpMeasurementTest#writeNativeCorpusReceipt -D" + RECEIPT_PROPERTY + "=<file>");
        }
        return entry.values;
    }

    // ── the measurement ──────────────────────────────────────────────────────────────────────────

    /** Everything one case measured against native for one (engine, dtype, family). */
    private static final class Measurement {
        final String engine;
        final String backend;
        final DataType dtype;
        final Family family;
        final double unit;
        long elements;
        long identical;
        long nonFinite;
        long nonFiniteDisagree;
        long unscaled;
        double max;
        String worstAt = "none";

        Measurement(String engine, Nd4jBackend backend, DataType dtype, Family family) {
            this.engine = engine;
            this.backend = backend == null ? "none" : backend.getClass().getSimpleName();
            this.dtype = dtype;
            this.family = family;
            this.unit = ContractionUlp.unit(dtype);
        }

        void accept(int trial, double[] expected, double[] actual, double[] magnitude) {
            assertEquals(expected.length, actual.length, engine + " " + dtype + " " + family
                    + ": the engine's output and native's differ in element count");
            for (int i = 0; i < expected.length; i++) {
                elements++;
                final double n = expected[i];
                final double l = actual[i];
                if (!Double.isFinite(n) || !Double.isFinite(l)) {
                    nonFinite++;
                    if (Double.compare(n, l) != 0) nonFiniteDisagree++;
                    continue;
                }
                if (n == l) {
                    identical++;
                    continue;
                }
                final double m = magnitude[i];
                if (!(m > 0.0) || !Double.isFinite(m)) {
                    unscaled++;
                    continue;
                }
                final double ratio = Math.abs(n - l) / (unit * m);
                if (ratio > max) {
                    max = ratio;
                    worstAt = trial + ":" + i;
                }
            }
        }
    }

    // ── what the central table says, and what is printed ─────────────────────────────────────────

    private static volatile String inventory;

    /** The catalog inventory the contraction facts are read from; one native call per JVM. */
    private static String inventory() {
        String report = inventory;
        if (report == null) {
            report = ContractionUlp.inventoryReport();
            inventory = report;
        }
        return report;
    }

    private static void publish(Measurement m) {
        final String report = inventory();
        System.out.println("CONTRACTION_ULP_CASE engine=" + m.engine + " dtype=" + m.dtype + " family=" + m.family
                + " backend=" + m.backend + " K=" + m.family.k() + " trials=" + m.family.trials
                + " elements=" + m.elements + " identical=" + m.identical + " nonFinite=" + m.nonFinite
                + " nonFiniteDisagree=" + m.nonFiniteDisagree + " unscaled=" + m.unscaled
                + " worst=" + m.worstAt + " ceiling=" + ContractionUlp.ceilingUlp(m.dtype, report)
                + "@K=" + ContractionUlp.ceilingK(m.dtype, report) + " order=" + ContractionUlp.engineOrder(m.engine, report)
                + " native=" + ContractionUlp.nativeOrder(m.dtype, report));
        System.out.println(MEASURED + " " + m.engine + " " + m.dtype + " " + m.max);
        MAXIMA.merge(m.engine + " " + m.dtype, new double[] {m.max, 1},
                (a, b) -> new double[] {Math.max(a[0], b[0]), a[1] + b[1]});
        final String registrant = ContractionUlp.registrant(m.engine, report);
        if (registrant == null) {
            System.out.println("CONTRACTION_ULP_UNATTRIBUTED " + m.engine + " " + m.dtype + " " + m.max + " vendors="
                    + ContractionUlp.helperVendors(m.engine, report));
            return;
        }
        REGISTRANT_MAXIMA.merge(registrant + " " + m.dtype, new double[] {m.max, 1},
                (a, b) -> new double[] {Math.max(a[0], b[0]), a[1] + b[1]});
    }

    /**
     * The largest figure of each (engine, dtype) this run measured, and of each (registrant, dtype): the figure a
     * residual of that registrant on this artifact is declared from.
     */
    @AfterAll
    public static void publishMeasuredMaxima() {
        for (Map.Entry<String, double[]> entry : new TreeMap<>(MAXIMA).entrySet()) {
            System.out.println("CONTRACTION_ULP_MEASURED_MAX " + entry.getKey() + " " + entry.getValue()[0]
                    + " families=" + (long) entry.getValue()[1]);
        }
        final String backend = Nd4j.getBackend().getClass().getSimpleName();
        final String report = inventory();
        final List<String> exceeded = new ArrayList<>();
        for (Map.Entry<String, double[]> entry : new TreeMap<>(REGISTRANT_MAXIMA).entrySet()) {
            final double value = entry.getValue()[0];
            System.out.println("CONTRACTION_ULP_MEASURED_REGISTRANT " + entry.getKey() + " " + value
                    + " families=" + (long) entry.getValue()[1] + " backend=" + backend);
            final String[] key = entry.getKey().split(" ");
            final OptionalDouble declared = ContractionUlp.residualUlp(key[0], DataType.valueOf(key[1]), report);
            if (!declared.isPresent()) {
                System.out.println("CONTRACTION_ULP_UNDECLARED " + entry.getKey() + " " + value + " backend=" + backend);
            } else if (value > declared.getAsDouble()) {
                exceeded.add(entry.getKey() + " measured " + value + " > declared " + declared.getAsDouble());
            }
        }
        if (!exceeded.isEmpty()) {
            fail("contraction residuals above their declaration (ContractTemplates.cpp ContractionResidualUlp): "
                    + exceeded);
        }
    }
}
