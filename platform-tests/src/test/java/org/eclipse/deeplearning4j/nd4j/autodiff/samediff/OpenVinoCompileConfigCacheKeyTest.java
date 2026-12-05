/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.DiskCaches;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.function.Consumer;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * D2 (ADR-0115 OpenVINO section): an OpenVINO compiled model is reused only under the compile configuration it was built
 * with. OpenVINO's {@code cache_dir} key hashes model content and every node's rt_info, but none of a compile's options
 * (core_impl.cpp create_compile_config keeps only the CPU plugin's device full name). {@code compileIslandModel} therefore
 * stamps its configuration fingerprint into the model's rt_info, and each compile reports it on its
 * {@code OPENVINO_MODEL_CACHE ... loaded_from_cache=<0|1> config=<fingerprint>} DSP_DIAG line, which these tests read
 * from {@link DspDiagnostics#getJsonReport()}.
 *
 * <p>Every compile below runs in its own closed scope, so the in-process topology share (a weak_ptr map) has expired
 * and {@code compileIslandModel} runs again. That compile either imports the stored compiled model
 * ({@code loaded_from_cache=1}) or compiles fresh ({@code 0}). Compiled models are ADR-0191 kernel artifacts: the
 * {@code openvino_model} tier ({@code ovm_<sha256>.blob} + {@code .meta} under {@code <replay cache root>/openvino},
 * KernelArtifactStore), keyed by the model's serialization, its compile configuration and the CPU identity. Each
 * {@code OPENVINO_MODEL_ARTIFACT source=compile|cache|bundle key=<sha256>} line names where a model came from. Each run
 * makes its models' content unique (a random constant or extent), so the first compile of a run is always fresh. That
 * adds a few small entries per run to the tier, which the store's size budget bounds.</p>
 *
 * <p>OpenVINO is a delegation lane (ADR-0184): a graph is the lane's only when every op it walks is on the lane's vendor
 * op list. The graphs below that must compile use {@code sin}, which the plugin's reference executor runs through the
 * host libm (bit-exact with native, no permission), never {@code tanh}, which is on the list only under the
 * approximate-transcendental permission and is not bit-exact. T3's cells walk {@code erfc} and {@code polygamma}, which
 * the list rejects for every dtype: the lane refuses the pin of such a plan, the refusal is part of the placement
 * verdict a fresh and a warm run must agree on, and the plan runs natively. Its {@code sin} control compiles an island,
 * so the cache check is not vacuous.</p>
 */
class OpenVinoCompileConfigCacheKeyTest {
    private static final Pattern CACHE_LINE = Pattern.compile(
            "OPENVINO_MODEL_CACHE compiler_patch=([0-9a-f]{64}) loaded_from_cache=([01]) config=([^\"\\\\]*)");
    private static final Pattern ARTIFACT_LINE = Pattern.compile(
            "OPENVINO_MODEL_ARTIFACT source=(compile|cache|bundle) key=([0-9a-f]{64}|<none>) model=island ");
    /** Every compiled model's OPENVINO_MODEL_ARTIFACT line, an island's or an emission probe's. */
    private static final Pattern MODEL_ARTIFACT_LINE = Pattern.compile(
            "OPENVINO_MODEL_ARTIFACT source=(compile|cache|bundle) key=([0-9a-f]{64}|<none>) model=(island|probe) ");
    /** The report entries that say why an island was (re)built: builds, shares, invalidations and pins. */
    private static final Pattern ISLAND_EVENT = Pattern.compile(
            "\"([^\"\\\\]*(?:island|invalidat|[Oo]verride|[Pp]riority|OPENVINO_MODEL_ARTIFACT source|[Rr]ebuild|[Cc]leanup"
                    + "|[Rr]elease|[Pp]hase|resetGraphBackend|[Pp]recompile|RESEGMENT|PROVISIONAL|AUTO_SEAL)[^\"\\\\]*)\"");
    private static final Random RANDOM = new Random(System.nanoTime());

    private boolean previousDsp;
    private boolean previousHelpers;
    private int previousMasterThreads;

    @BeforeEach
    void setUp() {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "OpenVINO is a CPU-artifact lane");
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_OPENVINO"), "HAVE_OPENVINO");
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        previousMasterThreads = Nd4j.getEnvironment().maxMasterThreads();
        InferenceSession.setDynamicShapePlanEnabled(true);
        Nd4j.getEnvironment().allowHelpers(false);
    }

    @AfterEach
    void tearDown() {
        Nd4j.getEnvironment().setMaxMasterThreads(previousMasterThreads);
        Nd4j.getEnvironment().allowHelpers(previousHelpers);
        InferenceSession.setDynamicShapePlanEnabled(previousDsp);
    }

    /** One compile's observable outcome: its cache lines, the placement verdict and the output bytes. */
    private static final class Compile {
        final List<Integer> loadedFromCache = new ArrayList<>();
        final List<String> configs = new ArrayList<>();
        /** Each island compile's OPENVINO_MODEL_ARTIFACT source and persistent key. */
        final List<String> sources = new ArrayList<>();
        final List<String> keys = new ArrayList<>();
        /** The lane's refusal of each segment pin it declined (a slot range outside the vendor op list). */
        final List<String> refusals = new ArrayList<>();
        /** Every report entry about building, sharing, invalidating or pinning an island, in order. */
        final List<String> islandEvents = new ArrayList<>();
        /** Island events of the first, unpinned execution (AUTO's own placement) alone. */
        final List<String> autoIslandEvents = new ArrayList<>();
        String verdict = "";
        byte[] output;
    }

    // ── T1: the thread count is part of the identity ────────────────────────────────────────────────────────────

    @Test
    @DisplayName("T1: a model compiled under N1 threads is not imported under N2; it is imported again under N1")
    void threadCountKeysTheCompiledModel() {
        int n1 = previousMasterThreads;
        assumeTrue(n1 > 1, "needs two distinct thread counts (maxMasterThreads=" + n1 + ")");
        int n2 = Math.max(1, n1 / 2);
        float k = 1.0f + RANDOM.nextInt(1 << 20) / (float) (1 << 20);
        // A unique model per run. The extent, not k: the island binds the constant k as a runtime parameter, so its
        // value is not part of the compiled model, while the extent is.
        int n = 17 + RANDOM.nextInt(4077);
        Random values = new Random(RANDOM.nextLong());
        float[] aVals = new float[n];
        float[] bVals = new float[n];
        for (int i = 0; i < n; i++) {
            aVals[i] = (float) (values.nextGaussian() * 4.0);
            bVals[i] = (float) (values.nextGaussian() * 4.0);
        }

        byte[] reference = threadGraph(aVals, bVals, k, false).output;

        Nd4j.getEnvironment().setMaxMasterThreads(n1);
        Compile first = threadGraph(aVals, bVals, k, true);
        Nd4j.getEnvironment().setMaxMasterThreads(n2);
        Compile second = threadGraph(aVals, bVals, k, true);
        Nd4j.getEnvironment().setMaxMasterThreads(n1);
        Compile third = threadGraph(aVals, bVals, k, true);

        assertBuiltOncePerExecution(first, 0, "first compile of this run's unique model must be fresh");
        assertTrue(first.configs.get(0).contains("INFERENCE_NUM_THREADS=" + n1 + ";"), first.configs.toString());
        assertBuiltOncePerExecution(second, 0,
                "a model written under " + n1 + " threads must not be imported under " + n2 + " (D2)");
        assertTrue(second.configs.get(0).contains("INFERENCE_NUM_THREADS=" + n2 + ";"), second.configs.toString());
        assertNotEquals(first.configs.get(0), second.configs.get(0));
        assertBuiltOncePerExecution(third, 1,
                "the same model under the same " + n1 + " threads must import the first entry");
        assertEquals(first.configs.get(0), third.configs.get(0));
        assertArrayEquals(reference, first.output, "fresh compile vs SLOT_BY_SLOT, bit-exact");
        assertArrayEquals(reference, second.output, "fresh compile under " + n2 + " threads vs SLOT_BY_SLOT, bit-exact");
        assertArrayEquals(reference, third.output, "imported model vs SLOT_BY_SLOT, bit-exact");

        // The import is the store's: the openvino_model tier served the entry the first compile wrote. Each run's
        // second build is the pinned re-run (see run()), which imports what that run's AUTO execution stored.
        assertEquals(List.of("compile", "cache"), first.sources, "first compile: " + first.keys);
        assertEquals(List.of("compile", "cache"), second.sources,
                "second compile (other thread count): " + second.keys);
        assertEquals(List.of("cache", "cache"), third.sources, "third compile must import from the compiled-model tier");
        assertEquals(first.keys, third.keys, "same model and configuration, same persistent key");
        assertNotEquals(first.keys, second.keys, "the thread count is part of the persistent key");
        DiskCaches.Tier tier = DiskCaches.report(-1).stream()
                .filter(t -> t.getName().equals("openvino_model")).findFirst()
                .orElseThrow(() -> new AssertionError("no openvino_model tier in the disk-cache report"));
        String key = first.keys.get(0);
        boolean stored = tier.getDirectories().stream()
                .anyMatch(dir -> Files.isRegularFile(Paths.get(dir, "ovm_" + key + ".blob"))
                        && Files.isRegularFile(Paths.get(dir, "ovm_" + key + ".meta")));
        assertTrue(stored, "ovm_" + key + ".blob/.meta must be stored in " + tier.getDirectories());
    }

    /**
     * run() builds a plan's island twice: once in the AUTO execution, which must build it exactly once (AUTO_SEAL
     * keeps the warmup's compiled segment when the sealed segmentation is unchanged), and once after the explicit
     * pin and invalidateSegmentCache, which must import the model the first build stored under the same key and
     * configuration. {@code firstLoaded} is the first build's loaded_from_cache.
     */
    private static void assertBuiltOncePerExecution(Compile compile, int firstLoaded, String message) {
        String events = "\nAUTO execution's island events:\n  " + String.join("\n  ", compile.autoIslandEvents)
                + "\nall island events:\n  " + String.join("\n  ", compile.islandEvents);
        long autoBuilds = compile.autoIslandEvents.stream()
                .filter(e -> e.startsWith("OPENVINO_MODEL_ARTIFACT source=") && e.contains(" model=island "))
                .count();
        assertEquals(1, autoBuilds, "the AUTO execution must build its island exactly once" + events);
        assertEquals(2, compile.loadedFromCache.size(),
                "one AUTO build and one pinned rebuild expected: " + compile.configs + events);
        assertEquals(firstLoaded, (int) compile.loadedFromCache.get(0), message + " " + compile.configs);
        assertEquals(1, (int) compile.loadedFromCache.get(1),
                "the pinned rebuild must import the model its AUTO execution stored: " + compile.configs + events);
        assertEquals(compile.configs.get(0), compile.configs.get(1), "one run, one compile configuration");
        assertEquals(compile.keys.get(0), compile.keys.get(1), "one run, one persistent key: " + compile.keys);
    }

    private static Compile threadGraph(float[] aVals, float[] bVals, float k, boolean openVino) {
        try (INDArray a = Nd4j.createFromArray(aVals);
             INDArray b = Nd4j.createFromArray(bVals);
             SameDiff sd = SameDiff.create()) {
            SDVariable aVar = sd.placeHolder("a", DataType.FLOAT, aVals.length);
            SDVariable bVar = sd.placeHolder("b", DataType.FLOAT, bVals.length);
            sd.math.sin(aVar.mul(bVar)).add(aVar).add(sd.constant("k", Nd4j.scalar(k))).rename("out");
            sd.setOutputs("out");
            return run(sd, Map.of("a", a, "b", b), openVino);
        }
    }

    // ── T5: bundle generation, bundle-only from the bundle, bundle-only without one ────────────────────────────

    /**
     * The artifact policy (GraphCompilationPolicy) holds OpenVINO to the contract of every compiler lane, admission
     * included. A plan with an artifact output directory (bundle generation) exports every compiled model it builds or
     * loads there: its island and the models its admission's emission probes compile. A bundle is a flat directory of
     * {@code ovm_<key>.blob} + {@code .meta} entries, the compiled-model tier's own layout. With runtime compilation
     * forbidden (bundle-only), admission and the island import those models from the bundle ({@code source=bundle}) and
     * nothing is compiled; the output is bit-identical. With an empty bundle (and the tier cleared of the bundle's
     * entries) each probe finds nothing to import and declines its slot ({@code verdict=decline
     * source=bundle-only-miss}), so no island is built and nothing compiles. Every phase is its own plan with the policy
     * set before its first execute, as the setters require.
     */
    @Test
    @DisplayName("T5: bundle generation exports island and probe models; bundle-only imports them, or declines without them")
    void bundleOnlyServesTheBundleAndNeverCompiles(@TempDir Path temp) throws Exception {
        int n = 17 + RANDOM.nextInt(4077);                                 // a model no earlier run stored
        Random values = new Random(RANDOM.nextLong());
        float[] xVals = new float[n];
        for (int i = 0; i < n; i++) xVals[i] = (float) values.nextGaussian();
        NativeOps ops = Nd4j.getNativeOps();
        Path bundle = Files.createDirectories(temp.resolve("bundle"));
        Path empty = Files.createDirectories(temp.resolve("empty-bundle"));
        try (INDArray x = Nd4j.createFromArray(xVals);
             DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.COMPILE | DspDiagnostics.BACKEND
                     | DspDiagnostics.SEGMENT | DspDiagnostics.EXECUTE)) {
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
            Map<String, INDArray> inputs = Map.of("x", x);

            // 1. Bundle generation: the plan exports every model it builds or loads into the bundle.
            PolicyRun generation = runUnderPolicy(n, inputs,
                    dsp -> dsp.setArtifactPolicy(true, null, bundle.toString()));
            assertEquals(1, generation.islands.size(), "the generation run must build exactly one island: "
                    + generation.islands + generation.events());
            String key = keyOf(generation.islands.get(0));
            assertNotEquals("<none>", key, "the island must have a persistent key");
            assertFalse(generation.probes.isEmpty(),
                    "admission under the export policy must probe through compileIslandModel" + generation.events());
            Set<String> exported = bundleKeys(bundle);
            assertTrue(exported.contains(key), "the island " + key + " must be exported: " + exported);
            for (String probe : generation.probes)
                assertTrue(exported.contains(keyOf(probe)), "the probe model " + probe + " must be exported: " + exported);

            // 2. The compiled-model tier forgets everything the bundle holds, so only the bundle can serve it.
            for (String exportedKey : exported) forgetInTier(exportedKey);

            // 3. Bundle-only from that bundle: admission and the island import it, nothing compiles.
            PolicyRun fromBundle = runUnderPolicy(n, inputs,
                    dsp -> dsp.setArtifactPolicy(false, bundle.toString(), null));
            assertEquals(List.of("bundle " + key), fromBundle.islands,
                    "bundle-only must import the island from the bundle" + fromBundle.events());
            assertFalse(fromBundle.probes.isEmpty(), "bundle-only admission must probe" + fromBundle.events());
            for (String probe : fromBundle.probes)
                assertTrue(probe.startsWith("bundle "), "every probe model must come from the bundle: "
                        + fromBundle.probes);
            assertFalse(fromBundle.report.contains("OPENVINO_MODEL_ARTIFACT source=compile"),
                    "bundle-only must compile nothing" + fromBundle.events());
            assertArrayEquals(generation.output, fromBundle.output, "the bundle's models vs the compiled ones, bit-exact");
            for (String exportedKey : exported)
                assertFalse(tierHolds(exportedKey), "a bundle import is not re-stored in the tier: " + exportedKey);

            // 4. Bundle-only with an empty bundle: admission declines the slots (its probes find nothing to import),
            //    so no island is built or imported and nothing compiles; the plan still answers.
            PolicyRun missing = runUnderPolicy(n, inputs,
                    dsp -> dsp.setArtifactPolicy(false, empty.toString(), null));
            assertTrue(missing.islands.isEmpty(), "no island without its artifact: " + missing.islands);
            assertFalse(missing.report.contains("OPENVINO_MODEL_ARTIFACT source=compile"),
                    "bundle-only must compile nothing" + missing.events());
            assertTrue(missing.report.contains("verdict=decline source=bundle-only-miss"),
                    "the probe must decline the slot for want of an artifact" + missing.events());
            assertArrayEquals(generation.output, missing.output, "the declined slots run elsewhere, bit-exact");
        } finally {
            ops.clearLastError();
        }
    }

    /** One fresh plan's run under a policy set before its first execute, and what its report says. */
    private static final class PolicyRun {
        String report = "";
        List<String> islands = new ArrayList<>();
        List<String> probes = new ArrayList<>();
        byte[] output;

        String events() {
            List<String> lines = new ArrayList<>();
            Matcher event = ISLAND_EVENT.matcher(report);
            while (event.find()) lines.add(event.group(1));
            Matcher probe = Pattern.compile("\"(OPENVINO_PROBE_CACHE[^\"\\\\]*)\"").matcher(report);
            while (probe.find()) lines.add(probe.group(1));
            return "\nevents:\n  " + String.join("\n  ", lines);
        }
    }

    /**
     * T5's graph on a fresh plan: compiled, {@code policy} set on its executor (which hands it to each native plan
     * before that plan's first execute, the setters' contract), then one AUTO output. Only that output's diagnostics
     * are kept.
     */
    private static PolicyRun runUnderPolicy(int n, Map<String, INDArray> inputs, Consumer<DspHandle> policy) {
        try (SameDiff sd = SameDiff.create()) {
            SDVariable in = sd.placeHolder("x", DataType.FLOAT, n);
            sd.math.sin(in.mul(in)).add(in).rename("out");
            sd.setOutputs("out");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.compileNativeDynamicShapePlan("out");
            DspDiagnostics.clear();
            policy.accept(sd.dsp());
            PolicyRun run = new PolicyRun();
            run.output = sd.output(inputs, "out").get("out").dup().data().asBytes();
            run.report = DspDiagnostics.getJsonReport();
            assertFalse(run.report.contains("DSP PHASE VIOLATION"),
                    "the policy must reach the plan before it leaves slot-by-slot execution" + run.events());
            assertTrue(run.report.contains("Java: artifact policy on native plan"),
                    "the executor must hand the policy to the native plan" + run.events());
            Matcher line = MODEL_ARTIFACT_LINE.matcher(run.report);
            while (line.find())
                (line.group(3).equals("island") ? run.islands : run.probes).add(line.group(1) + " " + line.group(2));
            return run;
        }
    }

    private static String keyOf(String artifact) {
        return artifact.substring(artifact.indexOf(' ') + 1);
    }

    /** The keys of the {@code ovm_<key>.blob} entries in {@code directory}. */
    private static Set<String> bundleKeys(Path directory) throws Exception {
        Set<String> keys = new HashSet<>();
        try (Stream<Path> entries = Files.list(directory)) {
            entries.map(p -> p.getFileName().toString())
                    .filter(name -> name.startsWith("ovm_") && name.endsWith(".blob"))
                    .forEach(name -> keys.add(name.substring(4, name.length() - 5)));
        }
        return keys;
    }

    private static List<Path> tierDirectories() {
        DiskCaches.Tier tier = DiskCaches.report(-1).stream()
                .filter(t -> t.getName().equals("openvino_model")).findFirst()
                .orElseThrow(() -> new AssertionError("no openvino_model tier in the disk-cache report"));
        List<Path> dirs = new ArrayList<>();
        for (String dir : tier.getDirectories()) dirs.add(Paths.get(dir));
        return dirs;
    }

    private static boolean tierHolds(String key) {
        return tierDirectories().stream().anyMatch(dir -> Files.isRegularFile(dir.resolve("ovm_" + key + ".blob")));
    }

    private static void forgetInTier(String key) throws Exception {
        for (Path dir : tierDirectories())
            for (String extension : new String[] {".blob", ".meta"}) Files.deleteIfExists(dir.resolve("ovm_" + key + extension));
    }

    // ── T2: the precision is part of the identity ───────────────────────────────────────────────────────────────

    @Test
    @DisplayName("T2: an island compiled under bf16 and one under f32 carry different compile configurations")
    void precisionKeysTheCompiledModel() {
        Compile bf16 = elementwise(DataType.BFLOAT16);
        assertFalse(bf16.configs.isEmpty(), "the BFLOAT16 island must compile on OpenVINO");
        assumeTrue(bf16.configs.get(0).contains("INFERENCE_PRECISION_HINT=bf16;"),
                "host does not admit bf16 islands (islandPrecisionsOf = {f32}); config=" + bf16.configs);
        Compile f32 = elementwise(DataType.FLOAT);
        assertFalse(f32.configs.isEmpty(), "the FLOAT island must compile on OpenVINO");
        assertTrue(f32.configs.get(0).contains("INFERENCE_PRECISION_HINT=f32;"), f32.configs.toString());
        // The ADR-0141 probe compiles ONE model under both precisions through the same compileIslandModel; these
        // two fingerprints are the rt_info stamps that keep those two compiles in separate cache entries. They must
        // differ in the precision entry and nowhere else.
        assertNotEquals(bf16.configs.get(0), f32.configs.get(0));
        assertEquals(f32.configs.get(0),
                bf16.configs.get(0).replace("INFERENCE_PRECISION_HINT=bf16;", "INFERENCE_PRECISION_HINT=f32;"),
                "bf16 and f32 compile configurations must differ only in the precision");
    }

    private static Compile elementwise(DataType type) {
        int n = 17 + RANDOM.nextInt(4077);                                 // unique content per run
        try (INDArray x = Nd4j.randn(DataType.FLOAT, n).castTo(type);
             SameDiff sd = SameDiff.create()) {
            SDVariable in = sd.placeHolder("x", type, n);
            sd.math.sin(in.mul(in)).add(in).rename("out");
            sd.setOutputs("out");
            return run(sd, Map.of("x", x), true);
        }
    }

    // ── T4: the numeric contract is part of the identity ───────────────────────────────────────────────────────

    /**
     * What every compile runs under, as the {@code name=value;} entries its fingerprint prints
     * (OpenVinoGraphBackend.cpp's openVinoCompileOptions, ADR-0184 section 5). The names are the vendored OpenVINO
     * 2026.0.0 property names (runtime/properties.hpp, runtime/intel_cpu/properties.hpp) and a bool prints as
     * YES / NO. The plugin's own defaults are PERFORMANCE, a dynamic-quantization group size of 32 and a u8 kv
     * cache; a compile that left one of them to the default would print a different entry, or none.
     */
    private static final String[] NUMERIC_CONTRACT = {
            "EXECUTION_MODE_HINT=ACCURACY;",
            "INFERENCE_PRECISION_HINT=f32;",
            "DYNAMIC_QUANTIZATION_GROUP_SIZE=0;",
            "KV_CACHE_PRECISION=f32;",
            "CPU_DENORMALS_OPTIMIZATION=NO;"};

    @Test
    @DisplayName("T4: every compile's configuration carries the numeric contract (ACCURACY, f32, no dynamic "
            + "quantization, f32 kv cache, no denormal flush)")
    void numericContractKeysTheCompiledModel() {
        Compile f32 = elementwise(DataType.FLOAT);
        assertFalse(f32.configs.isEmpty(), "the FLOAT island must compile on OpenVINO");
        for (String config : f32.configs) {
            for (String knob : NUMERIC_CONTRACT) {
                assertTrue(config.contains(knob), "every compile must run under " + knob + ": " + config);
            }
            assertFalse(config.contains("EXECUTION_MODE_HINT=PERFORMANCE;"), config);
        }
    }

    // ── T3: fresh and warm compiles of one cell agree (no literal verdict) ─────────────────────────────────────

    /** The T3 control: a cell on the vendor op list, which compiles an island. */
    private static final String SIN_CONTROL = "sin/FLOAT (control: on the vendor op list)";

    static Stream<Arguments> cells() {
        return Stream.of(
                // erfc is a floating-point-only transform (BaseTransformStrictOp): SameDiff refuses an integer erfc
                // before any plan exists, so integer cells cannot reach the lane.
                Arguments.of("Erfc/FLOAT", DataType.FLOAT),
                Arguments.of("polygamma/HALF", DataType.HALF),
                Arguments.of("polygamma/BFLOAT16", DataType.BFLOAT16),
                Arguments.of(SIN_CONTROL, DataType.FLOAT));
    }

    @ParameterizedTest(name = "T3 {0}: fresh and warm compiles agree")
    @MethodSource("cells")
    void freshAndWarmCompilesAgree(String cell, DataType type) {
        int n = 17 + RANDOM.nextInt(4077);                                 // a fresh key without changing the body
        long seed = RANDOM.nextLong();
        Compile fresh = cellGraph(cell, type, n, seed);
        Compile warm = cellGraph(cell, type, n, seed);
        System.out.println("T3 " + cell + " V=" + fresh.verdict + " fresh=" + fresh.loadedFromCache
                + " warm=" + warm.loadedFromCache);
        assertEquals(fresh.verdict, warm.verdict, cell + ": the placement verdict must not depend on cache state");
        assertArrayEquals(fresh.output, warm.output, cell + ": fresh and warm outputs must be bit-identical");
        if (SIN_CONTROL.equals(cell)) {
            assertFalse(fresh.loadedFromCache.isEmpty(),
                    cell + ": the control must compile an island on OpenVINO, or the cache check below is vacuous: "
                            + fresh.verdict);
            assertTrue(fresh.refusals.isEmpty(), cell + ": the lane refused a pin of the control: " + fresh.refusals);
        } else {
            // erfc and polygamma are rejected by the vendor op list for every dtype: the lane refuses the pin and the
            // plan runs natively, with no island to compile.
            assertFalse(fresh.refusals.isEmpty(), cell + ": the lane pinned a plan its vendor op list rejects: "
                    + fresh.verdict);
            assertTrue(fresh.loadedFromCache.isEmpty(), cell + ": an island compiled for a rejected op: "
                    + fresh.configs);
            assertEquals(fresh.refusals, warm.refusals, cell + ": the refusal must not depend on cache state");
        }
        if (!fresh.loadedFromCache.isEmpty()) {
            assertBuiltOncePerExecution(fresh, 0, cell + " fresh");
            assertBuiltOncePerExecution(warm, 1, cell + " warm");
            assertEquals(fresh.loadedFromCache.size(), warm.loadedFromCache.size(), cell + ": " + warm.configs);
            for (int loaded : warm.loadedFromCache) assertEquals(1, loaded, cell + " warm: " + warm.configs);
            assertEquals(fresh.configs, warm.configs, cell);
        }
    }

    private static Compile cellGraph(String cell, DataType type, int n, long seed) {
        boolean polygamma = cell.startsWith("polygamma");
        boolean sine = SIN_CONTROL.equals(cell);
        Random values = new Random(seed);
        double[] x = new double[n];
        double[] order = new double[n];
        for (int i = 0; i < n; i++) {
            x[i] = polygamma ? 0.5 + values.nextInt(250) / 100.0 : values.nextGaussian();
            order[i] = values.nextInt(3);
        }
        try (INDArray xArr = Nd4j.createFromArray(x).castTo(type);
             INDArray orderArr = Nd4j.createFromArray(order).castTo(type);
             SameDiff sd = SameDiff.create()) {
            SDVariable in = sd.placeHolder("x", type, n);
            if (polygamma) {
                SDVariable nVar = sd.placeHolder("n", type, n);
                sd.math.polygamma("out", nVar, in);
                sd.setOutputs("out");
                return run(sd, Map.of("x", xArr, "n", orderArr), true, true);
            }
            if (sine) sd.math.sin("out", in);
            else sd.math.erfc("out", in);
            sd.setOutputs("out");
            return run(sd, Map.of("x", xArr), true, true);
        }
    }

    // ── shared mechanism (VendorCentralArtifactEvidenceTest#compileFmaSensitiveGraphWithOpenVinoBody) ──────────

    private static Compile run(SameDiff sd, Map<String, INDArray> inputs, boolean openVino) {
        return run(sd, inputs, openVino, false);
    }

    /**
     * Runs {@code sd} once to compile its plan, pins every segment to OpenVINO and runs it again. A segment whose pin the
     * lane refuses (its slot range is not on the vendor op list) fails the run unless {@code tolerateRefusal}, which
     * keeps AUTO's native choice for it and records the lane's reason in {@link Compile#refusals} and in the placement
     * verdict.
     */
    private static Compile run(SameDiff sd, Map<String, INDArray> inputs, boolean openVino, boolean tolerateRefusal) {
        Compile compile = new Compile();
        try (DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.COMPILE | DspDiagnostics.JIT
                | DspDiagnostics.BACKEND | DspDiagnostics.SEGMENT | DspDiagnostics.LIFECYCLE)) {
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
            DspDiagnostics.clear();
            // The reference (openVino=false) runs with DSP off, as VendorCentralArtifactEvidenceTest's reference does;
            // no execution mode is forced.
            InferenceSession.setDynamicShapePlanEnabled(openVino);
            if (openVino) {
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            }
            sd.output(inputs, "out");
            if (openVino) {
                Matcher autoEvent = ISLAND_EVENT.matcher(DspDiagnostics.getJsonReport());
                while (autoEvent.find()) compile.autoIslandEvents.add(autoEvent.group(1));
                DspHandle handle = sd.dsp();
                assertTrue(handle.isCompiled(), "plan must compile");
                assertTrue(handle.availableBackends().contains("OpenVINO"), handle.availableBackends().toString());
                handle.setBackendPriority("OpenVINO");
                for (int s = 0; s < handle.numSegments(); s++) {
                    try {
                        BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, "OpenVINO");
                    } catch (IllegalStateException refused) {
                        if (!tolerateRefusal) throw refused;
                        compile.refusals.add("segment " + s + ": " + refused.getMessage());
                        continue;
                    }
                    handle.invalidateSegmentCache(s);
                }
            }
            INDArray out = sd.output(inputs, "out").get("out");
            compile.output = out.dup().data().asBytes();
            if (openVino) {
                DspHandle handle = sd.dsp();
                StringBuilder verdict = new StringBuilder();
                for (int s = 0; s < handle.numSegments(); s++) {
                    verdict.append('[').append(handle.segmentCompiledBackend(s));
                    // A segment the lane refused ran on AUTO's own backend, whose audit may be empty.
                    String auditJson = handle.segmentCompilationAudit(s);
                    JsonObject audit = auditJson == null || auditJson.isEmpty()
                            ? new JsonObject() : new JsonParser().parse(auditJson).getAsJsonObject();
                    if (audit.has("operations"))
                        for (JsonElement value : audit.getAsJsonArray("operations")) {
                            JsonObject op = value.getAsJsonObject();
                            verdict.append(' ').append(op.has("opName") ? op.get("opName").getAsString() : "?")
                                    .append(op.get("wasCompiled").getAsBoolean() ? ":compiled" : ":not-compiled")
                                    .append(op.get("isNativeHandled").getAsBoolean() ? "/native" : "");
                        }
                    verdict.append(']');
                }
                if (!compile.refusals.isEmpty()) verdict.append(" refused").append(compile.refusals);
                compile.verdict = verdict.toString();
                Matcher line = CACHE_LINE.matcher(DspDiagnostics.getJsonReport());
                while (line.find()) {
                    compile.loadedFromCache.add(Integer.parseInt(line.group(2)));
                    compile.configs.add(line.group(3));
                }
                Matcher artifact = ARTIFACT_LINE.matcher(DspDiagnostics.getJsonReport());
                while (artifact.find()) {
                    compile.sources.add(artifact.group(1));
                    compile.keys.add(artifact.group(2));
                }
                Matcher event = ISLAND_EVENT.matcher(DspDiagnostics.getJsonReport());
                while (event.find()) compile.islandEvents.add(event.group(1));
            }
        }
        return compile;
    }
}
