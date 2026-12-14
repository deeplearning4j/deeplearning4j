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
package org.eclipse.deeplearning4j.nd4j.backends;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.DiskCaches;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.attribute.FileTime;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.function.Consumer;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR 0115 (Triton amendment) — the Triton kernel disk cache key is a portable content key.
 *
 * <p>The key ({@code TritonGraphBackend::computeDiskCacheHash}) hashes the TTIR text, the compile
 * parameters, the target architecture and {@code LIBND4J_TRITON_LOWERING_ABI}: a content hash of the
 * TTIR-to-binary compile path ({@code cmake/TritonLoweringSources.cmake}, the "triton" row of
 * {@code cmake/LoweringAbiConsumers.cmake}). The native build stamp is not in it, so a rebuild that
 * changes no lowering input keeps every kernel, and nothing machine-local is in it, so kernels are
 * shareable across machines built from the same sources.
 *
 * <h3>Cross-JVM phase harness</h3>
 * The contract is cross-process reuse, and the per-device shared module table legitimately serves
 * a resident module within one JVM, so each phase runs in its own JVM over one fixed directory:
 *
 * <pre>
 *   DIR=/tmp/triton-disk-cache-phases; rm -rf $DIR
 *   for PHASE in cold rebuild; do
 *     mvn test -Dbackend.artifactId=nd4j-cuda-12.9 -Dtest=TritonDiskCacheTest \
 *       -Dtriton.cache.test.phase=$PHASE -Dtriton.cache.test.dir=$DIR
 *   done
 * </pre>
 *
 * <ul>
 *   <li>cold — empty dir: the DSP graph compiles its Triton kernels and stores ttir_&lt;hash&gt;.ptx/.meta
 *       pairs that record the current cacheAbi and a 64-hex loweringAbi; the output is saved.</li>
 *   <li>rebuild — fresh JVM; every .meta first records a foreign nativeBuildInfoHash, as after a rebuild
 *       that changed no lowering input. Every kernel must come from the disk cache (zero compiles), the
 *       output must equal the cold output bit for bit, and the disk-cache report must call an entry of
 *       another native build live and an entry of another lowering ABI {@code lowering-abi} stale.</li>
 *   <li>torn — fresh JVM; every .ptx payload is overwritten while its .meta keeps the old payloadFnv64,
 *       as after a crash between the payload and .meta renames. No torn entry may be served: every kernel
 *       recompiles, the output equals the cold output, and the recompile republishes valid entries.</li>
 *   <li>driver-reject — fresh JVM; every .ptx is replaced by text the driver cannot load and its .meta
 *       records that text's payloadFnv64, so the entry passes every store gate. The driver rejects it at
 *       module load: the entry must be evicted and the kernel recompiled (output equals the cold output),
 *       and the cache must hold the recompiled binary afterwards, never the rejected one.</li>
 *   <li>cap — empty dir; two planted 1 MiB entries (two hours and one hour old) under a 1.5 MiB
 *       {@code dspKernelArtifactCacheMaxBytes} budget. The run's first store overflows it: the older plant
 *       is trimmed, the newer one and every entry the run stores survive, and the tier ends within budget.</li>
 * </ul>
 *
 * The torn and driver-reject phases each run after cold (in either order; each leaves valid entries).
 *
 * <h3>Bundle phases (GraphCompilationPolicy through {@code DspHandle.setArtifactPolicy})</h3>
 * Run in order over a fresh directory: {@code bundle-export}, {@code bundle-only}, {@code bundle-missing}.
 * <ul>
 *   <li>bundle-export — empty dir; the plan exports to {@code <dir>/bundle}: the bundle holds exactly the
 *       kernels the run compiled, as valid entries. A second plan in the same JVM, served the resident
 *       modules (no compile), exports to {@code <dir>/bundle-resident}: the same keys and bytes.</li>
 *   <li>bundle-only — fresh JVM, the tier's entries deleted; runtime compilation forbidden, the bundle as
 *       {@code runtimeArtifactDirectory}: zero compiles, every kernel loaded from the bundle, nothing re-stored
 *       in the tier, output bit-identical to bundle-export's.</li>
 *   <li>bundle-missing — fresh JVM, the tier emptied; bundle-only over an empty bundle: the run fails with
 *       the bundle-only reason and compiles nothing.</li>
 * </ul>
 *
 * Without {@code -Dtriton.cache.test.phase} the test is skipped, so a plain suite run stays green.
 */
@Slf4j
@Tag("dsp")
@DisplayName("Triton kernel disk cache: portable content key (ADR 0115)")
public class TritonDiskCacheTest {

    private static final int ROWS = 32;
    private static final int COLS = 64;
    private static final int RUNS = 5;
    private static final long SEED = 115L;
    private static final String EXPECTED_OUTPUT = "expected-output.bin";
    private static final String FOREIGN_LOWERING_KEY = "ttir_eeeeeeeeeeeeeeee";
    private static final String CAP_OLDER_KEY = "ttir_aaaaaaaaaaaaaaaa";
    private static final String CAP_NEWER_KEY = "ttir_bbbbbbbbbbbbbbbb";
    private static final String BUNDLE_DIR = "bundle";
    private static final String RESIDENT_BUNDLE_DIR = "bundle-resident";
    private static final String EMPTY_BUNDLE_DIR = "bundle-empty";

    @Test
    @DisplayName("Repeated identical layers deduplicate GPU Triton compilation across slots and concurrent workers")
    void repeatedIdenticalLayersDeduplicateGpuTritonCompilation(@TempDir Path dir) throws Exception {
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA
                        && Nd4j.getNativeOps().isTritonAvailable(),
                "GPU Triton deduplication test requires CUDA + Triton");

        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);

        Environment env = Nd4j.getEnvironment();
        String prevCacheDir = env.tritonCacheDir();
        boolean prevCacheEnabled = env.tritonCacheEnabled();
        boolean prevAlwaysCompile = env.tritonAlwaysCompile();
        int prevBuildThreads = env.tritonBuildThreads();
        try {
            env.setTritonCacheDir(dir.toString());
            env.setTritonCacheEnabled(true);
            env.setTritonAlwaysCompile(false);
            env.setTritonBuildThreads(4);
            env.clearModuleResidencyEvictionCounters();

            final int layers = 6;
            Nd4j.getRandom().setSeed(SEED + 1);
            SameDiff sd = SameDiff.create();
            try {
                SDVariable h = sd.placeHolder("x", DataType.FLOAT, ROWS, COLS);
                for (int l = 0; l < layers; l++) {
                    SDVariable w = sd.var("w_" + l, Nd4j.randn(DataType.FLOAT, COLS, COLS).muli(0.05));
                    SDVariable b = sd.var("b_" + l, Nd4j.randn(DataType.FLOAT, ROWS, COLS).muli(0.1));
                    SDVariable s = sd.var("s_" + l, Nd4j.randn(DataType.FLOAT, ROWS, COLS).muli(0.1).addi(1.0));
                    // Native cuBLAS matmul separates each layer into its own Triton range at distinct slots.
                    h = sd.mmul("mm_" + l, h, w);
                    SDVariable shifted = h.add("add_" + l, b);
                    SDVariable act = sd.math.tanh("tanh_" + l, shifted);
                    h = act.mul("mul_" + l, s);
                }
                SDVariable wOut = sd.var("w_out", Nd4j.randn(DataType.FLOAT, COLS, COLS).muli(0.05));
                sd.mmul("y", h, wOut);
                sd.setOutputs("y");
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);

                Map<String, INDArray> in = new LinkedHashMap<>();
                in.put("x", Nd4j.randn(DataType.FLOAT, ROWS, COLS).muli(0.5));
                INDArray last = null;
                try {
                    for (int i = 0; i < RUNS; i++) {
                        if (last != null) last.close();
                        last = sd.output(in, "y").get("y").dup();
                    }
                    Nd4j.getExecutioner().commit();
                    for (float v : last.data().asFloat()) {
                        assertTrue(Float.isFinite(v), "output must remain finite");
                    }
                } finally {
                    if (last != null) last.close();
                }
            } finally {
                sd.close();
            }

            List<Path> ptx = listFiles(dir, ".ptx");
            List<Path> meta = listFiles(dir, ".meta");
            log.info("repeated-layers dedup: ptxCount={} {}", ptx.size(), counters(env));
            assertEquals(1, ptx.size(),
                    "6 identical layers at distinct slots must deduplicate to 1 Triton disk cache entry; "
                            + counters(env));
            assertEquals(1, meta.size(), "expected 1 .meta sidecar alongside the deduplicated .ptx");
            assertEquals(1L, env.moduleResidencyCompileCount(),
                    "single-flight dedup must compile the shared kernel exactly once across concurrent workers; "
                            + counters(env));
            assertTrue(env.moduleResidencySharedHitCount() >= layers - 1,
                    "remaining " + (layers - 1) + " layers must reuse the shared resident module; "
                            + counters(env));
            String kernelName = readMeta(meta.get(0)).getOrDefault("kernelName", "");
            assertFalse(kernelName.matches("^dsp_\\d+_\\d+_.*"),
                    "kernelName must be slot-independent, got: " + kernelName);
        } finally {
            env.setTritonCacheDir(prevCacheDir);
            env.setTritonCacheEnabled(prevCacheEnabled);
            env.setTritonAlwaysCompile(prevAlwaysCompile);
            env.setTritonBuildThreads(prevBuildThreads);
        }
    }

    @Test
    @DisplayName("Cross-JVM phases: cold store / rebuild with a foreign native build still hits")
    void testDiskCachePhase() throws Exception {
        String phase = System.getProperty("triton.cache.test.phase", "");
        assumeTrue(!phase.isEmpty(),
                "phase-driven cross-JVM test — run with -Dtriton.cache.test.phase=cold|rebuild "
                        + "-Dtriton.cache.test.dir=<dir> (see class javadoc)");
        assumeTrue(Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.CUDA
                        && Nd4j.getNativeOps().isTritonAvailable(),
                "the Triton kernel disk cache is written by the CUDA Triton backend");
        String dirProp = System.getProperty("triton.cache.test.dir", "");
        assertFalse(dirProp.isEmpty(), "-Dtriton.cache.test.dir is required for phase runs");
        Path dir = Paths.get(dirProp);
        Files.createDirectories(dir);

        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
        Environment env = Nd4j.getEnvironment();
        env.setTritonCacheDir(dir.toString());
        assertEquals(dir.toString(), env.tritonCacheDir(), "the cache dir override must reach the native config");
        assertTrue(env.tritonCacheEnabled(), "the Triton disk cache must be enabled for this test");

        switch (phase) {
            case "cold": {
                assertTrue(listFiles(dir, ".ptx").isEmpty(),
                        "cold phase requires an empty cache dir — wipe " + dir + " first");
                env.clearModuleResidencyEvictionCounters();
                INDArray out = runWorkload();
                assertTrue(env.moduleResidencyCompileCount() > 0,
                        "the cold run must compile its Triton kernels; " + counters(env));
                List<Path> ptx = listFiles(dir, ".ptx");
                List<Path> meta = listFiles(dir, ".meta");
                assertFalse(ptx.isEmpty(), "ttir_<hash>.ptx entries must be stored in " + dir);
                assertEquals(ptx.size(), meta.size(), "every .ptx needs a .meta sidecar");
                for (Path m : meta) {
                    Map<String, String> fields = readMeta(m);
                    assertEquals("triton-disk-cache-v6", fields.get("cacheAbi"), "cacheAbi of " + m);
                    String loweringAbi = fields.getOrDefault("loweringAbi", "");
                    assertTrue(loweringAbi.matches("[0-9a-f]{64}"),
                            "every entry records the 64-hex Triton lowering ABI: " + m + " -> '" + loweringAbi + "'");
                    String toolchain = fields.getOrDefault("loweringToolchain", "");
                    assertTrue(toolchain.matches("llvm=[0-9a-f]{40};patches=[0-9a-f]{64}.*"),
                            "every entry records its informational lowering toolchain: " + m + " -> '" + toolchain + "'");
                    assertEquals(fnv1a64Hex(Files.readAllBytes(payloadOf(m))), fields.get("payloadFnv64"),
                            "every entry records the FNV-1a64 of its payload: " + m);
                }
                Nd4j.saveBinary(out, dir.resolve(EXPECTED_OUTPUT).toFile());
                log.info("cold: compiles={} entries={}", env.moduleResidencyCompileCount(), ptx.size());
                break;
            }
            case "rebuild": {
                // Every entry records another native build, as after a rebuild that changed no lowering input.
                List<Path> metaFiles = listFiles(dir, ".meta");
                assertFalse(metaFiles.isEmpty(), "rebuild phase requires the cold phase to have populated " + dir);
                for (Path m : metaFiles) {
                    List<String> lines = Files.readAllLines(m, StandardCharsets.UTF_8);
                    boolean rewritten = false;
                    for (int i = 0; i < lines.size(); i++) {
                        if (lines.get(i).startsWith("nativeBuildInfoHash=")) {
                            lines.set(i, "nativeBuildInfoHash=00000000deadbeef");
                            rewritten = true;
                        }
                    }
                    assertTrue(rewritten, "every .meta records its nativeBuildInfoHash: " + m);
                    Files.write(m, lines, StandardCharsets.UTF_8);
                }
                File expectedFile = dir.resolve(EXPECTED_OUTPUT).toFile();
                assertTrue(expectedFile.isFile(), "rebuild phase requires the cold phase's saved output");
                INDArray expected = Nd4j.readBinary(expectedFile);

                env.clearModuleResidencyEvictionCounters();
                INDArray out = runWorkload();
                assertEquals(0L, env.moduleResidencyCompileCount(),
                        "entries of another native build with the same lowering must be served, not recompiled; "
                                + counters(env));
                assertTrue(env.moduleResidencyDiskLoadCount() > 0,
                        "the fresh JVM must load its kernels from the disk cache; " + counters(env));
                assertArrayEquals(expected.data().asFloat(), out.data().asFloat(),
                        "a disk-loaded kernel is the cold run's binary, so its output is bit-identical");

                // Report: the rewritten entries are live; a planted entry of another lowering ABI is stale.
                DiskCaches.Tier before = tier(DiskCaches.report(-1), "triton_kernel");
                assertTrue(before.getDirectories().contains(dir.toString()),
                        "the active cache dir is reported: " + before.getDirectories());
                assertFalse(before.getStaleByReason().containsKey("native-build"),
                        "no entry is judged by its native build: " + before.getStaleByReason().keySet());
                Path meta = metaFiles.get(0);
                String metaName = meta.getFileName().toString();
                Path ptx = meta.resolveSibling(metaName.substring(0, metaName.length() - ".meta".length()) + ".ptx");
                Path foreignMeta = dir.resolve(FOREIGN_LOWERING_KEY + ".meta");
                Path foreignPtx = dir.resolve(FOREIGN_LOWERING_KEY + ".ptx");
                Files.writeString(foreignMeta, Files.readString(meta)
                        .replaceFirst("(?m)^loweringAbi=.*$", "loweringAbi=" + "0".repeat(64)));
                Files.copy(ptx, foreignPtx);
                long planted = Files.size(foreignMeta) + Files.size(foreignPtx);
                try {
                    DiskCaches.Tier after = tier(DiskCaches.report(-1), "triton_kernel");
                    long staleDelta = loweringAbiStaleBytes(after) - loweringAbiStaleBytes(before);
                    assertEquals(planted, staleDelta,
                            "exactly the planted entry of another lowering ABI is stale: "
                                    + after.getStaleByReason().keySet());
                } finally {
                    Files.deleteIfExists(foreignMeta);
                    Files.deleteIfExists(foreignPtx);
                }
                log.info("rebuild: compiles=0 diskLoads={} entries={}", env.moduleResidencyDiskLoadCount(),
                        metaFiles.size());
                break;
            }
            case "torn":
            case "driver-reject": {
                final boolean driverReject = phase.equals("driver-reject");
                List<Path> metaFiles = listFiles(dir, ".meta");
                assertFalse(metaFiles.isEmpty(), phase + " phase requires the cold phase to have populated " + dir);
                File expectedFile = dir.resolve(EXPECTED_OUTPUT).toFile();
                assertTrue(expectedFile.isFile(), phase + " phase requires the cold phase's saved output");
                INDArray expected = Nd4j.readBinary(expectedFile);

                // Not PTX: cuModuleLoadDataEx rejects it. NUL-free so the stored text is exactly these bytes.
                byte[] bad = ("// " + phase + " planted by TritonDiskCacheTest: not a PTX module\n")
                        .getBytes(StandardCharsets.UTF_8);
                String badDigest = fnv1a64Hex(bad);
                for (Path m : metaFiles) {
                    Files.write(payloadOf(m), bad);
                    if (driverReject) {
                        String text = Files.readString(m, StandardCharsets.UTF_8);
                        assertTrue(text.contains("payloadFnv64="), "every .meta records payloadFnv64: " + m);
                        Files.writeString(m, text.replaceFirst("(?m)^payloadFnv64=.*$", "payloadFnv64=" + badDigest),
                                StandardCharsets.UTF_8);
                    }
                }

                env.clearModuleResidencyEvictionCounters();
                INDArray out = runWorkload();
                assertTrue(env.moduleResidencyCompileCount() > 0,
                        "a " + phase + " entry must never be launched: its kernel recompiles; " + counters(env));
                assertEquals(0L, countBad(metaFiles, bad),
                        "no planted payload may remain after the run; " + counters(env));
                assertArrayEquals(expected.data().asFloat(), out.data().asFloat(),
                        "the recompiled kernel is the cold run's compile, so its output is bit-identical");
                for (Path m : metaFiles) {
                    assertTrue(Files.isRegularFile(payloadOf(m)), "the recompile republishes " + payloadOf(m));
                    byte[] payload = Files.readAllBytes(payloadOf(m));
                    assertFalse(java.util.Arrays.equals(bad, payload),
                            "the planted payload must be replaced by the recompiled binary: " + payloadOf(m));
                    assertEquals(fnv1a64Hex(payload), readMeta(m).get("payloadFnv64"),
                            "the republished entry's .meta matches its payload: " + m);
                }
                log.info("{}: compiles={} entries={}", phase, env.moduleResidencyCompileCount(), metaFiles.size());
                break;
            }
            case "cap": {
                assertTrue(listFiles(dir, ".ptx").isEmpty(),
                        "cap phase requires an empty cache dir — wipe " + dir + " first");
                // Two planted 1 MiB entries, the older written two hours ago, the newer one hour ago, under a
                // 1.5 MiB budget: the first real store overflows it, the trim removes the least recently used
                // entry (the older plant) and stops once the tier fits, so the newer plant and every real entry
                // the run stores (small PTX) survive.
                final long mib = 1024L * 1024L;
                byte[] plantPayload = new byte[(int) mib];
                long now = System.currentTimeMillis();
                Path olderPtx = plant(dir, CAP_OLDER_KEY, plantPayload, now - 2L * 3600_000L);
                Path newerPtx = plant(dir, CAP_NEWER_KEY, plantPayload, now - 3600_000L);
                long previousBudget = env.dspKernelArtifactCacheMaxBytes();
                env.setDspKernelArtifactCacheMaxBytes(mib + mib / 2);
                try {
                    assertEquals(mib + mib / 2, env.dspKernelArtifactCacheMaxBytes(),
                            "the budget must reach the native config");
                    env.clearModuleResidencyEvictionCounters();
                    runWorkload();
                    assertTrue(env.moduleResidencyCompileCount() > 0,
                            "the cap run must compile and store its kernels; " + counters(env));
                } finally {
                    env.setDspKernelArtifactCacheMaxBytes(previousBudget);
                }
                assertFalse(Files.exists(olderPtx) || Files.exists(dir.resolve(CAP_OLDER_KEY + ".meta")),
                        "the least recently used entry must be trimmed once a store overflows the budget");
                assertTrue(Files.exists(newerPtx) && Files.exists(dir.resolve(CAP_NEWER_KEY + ".meta")),
                        "the trim must stop once the tier fits: the newer entry survives");
                List<Path> real = listFiles(dir, ".meta").stream()
                        .filter(m -> !m.getFileName().toString().startsWith(CAP_NEWER_KEY))
                        .collect(Collectors.toList());
                assertFalse(real.isEmpty(), "every entry the run stored survives the trim");
                long total = 0;
                for (Path p : listFiles(dir, "")) total += Files.size(p);
                assertTrue(total <= mib + mib / 2, "the tier fits its budget after the run: " + total + " bytes");
                log.info("cap: compiles={} realEntries={} tierBytes={}", env.moduleResidencyCompileCount(),
                        real.size(), total);
                break;
            }
            case "bundle-export": {
                assertTrue(listFiles(dir, ".ptx").isEmpty(),
                        "bundle-export phase requires an empty cache dir — wipe " + dir + " first");
                Path bundle = dir.resolve(BUNDLE_DIR);
                env.clearModuleResidencyEvictionCounters();
                INDArray out = runWorkload(dsp -> dsp.setArtifactPolicy(true, null, bundle.toString()));
                assertTrue(env.moduleResidencyCompileCount() > 0,
                        "the export run must compile its Triton kernels; " + counters(env));
                Set<String> bundleKeys = keys(bundle);
                assertFalse(bundleKeys.isEmpty(), "the export run must publish its kernels into " + bundle);
                assertEquals(keys(dir), bundleKeys,
                        "the bundle holds exactly the kernels the run compiled (each also stored in the tier)");
                for (Path m : listFiles(bundle, ".meta")) {
                    Map<String, String> fields = readMeta(m);
                    byte[] payload = Files.readAllBytes(payloadOf(m));
                    assertTrue(fields.getOrDefault("loweringAbi", "").matches("[0-9a-f]{64}"),
                            "a bundle entry records the Triton lowering ABI: " + m);
                    assertEquals(fnv1a64Hex(payload), fields.get("payloadFnv64"),
                            "a bundle entry records the FNV-1a64 of its payload: " + m);
                    assertEquals(String.valueOf(payload.length), fields.get("binaryBytes"),
                            "a bundle entry records its binary length: " + m);
                    assertTrue(fields.containsKey("threadsPerWarp"), "a bundle entry records its subgroup width: " + m);
                }

                // A second plan in this JVM is served the resident modules: nothing compiles or loads, and the
                // export still publishes the exact binaries behind its kernels.
                Path resident = dir.resolve(RESIDENT_BUNDLE_DIR);
                long compiles = env.moduleResidencyCompileCount();
                long sharedHits = env.moduleResidencySharedHitCount();
                INDArray again = runWorkload(dsp -> dsp.setArtifactPolicy(true, null, resident.toString()));
                assertEquals(compiles, env.moduleResidencyCompileCount(),
                        "the second plan must be served the resident modules; " + counters(env));
                assertTrue(env.moduleResidencySharedHitCount() > sharedHits,
                        "the second plan's kernels must be shared-module hits; " + counters(env));
                assertEquals(bundleKeys, keys(resident), "a resident module is exported like a compiled one");
                for (String key : bundleKeys) {
                    assertArrayEquals(Files.readAllBytes(bundle.resolve(key + ".ptx")),
                            Files.readAllBytes(resident.resolve(key + ".ptx")),
                            "the resident export is the compiled binary byte for byte: " + key);
                }
                assertArrayEquals(out.data().asFloat(), again.data().asFloat(),
                        "both plans run the same kernels");
                Nd4j.saveBinary(out, dir.resolve(EXPECTED_OUTPUT).toFile());
                log.info("bundle-export: compiles={} bundleEntries={}", compiles, bundleKeys.size());
                break;
            }
            case "bundle-only": {
                Path bundle = dir.resolve(BUNDLE_DIR);
                Set<String> bundleKeys = keys(bundle);
                assertFalse(bundleKeys.isEmpty(), "bundle-only phase requires the bundle-export phase's " + bundle);
                File expectedFile = dir.resolve(EXPECTED_OUTPUT).toFile();
                assertTrue(expectedFile.isFile(), "bundle-only phase requires the bundle-export phase's saved output");
                INDArray expected = Nd4j.readBinary(expectedFile);
                // Only the bundle may serve: the tier's own copies are deleted.
                for (Path p : listFiles(dir, "")) Files.delete(p);

                env.clearModuleResidencyEvictionCounters();
                INDArray out = runWorkload(dsp -> dsp.setArtifactPolicy(false, bundle.toString(), null));
                assertEquals(0L, env.moduleResidencyCompileCount(),
                        "bundle-only must never compile; " + counters(env));
                assertTrue(env.moduleResidencyDiskLoadCount() > 0,
                        "with an empty tier every kernel must load from the bundle; " + counters(env));
                assertTrue(listFiles(dir, "").isEmpty(), "a bundle load is not re-stored into the tier");
                assertEquals(bundleKeys, keys(bundle), "the bundle is read-only");
                assertArrayEquals(expected.data().asFloat(), out.data().asFloat(),
                        "a bundle kernel is the export run's binary, so its output is bit-identical");
                log.info("bundle-only: compiles=0 diskLoads={} bundleEntries={}", env.moduleResidencyDiskLoadCount(),
                        bundleKeys.size());
                break;
            }
            case "bundle-missing": {
                for (Path p : listFiles(dir, "")) Files.delete(p);
                Path empty = dir.resolve(EMPTY_BUNDLE_DIR);
                Files.createDirectories(empty);
                assertTrue(keys(empty).isEmpty(), "bundle-missing needs an empty bundle: " + empty);

                env.clearModuleResidencyEvictionCounters();
                Throwable failure = null;
                try {
                    runWorkload(dsp -> dsp.setArtifactPolicy(false, empty.toString(), null));
                } catch (Throwable t) {
                    failure = t;
                }
                if (failure == null) {
                    fail("bundle-only over an empty bundle must fail the Triton compile, not run; " + counters(env));
                }
                StringBuilder chain = new StringBuilder();
                for (Throwable t = failure; t != null; t = t.getCause()) chain.append(t).append(" | ");
                assertTrue(chain.toString().contains("bundle-only"),
                        "the failure must name the bundle-only policy: " + chain);
                assertEquals(0L, env.moduleResidencyCompileCount(),
                        "bundle-only must never compile; " + counters(env));
                assertTrue(listFiles(dir, "").isEmpty(), "nothing is stored into the tier");
                log.info("bundle-missing: failed as required: {}", chain);
                break;
            }
            default:
                throw new IllegalArgumentException("unknown phase: " + phase);
        }
    }

    /**
     * A pure elementwise graph run through DSP: with no matmul to absorb it, the chain compiles to
     * standalone ELEMENTWISE Triton kernels. Seeded, so both phases build identical weights and inputs.
     */
    private static INDArray runWorkload() {
        return runWorkload(null);
    }

    /**
     * {@link #runWorkload()} with {@code policy} set on the plan's executor after an explicit compile, so the
     * executor hands it to each native plan before that plan's first execute (the setters' contract).
     */
    private static INDArray runWorkload(Consumer<DspHandle> policy) {
        Nd4j.getRandom().setSeed(SEED);
        SameDiff sd = SameDiff.create();
        try {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, ROWS, COLS);
            SDVariable b = sd.var("b", Nd4j.randn(DataType.FLOAT, ROWS, COLS).muli(0.1));
            SDVariable y0 = x.add(b);
            SDVariable y1 = y0.mul(y0);
            SDVariable y2 = sd.math.tanh(y1);
            SDVariable y3 = sd.nn.sigmoid(y2);
            SDVariable y4 = y3.add(x);
            SDVariable y5 = y4.mul(b);
            sd.math.abs("y", sd.math.neg(y5));
            sd.setOutputs("y");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            if (policy != null) {
                sd.compileNativeDynamicShapePlan("y");
                policy.accept(sd.dsp());
            }
            Map<String, INDArray> in = new LinkedHashMap<>();
            in.put("x", Nd4j.randn(DataType.FLOAT, ROWS, COLS).muli(0.5));
            INDArray last = null;
            for (int i = 0; i < RUNS; i++) {
                if (last != null) last.close();
                last = sd.output(in, "y").get("y").dup();
            }
            Nd4j.getExecutioner().commit();
            return last;
        } finally {
            sd.close();
        }
    }

    private static String counters(Environment env) {
        return "compiles=" + env.moduleResidencyCompileCount()
                + " diskLoads=" + env.moduleResidencyDiskLoadCount()
                + " sharedHits=" + env.moduleResidencySharedHitCount();
    }

    /** staleByReason maps a reason to {entries, bytes}. */
    private static long loweringAbiStaleBytes(DiskCaches.Tier tier) {
        long[] reason = tier.getStaleByReason().get("lowering-abi");
        return reason == null ? 0L : reason[1];
    }

    private static DiskCaches.Tier tier(List<DiskCaches.Tier> tiers, String name) {
        return tiers.stream().filter(t -> t.getName().equals(name)).findFirst()
                .orElseThrow(() -> new AssertionError("report has no tier " + name + ": "
                        + tiers.stream().map(DiskCaches.Tier::getName).collect(Collectors.toList())));
    }

    private static Map<String, String> readMeta(Path meta) throws Exception {
        Map<String, String> fields = new LinkedHashMap<>();
        for (String line : Files.readAllLines(meta, StandardCharsets.UTF_8)) {
            int eq = line.indexOf('=');
            if (eq > 0) fields.put(line.substring(0, eq), line.substring(eq + 1));
        }
        return fields;
    }

    /** The payload (.ptx) beside an entry's .meta. */
    /** A planted entry (payload + .meta) whose files were last written at {@code mtimeMillis}. Returns the payload. */
    private static Path plant(Path dir, String key, byte[] payload, long mtimeMillis) throws Exception {
        Path ptx = dir.resolve(key + ".ptx");
        Path meta = dir.resolve(key + ".meta");
        Files.write(ptx, payload);
        Files.writeString(meta, "cacheAbi=planted-by-TritonDiskCacheTest\n", StandardCharsets.UTF_8);
        FileTime time = FileTime.fromMillis(mtimeMillis);
        Files.setLastModifiedTime(ptx, time);
        Files.setLastModifiedTime(meta, time);
        return ptx;
    }

    private static Path payloadOf(Path meta) {
        String name = meta.getFileName().toString();
        return meta.resolveSibling(name.substring(0, name.length() - ".meta".length()) + ".ptx");
    }

    /** Entries whose payload is still the planted one. */
    private static long countBad(List<Path> metaFiles, byte[] bad) throws Exception {
        long n = 0;
        for (Path m : metaFiles) {
            Path p = payloadOf(m);
            if (Files.isRegularFile(p) && java.util.Arrays.equals(bad, Files.readAllBytes(p))) n++;
        }
        return n;
    }

    /** KernelArtifactStore's payloadFnv64: FNV-1a 64 over the bytes, 16 lowercase hex digits. */
    private static String fnv1a64Hex(byte[] bytes) {
        long hash = 0xcbf29ce484222325L;
        for (byte b : bytes) {
            hash ^= (b & 0xff);
            hash *= 0x100000001b3L;
        }
        return String.format("%016x", hash);
    }

    /** The entry keys (ttir_&lt;hash&gt;) with a .meta in {@code dir}. */
    private static Set<String> keys(Path dir) throws Exception {
        Set<String> keys = new TreeSet<>();
        for (Path m : listFiles(dir, ".meta")) {
            String name = m.getFileName().toString();
            keys.add(name.substring(0, name.length() - ".meta".length()));
        }
        return keys;
    }

    private static List<Path> listFiles(Path dir, String suffix) throws Exception {
        if (!Files.isDirectory(dir)) return List.of();
        try (Stream<Path> files = Files.list(dir)) {
            return files.filter(p -> {
                String name = p.getFileName().toString();
                return name.startsWith("ttir_") && name.endsWith(suffix);
            }).sorted().collect(Collectors.toList());
        }
    }
}
