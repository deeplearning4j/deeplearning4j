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
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.DiskCaches;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.attribute.FileTime;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0175 / ADR-0191 phase 2: the NVRTC lane's CUBINs persist across JVMs in the shared
 * KernelArtifactStore, under the replay cache root
 * ({@code <root>/jit/nvrtc/jit_<sha256>.cubin} + {@code .meta} + {@code .src}), content-addressed by
 * compiler version, target arch, options and the full generated source. The directory names no
 * device, so an entry serves every device of the same arch.
 *
 * <h3>Cross-JVM phase harness</h3>
 * One phase per JVM, sharing a fixed cache root wired through
 * {@code -Dnd4j.dsp.replayCacheDir} (-> {@code ND4J_REPLAY_CACHE_DIR}):
 * <pre>
 *   DIR=/tmp/nvrtc-artifact-cache-phases; rm -rf $DIR
 *   for PHASE in cold warm corrupt warm; do
 *     cd platform-tests && mvn test -Dbackend.artifactId=nd4j-cuda-12.9 \
 *       -Dtest=NvrtcArtifactDiskCacheTest -Dnvrtc.cache.test.phase=$PHASE \
 *       -Dnd4j.dsp.replayCacheDir=$DIR 2>&1 | tee /tmp/nvrtc-cache-$PHASE.log
 *   done
 * </pre>
 * <ul>
 *   <li>{@code cold}: no entry exists; the run compiles, stores at least one complete entry
 *       (payload, .meta, .src), writes no retired {@code .jitc} file, the {@code jit_nvrtc}
 *       inventory tier reports every entry live, and output matches eager.</li>
 *   <li>{@code warm}: every kernel is served from disk (a hit, no miss); no file is created
 *       or rewritten; output matches eager.</li>
 *   <li>{@code corrupt}: the last byte of every CUBIN is flipped; the store's payload digest
 *       (payloadFnv64) rejects each one, the kernel recompiles, the entry is rewritten and output matches eager.
 *       A following {@code warm} proves the healed entries hit.</li>
 * </ul>
 * Without {@code -Dnvrtc.cache.test.phase} the test is skipped.
 */
class NvrtcArtifactDiskCacheTest {

    private static final int ROWS = 4;
    private static final int COLS = 250;
    private static final int ITERATIONS = 3;
    private static final String ENGINE = "nvrtc";
    private static final String TIER = "jit_" + ENGINE;
    private static final String ENTRY_PREFIX = "jit_";
    private static final String PAYLOAD_SUFFIX = ".cubin";
    private static final String META_SUFFIX = ".meta";
    private static final String IDENTITY_SUFFIX = ".src";
    private static final String RETIRED_SUFFIX = ".jitc";

    @Test
    @DisplayName("Cross-JVM phases: cold store / warm hit / corrupt reject+heal")
    void nvrtcArtifactsPersistAcrossJvms() throws IOException {
        String phase = System.getProperty("nvrtc.cache.test.phase", "");
        assumeTrue(!phase.isEmpty(),
                "phase-driven cross-JVM test: run with -Dnvrtc.cache.test.phase=cold|warm|corrupt "
                        + "and -Dnd4j.dsp.replayCacheDir=<dir>");
        assumeTrue(Nd4j.backends().isCudaAvailable(), "Requires the CUDA NVRTC JIT backend");

        String configuredRoot = System.getProperty("nd4j.dsp.replayCacheDir", "");
        assertFalse(configuredRoot.isEmpty(), "-Dnd4j.dsp.replayCacheDir is required for phase runs");
        Path root = Paths.get(NativeOpsHolder.getInstance().getDeviceNativeOps().getReplayCacheDir());
        assertEquals(Paths.get(configuredRoot).toAbsolutePath().normalize(), root.toAbsolutePath().normalize(),
                "ND4J_REPLAY_CACHE_DIR did not reach the native replay cache root");
        Path engineDir = root.resolve("jit").resolve(ENGINE);

        Map<Path, FileTime> before = files(engineDir);
        Map<Path, byte[]> corrupted = new HashMap<>();
        switch (phase) {
            case "cold":
                assertTrue(before.isEmpty(), "cold phase requires no NVRTC entries under " + engineDir + ": "
                        + before.keySet());
                break;
            case "warm":
                assertFalse(payloads(before).isEmpty(), "warm phase requires a populated " + engineDir);
                break;
            case "corrupt":
                assertFalse(payloads(before).isEmpty(), "corrupt phase requires a populated " + engineDir);
                for (Path payload : payloads(before)) {
                    byte[] bytes = Files.readAllBytes(payload);
                    assertTrue(bytes.length > 0, "empty CUBIN: " + payload);
                    bytes[bytes.length - 1] ^= (byte) 0x5A;
                    Files.write(payload, bytes);
                    corrupted.put(payload, bytes);
                }
                break;
            default:
                throw new IllegalArgumentException("Unknown phase: " + phase);
        }

        String diagnostics = runNvrtcAndCompareToEager();
        // The JIT disk store's lookups (ArtifactCacheWitness.h ARTIFACT_CACHE, tier=disk); a rejected entry is a MISS
        // naming why (reason=).
        final Pattern diskHit = Pattern.compile("ARTIFACT_CACHE engine=nvrtc seg\\[-?\\d+--?\\d+\\] HIT tier=disk");
        final Pattern diskMiss = Pattern.compile("ARTIFACT_CACHE engine=nvrtc seg\\[-?\\d+--?\\d+\\] MISS tier=disk");
        final Pattern payloadDigestReject = Pattern.compile(
                "ARTIFACT_CACHE engine=nvrtc seg\\[-?\\d+--?\\d+\\] MISS tier=disk [^\"\\n]*reason=payload-digest");
        Map<Path, FileTime> after = files(engineDir);

        switch (phase) {
            case "cold":
                List<Path> stored = payloads(after);
                assertFalse(stored.isEmpty(), "the NVRTC lane stored no artifact under " + engineDir);
                assertTrue(diagnostics.contains("JIT_ARTIFACT_CACHE store engine=nvrtc"), "no store diagnostic");
                for (Path payload : stored) {
                    String base = payload.getFileName().toString();
                    base = base.substring(0, base.length() - PAYLOAD_SUFFIX.length());
                    assertTrue(after.containsKey(engineDir.resolve(base + META_SUFFIX)), "no .meta for " + payload);
                    assertTrue(after.containsKey(engineDir.resolve(base + IDENTITY_SUFFIX)), "no .src for " + payload);
                }
                assertTrue(retiredEntries(root).isEmpty(), "a retired .jitc entry was written: " + retiredEntries(root));
                DiskCaches.Tier tier = tier(DiskCaches.report(-1), TIER);
                assertEquals(stored.size(), tier.getEntries(), "inventory tier " + TIER + " entry count");
                assertEquals(0L, tier.getStaleEntries(), "inventory judged a fresh NVRTC entry stale: "
                        + tier.getStaleByReason().keySet());
                break;
            case "warm":
                assertEquals(before, after, "a warm run created or rewrote NVRTC entries");
                assertTrue(diskHit.matcher(diagnostics).find(), "no hit diagnostic");
                assertFalse(diskMiss.matcher(diagnostics).find(),
                        "a warm run missed an NVRTC entry (non-deterministic source or identity?)");
                break;
            case "corrupt":
                assertEquals(before.keySet(), after.keySet(), "healing changed the entry set");
                // The shared KernelArtifactStore records every payload's FNV-1a64 (payloadFnv64) and checks it
                // first, so a corrupted payload written by this build is a store miss (reason=payload-digest)
                // before JitArtifactDiskCache's own SHA-256 (reason=artifact_digest) sees it; that engine check
                // still guards entries that predate payloadFnv64.
                assertTrue(payloadDigestReject.matcher(diagnostics).find(),
                        "corrupted CUBIN was not rejected by the store's payload digest");
                assertFalse(diskHit.matcher(diagnostics).find(), "a corrupted CUBIN was served");
                for (Map.Entry<Path, byte[]> entry : corrupted.entrySet()) {
                    assertFalse(Arrays.equals(entry.getValue(), Files.readAllBytes(entry.getKey())),
                            "corrupted entry was not rewritten: " + entry.getKey());
                }
                break;
            default:
                break;
        }
    }

    private static String runNvrtcAndCompareToEager() {
        List<INDArray> xs = new ArrayList<>();
        List<INDArray> ys = new ArrayList<>();
        for (int iteration = 0; iteration < ITERATIONS; iteration++) {
            xs.add(operand(iteration, 0));
            ys.add(operand(iteration, 1));
        }
        List<INDArray> expected = new ArrayList<>();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            buildGraph(reference);
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                expected.add(reference.output(inputs(xs.get(iteration), ys.get(iteration)), "out").get("out").dup());
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }

        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            DspDiagnostics.setCategories(DspDiagnostics.COMPILE | DspDiagnostics.JIT);
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);
            buildGraph(sd);
            sd.setGraphExecutionMode(GraphExecutionMode.NVRTC_JIT);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                INDArray actual = sd.output(inputs(xs.get(iteration), ys.get(iteration)), "out").get("out");
                KernelCatalogComparison.assertBitExact("iteration " + iteration + ": NVRTC output differs from eager", expected.get(iteration), actual);
            }
            return DspDiagnostics.getJsonReport();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static void buildGraph(SameDiff sd) {
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, ROWS, COLS);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, ROWS, COLS);
        sd.math.exp(x.mul(0.5)).add(y).mul(2.0).rename("out");
        sd.setOutputs("out");
    }

    private static Map<String, INDArray> inputs(INDArray x, INDArray y) {
        Map<String, INDArray> placeholders = new HashMap<>();
        placeholders.put("x", x);
        placeholders.put("y", y);
        return placeholders;
    }

    private static INDArray operand(int iteration, int operand) {
        float[] data = new float[ROWS * COLS];
        for (int i = 0; i < data.length; i++) {
            data[i] = (float) Math.sin(0.37 * i + 1.3 * iteration + 2.1 * operand) * 3.0f;
        }
        return Nd4j.createFromArray(data).reshape(ROWS, COLS);
    }

    /** Every file of an NVRTC entry (payload, .meta, .src) in {@code engineDir} with its modification time. */
    private static Map<Path, FileTime> files(Path engineDir) {
        Map<Path, FileTime> out = new TreeMap<>();
        if (!Files.isDirectory(engineDir)) return out;
        try (Stream<Path> list = Files.list(engineDir)) {
            List<Path> entryFiles = list.filter(Files::isRegularFile)
                    .filter(p -> p.getFileName().toString().startsWith(ENTRY_PREFIX))
                    .filter(p -> !p.getFileName().toString().contains(".tmp."))
                    .collect(Collectors.toList());
            for (Path file : entryFiles) out.put(file, Files.getLastModifiedTime(file));
            return out;
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static List<Path> payloads(Map<Path, FileTime> files) {
        return files.keySet().stream()
                .filter(p -> p.getFileName().toString().endsWith(PAYLOAD_SUFFIX))
                .collect(Collectors.toList());
    }

    /** Every file of the retired v1 layout ({@code <device>/artifacts/nvrtc/<sha256>.jitc}) under {@code root}. */
    private static List<Path> retiredEntries(Path root) {
        if (!Files.isDirectory(root)) return new ArrayList<>();
        try (Stream<Path> walk = Files.walk(root)) {
            return walk.filter(Files::isRegularFile)
                    .filter(p -> p.getFileName().toString().endsWith(RETIRED_SUFFIX))
                    .collect(Collectors.toList());
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static DiskCaches.Tier tier(List<DiskCaches.Tier> tiers, String name) {
        return tiers.stream().filter(t -> t.getName().equals(name)).findFirst()
                .orElseThrow(() -> new AssertionError("report has no tier " + name + ": "
                        + tiers.stream().map(DiskCaches.Tier::getName).collect(Collectors.toList())));
    }
}
