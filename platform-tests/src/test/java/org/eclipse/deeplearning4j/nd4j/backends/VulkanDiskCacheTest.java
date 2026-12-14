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
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.DiskCaches;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.attribute.FileTime;
import java.security.MessageDigest;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR 0115 — Vulkan SPIR-V + pipeline disk cache tests.
 *
 * Tier 1: MLIR→SPIR-V lowering results persisted as spv_<16hex>.spv + .meta
 * (VulkanSpirvDiskCache, mirrors the Triton kernel disk cache).
 * Tier 2: the driver's compiled pipeline persisted per pipeline and physical
 * device as <key>.<deviceTag>.vkpc (VulkanPipelineCache::createComputePipeline),
 * so a fresh process skips the driver's SPIR-V -> ISA compile without relying
 * on any driver-private shader cache. Both Tier 1 and Tier 2 obey the shared
 * {@code KernelArtifactStore} LRU budget ({@code dspKernelArtifactCacheMaxBytes} /
 * {@code ND4J_KERNEL_ARTIFACT_CACHE_MAX_BYTES}) and hit-recency refresh rules,
 * matching Triton, and are reported and purged through {@link DiskCaches}.
 *
 * Cache behavior is observed through the VulkanConfig counters surfaced on
 * {@link Environment} (native sd_printf output cannot be intercepted from
 * Java — the TritonConfig residency-warn-counter pattern).
 *
 * <h3>Cross-JVM phase harness</h3>
 * The product contract is cross-process reuse, and the in-process eager
 * pipeline cache (device-context lifetime) legitimately shields the disk
 * tiers within one JVM. {@link #testDiskCachePhase()} therefore runs one
 * phase per JVM, sharing a fixed directory wired through the surefire
 * env-var mapping (which this also validates):
 *
 * <pre>
 *   DIR=/tmp/vk-disk-cache-phases; rm -rf $DIR
 *   for PHASE in cold warm rebuild corrupt bypass binarymismatch oraclemismatch catalogmismatch; do
 *     EXTRA=""; [ "$PHASE" = bypass ] && EXTRA="-Dnd4j.environment.vulkanAlwaysCompile=true"
 *     mvn test -Ptest-vulkan -Dtest=VulkanDiskCacheTest#testDiskCachePhase* \
 *       -Dvulkan.cache.test.phase=$PHASE -Dvulkan.cache.test.dir=$DIR \
 *       -Dnd4j.environment.vulkanSpirvCacheDir=$DIR/spirv \
 *       -Dnd4j.environment.vulkanPipelineCacheDir=$DIR/pipe $EXTRA
 *   done
 * </pre>
 *
 * Without {@code -Dvulkan.cache.test.phase} the phase test is skipped, so a
 * plain suite run stays green.
 *
 * <p>{@link #testDspReplayPathPopulatesCache()} exercises the DSP
 * VULKAN_REPLAY path; replay handles share the device-wide pipeline cache, so
 * it invalidates the in-memory entries before each workload to observe true
 * in-JVM disk stores and hits. Its placeholders reach the replayed segments
 * through the plan-owned Vulkan input staging (device-to-device copies into
 * stable buffers, as on CUDA).</p>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan SPIR-V + pipeline disk cache (ADR 0115)")
public class VulkanDiskCacheTest {

    private static final int SPIRV_MAGIC = 0x07230203;

    private static boolean vulkanBackend = false;
    private static NativeOps nativeOps;
    private static boolean vulkanDevicePresent = false;
    private static int selectedDeviceId = -1;
    private static boolean mlirEnabled = false;

    @BeforeAll
    static void setup() {
        vulkanBackend = Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
        if (!vulkanBackend) {
            log.warn("VulkanDiskCacheTest: the active backend is not Vulkan — run with -Ptest-vulkan");
            return;
        }
        nativeOps = Nd4j.getNativeOps();
        int count = nativeOps.getAvailableDevices();
        vulkanDevicePresent = count > 0;
        log.info("Vulkan device count: {}", count);
        if (vulkanDevicePresent) {
            VulkanTestDevices.Selection selection = VulkanTestDevices.select(nativeOps);
            selectedDeviceId = selection.deviceId();
            log.info("VulkanDiskCacheTest selected {}", selection);
        }
        mlirEnabled = Nd4j.getEnvironment().isMlirEnabled();
        log.info("Vulkan MLIR enabled: {}", mlirEnabled);
    }

    private static void requireVulkanDevice() {
        assumeTrue(vulkanBackend, "Needs the Vulkan backend — run with -Ptest-vulkan");
        assumeTrue(vulkanDevicePresent,
                "getAvailableDevices()==0 — no Vulkan device present; lavapipe not installed?");
    }

    private static void requireVulkanMlir() {
        requireVulkanDevice();
        assumeTrue(mlirEnabled,
                "HAVE_MLIR=0 in this chip build — no SPIR-V JIT, nothing to disk-cache. Skipping.");
        assertEquals(1, nativeOps.setDevice(selectedDeviceId),
                () -> "setDevice(" + selectedDeviceId + ") must succeed: " + nativeOps.lastErrorMessage());
    }

    // ── workloads ────────────────────────────────────────────────────────────

    /**
     * Eager-path workload: zeros + assign compile real SPIR-V kernels through
     * the device-context VulkanPipelineCache (proven independent of the DSP
     * staging frontier). Deterministic → identical MLIR → identical Tier-1
     * keys across JVMs.
     */
    private static void eagerWorkload() {
        float[] data = new float[16 * 16];
        for (int i = 0; i < data.length; i++) {
            data[i] = ((i % 13) - 6) * 0.11f;
        }
        INDArray x = Nd4j.zeros(DataType.FLOAT, 16, 16);
        x.assign(Nd4j.create(data, new long[]{16, 16}));
        Nd4j.getExecutioner().commit();

        INDArray y = Nd4j.zeros(DataType.FLOAT, 4, 64);
        float[] data2 = new float[4 * 64];
        for (int i = 0; i < data2.length; i++) {
            data2[i] = ((i % 7) - 3) * 0.17f;
        }
        y.assign(Nd4j.create(data2, new long[]{4, 64}));
        Nd4j.getExecutioner().commit();

        // A row softmax: its NORM stage folds in softmaxRowBlock's order, and the emitter resolves that block
        // (dispatchFoldOrder -> nativeNormOrder -> resolveReduceBlock) inside the lowering pass, reading the
        // BLOCK_SIZE_SOFTMAX tier override through the environmentVariable emission oracle
        // (kernelspec/RuntimeOracles.h). Its entry therefore records a non-empty oracle tape. A plain sum does
        // not: reduceKernelBlock's tiers name no override, so its lowering reads no outside fact.
        INDArray probabilities = Transforms.softmax(x, true);
        Nd4j.getExecutioner().commit();
        assertEquals(256, probabilities.length(), "softmax length");
    }

    /** The emission-oracle tape of one .meta, split into tokens: the tape version ("eot5",
     *  RuntimeOracleTape.cpp's kTapeVersion), the record count, then each record's oracle, query and answer. */
    private static String[] oracleTokens(Map<String, String> fields, Path meta) {
        String tape = fields.get("emissionOracles");
        assertTrue(tape != null && tape.startsWith("eot5 "),
                "every entry records the emission-oracle tape its lowering read (ADR-0192): " + meta);
        String[] tokens = tape.split(" ");
        assertEquals(2 + 3 * Integer.parseInt(tokens[1]), tokens.length, "tape record count of " + meta);
        return tokens;
    }

    /** DSP VULKAN_REPLAY workload — the T3.1 placeholder-only matmul chain. */
    private float[] dspReplayWorkload() {
        SameDiff sd = SameDiff.create();
        try {
            SDVariable a = sd.placeHolder("a", DataType.FLOAT, 4, 8);
            SDVariable b = sd.placeHolder("b", DataType.FLOAT, 8, 4);
            SDVariable c = sd.placeHolder("c", DataType.FLOAT, 4, 2);
            SDVariable first = sd.mmul("first", a, b);
            sd.mmul("out", first, c);

            sd.getSessions().clear();
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);

            float[] bData = new float[8 * 4];
            for (int i = 0; i < 4; i++) {
                bData[i * 4 + i] = 1.0f;
            }
            float[] cData = {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f};

            INDArray aInput = Nd4j.zeros(DataType.FLOAT, 4, 8);
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("a", aInput);
            inputs.put("b", Nd4j.create(bData, new long[]{8, 4}));
            inputs.put("c", Nd4j.create(cData, new long[]{4, 2}));

            float[] last = null;
            for (int step = 0; step < 24; step++) {
                float[] aData = new float[4 * 8];
                for (int i = 0; i < aData.length; i++) {
                    aData[i] = step + i * 0.125f;
                }
                aInput.assign(Nd4j.create(aData, new long[]{4, 8}));
                INDArray actual = sd.output(inputs, "out").get("out");
                last = actual.toFloatVector();
            }
            return last;
        } finally {
            sd.close();
        }
    }

    // ── file helpers ─────────────────────────────────────────────────────────

    private static List<Path> listFiles(Path dir, String suffix) throws IOException {
        if (!Files.isDirectory(dir)) return List.of();
        try (Stream<Path> stream = Files.list(dir)) {
            return stream.filter(p -> p.getFileName().toString().endsWith(suffix))
                    .sorted().collect(Collectors.toList());
        }
    }

    private static long readLeLong(Path file, int offset) throws IOException {
        try (RandomAccessFile raf = new RandomAccessFile(file.toFile(), "r")) {
            raf.seek(offset);
            byte[] buf = new byte[8];
            raf.readFully(buf);
            return ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN).getLong();
        }
    }

    private static void writeLeLong(Path file, int offset, long value) throws IOException {
        try (RandomAccessFile raf = new RandomAccessFile(file.toFile(), "rw")) {
            raf.seek(offset);
            raf.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(value).array());
        }
    }

    /**
     * A Tier-2 binary: "SDVKPC01" (raw) or "SDVKPC02" (shared device-base delta),
     * uint64 pipeline-input hash, uint32 op-name length, the op name, uint64
     * full driver-data length, then either the driver's VkPipelineCache data
     * directly (SDVKPC01) or the delta header plus prefix/suffix slices whose
     * prefix starts with the 32-byte VK_PIPELINE_CACHE_HEADER_VERSION_ONE header
     * (SDVKPC02).
     */
    private static void assertWellFormedBinary(Path binary) throws IOException {
        byte[] bytes = Files.readAllBytes(binary);
        assertTrue(bytes.length > 20, "binary too short: " + binary);
        String magic = new String(bytes, 0, 8, StandardCharsets.US_ASCII);
        assertTrue("SDVKPC01".equals(magic) || "SDVKPC02".equals(magic),
                "magic of " + binary + " was " + magic);
        ByteBuffer buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        int opBytes = buf.getInt(16);
        assertTrue(opBytes > 0 && 20 + opBytes + 8 <= bytes.length, "op name of " + binary);
        int afterOp = 20 + opBytes;
        long driverBytes = buf.getLong(afterOp);
        assertTrue(driverBytes >= 32, "driver data needs the 32-byte header: " + binary);
        if ("SDVKPC01".equals(magic)) {
            int driverAt = afterOp + 8;
            assertEquals(bytes.length - driverAt, driverBytes, "driver-data length of " + binary);
            assertEquals(1, buf.getInt(driverAt + 4), "VK_PIPELINE_CACHE_HEADER_VERSION_ONE expected in " + binary);
        } else {
            int payloadAt = afterOp + 48;
            assertTrue(payloadAt <= bytes.length, "SDVKPC02 header truncated: " + binary);
            long baseLength = buf.getLong(afterOp + 24);
            long prefixBytes = buf.getLong(afterOp + 32);
            long suffixBytes = buf.getLong(afterOp + 40);
            assertEquals(driverBytes, prefixBytes + baseLength + suffixBytes,
                    "SDVKPC02 reconstructed driver-data length of " + binary);
            assertEquals(bytes.length - payloadAt, prefixBytes + suffixBytes,
                    "SDVKPC02 stored payload length of " + binary);
            assertTrue(prefixBytes >= 32, "SDVKPC02 prefix needs the 32-byte header: " + binary);
            assertEquals(1, buf.getInt(payloadAt + 4), "VK_PIPELINE_CACHE_HEADER_VERSION_ONE expected in " + binary);
        }
    }

    private static int readLeInt(Path file, int offset) throws IOException {
        try (RandomAccessFile raf = new RandomAccessFile(file.toFile(), "r")) {
            raf.seek(offset);
            byte[] buf = new byte[4];
            raf.readFully(buf);
            return ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN).getInt();
        }
    }

    private static void corruptMagic(Path spv) throws IOException {
        try (RandomAccessFile raf = new RandomAccessFile(spv.toFile(), "rw")) {
            raf.seek(0);
            raf.writeInt(0xDEADBEEF);
        }
    }

    // ══════════════════════════════════════════════════════════════════════════

    @Test
    @DisplayName("Environment setters round-trip through the native VulkanConfig")
    void testConfigRoundTrip() {
        requireVulkanDevice();
        Environment env = Nd4j.getEnvironment();

        String prevDir = env.vulkanSpirvCacheDir();
        boolean prevEnabled = env.vulkanSpirvCacheEnabled();
        String prevPipeDir = env.vulkanPipelineCacheDir();
        boolean prevPipeEnabled = env.vulkanPipelineCacheEnabled();
        try {
            env.setVulkanSpirvCacheDir("/tmp/vk-roundtrip-test");
            assertEquals("/tmp/vk-roundtrip-test", env.vulkanSpirvCacheDir(),
                    "spirvCacheDir must round-trip through the native VulkanConfig — "
                            + "if this returns the interface default, the backend Environment "
                            + "is not delegating (bindings not regenerated?)");
            env.setVulkanSpirvCacheEnabled(false);
            assertFalse(env.vulkanSpirvCacheEnabled(), "enabled flag must round-trip");
            env.setVulkanPipelineCacheDir("/tmp/vk-roundtrip-pipe");
            assertEquals("/tmp/vk-roundtrip-pipe", env.vulkanPipelineCacheDir(), "pipelineCacheDir must round-trip");
            env.setVulkanPipelineCacheEnabled(!prevPipeEnabled);
            assertEquals(!prevPipeEnabled, env.vulkanPipelineCacheEnabled(), "pipeline-binary flag must round-trip");
        } finally {
            env.setVulkanSpirvCacheDir(prevDir);
            env.setVulkanSpirvCacheEnabled(prevEnabled);
            env.setVulkanPipelineCacheDir(prevPipeDir);
            env.setVulkanPipelineCacheEnabled(prevPipeEnabled);
        }
    }

    /**
     * One phase per JVM (see class doc for the runner loop):
     * cold    — empty dir: misses, then stores; .spv/.meta pairs with valid magic.
     * warm    — fresh JVM, same dir: Tier-1 disk hits, zero stores; every
     *           pipeline is created from the Tier-2 binary the cold JVM wrote
     *           (binary loads, zero binary writes: the driver compiled nothing).
     * rebuild — every .meta records a foreign nativeBuildInfoHash beforehand:
     *           still disk hits and zero stores (a rebuild that changed no
     *           lowering input never orphans the cache).
     * corrupt — all .spv magics flipped beforehand: misses, JIT fallback,
     *           entries re-stored and healed.
     * bypass  — ND4J_VULKAN_ALWAYS_COMPILE=true (via the property→env-var
     *           wiring): no reads, no writes, counters stay zero.
     * binarymismatch — every .vkpc's recorded pipeline-input hash is altered
     *           beforehand: no binary seeds a pipeline, the driver compiles,
     *           and every binary is rewritten with its true input hash.
     * oraclemismatch — every recorded emission-oracle answer is altered
     *           beforehand (ADR-0192 section 4): those entries miss, are
     *           re-lowered and re-stored with the true answers.
     * catalogmismatch — every .meta records another catalog-initialisation
     *           digest: nothing is served, every entry is re-stored with this
     *           process's digest.
     */
    @Test
    @DisplayName("Cross-JVM phases: cold store / warm hit / corruption heal / alwaysCompile bypass / binary mismatch")
    void testDiskCachePhase() throws Exception {
        String phase = System.getProperty("vulkan.cache.test.phase", "");
        assumeTrue(!phase.isEmpty(),
                "phase-driven cross-JVM test — run with -Dvulkan.cache.test.phase="
                        + "cold|warm|rebuild|corrupt|bypass|binarymismatch|oraclemismatch|catalogmismatch "
                        + "and the nd4j.environment.vulkan*Dir properties (see class javadoc)");
        requireVulkanMlir();

        String dirProp = System.getProperty("vulkan.cache.test.dir", "");
        assertFalse(dirProp.isEmpty(), "-Dvulkan.cache.test.dir is required for phase runs");
        Path spirvDir = Paths.get(dirProp, "spirv");
        Path pipeDir = Paths.get(dirProp, "pipe");

        Environment env = Nd4j.getEnvironment();
        // The dirs must have arrived through the surefire env-var wiring so the
        // native config saw them BEFORE the first device context initialized.
        assertEquals(spirvDir.toString(), env.vulkanSpirvCacheDir(),
                "ND4J_VULKAN_SPIRV_CACHE_DIR must reach the native VulkanConfig via the pom env-var wiring");
        assertEquals(pipeDir.toString(), env.vulkanPipelineCacheDir(),
                "ND4J_VULKAN_PIPELINE_CACHE_DIR must reach the native VulkanConfig via the pom env-var wiring");

        switch (phase) {
            case "cold": {
                assertTrue(listFiles(spirvDir, ".spv").isEmpty(),
                        "cold phase requires an empty cache dir — wipe " + dirProp + " first");
                env.clearVulkanCacheCounters();
                eagerWorkload();
                assertTrue(env.vulkanSpirvDiskMisses() > 0, "cold compile must miss first");
                assertTrue(env.vulkanSpirvDiskStores() > 0, "cold compile must store SPIR-V entries");
                List<Path> spvFiles = listFiles(spirvDir, ".spv");
                List<Path> metaFiles = listFiles(spirvDir, ".meta");
                assertFalse(spvFiles.isEmpty(), "spv_<hash>.spv files must exist in " + spirvDir);
                assertEquals(spvFiles.size(), metaFiles.size(), "every .spv needs a .meta sidecar");
                for (Path spv : spvFiles) {
                    assertEquals(SPIRV_MAGIC, readLeInt(spv, 0), "SPIR-V magic in " + spv);
                }
                int oracleRecords = 0;
                for (Path meta : metaFiles) {
                    Map<String, String> fields = readMeta(meta);
                    oracleRecords += Integer.parseInt(oracleTokens(fields, meta)[1]);
                    assertEquals(64, fields.getOrDefault("catalogOracles", "").length(),
                            "every entry records the catalog-oracle digest (ADR-0192): " + meta);
                }
                assertTrue(oracleRecords > 0,
                        "the workload's lowerings must record the outside facts they read (oracle records=0)");
                assertTrue(env.vulkanPipelineBlobSaves() > 0,
                        "every pipeline the driver compiled must persist its Tier-2 binary");
                List<Path> binaries = listFiles(pipeDir, ".vkpc");
                assertFalse(binaries.isEmpty(), "<key>.<deviceTag>.vkpc binaries must exist in " + pipeDir);
                for (Path binary : binaries) assertWellFormedBinary(binary);
                log.info("cold: stores={} files={} binaries={}", env.vulkanSpirvDiskStores(), spvFiles.size(),
                        binaries.size());
                break;
            }
            case "warm": {
                assertFalse(listFiles(spirvDir, ".spv").isEmpty(),
                        "warm phase requires the cold phase to have populated " + spirvDir);
                assertFalse(listFiles(pipeDir, ".vkpc").isEmpty(),
                        "warm phase requires the cold phase's Tier-2 binaries in " + pipeDir);
                env.clearVulkanCacheCounters();
                eagerWorkload();
                assertTrue(env.vulkanSpirvDiskHits() > 0,
                        "fresh JVM with identical kernels must hit the Tier-1 disk cache (hits="
                                + env.vulkanSpirvDiskHits() + ", misses=" + env.vulkanSpirvDiskMisses()
                                + ") — key instability across processes if this fails");
                assertEquals(0, env.vulkanSpirvDiskStores(),
                        "a fully warm run must not re-store entries");
                // Tier 2: each pipeline is created from the binary the cold JVM
                // wrote, and the driver serves it without compiling (a compile
                // adds driver data, which rewrites the binary).
                assertTrue(env.vulkanPipelineBlobLoads() > 0,
                        "pipelines must be created from the persisted Tier-2 binaries (loads="
                                + env.vulkanPipelineBlobLoads() + ")");
                assertEquals(0, env.vulkanPipelineBlobSaves(),
                        "a warm process must not recompile any pipeline in the driver (binary writes="
                                + env.vulkanPipelineBlobSaves() + ")");
                log.info("warm: hits={} binaryLoads={}", env.vulkanSpirvDiskHits(), env.vulkanPipelineBlobLoads());
                break;
            }
            case "rebuild": {
                // Every entry records another native build, as after a rebuild that changed no lowering input:
                // loweringAbi is the content identity of the lowering, so each entry must still be served.
                List<Path> metaFiles = listFiles(spirvDir, ".meta");
                assertFalse(metaFiles.isEmpty(), "rebuild phase requires the cold phase to have populated " + spirvDir);
                for (Path meta : metaFiles) {
                    List<String> lines = Files.readAllLines(meta, StandardCharsets.UTF_8);
                    boolean rewritten = false;
                    for (int i = 0; i < lines.size(); i++) {
                        if (lines.get(i).startsWith("nativeBuildInfoHash=")) {
                            lines.set(i, "nativeBuildInfoHash=00000000deadbeef");
                            rewritten = true;
                        }
                    }
                    assertTrue(rewritten, "every .meta records its nativeBuildInfoHash: " + meta);
                    Files.write(meta, lines, StandardCharsets.UTF_8);
                }
                env.clearVulkanCacheCounters();
                eagerWorkload();
                assertTrue(env.vulkanSpirvDiskHits() > 0,
                        "entries of another native build with the same lowering must hit (hits="
                                + env.vulkanSpirvDiskHits() + ", misses=" + env.vulkanSpirvDiskMisses() + ")");
                assertEquals(0, env.vulkanSpirvDiskStores(),
                        "a rebuild that changed no lowering input must not re-store any entry");
                log.info("rebuild: hits={} misses={} stores=0", env.vulkanSpirvDiskHits(),
                        env.vulkanSpirvDiskMisses());
                break;
            }
            case "corrupt": {
                List<Path> spvFiles = listFiles(spirvDir, ".spv");
                assertFalse(spvFiles.isEmpty(), "corrupt phase requires populated cache dir");
                for (Path spv : spvFiles) corruptMagic(spv);
                env.clearVulkanCacheCounters();
                eagerWorkload();
                assertTrue(env.vulkanSpirvDiskMisses() > 0, "corrupted .spv must be treated as a miss");
                assertTrue(env.vulkanSpirvDiskStores() > 0, "corrupted entries must be overwritten");
                for (Path spv : listFiles(spirvDir, ".spv")) {
                    assertEquals(SPIRV_MAGIC, readLeInt(spv, 0), "entry must be healed: " + spv);
                }
                log.info("corrupt: misses={} restores={}", env.vulkanSpirvDiskMisses(), env.vulkanSpirvDiskStores());
                break;
            }
            case "bypass": {
                assertTrue(env.vulkanAlwaysCompile(),
                        "bypass phase must run with -Dnd4j.environment.vulkanAlwaysCompile=true "
                                + "(validates the property→env-var→native chain)");
                env.clearVulkanCacheCounters();
                eagerWorkload();
                assertEquals(0, env.vulkanSpirvDiskHits(), "alwaysCompile must bypass reads");
                assertEquals(0, env.vulkanSpirvDiskMisses(), "alwaysCompile must not even attempt reads");
                assertEquals(0, env.vulkanSpirvDiskStores(), "alwaysCompile must skip writes");
                break;
            }
            case "binarymismatch": {
                List<Path> binaries = listFiles(pipeDir, ".vkpc");
                assertFalse(binaries.isEmpty(),
                        "binarymismatch phase requires the Tier-2 binaries of the earlier phases in " + pipeDir);
                Map<Path, Long> trueHashes = new LinkedHashMap<>();
                for (Path binary : binaries) {
                    long hash = readLeLong(binary, 8);
                    trueHashes.put(binary, hash);
                    writeLeLong(binary, 8, ~hash);
                }
                env.clearVulkanCacheCounters();
                eagerWorkload();
                assertEquals(0, env.vulkanPipelineBlobLoads(),
                        "a binary recording other pipeline inputs must never seed a pipeline");
                assertTrue(env.vulkanPipelineBlobSaves() > 0,
                        "the pipelines compiled instead must rewrite their binaries");
                long healed = 0;
                for (Map.Entry<Path, Long> binary : trueHashes.entrySet()) {
                    if (readLeLong(binary.getKey(), 8) == binary.getValue()) healed++;
                }
                assertTrue(healed > 0, "rewritten binaries must record their true pipeline-input hash");
                log.info("binarymismatch: rewrites={} healed={}/{}", env.vulkanPipelineBlobSaves(), healed,
                        trueHashes.size());
                break;
            }
            case "oraclemismatch": {
                // Every recorded answer is altered, as after an op definition or a process setting changed since
                // the entries were lowered: the shared store replays each tape, so no altered entry may be served,
                // and each re-lowered entry records the true answers again (ADR-0192 section 4).
                List<Path> metaFiles = listFiles(spirvDir, ".meta");
                assertFalse(metaFiles.isEmpty(), "oraclemismatch phase requires the earlier phases' entries in " + spirvDir);
                Map<Path, String> trueTapes = new LinkedHashMap<>();
                for (Path meta : metaFiles) {
                    Map<String, String> fields = readMeta(meta);
                    String[] tokens = oracleTokens(fields, meta);
                    if (tokens.length == 2) continue;
                    // Answers are 's' + hex tokens: appending a byte keeps the tape well formed and changes them.
                    for (int answer = 4; answer < tokens.length; answer += 3) tokens[answer] = tokens[answer] + "7e";
                    trueTapes.put(meta, fields.get("emissionOracles"));
                    rewriteMetaField(meta, "emissionOracles", String.join(" ", tokens));
                }
                assertFalse(trueTapes.isEmpty(), "some entry must record an oracle answer to alter");
                env.clearVulkanCacheCounters();
                eagerWorkload();
                assertTrue(env.vulkanSpirvDiskMisses() >= trueTapes.size(),
                        "every entry whose recorded answers no longer hold must miss (misses="
                                + env.vulkanSpirvDiskMisses() + ", altered=" + trueTapes.size() + ")");
                assertTrue(env.vulkanSpirvDiskStores() >= trueTapes.size(),
                        "every re-lowered entry must be stored again (stores=" + env.vulkanSpirvDiskStores() + ")");
                for (Map.Entry<Path, String> entry : trueTapes.entrySet()) {
                    assertEquals(entry.getValue(), readMeta(entry.getKey()).get("emissionOracles"),
                            "the re-stored entry must record the true answers again: " + entry.getKey());
                }
                log.info("oraclemismatch: altered={} misses={} restores={}", trueTapes.size(),
                        env.vulkanSpirvDiskMisses(), env.vulkanSpirvDiskStores());
                break;
            }
            case "catalogmismatch": {
                // Every entry records another catalog-initialisation digest, as after an op definition that
                // KernelSpec rows resolve from changed: none may be served, and each is re-stored with this
                // process's digest.
                List<Path> metaFiles = listFiles(spirvDir, ".meta");
                assertFalse(metaFiles.isEmpty(), "catalogmismatch phase requires the earlier phases' entries in " + spirvDir);
                Map<Path, String> trueDigests = new LinkedHashMap<>();
                for (Path meta : metaFiles) {
                    String digest = readMeta(meta).get("catalogOracles");
                    assertTrue(digest != null && digest.length() == 64, "catalog digest of " + meta);
                    trueDigests.put(meta, digest);
                    rewriteMetaField(meta, "catalogOracles", new StringBuilder(digest).reverse().toString());
                }
                env.clearVulkanCacheCounters();
                eagerWorkload();
                assertEquals(0, env.vulkanSpirvDiskHits(),
                        "an entry of another catalog initialisation must never be served");
                assertTrue(env.vulkanSpirvDiskStores() > 0, "the re-lowered entries must be stored again");
                for (Map.Entry<Path, String> entry : trueDigests.entrySet()) {
                    assertEquals(entry.getValue(), readMeta(entry.getKey()).get("catalogOracles"),
                            "the re-stored entry must record this process's catalog digest: " + entry.getKey());
                }
                log.info("catalogmismatch: misses={} restores={}", env.vulkanSpirvDiskMisses(),
                        env.vulkanSpirvDiskStores());
                break;
            }
            default:
                throw new IllegalArgumentException("Unknown phase: " + phase);
        }
    }

    /**
     * DSP VULKAN_REPLAY coverage: with the in-memory pipeline cache invalidated
     * between plans, a fresh plan with identical MLIR is served by the Tier-1
     * disk cache.
     */
    @Test
    @DisplayName("DSP replay path populates and reuses the Tier-1 cache across plan lifetimes")
    void testDspReplayPathPopulatesCache() throws Exception {
        requireVulkanMlir();
        Environment env = Nd4j.getEnvironment();

        Path spirvDir = Files.createTempDirectory("vk-spirv-dsp-test");
        String prevSpirvDir = env.vulkanSpirvCacheDir();
        try {
            env.setVulkanSpirvCacheDir(spirvDir.toString());
            // Pipeline caches are device-wide: drop in-memory entries so the disk tier is what
            // this test observes, whatever ran earlier in this JVM.
            NativeOpsHolder.getInstance().getDeviceNativeOps().invalidateTritonCache();
            env.clearVulkanCacheCounters();

            float[] first = dspReplayWorkload();

            assertTrue(env.vulkanSpirvDiskStores() > 0,
                    "DSP capture must persist segment kernels");
            NativeOpsHolder.getInstance().getDeviceNativeOps().invalidateTritonCache();
            env.clearVulkanCacheCounters();
            float[] second = dspReplayWorkload();
            assertEquals(first.length, second.length);
            for (int i = 0; i < first.length; i++) {
                assertTrue(Math.abs(first[i] - second[i]) <= 1e-4f,
                        "warm-start result mismatch at " + i);
            }
            assertTrue(env.vulkanSpirvDiskHits() > 0,
                    "fresh plan with identical MLIR must hit the Tier-1 disk cache");
        } finally {
            env.setVulkanSpirvCacheDir(prevSpirvDir);
        }
    }

    private static DiskCaches.Tier tier(List<DiskCaches.Tier> tiers, String name) {
        for (DiskCaches.Tier t : tiers) {
            if (t.getName().equals(name)) return t;
        }
        throw new AssertionError("tier " + name + " missing from the disk-cache report");
    }

    private static long totalBytes(Path dir) throws IOException {
        long bytes = 0;
        for (Path p : listFiles(dir, "")) bytes += Files.size(p);
        return bytes;
    }

    /**
     * The size report attributes every Tier-1 entry and Tier-2 binary to its
     * op, stale scope removes exactly the entries this runtime can never serve
     * (a foreign cache ABI, the retired monolithic blob), op scope removes one
     * op's entries, and no scope ever touches a file the tiers do not write.
     */
    @Test
    @DisplayName("Disk-cache report attributes Vulkan entries and purge removes exactly the selected ones")
    void testReportAndPurgeVulkanTiers() throws Exception {
        requireVulkanMlir();
        Environment env = Nd4j.getEnvironment();
        Path spirvDir = Files.createTempDirectory("vk-spirv-report-test");
        Path pipeDir = Files.createTempDirectory("vk-pipe-report-test");
        String prevSpirvDir = env.vulkanSpirvCacheDir();
        String prevPipeDir = env.vulkanPipelineCacheDir();
        try {
            env.setVulkanSpirvCacheDir(spirvDir.toString());
            env.setVulkanPipelineCacheDir(pipeDir.toString());
            NativeOpsHolder.getInstance().getDeviceNativeOps().invalidateTritonCache();
            env.clearVulkanCacheCounters();
            eagerWorkload();
            assertFalse(listFiles(spirvDir, ".spv").isEmpty(), "the eager workload must store Tier-1 entries");
            assertFalse(listFiles(pipeDir, ".vkpc").isEmpty(), "the eager workload must store Tier-2 binaries");

            List<DiskCaches.Tier> live = DiskCaches.report(-1);
            DiskCaches.Tier spirv = tier(live, "vulkan_spirv");
            DiskCaches.Tier binaries = tier(live, "vulkan_pipeline_binary");
            assertEquals(List.of(spirvDir.toString()), spirv.getDirectories());
            assertEquals(List.of(pipeDir.toString()), binaries.getDirectories());
            assertEquals(totalBytes(spirvDir), spirv.getBytes(), "every Tier-1 byte is attributed");
            assertEquals(totalBytes(pipeDir), binaries.getBytes(), "every Tier-2 byte is attributed");
            assertEquals(0, spirv.getStaleBytes(), "entries this runtime just wrote are live");
            assertEquals(0, binaries.getStaleBytes(), "binaries this runtime just wrote are live");
            assertFalse(binaries.getTopOps().isEmpty(), "binaries are attributed to ops");

            // Plant stale entries and a foreign file.
            Path meta = listFiles(spirvDir, ".meta").get(0);
            String metaName = meta.getFileName().toString();
            Path spv = meta.resolveSibling(metaName.substring(0, metaName.length() - ".meta".length()) + ".spv");
            String foreignKey = "spv_ffffffffffffffff";
            Files.writeString(spirvDir.resolve(foreignKey + ".meta"),
                    Files.readString(meta).replaceFirst("(?m)^cacheAbi=.*$", "cacheAbi=vulkan-spirv-disk-cache-v0"));
            Files.copy(spv, spirvDir.resolve(foreignKey + ".spv"));
            // Another native build with the same lowering: live, never stale (no native-build gate).
            String otherBuildKey = "spv_eeeeeeeeeeeeeeee";
            Files.writeString(spirvDir.resolve(otherBuildKey + ".meta"), Files.readString(meta)
                    .replaceFirst("(?m)^nativeBuildInfoHash=.*$", "nativeBuildInfoHash=00000000deadbeef"));
            Files.copy(spv, spirvDir.resolve(otherBuildKey + ".spv"));
            Path legacyBlob = pipeDir.resolve("vkpc_0123456789abcdef.bin");
            Files.write(legacyBlob, new byte[64]);
            Path foreign = spirvDir.resolve("README.txt");
            Files.writeString(foreign, "not a cache entry");
            long plantedSpirv = Files.size(spirvDir.resolve(foreignKey + ".meta"))
                    + Files.size(spirvDir.resolve(foreignKey + ".spv"));

            List<DiskCaches.Tier> planted = DiskCaches.report(-1);
            assertEquals(plantedSpirv, tier(planted, "vulkan_spirv").getStaleBytes(),
                    "exactly the foreign-ABI entry is stale: " + tier(planted, "vulkan_spirv").getStaleByReason());
            assertEquals(64, tier(planted, "vulkan_pipeline_binary").getStaleBytes(),
                    "exactly the retired monolithic blob is stale");

            long removed = DiskCaches.purge("vulkan_spirv", DiskCaches.SCOPE_STALE, null)
                    + DiskCaches.purge("vulkan_pipeline_binary", DiskCaches.SCOPE_STALE, null);
            assertEquals(plantedSpirv + 64, removed, "stale purge removes exactly the stale bytes");
            assertFalse(Files.exists(legacyBlob), "the retired blob is purged");
            assertTrue(Files.exists(spv), "live entries survive a stale purge");
            assertTrue(Files.exists(spirvDir.resolve(otherBuildKey + ".spv")),
                    "an entry of another native build with the same lowering is live and survives a stale purge");
            assertTrue(Files.exists(foreign), "files the tiers do not write are never purged");

            String op = tier(DiskCaches.report(-1), "vulkan_pipeline_binary").getTopOps().get(0).getOp();
            long opBytes = DiskCaches.purge("vulkan_pipeline_binary", DiskCaches.SCOPE_OP, op);
            assertTrue(opBytes > 0, "op scope removes the op's binaries (" + op + ")");
            for (DiskCaches.OpUsage usage : tier(DiskCaches.report(-1), "vulkan_pipeline_binary").getTopOps()) {
                assertFalse(usage.getOp().equals(op), "no binary of " + op + " remains");
            }

            DiskCaches.purge("vulkan_spirv", DiskCaches.SCOPE_ALL, null);
            DiskCaches.purge("vulkan_pipeline_binary", DiskCaches.SCOPE_ALL, null);
            assertTrue(listFiles(spirvDir, ".spv").isEmpty() && listFiles(pipeDir, ".vkpc").isEmpty(),
                    "scope all empties both tiers");
            assertTrue(Files.exists(foreign), "files the tiers do not write are never purged");
        } finally {
            env.setVulkanSpirvCacheDir(prevSpirvDir);
            env.setVulkanPipelineCacheDir(prevPipeDir);
        }
    }

    // ── contentDigest (native sd::ContentDigest, FIPS 180-4 SHA-256) ─────────

    private static String sha256Hex(byte[] content) throws Exception {
        byte[] digest = MessageDigest.getInstance("SHA-256").digest(content);
        StringBuilder hex = new StringBuilder(digest.length * 2);
        for (byte b : digest) hex.append(String.format("%02x", b & 0xff));
        return hex.toString();
    }

    private static Map<String, String> readMeta(Path meta) throws IOException {
        Map<String, String> fields = new LinkedHashMap<>();
        for (String line : Files.readAllLines(meta, StandardCharsets.UTF_8)) {
            int eq = line.indexOf('=');
            if (eq > 0) fields.put(line.substring(0, eq), line.substring(eq + 1));
        }
        return fields;
    }

    /** Replace the value of `field` in one .meta, which must record it. */
    private static void rewriteMetaField(Path meta, String field, String value) throws IOException {
        List<String> lines = Files.readAllLines(meta, StandardCharsets.UTF_8);
        boolean rewritten = false;
        for (int i = 0; i < lines.size(); i++) {
            if (lines.get(i).startsWith(field + "=")) {
                lines.set(i, field + "=" + value);
                rewritten = true;
            }
        }
        assertTrue(rewritten, meta + " records no " + field);
        Files.write(meta, lines, StandardCharsets.UTF_8);
    }

    /**
     * The bytes VulkanSpirvDiskCache keys and digests, in its feedKeyedContent
     * order: cache ABI text, normalized apiVersion (uint32), the five caps
     * flags (int32 each), the int16 flag only when set, the denorm-preserve
     * and signed-zero/inf/nan-preserve masks (uint8 each, always, since
     * cache ABI v11), pushConstantBytes (uint32), then the MLIR module text.
     * (A non-SHADER flavor tag is mixed before pushConstantBytes; Vulkan
     * entries are always SHADER.) Native feeds the integers' in-memory bytes,
     * so they are laid out in this host's native byte order.
     */
    private static byte[] keyedContent(Map<String, String> meta, byte[] mlir) {
        byte[] abi = meta.get("cacheAbi").getBytes(StandardCharsets.US_ASCII);
        boolean int16 = "1".equals(meta.get("capsInt16"));
        ByteBuffer buf = ByteBuffer.allocate(abi.length + 4 * (7 + (int16 ? 1 : 0)) + 2 + mlir.length)
                .order(ByteOrder.nativeOrder());
        buf.put(abi);
        buf.putInt((int) Long.parseLong(meta.get("apiVersion")));
        for (String flag : new String[]{"capsFp16", "capsStorage16", "capsFp64", "capsInt64", "capsInt8"}) {
            buf.putInt(Integer.parseInt(meta.get(flag)));
        }
        if (int16) buf.putInt(1);
        buf.put((byte) Integer.parseInt(meta.get("capsDenormPreserveMask")));
        buf.put((byte) Integer.parseInt(meta.get("capsSignedZeroInfNanPreserveMask")));
        buf.putInt((int) Long.parseLong(meta.get("pushConstantBytes")));
        buf.put(mlir);
        return buf.array();
    }

    /**
     * Known-answer check of the native SHA-256 behind the Tier-1 .meta
     * contentDigest. There is no JNI entry to the digest itself, so the FIPS
     * 180-4 vectors pin the Java reference, and every entry the eager workload
     * stores must carry exactly that reference digest of its keyed content
     * (each .mlir sidecar is the module text the entry was keyed by).
     */
    @Test
    @DisplayName("Tier-1 .meta contentDigest is the SHA-256 of the keyed content")
    void testContentDigestIsSha256OfKeyedContent() throws Exception {
        // FIPS 180-4 / NIST CSRC example values: "", "abc", and the 448-bit message.
        assertEquals("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                sha256Hex(new byte[0]));
        assertEquals("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                sha256Hex("abc".getBytes(StandardCharsets.US_ASCII)));
        assertEquals("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
                sha256Hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
                        .getBytes(StandardCharsets.US_ASCII)));

        requireVulkanMlir();

        Environment env = Nd4j.getEnvironment();
        Path spirvDir = Files.createTempDirectory("vk-spirv-digest-test");
        String prevSpirvDir = env.vulkanSpirvCacheDir();
        boolean prevKernelDump = env.vulkanKernelDump();
        try {
            env.setVulkanSpirvCacheDir(spirvDir.toString());
            // Every stored entry then writes the .mlir it was keyed by
            // (VulkanSpirvDiskCache::storeToDirectory reads the flag at store time).
            env.setVulkanKernelDump(true);
            NativeOpsHolder.getInstance().getDeviceNativeOps().invalidateTritonCache();
            env.clearVulkanCacheCounters();
            eagerWorkload();

            List<Path> metas = listFiles(spirvDir, ".meta");
            assertFalse(metas.isEmpty(), "the eager workload must store Tier-1 entries in " + spirvDir);
            for (Path meta : metas) {
                Map<String, String> fields = readMeta(meta);
                String name = meta.getFileName().toString();
                Path mlir = meta.resolveSibling(name.substring(0, name.length() - ".meta".length()) + ".mlir");
                assertTrue(Files.isRegularFile(mlir), "kernel dump must write " + mlir);
                String recorded = fields.get("contentDigest");
                assertEquals(64, recorded == null ? 0 : recorded.length(), "contentDigest in " + meta);
                assertEquals(sha256Hex(keyedContent(fields, Files.readAllBytes(mlir))), recorded,
                        "contentDigest must be the SHA-256 of the keyed content of " + meta);
            }
        } finally {
            env.setVulkanKernelDump(prevKernelDump);
            env.setVulkanSpirvCacheDir(prevSpirvDir);
        }
    }

    @Test
    @DisplayName("Tier-1 SPIR-V and Tier-2 pipeline_cache enforce the shared KernelArtifactStore LRU budget")
    void testVulkanCacheLruBudgetMatchesTriton() throws Exception {
        requireVulkanMlir();
        Environment env = Nd4j.getEnvironment();
        Path spirvDir = Files.createTempDirectory("vk-spirv-lru-test");
        Path pipeDir = Files.createTempDirectory("vk-pipe-lru-test");
        String prevSpirvDir = env.vulkanSpirvCacheDir();
        String prevPipeDir = env.vulkanPipelineCacheDir();
        long prevBudget = env.dspKernelArtifactCacheMaxBytes();

        final long mib = 1024L * 1024L;
        final long plantBytes = 4L * mib;
        final long budget = 7L * mib;
        byte[] plantPayload = new byte[(int) plantBytes];
        long now = System.currentTimeMillis();
        FileTime olderTime = FileTime.fromMillis(now - 2L * 3600_000L);
        FileTime newerTime = FileTime.fromMillis(now - 3600_000L);

        // Plant two 4 MiB entries in each tier (8 MiB > 7 MiB budget). With 1/8 headroom (target 6.125 MiB),
        // the first real store overflows the budget, trims the older 4 MiB plant, and stops while keeping the
        // newer 4 MiB plant and every real entry the workload stores.
        Path olderSpv = spirvDir.resolve("spv_0000000000000001.spv");
        Path olderMeta = spirvDir.resolve("spv_0000000000000001.meta");
        Path newerSpv = spirvDir.resolve("spv_0000000000000002.spv");
        Path newerMeta = spirvDir.resolve("spv_0000000000000002.meta");
        Files.write(olderSpv, plantPayload);
        Files.writeString(olderMeta, "cacheAbi=test\n");
        Files.setLastModifiedTime(olderSpv, olderTime);
        Files.setLastModifiedTime(olderMeta, olderTime);
        Files.write(newerSpv, plantPayload);
        Files.writeString(newerMeta, "cacheAbi=test\n");
        Files.setLastModifiedTime(newerSpv, newerTime);
        Files.setLastModifiedTime(newerMeta, newerTime);

        Path olderVkpc = pipeDir.resolve("0000000000000001.0000000000000001.vkpc");
        Path newerVkpc = pipeDir.resolve("0000000000000002.0000000000000001.vkpc");
        Files.write(olderVkpc, plantPayload);
        Files.setLastModifiedTime(olderVkpc, olderTime);
        Files.write(newerVkpc, plantPayload);
        Files.setLastModifiedTime(newerVkpc, newerTime);

        try {
            env.setVulkanSpirvCacheDir(spirvDir.toString());
            env.setVulkanPipelineCacheDir(pipeDir.toString());
            env.setDspKernelArtifactCacheMaxBytes(budget);
            assertEquals(budget, env.dspKernelArtifactCacheMaxBytes(),
                    "the budget must reach the native KernelArtifactStore config");
            NativeOpsHolder.getInstance().getDeviceNativeOps().invalidateTritonCache();
            env.clearVulkanCacheCounters();
            eagerWorkload();
        } finally {
            env.setDspKernelArtifactCacheMaxBytes(prevBudget);
            env.setVulkanSpirvCacheDir(prevSpirvDir);
            env.setVulkanPipelineCacheDir(prevPipeDir);
        }

        // Tier 1 (spirv_cache)
        assertFalse(Files.exists(olderSpv) || Files.exists(olderMeta),
                "Tier-1 LRU must evict the older planted entry once stores overflow the budget");
        assertTrue(Files.exists(newerSpv) && Files.exists(newerMeta),
                "Tier-1 LRU must stop once the tier fits: the newer planted entry survives");
        long spirvTotal = totalBytes(spirvDir);
        assertTrue(spirvTotal <= budget, "Tier-1 total bytes must fit budget: " + spirvTotal);

        // Tier 2 (pipeline_cache)
        assertFalse(Files.exists(olderVkpc),
                "Tier-2 pipeline_cache LRU must evict the older planted .vkpc once stores overflow the budget");
        assertTrue(Files.exists(newerVkpc),
                "Tier-2 pipeline_cache LRU must stop once the tier fits: the newer planted .vkpc survives");
        List<Path> realVkpc = listFiles(pipeDir, ".vkpc").stream()
                .filter(p -> !p.equals(newerVkpc))
                .collect(Collectors.toList());
        assertFalse(realVkpc.isEmpty(), "every real .vkpc stored by the workload must survive the trim");
        long vkpcTotal = 0;
        for (Path p : listFiles(pipeDir, ".vkpc")) vkpcTotal += Files.size(p);
        assertTrue(vkpcTotal <= budget, "Tier-2 .vkpc bytes must fit budget: " + vkpcTotal);
    }
}
