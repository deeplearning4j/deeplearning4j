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

package org.nd4j.autodiff.samediff.execution;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.DiskCaches;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Disk cache for serialized DSP plan bytes.
 *
 * <p>Mirrors the Triton kernel disk cache pattern: FNV-1a keyed files with
 * atomic temp-file + rename writes, override directory support, and version-based
 * invalidation via a {@code .meta} sidecar file.</p>
 *
 * <p>Cache key: FNV-1a 64-bit hash of the serialized plan bytes
 * ({@link DynamicShapePlan#computeStructureHash(byte[])}). File naming:
 * {@code dsp_<16-hex>.bin} + {@code dsp_<16-hex>.meta}.</p>
 *
 * <p>The disk cache operates at the graph-structure level — one file per unique
 * graph topology. Per-thread plan instances are created by
 * {@code NativeDynamicShapePlan::fromSerializedPlan()} from the same bytes,
 * identically to the in-memory path.</p>
 */
@Slf4j
public class DspPlanDiskCache {

    private static final String DEFAULT_CACHE_SUBDIR = ".kompile/cache/dsp/dsp_plan_cache";
    private static final String DEFAULT_OVERRIDE_SUBDIR = ".kompile/cache/dsp/dsp_plan_override";

    // Current DSP serialization version — must match DynamicShapePlan.DSP_VERSION
    private static final int CURRENT_DSP_VERSION = 7;

    /**
     * Per-build native library fingerprint, computed once from buildInfo().
     * Changes on every .so rebuild (LIBND4J_BUILD_STAMP injected at compile time)
     * so plans cached by an older .so are automatically invalidated.
     * Stored as a volatile to allow lazy initialisation under the class lock.
     */
    private static volatile String NATIVE_BUILD_FINGERPRINT = null;

    /** Return the cached native build fingerprint, initialising it on first call. */
    static String getNativeBuildFingerprint() {
        if (NATIVE_BUILD_FINGERPRINT == null) {
            synchronized (DspPlanDiskCache.class) {
                if (NATIVE_BUILD_FINGERPRINT == null) {
                    try {
                        // buildInfo() is MULTI-LINE ("Build Info:\nGCC: ...\n...BuildStamp: ...").
                        // The .meta sidecar is line-oriented key=value and the reader parses a
                        // single line, so a raw multi-line value truncates on read to
                        // "Build Info:" and the equality check can never pass — every cached
                        // plan was rejected as a fingerprint mismatch. Prefer the native
                        // canonical single-line form; fall back to flattening buildInfo()
                        // identically for backend bindings generated before that API existed.
                        String info = null;
                        try {
                            info = NativeOpsHolder.getInstance()
                                    .getDeviceNativeOps().buildInfoFingerprint();
                        } catch (Throwable olderBindings) {
                            // pre-buildInfoFingerprint bindings — flatten below
                        }
                        if (info == null || info.isEmpty()) {
                            String raw = NativeOpsHolder.getInstance()
                                    .getDeviceNativeOps().buildInfo();
                            info = (raw != null)
                                    ? raw.replace('\r', ' ').replace('\n', ' ').trim()
                                    : null;
                        }
                        NATIVE_BUILD_FINGERPRINT = (info != null && !info.isEmpty())
                                ? info : "unavailable";
                    } catch (Exception e) {
                        log.warn("DspPlanDiskCache: could not read native buildInfo(), " +
                                "disk cache will use fallback fingerprint: {}", e.getMessage());
                        NATIVE_BUILD_FINGERPRINT = "unavailable";
                    }
                }
            }
        }
        return NATIVE_BUILD_FINGERPRINT;
    }

    private DspPlanDiskCache() {}

    // ── Configuration ──────────────────────────────────────────────────────

    /**
     * Whether the disk plan cache is enabled.
     * Controlled by {@code -Dnd4j.dsp.planCache.diskEnabled=true|false} (default: true).
     */
    public static boolean isEnabled() {
        return !"false".equalsIgnoreCase(
                System.getProperty(ND4JSystemProperties.DSP_PLAN_CACHE_DISK_ENABLED, "true"));
    }

    /**
     * Whether to force recompilation (bypass read, still write).
     * Controlled by {@code -Dnd4j.dsp.planCache.forceRecompile=true} (default: false).
     */
    public static boolean isForceRecompile() {
        return "true".equalsIgnoreCase(
                System.getProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE, "false"));
    }

    /**
     * Resolve the cache directory. Priority:
     * 1. {@code -Dnd4j.dsp.planCache.diskDir}
     * 2. {@code ND4J_DSP_PLAN_CACHE_DIR} env var
     * 3. {@code ~/.kompile/cache/dsp/dsp_plan_cache/}
     */
    public static String getCacheDir() {
        String prop = System.getProperty(ND4JSystemProperties.DSP_PLAN_CACHE_DISK_DIR);
        if (prop != null && !prop.isEmpty()) return prop;

        String env = System.getenv("ND4J_DSP_PLAN_CACHE_DIR");
        if (env != null && !env.isEmpty()) return env;

        return System.getProperty("user.home") + File.separator + DEFAULT_CACHE_SUBDIR;
    }

    /**
     * Resolve the override directory (highest priority lookup, never written to).
     */
    public static String getOverrideDir() {
        String prop = System.getProperty(ND4JSystemProperties.DSP_PLAN_CACHE_OVERRIDE_DIR);
        if (prop != null && !prop.isEmpty()) return prop;

        String env = System.getenv("ND4J_DSP_PLAN_CACHE_OVERRIDE_DIR");
        if (env != null && !env.isEmpty()) return env;

        return System.getProperty("user.home") + File.separator + DEFAULT_OVERRIDE_SUBDIR;
    }

    // ── File naming ────────────────────────────────────────────────────────

    private static String hashToHex(long hash) {
        return String.format("%016x", hash);
    }

    private static String binFileName(long structureHash) {
        return "dsp_" + hashToHex(structureHash) + ".bin";
    }

    private static String metaFileName(long structureHash) {
        return "dsp_" + hashToHex(structureHash) + ".meta";
    }

    // ── Read path ──────────────────────────────────────────────────────────

    /**
     * Try to load plan bytes from disk cache by structure hash.
     *
     * <p>Checks override directory first (highest priority), then the regular
     * cache directory. Validates the {@code .meta} sidecar for version compatibility.</p>
     *
     * @param structureHash FNV-1a hash of the serialized plan bytes
     * @return the cached plan bytes, or {@code null} on miss/stale/corrupt
     */
    public static byte[] tryLoadByHash(long structureHash) {
        if (!isEnabled() || isForceRecompile()) return null;

        String binName = binFileName(structureHash);
        String metaName = metaFileName(structureHash);

        // Check override directory first
        String overrideDir = getOverrideDir();
        File overrideBin = new File(overrideDir, binName);
        File overrideMeta = new File(overrideDir, metaName);
        if (overrideBin.exists()) {
            byte[] bytes = tryLoadFromDir(overrideBin, overrideMeta, structureHash, "override");
            if (bytes != null) return bytes;
        }

        // Check regular cache directory
        String cacheDir = getCacheDir();
        File cacheBin = new File(cacheDir, binName);
        File cacheMeta = new File(cacheDir, metaName);
        if (cacheBin.exists()) {
            return tryLoadFromDir(cacheBin, cacheMeta, structureHash, "cache");
        }

        return null;
    }

    private static byte[] tryLoadFromDir(File binFile, File metaFile, long structureHash, String source) {
        // Validate .meta sidecar
        if (metaFile.exists()) {
            int metaVersion = readMetaVersion(metaFile);
            if (metaVersion > 0 && metaVersion != CURRENT_DSP_VERSION) {
                log.debug("DSP disk cache {}: stale entry dsp_{} (meta version {} != current {})",
                        source, hashToHex(structureHash), metaVersion, CURRENT_DSP_VERSION);
                return null;
            }
            // Validate native .so fingerprint: reject plans compiled by an older .so.
            // A missing fingerprint (legacy .meta without the field) is also treated as
            // stale — it means the entry was written before this fix, so we can't know
            // which .so produced it.
            String cachedFingerprint = readMetaFingerprint(metaFile);
            if (cachedFingerprint == null || cachedFingerprint.isEmpty()) {
                log.debug("DSP disk cache {}: stale entry dsp_{} (no native build fingerprint in .meta — " +
                                "legacy entry, invalidating)",
                        source, hashToHex(structureHash));
                return null;
            }
            String currentFingerprint = getNativeBuildFingerprint();
            if (!currentFingerprint.equals(cachedFingerprint)) {
                log.debug("DSP disk cache {}: stale entry dsp_{} (native build fingerprint mismatch; " +
                                "cached .so != current .so — invalidating)",
                        source, hashToHex(structureHash));
                return null;
            }
        }

        // Read .bin file
        try {
            byte[] bytes = Files.readAllBytes(binFile.toPath());
            if (!DynamicShapePlan.isValidSerializedPlan(bytes)) {
                log.warn("DSP disk cache {}: corrupt .bin file dsp_{} (invalid DSP1 header)",
                        source, hashToHex(structureHash));
                return null;
            }
            log.info("DSP disk cache HIT ({}): loaded {} bytes from dsp_{}",
                    source, bytes.length, hashToHex(structureHash));
            return bytes;
        } catch (IOException e) {
            log.warn("DSP disk cache {}: failed to read dsp_{}: {}",
                    source, hashToHex(structureHash), e.getMessage());
            return null;
        }
    }

    /**
     * Read the dspVersion from a .meta file. Returns -1 on any parse failure.
     */
    private static int readMetaVersion(File metaFile) {
        try (BufferedReader reader = new BufferedReader(new FileReader(metaFile))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.startsWith("dspVersion=")) {
                    return Integer.parseInt(line.substring("dspVersion=".length()).trim());
                }
            }
        } catch (IOException | NumberFormatException e) {
            // Corrupt or unreadable meta — treat as stale
        }
        return -1;
    }

    /**
     * Read the nativeBuildFingerprint field from a .meta file.
     * Returns {@code null} if the field is absent (legacy cache entry without fingerprint).
     */
    private static String readMetaFingerprint(File metaFile) {
        try (BufferedReader reader = new BufferedReader(new FileReader(metaFile))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.startsWith("nativeBuildFingerprint=")) {
                    return line.substring("nativeBuildFingerprint=".length()).trim();
                }
            }
        } catch (IOException e) {
            // Corrupt or unreadable meta — treat as stale
        }
        return null;
    }

    // ── Write path ─────────────────────────────────────────────────────────

    /**
     * Check whether a <em>usable</em> cached entry exists for the given structure
     * hash. An entry whose .meta sidecar fails validation (wrong dspVersion,
     * missing native build fingerprint, or fingerprint from a different .so
     * build) is treated as absent, so {@link #store} will overwrite it instead
     * of leaving a permanently-stale tombstone that blocks refresh.
     */
    public static boolean exists(long structureHash) {
        return existsUsable(structureHash, getCacheDir())
                || existsUsable(structureHash, getOverrideDir());
    }

    private static boolean existsUsable(long structureHash, String dir) {
        File binFile = new File(dir, binFileName(structureHash));
        if (!binFile.exists()) return false;
        File metaFile = new File(dir, metaFileName(structureHash));
        if (!metaFile.exists()) return false;

        // Same validation order as tryLoadFromDir: an entry we would reject on
        // load must not count as existing, otherwise the store path is skipped
        // forever and every run re-pays the full plan build after a .so rebuild.
        int metaVersion = readMetaVersion(metaFile);
        if (metaVersion > 0 && metaVersion != CURRENT_DSP_VERSION) return false;
        String cachedFingerprint = readMetaFingerprint(metaFile);
        if (cachedFingerprint == null || cachedFingerprint.isEmpty()) return false;
        return getNativeBuildFingerprint().equals(cachedFingerprint);
    }

    /**
     * Store plan bytes to the disk cache atomically.
     *
     * <p>Writes to temp files first, then renames atomically (mirrors the Triton
     * kernel cache pattern from {@code TritonGraphBackend_cache.cpp}).</p>
     *
     * @param structureHash FNV-1a hash of the plan bytes
     * @param planBytes     raw serialized plan bytes (DSP1 format)
     * @param numSlots      number of slots (for .meta)
     * @param numExtInputs  number of external inputs (for .meta)
     * @param numOutputs    number of requested outputs (for .meta)
     * @param outputSet     comma-separated sorted output names (for .meta)
     */
    public static void store(long structureHash, byte[] planBytes,
                             int numSlots, int numExtInputs, int numOutputs, String outputSet) {
        if (!isEnabled()) return;

        String cacheDir = getCacheDir();
        if (!ensureCacheDir(cacheDir)) {
            log.warn("DSP disk cache: failed to create cache directory: {}", cacheDir);
            return;
        }

        String hexHash = hashToHex(structureHash);
        String binName = binFileName(structureHash);
        String metaName = metaFileName(structureHash);

        // Unique temp file suffix: pid.threadId
        long pid = ProcessHandle.current().pid();
        long tid = Thread.currentThread().getId();
        String tmpSuffix = ".tmp." + pid + "." + tid;

        try {
            // Write .bin atomically
            Path binTmp = new File(cacheDir, binName + tmpSuffix).toPath();
            Path binFinal = new File(cacheDir, binName).toPath();
            Files.write(binTmp, planBytes);
            Files.move(binTmp, binFinal, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);

            // Write .meta atomically
            Path metaTmp = new File(cacheDir, metaName + tmpSuffix).toPath();
            Path metaFinal = new File(cacheDir, metaName).toPath();
            String metaContent = buildMetaContent(numSlots, numExtInputs, numOutputs,
                    planBytes.length, hexHash, outputSet);
            Files.writeString(metaTmp, metaContent);
            Files.move(metaTmp, metaFinal, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);

            log.info("DSP disk cache: stored {} bytes as dsp_{}", planBytes.length, hexHash);

        } catch (IOException e) {
            log.warn("DSP disk cache: failed to store dsp_{}: {}", hexHash, e.getMessage());
            // Clean up temp files on failure
            try {
                Files.deleteIfExists(new File(cacheDir, binName + tmpSuffix).toPath());
                Files.deleteIfExists(new File(cacheDir, metaName + tmpSuffix).toPath());
            } catch (IOException ignored) {}
        }
    }

    private static String buildMetaContent(int numSlots, int numExtInputs, int numOutputs,
                                           int planBytesLen, String hexHash, String outputSet) {
        StringBuilder sb = new StringBuilder();
        sb.append("dspVersion=").append(CURRENT_DSP_VERSION).append('\n');
        sb.append("numSlots=").append(numSlots).append('\n');
        sb.append("numExternalInputs=").append(numExtInputs).append('\n');
        sb.append("numRequestedOutputs=").append(numOutputs).append('\n');
        sb.append("outputSet=").append(outputSet != null ? outputSet : "").append('\n');
        sb.append("planBytes=").append(planBytesLen).append('\n');
        sb.append("structureHash=").append(hexHash).append('\n');
        // Per-build native library fingerprint (contains LIBND4J_BUILD_STAMP from
        // build_stamp.h — changes on every rebuild so stale cached plans are rejected).
        sb.append("nativeBuildFingerprint=").append(getNativeBuildFingerprint()).append('\n');
        sb.append("createdAt=").append(Instant.now().toString()).append('\n');
        return sb.toString();
    }

    // ── Model identity lookup ──────────────────────────────────────────────

    /** FNV-1a 64-bit prime, shared by every mix* helper below. */
    private static final long FNV_PRIME = 0x100000001b3L;

    /** Mix a single byte into the running FNV-1a hash. */
    private static long mixByte(long hash, int b) {
        hash ^= (b & 0xFFL);
        hash *= FNV_PRIME;
        return hash;
    }

    /**
     * Mix a string into the running hash, terminated by a separator byte so that
     * e.g. {@code ["ab", "c"]} and {@code ["a", "bc"]} never collide. {@code null}
     * is mixed as a distinct sentinel so it cannot collide with the empty string.
     */
    private static long mixString(long hash, String s) {
        if (s == null) return mixByte(hash, 0xFE);
        for (int i = 0; i < s.length(); i++) {
            hash = mixByte(hash, s.charAt(i));
        }
        return mixByte(hash, 0); // terminator
    }

    /** Mix a 32-bit int into the running hash, one byte at a time (deterministic, endian-free). */
    private static long mixInt(long hash, int v) {
        hash = mixByte(hash, v);
        hash = mixByte(hash, v >> 8);
        hash = mixByte(hash, v >> 16);
        hash = mixByte(hash, v >> 24);
        return hash;
    }

    /** Mix a 64-bit long into the running hash, one byte at a time. */
    private static long mixLong(long hash, long v) {
        for (int shift = 0; shift < 64; shift += 8) {
            hash = mixByte(hash, (int) (v >> shift));
        }
        return hash;
    }

    /** Mix a double into the running hash via its raw bit pattern (deterministic across JVMs). */
    private static long mixDouble(long hash, double v) {
        return mixLong(hash, Double.doubleToLongBits(v));
    }

    /** Mix a boolean into the running hash. */
    private static long mixBoolean(long hash, boolean v) {
        return mixByte(hash, v ? 1 : 0);
    }

    /**
     * Mix one compiled slot's structural identity into the running hash: the op
     * name, legacy op type/num, control-flow role, every input/output wiring
     * array, and every frozen argument array (iArgs/tArgs/bArgs/dArgs/sArgs).
     *
     * <p>This reads fields {@code DynamicShapePlanCompiler.compile()} has already
     * populated on the {@link DynamicShapeSlot} by the time a plan reaches the
     * disk cache — the same fields {@link DynamicShapePlan#serialize()} writes to
     * the wire format. Hashing them directly off the slot (rather than off
     * serialized bytes) means no additional compile or serialization work is
     * introduced: the slot array already exists in memory, and computing this
     * fingerprint happens strictly before the (also in-memory, non-native)
     * {@code plan.serialize()} call and long before any native plan handle is
     * created, CUDA graph is captured, or warmup runs.
     *
     * <p>Deliberately NOT mixed in: {@code targetDeviceId} (device placement is
     * environment-dependent and must not change the identity of an otherwise
     * identical model run on a different machine topology), the live
     * {@code DifferentialFunction} op instance (object identity is per-JVM and
     * non-deterministic), and {@code stepIndex}/{@code opNameHash} (redundant
     * with array position and {@code opName} respectively).
     */
    private static long mixSlotStructure(long hash, DynamicShapeSlot slot) {
        if (slot == null) return mixByte(hash, 0xED);

        hash = mixString(hash, slot.getOpName());
        hash = mixBoolean(hash, slot.isCustomOp());
        hash = mixInt(hash, slot.getLegacyOpType());
        hash = mixInt(hash, slot.getLegacyOpNum());
        hash = mixByte(hash, slot.getControlFlowType());
        hash = mixInt(hash, slot.getLoopBackTarget());
        hash = mixInt(hash, slot.getLoopRegionIndex());

        int[] inputSourceIndices = slot.getInputSourceIndices();
        hash = mixInt(hash, inputSourceIndices != null ? inputSourceIndices.length : 0);
        if (inputSourceIndices != null) {
            for (int idx : inputSourceIndices) hash = mixInt(hash, idx);
        }

        byte[] inputSourceTypes = slot.getInputSourceTypes();
        hash = mixInt(hash, inputSourceTypes != null ? inputSourceTypes.length : 0);
        if (inputSourceTypes != null) {
            for (byte type : inputSourceTypes) hash = mixByte(hash, type);
        }

        String[] inputVarNames = slot.getInputVarNames();
        hash = mixInt(hash, inputVarNames != null ? inputVarNames.length : 0);
        if (inputVarNames != null) {
            for (String name : inputVarNames) hash = mixString(hash, name);
        }

        int[] outputSlotIndices = slot.getOutputSlotIndices();
        hash = mixInt(hash, outputSlotIndices != null ? outputSlotIndices.length : 0);
        if (outputSlotIndices != null) {
            for (int idx : outputSlotIndices) hash = mixInt(hash, idx);
        }

        String[] outputVarNames = slot.getOutputVarNames();
        hash = mixInt(hash, outputVarNames != null ? outputVarNames.length : 0);
        if (outputVarNames != null) {
            for (String name : outputVarNames) hash = mixString(hash, name);
        }

        long[] iArgs = slot.getIArgs();
        hash = mixInt(hash, iArgs != null ? iArgs.length : 0);
        if (iArgs != null) {
            for (long a : iArgs) hash = mixLong(hash, a);
        }

        double[] tArgs = slot.getTArgs();
        hash = mixInt(hash, tArgs != null ? tArgs.length : 0);
        if (tArgs != null) {
            for (double a : tArgs) hash = mixDouble(hash, a);
        }

        boolean[] bArgs = slot.getBArgs();
        hash = mixInt(hash, bArgs != null ? bArgs.length : 0);
        if (bArgs != null) {
            for (boolean a : bArgs) hash = mixBoolean(hash, a);
        }

        DataType[] dArgs = slot.getDArgs();
        hash = mixInt(hash, dArgs != null ? dArgs.length : 0);
        if (dArgs != null) {
            for (DataType a : dArgs) hash = mixInt(hash, a != null ? a.toInt() : -1);
        }

        String[] sArgs = slot.getSArgs();
        hash = mixInt(hash, sArgs != null ? sArgs.length : 0);
        if (sArgs != null) {
            for (String a : sArgs) hash = mixString(hash, a);
        }

        return hash;
    }

    /**
     * Compute a model identity hash from output names, external input keys, and
     * a deterministic structural fingerprint of the plan's compiled slots.
     *
     * <p>Output names, external input keys and slot count alone are NOT enough:
     * two structurally different graphs can share the same requested outputs,
     * the same external input keys and the same slot count while compiling to
     * different plan bytes — e.g. {@code add_scalar(permute(reshape(x)))} and
     * {@code mul_scalar(slice(reshape(x)))} can both take one external input,
     * both produce one output named "out", and both compile to exactly 3 slots.
     * Folding in each slot's op name, frozen arguments (iArgs/tArgs/bArgs/dArgs/
     * sArgs) and input/output wiring (in execution order) makes the hash a true
     * structural fingerprint: only graphs that would actually compile to the
     * same plan bytes can now share an identity key. See
     * {@link #mixSlotStructure(long, DynamicShapeSlot)} for exactly what is (and
     * — deliberately — is not) mixed in from each slot.
     *
     * <p>Slots are hashed in plan (execution) order, which
     * {@code DynamicShapePlanCompiler.compile()} derives deterministically from
     * graph topology — the same model compiled in a different JVM produces the
     * same slot order and the same per-slot fields, so the same model always
     * yields the same hash across JVMs/runs (the whole point of the model
     * identity index: cross-JVM plan reuse without compiling first).
     *
     * @param requestedOutputs output variable names
     * @param externalInputKeys external input names (constants, variables, placeholders)
     * @param slots the plan's pre-compiled slot descriptors, in execution order
     * @return FNV-1a hash of the sorted output names + input keys + per-slot structural fingerprint
     */
    public static long computeModelIdentityHash(Set<String> requestedOutputs, String[] externalInputKeys, DynamicShapeSlot[] slots) {
        long hash = 0xcbf29ce484222325L; // FNV-1a offset basis
        // Sort outputs for determinism
        List<String> sortedOutputs = new ArrayList<>(requestedOutputs);
        Collections.sort(sortedOutputs);
        for (String name : sortedOutputs) {
            hash = mixString(hash, name);
        }
        // Mix in external input keys (already ordered by compiler)
        if (externalInputKeys != null) {
            for (String key : externalInputKeys) {
                if (key == null) continue;
                hash = mixString(hash, key);
            }
        }
        // Mix in structural slot count to distinguish graphs with different topology
        // but identical variable names (e.g. rank-3 vs rank-2 logits graphs).
        int numSlots = slots != null ? slots.length : 0;
        hash = mixInt(hash, numSlots);
        // Mix in a deterministic structural fingerprint of every slot — op identity,
        // frozen arguments, and input/output wiring — so graphs that share output
        // names, external input keys and slot count but compile to different plan
        // bytes (different ops/args/wiring) no longer collide. See the javadoc above.
        if (slots != null) {
            for (DynamicShapeSlot slot : slots) {
                hash = mixSlotStructure(hash, slot);
            }
        }
        // NOTE: deliberately NOT mixing in GraphExecutionMode. Proven mode-independent:
        // DynamicShapePlanCompiler.compile() has zero GraphExecutionMode references, so the
        // slot structure (and therefore plan.serialize() bytes) this hashes is identical
        // regardless of which lane the plan will run under. The one place mode-dependent
        // compilation really happens is the NATIVE compile stage, downstream of this Java
        // disk-cache layer, and that stage is already correctly isolated per mode by
        // NativePlanCache::Key::graphExecutionMode (libnd4j/include/graph/NativePlanCache.h:73).
        // See ADR-0115 "Tier 0 comes free" section for the full trace.
        // Mix in DSP version so serialization format changes auto-invalidate the index.
        hash = mixInt(hash, CURRENT_DSP_VERSION);
        // Mix in per-build native fingerprint so index entries created by an older .so
        // never collide with (or shadow) entries for the current .so build.
        hash = mixString(hash, getNativeBuildFingerprint());
        return hash;
    }

    /**
     * Try to load plan bytes using model identity (output names + external input
     * keys + per-slot structural fingerprint — see
     * {@link #computeModelIdentityHash(Set, String[], DynamicShapeSlot[])}).
     * This enables cross-JVM plan reuse without needing to compile the native
     * plan first (the Java-side slot array has already been compiled by
     * {@code DynamicShapePlanCompiler.compile()} by the time this is called).
     *
     * <p>Looks up the model identity index file ({@code dsp_model_<hash>.idx}),
     * which maps to the structure hash of the cached plan bytes.</p>
     *
     * @param requestedOutputs output variable names
     * @param externalInputKeys external input names
     * @param slots the plan's pre-compiled slot descriptors, in execution order
     * @return cached plan bytes, or {@code null} on miss
     */
    public static byte[] tryLoadByModelIdentity(Set<String> requestedOutputs, String[] externalInputKeys, DynamicShapeSlot[] slots) {
        if (!isEnabled() || isForceRecompile()) return null;

        long modelHash = computeModelIdentityHash(requestedOutputs, externalInputKeys, slots);
        String idxName = "dsp_model_" + hashToHex(modelHash) + ".idx";

        // Check override dir first, then cache dir.
        // The index holds one structure hash per line: a single model identity
        // legitimately maps to multiple valid plans (one per distinct input shape,
        // e.g. one per encoded prompt length), so every recorded candidate is tried
        // in stored order until one validates.
        for (String dir : new String[]{getOverrideDir(), getCacheDir()}) {
            File idxFile = new File(dir, idxName);
            if (!idxFile.exists()) continue;

            try {
                List<Long> candidates = new ArrayList<>();
                for (String line : Files.readAllLines(idxFile.toPath())) {
                    String trimmed = line.trim();
                    if (trimmed.isEmpty()) continue;
                    candidates.add(Long.parseUnsignedLong(trimmed, 16));
                }
                for (long structureHash : candidates) {
                    byte[] bytes = tryLoadByHash(structureHash);
                    if (bytes != null) {
                        log.info("DSP disk cache: model identity HIT — loaded plan via index dsp_model_{}",
                                hashToHex(modelHash));
                        return bytes;
                    }
                }
            } catch (IOException | NumberFormatException e) {
                log.debug("DSP disk cache: failed to read model index {}: {}", idxName, e.getMessage());
            }
        }

        return null;
    }

    /**
     * Store the model identity → structure hash mapping.
     *
     * <p>A single model identity legitimately maps to multiple valid plans (one per
     * distinct input shape, e.g. one per encoded prompt length). Existing hashes are
     * preserved, the newly validated hash is recorded first (most recently used), and
     * the set is bounded so the index cannot grow without limit. Without this merge,
     * an index entry written by an older shape permanently shadows newer valid plans:
     * every generation loads the stale bytes, fails structure validation, and pays a
     * full recompile.</p>
     *
     * @param requestedOutputs output variable names
     * @param externalInputKeys external input names
     * @param slots the plan's pre-compiled slot descriptors, in execution order — see
     *              {@link #computeModelIdentityHash(Set, String[], DynamicShapeSlot[])}
     * @param structureHash the structure hash of the freshly compiled plan bytes to record
     */
    public static void storeModelIdentityIndex(Set<String> requestedOutputs, String[] externalInputKeys,
                                               DynamicShapeSlot[] slots, long structureHash) {
        if (!isEnabled()) return;

        long modelHash = computeModelIdentityHash(requestedOutputs, externalInputKeys, slots);
        String idxName = "dsp_model_" + hashToHex(modelHash) + ".idx";
        String cacheDir = getCacheDir();

        if (!ensureCacheDir(cacheDir)) return;

        final int maxEntries = 64;
        Set<Long> hashes = new LinkedHashSet<>();
        hashes.add(structureHash);
        File idxFile = new File(cacheDir, idxName);
        if (idxFile.exists()) {
            try {
                for (String line : Files.readAllLines(idxFile.toPath())) {
                    String trimmed = line.trim();
                    if (trimmed.isEmpty()) continue;
                    hashes.add(Long.parseUnsignedLong(trimmed, 16));
                    if (hashes.size() >= maxEntries) break;
                }
            } catch (IOException | NumberFormatException e) {
                log.debug("DSP disk cache: failed to read model index {}: {}", idxName, e.getMessage());
            }
        }

        long pid = ProcessHandle.current().pid();
        long tid = Thread.currentThread().getId();
        String tmpSuffix = ".tmp." + pid + "." + tid;

        try {
            Path idxTmp = new File(cacheDir, idxName + tmpSuffix).toPath();
            Path idxFinal = new File(cacheDir, idxName).toPath();
            StringBuilder body = new StringBuilder();
            int written = 0;
            for (long hash : hashes) {
                body.append(hashToHex(hash)).append('\n');
                if (++written >= maxEntries) break;
            }
            Files.writeString(idxTmp, body.toString());
            Files.move(idxTmp, idxFinal, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } catch (IOException e) {
            log.debug("DSP disk cache: failed to write model index {}: {}", idxName, e.getMessage());
        }
    }

    // ── Utilities ──────────────────────────────────────────────────────────

    /**
     * Delete a specific cached entry (both .bin and .meta).
     */
    public static void invalidate(long structureHash) {
        String cacheDir = getCacheDir();
        try {
            Files.deleteIfExists(new File(cacheDir, binFileName(structureHash)).toPath());
            Files.deleteIfExists(new File(cacheDir, metaFileName(structureHash)).toPath());
        } catch (IOException e) {
            log.warn("DSP disk cache: failed to invalidate dsp_{}: {}",
                    hashToHex(structureHash), e.getMessage());
        }
    }

    /**
     * List all cached structure hashes.
     */
    public static List<String> listCachedHashes() {
        List<String> hashes = new ArrayList<>();
        File dir = new File(getCacheDir());
        if (!dir.isDirectory()) return hashes;

        File[] files = dir.listFiles((d, name) -> name.startsWith("dsp_") && name.endsWith(".bin")
                && !name.contains(".tmp.") && !name.contains("model_"));
        if (files != null) {
            for (File f : files) {
                String name = f.getName();
                // Extract hash from "dsp_<16hex>.bin"
                String hash = name.substring(4, name.length() - 4);
                hashes.add(hash);
            }
        }
        return hashes;
    }

    // ── Inventory and purge (DiskCaches) ───────────────────────────────────

    /** Tier name of this cache in {@link DiskCaches} reports. */
    public static final String TIER = "dsp_plan";

    /** A temp file younger than this may belong to a live writer (tmp + rename). */
    private static final long TEMP_FILE_GRACE_MILLIS = 60L * 60L * 1000L;

    /** The writable cache directory (the override directory is read-only and never inventoried). */
    public static List<String> cacheDirectories() {
        return Collections.singletonList(getCacheDir());
    }

    /**
     * Every entry of the writable cache directory: one per plan ({@code .bin} +
     * {@code .meta}), per model index and per leftover temp file. A plan is
     * stale when its sidecar is missing, records another DSP serialization
     * version, or another native build (the exact checks {@link #exists}
     * applies); a model index is stale when none of its plans is live. The op
     * label is the plan's requested-output set.
     */
    public static List<DiskCaches.Entry> inventory() {
        List<DiskCaches.Entry> entries = new ArrayList<>();
        File dir = new File(getCacheDir());
        File[] files = dir.listFiles();
        if (files == null) return entries;

        Map<String, List<File>> plans = new LinkedHashMap<>();
        List<File> indexes = new ArrayList<>();
        long now = System.currentTimeMillis();
        for (File f : files) {
            if (!f.isFile()) continue;
            String name = f.getName();
            if (name.contains(".tmp.")) {
                if (name.startsWith("dsp_") && now - f.lastModified() > TEMP_FILE_GRACE_MILLIS) {
                    entries.add(new DiskCaches.Entry(name, "", f.length(), "temp",
                            Collections.singletonList(f.getPath())));
                }
                continue;
            }
            if (name.startsWith("dsp_model_") && name.endsWith(".idx")) {
                indexes.add(f);
            } else if (name.startsWith("dsp_") && name.length() >= 4 + 16 + 4
                    && name.substring(4, 20).matches("[0-9a-f]{16}")
                    && (name.equals("dsp_" + name.substring(4, 20) + ".bin")
                        || name.equals("dsp_" + name.substring(4, 20) + ".meta"))) {
                // dsp_<16hex>.bin / dsp_<16hex>.meta
                plans.computeIfAbsent(name.substring(4, 20), k -> new ArrayList<>()).add(f);
            }
        }

        Set<String> livePlans = new LinkedHashSet<>();
        String fingerprint = getNativeBuildFingerprint();
        for (Map.Entry<String, List<File>> plan : plans.entrySet()) {
            String hash = plan.getKey();
            File metaFile = new File(dir, "dsp_" + hash + ".meta");
            String reason;
            String op = "";
            if (!metaFile.isFile()) {
                reason = "no-meta";
            } else {
                Map<String, String> meta = readMetaFields(metaFile);
                op = meta.getOrDefault("outputSet", "");
                int version = readMetaVersion(metaFile);
                if (version > 0 && version != CURRENT_DSP_VERSION) {
                    reason = "dsp-version";
                } else if (!fingerprint.equals(readMetaFingerprint(metaFile))) {
                    reason = "native-build";
                } else if (!new File(dir, "dsp_" + hash + ".bin").isFile()) {
                    reason = "no-plan-bytes";
                } else {
                    reason = "";
                    livePlans.add(hash);
                }
            }
            long bytes = 0;
            List<String> paths = new ArrayList<>();
            for (File f : plan.getValue()) {
                bytes += f.length();
                paths.add(f.getPath());
            }
            entries.add(new DiskCaches.Entry(hash, op, bytes, reason, paths));
        }

        for (File idx : indexes) {
            boolean anyLive = false;
            try {
                for (String line : Files.readAllLines(idx.toPath())) {
                    String trimmed = line.trim();
                    if (!trimmed.isEmpty() && livePlans.contains(trimmed)) {
                        anyLive = true;
                        break;
                    }
                }
            } catch (IOException e) {
                // unreadable index: stale below
            }
            entries.add(new DiskCaches.Entry(idx.getName(), "<model-index>", idx.length(),
                    anyLive ? "" : "dangling-index", Collections.singletonList(idx.getPath())));
        }
        return entries;
    }

    /**
     * Remove entries of the writable cache directory.
     *
     * @param scope  {@link DiskCaches#SCOPE_ALL}, {@link DiskCaches#SCOPE_STALE} or {@link DiskCaches#SCOPE_OP}
     * @param opName the requested-output set scope op removes
     * @return bytes removed
     */
    public static long purge(String scope, String opName) {
        long removed = 0;
        int removedEntries = 0;
        for (DiskCaches.Entry e : inventory()) {
            boolean selected = DiskCaches.SCOPE_ALL.equals(scope)
                    || (DiskCaches.SCOPE_STALE.equals(scope) && e.isStale())
                    || (DiskCaches.SCOPE_OP.equals(scope) && e.getOp().equals(opName));
            if (!selected) continue;
            boolean any = false;
            for (String path : e.getFiles()) {
                File f = new File(path);
                long size = f.length();
                try {
                    if (Files.deleteIfExists(f.toPath())) {
                        removed += size;
                        any = true;
                    }
                } catch (IOException ex) {
                    log.warn("DSP disk cache: failed to purge {}: {}", path, ex.getMessage());
                }
            }
            if (any) removedEntries++;
        }
        log.info("DSP disk cache: purged {} entries ({} bytes) with scope {}", removedEntries, removed, scope);
        return removed;
    }

    private static Map<String, String> readMetaFields(File metaFile) {
        Map<String, String> fields = new HashMap<>();
        try (BufferedReader reader = new BufferedReader(new FileReader(metaFile))) {
            String line;
            while ((line = reader.readLine()) != null) {
                int eq = line.indexOf('=');
                if (eq > 0) fields.put(line.substring(0, eq), line.substring(eq + 1));
            }
        } catch (IOException e) {
            // unreadable meta: no fields
        }
        return fields;
    }

    /**
     * Create the cache directory recursively (mirrors TritonGraphBackend_cache.cpp::ensureDiskCacheDir).
     */
    public static boolean ensureCacheDir(String dir) {
        File d = new File(dir);
        if (d.isDirectory()) return true;
        return d.mkdirs();
    }
}
