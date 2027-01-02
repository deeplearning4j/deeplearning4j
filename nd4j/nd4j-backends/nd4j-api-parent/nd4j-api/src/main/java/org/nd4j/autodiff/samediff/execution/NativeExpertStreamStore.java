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

import lombok.Builder;
import lombok.Getter;
import lombok.NonNull;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.nio.file.Path;
import java.util.Collections;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Managed Java handle to a native {@code libnd4j} {@code ExpertStreamStore} for NVMe SSD
 * Mixture-of-Experts weight offloading.
 *
 * <p>Supports both:</p>
 * <ul>
 *   <li><b>Discrete GPU 3-tier ({@link TierMode#DISCRETE_3TIER}):</b>
 *       Tier-0 VRAM resident slot pool &larr; Tier-1 pinned host RAM warm cache &larr;
 *       Tier-2 NVMe SSD cold shards ({@code io_uring} + {@code O_DIRECT} + optional dual-NVMe mirror ring).</li>
 *   <li><b>Unified Memory / CPU 2-tier ({@link TierMode#UNIFIED_2TIER}, {@link TierMode#CPU_2TIER}):</b>
 *       Tier-0 unified/aligned RAM slot pool &larr; Tier-2 NVMe SSD (zero PCIe copy).</li>
 * </ul>
 * <p>Referenced by {@link org.nd4j.linalg.api.ops.impl.transforms.custom.MoeStreamFfn} via its opaque
 * {@code getStoreId()} handle so SameDiff graphs and {@code NativeDynamicShapePlan} replay stay
 * allocation-free and shape-stable.</p>
 */
public final class NativeExpertStreamStore implements AutoCloseable {

    /** Memory hierarchy mode matching C++ {@code sd::execution::ExpertTierMode}. */
    public enum TierMode {
        AUTO(0),
        DISCRETE_3TIER(1),
        UNIFIED_2TIER(2),
        CPU_2TIER(3);

        @Getter
        private final int code;

        TierMode(int code) {
            this.code = code;
        }

        public static TierMode fromCode(int code) {
            for (TierMode m : values()) {
                if (m.code == code) return m;
            }
            return AUTO;
        }
    }

    /** Configuration for creating a {@link NativeExpertStreamStore}. */
    @Getter
    @Builder(toBuilder = true)
    public static final class Config {
        @Builder.Default private final TierMode tierMode = TierMode.AUTO;
        @Builder.Default private final long deviceCacheBytes = 4L << 30;
        @Builder.Default private final long hostCacheBytes = 8L << 30;
        @Builder.Default private final long memoryFloorBytes = 2L << 30;
        @Builder.Default private final boolean useIoUring = true;
        @Builder.Default private final boolean useODirect = true;
        @Builder.Default private final boolean apstKeepAlive = false;
        private final Path mirrorDir;
        @Builder.Default private final int mirrorHeadPpm = 4500;
        @Builder.Default private final int mirrorMinExperts = 4;
        private final Path histogramPath;
        @Builder.Default private final boolean autoHistogram = false;
        @Builder.Default private final long autoHistogramFlushTokens = 25_000L;
        @Builder.Default private final boolean carEnabled = false;
        @Builder.Default private final float carTau0 = 0.08f;
        @Builder.Default private final float carTau = 0.42f;
        @Builder.Default private final int carMaxTokens = 16;
        @Builder.Default private final int deviceId = 0;
    }

    /** File-backed descriptor for one expert weight piece (gate, up/gate_up, or down). */
    @Getter
    @Builder
    public static final class PieceSpec {
        @NonNull private final String shardPath;
        private final long baseOffsetBytes;
        private final long expertStrideBytes;
        private final long pieceBytes;
        private final long rows;
        private final long rowBytes;
        @Builder.Default private final int quantType = -1;
        @Builder.Default private final DataType dataType = DataType.UINT8;
    }

    /** File-backed descriptor for one routed MoE layer. */
    @Getter
    @Builder
    public static final class LayerSpec {
        private final int layerIdx;
        private final int numExperts;
        private final int topK;
        private final long dIn;
        private final long hExp;
        private final boolean fusedGateUp;
        private final PieceSpec gate;
        @NonNull private final PieceSpec up;
        @NonNull private final PieceSpec down;
    }

    /** Snapshot of live native store telemetry. */
    @Getter
    public static final class Stats {
        private final TierMode effectiveTierMode;
        private final int ioBackendCode;
        private final int totalDeviceSlots;
        private final int activeDeviceSlots;
        private final int totalHostSlots;
        private final int activeHostSlots;
        private final long devicePoolBytes;
        private final long hostPoolBytes;
        private final long releasedDeviceBytes;
        private final long tier0Hits;
        private final long tier1HostHits;
        private final long tier2SsdMisses;
        private final long ssdBytesRead;
        private final long hostH2dBytes;
        private final long ssdReadMicros;
        private final long h2dTransferMicros;
        private final long prefetchLoads;
        private final long prefetchHits;
        private final long carSubstitutions;
        private final long overlapWaves;
        private final long multiWaveSplits;
        private final long mirrorRingReads;
        private final String rawJson;

        private Stats(String json) {
            this.rawJson = json != null ? json : "{}";
            this.effectiveTierMode = TierMode.fromCode((int) extractLong(rawJson, "effectiveTierMode", 0));
            this.ioBackendCode = (int) extractLong(rawJson, "ioBackendCode", 0);
            this.totalDeviceSlots = (int) extractLong(rawJson, "totalDeviceSlots", 0);
            this.activeDeviceSlots = (int) extractLong(rawJson, "activeDeviceSlots", 0);
            this.totalHostSlots = (int) extractLong(rawJson, "totalHostSlots", 0);
            this.activeHostSlots = (int) extractLong(rawJson, "activeHostSlots", 0);
            this.devicePoolBytes = extractLong(rawJson, "devicePoolBytes", 0);
            this.hostPoolBytes = extractLong(rawJson, "hostPoolBytes", 0);
            this.releasedDeviceBytes = extractLong(rawJson, "releasedDeviceBytes", 0);
            this.tier0Hits = extractLong(rawJson, "tier0Hits", 0);
            this.tier1HostHits = extractLong(rawJson, "tier1HostHits", 0);
            this.tier2SsdMisses = extractLong(rawJson, "tier2SsdMisses", 0);
            this.ssdBytesRead = extractLong(rawJson, "ssdBytesRead", 0);
            this.hostH2dBytes = extractLong(rawJson, "hostH2dBytes", 0);
            this.ssdReadMicros = extractLong(rawJson, "ssdReadMicros", 0);
            this.h2dTransferMicros = extractLong(rawJson, "h2dTransferMicros", 0);
            this.prefetchLoads = extractLong(rawJson, "prefetchLoads", 0);
            this.prefetchHits = extractLong(rawJson, "prefetchHits", 0);
            this.carSubstitutions = extractLong(rawJson, "carSubstitutions", 0);
            this.overlapWaves = extractLong(rawJson, "overlapWaves", 0);
            this.multiWaveSplits = extractLong(rawJson, "multiWaveSplits", 0);
            this.mirrorRingReads = extractLong(rawJson, "mirrorRingReads", 0);
        }

        public long totalDemandLookups() {
            return tier0Hits + tier1HostHits + tier2SsdMisses;
        }

        public double tier0HitRate() {
            long total = totalDemandLookups();
            return total == 0 ? 1.0 : (double) tier0Hits / (double) total;
        }

        public double ssdAvoidanceRate() {
            long total = totalDemandLookups();
            return total == 0 ? 1.0 : (double) (tier0Hits + tier1HostHits) / (double) total;
        }

        public double effectiveSsdBandwidthGiBPerSec() {
            if (ssdReadMicros <= 0 || ssdBytesRead <= 0) return 0.0;
            double seconds = ssdReadMicros / 1_000_000.0;
            return (ssdBytesRead / (1024.0 * 1024.0 * 1024.0)) / seconds;
        }

        public String ioBackendName() {
            switch (ioBackendCode) {
                case 6: return "parallel_pread_dual_mirror";
                case 5: return "parallel_pread";
                case 4: return "win32_iocp_dual_mirror";
                case 3: return "win32_iocp";
                case 2: return "io_uring_dual_mirror";
                case 1: return "io_uring_single";
                default: return "pread";
            }
        }

        private static long extractLong(String json, String key, long defaultVal) {
            Pattern p = Pattern.compile("\"" + key + "\"\\s*:\\s*(-?[0-9]+)");
            Matcher m = p.matcher(json);
            return m.find() ? Long.parseLong(m.group(1)) : defaultVal;
        }

        @Override
        public String toString() {
            return String.format(
                    "ExpertStreamStats[tier=%s, io=%s, devSlots=%d/%d (%.1f MiB), hostSlots=%d/%d (%.1f MiB), "
                            + "hits(T0/T1/SSD)=%d/%d/%d (T0=%.1f%%, noSSD=%.1f%%), ssd=%.2f MiB (%.2f GiB/s), "
                            + "overlapWaves=%d, multiWaves=%d, mirrorReads=%d, carSubs=%d]",
                    effectiveTierMode, ioBackendName(),
                    activeDeviceSlots, totalDeviceSlots, devicePoolBytes / (1024.0 * 1024.0),
                    activeHostSlots, totalHostSlots, hostPoolBytes / (1024.0 * 1024.0),
                    tier0Hits, tier1HostHits, tier2SsdMisses,
                    tier0HitRate() * 100.0, ssdAvoidanceRate() * 100.0,
                    ssdBytesRead / (1024.0 * 1024.0), effectiveSsdBandwidthGiBPerSec(),
                    overlapWaves, multiWaveSplits, mirrorRingReads, carSubstitutions);
        }
    }

    /** Java-side registry linking active storeIds to their owning NativeExpertStreamStore for lifecycle/telemetry. */
    private static final Map<Long, NativeExpertStreamStore> ACTIVE_STORES = new ConcurrentHashMap<>();

    @Getter private final long storeId;
    @Getter private final Config config;
    private final Set<Integer> registeredLayers = ConcurrentHashMap.newKeySet();
    private final AtomicBoolean closed = new AtomicBoolean(false);
    private volatile boolean finalized = false;

    private NativeExpertStreamStore(long storeId, Config config) {
        this.storeId = storeId;
        this.config = config;
    }

    /** Create and register a new native {@code ExpertStreamStore}. */
    public static NativeExpertStreamStore create(@NonNull Config config) {
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        long id = ops.createExpertStreamStore(
                config.getTierMode().getCode(),
                config.getDeviceCacheBytes(),
                config.getHostCacheBytes(),
                config.getMemoryFloorBytes(),
                config.isUseIoUring(),
                config.isUseODirect(),
                config.isApstKeepAlive(),
                config.getMirrorDir() != null ? config.getMirrorDir().toAbsolutePath().toString() : "",
                config.getMirrorHeadPpm(),
                config.getMirrorMinExperts(),
                config.getHistogramPath() != null ? config.getHistogramPath().toAbsolutePath().toString() : "",
                config.isAutoHistogram(),
                config.getAutoHistogramFlushTokens(),
                config.isCarEnabled(),
                config.getCarTau0(),
                config.getCarTau(),
                config.getCarMaxTokens(),
                config.getDeviceId());
        if (id <= 0L) {
            throw new IllegalStateException("Native createExpertStreamStore failed (returned storeId=" + id + ")");
        }
        NativeExpertStreamStore handle = new NativeExpertStreamStore(id, config);
        ACTIVE_STORES.put(id, handle);
        return handle;
    }

    /** Lookup an active Java handle by native {@code storeId} (or {@code null} if unregistered/closed). */
    public static NativeExpertStreamStore lookup(long storeId) {
        return ACTIVE_STORES.get(storeId);
    }

    /** Register one MoE layer's cold shard descriptors before {@link #finalizeLayout()}. */
    public void registerLayer(@NonNull LayerSpec spec) {
        ensureOpen();
        if (!spec.isFusedGateUp() && spec.getGate() == null) {
            throw new IllegalArgumentException("Layer " + spec.getLayerIdx() + " requires gate PieceSpec when fusedGateUp=false");
        }
        PieceSpec g = spec.getGate();
        PieceSpec u = spec.getUp();
        PieceSpec d = spec.getDown();
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        int rc = ops.registerExpertStreamLayer(
                storeId,
                spec.getLayerIdx(),
                spec.getNumExperts(),
                spec.getTopK(),
                spec.getDIn(),
                spec.getHExp(),
                spec.isFusedGateUp(),
                g != null ? g.getShardPath() : "",
                g != null ? g.getBaseOffsetBytes() : 0L,
                g != null ? g.getExpertStrideBytes() : 0L,
                g != null ? g.getPieceBytes() : 0L,
                g != null ? g.getRows() : 0L,
                g != null ? g.getRowBytes() : 0L,
                g != null ? g.getQuantType() : -1,
                g != null ? g.getDataType().toInt() : DataType.UINT8.toInt(),
                u.getShardPath(),
                u.getBaseOffsetBytes(),
                u.getExpertStrideBytes(),
                u.getPieceBytes(),
                u.getRows(),
                u.getRowBytes(),
                u.getQuantType(),
                u.getDataType().toInt(),
                d.getShardPath(),
                d.getBaseOffsetBytes(),
                d.getExpertStrideBytes(),
                d.getPieceBytes(),
                d.getRows(),
                d.getRowBytes(),
                d.getQuantType(),
                d.getDataType().toInt());
        if (rc != 0) {
            throw new IllegalStateException("registerExpertStreamLayer failed for layer "
                    + spec.getLayerIdx() + " (rc=" + rc + ")");
        }
        registeredLayers.add(spec.getLayerIdx());
    }

    /** Allocate device/host slot pools, open shards/mirrors, start io_uring, and seed histogram. */
    public void finalizeLayout() {
        ensureOpen();
        if (finalized) return;
        NativeOps ops = NativeOpsHolder.getInstance().getDeviceNativeOps();
        int rc = ops.finalizeExpertStreamStore(storeId);
        if (rc != 0) {
            throw new IllegalStateException("finalizeExpertStreamStore failed for storeId=" + storeId + " (rc=" + rc + ")");
        }
        finalized = true;
    }

    public boolean hasLayer(int layerIdx) {
        return registeredLayers.contains(layerIdx);
    }

    public Set<Integer> getRegisteredLayers() {
        return Collections.unmodifiableSet(registeredLayers);
    }

    public boolean isFinalized() {
        return finalized;
    }

    public boolean isClosed() {
        return closed.get();
    }

    /** Submit non-blocking speculative prefetch of predicted experts for {@code layerIdx}. */
    public int prefetchLayer(int layerIdx, @NonNull int[] expertIds, int maxLoads) {
        ensureOpen();
        if (expertIds.length == 0 || maxLoads <= 0) return 0;
        return NativeOpsHolder.getInstance().getDeviceNativeOps()
                .prefetchExpertStreamLayer(storeId, layerIdx, expertIds, expertIds.length, maxLoads);
    }

    /** Seed Tier-0 / Tier-1 cache from an expert frequency histogram file. */
    public int seedFromHistogram(@NonNull Path histogramPath) {
        ensureOpen();
        return NativeOpsHolder.getInstance().getDeviceNativeOps()
                .seedExpertStreamHistogram(storeId, histogramPath.toAbsolutePath().toString());
    }

    /** Atomically EMA-blend and save the live decode route histogram. */
    public boolean saveHistogram(@NonNull Path histogramPath) {
        ensureOpen();
        return NativeOpsHolder.getInstance().getDeviceNativeOps()
                .saveExpertStreamHistogram(storeId, histogramPath.toAbsolutePath().toString()) == 0;
    }

    /** Release up to {@code bytesToRelease} from unleased Tier-0 slots under memory pressure. */
    public long releaseBytes(long bytesToRelease) {
        ensureOpen();
        return NativeOpsHolder.getInstance().getDeviceNativeOps()
                .releaseExpertStreamBytes(storeId, bytesToRelease);
    }

    /** Restore previously released Tier-0 capacity back to the configured grant. */
    public void restoreCapacity() {
        ensureOpen();
        NativeOpsHolder.getInstance().getDeviceNativeOps().restoreExpertStreamCapacity(storeId);
    }

    /** Update decode-only bounded Cache-Aware Routing (CAR) parameters at runtime. */
    public void setCarConfig(boolean enabled, float tau0, float tau, int maxTokens) {
        ensureOpen();
        NativeOpsHolder.getInstance().getDeviceNativeOps()
                .setExpertStreamCarConfig(storeId, enabled, tau0, tau, maxTokens);
    }

    /**
     * Restrict active token rows processed by {@code moe_stream_ffn} to {@code [0, maxTokens)}
     * (pass {@code <= 0} to clear the limit). Used around padded fixed-chunk prefill so trailing
     * pad rows bypass expert routing, NVMe reads, and Tier-0 eviction without breaking frozen DSP plans.
     */
    public void setActiveTokenLimit(int maxTokens) {
        if (closed.get()) {
            return;
        }
        NativeOpsHolder.getInstance().getDeviceNativeOps()
                .setExpertStreamActiveTokenLimit(storeId, maxTokens);
    }

    /** Read a snapshot of live native counters and tier configuration. */
    public Stats getStats() {
        if (closed.get()) {
            return new Stats("{}");
        }
        String json = NativeOpsHolder.getInstance().getDeviceNativeOps().getExpertStreamStoreStatsJson(storeId);
        return new Stats(json);
    }

    private void ensureOpen() {
        if (closed.get()) {
            throw new IllegalStateException("NativeExpertStreamStore (id=" + storeId + ") is already closed");
        }
    }

    @Override
    public void close() {
        if (closed.compareAndSet(false, true)) {
            ACTIVE_STORES.remove(storeId);
            NativeOpsHolder.getInstance().getDeviceNativeOps().destroyExpertStreamStore(storeId);
        }
    }
}
