/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_EXPERT_STREAM_STORE_H
#define LIBND4J_EXPERT_STREAM_STORE_H

#include <array/NDArray.h>
#include <execution/LaunchContext.h>
#include <system/common.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sd {
namespace execution {

/**
 * Memory tiering mode for NVMe SSD Mixture-of-Experts weight streaming.
 *
 *  - AUTO: probes CUDA integrated/unified memory attributes on GPU builds
 *          (unified APU/SoC -> UNIFIED_2TIER, discrete PCIe GPU -> DISCRETE_3TIER);
 *          uses CPU_2TIER on CPU builds.
 *  - DISCRETE_3TIER: Tier-0 VRAM slot pool <- Tier-1 pinned host RAM warm cache <- Tier-2 NVMe SSD.
 *  - UNIFIED_2TIER:  Tier-0 unified/managed slot pool <- Tier-2 NVMe SSD (zero PCIe copy).
 *  - CPU_2TIER:      Tier-0 4 KiB-aligned RAM slot pool <- Tier-2 NVMe SSD.
 */
enum class ExpertTierMode : int {
    AUTO = 0,
    DISCRETE_3TIER = 1,
    UNIFIED_2TIER = 2,
    CPU_2TIER = 3,
};

/** Configuration for a native ExpertStreamStore instance. */
struct SD_LIB_EXPORT ExpertStreamConfig {
    ExpertTierMode tierMode = ExpertTierMode::AUTO;
    int64_t deviceCacheBytes = 4LL * 1024 * 1024 * 1024;   // Tier-0 VRAM / unified / RAM slot budget
    int64_t hostCacheBytes = 8LL * 1024 * 1024 * 1024;     // Tier-1 pinned host warm cache (DISCRETE_3TIER)
    int64_t memoryFloorBytes = 2LL * 1024 * 1024 * 1024;   // Host free-memory floor for dynamic release/restore
    bool useIoUring = true;                                 // Linux io_uring async I/O when available
    bool useODirect = true;                                 // O_DIRECT unbuffered reads with aligned bounce buffers
    bool apstKeepAlive = false;                             // Periodic 4 KiB direct read to prevent NVMe APST sleep
    std::string mirrorDir;                                  // Optional second NVMe mirror directory for dual-ring I/O
    int mirrorHeadPpm = 4500;                               // Share (in parts per 10,000) sent to primary ring (>= minExperts)
    int mirrorMinExperts = 4;                               // Minimum miss count before engaging dual-ring mirror split
    std::string histogramPath;                              // Optional .expert-histogram file for seeding + auto-EMA
    bool autoHistogram = false;                             // Track live decode route counts and persist EMA histogram
    int64_t autoHistogramFlushTokens = 25000;               // Auto-flush cadence in decode tokens
    bool carEnabled = false;                                // Opt-in decode-only bounded Cache-Aware Routing (default OFF)
    float carTau0 = 0.08f;                                  // Max relative score gap for rank-0 near-tie resident substitute
    float carTau = 0.42f;                                   // Max relative score gap for rank >= 1 resident substitute
    int carMaxTokens = 16;                                  // Maximum token count eligible for CAR (prefill stays 100% exact)
    int deviceId = 0;                                       // Target CUDA device ordinal (ignored on CPU)
};

/** File-backed byte layout of a single expert weight piece (gate, up/gate_up, or down). */
struct SD_LIB_EXPORT ExpertPieceDescriptor {
    std::string shardPath;          // Primary shard file path
    std::string mirrorPath;         // Optional mirror shard path (auto-derived from mirrorDir if empty)
    int64_t baseOffsetBytes = 0;    // Absolute byte offset of expert 0 in shardPath
    int64_t expertStrideBytes = 0;  // Byte distance between expert e and expert e+1 (usually == pieceBytes)
    int64_t pieceBytes = 0;         // Exact payload size of one expert's piece in bytes
    int64_t rows = 0;               // Logical row count (dim 1 of [E, rows, rowBytes/cols])
    int64_t rowBytes = 0;           // Byte width per row (for GGML-packed) or cols*sizeof(T) (for dense)
    int quantType = -1;             // GGML quant code (>= 0) or -1 for dense floating
    DataType dataType = DataType::UINT8;  // UINT8 for GGML-packed, or FLOAT32/HALF/BFLOAT16 for dense
};

/** File-backed layout descriptor for one routed MoE layer. */
struct SD_LIB_EXPORT ExpertLayerDescriptor {
    int layerIdx = 0;
    int numExperts = 0;
    int topK = 0;
    int64_t dIn = 0;
    int64_t hExp = 0;
    bool fusedGateUp = false;       // true -> gate+up fused in `up`; false -> separate `gate` + `up`
    ExpertPieceDescriptor gate;     // Unused when fusedGateUp == true
    ExpertPieceDescriptor up;       // Always present (either fused [2*hExp, ...] or separate [hExp, ...])
    ExpertPieceDescriptor down;     // Always present ([dIn, ...])
};

/** Live telemetry snapshot from an ExpertStreamStore. */
struct SD_LIB_EXPORT ExpertStreamStats {
    int effectiveTierMode = 0;
    int ioBackendCode = 0;          // 0 = pread, 1 = io_uring single-ring, 2 = io_uring dual-ring mirror
    int totalDeviceSlots = 0;
    int activeDeviceSlots = 0;
    int totalHostSlots = 0;
    int activeHostSlots = 0;
    int64_t devicePoolBytes = 0;
    int64_t hostPoolBytes = 0;
    int64_t releasedDeviceBytes = 0;
    int64_t tier0Hits = 0;          // Resident VRAM / unified / RAM hits (zero transfer)
    int64_t tier1HostHits = 0;      // Pinned host RAM hits streamed via PCIe H2D (zero SSD I/O)
    int64_t tier2SsdMisses = 0;     // Cold NVMe SSD reads
    int64_t ssdBytesRead = 0;
    int64_t hostH2dBytes = 0;
    int64_t ssdReadMicros = 0;
    int64_t h2dTransferMicros = 0;
    int64_t prefetchLoads = 0;
    int64_t prefetchHits = 0;
    int64_t carSubstitutions = 0;
    int64_t overlapWaves = 0;
    int64_t multiWaveSplits = 0;
    int64_t mirrorRingReads = 0;
};

/**
 * Internal device memory & async H2D abstraction implemented by CPU (default) and
 * CUDA (`ExpertStreamStoreCuda.cu`). Kept out of public ABI to avoid CUDA headers here.
 */
class ExpertDeviceBackend {
public:
    virtual ~ExpertDeviceBackend() = default;
    virtual bool isCuda() const = 0;
    virtual bool isUnifiedMemory(int deviceId) const = 0;
    virtual void* allocateDevice(size_t bytes, bool unified, int deviceId) = 0;
    virtual void freeDevice(void* ptr, bool unified, int deviceId) = 0;
    virtual void* allocatePinnedHost(size_t bytes) = 0;
    virtual void freePinnedHost(void* ptr) = 0;
    virtual bool copyH2DAsync(void* dstDevice, const void* srcHost, size_t bytes, int deviceId) = 0;
    virtual void recordH2DDone(int deviceId) = 0;
    virtual void waitH2DOnStream(LaunchContext* computeCtx, int deviceId) = 0;
    virtual void syncH2DHost(int deviceId) = 0;
    virtual void accumulateInto(LaunchContext* computeCtx, NDArray* dst, NDArray* src) = 0;
    virtual bool copyD2H(void* dstHost, const void* srcDevice, size_t bytes, LaunchContext* ctx) = 0;
    virtual bool copyH2DSync(void* dstDevice, const void* srcHost, size_t bytes, LaunchContext* ctx) = 0;
};

#if defined(SD_CUDA)
std::unique_ptr<ExpertDeviceBackend> createCudaExpertDeviceBackend();
#endif

/**
 * High-throughput NVMe SSD Mixture-of-Experts streaming store.
 *
 * Implements:
 *  - 3-tier (Discrete GPU: VRAM <- Pinned Host RAM <- NVMe) and 2-tier (Unified / CPU: RAM <- NVMe) residency
 *  - Size-classed fixed-slot pools exposing zero-copy NDArray views directly to moeIndexedFfnExtended
 *  - Linux io_uring + O_DIRECT + IORING_REGISTER_BUFFERS single-thread dispatcher with optional dual-NVMe mirror ring
 *  - Automatic pread fallback when io_uring / O_DIRECT is unavailable
 *  - Whole-window union leasing before CLOCK eviction + automatic wave splitting for wide prefill
 *  - Hit/miss split execution overlapping resident compute with async NVMe + H2D miss loading
 *  - Startup histogram seeding + live auto-EMA histogram persistence
 *  - Dynamic memory-floor releaseBytes() / restoreCapacity()
 *  - Opt-in decode-only bounded Cache-Aware Routing (CAR)
 */
class SD_LIB_EXPORT ExpertStreamStore {
public:
    explicit ExpertStreamStore(const ExpertStreamConfig& config);
    ~ExpertStreamStore();

    ExpertStreamStore(const ExpertStreamStore&) = delete;
    ExpertStreamStore& operator=(const ExpertStreamStore&) = delete;

    /** Register a routed MoE layer's file-backed shard descriptors before finalizeLayout(). */
    bool registerLayer(const ExpertLayerDescriptor& desc);

    /**
     * Allocate size-classed device (Tier-0) and optional pinned host (Tier-1) pools,
     * open shard/mirror file descriptors, initialize io_uring rings, and optionally
     * seed from `config.histogramPath`.
     */
    bool finalizeLayout();

    /** Execute a routed MoE FFN layer directly from the streaming store (supports hit/miss overlap & waves). */
    Status executeLayer(LaunchContext* context,
                        int layerIdx,
                        NDArray* x,
                        NDArray* topkIdx,
                        NDArray* topkWeights,
                        NDArray* routerProbsOpt,
                        NDArray* output,
                        int actKind,
                        float clampScale,
                        bool allowCar);

    /** Submit non-blocking speculative prefetch of predicted experts for nextLayerIdx into unleased slots. */
    int prefetchLayerAsync(int layerIdx, const int* expertIds, int count, int maxLoads);

    /** Seed Tier-0 (and Tier-1) cache from a histogram file (`layer expert weight` lines). Returns experts loaded. */
    int seedFromHistogram(const std::string& path);

    /** Atomically EMA-blend and save the live decode route histogram (`fsync` + `rename`). */
    bool saveHistogram(const std::string& path);

    /** Dynamically release up to `bytesToRelease` from unleased Tier-0 slots under memory pressure. */
    int64_t releaseBytes(int64_t bytesToRelease);

    /** Restore previously released Tier-0 capacity back to the configured grant. */
    void restoreCapacity();

    /** Copy a snapshot of live runtime counters and tier configuration. */
    ExpertStreamStats getStats() const;

    /** Update CAR parameters at runtime (safe between forward passes). */
    void setCarConfig(bool enabled, float tau0, float tau, int maxTokens);

    /**
     * Restrict active token rows processed by executeLayer() to `[0, maxTokens)` (passing `<= 0`
     * clears the limit). Used by fixed-chunk padded prefill so trailing pad tokens bypass expert
     * routing, NVMe I/O, and Tier-0 eviction without breaking frozen DSP plan shapes.
     */
    void setActiveTokenLimit(int maxTokens);

    /** Returns true if layout has been finalized and the store is ready for execution. */
    bool isFinalized() const;

    /** Global thread-safe registry mapping int64 storeId -> ExpertStreamStore for graph/DSP ops. */
    static int64_t registerStore(std::shared_ptr<ExpertStreamStore> store);
    static std::shared_ptr<ExpertStreamStore> lookupStore(int64_t storeId);
    static bool unregisterStore(int64_t storeId);

private:
    struct Impl;
    std::unique_ptr<Impl> _impl;
};

}  // namespace execution
}  // namespace sd

#endif  // LIBND4J_EXPERT_STREAM_STORE_H
