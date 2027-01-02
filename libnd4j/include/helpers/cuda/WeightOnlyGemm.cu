/* SPDX-License-Identifier: Apache-2.0 */
//
// Weight-only quantized GEMM on tensor cores (ADR 0123).
//
// z[rows, N] = x[rows, K] . dequant(W)[N, K]^T with mma.m16n8k16 through
// CUTLASS's SM80 warp-level primitive, which sm_80 and later — including sm_121
// — execute. A weight-format policy names the MMA element for the activation
// types it admits and feeds the MMA a lane's activations (NVFP4: tensor-core
// activations unchanged; FP8: quantized to E4M3); it loads a lane's packed weights,
// dequantizes them in registers with the format's exact arithmetic, and scales
// each output's sum. The MMA accumulates in the activations' aggregate type; z
// takes any float type. The mainloop is format-independent.
//
// Two kernels share the mainloop, the reduction and the split combine, so they
// produce bit-identical results. The direct kernel has every lane load its
// weights from global memory. On sm_90 and later, the bulk kernel has one
// thread copy the unit's whole weight tile into shared memory with bulk
// asynchronous copies (cp.async.bulk, completed on an mbarrier); lanes then read
// their weights from shared memory. For the formats that stage (kStaging), the
// launcher picks the bulk kernel for the shapes and row counts it was measured
// faster on (bulkStagingPays).
//
#include <helpers/WeightOnlyGemm.h>

#include <config.h>
#include <execution/AffinityManager.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/DspDiagnostics.h>
#include <helpers/CutlassHelper.h>
#include <helpers/DebugHelper.h>
#include <graph/gpu/CapturedDeviceScratch.h>
#include <helpers/shape.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <ops/declarable/helpers/modelopt_linear.h>
#include <ops/op_types.h>

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

#if HAVE_CUTLASS
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cutlass/cutlass.h>
#include <cutlass/arch/mma_sm80.h>
#include <cutlass/numeric_types.h>
#endif

#if HAVE_CUTLASS && (NOT_EXCLUDED(OP_modelopt_nvfp4_linear) || NOT_EXCLUDED(OP_modelopt_fp8_linear))
#define SD_WEIGHT_ONLY_GEMM_AVAILABLE 1
#else
#define SD_WEIGHT_ONLY_GEMM_AVAILABLE 0
#endif

// Bulk asynchronous copies need sm_90 or later. The bulk kernel compiles to a
// trap for older targets; the host never launches that code (ptxVersion check).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define SD_WEIGHT_ONLY_BULK_DEVICE 1
#else
#define SD_WEIGHT_ONLY_BULK_DEVICE 0
#endif

namespace sd {

#if SD_WEIGHT_ONLY_GEMM_AVAILABLE

using sd::device::WARP_SIZE;

// ─── Tile geometry (algorithm constants, ADR 0123) ──────────────────────────
//
// MMA fragment ownership (PTX m16n8k16): lane / 4 ("group") selects the A row
// and the B column, lane % 4 ("member") selects K positions. The 4 lanes of a
// group consume a chunk of kChunkDepth K elements; member m owns kLaneDepth of
// them, and in MMA step s the fragment K positions 2m, 2m+1, 2m+8, 2m+9 carry
// the member's K elements 4s .. 4s+3, at the chunk offset the format's
// laneOffset(m, s) gives. The same permutation is applied to A and B, so the
// MMA forms exactly the same products; the permutation only fixes the
// (deterministic, row-independent) accumulation order. It lets a lane read its
// weights of a chunk as whole 16-byte loads and its activations as one
// 4-element load per row and step.
static constexpr int kMmaRows = 16;
static constexpr int kMmaColumns = 8;
static constexpr int kMmaDepth = 16;
static constexpr int kLaneDepth = 32;
static constexpr int kChunkDepth = 4 * kLaneDepth;
static constexpr int kStepsPerChunk = kChunkDepth / kMmaDepth;
// Each warp computes kColumnTilesPerWarp adjacent 8-column tiles over its own
// fixed K range; the kSplitK warps of a block cover the whole K and reduce
// their partial tiles through shared memory in a fixed order. Decode GEMVs are
// latency-bound, so many small blocks beat register reuse: on GB10, 1 tile x 8
// warps reached 166-253 GB/s at the Qwen3.6-27B shapes against 130-195 GB/s for
// 4 x 4 and 80-112 GB/s for 8 x 4.
static constexpr int kColumnTilesPerWarp = 1;
static constexpr int kSplitK = 8;
static constexpr int kBlockThreads = kSplitK * WARP_SIZE;
static constexpr int kColumnsPerBlock = kColumnTilesPerWarp * kMmaColumns;

// The MMA's element for activation type X: the same bits as X, as CUTLASS
// spells them. X without a specialization is not a tensor-core element.
template <typename X>
struct TensorCoreElement {};
template <>
struct TensorCoreElement<bfloat16> {
  using type = cutlass::bfloat16_t;
};
template <>
struct TensorCoreElement<float16> {
  using type = cutlass::half_t;
};

template <typename X, typename = void>
struct IsTensorCoreElement : std::false_type {};
template <typename X>
struct IsTensorCoreElement<X, std::void_t<typename TensorCoreElement<X>::type>> : std::true_type {};

// The MMA accumulates, and the split-K partials are kept, in X's aggregate type.
template <typename X>
using WeightOnlyAccumulator = typename simdOps::AggregateType<X>::type;

// The MMA of activations X against a format's weights: both operands are the
// format's element for X.
template <typename X, typename Weights>
using WeightOnlyMma =
    cutlass::arch::Mma<cutlass::gemm::GemmShape<kMmaRows, kMmaColumns, kMmaDepth>, WARP_SIZE,
                       typename Weights::template Element<X>, cutlass::layout::RowMajor,
                       typename Weights::template Element<X>, cutlass::layout::ColumnMajor,
                       WeightOnlyAccumulator<X>, cutlass::layout::RowMajor, cutlass::arch::OpMultiplyAdd>;

// Four consecutive values, loaded or packed as one aligned vector: a lane's
// activations of one row and MMA step.
template <typename T>
struct alignas(4 * sizeof(T)) Quad {
  T values[4];
};

static bool alignedTo16(NDArray* array) {
  return reinterpret_cast<uintptr_t>(array->specialBuffer()) % 16 == 0;
}

// ─── Bulk asynchronous copies (sm_90+) ──────────────────────────────────────
//
// One thread arms an mbarrier with the byte count of a tile, issues the tile's
// cp.async.bulk copies (global -> shared, completing on the barrier), and every
// thread waits on the barrier's phase. The copies read the weights once, so they
// carry an L2 evict-first policy.
#if SD_WEIGHT_ONLY_BULK_DEVICE
static SD_DEVICE SD_INLINE uint32_t bulkSharedAddress(const void* pointer) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
}

static SD_DEVICE SD_INLINE void bulkInitBarrier(uint64_t* barrier) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bulkSharedAddress(barrier)), "r"(1) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

static SD_DEVICE SD_INLINE void bulkExpectBytes(uint64_t* barrier, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bulkSharedAddress(barrier)),
               "r"(bytes)
               : "memory");
}

// source and destination 16-byte aligned, bytes a multiple of 16.
static SD_DEVICE SD_INLINE void bulkCopy(void* destination, const void* source, uint32_t bytes, uint64_t* barrier,
                                        uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
          bulkSharedAddress(destination)),
      "l"(source), "r"(bytes), "r"(bulkSharedAddress(barrier)), "l"(policy)
      : "memory");
}

static SD_DEVICE SD_INLINE void bulkWait(uint64_t* barrier, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::"r"(
          bulkSharedAddress(barrier)),
      "r"(parity)
      : "memory");
}

static SD_DEVICE SD_INLINE uint64_t bulkCopyPolicy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

// Orders this thread's earlier shared-memory accesses (generic proxy) before
// its later bulk copies into the same memory (async proxy).
static SD_DEVICE SD_INLINE void bulkFenceAsyncProxy() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
#endif  // SD_WEIGHT_ONLY_BULK_DEVICE

// The offset of a staged weight row in its tile, rowStride (a multiple of 64)
// being the bytes between rows 2p and 2p + 2. Rows 2p and 2p + 1 are 64 bytes
// apart modulo 128: a quarter-warp reads 64 contiguous, 64-byte-aligned bytes
// of each, and they fall in distinct banks.
SD_HOST_DEVICE static LongType stagedRowOffset(int row, LongType rowStride) {
  return (row >> 1) * rowStride + (row & 1) * (4 * rowStride + 64);
}

// ─── Weight-format policies ─────────────────────────────────────────────────
//
// A format provides:
//  - Element<X> and admits<X>(): the MMA element for activations X, and
//    whether the format multiplies activations X;
//  - from(w, scale, secondScale, depth) and admitsStorage(w, scale): the
//    policy over the op's operands, and whether their types and layout suit
//    it (host);
//  - Constants prepare(): per-thread constants, validated on the stream;
//  - laneOffset(member, step): the chunk offset of the member's K elements
//    4*step .. 4*step+3 (4-aligned; a lane's offsets cover kLaneDepth).
//    kStepsPerRun: the steps of a run, a range of consecutive offsets that
//    lies inside K or past it as a whole;
//  - activations<X>(row, constants): the 4 activations at row (4-element
//    aligned) as Element<X>, packed in the A fragment's two words;
//  - Packed fetch(column, chunkK, member): the raw storage of the member's K
//    elements of the chunk at chunkK for one output column (zeros past K),
//    loaded without being consumed so the mainloop can prefetch it a chunk
//    ahead; LaneWeights unpack(packed): its validated, decoded metadata; and
//    dequantize<X>(lane, step, constants, weights): the member's K elements
//    4*step .. 4*step+3 in the format's exact arithmetic, as Element<X>;
//  - finish(sum, constants): an output's sum as the format scales it, applied
//    once to the fixed-order total (split partials stay unscaled);
//  - kQuantizesActivations: whether activations<X>() quantizes the activations,
//    every unit again, rather than passing their bits to the MMA
//    (bulkStagingPays);
//  - kStaging: whether the bulk kernel takes the format. A staging format also
//    provides stageable(scale) — whether the operands' bases suit the copies;
//    Tile tileFor(chunks) — the shared-memory layout of a unit's weights;
//    stage(...) — the unit's bulk copies; and stagedLane(...) / staged(lane,
//    chunk) — fetch() from that tile.

// ModelOpt NVFP4 (ADR 0122): each weight is ops::helpers::modelOptNvfp4Weight
// of its E2M1 code, block scale and global scale — the native kernels'
// arithmetic, with the one rounding into the tensor-core element (the hardware
// round to nearest even), as into X. The activations are tensor-core elements
// and feed the MMA unchanged.
struct ModelOptNvfp4Weights {
  using Format = ops::helpers::ModelOptNvfp4;
  using Storage = Format::Storage;
  using ScaleStorage = Format::ScaleStorage;
  using Scale = Format::Scale;

  template <typename X>
  using Element = typename TensorCoreElement<X>::type;

  template <typename X>
  static constexpr bool admits() {
    return IsTensorCoreElement<X>::value;
  }

  static constexpr bool kQuantizesActivations = false;
  static constexpr bool kStaging = true;

  // Member m owns the chunk's K range [m * kLaneDepth, (m + 1) * kLaneDepth):
  // its codes are one 16-byte load, its scales one LaneScales. K is a multiple
  // of kLaneDepth (admission), so the range is one run.
  SD_HOST_DEVICE static constexpr int laneOffset(int member, int step) { return member * kLaneDepth + 4 * step; }
  static constexpr int kStepsPerRun = kStepsPerChunk;

  // A lane's kLaneDepth weights: kLaneStorage storage words spanning kLaneBlocks
  // scale blocks.
  static constexpr int kLaneStorage = kLaneDepth / Format::kWeightsPerStorage;
  static constexpr int kLaneBlocks = kLaneDepth / Format::kBlockLength;
  static_assert(kLaneDepth % Format::kBlockLength == 0, "a lane covers whole scale blocks");
  static_assert(kLaneStorage * sizeof(Storage) == sizeof(uint4), "a lane's codes are one 16-byte load");

  const Storage* packed;            // [N, K / kWeightsPerStorage], code 0 of a word in its low bits
  const ScaleStorage* blockScales;  // [N, K / kBlockLength]
  const Scale* globalScale;         // device scalar
  LongType depth;

  using Constants = Scale;

  // The scales of a lane's blocks, adjacent in their row: one load.
  struct alignas(kLaneBlocks * sizeof(ScaleStorage)) LaneScales {
    ScaleStorage values[kLaneBlocks];
  };

  struct Packed {
    uint4 packed;       // the lane's kLaneDepth codes
    LaneScales scales;  // the scales of the blocks they span
  };

  struct LaneWeights {
    uint4 packed;
    Scale blockScale[kLaneBlocks];
  };

  // scale: the block scales; secondScale: the global scale.
  static ModelOptNvfp4Weights from(NDArray* w, NDArray* scale, NDArray* secondScale, LongType depth) {
    return {static_cast<const Storage*>(w->specialBuffer()), static_cast<const ScaleStorage*>(scale->specialBuffer()),
            static_cast<const Scale*>(secondScale->specialBuffer()), depth};
  }

  // A lane's scales are read as one LaneScales.
  static bool admitsStorage(NDArray* w, NDArray* scale) {
    return w->dataType() == DataTypeUtils::fromT<Storage>() &&
           scale->dataType() == DataTypeUtils::fromT<ScaleStorage>() && shape::isDenseRowMajor(scale->shapeInfo()) &&
           reinterpret_cast<uintptr_t>(scale->specialBuffer()) % alignof(LaneScales) == 0;
  }

  // A scale row is copied as its 16-byte-aligned superset, which stays inside
  // a 16-byte-aligned buffer (stage).
  static bool stageable(NDArray* scale) { return alignedTo16(scale); }

  // Bytes of the storage, and of the scales, of `elements` consecutive weights
  // of a row.
  SD_HOST_DEVICE static constexpr LongType packedBytesOf(LongType elements) {
    return elements / Format::kWeightsPerStorage * static_cast<LongType>(sizeof(Storage));
  }
  SD_HOST_DEVICE static constexpr LongType scaleBytesOf(LongType elements) {
    return elements / Format::kBlockLength * static_cast<LongType>(sizeof(ScaleStorage));
  }

  SD_DEVICE const Storage* packedRow(LongType column, LongType k) const {
    return packed + column * (depth / Format::kWeightsPerStorage) + k / Format::kWeightsPerStorage;
  }

  SD_DEVICE const ScaleStorage* scaleRow(LongType column, LongType k) const {
    return blockScales + column * (depth / Format::kBlockLength) + k / Format::kBlockLength;
  }

  SD_DEVICE Constants prepare() const { return ops::helpers::modelOptScaleChecked(globalScale[0]); }

  // The activations' bits are the elements'.
  template <typename X>
  SD_DEVICE uint2 activations(const X* row, Constants) const {
    static_assert(sizeof(Quad<Element<X>>) == sizeof(uint2), "4 elements fill the A fragment's two words");
    return *reinterpret_cast<const uint2*>(row);
  }

  template <typename AccT>
  SD_DEVICE AccT finish(AccT sum, Constants, LongType) const {
    return sum;
  }

  // The lane's K range lies inside K or past it as a whole (K is a multiple of
  // kLaneDepth, admission), and the caller fetches only the first. k and K are
  // multiples of kLaneDepth, so the lane's scales start at a multiple of
  // kLaneBlocks in the row: LaneScales-aligned.
  SD_DEVICE Packed fetch(LongType column, LongType chunkK, int member) const {
    const LongType k = chunkK + laneOffset(member, 0);
    Packed raw;
    raw.packed = __ldcs(reinterpret_cast<const uint4*>(packedRow(column, k)));
    const uint16_t rawScales = __ldcs(reinterpret_cast<const uint16_t*>(scaleRow(column, k)));
    memcpy(&raw.scales, &rawScales, sizeof(uint16_t));
    return raw;
  }

  SD_DEVICE LaneWeights unpack(const Packed& raw) const {
    LaneWeights lane;
    lane.packed = raw.packed;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    static_assert(kLaneBlocks == 2 && sizeof(ScaleStorage) == 1 && std::is_same<Scale, float>::value,
                  "sm_89+ fast scale unpack expects 2 E4M3 block scales");
    uint16_t raw2 = 0u;
    memcpy(&raw2, raw.scales.values, sizeof(uint16_t));
    // Valid positive finite E4M3 byte satisfies 0x01 <= b <= 0x7E.
    const uint32_t s2 = static_cast<uint32_t>(raw2);
    const uint32_t neg = s2 & 0x8080u;
    const uint32_t zero = (s2 - 0x0101u) & (~s2) & 0x8080u;
    const uint32_t nan = (s2 + 0x0101u) & 0x8080u;
    if ((neg | zero | nan) != 0u) {
      ops::helpers::modelOptScaleChecked(0.0f);
    }
    uint32_t h2 = 0u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(raw2));
    __half2 hh;
    memcpy(&hh, &h2, sizeof(__half2));
    const float2 ff = __half22float2(hh);
    lane.blockScale[0] = ff.x;
    lane.blockScale[1] = ff.y;
#else
    math::sd_convert_n<ScaleStorage, Scale, kLaneBlocks>(raw.scales.values, lane.blockScale);
    CUTLASS_PRAGMA_UNROLL
    for (int block = 0; block < kLaneBlocks; ++block)
      lane.blockScale[block] = ops::helpers::modelOptScaleChecked(lane.blockScale[block]);
#endif
    return lane;
  }

  // The lane's K elements 4*step .. 4*step+3: codes of one 32-bit word of its
  // storage, all in one scale block.
  template <typename X>
  SD_DEVICE void dequantize(const LaneWeights& lane, int step, Constants global, Element<X> (&weights)[4]) const {
    using Word = uint32_t;
    constexpr int kCodesPerWord = Format::Weight::codesPer<Word>();
    static_assert(kCodesPerWord % 4 == 0 && Format::kBlockLength % 4 == 0, "a step's codes share a word and a block");
    const int wordIdx = (4 * step) / kCodesPerWord;
    const Word word = (wordIdx == 0) ? lane.packed.x
                    : (wordIdx == 1) ? lane.packed.y
                    : (wordIdx == 2) ? lane.packed.z
                                     : lane.packed.w;
    const Scale blockScale = lane.blockScale[4 * step / Format::kBlockLength];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const float effScale = ops::helpers::reproducible::multiply<float>(blockScale, global);
    const uint32_t raw16 = (word >> ((step & 1) * 16)) & 0xFFFFu;
    const uint32_t b0 = raw16 & 0xFFu;
    const uint32_t b1 = raw16 >> 8;
#if __CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    uint32_t h0 = 0u, h1 = 0u;
    const uint16_t t0 = static_cast<uint16_t>(b0);
    const uint16_t t1 = static_cast<uint16_t>(b1);
    asm("{ .reg .b8 __t0, __t1; mov.b16 {__t0, __t1}, %1; cvt.rn.f16x2.e2m1x2 %0, __t0; }"
        : "=r"(h0) : "h"(t0));
    asm("{ .reg .b8 __t0, __t1; mov.b16 {__t0, __t1}, %1; cvt.rn.f16x2.e2m1x2 %0, __t0; }"
        : "=r"(h1) : "h"(t1));
    __half2 hh0, hh1;
    memcpy(&hh0, &h0, sizeof(__half2));
    memcpy(&hh1, &h1, sizeof(__half2));
    const float2 f01 = __half22float2(hh0);
    const float2 f23 = __half22float2(hh1);
    const float s = effScale;
#else
    // Exact E2M1 -> E4M3 * 64.0f identity via hardware cvt.rn.f16x2.e4m3x2 (bit-identical for all 16 codes).
    const uint16_t e0 = static_cast<uint16_t>(
        ((b0 & 0x08u) << 4) | ((b0 & 0x07u) << 2) | ((b0 & 0x80u) << 8) | ((b0 & 0x70u) << 6));
    const uint16_t e1 = static_cast<uint16_t>(
        ((b1 & 0x08u) << 4) | ((b1 & 0x07u) << 2) | ((b1 & 0x80u) << 8) | ((b1 & 0x70u) << 6));
    uint32_t h0 = 0u, h1 = 0u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(e0));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(e1));
    __half2 hh0, hh1;
    memcpy(&hh0, &h0, sizeof(__half2));
    memcpy(&hh1, &h1, sizeof(__half2));
    float2 f01 = __half22float2(hh0);
    float2 f23 = __half22float2(hh1);
    const bool useScale64 = (effScale < 1.0e35f);
    const float s = useScale64 ? (effScale * 64.0f) : effScale;
    if (!useScale64) {
      f01.x *= 64.0f; f01.y *= 64.0f;
      f23.x *= 64.0f; f23.y *= 64.0f;
    }
#endif
    const float w0 = ops::helpers::reproducible::multiply<float>(f01.x, s);
    const float w1 = ops::helpers::reproducible::multiply<float>(f01.y, s);
    const float w2 = ops::helpers::reproducible::multiply<float>(f23.x, s);
    const float w3 = ops::helpers::reproducible::multiply<float>(f23.y, s);
    if constexpr (std::is_same<X, bfloat16>::value) {
      const __nv_bfloat162 p0 = __floats2bfloat162_rn(w0, w1);
      const __nv_bfloat162 p1 = __floats2bfloat162_rn(w2, w3);
      memcpy(&weights[0], &p0, sizeof(uint32_t));
      memcpy(&weights[2], &p1, sizeof(uint32_t));
    } else {
      const __half2 p0 = __floats2half2_rn(w0, w1);
      const __half2 p1 = __floats2half2_rn(w2, w3);
      memcpy(&weights[0], &p0, sizeof(uint32_t));
      memcpy(&weights[2], &p1, sizeof(uint32_t));
    }
#else
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < 4; ++e)
      weights[e] = ops::helpers::modelOptNvfp4Weight<Element<X>, Scale>(
          Format::Weight::unpack(word, (4 * step + e) % kCodesPerWord), blockScale, global);
#endif
  }

  // A unit's staged tile: its kColumnsPerBlock packed rows over the unit's K
  // range (stagedRowOffset; a lane's 16 bytes of a chunk lie in the 64 its
  // group reads), then the rows' scales.
  struct Tile {
    LongType rowStride;    // bytes between the packed rows 2p and 2p + 2
    LongType scaleOffset;  // first scale row
    LongType scaleStride;  // bytes between scale rows
    LongType bytes;        // dynamic shared memory
  };

  // chunks: the most K chunks one unit spans.
  static Tile tileFor(LongType chunks) {
    Tile tile;
    tile.rowStride = packedBytesOf(chunks * kChunkDepth);
    tile.scaleOffset = kColumnsPerBlock * tile.rowStride + 64;
    // A scale row is copied as its 16-byte-aligned superset: at most 16 bytes
    // more than the row. An odd multiple of 16 bytes between rows puts the 8
    // rows a warp reads at once in distinct banks.
    tile.scaleStride = (scaleBytesOf(chunks * kChunkDepth) + 15) / 16 * 16 + 16;
    if ((tile.scaleStride / 16) % 2 == 0) tile.scaleStride += 16;
    tile.bytes = tile.scaleOffset + kColumnsPerBlock * tile.scaleStride;
    return tile;
  }

#if SD_WEIGHT_ONLY_BULK_DEVICE
  // One thread: copies the rows [blockColumn, blockColumn + kColumnsPerBlock)
  // over K range [kb, ke) into the tile and arms ready with the byte count.
  // Packed rows are 16-byte aligned (K % kLaneDepth == 0 and a 16-byte-aligned
  // base). A scale row starts only LaneScales-aligned, so it is copied as its
  // 16-byte-aligned superset; with a 16-byte-aligned base the superset stays
  // inside the buffer, whose size is a multiple of 16 bytes.
  SD_DEVICE void stage(uint8_t* tile, const Tile& geometry, LongType blockColumn, LongType kb, LongType ke,
                       uint64_t* ready, uint64_t policy) const {
    const uint32_t packedBytes = static_cast<uint32_t>(packedBytesOf(ke - kb));
    const uint32_t scaleBytes = static_cast<uint32_t>(scaleBytesOf(ke - kb));
    uint32_t bytes = kColumnsPerBlock * packedBytes;
    CUTLASS_PRAGMA_UNROLL
    for (int row = 0; row < kColumnsPerBlock; ++row) {
      const uintptr_t first = reinterpret_cast<uintptr_t>(scaleRow(blockColumn + row, kb));
      bytes += static_cast<uint32_t>(((first + scaleBytes + 15) & ~uintptr_t(15)) - (first & ~uintptr_t(15)));
    }
    bulkExpectBytes(ready, bytes);
    CUTLASS_PRAGMA_UNROLL
    for (int row = 0; row < kColumnsPerBlock; ++row) {
      bulkCopy(tile + stagedRowOffset(row, geometry.rowStride), packedRow(blockColumn + row, kb), packedBytes, ready,
               policy);
      const uintptr_t first = reinterpret_cast<uintptr_t>(scaleRow(blockColumn + row, kb));
      const uintptr_t begin = first & ~uintptr_t(15);
      bulkCopy(tile + geometry.scaleOffset + row * geometry.scaleStride, reinterpret_cast<const void*>(begin),
               static_cast<uint32_t>(((first + scaleBytes + 15) & ~uintptr_t(15)) - begin), ready, policy);
    }
  }
#endif

  // The lane's storage in a tile staged from K offset kb: its 16 bytes of its
  // row's packed chunk and its LaneScales, which sit (first scale & 15) bytes
  // into the row's superset.
  struct StagedLane {
    const uint8_t* packed;
    const uint8_t* scales;
  };

  SD_DEVICE StagedLane stagedLane(const uint8_t* tile, const Tile& geometry, LongType blockColumn, LongType kb,
                                  int group, int member) const {
    const uintptr_t head = reinterpret_cast<uintptr_t>(scaleRow(blockColumn + group, kb)) & 15;
    StagedLane lane;
    lane.packed = tile + stagedRowOffset(group, geometry.rowStride) + member * packedBytesOf(kLaneDepth);
    lane.scales = tile + geometry.scaleOffset + group * geometry.scaleStride + head + member * scaleBytesOf(kLaneDepth);
    return lane;
  }

  // fetch() of the staged unit's chunk-th chunk.
  SD_DEVICE Packed staged(const StagedLane& lane, LongType chunk) const {
    Packed raw;
    raw.packed = *reinterpret_cast<const uint4*>(lane.packed + chunk * packedBytesOf(kChunkDepth));
    raw.scales = *reinterpret_cast<const LaneScales*>(lane.scales + chunk * scaleBytesOf(kChunkDepth));
    return raw;
  }
};

// ModelOpt FP8 (ADR 0122), W8A8: each activation is quantized to E4M3 with the
// static input scale (ops::helpers::modelOptQuantize, as every native FP8 path
// quantizes it, computed by ModelOptQuantizer) and multiplies the weights'
// E4M3 codes; each output's sum is scaled once by inputScale * weightScale, as
// the cuBLASLt scaled GEMM scales it. Every E4M3 value is exact in FP16, so the
// codes convert in pairs to FP16 operands, multiply as FP16 tensor-core
// elements, and every product is exact in the FP32 accumulator.
struct ModelOptFp8Weights {
  using Format = ops::helpers::ModelOptFp8;
  using Storage = Format::Storage;
  using ScaleStorage = Format::ScaleStorage;
  using Scale = Format::Scale;
  using Activation = Format::Activation;
  using Operand = float16;

  template <typename X>
  using Element = typename TensorCoreElement<Operand>::type;

  // The FP16 MMA accumulates in FP32: the activation types that aggregate in
  // FP32.
  template <typename X>
  static constexpr bool admits() {
    return std::is_same<WeightOnlyAccumulator<X>, float>::value;
  }

  static constexpr bool kQuantizesActivations = true;
  static constexpr bool kStaging = true;

  // A lane's kLaneDepth codes: kLaneWords runs of kRunDepth, one 16-byte load
  // each.
  static constexpr int kLaneWords = kLaneDepth * static_cast<int>(sizeof(Storage)) / static_cast<int>(sizeof(uint4));
  static_assert(kLaneWords * sizeof(uint4) == kLaneDepth * sizeof(Storage), "a lane's codes are whole 16-byte loads");
  static constexpr int kRunDepth = kLaneDepth / kLaneWords;
  static constexpr int kStepsPerRun = kRunDepth / 4;
  // The chunk's K range of the group's r-th runs starts at r * kRunStride.
  static constexpr int kRunStride = kChunkDepth / kLaneWords;

  // Member m's run r is the chunk's K range starting at r * kRunStride + m *
  // kRunDepth: each load of a group's 4 lanes reads 64 contiguous bytes of
  // their row, two whole 32-byte sectors. (Contiguous 32-element ranges had
  // every load touch half of each of 4 sectors, so a chunk's two loads
  // requested every sector twice.) K and the chunk offsets are multiples of
  // kRunDepth, so a run lies inside K or past it as a whole.
  SD_HOST_DEVICE static constexpr int laneOffset(int member, int step) {
    return step / kStepsPerRun * kRunStride + member * kRunDepth + 4 * (step % kStepsPerRun);
  }

  const Storage* codes;             // [N, K]
  const ScaleStorage* weightScale;  // device scalar
  const Scale* inputScale;          // device scalar
  LongType depth;

  struct Constants {
    ops::helpers::ModelOptQuantizer<Activation, Scale> quantizer;  // by inputScale
    Scale outputScale;                                             // inputScale * weightScale
  };

  struct Packed {
    uint4 words[kLaneWords];
  };

  // The codes are the weights: nothing to decode ahead of the steps.
  using LaneWeights = Packed;

  // scale: the weight scale; secondScale: the input scale.
  static ModelOptFp8Weights from(NDArray* w, NDArray* scale, NDArray* secondScale, LongType depth) {
    return {static_cast<const Storage*>(w->specialBuffer()), static_cast<const ScaleStorage*>(scale->specialBuffer()),
            static_cast<const Scale*>(secondScale->specialBuffer()), depth};
  }

  static bool admitsStorage(NDArray* w, NDArray* scale) {
    return w->dataType() == DataTypeUtils::fromT<Storage>() &&
           scale->dataType() == DataTypeUtils::fromT<ScaleStorage>();
  }

  SD_DEVICE Constants prepare() const {
    const Scale scale = ops::helpers::modelOptScaleChecked(inputScale[0]);
    Constants constants;
    constants.quantizer = ops::helpers::ModelOptQuantizer<Activation, Scale>::of(scale);
    constants.outputScale =
        ops::helpers::reproducible::multiply<Scale>(scale, Format::weightScale(weightScale, scale));
    return constants;
  }

  // The 4 activations quantized to E4M3, as FP16 operands: exact.
  template <typename X>
  SD_DEVICE uint2 activations(const X* row, Constants constants) const {
    static_assert(std::is_same<WeightOnlyAccumulator<X>, Scale>::value, "the activations quantize in Scale");
    static_assert(sizeof(Quad<Operand>) == sizeof(uint2), "4 operands fill the A fragment's two words");
    const Quad<X> values = *reinterpret_cast<const Quad<X>*>(row);
    Scale widened[4];
    math::sd_convert_n<X, Scale, 4>(values.values, widened);
    Activation codes[4];
    constants.quantizer.template quantize<4>(widened, codes);
    Quad<Operand> operands;
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < 4; e += 2) math::sd_convert_n<Activation, Operand, 2>(codes + e, operands.values + e);
    return *reinterpret_cast<const uint2*>(&operands);
  }

  template <typename AccT>
  SD_DEVICE AccT finish(AccT sum, Constants constants, LongType) const {
    return ops::helpers::reproducible::multiply<AccT>(sum, static_cast<AccT>(constants.outputScale));
  }

  // Convert 4 packed E4M3 codes (in one u32 register) to 4 FP16 operands (in one uint2 register)
  // without taking addresses of register structs (avoids local-memory stack spills).
  SD_DEVICE SD_INLINE static uint2 e4m3x4ToHalf2Pair(uint32_t packed4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h0, h1;
    const uint16_t lo16 = static_cast<uint16_t>(packed4 & 0xFFFFu);
    const uint16_t hi16 = static_cast<uint16_t>(packed4 >> 16);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo16));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi16));
    return make_uint2(h0, h1);
#else
    Storage codes[4];
    memcpy(codes, &packed4, sizeof(uint32_t));
    Operand operands[4];
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < 4; e += 2) math::sd_convert_n<Storage, Operand, 2>(codes + e, operands + e);
    uint2 out;
    memcpy(&out, operands, sizeof(uint2));
    return out;
#endif
  }

  SD_DEVICE SD_INLINE static uint32_t extractStepWord(const LaneWeights& lane, int step) {
    const uint4& q = (step < 4) ? lane.words[0] : lane.words[1];
    const int sub = step & 3;
    return (sub == 0) ? q.x : (sub == 1) ? q.y : (sub == 2) ? q.z : q.w;
  }

  // A run past K holds zero codes (E4M3 +0). Runs start at multiples of
  // kRunDepth and K is a multiple of kLaneDepth (admission): 16-byte aligned
  // streaming loads from a 16-byte-aligned base (avoids L2 thrashing of hot activations).
  SD_DEVICE Packed fetch(LongType column, LongType chunkK, int member) const {
    const Storage* row = codes + column * depth;
    Packed raw;
    CUTLASS_PRAGMA_UNROLL
    for (int word = 0; word < kLaneWords; ++word) {
      const LongType k = chunkK + laneOffset(member, word * kStepsPerRun);
      raw.words[word] = k < depth ? __ldcs(reinterpret_cast<const uint4*>(row + k)) : make_uint4(0, 0, 0, 0);
    }
    return raw;
  }

  SD_DEVICE LaneWeights unpack(const Packed& raw) const { return raw; }

  // The member's K elements of step `step`: its codes 4*step .. 4*step+3 (the
  // runs are held in step order), as FP16 operands.
  template <typename X>
  SD_DEVICE void dequantize(const LaneWeights& lane, int step, Constants, Element<X> (&weights)[4]) const {
    static_assert(sizeof(Operand) == sizeof(Element<X>), "an element holds its operand's bits");
    const uint2 h = e4m3x4ToHalf2Pair(extractStepWord(lane, step));
    memcpy(weights, &h, sizeof(uint2));
  }

  // The scales are scalars the lanes read themselves: any operands stage.
  static bool stageable(NDArray*) { return true; }

  // A unit's staged tile: its kColumnsPerBlock code rows over the unit's K
  // range (stagedRowOffset; each load of a group reads 64 bytes of its row).
  struct Tile {
    LongType rowStride;  // bytes between the rows 2p and 2p + 2
    LongType bytes;      // dynamic shared memory
  };

  // chunks: the most K chunks one unit spans.
  static Tile tileFor(LongType chunks) {
    Tile tile;
    tile.rowStride = chunks * kChunkDepth * static_cast<LongType>(sizeof(Storage));
    tile.bytes = kColumnsPerBlock * tile.rowStride + 64;
    return tile;
  }

#if SD_WEIGHT_ONLY_BULK_DEVICE
  // One thread: copies the rows [blockColumn, blockColumn + kColumnsPerBlock)
  // over K range [kb, ke) into the tile and arms ready with the byte count.
  // Rows start 16-byte aligned and span whole runs (K % kLaneDepth == 0 and a
  // 16-byte-aligned base).
  SD_DEVICE void stage(uint8_t* tile, const Tile& geometry, LongType blockColumn, LongType kb, LongType ke,
                       uint64_t* ready, uint64_t policy) const {
    const uint32_t rowBytes = static_cast<uint32_t>((ke - kb) * static_cast<LongType>(sizeof(Storage)));
    bulkExpectBytes(ready, kColumnsPerBlock * rowBytes);
    CUTLASS_PRAGMA_UNROLL
    for (int row = 0; row < kColumnsPerBlock; ++row)
      bulkCopy(tile + stagedRowOffset(row, geometry.rowStride), codes + (blockColumn + row) * depth + kb, rowBytes,
               ready, policy);
  }
#endif

  // The lane's first run of the unit's first chunk in a tile staged from K
  // offset kb.
  struct StagedLane {
    const uint8_t* codes;
  };

  SD_DEVICE StagedLane stagedLane(const uint8_t* tile, const Tile& geometry, LongType, LongType, int group,
                                  int member) const {
    StagedLane lane;
    lane.codes = tile + stagedRowOffset(group, geometry.rowStride) + laneOffset(member, 0) * sizeof(Storage);
    return lane;
  }

  // fetch() of the staged unit's chunk-th chunk, except that a run past K
  // holds whatever its tile bytes hold: the mainloop never dequantizes such
  // runs (its stepActive test).
  SD_DEVICE Packed staged(const StagedLane& lane, LongType chunk) const {
    Packed raw;
    CUTLASS_PRAGMA_UNROLL
    for (int word = 0; word < kLaneWords; ++word)
      raw.words[word] = *reinterpret_cast<const uint4*>(
          lane.codes + (chunk * kChunkDepth + word * kRunStride) * static_cast<LongType>(sizeof(Storage)));
    return raw;
  }
};

// Pre-quantized FP8 activation variant of ModelOptFp8Weights: activations are quantized
// once per GEMM into a compact 1-byte E4M3 scratch buffer using the exact same
// ModelOptQuantizer<float8_e4m3, float> arithmetic, eliminating redundant per-block
// BF16/FP16 -> FP32 -> E4M3 quantization, halving L1 activation footprint (25.6 KB vs
// 51.2 KB at MTP K=4 rows=5, K=5120), and unlocking TMA bulk weight staging (cp.async.bulk)
// with bit-identical results.
struct ModelOptFp8PrequantWeights : ModelOptFp8Weights {
  using Base = ModelOptFp8Weights;
  using Format = Base::Format;
  using Storage = Base::Storage;
  using Activation = Base::Activation;
  using ScaleStorage = Base::ScaleStorage;
  using Scale = Base::Scale;
  using Operand = Base::Operand;

  template <typename X>
  static constexpr bool admits() {
    return std::is_same<X, Activation>::value;
  }

  static constexpr bool kQuantizesActivations = true;
  static constexpr bool kStaging = true;

  struct Constants {
    Scale outputScale;
  };

  static ModelOptFp8PrequantWeights from(NDArray* w, NDArray* scale, NDArray* secondScale, LongType depth) {
    ModelOptFp8PrequantWeights out;
    static_cast<Base&>(out) = Base::from(w, scale, secondScale, depth);
    return out;
  }

  SD_DEVICE Constants prepare() const {
    const Scale scale = ops::helpers::modelOptScaleChecked(inputScale[0]);
    Constants constants;
    constants.outputScale =
        ops::helpers::reproducible::multiply<Scale>(scale, Format::weightScale(weightScale, scale));
    return constants;
  }

  template <typename X>
  SD_DEVICE uint2 activations(const X* row, Constants) const {
    static_assert(std::is_same<X, Activation>::value, "pre-quantized FP8 GEMM expects E4M3 activations");
    static_assert(sizeof(Quad<Operand>) == sizeof(uint2), "4 operands fill the A fragment's two words");
    const uint32_t packed = *reinterpret_cast<const uint32_t*>(row);
    return Base::e4m3x4ToHalf2Pair(packed);
  }

  template <typename X>
  SD_DEVICE void dequantize(const LaneWeights& lane, int step, Constants, Element<X> (&weights)[4]) const {
    static_assert(sizeof(Operand) == sizeof(Element<X>), "an element holds its operand's bits");
    const uint2 h = Base::e4m3x4ToHalf2Pair(Base::extractStepWord(lane, step));
    memcpy(weights, &h, sizeof(uint2));
  }

  template <typename AccT>
  SD_DEVICE AccT finish(AccT sum, Constants constants, LongType) const {
    return ops::helpers::reproducible::multiply<AccT>(sum, static_cast<AccT>(constants.outputScale));
  }
};

template <typename X>
SD_KERNEL static void modelOptWeightOnlyPrequantFp8Kernel(
    const X* __restrict__ x, float8_e4m3* __restrict__ dst, LongType totalElems,
    const float* __restrict__ inputScale) {
  const float scale = ops::helpers::modelOptScaleChecked(inputScale[0]);
  const auto quantizer = ops::helpers::ModelOptQuantizer<float8_e4m3, float>::of(scale);
  const LongType vecCount = totalElems >> 2;
  const auto* srcVec = reinterpret_cast<const uint2*>(x);
  auto* dstVec = reinterpret_cast<uint32_t*>(dst);
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < vecCount;
       i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const uint2 raw = __ldg(srcVec + i);
    Quad<X> values;
    memcpy(&values, &raw, sizeof(uint2));
    float widened[4];
    math::sd_convert_n<X, float, 4>(values.values, widened);
    float8_e4m3 codes[4];
    quantizer.template quantize<4>(widened, codes);
    uint32_t packed;
    memcpy(&packed, codes, sizeof(uint32_t));
    dstVec[i] = packed;
  }
}

// Weight-only FP8 (W8A16): W [N, K] E4M3, FP32 per-tensor ([], [1], [1, 1]) or
// per-channel ([N], [N, 1]) weight scale. Activations feed the HALF/BFLOAT16
// tensor-core MMA unchanged, E4M3 codes convert exactly to the activation dtype
// in registers, products accumulate in FP32, and finish() applies the channel
// scale once per output element.
struct ModelOptFp8WeightOnlyWeights {
  using Format = ops::helpers::ModelOptFp8WeightOnly;
  using Storage = Format::Storage;
  using ScaleStorage = Format::ScaleStorage;
  using Scale = Format::Scale;

  template <typename X>
  using Element = typename TensorCoreElement<X>::type;

  template <typename X>
  static constexpr bool admits() {
    return IsTensorCoreElement<X>::value;
  }

  static constexpr bool kQuantizesActivations = false;
  static constexpr bool kStaging = true;

  static constexpr int kLaneWords = kLaneDepth * static_cast<int>(sizeof(Storage)) / static_cast<int>(sizeof(uint4));
  static_assert(kLaneWords * sizeof(uint4) == kLaneDepth * sizeof(Storage), "a lane's codes are whole 16-byte loads");
  static constexpr int kRunDepth = kLaneDepth / kLaneWords;
  static constexpr int kStepsPerRun = kRunDepth / 4;
  static constexpr int kRunStride = kChunkDepth / kLaneWords;

  SD_HOST_DEVICE static constexpr int laneOffset(int member, int step) {
    return step / kStepsPerRun * kRunStride + member * kRunDepth + 4 * (step % kStepsPerRun);
  }

  const Storage* codes;             // [N, K]
  const ScaleStorage* weightScale;  // scalar/[1]/[1,1] (stride 0) or [N]/[N,1] (stride s0)
  LongType scaleStride;
  LongType depth;

  using Constants = int;

  struct Packed {
    uint4 words[kLaneWords];
  };

  using LaneWeights = Packed;

  static ModelOptFp8WeightOnlyWeights from(NDArray* w, NDArray* scale, NDArray*, LongType depth) {
    return {static_cast<const Storage*>(w->specialBuffer()), static_cast<const ScaleStorage*>(scale->specialBuffer()),
            ops::helpers::modelOptFp8ScaleChannelStride(scale->shapeInfo()), depth};
  }

  static bool admitsStorage(NDArray* w, NDArray* scale) {
    return w->dataType() == DataTypeUtils::fromT<Storage>() &&
           scale->dataType() == DataTypeUtils::fromT<ScaleStorage>();
  }

  SD_DEVICE Constants prepare() const { return 0; }

  template <typename X>
  SD_DEVICE uint2 activations(const X* row, Constants) const {
    static_assert(sizeof(Quad<Element<X>>) == sizeof(uint2), "4 elements fill the A fragment's two words");
    return *reinterpret_cast<const uint2*>(row);
  }

  template <typename AccT>
  SD_DEVICE AccT finish(AccT sum, Constants, LongType column) const {
    const Scale s = ops::helpers::modelOptScaleChecked(weightScale[column * scaleStride]);
    return ops::helpers::reproducible::multiply<AccT>(sum, static_cast<AccT>(s));
  }

  SD_DEVICE Packed fetch(LongType column, LongType chunkK, int member) const {
    const Storage* row = codes + column * depth;
    Packed raw;
    CUTLASS_PRAGMA_UNROLL
    for (int word = 0; word < kLaneWords; ++word) {
      const LongType k = chunkK + laneOffset(member, word * kStepsPerRun);
      raw.words[word] = k < depth ? *reinterpret_cast<const uint4*>(row + k) : make_uint4(0, 0, 0, 0);
    }
    return raw;
  }

  SD_DEVICE LaneWeights unpack(const Packed& raw) const { return raw; }

  template <typename X>
  SD_DEVICE void dequantize(const LaneWeights& lane, int step, Constants, Element<X> (&weights)[4]) const {
    static_assert(sizeof(X) == sizeof(Element<X>), "an element holds its activation type's bits");
    const Storage* stepCodes = reinterpret_cast<const Storage*>(lane.words) + 4 * step;
    X operands[4];
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < 4; e += 2) math::sd_convert_n<Storage, X, 2>(stepCodes + e, operands + e);
    memcpy(weights, operands, sizeof(operands));
  }

  static bool stageable(NDArray*) { return true; }

  struct Tile {
    LongType rowStride;
    LongType bytes;
  };

  static Tile tileFor(LongType chunks) {
    Tile tile;
    tile.rowStride = chunks * kChunkDepth * static_cast<LongType>(sizeof(Storage));
    tile.bytes = kColumnsPerBlock * tile.rowStride + 64;
    return tile;
  }

#if SD_WEIGHT_ONLY_BULK_DEVICE
  SD_DEVICE void stage(uint8_t* tile, const Tile& geometry, LongType blockColumn, LongType kb, LongType ke,
                       uint64_t* ready, uint64_t policy) const {
    const uint32_t rowBytes = static_cast<uint32_t>((ke - kb) * static_cast<LongType>(sizeof(Storage)));
    bulkExpectBytes(ready, kColumnsPerBlock * rowBytes);
    CUTLASS_PRAGMA_UNROLL
    for (int row = 0; row < kColumnsPerBlock; ++row)
      bulkCopy(tile + stagedRowOffset(row, geometry.rowStride), codes + (blockColumn + row) * depth + kb, rowBytes,
               ready, policy);
  }
#endif

  struct StagedLane {
    const uint8_t* codes;
  };

  SD_DEVICE StagedLane stagedLane(const uint8_t* tile, const Tile& geometry, LongType, LongType, int group,
                                  int member) const {
    StagedLane lane;
    lane.codes = tile + stagedRowOffset(group, geometry.rowStride) + laneOffset(member, 0) * sizeof(Storage);
    return lane;
  }

  SD_DEVICE Packed staged(const StagedLane& lane, LongType chunk) const {
    Packed raw;
    CUTLASS_PRAGMA_UNROLL
    for (int word = 0; word < kLaneWords; ++word)
      raw.words[word] = *reinterpret_cast<const uint4*>(
          lane.codes + (chunk * kChunkDepth + word * kRunStride) * static_cast<LongType>(sizeof(Storage)));
    return raw;
  }
};

// ─── Mainloop ───────────────────────────────────────────────────────────────

// One lane's raw storage for one chunk: the member's K elements in each of the
// warp's column tiles (the column is the lane's group within the tile).
template <typename Weights>
struct ChunkStorage {
  typename Weights::Packed lanes[kColumnTilesPerWarp];
  bool active[kColumnTilesPerWarp] = {};
};

// A lane whose first K element lies past K holds none of the chunk.
template <typename Weights>
SD_DEVICE static ChunkStorage<Weights> fetchChunk(const Weights& weights, LongType blockColumn, LongType columns,
                                                  LongType chunk, LongType depth, int group, int member) {
  ChunkStorage<Weights> storage;
  const LongType chunkK = chunk * kChunkDepth;
  CUTLASS_PRAGMA_UNROLL
  for (int c = 0; c < kColumnTilesPerWarp; ++c) {
    const LongType column = blockColumn + c * kMmaColumns + group;
    storage.active[c] = chunkK + Weights::laneOffset(member, 0) < depth && column < columns;
    if (storage.active[c]) storage.lanes[c] = weights.fetch(column, chunkK, member);
  }
  return storage;
}

template <typename X, typename Weights>
SD_DEVICE SD_INLINE static void multiplyChunkStep(
    int step, const X* __restrict__ x, const Weights& weights, const typename Weights::Constants constants,
    const typename Weights::LaneWeights (&current)[kColumnTilesPerWarp], const bool (&active)[kColumnTilesPerWarp],
    LongType rowLow, LongType rowHigh, LongType rows, LongType depth, LongType chunkK, int member,
    typename WeightOnlyMma<X, Weights>::FragmentC (&accumulators)[kColumnTilesPerWarp]) {
  using Mma = WeightOnlyMma<X, Weights>;
  using Element = typename Weights::template Element<X>;
  const int offset = Weights::laneOffset(member, step);
  // The step's run lies inside K or past it as a whole: one test per run,
  // shared by its steps.
  const bool stepActive = chunkK + Weights::laneOffset(member, step - step % Weights::kStepsPerRun) < depth;
  // A fragment words: 0 = row g, 1 = row g+8 (K positions 2m, 2m+1);
  // 2 = row g, 3 = row g+8 (K positions 2m+8, 2m+9).
  typename Mma::FragmentA a;
  auto* aWords = reinterpret_cast<uint32_t*>(&a);
  uint2 low = make_uint2(0, 0);
  uint2 high = make_uint2(0, 0);
  if (stepActive && rowLow < rows)
    low = weights.template activations<X>(x + rowLow * depth + chunkK + offset, constants);
  if (stepActive && rowHigh < rows)
    high = weights.template activations<X>(x + rowHigh * depth + chunkK + offset, constants);
  aWords[0] = low.x;
  aWords[1] = high.x;
  aWords[2] = low.y;
  aWords[3] = high.y;

  CUTLASS_PRAGMA_UNROLL
  for (int c = 0; c < kColumnTilesPerWarp; ++c) {
    // B fragment: elements 0,1 at K positions 2m, 2m+1; 2,3 at 2m+8, 2m+9.
    Element dequantized[4] = {};
    if (active[c] && stepActive) weights.template dequantize<X>(current[c], step, constants, dequantized);
    typename Mma::FragmentB b;
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < 4; ++e) b[e] = dequantized[e];
    Mma()(accumulators[c], a, b, accumulators[c]);
  }
}

// One chunk of one row tile: the lane's kLaneDepth K elements of rows g and
// g + 8 against its dequantized weights of each column tile, one MMA per step.
template <bool kBulk = false, typename X, typename Weights>
SD_DEVICE SD_INLINE static void multiplyChunk(
    const X* __restrict__ x, const Weights& weights, const typename Weights::Constants constants,
    const typename Weights::LaneWeights (&current)[kColumnTilesPerWarp], const bool (&active)[kColumnTilesPerWarp],
    LongType rowLow, LongType rowHigh, LongType rows, LongType depth, LongType chunkK, int member,
    typename WeightOnlyMma<X, Weights>::FragmentC (&accumulators)[kColumnTilesPerWarp]) {
  if constexpr (!kBulk && std::is_base_of<ModelOptFp8Weights, Weights>::value) {
    // Non-bulk FP8 holds 2x uint4 (8 regs) for `current` + 8 regs for pipelined `next`; avoid full 8x
    // step unroll so activations/dequantize stay inside the 64-reg budget (cuts STACK 72->32B, -7.3% on GB10).
    // Bulk TMA staging keeps weights in SMEM (no `next` register copy), so full unroll folds step indexing
    // to zero instructions and pipelines all 8 MMAs.
#pragma unroll 1
    for (int step = 0; step < kStepsPerChunk; ++step) {
      multiplyChunkStep(step, x, weights, constants, current, active, rowLow, rowHigh, rows, depth, chunkK, member,
                        accumulators);
    }
  } else {
    CUTLASS_PRAGMA_UNROLL
    for (int step = 0; step < kStepsPerChunk; ++step) {
      multiplyChunkStep(step, x, weights, constants, current, active, rowLow, rowHigh, rows, depth, chunkK, member,
                        accumulators);
    }
  }
}

// Single-instruction hardware BF16 conversion on sm_80+ (bit-identical IEEE RN + canonical qNaN
// 0x7FC0 to bfloat16::operator=(float), avoiding software bit-manipulation & local stack spills).
template <typename Z, typename AccT>
SD_DEVICE SD_INLINE Z convertWeightOnlyOutput(AccT value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (std::is_same<Z, bfloat16>::value && std::is_same<AccT, float>::value) {
    uint16_t bits;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bfloat16::fromBits(bits);
  }
#endif
  return static_cast<Z>(value);
}

// Fixed-order split-K reduction of one row tile: warp w sums column tiles w,
// w + kSplitK, ... over the warps' partials in ascending warp order, then stores
// the sums — finished in z, or for a split shape unfinished, as the block's
// partial in the accumulator type. Block-wide: every thread calls it.
template <typename X, typename Z, typename Weights>
SD_DEVICE SD_INLINE static void reduceRowTile(
    WeightOnlyAccumulator<X> (&partials)[kSplitK][kColumnTilesPerWarp][WARP_SIZE][4],
    const typename WeightOnlyMma<X, Weights>::FragmentC (&accumulators)[kColumnTilesPerWarp], const Weights& weights,
    const typename Weights::Constants constants, Z* __restrict__ z, WeightOnlyAccumulator<X>* __restrict__ scratch,
    LongType rowBase, LongType blockColumn, LongType rows, LongType columns, int splitBlocks, int splitIndex, int warp,
    int lane) {
  const int group = lane / 4;
  const int member = lane % 4;
  CUTLASS_PRAGMA_UNROLL
  for (int c = 0; c < kColumnTilesPerWarp; ++c) {
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 4; ++i) partials[warp][c][lane][i] = accumulators[c][i];
  }
  __syncthreads();

  for (int tile = warp; tile < kColumnTilesPerWarp; tile += kSplitK) {
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 4; ++i) {
      WeightOnlyAccumulator<X> total = partials[0][tile][lane][i];
      CUTLASS_PRAGMA_UNROLL
      for (int part = 1; part < kSplitK; ++part) total += partials[part][tile][lane][i];
      // C fragment: elements 0,1 at row g, 2,3 at row g+8; columns 2m, 2m+1.
      const LongType row = rowBase + group + (i / 2) * (kMmaRows / 2);
      const LongType column = blockColumn + tile * kMmaColumns + member * 2 + i % 2;
      if (row < rows && column < columns) {
        const LongType zOffset = row * columns + column;
        if (splitBlocks > 1)
          scratch[static_cast<LongType>(splitIndex) * rows * columns + zOffset] = total;
        else
          z[zOffset] = convertWeightOnlyOutput<Z>(weights.finish(total, constants, column));
      }
    }
  }
  __syncthreads();  // partials are rewritten by the next row tile
}

// Split shapes, after a unit's row tiles: publish the block's partials and take
// the column group's ticket; the last block to arrive (which resets the ticket)
// adds the partials in ascending split order and finishes the totals.
// Block-wide.
//
// reduceRowTile's closing barrier orders the block's partial stores before
// thread 0 takes the ticket with a release RMW; the last arrival's acquire
// fence synchronizes with every split's release through the ticket, and the
// barrier after it extends that to the threads reading the scratch (the
// pattern of a grid barrier). A __threadfence in every thread instead
// compiles to a sequentially consistent fence plus an L1 invalidation per
// warp, which kept evicting the resident blocks' activation rows: the
// 5120 x 17408 down projection of the Qwen3.6-27B decode ran 8% slower
// (249 vs 230 us) whenever the L2 held the preceding GEMMs' lines.
template <typename AccT, typename Z, typename Weights>
SD_DEVICE SD_INLINE static void combineSplits(bool& lastArrival, unsigned int* __restrict__ tickets,
                                              const AccT* __restrict__ scratch, Z* __restrict__ z,
                                              const Weights& weights, const typename Weights::Constants constants,
                                              LongType columnGroup, LongType blockColumn, LongType rows,
                                              LongType columns, int splitBlocks) {
  if (threadIdx.x == 0) {
    unsigned int ticket;
    asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;" : "=r"(ticket) : "l"(tickets + columnGroup) : "memory");
    lastArrival = ticket == static_cast<unsigned int>(splitBlocks - 1);
    if (lastArrival) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      tickets[columnGroup] = 0;
    }
  }
  __syncthreads();
  if (lastArrival) {
    const LongType tileColumns = columns - blockColumn < kColumnsPerBlock ? columns - blockColumn : kColumnsPerBlock;
    for (LongType e = threadIdx.x; e < rows * tileColumns; e += blockDim.x) {
      const LongType column = blockColumn + e % tileColumns;
      const LongType zOffset = (e / tileColumns) * columns + column;
      AccT total = __ldcg(scratch + zOffset);
      for (int split = 1; split < splitBlocks; ++split)
        total += __ldcg(scratch + static_cast<LongType>(split) * rows * columns + zOffset);
      z[zOffset] = convertWeightOnlyOutput<Z>(weights.finish(total, constants, column));
    }
  }
  __syncthreads();  // lastArrival is rewritten by the next unit
}

// The launch bound fixes the block size and asks for kMinBlocksPerSm resident
// blocks, so the compiler budgets registers for occupancy (<= 64 per thread).
// Unbounded, the kernel compiled to 90 registers (2 resident blocks per SM) and
// ran at half the throughput of the same code at 52: decode GEMVs are
// latency-bound and need the warps. (A 16-warp split-K for the few-wave long-K
// shape, and two column tiles per warp, were both measured slower on GB10.)
static constexpr int kMinBlocksPerSm = 4;

// Dynamic shared memory for the bulk-staged kernel scales with weight bit-width:
// FP8 (~36-48 KB/block) caps SMEM residency at 2 blocks/SM, so bounding to 4 blocks/SM
// forced nvcc into a 64-register ceiling with STACK:64 spills and zero occupancy gain
// (2 blocks/SM measured -3.8% bf16 / -1.5% f32 faster with STACK:0 on GB10 sm_121).
// NVFP4 (~18-24 KB/block) fits 4 resident blocks/SM in SMEM and is latency-bound
// (4 blocks/SM measured 213.5us vs 229.9us = -7.1% faster than 2 blocks/SM on GB10).
template <typename Weights>
struct BulkMinBlocksPolicy {
  static constexpr int value = kMinBlocksPerSm;
};

template <>
struct BulkMinBlocksPolicy<ModelOptFp8PrequantWeights> {
  static constexpr int value = 2;
};

// Few-wave shapes (the long-K down projection) leave much of the last wave of
// blocks idle. They split K across up to kSplitBlocks blocks per column group
// (splitBlocksFor): each block reduces its warps as usual and stores its
// partial tile, in the accumulator type, in a persistent scratch buffer; the
// last block of the group to arrive (per-group ticket, reset by that block) adds
// the partials in ascending block order. The split depends only on the shape
// (never on the row count), so every row count of a shape shares one
// accumulation order.
static constexpr int kSplitBlocks = 4;

// A column group's splits are consecutive units, so the blocks running at once
// read whole rows of consecutive column groups. Split-major order (consecutive
// column groups of one split, each block reading a quarter of each row) ran the
// 5120x17408 down projection 12% slower in the direct kernel and 5% slower in
// the bulk kernel on GB10. The order only schedules units; no result depends
// on it.
SD_DEVICE SD_INLINE static LongType unitColumnGroup(LongType unit, int splitBlocks) { return unit / splitBlocks; }

SD_DEVICE SD_INLINE static int unitSplit(LongType unit, int splitBlocks) {
  return static_cast<int>(unit % splitBlocks);
}

template <typename X, typename Z, typename Weights>
SD_KERNEL static __launch_bounds__(kBlockThreads, kMinBlocksPerSm) void weightOnlyGemmKernel(
    const X* __restrict__ x, const Weights weights, Z* __restrict__ z, LongType rows, LongType columns,
    LongType depth, int splitBlocks, WeightOnlyAccumulator<X>* __restrict__ scratch,
    unsigned int* __restrict__ tickets) {
  using Mma = WeightOnlyMma<X, Weights>;
  __shared__ WeightOnlyAccumulator<X> partials[kSplitK][kColumnTilesPerWarp][WARP_SIZE][4];

  const int lane = static_cast<int>(threadIdx.x) % WARP_SIZE;
  const int warp = static_cast<int>(threadIdx.x) / WARP_SIZE;
  const int group = lane / 4;
  const int member = lane % 4;
  const typename Weights::Constants constants = weights.prepare();

  __shared__ bool lastArrival;

  // The warp's K range depends only on K and the shape's split: identical for
  // every row count.
  const LongType chunks = (depth + kChunkDepth - 1) / kChunkDepth;
  const LongType parts = static_cast<LongType>(kSplitK) * splitBlocks;
  const LongType columnGroups = (columns + kColumnsPerBlock - 1) / kColumnsPerBlock;

  // Block-uniform loops: every thread reaches every barrier.
  for (LongType unit = blockIdx.x; unit < columnGroups * splitBlocks; unit += gridDim.x) {
    const LongType columnGroup = unitColumnGroup(unit, splitBlocks);
    const int splitIndex = unitSplit(unit, splitBlocks);
    const LongType blockColumn = columnGroup * kColumnsPerBlock;
    const LongType part = static_cast<LongType>(splitIndex) * kSplitK + warp;
    const LongType chunkBegin = part * chunks / parts;
    const LongType chunkEnd = (part + 1) * chunks / parts;
    for (LongType rowBase = 0; rowBase < rows; rowBase += kMmaRows) {
      const LongType rowLow = rowBase + group;
      const LongType rowHigh = rowLow + kMmaRows / 2;
      typename Mma::FragmentC accumulators[kColumnTilesPerWarp];
      CUTLASS_PRAGMA_UNROLL
      for (auto& accumulator : accumulators) accumulator.clear();

      // Software pipeline: chunk c + 1's storage is in flight while chunk c is
      // dequantized and multiplied, so each warp keeps a weight load
      // outstanding instead of exposing the full memory latency per chunk.
      ChunkStorage<Weights> next;
      if (chunkBegin < chunkEnd)
        next = fetchChunk(weights, blockColumn, columns, chunkBegin, depth, group, member);
      for (LongType chunk = chunkBegin; chunk < chunkEnd; ++chunk) {
        const LongType chunkK = chunk * kChunkDepth;
        const ChunkStorage<Weights> fetched = next;
        if (chunk + 1 < chunkEnd)
          next = fetchChunk(weights, blockColumn, columns, chunk + 1, depth, group, member);
        typename Weights::LaneWeights current[kColumnTilesPerWarp];
        CUTLASS_PRAGMA_UNROLL
        for (int c = 0; c < kColumnTilesPerWarp; ++c)
          if (fetched.active[c]) current[c] = weights.unpack(fetched.lanes[c]);
        multiplyChunk(x, weights, constants, current, fetched.active, rowLow, rowHigh, rows, depth, chunkK, member,
                      accumulators);
      }
      reduceRowTile<X, Z>(partials, accumulators, weights, constants, z, scratch, rowBase, blockColumn, rows, columns,
                          splitBlocks, splitIndex, warp, lane);
    }

    if (splitBlocks > 1)
      combineSplits(lastArrival, tickets, scratch, z, weights, constants, columnGroup, blockColumn, rows, columns,
                    splitBlocks);
  }
}

// The same units, K ranges, reduction and split combine as weightOnlyGemmKernel
// — so bit-identical results — with each unit's weights staged in shared memory
// by bulk copies instead of loaded by the lanes. A unit's warps cover the K
// chunks [stageBegin, stageEnd) together; thread 0 copies those chunks of the
// unit's kColumnsPerBlock rows in one transaction group, and the block waits on
// it once per unit. Needs geometry.bytes of dynamic shared memory.
template <typename X, typename Z, typename Weights>
SD_KERNEL static __launch_bounds__(kBlockThreads, BulkMinBlocksPolicy<Weights>::value) void weightOnlyGemmBulkKernel(
    const X* __restrict__ x, const Weights weights, Z* __restrict__ z, LongType rows, LongType columns,
    LongType depth, int splitBlocks, WeightOnlyAccumulator<X>* __restrict__ scratch,
    unsigned int* __restrict__ tickets, const typename Weights::Tile geometry) {
#if SD_WEIGHT_ONLY_BULK_DEVICE
  static_assert(kColumnTilesPerWarp == 1, "a staged tile holds one column tile");
  using Mma = WeightOnlyMma<X, Weights>;
  extern __shared__ __align__(128) uint8_t weightOnlyStage[];
  __shared__ __align__(8) uint64_t stageReady;
  __shared__ WeightOnlyAccumulator<X> partials[kSplitK][kColumnTilesPerWarp][WARP_SIZE][4];
  __shared__ bool lastArrival;

  const int lane = static_cast<int>(threadIdx.x) % WARP_SIZE;
  const int warp = static_cast<int>(threadIdx.x) / WARP_SIZE;
  const int group = lane / 4;
  const int member = lane % 4;

  const LongType chunks = (depth + kChunkDepth - 1) / kChunkDepth;
  const LongType parts = static_cast<LongType>(kSplitK) * splitBlocks;
  const LongType columnGroups = (columns + kColumnsPerBlock - 1) / kColumnsPerBlock;
  const LongType units = columnGroups * splitBlocks;
  const uint64_t policy = bulkCopyPolicy();

  // The unit's staged K range: [stageBegin, stageEnd) chunks, the last one
  // possibly partial.
  auto stageRange = [&](LongType unit, LongType& stageBegin, LongType& kb, LongType& ke) {
    const LongType splitIndex = unitSplit(unit, splitBlocks);
    stageBegin = splitIndex * kSplitK * chunks / parts;
    const LongType stageEnd = (splitIndex + 1) * kSplitK * chunks / parts;
    kb = stageBegin * kChunkDepth;
    ke = stageEnd * kChunkDepth < depth ? stageEnd * kChunkDepth : depth;
  };

  // The first unit's copies overlap the constants and the barrier's publication.
  if (threadIdx.x == 0) {
    bulkInitBarrier(&stageReady);
    if (blockIdx.x < units) {
      LongType stageBegin, kb, ke;
      stageRange(blockIdx.x, stageBegin, kb, ke);
      weights.stage(weightOnlyStage, geometry, unitColumnGroup(blockIdx.x, splitBlocks) * kColumnsPerBlock, kb, ke,
                    &stageReady, policy);
    }
  }
  const typename Weights::Constants constants = weights.prepare();
  __syncthreads();

  uint32_t phase = 0;
  // Block-uniform loops: every thread reaches every barrier.
  for (LongType unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const LongType columnGroup = unitColumnGroup(unit, splitBlocks);
    const int splitIndex = unitSplit(unit, splitBlocks);
    const LongType blockColumn = columnGroup * kColumnsPerBlock;
    const LongType part = static_cast<LongType>(splitIndex) * kSplitK + warp;
    const LongType chunkBegin = part * chunks / parts;
    const LongType chunkEnd = (part + 1) * chunks / parts;
    LongType stageBegin, kb, ke;
    stageRange(unit, stageBegin, kb, ke);
    // The previous unit's last barrier ended every read of the tile.
    if (threadIdx.x == 0 && unit != blockIdx.x) {
      bulkFenceAsyncProxy();
      weights.stage(weightOnlyStage, geometry, blockColumn, kb, ke, &stageReady, policy);
    }
    const typename Weights::StagedLane staged =
        weights.stagedLane(weightOnlyStage, geometry, blockColumn, kb, group, member);
    bulkWait(&stageReady, phase);
    phase ^= 1;

    for (LongType rowBase = 0; rowBase < rows; rowBase += kMmaRows) {
      const LongType rowLow = rowBase + group;
      const LongType rowHigh = rowLow + kMmaRows / 2;
      typename Mma::FragmentC accumulators[kColumnTilesPerWarp];
      CUTLASS_PRAGMA_UNROLL
      for (auto& accumulator : accumulators) accumulator.clear();

      for (LongType chunk = chunkBegin; chunk < chunkEnd; ++chunk) {
        const LongType chunkK = chunk * kChunkDepth;
        // Columns come in whole column tiles (admission), so only K masks a lane.
        const bool laneActive = chunkK + Weights::laneOffset(member, 0) < depth;
        const bool active[kColumnTilesPerWarp] = {laneActive};
        typename Weights::LaneWeights current[kColumnTilesPerWarp];
        if (laneActive) current[0] = weights.unpack(weights.staged(staged, chunk - stageBegin));
        multiplyChunk<true>(x, weights, constants, current, active, rowLow, rowHigh, rows, depth, chunkK, member,
                            accumulators);
      }
      reduceRowTile<X, Z>(partials, accumulators, weights, constants, z, scratch, rowBase, blockColumn, rows, columns,
                          splitBlocks, splitIndex, warp, lane);
    }

    if (splitBlocks > 1)
      combineSplits(lastArrival, tickets, scratch, z, weights, constants, columnGroup, blockColumn, rows, columns,
                    splitBlocks);
  }
#else
  __trap();
#endif
}

// Persistent per-device split scratch and zeroed tickets, shared by every
// activation and output type. They grow only while the stream is not capturing
// (a plan's warmup executes every shape first), so captured graphs keep stable
// pointers.
struct SplitScratch {
  void* partials = nullptr;
  LongType partialBytes = 0;
  unsigned int* tickets = nullptr;
  LongType ticketCapacity = 0;
};

static std::mutex splitScratchLock;
static std::vector<SplitScratch> splitScratchByDevice;

static void ensureSplitScratch(cudaStream_t stream, LongType partialBytes, LongType groups, void** partialsOut,
                               unsigned int** ticketsOut) {
  const int device = AffinityManager::currentDeviceId();
  std::lock_guard<std::mutex> guard(splitScratchLock);
  if (static_cast<int>(splitScratchByDevice.size()) <= device) splitScratchByDevice.resize(device + 1);
  SplitScratch& scratch = splitScratchByDevice[device];
  if (scratch.partialBytes < partialBytes || scratch.ticketCapacity < groups) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone)
      THROW_EXCEPTION("WeightOnlyGemm: split scratch must grow during capture; execute the shape before capture");
    // Tickets are reset by their last arrival, so they are zeroed only when allocated.
    if (cudaStreamSynchronize(stream) != cudaSuccess)
      THROW_EXCEPTION("WeightOnlyGemm: stream synchronize before split scratch growth failed");
    if (scratch.partialBytes < partialBytes) {
      if (scratch.partials != nullptr) sd::cuda::retireCapturedDeviceScratch(scratch.partials, nullptr);
      scratch.partials = nullptr;
      if (cudaMalloc(&scratch.partials, partialBytes) != cudaSuccess)
        THROW_EXCEPTION("WeightOnlyGemm: split scratch allocation failed");
      scratch.partialBytes = partialBytes;
    }
    if (scratch.ticketCapacity < groups) {
      if (scratch.tickets != nullptr) sd::cuda::retireCapturedDeviceScratch(scratch.tickets, nullptr);
      scratch.tickets = nullptr;
      // Zeroed on the GEMM's own stream: a legacy-stream cudaMemset does not order before kernels
      // on a non-blocking stream.
      if (cudaMalloc(&scratch.tickets, groups * sizeof(unsigned int)) != cudaSuccess ||
          cudaMemsetAsync(scratch.tickets, 0, groups * sizeof(unsigned int), stream) != cudaSuccess)
        THROW_EXCEPTION("WeightOnlyGemm: split ticket allocation failed");
      scratch.ticketCapacity = groups;
    }
  }
  sd::cuda::retainCapturedDeviceScratch(scratch.partials, &stream);
  sd::cuda::retainCapturedDeviceScratch(scratch.tickets, &stream);
  *partialsOut = scratch.partials;
  *ticketsOut = scratch.tickets;
}

// Scratch rows: at least 64 and a power of two, so a plan's later, longer
// prefill rarely has to grow it.
static LongType splitScratchRows(LongType rows) {
  LongType capacity = 64;
  while (capacity < rows) capacity *= 2;
  return capacity;
}

// Blocks resident per SM at the launch bound, times the SM count: one wave.
static LongType residentBlocks() {
  int multiprocessors = 0;
  if (cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, AffinityManager::currentDeviceId()) !=
      cudaSuccess)
    THROW_EXCEPTION("WeightOnlyGemm: multiprocessor count query failed");
  return static_cast<LongType>(multiprocessors) * kMinBlocksPerSm;
}

// A shape splits when its column groups fill fewer than kSplitWaveLimit waves:
// the partial last wave then dominates. Of the splits that leave each warp at
// least two chunks to pipeline, the one whose units best fill the waves they
// occupy wins, the larger on a tie (shorter units shorten the last wave: the
// 5120 x 17408 down projection fills 95% of its waves split 2 or 4, and ran 3%
// faster split 4 on GB10). A split must fill its waves better than the unsplit
// groups, as the combine costs: 5120 x 6144 fills 83% unsplit and 95% split 2,
// and ran 6% faster split; 1024 x 5120 fills two thirds of a wave either way,
// and ran 7% slower split 2. Depends on the shape only.
static constexpr LongType kSplitWaveLimit = 4;

// SD_WEIGHT_ONLY_SPLIT_BLOCKS (1, 2 or 4; empty = kSplitBlocks) caps the split
// of few-wave shapes; 1 disables it.
static int configuredSplitBlocks() {
  static const int configured = [] {
    const char* value = std::getenv("SD_WEIGHT_ONLY_SPLIT_BLOCKS");
    if (value == nullptr || value[0] == '\0') return kSplitBlocks;
    const int parsed = std::atoi(value);
    if (parsed != 1 && parsed != 2 && parsed != 4)
      THROW_EXCEPTION("SD_WEIGHT_ONLY_SPLIT_BLOCKS must be 1, 2 or 4");
    return parsed;
  }();
  return configured;
}

static int splitBlocksFor(LongType columns, LongType depth) {
  const LongType groups = (columns + kColumnsPerBlock - 1) / kColumnsPerBlock;
  const LongType chunks = (depth + kChunkDepth - 1) / kChunkDepth;
  const LongType resident = residentBlocks();
  if (groups >= kSplitWaveLimit * resident) return 1;
  // The blocks of the waves that units occupy: units fill units / waveBlocks.
  auto waveBlocks = [resident](LongType units) { return (units + resident - 1) / resident * resident; };
  int best = 1;
  for (int split = 2; split <= configuredSplitBlocks(); split *= 2) {
    if (chunks < 2LL * kSplitK * split) break;
    // The two fill fractions, compared cross-multiplied.
    const LongType fill = groups * split * waveBlocks(groups * best);
    const LongType bestFill = groups * best * waveBlocks(groups * split);
    if (fill > bestFill || (fill == bestFill && best > 1)) best = split;
  }
  return best;
}

// The bulk kernel's shared memory on a device. Cached per device and kernel
// instance (each instance opts in to its own dynamic shared memory).
struct BulkSharedMemory {
  // The largest staged tile (dynamic shared memory) at which two bulk blocks
  // stay resident per SM; 0 when the device, or the kernel image loaded for it,
  // has no bulk copies. Staging pays for itself only with a second block per SM
  // to overlap one block's copies with another's MMAs: on GB10, unsplit
  // K = 12288 and 17408 tiles (one block per SM) ran 5-7% slower than the
  // direct kernel, K = 9216 (two per SM) 14% faster.
  LongType tileLimit;
  // A block's shared memory besides its tile: static, plus the per-block
  // reservation.
  LongType blockShared;
  // The SM's largest shared memory carve-out.
  LongType sharedPerSm;
};

template <typename X, typename Z, typename Weights>
static BulkSharedMemory bulkSharedMemory() {
  static std::mutex lock;
  static std::vector<BulkSharedMemory> devices;
  const int device = AffinityManager::currentDeviceId();
  std::lock_guard<std::mutex> guard(lock);
  if (static_cast<int>(devices.size()) <= device) devices.resize(device + 1, BulkSharedMemory{-1, 0, 0});
  if (devices[device].tileLimit >= 0) return devices[device];
  BulkSharedMemory memory{0, 0, 0};
  if (CutlassHelper::getSmVersion(device) >= 90) {
    const auto kernel = weightOnlyGemmBulkKernel<X, Z, Weights>;
    cudaFuncAttributes attributes;
    if (cudaFuncGetAttributes(&attributes, kernel) != cudaSuccess)
      THROW_EXCEPTION("WeightOnlyGemm: bulk kernel attribute query failed");
    // ptxVersion is the virtual architecture of the image loaded for this
    // device: below 90 the kernel was built without bulk copies.
    if (attributes.ptxVersion >= 90) {
      int optIn = 0;
      int reserved = 0;
      int perSm = 0;
      if (cudaDeviceGetAttribute(&optIn, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess ||
          cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, device) != cudaSuccess ||
          cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device) != cudaSuccess)
        THROW_EXCEPTION("WeightOnlyGemm: shared memory limit query failed");
      const int dynamicMax = optIn - static_cast<int>(attributes.sharedSizeBytes);
      if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamicMax) != cudaSuccess)
        THROW_EXCEPTION("WeightOnlyGemm: bulk kernel shared memory opt-in failed");
      size_t twoPerSm = 0;
      if (cudaOccupancyAvailableDynamicSMemPerBlock(&twoPerSm, kernel, 2, kBlockThreads) != cudaSuccess)
        THROW_EXCEPTION("WeightOnlyGemm: bulk kernel occupancy query failed");
      memory.tileLimit = std::min<LongType>(static_cast<LongType>(twoPerSm), dynamicMax);
      memory.blockShared = static_cast<LongType>(attributes.sharedSizeBytes) + reserved;
      memory.sharedPerSm = perSm;
    }
  }
  devices[device] = memory;
  return memory;
}

// The L1 that an SM's unified data cache keeps beside `shared` bytes of shared
// memory: the cache less the smallest carve-out holding them. Compute
// capability 8.0 and later carve 0, 8, 16, 32, 64, 100, 132, 164, 196 or
// 228 KB, up to the device's largest, out of a cache 28 KB larger than that
// largest (128 KB beside 100 on 8.6, 8.9 and 12.x; 192 beside 164 on 8.0 and
// 8.7; 256 beside 228 on 9.0 and 10.x: the CUDA C++ Programming Guide).
static LongType l1BesideShared(LongType shared, LongType sharedPerSm) {
  static constexpr LongType kCarveoutsKb[] = {0, 8, 16, 32, 64, 100, 132, 164, 196, 228};
  static constexpr LongType kCacheBeyondShared = 28 * 1024;
  LongType carveout = sharedPerSm;
  for (const LongType kb : kCarveoutsKb) {
    if (kb * 1024 >= shared) {
      carveout = std::min(kb * 1024, sharedPerSm);
      break;
    }
  }
  return sharedPerSm + kCacheBeyondShared - carveout;
}

// The CUDA memory type backing an operand (diagnostics: managed and host
// memory stream more slowly than device memory).
static const char* memoryType(NDArray* array) {
  cudaPointerAttributes attributes;
  cudaError_t memTypeErr = cudaPointerGetAttributes(&attributes, array->specialBuffer());
  if (memTypeErr != cudaSuccess) {
    // memoryType is a diagnostic helper called from the GEMM launch path, which is
    // reachable during capture; record rather than throw.
    DebugHelper::clearExpectedCudaErrorNoexcept(memTypeErr,
        "WeightOnlyGemm.cu: memoryType cudaPointerGetAttributes failed");
    return "unknown";
  }
  switch (attributes.type) {
    case cudaMemoryTypeDevice: return "device";
    case cudaMemoryTypeManaged: return "managed";
    case cudaMemoryTypeHost: return "host";
    default: return "unregistered";
  }
}

// Measured on GB10 (sm_121: 48 SMs, 128 KB of L1 and shared memory per SM),
// staging beats the direct kernel only when, besides the tile leaving room for
// two resident blocks (BulkSharedMemory::tileLimit):
//  - a unit stages at least kBulkMinTileBytes, so its copy amortizes the fixed
//    cost of a staged unit (the copy's issue, the barrier wait, the restage
//    sync). Measured as interleaved direct/bulk pairs at 1, 2 and 5 rows:
//    tiles of 8-9 KB are 7-20% slower (FP8 N = 12288, K = 1024; NVFP4
//    N = 17408, K = 2048); 14-16 KB tiles go either way from one run to the
//    next (FP8 N = 12288, K = 2048: 22% slower to 6% faster; NVFP4 N = 17408,
//    K = 3072 and 3584: 1% slower to 8% faster); from 18 KB every pair is
//    faster or within 2% (NVFP4 N = 17408, K = 4096: up to 6% faster; FP8
//    N = 12288, K = 2560 and 3072: up to 8%; FP8 N = 5120, K = 6144 split in
//    two: 2% slower to 5% faster; NVFP4 K = 5120: 11%);
//  - the shape has at least kSplitWaveLimit waves of units, so every SM keeps
//    cycling units and one block's copy overlaps the others' MMAs (K = 5120,
//    one row: 512 units 11% slower, 640 5% slower, 768 2% faster, 2176 11%
//    faster);
//  - the rows fit the MMA's lower half (kMmaRows / 2). A block's warps start a
//    unit only once its whole tile has landed, so only the other resident
//    blocks hide its copy, and the upper half's activations lengthen every unit
//    (NVFP4, N = 17408, K = 5120: 2 to 8 rows 4-6% faster, 12 rows 8% slower,
//    16 rows 4% slower);
//  - for a format that quantizes its activations (kQuantizesActivations), the
//    unit's activation slice, rows by its K range, fits the L1 that the resident
//    bulk blocks' shared memory leaves (bulkL1). Beyond it each unit requantizes
//    the slice from L2 (FP8, two blocks per SM beside 28 KB of L1: N = 10240,
//    K = 5120: 1 and 2 rows 3-5% faster, 3 rows even, 6 to 8 rows 8-10% slower,
//    12 and 16 rows 41-47% slower; N = 12288, K = 2560, three blocks per SM: 1
//    to 4 rows 4-6% faster, 6 and 8 rows within 3%). NVFP4 activations pass to
//    the MMA as they are, and its staging pays beside 28 KB of L1 through 8
//    rows (N = 12288, K = 9216, two blocks per SM: 1 row 12% faster, 8 rows
//    2%).
// Both kernels accumulate in the same order, so the choice may depend on rows
// without changing any result.
static constexpr LongType kBulkMinTileBytes = 18 * 1024;

// The L1 an SM keeps beside the bulk blocks resident with tileBytes tiles.
template <typename X, typename Z, typename Weights>
static LongType bulkL1(LongType tileBytes, const BulkSharedMemory& memory) {
  int blocksPerSm = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSm, weightOnlyGemmBulkKernel<X, Z, Weights>,
                                                    kBlockThreads, static_cast<size_t>(tileBytes)) != cudaSuccess)
    THROW_EXCEPTION("WeightOnlyGemm: bulk kernel occupancy query failed");
  return l1BesideShared(blocksPerSm * (tileBytes + memory.blockShared), memory.sharedPerSm);
}

// memory: bulkSharedMemory(), whose opt-in the occupancy query needs.
template <typename X, typename Z, typename Weights>
static bool bulkStagingPays(LongType rows, LongType unitDepth, LongType units, LongType tileBytes,
                            const BulkSharedMemory& memory) {
  if (tileBytes < kBulkMinTileBytes || units < kSplitWaveLimit * residentBlocks() || rows > kMmaRows / 2)
    return false;
  if constexpr (Weights::kQuantizesActivations)
    return rows * unitDepth * static_cast<LongType>(sizeof(X)) <= bulkL1<X, Z, Weights>(tileBytes, memory);
  return true;
}

// SD_WEIGHT_ONLY_STAGING overrides bulkStagingPays, to A/B the kernels in one
// thermal state or re-measure the rule on another device: "direct" never
// stages, "bulk" stages every shape the device and operands admit; empty =
// bulkStagingPays. Only timing changes.
enum class Staging { Measured, Direct, Bulk };

static Staging configuredStaging() {
  static const Staging configured = [] {
    const char* value = std::getenv("SD_WEIGHT_ONLY_STAGING");
    if (value == nullptr || value[0] == '\0') return Staging::Measured;
    const std::string choice(value);
    if (choice != "direct" && choice != "bulk")
      THROW_EXCEPTION("SD_WEIGHT_ONLY_STAGING must be direct, bulk or empty");
    return choice == "direct" ? Staging::Direct : Staging::Bulk;
  }();
  return configured;
}

struct Fp8ActScratch {
  float8_e4m3* ptr = nullptr;
  LongType bytes = 0;
};

static std::mutex fp8ActScratchLock;
static std::vector<Fp8ActScratch> fp8ActScratchByDevice;

// Persistent per-device scratch for pre-quantized FP8 decode activations.
// Grows only outside capture (returns nullptr if growth would be needed during capture,
// allowing the caller to fall back cleanly to the direct un-prequantized path).
static float8_e4m3* ensureFp8ActScratch(cudaStream_t stream, LongType bytes) {
  const int device = AffinityManager::currentDeviceId();
  std::lock_guard<std::mutex> guard(fp8ActScratchLock);
  if (static_cast<int>(fp8ActScratchByDevice.size()) <= device) fp8ActScratchByDevice.resize(device + 1);
  Fp8ActScratch& scratch = fp8ActScratchByDevice[device];
  if (scratch.bytes < bytes) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone) {
      return nullptr;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      return nullptr;
    }
    const LongType allocBytes = std::max<LongType>(bytes, 256 * 1024);
    if (scratch.ptr != nullptr) sd::cuda::retireCapturedDeviceScratch(scratch.ptr, nullptr);
    scratch.ptr = nullptr;
    scratch.bytes = 0;
    if (cudaMalloc(&scratch.ptr, allocBytes) != cudaSuccess) {
      return nullptr;
    }
    scratch.bytes = allocBytes;
  }
  sd::cuda::retainCapturedDeviceScratch(scratch.ptr, &stream);
  return scratch.ptr;
}

// scale and secondScale: the format's scale tensor and scalar scale.
template <typename X, typename Z, typename Weights>
static void weightOnlyGemmBuffer_(LaunchContext* context, const X* xBuf, LongType rows, LongType depth, NDArray* w,
                                  NDArray* scale, NDArray* secondScale, NDArray* z, unsigned int blocks) {
  if constexpr (Weights::template admits<X>()) {
    using AccT = WeightOnlyAccumulator<X>;
    const LongType columns = w->sizeAt(0);
    const Weights weights = Weights::from(w, scale, secondScale, depth);
    const int splitBlocks = splitBlocksFor(columns, depth);
    void* partials = nullptr;
    unsigned int* tickets = nullptr;
    const LongType groups = (columns + kColumnsPerBlock - 1) / kColumnsPerBlock;
    if (splitBlocks > 1)
      ensureSplitScratch(*context->getCudaStream(),
                         static_cast<LongType>(splitBlocks) * splitScratchRows(rows) * columns *
                             static_cast<LongType>(sizeof(AccT)),
                         groups, &partials, &tickets);
    AccT* scratch = static_cast<AccT*>(partials);
    const LongType units = groups * splitBlocks;
    const unsigned int launched = units < blocks ? static_cast<unsigned int>(units) : blocks;
    cudaStream_t stream = *context->getCudaStream();

    auto report = [&](const char* kernel, LongType tileBytes) {
      DSP_DIAG(BACKEND,
               "WeightOnlyGemm %s format=%s rows=%lld columns=%lld depth=%lld split=%d tileBytes=%lld memory w=%s "
               "scales=%s",
               kernel, Weights::Format::kName, static_cast<long long>(rows), static_cast<long long>(columns),
               static_cast<long long>(depth), splitBlocks, static_cast<long long>(tileBytes), memoryType(w),
               memoryType(scale));
    };

    if constexpr (Weights::kStaging) {
      // The largest K range a unit stages (the kernel's split of the chunks).
      const LongType chunks = (depth + kChunkDepth - 1) / kChunkDepth;
      const LongType parts = static_cast<LongType>(kSplitK) * splitBlocks;
      LongType unitChunks = 0;
      for (LongType split = 0; split < splitBlocks; ++split)
        unitChunks = std::max(unitChunks, (split + 1) * kSplitK * chunks / parts - split * kSplitK * chunks / parts);
      const typename Weights::Tile tile = Weights::tileFor(unitChunks);
      const Staging staging = configuredStaging();
      bool bulk = false;
      if (staging != Staging::Direct && Weights::stageable(scale)) {
        const BulkSharedMemory memory = bulkSharedMemory<X, Z, Weights>();
        bulk = tile.bytes <= memory.tileLimit &&
               (staging == Staging::Bulk ||
                bulkStagingPays<X, Z, Weights>(rows, unitChunks * kChunkDepth, units, tile.bytes, memory));
      }
      report(bulk ? "bulk" : "direct", tile.bytes);
      if (bulk) {
        weightOnlyGemmBulkKernel<X, Z, Weights><<<launched, kBlockThreads, static_cast<size_t>(tile.bytes), stream>>>(
            xBuf, weights, static_cast<Z*>(z->specialBuffer()), rows, columns,
            depth, splitBlocks, scratch, tickets, tile);
        return;
      }
    } else {
      report("direct", 0);
    }
    weightOnlyGemmKernel<X, Z, Weights><<<launched, kBlockThreads, 0, stream>>>(
        xBuf, weights, static_cast<Z*>(z->specialBuffer()), rows, columns, depth,
        splitBlocks, scratch, tickets);
  } else {
    THROW_EXCEPTION("WeightOnlyGemm: the weight format does not multiply this activation type");
  }
}

template <typename X, typename Z, typename Weights>
static void weightOnlyGemm_(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale, NDArray* secondScale,
                            NDArray* z, unsigned int blocks) {
  const LongType depth = x->sizeAt(-1);
  const LongType rows = x->lengthOf() / depth;
  weightOnlyGemmBuffer_<X, Z, Weights>(context, static_cast<const X*>(x->specialBuffer()), rows, depth, w, scale,
                                       secondScale, z, blocks);
}

// BUILD_DOUBLE_SELECTOR names one function template of (X, Z); each format
// instantiates its own.
template <typename X, typename Z>
static void weightOnlyGemmNvfp4_(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                                 NDArray* secondScale, NDArray* z, unsigned int blocks) {
  weightOnlyGemm_<X, Z, ModelOptNvfp4Weights>(context, x, w, scale, secondScale, z, blocks);
}

template <typename X, typename Z>
static void weightOnlyGemmFp8_(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale, NDArray* secondScale,
                               NDArray* z, unsigned int blocks) {
  if constexpr (std::is_same<X, bfloat16>::value || std::is_same<X, float16>::value) {
    const LongType depth = x->sizeAt(-1);
    const LongType rows = x->lengthOf() / depth;
    const LongType columns = w->sizeAt(0);
    const LongType totalElems = rows * depth;
    const bool canPrequant =
        rows >= 1 && (columns >= 512 || rows >= 2) && (depth & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(x->specialBuffer()) & 7u) == 0u) &&
        totalElems > 0 && totalElems <= 256 * 1024;
    if (canPrequant) {
      cudaStream_t stream = *context->getCudaStream();
      float8_e4m3* prequantBuf = ensureFp8ActScratch(stream, totalElems);
      if (prequantBuf != nullptr) {
        const LongType vecCount = totalElems >> 2;
        const unsigned int preBlocks = static_cast<unsigned int>(std::min<LongType>(512, (vecCount + 255) / 256));
        modelOptWeightOnlyPrequantFp8Kernel<X><<<preBlocks, 256, 0, stream>>>(
            static_cast<const X*>(x->specialBuffer()), prequantBuf, totalElems,
            static_cast<const float*>(secondScale->specialBuffer()));
        weightOnlyGemmBuffer_<float8_e4m3, Z, ModelOptFp8PrequantWeights>(
            context, prequantBuf, rows, depth, w, scale, secondScale, z, blocks);
        return;
      }
    }
  }
  weightOnlyGemm_<X, Z, ModelOptFp8Weights>(context, x, w, scale, secondScale, z, blocks);
}

template <typename X, typename Z>
static void weightOnlyGemmFp8WeightOnly_(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                                         NDArray* secondScale, NDArray* z, unsigned int blocks) {
  weightOnlyGemm_<X, Z, ModelOptFp8WeightOnlyWeights>(context, x, w, scale, secondScale, z, blocks);
}

template <typename Weights>
struct ActivationAdmission {
  template <typename X>
  static bool admits() {
    return Weights::template admits<X>();
  }
};

// The format's checks: activations x of a type it multiplies, its storage
// types and layout. The ModelOpt linears take every numeric activation
// (modelopt_linear.h); an integer x is no tensor-core element of either format
// (admits<X>() is false), so it is answered here, never thrown by the selector.
// An FP8 x is declined explicitly: the activation loads (Quad<X>) are not
// instantiated for FP8 storage, so it takes the native kernels.
template <typename Weights>
static bool formatAdmits(NDArray* x, NDArray* w, NDArray* scale) {
  bool activation = false;
  const DataType xType = x->dataType();
  if (xType == DataType::FLOAT8 || xType == DataType::FLOAT8_E5M2) return false;
  BUILD_SINGLE_SELECTOR(xType, activation = ActivationAdmission<Weights>::template admits, (), SD_NUMERIC_TYPES);
  return activation && Weights::admitsStorage(w, scale);
}

template <typename Z>
static bool weightOnlyAdmitsOutput_() {
  return true;
}

// Derived directly from SD_FLOAT_TYPES -- the exact Z dispatch list WeightOnlyGemm::run uses --
// so isAdmitted and run can never drift apart, including under selective-datatype builds.
static bool weightOnlyAdmitsOutput(DataType zType) {
  bool admitted = false;
  switch (zType) {
    EVAL(_EXEC_SELECTOR_T(SELECTOR_SINGLE, admitted = weightOnlyAdmitsOutput_, (), SD_FLOAT_TYPES));
    default:
      break;
  }
  return admitted;
}

#endif  // SD_WEIGHT_ONLY_GEMM_AVAILABLE

bool WeightOnlyGemm::isAdmitted(WeightOnlyFormat format, NDArray* x, NDArray* w, NDArray* scale, NDArray* z) {
#if SD_WEIGHT_ONLY_GEMM_AVAILABLE
  if (CutlassHelper::getSmVersion(AffinityManager::currentDeviceId()) < 80) return false;
  if (x->isEmpty() || w->isEmpty() || scale->isEmpty() || z->isEmpty()) return false;
  const LongType depth = x->sizeAt(-1);
  const LongType columns = w->sizeAt(0);
  // A lane owns kLaneDepth K elements (whole 16-byte loads of its weights);
  // output columns come in whole MMA tiles.
  if (depth % kLaneDepth != 0 || columns % kMmaColumns != 0) return false;
  if (!shape::isDenseRowMajor(x->shapeInfo()) || !shape::isDenseRowMajor(w->shapeInfo()) ||
      !shape::isDenseRowMajor(z->shapeInfo()))
    return false;
  if (!alignedTo16(x) || !alignedTo16(w) || !alignedTo16(z)) return false;
  if (!weightOnlyAdmitsOutput(z->dataType())) return false;
  switch (format) {
    case WeightOnlyFormat::MODELOPT_NVFP4:
      return formatAdmits<ModelOptNvfp4Weights>(x, w, scale);
    case WeightOnlyFormat::MODELOPT_FP8:
      return formatAdmits<ModelOptFp8Weights>(x, w, scale);
    case WeightOnlyFormat::MODELOPT_FP8_WEIGHT_ONLY:
      return formatAdmits<ModelOptFp8WeightOnlyWeights>(x, w, scale);
  }
  return false;
#else
  return false;
#endif
}

void WeightOnlyGemm::run(LaunchContext* context, WeightOnlyFormat format, NDArray* x, NDArray* w, NDArray* scale,
                         NDArray* secondScale, NDArray* z) {
#if SD_WEIGHT_ONLY_GEMM_AVAILABLE
  if (!isAdmitted(format, x, w, scale, z))
    THROW_EXCEPTION("WeightOnlyGemm::run: operands are not admitted to the tensor-core path");
  // The block size is fixed by the algorithm (kSplitK warps); the grid is a
  // cap, and blocks grid-stride over column groups.
  const dim3 dims = getLaunchDims("weight_only_gemm");
  if (dims.y != static_cast<unsigned int>(kBlockThreads))
    THROW_EXCEPTION(("WeightOnlyGemm: BLOCK_SIZE_WEIGHT_ONLY_GEMM must be " + std::to_string(kBlockThreads)).c_str());
  if (dims.x == 0) THROW_EXCEPTION("WeightOnlyGemm: GRID_SIZE_WEIGHT_ONLY_GEMM must be positive");
  // dims.x caps the grid; the launcher sizes it to the shape's work units.
  const unsigned int blocks = dims.x;
  switch (format) {
    case WeightOnlyFormat::MODELOPT_NVFP4: {
      BUILD_DOUBLE_SELECTOR(x->dataType(), z->dataType(), weightOnlyGemmNvfp4_,
                            (context, x, w, scale, secondScale, z, blocks), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
      break;
    }
    case WeightOnlyFormat::MODELOPT_FP8: {
      BUILD_DOUBLE_SELECTOR(x->dataType(), z->dataType(), weightOnlyGemmFp8_,
                            (context, x, w, scale, secondScale, z, blocks), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
      break;
    }
    case WeightOnlyFormat::MODELOPT_FP8_WEIGHT_ONLY: {
      BUILD_DOUBLE_SELECTOR(x->dataType(), z->dataType(), weightOnlyGemmFp8WeightOnly_,
                            (context, x, w, scale, secondScale, z, blocks), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
      break;
    }
  }
#else
  THROW_EXCEPTION("WeightOnlyGemm::run: built without CUTLASS or without the ModelOpt linears");
#endif
}

}  // namespace sd
