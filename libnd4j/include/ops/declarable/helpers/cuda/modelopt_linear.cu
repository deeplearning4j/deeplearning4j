/* SPDX-License-Identifier: Apache-2.0 */
#include <system/op_boilerplate.h>
#include <cuda_runtime.h>
#if NOT_EXCLUDED(OP_modelopt_nvfp4_linear) || NOT_EXCLUDED(OP_modelopt_fp8_linear)
#include <ops/declarable/helpers/modelopt_linear.h>
#include <execution/ZludaRuntime.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspVerifyUtils.h>
#include <helpers/BlasHelper.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/WeightOnlyGemm.h>
#include <helpers/shape.h>
#include <math/templatemath.h>
#include <ops/op_types.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <types/saturating_cast.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

// Runtime tensors cannot be synchronously value-validated during capture. Keep
// the ordered validation kernel for the empty-output corner, where no compute
// kernel runs to carry the fused check above.
template <typename Format>
SD_KERNEL static void modelOptValidateScalesKernel(const typename Format::ScaleStorage* scale,
                                                   const typename Format::Scale* second,
                                                   const LongType* shapeInfo, LongType count) {
  if constexpr (Format::kHasSecondScale) {
    if (blockIdx.x == 0 && threadIdx.x == 0) modelOptScaleChecked(second[0]);
  }
  if (count == 0) return;
  const int rank = shape::rank(shapeInfo);
  const LongType* shapeOf = shape::shapeOf(shapeInfo);
  const LongType* strides = shape::stride(shapeInfo);
  for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
       linear < count; linear += static_cast<LongType>(gridDim.x) * blockDim.x) {
    LongType coords[SD_MAX_RANK];
    INDEX2COORDS(linear, rank, shapeOf, coords);
    LongType offset = 0;
    COORDS2INDEX(rank, strides, coords, offset);
    modelOptScaleChecked(static_cast<typename Format::Scale>(scale[offset]));
  }
}

// ─── General path: view-safe thread-per-output dot product ──────────────────
// Handles every stride/view/order combination through INDEX2COORDS/COORDS2INDEX
// with each operand's own strides, AccT accumulation, and fused scale
// validation. Correctness fallback for inputs that fail the fast-path proof.
template <typename X, typename Z, typename Format>
SD_KERNEL static void modelOptLinearKernel(const X* x, const typename Format::Storage* w,
                                          const typename Format::ScaleStorage* scale,
                                          const typename Format::Scale* secondScale, void* z, DataType zType,
                                          const LongType* xShape, const LongType* wShape,
                                          const LongType* sShape, const LongType* zShape,
                                          LongType length) {
  using AccT = ModelOptAcc<X>;
  const int rank = shape::rank(xShape);
  const LongType kLength = shape::sizeAt(xShape, rank - 1);
  const auto* xs = shape::stride(xShape);
  const auto* ws = shape::stride(wShape);
  const auto* ss = shape::stride(sShape);
  const auto* zs = shape::stride(zShape);
  const auto* zd = shape::shapeOf(zShape);
  // Fused on-stream validation of the global/input scale scalar (previously
  // carried by the standalone pre-flight kernel; see modelOptScaleChecked).
  typename Format::Scale second = static_cast<typename Format::Scale>(1);
  if constexpr (Format::kHasSecondScale) {
    second = modelOptScaleChecked(secondScale[0]);
  }
  const auto weightScale = Format::weightScale(scale, second);
  const LongType scaleStride = modelOptFp8ScaleChannelStride(sShape);
  for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
       linear < length; linear += static_cast<LongType>(gridDim.x) * blockDim.x) {
    LongType coords[SD_MAX_RANK];
    INDEX2COORDS(linear, rank, zd, coords);
    const LongType n = coords[rank - 1];
    LongType xo = 0, zo = 0;
    COORDS2INDEX(rank, zs, coords, zo);
    coords[rank - 1] = 0;
    COORDS2INDEX(rank, xs, coords, xo);
    AccT sum = static_cast<AccT>(0);
    for (LongType k = 0; k < kLength; ++k) {
      const AccT a = Format::template activation<AccT>(static_cast<AccT>(x[xo + k * xs[rank - 1]]), second);
      const AccT b = Format::template weight<X, AccT>(w, ws, scale, ss, weightScale, n, k, scaleStride);
      sum = math::sd_fma<AccT>(a, b, sum);
    }
    if constexpr (std::is_same<Z, ModelOptDynamicOutput>::value) {
      storeModelOptOutput<AccT>(z, zType, zo, sum);
    } else {
      static_cast<Z*>(z)[zo] = sd::sd_cast<AccT, Z>(sum);
    }
  }
}

// ─── Contiguous fast path: block-tiled dequant GEMV ─────────────────────────
//
// Admitted only after modelOptTiledEligible proves every operand is dense
// row-major and the packed weights are word aligned (no ews() shortcut).
//
// Work decomposition. A block owns kTiledColumnsPerWarp output columns per
// warp and walks K in tiles of kTiledTileWords<AccT> words. Each tile is
// staged into shared memory ONCE per block, already in accumulator form (the
// input converted to AccT; for FP8 also quantized through the ModelOpt
// activation quantizer), and every warp of the block consumes it for all of
// its columns. Activation loads and FP8 activation quantization therefore run
// once per block rather than once per output column, and each weight word is
// loaded and dequantized once per row pass and applied to all rows of that
// pass (up to kTiledRowsPerPass register accumulators per column).
//
// Numerical contract (pinned bit for bit by
// TestModelOptLinear#testTiledRowPassesMatchLaneContract). For every output
// (row, n), lane l accumulates the 8-element words l, l + 32, l + 64, ... in
// ascending order with one fused multiply-add per element, then the 32 lane
// partials are folded in ascending-offset order. A tile holds a whole number
// of 32-word strides, so tiling does not change any lane's word order.
//
// Shared-memory layout: [row][element-in-word][word]. Lane l reads word l of
// each element slot, so a warp's 32 reads hit 32 consecutive accumulators (no
// bank conflicts); the transposition happens once, while staging. The tile is
// a fixed byte budget of static shared memory, so its word count follows from
// sizeof(AccT).
//
// All loops that contain a barrier are block-uniform and no thread returns
// early; out-of-range columns are skipped per warp (the guard derives from
// the warp index, so it is warp-uniform and never splits a shuffle).
static constexpr int kElementsPerWord = 8;  // a lane's unit of K, fixed by the lane contract above
static constexpr int kTiledRowsPerPass = 8;
static constexpr int kTiledColumnsPerWarp = 2;
static constexpr int kTiledTileBytes = 32 * 1024;  // the staged activation tile's static shared memory
template <typename AccT>
static constexpr int kTiledTileWords =
    kTiledTileBytes / (kTiledRowsPerPass * kElementsPerWord * static_cast<int>(sizeof(AccT)));

// The dequantized weights (n, word * kElementsPerWord + e), e < kElementsPerWord,
// of the dense row-major operands the tiled proof admits. The format tag picks
// the word decoder.
//
// NVFP4: a word is one aligned 32-bit load of E2M1 codes inside one scale block.
template <typename X, typename AccT>
SD_DEVICE SD_INLINE static void tiledWord(ModelOptNvfp4, const ModelOptNvfp4::Storage* w,
                                          const ModelOptNvfp4::ScaleStorage* scale,
                                          ModelOptNvfp4::Scale globalScale, LongType, LongType n, LongType word,
                                          LongType kLength, AccT (&weights)[kElementsPerWord]) {
  using Format = ModelOptNvfp4;
  static_assert(kElementsPerWord == Format::Weight::codesPer<uint32_t>(), "a word is one 32-bit load of codes");
  static_assert(Format::kBlockLength % kElementsPerWord == 0, "a word lies inside one scale block");
  const Format::Scale blockScale = modelOptScaleChecked(static_cast<Format::Scale>(
      scale[n * (kLength / Format::kBlockLength) + word * kElementsPerWord / Format::kBlockLength]));
  const uint32_t packed = reinterpret_cast<const uint32_t*>(w + n * (kLength / Format::kWeightsPerStorage))[word];
  for (int e = 0; e < kElementsPerWord; ++e)
    weights[e] = static_cast<AccT>(
        modelOptNvfp4Weight<ModelOptElement<X>, Format::Scale>(Format::Weight::unpack(packed, e), blockScale,
                                                               globalScale));
}

// FP8: a word is kElementsPerWord E4M3 weights, decoded in pairs.
template <typename X, typename AccT>
SD_DEVICE SD_INLINE static void tiledWord(ModelOptFp8, const ModelOptFp8::Storage* w, const ModelOptFp8::ScaleStorage*,
                                          ModelOptFp8::Scale weightScale, LongType, LongType n, LongType word,
                                          LongType kLength, AccT (&weights)[kElementsPerWord]) {
  using Format = ModelOptFp8;
  constexpr int kPair = 2;
  static_assert(kElementsPerWord % kPair == 0, "a word is whole weight pairs");
  const Format::Storage* wordWeights = w + n * kLength + word * kElementsPerWord;
  for (int e = 0; e < kElementsPerWord; e += kPair) {
    AccT pair[kPair];
    math::sd_convert_n<Format::Weight, AccT, kPair>(wordWeights + e, pair);
    for (int p = 0; p < kPair; ++p)
      weights[e + p] = reproducible::multiply<AccT>(pair[p], static_cast<AccT>(weightScale));
  }
}

// Weight-only FP8: per-tensor (scaleStride == 0) or per-channel (scaleStride == stride(0)).
template <typename X, typename AccT>
SD_DEVICE SD_INLINE static void tiledWord(ModelOptFp8WeightOnly, const ModelOptFp8WeightOnly::Storage* w,
                                          const ModelOptFp8WeightOnly::ScaleStorage* scale,
                                          ModelOptFp8WeightOnly::Scale, LongType scaleStride, LongType n,
                                          LongType word, LongType kLength, AccT (&weights)[kElementsPerWord]) {
  using Format = ModelOptFp8WeightOnly;
  constexpr int kPair = 2;
  static_assert(kElementsPerWord % kPair == 0, "a word is whole weight pairs");
  const Format::Scale s = modelOptScaleChecked(static_cast<Format::Scale>(scale[n * scaleStride]));
  const Format::Storage* wordWeights = w + n * kLength + word * kElementsPerWord;
  for (int e = 0; e < kElementsPerWord; e += kPair) {
    AccT pair[kPair];
    math::sd_convert_n<Format::Weight, AccT, kPair>(wordWeights + e, pair);
    for (int p = 0; p < kPair; ++p)
      weights[e + p] = reproducible::multiply<AccT>(pair[p], static_cast<AccT>(s));
  }
}

template <typename X, typename Z, typename Format>
SD_KERNEL static void modelOptLinearTiledKernel(
    const X* __restrict__ x, const typename Format::Storage* __restrict__ w,
    const typename Format::ScaleStorage* __restrict__ scale,
    const typename Format::Scale* __restrict__ secondScale, void* __restrict__ z, DataType zType,
    LongType rows, LongType nColumns, LongType kLength, LongType scaleStride) {
  using AccT = ModelOptAcc<X>;
  using sd::device::WARP_SIZE;
  constexpr int kTileWords = kTiledTileWords<AccT>;
  constexpr int kTileLength = kTileWords * kElementsPerWord;
  static_assert(kTileWords > 0 && kTileWords % WARP_SIZE == 0, "a tile must hold whole lane strides");
  __shared__ AccT activations[kTiledRowsPerPass][kElementsPerWord * kTileWords];

  const int lane = static_cast<int>(threadIdx.x) % WARP_SIZE;
  const int warp = static_cast<int>(threadIdx.x) / WARP_SIZE;
  const LongType columnsPerBlock = static_cast<LongType>(blockDim.x / WARP_SIZE) * kTiledColumnsPerWarp;
  typename Format::Scale second = static_cast<typename Format::Scale>(1);
  if constexpr (Format::kHasSecondScale) {
    second = secondScale[0];
    if (blockIdx.x == 0 && threadIdx.x == 0) modelOptScaleChecked(second);
  }
  const auto weightScale = Format::weightScale(scale, second);

  for (LongType blockColumn = static_cast<LongType>(blockIdx.x) * columnsPerBlock; blockColumn < nColumns;
       blockColumn += static_cast<LongType>(gridDim.x) * columnsPerBlock) {
    const LongType warpColumn = blockColumn + static_cast<LongType>(warp) * kTiledColumnsPerWarp;

    for (LongType rowBase = 0; rowBase < rows; rowBase += kTiledRowsPerPass) {
      const int passRows = static_cast<int>(sd::math::sd_min<LongType>(rows - rowBase, kTiledRowsPerPass));
      AccT sum[kTiledColumnsPerWarp][kTiledRowsPerPass];
      for (int c = 0; c < kTiledColumnsPerWarp; ++c)
        for (int r = 0; r < kTiledRowsPerPass; ++r) sum[c][r] = static_cast<AccT>(0);

      for (LongType tileStart = 0; tileStart < kLength; tileStart += kTileLength) {
        const int tileWords =
            static_cast<int>(sd::math::sd_min<LongType>(kLength - tileStart, kTileLength)) / kElementsPerWord;

        __syncthreads();  // every warp is done reading the previous tile
        for (int i = static_cast<int>(threadIdx.x); i < passRows * kElementsPerWord * tileWords;
             i += static_cast<int>(blockDim.x)) {
          const int tileWord = i % tileWords;
          const int element = (i / tileWords) % kElementsPerWord;
          const int r = i / (tileWords * kElementsPerWord);
          const AccT value = static_cast<AccT>(
              x[(rowBase + r) * kLength + tileStart + tileWord * kElementsPerWord + element]);
          activations[r][element * kTileWords + tileWord] = Format::template activation<AccT>(value, second);
        }
        __syncthreads();

        const LongType tileWordStart = tileStart / kElementsPerWord;
        for (int tileWord = lane; tileWord < tileWords; tileWord += WARP_SIZE) {
          const LongType word = tileWordStart + tileWord;
          for (int c = 0; c < kTiledColumnsPerWarp; ++c) {
            const LongType n = warpColumn + c;
            if (n >= nColumns) break;  // warp-uniform

            AccT weights[kElementsPerWord];
            tiledWord<X, AccT>(Format{}, w, scale, weightScale, scaleStride, n, word, kLength, weights);

            for (int r = 0; r < kTiledRowsPerPass; ++r) {
              if (r >= passRows) break;  // warp-uniform
              for (int e = 0; e < kElementsPerWord; ++e)
                sum[c][r] = sd::math::sd_fma<AccT>(activations[r][e * kTileWords + tileWord], weights[e],
                                                   sum[c][r]);
            }
          }
        }
      }

      // Ordered lane fold. warpReduceSum folds in butterfly (offset-halving)
      // order, which reassociates the partials and was observed to flip
      // one-ULP BF16 storage boundaries against the general path's left fold.
      // Ascending offsets make lane 0 absorb its neighbours first and larger
      // partials enter last, matching the general path's fold shape.
      for (int c = 0; c < kTiledColumnsPerWarp; ++c) {
        const LongType n = warpColumn + c;
        if (n >= nColumns) break;  // warp-uniform
        for (int r = 0; r < kTiledRowsPerPass; ++r) {
          if (r >= passRows) break;  // warp-uniform
          AccT total = sum[c][r];
          for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
            const AccT neighbor = __shfl_down_sync(0xffffffff, total, offset);
            if (lane + offset < WARP_SIZE) total += neighbor;
          }
          if (lane == 0) {
            const LongType outIdx = (rowBase + r) * nColumns + n;
            if constexpr (std::is_same<Z, ModelOptDynamicOutput>::value) {
              storeModelOptOutput<AccT>(z, zType, outIdx, total);
            } else {
              static_cast<Z*>(z)[outIdx] = sd::sd_cast<AccT, Z>(total);
            }
          }
        }
      }
    }
  }
}

// Neither a content stamp nor a view's cache key records the element type the
// scales were read as, and the stamp's rule (ContentPredicate::
// MODELOPT_SCALES_VALID) is "every E4M3 block scale is positive and finite", so
// only scale tensors stored as E4M3 remember a successful scan; other scale
// tensors (the FP8 format's one FP32 weight scale) are scanned each call.
template <typename Format>
static constexpr bool kModelOptScaleScansRemembered =
    std::is_same<typename Format::ScaleStorage, float8_e4m3>::value;

// Host-current scales are validated here, before any launch, so invalid input
// fails with an exception instead of a device trap; the compute kernels also
// validate every scale they read on the stream.
//  - The format's scalar scale (NVFP4 global scale, FP8 input scale) is
//    checked whenever its host copy is current: one comparison per call.
//  - The format's scale tensor is scanned when its host copy is current. NVFP4
//    block scales are constants loaded with the model, and rescanning them per
//    call was pure overhead (measured 24.3 ms/call on the 27B, 3.1 s/token
//    across 129 calls/token), so a successful scan is remembered by the version
//    of the contents, never by address: the allocator reuses addresses, and a
//    released valid scale must not vouch for an invalid one placed in the same
//    storage. A tensor covering its whole DataBuffer records a content stamp on
//    it; a view of part of a buffer is remembered by the buffer's content
//    version plus the elements the view covers, since views of one buffer cover
//    different elements. Any write to the buffer, or new storage attached to
//    it, retires both. Failures are never remembered: an invalid tensor
//    re-scans and re-throws on every call.
template <typename Format>
static void validateHostCurrentScales(NDArray* scale, NDArray* secondScale) {
  if constexpr (Format::kHasSecondScale) {
    if (secondScale->isActualOnHostSide()) modelOptCheckSecondScale<Format>(secondScale);
  }
  if (scale->isEmpty() || !scale->isActualOnHostSide()) return;
  DataBuffer* buffer = scale->dataBuffer();
  if (buffer == nullptr || buffer->primary() == nullptr) return;
  // Content versions exist only where the backend records every write.
  if (!kModelOptScaleScansRemembered<Format> || !buffer->tracksContentWrites()) {
    modelOptCheckScaleTensor<Format>(scale);
    return;
  }
  // A stamp describes the whole buffer, so it is only read or written when the
  // array covers every byte of it.
  if (scale->offset() == 0 && shape::isDenseRowMajor(scale->shapeInfo()) &&
      scale->lengthOf() * static_cast<LongType>(scale->sizeOfT()) == buffer->getLenInBytes()) {
    if (buffer->isContentValidated(ContentPredicate::MODELOPT_SCALES_VALID)) return;
    modelOptCheckScaleTensor<Format>(scale);
    buffer->stampContentValidated(ContentPredicate::MODELOPT_SCALES_VALID);
    return;
  }
  // The key is sampled before the scan, so a write during it retires the key.
  const LongType* strides = scale->stridesOf();
  std::vector<uint64_t> key = {buffer->contentGeneration(), static_cast<uint64_t>(buffer->lastWriteTick()),
                               static_cast<uint64_t>(scale->offset())};
  for (int d = 0; d < scale->rankOf(); ++d) {
    key.push_back(static_cast<uint64_t>(scale->sizeAt(d)));
    key.push_back(static_cast<uint64_t>(strides[d]));
  }
  // Entries of released buffers are never looked up again; the bound keeps
  // them from accumulating, and overflowing it only costs rescans.
  static constexpr size_t kMaxValidatedViews = 4096;
  static std::mutex mutex;
  static std::set<std::vector<uint64_t>> validated;
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (validated.count(key) != 0) return;
  }
  modelOptCheckScaleTensor<Format>(scale);
  std::lock_guard<std::mutex> lock(mutex);
  if (validated.size() >= kMaxValidatedViews) validated.clear();
  validated.insert(key);
}

// Fast-path proof. Every precondition is explicit; no ews() shortcut. Each
// operand must be dense C-order with exactly the row-major strides its shape
// implies, and the packed weight rows must be whole 32-bit words so the
// lane-strided uint32_t loads stay aligned. Dense-stride offset views pass the
// stride proof but must also carry a word-aligned shifted base; anything else
// falls back to the general view-safe kernel.
static bool modelOptTiledEligible(NDArray* x, NDArray* w, NDArray* scale, NDArray* z) {
  if (x->isEmpty() || w->isEmpty() || scale->isEmpty() || z->isEmpty()) return false;
  const LongType k = x->sizeAt(-1);
  // K must cover at least one full 32-lane warp of 8-element words (256 elements)
  // and be a whole number of lane words: smaller K leaves most warp lanes idle and
  // belongs on the general sequential kernel (which also matches CPU / SERIAL_FMA).
  if (k < static_cast<LongType>(sd::device::WARP_SIZE) * kElementsPerWord || k % kElementsPerWord != 0)
    return false;
  // X must be a dense [rows, K] row-major block (rank-1 is a single K row);
  // W dense [N, K/2] (NVFP4) or [N, K] (FP8); NVFP4 block scales dense
  // [N, K/16] (the FP8 scale is a rank-0 scalar, trivially dense); Z dense
  // [rows, N] over the flattened leading dims. The kernel addresses every
  // operand as exactly that packed layout.
  if (!shape::isDenseRowMajor(x->shapeInfo()) || !shape::isDenseRowMajor(w->shapeInfo()) ||
      !shape::isDenseRowMajor(scale->shapeInfo()) || !shape::isDenseRowMajor(z->shapeInfo()))
    return false;
  // Word alignment: the shifted view base and every row start must be
  // aligned for the reinterpret_cast<uint32_t*> loads.
  const uintptr_t wBase = reinterpret_cast<uintptr_t>(w->specialBuffer());
  return wBase % alignof(uint32_t) == 0;
}

template <typename X, typename Z, typename Format>
static void modelOptLinear_(Format, LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                            NDArray* secondScale, NDArray* z, dim3 dims) {
  auto* stream = context->getCudaStream();
  const LongType needed = (z->lengthOf() - 1) / dims.y + 1;
  const unsigned int blocks = needed < dims.x ? static_cast<unsigned int>(needed) : dims.x;
  modelOptLinearKernel<X, Z, Format><<<blocks, dims.y, dims.z, *stream>>>(
      x->isEmpty() ? nullptr : static_cast<const X*>(x->specialBuffer()),
      w->isEmpty() ? nullptr : static_cast<const typename Format::Storage*>(w->specialBuffer()),
      scale->isEmpty() ? nullptr : static_cast<const typename Format::ScaleStorage*>(scale->specialBuffer()),
      secondScale != nullptr ? static_cast<const typename Format::Scale*>(secondScale->specialBuffer()) : nullptr,
      z->specialBuffer(), z->dataType(), x->specialShapeInfo(), w->specialShapeInfo(), scale->specialShapeInfo(),
      z->specialShapeInfo(), z->lengthOf());
}

template <typename X, typename Z, typename Format>
static void modelOptLinearTiled_(Format, LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                                 NDArray* secondScale, NDArray* z, dim3 dims) {
  auto* stream = context->getCudaStream();
  const LongType rank = x->rankOf();
  const LongType kLength = x->sizeAt(-1);
  const LongType rows = rank == 1 ? 1 : x->lengthOf() / kLength;
  const LongType nColumns = w->sizeAt(0);
  const LongType columnsPerBlock =
      static_cast<LongType>(dims.y / sd::device::WARP_SIZE) * kTiledColumnsPerWarp;
  const LongType needed = (nColumns + columnsPerBlock - 1) / columnsPerBlock;
  unsigned int blocks = needed < dims.x ? static_cast<unsigned int>(needed) : dims.x;
  if (blocks == 0) blocks = 1;
  const LongType scaleStride = modelOptFp8ScaleChannelStride(scale->shapeInfo());
  modelOptLinearTiledKernel<X, Z, Format><<<blocks, dims.y, dims.z, *stream>>>(
      static_cast<const X*>(x->specialBuffer()), static_cast<const typename Format::Storage*>(w->specialBuffer()),
      static_cast<const typename Format::ScaleStorage*>(scale->specialBuffer()),
      secondScale != nullptr ? static_cast<const typename Format::Scale*>(secondScale->specialBuffer()) : nullptr,
      z->specialBuffer(), z->dataType(), rows, nColumns, kLength, scaleStride);
}

template <typename X, typename Format>
static void modelOptLinearFloatOut_(Format format, LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                                    NDArray* secondScale, NDArray* z, dim3 dims) {
  modelOptLinear_<X, float>(format, context, x, w, scale, secondScale, z, dims);
}

template <typename X, typename Format>
static void modelOptLinearAnyOut_(Format format, LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                                  NDArray* secondScale, NDArray* z, dim3 dims) {
  modelOptLinear_<X, ModelOptDynamicOutput>(format, context, x, w, scale, secondScale, z, dims);
}

template <typename X, typename Format>
static void modelOptLinearTiledFloatOut_(Format format, LaunchContext* context, NDArray* x, NDArray* w,
                                         NDArray* scale, NDArray* secondScale, NDArray* z, dim3 dims) {
  modelOptLinearTiled_<X, float>(format, context, x, w, scale, secondScale, z, dims);
}

template <typename X, typename Format>
static void modelOptLinearTiledAnyOut_(Format format, LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                                       NDArray* secondScale, NDArray* z, dim3 dims) {
  modelOptLinearTiled_<X, ModelOptDynamicOutput>(format, context, x, w, scale, secondScale, z, dims);
}

// Launch-limit queries are cached per device; cudaGetDeviceProperties costs
// tens of microseconds and the decode path calls this op hundreds of times per
// token. Device properties are immutable for the process lifetime, so the
// first successful query wins.
static const cudaDeviceProp& modelOptDeviceProps(LaunchContext* context) {
  static std::mutex mutex;
  static std::unordered_map<int, cudaDeviceProp> cache;
  const int deviceId = context->getDeviceID();
  std::lock_guard<std::mutex> lock(mutex);
  auto found = cache.find(deviceId);
  if (found != cache.end()) return found->second;
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, deviceId) != cudaSuccess)
    throw std::runtime_error("ModelOpt linear: unable to query launch limits");
  return cache.emplace(deviceId, prop).first->second;
}

// Named launch dimensions are environment-overridable; reject anything the
// device cannot launch before it reaches a kernel.
static dim3 modelOptLaunchDims(const char* name, const cudaDeviceProp& prop) {
  const dim3 dims = getLaunchDims(name);
  if (dims.x == 0 || dims.y == 0 || dims.x > static_cast<unsigned int>(prop.maxGridSize[0]) ||
      dims.y > static_cast<unsigned int>(prop.maxThreadsPerBlock) ||
      dims.y > static_cast<unsigned int>(prop.maxThreadsDim[0]) || dims.z > prop.sharedMemPerBlock)
    throw std::invalid_argument(std::string("ModelOpt linear: invalid launch dimensions for ") + name);
  return dims;
}

// ─── Scaled GEMM on tensor cores: quantize once, then one cuBLASLt GEMM ─────
//
// Produces the dense row-major activation operand q = modelOptQuantize(x,
// inputScale) — the quantizer the native kernels apply per element — from an
// X of any layout. It also carries the on-stream validation of both scalar
// scales, which the library GEMM cannot perform.
template <typename X, typename Format>
SD_KERNEL static void modelOptQuantizeKernel(const X* x, const LongType* xShapeInfo,
                                             typename Format::Activation* quantized, LongType length,
                                             const typename Format::Scale* inputScale,
                                             const typename Format::ScaleStorage* weightScale) {
  using AccT = ModelOptAcc<X>;
  const AccT scale = static_cast<AccT>(inputScale[0]);
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    modelOptScaleChecked(inputScale[0]);
    Format::weightScale(weightScale, inputScale[0]);  // the per-tensor weight factor, checked
  }
  const int rank = shape::rank(xShapeInfo);
  const LongType* xShape = shape::shapeOf(xShapeInfo);
  const LongType* xStrides = shape::stride(xShapeInfo);
  for (LongType linearIndex = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linearIndex < length;
       linearIndex += static_cast<LongType>(gridDim.x) * blockDim.x) {
    LongType coords[SD_MAX_RANK];
    INDEX2COORDS(linearIndex, rank, xShape, coords);
    LongType xOffset = 0;
    COORDS2INDEX(rank, xStrides, coords, xOffset);
    quantized[linearIndex] = modelOptQuantize<typename Format::Activation, AccT>(static_cast<AccT>(x[xOffset]), scale);
  }
}

template <typename X, typename Format>
SD_KERNEL __launch_bounds__(256, 4) static void modelOptQuantizeDenseVec8Kernel(
    const X* __restrict__ x, typename Format::Activation* __restrict__ quantized, LongType length,
    const typename Format::Scale* __restrict__ inputScale,
    const typename Format::ScaleStorage* __restrict__ weightScale) {
  using AccT = ModelOptAcc<X>;
  using Q = typename Format::Activation;
  const AccT scale = static_cast<AccT>(inputScale[0]);
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    modelOptScaleChecked(inputScale[0]);
    Format::weightScale(weightScale, inputScale[0]);  // the per-tensor weight factor, checked
  }
  const auto quantizer = ModelOptQuantizer<Q, AccT>::of(scale);
  const auto* srcVec = reinterpret_cast<const uint4*>(x);
  auto decodeVec8 = [](const uint4 raw, AccT (&vals)[8]) {
#if defined(HAS_FLOAT16)
    if constexpr (std::is_same<X, float16>::value) {
      const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      const float2 a45 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
      const float2 a67 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
      vals[0] = static_cast<AccT>(a01.x); vals[1] = static_cast<AccT>(a01.y);
      vals[2] = static_cast<AccT>(a23.x); vals[3] = static_cast<AccT>(a23.y);
      vals[4] = static_cast<AccT>(a45.x); vals[5] = static_cast<AccT>(a45.y);
      vals[6] = static_cast<AccT>(a67.x); vals[7] = static_cast<AccT>(a67.y);
    }
#endif
#if defined(HAS_BFLOAT16)
    if constexpr (std::is_same<X, bfloat16>::value) {
      vals[0] = static_cast<AccT>(__uint_as_float((raw.x & 0xFFFFu) << 16));
      vals[1] = static_cast<AccT>(__uint_as_float(raw.x & 0xFFFF0000u));
      vals[2] = static_cast<AccT>(__uint_as_float((raw.y & 0xFFFFu) << 16));
      vals[3] = static_cast<AccT>(__uint_as_float(raw.y & 0xFFFF0000u));
      vals[4] = static_cast<AccT>(__uint_as_float((raw.z & 0xFFFFu) << 16));
      vals[5] = static_cast<AccT>(__uint_as_float(raw.z & 0xFFFF0000u));
      vals[6] = static_cast<AccT>(__uint_as_float((raw.w & 0xFFFFu) << 16));
      vals[7] = static_cast<AccT>(__uint_as_float(raw.w & 0xFFFF0000u));
    }
#endif
  };

  if ((length & 15) == 0 && (reinterpret_cast<uintptr_t>(quantized) & 15u) == 0u) {
    auto* dstVec16 = reinterpret_cast<uint4*>(quantized);
    const LongType vec16Count = length >> 4;
    const LongType fullWarps = vec16Count >> 5;
    const LongType globalTid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType globalWarp = globalTid >> 5;
    const LongType totalWarps = (static_cast<LongType>(gridDim.x) * blockDim.x) >> 5;
    const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31u);
    const unsigned int srcEven = (lane & 15u) << 1;
    const unsigned int srcOdd = srcEven | 1u;
    const bool hiHalf = (lane >= 16u);

    // Warp-coalesced 512B LDG.128 + register-shuffle 512B STG.128: eliminates
    // stride-2 cache-line splitting on srcVec while keeping both LDG.128s in flight.
    for (LongType w = globalWarp; w < fullWarps; w += totalWarps) {
      const LongType wBase = w << 5;
      const LongType sBase = wBase << 1;
      const uint4 rawA = __ldcs(srcVec + sBase + lane);
      const uint4 rawB = __ldcs(srcVec + sBase + 32 + lane);
      AccT valsA[8];
      AccT valsB[8];
      decodeVec8(rawA, valsA);
      decodeVec8(rawB, valsB);
      Q codesA[8];
      Q codesB[8];
      quantizer.template quantize<8>(valsA, codesA);
      quantizer.template quantize<8>(valsB, codesB);
      uint2 pA, pB;
      memcpy(&pA, codesA, sizeof(uint2));
      memcpy(&pB, codesB, sizeof(uint2));
      const uint32_t a0 = __shfl_sync(0xffffffffu, pA.x, srcEven);
      const uint32_t a1 = __shfl_sync(0xffffffffu, pA.y, srcEven);
      const uint32_t a2 = __shfl_sync(0xffffffffu, pA.x, srcOdd);
      const uint32_t a3 = __shfl_sync(0xffffffffu, pA.y, srcOdd);
      const uint32_t b0 = __shfl_sync(0xffffffffu, pB.x, srcEven);
      const uint32_t b1 = __shfl_sync(0xffffffffu, pB.y, srcEven);
      const uint32_t b2 = __shfl_sync(0xffffffffu, pB.x, srcOdd);
      const uint32_t b3 = __shfl_sync(0xffffffffu, pB.y, srcOdd);
      dstVec16[wBase + lane] = make_uint4(hiHalf ? b0 : a0, hiHalf ? b1 : a1,
                                          hiHalf ? b2 : a2, hiHalf ? b3 : a3);
    }
    const LongType tailStart = fullWarps << 5;
    for (LongType i = tailStart + globalTid; i < vec16Count;
         i += static_cast<LongType>(gridDim.x) * blockDim.x) {
      const uint4 raw0 = __ldg(srcVec + i * 2);
      const uint4 raw1 = __ldg(srcVec + i * 2 + 1);
      AccT vals0[8];
      AccT vals1[8];
      decodeVec8(raw0, vals0);
      decodeVec8(raw1, vals1);
      Q codes0[8];
      Q codes1[8];
      quantizer.template quantize<8>(vals0, codes0);
      quantizer.template quantize<8>(vals1, codes1);
      uint2 p0, p1;
      memcpy(&p0, codes0, sizeof(uint2));
      memcpy(&p1, codes1, sizeof(uint2));
      dstVec16[i] = make_uint4(p0.x, p0.y, p1.x, p1.y);
    }
    return;
  }

  auto* dstVec = reinterpret_cast<uint2*>(quantized);
  const LongType vecCount = length >> 3;
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < vecCount;
       i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const uint4 raw = __ldg(srcVec + i);
    AccT vals[8];
    decodeVec8(raw, vals);
    Q codes[8];
    quantizer.template quantize<8>(vals, codes);
    uint2 packed;
    memcpy(&packed, codes, sizeof(uint2));
    dstVec[i] = packed;
  }
}

template <typename X, typename Format>
static void modelOptQuantize_(Format, LaunchContext* context, NDArray* x, typename Format::Activation* quantized,
                              NDArray* scale, NDArray* secondScale, dim3 dims) {
  const LongType length = x->lengthOf();
  if constexpr (sizeof(typename Format::Activation) == 1 &&
                (std::is_same<X, float16>::value || std::is_same<X, bfloat16>::value)) {
    if (length > 0 && (length & 7) == 0 && shape::isDenseRowMajor(x->shapeInfo()) &&
        (reinterpret_cast<uintptr_t>(x->specialBuffer()) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(quantized) & 7u) == 0u) {
      const bool vec16 = ((length & 15) == 0) && ((reinterpret_cast<uintptr_t>(quantized) & 15u) == 0u);
      const LongType workCount = vec16 ? (length >> 4) : (length >> 3);
      const LongType needed = (workCount - 1) / dims.y + 1;
      const unsigned int maxBlocks = dims.x < 1536u ? 1536u : dims.x;
      const unsigned int blocks = needed < maxBlocks ? static_cast<unsigned int>(needed) : maxBlocks;
      modelOptQuantizeDenseVec8Kernel<X, Format><<<blocks, dims.y, dims.z, *context->getCudaStream()>>>(
          static_cast<const X*>(x->specialBuffer()), quantized, length,
          static_cast<const typename Format::Scale*>(secondScale->specialBuffer()),
          static_cast<const typename Format::ScaleStorage*>(scale->specialBuffer()));
      return;
    }
  }
  const LongType needed = (length - 1) / dims.y + 1;
  const unsigned int blocks = needed < dims.x ? static_cast<unsigned int>(needed) : dims.x;
  modelOptQuantizeKernel<X, Format><<<blocks, dims.y, dims.z, *context->getCudaStream()>>>(
      static_cast<const X*>(x->specialBuffer()), x->specialShapeInfo(), quantized, length,
      static_cast<const typename Format::Scale*>(secondScale->specialBuffer()),
      static_cast<const typename Format::ScaleStorage*>(scale->specialBuffer()));
}

// cuBLASLt scaled GEMMs need 16-byte aligned operand bases and leading
// dimensions. W and Z are addressed as dense row-major matrices; X needs no
// layout proof because the quantizer writes a dense copy.
static constexpr LongType kModelOptLtAlignment = 16;

// The scaled GEMM accumulates in FP32 (CUBLAS_COMPUTE_32F_PEDANTIC, see
// MmulHelper::ltMatmulScaled), so it takes only activations whose compute type
// (ModelOptAcc: a floating X's aggregate, FLOAT for an integer X) is that
// accumulator; a wider one (DOUBLE) keeps the native kernels.
using ModelOptLtAccumulator = float;

template <typename X>
static bool modelOptLtAccumulates() {
  return std::is_same<ModelOptAcc<X>, ModelOptLtAccumulator>::value;
}

template <typename Format>
static bool modelOptLtEligible(NDArray* x, NDArray* w, NDArray* z) {
  bool accumulates = false;
  const DataType xType = x->dataType();
  // The FP8 activations sit outside SD_NUMERIC_TYPES: their own explicit cases.
  if (xType == DataType::FLOAT8) {
    accumulates = modelOptLtAccumulates<float8_e4m3>();
  } else if (xType == DataType::FLOAT8_E5M2) {
    accumulates = modelOptLtAccumulates<float8_e5m2>();
  } else {
    BUILD_SINGLE_SELECTOR(xType, accumulates = modelOptLtAccumulates, (), SD_NUMERIC_TYPES);
  }
  if (!accumulates) return false;
  // The library writes its FP32 sums to a FLOAT32 / HALF / BFLOAT16 output; DOUBLE, integer, or FP8 outputs take the
  // native kernels' sd_cast store.
  const DataType zType = z->dataType();
  if (zType != DataType::FLOAT32 && zType != DataType::HALF && zType != DataType::BFLOAT16) return false;
  const LongType depth = x->sizeAt(-1);
  const LongType columns = w->sizeAt(0);
  const LongType depthBytes = depth * static_cast<LongType>(sizeof(typename Format::Activation));
  if (depth <= 0 || depthBytes % kModelOptLtAlignment != 0) return false;
  if ((columns * static_cast<LongType>(z->sizeOfT())) % kModelOptLtAlignment != 0) return false;
  if (!shape::isDenseRowMajor(w->shapeInfo()) || !shape::isDenseRowMajor(z->shapeInfo())) return false;
  return reinterpret_cast<uintptr_t>(w->specialBuffer()) % kModelOptLtAlignment == 0 &&
         reinterpret_cast<uintptr_t>(z->specialBuffer()) % kModelOptLtAlignment == 0;
}

struct ModelOptPrefillScratch {
  void* ptr;
  size_t bytes;
};

// Zero-extra-VRAM sibling-projection quantized-activation reuse across consecutive ModelOpt
// linear ops sharing the exact same input X on the same stream (e.g. gate_proj + up_proj
// in NVFP4 and in_proj_qkv + in_proj_z / q+k+v in FP8).
static bool modelOptActReuseEnabled() {
  static const bool enabled = []() -> bool {
    const char* env = std::getenv("ND4J_MODELOPT_ACT_REUSE");
    if (env == nullptr || env[0] == '\0') return true;
    return !(env[0] == '0' || env[0] == 'f' || env[0] == 'F' ||
             (env[0] == 'o' && (env[1] == 'f' || env[1] == 'F')));
  }();
  return enabled;
}

struct ModelOptSlabActTag {
  cudaStream_t stream = nullptr;
  uint64_t contentGen = 0;
  uint64_t writeTick = 0;
  LongType offset = 0;
  const void* xSpecialPtr = nullptr;
  DataType xType = DataType::UNKNOWN;
  LongType rows = 0;
  LongType depth = 0;
  int mode = 0;  // 1 = NVFP4 W4A4, 2 = FP8 per-tensor
  // For mode == 2 (FP8 per-tensor): either exact host FP32 scale bits or content-version match.
  bool scaleByBits = false;
  uint32_t scaleBits = 0;
  uint64_t scaleGen = 0;
  uint64_t scaleTick = 0;
  LongType scaleOffset = 0;
  const void* scalePtr = nullptr;
};

static std::mutex& modelOptSlabActMutex() {
  static std::mutex m;
  return m;
}

static std::unordered_map<void*, ModelOptSlabActTag>& modelOptSlabActTags() {
  static std::unordered_map<void*, ModelOptSlabActTag> tags;
  return tags;
}

static void invalidateModelOptSlabActTag(void* slabPtr) {
  if (slabPtr == nullptr) return;
  std::lock_guard<std::mutex> lock(modelOptSlabActMutex());
  modelOptSlabActTags().erase(slabPtr);
}

static bool buildModelOptSlabActTag(NDArray* x, NDArray* inputScale, cudaStream_t stream,
                                    LongType rows, LongType depth, int mode, ModelOptSlabActTag& out) {
  if (!modelOptActReuseEnabled() || x == nullptr) return false;
  DataBuffer* buf = x->dataBuffer();
  if (buf == nullptr || !buf->tracksContentWrites()) return false;
  out = ModelOptSlabActTag{};
  out.stream = stream;
  out.contentGen = buf->contentGeneration();
  out.writeTick = static_cast<uint64_t>(buf->lastWriteTick());
  out.offset = x->offset();
  out.xSpecialPtr = x->specialBuffer();
  out.xType = x->dataType();
  out.rows = rows;
  out.depth = depth;
  out.mode = mode;
  if (mode == 2) {
    if (inputScale == nullptr) return false;
    if (inputScale->isActualOnHostSide() && inputScale->dataType() == DataType::FLOAT32 &&
        inputScale->buffer() != nullptr) {
      const float sv = static_cast<const float*>(inputScale->buffer())[inputScale->offset()];
      uint32_t bits = 0u;
      std::memcpy(&bits, &sv, sizeof(bits));
      out.scaleByBits = true;
      out.scaleBits = bits;
    } else {
      DataBuffer* sbuf = inputScale->dataBuffer();
      if (sbuf == nullptr || !sbuf->tracksContentWrites()) return false;
      out.scaleByBits = false;
      out.scaleGen = sbuf->contentGeneration();
      out.scaleTick = static_cast<uint64_t>(sbuf->lastWriteTick());
      out.scaleOffset = inputScale->offset();
      out.scalePtr = inputScale->specialBuffer();
    }
  }
  return true;
}

static bool matchModelOptSlabActTag(void* slabPtr, const ModelOptSlabActTag& tag) {
  std::lock_guard<std::mutex> lock(modelOptSlabActMutex());
  auto& tags = modelOptSlabActTags();
  auto it = tags.find(slabPtr);
  if (it == tags.end()) return false;
  const auto& cur = it->second;
  if (cur.stream != tag.stream || cur.contentGen != tag.contentGen ||
      cur.writeTick != tag.writeTick || cur.offset != tag.offset ||
      cur.xSpecialPtr != tag.xSpecialPtr || cur.xType != tag.xType ||
      cur.rows != tag.rows || cur.depth != tag.depth || cur.mode != tag.mode) {
    return false;
  }
  if (tag.mode == 2) {
    if (cur.scaleByBits && tag.scaleByBits) return cur.scaleBits == tag.scaleBits;
    if (!cur.scaleByBits && !tag.scaleByBits) {
      return cur.scaleGen == tag.scaleGen && cur.scaleTick == tag.scaleTick &&
             cur.scaleOffset == tag.scaleOffset && cur.scalePtr == tag.scalePtr;
    }
    return false;
  }
  return true;
}

static void recordModelOptSlabActTag(void* slabPtr, const ModelOptSlabActTag& tag) {
  std::lock_guard<std::mutex> lock(modelOptSlabActMutex());
  modelOptSlabActTags()[slabPtr] = tag;
}

template <typename Format>
SD_KERNEL static void modelOptValidateFp8ScalesKernel(const typename Format::Scale* __restrict__ inputScale,
                                                      const typename Format::ScaleStorage* __restrict__ weightScale) {
  modelOptScaleChecked(inputScale[0]);
  Format::weightScale(weightScale, inputScale[0]);
}

SD_KERNEL static void modelOptNvfp4UpdateAlphaKernel(const uint32_t* __restrict__ amaxBits,
                                                     const float* __restrict__ wGlobalScalePtr,
                                                     float* __restrict__ alphaBetaOut) {
  const float xAmax = __uint_as_float(*amaxBits);
  const float xGlobalScale = (xAmax > 0.0f && isfinite(xAmax)) ? (xAmax / (448.0f * 6.0f)) : 1.0f;
  const float wGlobalScale = modelOptScaleChecked(wGlobalScalePtr != nullptr ? *wGlobalScalePtr : 1.0f);
  alphaBetaOut[0] = reproducible::multiply<float>(xGlobalScale, wGlobalScale);
  alphaBetaOut[1] = 0.0f;
}

static ModelOptPrefillScratch acquireModelOptPrefillScratch(cudaStream_t stream, const cudaDeviceProp& prop,
                                                            bool capturing);

// Z = (inputScale * weightScale) * Q(X) . W^T. Each Q(x) * w product is exact
// in FP32 and the scale product multiplies each output's sum once; the
// library owns the FP32 accumulation order. The native kernels multiply the
// dequantized operands (Q(x) * inputScale) * (w * weightScale), so the two
// paths agree to an FP32 accumulation-error bound, not bit for bit. Returns
// false when cuBLASLt has no algorithm for the problem.
template <typename Format>
static bool modelOptLinearLt(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                             NDArray* secondScale, NDArray* z, const cudaDeviceProp& prop,
                             bool capturing) {
  using Operand = typename Format::Activation;
  static_assert(std::is_same<Operand, typename Format::Weight>::value, "cuBLASLt multiplies operands of one type");
  static_assert(std::is_same<typename Format::Scale, float>::value &&
                    std::is_same<typename Format::ScaleStorage, float>::value,
                "cuBLASLt takes FP32 scale pointers");
  const LongType depth = x->sizeAt(-1);
  const LongType rows = x->lengthOf() / depth;
  const size_t quantBytes = static_cast<size_t>(rows) * static_cast<size_t>(depth) * sizeof(Operand);
  auto* stream = context->getCudaStream();
  Operand* quantized = nullptr;
  void* slabPtr = nullptr;
  std::unique_ptr<PointersManager> fallbackManager;
  if (stream != nullptr) {
    const ModelOptPrefillScratch slab = acquireModelOptPrefillScratch(*stream, prop, capturing);
    // Preserve the trailing 256 bytes of the shared per-stream slab (stores the zeroed 16B beta scalar).
    if (slab.ptr != nullptr && slab.bytes > 256ULL && quantBytes <= slab.bytes - 256ULL) {
      quantized = static_cast<Operand*>(slab.ptr);
      slabPtr = slab.ptr;
    }
  }
  if (quantized == nullptr) {
    if (capturing) {
      // Never bump-allocate ephemeral multi-MB activation scratch from the persistent CUDA Graph
      // capture workspace: across dozens of layers in a merged segment that exhausts the arena.
      return false;
    }
    fallbackManager.reset(new PointersManager(context, "modelOptLinearLt"));
    quantized = static_cast<Operand*>(fallbackManager->allocateDevMem(quantBytes));
  }
  ModelOptSlabActTag actTag{};
  const bool actTrackable = (slabPtr != nullptr) && !capturing &&
                            buildModelOptSlabActTag(x, secondScale, *stream, rows, depth, /*mode=*/2, actTag);
  const bool reuseQuantAct = actTrackable && matchModelOptSlabActTag(slabPtr, actTag);
  if (reuseQuantAct) {
    modelOptValidateFp8ScalesKernel<Format><<<1, 1, 0, *stream>>>(
        static_cast<const typename Format::Scale*>(secondScale->specialBuffer()),
        static_cast<const typename Format::ScaleStorage*>(scale->specialBuffer()));
  } else {
    if (slabPtr != nullptr) invalidateModelOptSlabActTag(slabPtr);
    const dim3 dims = modelOptLaunchDims("modelopt_fp8_quantize", prop);
    if (x->dataType() == DataType::FLOAT8) {
      modelOptQuantize_<float8_e4m3>(Format{}, context, x, quantized, scale, secondScale, dims);
    } else if (x->dataType() == DataType::FLOAT8_E5M2) {
      modelOptQuantize_<float8_e5m2>(Format{}, context, x, quantized, scale, secondScale, dims);
    } else {
      BUILD_SINGLE_SELECTOR(x->dataType(), modelOptQuantize_,
                            (Format{}, context, x, quantized, scale, secondScale, dims), SD_NUMERIC_TYPES);
    }
  }
  const bool ok = MmulHelper::ltMatmulScaled(context, quantized, w->specialBuffer(), z->specialBuffer(), rows,
                                             w->sizeAt(0), depth, DataTypeUtils::fromT<Operand>(), z->dataType(),
                                             static_cast<const typename Format::Scale*>(secondScale->specialBuffer()),
                                             static_cast<const typename Format::ScaleStorage*>(scale->specialBuffer()));
  if (slabPtr != nullptr) {
    if (ok && actTrackable) {
      recordModelOptSlabActTag(slabPtr, actTag);
    } else {
      invalidateModelOptSlabActTag(slabPtr);
    }
  }
  return ok;
}

// An FP8 activation (E4M3 / E5M2) on the native kernels: the two FP8 storages sit outside SD_NUMERIC_TYPES
// (types.h keeps SD_FP8_TYPES_L out of the shared lists), so they are dispatched by their own explicit cases, with
// the same two output contracts and the same tiled / general choice.
template <typename X, typename Format>
static void modelOptLinearFp8Activation_(Format format, LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                                         NDArray* secondScale, NDArray* z, dim3 dims, bool tiled) {
  const DataType zType = z->dataType();
  if (zType == x->dataType()) {
    if (tiled)
      modelOptLinearTiled_<X, X>(format, context, x, w, scale, secondScale, z, dims);
    else
      modelOptLinear_<X, X>(format, context, x, w, scale, secondScale, z, dims);
  } else if (zType == DataType::FLOAT32) {
    if (tiled)
      modelOptLinearTiled_<X, float>(format, context, x, w, scale, secondScale, z, dims);
    else
      modelOptLinear_<X, float>(format, context, x, w, scale, secondScale, z, dims);
  } else {
    if (tiled)
      modelOptLinearTiled_<X, ModelOptDynamicOutput>(format, context, x, w, scale, secondScale, z, dims);
    else
      modelOptLinear_<X, ModelOptDynamicOutput>(format, context, x, w, scale, secondScale, z, dims);
  }
}

// ─── Prefill fast path: column-stripped dequantize → cuBLASLt Tensor Core GEMM ──
//
// WeightOnlyGemm uses 16x8 decode tiles, which streams each weight matrix once per
// 16 rows (128x DRAM re-reads at M=2048). For prefill (rows > 16) with HALF/BFLOAT16
// activations, dequantizing one column strip of W into a fixed per-(device, stream)
// VRAM-sized scratch slab (32 MiB on <24 GiB GPUs, 64 MiB on >=24 GiB, 192 MiB on >=48 GiB
// GPUs/APUs so 27B MLP/QKV projections run in a single strip instead of 6 strips) and
// invoking cuBLASLt TN GEMM reads each compressed weight once and reuses it across
// 128x128/256x128 Tensor Core tiles (~8-12x faster prefill) with zero per-layer
// persistent memory and full CUDA graph capture/replay safety.
static constexpr size_t kModelOptPrefillScratchMinBytes = 32ULL * 1024 * 1024;
static constexpr size_t kModelOptPrefillScratchMidBytes = 64ULL * 1024 * 1024;
static constexpr size_t kModelOptPrefillScratchLargeBytes = 192ULL * 1024 * 1024;
static constexpr LongType kModelOptPrefillStripAlign = 16;

struct ModelOptPrefillScratchKey {
  int deviceId;
  uintptr_t streamId;
  bool operator==(const ModelOptPrefillScratchKey& o) const {
    return deviceId == o.deviceId && streamId == o.streamId;
  }
};

struct ModelOptPrefillScratchKeyHash {
  size_t operator()(const ModelOptPrefillScratchKey& k) const {
    size_t h = std::hash<int>{}(k.deviceId);
    h ^= std::hash<uintptr_t>{}(k.streamId) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};

static size_t targetModelOptPrefillScratchBytes(const cudaDeviceProp& prop) {
  if (prop.totalGlobalMem >= (48ULL << 30)) return kModelOptPrefillScratchLargeBytes;
  if (prop.totalGlobalMem >= (24ULL << 30)) return kModelOptPrefillScratchMidBytes;
  return kModelOptPrefillScratchMinBytes;
}

static ModelOptPrefillScratch acquireModelOptPrefillScratch(cudaStream_t stream, const cudaDeviceProp& prop,
                                                            bool capturing) {
  int deviceId = 0;
  if (cudaGetDevice(&deviceId) != cudaSuccess) return {nullptr, 0};
  const ModelOptPrefillScratchKey key{deviceId, reinterpret_cast<uintptr_t>(stream)};
  static std::mutex lock;
  static std::unordered_map<ModelOptPrefillScratchKey, ModelOptPrefillScratch, ModelOptPrefillScratchKeyHash> slabs;
  std::lock_guard<std::mutex> guard(lock);
  auto it = slabs.find(key);
  if (it != slabs.end()) return it->second;
  if (capturing) return {nullptr, 0};

  const size_t targetBytes = targetModelOptPrefillScratchBytes(prop);
  void* ptr = nullptr;
  size_t allocBytes = targetBytes;
  cudaError_t err = cudaMalloc(&ptr, allocBytes);
  if ((err != cudaSuccess || ptr == nullptr) && allocBytes > kModelOptPrefillScratchMinBytes) {
    if (err != cudaSuccess) DebugHelper::clearExpectedCudaErrorNoexcept(err, "acquireModelOptPrefillScratch");
    ptr = nullptr;
    allocBytes = kModelOptPrefillScratchMinBytes;
    err = cudaMalloc(&ptr, allocBytes);
  }
  if (err != cudaSuccess || ptr == nullptr) {
    if (err != cudaSuccess) DebugHelper::clearExpectedCudaErrorNoexcept(err, "acquireModelOptPrefillScratch");
    return {nullptr, 0};
  }
  // Zero the trailing 16 bytes once at slab creation so cuBLASLt device-scalar alpha calls have a
  // persistent, capture-safe device-resident 0.0f beta pointer without any extra allocation.
  (void)cudaMemset(static_cast<char*>(ptr) + allocBytes - 16, 0, 16);
  const ModelOptPrefillScratch slab{ptr, allocBytes};
  slabs.emplace(key, slab);
  return slab;
}

// NVFP4 16-element block-vectorized prefill strip dequantization: each thread decodes one full
// 16-element NVFP4 scale block (one aligned 64-bit uint2 load + one UE4M3 scale load + one
// blockScale * globalScale multiply) directly to X (bfloat16/float16) and emits two 128-bit uint4
// stores, eliminating duplicate scale loads, 15/16 of global-scale multiplies, and the X->float->X
// round-trip while staying bit-identical to modelOptNvfp4Weight<X, float> (ADR 0122).
template <typename X>
SD_KERNEL static void modelOptDequantNvfp4StripKernel(const ModelOptNvfp4::Storage* __restrict__ w,
                                                      const ModelOptNvfp4::ScaleStorage* __restrict__ scale,
                                                      const ModelOptNvfp4::Scale* __restrict__ secondScale,
                                                      X* __restrict__ dst, LongType colStart, LongType stripCols,
                                                      LongType depth) {
  using Format = ModelOptNvfp4;
  static_assert(sizeof(X) == 2 && Format::kBlockLength == 16 && Format::kWeightsPerStorage == 2,
                "NVFP4 block-vectorized strip dequant requires 16-element blocks and 2-byte X");
  const float globalScale =
      modelOptScaleChecked(secondScale != nullptr ? *secondScale : 1.0f);
  const LongType blocksPerRow = depth / Format::kBlockLength;
  const LongType totalBlocks = stripCols * blocksPerRow;
  const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
  auto* dstVec = reinterpret_cast<uint4*>(dst);
  for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; idx < totalBlocks; idx += stride) {
    const LongType localCol = idx / blocksPerRow;
    const LongType block = idx % blocksPerRow;
    const LongType n = colStart + localCol;
    const float blockScale = modelOptScaleChecked(static_cast<float>(scale[n * blocksPerRow + block]));
    const float effScale = reproducible::multiply<float>(blockScale, globalScale);
    const uint2 packed = reinterpret_cast<const uint2*>(w + n * (depth / Format::kWeightsPerStorage))[block];
    alignas(16) X lo[8];
    alignas(16) X hi[8];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
      const uint16_t bx = static_cast<uint16_t>((packed.x >> (b * 8)) & 0xFFu);
      const uint16_t by = static_cast<uint16_t>((packed.y >> (b * 8)) & 0xFFu);
      uint32_t hx = 0u, hy = 0u;
      asm("{ .reg .b8 __t0, __t1; mov.b16 {__t0, __t1}, %1; cvt.rn.f16x2.e2m1x2 %0, __t0; }"
          : "=r"(hx) : "h"(bx));
      asm("{ .reg .b8 __t0, __t1; mov.b16 {__t0, __t1}, %1; cvt.rn.f16x2.e2m1x2 %0, __t0; }"
          : "=r"(hy) : "h"(by));
      __half2 h2x, h2y;
      memcpy(&h2x, &hx, sizeof(__half2));
      memcpy(&h2y, &hy, sizeof(__half2));
      const float2 fx = __half22float2(h2x);
      const float2 fy = __half22float2(h2y);
      lo[b * 2]     = static_cast<X>(reproducible::multiply<float>(fx.x, effScale));
      lo[b * 2 + 1] = static_cast<X>(reproducible::multiply<float>(fx.y, effScale));
      hi[b * 2]     = static_cast<X>(reproducible::multiply<float>(fy.x, effScale));
      hi[b * 2 + 1] = static_cast<X>(reproducible::multiply<float>(fy.y, effScale));
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    // Exact E2M1 -> E4M3 * 64.0f identity (valid for all 16 codes incl. +/-0.0 and subnormal +/-0.5):
    // e4m3 = (sign << 7) | (mag << 2) decodes via hardware cvt.rn.f16x2.e4m3x2 to exact e2m1 / 64.0f.
    const bool useScale64 = (effScale < 1.0e35f);
    const float s = useScale64 ? (effScale * 64.0f) : effScale;
    auto* lo32 = reinterpret_cast<uint32_t*>(lo);
    auto* hi32 = reinterpret_cast<uint32_t*>(hi);
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
      const uint32_t bx = (packed.x >> (b * 8)) & 0xFFu;
      const uint32_t by = (packed.y >> (b * 8)) & 0xFFu;
      const uint16_t ex = static_cast<uint16_t>(
          ((bx & 0x08u) << 4) | ((bx & 0x07u) << 2) | ((bx & 0x80u) << 8) | ((bx & 0x70u) << 6));
      const uint16_t ey = static_cast<uint16_t>(
          ((by & 0x08u) << 4) | ((by & 0x07u) << 2) | ((by & 0x80u) << 8) | ((by & 0x70u) << 6));
      uint32_t hx = 0u, hy = 0u;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hx) : "h"(ex));
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hy) : "h"(ey));
      __half2 h2x, h2y;
      memcpy(&h2x, &hx, sizeof(__half2));
      memcpy(&h2y, &hy, sizeof(__half2));
      float2 fx = __half22float2(h2x);
      float2 fy = __half22float2(h2y);
      if (!useScale64) {
        fx.x *= 64.0f; fx.y *= 64.0f;
        fy.x *= 64.0f; fy.y *= 64.0f;
      }
      const float lx0 = reproducible::multiply<float>(fx.x, s);
      const float lx1 = reproducible::multiply<float>(fx.y, s);
      const float hx0 = reproducible::multiply<float>(fy.x, s);
      const float hx1 = reproducible::multiply<float>(fy.y, s);
      if constexpr (std::is_same<X, bfloat16>::value) {
        const __nv_bfloat162 pl = __floats2bfloat162_rn(lx0, lx1);
        const __nv_bfloat162 ph = __floats2bfloat162_rn(hx0, hx1);
        memcpy(&lo32[b], &pl, sizeof(uint32_t));
        memcpy(&hi32[b], &ph, sizeof(uint32_t));
      } else {
        const __half2 pl = __floats2half2_rn(lx0, lx1);
        const __half2 ph = __floats2half2_rn(hx0, hx1);
        memcpy(&lo32[b], &pl, sizeof(uint32_t));
        memcpy(&hi32[b], &ph, sizeof(uint32_t));
      }
    }
#else
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      lo[e] = static_cast<X>(
          reproducible::multiply<float>(static_cast<float>(Format::Weight::unpack(packed.x, e)), effScale));
      hi[e] = static_cast<X>(
          reproducible::multiply<float>(static_cast<float>(Format::Weight::unpack(packed.y, e)), effScale));
    }
#endif
    dstVec[idx * 2] = *reinterpret_cast<const uint4*>(lo);
    dstVec[idx * 2 + 1] = *reinterpret_cast<const uint4*>(hi);
  }
}

template <typename X, typename Format, bool kPreScale = false>
SD_KERNEL static void modelOptDequantStripKernel(const typename Format::Storage* __restrict__ w,
                                                 const typename Format::ScaleStorage* __restrict__ scale,
                                                 const typename Format::Scale* __restrict__ secondScale,
                                                 X* __restrict__ dst, LongType colStart, LongType stripCols,
                                                 LongType depth, LongType scaleStride) {
  static_assert(sizeof(X) == 2 && kElementsPerWord == 8, "vectorized 16-byte dequant store requires 8 x 2-byte X");
  const typename Format::Scale globalScale =
      Format::kHasSecondScale
          ? modelOptScaleChecked(secondScale != nullptr ? *secondScale : static_cast<typename Format::Scale>(1.0f))
          : static_cast<typename Format::Scale>(1.0f);
  const LongType wordsPerRow = depth / kElementsPerWord;
  const LongType totalWords = stripCols * wordsPerRow;
  const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; idx < totalWords; idx += stride) {
    const LongType localCol = idx / wordsPerRow;
    const LongType word = idx % wordsPerRow;
    const LongType n = colStart + localCol;
    alignas(16) X packed[kElementsPerWord];
    if constexpr (std::is_same<Format, ModelOptFp8WeightOnly>::value) {
      // Load 8 E4M3 bytes as two 32-bit words.
      const auto* wordPtr32 = reinterpret_cast<const uint32_t*>(w + n * depth + word * kElementsPerWord);
      alignas(8) uint32_t rawWords[2] = {wordPtr32[0], wordPtr32[1]};
      const auto* rawBytes = reinterpret_cast<const typename Format::Storage*>(rawWords);
      if constexpr (kPreScale) {
        // Per-channel BF16 prefill: BF16 carries the full FP32 8-bit exponent range (no underflow)
        // and 7-bit mantissa (matching ModelOptNvfp4's prefill dequant), allowing direct BF16->BF16
        // cuBLASLt output without a temp FP32 strip buffer or post-scale DRAM round-trip.
        const float chScale = modelOptScaleChecked(scale[n * scaleStride]);
        for (int e = 0; e < kElementsPerWord; e += 2) {
          float pair[2];
          math::sd_convert_n<typename Format::Weight, float, 2>(rawBytes + e, pair);
          packed[e] = static_cast<X>(reproducible::multiply<float>(pair[0], chScale));
          packed[e + 1] = static_cast<X>(reproducible::multiply<float>(pair[1], chScale));
        }
      } else {
        // Validate per-channel / per-tensor scale once per output column on device so fused
        // cuBLASLt device-scalar epilogue scaling preserves the device-side validation contract.
        if (word == 0 && scale != nullptr) {
          (void)modelOptScaleChecked(scale[n * scaleStride]);
        }
        // Raw E4M3 codes convert bit-exactly to HALF and BFLOAT16 (3 mantissa bits <= 7/10);
        // per-tensor FP32 scaling is applied in cuBLASLt's epilogue (or post-scale kernel).
        for (int e = 0; e < kElementsPerWord; e += 2) {
          float pair[2];
          math::sd_convert_n<typename Format::Weight, float, 2>(rawBytes + e, pair);
          packed[e] = static_cast<X>(pair[0]);
          packed[e + 1] = static_cast<X>(pair[1]);
        }
      }
    } else {
      float vals[kElementsPerWord];
      tiledWord<X, float>(Format{}, w, scale, globalScale, scaleStride, n, word, depth, vals);
      for (int e = 0; e < kElementsPerWord; ++e) {
        packed[e] = static_cast<X>(vals[e]);
      }
    }
    reinterpret_cast<uint4*>(dst)[idx] = *reinterpret_cast<const uint4*>(packed);
  }
}

template <typename Z>
SD_KERNEL static void modelOptApplyChannelScaleKernel(const float* __restrict__ fp32In, LongType inLd,
                                                      const float* __restrict__ scale, LongType scaleStride,
                                                      Z* __restrict__ zOut, LongType outLd, LongType colStart,
                                                      LongType rows, LongType stripCols) {
  const LongType total = rows * stripCols;
  const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
    const LongType r = idx / stripCols;
    const LongType c = idx % stripCols;
    const float s = modelOptScaleChecked(scale[(colStart + c) * scaleStride]);
    const float scaled = reproducible::multiply<float>(fp32In[r * inLd + c], s);
    zOut[r * outLd + colStart + c] = static_cast<Z>(scaled);
  }
}

template <typename Format>
static bool modelOptDequantLtEligible(NDArray* x, NDArray* w, NDArray* scale, NDArray* z) {
  const DataType xType = x->dataType();
  if (xType != DataType::HALF && xType != DataType::BFLOAT16) return false;
  const DataType zType = z->dataType();
  if (zType != DataType::FLOAT32 && zType != DataType::HALF && zType != DataType::BFLOAT16) return false;
  const LongType depth = x->sizeAt(-1);
  const LongType columns = w->sizeAt(0);
  if (depth <= 0 || columns <= 0 || (depth % kElementsPerWord) != 0) return false;
  if constexpr (std::is_same<Format, ModelOptNvfp4>::value) {
    if ((depth % ModelOptNvfp4::kBlockLength) != 0) return false;
  }
  if ((depth * static_cast<LongType>(x->sizeOfT())) % kModelOptLtAlignment != 0) return false;
  if ((columns * static_cast<LongType>(z->sizeOfT())) % kModelOptLtAlignment != 0) return false;
  if (!shape::isDenseRowMajor(x->shapeInfo()) || !shape::isDenseRowMajor(w->shapeInfo()) ||
      !shape::isDenseRowMajor(z->shapeInfo())) {
    return false;
  }
  if (scale->ordering() != 'c' || scale->ews() != 1) return false;
  if (reinterpret_cast<uintptr_t>(x->specialBuffer()) % kModelOptLtAlignment != 0 ||
      reinterpret_cast<uintptr_t>(w->specialBuffer()) % alignof(uint32_t) != 0 ||
      reinterpret_cast<uintptr_t>(z->specialBuffer()) % kModelOptLtAlignment != 0) {
    return false;
  }
  return true;
}

template <typename X, typename Format>
static bool modelOptLinearDequantLtTyped_(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                                          NDArray* secondScale, NDArray* z, const cudaDeviceProp& prop,
                                          bool capturing) {
  const LongType depth = x->sizeAt(-1);
  const LongType rows = x->lengthOf() / depth;
  const LongType columns = w->sizeAt(0);
  constexpr bool kPostScaleFp32 = std::is_same<Format, ModelOptFp8WeightOnly>::value;
  const bool needTempFp32Out = kPostScaleFp32 && (z->dataType() != DataType::FLOAT32);
  auto* stream = context->getCudaStream();
  const ModelOptPrefillScratch slab = acquireModelOptPrefillScratch(*stream, prop, capturing);
  if (slab.ptr == nullptr || slab.bytes <= 256) return false;
  invalidateModelOptSlabActTag(slab.ptr);
  void* scratch = slab.ptr;

  const LongType rowBytes = depth * static_cast<LongType>(sizeof(X));
  const size_t perColBytes = static_cast<size_t>(rowBytes) +
                             (needTempFp32Out ? static_cast<size_t>(rows) * sizeof(float) : 0ULL);
  if (perColBytes == 0) return false;
  LongType maxStripCols = static_cast<LongType>((slab.bytes - 256ULL) / perColBytes);
  maxStripCols = (maxStripCols / kModelOptPrefillStripAlign) * kModelOptPrefillStripAlign;
  if (maxStripCols < kModelOptPrefillStripAlign) return false;
  const LongType effectiveMaxStripCols = std::min(maxStripCols, columns);
  const size_t weightRegionBytes =
      ((static_cast<size_t>(effectiveMaxStripCols) * static_cast<size_t>(rowBytes) + 255ULL) / 256ULL) * 256ULL;

  const LongType scaleStride = modelOptFp8ScaleChannelStride(scale->shapeInfo());
  const auto* wPtr = static_cast<const typename Format::Storage*>(w->specialBuffer());
  const auto* scalePtr = static_cast<const typename Format::ScaleStorage*>(scale->specialBuffer());
  const auto* secondScalePtr =
      secondScale != nullptr ? static_cast<const typename Format::Scale*>(secondScale->specialBuffer()) : nullptr;
  auto* dstScratch = static_cast<X*>(scratch);
  float* fp32StripOut = needTempFp32Out
                            ? reinterpret_cast<float*>(static_cast<char*>(scratch) + weightRegionBytes)
                            : nullptr;
  const unsigned int threads = 256;
  const unsigned int maxBlocks = static_cast<unsigned int>(prop.multiProcessorCount) * 8;
  const LongType wordsPerRow = depth / kElementsPerWord;
  const size_t zElemSize = static_cast<size_t>(z->sizeOfT());
  auto* zBase = static_cast<char*>(z->specialBuffer());

  // Fast paths for ModelOptFp8WeightOnly that avoid the temp FP32 strip output buffer, the
  // post-scale DRAM round-trip, and modelOptApplyChannelScaleKernel while doubling strip width:
  //   1. Per-tensor (scaleStride == 0): fuse FP32 scale into cuBLASLt's epilogue via
  //      CUBLASLT_POINTER_MODE_DEVICE (exact FP32 post-scale; falls back cleanly on ZLUDA).
  //   2. Per-channel BF16->BF16 (scaleStride == 1, X == bfloat16, z == BFLOAT16): fold the
  //      channel scale during BF16 weight dequantization (full 8-bit FP32 exponent range, matching
  //      ModelOptNvfp4 prefill) and write BF16 straight into z from cuBLASLt.
  if constexpr (kPostScaleFp32) {
    const auto* fp32ScalePtr = static_cast<const float*>(scale->specialBuffer());
    const LongType fusedMaxStripCols =
        (static_cast<LongType>((slab.bytes - 256ULL) / static_cast<size_t>(rowBytes)) / kModelOptPrefillStripAlign) *
        kModelOptPrefillStripAlign;
    if (fusedMaxStripCols >= kModelOptPrefillStripAlign) {
      if (scaleStride == 0 && (reinterpret_cast<uintptr_t>(fp32ScalePtr) % kModelOptLtAlignment) == 0) {
        const float* devZeroPtr = reinterpret_cast<const float*>(static_cast<const char*>(slab.ptr) + slab.bytes - 16);
        bool fusedOk = true;
        for (LongType colStart = 0; colStart < columns; colStart += fusedMaxStripCols) {
          const LongType stripCols = std::min(fusedMaxStripCols, columns - colStart);
          const LongType totalWords = stripCols * wordsPerRow;
          const LongType neededBlocks = (totalWords + threads - 1) / threads;
          const unsigned int blocks =
              neededBlocks < maxBlocks ? static_cast<unsigned int>(neededBlocks) : maxBlocks;
          modelOptDequantStripKernel<X, Format, false><<<blocks, threads, 0, *stream>>>(
              wPtr, scalePtr, secondScalePtr, dstScratch, colStart, stripCols, depth, scaleStride);
          void* zColPtr = zBase + static_cast<size_t>(colStart) * zElemSize;
          if (!MmulHelper::ltMatmulScaled(context, x->specialBuffer(), scratch, zColPtr, rows, stripCols, depth,
                                          x->dataType(), z->dataType(), nullptr, nullptr, columns,
                                          fp32ScalePtr, devZeroPtr)) {
            if (colStart == 0) {
              fusedOk = false;
              break;
            }
            THROW_EXCEPTION("ModelOpt FP8-WO prefill device-alpha cuBLASLt failed mid-strip");
          }
        }
        if (fusedOk) return true;
      } else if constexpr (std::is_same<X, bfloat16>::value) {
        if (scaleStride == 1 && z->dataType() == DataType::BFLOAT16) {
          for (LongType colStart = 0; colStart < columns; colStart += fusedMaxStripCols) {
            const LongType stripCols = std::min(fusedMaxStripCols, columns - colStart);
            const LongType totalWords = stripCols * wordsPerRow;
            const LongType neededBlocks = (totalWords + threads - 1) / threads;
            const unsigned int blocks =
                neededBlocks < maxBlocks ? static_cast<unsigned int>(neededBlocks) : maxBlocks;
            modelOptDequantStripKernel<X, Format, true><<<blocks, threads, 0, *stream>>>(
                wPtr, scalePtr, secondScalePtr, dstScratch, colStart, stripCols, depth, scaleStride);
            void* zColPtr = zBase + static_cast<size_t>(colStart) * zElemSize;
            if (!MmulHelper::ltMatmulScaled(context, x->specialBuffer(), scratch, zColPtr, rows, stripCols, depth,
                                            x->dataType(), z->dataType(), nullptr, nullptr, columns)) {
              if (colStart == 0) return false;
              THROW_EXCEPTION("ModelOpt FP8-WO prefill BF16 pre-scaled cuBLASLt failed mid-strip");
            }
          }
          return true;
        }
      }
    }
  }

  for (LongType colStart = 0; colStart < columns; colStart += maxStripCols) {
    const LongType stripCols = std::min(maxStripCols, columns - colStart);
    if constexpr (std::is_same<Format, ModelOptNvfp4>::value) {
      const LongType totalBlocks = stripCols * (depth / ModelOptNvfp4::kBlockLength);
      const LongType neededBlocks = (totalBlocks + threads - 1) / threads;
      const unsigned int blocks =
          neededBlocks < maxBlocks ? static_cast<unsigned int>(neededBlocks) : maxBlocks;
      modelOptDequantNvfp4StripKernel<X><<<blocks, threads, 0, *stream>>>(
          wPtr, scalePtr, secondScalePtr, dstScratch, colStart, stripCols, depth);
    } else {
      const LongType totalWords = stripCols * wordsPerRow;
      const LongType neededBlocks = (totalWords + threads - 1) / threads;
      const unsigned int blocks =
          neededBlocks < maxBlocks ? static_cast<unsigned int>(neededBlocks) : maxBlocks;
      modelOptDequantStripKernel<X, Format><<<blocks, threads, 0, *stream>>>(
          wPtr, scalePtr, secondScalePtr, dstScratch, colStart, stripCols, depth, scaleStride);
    }
    void* zColPtr = zBase + static_cast<size_t>(colStart) * zElemSize;
    if constexpr (kPostScaleFp32) {
      void* gemmOutPtr = needTempFp32Out ? static_cast<void*>(fp32StripOut) : zColPtr;
      const LongType gemmOutLd = needTempFp32Out ? stripCols : columns;
      if (!MmulHelper::ltMatmulScaled(context, x->specialBuffer(), scratch, gemmOutPtr, rows, stripCols, depth,
                                      x->dataType(), DataType::FLOAT32, nullptr, nullptr, gemmOutLd)) {
        if (colStart == 0) return false;
        THROW_EXCEPTION("ModelOpt FP8-WO prefill dequant cuBLASLt failed mid-strip");
      }
      const LongType totalOut = rows * stripCols;
      const LongType scaleBlocksNeeded = (totalOut + threads - 1) / threads;
      const unsigned int scaleBlocks =
          scaleBlocksNeeded < maxBlocks ? static_cast<unsigned int>(scaleBlocksNeeded) : maxBlocks;
      const auto* fp32ScalePtr = static_cast<const float*>(scale->specialBuffer());
      const float* fp32In = static_cast<const float*>(gemmOutPtr);
      if (z->dataType() == DataType::FLOAT32) {
        modelOptApplyChannelScaleKernel<float><<<scaleBlocks, threads, 0, *stream>>>(
            fp32In, gemmOutLd, fp32ScalePtr, scaleStride, static_cast<float*>(z->specialBuffer()), columns, colStart,
            rows, stripCols);
      } else if (z->dataType() == DataType::BFLOAT16) {
        modelOptApplyChannelScaleKernel<bfloat16><<<scaleBlocks, threads, 0, *stream>>>(
            fp32In, gemmOutLd, fp32ScalePtr, scaleStride, static_cast<bfloat16*>(z->specialBuffer()), columns, colStart,
            rows, stripCols);
      } else {
        modelOptApplyChannelScaleKernel<float16><<<scaleBlocks, threads, 0, *stream>>>(
            fp32In, gemmOutLd, fp32ScalePtr, scaleStride, static_cast<float16*>(z->specialBuffer()), columns, colStart,
            rows, stripCols);
      }
    } else {
      if (!MmulHelper::ltMatmulScaled(context, x->specialBuffer(), scratch, zColPtr, rows, stripCols, depth,
                                      x->dataType(), z->dataType(), nullptr, nullptr, columns)) {
        if (colStart == 0) return false;
        THROW_EXCEPTION("ModelOpt prefill dequant cuBLASLt failed mid-strip");
      }
    }
  }
  return true;
}

template <typename Format>
static bool modelOptLinearDequantLt(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                                    NDArray* secondScale, NDArray* z, const cudaDeviceProp& prop, bool capturing) {
  if (!modelOptDequantLtEligible<Format>(x, w, scale, z)) return false;
  if (x->dataType() == DataType::BFLOAT16) {
    return modelOptLinearDequantLtTyped_<bfloat16, Format>(context, x, w, scale, secondScale, z, prop, capturing);
  }
  if (x->dataType() == DataType::HALF) {
    return modelOptLinearDequantLtTyped_<float16, Format>(context, x, w, scale, secondScale, z, prop, capturing);
  }
  return false;
}

// ─── Wave 25A: Fused W4A16 (NVFP4) / W8A16 (FP8-WO) sm_80+ Tensor Core Prefill GEMM ──
//
// Eliminates the separate dequant-strip kernel + DRAM write/read round-trip of modelOptLinearDequantLt
// (~178 MB write + 178 MB read per NVFP4 MLP op; ~63 MB write + 63 MB read per FP8-WO op) by staging
// compact quantized weights in shared memory via 2-stage cp.async.cg, dequantizing in registers inside
// the K-loop (amortized across 4 M-tiles per warp = 1 weight dequant per mma.m16n8k16), and accumulating
// in FP32 with exact ADR 0122 arithmetic. Zero scratch slab, zero dynamic allocation, capture-safe.

// Wave 26 / Spark GB10 measured routing (RTX 4090 sm_89 + DGX Spark GB10 sm_121):
//   - ModelOptFp8WeightOnly: fused-prefill-mma beats dequant-cublaslt by +16.5% (4090) and +30.7% (GB10, -112.6 ms/chunk),
//     so it is enabled by default on sm_80+.
//   - ModelOptNvfp4: on Blackwell (sm_120/sm_121, prop.major >= 12) fused-prefill-mma eliminates the ~178 MB/op
//     dequant workspace round-trip and measured +32.0% @ pp2048, +7.8% @ pp4096, +2.5% @ pp8192 and -40.5% short-prompt
//     TTFT on DGX Spark GB10 with zero decode regression, so it defaults ON for prop.major >= 12 while staying
//     FP8-WO-only on sm_89/pre-Blackwell. Explicit overrides via ND4J_MODELOPT_FUSED_PREFILL=0|fp8|nvfp4|all still win.
template <typename Format>
static bool modelOptFusedPrefillEnabledFor(const cudaDeviceProp& prop) {
  static const int mode = []() {
    const char* env = std::getenv("ND4J_MODELOPT_FUSED_PREFILL");
    if (env == nullptr || env[0] == '\0') return -1;  // -1 = auto (FP8-WO everywhere + NVFP4 on Blackwell sm_120+)
    if (env[0] == '0' && env[1] == '\0') return 0;    // 0 = disabled
    if (std::strcmp(env, "fp8") == 0) return 1;       // 1 = FP8-WO only
    if (std::strcmp(env, "all") == 0 || std::strcmp(env, "nvfp4") == 0) return 2;  // 2 = FP8-WO + NVFP4
    return -1;
  }();
  if constexpr (std::is_same<Format, ModelOptNvfp4>::value) {
    if (mode < 0) {
      return prop.major >= 12;
    }
    return mode == 2;
  }
  return mode != 0;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static SD_DEVICE SD_INLINE uint32_t moSmemAddr(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

static SD_DEVICE SD_INLINE void moCpAsyncCg16(void* dstSmem, const void* srcGlobal, int srcBytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(moSmemAddr(dstSmem)), "l"(srcGlobal), "r"(srcBytes) : "memory");
}

static SD_DEVICE SD_INLINE void moCpAsyncCa4(void* dstSmem, const void* srcGlobal) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
               :: "r"(moSmemAddr(dstSmem)), "l"(srcGlobal) : "memory");
}

static SD_DEVICE SD_INLINE void moCpAsyncCommit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int kPending>
static SD_DEVICE SD_INLINE void moCpAsyncWait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(kPending) : "memory");
}

static SD_DEVICE SD_INLINE void moLdMatrixX4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                             uint32_t smemByteAddr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smemByteAddr));
}

template <typename X>
static SD_DEVICE SD_INLINE uint32_t moPackPairToMmaWord(float f0, float f1) {
  uint32_t word = 0u;
  if constexpr (std::is_same<X, bfloat16>::value) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(f0, f1);
    memcpy(&word, &v, sizeof(uint32_t));
  } else {
    const __half2 v = __floats2half2_rn(f0, f1);
    memcpy(&word, &v, sizeof(uint32_t));
  }
  return word;
}

template <typename X>
static SD_DEVICE SD_INLINE uint32_t moFp8PairToMmaWord(uint16_t rawPair) {
#if __CUDA_ARCH__ >= 890
  uint32_t h2 = 0u;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(rawPair));
  if constexpr (std::is_same<X, float16>::value) {
    return h2;
  } else {
    __half2 hh;
    memcpy(&hh, &h2, sizeof(__half2));
    const float2 ff = __half22float2(hh);
    return moPackPairToMmaWord<bfloat16>(ff.x, ff.y);
  }
#else
  float8_e4m3 raw[2];
  memcpy(raw, &rawPair, sizeof(raw));
  X out[2];
  math::sd_convert_n<float8_e4m3, X, 2>(raw, out);
  uint32_t word = 0u;
  memcpy(&word, out, sizeof(uint32_t));
  return word;
#endif
}

static SD_DEVICE SD_INLINE float moE4m3ByteToFloat(uint8_t rawByte) {
#if __CUDA_ARCH__ >= 890
  uint32_t h2 = 0u;
  const uint16_t pair = static_cast<uint16_t>(rawByte);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
  __half2 hh;
  memcpy(&hh, &h2, sizeof(__half2));
  return __low2float(hh);
#else
  float8_e4m3 code;
  memcpy(&code, &rawByte, 1);
  return static_cast<float>(code);
#endif
}

static SD_DEVICE SD_INLINE void moValidateE4m3BlockScale4(uint32_t sc4) {
  // Valid positive finite E4M3 byte satisfies 0x01 <= b <= 0x7E.
  // Detect any negative/sign-bit (0x80..0xFF), zero (0x00), or NaN (0x7F) across 4 bytes in 4 ALU ops.
  const uint32_t neg = sc4 & 0x80808080u;
  const uint32_t zero = (sc4 - 0x01010101u) & (~sc4) & 0x80808080u;
  const uint32_t nan = (sc4 + 0x01010101u) & 0x80808080u;
  if ((neg | zero | nan) != 0u) {
    modelOptScaleChecked(0.0f);
  }
}

static SD_DEVICE SD_INLINE float2 moE2m1PairToFloat2(uint8_t packedByte, float rE2m1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
  (void)rE2m1;
  uint32_t h2 = 0u;
  const uint16_t tmp = static_cast<uint16_t>(packedByte);
  asm("{ .reg .b8 __t0, __t1;\n"
      "  mov.b16 {__t0, __t1}, %1;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, __t0; }"
      : "=r"(h2) : "h"(tmp));
  __half2 hh;
  memcpy(&hh, &h2, sizeof(__half2));
  return __half22float2(hh);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  // Exact E2M1 -> E4M3 / 64.0f via hardware cvt.rn.f16x2.e4m3x2 (zero SHFL / MIO-pipe stall on sm_89 and plain sm_121).
  // Caller folds *64.0f into globalScale once outside the K-loop when safe.
  (void)rE2m1;
  const uint32_t w = static_cast<uint32_t>(packedByte);
  const uint16_t e4m3Pair = static_cast<uint16_t>(
      ((w & 0x08u) << 4) | ((w & 0x07u) << 2) | ((w & 0x80u) << 8) | ((w & 0x70u) << 6));
  uint32_t h2 = 0u;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(e4m3Pair));
  __half2 hh;
  memcpy(&hh, &h2, sizeof(__half2));
  return __half22float2(hh);
#else
  return make_float2(
      __shfl_sync(0xFFFFFFFFu, rE2m1, packedByte & 0xFu),
      __shfl_sync(0xFFFFFFFFu, rE2m1, packedByte >> 4));
#endif
}

template <typename X>
static SD_DEVICE SD_INLINE void moMmaM16N8K16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  if constexpr (std::is_same<X, bfloat16>::value) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
}

template <typename Z>
static SD_DEVICE SD_INLINE void moStorePair(Z* __restrict__ rowPtr, LongType col0, LongType columns,
                                            float v0, float v1) {
  if (col0 + 1 < columns) {
    if constexpr (std::is_same<Z, bfloat16>::value) {
      const __nv_bfloat162 packed = __floats2bfloat162_rn(v0, v1);
      *reinterpret_cast<uint32_t*>(rowPtr + col0) = *reinterpret_cast<const uint32_t*>(&packed);
    } else if constexpr (std::is_same<Z, float16>::value) {
      const __half2 packed = __floats2half2_rn(v0, v1);
      *reinterpret_cast<uint32_t*>(rowPtr + col0) = *reinterpret_cast<const uint32_t*>(&packed);
    } else {
      *reinterpret_cast<float2*>(rowPtr + col0) = make_float2(v0, v1);
    }
  } else if (col0 < columns) {
    rowPtr[col0] = static_cast<Z>(v0);
  }
}
#endif  // __CUDA_ARCH__ >= 800

static constexpr int kMoFusedBM = 128;
static constexpr int kMoFusedBN = 64;
static constexpr int kMoFusedBK = 64;
static constexpr int kMoFusedThreads = 128;  // 2x2 warps: each warp computes 64x32 (4x4 m16n8k16 tiles)

template <typename X, typename Z, typename Format>
SD_KERNEL static __launch_bounds__(kMoFusedThreads, 2) void modelOptFusedPrefillMmaKernel(
    const X* __restrict__ x, const typename Format::Storage* __restrict__ w,
    const typename Format::ScaleStorage* __restrict__ scale, const typename Format::Scale* __restrict__ secondScale,
    Z* __restrict__ z, LongType rows, LongType columns, LongType depth, LongType scaleStride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr bool kIsNvfp4 = std::is_same<Format, ModelOptNvfp4>::value;
  constexpr int kWRowStride = kIsNvfp4 ? 48 : 80;  // 16B-aligned padded strides (12 or 20 banks -> 0 conflicts)
  constexpr int kWChunksPerRow = kIsNvfp4 ? 2 : 4;  // 32B (2x16B) for NVFP4; 64B (4x16B) for FP8-WO

  __shared__ __align__(128) X sA[2][kMoFusedBM * kMoFusedBK];
  __shared__ __align__(128) uint8_t sW[2][kMoFusedBN * kWRowStride];
  __shared__ __align__(16) uint32_t sScale[2][kIsNvfp4 ? kMoFusedBN : 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warpM = warp >> 1;  // 0..1 -> M rows [warpM*64 .. warpM*64+63]
  const int warpN = warp & 1;   // 0..1 -> N cols [warpN*32 .. warpN*32+31]
  const int group = lane >> 2;  // 0..7
  const int member = lane & 3;  // 0..3

  float globalScale = 1.0f;
  float globalScaleMul = 1.0f;
  bool e2m1NeedsMul64 = false;
  float rE2m1 = 0.0f;
  if constexpr (kIsNvfp4) {
    globalScale = modelOptScaleChecked(secondScale != nullptr ? *secondScale : 1.0f);
    globalScaleMul = globalScale;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    // Hardware cvt.rn.f16x2.e2m1x2 returns exact unscaled E2M1 values.
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    // moE2m1PairToFloat2 returns exact e2m1 / 64.0f via cvt.rn.f16x2.e4m3x2; fold *64.0f into
    // globalScale once (exact IEEE-754 exponent +6, 0-ULP bit-identical) when safe.
    if (globalScale >= 1.0e-30f && globalScale < 1.0e32f) {
      globalScaleMul = globalScale * 64.0f;
    } else {
      e2m1NeedsMul64 = true;
    }
#else
    static constexpr float kE2m1Tbl[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    rE2m1 = kE2m1Tbl[lane & 15];
#endif
  }

  const LongType mTiles = (rows + kMoFusedBM - 1) / kMoFusedBM;
  const LongType nTiles = (columns + kMoFusedBN - 1) / kMoFusedBN;
  const LongType totalTiles = mTiles * nTiles;
  const LongType kTiles = depth / kMoFusedBK;
  const LongType wRowElems = kIsNvfp4 ? (depth / 2) : depth;
  const LongType scaleRowElems = depth / 16;

  // L2-friendly 8-M-tile swizzle: 8x12 concurrent CTAs reuse X 12x and W 8x in L2.
  constexpr LongType kGroupM = 8;
  const LongType tilesPerGroup = kGroupM * nTiles;

  for (LongType tileIdx = static_cast<LongType>(blockIdx.x); tileIdx < totalTiles;
       tileIdx += static_cast<LongType>(gridDim.x)) {
    const LongType groupIdx = tileIdx / tilesPerGroup;
    const LongType firstTileM = groupIdx * kGroupM;
    const LongType groupSizeM = (mTiles - firstTileM) < kGroupM ? (mTiles - firstTileM) : kGroupM;
    const LongType inGroup = tileIdx - groupIdx * tilesPerGroup;
    const LongType tileM = firstTileM + (inGroup % groupSizeM);
    const LongType tileN = inGroup / groupSizeM;
    const LongType blockM = tileM * kMoFusedBM;
    const LongType blockN = tileN * kMoFusedBN;

    float acc[4][4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        acc[mt][nt][0] = 0.0f;
        acc[mt][nt][1] = 0.0f;
        acc[mt][nt][2] = 0.0f;
        acc[mt][nt][3] = 0.0f;
      }
    }

    // Issue stage 0 async load (kTile = 0).
    {
      const LongType kBase = 0;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int cIdx = tid + i * kMoFusedThreads;
        const int r = cIdx >> 3;
        const int c16 = cIdx & 7;
        const LongType gRow = blockM + r;
        const bool valid = gRow < rows;
        const void* src = valid ? static_cast<const void*>(x + gRow * depth + kBase + c16 * 8)
                                : static_cast<const void*>(x);
        moCpAsyncCg16(&sA[0][r * kMoFusedBK + (c16 ^ (r & 7)) * 8], src, valid ? 16 : 0);
      }
      #pragma unroll
      for (int i = 0; i < kWChunksPerRow / 2; ++i) {
        const int cIdx = tid + i * kMoFusedThreads;
        const int r = kIsNvfp4 ? (cIdx >> 1) : (cIdx >> 2);
        const int c16 = kIsNvfp4 ? (cIdx & 1) : (cIdx & 3);
        const LongType gCol = blockN + r;
        const bool valid = gCol < columns;
        const void* src = valid ? static_cast<const void*>(w + gCol * wRowElems + (kIsNvfp4 ? (kBase >> 1) : kBase) + c16 * 16)
                                : static_cast<const void*>(w);
        moCpAsyncCg16(&sW[0][r * kWRowStride + c16 * 16], src, valid ? 16 : 0);
      }
      if constexpr (kIsNvfp4) {
        if (tid < kMoFusedBN) {
          const LongType gCol = blockN + tid;
          if (gCol < columns) {
            moCpAsyncCa4(&sScale[0][tid], scale + gCol * scaleRowElems + (kBase >> 4));
          } else {
            sScale[0][tid] = 0x38383838u;  // 4 x 1.0f valid E4M3 scales for padded rows
          }
        }
      }
      moCpAsyncCommit();
    }

    for (LongType kTile = 0; kTile < kTiles; ++kTile) {
      const int cur = static_cast<int>(kTile & 1);
      const int nxt = cur ^ 1;
      if (kTile + 1 < kTiles) {
        const LongType kBase = (kTile + 1) * kMoFusedBK;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int cIdx = tid + i * kMoFusedThreads;
          const int r = cIdx >> 3;
          const int c16 = cIdx & 7;
          const LongType gRow = blockM + r;
          const bool valid = gRow < rows;
          const void* src = valid ? static_cast<const void*>(x + gRow * depth + kBase + c16 * 8)
                                  : static_cast<const void*>(x);
          moCpAsyncCg16(&sA[nxt][r * kMoFusedBK + (c16 ^ (r & 7)) * 8], src, valid ? 16 : 0);
        }
        #pragma unroll
        for (int i = 0; i < kWChunksPerRow / 2; ++i) {
          const int cIdx = tid + i * kMoFusedThreads;
          const int r = kIsNvfp4 ? (cIdx >> 1) : (cIdx >> 2);
          const int c16 = kIsNvfp4 ? (cIdx & 1) : (cIdx & 3);
          const LongType gCol = blockN + r;
          const bool valid = gCol < columns;
          const void* src = valid ? static_cast<const void*>(w + gCol * wRowElems + (kIsNvfp4 ? (kBase >> 1) : kBase) + c16 * 16)
                                  : static_cast<const void*>(w);
          moCpAsyncCg16(&sW[nxt][r * kWRowStride + c16 * 16], src, valid ? 16 : 0);
        }
        if constexpr (kIsNvfp4) {
          if (tid < kMoFusedBN) {
            const LongType gCol = blockN + tid;
            if (gCol < columns) {
              moCpAsyncCa4(&sScale[nxt][tid], scale + gCol * scaleRowElems + (kBase >> 4));
            } else {
              sScale[nxt][tid] = 0x38383838u;
            }
          }
        }
        moCpAsyncCommit();
        moCpAsyncWait<1>();
      } else {
        moCpAsyncWait<0>();
      }
      __syncthreads();

      uint32_t scPacked[4];
      if constexpr (kIsNvfp4) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          scPacked[nt] = sScale[cur][warpN * 32 + nt * 8 + group];
          moValidateE4m3BlockScale4(scPacked[nt]);
        }
      }

      #pragma unroll
      for (int kStep = 0; kStep < 4; ++kStep) {
        uint32_t aFrag[4][4];
        const int aC16 = kStep * 2 + (lane >> 4);
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          const int aRow = warpM * 64 + mt * 16 + (lane & 15);
          const uint32_t addr = moSmemAddr(&sA[cur][aRow * kMoFusedBK + (aC16 ^ (aRow & 7)) * 8]);
          moLdMatrixX4(aFrag[mt][0], aFrag[mt][1], aFrag[mt][2], aFrag[mt][3], addr);
        }

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int nRow = warpN * 32 + nt * 8 + group;
          uint32_t b0, b1;
          if constexpr (kIsNvfp4) {
            const uint8_t sByte = static_cast<uint8_t>((scPacked[nt] >> (kStep * 8)) & 0xFFu);
            const float effScale = reproducible::multiply<float>(moE4m3ByteToFloat(sByte), globalScaleMul);
            const uint8_t p0 = sW[cur][nRow * kWRowStride + kStep * 8 + member];
            const uint8_t p1 = sW[cur][nRow * kWRowStride + kStep * 8 + member + 4];
            float2 f01 = moE2m1PairToFloat2(p0, rE2m1);
            float2 f23 = moE2m1PairToFloat2(p1, rE2m1);
            if (e2m1NeedsMul64) {
              f01.x *= 64.0f; f01.y *= 64.0f;
              f23.x *= 64.0f; f23.y *= 64.0f;
            }
            b0 = moPackPairToMmaWord<X>(reproducible::multiply<float>(f01.x, effScale),
                                        reproducible::multiply<float>(f01.y, effScale));
            b1 = moPackPairToMmaWord<X>(reproducible::multiply<float>(f23.x, effScale),
                                        reproducible::multiply<float>(f23.y, effScale));
          } else {
            const uint16_t raw0 = *reinterpret_cast<const uint16_t*>(&sW[cur][nRow * kWRowStride + kStep * 16 + member * 2]);
            const uint16_t raw1 = *reinterpret_cast<const uint16_t*>(&sW[cur][nRow * kWRowStride + kStep * 16 + member * 2 + 8]);
            b0 = moFp8PairToMmaWord<X>(raw0);
            b1 = moFp8PairToMmaWord<X>(raw1);
          }

          #pragma unroll
          for (int mt = 0; mt < 4; ++mt) {
            moMmaM16N8K16<X>(acc[mt][nt], aFrag[mt], b0, b1);
          }
        }
      }
      __syncthreads();
    }

    // Epilogue: apply exact FP32 per-tensor/per-channel scale for FP8-WO and store vectorized pairs.
    float chScale0[4];
    float chScale1[4];
    if constexpr (!kIsNvfp4) {
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const LongType col0 = blockN + warpN * 32 + nt * 8 + member * 2;
        const LongType col1 = col0 + 1;
        chScale0[nt] = col0 < columns ? modelOptScaleChecked(scale[col0 * scaleStride]) : 1.0f;
        chScale1[nt] = col1 < columns ? modelOptScaleChecked(scale[col1 * scaleStride]) : 1.0f;
      }
    }

    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      const LongType row0 = blockM + warpM * 64 + mt * 16 + group;
      const LongType row1 = row0 + 8;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const LongType col0 = blockN + warpN * 32 + nt * 8 + member * 2;
        if (col0 >= columns) continue;
        float v0 = acc[mt][nt][0];
        float v1 = acc[mt][nt][1];
        float v2 = acc[mt][nt][2];
        float v3 = acc[mt][nt][3];
        if constexpr (!kIsNvfp4) {
          v0 = reproducible::multiply<float>(v0, chScale0[nt]);
          v1 = reproducible::multiply<float>(v1, chScale1[nt]);
          v2 = reproducible::multiply<float>(v2, chScale0[nt]);
          v3 = reproducible::multiply<float>(v3, chScale1[nt]);
        }
        if (row0 < rows) moStorePair<Z>(z + row0 * columns, col0, columns, v0, v1);
        if (row1 < rows) moStorePair<Z>(z + row1 * columns, col0, columns, v2, v3);
      }
    }
  }
#endif  // __CUDA_ARCH__ >= 800
}

template <typename Format>
static bool modelOptFusedPrefillEligible(NDArray* x, NDArray* w, NDArray* scale, NDArray* z,
                                         const cudaDeviceProp& prop) {
  if (!modelOptFusedPrefillEnabledFor<Format>(prop)) return false;
  if (prop.major < 8 || sd::zluda::isZludaRuntimeAvailable()) return false;
  const DataType xType = x->dataType();
  if (xType != DataType::BFLOAT16 && xType != DataType::HALF) return false;
  const DataType zType = z->dataType();
  if (zType != DataType::BFLOAT16 && zType != DataType::HALF && zType != DataType::FLOAT32) return false;
  const LongType depth = x->sizeAt(-1);
  const LongType columns = w->sizeAt(0);
  if (depth < kMoFusedBK || (depth % kMoFusedBK) != 0 || columns <= 0) return false;
  if ((columns * static_cast<LongType>(z->sizeOfT())) % kModelOptLtAlignment != 0) return false;
  if (!shape::isDenseRowMajor(x->shapeInfo()) || !shape::isDenseRowMajor(w->shapeInfo()) ||
      !shape::isDenseRowMajor(z->shapeInfo())) {
    return false;
  }
  if (scale->lengthOf() > 1 && !shape::isDenseRowMajor(scale->shapeInfo())) return false;
  if (reinterpret_cast<uintptr_t>(x->specialBuffer()) % 16 != 0 ||
      reinterpret_cast<uintptr_t>(w->specialBuffer()) % 16 != 0 ||
      reinterpret_cast<uintptr_t>(z->specialBuffer()) % 16 != 0) {
    return false;
  }
  if constexpr (std::is_same<Format, ModelOptNvfp4>::value) {
    if (reinterpret_cast<uintptr_t>(scale->specialBuffer()) % 4 != 0) return false;
  }
  return true;
}

template <typename X, typename Format>
static bool modelOptLinearFusedPrefillTyped_(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                                             NDArray* secondScale, NDArray* z, const cudaDeviceProp& prop) {
  const LongType depth = x->sizeAt(-1);
  const LongType rows = x->lengthOf() / depth;
  const LongType columns = w->sizeAt(0);
  const dim3 dims = modelOptLaunchDims("modelopt_fused_prefill", prop);
  if (dims.y != static_cast<unsigned int>(kMoFusedThreads)) {
    throw std::invalid_argument("ModelOpt fused prefill: BLOCK_SIZE_MODELOPT_FUSED_PREFILL must be 128");
  }
  const LongType mTiles = (rows + kMoFusedBM - 1) / kMoFusedBM;
  const LongType nTiles = (columns + kMoFusedBN - 1) / kMoFusedBN;
  const LongType totalTiles = mTiles * nTiles;
  if (totalTiles <= 0) return true;
  const unsigned int blocks = totalTiles < static_cast<LongType>(dims.x) ? static_cast<unsigned int>(totalTiles) : dims.x;
  const LongType scaleStride = modelOptFp8ScaleChannelStride(scale->shapeInfo());
  auto* stream = context->getCudaStream();
  const auto* xPtr = static_cast<const X*>(x->specialBuffer());
  const auto* wPtr = static_cast<const typename Format::Storage*>(w->specialBuffer());
  const auto* sPtr = static_cast<const typename Format::ScaleStorage*>(scale->specialBuffer());
  const auto* secPtr =
      secondScale != nullptr ? static_cast<const typename Format::Scale*>(secondScale->specialBuffer()) : nullptr;

  if (z->dataType() == DataType::BFLOAT16) {
    modelOptFusedPrefillMmaKernel<X, bfloat16, Format><<<blocks, dims.y, 0, *stream>>>(
        xPtr, wPtr, sPtr, secPtr, static_cast<bfloat16*>(z->specialBuffer()), rows, columns, depth, scaleStride);
    return true;
  }
  if (z->dataType() == DataType::HALF) {
    modelOptFusedPrefillMmaKernel<X, float16, Format><<<blocks, dims.y, 0, *stream>>>(
        xPtr, wPtr, sPtr, secPtr, static_cast<float16*>(z->specialBuffer()), rows, columns, depth, scaleStride);
    return true;
  }
  if (z->dataType() == DataType::FLOAT32) {
    modelOptFusedPrefillMmaKernel<X, float, Format><<<blocks, dims.y, 0, *stream>>>(
        xPtr, wPtr, sPtr, secPtr, static_cast<float*>(z->specialBuffer()), rows, columns, depth, scaleStride);
    return true;
  }
  return false;
}

template <typename Format>
static bool modelOptLinearFusedPrefill(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                                       NDArray* secondScale, NDArray* z, const cudaDeviceProp& prop) {
  if (!modelOptFusedPrefillEligible<Format>(x, w, scale, z, prop)) return false;
  if (x->dataType() == DataType::BFLOAT16) {
    return modelOptLinearFusedPrefillTyped_<bfloat16, Format>(context, x, w, scale, secondScale, z, prop);
  }
  if (x->dataType() == DataType::HALF) {
    return modelOptLinearFusedPrefillTyped_<float16, Format>(context, x, w, scale, secondScale, z, prop);
  }
  return false;
}

// ─── Wave 28: Blackwell sm_100+ native cuBLASLt NVFP4 (W4A4) prefill ─────────
// Dynamically quantizes dense BF16/HALF prefill activations X [M, K] to NVFP4
// (CUDA_R_4F_E2M1 + swizzled 128x4 VEC16_UE4M3 block scales), swizzles the
// weight block scales W_scale [N, K/16] into cuBLASLt's 128x4 VEC16_UE4M3 tile
// layout, and dispatches one cuBLASLt FP4 block-scaled Tensor Core GEMM with
// device-side FP32 alpha = xGlobalScale * wGlobalScale.
// All temporaries plus up to 32 MiB of cuBLASLt workspace live inside the
// existing capture-safe per-(device, stream) prefill scratch slab (zero extra
// VRAM). Controlled by ND4J_MODELOPT_NVFP4_PREFILL_W4A4:
//   unset / auto : enabled on sm_100+ (Blackwell) for prefill rows >= 512
//   "0" / "off"  : disabled (always use exact W4A16 BF16/FP16 path)
//   "1" / "on"   : enabled on sm_100+ for rows >= 16 (allows unit/micro-bench)
static int modelOptNvfp4PrefillW4a4Mode() {
  static const int mode = []() -> int {
    const char* env = std::getenv("ND4J_MODELOPT_NVFP4_PREFILL_W4A4");
    if (env == nullptr || env[0] == '\0') return 2;  // auto: sm_100+ & rows >= 512
    if (env[0] == '0' || env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N' ||
        (env[0] == 'o' && env[1] == 'f')) {
      return 0;
    }
    return 1;  // explicit enable: sm_100+ & rows >= 16
  }();
  return mode;
}

static SD_DEVICE SD_INLINE LongType moNvfp4Swizzle128x4Offset(LongType row, LongType sfCol, LongType paddedKBlocks) {
  const LongType kTiles = paddedKBlocks >> 2;
  const LongType tileIdx = (row >> 7) * kTiles + (sfCol >> 2);
  return (tileIdx << 9) + ((row & 31) << 4) + (((row & 127) >> 5) << 2) + (sfCol & 3);
}

template <typename X>
SD_DEVICE SD_INLINE uint32_t moNvfp4FiniteAbsMaxWord16(uint32_t pairBits, uint32_t curMax) {
  constexpr uint32_t kInfBits = std::is_same<X, bfloat16>::value ? 0x7F80u : 0x7C00u;
  const uint32_t lo = pairBits & 0x7FFFu;
  const uint32_t hi = (pairBits >> 16) & 0x7FFFu;
  if (lo < kInfBits && lo > curMax) curMax = lo;
  if (hi < kInfBits && hi > curMax) curMax = hi;
  return curMax;
}

// Fast packed 16-bit abs-max on sm_80+ using hardware max.bf16x2 / max.f16x2.
// IEEE-754 max without .NaN ignores NaN lanes when curMax2 starts at 0 (+0.0, +0.0);
// +/-Inf sets the lane to kInfBits (0x7F80 BF16 / 0x7C00 FP16), which callers detect once
// after reduction and fall back to exact finite-only moNvfp4FiniteAbsMaxWord16.
template <typename X>
SD_DEVICE SD_INLINE uint32_t moNvfp4AbsMaxPair16Fast(uint32_t pairBits, uint32_t curMax2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t absPair = pairBits & 0x7FFF7FFFu;
  uint32_t out;
  if constexpr (std::is_same<X, bfloat16>::value) {
    asm("max.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(curMax2), "r"(absPair));
  } else {
    asm("max.f16x2 %0, %1, %2;" : "=r"(out) : "r"(curMax2), "r"(absPair));
  }
  return out;
#else
  return moNvfp4FiniteAbsMaxWord16<X>(pairBits, curMax2);
#endif
}

template <typename X>
SD_DEVICE SD_INLINE uint32_t moNvfp4ReducePair16Max(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t out;
  if constexpr (std::is_same<X, bfloat16>::value) {
    asm("max.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
  } else {
    asm("max.f16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
  }
  return out;
#else
  return (a > b) ? a : b;
#endif
}

template <typename X>
SD_DEVICE SD_INLINE uint32_t moNvfp4BlockFiniteAbsMax16(uint4 raw0, uint4 raw1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr uint32_t kInfBits = std::is_same<X, bfloat16>::value ? 0x7F80u : 0x7C00u;
  uint32_t m0 = moNvfp4AbsMaxPair16Fast<X>(raw0.x, 0u);
  uint32_t m1 = moNvfp4AbsMaxPair16Fast<X>(raw0.z, 0u);
  uint32_t m2 = moNvfp4AbsMaxPair16Fast<X>(raw1.x, 0u);
  uint32_t m3 = moNvfp4AbsMaxPair16Fast<X>(raw1.z, 0u);
  m0 = moNvfp4AbsMaxPair16Fast<X>(raw0.y, m0);
  m1 = moNvfp4AbsMaxPair16Fast<X>(raw0.w, m1);
  m2 = moNvfp4AbsMaxPair16Fast<X>(raw1.y, m2);
  m3 = moNvfp4AbsMaxPair16Fast<X>(raw1.w, m3);
  const uint32_t m01 = moNvfp4ReducePair16Max<X>(m0, m1);
  const uint32_t m23 = moNvfp4ReducePair16Max<X>(m2, m3);
  const uint32_t mAll = moNvfp4ReducePair16Max<X>(m01, m23);
  const uint32_t lo = mAll & 0xFFFFu;
  const uint32_t hi = mAll >> 16;
  if (__builtin_expect(lo < kInfBits && hi < kInfBits, 1)) {
    return (lo > hi) ? lo : hi;
  }
#endif
  uint32_t bMaxBits = 0u;
  bMaxBits = moNvfp4FiniteAbsMaxWord16<X>(raw0.x, bMaxBits);
  bMaxBits = moNvfp4FiniteAbsMaxWord16<X>(raw0.y, bMaxBits);
  bMaxBits = moNvfp4FiniteAbsMaxWord16<X>(raw0.z, bMaxBits);
  bMaxBits = moNvfp4FiniteAbsMaxWord16<X>(raw0.w, bMaxBits);
  bMaxBits = moNvfp4FiniteAbsMaxWord16<X>(raw1.x, bMaxBits);
  bMaxBits = moNvfp4FiniteAbsMaxWord16<X>(raw1.y, bMaxBits);
  bMaxBits = moNvfp4FiniteAbsMaxWord16<X>(raw1.z, bMaxBits);
  bMaxBits = moNvfp4FiniteAbsMaxWord16<X>(raw1.w, bMaxBits);
  return bMaxBits;
}

template <typename X>
SD_DEVICE SD_INLINE uint32_t moNvfp4Vec8FiniteAbsMax(uint4 raw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr uint32_t kInfBits = std::is_same<X, bfloat16>::value ? 0x7F80u : 0x7C00u;
  uint32_t m0 = moNvfp4AbsMaxPair16Fast<X>(raw.x, 0u);
  uint32_t m1 = moNvfp4AbsMaxPair16Fast<X>(raw.z, 0u);
  m0 = moNvfp4AbsMaxPair16Fast<X>(raw.y, m0);
  m1 = moNvfp4AbsMaxPair16Fast<X>(raw.w, m1);
  const uint32_t mAll = moNvfp4ReducePair16Max<X>(m0, m1);
  const uint32_t lo = mAll & 0xFFFFu;
  const uint32_t hi = mAll >> 16;
  if (__builtin_expect(lo < kInfBits && hi < kInfBits, 1)) {
    return (lo > hi) ? lo : hi;
  }
#endif
  uint32_t bMaxBits = 0u;
  bMaxBits = moNvfp4FiniteAbsMaxWord16<X>(raw.x, bMaxBits);
  bMaxBits = moNvfp4FiniteAbsMaxWord16<X>(raw.y, bMaxBits);
  bMaxBits = moNvfp4FiniteAbsMaxWord16<X>(raw.z, bMaxBits);
  bMaxBits = moNvfp4FiniteAbsMaxWord16<X>(raw.w, bMaxBits);
  return bMaxBits;
}

template <typename X>
SD_DEVICE SD_INLINE float moNvfp4AbsBits16ToFloat(uint32_t absBits16) {
  if constexpr (std::is_same<X, bfloat16>::value) {
    return __uint_as_float(absBits16 << 16);
  } else {
    const uint16_t raw = static_cast<uint16_t>(absBits16);
    X h;
    *reinterpret_cast<uint16_t*>(&h) = raw;
    return static_cast<float>(h);
  }
}

template <typename X>
SD_KERNEL __launch_bounds__(256, 6) static void modelOptQuantizeXToNvfp4AmaxKernel(const X* __restrict__ x, LongType totalVecs,
                                                         uint32_t* __restrict__ amaxBitsOut) {
  static_assert(sizeof(X) == 2, "NVFP4 W4A4 prefill requires 2-byte BF16/HALF activations");
  const auto* xVec = reinterpret_cast<const uint4*>(x);
  const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
  const LongType stride4 = stride * 4;
  const LongType startIdx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  // Stream through L2 when X exceeds ~16 MB (evicts weights + earlier X before TiledKernel runs);
  // keep L2-cached __ldg when X fits in L2 so TiledKernel hits hot L2 lines.
  const bool streamLoad = (totalVecs > 1048576LL);
  auto loadX = [streamLoad](const uint4* ptr) -> uint4 {
    return streamLoad ? __ldcs(ptr) : __ldg(ptr);
  };
  uint32_t max0 = 0u, max1 = 0u, max2 = 0u, max3 = 0u;
  LongType idx = startIdx;
  for (; idx + stride * 3 < totalVecs; idx += stride4) {
    const uint4 r0 = loadX(xVec + idx);
    const uint4 r1 = loadX(xVec + idx + stride);
    const uint4 r2 = loadX(xVec + idx + stride * 2);
    const uint4 r3 = loadX(xVec + idx + stride * 3);
    max0 = moNvfp4AbsMaxPair16Fast<X>(r0.x, max0);
    max1 = moNvfp4AbsMaxPair16Fast<X>(r1.x, max1);
    max2 = moNvfp4AbsMaxPair16Fast<X>(r2.x, max2);
    max3 = moNvfp4AbsMaxPair16Fast<X>(r3.x, max3);
    max0 = moNvfp4AbsMaxPair16Fast<X>(r0.y, max0);
    max1 = moNvfp4AbsMaxPair16Fast<X>(r1.y, max1);
    max2 = moNvfp4AbsMaxPair16Fast<X>(r2.y, max2);
    max3 = moNvfp4AbsMaxPair16Fast<X>(r3.y, max3);
    max0 = moNvfp4AbsMaxPair16Fast<X>(r0.z, max0);
    max1 = moNvfp4AbsMaxPair16Fast<X>(r1.z, max1);
    max2 = moNvfp4AbsMaxPair16Fast<X>(r2.z, max2);
    max3 = moNvfp4AbsMaxPair16Fast<X>(r3.z, max3);
    max0 = moNvfp4AbsMaxPair16Fast<X>(r0.w, max0);
    max1 = moNvfp4AbsMaxPair16Fast<X>(r1.w, max1);
    max2 = moNvfp4AbsMaxPair16Fast<X>(r2.w, max2);
    max3 = moNvfp4AbsMaxPair16Fast<X>(r3.w, max3);
  }
  uint32_t localMax2 = moNvfp4ReducePair16Max<X>(
      moNvfp4ReducePair16Max<X>(max0, max1),
      moNvfp4ReducePair16Max<X>(max2, max3));
  for (; idx < totalVecs; idx += stride) {
    const uint4 raw = __ldg(xVec + idx);
    localMax2 = moNvfp4AbsMaxPair16Fast<X>(raw.x, localMax2);
    localMax2 = moNvfp4AbsMaxPair16Fast<X>(raw.y, localMax2);
    localMax2 = moNvfp4AbsMaxPair16Fast<X>(raw.z, localMax2);
    localMax2 = moNvfp4AbsMaxPair16Fast<X>(raw.w, localMax2);
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr uint32_t kInfBits = std::is_same<X, bfloat16>::value ? 0x7F80u : 0x7C00u;
  const uint32_t lo = localMax2 & 0xFFFFu;
  const uint32_t hi = localMax2 >> 16;
  uint32_t localMaxBits;
  if (__builtin_expect(lo < kInfBits && hi < kInfBits, 1)) {
    localMaxBits = (lo > hi) ? lo : hi;
  } else {
    localMaxBits = 0u;
    for (LongType j = startIdx; j < totalVecs; j += stride) {
      const uint4 raw = __ldg(xVec + j);
      localMaxBits = moNvfp4FiniteAbsMaxWord16<X>(raw.x, localMaxBits);
      localMaxBits = moNvfp4FiniteAbsMaxWord16<X>(raw.y, localMaxBits);
      localMaxBits = moNvfp4FiniteAbsMaxWord16<X>(raw.z, localMaxBits);
      localMaxBits = moNvfp4FiniteAbsMaxWord16<X>(raw.w, localMaxBits);
    }
  }
#else
  uint32_t localMaxBits = localMax2;
#endif
  float localMax = moNvfp4AbsBits16ToFloat<X>(localMaxBits);
  const unsigned int mask = 0xFFFFFFFFu;
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_down_sync(mask, localMax, offset);
    if (other > localMax) localMax = other;
  }
  __shared__ float warpMax[32];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int numWarps = static_cast<int>(blockDim.x + 31) >> 5;
  if (lane == 0) warpMax[warp] = localMax;
  __syncthreads();
  if (warp == 0) {
    float bMax = lane < numWarps ? warpMax[lane] : 0.0f;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float other = __shfl_down_sync(mask, bMax, offset);
      if (other > bMax) bMax = other;
    }
    if (lane == 0 && bMax > 0.0f) {
      atomicMax(amaxBitsOut, __float_as_uint(bMax));
    }
  }
}

SD_DEVICE SD_INLINE uint8_t moNvfp4EncodeE2m1PosFast(float mag) {
  if (mag < 1.75f) {
    if (mag < 0.75f) return mag > 0.25f ? 1u : 0u;
    return mag > 1.25f ? 3u : 2u;
  }
  if (mag < 3.5f) {
    return mag > 2.5f ? 5u : 4u;
  }
  return mag > 5.0f ? 7u : 6u;
}

template <typename X>
SD_DEVICE SD_INLINE uint32_t moNvfp4EncodePair16(uint32_t pairBits, float invDenom) {
  float v0, v1;
  if constexpr (std::is_same<X, bfloat16>::value) {
    v0 = __uint_as_float((pairBits & 0xFFFFu) << 16);
    v1 = __uint_as_float(pairBits & 0xFFFF0000u);
  } else {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&pairBits));
    v0 = f.x;
    v1 = f.y;
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
  uint32_t packed = 0u;
  asm("{ .reg .b8 __e2m1; cvt.rn.satfinite.e2m1x2.f32 __e2m1, %1, %2; cvt.u32.u8 %0, __e2m1; }"
      : "=r"(packed)
      : "f"(v1 * invDenom), "f"(v0 * invDenom));
  return packed;
#else
  const uint8_t m0 = moNvfp4EncodeE2m1PosFast(fabsf(v0) * invDenom);
  const uint8_t n0 = (m0 != 0u && v0 < 0.0f) ? 8u : 0u;
  const uint8_t m1 = moNvfp4EncodeE2m1PosFast(fabsf(v1) * invDenom);
  const uint8_t n1 = (m1 != 0u && v1 < 0.0f) ? 8u : 0u;
  return static_cast<uint32_t>(m0 | n0) | (static_cast<uint32_t>(m1 | n1) << 4);
#endif
}

template <typename X>
SD_KERNEL __launch_bounds__(256, 4) static void modelOptQuantizeXToNvfp4BlockKernel(
                                                          const X* __restrict__ x, const uint32_t* __restrict__ amaxBits,
                                                          const float* __restrict__ wGlobalScalePtr,
                                                          uint8_t* __restrict__ xFp4Out,
                                                          uint8_t* __restrict__ xScaleSwizzledOut,
                                                          float* __restrict__ alphaBetaOut,
                                                          uint32_t* __restrict__ amaxBitsCopyOut, LongType rows,
                                                          LongType paddedRows, LongType kBlocks,
                                                          LongType paddedKBlocks) {
  static_assert(sizeof(X) == 2, "NVFP4 W4A4 prefill requires 2-byte BF16/HALF activations");
  const uint32_t rawAmaxBits = *amaxBits;
  const float xAmax = __uint_as_float(rawAmaxBits);
  const float xGlobalScale = (xAmax > 0.0f && isfinite(xAmax)) ? (xAmax / (448.0f * 6.0f)) : 1.0f;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    if (amaxBitsCopyOut != nullptr) *amaxBitsCopyOut = rawAmaxBits;
    const float wGlobalScale = modelOptScaleChecked(wGlobalScalePtr != nullptr ? *wGlobalScalePtr : 1.0f);
    alphaBetaOut[0] = reproducible::multiply<float>(xGlobalScale, wGlobalScale);
    alphaBetaOut[1] = 0.0f;
  }

  const float invBlockDenom = (xGlobalScale > 0.0f) ? __frcp_rn(6.0f * xGlobalScale) : 0.0f;
  const LongType totalPaddedBlocks = paddedRows * paddedKBlocks;
  const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
  const auto* xVec = reinterpret_cast<const uint4*>(x);
  auto* fp4Vec = reinterpret_cast<uint2*>(xFp4Out);
  const bool useU32Div = (totalPaddedBlocks <= 0x7FFFFFFFLL) && (paddedKBlocks <= 0x7FFFFFFFLL);
  const uint32_t pk32 = static_cast<uint32_t>(paddedKBlocks);
  const bool quadScaleSafe = ((totalPaddedBlocks & 31) == 0) && ((paddedKBlocks & 3) == 0) &&
                             ((reinterpret_cast<uintptr_t>(xScaleSwizzledOut) & 3u) == 0u);

  for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; idx < totalPaddedBlocks;
       idx += stride) {
    LongType r, b;
    if (useU32Div) {
      const uint32_t u = static_cast<uint32_t>(idx);
      const uint32_t ru = u / pk32;
      r = static_cast<LongType>(ru);
      b = static_cast<LongType>(u - ru * pk32);
    } else {
      r = idx / paddedKBlocks;
      b = idx - r * paddedKBlocks;
    }

    uint8_t sCode = 0u;
    if (r < rows && b < kBlocks) {
      const LongType blockLinear = r * kBlocks + b;
      const uint4 raw0 = __ldg(xVec + blockLinear * 2);
      const uint4 raw1 = __ldg(xVec + blockLinear * 2 + 1);
      const uint32_t bMaxBits = moNvfp4BlockFiniteAbsMax16<X>(raw0, raw1);

      if (bMaxBits == 0u) {
        fp4Vec[blockLinear] = make_uint2(0u, 0u);
      } else {
        const float bMax = moNvfp4AbsBits16ToFloat<X>(bMaxBits);
        const float bsIdeal = bMax * invBlockDenom;
        sCode = modelOptEncodeE4m3Pos(bsIdeal);
        const float denom = modelOptDecodeE4m3Pos(sCode) * xGlobalScale;

        uint32_t loWord = 0u;
        uint32_t hiWord = 0u;
        if (denom > 0.0f) {
          const float invDenom = __frcp_rn(denom);
          loWord = moNvfp4EncodePair16<X>(raw0.x, invDenom) |
                   (moNvfp4EncodePair16<X>(raw0.y, invDenom) << 8) |
                   (moNvfp4EncodePair16<X>(raw0.z, invDenom) << 16) |
                   (moNvfp4EncodePair16<X>(raw0.w, invDenom) << 24);
          hiWord = moNvfp4EncodePair16<X>(raw1.x, invDenom) |
                   (moNvfp4EncodePair16<X>(raw1.y, invDenom) << 8) |
                   (moNvfp4EncodePair16<X>(raw1.z, invDenom) << 16) |
                   (moNvfp4EncodePair16<X>(raw1.w, invDenom) << 24);
        }
        fp4Vec[blockLinear] = make_uint2(loWord, hiWord);
      }
    }

    if (quadScaleSafe) {
      const uint32_t s0 = static_cast<uint32_t>(sCode);
      const uint32_t s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
      const uint32_t s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
      const uint32_t s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 3);
      if ((static_cast<int>(threadIdx.x) & 3) == 0) {
        const uint32_t quadS = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        *reinterpret_cast<uint32_t*>(
            xScaleSwizzledOut + moNvfp4Swizzle128x4Offset(r, b, paddedKBlocks)) = quadS;
      }
    } else {
      xScaleSwizzledOut[moNvfp4Swizzle128x4Offset(r, b, paddedKBlocks)] = sCode;
    }
  }
}

// SMEM-tiled 128x4 NVFP4 activation quantizer: each CTA owns one 128-row x 4-kBlock (128x64 elem)
// tile, buffers all 128 swizzled UE4M3 scale quads in 512B shared memory, and flushes the tile with
// 32 coalesced 16-byte uint4 stores — eliminating the 512B-strided 4B scale scatters (8x L2 write-
// sector amplification) and per-block div/mod of modelOptQuantizeXToNvfp4BlockKernel.
template <typename X>
SD_KERNEL __launch_bounds__(256, 4) static void modelOptQuantizeXToNvfp4TiledKernel(
    const X* __restrict__ x, const uint32_t* __restrict__ amaxBits,
    const float* __restrict__ wGlobalScalePtr,
    uint8_t* __restrict__ xFp4Out,
    uint8_t* __restrict__ xScaleSwizzledOut,
    float* __restrict__ alphaBetaOut,
    uint32_t* __restrict__ amaxBitsCopyOut, LongType rows,
    LongType paddedRows, LongType kBlocks,
    LongType paddedKBlocks) {
  static_assert(sizeof(X) == 2, "NVFP4 W4A4 prefill requires 2-byte BF16/HALF activations");
  __shared__ alignas(16) uint32_t sScale[128];
  const uint32_t rawAmaxBits = *amaxBits;
  const float xAmax = __uint_as_float(rawAmaxBits);
  const float xGlobalScale = (xAmax > 0.0f && isfinite(xAmax)) ? (xAmax / (448.0f * 6.0f)) : 1.0f;
  if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
    if (amaxBitsCopyOut != nullptr) *amaxBitsCopyOut = rawAmaxBits;
    const float wGlobalScale = modelOptScaleChecked(wGlobalScalePtr != nullptr ? *wGlobalScalePtr : 1.0f);
    alphaBetaOut[0] = reproducible::multiply<float>(xGlobalScale, wGlobalScale);
    alphaBetaOut[1] = 0.0f;
  }

  // 1-thread-per-kBlock layout with streaming __ldcs reads and __stcs stores:
  // avoids duplicate scale encode/decode and warp-amax shuffles (verified faster on GB10).
  const float invBlockDenom = (xGlobalScale > 0.0f) ? __frcp_rn(6.0f * xGlobalScale) : 0.0f;
  const int tid = static_cast<int>(threadIdx.x);
  const int laneInQuad = tid & 3;
  const int rowInPass = tid >> 2;  // 0..63
  const uint32_t numRowTiles = static_cast<uint32_t>(paddedRows >> 7);
  const uint32_t kTiles32 = static_cast<uint32_t>(paddedKBlocks >> 2);
  const LongType kTiles = paddedKBlocks >> 2;
  const bool multiTile = (gridDim.x < kTiles32) || (gridDim.y < numRowTiles);
  const auto* xVec = reinterpret_cast<const uint4*>(x);
  auto* fp4Vec = reinterpret_cast<uint2*>(xFp4Out);

  auto quantizePair = [&](LongType blockLinear, int r, uint4 raw0, uint4 raw1) {
    const uint32_t bMaxBits = moNvfp4BlockFiniteAbsMax16<X>(raw0, raw1);

    uint8_t sCode = 0u;
    if (bMaxBits == 0u) {
      __stcs(fp4Vec + blockLinear, make_uint2(0u, 0u));
    } else {
      const float bMax = moNvfp4AbsBits16ToFloat<X>(bMaxBits);
      const float bsIdeal = bMax * invBlockDenom;
      sCode = modelOptEncodeE4m3Pos(bsIdeal);
      const float denom = modelOptDecodeE4m3Pos(sCode) * xGlobalScale;

      uint32_t loWord = 0u;
      uint32_t hiWord = 0u;
      if (denom > 0.0f) {
        const float invDenom = __frcp_rn(denom);
        loWord = moNvfp4EncodePair16<X>(raw0.x, invDenom) |
                 (moNvfp4EncodePair16<X>(raw0.y, invDenom) << 8) |
                 (moNvfp4EncodePair16<X>(raw0.z, invDenom) << 16) |
                 (moNvfp4EncodePair16<X>(raw0.w, invDenom) << 24);
        hiWord = moNvfp4EncodePair16<X>(raw1.x, invDenom) |
                 (moNvfp4EncodePair16<X>(raw1.y, invDenom) << 8) |
                 (moNvfp4EncodePair16<X>(raw1.z, invDenom) << 16) |
                 (moNvfp4EncodePair16<X>(raw1.w, invDenom) << 24);
      }
      __stcs(fp4Vec + blockLinear, make_uint2(loWord, hiWord));
    }
    const uint32_t s0 = static_cast<uint32_t>(sCode);
    const uint32_t s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
    const uint32_t s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
    const uint32_t s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 3);
    if (laneInQuad == 0) {
      const int swiz = ((r & 31) << 2) | (r >> 5);
      sScale[swiz] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
  };

  for (uint32_t rowTile = static_cast<uint32_t>(blockIdx.y); rowTile < numRowTiles;
       rowTile += static_cast<uint32_t>(gridDim.y)) {
    for (uint32_t kTile = static_cast<uint32_t>(blockIdx.x); kTile < kTiles32;
         kTile += static_cast<uint32_t>(gridDim.x)) {
      const LongType rowBase = static_cast<LongType>(rowTile) << 7;
      const LongType b = (static_cast<LongType>(kTile) << 2) + static_cast<LongType>(laneInQuad);
      const bool validB = (b < kBlocks);

      if (rowBase + 128 <= rows && validB) {
        const LongType blk0 = (rowBase + rowInPass) * kBlocks + b;
        const LongType blk1 = blk0 + (kBlocks << 6);
        const uint4 raw0_0 = __ldcs(xVec + (blk0 << 1));
        const uint4 raw1_0 = __ldcs(xVec + (blk0 << 1) + 1);
        quantizePair(blk0, rowInPass, raw0_0, raw1_0);
        const uint4 raw0_1 = __ldcs(xVec + (blk1 << 1));
        const uint4 raw1_1 = __ldcs(xVec + (blk1 << 1) + 1);
        quantizePair(blk1, rowInPass + 64, raw0_1, raw1_1);
      } else {
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
          const int r = (step << 6) + rowInPass;
          const LongType m = rowBase + r;
          uint8_t sCode = 0u;
          if (m < rows && validB) {
            const LongType blockLinear = m * kBlocks + b;
            const uint4 raw0 = __ldcs(xVec + (blockLinear << 1));
            const uint4 raw1 = __ldcs(xVec + (blockLinear << 1) + 1);
            const uint32_t bMaxBits = moNvfp4BlockFiniteAbsMax16<X>(raw0, raw1);
            if (bMaxBits == 0u) {
              __stcs(fp4Vec + blockLinear, make_uint2(0u, 0u));
            } else {
              const float bMax = moNvfp4AbsBits16ToFloat<X>(bMaxBits);
              const float bsIdeal = bMax * invBlockDenom;
              sCode = modelOptEncodeE4m3Pos(bsIdeal);
              const float denom = modelOptDecodeE4m3Pos(sCode) * xGlobalScale;
              uint32_t loWord = 0u;
              uint32_t hiWord = 0u;
              if (denom > 0.0f) {
                const float invDenom = __frcp_rn(denom);
                loWord = moNvfp4EncodePair16<X>(raw0.x, invDenom) |
                         (moNvfp4EncodePair16<X>(raw0.y, invDenom) << 8) |
                         (moNvfp4EncodePair16<X>(raw0.z, invDenom) << 16) |
                         (moNvfp4EncodePair16<X>(raw0.w, invDenom) << 24);
                hiWord = moNvfp4EncodePair16<X>(raw1.x, invDenom) |
                         (moNvfp4EncodePair16<X>(raw1.y, invDenom) << 8) |
                         (moNvfp4EncodePair16<X>(raw1.z, invDenom) << 16) |
                         (moNvfp4EncodePair16<X>(raw1.w, invDenom) << 24);
              }
              __stcs(fp4Vec + blockLinear, make_uint2(loWord, hiWord));
            }
          }
          const uint32_t s0 = static_cast<uint32_t>(sCode);
          const uint32_t s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
          const uint32_t s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
          const uint32_t s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 3);
          if (laneInQuad == 0) {
            const int swiz = ((r & 31) << 2) | (r >> 5);
            sScale[swiz] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
          }
        }
      }

      __syncthreads();
      if (tid < 32) {
        const LongType tileIdx = static_cast<LongType>(rowTile) * kTiles + static_cast<LongType>(kTile);
        reinterpret_cast<uint4*>(xScaleSwizzledOut + (tileIdx << 9))[tid] =
            reinterpret_cast<const uint4*>(sScale)[tid];
      }
      if (multiTile) {
        __syncthreads();
      }
    }
  }
}

// SMEM-tiled 128x4 weight-scale swizzler: coalesced 64B global reads across 16 consecutive
// kTiles (4 sfCols each = 1 uint32_t), exact E4M3 positive-finite validation in registers,
// and 100% coalesced 128-bit uint4 global stores (512B contiguous per warp) into cuBLASLt's
// 128x4 swizzled scale layout — eliminates the 512B-strided scattered stores of Vec4Kernel.
SD_KERNEL __launch_bounds__(256, 4) static void modelOptSwizzleWScale128x4TiledKernel(
    const uint32_t* __restrict__ wScaleU32,
    uint32_t* __restrict__ wScaleSwizzledU32,
    LongType columns, LongType paddedColumns,
    LongType kTiles, LongType paddedKTiles) {
  // Stride 132 uint32_t = 528B: 16B-aligned for uint4 reads and gcd(33, 8) == 1 to minimize bank conflicts.
  __shared__ alignas(16) uint32_t smem[16][132];
  const LongType nTiles = paddedColumns >> 7;
  const LongType ktGroups = (paddedKTiles + 15) >> 4;
  const LongType totalWork = nTiles * ktGroups;
  const int tid = static_cast<int>(threadIdx.x);
  const int tx = tid & 15;       // 0..15 across kt
  const int ty = tid >> 4;       // 0..15 across rows
  const int warpId = tid >> 5;   // 0..7
  const int lane = tid & 31;     // 0..31

  for (LongType work = static_cast<LongType>(blockIdx.x); work < totalWork;
       work += static_cast<LongType>(gridDim.x)) {
    const LongType nTile = work / ktGroups;
    const LongType ktGroup = work - nTile * ktGroups;
    const LongType nBase = nTile << 7;
    const LongType ktBase = ktGroup << 4;
    const LongType kt = ktBase + tx;

#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int ln = (r << 4) + ty;
      const LongType n = nBase + ln;
      uint32_t v = 0u;
      if (n < columns && kt < kTiles) {
        v = __ldg(wScaleU32 + n * kTiles + kt);
        const uint32_t b0 = v & 0xFFu;
        const uint32_t b1 = (v >> 8) & 0xFFu;
        const uint32_t b2 = (v >> 16) & 0xFFu;
        const uint32_t b3 = (v >> 24) & 0xFFu;
        if (((b0 - 1u) >= 126u) | ((b1 - 1u) >= 126u) | ((b2 - 1u) >= 126u) | ((b3 - 1u) >= 126u)) {
          __trap();
        }
      }
      smem[tx][((ln & 31) << 2) + (ln >> 5)] = v;
    }
    __syncthreads();

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int t = warpId + (pass << 3);
      const LongType ktOut = ktBase + t;
      if (ktOut < paddedKTiles) {
        const LongType tileIdx = nTile * paddedKTiles + ktOut;
        reinterpret_cast<uint4*>(wScaleSwizzledU32 + (tileIdx << 7))[lane] =
            reinterpret_cast<const uint4*>(smem[t])[lane];
      }
    }
    if (work + static_cast<LongType>(gridDim.x) < totalWork) __syncthreads();
  }
}

SD_KERNEL static void modelOptSwizzleWScale128x4Vec4Kernel(const uint32_t* __restrict__ wScaleU32,
                                                           uint32_t* __restrict__ wScaleSwizzledU32,
                                                           LongType columns, LongType paddedColumns,
                                                           LongType kTiles, LongType paddedKTiles) {
  const LongType totalPaddedTiles = paddedColumns * paddedKTiles;
  const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
  const bool useU32Div = (totalPaddedTiles <= 0x7FFFFFFFLL) && (paddedKTiles <= 0x7FFFFFFFLL);
  const uint32_t pkt32 = static_cast<uint32_t>(paddedKTiles);
  for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; idx < totalPaddedTiles;
       idx += stride) {
    LongType n, kt;
    if (useU32Div) {
      const uint32_t u = static_cast<uint32_t>(idx);
      const uint32_t nu = u / pkt32;
      n = static_cast<LongType>(nu);
      kt = static_cast<LongType>(u - nu * pkt32);
    } else {
      n = idx / paddedKTiles;
      kt = idx - n * paddedKTiles;
    }
    // 4 consecutive sfCols [4*kt..4*kt+3] occupy one aligned 4-byte lane inside the 128x4 swizzle tile.
    const LongType tileIdx = (n >> 7) * paddedKTiles + kt;
    const LongType swzU32Off = (tileIdx << 7) + ((n & 31) << 2) + ((n & 127) >> 5);
    if (n >= columns || kt >= kTiles) {
      wScaleSwizzledU32[swzU32Off] = 0u;
      continue;
    }
    const uint32_t v = __ldg(wScaleU32 + n * kTiles + kt);
    // Exact E4M3 positive finite scale validation (1..126 == value > 0 && isfinite) in registers.
    const uint32_t b0 = v & 0xFFu;
    const uint32_t b1 = (v >> 8) & 0xFFu;
    const uint32_t b2 = (v >> 16) & 0xFFu;
    const uint32_t b3 = (v >> 24) & 0xFFu;
    if (((b0 - 1u) >= 126u) | ((b1 - 1u) >= 126u) | ((b2 - 1u) >= 126u) | ((b3 - 1u) >= 126u)) {
      __trap();
    }
    wScaleSwizzledU32[swzU32Off] = v;
  }
}

SD_KERNEL static void modelOptSwizzleWScale128x4Kernel(const ModelOptNvfp4::ScaleStorage* __restrict__ wScale,
                                                       uint8_t* __restrict__ wScaleSwizzledOut, LongType columns,
                                                       LongType paddedColumns, LongType kBlocks,
                                                       LongType paddedKBlocks) {
  const LongType totalPaddedBlocks = paddedColumns * paddedKBlocks;
  const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
  const auto* rawScale = reinterpret_cast<const uint8_t*>(wScale);
  for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; idx < totalPaddedBlocks;
       idx += stride) {
    const LongType n = idx / paddedKBlocks;
    const LongType b = idx % paddedKBlocks;
    const LongType swzOff = moNvfp4Swizzle128x4Offset(n, b, paddedKBlocks);
    if (n >= columns || b >= kBlocks) {
      wScaleSwizzledOut[swzOff] = 0u;
      continue;
    }
    const LongType srcIdx = n * kBlocks + b;
    (void)modelOptScaleChecked(static_cast<float>(wScale[srcIdx]));
    wScaleSwizzledOut[swzOff] = rawScale[srcIdx];
  }
}

// Content-version-keyed per-device LRU cache for cuBLASLt 128x4 swizzled NVFP4
// weight block scales. Weight block scales are immutable model constants; re-swizzling
// ~1.25 GB of scales on every prefill chunk costs ~24 ms per turn on GB10.
// Keyed by (deviceId, contentGeneration, lastWriteTick, offset, columns, kBlocks) so
// any buffer mutation or address reuse automatically invalidates stale entries.
static bool modelOptWScaleCacheEnabled() {
  static const bool enabled = []() -> bool {
    const char* env = std::getenv("ND4J_MODELOPT_WSCALE_CACHE");
    if (env == nullptr || env[0] == '\0') return true;
    return !(env[0] == '0' || env[0] == 'f' || env[0] == 'F' ||
             (env[0] == 'o' && (env[1] == 'f' || env[1] == 'F')));
  }();
  return enabled;
}

struct WScaleSwizzleKey {
  int deviceId;
  uint64_t contentGen;
  uint64_t writeTick;
  LongType offset;
  LongType columns;
  LongType kBlocks;
  bool operator==(const WScaleSwizzleKey& o) const {
    return deviceId == o.deviceId && contentGen == o.contentGen && writeTick == o.writeTick &&
           offset == o.offset && columns == o.columns && kBlocks == o.kBlocks;
  }
};

struct WScaleSwizzleKeyHash {
  size_t operator()(const WScaleSwizzleKey& k) const {
    size_t h = static_cast<size_t>(k.deviceId);
    auto mix = [&](uint64_t v) {
      h ^= static_cast<size_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(k.contentGen);
    mix(k.writeTick);
    mix(static_cast<uint64_t>(k.offset));
    mix(static_cast<uint64_t>(k.columns));
    mix(static_cast<uint64_t>(k.kBlocks));
    return h;
  }
};

struct WScaleSwizzleEntry {
  WScaleSwizzleKey key;
  void* devPtr = nullptr;
  size_t bytes = 0;
  cudaEvent_t readyEvent = nullptr;
  cudaStream_t creatorStream = nullptr;
  bool ready = false;
};

struct WScaleSwizzleDeviceCache {
  std::list<WScaleSwizzleEntry> lru;
  std::unordered_map<WScaleSwizzleKey, std::list<WScaleSwizzleEntry>::iterator, WScaleSwizzleKeyHash> index;
  size_t usedBytes = 0;
  size_t capBytes = 0;
  bool capInitialized = false;
};

static std::mutex& wScaleCacheMutex() {
  static std::mutex m;
  return m;
}

static std::unordered_map<int, WScaleSwizzleDeviceCache>& wScaleDeviceCaches() {
  static std::unordered_map<int, WScaleSwizzleDeviceCache> caches;
  return caches;
}

static bool buildWScaleSwizzleKey(NDArray* scale, int deviceId, LongType columns, LongType kBlocks,
                                  WScaleSwizzleKey& out) {
  if (!modelOptWScaleCacheEnabled() || scale == nullptr) return false;
  DataBuffer* buf = scale->dataBuffer();
  if (buf == nullptr || !buf->tracksContentWrites()) return false;
  out.deviceId = deviceId;
  out.contentGen = buf->contentGeneration();
  out.writeTick = static_cast<uint64_t>(buf->lastWriteTick());
  out.offset = scale->offset();
  out.columns = columns;
  out.kBlocks = kBlocks;
  return true;
}

// Lookup only: returns cached swizzled pointer if already populated (safe during capture when ready).
static uint8_t* lookupCachedWScaleSwizzled(const WScaleSwizzleKey& key, cudaStream_t stream, bool capturing) {
  std::lock_guard<std::mutex> lock(wScaleCacheMutex());
  auto& dc = wScaleDeviceCaches()[key.deviceId];
  auto it = dc.index.find(key);
  if (it == dc.index.end()) return nullptr;
  auto listIt = it->second;
  if (!listIt->ready) {
    if (listIt->readyEvent != nullptr) {
      // cudaEventQuery is host-only and safe during CUDA stream capture.
      const cudaError_t q = cudaEventQuery(listIt->readyEvent);
      if (q == cudaSuccess) {
        listIt->ready = true;
        cudaEventDestroy(listIt->readyEvent);
        listIt->readyEvent = nullptr;
      } else if (capturing) {
        // Same-stream pre-capture swizzle is strictly ordered before any captured node launches;
        // cross-stream unready entries cannot safely enqueue cudaStreamWaitEvent inside capture.
        if (listIt->creatorStream != stream) return nullptr;
      } else if (listIt->creatorStream != stream) {
        if (cudaStreamWaitEvent(stream, listIt->readyEvent, 0) != cudaSuccess) return nullptr;
      }
    }
  }
  dc.lru.splice(dc.lru.begin(), dc.lru, listIt);
  return static_cast<uint8_t*>(listIt->devPtr);
}

static size_t modelOptEffectiveFreeGpuMemBytes(int deviceId, size_t cudaFreeMem, size_t cudaTotalMem) {
#if defined(__linux__)
  int integrated = 0;
  if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, deviceId) == cudaSuccess && integrated != 0) {
    // On Linux UMA/integrated GPUs (e.g. DGX Spark GB10), cudaMemGetInfo subtracts
    // reclaimable OS page cache, risking latching wScale cache capBytes=0 under heavy page cache.
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (f != nullptr) {
      char line[256];
      unsigned long long availKb = 0;
      while (std::fgets(line, sizeof(line), f) != nullptr) {
        if (std::sscanf(line, "MemAvailable: %llu kB", &availKb) == 1) {
          break;
        }
      }
      std::fclose(f);
      if (availKb > 0) {
        size_t availBytes = static_cast<size_t>(availKb) * 1024ULL;
        if (availBytes > cudaTotalMem) availBytes = cudaTotalMem;
        if (availBytes > cudaFreeMem) return availBytes;
      }
    }
  }
#else
  (void)deviceId;
  (void)cudaTotalMem;
#endif
  return cudaFreeMem;
}

// Allocate persistent cache slot (non-capturing only); returns nullptr if over budget or low VRAM.
static uint8_t* allocCachedWScaleSwizzledSlot(const WScaleSwizzleKey& key, size_t bytes,
                                              cudaStream_t stream, cudaEvent_t& outEvent) {
  outEvent = nullptr;
  std::lock_guard<std::mutex> lock(wScaleCacheMutex());
  auto& dc = wScaleDeviceCaches()[key.deviceId];
  if (!dc.capInitialized) {
    size_t freeMem = 0, totalMem = 0;
    if (cudaMemGetInfo(&freeMem, &totalMem) == cudaSuccess) {
      freeMem = modelOptEffectiveFreeGpuMemBytes(key.deviceId, freeMem, totalMem);
    } else {
      freeMem = 0;
    }
    if (freeMem >= (4ULL << 30)) {
      const size_t quarterFree = freeMem / 4ULL;
      constexpr size_t kMaxCacheBytes = 4ULL << 30;  // 4 GiB cap (covers 27B-70B NVFP4 scales)
      dc.capBytes = quarterFree < kMaxCacheBytes ? quarterFree : kMaxCacheBytes;
    } else {
      dc.capBytes = 0;
    }
    dc.capInitialized = true;
  }
  if (dc.capBytes == 0 || bytes > dc.capBytes) return nullptr;

  // Never stall the inference stream with cudaDeviceSynchronize() + cudaFree() eviction;
  // when full, fall back to the zero-sync transient scratch slab.
  if (dc.usedBytes + bytes > dc.capBytes) {
    return nullptr;
  }

  void* ptr = nullptr;
  bool usedAsync = false;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
  if (!zluda::isZludaRuntimeAvailable()) {
    int memPoolSupported = 0;
    if (cudaDeviceGetAttribute(&memPoolSupported, cudaDevAttrMemoryPoolsSupported, key.deviceId) == cudaSuccess &&
        memPoolSupported != 0) {
      if (cudaMallocAsync(&ptr, bytes, stream) == cudaSuccess && ptr != nullptr) {
        usedAsync = true;
      } else {
        cudaGetLastError();
        ptr = nullptr;
      }
    }
  }
#endif
  if (ptr == nullptr && (cudaMalloc(&ptr, bytes) != cudaSuccess || ptr == nullptr)) {
    cudaGetLastError();
    return nullptr;
  }
  cudaEvent_t ev = nullptr;
  if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
    cudaGetLastError();
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
    if (usedAsync) {
      cudaFreeAsync(ptr, stream);
    } else
#endif
    {
      cudaFree(ptr);
    }
    return nullptr;
  }
  WScaleSwizzleEntry entry;
  entry.key = key;
  entry.devPtr = ptr;
  entry.bytes = bytes;
  entry.readyEvent = ev;
  entry.creatorStream = stream;
  entry.ready = false;
  dc.lru.push_front(entry);
  dc.index[key] = dc.lru.begin();
  dc.usedBytes += bytes;
  outEvent = ev;
  return static_cast<uint8_t*>(ptr);
}

static int modelOptFuseAmaxMode() {
  static const int mode = []() -> int {
    const char* env = std::getenv("ND4J_MODELOPT_FUSE_AMAX");
    if (env == nullptr || env[0] == '\0') return 2;  // auto: sm_100+ NVFP4 prefill
    if (env[0] == '0' || env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N' ||
        (env[0] == 'o' && env[1] == 'f')) {
      return 0;
    }
    return 1;  // explicit enable: sm_80+ & rows >= 16 (allows RTX 4090 unit testing)
  }();
  return mode;
}

static uint32_t* acquireModelOptPreAmaxBuffer(int deviceId) {
  if (deviceId < 0 || deviceId >= 16) return nullptr;
  static std::mutex s_mu;
  static uint32_t* s_buf[16] = {};
  std::lock_guard<std::mutex> lock(s_mu);
  if (s_buf[deviceId] == nullptr) {
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, 256ULL) != cudaSuccess || ptr == nullptr) {
      return nullptr;
    }
    s_buf[deviceId] = static_cast<uint32_t*>(ptr);
  }
  return s_buf[deviceId];
}

struct ModelOptPreAmaxState {
  bool armed = false;
  bool written = false;
  int deviceId = -1;
  cudaStream_t stream = nullptr;
  const void* specialPtr = nullptr;
  LongType offset = 0;
  DataType dtype = DataType::UNKNOWN;
  LongType totalElems = 0;
  uint32_t* devAmaxPtr = nullptr;

  bool ready = false;
  int readyDeviceId = -1;
  cudaStream_t readyStream = nullptr;
  uint64_t readyContentGen = 0;
  uint64_t readyWriteTick = 0;
  LongType readyOffset = 0;
  const void* readySpecialPtr = nullptr;
  DataType readyDtype = DataType::UNKNOWN;
  LongType readyTotalElems = 0;
  const uint32_t* readyDevAmaxPtr = nullptr;
};

static thread_local ModelOptPreAmaxState tl_modelOptPreAmax;

void modelOptClearPrecomputedAmax() {
  tl_modelOptPreAmax.armed = false;
  tl_modelOptPreAmax.written = false;
  tl_modelOptPreAmax.ready = false;
}

bool modelOptArmPrecomputedAmax(LaunchContext* context, NDArray* out) {
  modelOptClearPrecomputedAmax();
  const int fuseMode = modelOptFuseAmaxMode();
  if (fuseMode == 0 || context == nullptr || out == nullptr) return false;
  if (zluda::isZludaRuntimeAvailable()) return false;
  const DataType dt = out->dataType();
  if (dt != DataType::BFLOAT16 && dt != DataType::HALF) return false;
  if (out->rankOf() < 2 || out->isEmpty()) return false;
  const LongType depth = out->sizeAt(-1);
  if (depth <= 0 || (depth % 32) != 0) return false;
  const LongType totalElems = out->lengthOf();
  const LongType rows = totalElems / depth;
  const int w4a4Mode = modelOptNvfp4PrefillW4a4Mode();
  if (fuseMode == 2 && w4a4Mode == 0) return false;
  const LongType minRows = (fuseMode == 1 || w4a4Mode == 1) ? 16 : 128;
  if (rows < minRows) return false;
  if (!shape::isDenseRowMajor(out->shapeInfo())) return false;
  const void* sp = out->specialBuffer();
  if (sp == nullptr || (reinterpret_cast<uintptr_t>(sp) & 15u) != 0u) return false;
  DataBuffer* buf = out->dataBuffer();
  if (buf == nullptr || !buf->tracksContentWrites()) return false;
  auto* stream = context->getCudaStream();
  if (stream == nullptr || DebugHelper::streamIsBeingCaptured(stream)) return false;

  int deviceId = 0;
  if (cudaGetDevice(&deviceId) != cudaSuccess || deviceId < 0 || deviceId >= 16) return false;
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, deviceId) != cudaSuccess) return false;
  const int minMajor = (fuseMode == 1) ? 8 : 10;
  if (prop.major < minMajor) return false;

  uint32_t* devAmaxPtr = acquireModelOptPreAmaxBuffer(deviceId);
  if (devAmaxPtr == nullptr) return false;
  if (cudaMemsetAsync(devAmaxPtr, 0, sizeof(uint32_t), *stream) != cudaSuccess) return false;

  tl_modelOptPreAmax.armed = true;
  tl_modelOptPreAmax.written = false;
  tl_modelOptPreAmax.deviceId = deviceId;
  tl_modelOptPreAmax.stream = *stream;
  tl_modelOptPreAmax.specialPtr = sp;
  tl_modelOptPreAmax.offset = out->offset();
  tl_modelOptPreAmax.dtype = dt;
  tl_modelOptPreAmax.totalElems = totalElems;
  tl_modelOptPreAmax.devAmaxPtr = devAmaxPtr;
  return true;
}

uint32_t* modelOptClaimPrecomputedAmaxWriter(NDArray* out, void* cudaStream) {
  if (!tl_modelOptPreAmax.armed || out == nullptr || cudaStream == nullptr) return nullptr;
  auto stream = *static_cast<cudaStream_t*>(cudaStream);
  if (tl_modelOptPreAmax.stream != stream ||
      tl_modelOptPreAmax.specialPtr != out->specialBuffer() ||
      tl_modelOptPreAmax.offset != out->offset() ||
      tl_modelOptPreAmax.dtype != out->dataType() ||
      tl_modelOptPreAmax.totalElems != out->lengthOf()) {
    return nullptr;
  }
  tl_modelOptPreAmax.armed = false;
  tl_modelOptPreAmax.written = true;
  return tl_modelOptPreAmax.devAmaxPtr;
}

void modelOptFinalizePrecomputedAmax(LaunchContext* context, NDArray* out) {
  tl_modelOptPreAmax.armed = false;
  if (!tl_modelOptPreAmax.written || context == nullptr || out == nullptr) {
    tl_modelOptPreAmax.written = false;
    tl_modelOptPreAmax.ready = false;
    return;
  }
  tl_modelOptPreAmax.written = false;
  auto* stream = context->getCudaStream();
  DataBuffer* buf = out->dataBuffer();
  if (stream == nullptr || buf == nullptr || !buf->tracksContentWrites() ||
      *stream != tl_modelOptPreAmax.stream ||
      out->specialBuffer() != tl_modelOptPreAmax.specialPtr ||
      out->offset() != tl_modelOptPreAmax.offset ||
      out->dataType() != tl_modelOptPreAmax.dtype ||
      out->lengthOf() != tl_modelOptPreAmax.totalElems) {
    tl_modelOptPreAmax.ready = false;
    return;
  }
  tl_modelOptPreAmax.ready = true;
  tl_modelOptPreAmax.readyDeviceId = tl_modelOptPreAmax.deviceId;
  tl_modelOptPreAmax.readyStream = tl_modelOptPreAmax.stream;
  tl_modelOptPreAmax.readyContentGen = buf->contentGeneration();
  tl_modelOptPreAmax.readyWriteTick = static_cast<uint64_t>(buf->lastWriteTick());
  tl_modelOptPreAmax.readyOffset = out->offset();
  tl_modelOptPreAmax.readySpecialPtr = tl_modelOptPreAmax.specialPtr;
  tl_modelOptPreAmax.readyDtype = tl_modelOptPreAmax.dtype;
  tl_modelOptPreAmax.readyTotalElems = tl_modelOptPreAmax.totalElems;
  tl_modelOptPreAmax.readyDevAmaxPtr = tl_modelOptPreAmax.devAmaxPtr;
}

bool modelOptPrecomputedAmaxMatches(LaunchContext* context, NDArray* arr) {
  if (!tl_modelOptPreAmax.ready || context == nullptr || arr == nullptr) return false;
  auto* stream = context->getCudaStream();
  DataBuffer* buf = arr->dataBuffer();
  if (stream == nullptr || buf == nullptr || !buf->tracksContentWrites()) return false;
  int deviceId = 0;
  if (cudaGetDevice(&deviceId) != cudaSuccess) return false;
  return tl_modelOptPreAmax.readyDeviceId == deviceId &&
         tl_modelOptPreAmax.readyStream == *stream &&
         tl_modelOptPreAmax.readyContentGen == buf->contentGeneration() &&
         tl_modelOptPreAmax.readyWriteTick == static_cast<uint64_t>(buf->lastWriteTick()) &&
         tl_modelOptPreAmax.readyOffset == arr->offset() &&
         tl_modelOptPreAmax.readySpecialPtr == arr->specialBuffer() &&
         tl_modelOptPreAmax.readyDtype == arr->dataType() &&
         tl_modelOptPreAmax.readyTotalElems == arr->lengthOf();
}

void modelOptRefreshPrecomputedAmaxTick(LaunchContext* context, NDArray* viewOut) {
  if (!tl_modelOptPreAmax.ready || context == nullptr || viewOut == nullptr) return;
  auto* stream = context->getCudaStream();
  DataBuffer* buf = viewOut->dataBuffer();
  if (stream == nullptr || buf == nullptr || !buf->tracksContentWrites()) return;
  int deviceId = 0;
  if (cudaGetDevice(&deviceId) != cudaSuccess) return;
  if (tl_modelOptPreAmax.readyDeviceId == deviceId &&
      tl_modelOptPreAmax.readyStream == *stream &&
      tl_modelOptPreAmax.readyOffset == viewOut->offset() &&
      tl_modelOptPreAmax.readySpecialPtr == viewOut->specialBuffer() &&
      tl_modelOptPreAmax.readyDtype == viewOut->dataType() &&
      tl_modelOptPreAmax.readyTotalElems == viewOut->lengthOf()) {
    tl_modelOptPreAmax.readyContentGen = buf->contentGeneration();
    tl_modelOptPreAmax.readyWriteTick = static_cast<uint64_t>(buf->lastWriteTick());
  }
}

static bool modelOptAmaxTraceEnabled_() {
  static const bool enabled = []() -> bool {
    const char* env = std::getenv("ND4J_MODELOPT_AMAX_TRACE");
    return env != nullptr && env[0] == '1';
  }();
  return enabled;
}

static const uint32_t* modelOptConsumePrecomputedAmax_(NDArray* x, cudaStream_t stream, int deviceId,
                                                       LongType rows, LongType depth) {
  if (!tl_modelOptPreAmax.ready || x == nullptr) return nullptr;
  DataBuffer* buf = x->dataBuffer();
  if (buf == nullptr || !buf->tracksContentWrites()) return nullptr;
  if (tl_modelOptPreAmax.readyDeviceId != deviceId ||
      tl_modelOptPreAmax.readyStream != stream ||
      tl_modelOptPreAmax.readyContentGen != buf->contentGeneration() ||
      tl_modelOptPreAmax.readyWriteTick != static_cast<uint64_t>(buf->lastWriteTick()) ||
      tl_modelOptPreAmax.readyOffset != x->offset() ||
      tl_modelOptPreAmax.readySpecialPtr != x->specialBuffer() ||
      tl_modelOptPreAmax.readyDtype != x->dataType() ||
      tl_modelOptPreAmax.readyTotalElems != rows * depth) {
    if (modelOptAmaxTraceEnabled_()) {
      std::fprintf(stderr,
                   "[MODELOPT_AMAX_MISS] dev=%d/%d stream=%p/%p gen=%llu/%llu tick=%llu/%llu off=%lld/%lld sp=%p/%p dt=%d/%d elems=%lld/%lld\n",
                   tl_modelOptPreAmax.readyDeviceId, deviceId,
                   (void*)tl_modelOptPreAmax.readyStream, (void*)stream,
                   (unsigned long long)tl_modelOptPreAmax.readyContentGen, (unsigned long long)buf->contentGeneration(),
                   (unsigned long long)tl_modelOptPreAmax.readyWriteTick, (unsigned long long)buf->lastWriteTick(),
                   (long long)tl_modelOptPreAmax.readyOffset, (long long)x->offset(),
                   tl_modelOptPreAmax.readySpecialPtr, x->specialBuffer(),
                   static_cast<int>(tl_modelOptPreAmax.readyDtype), static_cast<int>(x->dataType()),
                   (long long)tl_modelOptPreAmax.readyTotalElems, (long long)(rows * depth));
    }
    return nullptr;
  }
  if (modelOptAmaxTraceEnabled_()) {
    std::fprintf(stderr, "[MODELOPT_AMAX_HIT] elems=%lld sp=%p\n",
                 (long long)(rows * depth), x->specialBuffer());
  }
  tl_modelOptPreAmax.ready = false;
  return tl_modelOptPreAmax.readyDevAmaxPtr;
}

template <typename X>
static bool modelOptLinearNvfp4LtTyped_(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                                        NDArray* secondScale, NDArray* z, const cudaDeviceProp& prop,
                                        bool capturing) {
  const LongType depth = x->sizeAt(-1);
  const LongType rows = x->lengthOf() / depth;
  const LongType columns = w->sizeAt(0);
  if (rows <= 0 || columns <= 0 || depth <= 0) return false;
  if ((depth % 32) != 0 || (columns % 16) != 0) return false;
  if ((columns * static_cast<LongType>(z->sizeOfT())) % kModelOptLtAlignment != 0) return false;
  if (!shape::isDenseRowMajor(x->shapeInfo()) || !shape::isDenseRowMajor(w->shapeInfo()) ||
      !shape::isDenseRowMajor(z->shapeInfo())) {
    return false;
  }
  if (scale->ordering() != 'c' || scale->ews() != 1) return false;
  if (reinterpret_cast<uintptr_t>(x->specialBuffer()) % kModelOptLtAlignment != 0 ||
      reinterpret_cast<uintptr_t>(w->specialBuffer()) % kModelOptLtAlignment != 0 ||
      reinterpret_cast<uintptr_t>(z->specialBuffer()) % kModelOptLtAlignment != 0) {
    return false;
  }

  auto* stream = context->getCudaStream();
  const ModelOptPrefillScratch slab = acquireModelOptPrefillScratch(*stream, prop, capturing);
  if (slab.ptr == nullptr || slab.bytes <= 4096) return false;

  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
  const LongType paddedRows = ((rows + 127) / 128) * 128;
  const LongType paddedColumns = ((columns + 127) / 128) * 128;
  const LongType kBlocks = depth / ModelOptNvfp4::kBlockLength;
  const LongType paddedKBlocks = ((kBlocks + 3) / 4) * 4;

  const size_t xFp4Bytes = align256(static_cast<size_t>(rows) * static_cast<size_t>(depth / 2));
  const size_t xScaleBytes = align256(static_cast<size_t>(paddedRows) * static_cast<size_t>(paddedKBlocks));
  const size_t wScaleBytes = align256(static_cast<size_t>(paddedColumns) * static_cast<size_t>(paddedKBlocks));

  // Try content-version-keyed persistent WScale swizzle cache before reserving slab space.
  int deviceId = 0;
  cudaGetDevice(&deviceId);
  WScaleSwizzleKey wsKey{};
  const bool wsCacheable = buildWScaleSwizzleKey(scale, deviceId, columns, kBlocks, wsKey);
  uint8_t* cachedWScalePtr = wsCacheable ? lookupCachedWScaleSwizzled(wsKey, *stream, capturing) : nullptr;
  bool wScaleAlreadySwizzled = (cachedWScalePtr != nullptr);

  constexpr size_t kHeaderBytes = 512ULL;  // 256B amaxBits + 256B alphaBeta
  constexpr size_t kMinLtWsBytes = 4ULL * 1024ULL * 1024ULL;
  constexpr size_t kMaxLtWsBytes = 32ULL * 1024ULL * 1024ULL;
  const size_t usableBytes = slab.bytes - 256ULL;  // preserve trailing zeroed 16B
  const size_t slabWScaleBytes = wScaleAlreadySwizzled ? 0ULL : wScaleBytes;
  const size_t dataBytes = kHeaderBytes + xFp4Bytes + xScaleBytes + slabWScaleBytes;
  if (dataBytes + kMinLtWsBytes > usableBytes) return false;
  const size_t availWsBytes = (usableBytes - dataBytes) & ~static_cast<size_t>(255);
  const size_t ltWorkspaceBytes = availWsBytes < kMaxLtWsBytes ? availWsBytes : kMaxLtWsBytes;

  auto* base = static_cast<char*>(slab.ptr);
  auto* amaxBitsPtr = reinterpret_cast<uint32_t*>(base);
  auto* alphaBetaPtr = reinterpret_cast<float*>(base + 256ULL);
  auto* xFp4Ptr = reinterpret_cast<uint8_t*>(base + kHeaderBytes);
  auto* xScaleSwizzledPtr = reinterpret_cast<uint8_t*>(base + kHeaderBytes + xFp4Bytes);
  void* ltWorkspacePtr = base + dataBytes;

  ModelOptSlabActTag actTag{};
  const bool actTrackable = !capturing &&
                            buildModelOptSlabActTag(x, nullptr, *stream, rows, depth, /*mode=*/1, actTag);
  const bool reuseQuantAct = actTrackable && matchModelOptSlabActTag(slab.ptr, actTag);
  const uint32_t* preAmaxPtr = (!reuseQuantAct && !capturing)
                                   ? modelOptConsumePrecomputedAmax_(x, *stream, deviceId, rows, depth)
                                   : nullptr;
  if (!reuseQuantAct) {
    invalidateModelOptSlabActTag(slab.ptr);
    if (preAmaxPtr == nullptr) {
      if (cudaMemsetAsync(amaxBitsPtr, 0, sizeof(uint32_t), *stream) != cudaSuccess) return false;
    }
  }

  // Allocate persistent cache slot only after all early-return checks have passed.
  cudaEvent_t wScaleReadyEvent = nullptr;
  if (!wScaleAlreadySwizzled && wsCacheable && !capturing) {
    cachedWScalePtr = allocCachedWScaleSwizzledSlot(wsKey, wScaleBytes, *stream, wScaleReadyEvent);
  }
  auto* wScaleSwizzledPtr = (cachedWScalePtr != nullptr)
                                ? cachedWScalePtr
                                : reinterpret_cast<uint8_t*>(base + kHeaderBytes + xFp4Bytes + xScaleBytes);

  const unsigned int threads = 256;
  const unsigned int maxBlocks = static_cast<unsigned int>(prop.multiProcessorCount) * 16;
  const auto* xPtr = static_cast<const X*>(x->specialBuffer());
  const auto* wScalePtr = static_cast<const ModelOptNvfp4::ScaleStorage*>(scale->specialBuffer());
  const auto* wGlobalScalePtr =
      secondScale != nullptr ? static_cast<const float*>(secondScale->specialBuffer()) : nullptr;

  if (reuseQuantAct) {
    // Reuse amaxBitsPtr, xFp4Ptr, xScaleSwizzledPtr already in the front of slab.ptr;
    // update alphaBetaPtr[0] for this weight's wGlobalScalePtr (also validates wGlobalScalePtr).
    modelOptNvfp4UpdateAlphaKernel<<<1, 1, 0, *stream>>>(amaxBitsPtr, wGlobalScalePtr, alphaBetaPtr);
  } else {
    const uint32_t* quantAmaxPtr = (preAmaxPtr != nullptr) ? preAmaxPtr : amaxBitsPtr;
    uint32_t* amaxCopyOut = (preAmaxPtr != nullptr) ? amaxBitsPtr : nullptr;
    if (preAmaxPtr == nullptr) {
      const LongType totalXVecs = (rows * depth) / 8;
      const LongType amaxNeeded = (totalXVecs + threads - 1) / threads;
      const unsigned int amaxBlocks = amaxNeeded < maxBlocks ? static_cast<unsigned int>(amaxNeeded) : maxBlocks;
      modelOptQuantizeXToNvfp4AmaxKernel<X><<<amaxBlocks, threads, 0, *stream>>>(xPtr, totalXVecs, amaxBitsPtr);
    }

    const LongType numRowTiles = paddedRows >> 7;
    const LongType numKTiles = paddedKBlocks >> 2;
    if ((paddedRows & 127) == 0 && (paddedKBlocks & 3) == 0 && numRowTiles > 0 && numKTiles > 0 &&
        ((reinterpret_cast<uintptr_t>(xScaleSwizzledPtr) & 15u) == 0u)) {
      const unsigned int gx = numKTiles > 65535LL ? 65535u : static_cast<unsigned int>(numKTiles);
      const unsigned int gy = numRowTiles > 65535LL ? 65535u : static_cast<unsigned int>(numRowTiles);
      const dim3 xqGrid(gx, gy, 1u);
      modelOptQuantizeXToNvfp4TiledKernel<X><<<xqGrid, threads, 0, *stream>>>(
          xPtr, quantAmaxPtr, wGlobalScalePtr, xFp4Ptr, xScaleSwizzledPtr, alphaBetaPtr, amaxCopyOut,
          rows, paddedRows, kBlocks, paddedKBlocks);
    } else {
      const LongType totalPaddedXBlocks = paddedRows * paddedKBlocks;
      const LongType xqNeeded = (totalPaddedXBlocks + threads - 1) / threads;
      const unsigned int xqBlocks = xqNeeded < maxBlocks ? static_cast<unsigned int>(xqNeeded) : maxBlocks;
      modelOptQuantizeXToNvfp4BlockKernel<X><<<xqBlocks, threads, 0, *stream>>>(
          xPtr, quantAmaxPtr, wGlobalScalePtr, xFp4Ptr, xScaleSwizzledPtr, alphaBetaPtr, amaxCopyOut,
          rows, paddedRows, kBlocks, paddedKBlocks);
    }
  }

  if (!wScaleAlreadySwizzled) {
    if ((kBlocks & 3) == 0 && (paddedColumns & 127) == 0 &&
        (reinterpret_cast<uintptr_t>(wScalePtr) & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(wScaleSwizzledPtr) & 15u) == 0u) {
      const LongType kTiles = kBlocks >> 2;
      const LongType paddedKTiles = paddedKBlocks >> 2;
      const LongType nTiles = paddedColumns >> 7;
      const LongType ktGroups = (paddedKTiles + 15) >> 4;
      const LongType totalWork = nTiles * ktGroups;
      const unsigned int wsBlocks = totalWork < maxBlocks ? static_cast<unsigned int>(totalWork > 0 ? totalWork : 1)
                                                          : maxBlocks;
      modelOptSwizzleWScale128x4TiledKernel<<<wsBlocks, threads, 0, *stream>>>(
          reinterpret_cast<const uint32_t*>(wScalePtr), reinterpret_cast<uint32_t*>(wScaleSwizzledPtr), columns,
          paddedColumns, kTiles, paddedKTiles);
    } else if ((kBlocks & 3) == 0 && (reinterpret_cast<uintptr_t>(wScalePtr) & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(wScaleSwizzledPtr) & 3u) == 0u) {
      const LongType kTiles = kBlocks >> 2;
      const LongType paddedKTiles = paddedKBlocks >> 2;
      const LongType totalPaddedWTiles = paddedColumns * paddedKTiles;
      const LongType wsNeeded = (totalPaddedWTiles + threads - 1) / threads;
      const unsigned int wsBlocks = wsNeeded < maxBlocks ? static_cast<unsigned int>(wsNeeded) : maxBlocks;
      modelOptSwizzleWScale128x4Vec4Kernel<<<wsBlocks, threads, 0, *stream>>>(
          reinterpret_cast<const uint32_t*>(wScalePtr), reinterpret_cast<uint32_t*>(wScaleSwizzledPtr), columns,
          paddedColumns, kTiles, paddedKTiles);
    } else {
      const LongType totalPaddedWBlocks = paddedColumns * paddedKBlocks;
      const LongType wsNeeded = (totalPaddedWBlocks + threads - 1) / threads;
      const unsigned int wsBlocks = wsNeeded < maxBlocks ? static_cast<unsigned int>(wsNeeded) : maxBlocks;
      modelOptSwizzleWScale128x4Kernel<<<wsBlocks, threads, 0, *stream>>>(
          wScalePtr, wScaleSwizzledPtr, columns, paddedColumns, kBlocks, paddedKBlocks);
    }
    if (wScaleReadyEvent != nullptr) {
      cudaEventRecord(wScaleReadyEvent, *stream);
    }
  }

  const bool ok = MmulHelper::ltMatmulNvfp4(context, xFp4Ptr, w->specialBuffer(), z->specialBuffer(),
                                            xScaleSwizzledPtr, wScaleSwizzledPtr, rows, columns, depth, z->dataType(),
                                            alphaBetaPtr, alphaBetaPtr + 1, ltWorkspacePtr, ltWorkspaceBytes);
  if (ok && actTrackable) {
    recordModelOptSlabActTag(slab.ptr, actTag);
  } else {
    invalidateModelOptSlabActTag(slab.ptr);
  }
  return ok;
}

template <typename Format>
static bool modelOptLinearNvfp4Lt(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                                  NDArray* secondScale, NDArray* z, const cudaDeviceProp& prop, bool capturing) {
  if constexpr (!std::is_same<Format, ModelOptNvfp4>::value) {
    return false;
  } else {
    if (prop.major < 10) return false;
    if (zluda::isZludaRuntimeAvailable()) return false;
    const int mode = modelOptNvfp4PrefillW4a4Mode();
    if (mode == 0) return false;
    const LongType depth = x->sizeAt(-1);
    const LongType rows = depth > 0 ? x->lengthOf() / depth : 0;
    const LongType minRows = mode == 1 ? 16 : 128;
    if (rows < minRows) return false;
    const DataType zType = z->dataType();
    if (zType != DataType::BFLOAT16 && zType != DataType::HALF && zType != DataType::FLOAT32) return false;
    if (x->dataType() == DataType::BFLOAT16) {
      return modelOptLinearNvfp4LtTyped_<bfloat16>(context, x, w, scale, secondScale, z, prop, capturing);
    }
    if (x->dataType() == DataType::HALF) {
      return modelOptLinearNvfp4LtTyped_<float16>(context, x, w, scale, secondScale, z, prop, capturing);
    }
    return false;
  }
}

// ─── Wave 29: Native cuBLASLt FP8 W8A8 (per-token + per-channel OUTER_VEC_32F) prefill ─
// Dynamically quantizes dense BF16/HALF prefill activations X [M, K] per-token to
// CUDA_R_8F_E4M3 in one fused kernel (one 256-thread block per row, hardware
// cvt.rn.satfinite.e4m3x2.f32 on sm_89+) and dispatches one cuBLASLt FP8 Tensor Core
// GEMM using CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F (zero weight-scale copy for
// per-channel FP8-WO; broadcasts per-tensor scalar into scratch when scaleStride == 0).
// All temporaries + up to 32 MiB cuBLASLt workspace reuse the existing capture-safe
// prefill scratch slab (zero extra VRAM). Controlled by ND4J_MODELOPT_FP8_PREFILL_W8A8:
//   unset / auto : enabled on sm_100+ (Blackwell) for prefill rows >= 128
//   "0" / "off"  : disabled (always use exact W8A16 BF16/FP16 path)
//   "1" / "on"   : enabled on sm_89+ for rows >= 16 (allows RTX 4090 / unit testing)
static int modelOptFp8PrefillW8a8Mode() {
  static const int mode = []() -> int {
    const char* env = std::getenv("ND4J_MODELOPT_FP8_PREFILL_W8A8");
    if (env == nullptr || env[0] == '\0') return 2;  // auto: sm_100+ & rows >= 128
    if (env[0] == '0' || env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N' ||
        (env[0] == 'o' && env[1] == 'f')) {
      return 0;
    }
    return 1;  // explicit enable: sm_89+ & rows >= 16
  }();
  return mode;
}

static SD_DEVICE SD_INLINE uint16_t moFloat2ToE4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t packed = 0u;
  asm("{cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;}" : "=h"(packed) : "f"(lo), "f"(hi));
  return packed;
#else
  auto cvt1 = [](float v) -> uint8_t {
    if (!isfinite(v)) return 0u;
    const float a = fabsf(v);
    const uint8_t mag = modelOptEncodeE4m3Pos(a > 448.0f ? 448.0f : a);
    return (mag != 0u && v < 0.0f) ? static_cast<uint8_t>(mag | 0x80u) : mag;
  };
  return static_cast<uint16_t>(cvt1(lo)) | (static_cast<uint16_t>(cvt1(hi)) << 8);
#endif
}

template <typename X>
SD_KERNEL static void modelOptQuantizeXToFp8PerTokenKernel(const X* __restrict__ x,
                                                           const float* __restrict__ wScale, LongType scaleStride,
                                                           LongType columns, float* __restrict__ wScaleBroadcastOut,
                                                           uint8_t* __restrict__ xFp8Out,
                                                           float* __restrict__ xRowScaleOut, LongType rows,
                                                           LongType depth) {
  static_assert(sizeof(X) == 2, "FP8 W8A8 prefill requires 2-byte BF16/HALF activations");
  // Fused on-stream weight-scale validation (and scalar->vector broadcast for per-tensor FP8-WO).
  const LongType globalTid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType globalStride = static_cast<LongType>(gridDim.x) * blockDim.x;
  if (scaleStride == 0) {
    const float s = modelOptScaleChecked(wScale[0]);
    if (wScaleBroadcastOut != nullptr) {
      for (LongType c = globalTid; c < columns; c += globalStride) {
        wScaleBroadcastOut[c] = s;
      }
    }
  } else {
    for (LongType c = globalTid; c < columns; c += globalStride) {
      (void)modelOptScaleChecked(wScale[c * scaleStride]);
    }
  }

  const LongType vecsPerRow = depth / 8;
  const auto* xVec = reinterpret_cast<const uint4*>(x);
  auto* fp8Vec = reinterpret_cast<uint2*>(xFp8Out);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int numWarps = static_cast<int>(blockDim.x + 31) >> 5;
  __shared__ float warpMax[32];
  __shared__ float sInvRowScale;

  for (LongType r = static_cast<LongType>(blockIdx.x); r < rows; r += static_cast<LongType>(gridDim.x)) {
    const LongType rowVecBase = r * vecsPerRow;
    float localMax = 0.0f;
    for (LongType i = tid; i < vecsPerRow; i += static_cast<int>(blockDim.x)) {
      const uint4 raw = xVec[rowVecBase + i];
      alignas(16) X hvals[8];
      *reinterpret_cast<uint4*>(hvals) = raw;
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float a = fabsf(static_cast<float>(hvals[k]));
        if (isfinite(a) && a > localMax) localMax = a;
      }
    }

    const unsigned int mask = 0xFFFFFFFFu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float other = __shfl_down_sync(mask, localMax, offset);
      if (other > localMax) localMax = other;
    }
    if (lane == 0) warpMax[warp] = localMax;
    __syncthreads();
    if (warp == 0) {
      float bMax = lane < numWarps ? warpMax[lane] : 0.0f;
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(mask, bMax, offset);
        if (other > bMax) bMax = other;
      }
      if (lane == 0) {
        const float rowScale = (bMax > 0.0f && isfinite(bMax)) ? (bMax / 448.0f) : 1.0f;
        xRowScaleOut[r] = rowScale;
        sInvRowScale = (bMax > 0.0f && isfinite(bMax)) ? (448.0f / bMax) : 0.0f;
      }
    }
    __syncthreads();

    const float invScale = sInvRowScale;
    for (LongType i = tid; i < vecsPerRow; i += static_cast<int>(blockDim.x)) {
      const uint4 raw = xVec[rowVecBase + i];
      alignas(16) X hvals[8];
      *reinterpret_cast<uint4*>(hvals) = raw;
      const uint16_t p0 = moFloat2ToE4m3x2(static_cast<float>(hvals[0]) * invScale,
                                           static_cast<float>(hvals[1]) * invScale);
      const uint16_t p1 = moFloat2ToE4m3x2(static_cast<float>(hvals[2]) * invScale,
                                           static_cast<float>(hvals[3]) * invScale);
      const uint16_t p2 = moFloat2ToE4m3x2(static_cast<float>(hvals[4]) * invScale,
                                           static_cast<float>(hvals[5]) * invScale);
      const uint16_t p3 = moFloat2ToE4m3x2(static_cast<float>(hvals[6]) * invScale,
                                           static_cast<float>(hvals[7]) * invScale);
      fp8Vec[rowVecBase + i] = make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                                          static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
    }
    __syncthreads();
  }
}

template <typename Z>
SD_KERNEL static void modelOptApplyOuterScaleKernel(const float* __restrict__ fp32Strip,
                                                    const float* __restrict__ xRowScale,
                                                    const float* __restrict__ wColScale, Z* __restrict__ zOut,
                                                    LongType outLd, LongType colStart, LongType rows,
                                                    LongType stripCols) {
  const LongType totalVec4 = (rows * stripCols) / 4;
  const LongType vec4PerRow = stripCols / 4;
  const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
  const auto* inVec = reinterpret_cast<const float4*>(fp32Strip);
  for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; idx < totalVec4; idx += stride) {
    const LongType r = idx / vec4PerRow;
    const LongType c4 = (idx % vec4PerRow) * 4;
    const float xs = xRowScale[r];
    const float4 v = inVec[idx];
    const float4 ws = *reinterpret_cast<const float4*>(wColScale + colStart + c4);
    const LongType outOff = r * outLd + colStart + c4;
    if constexpr (sizeof(Z) == 2) {
      alignas(8) Z out4[4];
      out4[0] = static_cast<Z>(v.x * xs * ws.x);
      out4[1] = static_cast<Z>(v.y * xs * ws.y);
      out4[2] = static_cast<Z>(v.z * xs * ws.z);
      out4[3] = static_cast<Z>(v.w * xs * ws.w);
      *reinterpret_cast<uint2*>(zOut + outOff) = *reinterpret_cast<const uint2*>(out4);
    } else {
      const float4 out4 = make_float4(v.x * xs * ws.x, v.y * xs * ws.y, v.z * xs * ws.z, v.w * xs * ws.w);
      *reinterpret_cast<float4*>(zOut + outOff) = out4;
    }
  }
}

template <typename X>
static bool modelOptLinearFp8W8a8LtTyped_(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale, NDArray* z,
                                          const cudaDeviceProp& prop, bool capturing) {
  const LongType depth = x->sizeAt(-1);
  const LongType rows = x->lengthOf() / depth;
  const LongType columns = w->sizeAt(0);
  if (rows <= 0 || columns <= 0 || depth <= 0) return false;
  if ((depth % kModelOptLtAlignment) != 0 || (columns % kModelOptLtAlignment) != 0) return false;
  if ((columns * static_cast<LongType>(z->sizeOfT())) % kModelOptLtAlignment != 0) return false;
  if (!shape::isDenseRowMajor(x->shapeInfo()) || !shape::isDenseRowMajor(w->shapeInfo()) ||
      !shape::isDenseRowMajor(z->shapeInfo())) {
    return false;
  }
  if (scale->ordering() != 'c' || scale->ews() != 1) return false;
  if (reinterpret_cast<uintptr_t>(x->specialBuffer()) % kModelOptLtAlignment != 0 ||
      reinterpret_cast<uintptr_t>(w->specialBuffer()) % kModelOptLtAlignment != 0 ||
      reinterpret_cast<uintptr_t>(z->specialBuffer()) % kModelOptLtAlignment != 0) {
    return false;
  }
  const LongType scaleStride = modelOptFp8ScaleChannelStride(scale->shapeInfo());
  if (scaleStride != 0 && scaleStride != 1) return false;
  if (scaleStride == 1 && (reinterpret_cast<uintptr_t>(scale->specialBuffer()) % kModelOptLtAlignment) != 0) {
    return false;
  }

  auto* stream = context->getCudaStream();
  const ModelOptPrefillScratch slab = acquireModelOptPrefillScratch(*stream, prop, capturing);
  if (slab.ptr == nullptr || slab.bytes <= 4096) return false;
  invalidateModelOptSlabActTag(slab.ptr);

  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
  const size_t xFp8Bytes = align256(static_cast<size_t>(rows) * static_cast<size_t>(depth));
  const size_t xRowScaleBytes = align256(static_cast<size_t>(rows) * sizeof(float));
  const size_t wScaleBroadcastBytes =
      scaleStride == 0 ? align256(static_cast<size_t>(columns) * sizeof(float)) : 0ULL;
  constexpr size_t kMinLtWsBytes = 4ULL * 1024ULL * 1024ULL;
  constexpr size_t kMaxLtWsBytes = 32ULL * 1024ULL * 1024ULL;
  const size_t usableBytes = slab.bytes - 256ULL;
  const size_t dataBytes = xFp8Bytes + xRowScaleBytes + wScaleBroadcastBytes;
  if (dataBytes + kMinLtWsBytes > usableBytes) return false;
  const size_t availWsBytes = (usableBytes - dataBytes) & ~static_cast<size_t>(255);
  const size_t ltWorkspaceBytes = availWsBytes < kMaxLtWsBytes ? availWsBytes : kMaxLtWsBytes;

  auto* base = static_cast<char*>(slab.ptr);
  auto* xFp8Ptr = reinterpret_cast<uint8_t*>(base);
  auto* xRowScalePtr = reinterpret_cast<float*>(base + xFp8Bytes);
  auto* wScaleBroadcastPtr =
      scaleStride == 0 ? reinterpret_cast<float*>(base + xFp8Bytes + xRowScaleBytes) : nullptr;
  void* ltWorkspacePtr = base + dataBytes;

  const auto* wScaleSrcPtr = static_cast<const float*>(scale->specialBuffer());
  const float* wColScalePtr = scaleStride == 0 ? wScaleBroadcastPtr : wScaleSrcPtr;
  const unsigned int threads = 256;
  const unsigned int blocks = rows < 4096 ? static_cast<unsigned int>(rows) : 4096u;
  modelOptQuantizeXToFp8PerTokenKernel<X><<<blocks, threads, 0, *stream>>>(
      static_cast<const X*>(x->specialBuffer()), wScaleSrcPtr, scaleStride, columns, wScaleBroadcastPtr, xFp8Ptr,
      xRowScalePtr, rows, depth);

  // Tier 1 (Blackwell sm_100+): zero-epilogue OUTER_VEC_32F directly into z.
  if (prop.major >= 10 &&
      MmulHelper::ltMatmulFp8OuterVec(context, xFp8Ptr, w->specialBuffer(), z->specialBuffer(), xRowScalePtr,
                                      wColScalePtr, rows, columns, depth, z->dataType(), ltWorkspacePtr,
                                      ltWorkspaceBytes)) {
    return true;
  }

  // Tier 2 (Universal sm_89+ fallback): standard FP8xFP8 -> FP32 cuBLASLt strip GEMM +
  // coalesced outer-scale epilogue (xRowScale[r] * wColScale[c] -> z).
  const size_t wsForTier2 = std::min(static_cast<size_t>(16ULL * 1024ULL * 1024ULL), ltWorkspaceBytes);
  if (dataBytes + wsForTier2 + 4096ULL > usableBytes) return false;
  const size_t fp32RegionBytes = (usableBytes - dataBytes - wsForTier2) & ~static_cast<size_t>(255);
  const size_t bytesPerCol = static_cast<size_t>(rows) * sizeof(float);
  LongType maxStripCols = static_cast<LongType>(fp32RegionBytes / bytesPerCol);
  maxStripCols = (maxStripCols / kModelOptLtAlignment) * kModelOptLtAlignment;
  if (maxStripCols < kModelOptLtAlignment) return false;
  if (maxStripCols > columns) maxStripCols = columns;

  auto* fp32StripPtr = reinterpret_cast<float*>(base + dataBytes + wsForTier2);
  const auto* wBase = static_cast<const uint8_t*>(w->specialBuffer());
  const unsigned int maxEpiBlocks = static_cast<unsigned int>(prop.multiProcessorCount) * 8;

  for (LongType colStart = 0; colStart < columns; colStart += maxStripCols) {
    const LongType stripCols = std::min(maxStripCols, columns - colStart);
    const void* wStripPtr = wBase + static_cast<size_t>(colStart) * static_cast<size_t>(depth);
    if (!MmulHelper::ltMatmulFp8RawFp32(context, xFp8Ptr, wStripPtr, fp32StripPtr, rows, stripCols, depth,
                                        ltWorkspacePtr, wsForTier2)) {
      if (colStart == 0) return false;
      THROW_EXCEPTION("ModelOpt FP8-WO W8A8 Tier-2 cuBLASLt failed mid-strip");
    }
    const LongType totalVec4 = (rows * stripCols) / 4;
    const LongType neededBlocks = (totalVec4 + threads - 1) / threads;
    const unsigned int epiBlocks =
        neededBlocks < maxEpiBlocks ? static_cast<unsigned int>(neededBlocks) : maxEpiBlocks;
    if (z->dataType() == DataType::BFLOAT16) {
      modelOptApplyOuterScaleKernel<bfloat16><<<epiBlocks, threads, 0, *stream>>>(
          fp32StripPtr, xRowScalePtr, wColScalePtr, static_cast<bfloat16*>(z->specialBuffer()), columns, colStart,
          rows, stripCols);
    } else if (z->dataType() == DataType::HALF) {
      modelOptApplyOuterScaleKernel<float16><<<epiBlocks, threads, 0, *stream>>>(
          fp32StripPtr, xRowScalePtr, wColScalePtr, static_cast<float16*>(z->specialBuffer()), columns, colStart,
          rows, stripCols);
    } else if (z->dataType() == DataType::FLOAT32) {
      modelOptApplyOuterScaleKernel<float><<<epiBlocks, threads, 0, *stream>>>(
          fp32StripPtr, xRowScalePtr, wColScalePtr, static_cast<float*>(z->specialBuffer()), columns, colStart, rows,
          stripCols);
    } else {
      return false;
    }
  }
  return true;
}

template <typename Format>
static bool modelOptLinearFp8W8a8Lt(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale, NDArray* z,
                                    const cudaDeviceProp& prop, bool capturing) {
  if constexpr (!std::is_same<Format, ModelOptFp8WeightOnly>::value) {
    return false;
  } else {
    if (zluda::isZludaRuntimeAvailable()) return false;
    const int mode = modelOptFp8PrefillW8a8Mode();
    if (mode == 0) return false;
    if (mode == 2 && prop.major < 10) return false;
    if (mode == 1 && (prop.major < 8 || (prop.major == 8 && prop.minor < 9))) return false;
    const LongType depth = x->sizeAt(-1);
    const LongType rows = depth > 0 ? x->lengthOf() / depth : 0;
    const LongType minRows = mode == 1 ? 16 : 128;
    if (rows < minRows) return false;
    const DataType zType = z->dataType();
    if (zType != DataType::BFLOAT16 && zType != DataType::HALF && zType != DataType::FLOAT32) return false;
    if (x->dataType() == DataType::BFLOAT16) {
      return modelOptLinearFp8W8a8LtTyped_<bfloat16>(context, x, w, scale, z, prop, capturing);
    }
    if (x->dataType() == DataType::HALF) {
      return modelOptLinearFp8W8a8LtTyped_<float16>(context, x, w, scale, z, prop, capturing);
    }
    return false;
  }
}

// The tensor-core routes each format tries ahead of the native kernels.
template <typename Format>
struct ModelOptTensorCores;

template <>
struct ModelOptTensorCores<ModelOptNvfp4> {
  static constexpr WeightOnlyFormat kWeightOnly = WeightOnlyFormat::MODELOPT_NVFP4;
  // Small row counts (<= 32: decode, MTP verification, short prompts) stream weights
  // through the weight-only MMA; prefill row counts (> 32) dequantize column strips
  // into a fixed 32 MiB slab and run cuBLASLt BF16/FP16 Tensor Core GEMM (falling back
  // to WeightOnlyGemm when ineligible, e.g. FP32 activations or unaligned shapes).
  static constexpr LongType kWeightOnlyRows = 32;
  static constexpr bool kScaledGemm = false;
  static constexpr bool kDequantLtPrefill = true;
};

template <>
struct ModelOptTensorCores<ModelOptFp8> {
  static constexpr WeightOnlyFormat kWeightOnly = WeightOnlyFormat::MODELOPT_FP8;
  // Decode-class row counts (cuBLASLt's decode class, MmulHelper) stream the
  // weights once through the weight-only MMA, which quantizes the activations
  // in registers and accumulates every row count in one fixed order. Longer
  // row counts quantize once and take one cuBLASLt scaled GEMM, whose FP8
  // tensor cores reuse each weight tile across the rows.
  static constexpr LongType kWeightOnlyRows = 16;
  static constexpr bool kScaledGemm = true;
  static constexpr bool kDequantLtPrefill = false;
};

template <>
struct ModelOptTensorCores<ModelOptFp8WeightOnly> {
  static constexpr WeightOnlyFormat kWeightOnly = WeightOnlyFormat::MODELOPT_FP8_WEIGHT_ONLY;
  // Small row counts (<= 32) use weight-only MMA; prefill row counts (> 32) dequantize
  // unscaled E4M3 strips (bit-exact in HALF/BF16), run cuBLASLt Tensor Core GEMM into
  // FP32, and apply per-tensor/per-channel FP32 scaling in full precision before output cast.
  static constexpr LongType kWeightOnlyRows = 32;
  static constexpr bool kScaledGemm = false;
  static constexpr bool kDequantLtPrefill = true;
};

template <typename Format>
void modelOptLinear(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale, NDArray* secondScale,
                    NDArray* z) {
  using Route = ModelOptTensorCores<Format>;
  auto* stream = context->getCudaStream();
  const bool capturing = DebugHelper::streamIsBeingCaptured(stream);
  if (!capturing) validateHostCurrentScales<Format>(scale, secondScale);
  const cudaDeviceProp& prop = modelOptDeviceProps(context);
  const bool tiled = modelOptTiledEligible(x, w, scale, z);
  const dim3 dims = modelOptLaunchDims(tiled ? "modelopt_linear_tiled" : "modelopt_linear", prop);
  if (tiled && dims.y % sd::device::WARP_SIZE != 0)
    throw std::invalid_argument("ModelOpt linear: tiled block size must be a warp multiple");

  if (z->isEmpty()) {
    // At least one thread must validate the scalar even if the scale tensor is
    // empty. This is validation work, not an empty-output compute launch.
    if constexpr (Format::kHasSecondScale) {
      NDArray::prepareSpecialUse({}, {scale, secondScale});
    } else {
      NDArray::prepareSpecialUse({}, {scale});
    }
    const LongType count = scale->lengthOf();
    const LongType needed = count == 0 ? 1 : (count - 1) / dims.y + 1;
    const unsigned int blocks = needed < dims.x ? static_cast<unsigned int>(needed) : dims.x;
    modelOptValidateScalesKernel<Format><<<blocks, dims.y, 0, *stream>>>(
        scale->isEmpty() ? nullptr : static_cast<const typename Format::ScaleStorage*>(scale->specialBuffer()),
        secondScale != nullptr ? static_cast<const typename Format::Scale*>(secondScale->specialBuffer()) : nullptr,
        scale->specialShapeInfo(), count);
    if constexpr (Format::kHasSecondScale) {
      NDArray::registerSpecialUse({}, {scale, secondScale});
    } else {
      NDArray::registerSpecialUse({}, {scale});
    }
    if (!capturing) DebugHelper::checkGlobalErrorCode("ModelOpt linear launch failed");
    return;
  }

  const DataType xType = x->dataType();
  const DataType zType = z->dataType();
  if (!modelOptActivationTypeAdmitted(xType) || !modelOptActivationTypeAdmitted(zType))
    throw std::invalid_argument("ModelOpt linear: unsupported activation or output dtype");
  if constexpr (Format::kHasSecondScale) {
    NDArray::prepareSpecialUse({z}, {x, w, scale, secondScale});
  } else {
    NDArray::prepareSpecialUse({z}, {x, w, scale});
  }
  const LongType depth = x->sizeAt(-1);
  const LongType rows = depth > 0 ? x->lengthOf() / depth : 0;
  const bool allowTensorCores = !BlasHelper::delegationOff();
  bool nvfp4Lt = false;
  bool fp8W8a8Lt = false;
  bool fusedPrefill = false;
  bool dequantLt = false;
  if constexpr (Route::kDequantLtPrefill) {
    if (allowTensorCores && rows > Route::kWeightOnlyRows) {
      nvfp4Lt = modelOptLinearNvfp4Lt<Format>(context, x, w, scale, secondScale, z, prop, capturing);
      if (!nvfp4Lt) {
        fp8W8a8Lt = modelOptLinearFp8W8a8Lt<Format>(context, x, w, scale, z, prop, capturing);
      }
      if (!nvfp4Lt && !fp8W8a8Lt) {
        fusedPrefill = modelOptLinearFusedPrefill<Format>(context, x, w, scale, secondScale, z, prop);
      }
      if (!nvfp4Lt && !fp8W8a8Lt && !fusedPrefill) {
        dequantLt = modelOptLinearDequantLt<Format>(context, x, w, scale, secondScale, z, prop, capturing);
      }
    }
  }
  const bool weightOnly = !nvfp4Lt && !fp8W8a8Lt && !fusedPrefill && !dequantLt && allowTensorCores &&
                          (Route::kDequantLtPrefill || rows <= Route::kWeightOnlyRows) &&
                          WeightOnlyGemm::isAdmitted(Route::kWeightOnly, x, w, scale, z);
  bool scaledGemm = false;
  if constexpr (Route::kScaledGemm) {
    if (allowTensorCores && !weightOnly) {
      const bool eligible = modelOptLtEligible<Format>(x, w, z);
      scaledGemm = eligible && modelOptLinearLt<Format>(context, x, w, scale, secondScale, z, prop, capturing);
      if (!scaledGemm) {
        const LongType depthBytes = depth * static_cast<LongType>(sizeof(typename Format::Activation));
        DSP_DIAG(FALLBACK,
                 "ModelOpt %s linear not on cuBLASLt: rows=%lld columns=%lld depth=%lld eligible=%d "
                 "(x=%s depthBytes%%16=%lld zRowBytes%%16=%lld wDense=%d zDense=%d wAlign16=%d zAlign16=%d)",
                 Format::kName, static_cast<long long>(rows), static_cast<long long>(w->sizeAt(0)),
                 static_cast<long long>(depth), eligible ? 1 : 0, DataTypeUtils::asString(x->dataType()).c_str(),
                 static_cast<long long>(depthBytes % kModelOptLtAlignment),
                 static_cast<long long>((w->sizeAt(0) * static_cast<LongType>(z->sizeOfT())) % kModelOptLtAlignment),
                 shape::isDenseRowMajor(w->shapeInfo()) ? 1 : 0, shape::isDenseRowMajor(z->shapeInfo()) ? 1 : 0,
                 (DSP_BUF(w) != nullptr && reinterpret_cast<uintptr_t>(DSP_BUF(w)) % kModelOptLtAlignment == 0) ? 1 : 0,
                 (DSP_BUF(z) != nullptr && reinterpret_cast<uintptr_t>(DSP_BUF(z)) % kModelOptLtAlignment == 0) ? 1 : 0);
      }
    }
  }
  DSP_DIAG(BACKEND, "ModelOpt %s linear path=%s rows=%lld columns=%lld depth=%lld", Format::kName,
           nvfp4Lt ? "nvfp4-cublaslt"
                   : fp8W8a8Lt ? "fp8-w8a8-cublaslt"
                               : fusedPrefill ? "fused-prefill-mma"
                                              : dequantLt ? "dequant-cublaslt"
                                                          : weightOnly ? "weight-only-mma"
                                                                       : scaledGemm ? "cublaslt" : tiled ? "tiled" : "general",
           static_cast<long long>(rows), static_cast<long long>(w->sizeAt(0)), static_cast<long long>(depth));
  if (nvfp4Lt || fp8W8a8Lt || fusedPrefill || dequantLt) {
    // Already launched via native NVFP4/FP8-W8A8 cuBLASLt, fused prefill MMA, or dequant-cublaslt above.
  } else if (weightOnly) {
    WeightOnlyGemm::run(context, Route::kWeightOnly, x, w, scale, secondScale, z);
  } else if (!scaledGemm) {
    const bool sameType = zType == xType;
    if (xType == DataType::FLOAT8) {
      modelOptLinearFp8Activation_<float8_e4m3>(Format{}, context, x, w, scale, secondScale, z, dims, tiled);
    } else if (xType == DataType::FLOAT8_E5M2) {
      modelOptLinearFp8Activation_<float8_e5m2>(Format{}, context, x, w, scale, secondScale, z, dims, tiled);
    } else if (tiled && sameType) {
      BUILD_SINGLE_SELECTOR_TWICE(xType, modelOptLinearTiled_, (Format{}, context, x, w, scale, secondScale, z, dims),
                                  SD_NUMERIC_TYPES);
    } else if (tiled && zType == DataType::FLOAT32) {
      BUILD_SINGLE_SELECTOR(xType, modelOptLinearTiledFloatOut_, (Format{}, context, x, w, scale, secondScale, z, dims),
                            SD_NUMERIC_TYPES);
    } else if (tiled) {
      BUILD_SINGLE_SELECTOR(xType, modelOptLinearTiledAnyOut_, (Format{}, context, x, w, scale, secondScale, z, dims),
                            SD_NUMERIC_TYPES);
    } else if (sameType) {
      BUILD_SINGLE_SELECTOR_TWICE(xType, modelOptLinear_, (Format{}, context, x, w, scale, secondScale, z, dims),
                                  SD_NUMERIC_TYPES);
    } else if (zType == DataType::FLOAT32) {
      BUILD_SINGLE_SELECTOR(xType, modelOptLinearFloatOut_, (Format{}, context, x, w, scale, secondScale, z, dims),
                            SD_NUMERIC_TYPES);
    } else {
      BUILD_SINGLE_SELECTOR(xType, modelOptLinearAnyOut_, (Format{}, context, x, w, scale, secondScale, z, dims),
                            SD_NUMERIC_TYPES);
    }
  }
  if constexpr (Format::kHasSecondScale) {
    NDArray::registerSpecialUse({z}, {x, w, scale, secondScale});
  } else {
    NDArray::registerSpecialUse({z}, {x, w, scale});
  }
  if (!capturing) DebugHelper::checkGlobalErrorCode("ModelOpt linear launch failed");
}

template void modelOptLinear<ModelOptNvfp4>(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                                            NDArray* secondScale, NDArray* z);
template void modelOptLinear<ModelOptFp8>(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                                          NDArray* secondScale, NDArray* z);
template void modelOptLinear<ModelOptFp8WeightOnly>(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                                                    NDArray* secondScale, NDArray* z);

// ─── Wave 25B: CUDA GPU modelopt_fp8_to_nvfp4 (2-pass coalesced quantizer) ──
//
// Pass 1: Scans FP8 E4M3FN [N, K] via uint4 (16B) coalesced loads, validates scales and NaN,
//         reduces global amax via atomicMax on positive IEEE-754 float bits.
// Pass 2: One thread per 16-element block (uint4 load -> uint2 store + 1-byte E4M3 blockScale),
//         bit-identical to MtpDraftLmHeadQuantizer (including -0.0f/0x80 and tiny negative 0x81).

static constexpr uint32_t kMoQuantErrScale = 1u;
static constexpr uint32_t kMoQuantErrNan = 2u;

static SD_DEVICE SD_INLINE uint8_t moMaxMagInU32(uint32_t w) {
  const uint8_t m0 = static_cast<uint8_t>(w & 0x7Fu);
  const uint8_t m1 = static_cast<uint8_t>((w >> 8) & 0x7Fu);
  const uint8_t m2 = static_cast<uint8_t>((w >> 16) & 0x7Fu);
  const uint8_t m3 = static_cast<uint8_t>((w >> 24) & 0x7Fu);
  const uint8_t a = m0 > m1 ? m0 : m1;
  const uint8_t b = m2 > m3 ? m2 : m3;
  return a > b ? a : b;
}

static SD_DEVICE SD_INLINE uint32_t moPack4FromU32(uint32_t w, float rowScale, float denom) {
  uint32_t out = 0u;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint8_t raw = static_cast<uint8_t>((w >> (i * 8)) & 0xFFu);
    const uint8_t mc = raw & 0x7Fu;
    uint8_t mag;
    if (denom == 0.0f) {
      mag = mc == 0u ? 0u : 7u;
    } else {
      const float q = __fdiv_rn(modelOptDecodeE4m3Pos(mc) * rowScale, denom);
      mag = modelOptEncodeE2m1Pos(q);
    }
    const uint8_t neg = (mc != 0u && (raw & 0x80u) != 0u) ? 8u : 0u;
    out |= static_cast<uint32_t>(mag | neg) << (i * 4);
  }
  return out;
}

// Pass 1 (dense C-order, 16-byte aligned W): one thread per 16-element block with uint4 loads.
SD_KERNEL static void modelOptFp8AmaxDenseKernel(const uint8_t* __restrict__ w, const float* __restrict__ scale,
                                                 LongType scaleStride, LongType rows, LongType blocksPerRow,
                                                 uint32_t* __restrict__ amaxBitsOut, uint32_t* __restrict__ errOut) {
  const LongType totalBlocks = rows * blocksPerRow;
  const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
  const auto* wVec = reinterpret_cast<const uint4*>(w);

  // Validate all scales cleanly across the grid.
  const LongType scaleCount = scaleStride == 0 ? 1 : rows;
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < scaleCount; i += stride) {
    if (!modelOptValidScale<float>(scale[i * scaleStride])) {
      atomicOr(errOut, kMoQuantErrScale);
    }
  }

  float localMax = 0.0f;
  uint32_t localNan = 0u;
  for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; idx < totalBlocks; idx += stride) {
    const uint4 v = wVec[idx];
    uint8_t mx = moMaxMagInU32(v.x);
    const uint8_t m1 = moMaxMagInU32(v.y);
    const uint8_t m2 = moMaxMagInU32(v.z);
    const uint8_t m3 = moMaxMagInU32(v.w);
    if (m1 > mx) mx = m1;
    if (m2 > mx) mx = m2;
    if (m3 > mx) mx = m3;
    if (mx == 0x7Fu) {
      localNan = 1u;
    } else if (mx > 0u) {
      const LongType row = idx / blocksPerRow;
      const float s = scale[row * scaleStride];
      if (modelOptValidScale<float>(s)) {
        const float val = modelOptDecodeE4m3Pos(mx) * s;
        if (val > localMax) localMax = val;
      }
    }
  }
  if (localNan) atomicOr(errOut, kMoQuantErrNan);

  // Warp + block reduction on localMax (non-negative finite floats).
  const unsigned int mask = 0xFFFFFFFFu;
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_down_sync(mask, localMax, offset);
    if (other > localMax) localMax = other;
  }
  __shared__ float warpMax[32];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int numWarps = static_cast<int>(blockDim.x + 31) >> 5;
  if (lane == 0) warpMax[warp] = localMax;
  __syncthreads();
  if (warp == 0) {
    float bMax = lane < numWarps ? warpMax[lane] : 0.0f;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float other = __shfl_down_sync(mask, bMax, offset);
      if (other > bMax) bMax = other;
    }
    if (lane == 0 && bMax > 0.0f) {
      atomicMax(amaxBitsOut, __float_as_uint(bMax));
    }
  }
}

// Pass 1 (general strided view fallback).
SD_KERNEL static void modelOptFp8AmaxGeneralKernel(const uint8_t* __restrict__ w, LongType wS0, LongType wS1,
                                                   const float* __restrict__ scale, LongType scaleStride,
                                                   LongType rows, LongType cols, uint32_t* __restrict__ amaxBitsOut,
                                                   uint32_t* __restrict__ errOut) {
  const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
  const LongType scaleCount = scaleStride == 0 ? 1 : rows;
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < scaleCount; i += stride) {
    if (!modelOptValidScale<float>(scale[i * scaleStride])) atomicOr(errOut, kMoQuantErrScale);
  }
  float localMax = 0.0f;
  uint32_t localNan = 0u;
  for (LongType r = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; r < rows; r += stride) {
    uint8_t mx = 0u;
    const LongType rowOff = r * wS0;
    for (LongType c = 0; c < cols; ++c) {
      const uint8_t mc = w[rowOff + c * wS1] & 0x7Fu;
      if (mc > mx) mx = mc;
    }
    if (mx == 0x7Fu) {
      localNan = 1u;
    } else if (mx > 0u) {
      const float s = scale[r * scaleStride];
      if (modelOptValidScale<float>(s)) {
        const float val = modelOptDecodeE4m3Pos(mx) * s;
        if (val > localMax) localMax = val;
      }
    }
  }
  if (localNan) atomicOr(errOut, kMoQuantErrNan);
  if (localMax > 0.0f) atomicMax(amaxBitsOut, __float_as_uint(localMax));
}

// Pass 2 (dense C-order, 16B aligned W, 8B aligned packed): one thread per 16-element block.
SD_KERNEL static void modelOptFp8ToNvfp4DenseKernel(const uint8_t* __restrict__ w, const float* __restrict__ scale,
                                                    LongType scaleStride, uint8_t* __restrict__ packed,
                                                    uint8_t* __restrict__ blockScales, float globalScale,
                                                    LongType rows, LongType blocksPerRow) {
  const LongType totalBlocks = rows * blocksPerRow;
  const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
  const float blockDenom = 6.0f * globalScale;
  const auto* wVec = reinterpret_cast<const uint4*>(w);
  auto* pVec = reinterpret_cast<uint2*>(packed);

  for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; idx < totalBlocks; idx += stride) {
    const LongType row = idx / blocksPerRow;
    const float rowScale = scale[row * scaleStride];
    const uint4 v = wVec[idx];
    uint8_t mx = moMaxMagInU32(v.x);
    const uint8_t m1 = moMaxMagInU32(v.y);
    const uint8_t m2 = moMaxMagInU32(v.z);
    const uint8_t m3 = moMaxMagInU32(v.w);
    if (m1 > mx) mx = m1;
    if (m2 > mx) mx = m2;
    if (m3 > mx) mx = m3;

    float bs = __fdiv_rn(modelOptDecodeE4m3Pos(mx) * rowScale, blockDenom);
    if (bs == 0.0f) bs = 1.0f;
    const uint8_t scaleCode = modelOptEncodeE4m3Pos(bs);
    blockScales[idx] = scaleCode;

    const float denom = modelOptDecodeE4m3Pos(scaleCode) * globalScale;
    const uint32_t q0 = moPack4FromU32(v.x, rowScale, denom);
    const uint32_t q1 = moPack4FromU32(v.y, rowScale, denom);
    const uint32_t q2 = moPack4FromU32(v.z, rowScale, denom);
    const uint32_t q3 = moPack4FromU32(v.w, rowScale, denom);
    pVec[idx] = make_uint2(q0 | (q1 << 16), q2 | (q3 << 16));
  }
}

// Pass 2 (general strided view fallback).
SD_KERNEL static void modelOptFp8ToNvfp4GeneralKernel(const uint8_t* __restrict__ w, LongType wS0, LongType wS1,
                                                      const float* __restrict__ scale, LongType scaleStride,
                                                      uint8_t* __restrict__ packed, LongType pS0, LongType pS1,
                                                      uint8_t* __restrict__ blockScales, LongType bsS0, LongType bsS1,
                                                      float globalScale, LongType rows, LongType blocksPerRow) {
  const LongType totalBlocks = rows * blocksPerRow;
  const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
  const float blockDenom = 6.0f * globalScale;
  for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; idx < totalBlocks; idx += stride) {
    const LongType r = idx / blocksPerRow;
    const LongType b = idx % blocksPerRow;
    const float rowScale = scale[r * scaleStride];
    const LongType wRowOff = r * wS0;
    uint8_t blkBytes[16];
    uint8_t mx = 0u;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const uint8_t raw = w[wRowOff + (b * 16 + i) * wS1];
      blkBytes[i] = raw;
      const uint8_t mc = raw & 0x7Fu;
      if (mc > mx) mx = mc;
    }
    float bs = __fdiv_rn(modelOptDecodeE4m3Pos(mx) * rowScale, blockDenom);
    if (bs == 0.0f) bs = 1.0f;
    const uint8_t scaleCode = modelOptEncodeE4m3Pos(bs);
    blockScales[r * bsS0 + b * bsS1] = scaleCode;
    const float denom = modelOptDecodeE4m3Pos(scaleCode) * globalScale;
    const LongType pRowOff = r * pS0;
    #pragma unroll
    for (int i = 0; i < 16; i += 2) {
      const uint8_t raw0 = blkBytes[i];
      const uint8_t raw1 = blkBytes[i + 1];
      const uint8_t mc0 = raw0 & 0x7Fu;
      const uint8_t mc1 = raw1 & 0x7Fu;
      const uint8_t mag0 = denom == 0.0f
                               ? (mc0 == 0u ? 0u : 7u)
                               : modelOptEncodeE2m1Pos(__fdiv_rn(modelOptDecodeE4m3Pos(mc0) * rowScale, denom));
      const uint8_t mag1 = denom == 0.0f
                               ? (mc1 == 0u ? 0u : 7u)
                               : modelOptEncodeE2m1Pos(__fdiv_rn(modelOptDecodeE4m3Pos(mc1) * rowScale, denom));
      const uint8_t c0 = mag0 | ((mc0 != 0u && (raw0 & 0x80u) != 0u) ? 8u : 0u);
      const uint8_t c1 = mag1 | ((mc1 != 0u && (raw1 & 0x80u) != 0u) ? 8u : 0u);
      packed[pRowOff + (b * 8 + (i >> 1)) * pS1] = static_cast<uint8_t>(c0 | (c1 << 4));
    }
  }
}

void modelOptFp8ToNvfp4(LaunchContext* context, NDArray* fp8Weight, NDArray* weightScale, NDArray* packed,
                        NDArray* blockScales, NDArray* globalScale) {
  auto* stream = context->getCudaStream();
  const cudaDeviceProp& prop = modelOptDeviceProps(context);
  const dim3 dims = modelOptLaunchDims("modelopt_fp8_to_nvfp4", prop);
  const LongType rows = fp8Weight->sizeAt(0);
  const LongType cols = fp8Weight->sizeAt(1);
  const LongType blocksPerRow = cols / ModelOptNvfp4::kBlockLength;
  const LongType totalBlocks = rows * blocksPerRow;
  const LongType scaleStride = modelOptFp8ScaleChannelStride(weightScale->shapeInfo());

  NDArray::prepareSpecialUse({packed, blockScales, globalScale}, {fp8Weight, weightScale});

  const auto* wPtr = reinterpret_cast<const uint8_t*>(fp8Weight->specialBuffer());
  const auto* sPtr = static_cast<const float*>(weightScale->specialBuffer());
  auto* pPtr = reinterpret_cast<uint8_t*>(packed->specialBuffer());
  auto* bsPtr = reinterpret_cast<uint8_t*>(blockScales->specialBuffer());

  const bool denseFast = shape::isDenseRowMajor(fp8Weight->shapeInfo()) &&
                         shape::isDenseRowMajor(packed->shapeInfo()) &&
                         shape::isDenseRowMajor(blockScales->shapeInfo()) &&
                         (reinterpret_cast<uintptr_t>(wPtr) % alignof(uint4) == 0) &&
                         (reinterpret_cast<uintptr_t>(pPtr) % alignof(uint2) == 0);

  PointersManager pm(context, "modelOptFp8ToNvfp4");
  uint32_t* devState = static_cast<uint32_t*>(pm.allocateDevMem(2 * sizeof(uint32_t)));
  if (cudaMemsetAsync(devState, 0, 2 * sizeof(uint32_t), *stream) != cudaSuccess) {
    THROW_EXCEPTION("modelopt_fp8_to_nvfp4: failed to zero reduction state");
  }

  const LongType neededBlocks = (totalBlocks + dims.y - 1) / dims.y;
  const unsigned int launchBlocks =
      neededBlocks < static_cast<LongType>(dims.x) ? static_cast<unsigned int>(neededBlocks) : dims.x;

  if (denseFast) {
    modelOptFp8AmaxDenseKernel<<<launchBlocks, dims.y, 0, *stream>>>(
        wPtr, sPtr, scaleStride, rows, blocksPerRow, devState, devState + 1);
  } else {
    const auto* wStrides = fp8Weight->stridesOf();
    const LongType neededRowBlocks = (rows + dims.y - 1) / dims.y;
    const unsigned int rowLaunchBlocks =
        neededRowBlocks < static_cast<LongType>(dims.x) ? static_cast<unsigned int>(neededRowBlocks) : dims.x;
    modelOptFp8AmaxGeneralKernel<<<rowLaunchBlocks, dims.y, 0, *stream>>>(
        wPtr, wStrides[0], wStrides[1], sPtr, scaleStride, rows, cols, devState, devState + 1);
  }

  uint32_t hostState[2] = {0u, 0u};
  if (cudaMemcpyAsync(hostState, devState, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, *stream) != cudaSuccess ||
      cudaStreamSynchronize(*stream) != cudaSuccess) {
    THROW_EXCEPTION("modelopt_fp8_to_nvfp4: failed to read back amax reduction state");
  }
  if (hostState[1] & kMoQuantErrScale) {
    throw std::invalid_argument("modelopt_fp8_to_nvfp4: non-positive or non-finite FP8 weight scale");
  }
  if (hostState[1] & kMoQuantErrNan) {
    throw std::invalid_argument("modelopt_fp8_to_nvfp4: FP8 weight contains NaN");
  }
  float amax = 0.0f;
  memcpy(&amax, &hostState[0], sizeof(float));
  if (!(amax > 0.0f) || !std::isfinite(amax)) {
    throw std::invalid_argument("modelopt_fp8_to_nvfp4: requires finite nonzero weight");
  }

  const float global = amax / (6.0f * 448.0f);
  if (cudaMemcpyAsync(globalScale->specialBuffer(), &global, sizeof(float), cudaMemcpyHostToDevice, *stream) !=
      cudaSuccess) {
    THROW_EXCEPTION("modelopt_fp8_to_nvfp4: failed to write globalScale");
  }

  if (denseFast) {
    modelOptFp8ToNvfp4DenseKernel<<<launchBlocks, dims.y, 0, *stream>>>(
        wPtr, sPtr, scaleStride, pPtr, bsPtr, global, rows, blocksPerRow);
  } else {
    const auto* wStrides = fp8Weight->stridesOf();
    const auto* pStrides = packed->stridesOf();
    const auto* bsStrides = blockScales->stridesOf();
    modelOptFp8ToNvfp4GeneralKernel<<<launchBlocks, dims.y, 0, *stream>>>(
        wPtr, wStrides[0], wStrides[1], sPtr, scaleStride, pPtr, pStrides[0], pStrides[1], bsPtr, bsStrides[0],
        bsStrides[1], global, rows, blocksPerRow);
  }

  NDArray::registerSpecialUse({packed, blockScales, globalScale}, {fp8Weight, weightScale});
  DebugHelper::checkGlobalErrorCode("modelopt_fp8_to_nvfp4 launch failed");
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
