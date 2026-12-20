/* SPDX-License-Identifier: Apache-2.0 */
#include <system/op_boilerplate.h>
#include <cuda_runtime.h>
#if NOT_EXCLUDED(OP_modelopt_nvfp4_linear) || NOT_EXCLUDED(OP_modelopt_fp8_linear)
#include <ops/declarable/helpers/modelopt_linear.h>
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
#include <cuda_runtime.h>
#include <limits>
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
static void modelOptQuantize_(Format, LaunchContext* context, NDArray* x, typename Format::Activation* quantized,
                              NDArray* scale, NDArray* secondScale, dim3 dims) {
  const LongType length = x->lengthOf();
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

// Z = (inputScale * weightScale) * Q(X) . W^T. Each Q(x) * w product is exact
// in FP32 and the scale product multiplies each output's sum once; the
// library owns the FP32 accumulation order. The native kernels multiply the
// dequantized operands (Q(x) * inputScale) * (w * weightScale), so the two
// paths agree to an FP32 accumulation-error bound, not bit for bit. Returns
// false when cuBLASLt has no algorithm for the problem.
template <typename Format>
static bool modelOptLinearLt(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                             NDArray* secondScale, NDArray* z, const cudaDeviceProp& prop) {
  using Operand = typename Format::Activation;
  static_assert(std::is_same<Operand, typename Format::Weight>::value, "cuBLASLt multiplies operands of one type");
  static_assert(std::is_same<typename Format::Scale, float>::value &&
                    std::is_same<typename Format::ScaleStorage, float>::value,
                "cuBLASLt takes FP32 scale pointers");
  const LongType depth = x->sizeAt(-1);
  const LongType rows = x->lengthOf() / depth;
  PointersManager manager(context, "modelOptLinearLt");
  auto* quantized = static_cast<Operand*>(manager.allocateDevMem(rows * depth * sizeof(Operand)));
  const dim3 dims = modelOptLaunchDims("modelopt_fp8_quantize", prop);
  if (x->dataType() == DataType::FLOAT8) {
    modelOptQuantize_<float8_e4m3>(Format{}, context, x, quantized, scale, secondScale, dims);
  } else if (x->dataType() == DataType::FLOAT8_E5M2) {
    modelOptQuantize_<float8_e5m2>(Format{}, context, x, quantized, scale, secondScale, dims);
  } else {
    BUILD_SINGLE_SELECTOR(x->dataType(), modelOptQuantize_,
                          (Format{}, context, x, quantized, scale, secondScale, dims), SD_NUMERIC_TYPES);
  }
  return MmulHelper::ltMatmulScaled(context, quantized, w->specialBuffer(), z->specialBuffer(), rows, w->sizeAt(0),
                                    depth, DataTypeUtils::fromT<Operand>(), z->dataType(),
                                    static_cast<const typename Format::Scale*>(secondScale->specialBuffer()),
                                    static_cast<const typename Format::ScaleStorage*>(scale->specialBuffer()));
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

struct ModelOptPrefillScratch {
  void* ptr;
  size_t bytes;
};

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
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      lo[e] = static_cast<X>(
          reproducible::multiply<float>(static_cast<float>(Format::Weight::unpack(packed.x, e)), effScale));
      hi[e] = static_cast<X>(
          reproducible::multiply<float>(static_cast<float>(Format::Weight::unpack(packed.y, e)), effScale));
    }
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
  bool dequantLt = false;
  if constexpr (Route::kDequantLtPrefill) {
    if (allowTensorCores && rows > Route::kWeightOnlyRows) {
      dequantLt = modelOptLinearDequantLt<Format>(context, x, w, scale, secondScale, z, prop, capturing);
    }
  }
  const bool weightOnly = !dequantLt && allowTensorCores &&
                          (Route::kDequantLtPrefill || rows <= Route::kWeightOnlyRows) &&
                          WeightOnlyGemm::isAdmitted(Route::kWeightOnly, x, w, scale, z);
  bool scaledGemm = false;
  if constexpr (Route::kScaledGemm) {
    if (allowTensorCores && !weightOnly) {
      const bool eligible = modelOptLtEligible<Format>(x, w, z);
      scaledGemm = eligible && modelOptLinearLt<Format>(context, x, w, scale, secondScale, z, prop);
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
           dequantLt ? "dequant-cublaslt"
                     : weightOnly ? "weight-only-mma" : scaledGemm ? "cublaslt" : tiled ? "tiled" : "general",
           static_cast<long long>(rows), static_cast<long long>(w->sizeAt(0)), static_cast<long long>(depth));
  if (dequantLt) {
    // Already launched via modelOptLinearDequantLt above.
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

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
