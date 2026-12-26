/* SPDX-License-Identifier: Apache-2.0 */
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_modelopt_nvfp4_linear) || NOT_EXCLUDED(OP_modelopt_fp8_linear)
#include <ops/declarable/helpers/modelopt_linear.h>
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/op_types.h>
#include <system/Environment.h>
#include <types/saturating_cast.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
static inline bool moIsDenseC_(NDArray* arr) {
  if (arr == nullptr || arr->isEmpty()) return false;
  if (arr->ordering() != 'c') return false;
  return shape::strideDescendingCAscendingF(const_cast<LongType*>(arr->shapeInfo()));
}

template <typename Fn>
static void moRunSpinOrParallel_(LongType workItems, LongType totalOps, Fn&& fn) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalOps <= 4096) {
    fn(0, workItems);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalOps <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 4096)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 16384)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, workItems, 1, std::min<LongType>(workItems, physMax));
}
}  // namespace

// One independent output per worker. We deliberately do not use dense MmulHelper:
// its operand ABI cannot express nibble decoding and per-block scales in registers.
// No intermediate grows with N*K; all indexing is relative to the shifted view bases.
template <typename X, typename Z, typename Format>
static void modelOptLinear_(Format, NDArray* x, NDArray* w, NDArray* scale, NDArray* secondScale, NDArray* z) {
  using AccT = ModelOptAcc<X>;
  const X* input = x->isEmpty() ? nullptr : x->bufferAsT<X>();
  const auto* weights = w->isEmpty() ? nullptr : w->bufferAsT<typename Format::Storage>();
  const auto* scales = scale->isEmpty() ? nullptr : scale->bufferAsT<typename Format::ScaleStorage>();
  typename Format::Scale second = static_cast<typename Format::Scale>(1);
  if constexpr (Format::kHasSecondScale) {
    second = secondScale->bufferAsT<typename Format::Scale>()[0];
  }
  const auto weightScale = Format::weightScale(scales, second);
  const LongType scaleStride = modelOptFp8ScaleChannelStride(scale->shapeInfo());
  void* output = z->buffer();
  const DataType zType = z->dataType();
  const int rank = x->rankOf();
  const LongType kLength = x->sizeAt(-1), length = z->lengthOf();
  if (length <= 0) return;
  const LongType nLength = z->sizeAt(-1);
  const auto* xs = x->stridesOf();
  const auto* ws = w->stridesOf();
  const auto* ss = scale->stridesOf();
  const auto* zs = z->stridesOf();
  const auto* zshape = z->shapeOf();
  const LongType totalOps = length * std::max<LongType>(1, kLength);

  if (moIsDenseC_(x) && moIsDenseC_(z) && nLength > 0) {
    moRunSpinOrParallel_(length, totalOps, [=](LongType start, LongType stop) {
      for (LongType linear = start; linear < stop; ++linear) {
        const LongType row = linear / nLength;
        const LongType n = linear % nLength;
        const X* xRow = input + row * kLength;
        AccT sum = static_cast<AccT>(0);
        for (LongType k = 0; k < kLength; ++k) {
          const AccT a = Format::template activation<AccT>(static_cast<AccT>(xRow[k]), second);
          const AccT b = Format::template weight<X, AccT>(weights, ws, scales, ss, weightScale, n, k, scaleStride);
          sum = math::sd_fma<AccT>(a, b, sum);
        }
        if constexpr (std::is_same<Z, ModelOptDynamicOutput>::value) {
          storeModelOptOutput<AccT>(output, zType, linear, sum);
        } else {
          static_cast<Z*>(output)[linear] = sd::sd_cast<AccT, Z>(sum);
        }
      }
    });
    return;
  }

  const LongType xLastStride = xs[rank - 1];
  moRunSpinOrParallel_(length, totalOps, [=](LongType start, LongType stop) {
    LongType coords[SD_MAX_RANK];
    for (LongType linear = start; linear < stop; ++linear) {
      INDEX2COORDS(linear, rank, zshape, coords);
      const LongType n = coords[rank - 1];
      LongType zo = 0, xo = 0;
      COORDS2INDEX(rank, zs, coords, zo);
      coords[rank - 1] = 0;
      COORDS2INDEX(rank, xs, coords, xo);
      AccT sum = static_cast<AccT>(0);
      for (LongType k = 0; k < kLength; ++k) {
        const AccT a = Format::template activation<AccT>(static_cast<AccT>(input[xo + k * xLastStride]), second);
        const AccT b = Format::template weight<X, AccT>(weights, ws, scales, ss, weightScale, n, k, scaleStride);
        sum = math::sd_fma<AccT>(a, b, sum);
      }
      if constexpr (std::is_same<Z, ModelOptDynamicOutput>::value) {
        storeModelOptOutput<AccT>(output, zType, zo, sum);
      } else {
        static_cast<Z*>(output)[zo] = sd::sd_cast<AccT, Z>(sum);
      }
    }
  });
}

template <typename X, typename Format>
static void modelOptLinearFloatOut_(Format format, NDArray* x, NDArray* w, NDArray* scale, NDArray* secondScale,
                                    NDArray* z) {
  modelOptLinear_<X, float>(format, x, w, scale, secondScale, z);
}

template <typename X, typename Format>
static void modelOptLinearAnyOut_(Format format, NDArray* x, NDArray* w, NDArray* scale, NDArray* secondScale,
                                  NDArray* z) {
  modelOptLinear_<X, ModelOptDynamicOutput>(format, x, w, scale, secondScale, z);
}

// An FP8 activation (E4M3 / E5M2): the two FP8 storages sit outside SD_NUMERIC_TYPES (types.h keeps
// SD_FP8_TYPES_L out of the shared lists), so they are dispatched by their own explicit cases across every declared
// output dtype.
template <typename X, typename Format>
static void modelOptLinearFp8Activation_(Format format, NDArray* x, NDArray* w, NDArray* scale, NDArray* secondScale,
                                         NDArray* z) {
  if (z->dataType() == x->dataType()) {
    modelOptLinear_<X, X>(format, x, w, scale, secondScale, z);
  } else if (z->dataType() == DataType::FLOAT32) {
    modelOptLinear_<X, float>(format, x, w, scale, secondScale, z);
  } else {
    modelOptLinear_<X, ModelOptDynamicOutput>(format, x, w, scale, secondScale, z);
  }
}

template <typename Format>
void modelOptLinear(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale, NDArray* secondScale,
                    NDArray* z) {
  if constexpr (Format::kHasSecondScale) {
    NDArray::preparePrimaryUse({}, {scale, secondScale});
    modelOptCheckSecondScale<Format>(secondScale);
    modelOptCheckScaleTensor<Format>(scale);
    NDArray::registerPrimaryUse({}, {scale, secondScale});
  } else {
    NDArray::preparePrimaryUse({}, {scale});
    modelOptCheckScaleTensor<Format>(scale);
    NDArray::registerPrimaryUse({}, {scale});
  }
  if (z->isEmpty()) return;
  const DataType xType = x->dataType();
  const DataType zType = z->dataType();
  if (!modelOptActivationTypeAdmitted(xType) || !modelOptActivationTypeAdmitted(zType))
    throw std::invalid_argument("ModelOpt linear: unsupported activation or output dtype");
  if constexpr (Format::kHasSecondScale) {
    NDArray::preparePrimaryUse({z}, {x, w, scale, secondScale});
  } else {
    NDArray::preparePrimaryUse({z}, {x, w, scale});
  }
  if (xType == DataType::FLOAT8) {
    modelOptLinearFp8Activation_<float8_e4m3>(Format{}, x, w, scale, secondScale, z);
  } else if (xType == DataType::FLOAT8_E5M2) {
    modelOptLinearFp8Activation_<float8_e5m2>(Format{}, x, w, scale, secondScale, z);
  } else if (zType == xType) {
    BUILD_SINGLE_SELECTOR_TWICE(xType, modelOptLinear_, (Format{}, x, w, scale, secondScale, z), SD_NUMERIC_TYPES);
  } else if (zType == DataType::FLOAT32) {
    BUILD_SINGLE_SELECTOR(xType, modelOptLinearFloatOut_, (Format{}, x, w, scale, secondScale, z), SD_NUMERIC_TYPES);
  } else {
    BUILD_SINGLE_SELECTOR(xType, modelOptLinearAnyOut_, (Format{}, x, w, scale, secondScale, z), SD_NUMERIC_TYPES);
  }
  if constexpr (Format::kHasSecondScale) {
    NDArray::registerPrimaryUse({z}, {x, w, scale, secondScale});
  } else {
    NDArray::registerPrimaryUse({z}, {x, w, scale});
  }
}

template void modelOptLinear<ModelOptNvfp4>(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                                            NDArray* secondScale, NDArray* z);
template void modelOptLinear<ModelOptFp8>(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                                          NDArray* secondScale, NDArray* z);
template void modelOptLinear<ModelOptFp8WeightOnly>(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                                                    NDArray* secondScale, NDArray* z);

void modelOptFp8ToNvfp4(LaunchContext*, NDArray* fp8Weight, NDArray* weightScale, NDArray* packed,
                        NDArray* blockScales, NDArray* globalScale) {
  NDArray::preparePrimaryUse({packed, blockScales, globalScale}, {fp8Weight, weightScale});
  const LongType rows = fp8Weight->sizeAt(0);
  const LongType cols = fp8Weight->sizeAt(1);
  const LongType blocksPerRow = cols / ModelOptNvfp4::kBlockLength;
  const LongType packedCols = cols / ModelOptNvfp4::kWeightsPerStorage;
  const LongType scaleStride = modelOptFp8ScaleChannelStride(weightScale->shapeInfo());

  const auto* wBase = reinterpret_cast<const uint8_t*>(fp8Weight->buffer());
  const auto* wStrides = fp8Weight->stridesOf();
  const auto* sBase = weightScale->bufferAsT<float>();
  auto* pBase = reinterpret_cast<uint8_t*>(packed->buffer());
  const auto* pStrides = packed->stridesOf();
  auto* bsBase = reinterpret_cast<uint8_t*>(blockScales->buffer());
  const auto* bsStrides = blockScales->stridesOf();

  // Validate weight scales.
  const LongType scaleCount = scaleStride == 0 ? 1 : rows;
  for (LongType i = 0; i < scaleCount; ++i) {
    const float s = sBase[i * scaleStride];
    if (!modelOptValidScale<float>(s)) {
      throw std::invalid_argument("modelopt_fp8_to_nvfp4: non-positive or non-finite FP8 weight scale");
    }
  }

  // Pass 1: parallel per-row amax scan (and NaN detection).
  std::vector<float> rowAmax(static_cast<size_t>(rows), 0.0f);
  std::atomic<bool> sawNan{false};
  samediff::Threads::parallel_for(
      [&](uint64_t, int64_t start, int64_t stop, int64_t) {
        for (int64_t r = start; r < stop; ++r) {
          if (sawNan.load(std::memory_order_relaxed)) return;
          uint8_t maxCode = 0u;
          const LongType rowOff = r * wStrides[0];
          if (wStrides[1] == 1) {
            const uint8_t* rowPtr = wBase + rowOff;
            for (LongType c = 0; c < cols; ++c) {
              const uint8_t mc = rowPtr[c] & 0x7Fu;
              if (mc > maxCode) maxCode = mc;
            }
          } else {
            for (LongType c = 0; c < cols; ++c) {
              const uint8_t mc = wBase[rowOff + c * wStrides[1]] & 0x7Fu;
              if (mc > maxCode) maxCode = mc;
            }
          }
          if (maxCode == 0x7Fu) {
            sawNan.store(true, std::memory_order_relaxed);
            return;
          }
          rowAmax[static_cast<size_t>(r)] = modelOptDecodeE4m3Pos(maxCode) * sBase[r * scaleStride];
        }
      },
      0, rows);

  if (sawNan.load(std::memory_order_relaxed)) {
    throw std::invalid_argument("modelopt_fp8_to_nvfp4: FP8 weight contains NaN");
  }
  float amax = 0.0f;
  for (float rm : rowAmax) {
    if (rm > amax) amax = rm;
  }
  if (!(amax > 0.0f) || !std::isfinite(amax)) {
    throw std::invalid_argument("modelopt_fp8_to_nvfp4: requires finite nonzero weight");
  }

  const float global = amax / (6.0f * 448.0f);
  const float blockDenom = 6.0f * global;
  globalScale->bufferAsT<float>()[0] = global;

  // Pass 2: parallel per-row 16-element blockwise quantization (bit-identical to MtpDraftLmHeadQuantizer).
  samediff::Threads::parallel_for(
      [&](uint64_t, int64_t start, int64_t stop, int64_t) {
        for (int64_t r = start; r < stop; ++r) {
          const float rowScale = sBase[r * scaleStride];
          const LongType wRowOff = r * wStrides[0];
          const LongType pRowOff = r * pStrides[0];
          const LongType bsRowOff = r * bsStrides[0];
          for (LongType b = 0; b < blocksPerRow; ++b) {
            uint8_t blkBytes[16];
            uint8_t blkMaxCode = 0u;
            for (int i = 0; i < 16; ++i) {
              const uint8_t raw = wBase[wRowOff + (b * 16 + i) * wStrides[1]];
              blkBytes[i] = raw;
              const uint8_t mc = raw & 0x7Fu;
              if (mc > blkMaxCode) blkMaxCode = mc;
            }
            float bs = (modelOptDecodeE4m3Pos(blkMaxCode) * rowScale) / blockDenom;
            if (bs == 0.0f) bs = 1.0f;
            const uint8_t scaleCode = modelOptEncodeE4m3Pos(bs);
            bsBase[bsRowOff + b * bsStrides[1]] = scaleCode;
            const float denom = modelOptDecodeE4m3Pos(scaleCode) * global;
            for (int i = 0; i < 16; i += 2) {
              const uint8_t raw0 = blkBytes[i];
              const uint8_t raw1 = blkBytes[i + 1];
              const uint8_t mc0 = raw0 & 0x7Fu;
              const uint8_t mc1 = raw1 & 0x7Fu;
              const uint8_t mag0 = denom == 0.0f
                                       ? (mc0 == 0u ? 0u : 7u)
                                       : modelOptEncodeE2m1Pos((modelOptDecodeE4m3Pos(mc0) * rowScale) / denom);
              const uint8_t mag1 = denom == 0.0f
                                       ? (mc1 == 0u ? 0u : 7u)
                                       : modelOptEncodeE2m1Pos((modelOptDecodeE4m3Pos(mc1) * rowScale) / denom);
              const uint8_t c0 = mag0 | ((mc0 != 0u && (raw0 & 0x80u) != 0u) ? 8u : 0u);
              const uint8_t c1 = mag1 | ((mc1 != 0u && (raw1 & 0x80u) != 0u) ? 8u : 0u);
              pBase[pRowOff + (b * 8 + (i >> 1)) * pStrides[1]] = static_cast<uint8_t>(c0 | (c1 << 4));
            }
          }
        }
      },
      0, rows);

  NDArray::registerPrimaryUse({packed, blockScales, globalScale}, {fp8Weight, weightScale});
}

bool modelOptArmPrecomputedAmax(LaunchContext*, NDArray*) { return false; }

uint32_t* modelOptClaimPrecomputedAmaxWriter(NDArray*, void*) { return nullptr; }

void modelOptFinalizePrecomputedAmax(LaunchContext*, NDArray*) {}

bool modelOptPrecomputedAmaxMatches(LaunchContext*, NDArray*) { return false; }

void modelOptRefreshPrecomputedAmaxTick(LaunchContext*, NDArray*) {}

void modelOptClearPrecomputedAmax() {}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
