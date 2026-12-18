/* SPDX-License-Identifier: Apache-2.0 */
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_mlx_affine_linear)
#include <config.h>
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/mlx_affine_linear.h>
#include <system/Environment.h>

#if HAVE_MLX
#include <mlx/mlx.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace sd {
namespace ops {
namespace helpers {

namespace {

static inline bool mlxAffineIsDenseC(NDArray* arr) {
  if (arr == nullptr || arr->isEmpty()) return false;
  if (arr->ordering() != 'c') return false;
  LongType expectedStride = 1;
  const int rank = arr->rankOf();
  for (int d = rank - 1; d >= 0; --d) {
    const LongType dim = arr->sizeAt(d);
    if (dim > 1 && arr->strideAt(d) != expectedStride) return false;
    expectedStride *= dim;
  }
  return true;
}

#if HAVE_MLX
static inline void mlxAffineConfigureAppleUnifiedCacheOnce() {
#if defined(__APPLE__)
  static std::once_flag once;
  std::call_once(once, []() {
    namespace mx = mlx::core;
    if (!mx::metal::is_available()) return;
    size_t targetBytes = 0;
    const char* envMb = std::getenv("SD_MLX_CACHE_LIMIT_MB");
    if (envMb != nullptr && envMb[0] != '\0') {
      char* end = nullptr;
      const long long mb = std::strtoll(envMb, &end, 10);
      if (end != envMb && mb >= 0) {
        targetBytes = static_cast<size_t>(mb) * 1024ULL * 1024ULL;
      }
    } else {
      constexpr size_t kMaxDefaultCacheBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
      const size_t quarterLimit = mx::get_memory_limit() / 4;
      targetBytes = quarterLimit > 0 ? std::min(quarterLimit, kMaxDefaultCacheBytes) : kMaxDefaultCacheBytes;
    }
    mx::set_cache_limit(targetBytes);
  });
#endif
}

static inline bool mlxAffineTryMetal(NDArray* x, NDArray* w, NDArray* scales, NDArray* biases, NDArray* z,
                                     int groupSize, int bits) {
  namespace mx = mlx::core;
  if (!mx::metal::is_available()) return false;
  mlxAffineConfigureAppleUnifiedCacheOnce();
  if (!mlxAffineIsDenseC(x) || !mlxAffineIsDenseC(w) || !mlxAffineIsDenseC(scales) || !mlxAffineIsDenseC(biases) ||
      !mlxAffineIsDenseC(z)) {
    return false;
  }
  auto toMlxDtype = [](DataType dt, mx::Dtype& out) -> bool {
    switch (dt) {
      case DataType::HALF:
        out = mx::float16;
        return true;
      case DataType::BFLOAT16:
        out = mx::bfloat16;
        return true;
      case DataType::FLOAT32:
        out = mx::float32;
        return true;
      default:
        return false;
    }
  };
  mx::Dtype xDtype = mx::float32, sDtype = mx::float32, bDtype = mx::float32, zDtype = mx::float32;
  if (!toMlxDtype(x->dataType(), xDtype) || !toMlxDtype(scales->dataType(), sDtype) ||
      !toMlxDtype(biases->dataType(), bDtype) || !toMlxDtype(z->dataType(), zDtype)) {
    return false;
  }
  auto makeShape = [](NDArray* a) {
    mx::Shape s;
    for (int d = 0; d < a->rankOf(); ++d) s.push_back(static_cast<mx::ShapeElem>(a->sizeAt(d)));
    return s;
  };
  auto toMlx = [&](NDArray* a, mx::Dtype dt, const mx::Stream& stream) {
    mx::Shape sh = makeShape(a);
    if (dt == mx::uint32) {
      return mx::array(static_cast<const uint32_t*>(a->buffer()), sh, mx::uint32);
    }
    if (dt == mx::float32) {
      return mx::array(static_cast<const float*>(a->buffer()), sh, mx::float32);
    }
    mx::array raw(static_cast<const uint16_t*>(a->buffer()), sh, mx::uint16);
    return mx::view(raw, dt, stream);
  };

  const mx::Stream gpu = mx::default_stream(mx::Device::gpu);
  mx::array xMlx = toMlx(x, xDtype, gpu);
  mx::array wMlx = toMlx(w, mx::uint32, gpu);
  mx::array sMlx = toMlx(scales, sDtype, gpu);
  mx::array bMlx = toMlx(biases, bDtype, gpu);
  if (bDtype != sDtype) {
    bMlx = mx::astype(bMlx, sDtype, gpu);
  }
  if (xDtype != sDtype) {
    xMlx = mx::astype(xMlx, sDtype, gpu);
  }
  mx::array yMlx = mx::quantized_matmul(xMlx, wMlx, sMlx, bMlx, true, groupSize, bits, "affine", gpu);
  if (yMlx.dtype() != zDtype) {
    yMlx = mx::astype(yMlx, zDtype, gpu);
  }
  yMlx = mx::contiguous(yMlx, false, gpu);
  mx::eval(yMlx);
  const size_t nbytes = static_cast<size_t>(z->lengthOf()) * z->sizeOfT();
  std::memcpy(z->buffer(), yMlx.data<void>(), nbytes);
  return true;
}
#endif

template <typename X>
static void mlxAffineLinearCpu_(NDArray* x, NDArray* w, NDArray* scales, NDArray* biases, NDArray* z, int groupSize,
                                int bits) {
  using AccT = MlxAffineAcc<X>;
  const LongType length = z->lengthOf();
  if (length <= 0) return;

  const int rank = x->rankOf();
  const LongType kLength = x->sizeAt(-1);
  const LongType nLength = z->sizeAt(-1);
  const DataType sType = scales->dataType();
  const DataType bType = biases->dataType();
  const DataType zType = z->dataType();
  void* output = z->buffer();

  if (kLength == 0) {
    if (mlxAffineIsDenseC(z)) {
      for (LongType linearIndex = 0; linearIndex < length; ++linearIndex) {
        storeMlxAffineFloat<AccT>(output, zType, linearIndex, static_cast<AccT>(0));
      }
    } else {
      const auto* zshape = z->shapeOf();
      const auto* zs = z->stridesOf();
      LongType coords[SD_MAX_RANK];
      for (LongType linearIndex = 0; linearIndex < length; ++linearIndex) {
        INDEX2COORDS(linearIndex, rank, zshape, coords);
        LongType zo = 0;
        COORDS2INDEX(rank, zs, coords, zo);
        storeMlxAffineFloat<AccT>(output, zType, zo, static_cast<AccT>(0));
      }
    }
    return;
  }

  const X* input = x->bufferAsT<X>();
  const uint32_t* weights = w->bufferAsT<uint32_t>();
  const void* scaleBuf = scales->buffer();
  const void* biasBuf = biases->buffer();
  const LongType numGroups = kLength / groupSize;
  const LongType packedK = (kLength * bits) / 32;
  const int maxThreads = std::max(1, sd::Environment::getInstance().maxMasterThreads());

  if (mlxAffineIsDenseC(x) && mlxAffineIsDenseC(w) && mlxAffineIsDenseC(scales) && mlxAffineIsDenseC(biases) &&
      mlxAffineIsDenseC(z) && nLength > 0) {
    auto body = PRAGMA_THREADS_FOR {
      for (LongType linearIndex = start; linearIndex < stop; ++linearIndex) {
        const LongType row = linearIndex / nLength;
        const LongType n = linearIndex % nLength;
        const X* xRow = input + row * kLength;
        const uint32_t* wRow = weights + n * packedK;
        const LongType sbRow = n * numGroups;
        AccT sum = static_cast<AccT>(0);

        if (bits == 4) {
          const LongType wordsPerGroup = groupSize / 8;
          for (LongType g = 0; g < numGroups; ++g) {
            const AccT sc = loadMlxAffineFloat<AccT>(scaleBuf, sType, sbRow + g);
            const AccT bi = loadMlxAffineFloat<AccT>(biasBuf, bType, sbRow + g);
            const LongType kBase = g * groupSize;
            const LongType wBase = g * wordsPerGroup;
            for (LongType wg = 0; wg < wordsPerGroup; ++wg) {
              uint32_t word = wRow[wBase + wg];
              const LongType kWord = kBase + wg * 8;
              for (int j = 0; j < 8; ++j) {
                const AccT wVal = math::sd_fma<AccT>(static_cast<AccT>(word & 0xFu), sc, bi);
                sum = math::sd_fma<AccT>(static_cast<AccT>(xRow[kWord + j]), wVal, sum);
                word >>= 4;
              }
            }
          }
        } else if (bits == 8) {
          const LongType wordsPerGroup = groupSize / 4;
          for (LongType g = 0; g < numGroups; ++g) {
            const AccT sc = loadMlxAffineFloat<AccT>(scaleBuf, sType, sbRow + g);
            const AccT bi = loadMlxAffineFloat<AccT>(biasBuf, bType, sbRow + g);
            const LongType kBase = g * groupSize;
            const LongType wBase = g * wordsPerGroup;
            for (LongType wg = 0; wg < wordsPerGroup; ++wg) {
              uint32_t word = wRow[wBase + wg];
              const LongType kWord = kBase + wg * 4;
              for (int j = 0; j < 4; ++j) {
                const AccT wVal = math::sd_fma<AccT>(static_cast<AccT>(word & 0xFFu), sc, bi);
                sum = math::sd_fma<AccT>(static_cast<AccT>(xRow[kWord + j]), wVal, sum);
                word >>= 8;
              }
            }
          }
        } else {
          for (LongType g = 0; g < numGroups; ++g) {
            const AccT sc = loadMlxAffineFloat<AccT>(scaleBuf, sType, sbRow + g);
            const AccT bi = loadMlxAffineFloat<AccT>(biasBuf, bType, sbRow + g);
            const LongType kBase = g * groupSize;
            for (int j = 0; j < groupSize; ++j) {
              const uint32_t q = mlxAffineUnpackCode(wRow, 0, 1, kBase + j, bits);
              const AccT wVal = math::sd_fma<AccT>(static_cast<AccT>(q), sc, bi);
              sum = math::sd_fma<AccT>(static_cast<AccT>(xRow[kBase + j]), wVal, sum);
            }
          }
        }

        storeMlxAffineFloat<AccT>(output, zType, linearIndex, sum);
      }
    };
    const LongType numThreads = std::min<LongType>(length, maxThreads);
    if (length <= 1 || length * kLength <= 4096) {
      body(0, 0, length, 1);
    } else {
      samediff::Threads::parallel_for(body, 0, length, 1, numThreads);
    }
    return;
  }

  // General view-safe path (arbitrary F-order, offset, or stepped strides)
  const auto* xs = x->stridesOf();
  const auto* ws = w->stridesOf();
  const auto* ss = scales->stridesOf();
  const auto* bs = biases->stridesOf();
  const auto* zs = z->stridesOf();
  const auto* zshape = z->shapeOf();
  const LongType xLastStride = xs[rank - 1];
  const LongType wRowStride = ws[0];
  const LongType wColStride = ws[1];
  const LongType sRowStride = ss[0];
  const LongType sColStride = ss[1];
  const LongType bRowStride = bs[0];
  const LongType bColStride = bs[1];

  auto generalBody = PRAGMA_THREADS_FOR {
    LongType coords[SD_MAX_RANK];
    for (LongType linearIndex = start; linearIndex < stop; ++linearIndex) {
      INDEX2COORDS(linearIndex, rank, zshape, coords);
      const LongType n = coords[rank - 1];
      LongType zo = 0, xo = 0;
      COORDS2INDEX(rank, zs, coords, zo);
      coords[rank - 1] = 0;
      COORDS2INDEX(rank, xs, coords, xo);
      const LongType wRowOff = n * wRowStride;
      const LongType sRowOff = n * sRowStride;
      const LongType bRowOff = n * bRowStride;
      AccT sum = static_cast<AccT>(0);
      for (LongType g = 0; g < numGroups; ++g) {
        const AccT sc = loadMlxAffineFloat<AccT>(scaleBuf, sType, sRowOff + g * sColStride);
        const AccT bi = loadMlxAffineFloat<AccT>(biasBuf, bType, bRowOff + g * bColStride);
        const LongType kBase = g * groupSize;
        for (int j = 0; j < groupSize; ++j) {
          const LongType k = kBase + j;
          const uint32_t q = mlxAffineUnpackCode(weights, wRowOff, wColStride, k, bits);
          const AccT wVal = math::sd_fma<AccT>(static_cast<AccT>(q), sc, bi);
          sum = math::sd_fma<AccT>(static_cast<AccT>(input[xo + k * xLastStride]), wVal, sum);
        }
      }
      storeMlxAffineFloat<AccT>(output, zType, zo, sum);
    }
  };
  const LongType numThreads = std::min<LongType>(length, maxThreads);
  if (length <= 1 || length * kLength <= 4096) {
    generalBody(0, 0, length, 1);
  } else {
    samediff::Threads::parallel_for(generalBody, 0, length, 1, numThreads);
  }
}

}  // namespace

void mlxAffineLinear(sd::LaunchContext* context, NDArray* x, NDArray* w, NDArray* scales, NDArray* biases, NDArray* z,
                     int groupSize, int bits) {
  (void)context;
#if HAVE_MLX
  if (z->lengthOf() > 0 && x->sizeAt(-1) > 0 && mlxAffineTryMetal(x, w, scales, biases, z, groupSize, bits)) {
    return;
  }
#endif
  const DataType xType = x->dataType();
  BUILD_SINGLE_SELECTOR(xType, mlxAffineLinearCpu_, (x, w, scales, biases, z, groupSize, bits), SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
