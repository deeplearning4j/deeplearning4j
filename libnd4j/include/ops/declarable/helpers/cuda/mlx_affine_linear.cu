/* SPDX-License-Identifier: Apache-2.0 */
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_mlx_affine_linear)
#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <ops/declarable/helpers/mlx_affine_linear.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace sd {
namespace ops {
namespace helpers {

namespace {

static inline bool mlxAffineCudaDenseC(NDArray* arr) {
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

static inline dim3 mlxAffineLaunchDims(const char* name) {
  const dim3 dims = getLaunchDims(name);
  if (dims.x == 0 || dims.y == 0) {
    throw std::invalid_argument("mlx_affine_linear: invalid CUDA launch dimensions");
  }
  return dims;
}

template <typename AccT>
SD_DEVICE SD_INLINE AccT mlxWarpSum(AccT val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

// Fast warp-cooperative kernel for dense C-order tensors: 1 warp (32 lanes) per output element (row, n).
// Since groupSize in {32, 64, 128} is a multiple of 32, every warp step along K stays inside a single
// quantization group with coalesced loads of x and w and uniform scale/bias broadcast across the warp.
template <typename X>
SD_KERNEL static void mlxAffineLinearWarpKernel(const X* x, const uint32_t* w, const void* scales, DataType sType,
                                                const void* biases, DataType bType, void* z, DataType zType,
                                                LongType totalOutputs, LongType nLength, LongType kLength,
                                                LongType packedK, LongType numGroups, int groupSize, int bits) {
  using AccT = MlxAffineAcc<X>;
  const LongType globalThread = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType warpId = globalThread >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31);
  const LongType numWarps = (static_cast<LongType>(gridDim.x) * blockDim.x) >> 5;

  for (LongType outIdx = warpId; outIdx < totalOutputs; outIdx += numWarps) {
    const LongType row = outIdx / nLength;
    const LongType n = outIdx % nLength;
    const X* xRow = x + row * kLength;
    const uint32_t* wRow = w + n * packedK;
    const LongType sbRow = n * numGroups;

    AccT sum = static_cast<AccT>(0);
    if (bits == 4) {
      for (LongType k = lane; k < kLength; k += 32) {
        const LongType g = k / groupSize;
        const AccT sc = loadMlxAffineFloat<AccT>(scales, sType, sbRow + g);
        const AccT bi = loadMlxAffineFloat<AccT>(biases, bType, sbRow + g);
        const uint32_t word = wRow[k >> 3];
        const uint32_t q = (word >> ((k & 7) << 2)) & 0xFu;
        const AccT wVal = math::sd_fma<AccT>(static_cast<AccT>(q), sc, bi);
        sum = math::sd_fma<AccT>(static_cast<AccT>(xRow[k]), wVal, sum);
      }
    } else if (bits == 8) {
      for (LongType k = lane; k < kLength; k += 32) {
        const LongType g = k / groupSize;
        const AccT sc = loadMlxAffineFloat<AccT>(scales, sType, sbRow + g);
        const AccT bi = loadMlxAffineFloat<AccT>(biases, bType, sbRow + g);
        const uint32_t word = wRow[k >> 2];
        const uint32_t q = (word >> ((k & 3) << 3)) & 0xFFu;
        const AccT wVal = math::sd_fma<AccT>(static_cast<AccT>(q), sc, bi);
        sum = math::sd_fma<AccT>(static_cast<AccT>(xRow[k]), wVal, sum);
      }
    } else {
      for (LongType k = lane; k < kLength; k += 32) {
        const LongType g = k / groupSize;
        const AccT sc = loadMlxAffineFloat<AccT>(scales, sType, sbRow + g);
        const AccT bi = loadMlxAffineFloat<AccT>(biases, bType, sbRow + g);
        const uint32_t q = mlxAffineUnpackCode(wRow, 0, 1, k, bits);
        const AccT wVal = math::sd_fma<AccT>(static_cast<AccT>(q), sc, bi);
        sum = math::sd_fma<AccT>(static_cast<AccT>(xRow[k]), wVal, sum);
      }
    }

    sum = mlxWarpSum<AccT>(sum);
    if (lane == 0) {
      storeMlxAffineFloat<AccT>(z, zType, outIdx, sum);
    }
  }
}

// View-safe general kernel handling arbitrary F-order, offset, or stepped views via shapeInfo strides.
template <typename X>
SD_KERNEL static void mlxAffineLinearGeneralKernel(const X* x, const uint32_t* w, const void* scales, DataType sType,
                                                   const void* biases, DataType bType, void* z, DataType zType,
                                                   const LongType* xShape, const LongType* wShape,
                                                   const LongType* sShape, const LongType* bShape,
                                                   const LongType* zShape, LongType totalOutputs, int groupSize,
                                                   int bits) {
  using AccT = MlxAffineAcc<X>;
  const int rank = shape::rank(xShape);
  const LongType kLength = shape::sizeAt(xShape, rank - 1);
  const LongType numGroups = kLength / groupSize;
  const auto* xs = shape::stride(xShape);
  const auto* ws = shape::stride(wShape);
  const auto* ss = shape::stride(sShape);
  const auto* bs = shape::stride(bShape);
  const auto* zs = shape::stride(zShape);
  const auto* zshape = shape::shapeOf(zShape);
  const LongType xLastStride = xs[rank - 1];
  const LongType wRowStride = ws[0];
  const LongType wColStride = ws[1];
  const LongType sRowStride = ss[0];
  const LongType sColStride = ss[1];
  const LongType bRowStride = bs[0];
  const LongType bColStride = bs[1];

  for (LongType linearIndex = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
       linearIndex < totalOutputs; linearIndex += static_cast<LongType>(gridDim.x) * blockDim.x) {
    LongType coords[SD_MAX_RANK];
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
      const AccT sc = loadMlxAffineFloat<AccT>(scales, sType, sRowOff + g * sColStride);
      const AccT bi = loadMlxAffineFloat<AccT>(biases, bType, bRowOff + g * bColStride);
      const LongType kBase = g * groupSize;
      for (int j = 0; j < groupSize; ++j) {
        const LongType k = kBase + j;
        const uint32_t q = mlxAffineUnpackCode(w, wRowOff, wColStride, k, bits);
        const AccT wVal = math::sd_fma<AccT>(static_cast<AccT>(q), sc, bi);
        sum = math::sd_fma<AccT>(static_cast<AccT>(x[xo + k * xLastStride]), wVal, sum);
      }
    }
    storeMlxAffineFloat<AccT>(z, zType, zo, sum);
  }
}

template <typename X>
static void launchMlxAffineCuda_(cudaStream_t* stream, NDArray* x, NDArray* w, NDArray* scales, NDArray* biases,
                                 NDArray* z, int groupSize, int bits, bool useWarp) {
  const LongType totalOutputs = z->lengthOf();
  if (totalOutputs <= 0) return;

  const X* xBuf = x->isEmpty() ? nullptr : static_cast<const X*>(x->specialBuffer());
  const uint32_t* wBuf = w->isEmpty() ? nullptr : static_cast<const uint32_t*>(w->specialBuffer());
  const void* sBuf = scales->isEmpty() ? nullptr : scales->specialBuffer();
  const void* bBuf = biases->isEmpty() ? nullptr : biases->specialBuffer();
  void* zBuf = z->specialBuffer();

  if (useWarp) {
    const dim3 dims = mlxAffineLaunchDims("mlx_affine_linear_warp");
    if (dims.y % sd::device::WARP_SIZE != 0) {
      throw std::invalid_argument("mlx_affine_linear: warp kernel block size must be a warp multiple");
    }
    const LongType warpsPerBlock = dims.y / sd::device::WARP_SIZE;
    const LongType neededBlocks = (totalOutputs + warpsPerBlock - 1) / warpsPerBlock;
    const unsigned int blocks = static_cast<unsigned int>(std::min<LongType>(neededBlocks, dims.x));
    const LongType kLength = x->sizeAt(-1);
    const LongType nLength = z->sizeAt(-1);
    const LongType packedK = (kLength * bits) / 32;
    const LongType numGroups = kLength / groupSize;
    mlxAffineLinearWarpKernel<X><<<blocks, dims.y, dims.z, *stream>>>(
        xBuf, wBuf, sBuf, scales->dataType(), bBuf, biases->dataType(), zBuf, z->dataType(),
        totalOutputs, nLength, kLength, packedK, numGroups, groupSize, bits);
  } else {
    const dim3 dims = mlxAffineLaunchDims("mlx_affine_linear");
    const LongType neededBlocks = (totalOutputs + dims.y - 1) / dims.y;
    const unsigned int blocks = static_cast<unsigned int>(std::min<LongType>(neededBlocks, dims.x));
    mlxAffineLinearGeneralKernel<X><<<blocks, dims.y, dims.z, *stream>>>(
        xBuf, wBuf, sBuf, scales->dataType(), bBuf, biases->dataType(), zBuf, z->dataType(),
        x->specialShapeInfo(), w->specialShapeInfo(), scales->specialShapeInfo(), biases->specialShapeInfo(),
        z->specialShapeInfo(), totalOutputs, groupSize, bits);
  }
}

}  // namespace

void mlxAffineLinear(sd::LaunchContext* context, NDArray* x, NDArray* w, NDArray* scales, NDArray* biases, NDArray* z,
                     int groupSize, int bits) {
  if (z->isEmpty()) return;
  auto* stream = context->getCudaStream();
  const bool capturing = DebugHelper::streamIsBeingCaptured(stream);

  const bool useWarp = (x->sizeAt(-1) > 0) && mlxAffineCudaDenseC(x) && mlxAffineCudaDenseC(w) &&
                       mlxAffineCudaDenseC(scales) && mlxAffineCudaDenseC(biases) && mlxAffineCudaDenseC(z);

  NDArray::prepareSpecialUse({z}, {x, w, scales, biases});
  const DataType xType = x->dataType();
  BUILD_SINGLE_SELECTOR(xType, launchMlxAffineCuda_,
                        (stream, x, w, scales, biases, z, groupSize, bits, useWarp), SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({z}, {x, w, scales, biases});
  if (!capturing) {
    DebugHelper::checkGlobalErrorCode("mlx_affine_linear CUDA launch failed");
  }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
