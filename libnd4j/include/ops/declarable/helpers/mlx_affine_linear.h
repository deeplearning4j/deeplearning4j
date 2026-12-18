/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_MLX_AFFINE_LINEAR_H
#define LIBND4J_MLX_AFFINE_LINEAR_H

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_mlx_affine_linear)
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <execution/LaunchContext.h>
#include <helpers/shape.h>
#include <math/templatemath.h>
#include <types/saturating_cast.h>

#include <cstdint>
#include <type_traits>

namespace sd {
namespace ops {
namespace helpers {

template <typename X>
using MlxAffineAcc = std::conditional_t<std::is_same<X, double>::value, double, float>;

SD_HOST_DEVICE SD_INLINE bool mlxAffineBitsAdmitted(int bits) {
  return bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8;
}

SD_HOST_DEVICE SD_INLINE bool mlxAffineGroupSizeAdmitted(int groupSize) {
  return groupSize == 32 || groupSize == 64 || groupSize == 128;
}

SD_INLINE bool mlxAffineFloatTypeAdmitted(DataType type) {
  switch (type) {
#ifdef HAS_FLOAT16
    case DataType::HALF:
      return true;
#endif
#ifdef HAS_BFLOAT16
    case DataType::BFLOAT16:
      return true;
#endif
#ifdef HAS_FLOAT32
    case DataType::FLOAT32:
      return true;
#endif
#ifdef HAS_DOUBLE
    case DataType::DOUBLE:
      return true;
#endif
    default:
      return false;
  }
}

template <typename AccT>
SD_HOST_DEVICE SD_INLINE AccT loadMlxAffineFloat(const void* buf, DataType type, LongType offset) {
  switch (type) {
#ifdef HAS_FLOAT16
    case DataType::HALF:
      return static_cast<AccT>(static_cast<const float16*>(buf)[offset]);
#endif
#ifdef HAS_BFLOAT16
    case DataType::BFLOAT16:
      return static_cast<AccT>(static_cast<const bfloat16*>(buf)[offset]);
#endif
#ifdef HAS_FLOAT32
    case DataType::FLOAT32:
      return static_cast<AccT>(static_cast<const float*>(buf)[offset]);
#endif
#ifdef HAS_DOUBLE
    case DataType::DOUBLE:
      return static_cast<AccT>(static_cast<const double*>(buf)[offset]);
#endif
    default:
      return static_cast<AccT>(0);
  }
}

template <typename AccT>
SD_HOST_DEVICE SD_INLINE void storeMlxAffineFloat(void* buf, DataType type, LongType offset, AccT value) {
  switch (type) {
#ifdef HAS_FLOAT16
    case DataType::HALF:
      static_cast<float16*>(buf)[offset] = sd::sd_cast<AccT, float16>(value);
      return;
#endif
#ifdef HAS_BFLOAT16
    case DataType::BFLOAT16:
      static_cast<bfloat16*>(buf)[offset] = sd::sd_cast<AccT, bfloat16>(value);
      return;
#endif
#ifdef HAS_FLOAT32
    case DataType::FLOAT32:
      static_cast<float*>(buf)[offset] = sd::sd_cast<AccT, float>(value);
      return;
#endif
#ifdef HAS_DOUBLE
    case DataType::DOUBLE:
      static_cast<double*>(buf)[offset] = sd::sd_cast<AccT, double>(value);
      return;
#endif
    default:
      return;
  }
}

// Little-endian LSB-first bit-stream unpack matching mlx::core::quantized_matmul ("affine").
// Supports bits in {2, 3, 4, 5, 6, 8} across arbitrary strided UINT32 weight buffers.
SD_HOST_DEVICE SD_INLINE uint32_t mlxAffineUnpackCode(const uint32_t* w, LongType rowOffset, LongType colStride,
                                                      LongType k, int bits) {
  const LongType bitPos = k * static_cast<LongType>(bits);
  const LongType wordIdx = bitPos >> 5;
  const int bitOff = static_cast<int>(bitPos & 31);
  const uint32_t mask = (1u << bits) - 1u;
  const uint32_t w0 = w[rowOffset + wordIdx * colStride];
  if (bitOff + bits <= 32) {
    return (w0 >> bitOff) & mask;
  }
  const uint32_t w1 = w[rowOffset + (wordIdx + 1) * colStride];
  return ((w0 >> bitOff) | (w1 << (32 - bitOff))) & mask;
}

SD_LIB_HIDDEN void mlxAffineLinear(sd::LaunchContext* context, NDArray* x, NDArray* w, NDArray* scales,
                                   NDArray* biases, NDArray* z, int groupSize, int bits);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_mlx_affine_linear)
#endif  // LIBND4J_MLX_AFFINE_LINEAR_H
