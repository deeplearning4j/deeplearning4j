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
#include <array/ConstantDataBuffer.h>
#include <array/DataTypeUtils.h>
#include <array/ScalarOperandTypes.h>
#include <array/ShapeDescriptor.h>

#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <legacy/NativeOpExecutioner.h>
#include <loops/broadcasting.h>
#include <loops/broadcasting_bool.h>
#include <loops/broadcasting_int.h>
#include <loops/indexreduce.h>
#include <loops/pairwise_bool.h>
#include <loops/pairwise_int.h>
#include <loops/pairwise_transform.h>
#include <loops/random.h>
#include <loops/reduce3.h>
#include <loops/reduce_bool.h>
#include <loops/reduce_float.h>
#include <loops/reduce_long.h>
#include <loops/reduce_same.h>
#include <loops/scalar.h>
#include <loops/scalar_bool.h>
#include <loops/scalar_int.h>
#include <loops/special_kernels.h>
#include <loops/summarystatsreduce.h>
#include <loops/transform_any.h>
#include <loops/transform_bool.h>
#include <loops/transform_float.h>
#include <loops/transform_same.h>
#include <loops/transform_strict.h>
#include <system/op_boilerplate.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/DebugHelper.h>
#include <system/selective_rendering.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

template <typename T>
SD_KERNEL __launch_bounds__(256, 6) void scalarMulContigVec8Kernel(
    const void* vx, const void* vScalar, void* vz, sd::LongType len) {
  constexpr sd::LongType kVec = static_cast<sd::LongType>(16 / sizeof(T));
  const T s = reinterpret_cast<const T*>(vScalar)[0];
  const sd::LongType vecLen = len / kVec;
  const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const sd::LongType step = static_cast<sd::LongType>(gridDim.x) * blockDim.x;
  const uint4* xVec = reinterpret_cast<const uint4*>(vx);
  uint4* zVec = reinterpret_cast<uint4*>(vz);
  const bool aliased = (vx == vz);
  const bool streamLarge = !aliased && vecLen >= 8192;

#if defined(HAS_FLOAT16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
  if constexpr (std::is_same<T, float16>::value) {
    const __half sHalf = *reinterpret_cast<const __half*>(&s);
    const __half2 s2 = __halves2half2(sHalf, sHalf);
    if (streamLarge) {
      for (sd::LongType i = tid; i < vecLen; i += step) {
        const uint4 raw = __ldcs(xVec + i);
        const __half2 r0 = __hmul2(*reinterpret_cast<const __half2*>(&raw.x), s2);
        const __half2 r1 = __hmul2(*reinterpret_cast<const __half2*>(&raw.y), s2);
        const __half2 r2 = __hmul2(*reinterpret_cast<const __half2*>(&raw.z), s2);
        const __half2 r3 = __hmul2(*reinterpret_cast<const __half2*>(&raw.w), s2);
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t*>(&r0);
        out.y = *reinterpret_cast<const uint32_t*>(&r1);
        out.z = *reinterpret_cast<const uint32_t*>(&r2);
        out.w = *reinterpret_cast<const uint32_t*>(&r3);
        __stcs(zVec + i, out);
      }
    } else {
      for (sd::LongType i = tid; i < vecLen; i += step) {
        const uint4 raw = aliased ? xVec[i] : __ldg(xVec + i);
        const __half2 r0 = __hmul2(*reinterpret_cast<const __half2*>(&raw.x), s2);
        const __half2 r1 = __hmul2(*reinterpret_cast<const __half2*>(&raw.y), s2);
        const __half2 r2 = __hmul2(*reinterpret_cast<const __half2*>(&raw.z), s2);
        const __half2 r3 = __hmul2(*reinterpret_cast<const __half2*>(&raw.w), s2);
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t*>(&r0);
        out.y = *reinterpret_cast<const uint32_t*>(&r1);
        out.z = *reinterpret_cast<const uint32_t*>(&r2);
        out.w = *reinterpret_cast<const uint32_t*>(&r3);
        zVec[i] = out;
      }
    }
    const T* x = reinterpret_cast<const T*>(vx);
    T* z = reinterpret_cast<T*>(vz);
    for (sd::LongType j = vecLen * kVec + tid; j < len; j += step) {
      z[j] = simdOps::Multiply<T, T, T>::op(x[j], s, nullptr);
    }
    return;
  }
#endif
#if defined(HAS_BFLOAT16) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (std::is_same<T, bfloat16>::value) {
    const __nv_bfloat16 sBf = *reinterpret_cast<const __nv_bfloat16*>(&s);
    const __nv_bfloat162 s2 = __halves2bfloat162(sBf, sBf);
    if (streamLarge) {
      for (sd::LongType i = tid; i < vecLen; i += step) {
        const uint4 raw = __ldcs(xVec + i);
        const __nv_bfloat162 r0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x), s2);
        const __nv_bfloat162 r1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y), s2);
        const __nv_bfloat162 r2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z), s2);
        const __nv_bfloat162 r3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w), s2);
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t*>(&r0);
        out.y = *reinterpret_cast<const uint32_t*>(&r1);
        out.z = *reinterpret_cast<const uint32_t*>(&r2);
        out.w = *reinterpret_cast<const uint32_t*>(&r3);
        __stcs(zVec + i, out);
      }
    } else {
      for (sd::LongType i = tid; i < vecLen; i += step) {
        const uint4 raw = aliased ? xVec[i] : __ldg(xVec + i);
        const __nv_bfloat162 r0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x), s2);
        const __nv_bfloat162 r1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y), s2);
        const __nv_bfloat162 r2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z), s2);
        const __nv_bfloat162 r3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w), s2);
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t*>(&r0);
        out.y = *reinterpret_cast<const uint32_t*>(&r1);
        out.z = *reinterpret_cast<const uint32_t*>(&r2);
        out.w = *reinterpret_cast<const uint32_t*>(&r3);
        zVec[i] = out;
      }
    }
    const T* x = reinterpret_cast<const T*>(vx);
    T* z = reinterpret_cast<T*>(vz);
    for (sd::LongType j = vecLen * kVec + tid; j < len; j += step) {
      z[j] = simdOps::Multiply<T, T, T>::op(x[j], s, nullptr);
    }
    return;
  }
#endif

  union Vec128 {
    uint4 u4;
    T v[kVec];
    SD_DEVICE Vec128() {}
    SD_DEVICE ~Vec128() {}
  };
  for (sd::LongType i = tid; i < vecLen; i += step) {
    Vec128 x0, z0;
    x0.u4 = aliased ? xVec[i] : __ldg(xVec + i);
#pragma unroll
    for (int k = 0; k < static_cast<int>(kVec); ++k) {
      z0.v[k] = simdOps::Multiply<T, T, T>::op(x0.v[k], s, nullptr);
    }
    zVec[i] = z0.u4;
  }
  const T* x = reinterpret_cast<const T*>(vx);
  T* z = reinterpret_cast<T*>(vz);
  for (sd::LongType j = vecLen * kVec + tid; j < len; j += step) {
    z[j] = simdOps::Multiply<T, T, T>::op(x[j], s, nullptr);
  }
}

template <typename T>
static void launchScalarMulContigVec8(const void* dX, const void* dScalar, void* dZ, sd::LongType len,
                                      cudaStream_t* stream) {
  constexpr sd::LongType kVec = static_cast<sd::LongType>(16 / sizeof(T));
  const sd::LongType vecLen = len / kVec;
  constexpr unsigned int kThreads = 256u;
  const unsigned int blocks = static_cast<unsigned int>(
      std::min<sd::LongType>(std::max<sd::LongType>(1, (vecLen + kThreads - 1) / kThreads), 2048));
  scalarMulContigVec8Kernel<T><<<blocks, kThreads, 0, *stream>>>(dX, dScalar, dZ, len);
  sd::DebugHelper::checkErrorCode(stream, "scalarMulContigVec8Kernel failed");
}

}  // namespace

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execScalarBool(sd::LaunchContext* lc, int opNum, void const* hX, sd::LongType const* hXShapeInfo,
                                         void const* dX, sd::LongType const* dXShapeInfo, void* hZ,
                                         sd::LongType const* hZShapeInfo, void* dZ, sd::LongType const* dZShapeInfo,
                                         void const* hScalar, sd::LongType const* hScalarShapeInfo, void const* dScalar,
                                         sd::LongType const* dScalarShapeInfo, void* extraParams, bool allowParallelism) {
  auto stream = lc->getCudaStream();

  dim3 launchDims = getLaunchDims("scalarScan");

  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto yType = sd::ArrayOptions::dataType(hScalarShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  if (sd::DataTypeUtils::isS(xType) || sd::DataTypeUtils::isS(yType) || sd::DataTypeUtils::isS(zType)) {
    THROW_EXCEPTION(
        "NativeOpExecutioner::execScalarBool:: unable to execute on strings. Please write logic higher level in each "
        "op for the string data type.")
  }
  if (xType != yType) THROW_EXCEPTION("NativeOpExecutioner::execScalarBool requires X & Y to have same type");

  if (!sd::DataTypeUtils::isB(zType))
    THROW_EXCEPTION("NativeOpExecutioner::execScalarBool requires Z operand to have BOOL type");
  BUILD_DOUBLE_SELECTOR(
      xType, zType, functions::scalar::ScalarBoolTransform,
      ::executeCudaShaped(launchDims, stream, opNum, dX, dXShapeInfo, dZ, dZShapeInfo, dScalar, extraParams),
      SD_COMMON_TYPES, SD_BOOL_TYPES);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execScalarBool(sd::LaunchContext* lc, int opNum, const void* hX, const sd::LongType* hXShapeInfo,
                                         const void* dX, const sd::LongType* dXShapeInfo, void* extraParams, void* hZ,
                                         const sd::LongType* hZShapeInfo, void* dZ, const sd::LongType* dZShapeInfo,
                                         const void* hScalars, const sd::LongType* hScalarShapeInfo, const void* dScalars,
                                         const sd::LongType* dScalarShapeInfo, sd::LongType* dimension,
                                         sd::LongType dimensionLength, const sd::LongType* tadShapeInfo,
                                         const sd::LongType* tadOffsets, const sd::LongType* tadShapeInfoZ,
                                         const sd::LongType* tadOffsetsZ) {
  auto stream = lc->getCudaStream();

  dim3 launchDims = getLaunchDims("scalarScan");

  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto yType = sd::ArrayOptions::dataType(hScalarShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  if (sd::DataTypeUtils::isS(xType) || sd::DataTypeUtils::isS(yType) || sd::DataTypeUtils::isS(zType)) {
    THROW_EXCEPTION(
        "NativeOpExecutioner::execScalarBool:: unable to execute on strings. Please write logic higher level in each "
        "op for the string data type.")
  }

  if (xType != yType) THROW_EXCEPTION("NativeOpExecutioner::execScalarBool requires X & Y to have same type");

  if (!sd::DataTypeUtils::isB(zType))
    THROW_EXCEPTION("NativeOpExecutioner::execScalarBool requires Z operand to have BOOL type");
  if (sd::scalar_operands::validateAlongDimension("NativeOpExecutioner::execScalarBool", hXShapeInfo,
                                                  hScalarShapeInfo, hZShapeInfo, dimension, dimensionLength) == 0)
    return;
  BUILD_DOUBLE_SELECTOR(
      xType, zType, functions::scalar::ScalarBoolTransform,
      ::executeCudaAlongDimension(launchDims, stream, opNum, dX, dXShapeInfo, dZ, dZShapeInfo, dScalars, extraParams,
                                  dimension, dimensionLength, tadShapeInfo, tadOffsets, tadShapeInfoZ, tadOffsetsZ),
      SD_COMMON_TYPES, SD_BOOL_TYPES);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execScalarInt(sd::LaunchContext* lc, int opNum, void const* hX, sd::LongType const* hXShapeInfo,
                                        void const* dX, sd::LongType const* dXShapeInfo, void* hZ,
                                        sd::LongType const* hZShapeInfo, void* dZ, sd::LongType const* dZShapeInfo,
                                        void const* hScalar, sd::LongType const* hScalarShapeInfo, void const* dScalar,
                                        sd::LongType const* dScalarShapeInfo, void* extraParams, bool allowParallelism) {
  auto stream = lc->getCudaStream();

  dim3 launchDims = getLaunchDims("scalarScan");

  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto yType = sd::ArrayOptions::dataType(hScalarShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  if (sd::DataTypeUtils::isS(xType) || sd::DataTypeUtils::isS(yType) || sd::DataTypeUtils::isS(zType)) {
    THROW_EXCEPTION(
        "NativeOpExecutioner::execScalarInt:: unable to execute on strings. Please write logic higher level in each op "
        "for the string data type.")
  }

  if (xType != yType || zType != xType)
    THROW_EXCEPTION("NativeOpExecutioner::execScalarInt requires X & Y to have same type");

  if (!sd::DataTypeUtils::isZ(zType))
    THROW_EXCEPTION("NativeOpExecutioner::execScalarInt requires Z operand to have INT type");

  BUILD_SINGLE_SELECTOR(
      xType, functions::scalar::ScalarIntTransform,
      ::executeCudaShaped(launchDims, stream, opNum, dX, dXShapeInfo, dZ, dZShapeInfo, dScalar, extraParams),
      SD_INTEGER_TYPES);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execScalar(sd::LaunchContext* lc, int opNum, void const* hX, sd::LongType const* hXShapeInfo,
                                     void const* dX, sd::LongType const* dXShapeInfo, void* hZ, sd::LongType const* hZShapeInfo,
                                     void* dZ, sd::LongType const* dZShapeInfo, void const* hScalar,
                                     sd::LongType const* hScalarShapeInfo, void const* dScalar,
                                     sd::LongType const* dScalarShapeInfo, void* extraParams, bool allowParallelism) {
  auto stream = lc->getCudaStream();

  dim3 launchDims = getLaunchDims("scalarScan");

  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto yType = sd::ArrayOptions::dataType(hScalarShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  if (sd::DataTypeUtils::isS(xType) || sd::DataTypeUtils::isS(yType) || sd::DataTypeUtils::isS(zType)) {
    THROW_EXCEPTION(
        "NativeOpExecutioner::execScalar:: unable to execute on strings. Please write logic higher level in each op "
        "for the string data type.")
  }
  // The kernel is instantiated for one storage type and reads the scalar and
  // writes z through X's type; any other operand type would be reinterpreted.
  if (xType != yType || xType != zType) {
    std::string errorMessage = "NativeOpExecutioner::execScalar requires X, Y and Z to have the same data type: X=";
    errorMessage += sd::DataTypeUtils::asString(xType);
    errorMessage += ", Y=";
    errorMessage += sd::DataTypeUtils::asString(yType);
    errorMessage += ", Z=";
    errorMessage += sd::DataTypeUtils::asString(zType);
    THROW_EXCEPTION(errorMessage.c_str());
  }
  if (opNum == sd::scalar::Multiply &&
      (xType == sd::DataType::HALF || xType == sd::DataType::BFLOAT16 || xType == sd::DataType::FLOAT32)) {
    const sd::LongType len = shape::length(hXShapeInfo);
    if (len >= 16 && len == shape::length(hZShapeInfo) &&
        !shape::isEmptyConst(hXShapeInfo) && !shape::isEmptyConst(hZShapeInfo) &&
        shape::order(hXShapeInfo) == 'c' && shape::order(hZShapeInfo) == 'c' &&
        shape::isDenseRowMajor(hXShapeInfo) && shape::isDenseRowMajor(hZShapeInfo) &&
        ((reinterpret_cast<uintptr_t>(dX) | reinterpret_cast<uintptr_t>(dZ)) & 15u) == 0u) {
      if (xType == sd::DataType::HALF) {
        launchScalarMulContigVec8<float16>(dX, dScalar, dZ, len, stream);
      } else if (xType == sd::DataType::BFLOAT16) {
        launchScalarMulContigVec8<bfloat16>(dX, dScalar, dZ, len, stream);
      } else {
        launchScalarMulContigVec8<float>(dX, dScalar, dZ, len, stream);
      }
      return;
    }
  }
  BUILD_SINGLE_SELECTOR_THRICE(xType, functions::scalar::ScalarTransform,
                               ::executeCudaShaped(launchDims, stream, opNum, dX, dXShapeInfo, hXShapeInfo, dZ,
                                                   dZShapeInfo, hZShapeInfo, dScalar, extraParams),
                               SD_COMMON_TYPES);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execScalar(sd::LaunchContext* lc, int opNum, void const* hX, sd::LongType const* hXShapeInfo,
                                     void const* dX, sd::LongType const* dXShapeInfo, void* extraParams, void* hZ,
                                     sd::LongType const* hZShapeInfo, void* dZ, sd::LongType const* dZShapeInfo,
                                     void const* hScalars, sd::LongType const* hScalarShapeInfo, void const* dScalars,
                                     sd::LongType const* dScalarShapeInfo, sd::LongType* dimension, sd::LongType dimensionLength,
                                     sd::LongType const* tadShapeInfo, sd::LongType const* tadOffsets,
                                     sd::LongType const* tadShapeInfoZ, sd::LongType const* tadOffsetsZ) {
  auto stream = lc->getCudaStream();

  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto yType = sd::ArrayOptions::dataType(hScalarShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);

  dim3 launchDims = getLaunchDims("scalarScan");


  if (xType != yType || xType != zType) {
    std::string errorMessage;
    errorMessage += "NativeOpExecutioner::execScalar requires both X & Y to have same data type";
    errorMessage += "X data type: ";
    errorMessage += sd::DataTypeUtils::asString(xType);
    errorMessage += ", Y data type: ";
    errorMessage += sd::DataTypeUtils::asString(yType);
    errorMessage += ", Z data type: ";
    errorMessage += sd::DataTypeUtils::asString(zType);
    THROW_EXCEPTION(errorMessage.c_str());
  }

  if (sd::DataTypeUtils::isS(xType) || sd::DataTypeUtils::isS(yType) || sd::DataTypeUtils::isS(zType)) {
    THROW_EXCEPTION(
        "NativeOpExecutioner::execScalar:: unable to execute on strings. Please write logic higher level in each op "
        "for the string data type.")
  }
  if (sd::scalar_operands::validateAlongDimension("NativeOpExecutioner::execScalar", hXShapeInfo, hScalarShapeInfo,
                                                  hZShapeInfo, dimension, dimensionLength) == 0)
    return;

  BUILD_SINGLE_SELECTOR_THRICE(
      xType, functions::scalar::ScalarTransform,
      ::executeCudaAlongDimension(launchDims, stream, opNum, dX, dXShapeInfo, dZ, dZShapeInfo, dScalars, extraParams,
                                  dimension, dimensionLength, tadShapeInfo, tadOffsets, tadShapeInfoZ, tadOffsetsZ),
      SD_COMMON_TYPES);
}

////////////////////////////////////////////////////////////////////////
