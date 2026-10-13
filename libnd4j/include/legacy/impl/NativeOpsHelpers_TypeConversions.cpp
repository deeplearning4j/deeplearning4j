/* ******************************************************************************
*
*
* This program and the accompanying materials are made available under the
* terms of the Apache License, Version 2.0 which is available at
* https://www.apache.org/licenses/LICENSE-2.0.
*
*  See the NOTICE file distributed with this work for additional
*  information regarding copyright ownership.
* Unless required by applicable law or agreed to in writing,
* software distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See
* the License for the specific language governing permissions and limitations
* under the License.
*
* SPDX-License-Identifier: Apache-2.0
******************************************************************************/

// On Windows, include windows.h early so _WINDOWS_ is defined before types.h
// constexpr alias guards are evaluated (avoids BOOL/INT64/etc. typedef conflicts)
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <helpers/ConstantTadHelper.h>
#include <legacy/NativeOps.h>
#include <ops/declarable/OpRegistrator.h>

#include "execution/Threads.h"
#include "helpers/OpTracker.h"


#include <fcntl.h>

#include <helpers/BlasHelper.h>
#include <helpers/helper_ptrmap.h>
#include <helpers/logger.h>
#include <legacy/NativeOpExecutioner.h>
#include <legacy/NativeOps.h>
#include <loops/type_conversions.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/transforms.h>
#include <stdio.h>
#include <stdlib.h>
#include <types/float8.h>
#include <types/types.h>
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>

#else
#include <helpers/mman.h>
#include <io.h>
#endif
#include <errno.h>
#include <sys/types.h>


extern bool experimentalSupport; // Defined in NativeOpsHelpers_Arrays.cpp

// External references to allocation tracking variables (defined in NativeOpsHelpers_Arrays.cpp and NativeOpsHelpers_DataBuffers.cpp)
extern std::atomic<size_t> g_opaqueArrayCount;
extern std::atomic<size_t> g_opaqueArrayBytes;
extern std::mutex g_opaqueArrayMutex;

extern std::atomic<size_t> g_dataBufferCount;
extern std::atomic<size_t> g_dataBufferBytes;
extern std::mutex g_dataBufferMutex;


#include <execution/Threads.h>
#include <graph/Context.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/DebugHelper.h>

#include <ops/declarable/OpRegistrator.h>
#include <ops/specials.h>
#include <system/Environment.h>
#ifdef CPU_FEATURES
#include <cpuinfo_x86.h>
#endif
#include <array/DataType.h>
#include <array/DataTypeUtils.h>

#include <limits>
#include <string>


namespace {

// convertTypes() ordinals come from the JVM side's org.nd4j.linalg.api.buffer.DataTypeEx enum,
// NOT sd::DataType. Decoding them with sd::DataTypeUtils::fromInt() (as if they were sd::DataType
// ordinals) silently maps callers onto the wrong conversion (e.g. ordinal 7 is DataTypeEx.DOUBLE).
//   FLOAT8=0 INT8=1 UINT8=2 FLOAT16=3 INT16=4 UINT16=5 FLOAT=6 DOUBLE=7 THRESHOLD=8 FTHRESHOLD=9
constexpr int kExFloat8 = 0;
constexpr int kExInt8 = 1;
constexpr int kExUint8 = 2;
constexpr int kExFloat16 = 3;
constexpr int kExInt16 = 4;
constexpr int kExUint16 = 5;
constexpr int kExFloat32 = 6;
constexpr int kExDouble = 7;
constexpr int kExThreshold = 8;
constexpr int kExFthreshold = 9;

const char *dataTypeExName(int ex) {
  switch (ex) {
    case kExFloat8: return "FLOAT8";
    case kExInt8: return "INT8";
    case kExUint8: return "UINT8";
    case kExFloat16: return "FLOAT16";
    case kExInt16: return "INT16";
    case kExUint16: return "UINT16";
    case kExFloat32: return "FLOAT";
    case kExDouble: return "DOUBLE";
    case kExThreshold: return "THRESHOLD";
    case kExFthreshold: return "FTHRESHOLD";
    default: return "UNKNOWN";
  }
}

void throwConversionError(int srcEx, int dstEx, const char *reason) {
  std::string msg = std::string("convertTypes: DataTypeEx ") + dataTypeExName(srcEx) + "(" + std::to_string(srcEx) +
                    ") -> " + dataTypeExName(dstEx) + "(" + std::to_string(dstEx) + "): " + reason;
  THROW_EXCEPTION(msg.c_str());
}

bool isThresholdEx(int ex) { return ex == kExThreshold || ex == kExFthreshold; }

// Plain element DataTypeEx -> sd::DataType. UNKNOWN for the threshold encodings.
sd::DataType elementTypeOf(int ex) {
  switch (ex) {
#ifdef HAS_FLOAT8
    // E4M3FN (1 sign, 4 exp bias=7, 3 mantissa, no Inf, NaN=0x7F/0xFF): sd::float8 /
    // sd::DataType::FLOAT8, see types/float8.h. This is the only FP8 encoding DataTypeEx.FLOAT8
    // (ordinal 0) maps to; there is no DataTypeEx ordinal for E5M2.
    case kExFloat8: return sd::DataType::FLOAT8;
#endif
    case kExInt8: return sd::DataType::INT8;
    case kExUint8: return sd::DataType::UINT8;
    case kExFloat16: return sd::DataType::HALF;
    case kExInt16: return sd::DataType::INT16;
    case kExUint16: return sd::DataType::UINT16;
    case kExFloat32: return sd::DataType::FLOAT32;
    case kExDouble: return sd::DataType::DOUBLE;
    default: return sd::DataType::UNKNOWN;
  }
}

// Residency of both operands. On CUDA, device/managed memory converts on the device on the
// caller's stream; host memory (e.g. CudaThreshold's host-side encode buffers) converts on the
// host. Mixed residency is rejected rather than guessed. CPU and Vulkan always pass host memory
// (VulkanDataBuffer::addressPointer() is the synchronized host primary).
bool resolveDeviceResidency(int srcEx, int dstEx, void *hx, void *hz) {
#if defined(SD_CUDA)
  const bool xOnDevice = sd::TypeCast::isDeviceResident(hx, "source");
  const bool zOnDevice = sd::TypeCast::isDeviceResident(hz, "target");
  if (xOnDevice != zOnDevice) {
    throwConversionError(srcEx, dstEx,
                         xOnDevice ? "source is device memory but target is host memory; both buffers must be "
                                     "device-resident or both host-resident"
                                   : "source is host memory but target is device memory; both buffers must be "
                                     "device-resident or both host-resident");
  }
  return xOnDevice;
#else
  (void)srcEx;
  (void)dstEx;
  (void)hx;
  (void)hz;
  return false;
#endif
}

struct ConvertArgs {
  sd::Pointer *extras = nullptr;
  void *x = nullptr;
  sd::LongType N = 0;
  void *z = nullptr;
  bool onDevice = false;
  bool flexible = false;
  bool dispatched = false;
};

// Selector targets. `dispatched` turns a pair/type filtered out by selective rendering (the
// generated selector silently skips it) into a loud failure instead of a silent no-op.
template <typename S, typename T>
void convertElementsEx(ConvertArgs &a) {
  a.dispatched = true;
#if defined(SD_CUDA)
  if (a.onDevice) {
    sd::TypeCast::convertGenericCuda<S, T>(a.extras, a.x, a.N, a.z);
    return;
  }
#endif
  sd::TypeCast::convertGeneric<S, T>(nullptr, a.x, a.N, a.z);
}

#ifdef HAS_FLOAT8
// FLOAT8 (E4M3) is deliberately excluded from SD_NUMERIC_TYPES/SD_COMMON_TYPES to avoid template
// explosion across every op (see types.h), so it needs its own dispatch here -- the same scoping
// ops/declarable/helpers/{cpu,cuda}/assign.cpp(.cu) already use for the cast op's FP8 branches.
// convertElementsEx<S,T> itself is backend-generic (host convertGeneric is header-inline and
// instantiates anywhere; the CUDA path requires convertGenericCuda<S,T> to have been explicitly
// instantiated in loops/cuda/type_conversions.cu for these exact pairs).
template <typename X>
void convertToFloat8Ex(ConvertArgs &a) { convertElementsEx<X, sd::float8>(a); }

template <typename Z>
void convertFromFloat8Ex(ConvertArgs &a) { convertElementsEx<sd::float8, Z>(a); }

// Returns true (with args.dispatched set by convertElementsEx) when either side is FLOAT8;
// false when neither side is FLOAT8 so the caller falls through to the plain numeric dispatch.
//
// Deliberately NOT BUILD_SINGLE_SELECTOR(..., SD_NUMERIC_TYPES): that macro expands to a switch
// with a case -- and therefore a convertToFloat8Ex<T>/convertFromFloat8Ex<T> instantiation -- for
// every one of the 12 SD_NUMERIC_TYPES (including BFLOAT16/INT32/INT64/UINT32/UINT64, which
// DataTypeEx has no ordinal for). On CUDA each case's device branch calls
// TypeCast::convertGenericCuda<T, sd::float8>, which only has explicit instantiations (in
// loops/cuda/type_conversions.cu) for the 7 types elementTypeOf() can actually produce; the other 5
// would reference a never-defined symbol and fail to link even though no DataTypeEx value can ever
// select them at runtime. A manual switch over exactly elementTypeOf()'s plain-type range keeps the
// instantiation set and the link requirement identical.
bool convertFp8Ex(sd::DataType srcType, sd::DataType dstType, ConvertArgs &args) {
  if (srcType == sd::DataType::FLOAT8 && dstType == sd::DataType::FLOAT8) {
    convertElementsEx<sd::float8, sd::float8>(args);
    return true;
  }
  if (dstType == sd::DataType::FLOAT8) {
    switch (srcType) {
      case sd::DataType::INT8: convertToFloat8Ex<SignedChar>(args); return true;
      case sd::DataType::UINT8: convertToFloat8Ex<UnsignedChar>(args); return true;
      case sd::DataType::HALF: convertToFloat8Ex<float16>(args); return true;
      case sd::DataType::INT16: convertToFloat8Ex<Int16Type>(args); return true;
      case sd::DataType::UINT16: convertToFloat8Ex<UInt16Type>(args); return true;
      case sd::DataType::FLOAT32: convertToFloat8Ex<float>(args); return true;
      case sd::DataType::DOUBLE: convertToFloat8Ex<double>(args); return true;
      default: return false;
    }
  }
  if (srcType == sd::DataType::FLOAT8) {
    switch (dstType) {
      case sd::DataType::INT8: convertFromFloat8Ex<SignedChar>(args); return true;
      case sd::DataType::UINT8: convertFromFloat8Ex<UnsignedChar>(args); return true;
      case sd::DataType::HALF: convertFromFloat8Ex<float16>(args); return true;
      case sd::DataType::INT16: convertFromFloat8Ex<Int16Type>(args); return true;
      case sd::DataType::UINT16: convertFromFloat8Ex<UInt16Type>(args); return true;
      case sd::DataType::FLOAT32: convertFromFloat8Ex<float>(args); return true;
      case sd::DataType::DOUBLE: convertFromFloat8Ex<double>(args); return true;
      default: return false;
    }
  }
  return false;
}
#endif  // HAS_FLOAT8

// FTHRESHOLD (host): z[2] carries a ratio; the effective threshold is max|x| - max|x| * ratio,
// the CpuFlexibleThreshold boundary its element count was taken with. Compiled for every backend
// that admits loops/impl/type_conversions.cpp (CPU, CUDA, and -- since MainBuildFlow.cmake adds it
// to the Vulkan loop allowlist -- Vulkan); it is plain host scalar-loop code over raw pointers, the
// same category as the TypeCast::convertGeneric host path every other Vulkan convertTypes element
// conversion already uses.
template <typename T>
void resolveFlexibleThresholdHost(const void *dx, sd::LongType N, void *dz) {
  auto x = reinterpret_cast<const T *>(dx);
  auto z = reinterpret_cast<int *>(dz);
  auto func = PRAGMA_REDUCE_DOUBLE {
    double localMax = 0.0;
    for (auto e = start; e < stop; e++) {
      const double v = sd::math::sd_abs<double, double>(static_cast<double>(x[e]));
      if (v > localMax) localMax = v;
    }
    return localMax;
  };
  const double amax = samediff::Threads::parallel_double(func, LAMBDA_AD { return _old > _new ? _old : _new; }, 0, N);
  sd::FloatBits ratio, effective;
  ratio.i_ = z[2];
  const float famax = static_cast<float>(amax);
  effective.f_ = famax - famax * ratio.f_;
  z[2] = effective.i_;
}

template <typename T>
void encodeThresholdEx(ConvertArgs &a) {
  a.dispatched = true;
#if defined(SD_CUDA)
  if (a.onDevice) {
    sd::TypeCast::convertToThresholdCuda<T>(a.extras, a.x, a.N, a.z, a.flexible);
    return;
  }
#endif
  if (a.flexible) resolveFlexibleThresholdHost<T>(a.x, a.N, a.z);
  sd::TypeCast::convertToThreshold<T>(nullptr, a.x, a.N, a.z);
}

// THRESHOLD and FTHRESHOLD share the decoded format: the encoder stores the effective threshold.
template <typename T>
void decodeThresholdEx(ConvertArgs &a) {
  a.dispatched = true;
#if defined(SD_CUDA)
  if (a.onDevice) {
    sd::TypeCast::convertFromThresholdCuda<T>(a.extras, a.x, a.N, a.z);
    return;
  }
#endif
  sd::TypeCast::convertFromThreshold<T>(nullptr, a.x, a.N, a.z);
}

}  // namespace

/*
 * TypeDef:
 *     void convertTypes(Pointer *extras, int srcType, Pointer hX, long N, int dstType, Pointer hZ);
 *
 * srcType/dstType are org.nd4j.linalg.api.buffer.DataTypeEx ordinals (see constants above), not
 * sd::DataType ordinals. N is the element count of the plain (non-encoded) side.
 *
 * Contract:
 *   - INT8/UINT8/FLOAT16/INT16/UINT16/FLOAT/DOUBLE: every pair converts element-wise (same type = copy).
 *   - FLOAT8 (E4M3FN, sd::float8, see types/float8.h) converts element-wise with every type above,
 *     round-to-nearest-even, via the same sd::float8_e4m3 encode/decode every other FLOAT8 use in
 *     this codebase (assign/cast, fp8_quantize) shares. Requires HAS_FLOAT8 (always on unless a
 *     selective build excludes DataType ordinal 2); otherwise FLOAT8 ordinals fail through the error
 *     context same as any other not-compiled-in type.
 *   - THRESHOLD/FTHRESHOLD encode from FLOAT16/FLOAT/DOUBLE (int32 wire format, residual updated in
 *     the source) and decode into FLOAT16/FLOAT/DOUBLE (accumulated into the target).
 *   - threshold<->threshold, unknown ordinals, null buffers, mixed host/device residency and
 *     in-place conversion between different types fail through the error context (lastErrorCode).
 *
 * Backends:
 *   - CPU:    extras == nullptr, host pointers, host loops / host threshold helpers.
 *   - CUDA:   extras == {nullptr, cudaStream_t}; device (or managed) buffers convert on the device on
 *             that stream without host synchronization; host buffers convert on the host. FLOAT8
 *             pairs are explicitly instantiated in loops/cuda/type_conversions.cu (not part of the
 *             SD_COMMON_TYPES x SD_COMMON_TYPES matrix); on-device FLOAT8 never falls back to host.
 *   - Vulkan: extras == nullptr, host primary buffers; element (including FLOAT8) and threshold
 *             conversions all run on the host -- the same TypeCast::convertGeneric /
 *             convertToThreshold / convertFromThreshold path, now admitted into the Vulkan build via
 *             the loops/impl allowlist in MainBuildFlow.cmake (previously loops/impl/*.cpp was fully
 *             excluded, which is why THRESHOLD/FTHRESHOLD used to be rejected here).
 */
void convertTypes(sd::Pointer *extras, int srcTypeInt, sd::Pointer hX, sd::LongType N, int destType, sd::Pointer hZ) {
  try {
    auto hx = reinterpret_cast<void *>(hX);
    auto hz = reinterpret_cast<void *>(hZ);

    if (srcTypeInt < kExFloat8 || srcTypeInt > kExFthreshold || destType < kExFloat8 || destType > kExFthreshold)
      throwConversionError(srcTypeInt, destType, "unknown DataTypeEx ordinal");
    if (N < 0) throwConversionError(srcTypeInt, destType, "negative element count");
    if (N == 0) return;
    if (hx == nullptr || hz == nullptr) throwConversionError(srcTypeInt, destType, "null source or target buffer");
#ifndef HAS_FLOAT8
    if (srcTypeInt == kExFloat8 || destType == kExFloat8)
      throwConversionError(srcTypeInt, destType, "FLOAT8 is not compiled into this build (selective types)");
#endif

    const bool srcEncoded = isThresholdEx(srcTypeInt);
    const bool dstEncoded = isThresholdEx(destType);
    if (srcEncoded && dstEncoded)
      throwConversionError(srcTypeInt, destType, "conversion between threshold encodings is not defined");

    if (srcEncoded || dstEncoded) {
      if (N > static_cast<sd::LongType>(std::numeric_limits<int>::max()))
        throwConversionError(srcTypeInt, destType, "threshold encoding is limited to 2^31-1 elements (int32 format)");
      if (hx == hz) throwConversionError(srcTypeInt, destType, "threshold encode/decode cannot run in place");

      const int plainEx = dstEncoded ? srcTypeInt : destType;
      const sd::DataType plainType = elementTypeOf(plainEx);
      if (plainType != sd::DataType::HALF && plainType != sd::DataType::FLOAT32 && plainType != sd::DataType::DOUBLE)
        throwConversionError(srcTypeInt, destType, "threshold encodings require a FLOAT16, FLOAT or DOUBLE side");

      ConvertArgs args;
      args.extras = extras;
      args.x = hx;
      args.N = N;
      args.z = hz;
      args.onDevice = resolveDeviceResidency(srcTypeInt, destType, hx, hz);
      args.flexible = srcTypeInt == kExFthreshold || destType == kExFthreshold;
      if (dstEncoded) {
        BUILD_SINGLE_SELECTOR(plainType, encodeThresholdEx, (args), SD_FLOAT_TYPES);
      } else {
        BUILD_SINGLE_SELECTOR(plainType, decodeThresholdEx, (args), SD_FLOAT_TYPES);
      }
      if (!args.dispatched)
        throwConversionError(srcTypeInt, destType, "element type is not compiled into this build (selective types)");
      return;
    }

    if (hx == hz) {
      if (srcTypeInt == destType) return;
      throwConversionError(srcTypeInt, destType, "in-place conversion between different types is not supported");
    }

    ConvertArgs args;
    args.extras = extras;
    args.x = hx;
    args.N = N;
    args.z = hz;
    args.onDevice = resolveDeviceResidency(srcTypeInt, destType, hx, hz);

    const sd::DataType srcDt = elementTypeOf(srcTypeInt);
    const sd::DataType dstDt = elementTypeOf(destType);
    bool fp8Handled = false;
#ifdef HAS_FLOAT8
    fp8Handled = convertFp8Ex(srcDt, dstDt, args);
#endif
    if (!fp8Handled) {
      BUILD_DOUBLE_SELECTOR(srcDt, dstDt, convertElementsEx, (args), SD_NUMERIC_TYPES, SD_NUMERIC_TYPES);
    }
    if (!args.dispatched)
      throwConversionError(srcTypeInt, destType, "type pair is not compiled into this build (selective types)");
  } catch (std::exception &e) {
    safeSetErrorContext(1, e.what());
  }
}
