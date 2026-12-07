/* ******************************************************************************
 *
 * Integer-only operations - uses ONLY integer types
 *
 ******************************************************************************/

// Selective rendering - MUST be included before types.h to define HAS_* flags
// Note: DataTypeUtils.h->logger.h uses SD_COMMON_TYPES, so we need all core types
#include <system/selective_rendering/core.h>
#include <system/selective_rendering/bool_types.h>
#include <system/selective_rendering/float_types.h>
#include <system/selective_rendering/bfloat_types.h>
#include <system/selective_rendering/int_types.h>
#include <system/selective_rendering/uint_types.h>

#include <array/DataTypeUtils.h>
#include <execution/Threads.h>
#include <helpers/LoopKind.h>
#include <legacy/NativeOpExecutioner.h>
#include <loops/broadcasting_int.h>
#include <loops/pairwise_int.h>
#include <loops/scalar_int.h>
#include <system/env_functions.h>
#include <types/types.h>

#include <algorithm>

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
}  // namespace sd

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execBroadcastInt(sd::LaunchContext *lc, const int opNum, const void *hX,
                                           const sd::LongType *hXShapeInfo, const void *dX,
                                           const sd::LongType *dXShapeInfo, const void *hY,
                                           const sd::LongType *hYShapeInfo, const void *dY,
                                           const sd::LongType *dYShapeInfo, void *hZ, const sd::LongType *hZShapeInfo,
                                           void *dZ, const sd::LongType *dZShapeInfo) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto yType = sd::ArrayOptions::dataType(hYShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);


  if (xType != yType || xType != zType) {
    std::string dtMsg = std::string("NativeOpExecutioner::execBroadcastInt") + "; Expected: [" + sd::DataTypeUtils::asString(zType) + "]; Actual: [" + sd::DataTypeUtils::asString(xType) + ", " + sd::DataTypeUtils::asString(yType) + "]";
    THROW_EXCEPTION(dtMsg.c_str());
  }

  if (!sd::DataTypeUtils::isZ(zType)) {
    std::string dtMsg = std::string("NativeOpExecutioner::execBroadcastInt requires integer data type") + "; Actual: [" + sd::DataTypeUtils::asString(zType) + "]";
    THROW_EXCEPTION(dtMsg.c_str());
  }
  BUILD_SINGLE_SELECTOR(xType, functions::broadcast::BroadcastInt,
                        ::exec(opNum, hX, hXShapeInfo, hY, hYShapeInfo, hZ, hZShapeInfo), SD_INTEGER_TYPES);
}

////////////////////////////////////////////////////////////////////////
// execPairwiseIntTransform moved to NativeOpExecutioner_pairwise_int.cpp
////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execScalarInt(sd::LaunchContext *lc, int opNum, const void *hX,
                                        const sd::LongType *hXShapeInfo, const void *dX,
                                        const sd::LongType *dXShapeInfo, void *hZ, const sd::LongType *hZShapeInfo,
                                        void *dZ, const sd::LongType *dZShapeInfo, const void *hScalar,
                                        const sd::LongType *hSscalarShapeInfo, const void *dScalar,
                                        const sd::LongType *dSscalarShapeInfo, void *extraParams,
                                        bool allowParallelism) {

  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto yType = sd::ArrayOptions::dataType(hSscalarShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  // One integer storage type for every operand: the kernel reads the scalar
  // and writes z through X's type.
  if (!sd::DataTypeUtils::isZ(zType) || xType != yType || xType != zType) {
    std::string errorMessage;
    errorMessage += "NativeOpExecutioner::execScalarInt requires X, Y and Z to share one integer data type: ";
    errorMessage += "X data type: ";
    errorMessage += sd::DataTypeUtils::asString(xType);
    errorMessage += ", Y data type: ";
    errorMessage += sd::DataTypeUtils::asString(yType);
    errorMessage += ", Z data type: ";
    errorMessage += sd::DataTypeUtils::asString(zType);
    THROW_EXCEPTION(errorMessage.c_str());

  }

  auto zLen = shape::length(hZShapeInfo);
  if (!allowParallelism || zLen <= 1024) {
    BUILD_SINGLE_SELECTOR(xType, functions::scalar::ScalarIntTransform,
                          ::transform(opNum, hX, hXShapeInfo, hZ, hZShapeInfo, hScalar, extraParams, 0, zLen),
                          SD_INTEGER_TYPES);
    return;
  }
  const sd::LongType envMax = std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::env_maxMasterThreads()));
  const sd::LongType physMax = std::min<sd::LongType>(16, envMax);
  struct SpinCtx {
    sd::DataType xType;
    int opNum;
    const void* hX;
    const sd::LongType* hXShapeInfo;
    void* hZ;
    const sd::LongType* hZShapeInfo;
    const void* hScalar;
    void* extraParams;
    sd::LongType zLen;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->zLen / c->numTasks;
    const sd::LongType rem = c->zLen % c->numTasks;
    const sd::LongType start = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType stop = start + base + (taskId < rem ? 1 : 0);
    if (start < stop) {
      BUILD_SINGLE_SELECTOR(
          c->xType, functions::scalar::ScalarIntTransform,
          ::transform(c->opNum, c->hX, c->hXShapeInfo, c->hZ, c->hZShapeInfo, c->hScalar, c->extraParams, start, stop),
          SD_INTEGER_TYPES);
    }
  };
  const int numTasks = static_cast<int>(std::min<sd::LongType>(
      (zLen <= 65536) ? std::min<sd::LongType>(8, physMax) : physMax, std::max<sd::LongType>(2, zLen / 1024)));
  if (numTasks > 1) {
    SpinCtx ctx{xType, opNum, hX, hXShapeInfo, hZ, hZShapeInfo, hScalar, extraParams, zLen, numTasks};
    const bool ran = (zLen <= 65536) ? sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)
                                     : sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx);
    if (ran) return;
  }

  auto func = PRAGMA_THREADS_FOR {
    BUILD_SINGLE_SELECTOR(xType, functions::scalar::ScalarIntTransform,
                          ::transform(opNum, hX, hXShapeInfo, hZ, hZShapeInfo, hScalar, extraParams, start, stop),
                          SD_INTEGER_TYPES);
  };

  samediff::Threads::parallel_for(func, 0, zLen, 1, std::min<sd::LongType>(physMax, std::max<sd::LongType>(1, zLen / 1024)));
}
