/* ******************************************************************************
 *
 * Scalar operations - BOOL TYPES ONLY (non-TAD version)
 * Uses ScalarBoolTransform with BUILD_DOUBLE_SELECTOR (X input type, Z=bool output)
 *
 ******************************************************************************/

#include <array/DataTypeUtils.h>

#include <execution/Threads.h>
#include <legacy/NativeOpExecutioner.h>
#include <loops/scalar_bool.h>
#include <system/env_functions.h>
#include <system/op_boilerplate.h>
#include <types/types.h>

#include <algorithm>

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
}  // namespace sd

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execScalarBool(sd::LaunchContext *lc, int opNum, const void *hX, const sd::LongType *hXShapeInfo,
                                         const void *dX, const sd::LongType *dXShapeInfo, void *hZ,
                                         const sd::LongType *hZShapeInfo, void *dZ, const sd::LongType *dZShapeInfo,
                                         const void *hScalar, const sd::LongType *hScalarShapeInfo, const void *dScalar,
                                         const sd::LongType *dScalarShapeInfo, void *extraParams, bool allowParallelism) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto yType = sd::ArrayOptions::dataType(hScalarShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);

  // The kernel reads the scalar through X's type and writes BOOL.
  if (xType != yType || zType != sd::DataType::BOOL) {
    std::string errorMessage =
        "NativeOpExecutioner::execScalarBool requires X and Y to share a data type and Z to be BOOL: X=";
    errorMessage += sd::DataTypeUtils::asString(xType);
    errorMessage += ", Y=";
    errorMessage += sd::DataTypeUtils::asString(yType);
    errorMessage += ", Z=";
    errorMessage += sd::DataTypeUtils::asString(zType);
    THROW_EXCEPTION(errorMessage.c_str());
  }

  auto zLen = shape::length(hZShapeInfo);
  if (!allowParallelism || zLen <= 1024) {
    BUILD_DOUBLE_SELECTOR(xType, zType, functions::scalar::ScalarBoolTransform,
                          ::transform(opNum, hX, hXShapeInfo, hZ, hZShapeInfo, hScalar, extraParams, 0, zLen),
                          SD_COMMON_TYPES, SD_BOOL_TYPES);
    return;
  }
  const sd::LongType envMax = std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::env_maxMasterThreads()));
  const sd::LongType physMax = std::min<sd::LongType>(16, envMax);
  struct SpinCtx {
    sd::DataType xType;
    sd::DataType zType;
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
      BUILD_DOUBLE_SELECTOR(
          c->xType, c->zType, functions::scalar::ScalarBoolTransform,
          ::transform(c->opNum, c->hX, c->hXShapeInfo, c->hZ, c->hZShapeInfo, c->hScalar, c->extraParams, start, stop),
          SD_COMMON_TYPES, SD_BOOL_TYPES);
    }
  };
  const int numTasks = static_cast<int>(std::min<sd::LongType>(
      (zLen <= 65536) ? std::min<sd::LongType>(8, physMax) : physMax, std::max<sd::LongType>(2, zLen / 1024)));
  if (numTasks > 1) {
    SpinCtx ctx{xType, zType, opNum, hX, hXShapeInfo, hZ, hZShapeInfo, hScalar, extraParams, zLen, numTasks};
    const bool ran = (zLen <= 65536) ? sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)
                                     : sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx);
    if (ran) return;
  }

  auto func = PRAGMA_THREADS_FOR {
    BUILD_DOUBLE_SELECTOR(xType, zType, functions::scalar::ScalarBoolTransform,
                          ::transform(opNum, hX, hXShapeInfo, hZ, hZShapeInfo, hScalar, extraParams, start, stop),
                          SD_COMMON_TYPES, SD_BOOL_TYPES);
  };

  samediff::Threads::parallel_for(func, 0, zLen, 1, std::min<sd::LongType>(physMax, std::max<sd::LongType>(1, zLen / 1024)));
}
