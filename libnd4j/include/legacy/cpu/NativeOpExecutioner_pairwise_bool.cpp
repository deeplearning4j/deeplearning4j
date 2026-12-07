/* ******************************************************************************
 *
 * Pairwise operations - BOOL TYPES OUTPUT ONLY
 *
 ******************************************************************************/

#include <system/op_boilerplate.h>

#include <array/DataTypeUtils.h>

#include <execution/Threads.h>
#include <legacy/NativeOpExecutioner.h>
#include <loops/pairwise_bool.h>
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
void NativeOpExecutioner::execPairwiseBoolTransform(sd::LaunchContext *lc, int opNum, const void *hX,
                                                    const sd::LongType *hXShapeInfo, const void *dX,
                                                    const sd::LongType *dXShapeInfo, const void *hY,
                                                    const sd::LongType *hYShapeInfo, const void *dY,
                                                    const sd::LongType *dYShapeInfo, void *hZ,
                                                    const sd::LongType *hZShapeInfo, void *dZ,
                                                    const sd::LongType *dZShapeInfo, void *extraParams) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto yType = sd::ArrayOptions::dataType(hYShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);

  if (zType != sd::DataType::BOOL) {
    std::string errorMessage;
    errorMessage += "NativeOpExecutioner::execPairwiseBoolTransform";
    errorMessage += " zType must be BOOL";
    errorMessage += " zType: ";
    errorMessage += sd::DataTypeUtils::asString(zType);
    THROW_EXCEPTION(errorMessage.c_str());
  }
  // Empty array fast-path: if any operand has a null data pointer or an empty shape,
  // there is nothing to compute. Handles Nd4j.empty() singletons with null data buffers.
  if (hX == nullptr || hY == nullptr || hZ == nullptr
      || shape::isEmptyConst(hZShapeInfo) || shape::length(hZShapeInfo) == 0) {
    return;
  }

  auto zLen = shape::length(hZShapeInfo);
  if (zLen <= 1024) {
    BUILD_DOUBLE_SELECTOR(xType, zType, functions::pairwise_transforms::PairWiseBoolTransform,
                          ::exec(opNum, hX, hXShapeInfo, hY, hYShapeInfo, hZ, hZShapeInfo, extraParams, 0, zLen),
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
    const void* hY;
    const sd::LongType* hYShapeInfo;
    void* hZ;
    const sd::LongType* hZShapeInfo;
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
          c->xType, c->zType, functions::pairwise_transforms::PairWiseBoolTransform,
          ::exec(c->opNum, c->hX, c->hXShapeInfo, c->hY, c->hYShapeInfo, c->hZ, c->hZShapeInfo, c->extraParams, start,
                 stop),
          SD_COMMON_TYPES, SD_BOOL_TYPES);
    }
  };
  const int numTasks = static_cast<int>(std::min<sd::LongType>(
      (zLen <= 65536) ? std::min<sd::LongType>(8, physMax) : physMax, std::max<sd::LongType>(2, zLen / 1024)));
  if (numTasks > 1) {
    SpinCtx ctx{xType, zType, opNum, hX, hXShapeInfo, hY, hYShapeInfo, hZ, hZShapeInfo, extraParams, zLen, numTasks};
    const bool ran = (zLen <= 65536) ? sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)
                                     : sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx);
    if (ran) return;
  }

  auto func = PRAGMA_THREADS_FOR {
    BUILD_DOUBLE_SELECTOR(xType, zType, functions::pairwise_transforms::PairWiseBoolTransform,
                          ::exec(opNum, hX, hXShapeInfo, hY, hYShapeInfo, hZ, hZShapeInfo, extraParams, start, stop),
                          SD_COMMON_TYPES, SD_BOOL_TYPES);
  };

  samediff::Threads::parallel_for(func, 0, zLen, 1, std::min<sd::LongType>(physMax, std::max<sd::LongType>(1, zLen / 1024)));
}
