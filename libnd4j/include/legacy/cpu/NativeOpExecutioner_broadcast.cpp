/* ******************************************************************************
 *
 * Broadcast operations (non-integer) - uses SD_COMMON_TYPES
 *
 ******************************************************************************/

// Selective rendering - MUST be included before types.h to define HAS_* flags
#include <system/selective_rendering/core.h>
#include <system/selective_rendering/bool_types.h>
#include <system/selective_rendering/float_types.h>
#include <system/selective_rendering/bfloat_types.h>
#include <system/selective_rendering/int_types.h>
#include <system/selective_rendering/uint_types.h>

#include <execution/Threads.h>
#include <helpers/LoopKind.h>
#include <legacy/NativeOpExecutioner.h>
#include <loops/broadcasting.h>
#include <loops/broadcasting_bool.h>
#include <system/env_functions.h>
#include <types/types.h>

#include <algorithm>

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
}  // namespace sd

namespace {

template <typename Fn>
static void bcRunSpinOrParallelTad_(sd::LongType numTads, sd::LongType totalElems, Fn&& fn) {
  if (numTads <= 1 || totalElems <= 4096) {
    if (numTads > 0) fn(0, numTads);
    return;
  }
  const sd::LongType envMax = std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::env_maxMasterThreads()));
  const sd::LongType physMax = std::min<sd::LongType>(16, envMax);
  struct SpinCtx {
    Fn* fn;
    sd::LongType numTads;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->numTads / c->numTasks;
    const sd::LongType rem = c->numTads % c->numTasks;
    const sd::LongType start = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType stop = start + base + (taskId < rem ? 1 : 0);
    if (start < stop) (*c->fn)(start, stop);
  };
  if (totalElems <= 65536) {
    const int numTasks = static_cast<int>(std::min<sd::LongType>({numTads, physMax, 8, std::max<sd::LongType>(2, totalElems / 4096)}));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, numTads, numTasks};
      if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  } else {
    const int numTasks = static_cast<int>(std::min<sd::LongType>({numTads, physMax, std::max<sd::LongType>(2, totalElems / 4096)}));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, numTads, numTasks};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_tad(func, 0, numTads, 1, std::min<sd::LongType>(numTads, physMax));
}

}  // namespace

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execBroadcast(sd::LaunchContext *lc, int opNum, const void *hX,
                                        const sd::LongType *hXShapeInfo, const void *dX,
                                        const sd::LongType *dXShapeInfo, const void *hY,
                                        const sd::LongType *hYShapeInfo, const void *dY,
                                        const sd::LongType *dYShapeInfo, void *hZ, const sd::LongType *hZShapeInfo,
                                        void *dZ, const sd::LongType *dZShapeInfo, sd::LongType *dimension, sd::LongType dimensionLength,
                                        const sd::LongType *tadOnlyShapeInfo, const sd::LongType *tadOffsets,
                                        const sd::LongType *tadOnlyShapeInfoZ, const sd::LongType *tadOffsetsZ) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto yType = sd::ArrayOptions::dataType(hYShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);

  // BUILD_SINGLE_SELECTOR_THRICE below instantiates Broadcast<T,T,T> from xType alone and reads/writes
  // hY/hZ as that same T, so a caller-side X/Y dtype mismatch is not a type error: it is a raw
  // reinterpret of Y's bytes as X's type (e.g. an un-cast INT64 weight read as FLOAT32), which produces
  // silently wrong finite output rather than a crash. Fail closed the same way execBroadcastBool already
  // does for this operand pair, instead of letting it corrupt data.
  if (!sd::env_isExperimentalBuild())
    if ((yType != xType && yType != sd::DataType::BOOL) || xType != zType) {
      std::string dtMsg = std::string("NativeOpExecutioner::execBroadcast both operands must have same data type") +
                           "; Expected: [" + sd::DataTypeUtils::asString(xType) + "]; Actual: [" +
                           sd::DataTypeUtils::asString(xType) + ", " + sd::DataTypeUtils::asString(yType) + "]";
      THROW_EXCEPTION(dtMsg.c_str());
    }

  auto loopKind = sd::LoopKind::deduceKindOfLoopBroadcast(hXShapeInfo, hYShapeInfo, hZShapeInfo);
  sd::LongType numTads = shape::tensorsAlongDimension(hXShapeInfo, dimension, dimensionLength);
  bcRunSpinOrParallelTad_(numTads, shape::length(hZShapeInfo), [&](sd::LongType start, sd::LongType stop) {
    BUILD_SINGLE_SELECTOR_THRICE(
        xType, functions::broadcast::Broadcast,
        ::exec(opNum, hX, hXShapeInfo, hY, hYShapeInfo, hZ, hZShapeInfo, dimension, dimensionLength, tadOnlyShapeInfo,
               tadOffsets, tadOnlyShapeInfoZ, tadOffsetsZ, loopKind, start, stop),
        SD_COMMON_TYPES);
  });
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execBroadcast(sd::LaunchContext *lc, const int opNum, const void *hX,
                                        const sd::LongType *hXShapeInfo, const void *dX,
                                        const sd::LongType *dXShapeInfo, const void *hY,
                                        const sd::LongType *hYShapeInfo, const void *dY,
                                        const sd::LongType *dYShapeInfo, void *hZ, const sd::LongType *hZShapeInfo,
                                        void *dZ, const sd::LongType *dZShapeInfo) {

  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto yType = sd::ArrayOptions::dataType(hYShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);

  // See the sibling execBroadcast overload above: BUILD_SINGLE_SELECTOR_THRICE assumes X/Y/Z share one
  // dtype and reinterprets Y/Z's raw bytes as xType when they do not. Fail closed instead of corrupting.
  if (!sd::env_isExperimentalBuild())
    if ((yType != xType && yType != sd::DataType::BOOL) || xType != zType) {
      std::string dtMsg = std::string("NativeOpExecutioner::execBroadcast both operands must have same data type") +
                           "; Expected: [" + sd::DataTypeUtils::asString(xType) + "]; Actual: [" +
                           sd::DataTypeUtils::asString(xType) + ", " + sd::DataTypeUtils::asString(yType) + "]";
      THROW_EXCEPTION(dtMsg.c_str());
    }

  BUILD_SINGLE_SELECTOR_THRICE(xType, functions::broadcast::Broadcast,
                               ::exec(opNum, hX, hXShapeInfo, hY, hYShapeInfo, hZ, hZShapeInfo), SD_COMMON_TYPES);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execBroadcastBool(sd::LaunchContext *lc, int opNum, const void *hX,
                                            const sd::LongType *hXShapeInfo, const void *dX,
                                            const sd::LongType *dXShapeInfo, const void *hY,
                                            const sd::LongType *hYShapeInfo, const void *dY,
                                            const sd::LongType *dYShapeInfo, void *hZ, const sd::LongType *hZShapeInfo,
                                            void *dZ, const sd::LongType *dZShapeInfo, void *extraParams,
                                            sd::LongType *dimension, sd::LongType dimensionLength, const sd::LongType *tadOnlyShapeInfo,
                                            const sd::LongType *tadOffsets, const sd::LongType *tadOnlyShapeInfoZ,
                                            const sd::LongType *tadOffsetsZ) {

  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  auto xLen = shape::length(hXShapeInfo);
  auto yLen = shape::length(hYShapeInfo);
  auto numTads = (yLen > 0) ? (xLen / yLen) : 0;

  bcRunSpinOrParallelTad_(numTads, xLen, [&](sd::LongType start, sd::LongType stop) {
    BUILD_DOUBLE_SELECTOR(
        xType, zType, functions::broadcast::BroadcastBool,
        ::exec(opNum, hX, hXShapeInfo, hY, hYShapeInfo, hZ, hZShapeInfo, extraParams, dimension, dimensionLength,
               tadOnlyShapeInfo, tadOffsets, tadOnlyShapeInfoZ, tadOffsetsZ, start, stop),
        SD_COMMON_TYPES, SD_BOOL_TYPES);
  });

}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execBroadcastBool(sd::LaunchContext *lc, const int opNum, const void *hX,
                                            const sd::LongType *hXShapeInfo, const void *dX,
                                            const sd::LongType *dXShapeInfo, const void *hY,
                                            const sd::LongType *hYShapeInfo, const void *dY,
                                            const sd::LongType *dYShapeInfo, void *hZ, const sd::LongType *hZShapeInfo,
                                            void *dZ, const sd::LongType *dZShapeInfo, void *extraParams) {

  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  BUILD_DOUBLE_SELECTOR(xType, zType, functions::broadcast::BroadcastBool,
                        ::exec(opNum, hX, hXShapeInfo, hY, hYShapeInfo, hZ, hZShapeInfo, extraParams), SD_COMMON_TYPES,
                        SD_BOOL_TYPES);
}
