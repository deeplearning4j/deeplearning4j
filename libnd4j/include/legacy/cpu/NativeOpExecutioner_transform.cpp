/* ******************************************************************************
 *
 * Transform operations - uses SD_COMMON_TYPES, SD_FLOAT_TYPES, SD_BOOL_TYPES, SD_STRING_TYPES
 *
 ******************************************************************************/

// Selective rendering - MUST be included before types.h to define HAS_* flags
// Note: string_types.h removed to reduce file size - strings will be added separately later
#include <system/selective_rendering/core.h>
#include <system/selective_rendering/bool_types.h>
#include <system/selective_rendering/float_types.h>
#include <system/selective_rendering/bfloat_types.h>
#include <system/selective_rendering/int_types.h>
#include <system/selective_rendering/uint_types.h>

#include <array/DataTypeUtils.h>

#include <execution/Threads.h>
#include <legacy/NativeOpExecutioner.h>
#include <ops/declarable/OpRegistrator.h>
#include <loops/transform_any.h>
#include <loops/transform_any_fp8.h>
#include <loops/transform_bool.h>
#include <loops/transform_float.h>
#include <loops/transform_same.h>
#include <loops/transform_strict.h>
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

static inline sd::LongType tfPhysicalThreads_(sd::LongType workItems, sd::LongType minItemsPerThread) {
  if (workItems <= minItemsPerThread) return 1;
  const sd::LongType envMax = std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::env_maxMasterThreads()));
  const sd::LongType physMax = std::min<sd::LongType>(16, envMax);
  const sd::LongType byWork = std::max<sd::LongType>(1, workItems / std::max<sd::LongType>(1, minItemsPerThread));
  return std::max<sd::LongType>(1, std::min<sd::LongType>(physMax, byWork));
}

template <typename Fn>
static void tfRunSpinOrParallelDo_(sd::LongType zLen, bool allowParallelism, Fn&& fn) {
  if (!allowParallelism || zLen <= 1024) {
    fn(0, 1);
    return;
  }
  struct SpinCtx {
    Fn* fn;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    (*c->fn)(static_cast<sd::LongType>(taskId), static_cast<sd::LongType>(c->numTasks));
  };
  if (zLen <= 65536) {
    const int numTasks = static_cast<int>(std::min<sd::LongType>(8, std::max<sd::LongType>(2, zLen / 1024)));
    SpinCtx ctx{&fn, numTasks};
    if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
  } else {
    const int numTasks = static_cast<int>(tfPhysicalThreads_(zLen, 1024));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, numTasks};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }
  const sd::LongType numThreads = tfPhysicalThreads_(zLen, 1024);
  auto func = PRAGMA_THREADS_DO { fn(thread_id, numThreads); };
  samediff::Threads::parallel_do(func, numThreads);
}

}  // namespace

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execTransformFloat(sd::LaunchContext *lc, int opNum, const void *hX,
                                             const sd::LongType *hXShapeInfo, const void *dX,
                                             const sd::LongType *dXShapeInfo, void *hZ, const sd::LongType *hZShapeInfo,
                                             void *dZ, const sd::LongType *dZShapeInfo, void *extraParams) {
  if (sd::ops::OpRegistrator::getInstance().tryInvokeHelperLegacy(
          sd::ops::platforms::LegacyOpFamily::TRANSFORM_FLOAT, opNum, lc,
          hX, hXShapeInfo, dX, hZ, hZShapeInfo, dZ, extraParams)) return;
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  if (!sd::DataTypeUtils::isR(zType))
    THROW_EXCEPTION("NativeOpExecutioner::execTransformFloat requires a floating output type");
  tfRunSpinOrParallelDo_(shape::length(hZShapeInfo), true, [&](sd::LongType thread_id, sd::LongType numThreads) {
    BUILD_DOUBLE_SELECTOR(xType, zType, functions::transform::TransformFloat,
                          ::exec(opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams, thread_id, numThreads),
                          SD_COMMON_TYPES, SD_FLOAT_TYPES);
  });
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execTransformBool(sd::LaunchContext *lc, int opNum, const void *hX,
                                            const sd::LongType *hXShapeInfo, const void *dX,
                                            const sd::LongType *dXShapeInfo, void *hZ, const sd::LongType *hZShapeInfo,
                                            void *dZ, const sd::LongType *dZShapeInfo, void *extraParams) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);

  tfRunSpinOrParallelDo_(shape::length(hZShapeInfo), true, [&](sd::LongType thread_id, sd::LongType numThreads) {
    BUILD_DOUBLE_SELECTOR(xType, zType, functions::transform::TransformBool,
                          ::exec(opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams, thread_id, numThreads),
                          SD_COMMON_TYPES, SD_BOOL_TYPES);
  });
}

#if defined(HAS_FLOAT8)
////////////////////////////////////////////////////////////////////////
// Copies x of any storage type into the FP8 storage type F8 of z.
template <typename F8>
static void execTransformAnyToFp8(sd::DataType xType, int opNum, const void *hX, const sd::LongType *hXShapeInfo,
                                  void *hZ, const sd::LongType *hZShapeInfo, void *extraParams, sd::LongType threadId,
                                  sd::LongType numThreads) {
  if (xType == sd::DataType::FLOAT8) {
    functions::transform::TransformAnyFp8<F8>::template execToFp8<sd::float8>(
        opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams, threadId, numThreads);
  } else if (xType == sd::DataType::FLOAT8_E5M2) {
    functions::transform::TransformAnyFp8<F8>::template execToFp8<sd::float8_e5m2>(
        opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams, threadId, numThreads);
  } else {
    BUILD_SINGLE_SELECTOR(xType, functions::transform::TransformAnyFp8<F8>::template execToFp8,
                          (opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams, threadId, numThreads),
                          SD_COMMON_TYPES);
  }
}

////////////////////////////////////////////////////////////////////////
// Copies x of the FP8 storage type F8 into z of a common type.
template <typename F8>
static void execTransformAnyFromFp8(sd::DataType zType, int opNum, const void *hX, const sd::LongType *hXShapeInfo,
                                    void *hZ, const sd::LongType *hZShapeInfo, void *extraParams,
                                    sd::LongType threadId, sd::LongType numThreads) {
  BUILD_SINGLE_SELECTOR(zType, functions::transform::TransformAnyFp8<F8>::template execFromFp8,
                        (opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams, threadId, numThreads),
                        SD_COMMON_TYPES);
}
#endif

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execTransformAny(sd::LaunchContext *lc, int opNum, const void *hX,
                                           const sd::LongType *hXShapeInfo, const void *dX,
                                           const sd::LongType *dXShapeInfo, void *hZ, const sd::LongType *hZShapeInfo,
                                           void *dZ, const sd::LongType *dZShapeInfo, void *extraParams,
                                           bool allowParallelism) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);

  // String type handling removed temporarily - will be added in separate file to manage compilation size
  tfRunSpinOrParallelDo_(shape::length(hZShapeInfo), allowParallelism, [&](sd::LongType thread_id, sd::LongType numThreads) {
#if defined(HAS_FLOAT8)
    // FP8 is deliberately excluded from the arithmetic SD_COMMON_TYPES matrix.
    // A copy into or out of an FP8 storage type fixes that side and dispatches
    // the other; same-dtype copies stay storage copies.
    if (zType == sd::DataType::FLOAT8) {
      execTransformAnyToFp8<sd::float8>(xType, opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams, thread_id,
                                        numThreads);
      return;
    }
    if (zType == sd::DataType::FLOAT8_E5M2) {
      execTransformAnyToFp8<sd::float8_e5m2>(xType, opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams,
                                             thread_id, numThreads);
      return;
    }
    if (xType == sd::DataType::FLOAT8) {
      execTransformAnyFromFp8<sd::float8>(zType, opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams, thread_id,
                                          numThreads);
      return;
    }
    if (xType == sd::DataType::FLOAT8_E5M2) {
      execTransformAnyFromFp8<sd::float8_e5m2>(zType, opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams,
                                               thread_id, numThreads);
      return;
    }
#endif
    BUILD_DOUBLE_SELECTOR(xType, zType, functions::transform::TransformAny,
                          ::exec(opNum,
                                 hX,
                                 hXShapeInfo,
                                 hZ, hZShapeInfo,
                                 extraParams,
                                 thread_id,
                                 numThreads),
                          SD_COMMON_TYPES, SD_COMMON_TYPES);
  });
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execTransformSame(sd::LaunchContext *lc, int opNum, const void *hX,
                                            const sd::LongType *hXShapeInfo, const void *dX,
                                            const sd::LongType *dXShapeInfo, void *hZ, const sd::LongType *hZShapeInfo,
                                            void *dZ, const sd::LongType *dZShapeInfo, void *extraParams,
                                            const sd::LongType *tadShapeInfo, const sd::LongType *tadOffsets) {
  if (sd::ops::OpRegistrator::getInstance().tryInvokeHelperLegacy(
          sd::ops::platforms::LegacyOpFamily::TRANSFORM_SAME, opNum, lc,
          hX, hXShapeInfo, dX, hZ, hZShapeInfo, dZ, extraParams)) return;
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  if (xType != zType)
    THROW_EXCEPTION("NativeOpExecutioner::execTransformSame requires X & Z to have the same type");

  tfRunSpinOrParallelDo_(shape::length(hZShapeInfo), true, [&](sd::LongType thread_id, sd::LongType numThreads) {
    BUILD_SINGLE_SELECTOR(xType, functions::transform::TransformSame,
                          ::exec(opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams, thread_id, numThreads),
                          SD_COMMON_TYPES);
  });
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execTransformStrict(sd::LaunchContext *lc, int opNum, const void *hX,
                                              const sd::LongType *hXShapeInfo, const void *dX,
                                              const sd::LongType *dXShapeInfo, void *hZ,
                                              const sd::LongType *hZShapeInfo, void *dZ,
                                              const sd::LongType *dZShapeInfo, void *extraParams) {
  if (sd::ops::OpRegistrator::getInstance().tryInvokeHelperLegacy(
          sd::ops::platforms::LegacyOpFamily::TRANSFORM_STRICT, opNum, lc,
          hX, hXShapeInfo, dX, hZ, hZShapeInfo, dZ, extraParams)) return;
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  if (!sd::DataTypeUtils::isR(xType) || xType != zType)
    THROW_EXCEPTION("NativeOpExecutioner::execTransformStrict requires matching floating types");
  tfRunSpinOrParallelDo_(shape::length(hZShapeInfo), true, [&](sd::LongType thread_id, sd::LongType numThreads) {
    BUILD_SINGLE_SELECTOR(xType, functions::transform::TransformStrict,
                          ::exec(opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams, thread_id, numThreads),
                          SD_FLOAT_TYPES);
  });
}
