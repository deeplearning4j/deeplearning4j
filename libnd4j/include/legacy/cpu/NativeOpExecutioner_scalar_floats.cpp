/* ******************************************************************************
 *
 * Scalar operations - FLOAT TYPES ONLY
 *
 ******************************************************************************/

// Selective rendering - include ALL types (this is the master implementation)
#include <system/op_boilerplate.h>

#include <array/DataTypeUtils.h>

#include <execution/Threads.h>
#include <legacy/NativeOpExecutioner.h>
#include <loops/scalar.h>
#include <system/env_functions.h>
#include <types/types.h>

////////////////////////////////////////////////////////////////////////
// Non-TAD execScalar using BUILD_SINGLE_SELECTOR_THRICE (same type for X, Y, Z)
void NativeOpExecutioner::execScalar(sd::LaunchContext *lc, int opNum, const void *hX, const sd::LongType *hXShapeInfo,
                                     const void *dX, const sd::LongType *dXShapeInfo, void *hZ,
                                     const sd::LongType *hZShapeInfo, void *dZ, const sd::LongType *dZShapeInfo,
                                     const void *hScalar, const sd::LongType *hScalarShapeInfo, const void *dScalar,
                                     const sd::LongType *dScalarShapeInfo, void *extraParams, bool allowParallelism) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto yType = sd::ArrayOptions::dataType(hScalarShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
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

  auto zLen = shape::length(hZShapeInfo);

  auto func = PRAGMA_THREADS_FOR {
    BUILD_SINGLE_SELECTOR_THRICE(xType, functions::scalar::ScalarTransform,
                                 ::transform(opNum, hX, hXShapeInfo, hZ, hZShapeInfo, hScalar, extraParams, start, stop),
                                 SD_COMMON_TYPES);
  };

  samediff::Threads::parallel_for(
      func, 0, zLen, 1,
      !allowParallelism ? 1 : sd::math::sd_max(1, sd::math::sd_min(zLen / 1024, sd::env_maxMasterThreads())));
}
