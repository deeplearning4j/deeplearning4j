/* ******************************************************************************
 *
 * Scalar TAD operations - same type for X, Y, Z
 * Uses BUILD_SINGLE_SELECTOR_THRICE for efficient same-type dispatch
 *
 ******************************************************************************/

#include <system/op_boilerplate.h>

#include <array/DataTypeUtils.h>
#include <array/ScalarOperandTypes.h>

#include <execution/Threads.h>
#include <legacy/NativeOpExecutioner.h>
#include <loops/scalar.h>
#include <system/env_functions.h>
#include <types/types.h>

////////////////////////////////////////////////////////////////////////
// TAD execScalar using BUILD_SINGLE_SELECTOR_THRICE (same type for X, Y, Z)
void NativeOpExecutioner::execScalar(sd::LaunchContext *lc, int opNum, void const *hX, sd::LongType const *hXShapeInfo,
                                     void const *dX, sd::LongType const *dXShapeInfo, void *extraParams, void *hZ,
                                     sd::LongType const *hZShapeInfo, void *dZ, sd::LongType const *dZShapeInfo,
                                     void const *hScalars, sd::LongType const *hScalarShapeInfo, void const *dScalars,
                                     sd::LongType const *dScalarShapeInfo,sd::LongType *dimension, sd::LongType dimensionLength,
                                     sd::LongType const *tadShapeInfo, sd::LongType const *tadOffsets,
                                     sd::LongType const *tadShapeInfoZ, sd::LongType const *tadOffsetsZ) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto yType = sd::ArrayOptions::dataType(hScalarShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  // The kernel is instantiated for one storage type and reads the scalars and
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

  auto yLen = sd::scalar_operands::validateAlongDimension("NativeOpExecutioner::execScalar", hXShapeInfo,
                                                          hScalarShapeInfo, hZShapeInfo, dimension, dimensionLength);
  if (yLen == 0) return;

  auto func = PRAGMA_THREADS_FOR {
    BUILD_SINGLE_SELECTOR_THRICE(xType, functions::scalar::ScalarTransform,
                                 ::transform(opNum, hX, hXShapeInfo, extraParams, hZ, hZShapeInfo, hScalars, dimension, dimensionLength,
                                           tadShapeInfo, tadOffsets, tadShapeInfoZ, tadOffsetsZ, start, stop),
                                 SD_COMMON_TYPES);
  };

  samediff::Threads::parallel_tad(func, 0, yLen, 1, sd::math::sd_min(yLen, sd::env_maxMasterThreads()));
}
