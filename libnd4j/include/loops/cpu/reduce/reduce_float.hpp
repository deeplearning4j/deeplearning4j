#pragma once
#include <array/DataTypeUtils.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/Loops.h>
#include <helpers/OmpLaunchHelper.h>
#include <helpers/ShapeBuilders.h>
#include <loops/legacy_ops.h>
#include <loops/reduce_float.h>
#include <system/op_boilerplate.h>
#include <types/types.h>
#include <algorithm>
#include <system/env_functions.h>

using namespace simdOps;

namespace functions {
namespace reduce {

// =============================================================================
// TYPE-SAFE UTILITIES FOR ALL NUMERIC TYPES INCLUDING FLOAT16
// =============================================================================

namespace SafeTypeUtils {

/**
 * @brief Type-safe array initialization that works with float16 and all other types
 */
template<typename T>
SD_INLINE void initializeArray(T* array, size_t count) {
  if constexpr (std::is_arithmetic_v<T>) {
    // For arithmetic types including float16, use loop initialization
    for (size_t i = 0; i < count; i++) {
      array[i] = static_cast<T>(0);
    }
  } else {
    // For non-arithmetic types, use default initialization
    std::fill_n(array, count, T{});
  }
}

/**
 * @brief Safe type conversion for mixed-type operations
 */
template<typename From, typename To>
SD_INLINE constexpr To safeCast(const From& value) {
  return static_cast<To>(value);
}

/**
 * @brief Convert parameter arrays between types safely
 */
template<typename SourceType, typename TargetType>
SD_INLINE void convertParams(const SourceType* source, TargetType* target, size_t count = 8) {
  if (source && target) {
    for (size_t i = 0; i < count; i++) {
      target[i] = safeCast<SourceType, TargetType>(source[i]);
    }
  }
}

/**
 * @brief Reduce-float extra parameters are stored in the output type Z.
 * NDArray and the legacy execution API already provide this representation;
 * interpreting the buffer as X corrupts parameters for mixed-type reductions.
 */
template<typename X, typename Z>
struct CompatibleParamType {
  using type = Z;
};

} // namespace SafeTypeUtils

// =============================================================================
// REDUCE FLOAT FUNCTION IMPLEMENTATION WITH FLOAT16 SUPPORT
// =============================================================================

template <typename X, typename Z>
template <typename OpType>
void SD_HOST ReduceFloatFunction<X, Z>::execScalar(const void *vx, const sd::LongType *xShapeInfo, void *vextraParams,
                                                   void *vz, const sd::LongType *zShapeInfo) {
  auto x = reinterpret_cast<const X *>(vx);
  auto z = reinterpret_cast<Z *>(vz);

  // Parameters already have the output dtype, independently of input storage.
  auto extraParams = static_cast<Z *>(vextraParams);

  const auto length = shape::length(xShapeInfo);

  if (shape::isEmptyConst(xShapeInfo)) {
    // numpy semantics: reducing Mean over an empty input is NaN, not the SUM identity (0),
    // in canonical bits (DataTypeUtils::nanOrZero: HALF 0x7FFF, matching exec() below).
    z[0] = std::is_same<OpType, simdOps::Mean<X, Z>>::value
               ? sd::DataTypeUtils::nanOrZero<Z>()
               : static_cast<Z>(OpType::startingValue(x));
    return;
  }

  if (sd::ArrayOptions::arrayType(xShapeInfo) == sd::ArrayType::EMPTY) {
    if (sd::ArrayOptions::arrayType(zShapeInfo) == sd::ArrayType::EMPTY) return;
    const auto startingVal = static_cast<Z>(OpType::startingValue(x));

    for (sd::LongType i = 0; i < length; i++) {
      z[i] = startingVal;
    }
    return;
  }

  auto startingValue = simdOps::reduceFloatIdentity<OpType>(x);
  int maxThreads = sd::math::sd_min<int>(64, sd::env_maxThreads());
  typename OpType::InterType intermediate[64];

  PRAGMA_OMP_SIMD
  for (auto e = 0; e < maxThreads; e++) {
    intermediate[e] = startingValue;
  }

  sd::LongType xRank = shape::rank(xShapeInfo);
  sd::LongType* xShape = shape::shapeOf(xShapeInfo);
  sd::LongType* xStride = shape::stride(xShapeInfo);

  // Always use stride-aware (COORDS2INDEX) indexing for the scalar reduce so that
  // non-contiguous arrays (e.g. TAD column views with stride > 1, F-order arrays,
  // padded rows) are handled correctly.  The old "direct x[i]" fast-path only worked
  // for contiguous C-order arrays and silently produced wrong results on TADs where
  // the element-wise stride is not 1 (e.g. the ARRAY_IS_VIEW flag was not set).
  {
    auto func = PRAGMA_THREADS_FOR {
      for (auto i = start; i < stop; i++) {
        sd::LongType coords[SD_MAX_RANK];
        INDEX2COORDS(i, xRank, xShape, coords);
        sd::LongType indexOffset;
        COORDS2INDEX(xRank, xStride, coords, indexOffset);

        intermediate[thread_id] = simdOps::reduceFloatFoldAt<OpType>(intermediate[thread_id], x[indexOffset], i, extraParams);
      }
    };
    maxThreads = samediff::Threads::parallel_for(func, 0, length, 1, maxThreads);

    // A positional partial merge (NormMax: ADR-0182) is a loop-carried select into intermediate[0]; it runs as a plain loop
    // (INC-5d5ab7ac4f51). Every other float op keeps its simd merge.
    if constexpr (simdOps::hasOpInterAt<OpType>::value) {
      for (int e = 1; e < maxThreads; e++) {
        intermediate[0] = OpType::mergeInter(intermediate[0], intermediate[e], extraParams);
      }
    } else {
      PRAGMA_OMP_SIMD
      for (int e = 1; e < maxThreads; e++) {
        intermediate[0] = OpType::merge(intermediate[0], intermediate[e], extraParams);
      }
    }

    z[0] = simdOps::reduceFloatFinish<OpType>(intermediate[0], length, extraParams);
  }
}

template <typename X, typename Z>
template <typename OpType>
Z SD_HOST ReduceFloatFunction<X, Z>::execScalar(const void *vx, const sd::LongType *xShapeInfo, void *vextraParams) {
  auto x = reinterpret_cast<const X *>(vx);

  auto extraParams = static_cast<Z *>(vextraParams);

  const sd::LongType length = shape::length(xShapeInfo);
  auto startingValue = simdOps::reduceFloatIdentity<OpType>(x);

  sd::LongType xRank = shape::rank(xShapeInfo);
  sd::LongType *xShape = shape::shapeOf(xShapeInfo);
  sd::LongType *xStride = shape::stride(xShapeInfo);

  for (sd::LongType i = 0; i < length; i++) {
    sd::LongType coords[SD_MAX_RANK];
    INDEX2COORDS(i, xRank, xShape, coords);
    sd::LongType offset;
    COORDS2INDEX(xRank, xStride, coords, offset);

    startingValue = simdOps::reduceFloatFoldAt<OpType>(startingValue, x[offset], i, extraParams);
  }

  return simdOps::reduceFloatFinish<OpType>(startingValue, length, extraParams);
}
template <typename X, typename Z>
template <typename OpType>
void SD_HOST ReduceFloatFunction<X, Z>::exec(sd::memory::Workspace *workspace, const void *vx,
                                             const sd::LongType *xShapeInfo, void *vextraParams, void *vz,
                                             const sd::LongType *zShapeInfo, const sd::LongType *dims) {
  const X *x = reinterpret_cast<const X *>(vx);
  Z *z = reinterpret_cast<Z *>(vz);

  using CompatibleParamType = typename SafeTypeUtils::CompatibleParamType<X, Z>::type;
  auto compatibleExtraParams = static_cast<CompatibleParamType *>(vextraParams);

  const int xRank = shape::rank(xShapeInfo);
  const int zRank = shape::rank(zShapeInfo);

  if (sd::ArrayOptions::arrayType(xShapeInfo) == sd::ArrayType::EMPTY) {
    // numpy's empty-Mean semantics: NaN for every floating Z (Z here is always floating), in the
    // canonical bits (DataTypeUtils::nanOrZero: HALF 0x7FFF, not numeric_limits<float16>'s 0x7E00).
    const auto startingVal = std::is_same<OpType, simdOps::Mean<X, Z>>::value
                                 ? sd::DataTypeUtils::nanOrZero<Z>()
                                 : SafeTypeUtils::safeCast<X, Z>(OpType::startingValue(x));
    const auto zLen = shape::length(zShapeInfo);
    if (z != nullptr)
      for (sd::LongType i = 0; i < zLen; i++) z[i] = startingVal;
    return;
  }

  if (shape::length(zShapeInfo) == 1) {
    z[0] = execScalar<OpType>(x, xShapeInfo, compatibleExtraParams);
    return;
  }

  if (OpType::requiresSpecialAccumulation) {
    // FIXED: Handle execSpecial with flexible parameter types
    // The enhanced macro provides template overloads that accept any arithmetic type
        
    if constexpr (std::is_same_v<CompatibleParamType, sd::LongType>) {
      // Direct call for sd::LongType parameters
      OpType::execSpecial(x, xShapeInfo, compatibleExtraParams, z, zShapeInfo,
                          const_cast<sd::LongType *>(dims) + zRank, xRank - zRank,
                          nullptr, nullptr);
    } else {
      // Convert to sd::LongType for operations that specifically need it
      sd::LongType longExtraParams[8];
      SafeTypeUtils::initializeArray(longExtraParams, 8);
            
      if (compatibleExtraParams != nullptr) {
        SafeTypeUtils::convertParams(compatibleExtraParams, longExtraParams, 8);
      }
            
      // Use template overload that accepts sd::LongType*
      OpType::execSpecial(x, xShapeInfo, longExtraParams, z, zShapeInfo,
                          const_cast<sd::LongType *>(dims) + zRank, xRank - zRank,
                          nullptr, nullptr);
    }
    return;
  }

  // A positional op (NormMax; ADR-0182) numbers an element by its logical C-order index inside the reduced slice, with the reduced axes
  // taken in ASCENDING order whatever order the caller listed them in (same rule as ReduceSameFunction::exec). The kept axes
  // dims[0..zRank) and every other op's order are untouched. Host-only: a fixed-size stack copy, no heap allocation, no sync.
  const sd::LongType *canonicalDims = dims;
  sd::LongType sortedDims[SD_MAX_RANK];
  if constexpr (simdOps::hasOpInterAt<OpType>::value) {
    for (sd::LongType d = 0; d < xRank; d++) sortedDims[d] = dims[d];
    std::sort(sortedDims + zRank, sortedDims + xRank);
    canonicalDims = sortedDims;
  }
#ifdef SD_LOOPS_INLINED
  sd::ReductionLoops<X, Z, CompatibleParamType>::template loopReduce<OpType>(workspace, x, xShapeInfo, z, zShapeInfo, canonicalDims, compatibleExtraParams);
#else
  sd::ReductionFloatLoops<X, Z>::template innerloopReduce<OpType>(workspace, x, xShapeInfo, z, zShapeInfo, canonicalDims, compatibleExtraParams);
#endif
}


template <typename X, typename Z>
Z ReduceFloatFunction<X, Z>::execScalar(const int opNum, const void *x, const sd::LongType *xShapeInfo,
                                        void *extraParams) {
  RETURNING_DISPATCH_BY_OPNUM_TT(execScalar, PARAMS(x, xShapeInfo, extraParams), REDUCE_FLOAT_OPS);
}

template <typename X, typename Z>
void ReduceFloatFunction<X, Z>::execScalar(const int opNum, const void *x, const sd::LongType *xShapeInfo,
                                           void *extraParams, void *z, const sd::LongType *zShapeInfo) {
  DISPATCH_BY_OPNUM_TT(execScalar, PARAMS(x, xShapeInfo, extraParams, z, zShapeInfo), REDUCE_FLOAT_OPS);
}

template <typename X, typename Z>
template <typename OpType>
void SD_HOST ReduceFloatFunction<X, Z>::exec(const void *x, const sd::LongType *xShapeInfo, void *extraParams,
                                             void *vresult, const sd::LongType *resultShapeInfo) {
  auto z = reinterpret_cast<Z *>(vresult);
  z[0] = execScalar<OpType>(x, xShapeInfo, extraParams);
}

template <typename X, typename Z>
template <typename OpType>
Z SD_HOST ReduceFloatFunction<X, Z>::execScalar(const void *vx, sd::LongType xEws, sd::LongType length,
                                                void *vextraParams) {
  auto x = reinterpret_cast<const X *>(vx);

  using CompatibleParamType = typename SafeTypeUtils::CompatibleParamType<X, Z>::type;
  auto compatibleExtraParams = static_cast<CompatibleParamType *>(vextraParams);

  int maxThreads = sd::math::sd_min<int>(64, sd::env_maxThreads());
  using InterType = typename OpType::InterType;
  InterType intermediate[64];

  PRAGMA_OMP_SIMD
  for (auto e = 0; e < maxThreads; e++) {
    intermediate[e] = SafeTypeUtils::safeCast<X, InterType>(OpType::startingValue(x));
  }

  auto func = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop; i++) {
      auto opResult = OpType::op(x[i * xEws], compatibleExtraParams);
      intermediate[thread_id] = OpType::update(
          intermediate[thread_id],
          SafeTypeUtils::safeCast<decltype(opResult), InterType>(opResult),
          compatibleExtraParams
      );
    }
  };

  maxThreads = samediff::Threads::parallel_for(func, 0, length, 1, maxThreads);

  for (int e = 1; e < maxThreads; e++)
    intermediate[0] = OpType::update(intermediate[0], intermediate[e], compatibleExtraParams);

  return SafeTypeUtils::safeCast<InterType, Z>(OpType::postProcess(intermediate[0], length, compatibleExtraParams));
}

template <typename X, typename Z>
void ReduceFloatFunction<X, Z>::exec(int opNum, sd::memory::Workspace *workspace, const void *vx,
                                     const sd::LongType *xShapeInfo, void *vextraParams, void *vz,
                                     const sd::LongType *zShapeInfo, const sd::LongType *dims) {
  DISPATCH_BY_OPNUM_TT(exec, PARAMS(workspace, vx, xShapeInfo, vextraParams, vz, zShapeInfo, dims), REDUCE_FLOAT_OPS);
}


}  // namespace reduce
}  // namespace functions
