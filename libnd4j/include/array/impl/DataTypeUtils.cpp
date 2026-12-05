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

//
// @author raver119@gmail.com
//
#include <array/ArrayOptions.hXX>
#include <array/DataType.h>
#include <array/DataTypeJoin.h>
#include <array/DataTypeUtils.h>
#include <system/Environment.h>
#include <types/float16.h>
#include <system/selective_rendering.h>

#include <cmath>
#include <limits>
#include <string>

namespace sd {
namespace {
// Integer maxima wider than double's significand round up on conversion; step back to the double
// just below so a clamp to the returned bound never yields a value the type cannot hold.
template <typename T>
double finiteMaxAsDouble() {
  const double bound = static_cast<double>(DataTypeUtils::max<T>());
  if (std::numeric_limits<T>::is_integer && bound >= std::ldexp(1.0, std::numeric_limits<T>::digits))
    return std::nextafter(bound, 0.0);
  return bound;
}
}  // namespace

double DataTypeUtils::max(DataType dataType) {
  switch (dataType) {
#ifdef HAS_BOOL
    case BOOL:
      return finiteMaxAsDouble<bool>();
#endif
#ifdef HAS_INT8
    case INT8:
      return finiteMaxAsDouble<int8_t>();
#endif
#ifdef HAS_UINT8
    case UINT8:
      return finiteMaxAsDouble<uint8_t>();
#endif
#ifdef HAS_INT16
    case INT16:
      return finiteMaxAsDouble<int16_t>();
#endif
#ifdef HAS_UINT16
    case UINT16:
      return finiteMaxAsDouble<uint16_t>();
#endif
#ifdef HAS_INT32
    case INT32:
      return finiteMaxAsDouble<int>();
#endif
#ifdef HAS_UINT32
    case UINT32:
      return finiteMaxAsDouble<uint32_t>();
#endif
#ifdef HAS_LONG
    case INT64:
      return finiteMaxAsDouble<LongType>();
#endif
#ifdef HAS_UNSIGNEDLONG
    case UINT64:
      return finiteMaxAsDouble<UnsignedLong>();
#endif
#ifdef HAS_FLOAT16
    case HALF:
      return finiteMaxAsDouble<float16>();
#endif
#ifdef HAS_BFLOAT16
    case BFLOAT16:
      return finiteMaxAsDouble<bfloat16>();
#endif
#ifdef HAS_FLOAT32
    case FLOAT32:
      return finiteMaxAsDouble<float>();
#endif
#ifdef HAS_DOUBLE
    case DOUBLE:
      return finiteMaxAsDouble<double>();
#endif
#ifdef HAS_FLOAT8
    case FLOAT8:
      return finiteMaxAsDouble<float8>();
    case FLOAT8_E5M2:
      return finiteMaxAsDouble<float8_e5m2>();
#endif
    default: {
      const std::string message = "DataTypeUtils::max: data type " + asString(dataType) + " has no numeric range";
      THROW_EXCEPTION(message.c_str());
      return 0.0;
    }
  }
}

DataType DataTypeUtils::fromInt(int val) { return (DataType)val; }

DataType DataTypeUtils::fromFlatDataType(::graph::DType dtype) { return (DataType)dtype; }

int DataTypeUtils::asInt(DataType type) { return static_cast<int>(type); }

DataType DataTypeUtils::pickFloatingType(DataType typeX) {
  if (isR(typeX)) return typeX;
  return Environment::getInstance().defaultFloatDataType();
}

// The ADR-0166 join's decision procedure (kind rank, float-v-float narrowest covering type,
// integer-v-integer same/mixed-signedness widening) now lives in exactly one place:
// sd::dtypejoin::resultTypeJoin (array/DataTypeJoin.h), a dependency-free constexpr core shared
// with the compile-time image of this same join, sd::math::promote_type
// (types/type_promote.h). type_promote.h cannot include this class's own header (see
// DataTypeJoin.h's top-of-file comment for why), so the shared logic had to move to a header
// lower than DataTypeUtils.h rather than being called from it.
DataType DataTypeUtils::resultType(DataType typeX, DataType typeY) {
  return dtypejoin::resultTypeJoin(typeX, typeY);
}

DataType DataTypeUtils::accumulatorType(DataType dataType) {
  if (isR(dataType)) {
#ifdef HAS_DOUBLE
    if (dataType == DOUBLE) return DOUBLE;
#endif
    // HALF/BFLOAT16/FLOAT8/FLOAT8_E5M2/FLOAT32: simdOps::AggregateType<float16/bfloat16>::type
    // is float, and FLOAT8/FLOAT8_E5M2 have no AggregateType specialization of their own --
    // they widen through the same NATIVE_FLOAT/NATIVE_AGGREGATE contract.
#ifdef HAS_FLOAT32
    return FLOAT32;
#else
    return dataType;
#endif
  }
#ifdef HAS_INT8
  if (dataType == INT8) return INT32;
#endif
#ifdef HAS_UINT8
  if (dataType == UINT8) return UINT32;
#endif
#ifdef HAS_INT16
  if (dataType == INT16) return INT32;
#endif
#ifdef HAS_UINT16
  if (dataType == UINT16) return UINT32;
#endif
  // INT32/UINT32/INT64/UINT64/BOOL: simdOps::AggregateType's primary template (identity).
  // BOOL deliberately stays BOOL -- op_types.h's AggregateType<bool> comment: ReduceContract.h's
  // SUM/PROD-to-MAX/MIN rewrite depends on AggregateType<bool>::type == bool.
  return dataType;
}

DataType DataTypeUtils::pickPairwiseResultType(DataType typeX, DataType typeY) {
  return resultType(typeX, typeY);
}

DataType DataTypeUtils::pickPairwiseResultType(const LongType *shapeInfo1, const LongType *shapeInfo2) {
  return pickPairwiseResultType(ArrayOptions::dataType(shapeInfo1), ArrayOptions::dataType(shapeInfo2));
}

/**
 * Check if a triple of data types is enabled for compilation in selective rendering
 */
static bool isCompiledTypeTriple(DataType type1, DataType type2, DataType type3);

}  // namespace sd
