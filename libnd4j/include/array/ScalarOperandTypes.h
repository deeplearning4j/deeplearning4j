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
// Compute types for the legacy scalar kernels.
//
// A scalar kernel instantiates one storage type for x, the scalar operand and,
// for the scalar family, z: an operand of another type would be reinterpreted,
// so the executors reject it and callers convert operands first. These pick a
// compute type that narrows no operand. The scalar widens the compute type
// whenever it is wider than the type holding x and z, in its category (a LONG
// scalar against INT x, a DOUBLE scalar against FLOAT x) or above it (a
// fractional scalar against an integer x). A scalar no wider than x and z takes
// their type: it is exact there, so the kernel loses nothing by reading it
// widened. The Java executioners apply the same rules (ScalarKernelOperands).
//
// The along-dimension kernels read one scalar per TAD; validateAlongDimension
// states the layout they assume.
//
#ifndef LIBND4J_SCALAROPERANDTYPES_H
#define LIBND4J_SCALAROPERANDTYPES_H

#include <array/DataType.h>
#include <array/DataTypeUtils.h>
#include <helpers/shape.h>
#include <system/common.h>

#include <cmath>
#include <string>

namespace sd {
namespace scalar_operands {

// bool < integer < floating
inline int category(DataType type) {
  return DataTypeUtils::isR(type) ? 2 : DataTypeUtils::isB(type) ? 0 : 1;
}

// The narrowest type holding every value of both types.
inline DataType commonType(DataType a, DataType b) {
  if (a == b) return a;
  const auto widthA = DataTypeUtils::sizeOfElement(a);
  const auto widthB = DataTypeUtils::sizeOfElement(b);
  if (DataTypeUtils::isR(a) != DataTypeUtils::isR(b)) {
    // The smallest floating type holding every value of the non-floating operand.
    const auto other = DataTypeUtils::isR(a) ? widthB : widthA;
    const DataType holding = other == 1 ? HALF : other == 2 ? FLOAT32 : DOUBLE;
    return commonType(DataTypeUtils::isR(a) ? a : b, holding);
  }
  if (DataTypeUtils::isR(a)) {
    if (widthA != widthB) return widthA > widthB ? a : b;
    // Equally wide encodings (HALF and BFLOAT16, the two FLOAT8s) meet in the next wider type.
    return widthA == 1 ? HALF : FLOAT32;
  }
  if (DataTypeUtils::isB(a)) return b;
  if (DataTypeUtils::isB(b)) return a;
  if (DataTypeUtils::isU(a) == DataTypeUtils::isU(b)) return widthA >= widthB ? a : b;
  const auto signedWidth = DataTypeUtils::isU(a) ? widthB : widthA;
  const auto unsignedWidth = DataTypeUtils::isU(a) ? widthA : widthB;
  if (signedWidth > unsignedWidth) return DataTypeUtils::isU(a) ? b : a;
  return unsignedWidth == 1 ? INT16 : unsignedWidth == 2 ? INT32 : unsignedWidth == 4 ? INT64 : DOUBLE;
}

// The type a scalar op computes in when writing a target of type z: a type
// holding x, z and the scalar, none of them narrowed. commonType resolves an
// integer pair to the type holding both ranges (a signed type one wider when
// the unsigned one is as wide), and two floats of one width to the next wider
// float; a scalar of the type commonType(x, z) already picked changes nothing.
inline DataType scalarOpComputeType(DataType x, DataType scalar, DataType z) {
  return commonType(commonType(x, z), scalar);
}

// The type a scalar-bool op compares in: a type holding x and the scalar.
inline DataType scalarBoolOpComputeType(DataType x, DataType scalar) {
  return commonType(x, scalar);
}

// The type a scalar kernel reads and writes for operands held in `operandType`
// (scalarOpComputeType / scalarBoolOpComputeType). FLOAT8 and FLOAT8_E5M2 have no
// scalar kernel (they are outside SD_COMMON_TYPES); every value they hold is exact
// in FLOAT32, their accumulator type, so an FP8 operand type computes there and an
// FP8 result is narrowed once at the store: fp8(float(x) op float(scalar)), the
// result the broadcastable FP8 legalization gives. The operands themselves are
// still held in the operand type first (a scalar of x's category rounds into x's
// FP8 type). Every other type is its own kernel type. The Java executioners apply
// the same rule (ScalarKernelOperands.scalarKernelType).
inline DataType scalarKernelType(DataType operandType) {
  return operandType == FLOAT8 || operandType == FLOAT8_E5M2 ? FLOAT32 : operandType;
}

// Whether a non-floating type holds a value exactly; a floating scalar it
// holds keeps x's type instead of widening the computation.
inline bool holdsExactly(DataType type, double value) {
  if (!std::isfinite(value) || value != std::trunc(value)) return false;
  if (DataTypeUtils::isB(type)) return value == 0.0 || value == 1.0;
  const auto bits = 8 * DataTypeUtils::sizeOfElement(type);
  if (DataTypeUtils::isU(type)) return value >= 0.0 && value < std::ldexp(1.0, static_cast<int>(bits));
  const double bound = std::ldexp(1.0, static_cast<int>(bits) - 1);
  return value >= -bound && value < bound;
}

inline std::string shapeString(const LongType* shapeInfo) {
  std::string text = "[";
  for (LongType i = 0; i < shape::rank(shapeInfo); i++) {
    if (i > 0) text += ", ";
    text += std::to_string(shape::shapeOf(shapeInfo)[i]);
  }
  return text + "]";
}

// The along-dimension kernels apply scalars[r] to TAD r of x and write TAD r of
// z, with r running over the TADs in C order of the remaining dimensions. The
// scalars are therefore one value per TAD, dense in C order (unit extents carry
// no stride), and z has x's shape so both TAD sets enumerate the same elements.
// Returns the number of TADs.
inline LongType validateAlongDimension(const char* operation, const LongType* xShapeInfo,
                                       const LongType* scalarShapeInfo, const LongType* zShapeInfo,
                                       const LongType* dimension, LongType dimensionLength) {
  const std::string prefix = std::string(operation) + " along dimensions: ";
  if (xShapeInfo == nullptr || scalarShapeInfo == nullptr || zShapeInfo == nullptr) {
    THROW_EXCEPTION((prefix + "missing operand shape information").c_str());
  }
  if (!shape::shapeEquals(xShapeInfo, zShapeInfo)) {
    THROW_EXCEPTION((prefix + "z must have x's shape: x=" + shapeString(xShapeInfo) +
                     ", z=" + shapeString(zShapeInfo)).c_str());
  }
  const LongType rank = shape::rank(xShapeInfo);
  if (dimension == nullptr || dimensionLength <= 0 || dimensionLength > rank) {
    THROW_EXCEPTION((prefix + "expected between 1 and " + std::to_string(rank) + " dimensions of x=" +
                     shapeString(xShapeInfo)).c_str());
  }
  for (LongType i = 0; i < dimensionLength; i++) {
    const LongType axis = dimension[i] < 0 ? dimension[i] + rank : dimension[i];
    if (axis < 0 || axis >= rank) {
      THROW_EXCEPTION((prefix + "dimension " + std::to_string(dimension[i]) + " is outside x=" +
                       shapeString(xShapeInfo)).c_str());
    }
    for (LongType j = 0; j < i; j++) {
      if ((dimension[j] < 0 ? dimension[j] + rank : dimension[j]) == axis) {
        THROW_EXCEPTION((prefix + "dimension " + std::to_string(dimension[i]) + " is repeated").c_str());
      }
    }
  }
  const LongType length = shape::length(xShapeInfo);
  if (length == 0) return 0;

  const LongType tadLength = shape::tadLength(xShapeInfo, dimension, dimensionLength);
  if (tadLength <= 0 || length % tadLength != 0) {
    THROW_EXCEPTION((prefix + "the dimensions do not partition x=" + shapeString(xShapeInfo)).c_str());
  }
  const LongType numTads = length / tadLength;
  if (shape::length(scalarShapeInfo) != numTads) {
    THROW_EXCEPTION((prefix + "expected one scalar per TAD: x=" + shapeString(xShapeInfo) + " has " +
                     std::to_string(numTads) + " TADs, scalars=" + shapeString(scalarShapeInfo)).c_str());
  }
  LongType expectedStride = 1;
  for (LongType i = shape::rank(scalarShapeInfo) - 1; i >= 0; i--) {
    const LongType extent = shape::shapeOf(scalarShapeInfo)[i];
    if (extent == 1) continue;
    if (shape::stride(scalarShapeInfo)[i] != expectedStride) {
      THROW_EXCEPTION((prefix + "the scalars must be dense in C order: scalars=" +
                       shapeString(scalarShapeInfo)).c_str());
    }
    expectedStride *= extent;
  }
  return numTads;
}

}  // namespace scalar_operands
}  // namespace sd

#endif  // LIBND4J_SCALAROPERANDTYPES_H
