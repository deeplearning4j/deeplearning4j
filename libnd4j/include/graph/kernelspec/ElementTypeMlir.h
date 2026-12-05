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

#ifndef LIBND4J_KERNELSPEC_ELEMENTTYPEMLIR_H
#define LIBND4J_KERNELSPEC_ELEMENTTYPEMLIR_H

// ElementTypeTable.h's element kinds as MLIR builtin types (ADR-0154): the one
// DataType -> mlir::Type mapping every MLIR lane (CPU-MLIR, Triton, Vulkan)
// builds its storage and compute types from. Integers are signless; the lane's
// operations carry signedness (ElementTypeInfo::isUnsignedInteger). BOOL is i1
// as a computed truth value and i8 as stored bytes.
//
// Requires MLIR headers on the include path: include it only from translation
// units already compiled against MLIR.

#include <graph/kernelspec/ElementTypeTable.h>

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"

namespace sd {
namespace kernelspec {

// The MLIR element type for `type`, or a null mlir::Type when MLIR's builtin
// set has no element this framework can lower to (every DataType with no
// element kind). `asStorage` selects BOOL's byte (i8) over its truth value
// (i1); FP8 (F8E4M3FN / F8E5M2) has no MLIR compute element either way --
// every lane holds it as its UINT8 code (ConversionCompositions.h's FP8
// compositions decode/encode that byte, never a real MLIR float op on it),
// so `asStorage` is the only case FP8 answers. Triton's kernel arguments are
// typed through this spelling directly.
inline mlir::Type kspecElementType(mlir::Builder& builder, DataType type, bool asStorage = false) {
  switch (elementKind(type)) {
    case ElementKind::BOOL: return asStorage ? builder.getIntegerType(8) : builder.getI1Type();
    case ElementKind::F8E4M3FN:
    case ElementKind::F8E5M2: return asStorage ? builder.getIntegerType(8) : mlir::Type{};
    case ElementKind::F16: return builder.getF16Type();
    case ElementKind::BF16: return builder.getBF16Type();
    case ElementKind::F32: return builder.getF32Type();
    case ElementKind::F64: return builder.getF64Type();
    case ElementKind::S8:
    case ElementKind::U8:
    case ElementKind::S16:
    case ElementKind::U16:
    case ElementKind::S32:
    case ElementKind::U32:
    case ElementKind::S64:
    case ElementKind::U64: return builder.getIntegerType(elementTypeInfo(type).valueBits);
    default: return {};
  }
}

// The float MLIR type for a float `type`; null for any other type.
inline mlir::FloatType kspecFloatElementType(mlir::Builder& builder, DataType type) {
  if (!elementTypeInfo(type).isFloat()) return {};
  return mlir::dyn_cast_or_null<mlir::FloatType>(kspecElementType(builder, type));
}

// The float DataType an MLIR float element type (or a shaped type of one)
// holds; UNKNOWN for any other type. The inverse of kspecFloatElementType,
// plus the two FP8 formats, which a lane meets only as storage it bitcasts.
inline DataType kspecFloatDataType(mlir::Type type) {
  const mlir::Type element = mlir::getElementTypeOrSelf(type);
  if (element.isF16()) return DataType::HALF;
  if (element.isBF16()) return DataType::BFLOAT16;
  if (element.isF32()) return DataType::FLOAT32;
  if (element.isF64()) return DataType::DOUBLE;
  if (mlir::isa<mlir::Float8E4M3FNType>(element)) return DataType::FLOAT8;
  if (mlir::isa<mlir::Float8E5M2Type>(element)) return DataType::FLOAT8_E5M2;
  return DataType::UNKNOWN;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ELEMENTTYPEMLIR_H
