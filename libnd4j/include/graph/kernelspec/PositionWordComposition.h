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

#ifndef LIBND4J_KERNELSPEC_POSITIONWORDCOMPOSITION_H
#define LIBND4J_KERNELSPEC_POSITIONWORDCOMPOSITION_H

// ExprOp::POSITION_WORD's Philox counter split (ADR-0141 RNG contract,
// ADR-0126), written once for every lane over ConversionCompositions.h's
// ConversionLane primitives (constant, bitsConstant, convert, binary SHR /
// BIT_AND). The MLIR lanes (CPU-MLIR, Triton, Vulkan) reach it through
// KernelExprMlirEmitter.h's kspecPositionWord over MlirConversionLane; MLX
// over MlxConversionLane. Kept out of ConversionCompositions.h so the leaf
// does not ride on that widely-included header.

#include <graph/kernelspec/ConversionCompositions.h>

namespace sd {
namespace kernelspec {

// Bits per counter word: a flat position is split into two of them.
inline constexpr int kPositionWordBits = 32;

// Word `word` (0 = bits 0-31, 1 = bits 32-63) of the non-negative flat
// position `position`, held as the unsigned integer type `positionType`, in
// `wordType`. The word is zero-extended: a 64-bit word type holds the 32-bit
// word, never the other word's bits. A position held in 32 bits or fewer -- a
// lane whose positions are proven to fit 32 bits, e.g. a Vulkan device without
// shaderInt64, whose pipeline refuses any kernel addressing past 32-bit
// indices -- has word 1 == 0 and needs no 64-bit arithmetic at all.
template <typename Lane, typename Value>
Value composePositionWord(Lane& m, const Value& position, DataType positionType, int word, DataType wordType) {
  if (word != 0 && word != 1) conversion_detail::throwConversion("composePositionWord: a position has words 0 and 1");
  const ElementTypeInfo& held = elementTypeInfo(positionType);
  if (!held.isUnsignedInteger())
    conversion_detail::throwConversion("composePositionWord: the position is held as an unsigned integer");
  if (held.valueBits <= kPositionWordBits) {
    if (word != 0) return m.constant(0.0, wordType);
    return positionType == wordType ? position : m.convert(position, positionType, wordType);
  }
  Value bits = position;
  if (word != 0)
    bits = m.binary(ExprOp::SHR, bits, m.constant(static_cast<double>(kPositionWordBits), positionType), positionType);
  if (elementTypeInfo(wordType).valueBits > kPositionWordBits)
    bits = m.binary(ExprOp::BIT_AND, bits, m.bitsConstant(0xFFFFFFFFull, positionType), positionType);
  return positionType == wordType ? bits : m.convert(bits, positionType, wordType);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_POSITIONWORDCOMPOSITION_H
