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

// The reshape family's traversal-order argument decode, stated once. The op bodies (reshape.cpp,
// reshape_no_copy.cpp) and LayoutContract's RESHAPE program (KernelSpec::layoutOrderSource, ADR-0200 Phase 0)
// both call these, so the order a lane copies in is the order the op body copies in by construction rather
// than by a second, independently maintained parse.
//
// Isolated header: included only by those translation units (never by NDArray.hXX, unlike reshapeCopy.h).

#ifndef LIBND4J_RESHAPEORDER_H
#define LIBND4J_RESHAPEORDER_H

#include <system/common.h>

namespace sd {
namespace ops {
namespace helpers {

// reshape's optional leading order value (reshape.cpp handleOptionalOrder): a non-negative value is a target extent
// and -1 the inferred extent (order stays C); -99 is 'c' and -102 'f' (the negated order char). Any other negative
// value is not a valid order: 0, which native rejects.
SD_INLINE char reshapeLeadingOrder(LongType leading) {
  if (leading >= 0) return 'c';
  const LongType magnitude = -leading;
  if (magnitude == 1) return 'c';
  if (magnitude == static_cast<LongType>('c')) return 'c';
  if (magnitude == static_cast<LongType>('f')) return 'f';
  return 0;
}

// Whether reshape's order is the shape input's leading value: a shape input, no integer arguments, and a shape
// input holding one value more than the output's rank (the marker is dropped from the target shape).
SD_INLINE bool reshapeOrderReadsShapeValues(int numInputs, LongType numIArgs, LongType shapeLength,
                                            LongType outputRank) {
  return numInputs != 1 && numIArgs == 0 && shapeLength == outputRank + 1;
}

// The order reshape's body traverses both operands in, 'c' or 'f'; 0 when a marker position holds an invalid order
// (native throws). `shapeValues` are the shape input's values, passed only when reshapeOrderReadsShapeValues holds.
//  - one input: the leading integer argument (reshapeLeadingOrder);
//  - a shape input and integer arguments: the negated first integer argument, read as native reads it
//    (-static_cast<char>(INT_ARG(0))) -- writeReshapedElements distinguishes only 'f' from everything else;
//  - a shape input alone: the shape input's leading value when it carries the marker, else C.
SD_INLINE char reshapeTraversalOrder(int numInputs, const LongType* iArgs, LongType numIArgs,
                                     const LongType* shapeValues, LongType numShapeValues) {
  if (numInputs == 1) return numIArgs > 0 ? reshapeLeadingOrder(iArgs[0]) : 'c';
  if (numIArgs > 0) {
    const char order = static_cast<char>(-static_cast<char>(iArgs[0]));
    return order == 'f' ? 'f' : 'c';
  }
  return numShapeValues > 0 ? reshapeLeadingOrder(shapeValues[0]) : 'c';
}

// reshape_no_copy's body: the order marker is the last integer argument (one input) or the only one beside a shape
// input; C without one. 0 when that argument is not -99 ('c') or -102 ('f') (native REQUIREs it).
SD_INLINE char reshapeNoCopyTraversalOrder(int numInputs, const LongType* iArgs, LongType numIArgs) {
  if (numIArgs == 0) return 'c';
  const LongType marker = iArgs[numInputs == 2 ? 0 : numIArgs - 1];
  if (marker == -static_cast<LongType>('c')) return 'c';
  if (marker == -static_cast<LongType>('f')) return 'f';
  return 0;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_RESHAPEORDER_H
