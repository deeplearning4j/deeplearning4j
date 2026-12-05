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
#ifndef LIBND4J_INTEGRAL_PROMOTED_COMPUTE_TYPE_H
#define LIBND4J_INTEGRAL_PROMOTED_COMPUTE_TYPE_H

#include <array/DataType.h>

namespace sd {
namespace kernelspec {

// The promoted compute DataType raw C++ integral promotion gives a value
// held in `storage`: unchanged for the four widths C++ never promotes
// further (INT32/UINT32/INT64/UINT64), INT32 for every narrower integral
// kind and for BOOL. The single definition both KernelExprMath.cpp's
// function-boundary composition family (composeIntegralUnaryFloatBoundary,
// composeIntegralBinaryFloatBoundary, composeIntegralUnaryAggregateBoundary)
// and KernelExprEmitter.cpp's native-width INTEGRAL compute path use --
// ADR-0166 Section 8 consolidated what were two independently-maintained
// copies that agreed on every in-domain (integer-kind) input and disagreed
// only on an out-of-domain storage (never reached at a real call site: every
// caller's `storage` is itself an integer-kind DataType already) -- this
// keeps KernelExprEmitter.cpp's pass-through-unchanged default, the more
// conservative of the two for that unreachable case.
// Deliberately not DataTypeUtils::accumulatorType (ADR-0166, Decision 2,
// "KernelComputeType" paragraph): this is raw C++ integral promotion, so
// BOOL -> INT32 here, where accumulator()/NATIVE_AGGREGATE deliberately
// keep BOOL as BOOL (AggregateType<bool>::type == bool).
constexpr DataType integralPromotedComputeType(DataType storage) {
  switch (storage) {
    case DataType::INT8:
    case DataType::UINT8:
    case DataType::INT16:
    case DataType::UINT16:
    case DataType::BOOL:
      return DataType::INT32;
    default:
      return storage;
  }
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_INTEGRAL_PROMOTED_COMPUTE_TYPE_H
