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

#ifndef LIBND4J_SYMMETRIC_GRID_BOUND_H
#define LIBND4J_SYMMETRIC_GRID_BOUND_H

// The bound of a symmetric quantization grid, q = snap(clamp(x / scale, -qmax, qmax)), and the accumulator a quantizer
// clamps in. ONE selection, symmetricGridAccumulator, with three readers: native's symmetricQuantize
// (helpers/{cpu,cuda}/symmetric_quant), which THROWs its reason; the fused_norm_quantize op and shape function, which
// REQUIRE it; and a RowGraph's ArgBinding typeMaximum (graph/kernelspec/RowGraph.h), which binds to its bound and its
// accumulator or leaves the call to native with the same reason -- so a composite admits exactly the code types
// native quantizes onto, in the accumulator native clamps in. Not guarded by an op's selective-rendering switch: the
// binding is RowGraph infrastructure, not one op's helper.

#include <array/DataTypeUtils.h>
#include <system/common.h>

#include <exception>
#include <string>

namespace sd {
namespace ops {
namespace helpers {

// "" with `bound` set to qmax = DataTypeUtils::max(quantizedType) converted to AccT, or, with `bound` untouched, why
// quantizedType has no grid AccT can clamp to: it is neither a signed integer nor a floating type (no symmetric grid),
// or AccT does not hold qmax exactly, so a clamp in AccT could yield a value the target cannot hold.
// DataTypeUtils::max is the largest finite value of the type that a double holds (an integer maximum wider than
// double's significand steps down to the double just below it: INT64's is 2^63 - 1024, DataTypeUtils.cpp). A qmax
// beyond AccT's finite range (DOUBLE's under a FLOAT32 AccT) has no AccT value at all, and converting it would be
// undefined behaviour, so it is refused before any conversion.
template <typename AccT>
SD_INLINE std::string symmetricGridBoundDefect(DataType quantizedType, AccT& bound) {
  if (!(DataTypeUtils::isR(quantizedType) || DataTypeUtils::isZ(quantizedType)) || DataTypeUtils::isU(quantizedType))
    return "symmetricQuantize: " + DataTypeUtils::asString(quantizedType) + " has no symmetric quantization grid";
  const double qmax = DataTypeUtils::max(quantizedType);
  const std::string inexact = "symmetricQuantize: the bound of " + DataTypeUtils::asString(quantizedType) +
                              " is not exact in the accumulator " + DataTypeUtils::asString(DataTypeUtils::fromT<AccT>());
  if (qmax > static_cast<double>(DataTypeUtils::max<AccT>())) return inexact;
  const AccT converted = static_cast<AccT>(qmax);
  if (static_cast<double>(converted) != qmax) return inexact;
  bound = converted;
  return "";
}

// The same rule with the accumulator named by its DataType: FLOAT32 or DOUBLE, the two aggregate types
// (simdOps::AggregateType) of a floating input. `bound` receives the AccT bound widened to double, which is exact.
SD_INLINE std::string symmetricGridBoundInAccumulator(DataType quantizedType, DataType accumulatorType, double& bound) {
  if (accumulatorType == DataType::DOUBLE) {
    double held = 0.0;
    const std::string defect = symmetricGridBoundDefect<double>(quantizedType, held);
    if (defect.empty()) bound = held;
    return defect;
  }
  if (accumulatorType == DataType::FLOAT32) {
    float held = 0.0f;
    const std::string defect = symmetricGridBoundDefect<float>(quantizedType, held);
    if (defect.empty()) bound = static_cast<double>(held);
    return defect;
  }
  return "symmetricQuantize: the accumulator " + DataTypeUtils::asString(accumulatorType) +
         " is neither FLOAT32 nor DOUBLE";
}

// The accumulator a symmetric quantization onto quantizedType clamps in, for values that arrive in valueAccumulator
// (simdOps::AggregateType of a floating input: FLOAT32 or DOUBLE): valueAccumulator itself when it holds qmax exactly,
// otherwise the wider DOUBLE. A FLOAT32 accumulator holds the bound of every signed integer up to INT16 and of every
// floating code type up to FLOAT32; INT32, INT64 and DOUBLE codes clamp in DOUBLE. INT64's bound in DOUBLE is
// 2^63 - 1024 (DataTypeUtils::max, the largest double below the type's range), the same bound a DOUBLE input's INT64
// codes clamp to: a FLOAT32 input widened to DOUBLE quantizes onto exactly that grid. Widening never changes a value:
// every FLOAT32 converts exactly into DOUBLE, so a FLOAT32 row clamped in DOUBLE is the same row clamped at the exact
// bound. A call whose qmax valueAccumulator already holds selects valueAccumulator, the accumulator it clamped in
// before this selection existed. "" with `accumulator` and `bound` (qmax in it, widened to double: exact) set, or,
// with both untouched, the defect of the widest accumulator tried: no symmetric grid, or a valueAccumulator that is
// neither FLOAT32 nor DOUBLE.
SD_INLINE std::string symmetricGridAccumulator(DataType quantizedType, DataType valueAccumulator, DataType& accumulator,
                                               double& bound) {
  if (valueAccumulator != DataType::FLOAT32 && valueAccumulator != DataType::DOUBLE)
    return "symmetricQuantize: the accumulator " + DataTypeUtils::asString(valueAccumulator) +
           " is neither FLOAT32 nor DOUBLE";
  if (valueAccumulator == DataType::FLOAT32) {
    double held = 0.0;
    if (symmetricGridBoundInAccumulator(quantizedType, DataType::FLOAT32, held).empty()) {
      accumulator = DataType::FLOAT32;
      bound = held;
      return "";
    }
  }
  double held = 0.0;
  const std::string defect = symmetricGridBoundInAccumulator(quantizedType, DataType::DOUBLE, held);
  if (defect.empty()) {
    accumulator = DataType::DOUBLE;
    bound = held;
  }
  return defect;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_SYMMETRIC_GRID_BOUND_H
