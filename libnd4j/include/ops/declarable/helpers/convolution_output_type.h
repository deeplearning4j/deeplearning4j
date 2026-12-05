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

#ifndef LIBND4J_OPS_DECLARABLE_HELPERS_CONVOLUTION_OUTPUT_TYPE_H
#define LIBND4J_OPS_DECLARABLE_HELPERS_CONVOLUTION_OUTPUT_TYPE_H

#include <array/ArrayOptions.h>
#include <array/DataType.h>
#include <array/DataTypeUtils.h>
#include <array/ShapeList.h>
#include <graph/kernelspec/QuantizedConvolutionContract.h>
#include <ops/declarable/helpers/matmul.h>

#include <initializer_list>

namespace sd {
namespace ops {
namespace helpers {

// The output type of a forward convolution, over its value operands in input order: the data, the weights, then the
// bias and (sconv2d) the pointwise weights.
//  - The quantized pair, when the op has the quantized contract (`quantizable`: UINT8|INT8 data x INT8 weights, int32
//    accumulation): FLOAT32, the contract's output. Its bias and pointwise weights do not join: the contract adds a
//    FLOAT32 bias and rejects any other type with a typed reason (describeQuantizedConvolution).
//  - A floating product of the data and the weights (matmulOutputType, DataTypeUtils::resultType, the authority
//    MmulHelper allocates by): that product. A bias or pointwise weights wider than it do not change the output type;
//    the body computes in the wider type and rounds into the output once (convolution_compute_target.h), so no operand
//    is narrowed and no consumer of the output sees a new type.
//  - A non-floating product (integer or bool data and weights): the join with every further operand. A floating bias
//    makes the output floating instead of being truncated into an integer output, and an integer bias wider than the
//    product widens it.
inline DataType convolutionOutputType(const ShapeList& inputShapes, bool quantizable) {
  const DataType input = ArrayOptions::dataType(inputShapes.at(0));
  const DataType weights = ArrayOptions::dataType(inputShapes.at(1));
  if (quantizable && kernelspec::isQuantizedConvolutionPair(input, weights)) return DataType::FLOAT32;
  DataType output = matmulOutputType(input, weights);
  if (DataTypeUtils::isR(output)) return output;
  for (int i = 2; i < inputShapes.size(); i++) output = matmulOutputType(output, ArrayOptions::dataType(inputShapes.at(i)));
  return output;
}

// The type a convolution stage computes in before its one rounding into an array of type `type`: `type` joined
// (matmulOutputType, DataTypeUtils::resultType) with every operand type present (UNKNOWN is an absent operand), so no
// operand is narrowed before it is used. A shape function's output already is that join, so its stage is itself; a
// caller-supplied output may be narrower -- an INT32 output beside a FLOAT bias computes in FLOAT and rounds into the
// INT32 output once (the saturating float-to-int cast), instead of rounding the bias to INT32 before the add. Integer
// operands of other widths join too; the one wrap into the output gives the value an in-place integer product would.
// The native bodies (convolution_compute_target.h) and the KernelSpec convolution schedules (ConvolutionSchedule.cpp)
// both decide their compute type here.
inline DataType convolutionComputeType(DataType type, std::initializer_list<DataType> operands) {
  for (DataType operand : operands)
    if (operand != DataType::UNKNOWN) type = matmulOutputType(type, operand);
  return type;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPS_DECLARABLE_HELPERS_CONVOLUTION_OUTPUT_TYPE_H
