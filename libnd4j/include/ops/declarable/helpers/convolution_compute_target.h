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

#ifndef LIBND4J_OPS_DECLARABLE_HELPERS_CONVOLUTION_COMPUTE_TARGET_H
#define LIBND4J_OPS_DECLARABLE_HELPERS_CONVOLUTION_COMPUTE_TARGET_H

#include <array/DataType.h>
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <graph/Context.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/helpers/addBias.h>
#include <ops/declarable/helpers/convolution_output_type.h>
#include <ops/declarable/helpers/matmul.h>

#include <initializer_list>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

// How a forward convolution body computes, so that no operand is narrowed before it is used. The output keeps its type
// (convolution_output_type.h). The body computes in that type joined with every further operand present (the data,
// the weights, the bias, sconv2d's pointwise weights), adds the bias there, and rounds the result into the output
// once. addBias computes in its input's type (it rounds the bias to that type before the add: helpers/cpu/addBias.cpp,
// helpers/cuda/addBias.cu). Adding a FLOAT32 bias straight into a HALF output therefore narrowed the bias, and a GEMM
// rounded into the output before the add rounded twice.

// convolutionComputeType (convolution_output_type.h) over the operands present: a null operand is absent.
inline DataType convolutionComputeType(DataType type, std::initializer_list<NDArray*> operands) {
  for (NDArray* operand : operands)
    if (operand != nullptr) type = convolutionComputeType(type, {operand->dataType()});
  return type;
}

// The array a convolution body writes in place of `output`. This is `output` itself when the compute type is its type,
// so every call whose operands are no wider than its output runs exactly as before. Otherwise it is an owned array of
// `output`'s shape and order in the compute type. roundIntoOutput assigns it into `output` once, and the destructor
// retires it behind its last stream consumer (MmulHelper::deleteTemporary).
class ConvolutionComputeTarget {
 public:
  ConvolutionComputeTarget(NDArray* output, DataType computeType) : _output(output), _target(output) {
    if (computeType == output->dataType()) return;
    std::vector<LongType> shape(output->shapeOf(), output->shapeOf() + output->rankOf());
    _target = new NDArray(output->ordering(), shape, computeType, output->getContext());
  }

  ~ConvolutionComputeTarget() {
    if (_target != _output) MmulHelper::deleteTemporary(_target);
  }

  ConvolutionComputeTarget(const ConvolutionComputeTarget&) = delete;
  ConvolutionComputeTarget& operator=(const ConvolutionComputeTarget&) = delete;

  NDArray* get() const { return _target; }

  // The one rounding: the computed result into the output's type.
  void roundIntoOutput() {
    if (_target != _output) _output->assign(_target);
  }

 private:
  NDArray* _output;
  NDArray* _target;
};

// Adds `bias` to `target` in target's type, which is at least as wide as the bias (convolutionComputeType). A BOOL bias
// converts exactly to that type first: addBias selects SD_NUMERIC_TYPES, which has no BOOL, and the ops that admit
// ANY bias type (depthwise_conv2d, sconv2d, deconv2d) or convert no bias (pointwise_conv2d) would otherwise throw on
// it.
inline void addConvolutionBias(graph::Context& block, NDArray& target, NDArray* bias, bool isNCHW) {
  if (bias == nullptr) return;
  if (!bias->isB()) {
    addBias(block, target, *bias, target, isNCHW);
    return;
  }
  NDArray* numeric = bias->cast(target.dataType());
  addBias(block, target, *numeric, target, isNCHW);
  MmulHelper::deleteTemporary(numeric);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPS_DECLARABLE_HELPERS_CONVOLUTION_COMPUTE_TARGET_H
