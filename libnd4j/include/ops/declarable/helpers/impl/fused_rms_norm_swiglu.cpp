/* ******************************************************************************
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

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_fused_rms_norm_swiglu)
#include <vector>
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/helpers/activation_mul.h>
#include <ops/declarable/helpers/fused_llm_ops.h>
#include <ops/declarable/helpers/rms_norm.h>

namespace sd {
namespace ops {
namespace helpers {

// Owns the composite's temporaries and view wrappers. A view never owns its
// parent's buffer, but a copy, a projection or a recomputed activation does, and
// the GEMMs and kernels that read it are still running on the stream when the
// composite returns: MmulHelper::deleteTemporary retires such an array on that
// stream instead of freeing its storage under them. The arrays are retired in the
// reverse of the order they were kept in, so a view goes before the array whose
// storage it shares.
struct SwiGLUTemps {
  std::vector<NDArray*> arrays;
  NDArray* keep(NDArray* array) {
    arrays.push_back(array);
    return array;
  }
  ~SwiGLUTemps() {
    for (auto it = arrays.rbegin(); it != arrays.rend(); ++it) MmulHelper::deleteTemporary(*it);
  }
};

static std::vector<LongType> swigluShapeOf(NDArray* array) {
  return std::vector<LongType>(shape::shapeOf(array->shapeInfo()),
                               shape::shapeOf(array->shapeInfo()) + array->rankOf());
}

// A fresh c-order copy in the computation dtype; reads any view layout.
static NDArray* swigluOperand(NDArray* source, DataType calcType, LaunchContext* context) {
  std::vector<LongType> shape = swigluShapeOf(source);
  NDArray* copy = new NDArray('c', shape, calcType, context);
  copy->assign(source);
  return copy;
}

// The operand itself when it already has the computation dtype, else a copy
// owned by temps.
static NDArray* swigluInCalcType(NDArray* source, DataType calcType, LaunchContext* context, SwiGLUTemps& temps) {
  return source->dataType() == calcType ? source : temps.keep(swigluOperand(source, calcType, context));
}

// A backward GEMM weight: the weight itself when it is a dense c-order array
// in the computation dtype, else a dense c-order copy owned by temps. BLAS
// picks its kernel, and with it the summation order, from the operand layout,
// so the copy keeps the gradients bit-identical whatever the caller's layout.
// A single row reads a weight of another dtype in place through MmulHelper's
// mixed GEMV, which sums in logical order for any layout.
static NDArray* swigluBackwardWeight(NDArray* weight, LongType rows, DataType calcType, LaunchContext* context,
                                     SwiGLUTemps& temps) {
  if (rows == 1 && weight->dataType() != calcType) return weight;
  const bool denseC = weight->ordering() == 'c' &&
                      shape::strideDescendingCAscendingF(const_cast<LongType*>(weight->shapeInfo()));
  return weight->dataType() == calcType && denseC ? weight : temps.keep(swigluOperand(weight, calcType, context));
}

void fusedRmsNormSwiGLU(NDArray* input, NDArray* gamma, NDArray* wGate, NDArray* wUp, NDArray* output,
                        double epsilon, LaunchContext* context) {
  if (output->isEmpty()) return;
  if (input->isEmpty()) {
    // A zero-width hidden row normalizes to nothing, so both projections are 0.
    output->nullify();
    return;
  }
  const LongType hidden = input->sizeAt(-1);
  const LongType intermediate = wGate->sizeAt(1);
  const LongType rows = input->lengthOf() / hidden;
  std::vector<LongType> rowShape = {rows, hidden};
  std::vector<LongType> projectionShape = {rows, intermediate};
  std::vector<LongType> outputShape = swigluShapeOf(output);

  // The projections round to the input dtype before the activation, exactly
  // as the unfused rms_norm_linear -> silu_and_mul graph does.
  SwiGLUTemps temps;
  NDArray* x = temps.keep(input->reshape('c', rowShape, false));
  NDArray* gate = temps.keep(new NDArray('c', outputShape, input->dataType(), context));
  NDArray* up = temps.keep(new NDArray('c', outputShape, input->dataType(), context));
  NDArray* gateRows = temps.keep(gate->reshape('c', projectionShape, false));
  NDArray* upRows = temps.keep(up->reshape('c', projectionShape, false));
  rmsNormLinear(context, x, gamma, wGate, gateRows, epsilon);
  rmsNormLinear(context, x, gamma, wUp, upRows, epsilon);
  siluAndMul(context, gate, up, output);
}

void fusedRmsNormSwiGLUBackward(NDArray* input, NDArray* gamma, NDArray* wGate, NDArray* wUp, NDArray* gradOut,
                                NDArray* gradInput, NDArray* gradGamma, NDArray* gradWGate, NDArray* gradWUp,
                                double epsilon, LaunchContext* context) {
  if (input->isEmpty() || gradOut->isEmpty()) {
    // No row contributes to any gradient.
    NDArray* gradients[] = {gradInput, gradGamma, gradWGate, gradWUp};
    for (NDArray* gradient : gradients) {
      if (!gradient->isEmpty()) gradient->nullify();
    }
    return;
  }

  // ADR-0166: all five operands are float-kind here (fused RMS-norm + SwiGLU is a float-only
  // op), so DataTypeUtils::accumulatorType on the pairwise-joined type gives the identical
  // DOUBLE-if-any-input-is-DOUBLE-else-FLOAT32 answer this hand-rolled chain computed, through
  // the one canonical join instead of a local copy.
  DataType joinedType = DataTypeUtils::pickPairwiseResultType(input->dataType(), gamma->dataType());
  joinedType = DataTypeUtils::pickPairwiseResultType(joinedType, wGate->dataType());
  joinedType = DataTypeUtils::pickPairwiseResultType(joinedType, wUp->dataType());
  joinedType = DataTypeUtils::pickPairwiseResultType(joinedType, gradOut->dataType());
  const DataType calcType = DataTypeUtils::accumulatorType(joinedType);
  const LongType hidden = input->sizeAt(-1);
  const LongType intermediate = wGate->sizeAt(1);
  const LongType rows = input->lengthOf() / hidden;
  std::vector<LongType> rowShape = {rows, hidden};
  std::vector<LongType> projectionShape = {rows, intermediate};
  std::vector<LongType> inputShape = swigluShapeOf(input);
  std::vector<LongType> outputShape = swigluShapeOf(gradOut);

  // The steps below read every operand before the first gradient is written
  // (rmsNormBackward copies its operands before it writes), so the gradients
  // may alias any operand without defensive copies. gamma and gradOut are read
  // in place in their own dtypes. rmsNorm needs x in the computation dtype.
  // The weights reach the GEMMs as swigluBackwardWeight describes.
  SwiGLUTemps temps;
  NDArray* x = swigluInCalcType(input, calcType, context, temps);
  NDArray* wg = swigluBackwardWeight(wGate, rows, calcType, context, temps);
  NDArray* wu = swigluBackwardWeight(wUp, rows, calcType, context, temps);

  // Recompute n = rmsNorm(x) * gamma and both projections.
  NDArray* nFull = temps.keep(new NDArray('c', inputShape, calcType, context));
  rmsNorm(context, x, gamma, nFull, epsilon);
  NDArray* n = temps.keep(nFull->reshape('c', rowShape, false));
  NDArray* gateFull = temps.keep(new NDArray('c', outputShape, calcType, context));
  NDArray* upFull = temps.keep(new NDArray('c', outputShape, calcType, context));
  NDArray* gate = temps.keep(gateFull->reshape('c', projectionShape, false));
  NDArray* up = temps.keep(upFull->reshape('c', projectionShape, false));
  MmulHelper::mmul(n, wg, gate, 1.0, 0.0);
  MmulHelper::mmul(n, wu, up, 1.0, 0.0);

  // The fused SwiGLU derivative, in place: gate becomes d gate and up becomes d up.
  siluAndMulBackward(context, gateFull, upFull, gradOut, gateFull, upFull);

  // d n = d gate @ wGate^T + d up @ wUp^T, the second GEMM accumulating into the first.
  NDArray* dnFull = temps.keep(new NDArray('c', inputShape, calcType, context));
  NDArray* dn = temps.keep(dnFull->reshape('c', rowShape, false));
  NDArray* wgT = temps.keep(wg->transpose());
  NDArray* wuT = temps.keep(wu->transpose());
  MmulHelper::mmul(gate, wgT, dn, 1.0, 0.0);
  MmulHelper::mmul(up, wuT, dn, 1.0, 1.0);

  // The last reads of input, gamma, wGate, wUp and gradOut: from here on only
  // temporaries are read.
  rmsNormBackward(context, x, dnFull, gamma, gradInput, gradGamma, epsilon);

  // Weight gradients n^T @ d{gate,up}, rounded once into each gradient's own
  // dtype and layout.
  NDArray* nT = temps.keep(n->transpose());
  MmulHelper::mmul(nT, gate, gradWGate, 1.0, 0.0);
  MmulHelper::mmul(nT, up, gradWUp, 1.0, 0.0);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
