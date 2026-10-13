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
#include <array/NDArray.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/helpers/activation_mul.h>
#include <ops/declarable/helpers/fused_llm_ops.h>
#include <ops/declarable/helpers/rms_norm.h>

namespace sd {
namespace ops {
namespace helpers {

// Owns the composite's temporaries and view wrappers; views never own their
// parent's buffer, so deleting them is always safe.
struct SwiGLUTemps {
  std::vector<NDArray*> arrays;
  NDArray* keep(NDArray* array) {
    arrays.push_back(array);
    return array;
  }
  ~SwiGLUTemps() {
    for (NDArray* array : arrays) delete array;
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

static NDArray* swigluMatrix(LongType rows, LongType columns, DataType dtype, LaunchContext* context) {
  std::vector<LongType> shape = {rows, columns};
  return new NDArray('c', shape, dtype, context);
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

  const bool anyDouble = input->dataType() == DOUBLE || gamma->dataType() == DOUBLE ||
                         wGate->dataType() == DOUBLE || wUp->dataType() == DOUBLE ||
                         gradOut->dataType() == DOUBLE;
  const DataType calcType = anyDouble ? DOUBLE : FLOAT32;
  const LongType hidden = input->sizeAt(-1);
  const LongType intermediate = wGate->sizeAt(1);
  const LongType rows = input->lengthOf() / hidden;
  std::vector<LongType> rowShape = {rows, hidden};
  std::vector<LongType> projectionShape = {rows, intermediate};
  std::vector<LongType> inputShape = swigluShapeOf(input);
  std::vector<LongType> gammaShape = {hidden};

  // Every operand is copied before any gradient is written, so the gradient
  // arrays may alias the inputs.
  SwiGLUTemps temps;
  NDArray* xFull = temps.keep(swigluOperand(input, calcType, context));
  NDArray* x = temps.keep(xFull->reshape('c', rowShape, false));
  NDArray* g = temps.keep(swigluOperand(gamma, calcType, context));
  NDArray* wg = temps.keep(swigluOperand(wGate, calcType, context));
  NDArray* wu = temps.keep(swigluOperand(wUp, calcType, context));
  NDArray* dyFull = temps.keep(swigluOperand(gradOut, calcType, context));
  NDArray* dy = temps.keep(dyFull->reshape('c', projectionShape, false));

  // Recompute n = rmsNorm(x) * gamma and both projections.
  NDArray* n = temps.keep(swigluMatrix(rows, hidden, calcType, context));
  rmsNorm(context, x, g, n, epsilon);
  NDArray* gate = temps.keep(swigluMatrix(rows, intermediate, calcType, context));
  NDArray* up = temps.keep(swigluMatrix(rows, intermediate, calcType, context));
  MmulHelper::mmul(n, wg, gate, 1.0, 0.0);
  MmulHelper::mmul(n, wu, up, 1.0, 0.0);

  // out = silu(gate) * up, s = sigmoid(gate):
  //   d up   = dy * gate * s
  //   d gate = dy * up * s * (1 + gate * (1 - s))
  NDArray* s = temps.keep(gate->transform(transform::Sigmoid));
  NDArray* silu = temps.keep((*gate) * (*s));
  NDArray* dUp = temps.keep((*dy) * (*silu));
  NDArray* oneMinusS = temps.keep(1.0 - (*s));
  NDArray* gateTerm = temps.keep((*gate) * (*oneMinusS));
  NDArray* siluSlope = temps.keep((*gateTerm) + 1.0);
  NDArray* dyUp = temps.keep((*dy) * (*up));
  NDArray* dyUpS = temps.keep((*dyUp) * (*s));
  NDArray* dGate = temps.keep((*dyUpS) * (*siluSlope));

  // Weight gradients: n^T @ d{gate,up}. Normalized-input gradient:
  // d{gate,up} @ W^T, summed over both projections.
  NDArray* nT = temps.keep(n->transpose());
  NDArray* dWGate = temps.keep(swigluMatrix(hidden, intermediate, calcType, context));
  NDArray* dWUp = temps.keep(swigluMatrix(hidden, intermediate, calcType, context));
  MmulHelper::mmul(nT, dGate, dWGate, 1.0, 0.0);
  MmulHelper::mmul(nT, dUp, dWUp, 1.0, 0.0);
  NDArray* wgT = temps.keep(wg->transpose());
  NDArray* wuT = temps.keep(wu->transpose());
  NDArray* dnGate = temps.keep(swigluMatrix(rows, hidden, calcType, context));
  NDArray* dnUp = temps.keep(swigluMatrix(rows, hidden, calcType, context));
  MmulHelper::mmul(dGate, wgT, dnGate, 1.0, 0.0);
  MmulHelper::mmul(dUp, wuT, dnUp, 1.0, 0.0);
  NDArray* dn = temps.keep((*dnGate) + (*dnUp));

  NDArray* dxFull = temps.keep(new NDArray('c', inputShape, calcType, context));
  NDArray* dx = temps.keep(dxFull->reshape('c', rowShape, false));
  NDArray* dGamma = temps.keep(new NDArray('c', gammaShape, calcType, context));
  rmsNormBackward(context, x, dn, g, dx, dGamma, epsilon);

  gradInput->assign(dxFull);
  gradGamma->assign(dGamma);
  gradWGate->assign(dWGate);
  gradWUp->assign(dWUp);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
