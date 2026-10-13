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
#if NOT_EXCLUDED(OP_rms_norm) || NOT_EXCLUDED(OP_fused_rms_norm_swiglu)
#include <vector>
#include <array/NDArray.h>
#include <ops/declarable/helpers/rms_norm.h>

namespace sd {
namespace ops {
namespace helpers {

// Owns the composite's temporaries and releases them on every exit path.
struct RmsBackwardTemps {
  std::vector<NDArray*> arrays;
  NDArray* keep(NDArray* array) {
    arrays.push_back(array);
    return array;
  }
  ~RmsBackwardTemps() {
    for (NDArray* array : arrays) delete array;
  }
};

// A fresh c-order copy in the computation dtype. assign() converts the dtype
// and reads any view layout, so the arithmetic below only sees contiguous
// operands of one dtype.
static NDArray* rmsBackwardOperand(NDArray* source, DataType calcType, LaunchContext* context) {
  std::vector<LongType> shape(shape::shapeOf(source->shapeInfo()),
                              shape::shapeOf(source->shapeInfo()) + source->rankOf());
  NDArray* copy = new NDArray('c', shape, calcType, context);
  copy->assign(source);
  return copy;
}

void rmsNormBackward(LaunchContext* context, NDArray* input, NDArray* gradOut, NDArray* gamma, NDArray* gradIn,
                     NDArray* gradGamma, double epsilon) {
  if (gradGamma != nullptr && gamma == nullptr) THROW_EXCEPTION("rmsNormBackward: gradGamma requires gamma");
  if (input->isEmpty()) {
    // No rows contribute to the gamma gradient.
    if (gradGamma != nullptr && !gradGamma->isEmpty()) gradGamma->nullify();
    return;
  }

  // HALF/BFLOAT16 r^3 overflows where the true gradient is finite, so the
  // arithmetic runs in FLOAT, or DOUBLE when any operand is DOUBLE.
  const bool anyDouble = input->dataType() == DOUBLE || gradOut->dataType() == DOUBLE ||
                         (gamma != nullptr && gamma->dataType() == DOUBLE);
  const DataType calcType = anyDouble ? DOUBLE : FLOAT32;
  const int rank = input->rankOf();
  const LongType rowLen = input->sizeAt(-1);
  std::vector<LongType> rowAxis = {rank - 1};

  RmsBackwardTemps temps;
  NDArray* x = temps.keep(rmsBackwardOperand(input, calcType, context));
  NDArray* dy = temps.keep(rmsBackwardOperand(gradOut, calcType, context));
  NDArray* g = gamma != nullptr ? temps.keep(rmsBackwardOperand(gamma, calcType, context)) : nullptr;

  // r = 1 / sqrt(mean(x^2) + eps), one value per row.
  NDArray* squared = temps.keep((*x) * (*x));
  NDArray* meanSquared = temps.keep(squared->reduceAlongDimension(reduce::Mean, &rowAxis, true));
  NDArray* shifted = temps.keep((*meanSquared) + epsilon);
  NDArray* r = temps.keep(shifted->transform(transform::RSqrt));

  // With a = dy * gamma:  dx = a * r - x * r^3 * sum(a * x) / n
  NDArray* a = g != nullptr ? temps.keep((*dy) * (*g)) : dy;
  NDArray* ax = temps.keep((*a) * (*x));
  NDArray* dot = temps.keep(ax->reduceAlongDimension(reduce::Sum, &rowAxis, true));
  NDArray* r2 = temps.keep((*r) * (*r));
  NDArray* r3 = temps.keep((*r2) * (*r));
  NDArray* projection = temps.keep((*dot) * (*r3));
  NDArray* coefficient = temps.keep((*projection) / static_cast<double>(rowLen));
  NDArray* xTerm = temps.keep((*x) * (*coefficient));
  NDArray* aTerm = temps.keep((*a) * (*r));
  NDArray* dx = temps.keep((*aTerm) - (*xTerm));

  // dgamma = sum over rows of dy * x * r; a rank-1 input is a single row.
  NDArray* dGamma = nullptr;
  if (gradGamma != nullptr) {
    NDArray* normalized = temps.keep((*x) * (*r));
    NDArray* perRow = temps.keep((*dy) * (*normalized));
    if (rank == 1) {
      dGamma = perRow;
    } else {
      std::vector<LongType> leadingAxes;
      for (int d = 0; d < rank - 1; ++d) leadingAxes.push_back(d);
      dGamma = temps.keep(perRow->reduceAlongDimension(reduce::Sum, &leadingAxes, false));
    }
  }

  // Every input is consumed above, so gradIn/gradGamma may alias them.
  gradIn->assign(dx);
  if (gradGamma != nullptr) gradGamma->assign(dGamma);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
