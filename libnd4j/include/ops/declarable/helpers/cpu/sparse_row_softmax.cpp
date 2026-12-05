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

//
// csr_row_softmax / csr_row_softmax_bp — CPU implementation.
//
// Forward (per row i), the softmax op's row (kernelspec/RowSoftmaxTemplates.h) over
// values[rowPtr[i] .. rowPtr[i+1]) in AggregateType<X> (FLOAT for HALF/BFLOAT16):
//   1. m = the largest finite value of the row, 0 when there is none
//   2. e[k] = sd_exp of the bounded shift (values[k] - m when finite, +-88 otherwise)
//   3. s = max(sum of e[k] over the row, 1e-6)
//   4. alpha[k] = e[k] / s
//   Empty row → nothing written.
//
// Backward (per row i), in AggregateType<X>:
//   dot = sum_k alpha[k] * gradOut[k]
//   dValues[k] = alpha[k] * (gradOut[k] - dot)
//

#include <graph/kernelspec/OnlineSoftmaxTemplates.h>
#include <graph/kernelspec/RowSoftmaxTemplates.h>
#include <ops/declarable/helpers/sparse_row_softmax.h>
#include <ops/op_types.h>
#include <system/op_boilerplate.h>

#include <cstring>

namespace sd {
namespace ops {
namespace helpers {

// ────────────────────────────────────────────────────────────────────────────
// Forward kernel
// ────────────────────────────────────────────────────────────────────────────

template <typename X, typename I>
static void csrRowSoftmax_(NDArray& values, NDArray& rowPtr, NDArray& alpha,
                            sd::LongType rows) {
  using A = typename simdOps::AggregateType<X>::type;
  const X* vBuf  = values.bufferAsT<X>();
  const I* rpBuf = rowPtr.bufferAsT<I>();
  X*       aBuf  = alpha.bufferAsT<X>();
  const kernelspec::ScalarRowSoftmaxLane<A> lane{};

  for (sd::LongType i = 0; i < rows; ++i) {
    const I eStart = rpBuf[i];
    const I eEnd   = rpBuf[i + 1];
    if (eStart == eEnd) continue;  // empty row — nothing to do

    A folded = lane.negativeInfinity();
    for (I e = eStart; e < eEnd; ++e)
      folded = kernelspec::rowSoftmaxMaxCombine(lane, folded,
                                                kernelspec::rowSoftmaxMaxCandidate(lane, static_cast<A>(vBuf[e])));
    const A m = kernelspec::rowSoftmaxMax(lane, folded);

    A s = static_cast<A>(0);
    for (I e = eStart; e < eEnd; ++e) s += kernelspec::rowSoftmaxExponential(lane, static_cast<A>(vBuf[e]), m);
    s = kernelspec::rowSoftmaxSumFloor(lane, s);

    // Each value is read before its own alpha is written, so alpha may alias values.
    for (I e = eStart; e < eEnd; ++e)
      aBuf[e] = static_cast<X>(kernelspec::rowSoftmaxProbability(
          lane, kernelspec::rowSoftmaxExponential(lane, static_cast<A>(vBuf[e]), m), s));
  }
}

void csr_row_softmax(NDArray& values, NDArray& rowPtr, NDArray& alpha,
                     sd::LongType rows) {
  NDArray::preparePrimaryUse({&alpha}, {&values, &rowPtr});

  BUILD_DOUBLE_SELECTOR(values.dataType(), rowPtr.dataType(), csrRowSoftmax_,
                        (values, rowPtr, alpha, rows),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerPrimaryUse({&alpha}, {&values, &rowPtr});
}

// ────────────────────────────────────────────────────────────────────────────
// Backward kernel
// ────────────────────────────────────────────────────────────────────────────

template <typename X, typename I>
static void csrRowSoftmaxBp_(NDArray& alpha, NDArray& rowPtr, NDArray& gradOut,
                              NDArray& dValues, sd::LongType rows) {
  using A = typename simdOps::AggregateType<X>::type;
  const X* aBuf  = alpha.bufferAsT<X>();
  const I* rpBuf = rowPtr.bufferAsT<I>();
  const X* goBuf = gradOut.bufferAsT<X>();
  X*       dvBuf = dValues.bufferAsT<X>();
  const kernelspec::ScalarSoftmaxLane<A> lane{};

  for (sd::LongType i = 0; i < rows; ++i) {
    const I eStart = rpBuf[i];
    const I eEnd   = rpBuf[i + 1];
    if (eStart == eEnd) continue;  // empty row

    // dot_i = sum_k alpha[k] * gradOut[k]
    A dot = static_cast<A>(0);
    for (I e = eStart; e < eEnd; ++e) dot += static_cast<A>(aBuf[e]) * static_cast<A>(goBuf[e]);

    // dValues[k] = softmaxGradient(alpha[k], gradOut[k], dot_i)
    for (I e = eStart; e < eEnd; ++e)
      dvBuf[e] = static_cast<X>(
          kernelspec::softmaxGradient(lane, static_cast<A>(aBuf[e]), static_cast<A>(goBuf[e]), dot));
  }
}

void csr_row_softmax_bp(NDArray& alpha, NDArray& rowPtr, NDArray& gradOut,
                         NDArray& dValues, sd::LongType rows) {
  NDArray::preparePrimaryUse({&dValues}, {&alpha, &rowPtr, &gradOut});

  BUILD_DOUBLE_SELECTOR(alpha.dataType(), rowPtr.dataType(), csrRowSoftmaxBp_,
                        (alpha, rowPtr, gradOut, dValues, rows),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerPrimaryUse({&dValues}, {&alpha, &rowPtr, &gradOut});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
