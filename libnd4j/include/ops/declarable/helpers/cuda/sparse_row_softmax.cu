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
// csr_row_softmax / csr_row_softmax_bp — CUDA implementation.
//
// Forward kernel:  one thread per row.  Reads values[rowPtr[i]..rowPtr[i+1])
//   via specialBuffer(); computes the softmax op's row (kernelspec/RowSoftmaxTemplates.h,
//   the math the CPU helper instantiates too) in AggregateType<X> and writes
//   alpha.  No inter-thread communication; no atomics.
//
// Backward kernel: one thread per row.  Reads alpha, gradOut; computes
//   dot = sum_k alpha[k]*gradOut[k] and writes dValues[k] = alpha[k]*(gradOut[k]-dot),
//   in AggregateType<X>.  No atomics; each thread owns its entire row.
//
// No raw cudaMalloc; no host-compute shim.
// prepareSpecialUse / registerSpecialUse bracket each kernel launch.
//

#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/OnlineSoftmaxTemplates.h>
#include <graph/kernelspec/RowSoftmaxTemplates.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/sparse_row_softmax.h>
#include <ops/op_types.h>
#include <system/op_boilerplate.h>
#include <types/bfloat16.h>
#include <types/float16.h>

namespace sd {
namespace ops {
namespace helpers {

// One thread per item: the sparse kernels do not stride, so the named grid cap must cover ceil(work / block).
// getGridStrideLaunchDims validates every axis of the named key (environment overrides included) and throws on an
// invalid one; the check below additionally rejects a cap that would silently leave items unprocessed.
static dim3 sparseItemLaunchDims(const char* key, LongType work) {
  const dim3 launchDims = getGridStrideLaunchDims(key, work);
  if (static_cast<LongType>(launchDims.x) * static_cast<LongType>(launchDims.y) < work)
    THROW_EXCEPTION((std::string(key) + ": grid cap " + std::to_string(launchDims.x) + " x block " +
                     std::to_string(launchDims.y) + " does not cover " + std::to_string(work) +
                     " items; the sparse kernels map one thread per item and do not stride").c_str());
  return launchDims;
}

// ────────────────────────────────────────────────────────────────────────────
// Forward kernel: one thread per row
// ────────────────────────────────────────────────────────────────────────────

template <typename X, typename I>
static SD_KERNEL void csrRowSoftmaxKernel(
    const X* values,   // [nnz]    edge scores
    const I* rowPtr,   // [rows+1] row pointers
    X*       alpha,    // [nnz]    output softmax weights
    LongType rows)
{
  const LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows) return;

  const LongType eStart = static_cast<LongType>(rowPtr[i]);
  const LongType eEnd   = static_cast<LongType>(rowPtr[i + 1]);
  if (eStart == eEnd) return;  // empty row

  using A = typename simdOps::AggregateType<X>::type;
  const kernelspec::ScalarRowSoftmaxLane<A> lane{};
  const LongType deg = eEnd - eStart;

  // Register-cached fast path for typical graph degrees: single global load and single exp() per edge (0-ULP).
  constexpr int kSmallRow = std::is_same<A, double>::value ? 16 : 32;
  if (deg <= kSmallRow) {
    A buf[kSmallRow];
    A folded = lane.negativeInfinity();
    for (int k = 0; k < static_cast<int>(deg); ++k) {
      const A v = static_cast<A>(values[eStart + k]);
      buf[k] = v;
      folded = kernelspec::rowSoftmaxMaxCombine(lane, folded, kernelspec::rowSoftmaxMaxCandidate(lane, v));
    }
    const A m = kernelspec::rowSoftmaxMax(lane, folded);

    A s = static_cast<A>(0);
    for (int k = 0; k < static_cast<int>(deg); ++k) {
      const A ev = kernelspec::rowSoftmaxExponential(lane, buf[k], m);
      buf[k] = ev;
      s += ev;
    }
    s = kernelspec::rowSoftmaxSumFloor(lane, s);

    for (int k = 0; k < static_cast<int>(deg); ++k) {
      alpha[eStart + k] = static_cast<X>(kernelspec::rowSoftmaxProbability(lane, buf[k], s));
    }
    return;
  }

  A folded = lane.negativeInfinity();
  for (LongType e = eStart; e < eEnd; ++e)
    folded = kernelspec::rowSoftmaxMaxCombine(lane, folded,
                                              kernelspec::rowSoftmaxMaxCandidate(lane, static_cast<A>(values[e])));
  const A m = kernelspec::rowSoftmaxMax(lane, folded);

  A s = static_cast<A>(0);
  for (LongType e = eStart; e < eEnd; ++e) s += kernelspec::rowSoftmaxExponential(lane, static_cast<A>(values[e]), m);
  s = kernelspec::rowSoftmaxSumFloor(lane, s);

  // Each value is read before its own alpha is written, so alpha may alias values.
  for (LongType e = eStart; e < eEnd; ++e)
    alpha[e] = static_cast<X>(kernelspec::rowSoftmaxProbability(
        lane, kernelspec::rowSoftmaxExponential(lane, static_cast<A>(values[e]), m), s));
}

template <typename X, typename I>
static void csrRowSoftmaxCuda_(NDArray& values, NDArray& rowPtr, NDArray& alpha,
                                sd::LongType rows) {
  auto* stream = values.getContext()->getCudaStream();

  const X* vBuf  = reinterpret_cast<const X*>(values.specialBuffer());
  const I* rpBuf = reinterpret_cast<const I*>(rowPtr.specialBuffer());
  X*       aBuf  = reinterpret_cast<X*>(alpha.specialBuffer());

  if (rows == 0) return;

  const dim3 launchDims = sparseItemLaunchDims("sparse_map", rows);

  csrRowSoftmaxKernel<X, I><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      vBuf, rpBuf, aBuf, rows);
}

void csr_row_softmax(NDArray& values, NDArray& rowPtr, NDArray& alpha,
                     sd::LongType rows) {
  NDArray::prepareSpecialUse({&alpha}, {&values, &rowPtr});

  BUILD_DOUBLE_SELECTOR(values.dataType(), rowPtr.dataType(), csrRowSoftmaxCuda_,
                        (values, rowPtr, alpha, rows),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerSpecialUse({&alpha}, {&values, &rowPtr});
}

// ────────────────────────────────────────────────────────────────────────────
// Backward kernel: one thread per row
// ────────────────────────────────────────────────────────────────────────────

template <typename X, typename I>
static SD_KERNEL void csrRowSoftmaxBpKernel(
    const X* alpha,    // [nnz]    forward output
    const I* rowPtr,   // [rows+1] row pointers
    const X* gradOut,  // [nnz]    upstream gradient
    X*       dValues,  // [nnz]    output gradient
    LongType rows)
{
  const LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows) return;

  const LongType eStart = static_cast<LongType>(rowPtr[i]);
  const LongType eEnd   = static_cast<LongType>(rowPtr[i + 1]);
  if (eStart == eEnd) return;  // empty row

  using A = typename simdOps::AggregateType<X>::type;
  const kernelspec::ScalarSoftmaxLane<A> lane{};
  const LongType deg = eEnd - eStart;

  constexpr int kSmallRowBp = std::is_same<A, double>::value ? 8 : 16;
  if (deg <= kSmallRowBp) {
    A aVals[kSmallRowBp];
    A gVals[kSmallRowBp];
    A dot = static_cast<A>(0);
    for (int k = 0; k < static_cast<int>(deg); ++k) {
      const A a = static_cast<A>(alpha[eStart + k]);
      const A g = static_cast<A>(gradOut[eStart + k]);
      aVals[k] = a;
      gVals[k] = g;
      dot += a * g;
    }
    for (int k = 0; k < static_cast<int>(deg); ++k) {
      dValues[eStart + k] = static_cast<X>(kernelspec::softmaxGradient(lane, aVals[k], gVals[k], dot));
    }
    return;
  }

  // dot_i = sum_k alpha[k] * gradOut[k]
  A dot = static_cast<A>(0);
  for (LongType e = eStart; e < eEnd; ++e) dot += static_cast<A>(alpha[e]) * static_cast<A>(gradOut[e]);

  // dValues[k] = softmaxGradient(alpha[k], gradOut[k], dot_i)
  for (LongType e = eStart; e < eEnd; ++e)
    dValues[e] = static_cast<X>(
        kernelspec::softmaxGradient(lane, static_cast<A>(alpha[e]), static_cast<A>(gradOut[e]), dot));
}

template <typename X, typename I>
static void csrRowSoftmaxBpCuda_(NDArray& alpha, NDArray& rowPtr, NDArray& gradOut,
                                   NDArray& dValues, sd::LongType rows) {
  auto* stream = alpha.getContext()->getCudaStream();

  const X* aBuf  = reinterpret_cast<const X*>(alpha.specialBuffer());
  const I* rpBuf = reinterpret_cast<const I*>(rowPtr.specialBuffer());
  const X* goBuf = reinterpret_cast<const X*>(gradOut.specialBuffer());
  X*       dvBuf = reinterpret_cast<X*>(dValues.specialBuffer());

  if (rows == 0) return;

  const dim3 launchDims = sparseItemLaunchDims("sparse_map", rows);

  csrRowSoftmaxBpKernel<X, I><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      aBuf, rpBuf, goBuf, dvBuf, rows);
}

void csr_row_softmax_bp(NDArray& alpha, NDArray& rowPtr, NDArray& gradOut,
                         NDArray& dValues, sd::LongType rows) {
  NDArray::prepareSpecialUse({&dValues}, {&alpha, &rowPtr, &gradOut});

  BUILD_DOUBLE_SELECTOR(alpha.dataType(), rowPtr.dataType(), csrRowSoftmaxBpCuda_,
                        (alpha, rowPtr, gradOut, dValues, rows),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);

  NDArray::registerSpecialUse({&dValues}, {&alpha, &rowPtr, &gradOut});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
