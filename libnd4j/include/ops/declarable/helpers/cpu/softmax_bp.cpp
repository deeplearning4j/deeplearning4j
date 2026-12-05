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
#if NOT_EXCLUDED(OP_softmax)
#include <vector>
#include <array/DataTypeUtils.h>
#include <execution/Threads.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <helpers/ConstantTadHelper.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/activations.h>
#include <ops/declarable/helpers/cpu/RowBlockFold.h>
#include <ops/op_types.h>

// The native CPU dedicated kernel for softmax_bp (ADR-0141's CPU row-kernel
// migration). dx = s * (dy - sum_axis(s * dy)) -- read KernelSpecOpTable.cpp's
// "softmax_bp" row and NormContract.cpp's softmaxBpProgram comment first for
// the exact, already bit-verified native sequence this kernel replays:
// temp_j := storageRound_T(dy_j * s_j); r0 := sum_j temp_j; diff_j :=
// storageRound_T(dy_j - storageRound_T(r0)); dx_j := storageRound_T(s_j *
// diff_j). The one row reduction (r0) now folds through
// kernelspec::resolveReduceBlock(softmaxRowBlock(), rowLen) via
// RowBlockFold.h's rowBlockFold -- the identical tree forward softmax's own
// SoftmaxNumerics.h already folds its sum-of-exp pass through -- instead of
// the generic per-TAD NDArray::reduceAlongDimension this op's CPU math used
// before (still the real native CUDA execution, unchanged, in
// helpers/cuda/softmax_bp.cu).
//
// softmax_bp's DECLARE_TYPES does not call setSameMode(true), so gradO,
// softmaxedOut and gradI/output may legally carry independent float dtypes.
// The dedicated kernel below assumes the realistic, KernelSpec-modeled case
// (all three share one storage dtype T, exactly what every compiled lane
// that resolves this row ever instantiates) and is templated on that single
// T; a genuine dtype mismatch, or a gradO that only broadcasts to s, runs
// softmaxBpComposite below, the unchanged, fully dtype- and broadcast-general
// prior implementation.
namespace sd {
namespace ops {
namespace helpers {

// The exact prior native implementation (byte-identical to the NDArray
// sequence helpers/cuda/softmax_bp.cu still runs): kept here, unchanged, as
// the CPU fallback for operand dtype combinations the dedicated row kernel
// below does not cover.
static void softmaxBpComposite(NDArray* gradO, NDArray* softmaxedOut, NDArray* gradI, const int dimension) {
  gradI->assign(softmaxedOut);

  std::vector<sd::LongType> dimVector = {dimension};
  auto* temp = (*gradI) * (*gradO);
  auto* sumAlongDim = temp->reduceAlongDimension(reduce::Sum, &dimVector, true);
  delete temp;

  auto* diff = (*gradO) - (*sumAlongDim);
  if (sumAlongDim != nullptr && !sumAlongDim->isView()) delete sumAlongDim;

  auto* result = (*gradI) * (*diff);
  delete diff;

  gradI->assign(result);
  delete result;
}

template <typename T>
static void softmaxBpRow_(NDArray* gradO, NDArray* s, NDArray* gradI, int axis) {
  using AccT = typename simdOps::AggregateType<T>::type;
  auto gradOPack = ConstantTadHelper::getInstance().tadForDimensions(gradO->shapeInfo(), static_cast<LongType>(axis));
  auto sPack = ConstantTadHelper::getInstance().tadForDimensions(s->shapeInfo(), static_cast<LongType>(axis));
  auto gradIPack = ConstantTadHelper::getInstance().tadForDimensions(gradI->shapeInfo(), static_cast<LongType>(axis));
  const auto* gradOOffsets = gradOPack->primaryOffsets();
  const auto* sOffsets = sPack->primaryOffsets();
  const auto* gradIOffsets = gradIPack->primaryOffsets();
  const LongType count = gradOPack->numberOfTads();
  const LongType rowLen = gradO->sizeAt(axis);
  const LongType dyStride = gradO->strideAt(axis);
  const LongType sStride = s->strideAt(axis);
  const LongType dxStride = gradI->strideAt(axis);
  const T* dy = gradO->bufferAsT<T>();
  const T* sb = s->bufferAsT<T>();
  T* dx = gradI->bufferAsT<T>();
  const kernelspec::ReduceBlock block = kernelspec::resolveReduceBlock(kernelspec::softmaxRowBlock(), rowLen);
  auto func = PRAGMA_THREADS_FOR {
    for (LongType row = start; row < stop; row += increment) {
      const T* dyRow = dy + gradOOffsets[row];
      const T* sRow = sb + sOffsets[row];
      T* dxRow = dx + gradIOffsets[row];
      // temp_j = storageRound_T(dy_j * s_j), widened back to AccT for the
      // SUM fold -- matches softmaxBpProgram's prologue + SUM pass exactly.
      const AccT r0 = rowBlockFold<AccT>(
          rowLen, block,
          [&](LongType j) {
            const AccT product = static_cast<AccT>(dyRow[j * dyStride]) * static_cast<AccT>(sRow[j * sStride]);
            return static_cast<AccT>(static_cast<T>(product));
          });
      const T r0T = static_cast<T>(r0);
      for (LongType j = 0; j < rowLen; ++j) {
        const T diffT = static_cast<T>(static_cast<AccT>(dyRow[j * dyStride]) - static_cast<AccT>(r0T));
        dxRow[j * dxStride] = static_cast<T>(static_cast<AccT>(sRow[j * sStride]) * static_cast<AccT>(diffT));
      }
    }
  };
  samediff::Threads::parallel_tad(func, 0, count);
}

void softmaxBp(LaunchContext* context, NDArray* gradO, NDArray* softmaxedOut, NDArray* gradI, const int dimension) {
  NDArray::preparePrimaryUse({gradI}, {gradO, softmaxedOut});
  // The row kernel walks gradO, s and gradI as aligned TADs along `dimension`, so it needs all three in one
  // shape. gradO may legally be broadcastable to s instead -- the loss seed for a non-scalar loss is a scalar
  // one -- and the composite broadcasts it, exactly as the CUDA helper does for every call.
  const bool aligned = gradO->isSameShape(softmaxedOut) && gradI->isSameShape(softmaxedOut);
  if (aligned && gradO->dataType() == softmaxedOut->dataType() && softmaxedOut->dataType() == gradI->dataType()) {
    BUILD_SINGLE_SELECTOR(gradI->dataType(), softmaxBpRow_, (gradO, softmaxedOut, gradI, dimension), SD_FLOAT_TYPES);
  } else {
    softmaxBpComposite(gradO, softmaxedOut, gradI, dimension);
  }
  NDArray::registerPrimaryUse({gradI}, {gradO, softmaxedOut});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
