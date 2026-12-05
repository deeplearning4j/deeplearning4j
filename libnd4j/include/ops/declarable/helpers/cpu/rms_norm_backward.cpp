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
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <execution/Threads.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/cpu/RowBlockFold.h>
#include <ops/declarable/helpers/rms_norm.h>
#include <ops/op_types.h>

// The native CPU dedicated kernel for rms_norm_bp (ADR-0141's CPU row-kernel
// migration). Previously this op's CPU math lived in helpers/impl/
// rms_norm_backward.cpp -- a composite built from NDArray::reduceAlongDimension
// calls, the same generic per-TAD engine a plain REDUCE row uses -- which is
// why the KernelSpec row (KernelSpecOpTable.cpp's "rms_norm_bp") previously
// declared reduceKernelBlock() instead of forward rms_norm's own
// rmsNormRowBlock(). That composite now lives, UNCHANGED, in
// helpers/cuda/rms_norm_backward.cu (still the real native CUDA execution);
// this file replaces it for the CPU backend only with a dedicated per-row
// kernel that folds both of this op's row reductions (sumSq = sum(x^2), dot =
// sum(a*x), a = dy*gamma or dy) through kernelspec::resolveReduceBlock(
// rmsNormRowBlock(), rowLen) via RowBlockFold.h's rowBlockFoldPair -- the
// identical tree forward rms_norm's own helpers/cpu/rms_norm.cpp already
// folds its sumSq pass through, and the KernelSpec row now declares
// (reduceBlock(rmsNormRowBlock())) and marks nativeRowKernel = true so
// nativeCpuNormOrder (KernelTemplates.h) resolves that tree for host lanes
// instead of treating this normAuthored row as an unmigrated composite.
//
// Formulas are unchanged from the composite: r = 1/sqrt(mean(x^2) + eps);
// with a = dy*gamma (or dy when gamma is absent), dx = a*r - x*r^3*dot/rowLen,
// where dot = sum(a*x). gradGamma = sum over rows of dy*x*r (a rank-1 input is
// a single row) -- the KernelSpec row declines this third operand (it covers
// only the 2-operand [input, gradOut] -> gradIn form), so its own cross-row
// column accumulation below stays a plain sequential fold per column: it is
// not the row-level reduction the declared block describes, and the row never
// claims it is.
namespace sd {
namespace ops {
namespace helpers {

// Rows are logical C-order leading coordinates, not row * strideAt(-2).
// Buffer pointers already include the view base offset. Duplicated from
// rms_norm.cpp/layer_norm.cpp's own identical, file-local helper rather than
// hoisted, matching their existing convention.
static LongType rmsBackwardRowOffset(LongType row, const LongType* info) {
  const int leadingRank = shape::rank(info) - 1;
  LongType coords[SD_MAX_RANK];
  LongType offset;
  INDEX2COORDS(row, leadingRank, shape::shapeOf(info), coords);
  COORDS2INDEX(leadingRank, shape::stride(info), coords, offset);
  return offset;
}

// AccT is a pure function of the selected (Tx, Tdy, Tg) template types:
// simdOps::AggregateType<promote_type3<Tx,Tdy,Tg>>::type is DOUBLE when any of
// the three is DOUBLE, else FLOAT -- the identical "anyDouble" policy the
// prior composite computed at runtime from input/gradOut/gamma's dtypes
// (never gradIn's/gradGamma's own dtype), reproduced here at compile time so
// no runtime AccT branch is needed. When gamma is absent the caller passes
// Tx as the dummy Tg argument (promote_type3<Tx,Tdy,Tx> == promote_type2<Tx,Tdy>),
// matching rms_norm.cpp forward's own "default G to T when there is no gamma"
// convention.
template <typename Tx, typename Tdy, typename Tg>
static void rmsNormBackwardRow_(NDArray* input, NDArray* gradOut, NDArray* gamma, NDArray* dxAcc,
                                NDArray* gammaGradAcc, double epsilon) {
  using AccT = typename simdOps::AggregateType<typename math::promote_type3<Tx, Tdy, Tg>::type>::type;
  const LongType rowLen = input->sizeAt(-1);
  const LongType numRows = input->lengthOf() / rowLen;
  const LongType xs = input->strideAt(-1), dys = gradOut->strideAt(-1), dxs = dxAcc->strideAt(-1);
  const LongType gs = gamma != nullptr ? gamma->strideAt(0) : 1;
  const Tx* x = input->bufferAsT<Tx>();
  const Tdy* dy = gradOut->bufferAsT<Tdy>();
  const Tg* g = gamma != nullptr ? gamma->bufferAsT<Tg>() : nullptr;
  AccT* dx = dxAcc->bufferAsT<AccT>();
  const kernelspec::ReduceBlock block = kernelspec::resolveReduceBlock(kernelspec::rmsNormRowBlock(), rowLen);

  // r is needed per row for both dx and (optionally) gradGamma; staged in a
  // flat per-row buffer so the column pass below can read every row's r
  // after the row pass finishes, without refolding sumSq.
  std::vector<AccT> rPerRow(static_cast<size_t>(numRows));

  auto rowFunc = PRAGMA_THREADS_FOR {
    for (LongType row = start; row < stop; row += increment) {
      const LongType xo = rmsBackwardRowOffset(row, input->shapeInfo());
      const LongType dyo = rmsBackwardRowOffset(row, gradOut->shapeInfo());
      const LongType dxo = rmsBackwardRowOffset(row, dxAcc->shapeInfo());
      AccT sumSq, dot;
      rowBlockFoldPair<AccT>(
          rowLen, block,
          [&](LongType i, AccT& v0, AccT& v1) {
            const AccT xi = static_cast<AccT>(x[xo + i * xs]);
            const AccT ai = g != nullptr ? static_cast<AccT>(dy[dyo + i * dys]) * static_cast<AccT>(g[i * gs])
                                         : static_cast<AccT>(dy[dyo + i * dys]);
            v0 = xi * xi;
            v1 = ai * xi;
          },
          &sumSq, &dot);
      const AccT r = AccT(1) / math::sd_sqrt<AccT, AccT>(sumSq / AccT(rowLen) + AccT(epsilon));
      rPerRow[static_cast<size_t>(row)] = r;
      const AccT r3 = r * r * r;
      const AccT coefficient = (dot * r3) / AccT(rowLen);
      for (LongType i = 0; i < rowLen; ++i) {
        const AccT xi = static_cast<AccT>(x[xo + i * xs]);
        const AccT ai = g != nullptr ? static_cast<AccT>(dy[dyo + i * dys]) * static_cast<AccT>(g[i * gs])
                                     : static_cast<AccT>(dy[dyo + i * dys]);
        dx[dxo + i * dxs] = ai * r - xi * coefficient;
      }
    }
  };
  samediff::Threads::parallel_tad(rowFunc, 0, numRows);

  if (gammaGradAcc != nullptr) {
    AccT* gg = gammaGradAcc->bufferAsT<AccT>();
    const LongType ggs = gammaGradAcc->strideAt(0);
    auto colFunc = PRAGMA_THREADS_FOR {
      for (LongType col = start; col < stop; col += increment) {
        AccT sum = AccT(0);
        for (LongType row = 0; row < numRows; ++row) {
          const LongType xo = rmsBackwardRowOffset(row, input->shapeInfo());
          const LongType dyo = rmsBackwardRowOffset(row, gradOut->shapeInfo());
          sum += static_cast<AccT>(dy[dyo + col * dys]) * static_cast<AccT>(x[xo + col * xs]) *
                 rPerRow[static_cast<size_t>(row)];
        }
        gg[col * ggs] = sum;
      }
    };
    samediff::Threads::parallel_for(colFunc, 0, rowLen);
  }
}

void rmsNormBackward(LaunchContext* context, NDArray* input, NDArray* gradOut, NDArray* gamma, NDArray* gradIn,
                     NDArray* gradGamma, double epsilon) {
  if (gradGamma != nullptr && gamma == nullptr) THROW_EXCEPTION("rmsNormBackward: gradGamma requires gamma");
  if (input->isEmpty()) {
    // No rows contribute to the gamma gradient.
    if (gradGamma != nullptr && !gradGamma->isEmpty()) gradGamma->nullify();
    return;
  }

  const int rank = input->rankOf();
  const LongType rowLen = input->sizeAt(-1);
  // ADR-0166: input/gradOut/gamma are SD_FLOAT_TYPES-only (the BUILD_TRIPLE_SELECTOR dispatch
  // below), so DataTypeUtils::accumulatorType on the pairwise-joined type gives the identical
  // DOUBLE-if-any-input-is-DOUBLE-else-FLOAT32 answer this hand-rolled chain computed, through
  // the one canonical join instead of a local copy.
  DataType joinedType = DataTypeUtils::pickPairwiseResultType(input->dataType(), gradOut->dataType());
  if (gamma != nullptr) joinedType = DataTypeUtils::pickPairwiseResultType(joinedType, gamma->dataType());
  const DataType calcType = DataTypeUtils::accumulatorType(joinedType);

  std::vector<LongType> shape(shape::shapeOf(input->shapeInfo()), shape::shapeOf(input->shapeInfo()) + rank);
  NDArray dxAcc('c', shape, calcType, context);
  std::vector<LongType> gammaGradShape{rowLen};
  NDArray gammaGradAcc('c', gammaGradShape, calcType, context);

  NDArray::preparePrimaryUse({&dxAcc, &gammaGradAcc}, {input, gradOut, gamma});
  const auto gammaType = gamma != nullptr ? gamma->dataType() : input->dataType();
  BUILD_TRIPLE_SELECTOR(input->dataType(), gradOut->dataType(), gammaType, rmsNormBackwardRow_,
                        (input, gradOut, gamma, &dxAcc, gradGamma != nullptr ? &gammaGradAcc : nullptr, epsilon),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({&dxAcc, &gammaGradAcc}, {input, gradOut, gamma});

  gradIn->assign(&dxAcc);
  if (gradGamma != nullptr) gradGamma->assign(&gammaGradAcc);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
