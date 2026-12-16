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
#include <algorithm>
#include <vector>
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <execution/Threads.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <graph/kernelspec/VendorTensorLayout.h>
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

  const bool xDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(input->shapeInfo()).isDenseC();
  const bool dyDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(gradOut->shapeInfo()).isDenseC();
  const bool dxDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(dxAcc->shapeInfo()).isDenseC();
  const bool unitStrides = (xs == 1 && dys == 1 && dxs == 1 && (g == nullptr || gs == 1));

  // r is needed per row for gradGamma; skip allocating it when gradGamma is absent.
  std::vector<AccT> rPerRow;
  if (gammaGradAcc != nullptr) {
    rPerRow.resize(static_cast<size_t>(numRows));
  }
  AccT* rPerRowPtr = gammaGradAcc != nullptr ? rPerRow.data() : nullptr;

  auto rowFunc = PRAGMA_THREADS_FOR {
    for (LongType row = start; row < stop; row += increment) {
      const LongType xo = xDenseC ? row * rowLen : rmsBackwardRowOffset(row, input->shapeInfo());
      const LongType dyo = dyDenseC ? row * rowLen : rmsBackwardRowOffset(row, gradOut->shapeInfo());
      const LongType dxo = dxDenseC ? row * rowLen : rmsBackwardRowOffset(row, dxAcc->shapeInfo());
      AccT sumSq, dot;
      if (unitStrides) {
        const Tx* xRow = x + xo;
        const Tdy* dyRow = dy + dyo;
        AccT* dxRow = dx + dxo;
        if (g != nullptr) {
          rowBlockFoldPair<AccT>(
              rowLen, block,
              [&](LongType i, AccT& v0, AccT& v1) {
                const AccT xi = static_cast<AccT>(xRow[i]);
                const AccT ai = static_cast<AccT>(dyRow[i]) * static_cast<AccT>(g[i]);
                v0 = xi * xi;
                v1 = ai * xi;
              },
              &sumSq, &dot);
        } else {
          rowBlockFoldPair<AccT>(
              rowLen, block,
              [&](LongType i, AccT& v0, AccT& v1) {
                const AccT xi = static_cast<AccT>(xRow[i]);
                const AccT ai = static_cast<AccT>(dyRow[i]);
                v0 = xi * xi;
                v1 = ai * xi;
              },
              &sumSq, &dot);
        }
        const AccT r = AccT(1) / math::sd_sqrt<AccT, AccT>(sumSq / AccT(rowLen) + AccT(epsilon));
        if (rPerRowPtr != nullptr) rPerRowPtr[row] = r;
        const AccT r3 = r * r * r;
        const AccT coefficient = (dot * r3) / AccT(rowLen);
        if (g != nullptr) {
          PRAGMA_OMP_SIMD
          for (LongType i = 0; i < rowLen; ++i) {
            const AccT xi = static_cast<AccT>(xRow[i]);
            const AccT ai = static_cast<AccT>(dyRow[i]) * static_cast<AccT>(g[i]);
            dxRow[i] = ai * r - xi * coefficient;
          }
        } else {
          PRAGMA_OMP_SIMD
          for (LongType i = 0; i < rowLen; ++i) {
            const AccT xi = static_cast<AccT>(xRow[i]);
            const AccT ai = static_cast<AccT>(dyRow[i]);
            dxRow[i] = ai * r - xi * coefficient;
          }
        }
      } else {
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
        if (rPerRowPtr != nullptr) rPerRowPtr[row] = r;
        const AccT r3 = r * r * r;
        const AccT coefficient = (dot * r3) / AccT(rowLen);
        for (LongType i = 0; i < rowLen; ++i) {
          const AccT xi = static_cast<AccT>(x[xo + i * xs]);
          const AccT ai = g != nullptr ? static_cast<AccT>(dy[dyo + i * dys]) * static_cast<AccT>(g[i * gs])
                                       : static_cast<AccT>(dy[dyo + i * dys]);
          dx[dxo + i * dxs] = ai * r - xi * coefficient;
        }
      }
    }
  };
  samediff::Threads::parallel_tad(rowFunc, 0, numRows);

  if (gammaGradAcc != nullptr) {
    AccT* gg = gammaGradAcc->bufferAsT<AccT>();
    const LongType ggs = gammaGradAcc->strideAt(0);
    std::vector<LongType> xRowOff;
    std::vector<LongType> dyRowOff;
    if (!xDenseC) {
      xRowOff.resize(static_cast<size_t>(numRows));
      for (LongType row = 0; row < numRows; ++row) {
        xRowOff[static_cast<size_t>(row)] = rmsBackwardRowOffset(row, input->shapeInfo());
      }
    }
    if (!dyDenseC) {
      dyRowOff.resize(static_cast<size_t>(numRows));
      for (LongType row = 0; row < numRows; ++row) {
        dyRowOff[static_cast<size_t>(row)] = rmsBackwardRowOffset(row, gradOut->shapeInfo());
      }
    }
    const LongType* xRowOffPtr = xRowOff.data();
    const LongType* dyRowOffPtr = dyRowOff.data();
    const bool colUnitStrides = (xs == 1 && dys == 1 && ggs == 1);

    // L1-tiled row-outer, col-inner accumulation: exact ascending-row order per column (0-ULP identical),
    // unit-stride sequential reads of x and dy, and O(numRows) instead of O(numRows * rowLen) row offset lookups.
    auto colFunc = PRAGMA_THREADS_FOR {
      if (colUnitStrides && increment == 1) {
        constexpr LongType COL_TILE = 256;
        AccT sumTile[COL_TILE];
        for (LongType c0 = start; c0 < stop; c0 += COL_TILE) {
          const LongType tileLen = std::min(COL_TILE, stop - c0);
          std::fill_n(sumTile, tileLen, AccT(0));
          for (LongType row = 0; row < numRows; ++row) {
            const LongType xo = xDenseC ? row * rowLen : xRowOffPtr[row];
            const LongType dyo = dyDenseC ? row * rowLen : dyRowOffPtr[row];
            const Tdy* dyRow = dy + dyo + c0;
            const Tx* xRow = x + xo + c0;
            const AccT rRow = rPerRowPtr[row];
            PRAGMA_OMP_SIMD
            for (LongType t = 0; t < tileLen; ++t) {
              sumTile[t] += static_cast<AccT>(dyRow[t]) * static_cast<AccT>(xRow[t]) * rRow;
            }
          }
          PRAGMA_OMP_SIMD
          for (LongType t = 0; t < tileLen; ++t) {
            gg[c0 + t] = sumTile[t];
          }
        }
      } else {
        for (LongType col = start; col < stop; col += increment) {
          AccT sum = AccT(0);
          for (LongType row = 0; row < numRows; ++row) {
            const LongType xo = xDenseC ? row * rowLen : xRowOffPtr[row];
            const LongType dyo = dyDenseC ? row * rowLen : dyRowOffPtr[row];
            sum += static_cast<AccT>(dy[dyo + col * dys]) * static_cast<AccT>(x[xo + col * xs]) * rPerRowPtr[row];
          }
          gg[col * ggs] = sum;
        }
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

  const bool directDx =
      gradIn->dataType() == calcType && gradIn->dataBuffer() != input->dataBuffer() &&
      gradIn->dataBuffer() != gradOut->dataBuffer() && (gamma == nullptr || gradIn->dataBuffer() != gamma->dataBuffer());
  const bool directGg =
      gradGamma != nullptr && gradGamma->dataType() == calcType && gradGamma->dataBuffer() != input->dataBuffer() &&
      gradGamma->dataBuffer() != gradOut->dataBuffer() &&
      (gamma == nullptr || gradGamma->dataBuffer() != gamma->dataBuffer()) &&
      gradGamma->dataBuffer() != gradIn->dataBuffer();

  NDArray* dxAccOwned = nullptr;
  NDArray* gammaGradAccOwned = nullptr;
  if (!directDx) {
    std::vector<LongType> shape(shape::shapeOf(input->shapeInfo()), shape::shapeOf(input->shapeInfo()) + rank);
    dxAccOwned = new NDArray('c', shape, calcType, context);
  }
  if (gradGamma != nullptr && !directGg) {
    std::vector<LongType> gammaGradShape{rowLen};
    gammaGradAccOwned = new NDArray('c', gammaGradShape, calcType, context);
  }
  NDArray* dxTarget = directDx ? gradIn : dxAccOwned;
  NDArray* ggTarget = gradGamma != nullptr ? (directGg ? gradGamma : gammaGradAccOwned) : nullptr;

  std::vector<NDArray*> writes = {dxTarget};
  if (ggTarget != nullptr) writes.push_back(ggTarget);
  NDArray::preparePrimaryUse(writes, {input, gradOut, gamma});
  const auto gammaType = gamma != nullptr ? gamma->dataType() : input->dataType();
  BUILD_TRIPLE_SELECTOR(input->dataType(), gradOut->dataType(), gammaType, rmsNormBackwardRow_,
                        (input, gradOut, gamma, dxTarget, ggTarget, epsilon),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse(writes, {input, gradOut, gamma});

  if (dxAccOwned != nullptr) {
    gradIn->assign(dxAccOwned);
    delete dxAccOwned;
  }
  if (gammaGradAccOwned != nullptr) {
    gradGamma->assign(gammaGradAccOwned);
    delete gammaGradAccOwned;
  }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
