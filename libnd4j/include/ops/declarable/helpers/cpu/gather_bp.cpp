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
// CPU gather_bp helper.
//
// gradOut is laid out [outer..., indices..., inner...] and dInput [outer..., dimSize, inner...].
// Index positions are grouped by the dInput slice they gathered (stable counting sort), then
// every dInput element is owned by one thread, which sums its contributions in increasing
// index position. That is the order a sequential scatter-add uses, so the result is
// deterministic and identical to it, with no atomics and no separate zero-fill pass.
//

#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/gather_bp.h>
#include <system/op_boilerplate.h>
#include <types/types.h>

#include <vector>

#if NOT_EXCLUDED(OP_gather_bp)

namespace sd {
namespace ops {
namespace helpers {

////////////////////////////////////////////////////////////////////////
// Reads every declared integer index dtype (ALL_INTS) once, in logical C order, from the
// (possibly offset/stepped/F-order) indices view: value = static_cast<LongType>(stored value). An
// index outside [0, dimSize) is recorded as -1 (ADR 0128 adjoint: the forward gather zero-fills
// that slice instead of reading dInput, so its gradient contribution is skipped below, never
// clamped onto another slice's gradient). Same semantics as the CUDA INT64 widening
// (helpers/cuda/gather_index_cast.cuh).
template <typename Y>
static void gatherBpReadIndices_(NDArray* indices, const LongType dimSize, std::vector<LongType>& out) {
  const Y* y = indices->bufferAsT<Y>();
  const LongType rank = indices->rankOf();
  const LongType* yShape = shape::shapeOf(indices->shapeInfo());
  const LongType* yStride = shape::stride(indices->shapeInfo());
  LongType* dst = out.data();
  auto func = PRAGMA_THREADS_FOR {
    LongType yCoords[SD_MAX_RANK];
    for (auto i = start; i < stop; i++) {
      LongType yOffset;
      INDEX2COORDS(i, rank, yShape, yCoords);
      COORDS2INDEX(rank, yStride, yCoords, yOffset);
      const LongType v = static_cast<LongType>(y[yOffset]);
      dst[i] = (v < 0 || v >= dimSize) ? -1 : v;
    }
  };
  samediff::Threads::parallel_for(func, 0, static_cast<LongType>(out.size()));
}

////////////////////////////////////////////////////////////////////////
// gatherIndices: the logical C order of the indices shape; -1 marks a forward index that was out
// of range, whose gradient contribution is skipped (ADR 0128).
template <typename X>
static void gatherBpImpl(NDArray* indices, const std::vector<LongType>& gatherIndices, NDArray* gradOut,
                         NDArray* dInput, LongType axis) {
  const LongType inputRank = dInput->rankOf();
  const LongType indicesRank = indices->rankOf();
  const LongType zRank = gradOut->rankOf();  // = inputRank + indicesRank - 1
  const LongType dimSize = dInput->sizeAt(axis);
  const LongType numIndices = static_cast<LongType>(gatherIndices.size());

  // positions[sliceStart[d] .. sliceStart[d + 1]) are the index positions that gathered slice d,
  // in increasing order; out-of-range positions (-1) belong to no slice.
  std::vector<LongType> sliceStart(static_cast<size_t>(dimSize) + 1, 0);
  for (LongType k = 0; k < numIndices; ++k)
    if (gatherIndices[k] >= 0) ++sliceStart[gatherIndices[k] + 1];
  for (LongType d = 0; d < dimSize; ++d) sliceStart[d + 1] += sliceStart[d];
  std::vector<LongType> positions(static_cast<size_t>(sliceStart[dimSize]));
  std::vector<LongType> next(sliceStart.begin(), sliceStart.end() - 1);
  for (LongType k = 0; k < numIndices; ++k)
    if (gatherIndices[k] >= 0) positions[next[gatherIndices[k]]++] = k;

  const X* gradBuf = gradOut->bufferAsT<X>();
  X* dinBuf = dInput->bufferAsT<X>();
  const LongType* xShape = dInput->shapeOf();
  const LongType* xStride = dInput->stridesOf();
  const LongType* zStride = gradOut->stridesOf();
  const LongType* yShape = indices->shapeOf();
  const LongType* starts = sliceStart.data();
  const LongType* order = positions.data();

  auto func = PRAGMA_THREADS_FOR {
    LongType xCoords[SD_MAX_RANK] = {};
    LongType yCoords[SD_MAX_RANK] = {};
    LongType zCoords[SD_MAX_RANK] = {};
    for (auto e = start; e < stop; ++e) {
      LongType xOffset;
      INDEX2COORDS(e, inputRank, xShape, xCoords);
      COORDS2INDEX(inputRank, xStride, xCoords, xOffset);
      // gradOut coordinates outside the indices block are dInput's, minus the gathered axis
      for (LongType r = 0; r < axis; ++r) zCoords[r] = xCoords[r];
      for (LongType r = axis + 1; r < inputRank; ++r) zCoords[r + indicesRank - 1] = xCoords[r];
      const LongType slice = xCoords[axis];
      X sum = static_cast<X>(0);
      for (LongType p = starts[slice]; p < starts[slice + 1]; ++p) {
        LongType zOffset;
        INDEX2COORDS(order[p], indicesRank, yShape, yCoords);
        for (LongType r = 0; r < indicesRank; ++r) zCoords[axis + r] = yCoords[r];
        COORDS2INDEX(zRank, zStride, zCoords, zOffset);
        sum += gradBuf[zOffset];
      }
      dinBuf[xOffset] = sum;
    }
  };
  samediff::Threads::parallel_for(func, 0, dInput->lengthOf());
}

////////////////////////////////////////////////////////////////////////
void gatherBp(LaunchContext* context, NDArray* indices,
              NDArray* gradOut, NDArray* dInput, LongType axis) {
  // gatherBpImpl writes every dInput element (zero where no index gathered it), so dInput needs
  // no zero-fill; indices and gradOut must be host-current.
  NDArray::preparePrimaryUse({dInput}, {indices, gradOut});

  std::vector<LongType> gatherIndices(static_cast<size_t>(indices->lengthOf()));
  BUILD_SINGLE_SELECTOR(indices->dataType(), gatherBpReadIndices_, (indices, dInput->sizeAt(axis), gatherIndices),
                        SD_INTEGER_TYPES);
  BUILD_SINGLE_SELECTOR(gradOut->dataType(), gatherBpImpl, (indices, gatherIndices, gradOut, dInput, axis),
                        SD_COMMON_TYPES);

  NDArray::registerPrimaryUse({dInput}, {indices, gradOut});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_gather_bp)
