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
// For each element j in gradOut (same shape as gather's forward output):
//   1. Decompose j into gradOut coords.
//   2. The gather-axis "slot" in gradOut coords holds indices sub-coords;
//      look up the actual axis index from the indices tensor.
//   3. Map to the corresponding dInput element and add.
//
// Single-threaded accumulation → no atomics needed on CPU.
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
// (possibly offset/stepped/F-order) indices view: value = static_cast<LongType>(stored value),
// clamped to [0, dimSize - 1] exactly like the forward gather (cross-backend contract; negatives
// -> 0). The forward pass read the clamped slice, so its gradient accumulates into that slice.
// Same semantics as the CUDA INT64 widening (helpers/cuda/gather_index_cast.cuh).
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
      dst[i] = v < 0 ? 0 : (v >= dimSize ? dimSize - 1 : v);
    }
  };
  samediff::Threads::parallel_for(func, 0, static_cast<LongType>(out.size()));
}

////////////////////////////////////////////////////////////////////////
// gatherIndices: clamped indices in the logical C order of the indices shape.
template <typename X>
static void gatherBpImpl(NDArray* indices, const std::vector<LongType>& gatherIndices, NDArray* gradOut,
                         NDArray* dInput, LongType axis) {
  const LongType inputRank  = dInput->rankOf();
  const LongType indicesRank = indices->rankOf();
  const LongType zRank      = gradOut->rankOf();  // = inputRank + indicesRank - 1

  const X* gradBuf  = gradOut->bufferAsT<X>();
  X*       dinBuf   = dInput->bufferAsT<X>();

  const auto zShapeInfo = gradOut->shapeInfo();
  const auto xShapeInfo = dInput->shapeInfo();

  const LongType* zShape  = shape::shapeOf(zShapeInfo);
  const LongType* zStride = shape::stride(zShapeInfo);
  const LongType* xStride = shape::stride(xShapeInfo);
  const LongType* yShape  = shape::shapeOf(indices->shapeInfo());

  const LongType gradLen = gradOut->lengthOf();

  for (LongType j = 0; j < gradLen; ++j) {
    // Decompose flat index j into gradOut coordinates
    LongType zCoords[SD_MAX_RANK] = {};
    INDEX2COORDS(j, zRank, zShape, zCoords);
    LongType zOffset;
    COORDS2INDEX(zRank, zStride, zCoords, zOffset);

    // indices sub-coordinates zCoords[axis .. axis+indicesRank-1] -> logical C-order position
    LongType yLinear = 0;
    for (LongType r = 0; r < indicesRank; ++r) {
      yLinear = yLinear * yShape[r] + zCoords[axis + r];
    }
    const LongType gatherIdx = gatherIndices[static_cast<size_t>(yLinear)];

    // Build dInput coordinates
    // pre-axis: zCoords[0..axis-1]  → xCoords[0..axis-1]
    // at axis:  gatherIdx           → xCoords[axis]
    // post-axis: zCoords[axis+indicesRank..zRank-1] → xCoords[axis+1..inputRank-1]
    LongType xCoords[SD_MAX_RANK] = {};
    for (LongType r = 0;       r < axis;       ++r) xCoords[r] = zCoords[r];
    xCoords[axis] = gatherIdx;
    for (LongType r = axis + 1; r < inputRank; ++r) xCoords[r] = zCoords[r + indicesRank - 1];

    LongType xOffset;
    COORDS2INDEX(inputRank, xStride, xCoords, xOffset);

    // Scatter-accumulate: dInput[xCoords] += gradOut[zCoords]
    dinBuf[xOffset] += gradBuf[zOffset];
  }
}

////////////////////////////////////////////////////////////////////////
void gatherBp(LaunchContext* context, NDArray* indices,
              NDArray* gradOut, NDArray* dInput, LongType axis) {
  // Zero dInput before scatter-accumulation.
  // Do NOT use dInput->assign(0): the literal 0 is a null-pointer constant, and the
  // scalar assign(T&) overload needs an lvalue, so assign(0) binds to
  // assign(NDArray* = nullptr) -> validateAssign -> nullptr->isEmpty() -> SIGSEGV.
  dInput->nullify();

  // Host-side scatter: indices/gradOut must be host-current and dInput's host copy must hold the
  // zeros written above (synchronizeWritables), on every backend that runs this helper.
  NDArray::preparePrimaryUse({dInput}, {indices, gradOut}, true);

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
