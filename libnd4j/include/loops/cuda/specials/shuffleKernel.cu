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
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See
 * the License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// @author raver119@gmail.com
// @author Yurii Shyrma, created on 15.11.2018
//
#include <loops/special_kernels.h>

namespace sd {

// Offset of element `element` of slot `slot`. With null TAD offsets the slot is a single element of a
// rank-1 array described by slotShapeInfo; otherwise slotShapeInfo is the TAD shape info.
SD_DEVICE SD_INLINE LongType shuffleSlotOffset(const LongType *slotShapeInfo, const LongType *tadOffsets,
                                               LongType slot, LongType element) {
  const auto rank = shape::rank(slotShapeInfo);
  const auto *shape = shape::shapeOf(slotShapeInfo);
  const auto *stride = shape::stride(slotShapeInfo);
  LongType coords[SD_MAX_RANK];
  LongType offset;
  if (tadOffsets == nullptr) {
    INDEX2COORDS(slot, rank, shape, coords);
    COORDS2INDEX(rank, stride, coords, offset);
    return offset;
  }
  INDEX2COORDS(element, rank, shape, coords);
  COORDS2INDEX(rank, stride, coords, offset);
  return tadOffsets[slot] + offset;
}

template <typename T>
SD_KERNEL void packShuffleSlots(const T *x, const LongType *xSlotShapeInfo, const LongType *xTadOffsets,
                                const T *z, const LongType *zSlotShapeInfo, const LongType *zTadOffsets,
                                LongType xSlots, const LongType *sourceSlots, LongType moveCount,
                                LongType slotLength, T *scratch) {
  const LongType total = moveCount * slotLength;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linear < total;
       linear += step) {
    const LongType move = linear / slotLength;
    const LongType element = linear - move * slotLength;
    const LongType slot = sourceSlots[move];
    scratch[linear] = slot < xSlots
                          ? x[shuffleSlotOffset(xSlotShapeInfo, xTadOffsets, slot, element)]
                          : z[shuffleSlotOffset(zSlotShapeInfo, zTadOffsets, slot - xSlots, element)];
  }
}

template <typename T>
SD_KERNEL void unpackShuffleSlots(T *x, const LongType *xSlotShapeInfo, const LongType *xTadOffsets, T *z,
                                  const LongType *zSlotShapeInfo, const LongType *zTadOffsets, LongType xSlots,
                                  const LongType *destinationSlots, LongType moveCount, LongType slotLength,
                                  const T *scratch) {
  const LongType total = moveCount * slotLength;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linear < total;
       linear += step) {
    const LongType move = linear / slotLength;
    const LongType element = linear - move * slotLength;
    const LongType slot = destinationSlots[move];
    if (slot < xSlots)
      x[shuffleSlotOffset(xSlotShapeInfo, xTadOffsets, slot, element)] = scratch[linear];
    else
      z[shuffleSlotOffset(zSlotShapeInfo, zTadOffsets, slot - xSlots, element)] = scratch[linear];
  }
}

template <typename T>
SD_HOST void shuffleKernelGeneric(dim3 &launchDims, cudaStream_t *stream, void *vx, const LongType *xSlotShapeInfo,
                                  const LongType *xTadOffsets, void *vz, const LongType *zSlotShapeInfo,
                                  const LongType *zTadOffsets, LongType xSlots, const LongType *sourceSlots,
                                  const LongType *destinationSlots, LongType moveCount, LongType slotLength,
                                  void *scratch) {
  if (moveCount <= 0 || slotLength <= 0) return;

  auto *x = reinterpret_cast<T *>(vx);
  auto *z = reinterpret_cast<T *>(vz);
  auto *staged = reinterpret_cast<T *>(scratch);

  // Both passes are grid-stride over moveCount * slotLength, so the configured grid only bounds
  // occupancy; it never limits how much is moved.
  packShuffleSlots<T><<<launchDims.x, launchDims.y, 0, *stream>>>(
      x, xSlotShapeInfo, xTadOffsets, z, zSlotShapeInfo, zTadOffsets, xSlots, sourceSlots, moveCount, slotLength,
      staged);
  DebugHelper::checkErrorCode(stream, "packShuffleSlots(...) failed");

  unpackShuffleSlots<T><<<launchDims.x, launchDims.y, 0, *stream>>>(
      x, xSlotShapeInfo, xTadOffsets, z, zSlotShapeInfo, zTadOffsets, xSlots, destinationSlots, moveCount,
      slotLength, staged);
  DebugHelper::checkErrorCode(stream, "unpackShuffleSlots(...) failed");
}

BUILD_SINGLE_TEMPLATE(void shuffleKernelGeneric,
                      (dim3 & launchDims, cudaStream_t *stream, void *vx, const sd::LongType *xSlotShapeInfo,
                       const sd::LongType *xTadOffsets, void *vz, const sd::LongType *zSlotShapeInfo,
                       const sd::LongType *zTadOffsets, sd::LongType xSlots, const sd::LongType *sourceSlots,
                       const sd::LongType *destinationSlots, sd::LongType moveCount, sd::LongType slotLength,
                       void *scratch),
                      SD_COMMON_TYPES);

}  // namespace sd
