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

//
// Split from NativeOps.cu to reduce object file size for SD_GCC_FUNCTRACE builds
// Contains: shuffle
//

#include <cuda.h>

#include <execution/LaunchContext.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/DebugHelper.h>
#include <helpers/ShuffleSlotPlan.h>
#include <legacy/NativeOps.h>
#include <loops/special_kernels.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <system/common.h>
#include <array/ArrayOptions.h>
#include <helpers/shape.h>
#include <execution/cuda/LaunchDims.h>

#include <string>
#include <vector>

// Same contract on every backend (helpers/ShuffleSlotPlan.h): for r = 0 .. slots - 1 in order, when
// map[r] >= 0, slot r of x is swapped with slot map[r] of z (a slot is a TAD, or an element of a rank-1
// array). Swaps that share a slot are order-dependent, so they are never run concurrently: the ordered
// swaps are composed on the host over the shuffle map (index metadata only) into the final origin of
// every slot, and the device then moves each displaced slot once, in parallel, through scratch.
void shuffle(sd::Pointer *extras,
             OpaqueNDArrayArr x,
             OpaqueNDArrayArr z,
             int N,
             OpaqueNDArray dimension,
             OpaqueNDArray shuffleMap) {
  try {
    if (N <= 0) return;
    if (x == nullptr || z == nullptr || dimension == nullptr || shuffleMap == nullptr) {
      THROW_EXCEPTION("shuffle requires non-null arrays");
    }

    std::string error;
    std::vector<int> map;
    if (!sd::shuffle_plan::readShuffleMap(shuffleMap, map, error)) THROW_EXCEPTION(error.c_str());

    sd::LongType* dimensions = reinterpret_cast<sd::LongType*>(dimension->buffer());
    sd::LongType dimLength = shape::length(dimension->shapeInfo());

    // Validate and plan every array before any device work, so a rejected map leaves all arrays untouched.
    struct ArrayPlan {
      sd::shuffle_plan::ShuffleSlotLayout layout;
      std::vector<sd::LongType> moves;
    };
    std::vector<ArrayPlan> plans(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
      auto* source = x[i];
      auto* target = z[i];
      auto& plan = plans[static_cast<size_t>(i)];
      if (!sd::shuffle_plan::resolveShuffleSlotLayout(source, target, dimensions, dimLength, plan.layout, error)) {
        THROW_EXCEPTION(error.c_str());
      }
      if (source->lengthOf() == 0) continue;
      const bool inPlace = sd::shuffle_plan::shuffleIsInPlace(source->specialBuffer(), source->shapeInfo(),
                                                             target->specialBuffer(), target->shapeInfo());
      if (!sd::shuffle_plan::composeShuffleMoves(map, plan.layout.slots, inPlace, plan.moves, error)) {
        THROW_EXCEPTION(error.c_str());
      }
    }

    cudaStream_t *stream = nullptr;
    if (extras != nullptr && extras[1] != nullptr) {
      stream = reinterpret_cast<cudaStream_t *>(extras[1]);
    } else {
      stream = sd::LaunchContext::defaultContext()->getCudaStream();
    }
    // The move table is composed on the host from a host-drawn shuffle map and uploaded from a
    // local vector: a captured graph would bake this one permutation in and replay an upload from
    // a host vector that no longer exists. Reject capture explicitly instead.
    if (sd::DebugHelper::streamIsBeingCaptured(stream)) {
      THROW_EXCEPTION("shuffle: cannot run during CUDA graph capture (host-composed move table)");
    }
    dim3 launchDims = getLaunchDims("shuffle");

    int deviceId = 0;
    cudaGetDevice(&deviceId);
    auto& pool = sd::memory::CudaMemoryPool::getInstance();

    for (int i = 0; i < N; ++i) {
      auto* source = x[i];
      auto* target = z[i];
      auto& plan = plans[static_cast<size_t>(i)];
      const auto moveCount = static_cast<sd::LongType>(plan.moves.size() / 2);
      if (moveCount == 0) continue;

      // TadPacks own the device TAD shape/offset buffers read by the kernels; plan.layout keeps them alive.
      const sd::LongType* xSlotShapeInfo = source->specialShapeInfo();
      const sd::LongType* zSlotShapeInfo = target->specialShapeInfo();
      const sd::LongType* xTadOffsets = nullptr;
      const sd::LongType* zTadOffsets = nullptr;
      if (plan.layout.xPack != nullptr) {
        xSlotShapeInfo = plan.layout.xPack->specialShapeInfo();
        zSlotShapeInfo = plan.layout.zPack->specialShapeInfo();
        xTadOffsets = plan.layout.xPack->specialOffsets();
        zTadOffsets = plan.layout.zPack->specialOffsets();
      }
      const sd::LongType xSlots = plan.layout.slots;
      const sd::LongType slotLength = plan.layout.slotLength;

      source->prepareSpecialUse({source, target}, {source, target});

      auto* deviceMoves = reinterpret_cast<sd::LongType*>(
          pool.allocate(plan.moves.size() * sizeof(sd::LongType), deviceId, *stream));
      void* scratch = pool.allocate(static_cast<size_t>(moveCount * slotLength) * source->sizeOfT(), deviceId, *stream);
      // Pool memory: readiness-aware pool copy on the launch stream. Pageable source: the call
      // returns once the host vector has been staged, so no host wait is needed for its lifetime.
      cudaError_t uploadErr = sd::memory::CudaMemoryPool::memcpyAsync(
          deviceMoves, plan.moves.data(), plan.moves.size() * sizeof(sd::LongType), cudaMemcpyHostToDevice, *stream);
      if (uploadErr != cudaSuccess) {
        sd::DebugHelper::clearExpectedCudaError(uploadErr, "shuffle: move table upload failed");
        pool.free(scratch, deviceId, *stream);
        pool.free(deviceMoves, deviceId, *stream);
        THROW_EXCEPTION((std::string("shuffle: move table upload failed: ") + cudaGetErrorString(uploadErr)).c_str());
      }

      BUILD_SINGLE_SELECTOR(source->dataType(), sd::shuffleKernelGeneric,
                            (launchDims, stream, source->specialBuffer(), xSlotShapeInfo, xTadOffsets,
                                target->specialBuffer(), zSlotShapeInfo, zTadOffsets, xSlots, deviceMoves,
                                deviceMoves + moveCount, moveCount, slotLength, scratch),
                            SD_COMMON_TYPES);

      pool.free(scratch, deviceId, *stream);
      pool.free(deviceMoves, deviceId, *stream);

      source->registerSpecialUse({source, target}, {source, target});
    }

    sd::DebugHelper::checkErrorCode(stream, "shuffle(...) failed");
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}
