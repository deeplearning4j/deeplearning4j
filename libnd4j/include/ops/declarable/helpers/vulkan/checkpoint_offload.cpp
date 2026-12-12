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
// Vulkan implementation of checkpoint offload helpers.
//
// D2H (checkpointOffloadD2H):
//   Copies device-resident tensor bytes into dst's host primary buffer without
//   marking dst's device buffer dirty, leaving dst authoritative on host.
//
// H2D (checkpointPrefetchH2D):
//   Copies host-resident tensor bytes into dst's Vulkan special buffer on the
//   device stream and records its special write event, leaving dst authoritative
//   on device.
//

#include <config.h>
#include <system/op_boilerplate.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <array/NDArray.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/checkpoint_offload.h>

#include <algorithm>
#include <cstring>

namespace sd {
namespace ops {
namespace helpers {
namespace {

bool isContiguousFullBufferPair(NDArray* src, NDArray* dst, LongType nbytes) {
  if (src == nullptr || dst == nullptr) return false;
  if (src->dataType() != dst->dataType()) return false;
  if (src->offset() != 0 || dst->offset() != 0) return false;
  if (!shape::equalsStrict(src->shapeInfo(), dst->shapeInfo())) return false;
  if (!shape::strideDescendingCAscendingF(src->shapeInfo())) return false;
  if (src->dataBuffer() == nullptr || dst->dataBuffer() == nullptr) return false;
  const size_t bytes = static_cast<size_t>(nbytes);
  return bytes <= src->dataBuffer()->getLenInBytes() &&
         bytes <= dst->dataBuffer()->getLenInBytes();
}

}  // namespace

void checkpointOffloadD2H(LaunchContext* context,
                          NDArray* src,
                          NDArray* dst,
                          int /*usePinned*/,
                          int /*streamId*/) {
  if (src == nullptr || dst == nullptr || src->isEmpty() || src->lengthOf() == 0) {
    return;
  }

  const LongType nbytes =
      src->lengthOf() * static_cast<LongType>(src->sizeOfT());

  if (dst->buffer() == nullptr) dst->dataBuffer()->allocatePrimary();
  if (dst->buffer() == nullptr) {
    THROW_EXCEPTION("checkpointOffloadD2H: the output has no host buffer to offload into");
  }

  if (isContiguousFullBufferPair(src, dst, nbytes)) {
    if (!src->isActualOnDeviceSide() && src->isActualOnHostSide() && src->buffer() != nullptr) {
      std::memcpy(dst->buffer(), src->buffer(), static_cast<size_t>(nbytes));
    } else {
      if (!src->isActualOnDeviceSide()) {
        src->syncToDevice();
      }
      auto& pool = sd::graph::VulkanMemoryPool::getInstance();
      const int deviceId = pool.getDeviceId(src->specialBuffer());
      if (deviceId < 0) {
        THROW_EXCEPTION("checkpointOffloadD2H: source has no valid Vulkan device allocation");
      }
      auto* copyStream = sd::graph::VulkanExecutionStream::defaultCopy(deviceId);
      if (copyStream == nullptr) {
        THROW_EXCEPTION("checkpointOffloadD2H: Vulkan copy stream unavailable");
      }
      src->dataBuffer()->waitForSpecialWriteEvent(copyStream);
      if (!pool.copyDeviceToHost(dst->buffer(), src->specialBuffer(),
                                 static_cast<VkDeviceSize>(nbytes))) {
        THROW_EXCEPTION("checkpointOffloadD2H: Vulkan D2H copy failed");
      }
    }
    dst->tickWriteHost();
    dst->tickReadHost();
    return;
  }

  // Non-contiguous or dtype-converting fallback: materialize on device into dst,
  // then bring dst's host buffer up to date and leave host authoritative.
  if (!src->isActualOnDeviceSide()) {
    src->syncToDevice();
  }
  dst->assign(src);
  dst->syncToHost();
  dst->tickWriteHost();
  dst->tickReadHost();
}

void checkpointPrefetchH2D(LaunchContext* context,
                           NDArray* src,
                           NDArray* dst,
                           int /*targetDeviceId*/) {
  if (src == nullptr || dst == nullptr || src->isEmpty() || src->lengthOf() == 0) {
    return;
  }

  const LongType nbytes =
      src->lengthOf() * static_cast<LongType>(src->sizeOfT());

  if (!src->isActualOnHostSide()) {
    src->syncToHost();
  }
  if (dst->specialBuffer() == nullptr) dst->dataBuffer()->allocateSpecial();
  if (dst->specialBuffer() == nullptr) {
    THROW_EXCEPTION("checkpointPrefetchH2D: the output has no device buffer to prefetch into");
  }

  if (isContiguousFullBufferPair(src, dst, nbytes) && src->buffer() != nullptr) {
    auto& pool = sd::graph::VulkanMemoryPool::getInstance();
    const int deviceId = pool.getDeviceId(dst->specialBuffer());
    if (deviceId < 0) {
      THROW_EXCEPTION("checkpointPrefetchH2D: output has no valid Vulkan device allocation");
    }
    auto* copyStream = sd::graph::VulkanExecutionStream::currentOrDefault(deviceId);
    if (copyStream == nullptr || copyStream->deviceId() != deviceId) {
      THROW_EXCEPTION("checkpointPrefetchH2D: Vulkan execution stream unavailable");
    }
    dst->dataBuffer()->waitForSpecialWriteEvent(copyStream);

    constexpr VkDeviceSize kMaxChunkBytes = 16ull << 20;
    const auto totalBytes = static_cast<VkDeviceSize>(nbytes);
    if (totalBytes <= kMaxChunkBytes) {
      if (!pool.copyHostToDeviceAsync(dst->specialBuffer(), src->buffer(),
                                      totalBytes, copyStream)) {
        THROW_EXCEPTION("checkpointPrefetchH2D: Vulkan H2D copy failed");
      }
    } else {
      for (VkDeviceSize done = 0; done < totalBytes;) {
        const VkDeviceSize chunk = std::min(totalBytes - done, kMaxChunkBytes);
        if (!pool.copyHostToDeviceAsync(dst->specialBuffer(), src->buffer(),
                                        chunk, copyStream, done, done)) {
          THROW_EXCEPTION("checkpointPrefetchH2D: Vulkan chunked H2D copy failed");
        }
        done += chunk;
        if (done < totalBytes && !copyStream->synchronize()) {
          THROW_EXCEPTION("checkpointPrefetchH2D: Vulkan chunked H2D sync failed");
        }
      }
    }
    dst->dataBuffer()->recordSpecialWriteEvent(copyStream);
    dst->tickWriteDevice();
    dst->tickReadDevice();
    return;
  }

  // Non-contiguous or dtype-converting fallback: upload src to device and assign.
  src->syncToDevice();
  dst->assign(src);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
