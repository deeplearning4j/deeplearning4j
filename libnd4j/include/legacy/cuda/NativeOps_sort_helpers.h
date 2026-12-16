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

#ifndef LIBND4J_NATIVEOPS_SORT_HELPERS_H
#define LIBND4J_NATIVEOPS_SORT_HELPERS_H

#include <cuda.h>
#include <execution/LaunchContext.h>
#include <system/common.h>

namespace sd {
namespace legacy_sort_detail {

// Power-of-two arrays up to this length run the power-of-two bitonic network, any other length the arbitrary-length one.
constexpr sd::LongType SORT_BITONIC_MAX_LENGTH = static_cast<sd::LongType>(1024) * 1024 * 10;

// the stream a sort runs on: the caller's, else the default context's
inline cudaStream_t *sortStream(sd::Pointer *extraPointers) {
  if (extraPointers != nullptr && extraPointers[1] != nullptr) {
    return reinterpret_cast<cudaStream_t *>(extraPointers[1]);
  }
  return sd::LaunchContext::defaultContext()->getCudaStream();
}

inline bool isPowerOfTwo(sd::LongType length) { return length > 0 && (length & (length - 1)) == 0; }

// the next power of two at or above length (length > 1), doubled: the bound of the window loop of the arbitrary-length
// network, whose last window is the next power of two itself
inline sd::LongType windowBound(sd::LongType length) {
  sd::LongType bound = 2;
  while (bound < length) bound <<= 1;
  return bound << 1;
}

// Allocates and initializes the ADR-0141 original-index tie-break scratch buffer on CudaMemoryPool.
// Defined once in NativeOps_sort.cu so legacySortOriginalIndexInitKernel is compiled in a single TU.
sd::LongType *allocateOriginalIndex(cudaStream_t *stream, sd::LongType length, int *outDeviceId);

void freeOriginalIndex(sd::LongType *vidx, int deviceId, cudaStream_t *stream);

}  // namespace legacy_sort_detail
}  // namespace sd

#endif  // LIBND4J_NATIVEOPS_SORT_HELPERS_H
