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

#ifndef LIBND4J_CUDA_COPY_ROUTE_H
#define LIBND4J_CUDA_COPY_ROUTE_H

#include <cuda_runtime.h>

namespace sd {
namespace memory {

// Which device context may issue a copy between two UVA pointers. A copy runs in the context of
// the stream it is issued on and must address both sides there. Host-resident storage (managed
// failover pages advised preferred-CPU, pinned or registered host) is visible from every context,
// but a stream-ordered pool allocation only from its own device: pool access is never granted to
// a non-peer device. So issue on the side that is device memory; device memory on two devices
// needs the peer API (a plain copy fails from EITHER side). Probe, 4090 + 3070 Ti without P2P:
// dev0 pool -> dev1-tagged managed or pinned issued from dev1 = cudaErrorInvalidValue, from
// dev0 = OK; dev0 pool -> dev1 pool plain = invalid from both devices, peer = OK.
struct CudaCopyRoute {
  int device;
  bool peer;
};

// src is null for a host source. A copy with no device-memory side may be issued from any
// context and goes to fallbackDevice.
inline CudaCopyRoute routeCudaCopy(const cudaPointerAttributes& dst, const cudaPointerAttributes* src,
                                   int fallbackDevice) {
  const bool srcOnDevice = src != nullptr && src->type == cudaMemoryTypeDevice;
  if (dst.type == cudaMemoryTypeDevice) return {dst.device, srcOnDevice && src->device != dst.device};
  if (srcOnDevice) return {src->device, false};
  return {fallbackDevice, false};
}

}  // namespace memory
}  // namespace sd

#endif  // LIBND4J_CUDA_COPY_ROUTE_H
