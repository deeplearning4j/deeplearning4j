/* ******************************************************************************
*
*
* This program and the accompanying materials are made available under the
* terms of the Apache License, Version 2.0 which is available at
* https://www.apache.org/licenses/LICENSE-2.0.
*
*  See the NOTICE file distributed with this work for additional
*  information regarding copyright ownership.
* Unless required by applicable law or agreed to in writing,
* software distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See
* the License for the specific language governing permissions and limitations
* under the License.
*
* SPDX-License-Identifier: Apache-2.0
******************************************************************************/

#include <cuda_runtime_api.h>
#include <helpers/DebugHelper.h>
#include <legacy/NativeOps.h>
#include <legacy/cuda/NativeOpsHelpers_DataBuffers_cuda.h>

bool dbDeviceId_cudaQuery(const void* specialPtr, int& outDeviceId) {
  if (specialPtr == nullptr) {
    return false;
  }

  cudaPointerAttributes ptrAttrs;
  auto res = cudaPointerGetAttributes(&ptrAttrs, specialPtr);
  if (res == cudaSuccess && ptrAttrs.type == cudaMemoryTypeDevice) {
    outDeviceId = ptrAttrs.device;
    return true;
  }

  // Clear any error from the failed query so it doesn't pollute later CUDA calls.
  sd::DebugHelper::clearExpectedCudaError(res, "dbDeviceId_cudaQuery: cudaPointerGetAttributes failed");
  return false;
}

int dbDeviceId(OpaqueDataBuffer *dataBuffer) {
  if (dataBuffer == nullptr)
    THROW_EXCEPTION("dbDeviceId: dataBuffer is null");

  auto *buffer = dataBuffer->dataBuffer();
  if (buffer != nullptr) {
    int actualDevice = -1;
    if (dbDeviceId_cudaQuery(buffer->special(), actualDevice)) {
      return actualDevice;
    }
  }
  return dataBuffer->deviceId();
}
