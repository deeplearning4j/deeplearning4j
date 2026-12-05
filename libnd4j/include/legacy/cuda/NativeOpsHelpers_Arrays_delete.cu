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

#include <array/NDArray.h>
#include <helpers/DebugHelper.h>
#include <helpers/logger.h>
#include <system/env_functions.h>
#include <system/common.h>
#include <cuda_runtime.h>

#include <legacy/NativeOps.h>

/**
 * CUDA implementation of deleteNDArray - deletes an NDArray. No host wait: the device memory the
 * array references is released by its DataBuffer, whose free is GPU-ordered after the buffer's
 * recorded uses (dbClose owns that lifecycle).
 *
 * This function is called from OpaqueNDArrayDeallocator.deallocate() via JNI.
 */
void deleteNDArray(OpaqueNDArray array) {
  if (array == nullptr) {
    return;
  }

  // Hygiene sweep (no single checked call precedes it), deallocator-reachable (see function
  // comment above: called from OpaqueNDArrayDeallocator.deallocate() via JNI) -> noexcept.
  // Peek instead of consuming so the existing sd_debug visibility is unchanged.
  cudaError_t pendingErr = cudaPeekAtLastError();
  if (pendingErr != cudaSuccess) {
    sd_debug("deleteNDArray [CUDA]: Cleared pending CUDA error: %s\n", 0, cudaGetErrorString(pendingErr));
  }
  sd::DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "deleteNDArray: entry hygiene clear");

  // The destructor frees the DataBuffer only when the array owns it and is not a view
  // (NDArray::~NDArray); only then does the free need the buffer's device current. A buffer the
  // array does not own belongs to Java's OpaqueDataBuffer and may already have been released by
  // dbClose() on the deallocator thread, so its fields are not read here: reading deviceId() from
  // a released buffer handed cudaSetDevice a garbage ordinal (cudaErrorInvalidDevice).
  int bufferDeviceId = 0;
  bool gotDeviceId = false;

  // Safely try to get device ID - the array may be corrupted
  // Use try-catch because accessing dataBuffer() can throw if corrupted
  try {
    // The buffer ~NDArray frees: owned and not a view by the raw ARRAY_IS_VIEW bit.
    if (array->ownsDataBuffer() && !sd::ArrayOptions::isView(array->shapeInfo()) &&
        array->dataBuffer() != nullptr) {
      bufferDeviceId = array->dataBuffer()->deviceId();
      gotDeviceId = true;
    }
  } catch (...) {
    safeSetErrorContext(1, "deleteNDArray: failed to read array device ID");
    // Array is corrupted, use default device 0
    sd_debug("deleteNDArray [CUDA]: Could not get device ID from array, using device 0%s\n", 0, "");
    gotDeviceId = false;
  }

  // Get current device to restore later
  int currentDevice = 0;
  cudaGetDevice(&currentDevice);

  if (gotDeviceId && bufferDeviceId != currentDevice) {
    cudaError_t setDevErr = cudaSetDevice(bufferDeviceId);
    if (setDevErr != cudaSuccess) {
      // Can't set device - log and proceed with current device. Deallocator-reachable -> noexcept.
      sd::DebugHelper::clearExpectedCudaErrorNoexcept(setDevErr, "deleteNDArray: cudaSetDevice failed");
      sd_debug("deleteNDArray [CUDA]: Failed to set device %d: %s. Proceeding on current device.\n",
               bufferDeviceId, cudaGetErrorString(setDevErr));
    }
  }

  // NOTE: Do NOT access array->dataBuffer() here for event sync.
  // The DataBuffer may already be freed by dbClose() on the GC thread,
  // making array->dataBuffer() a dangling pointer. Accessing it causes
  // stack corruption via cudaEventSynchronize on a garbage event handle.
  // Event sync is handled in dbClose() which owns the DataBuffer lifecycle.

  delete array;

  // Restore original device context if we switched devices
  if (gotDeviceId && bufferDeviceId != currentDevice) {
    cudaSetDevice(currentDevice);
  }
}
