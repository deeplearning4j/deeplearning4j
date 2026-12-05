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

/**
 * CPU primitives behind the DataTransferManager test hooks (legacy/NativeOpsTransferHooks.h). All memory is
 * host memory: a raw copy moves bytes and a raw allocation comes from malloc. There is no stream capture, no
 * sticky runtime error, no memory registry and no queued device work.
 */

#include <execution/AffinityManager.h>
#include <legacy/NativeOpsTransferHooks.h>
#include <system/common.h>

#include <cstdlib>
#include <cstring>
#include <string>

namespace sd {
namespace transferhooks {

void rawCopy(int device, void* dst, const void* src, size_t bytes) {
  if (bytes == 0) return;
  if (dst == nullptr || src == nullptr) THROW_EXCEPTION("dtmTransfer: the raw copy got a null pointer");
  std::memmove(dst, src, bytes);
}

void runInStreamCapture(const char* hook, const std::function<void()>& body) {
  const std::string message =
      std::string(hook) + ": scope 1 is a CUDA stream capture, which the CPU backend does not have";
  THROW_EXCEPTION(message.c_str());
}

void poolCaptureHold(int device, int action, double* result) {
  THROW_EXCEPTION("dtmControl: operation 23 holds a CUDA stream capture open, which the CPU backend does not have");
}

int takeRuntimeError() { return 0; }

void pointerAttributes(const void* pointer, int* type, int* device) {
  *type = 0;
  *device = -1;
}

void synchronizeDevice(int device) {}

int currentRuntimeDevice() { return AffinityManager::currentDeviceId(); }

void* rawAllocate(int device, size_t bytes) {
  if (bytes == 0) return nullptr;
  void* pointer = std::malloc(bytes);
  if (pointer == nullptr) {
    const std::string message = "dtmAllocate: malloc of " + std::to_string(bytes) + " bytes failed";
    THROW_EXCEPTION(message.c_str());
  }
  return pointer;
}

void rawRelease(int device, void* pointer) { std::free(pointer); }

}  // namespace transferhooks
}  // namespace sd
