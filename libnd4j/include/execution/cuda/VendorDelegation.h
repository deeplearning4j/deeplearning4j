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

#ifndef LIBND4J_EXECUTION_CUDA_VENDORDELEGATION_H
#define LIBND4J_EXECUTION_CUDA_VENDORDELEGATION_H

// The shared contract of every GPU vendor library an optional platform helper
// delegates to (cuDNN; MIOpen through the ZLUDA bridge): which stream the
// vendor call is enqueued on, and how a vendor status becomes an exception.
// Each vendor binds these once (its status type, success value, name and
// status text) instead of re-deriving them.

#include <cuda_runtime_api.h>
#include <execution/LaunchContext.h>
#include <system/common.h>

#include <string>

namespace sd {

// The stream a vendor call must be enqueued on for `context`'s op: the active
// CUDA-graph capture stream while capturing (DebugHelper::captureSafeStream,
// the single capture-stream authority: per-group capture, the composite-capture
// region, or the context stream itself capturing), otherwise the context's own
// stream. Vendor work then stays in stream order with the ND4J kernels and the
// prepareSpecialUse/registerSpecialUse transfers around it, and is recorded
// into the graph under capture. Never synchronizes. Throws when the context or
// its stream is missing.
cudaStream_t vendorOpStream(const LaunchContext* context);

// Throws when `status` is not `success`, as
//   "<vendor> failure [in <caller>: ]<operation> (status N): <statusText(status)>".
// `caller` and `operation` may be null or empty; `statusText(status)` returns
// the vendor's description of the status (null or empty for none).
template <typename Status, typename StatusText>
inline void throwIfVendorFailed(Status status, Status success, const char* vendor, const char* caller,
                                const char* operation, StatusText&& statusText) {
  if (status == success) return;
  std::string message = std::string(vendor != nullptr ? vendor : "vendor library") + " failure";
  const bool hasCaller = caller != nullptr && caller[0] != '\0';
  const bool hasOperation = operation != nullptr && operation[0] != '\0';
  if (hasCaller || hasOperation) message += " in ";
  if (hasCaller) message += caller;
  if (hasCaller && hasOperation) message += ": ";
  if (hasOperation) message += operation;
  message += " (status " + std::to_string(static_cast<long long>(status)) + ")";
  const char* text = statusText(status);
  if (text != nullptr && text[0] != '\0') {
    message += ": ";
    message += text;
  }
  THROW_EXCEPTION(message.c_str());
}

}  // namespace sd

#endif  // LIBND4J_EXECUTION_CUDA_VENDORDELEGATION_H
