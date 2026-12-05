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

#include <execution/cuda/VendorCapture.h>

#include <execution/LaunchContext.h>
#include <helpers/DebugHelper.h>

namespace sd {

// Compiled by nvcc (execution/cuda/*.cu), where sd::DebugHelper::streamIsBeingCaptured is declared; see
// VendorCapture.h. No capture logic is re-derived here, only forwarded to the one authority.
bool vendorCaptureActive(const LaunchContext* context) {
  if (context == nullptr) return false;
  cudaStream_t* stream = context->getCudaStream();
  if (stream == nullptr) return false;
  // Ground truth on the stream the vendor call is enqueued on (vendorOpStream's body without its throws):
  // the capture stream when work is routed onto one, else the launch stream.
  cudaStream_t vendorStream = DebugHelper::captureSafeStream(*stream);
  return DebugHelper::streamIsBeingCaptured(&vendorStream);
}

}  // namespace sd
