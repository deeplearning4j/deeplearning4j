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
// ADR-0159 item E (2026-10-30): the ONE cuDNN-wide replay declaration. Every cuDNN
// kernelspec::VendorPrimitive derives from CudnnVendorPrimitive so the vendor states once, not
// per primitive, whether the artifact a call builds is replayed without re-running host code.
//
// cuDNN enqueues on vendorOpStream(context); when that work is being recorded into a CUDA graph
// (sd::vendorCaptureActive -- the forward to DebugHelper::streamIsBeingCaptured, the ground-truth
// capture-state authority), a later graph replay re-launches the recorded kernels with every host-side
// descriptor fact (an RNN data descriptor's per-sample sequence lengths, an activation's baked
// coefficient) exactly as captured, and run() never executes again. Outside capture, run()
// re-executes on every call and reads each value-baked operand's current host value. The shared
// admission gate (DelegationBackend.cpp's valueBakedReplayRejection, called centrally from
// capabilityRejection) reads this answer; no cuDNN primitive repeats that check itself.
//

#ifndef SD_CUDNN_VENDOR_PRIMITIVE_H
#define SD_CUDNN_VENDOR_PRIMITIVE_H

#include <execution/LaunchContext.h>
#include <execution/cuda/VendorCapture.h>
#include <graph/dispatch/DelegationBackend.h>

namespace sd {
namespace ops {
namespace platforms {

class CudnnVendorPrimitive : public kernelspec::VendorPrimitive {
 public:
  bool replaysWithoutHostRerun() const final { return vendorCaptureActive(LaunchContext::defaultContext()); }
};

// The same single replay answer, for a cuDNN primitive that reads its decoded region through the
// call's DelegationCallState (kernelspec::StatefulVendorPrimitive): capability() and run() in their
// state forms, the region decoded once per call.
class CudnnStatefulVendorPrimitive : public kernelspec::StatefulVendorPrimitive {
 public:
  bool replaysWithoutHostRerun() const final { return vendorCaptureActive(LaunchContext::defaultContext()); }
};

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // SD_CUDNN_VENDOR_PRIMITIVE_H
