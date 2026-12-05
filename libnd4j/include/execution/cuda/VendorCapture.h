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

#ifndef SD_EXECUTION_CUDA_VENDOR_CAPTURE_H
#define SD_EXECUTION_CUDA_VENDOR_CAPTURE_H

#include <system/common.h>

namespace sd {

class LaunchContext;

// ADR-0155 Section 5 ("Capture safety"): every CUDA-vendor delegation builder must decide
// algorithm selection and scratch allocation through the SAME capture-state answer, never a
// per-vendor re-derivation. cuDNN already asks this once per call (platform/cudnn/cudnnUtils.cu's
// convAlgoCapturing: cudnnGetStream(handle) + sd::DebugHelper::streamIsBeingCaptured); this generalizes
// that question to any vendor given the op's LaunchContext, which is all convAlgoCapturing really
// needed (cuDNN's handle is already bound to the LaunchContext's stream by the time it asks).
//
// True while the work vendorOpStream() (VendorDelegation.h) hands a vendor call would be recorded
// into a CUDA graph: a DSP capture on this thread, or the LaunchContext's own stream capturing.
//
// sd::DebugHelper::streamIsBeingCaptured (helpers/DebugHelper.h) is the ground-truth capture-state authority
// in this codebase and stays that way here: this function only forwards to it. The forward exists
// because DebugHelper.h declares streamIsBeingCaptured only inside `#ifdef __CUDACC__`, so a translation
// unit the build does not route through nvcc cannot call it directly. MIOpen's eager glue is such
// a unit: miopenBridge.cpp is an isolated AMD-native translation unit that includes no ND4J or
// CUDA headers (see its own file comment), so platform/miopen/miopenUtils.h -- the CUDA/ZLUDA-side
// caller that DOES have a LaunchContext -- asks here and threads the answer into the bridge API as
// a plain bool. This mirrors helpers/cuda/ThreadCudaHandleRetirement.h's callerStreamCaptures():
// a plain declaration here, the definition in VendorCapture.cu, compiled by nvcc with the rest of
// execution/cuda/.
//
// Returns false (never capturing) for a null context, matching vendorOpStream's own contract of
// requiring a real LaunchContext for anything capture-aware.
bool vendorCaptureActive(const LaunchContext* context);

}  // namespace sd

#endif  // SD_EXECUTION_CUDA_VENDOR_CAPTURE_H
