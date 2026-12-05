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

#ifndef LIBND4J_DSP_SLOT_WORK_H
#define LIBND4J_DSP_SLOT_WORK_H

#include <array/NDArray.h>
#include <system/common.h>

namespace sd {
namespace graph {

// The one rule for "this slot launches no device work". The slot executor skips such a
// slot, and graph capture uses the same rule: a segment made only of such slots has
// nothing to record on ANY backend (Triton, NVRTC, PTX or native), so an empty capture
// of it is the expected outcome, not lost emitted work.

// Every output is absent or empty (a slot with no outputs is never "all empty").
SD_INLINE bool slotOutputsAllEmpty(NDArray* const* outputs, int numOutputs) {
  if (outputs == nullptr || numOutputs <= 0) return false;
  for (int i = 0; i < numOutputs; i++) {
    if (outputs[i] != nullptr && !outputs[i]->isEmpty()) return false;
  }
  return true;
}

// All outputs empty, except a view-capable op whose primary input is non-empty: its
// empty output is then stale shape inference, and the op must run to build the view.
SD_INLINE bool slotLaunchesNoDeviceWork(bool viewCapable, NDArray* const* outputs, int numOutputs,
                                        NDArray* primaryInput) {
  if (!slotOutputsAllEmpty(outputs, numOutputs)) return false;
  const bool primaryInputNonEmpty =
      primaryInput != nullptr && !primaryInput->isEmpty() && primaryInput->lengthOf() > 0;
  return !(viewCapable && primaryInputNonEmpty);
}

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_DSP_SLOT_WORK_H
