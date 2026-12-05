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

// The plan-slot side of KernelLaneCoverage.h: the probe NativeSlot a coverage
// sample is described from.

#ifndef LIBND4J_KERNELSPEC_KERNEL_LANE_COVERAGE_SLOT_H
#define LIBND4J_KERNELSPEC_KERNEL_LANE_COVERAGE_SLOT_H

#include <graph/NativeDynamicShapePlan.h>
#include <graph/dispatch/KernelLaneCoverage.h>

namespace sd {
namespace kernelspec {

// Builds a minimal NativeSlot that resolves back to `row` through the same
// (opHash, legacyFamily, legacyOpNum) identity resolveKernelSpec indexes
// specs by, wires numInputs/numOutputs from the row and per-scalar tArgs
// from the row's own ScalarParamSpec defaults, and leaves every other
// SlotWiring/SlotArgs array null/zero. describeRowSample (RowDispatch.h)
// builds every coverage sample from it, so no lane constructs probe slots.
// Not proof of EMIT/SUPPLY on its own -- the sample still goes through
// dispatchSlot and the lane's admitDispatch.
void buildKernelCoverageProbeSlot(const KernelSpec* row, graph::NativeSlot& slot);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_KERNEL_LANE_COVERAGE_SLOT_H
