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

// The Triton lane's view of a Level Zero device (ADR-0193 section 4). On the Level Zero chip the Triton backend's
// device queries (TritonCudaDriverDispatch.h's tritonGetDeviceCount / tritonGetCurrentDevice /
// tritonGetDeviceProperties) are defined in TritonLevelZeroDevice.cpp over LevelZeroDeviceRuntime, and the Intel
// device profile Triton admits slots against is measured here.

#ifndef LIBND4J_TRITON_LEVELZERO_DEVICE_H
#define LIBND4J_TRITON_LEVELZERO_DEVICE_H

#include <system/common.h>

#ifdef HAVE_LEVELZERO

#include <graph/kernelspec/DeviceProfile.h>

#include <string>

namespace sd {
namespace graph {

// Sets, on a Triton-engine `profile` (engine, ordinal and the Triton compiler limits already set by the caller),
// every hardware fact of Level Zero device `ordinal` the Intel lowering and launch depend on: the fp16 / fp64 module
// flags, the subgroup width the lowering compiles every kernel for (TritonIntelDeviceFacts::threadsPerWarp), the
// work-group and group-count limits, shared local memory, the measured integer and float atomics, and the float
// environment the hardware flags report. Nothing is inferred from the device's name, and no claim of the Level Zero
// SPIR-V lane's own legalizations (soft binary64, converted conversions) is borrowed: Triton emits hardware floats.
// Empty on success; otherwise why the device cannot be described (the profile is then not to be registered).
std::string applyTritonLevelZeroDeviceFacts(int ordinal, kernelspec::DeviceProfile* profile);

}  // namespace graph
}  // namespace sd

#endif  // HAVE_LEVELZERO

#endif  // LIBND4J_TRITON_LEVELZERO_DEVICE_H
