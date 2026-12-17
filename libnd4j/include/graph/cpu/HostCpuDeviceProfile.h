/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// The ONE host-CPU detection routine every CPU-targeting MLIR/LLVM-backed
// lane builds its DeviceProfile from: arch/cpu-name/ISA-tier string and the
// fp16/bf16 capability bits LLVM's own `detectHost()` feature list reports.
// Originally inline inside CpuIRBuilder::hostDeviceProfile()
// (kernelspec::kEngineCpuMlir); extracted so TritonCpuGraphBackend
// (kernelspec::kEngineTriton) builds the exact same host facts instead of a
// second, independently-drifting copy (the previous Triton-CPU copy dropped
// the amx-bf16 feature check CpuIRBuilder already had). Callers still own
// their identity fields (engine, ordinal, deviceId, acceleratorName prefix);
// every capability fact of the host class comes from the SDK-free
// kernelspec::applyHostCpuDeviceFacts (DeviceClassFacts.h), which the
// canonical samples apply too, with the detection-derived ISA facts below.

#ifndef LIBND4J_GRAPH_CPU_HOSTCPUDEVICEPROFILE_H
#define LIBND4J_GRAPH_CPU_HOSTCPUDEVICEPROFILE_H

#include <config.h>

#if HAVE_MLIR

#include <graph/kernelspec/DeviceClassFacts.h>
#include <graph/kernelspec/DeviceProfile.h>

#include <string>
#include <vector>

namespace sd {
namespace graph {

// The host facts LLVM's JITTargetMachineBuilder::detectHost() reports,
// isolated from DeviceProfile so a caller can read them without re-running
// detection (e.g. to build its own deviceId suffix).
struct HostCpuFacts {
  std::string arch = "unknown";
  std::string cpu = "generic";
  std::string isa = "scalar";  // widest recognized vector ISA, '+'-joined
  bool fp16 = false;
  bool bf16 = false;
  std::string detectionError;  // non-empty iff detectHost() itself failed
};

// Runs LLVM's detectHost() once and classifies its feature list. Cheap
// enough to call per DeviceProfile construction (detectHost() itself is the
// only non-trivial cost, and every caller already pays it independently
// today).
HostCpuFacts detectHostCpuFacts();

// Describes the host CPU `lane` runs on in `profile`: acceleratorName's
// "<cpu> (<isa>)" suffix (including a detection-failure note when
// facts.detectionError is non-empty), then every capability fact of the host
// class through kernelspec::applyHostCpuDeviceFacts with `facts`' fp16 / bf16.
// Does NOT set engine, ordinal or deviceId.
void applyHostCpuFacts(const HostCpuFacts& facts, kernelspec::HostCpuLane lane, kernelspec::DeviceProfile& profile);

}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLIR
#endif  // LIBND4J_GRAPH_CPU_HOSTCPUDEVICEPROFILE_H
