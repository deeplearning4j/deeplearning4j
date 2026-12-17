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

#if HAVE_MLIR

#include <config.h>
#include <graph/cpu/HostCpuDeviceProfile.h>

#include <llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h>
#include <llvm/Support/Error.h>

#include <algorithm>

namespace sd {
namespace graph {

namespace {

bool cpuHostHasFeature(const std::vector<std::string>& features, const char* name) {
  return std::find(features.begin(), features.end(), std::string("+") + name) != features.end();
}

// The vector ISA extensions the host reports, widest first, joined by '+'.
std::string cpuHostVectorIsa(const std::vector<std::string>& features) {
  static const char* const kVectorIsa[] = {"avx512f", "avx2", "sve2", "sve", "neon"};
  std::string isa;
  for (const char* name : kVectorIsa) {
    if (!cpuHostHasFeature(features, name)) continue;
    if (!isa.empty()) isa += "+";
    isa += name;
  }
  return isa.empty() ? "scalar" : isa;
}

}  // namespace

HostCpuFacts detectHostCpuFacts() {
  HostCpuFacts facts;
  std::vector<std::string> features;
  // The same host description MLIREngine's JIT compiles for (detectHost) --
  // every CPU-targeting lane (kEngineCpuMlir, kEngineTriton) describes
  // itself against the exact machine code it will actually run.
  auto detected = llvm::orc::JITTargetMachineBuilder::detectHost();
  if (detected) {
    facts.arch = detected->getTargetTriple().getArchName().str();
    if (!detected->getCPU().empty()) facts.cpu = detected->getCPU();
    features = detected->getFeatures().getFeatures();
  } else {
    facts.detectionError = llvm::toString(detected.takeError());
  }
  facts.isa = cpuHostVectorIsa(features);
  // Native half / bfloat16 arithmetic. Storage of either is always held
  // (storage16, kernelspec::applyHostCpuDeviceFacts): the lane computes HALF /
  // BFLOAT16 rows through FLOAT32 and rounds once to storage.
  facts.fp16 = cpuHostHasFeature(features, "avx512fp16") || cpuHostHasFeature(features, "fullfp16");
  facts.bf16 = cpuHostHasFeature(features, "avx512bf16") || cpuHostHasFeature(features, "amx-bf16") ||
               cpuHostHasFeature(features, "bf16");
  return facts;
}

void applyHostCpuFacts(const HostCpuFacts& facts, kernelspec::HostCpuLane lane, kernelspec::DeviceProfile& profile) {
  // profileKey() emits the ';' separated capability ABI boundary: no member
  // value may carry a ';'. A detection failure is part of the accelerator's
  // identity, so it names itself with its own marker instead of the
  // boundary's member separator.
  profile.acceleratorName += " " + facts.cpu + " (" + facts.isa + ")";
  if (!facts.detectionError.empty()) {
    profile.acceleratorName += ", host detection failed: " + facts.detectionError;
  }
  kernelspec::applyHostCpuDeviceFacts(profile, lane, kernelspec::HostCpuIsa{facts.fp16, facts.bf16});
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLIR
