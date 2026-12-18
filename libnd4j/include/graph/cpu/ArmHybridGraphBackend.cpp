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

#include <config.h>

#if defined(HAVE_MLIR) && HAVE_MLIR

#include <graph/cpu/ArmHybridGraphBackend.h>
#include <graph/DspAnalysisUtils.h>

#include <mutex>


namespace sd {
namespace graph {

ArmHybridGraphBackend& ArmHybridGraphBackend::getInstance() {
  static ArmHybridGraphBackend* instance = nullptr;
  static std::once_flag initFlag;
  std::call_once(initFlag, []() {
    instance = new ArmHybridGraphBackend();
  });
  return *instance;
}

bool ArmHybridGraphBackend::isResolvable(
    const GraphBackendRequest& request) const {
  if (!request.runtimeCompilationAllowed) return false;
  return request.executionMode == GraphExecutionMode::GEM_ARM_HYBRID ||
         request.executionMode == GraphExecutionMode::GEM_AUTO ||
         request.executionMode == GraphExecutionMode::GEM_PORTABLE_REPLAY;
}

int ArmHybridGraphBackend::resolutionPriority(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_ARM_HYBRID ? 800 : 200;
}

sd::mlir_runtime::MLIRCompileOptions ArmHybridGraphBackend::compileOptions() const {
  auto opts = sd::mlir_runtime::MLIREngine::getArmAndroidDefaults();
  // Override AOT mode — for JIT execution we don't want AOT
  opts.aotMode = false;
  opts.aotTarget = sd::mlir_runtime::AOTTarget::HOST;
  return opts;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLIR
