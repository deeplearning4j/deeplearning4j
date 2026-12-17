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

#ifndef LIBND4J_ARM_HYBRID_GRAPH_BACKEND_H
#define LIBND4J_ARM_HYBRID_GRAPH_BACKEND_H

#include <config.h>

#include <graph/cpu/MlirCpuGraphBackend.h>

#if HAVE_MLIR

namespace sd {
namespace graph {

/**
 * ARM-tuned MLIR CPU graph backend.
 *
 * An adapter over MlirCpuGraphBackend: the same CpuIRBuilder fused_kernel,
 * central admission on the CPU-MLIR lane (kernelLaneEngine), per-layout
 * kernel cache, and execution, compiled with the ARM
 * options (NEON, SVE/SME where available, ARM-tuned tile sizes, dot-product
 * instructions) for Android NDK aarch64 and Linux ARM64. The historical class
 * name is retained for source compatibility; device execution belongs to each
 * dedicated device backend and is never selected or invoked here.
 *
 * Integration: Registered in NativeDynamicShapePlan's shared backend catalog
 * on ARM targets. Resolution priority is backend-owned:
 *   ACL (ARM Compute Library) > ARM MLIR > generic MLIR CPU
 */
class ArmHybridGraphBackend : public MlirCpuGraphBackend {
 public:
  const char* name() const override { return "ARM MLIR CPU"; }
  bool isResolvable(const GraphBackendRequest& request) const override;
  int resolutionPriority(const GraphBackendRequest& request) const override;

  static ArmHybridGraphBackend& getInstance();

 protected:
  sd::mlir_runtime::MLIRCompileOptions compileOptions() const override;
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLIR
#endif  // LIBND4J_ARM_HYBRID_GRAPH_BACKEND_H
