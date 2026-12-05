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
// CpuKernelLauncher: dispatches a JIT-compiled TritonCpuKernel (see
// TritonCpuTarget.h) across its 1-D program-id grid.
//
// triton-cpu's own default host launcher (third_party/cpu/backend/driver.py,
// run_omp_kernels at the pinned commit) dispatches one call per program id
// through a raw `#pragma omp parallel for`. AGENTS.md bans raw OpenMP
// pragmas in framework/graph-control-plane code (use PRAGMA_OMP_* or, for
// CPU work dispatch like this, samediff::Threads) -- so this launcher
// replaces that one triton-cpu driver detail with sd::Threads::parallel_for
// while keeping the exact same per-call kernel ABI triton-cpu's
// createFuncOpToLLVMPass/createGetProgramIdOpToLLVMPass pair compiled the
// kernel for: (table, count, pidX, pidY, pidZ, gridX, gridY, gridZ).
//
// This project's own shared Triton emitter (TritonKernelExprLane.cpp's
// beginKernel()) only ever builds a 1-D grid (gridY = gridZ = 1), reading a
// single tt.get_program_id(X); the launcher mirrors that by only varying
// pidX.

#ifndef LIBND4J_GRAPH_GPU_CPUKERNELLAUNCHER_H
#define LIBND4J_GRAPH_GPU_CPUKERNELLAUNCHER_H

#include <config.h>

#if HAVE_TRITON && HAVE_TRITON_CPU

#include <graph/gpu/TritonCpuTarget.h>
#include <cstdint>

namespace sd {
namespace graph {

class CpuKernelLauncher {
 public:
  // Runs `kernel` once per program id in [0, gridX), passing `argumentTable`
  // (the packed i64-pointer table the shared emitter builds -- same layout
  // as the GPU targets' kernel argument table) and `elementCount` (passed
  // through unchanged; the emitted kernel body does not read it -- see
  // TritonCpuTarget.h's file comment). gridY/gridZ are always 1: this
  // project's Triton emitter never builds a 2-D/3-D grid.
  //
  // Dispatch uses sd::Threads::parallel_for, never a raw OpenMP pragma
  // (AGENTS.md). For a single-program-id grid (gridX <= 1), runs inline on
  // the calling thread -- no thread-pool overhead for the common
  // small-kernel case, matching triton-cpu's own run_omp_kernels fast path.
  //
  // Returns false (and runs nothing) if `kernel` is not valid.
  static bool launch(const TritonCpuKernel& kernel, void* argumentTable, int64_t elementCount,
                     uint32_t gridX);
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON && HAVE_TRITON_CPU
#endif  // LIBND4J_GRAPH_GPU_CPUKERNELLAUNCHER_H
