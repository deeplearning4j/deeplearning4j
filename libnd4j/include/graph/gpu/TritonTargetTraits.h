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

#ifndef LIBND4J_TRITON_TARGET_TRAITS_H
#define LIBND4J_TRITON_TARGET_TRAITS_H

#include <config.h>

#if HAVE_TRITON

#include <graph/gpu/TritonTargetDispatch.h>

#include <string>

namespace sd {
namespace graph {

// Target-neutral trait queries every target-agnostic Triton .cpp (compiled
// on both the CUDA/AMD/Intel GPU artifact and the CPU artifact) consults
// instead of hardcoding an NVIDIA assumption or linking
// TritonTargetDispatch's GPU driver compile/load/launch methods
// (TritonTargetDispatch.cpp: cuModuleLoadDataEx/hipModuleLoadData/
// zeModuleCreate and friends), which stay GPU-only and are never part of a
// CPU build's source set (MainBuildFlow.cmake's collect_all_sources).
//
// Every method here is a pure function of a TritonGpuTarget value -- no
// driver probing, no global state -- so it carries zero link dependency
// beyond this one small translation unit, compiled unconditionally whenever
// HAVE_TRITON is set, on every backend.
class TritonTargetTraits {
 public:
  // The running artifact's Triton target, resolved without
  // TritonTargetDispatch::detectTarget()'s GPU driver probing (that method
  // lives in TritonTargetDispatch.cpp, which is excluded from a CPU build --
  // see MainBuildFlow.cmake). A CUDA/AMD/Intel artifact defers to the real
  // probe (unchanged behavior); the CPU artifact's target is always
  // TritonGpuTarget::CPU, known at compile time, so no probe is needed or
  // possible.
  static TritonGpuTarget currentTarget();

  // The target architecture string a disk-cache key / ArtifactIdentity
  // record must mix in, resolved the same two ways currentTarget() is: the
  // real GPU driver probe (TritonTargetDispatch::getTargetArch(), linkable
  // only from the CUDA/AMD/Intel artifact) or, on the CPU artifact, the host
  // CPU name the Triton CPU target itself JIT-compiles for
  // (llvm::sys::getHostCPUName() -- the one authority, not a second probe;
  // every target-neutral Triton .cpp that previously called
  // TritonTargetDispatch::getTargetArch() directly -- a GPU-only symbol that
  // does not link into a CPU build -- must call this instead). A CPU and a
  // GPU artifact must never collide on one disk-cache entry: every caller
  // that keys a cache/identity record on currentTarget() also keys it on
  // this.
  static std::string currentArch();

  // What else of device `deviceOrdinal` the lowering reads, as a key the disk cache mixes next to currentArch():
  // on an Intel target the measured facts (TritonTargetDispatch::intelDeviceFacts), which change the SPIR-V for one
  // TTIR text; "" for every other target, whose lowering reads only the architecture. Probes the device, so like
  // currentArch() it is GPU-artifact behavior on the CUDA and Level Zero chips.
  static std::string loweringDeviceKey(int deviceOrdinal);

  // The opaque extern-call symbol prefix a separately-rounded or
  // libdevice-math call needs on `target`:
  //   NVIDIA -- "__nv_" (libdevice, unchanged from today's hardcoded prefix)
  //   CPU    -- "" (empty): the bare libm name already resolves, because the
  //             CPU Triton JIT engine shares MLIREngine.cpp's
  //             createStrictFusionEngine, whose registerSymbols() call
  //             installs the exact mlirHostRuntimeSymbols() table
  //             (MlirParallelRuntime.cpp) that already binds every
  //             ExprMathFunction f32/f64 name (KernelExprMath.cpp's
  //             buildMathTable()) to its real libm address -- the same table
  //             CpuKernelExprLane.cpp/CpuIRBuilder.cpp already depend on.
  //   AMD/Intel -- "" (unsupported today: no ocml/no math library link step
  //             exists yet for those targets either, see
  //             TritonTargetDispatch::supportsSeparatelyRoundedArithmetic's
  //             doc comment); callers must gate on availability before
  //             emitting, exactly as admitLibdevice/admitSeparatelyRounded-
  //             Arithmetic (TritonKernelExprLane.cpp) already do.
  static const char* externMathPrefix(TritonGpuTarget target);

  // Whether a leader-only region's barrier (TritonExprLane::leader,
  // TritonKernelExprLane.cpp) must emit mlir::gpu::BarrierOp to publish its
  // store to the rest of a cooperating hardware group. True for every GPU
  // target: a Triton program's `stage.lanes` lanes are co-resident threads
  // in one block/workgroup and genuinely need the barrier to order the
  // leader's store before the other lanes' read. False for CPU: one CPU
  // "program" is one host task running sequentially (TritonCpuTarget's grid
  // launcher dispatches program ids across host threads, never splits one
  // program's own lanes across concurrent hardware), so there is no sibling
  // to synchronize against and mlir::gpu::BarrierOp would have no valid
  // lowering in the CPU pipeline anyway.
  static bool needsGridBarrier(TritonGpuTarget target);
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
#endif  // LIBND4J_TRITON_TARGET_TRAITS_H
