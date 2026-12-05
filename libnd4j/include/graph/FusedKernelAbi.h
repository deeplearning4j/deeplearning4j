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

#ifndef LIBND4J_GRAPH_FUSED_KERNEL_ABI_H
#define LIBND4J_GRAPH_FUSED_KERNEL_ABI_H

#include <array/NDArray.h>
#include <graph/CanonicalBindingLayout.h>
#include <graph/GraphBackend.h>
#include <graph/GraphBackendCommon.h>
#include <system/common.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace graph {

/**
 * The argument ABI of CpuIRBuilder's func.func @fused_kernel, shared by every engine that runs that
 * module: MLIREngine's CPU JIT, the hexagon-mlir runtime, and vendor AOT builds of the same module.
 * It needs no MLIR, so an AOT-only build binds exactly as a compiler-equipped one does.
 *
 * The kernel's arguments are the segment's buildArgMappings(..., computeExternallyVisibleOutputs)
 * entries -- inputs, then outputs -- followed by the index n_elements. Each array binds as a rank-1
 * memref over its addressed storage: base = buffer() shifted to the lowest addressed element,
 * offset 0, size = the addressed span, stride 1. The kernel bakes each array's logical layout and
 * the arrays' storage relations, so a caller binds only arguments of the FusedKernelBinding it
 * compiled for.
 */

/** The live array `mapping` names, or null when the plan does not hold it. */
NDArray* resolveFusedKernelArgument(const ArgMapping& mapping, NDArray** externalInputs,
                                    int numExternalInputs, NDArray** outputSlots,
                                    int totalOutputSlots);

/**
 * True when `array` binds as a flat memref of its own dtype: a non-empty array of a dtype the
 * fused-kernel ABI can address (HALF/BFLOAT16/FLOAT32/DOUBLE, BOOL, and every fixed-width signed
 * or unsigned integer -- BOOL and the 8-bit integers share a one-byte element, matching native's
 * own layout) whose addressed span fits int64 and lies inside its DataBuffer.
 */
bool isFusedKernelBindableArgument(NDArray* array);

/** Same argument list: the same sources, in the same roles and order. */
bool sameFusedKernelArguments(const std::vector<ArgMapping>& lhs,
                              const std::vector<ArgMapping>& rhs);

/**
 * What a compiled kernel is specialised to beyond its argument list. Emission reads each
 * argument's layout and how the arguments' storage relates -- CpuIRBuilder writes nothing for a
 * shape op whose output is a view of its input -- so a kernel binds only arguments with exactly
 * the binding it was compiled for, compared through canonicalBindingLayout under `baked`
 * (ADR-0194 R4): every() compares every layout word, as before.
 */
struct FusedKernelBinding {
  /** shapeInfo of each argument, in mapping order: the live layouts, never projected. */
  std::vector<std::vector<LongType>> layouts;
  /**
   * Four entries (i, j, shared, delta) per argument pair i < j whose storage relates: shared is 1
   * when both views share one DataBuffer, delta is the sign of buffer(j) - buffer(i) (-1, 0, +1)
   * when their addressed spans overlap and kFusedKernelDisjoint otherwise. Never a byte distance:
   * a moving view offset is not a recompile. Unrelated pairs have no entry.
   */
  std::vector<LongType> aliasing;
  /**
   * What the compiled kernel bakes of each argument's layout, rows in mapping order (ruling
   * 62cfec07 Q3): the emitter's record, or an imported AOT artifact's recorded field
   * (kBakedExtentsRecordField). every() -- the default, and the only record any emitter makes
   * before its emitted-text audit -- compares every layout word exactly. A captured live binding
   * leaves it every(); only the compiled side's record projects.
   */
  BakedExtentDeclaration baked;
};

/**
 * True when the live binding `live` is the binding `compiled` was compiled for: the same argument
 * count, each layout equal through sameCanonicalBindingLayout under compiled.baked, and the same
 * aliasing record exactly. Asymmetric by design: only the compiled side's record projects. There
 * is no FusedKernelBinding operator==; a raw compare would bypass the projection.
 */
bool sameFusedKernelBinding(const FusedKernelBinding& compiled, const FusedKernelBinding& live);

/** FusedKernelBinding::aliasing delta of two views of one DataBuffer whose spans are disjoint. */
constexpr LongType kFusedKernelDisjoint = -0x7fffffffffffffffLL - 1;

/**
 * The binding of the live arguments: the binding a kernel compiled now is specialised to. False,
 * with `reason` set, when an argument does not resolve to an array that binds.
 */
bool captureFusedKernelBinding(const std::vector<ArgMapping>& mappings, NDArray** externalInputs,
                               int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                               FusedKernelBinding* binding, std::string* reason);

/**
 * True when every live argument binds and the live binding is `binding`: each live layout through
 * sameCanonicalBindingLayout under binding.baked, the aliasing record exactly.
 */
bool fusedKernelBindingMatches(const std::vector<ArgMapping>& mappings,
                               const FusedKernelBinding& binding, NDArray** externalInputs,
                               int numExternalInputs, NDArray** outputSlots, int totalOutputSlots);

/**
 * The live arguments, split into the module's inputs and outputs in mapping order. False, with
 * `reason` set, when an argument does not resolve to an array that binds.
 */
bool bindFusedKernelArguments(const std::vector<ArgMapping>& mappings, NDArray** externalInputs,
                              int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
                              std::vector<NDArray*>* inputs, std::vector<NDArray*>* outputs,
                              std::string* reason);

/** The kernel's arguments in invokePacked form: one pointer per scalar of the flattened signature. */
class FusedKernelArguments {
 public:
  FusedKernelArguments() = default;
  FusedKernelArguments(const FusedKernelArguments&) = delete;
  FusedKernelArguments& operator=(const FusedKernelArguments&) = delete;

  /**
   * Packs `inputs`, then `outputs`, then `scratch`, then `randomState` when non-null, then
   * n_elements (the first input's length, else the first output's). False when an array is
   * null or its addressed span does not fit int64.
   *
   * `scratch` and `randomState` are both orthogonal, backend-owned arguments that never go
   * through ArgMapping / buildArgMappings, placed after `outputs` and before n_elements so the
   * physical arguments they bind always match the position CpuIRBuilder.cpp's buildModule
   * appends the matching memref type(s) to the compiled function's argument list (immediately
   * before the trailing index type):
   *
   * - `scratch` (ADR-0144/G1): a data-dependent-extent (compaction: where/where_np's 1-input
   *   coordinate form, unique, unique_with_counts, listdiff) dispatch's own KernelStages
   *   scratch, host-owned and allocated fresh per invocation by the caller (never shared across
   *   concurrent invocations of one cached kernel) -- see MlirCpuGraphBackend::
   *   executeCompiledSegment. Empty for every other kernel.
   * - `randomState` is a CPU MLIR RNG-row kernel's one extra trailing rank-1 memref (4x UINT32
   *   Philox state words) that the caller refreshes in place from the slot's live
   *   RandomGenerator before every call -- see ADR-0126 and graph/cpu/CpuRandomProgram.cpp.
   *
   * No admitted dispatch today is both a compaction and a CONSTANT_GENERATION row, so the
   * relative order between the two groups has no live consequence; `scratch` is placed first
   * only because ADR-0144/G1 reuses this same reserved ABI slot.
   */
  bool pack(const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& outputs,
            const std::vector<NDArray*>& scratch = {}, NDArray* randomState = nullptr);

  /** Valid until the next pack() or this object's destruction. */
  std::vector<void*>& entries() { return entries_; }

 private:
  struct MemRefDescriptor {
    void* basePtr;
    void* alignedPtr;
    int64_t offset;
    int64_t sizes[1];
    int64_t strides[1];
  };

  std::vector<MemRefDescriptor> descriptors_;
  int64_t elements_ = 0;
  std::vector<void*> entries_;
};

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_FUSED_KERNEL_ABI_H
