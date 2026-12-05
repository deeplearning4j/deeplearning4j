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

#ifndef LIBND4J_KERNELSPEC_SCATTERUPDATECONTRACT_H
#define LIBND4J_KERNELSPEC_SCATTERUPDATECONTRACT_H

#include <graph/kernelspec/ContractTemplates.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <system/common.h>

#include <cstdint>
#include <string>
#include <vector>

// scatter_update's deprecated TAD-IArgs-encoded ABI (kernelspec::IndexMovement::tadIArgs,
// IndexMovement.h), decoded ONCE here and shared by every lane that admits it (ADR-0141 Sec.1):
// never a per-lane re-decode of IArgs, and never a per-lane re-walk of ConstantTadHelper's TAD
// packs. IArgs = [opCode, dimCount, dims..., indexCount, indices...]. opCode: 0 add, 1 sub,
// 2 mul, 3 quotient (divide), 4 reverse-subtract, 5 reverse-divide, 6 assign (replace); any other
// value, or a TAD-length mismatch between the operand's and the updates' resolved sub-arrays, is
// native's silent no-op fold (`noOpFold` below), not a decline -- the op still runs, it just has
// nothing to combine. Declined (non-empty `reason`) for every other malformed configuration: a
// string/UTF8 storage dtype (the only family native's own scatterUpdateTads instantiation,
// BUILD_SINGLE_SELECTOR(..., SD_COMMON_TYPES), never covers -- bool and every integer/floating
// dtype ARE admitted and every consuming lane's applyScatterFold<Lane> instantiation must supply
// matching integer/bool fold primitives, not just float), an operand/updates/output shape or dtype
// mismatch, an out-of-range destination index (every destination must resolve inside the operand's
// own sub-array range -- ADR-0128), or IArgs that do not hold the declared dimension/index counts.
//
// This struct and `describeScatterUpdateTadFold` below carry no MLIR, Triton, or any other
// backend-specific type -- every consuming lane bakes the resolved tables (or, for a bounded
// index count, a fully host-unrolled sequence) in its own idiom.
namespace sd {
namespace kernelspec {

struct ScatterUpdateTadFold {
  DataType dtype = DataType::UNKNOWN;
  int64_t opCode = -1;
  bool noOpFold = false;  // valid admission; native leaves z == seed (unknown opcode / TAD-length
                          // mismatch / nothing declared to fold).
  // Resolved against OUTPUT's own shapeInfo (the native helper's `input` parameter is the
  // already-seeded output, not the original operand -- see scatterUpdateAndSimple.cpp's
  // scatterUpdate()).
  int xRank = 0, yRank = 0;
  std::vector<int64_t> xShape, xStride, yShape, yStride;
  // No xFortran/yFortran here, deliberately: native's own TAD-local position pairing
  // (scatterUpdateAndSimple.cpp's scatterUpdateTads / scatter_update.cu, both via
  // INDEX2COORDS -- helpers/shape.h) is always row-major, never varies with the output's or
  // updates' own 'c'/'f' storage order (ScatterUpdateTemplates.h's scatterGeneralMembership and
  // emitScatterUpdatePosition consume xShape/xStride/yShape/yStride exactly this way). A
  // fortran flag on this struct previously existed and was threaded into both, which silently
  // recovered the wrong TAD-local position whenever the output or updates array was F-ordered.
  int64_t tadLength = 0;
  std::vector<int64_t> xTadOffsets, yTadOffsets;
  std::vector<int64_t> order;          // stable-sorted entry ids, ascending by target.
  std::vector<int64_t> groupStarts;    // size numGroups + 1.
  std::vector<int64_t> groupTargetTad;  // size numGroups: indices[order[groupStarts[g]]].
  // True iff both xShape/xStride and yShape/yStride are plain row-major-contiguous (stride[last]
  // == 1, stride[d] == stride[d+1]*shape[d+1]): every TAD then occupies a contiguous physical run
  // of `tadLength` elements starting at its own xTadOffsets[t]/yTadOffsets[t]. A lane-parallel
  // backend (Triton) that addresses the destination generically (kernelspec::stridedElementOffset,
  // RowDispatch.h section 5a, against the FULL output shape/strides, exactly as the non-folded
  // copy path already does) can then test
  // "is my own output address inside fold-target TAD g's range" with one pair of compares per
  // host-unrolled group, and reuse that physical offset directly as the within-TAD position on
  // both sides -- no per-dimension division, no re-linearization. This is a FAST-PATH selector,
  // not an admission gate: when false, Triton's emitScatterUpdateTadSection instead decomposes
  // the offset against xShape/xStride (descending-stride order) to recover the row-major
  // logical position, then re-linearizes it against yShape/yStride via
  // kernelspec::stridedElementOffset -- exactly native's own independent per-side index/coords
  // pairing (scatterUpdateAndSimple.cpp's scatterUpdateTads). CPU-MLIR's own
  // emitCpuScatterUpdateProgram never consults this field --
  // it always walks xShape/xStride/yShape/yStride directly and needs no contiguity assumption.
  bool contiguousFold = false;
  // Generic plan-owned scratch request (kernelspec::ContractScratchRequest,
  // ContractTemplates.h). describeScatterUpdateTadFold below sets only slotCount/dtype
  // (what it knows at describe time, same as DenseRecurrenceContract's own population of
  // this field); elementsPerSlot stays 0 here -- the consuming LANE (Triton: the
  // scatter_update TAD_IARGS recognition path in TritonIRBuilder_module.cpp; Vulkan:
  // buildScatterUpdate in VulkanSegmentRecorder.cpp) sets it once numGroups/numEntries are
  // resolved, then asks its own generic-scratch allocator for the real byte count. The
  // table itself (groupBase/groupEntryOffset/entryUpdBase, built from xTadOffsets/
  // yTadOffsets/order/groupStarts/groupTargetTad above) is a lane-side concern, not stored
  // here -- this struct only carries the REQUEST, never the payload.
  ContractScratchRequest scratchRequest;
  std::string reason;                  // empty <=> admitted (noOpFold is an admitted outcome).
};

// Host-only decode: classifies `slot` as the TAD_IARGS scatter_update row (declines with a reason
// for every other row, including the ND-tuple and axis-0 scatter families -- those are a
// different admission path; see IndexMovement.h's `indexDepth`/`tadIArgs` split and
// scatterNdOperandsForSlot/generalScatterOperandsForSlot, which explicitly decline tadIArgs rows),
// validates its operand/updates/output bindings, and -- when there is a fold to do -- resolves
// both ConstantTadHelper TAD packs and the stable-sorted-by-target fold order every consuming
// backend (CPU-MLIR's CpuScatterProgram.cpp, and Triton as of ADR-0141's scatter_update
// admission) bakes as its own per-lane constant table or host-unrolled sequence, never
// re-deriving this decode itself.
// Reads the operands' shapes, strides and dtypes from `slot.inputs` (operand, updates) and
// `slot.outputs[0]`, and the opcode and TAD dimensions from `slot.iArgs`.
ScatterUpdateTadFold describeScatterUpdateTadFold(const SlotDescriptor& slot);

// The IArgs-encoded TAD scatter_update row this contract decodes.
bool isScatterUpdateTadRow(const KernelSpec* row);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SCATTERUPDATECONTRACT_H
