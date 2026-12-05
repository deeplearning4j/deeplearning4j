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

#ifndef LIBND4J_KERNELSPEC_INDEXWIDTH_H
#define LIBND4J_KERNELSPEC_INDEXWIDTH_H

#include <graph/kernelspec/VendorTensorLayout.h>
#include <system/common.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

// The one index-width rule (ADR-0141 "One index-width rule"). A lane whose index
// type can be a signed 32-bit integer must widen to 64 bits when the narrow type
// cannot hold some value its kernel forms. Every lane that chooses its index
// width reads this rule; none keeps its own threshold:
//   - Triton: TritonExprLane::beginKernel (dispatchKernelNeeds64BitIndex) and
//     the module/section prologues (tritonNeedsWideIndex -> indexCountNeeds64Bit);
//   - Vulkan: VulkanPipelineCache's vulkanModuleNeeds64BitIndex, per carrier
//     memref (stridedLayoutNeeds64BitIndex) and per index constant
//     (indexValueNeeds64Bit);
//   - constant generation: constantGenerationNeeds64BitIndex.
// Lanes that never narrow (NVRTC/PTX spell positions `long long`; Level Zero
// uses a fixed 64-bit address model) do not decide a width and do not read it.
//
// The values a kernel forms, and therefore what the rule checks:
//   1. counts: a launched position domain, an operand's element count, a
//      scratch length. Loop bounds and tail masks compare against them, so the
//      count itself must be representable;
//   2. addresses: every partial sum of baseOffset + sum_d c_d * stride_d over
//      the operand's coordinates. Whatever order a lane accumulates the terms
//      in, a partial sum lies in [min(0, baseOffset) + low, max(0, baseOffset)
//      + high], where low/high are stridedSpanOf's checked reach. So the rule
//      is exact for negative strides as well as positive ones: a view whose
//      most negative reach does not fit is wide, even when its highest reach
//      does.
//   3. constants: any index-typed literal. A literal outside the narrow range
//      would be truncated when the module narrows.
// A layout whose reach overflows LongType (or whose shape and strides disagree
// in rank) is reported wide; a lane that cannot address it at all declines
// separately with dispatchKernelNeeds64BitIndex's `unrepresentable` reason.

namespace sd {
namespace kernelspec {

inline constexpr LongType kNarrowIndexLimit = static_cast<LongType>(std::numeric_limits<int32_t>::max());

// (3) One index literal, symmetric about zero (the narrow type is signed).
inline bool indexValueNeeds64Bit(LongType value) { return value > kNarrowIndexLimit || value < -kNarrowIndexLimit; }

// (1) One count the kernel forms as a value.
inline bool indexCountNeeds64Bit(LongType count) { return count > kNarrowIndexLimit; }

// (1) + (2) for one strided layout addressed from `baseOffset` (elements).
inline bool stridedLayoutNeeds64BitIndex(const std::vector<LongType>& shape, const std::vector<LongType>& strides,
                                         LongType baseOffset = 0) {
  if (shape.size() != strides.size()) return true;
  LongType count = 1;
  for (const LongType extent : shape) {
    if (extent == 0) return false;  // addresses nothing
    if (extent < 0 || count > kNarrowIndexLimit / extent) return true;
    count *= extent;
  }
  const StridedSpan reach = stridedSpanOf(shape, strides);
  if (!reach.valid) return true;
  const LongType top = std::max<LongType>(0, baseOffset);
  const LongType bottom = std::min<LongType>(0, baseOffset);
  return reach.high > kNarrowIndexLimit - top || reach.low < -kNarrowIndexLimit - bottom;
}

// The kernel-level decision for a lane that addresses every operand from its
// own view base (the device pointer already shifted by the view offset, so
// baseOffset 0): the launched position domain, each input and output, and
// each scratch buffer the stage binds. `unrepresentable` is set (and the
// answer is wide) when an operand's reach overflows LongType: such a kernel
// cannot be addressed at any width and the lane declines it with that reason.
// Kernel is kernelspec::DispatchKernel and Scratch kernelspec::KernelScratch
// (RowDispatch.h / KernelTemplates.h); a template only so this header does
// not pull RowDispatch.h into the narrow-index readers that never see one
// (TritonIRBuilder_internal.h, VulkanPipelineCache.cpp, constant generation).
template <typename Kernel, typename Scratch>
bool dispatchKernelNeeds64BitIndex(const Kernel& kernel, LongType launchedPositions, const std::vector<Scratch>& scratch,
                                   std::string& unrepresentable) {
  bool wide = indexCountNeeds64Bit(launchedPositions);
  auto operand = [&](const auto& o) {
    const StridedSpan reach = stridedSpanOf(o.shape, o.strides);
    if (o.shape.size() != o.strides.size() || !reach.valid) {
      if (unrepresentable.empty())
        unrepresentable = "an operand's strided reach overflows a 64-bit index, so no index width addresses it";
      wide = true;
      return;
    }
    wide = wide || stridedLayoutNeeds64BitIndex(o.shape, o.strides, 0);
  };
  for (const auto& o : kernel.inputs) operand(o);
  for (const auto& o : kernel.outputs) operand(o);
  for (const Scratch& s : scratch) wide = wide || indexCountNeeds64Bit(s.elements);
  // ADR-0194 section 4: the SHAPE_TABLE a kernel binds (Kernel::shapeTableInput) carries the
  // launch-time index-width class as its element type (RuntimeShapeTable.h runtimeShapeTableType):
  // an INT64 table holds an extent, stride, offset or size argument outside the narrow range, so
  // every value the kernel forms from it is wide. A held operand's described shape says nothing about
  // its run-time reach. An INT32 table's words are narrow by construction (runtimeShapeTableBytes).
  if (kernel.shapeTableInput >= 0 && static_cast<size_t>(kernel.shapeTableInput) < kernel.inputs.size() &&
      kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)].type == DataType::INT64)
    wide = true;
  return wide;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_INDEXWIDTH_H
