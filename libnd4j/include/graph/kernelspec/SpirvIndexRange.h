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

#ifndef LIBND4J_KERNELSPEC_SPIRVINDEXRANGE_H
#define LIBND4J_KERNELSPEC_SPIRVINDEXRANGE_H

#include <graph/kernelspec/IndexWidth.h>
#include <graph/kernelspec/RuntimeShapeTable.h>

#include <cstdint>

// Range facts an emitter states for the SPIR-V legalization (ADR-0194 Vulkan leg). The SPIR-V producers (Vulkan and
// Level Zero) decide an unsigned widening and a 32-bit division from what mlir::dataflow::IntegerRangeAnalysis proves
// (VulkanIndexRangeProver). Some facts are the emitter's own and no analysis can infer them from the module text: a
// SHAPE_TABLE word is a memory load. The emitter states those here.

namespace sd {
namespace kernelspec {

// The discardable attribute an emitter places on an operation whose every result provably lies in the signed
// [low, high] of this two-element DenseI64ArrayAttr. The range prover intersects what IntegerRangeAnalysis infers for
// the results with it; the conversion to SPIR-V drops it. It is placed only on a straight-line index value, never on a
// loop-carried one.
inline constexpr const char* kSpirvIndexRangeAttribute = "sd.index_range";

// The signed range every EXTENT word of a SHAPE_TABLE holds under `width` (ADR-0194 section 4), when the class bounds
// one. A NARROW table's words are signed 32-bit (runtimeShapeTableBytes refuses any other) and an extent is a dimension
// of an operand's shape, never negative: [0, kNarrowIndexLimit]. A WIDE table bounds nothing the 64-bit index does not.
// Only the words: a product of extents (a stage's row count) is not bounded by the class today, because
// runtimeShapeTableIndexWidth's one caller passes no derived counts (tracked separately), so no range is stated for it.
inline bool runtimeShapeTableExtentRange(IndexWidthClass width, int64_t& low, int64_t& high) {
  if (width != IndexWidthClass::NARROW) return false;
  low = 0;
  high = static_cast<int64_t>(kNarrowIndexLimit);
  return true;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SPIRVINDEXRANGE_H
