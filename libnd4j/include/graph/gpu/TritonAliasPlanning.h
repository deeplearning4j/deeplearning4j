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

//
// The one rule a Triton launcher applies to a kernel whose output overlaps one of its own inputs (ADR-0193 section 4):
// the output is written through scratch and copied back after the launch. Both device launchers -- the CUDA one
// (TritonGraphBackend_kernel.cu) and the Level Zero one (graph/levelzero/TritonGraphBackend_levelzero.cpp) -- size,
// detect and place that scratch with these functions; only how each allocates and copies differs.
//

#ifndef LIBND4J_TRITON_ALIAS_PLANNING_H
#define LIBND4J_TRITON_ALIAS_PLANNING_H

#include <config.h>

#if HAVE_TRITON

#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <graph/gpu/TritonGraphBackend_internal.h>
#include <graph/gpu/TritonIRBuilder_types.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <system/common.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace sd {
namespace graph {

struct TritonAliasSpan {
  LongType origin = 0;
  size_t bytes = 0;
};

// Physical storage range relative to the already-view-adjusted device pointer.
// Scratch must cover holes and negative strides, not just length*elementSize.
// NDArray::offset must not be added again. The element-level low/high reach
// is kernelspec::stridedSpanOf (ADR-0141's StridedSpan, VendorTensorLayout.h)
// -- the same checked per-axis sum tritonAliasOrigin and the CPU-MLIR lane's
// argumentBase hook read, instead of a second private span computation here.
inline TritonAliasSpan tritonAliasSpan(NDArray* array) {
  if (!array || array->isEmpty()) return {};
  const int rank = array->rankOf();
  const std::vector<LongType> shape(array->shapeOf(), array->shapeOf() + rank);
  const std::vector<LongType> strides(array->stridesOf(), array->stridesOf() + rank);
  const kernelspec::StridedSpan reach = kernelspec::stridedSpanOf(shape, strides);
  if (!reach.valid) THROW_EXCEPTION("Triton alias physical span overflows its index domain");
  const LongType low = reach.low, high = reach.high;
  const LongType width = array->sizeOfT();
  const auto limit = std::numeric_limits<LongType>::max();
  if (high >= limit + low || high - low + 1 > limit / width)
    THROW_EXCEPTION("Triton alias physical byte range is not representable");
  return {low * width, static_cast<size_t>(high - low + 1) * static_cast<size_t>(width)};
}

inline LongType tritonAliasOrigin(const TritonKernelArg& arg) {
  if (arg.shape.size() != arg.strides.size())
    THROW_EXCEPTION("Triton alias origin: argument shape/strides rank mismatch");
  const kernelspec::StridedSpan reach = kernelspec::stridedSpanOf(arg.shape, arg.strides);
  if (!reach.valid) THROW_EXCEPTION("Triton alias origin overflows its index domain");
  return reach.low * static_cast<LongType>(DataTypeUtils::sizeOfElement(arg.dtype));
}

// Input argument `input` reads back output argument `output` of the same
// kernel: planDispatchRange binds a range member's read of a PUBLISHED
// intermediate as a kernel input carrying the producer's plan identity, and
// the consumer loads it (identity-aligned, invocation-local) after the
// producer's store. That load is part of the output's own lifetime, not a
// prior input the store could clobber, so it never makes the output an alias
// hazard; and when the output is redirected to scratch for a DIFFERENT
// overlapping input, the readback must follow it into that scratch, or it
// loads whatever an earlier slot sharing the buffer left there.
inline bool readsBackOwnOutput(const std::vector<TritonKernelArg>& mapping, size_t input, size_t output) {
  const auto& in = mapping[input];
  const auto& out = mapping[output];
  return in.isTensor() && out.isTensor() && !in.isOutput && out.isOutput && in.slotIndex >= 0 &&
         in.slotIndex == out.slotIndex;
}

// Scratch offsets inside an alias arena keep 256-byte alignment.
inline size_t alignAliasScratch(size_t bytes) {
  return (bytes + 255) & ~static_cast<size_t>(255);
}

inline std::vector<size_t> aliasArgBytes(const std::vector<TritonKernelArg>& mapping,
    NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots, int totalOutputSlots) {
  std::vector<size_t> bytes;
  bytes.reserve(mapping.size());
  for (const auto& arg : mapping) {
    if (!arg.isTensor()) { bytes.push_back(0); continue; }
    auto* arr = triton_internal::resolveRangeArray(arg.slotIndex, externalInputs, numExternalInputs,
                                                   outputSlots, totalOutputSlots);
    bytes.push_back(tritonAliasSpan(arr).bytes);
  }
  return bytes;
}

// Output arguments whose device range overlaps an input argument. The kernel
// writes those through scratch and copies them back after the launch.
inline std::vector<size_t> overlappingOutputArgs(const std::vector<TritonKernelArg>& mapping,
    const std::vector<void*>& ptrs, const std::vector<size_t>& bytes) {
  std::vector<size_t> outputs;
  for (size_t o = 0; o < ptrs.size(); ++o) {
    if (!mapping[o].isOutput || !bytes[o]) continue;
    for (size_t i = 0; i < ptrs.size(); ++i) {
      if (mapping[i].isOutput || !bytes[i]) continue;
      if (readsBackOwnOutput(mapping, i, o)) continue;
      uintptr_t out = reinterpret_cast<uintptr_t>(static_cast<char*>(ptrs[o]) + tritonAliasOrigin(mapping[o]));
      uintptr_t in = reinterpret_cast<uintptr_t>(static_cast<char*>(ptrs[i]) + tritonAliasOrigin(mapping[i]));
      if (out < in + bytes[i] && in < out + bytes[o]) { outputs.push_back(o); break; }
    }
  }
  return outputs;
}

inline size_t aliasScratchBytes(const std::vector<TritonKernelArg>& mapping,
    const std::vector<size_t>& aliased, const std::vector<size_t>& bytes) {
  size_t total = 0;
  for (size_t o : aliased)
    total += alignAliasScratch(bytes[o] + static_cast<size_t>(std::max(1, mapping[o].requiredAlignment)));
  return total;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
#endif  // LIBND4J_TRITON_ALIAS_PLANNING_H
