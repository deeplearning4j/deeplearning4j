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

// The live side of LayoutContract (graph/dispatch/LayoutContractSlot.h): storage
// geometry of bound arrays and the host evaluation of a contract's runtime
// guards over a plan slot. These read NDArrays and plan slots, so they are
// runtime bindings, not part of the emitter (ADR-0192).

#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <graph/dispatch/LayoutContractSlot.h>
#include <graph/kernelspec/VendorTensorLayout.h>

#include <array/HostActualScalar.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

// The live array a plan source names (>= 0 a flat output slot, < 0 external
// input -(src + 1)), for the runtime guard check below.
NDArray* resolvePlanArray(int src, NDArray** outputSlots, int totalOutputSlots, NDArray** externalInputs,
                          int numExternalInputs) {
  if (src < 0) {
    const int extIdx = -(src + 1);
    return (externalInputs != nullptr && extIdx < numExternalInputs) ? externalInputs[extIdx] : nullptr;
  }
  return (outputSlots != nullptr && src < totalOutputSlots) ? outputSlots[src] : nullptr;
}

}  // namespace

bool layoutCoversDataBuffer(NDArray* array) {
  if (!array || !array->dataBuffer() || array->isEmpty()) return false;
  const int rank = array->rankOf();
  const std::vector<LongType> shape(array->shapeOf(), array->shapeOf() + rank);
  const std::vector<LongType> strides(array->stridesOf(), array->stridesOf() + rank);
  const StridedSpan reach = stridedSpanOf(shape, strides);
  // An unrepresentable reach cannot be proven to cover the buffer exactly.
  if (!reach.valid || array->offset() + reach.low != 0) return false;
  std::vector<std::pair<LongType, LongType>> axes;
  for (int d = 0; d < rank; ++d) {
    if (shape[d] <= 1) continue;
    axes.emplace_back(strides[d] < 0 ? -strides[d] : strides[d], shape[d]);
  }
  std::sort(axes.begin(), axes.end());
  LongType span = 1;
  for (const auto& axis : axes) {
    if (axis.first != span) return false;
    span *= axis.second;
  }
  return span * static_cast<LongType>(DataTypeUtils::sizeOfElement(array->dataType())) ==
         static_cast<LongType>(array->dataBuffer()->getLenInBytes());
}

bool layoutStorageDisjoint(NDArray* input, NDArray* output, bool special) {
  if (!input || !output || !input->dataBuffer() || !output->dataBuffer()) return false;
  if (input->isEmpty() || output->isEmpty()) return true;
  auto reachOf = [](NDArray* a) {
    const int rank = a->rankOf();
    return stridedSpanOf(std::vector<LongType>(a->shapeOf(), a->shapeOf() + rank),
                         std::vector<LongType>(a->stridesOf(), a->stridesOf() + rank));
  };
  const StridedSpan xReach = reachOf(input), zReach = reachOf(output);
  // Storage whose reach overflows cannot be proven disjoint.
  if (!xReach.valid || !zReach.valid) return false;
  auto bounds = [](NDArray* a, const StridedSpan& reach) {
    const LongType width = DataTypeUtils::sizeOfElement(a->dataType());
    return std::make_pair((a->offset() + reach.low) * width, (a->offset() + reach.high + 1) * width);
  };
  auto x = bounds(input, xReach), z = bounds(output, zReach);
  if (input->dataBuffer() == output->dataBuffer()) {
    if (x.second <= z.first || z.second <= x.first) return true;
    if (input->dataType() != output->dataType()) return false;
    LongType lattice = 0;
    for (NDArray* a : {input, output})
      for (int d = 0; d < a->rankOf(); ++d)
        if (a->sizeAt(d) > 1) lattice = std::gcd(lattice, a->stridesOf()[d]);
    const LongType delta = input->offset() - output->offset();
    return lattice == 0 ? delta != 0 : delta % lattice != 0;
  }
  const void* xp = special ? input->dataBuffer()->special() : input->dataBuffer()->primary();
  const void* zp = special ? output->dataBuffer()->special() : output->dataBuffer()->primary();
  if (!xp || !zp) return false;
  const auto xb = reinterpret_cast<uintptr_t>(xp), zb = reinterpret_cast<uintptr_t>(zp);
  return xb + x.second <= zb + z.first || zb + z.second <= xb + x.first;
}

// ADR-0145: host evaluation of a contract's tensor bounds over a plan slot. A
// guard's dataInput names a contract data source, the slot's own input ordinal;
// the live slot's wiring gives that input's plan source and resolvePlanArray its
// array. A bound is read only from a host-current copy, with no coherence call,
// and converts as matrix_band_part reads its bounds (integerScalarAsLong):
// sign/zero extension across ALL_INTS dtypes, a UINT64 above the signed range
// saturating, identical on every lane. A device-resident bound is not read: the
// verdict is DEVICE_RESIDENT.
HostGuardVerdict checkLayoutRuntimeGuardsOnHost(const LayoutContract& contract, const graph::NativeSlot& slot,
                                                NDArray** outputSlots, int totalOutputSlots, NDArray** externalInputs,
                                                int numExternalInputs) {
  HostGuardVerdict verdict;
  for (const auto& guard : contract.runtimeGuards) {
    if (guard.dataInput < 0 || guard.dataInput >= static_cast<int>(contract.dataSrcs.size())) continue;
    const int ordinal = contract.dataSrcs[guard.dataInput];
    if (ordinal < 0 || ordinal >= slot.wiring.numInputs || slot.wiring.inputSourceIndices == nullptr)
      return HostGuardVerdict::violation(guard.messagePrefix + "bound names input " + std::to_string(ordinal) +
                                         ", which the slot does not wire");
    NDArray* bound = resolvePlanArray(slot.wiring.inputSourceIndices[ordinal], outputSlots, totalOutputSlots,
                                      externalInputs, numExternalInputs);
    if (bound == nullptr) continue;  // not yet bound; the caller re-checks once every operand is live
    if (!bound->isActualOnHostSide()) {
      foldVerdict(verdict, HostGuardVerdict::onDevice(guard.messagePrefix + "bound (input " +
                                                      std::to_string(ordinal) + ") is device-resident"));
      continue;
    }
    LongType value = 0;
    if (!readHostActualScalarAsLong(bound, &value))
      return HostGuardVerdict::violation(guard.messagePrefix + "bound (input " + std::to_string(ordinal) +
                                         ") is not a numeric scalar");
    if (value >= 0 && value >= guard.limit) return HostGuardVerdict::violation(layoutRuntimeGuardMessage(guard, value));
  }
  return verdict;
}

}  // namespace kernelspec
}  // namespace sd
