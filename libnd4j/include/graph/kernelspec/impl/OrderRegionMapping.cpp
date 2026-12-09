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

#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/OrderRegionMapping.h>
#include <graph/kernelspec/ProgramCallAttributes.h>

#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {
void passThroughAttribute(ProgramApiMapping& mapping, const char* name) {
  mapping.attributes.push_back(ProgramAttributeMap{name, name, ProgramAttribute{}});
}
}  // namespace

bool projectOrderRegion(const RowDispatch& d, DispatchProgramMetadata& result) {
  const OrderContract& c = d.order;
  if (!c.supported()) {
    result.reason = c.reason;
    return false;
  }
  const bool pair = c.kind == OrderKind::PAIR_SORT || c.kind == OrderKind::PAIR_TAD_SORT;
  const bool membership = c.kind == OrderKind::IN_TOP_K;
  const int dataIn = dispatchInputOf(d, c.dataSrc);
  const int pairIn = pair ? dispatchInputOf(d, c.pairSrc) : -1;
  const int targetIn = membership ? dispatchInputOf(d, c.targetSrc) : -1;
  if (dataIn < 0 || (pair && pairIn < 0) || (membership && targetIn < 0)) {
    result.reason = "an ORDER operand is not one of the slot's own inputs";
    return false;
  }
  result.semantic = "ORDER/1";
  result.inputs = {dataIn};
  if (pair) result.inputs.push_back(pairIn);
  if (membership) result.inputs.push_back(targetIn);
  // The region is key-first on both sides: inputs are {key, pair} above, so a paired row
  // that ranks operand 1 (by_value) lists its outputs as {key output, pair output} too.
  // c.outSlots keeps the op's own output order.
  std::vector<int> regionSlots = c.outSlots;
  if (pair && regionSlots.size() == 2 && c.row->orderArgs.keyInput == 1) std::swap(regionSlots[0], regionSlots[1]);
  for (int slot : regionSlots) {
    const int out = dispatchOutputOf(d, slot);
    if (out < 0) {
      result.reason = "an ORDER output is not one of the slot's own outputs";
      result.semantic.clear();
      return false;
    }
    result.outputs.push_back(out);
  }
  result.attributes = {
      programInts("order_kind", {static_cast<LongType>(c.kind)}),
      programInts("axes", std::vector<LongType>(c.dims.begin(), c.dims.end())),
      programInts("order", {c.descending ? 1 : 0, c.sorted ? 1 : 0, c.k})};
  // order_pair_storage: PAIR_SORT/PAIR_TAD_SORT only, so a FULL_SORT/TAD_SORT/TOP_K/IN_TOP_K row's
  // attribute set is exactly the three above, byte-identical whether or not this name exists.
  if (pair) result.attributes.push_back(programInts("order_pair_storage", {static_cast<LongType>(c.pairType)}));
  return true;
}

const std::vector<const char*>& orderAttributeReads() {
  static const std::vector<const char*> reads = {"axes", "order"};
  return reads;
}

ProgramApiMapping sortRegionMapping(const char* api, const char* entry, int revision, DataType storage, bool paired,
                                    bool tad, ProgramRoute route) {
  ProgramApiMapping mapping;
  mapping.semantic = "ORDER/1";
  mapping.route = route;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.operands = paired ? std::vector<int>{0, 1} : std::vector<int>{0};
  mapping.results = paired ? std::vector<int>{0, 1} : std::vector<int>{0};
  mapping.computeTypes = {storage};
  mapping.storageTypes = {storage};
  const LongType stored = static_cast<LongType>(storage);
  const LongType plain = static_cast<LongType>(QuantFormat::NONE);
  const OrderKind kind = paired ? (tad ? OrderKind::PAIR_TAD_SORT : OrderKind::PAIR_SORT)
                                : (tad ? OrderKind::TAD_SORT : OrderKind::FULL_SORT);
  mapping.constraints = {programInts("order_kind", {static_cast<LongType>(kind)}),
                         programInts("compute_type", {stored}),
                         programInts("storage_type", {stored}),
                         programInts("input_storage_0", {stored, plain}),
                         programInts("output_storage_0", {stored})};
  for (const char* name : orderAttributeReads()) passThroughAttribute(mapping, name);
  for (const char* name : {"input_shape_0", "input_strides_0", "input_order_0", "output_shape_0",
                           "output_strides_0", "output_order_0"})
    passThroughAttribute(mapping, name);
  if (paired) {
    passThroughAttribute(mapping, "order_pair_storage");
    for (const char* name : {"input_shape_1", "input_strides_1", "input_order_1", "input_storage_1",
                             "output_shape_1", "output_strides_1", "output_order_1", "output_storage_1"})
      passThroughAttribute(mapping, name);
  }
  return mapping;
}

ProgramApiMapping topkRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                    DataType indexType, ProgramRoute route) {
  ProgramApiMapping mapping;
  mapping.semantic = "ORDER/1";
  mapping.route = route;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.operands = {0};
  mapping.results = {0, 1};
  mapping.computeTypes = {storage};
  mapping.storageTypes = {storage};
  const LongType stored = static_cast<LongType>(storage);
  const LongType plain = static_cast<LongType>(QuantFormat::NONE);
  mapping.constraints = {programInts("order_kind", {static_cast<LongType>(OrderKind::TOP_K)}),
                         programInts("compute_type", {stored}),
                         programInts("storage_type", {stored}),
                         programInts("input_storage_0", {stored, plain}),
                         programInts("output_storage_0", {stored}),
                         programInts("output_storage_1", {static_cast<LongType>(indexType)})};
  for (const char* name : orderAttributeReads()) passThroughAttribute(mapping, name);
  for (const char* name : {"input_shape_0", "input_strides_0", "input_order_0", "output_shape_0",
                           "output_strides_0", "output_order_0", "output_shape_1", "output_strides_1",
                           "output_order_1"})
    passThroughAttribute(mapping, name);
  return mapping;
}

ProgramApiMapping inTopKRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                      ProgramRoute route) {
  ProgramApiMapping mapping;
  mapping.semantic = "ORDER/1";
  mapping.route = route;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.operands = {0, 1};
  mapping.results = {0};
  // bindTypes widens narrow float storage (HALF/BFLOAT16/FP8) to FLOAT32 compute while
  // keeping FLOAT32 and DOUBLE at their own width, and binds storage to BOOL (output 0).
  const DataType compute = floatAccumulatorOf(storage, FloatAccumulatorPolicy::WIDEN_HALF_BF16);
  mapping.computeTypes = {compute};
  mapping.storageTypes = {DataType::BOOL};
  const LongType stored = static_cast<LongType>(storage);
  const LongType plain = static_cast<LongType>(QuantFormat::NONE);
  mapping.constraints = {programInts("order_kind", {static_cast<LongType>(OrderKind::IN_TOP_K)}),
                         programInts("compute_type", {static_cast<LongType>(compute)}),
                         programInts("storage_type", {static_cast<LongType>(DataType::BOOL)}),
                         programInts("input_storage_0", {stored, plain}),
                         programInts("output_storage_0", {static_cast<LongType>(DataType::BOOL)})};
  for (const char* name : orderAttributeReads()) passThroughAttribute(mapping, name);
  for (const char* name : {"input_shape_0", "input_strides_0", "input_order_0", "input_shape_1",
                           "input_strides_1", "input_order_1", "input_storage_1", "output_shape_0",
                           "output_strides_0", "output_order_0"})
    passThroughAttribute(mapping, name);
  return mapping;
}

OrderRegion decodeOrderRegion(const ResolvedProgramCall& call) {
  OrderRegion region;
  const ProgramAttribute* kind = callAttribute(call, "order_kind");
  if (kind == nullptr || kind->integers.size() != 1) {
    region.reason = "the call carries no complete order_kind";
    return region;
  }
  region.kind = static_cast<OrderKind>(kind->integers[0]);
  const auto& axes = callInts(call, "axes");
  region.axes.assign(axes.begin(), axes.end());
  const auto& order = callInts(call, "order");
  if (order.size() != 3) {
    region.reason = "order must carry exactly 3 values";
    return region;
  }
  region.descending = order[0] != 0;
  region.sorted = order[1] != 0;
  region.k = static_cast<int>(order[2]);

  const bool pair = region.kind == OrderKind::PAIR_SORT || region.kind == OrderKind::PAIR_TAD_SORT;
  const bool membership = region.kind == OrderKind::IN_TOP_K;
  const bool top = region.kind == OrderKind::TOP_K;
  region.dataInput = 0;
  if (pair) region.pairInput = 1;
  if (membership) region.targetInput = 1;
  region.valuesOutput = 0;
  if (pair || top) region.secondOutput = 1;

  // order_pair_storage: optional/conditional (PAIR_SORT/PAIR_TAD_SORT only), read through
  // callAttribute so a non-paired call never fails here for an attribute its own mapping
  // (sortRegionMapping with paired=false, topkRegionMapping, inTopKRegionMapping) never carries.
  if (pair) {
    if (const ProgramAttribute* pairStorage = callAttribute(call, "order_pair_storage")) {
      if (!pairStorage->integers.empty()) region.pairStorage = static_cast<DataType>(pairStorage->integers[0]);
    }
  }
  return region;
}

}  // namespace kernelspec
}  // namespace sd
