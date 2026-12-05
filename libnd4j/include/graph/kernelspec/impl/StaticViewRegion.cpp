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

#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/StaticViewRegion.h>

#include <string>
#include <unordered_map>

namespace sd {
namespace kernelspec {

namespace {

std::string listOf(const std::vector<LongType>& values) {
  std::string text = "[";
  for (size_t i = 0; i < values.size(); ++i) text += (i == 0 ? "" : ",") + std::to_string(values[i]);
  return text + "]";
}

std::string typeName(DataType type) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  return info.known() ? std::string(info.name) : "DataType(" + std::to_string(static_cast<int>(type)) + ")";
}

}  // namespace

ProgramApiMapping staticViewRegionMapping(const char* api, const char* semantic, const char* entry,
                                          bool (*storageMapped)(DataType)) {
  if (storageMapped == nullptr) THROW_EXCEPTION("static-view row has no vendor storage table");
  ProgramApiMapping view;
  view.semantic = std::string("VIEW/") + semantic + "/1";
  view.route = ProgramRoute::TRANSLATE;
  view.api = api;
  view.entry = entry;
  view.revision = 1;
  view.operands = {0};
  view.results = {0};
  for (int kind = 1; kind < kElementKindCount; ++kind) {
    const DataType type = dataTypeOf(static_cast<ElementKind>(kind));
    if (storageMapped(type)) view.computeTypes.push_back(type);
  }
  if (view.computeTypes.empty()) THROW_EXCEPTION("static-view row's vendor storage table maps no element type");
  view.storageTypes = view.computeTypes;
  for (const char* field : {"input_shape", "output_shape", "axes", "starts", "strides", "storage", "logical_order"})
    view.attributes.push_back({field, field, {}});
  return view;
}

DecodedStaticView decodeStaticViewCall(const ResolvedProgramCall& call, bool valueMatchesInputShape,
                                       bool valueMatchesInputType) {
  using Kind = ProgramAttribute::Kind;
  if (call.revision != 1 || call.operands.size() != 1 || call.results.size() != 1)
    THROW_EXCEPTION("static-view ABI has an incomplete boundary");
  std::unordered_map<std::string, std::vector<LongType>> attributes;
  for (const auto& attribute : call.attributes) {
    if (attribute.kind != Kind::INTEGERS || !attributes.emplace(attribute.name, attribute.integers).second)
      THROW_EXCEPTION("static-view ABI has a non-integral or duplicate attribute");
  }
  if (attributes.size() != 7) THROW_EXCEPTION("static-view ABI requires every central view field");
  const auto& source = attributes.at("input_shape");
  const auto& target = attributes.at("output_shape");
  const auto& axes = attributes.at("axes");
  const auto& starts = attributes.at("starts");
  const auto& strides = attributes.at("strides");
  const auto& storage = attributes.at("storage");
  const auto& order = attributes.at("logical_order");
  const auto& input = call.operands[0];
  const auto& output = call.results[0];
  // Every failing condition is named, so a decline says which central field
  // or which vendor-side value comparison broke the binding.
  std::string mismatch;
  const auto differs = [&mismatch](const std::string& field) { mismatch += (mismatch.empty() ? "" : "; ") + field; };
  const std::vector<LongType> expectedStorage{static_cast<LongType>(input.type),
                                              static_cast<LongType>(input.quantFormat)};
  if (source != input.shape) differs("input_shape " + listOf(source) + " vs operand shape " + listOf(input.shape));
  if (target != output.shape) differs("output_shape " + listOf(target) + " vs result shape " + listOf(output.shape));
  if (order != std::vector<LongType>{'c'}) differs("logical_order " + listOf(order) + " is not ['c']");
  if (storage != expectedStorage)
    differs("storage " + listOf(storage) + " vs operand storage " + listOf(expectedStorage) + " (" +
            typeName(input.type) + ")");
  if (input.type != output.type) differs("operand type " + typeName(input.type) + " vs result type " + typeName(output.type));
  if (input.quantFormat != QuantFormat::NONE)
    differs("operand quant format " + std::to_string(static_cast<int>(input.quantFormat)) + " is not NONE");
  if (output.quantFormat != QuantFormat::NONE)
    differs("result quant format " + std::to_string(static_cast<int>(output.quantFormat)) + " is not NONE");
  if (!starts.empty()) differs("starts " + listOf(starts) + " is not empty");
  if (!strides.empty()) differs("strides " + listOf(strides) + " is not empty");
  if (!valueMatchesInputShape) differs("bound value's shape differs from operand shape " + listOf(input.shape));
  if (!valueMatchesInputType) differs("bound value's element type differs from operand type " + typeName(input.type));
  if (!mismatch.empty())
    THROW_EXCEPTION(("static-view binding differs from its central descriptors: " + mismatch).c_str());
  DecodedStaticView decoded;
  decoded.inputShape = source;
  decoded.outputShape = target;
  decoded.axes = axes;
  decoded.type = input.type;
  return decoded;
}

}  // namespace kernelspec
}  // namespace sd
