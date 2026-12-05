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

#include <graph/kernelspec/ProgramCallAttributes.h>

#include <graph/kernelspec/ElementwiseBinaryRegion.h>

#include <algorithm>
#include <utility>

namespace sd {
namespace kernelspec {

std::vector<size_t> valueBakedInputIndices(const ResolvedProgramCall& call) {
  std::vector<size_t> indices;
  for (const ProgramAttribute& attribute : call.attributes) {
    if (attribute.name == "broadcast" && attribute.kind == ProgramAttribute::Kind::INTEGERS) {
      // `broadcast`'s integers are {placements.a, placements.b} in
      // binaryElementwiseMapping's own API operand order (0, 1) --
      // mapping.operands = {0, 1}, never reordered for a vendor row.
      for (size_t i = 0; i < attribute.integers.size(); ++i)
        if (static_cast<ElementwisePlacement>(attribute.integers[i]) == ElementwisePlacement::SINGLE_ELEMENT)
          indices.push_back(i);
    } else if ((attribute.name == "clamp_bound_inputs" || attribute.name == "value_baked_inputs") &&
               attribute.kind == ProgramAttribute::Kind::INTEGERS) {
      for (LongType index : attribute.integers)
        if (index >= 0) indices.push_back(static_cast<size_t>(index));
    }
  }
  return indices;
}

bool isValueBakedInput(const ResolvedProgramCall& call, int index) {
  if (index < 0) return false;
  const std::vector<size_t> indices = valueBakedInputIndices(call);
  return std::find(indices.begin(), indices.end(), static_cast<size_t>(index)) != indices.end();
}

std::string valueBakedReplayRejection(const ResolvedProgramCall& call, bool vendorReplaysWithoutHostRerun) {
  // A vendor whose run() re-executes on every call reads each value-baked operand's CURRENT host
  // value (and re-keys its artifact cache on it via valueBakedCacheKeySuffix), so a changed value
  // is never stale for it: admission for such a vendor is unchanged by this gate.
  if (!vendorReplaysWithoutHostRerun) return "";
  const std::vector<size_t> baked = valueBakedInputIndices(call);
  if (baked.empty()) return "";
  std::vector<size_t> stable;
  for (const ProgramAttribute& attribute : call.attributes)
    if (attribute.name == "value_stable_inputs" && attribute.kind == ProgramAttribute::Kind::INTEGERS)
      for (LongType index : attribute.integers)
        if (index >= 0) stable.push_back(static_cast<size_t>(index));
  for (size_t index : baked)
    if (std::find(stable.begin(), stable.end(), index) == stable.end())
      return "input " + std::to_string(index) +
             " is value-baked but not proved stable for the plan's lifetime (no value_stable_inputs entry): a "
             "vendor artifact replayed without re-running host code would keep the captured value";
  return "";
}

bool decodeOfferedActivation(const ResolvedProgramCall& call, EpilogueDescriptor& offered, std::string& rejection) {
  const auto* activation = callAttribute(call, "activation");
  const auto* parameters = callAttribute(call, "activation_parameters");
  const auto* clampNan = callAttribute(call, "clamp_nan");
  const auto* numerics = callAttribute(call, "activation_numerics");
  if (activation == nullptr || activation->integers.size() != 1 || parameters == nullptr ||
      parameters->reals.size() != 6 || clampNan == nullptr || clampNan->integers.size() != 1 ||
      numerics == nullptr || numerics->integers.size() != 1) {
    rejection = "the central ELEMENTWISE/1 activation attributes are incomplete";
    return false;
  }
  offered.activation = static_cast<EpilogueActivation>(activation->integers[0]);
  offered.activationScale = parameters->reals[0];
  offered.activationAlpha = parameters->reals[1];
  offered.clampLow = parameters->reals[2];
  offered.clampHigh = parameters->reals[3];
  offered.clampLowCompare = parameters->reals[4];
  offered.clampHighCompare = parameters->reals[5];
  offered.clampNan = static_cast<EpilogueClampNaN>(clampNan->integers[0]);
  offered.activationNumerics = static_cast<uint32_t>(numerics->integers[0]);
  // Only RowDispatch.cpp's forward MAP/ELEMENTWISE-1 case ever attaches this (never the
  // ACTIVATION_GRADIENT shape, ElementwiseBinaryRegion.cpp), so its absence here just means
  // "every CLAMP bound, if any, is the ordinary tArg literal already in clampLow/clampHigh
  // above" -- clampLowInput/clampHighInput default to -1 and nothing else changes.
  const auto* clampBoundInputs = callAttribute(call, "clamp_bound_inputs");
  if (clampBoundInputs != nullptr && clampBoundInputs->integers.size() == 2) {
    offered.clampLowInput = static_cast<int>(clampBoundInputs->integers[0]);
    offered.clampHighInput = static_cast<int>(clampBoundInputs->integers[1]);
  }
  return true;
}

OfferedActivationRegion decodeOfferedActivationRegion(const ResolvedProgramCall& call) {
  OfferedActivationRegion region;
  if (!decodeOfferedActivation(call, region.offered, region.reason) && region.reason.empty())
    region.reason = "the central ELEMENTWISE/1 activation attributes did not decode";
  return region;
}

ProgramApiMapping withLiteral(ProgramApiMapping mapping, const char* name, ProgramAttribute value) {
  value.name = name;
  mapping.attributes.push_back({name, "", std::move(value)});
  return mapping;
}

// A projected attribute first, then a matched constraint (ResolvedProgramCall::
// constraints): every name the mapping constrained or projected is readable,
// so a primitive never needs a mapping to do both for one name (ADR-0159).
const ProgramAttribute* callAttribute(const ResolvedProgramCall& call, const char* name) {
  for (const auto& attribute : call.attributes)
    if (attribute.name == name) return &attribute;
  for (const auto& constraint : call.constraints)
    if (constraint.name == name) return &constraint;
  return nullptr;
}

namespace {

const ProgramAttribute& requireAttribute(const ResolvedProgramCall& call, const char* name,
                                         ProgramAttribute::Kind kind) {
  const ProgramAttribute* attribute = callAttribute(call, name);
  if (attribute == nullptr || attribute->kind != kind)
    THROW_EXCEPTION(("Delegated call " + call.api + "/" + call.entry + " has no attribute " + name +
                     " of the expected kind: the op's mapping must constrain or project it")
                        .c_str());
  return *attribute;
}

}  // namespace

const std::vector<LongType>& callInts(const ResolvedProgramCall& call, const char* name) {
  return requireAttribute(call, name, ProgramAttribute::Kind::INTEGERS).integers;
}
const std::vector<double>& callReals(const ResolvedProgramCall& call, const char* name) {
  return requireAttribute(call, name, ProgramAttribute::Kind::REALS).reals;
}
const std::string& callText(const ResolvedProgramCall& call, const char* name) {
  return requireAttribute(call, name, ProgramAttribute::Kind::TEXT).text;
}

// decodeWindowPoolKind is declared at namespace scope -- onednnPrimitives.cpp /
// miopenPrimitives.cpp / aclPrimitives.cpp / acceleratePrimitives.cpp / cudnnPrimitives.cu all
// call it from their own translation units -- so its definition has external linkage (it once sat
// in an anonymous namespace and link-succeeded only where no other TU needed the symbol).
WindowPoolKind decodeWindowPoolKind(int excludePad, bool regionForwardOnly) {
  WindowPoolKind kind;
  kind.average = excludePad >= 0;
  kind.backward = !regionForwardOnly;
  return kind;
}

std::string decodeContractPresentation(const ResolvedProgramCall& call, ContractPresentationFold& fold) {
  const ProgramAttribute* presentation = callAttribute(call, "contract_presentation");
  const ProgramAttribute* extent = callAttribute(call, "extent");
  if (presentation == nullptr || presentation->integers.size() != 9 || extent == nullptr || extent->integers.empty())
    return "the call carries no contract_presentation region";
  const LongType* p = presentation->integers.data();
  fold.rank3 = extent->integers[0] != 1;
  fold.left = {p[0], p[1], p[2]};
  fold.right = {p[3], p[4], p[5]};
  fold.output = {p[6], p[7], p[8]};
  return "";
}

}  // namespace kernelspec
}  // namespace sd
