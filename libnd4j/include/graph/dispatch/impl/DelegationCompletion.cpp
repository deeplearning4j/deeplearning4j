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

#include <graph/dispatch/DelegationCompletion.h>

#include <graph/dispatch/ConstantSourceInput.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <graph/kernelspec/NormRegion.h>
#include <ops/declarable/helpers/cpu/SoftmaxNumerics.h>
#include <system/type_boilerplate.h>
#include <types/types.h>

#include <array>
#include <atomic>

namespace sd {
namespace kernelspec {

namespace {

struct CompletionEntry {
  const char* attribute;   // the ResolvedProgramCall attribute name this entry reacts to
  const char* value;       // TEXT value selecting this entry; nullptr matches on presence alone
  DelegationCompletionFn apply;
};

// ── completeConstantOutputs (any resolved call carrying "constant_outputs") ─
// Zero-fills every member-local output ordinal NormRegion::constantOutputs
// names (batchnorm_bp's dLdMean/dLdVariance, NormContract.h's own doc: "always
// the constant 0 -- native zeros them at the end -- they are scratch storage
// during the computation, never real gradients"): the region defines these
// outputs without any vendor call computing them, so DerivedDelegationHelper.cpp's
// uncoveredOutput accepts them as covered without the vendor writing them.
std::string completeConstantOutputs(const ResolvedProgramCall& call, const std::vector<NDArray*>& /*apiInputs*/,
                                    std::vector<NDArray*>& apiOutputs) {
  const NormRegion region = decodeNormRegion(call);
  if (!region.ok()) return region.reason;
  for (int ordinal : region.constantOutputs) {
    // A NORM/1 mapping binds every result in central order, so every ordinal
    // names one of this call's outputs.
    if (ordinal < 0 || static_cast<size_t>(ordinal) >= apiOutputs.size() || apiOutputs[static_cast<size_t>(ordinal)] == nullptr)
      return "constant output " + std::to_string(ordinal) + " is not one of the resolved call's outputs";
    apiOutputs[static_cast<size_t>(ordinal)]->nullify();
  }
  return "";
}

const std::array<CompletionEntry, 1>& registry() {
  static const std::array<CompletionEntry, 1> entries{{
      {"constant_outputs", nullptr, &completeConstantOutputs},
  }};
  return entries;
}

// callAttribute's lookup order: a projection, then a matched constraint.
const ProgramAttribute* findAttribute(const ResolvedProgramCall& call, const char* name) {
  for (const auto& attribute : call.attributes)
    if (attribute.name == name) return &attribute;
  for (const auto& constraint : call.constraints)
    if (constraint.name == name) return &constraint;
  return nullptr;
}

bool entryMatches(const CompletionEntry& entry, const ResolvedProgramCall& call) {
  const ProgramAttribute* attribute = findAttribute(call, entry.attribute);
  if (attribute == nullptr) return false;
  if (entry.value == nullptr) return true;  // presence-only match (constant_outputs)
  return attribute->kind == ProgramAttribute::Kind::TEXT && attribute->text == entry.value;
}

}  // namespace

std::string applyDelegationCompletions(const ResolvedProgramCall& call, const std::vector<NDArray*>& apiInputs,
                                       std::vector<NDArray*>& apiOutputs) {
  for (const auto& entry : registry()) {
    if (!entryMatches(entry, call)) continue;
    const std::string failure = entry.apply(call, apiInputs, apiOutputs);
    if (!failure.empty()) return failure;
  }
  return "";
}

}  // namespace kernelspec
}  // namespace sd
