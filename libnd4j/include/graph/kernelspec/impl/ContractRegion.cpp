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

#include <graph/kernelspec/ContractRegion.h>
#include <graph/kernelspec/ProgramCallAttributes.h>
#include <system/common.h>

#include <algorithm>
#include <string>

namespace sd {
namespace kernelspec {

ProgramApiMapping eagerContractMapping(const char* api, const char* entry, int revision, DataType storage,
                                       DataType compute, bool transposes,
                                       std::vector<ProgramAttributeMap> abiAttributes) {
  return eagerContractMapping(api, entry, revision, storage, storage, storage, compute, transposes,
                              std::move(abiAttributes));
}

ProgramApiMapping eagerContractMapping(const char* api, const char* entry, int revision, DataType left,
                                       DataType right, DataType result, DataType compute, bool transposes,
                                       std::vector<ProgramAttributeMap> abiAttributes) {
  const DataType storage = result;
  ProgramApiMapping mapping;
  mapping.semantic = "CONTRACT/1";
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.operands = {0, 1};
  mapping.results = {0};
  mapping.computeTypes = {compute};
  mapping.storageTypes = {storage};

  // dispatchContractSignature(d, 0, /*accumulatorResult=*/false) for a bare
  // TILED_DOT contraction over these boundaries.
  ContractSignature signature;
  signature.left = left;
  signature.right = right;
  signature.compute = signature.accumulator = compute;
  signature.result = result;
  signature.association = MatmulProgramKind::TILED_DOT;
  signature.rounding = ContractRounding::NATIVE_DOT;
  signature.narrowing = storage == compute ? ContractNarrowing::NONE : ContractNarrowing::STORAGE_ROUND;
  mapping.contracts = {signature};
  mapping.attributes = std::move(abiAttributes);

  const LongType stored = static_cast<LongType>(storage);
  const LongType plain = static_cast<LongType>(QuantFormat::NONE);
  mapping.constraints = {programInts("contraction_order", {static_cast<LongType>(MatmulProgramKind::TILED_DOT)}),
                         programInts("compute_type", {static_cast<LongType>(compute)}),
                         programInts("storage_type", {stored}),
                         programInts("input_storage_0", {static_cast<LongType>(left), plain}),
                         programInts("input_storage_1", {static_cast<LongType>(right), plain}),
                         programInts("output_storage_0", {stored})};
  if (!transposes) mapping.constraints.push_back(programInts("transpose", {0, 0}));

  const auto pass = [&](const std::string& name) { mapping.attributes.push_back({name, name, ProgramAttribute{}}); };
  for (const char* name : {"transpose", "parameters", "rounding", "axes", "extent", "contract_presentation",
                           "left_address", "output_address",
                           "right_address_0", "input_shape_0", "input_strides_0", "input_order_0", "input_shape_1",
                           "input_strides_1", "input_order_1", "output_shape_0", "output_strides_0",
                           "output_order_0"})
    pass(name);
  return mapping;
}

namespace {

bool familyBindsBias(EpilogueFamily family) {
  switch (family) {
    case EpilogueFamily::BIAS:
    case EpilogueFamily::BIAS_RELU:
    case EpilogueFamily::BIAS_GELU_SIGMOID:
    case EpilogueFamily::BIAS_SILU:
    case EpilogueFamily::BIAS_CLAMP:
    case EpilogueFamily::BIAS_LEAKY_RELU:
    case EpilogueFamily::BIAS_SIGMOID:
    case EpilogueFamily::BIAS_TANH:
    case EpilogueFamily::BIAS_ELU:
    case EpilogueFamily::BIAS_HARD_SWISH:
    case EpilogueFamily::BIAS_GELU_ERF:
    case EpilogueFamily::BIAS_GELU_TANH:
      return true;
    case EpilogueFamily::NONE:
    case EpilogueFamily::RELU:
    case EpilogueFamily::GELU_SIGMOID:
    case EpilogueFamily::SILU:
    case EpilogueFamily::CLAMP:
    case EpilogueFamily::LINEAR:
    case EpilogueFamily::LEAKY_RELU:
    case EpilogueFamily::SIGMOID:
    case EpilogueFamily::TANH:
    case EpilogueFamily::ELU:
    case EpilogueFamily::HARD_SWISH:
    case EpilogueFamily::GELU_ERF:
    case EpilogueFamily::GELU_TANH:
    case EpilogueFamily::RESIDUAL:
      return false;
  }
  return false;
}

}  // namespace

std::vector<ProgramApiMapping> eagerContractEpilogueMappings(const char* api, const char* entry, int revision,
                                                             DataType storage, DataType compute, bool transposes,
                                                             const std::vector<EpilogueFamily>& families,
                                                             std::vector<ProgramAttributeMap> abiAttributes) {
  std::vector<ProgramApiMapping> mappings;
  mappings.reserve(families.size());
  for (const EpilogueFamily family : families) {
    // NONE is the bare contraction (eagerContractMapping); RESIDUAL names a
    // chain whose only member is an operand the region never binds.
    if (family == EpilogueFamily::NONE || family == EpilogueFamily::RESIDUAL)
      THROW_EXCEPTION((std::string("eagerContractEpilogueMappings: ") + epilogueFamilyName(family) +
                       " is not a CONTRACT_EPILOGUE/1 family")
                          .c_str());
    ProgramApiMapping mapping = eagerContractMapping(api, entry, revision, storage, compute, transposes, abiAttributes);
    mapping.semantic = "CONTRACT_EPILOGUE/1";
    const bool bias = familyBindsBias(family);
    mapping.constraints.push_back(programInts("epilogue_family", {static_cast<LongType>(family)}));
    mapping.constraints.push_back(programInts("epilogue_bias", {bias ? 1 : 0}));
    if (bias) {
      mapping.operands = {0, 1, 2};
      mapping.constraints.push_back(programInts(
          "input_storage_2", {static_cast<LongType>(storage), static_cast<LongType>(QuantFormat::NONE)}));
      // The bias is the contraction's one epilogue parameter: the region states its address
      // (RowDispatch.cpp's parameter_address_<i>, the bias's digits on N) beside the other operands' own
      // left/right/output addresses, and the mapping passes it like them.
      for (const char* name : {"input_shape_2", "input_strides_2", "input_order_2", "parameter_address_0"})
        mapping.attributes.push_back({name, name, ProgramAttribute{}});
    }
    // epilogue_family/epilogue_bias reach decodeContractEpilogue as the call's
    // matched constraints (ResolvedProgramCall::constraints); unreadable, the
    // decode found no own epilogue and the bare contraction silently dropped
    // the region's bias/activation (regionEpilogueRejection now fails closed).
    for (const char* name : {"epilogue_linear", "epilogue_activation", "epilogue_parameters", "epilogue_numerics",
                             "epilogue_pick", "epilogue_residual"})
      mapping.attributes.push_back({name, name, ProgramAttribute{}});
    mappings.push_back(std::move(mapping));
  }
  return mappings;
}

std::vector<ProgramApiMapping> eagerContractEpilogueMappings(const char* api, const char* entry, int revision,
                                                             DataType storage, DataType compute, bool transposes,
                                                             const EpilogueConsumerProfile& profile,
                                                             std::vector<ProgramAttributeMap> abiAttributes) {
  if (std::find(profile.storage.begin(), profile.storage.end(), storage) == profile.storage.end()) return {};
  std::vector<EpilogueFamily> families;
  const auto add = [&](const EpilogueDescriptor& d) {
    const EpilogueFamily family = epilogueFamily(d);
    if (family != EpilogueFamily::NONE && family != EpilogueFamily::RESIDUAL &&
        std::find(families.begin(), families.end(), family) == families.end())
      families.push_back(family);
  };
  if (profile.bias) {
    EpilogueDescriptor biasOnly;
    biasOnly.bias = true;
    add(biasOnly);
  }
  for (int a = 1; a < kEpilogueActivationCount; ++a) {
    const auto activation = static_cast<EpilogueActivation>(a);
    if ((profile.activations & epilogueActivationBit(activation)) == 0) continue;
    EpilogueDescriptor d;
    d.activation = activation;
    add(d);
    if (profile.bias) {
      d.bias = true;
      add(d);
    }
  }
  if (profile.appliesAfterLinear) {
    EpilogueDescriptor linear;
    linear.alpha = 2.0;  // any non-identity linear part names LINEAR
    add(linear);
  }
  return eagerContractEpilogueMappings(api, entry, revision, storage, compute, transposes, families,
                                       std::move(abiAttributes));
}

bool decodeContractEpilogue(const ResolvedProgramCall& call, EpilogueDescriptor& d) {
  // Projections first, then the matched constraints (epilogue_family and
  // epilogue_bias are constraints): callAttribute's lookup order.
  const auto find = [&](const char* name) -> const ProgramAttribute* {
    for (const auto& attribute : call.attributes)
      if (attribute.name == name) return &attribute;
    for (const auto& constraint : call.constraints)
      if (constraint.name == name) return &constraint;
    return nullptr;
  };
  const ProgramAttribute* family = find("epilogue_family");
  if (family == nullptr) return false;
  const auto fail = [&](const char* name) {
    THROW_EXCEPTION(("Delegated call " + call.api + "/" + call.entry + " projects an incomplete epilogue: " + name)
                        .c_str());
  };
  const auto ints = [&](const char* name, size_t count) -> const std::vector<LongType>& {
    const ProgramAttribute* attribute = find(name);
    if (attribute == nullptr || attribute->kind != ProgramAttribute::Kind::INTEGERS ||
        attribute->integers.size() < count)
      fail(name);
    return attribute->integers;
  };
  const auto reals = [&](const char* name, size_t count) -> const std::vector<double>& {
    const ProgramAttribute* attribute = find(name);
    if (attribute == nullptr || attribute->kind != ProgramAttribute::Kind::REALS || attribute->reals.size() < count)
      fail(name);
    return attribute->reals;
  };
  if (family->kind != ProgramAttribute::Kind::INTEGERS || family->integers.empty()) fail("epilogue_family");

  d = EpilogueDescriptor{};
  const auto& linear = reals("epilogue_linear", 3);
  d.alpha = linear[0];
  d.hasBetaTerm = linear[1] != 0.0;
  d.betaTerm = linear[2];
  d.bias = ints("epilogue_bias", 1)[0] != 0;
  d.activation = static_cast<EpilogueActivation>(ints("epilogue_activation", 1)[0]);
  const auto& parameters = reals("epilogue_parameters", 6);
  d.activationScale = parameters[0];
  d.clampLow = parameters[1];
  d.clampHigh = parameters[2];
  d.activationAlpha = parameters[3];
  d.clampLowCompare = parameters[4];
  d.clampHighCompare = parameters[5];
  const auto& numerics = ints("epilogue_numerics", 2);
  d.numerics = static_cast<uint32_t>(numerics[0]);
  d.activationNumerics = static_cast<uint32_t>(numerics[1]);
  const auto& pick = ints("epilogue_pick", 4);
  d.activationPick.hazards = static_cast<FusionHazardMask>(pick[0]);
  d.activationPick.nanWinner = static_cast<int>(pick[1]);
  d.activationPick.tieWinner = static_cast<int>(pick[2]);
  d.clampNan = static_cast<EpilogueClampNaN>(pick[3]);
  const auto& residual = ints("epilogue_residual", 2);
  d.residual = static_cast<EpilogueResidual>(residual[0]);
  d.residualNumerics = static_cast<uint32_t>(residual[1]);
  // Present only on an eager GEMM's prior-output (beta * C) epilogue (epilogueProgramAttributes).
  if (const ProgramAttribute* prior = find("epilogue_prior")) {
    if (prior->kind != ProgramAttribute::Kind::REALS || prior->reals.size() < 2) fail("epilogue_prior");
    d.priorOutput = prior->reals[0] != 0.0;
    d.priorScale = prior->reals[1];
  }
  if (static_cast<LongType>(epilogueFamily(d)) != family->integers[0]) fail("epilogue_family (inconsistent)");
  return true;
}

// ── CONTRACT_LIST/1 ─────────────────────────────────────────────────────────────

const std::vector<const char*>& contractListAttributeReads() {
  static const std::vector<const char*> reads = {"transpose", "extent", "contract_list"};
  return reads;
}

ProgramApiMapping contractListMapping(const char* api, const char* entry, int revision, DataType storage,
                                      DataType compute) {
  ProgramApiMapping mapping;
  mapping.semantic = "CONTRACT_LIST/1";
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  // The pair count varies per call (ADR-0159 G6): every region operand/result binds once, in order.
  mapping.variadicOperands = true;
  mapping.variadicResults = true;
  mapping.computeTypes = {compute};
  mapping.storageTypes = {storage};

  // Every pair's tuple is eagerContractMapping's bare TILED_DOT contraction over `storage`.
  ContractSignature signature;
  signature.left = signature.right = signature.result = storage;
  signature.compute = signature.accumulator = compute;
  signature.association = MatmulProgramKind::TILED_DOT;
  signature.rounding = ContractRounding::NATIVE_DOT;
  signature.narrowing = storage == compute ? ContractNarrowing::NONE : ContractNarrowing::STORAGE_ROUND;
  mapping.contracts = {signature};

  mapping.constraints = {programInts("contraction_order", {static_cast<LongType>(MatmulProgramKind::TILED_DOT)}),
                         programInts("compute_type", {static_cast<LongType>(compute)}),
                         programInts("storage_type", {static_cast<LongType>(storage)})};
  for (const char* name : contractListAttributeReads()) mapping.attributes.push_back({name, name, ProgramAttribute{}});
  return mapping;
}

ContractListRegion decodeContractListRegion(const ResolvedProgramCall& call) {
  ContractListRegion region;
  const auto& list = callInts(call, "contract_list");
  const auto& extent = callInts(call, "extent");
  const auto& transpose = callInts(call, "transpose");
  if (list.size() != 3 || extent.size() != 4 || transpose.size() != 2) {
    region.reason = "the CONTRACT_LIST/1 call's contract_list / extent / transpose attributes are short";
    return region;
  }
  region.pairs = static_cast<int>(list[0]);
  region.alphaInput = static_cast<int>(list[1]);
  region.betaInput = static_cast<int>(list[2]);
  region.m = extent[1];
  region.k = extent[2];
  region.n = extent[3];
  region.transposeA = transpose[0] != 0;
  region.transposeB = transpose[1] != 0;
  if (region.pairs < 1 || extent[0] != region.pairs) {
    region.reason = "the CONTRACT_LIST/1 call states no pairs, or two different pair counts";
    return region;
  }
  if (region.alphaInput != 2 * region.pairs || region.betaInput != 2 * region.pairs + 1 ||
      call.inputs.size() != static_cast<size_t>(2 * region.pairs + 2) ||
      call.outputs.size() != static_cast<size_t>(region.pairs)) {
    region.reason = "the CONTRACT_LIST/1 call does not bind p left, p right, alpha, beta and p results";
    return region;
  }
  return region;
}

std::string contractListScalarsReason(NDArray* values, int pairs, const char* name) {
  if (values == nullptr) return std::string(name) + " is absent";
  if (values->isS()) return std::string(name) + " is not numeric";
  const LongType count = values->lengthOf();
  if (count != 0 && count != 1 && count != pairs)
    return std::string(name) + " must hold one value or one value per pair (" + std::to_string(pairs) + "), got " +
           std::to_string(count);
  return "";
}

double contractListScalar(NDArray* values, int pair, double defaultValue) {
  if (values == nullptr || values->lengthOf() == 0) return defaultValue;
  return values->e<double>(values->lengthOf() == 1 ? 0 : pair);
}

}  // namespace kernelspec
}  // namespace sd
