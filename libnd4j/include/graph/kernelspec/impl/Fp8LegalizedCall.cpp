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

// The FP8 carried-call derivation (Fp8LegalizedCall.h). The oracle itself, opFp8Legalization, lives with every
// other runtime oracle in dispatch/impl/RuntimeOracles.cpp so its replay shares their table.

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/Fp8LegalizedCall.h>
#include <graph/kernelspec/NativeTypePolicy.h>
#include <graph/kernelspec/RuntimeOracles.h>
#include <ops/declarable/LegalizedOutputAdmission.h>

#include <algorithm>

namespace sd {
namespace kernelspec {

namespace {

bool singleMode(uint8_t modes) { return modes != 0 && (modes & static_cast<uint8_t>(modes - 1)) == 0; }

const char* modeName(uint8_t mode) {
  switch (mode) {
    case kFp8ModeNone: return "NONE";
    case kFp8ModeStorageCopy: return "STORAGE_COPY";
    case kFp8ModeWidenCompute: return "WIDEN_COMPUTE";
    case kFp8ModeAccumulator: return "ACCUMULATOR";
    default: return "a per-call policy";
  }
}

bool carriesOperands(uint8_t mode) { return mode == kFp8ModeWidenCompute || mode == kFp8ModeAccumulator; }

bool sameStatement(const KernelTypeSignature& a, const KernelTypeSignature& b) {
  return a.inputs == b.inputs && a.output == b.output && a.outputRule == b.outputRule &&
         a.sameInputTypes == b.sameInputTypes;
}

// What native declares about `row`'s FP8 call (inputTypes) -> outputType. A LEGACY row is its (family, opNum)
// wrapper's own descriptor (legacyFp8CallFacts); any other row is the op registered under its name, asked for the
// FP8 positions alone, and for their compute type only when `resolveCompute`. VALUE positions are read at no
// B-arguments: the rows this derivation serves bind none, so a layout OpDescriptor::setValueInputFn shifts with
// B-arguments (the recurrent layers') is read at none, and one that ignores them (mergeavg, merge_avg.cpp:57-71) reads
// the same either way.
OpFp8CallFacts callFactsOf(const KernelSpec& row, DataType outputType, const std::vector<DataType>& inputTypes,
                           bool resolveCompute) {
  if (row.identity == KernelIdentityKind::LEGACY)
    return legacyFp8CallFacts(row.legacyFamily, row.legacyOpNum, outputType, inputTypes);
  OpFp8CallFacts facts;
  facts.legalization = opFp8Legalization(row.name);
  if (!facts.legalization.found) return facts;
  for (size_t i = 0; i < inputTypes.size() && i < 32; ++i)
    if (isFp8StorageType(inputTypes[i]) && opIsValueInput(row.name, static_cast<int>(i), {}))
      facts.valueInputs |= 1u << i;
  if (resolveCompute && facts.valueInputs != 0)
    facts.valueCompute = opValueInputComputeType(row.name, outputType, inputTypes, {});
  return facts;
}

bool isValuePosition(const OpFp8CallFacts& facts, size_t index) {
  return index < 32 && (facts.valueInputs & (1u << index)) != 0;
}

}  // namespace

bool isFp8StorageType(DataType type) { return type == DataType::FLOAT8 || type == DataType::FLOAT8_E5M2; }

uint8_t slotFp8CallMode(const SlotDescriptor& slot) {
  std::vector<DataType> inputTypes;
  std::vector<DataType> outputTypes;
  bool holdsFp8 = false;
  for (const SlotOperand& input : slot.inputs) {
    inputTypes.push_back(operandLiveType(input));
    holdsFp8 = holdsFp8 || isFp8StorageType(inputTypes.back());
  }
  for (const SlotOperand& output : slot.outputs) {
    outputTypes.push_back(operandLiveType(output));
    holdsFp8 = holdsFp8 || isFp8StorageType(outputTypes.back());
  }
  if (!holdsFp8 || slot.opHash == 0) return 0;
  return opFp8CallMode(slot.opHash, inputTypes, outputTypes, slot.iArgs, slot.tArgs, slot.bArgs);
}

bool fp8CarriedTuple(const KernelSpec& row, const std::vector<DataType>& inputTypes, DataType outputType,
                     uint8_t callMode, std::vector<DataType>& carriedInputs, DataType& carriedOutput,
                     std::string& reason) {
  std::vector<DataType> outputs;
  const bool carried = fp8CarriedTuple(row, inputTypes, {outputType}, callMode, {}, carriedInputs, outputs, reason);
  carriedOutput = outputs.front();
  return carried;
}

bool fp8CarriedTuple(const KernelSpec& row, const std::vector<DataType>& inputTypes,
                     const std::vector<DataType>& outputTypes, uint8_t callMode, const std::vector<uint8_t>& bArgs,
                     std::vector<DataType>& carriedInputs, std::vector<DataType>& carriedOutputs, std::string& reason) {
  const std::string& opName = row.name;
  carriedInputs = inputTypes;
  carriedOutputs = outputTypes;
  reason.clear();
  if (outputTypes.empty() ||
      (!std::any_of(outputTypes.begin(), outputTypes.end(), isFp8StorageType) &&
       !std::any_of(inputTypes.begin(), inputTypes.end(), isFp8StorageType)))
    return false;

  const bool legacy = row.identity == KernelIdentityKind::LEGACY;
  const OpFp8CallFacts call = legacy ? legacyFp8CallFacts(row.legacyFamily, row.legacyOpNum, outputTypes.front(),
                                                        inputTypes)
                                     : OpFp8CallFacts{opFp8Legalization(row.name)};
  const OpFp8LegalizationFacts& facts = call.legalization;
  if (!facts.found) {
    reason = (row.identity == KernelIdentityKind::LEGACY ? "no legacy wrapper runs " : "no declarable op ") + opName +
             " states how native runs an FP8 call";
    return false;
  }
  if (facts.namesFp8Type) {
    reason = opName + " names an FP8 type itself (its own FP8 kernel), so its own signatures state its FP8 tuples";
    return false;
  }
  uint8_t mode = facts.possibleModes;
  if (!singleMode(facts.possibleModes)) {
    // A per-call policy: the mode its policy picked for the native call being admitted, from that call's own dtypes
    // and arguments (slotFp8CallMode).
    if (callMode == 0) {
      reason = opName + " picks its FP8 legalization per call, and this admission holds no native call to ask";
      return false;
    }
    if (!singleMode(callMode) || (facts.possibleModes & callMode) == 0)
      THROW_EXCEPTION(("FP8 legalization: op " + opName + " was admitted with call mode " + modeName(callMode) +
                       ", which is not one of the modes it declares possible")
                          .c_str());
    mode = callMode;
  }
  if (mode == kFp8ModeStorageCopy) {
    reason = opName + " moves FP8 bytes as a UINT8 view (STORAGE_COPY); it computes on no FP8 value";
    return false;
  }
  const bool carries = carriesOperands(mode);
  std::vector<uint8_t> valuePositions(inputTypes.size());
  DataType valueJoin = DataType::UNKNOWN;
  bool hasValues = false;
  for (size_t i = 0; i < inputTypes.size(); ++i) {
    if (!(legacy ? isValuePosition(call, i) : opIsValueInput(row.name, static_cast<int>(i), bArgs))) continue;
    valuePositions[i] = 1;
    hasValues = true;
    const DataType type = inputTypes[i];
    if (DataTypeUtils::isR(type) && !isFp8StorageType(type))
      valueJoin = valueJoin == DataType::UNKNOWN ? type : DataTypeUtils::resultType(valueJoin, type);
  }
  const auto nativeMode = mode == kFp8ModeAccumulator ? ops::Fp8Legalization::ACCUMULATOR
                                                     : ops::Fp8Legalization::WIDEN_COMPUTE;
  const DataType carrier = ops::fp8LegalizedComputeType(nativeMode, valueJoin, inputTypes);
  // The FP8 guard runs before VALUE typing. It carries only non-VALUE FP8
  // operands, and stages each output from the original, not rewritten, inputs.
  for (size_t i = 0; i < inputTypes.size(); ++i) {
    if (valuePositions[i] || !isFp8StorageType(inputTypes[i])) continue;
    if (!carries) {
      reason = opName + " declares FP8 legalization " + modeName(mode) + " and names no FP8 type: native has no FP8 " +
               "kernel for input " + std::to_string(i);
      return false;
    }
    carriedInputs[i] = carrier;
  }
  for (size_t k = 0; k < outputTypes.size(); ++k) {
    if (carries) {
      carriedOutputs[k] = ops::fp8LegalizedOutputType(outputTypes[k], carrier, inputTypes);
    } else if (isFp8StorageType(outputTypes[k])) {
      reason = opName + " declares FP8 legalization " + modeName(mode) +
               " and names no FP8 type: native has no FP8 kernel for its output";
      return false;
    }
  }
  if (!hasValues) return true;
  const DataType output = carriedOutputs.front();
  const DataType valueType = legacy ? legacyFp8CallFacts(row.legacyFamily, row.legacyOpNum, output, carriedInputs).valueCompute
                                    : opValueInputComputeType(row.name, output, carriedInputs, bArgs);
  for (size_t i = 0; i < inputTypes.size(); ++i) {
    if (!valuePositions[i]) continue;
    if (valueType == DataType::UNKNOWN || isFp8StorageType(valueType)) {
      if (!isFp8StorageType(inputTypes[i])) continue;
      reason = opName + " converts VALUE input " + std::to_string(i) + " to " +
               DataTypeUtils::asString(valueType) + ", no carrier";
      return false;
    }
    carriedInputs[i] = valueType;
  }
  // ValueInputDtypeGuard stages any additional narrower floating output,
  // but cannot restage an output the FP8 guard already owns.
  if (DataTypeUtils::isR(valueType))
    for (size_t k = 0; k < outputTypes.size(); ++k) {
      const DataType type = outputTypes[k];
      if (carriedOutputs[k] == type && DataTypeUtils::isR(type) &&
          DataTypeUtils::resultType(type, valueType) == valueType)
        carriedOutputs[k] = valueType;
    }
  return true;
}

bool fp8CarriedOutput(const KernelExprInvocation& invocation) {
  return !invocation.fp8BodyOutputs.empty() && invocation.fp8BodyOutputs != invocation.outputs;
}

std::vector<KernelTypeSignature> nativeLegalizedContractSignatures(const KernelSpec* row) {
  std::vector<KernelTypeSignature> derived;
  if (row == nullptr || row->signatures.empty()) return derived;
  const uint32_t effective = effectiveKernelSpecDtypes(row) & static_cast<uint32_t>(KDT_ALL_TYPES);
  const uint32_t fp8Bits = effective & static_cast<uint32_t>(KDT_FP8_TYPES);

  // Every own signature over the FP8 storage types at the positions native's legalization carries to FLOAT32:
  // every FLOAT32 position under WIDEN_COMPUTE / ACCUMULATOR, a FLOAT32 VALUE position under any fixed mode. Read
  // from native's legalization only, never from the swept dtype mask: a dtype no legalization carries and no own
  // signature states stays undeclared, so the census that compares the contract with the sweep stays a comparison.
  // Every position probed as FP8 storage, so the VALUE layout is read at every position a signature has.
  size_t arity = 0;
  for (const KernelTypeSignature& signature : row->signatures) arity = std::max(arity, signature.inputs.size());
  const OpFp8CallFacts call = fp8Bits != 0
                                  ? callFactsOf(*row, DataType::FLOAT32, std::vector<DataType>(arity, DataType::FLOAT8),
                                                false)
                                  : OpFp8CallFacts();
  const OpFp8LegalizationFacts& facts = call.legalization;
  if (fp8Bits != 0 && facts.found && !facts.namesFp8Type &&
      (singleMode(facts.possibleModes) || (facts.possibleModes & kFp8ModeNone) == 0)) {
    const uint8_t modes = facts.possibleModes;
    const bool hasStorageCopy = (modes & kFp8ModeStorageCopy) != 0;
    const bool hasCarry = (modes & (kFp8ModeWidenCompute | kFp8ModeAccumulator)) != 0;
    const bool carries = hasCarry || hasStorageCopy;
    const uint32_t dataMask = hasStorageCopy
                                  ? (static_cast<uint32_t>(KDT_U8) | static_cast<uint32_t>(KDT_F32))
                                  : static_cast<uint32_t>(KDT_F32);
    for (const KernelTypeSignature& signature : row->signatures) {
      // A per-type signature whose input 0 and output are pinned to the same single bit
      // (convertedOperandSignature(KDT_F32), convertedGradientSignature(KDT_F32): biasadd, reduce_*_bp)
      // must expand one FP8 signature per bit in fp8Bits so output stays pinned to input 0's concrete
      // FP8 type (F8 -> F8, F8_E5M2 -> F8_E5M2) instead of collapsing both into a 2-bit ANY_IN_MASK.
      const bool pinnedSingletonOutput =
          carries && signature.outputRule != KernelOutputRule::SAME_AS_INPUT0 && !signature.inputs.empty() &&
          signature.output != 0 && (signature.output & (signature.output - 1)) == 0 &&
          (signature.output & dataMask) != 0 && signature.inputs[0] == signature.output;
      std::vector<uint32_t> targetMasks;
      if (pinnedSingletonOutput) {
        if ((fp8Bits & static_cast<uint32_t>(KDT_F8)) != 0) targetMasks.push_back(static_cast<uint32_t>(KDT_F8));
        if ((fp8Bits & static_cast<uint32_t>(KDT_F8_E5M2)) != 0)
          targetMasks.push_back(static_cast<uint32_t>(KDT_F8_E5M2));
      } else {
        targetMasks.push_back(fp8Bits);
      }
      for (const uint32_t targetMask : targetMasks) {
        KernelTypeSignature legalized = signature;
        bool carriesAny = false;
        for (size_t i = 0; i < signature.inputs.size(); ++i) {
          if ((signature.inputs[i] & dataMask) == 0) continue;
          if (!carries && !isValuePosition(call, i)) continue;
          legalized.inputs[i] = (pinnedSingletonOutput && i == 0) ? targetMask : fp8Bits;
          carriesAny = true;
        }
        const bool carriesOutput = carries && signature.outputRule != KernelOutputRule::SAME_AS_INPUT0 &&
                                   (signature.output & dataMask) != 0;
        if (!carriesAny && !carriesOutput) continue;
        if (signature.outputRule == KernelOutputRule::SAME_AS_INPUT0) {
          // Output 0 is input 0's type. A legalization that stores no FP8 output keeps the output the signature
          // states for input 0's carrier.
          if (!carries && !legalized.inputs.empty() && legalized.inputs[0] == fp8Bits) {
            legalized.outputRule = KernelOutputRule::ANY_IN_MASK;
            legalized.output = signature.inputs[0];
          }
        } else if (carriesOutput) {
          // A zero-input row (e.g. tri) keys its variants on output 0's dtype alone, so its
          // FP8-legalized signature must carry only fp8Bits (never keep F16/BF16/F64 from the
          // original floating signature, which would overlap on non-F32 float outputs).
          legalized.output = pinnedSingletonOutput
                                 ? targetMask
                                 : (signature.inputs.empty() ? fp8Bits
                                                             : ((signature.output & ~dataMask) | fp8Bits));
        }
        if (hasStorageCopy && !hasCarry) {
          legalized.note =
              "native FP8 legalization STORAGE_COPY: FP8 storage moves bit for bit through its UINT8 byte view";
        } else if (hasStorageCopy && hasCarry) {
          legalized.note =
              "native FP8 legalization STORAGE_COPY/WIDEN_COMPUTE: same-dtype FP8 storage moves bit for bit through "
              "UINT8 and mixed calls carry FP8 storage through FLOAT32";
        } else {
          legalized.note = std::string("native FP8 legalization ") + modeName(modes) +
                           ": FP8 storage converts exactly to its carrier at the read" +
                           (carries ? " and each FP8 output rounds into FP8 once at the store" : "");
        }
        bool repeated = false;
        for (const KernelTypeSignature& held : derived) repeated = repeated || sameStatement(held, legalized);
        if (!repeated) derived.push_back(legalized);
      }
    }
  }
  return derived;
}

}  // namespace kernelspec
}  // namespace sd
