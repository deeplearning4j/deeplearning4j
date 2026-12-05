/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#include <graph/kernelspec/EmissionIdentity.h>

#include <graph/kernelspec/CalibratedContraction.h>
#include <helpers/ContentDigest.h>

#include <algorithm>
#include <iterator>

namespace sd {
namespace kernelspec {

namespace {

// The v3 fields: NNAPI's mixCompilationDescriptor, moved verbatim in k11, each digest.mixValue / digest.mixString now
// an append of exactly the bytes it streamed (value / terminated).
void appendDescriptorFields(EmissionBytes& out, const SlotDescriptor& descriptor) {
  const auto values = [&](const auto& items) {
    out.value(std::size(items));
    for (const auto& value : items) out.value(value);
  };
  const auto operands = [&](const std::vector<SlotOperand>& items) {
    out.value(items.size());
    for (const auto& operand : items) {
      out.value(operand.role); out.value(operand.type); out.value(operand.quantFormat);
      // The storage view's live dtype (ADR-0141 "A storage-view operand"): an
      // INT16 operand over a HALF array and a plain INT16 operand read the same
      // bytes through different arrays, and a range whose retype placement
      // differs (a value held plain and read as a view, or the reverse) differs
      // only here. The artifact identity must tell them apart.
      out.value(operand.liveType);
      out.value(operand.order); out.value(operand.id);
      values(operand.shape); values(operand.strides);
      out.value(operand.valuesKnown); values(operand.values);
    }
  };
  out.value(descriptor.opHash); out.value(descriptor.legacyFamily); out.value(descriptor.legacyOpNum);
  out.terminated(descriptor.opName); out.terminated(descriptor.device.profileKey());
  out.terminated(descriptor.rejection); out.value(descriptor.opTraits);
  operands(descriptor.inputs); operands(descriptor.outputs);
  values(descriptor.iArgs); values(descriptor.tArgs); values(descriptor.bArgs); values(descriptor.dArgs);
  out.value(descriptor.sArgs.size());
  for (const auto& value : descriptor.sArgs) out.terminated(value);
  const auto& flags = descriptor.flags;
  out.value(flags.outputShapeDependsOnInputValues); out.value(flags.needsIntLongSync);
  out.value(flags.isCustomOp); out.value(flags.inPlaceFused); out.value(flags.inPlaceFusedInputIdx);
  out.value(flags.ltEpilogueType); out.value(flags.ltEpilogueBiasSourceIdx);
  out.value(flags.ltEpilogueResidualSourceIdx); out.value(flags.ltEpilogueMember);
  // The chain's full epilogue: two plans differing only in a clamp bound,
  // alpha or residual stage must not share a compiled artifact.
  const auto& e = flags.ltEpilogue;
  out.value(e.producer); out.value(e.bias); out.value(e.activation);
  out.value(e.residual); out.value(e.clampNan); out.value(e.alpha);
  out.value(e.hasBetaTerm); out.value(e.betaTerm); out.value(e.activationScale);
  out.value(e.activationAlpha); out.value(e.clampLow); out.value(e.clampHigh);
  out.value(e.clampLowCompare); out.value(e.clampHighCompare);
  out.value(e.numerics); out.value(e.activationNumerics); out.value(e.residualNumerics);
  out.value(e.pickHazards); out.value(e.pickNanWinner); out.value(e.pickTieWinner);
  // A record still waiting for MatmulEpilogueBinding.h's deferred completion
  // (EpiloguePlanRecord::activationPending) is a different compiled artifact
  // than one that completed with a different real dtype at a different slot.
  out.value(e.activationPending); out.value(e.activationPendingSlot);
  out.value(e.residualPendingSlot); out.value(e.residualPendingOperand);
  out.value(flags.structuralIArgCount); out.value(flags.isDynamicShape);
  const auto& chain = descriptor.fusedChain;
  out.value(chain.isFusedChainHead); out.value(chain.fusedChainLength); out.value(chain.isFusedChainTail);
  values(chain.fusedChainOpCodes); values(chain.fusedChainSlots); values(chain.fusedChainSecondaryInputSources);
  values(chain.fusedChainSecondaryPolicy); values(chain.fusedChainSecondaryConstant);
  out.value(chain.fusedChainHasClip); out.value(chain.fusedChainClipMin); out.value(chain.fusedChainClipMax);
}

// The v4 extension block (ruling 093fef56 R-4): what a program can depend on that v3 never stated.
//  - priorOutputInputs: the slot's last inputs are its outputs' current contents (an eager call binding an output the
//    op reads, matmulReadsPriorOutput), not ordinary operands.
//  - Per operand: the ARRAY_EMPTY flag, the keyed-value state, and the value bounds value-bounded storage reads.
//  - The optional-output mask (an elided output), the exact input view relations, and the caller-resolved row
//    (a transient row has no opHash of its own), by its identity name.
void appendDescriptorExtension(EmissionBytes& out, const SlotDescriptor& descriptor) {
  out.value(descriptor.flags.priorOutputInputs);
  const auto states = [&](const std::vector<SlotOperand>& items) {
    out.value(items.size());
    for (const SlotOperand& operand : items) {
      out.value(operand.flaggedEmpty); out.value(operand.valuesKeyed); out.value(operand.valuesPending);
      out.value(operand.keyedRangeKnown); out.value(operand.keyedMin); out.value(operand.keyedMax);
    }
  };
  states(descriptor.inputs);
  states(descriptor.outputs);
  out.value(descriptor.optionalOutputs.size());
  for (const uint8_t elided : descriptor.optionalOutputs) out.value(elided);
  out.value(descriptor.sameInputViews.size());
  for (const std::pair<int, int>& views : descriptor.sameInputViews) {
    out.value(views.first);
    out.value(views.second);
  }
  const bool resolved = descriptor.resolvedRow != nullptr;
  out.value(resolved);
  if (resolved) out.terminated(programIdentityName(descriptor.resolvedRow));
}

}  // namespace

void EmissionBytes::append(const void* data, size_t bytes) {
  bytes_.append(static_cast<const char*>(data), bytes);
}

void EmissionBytes::terminated(const std::string& text) {
  bytes_.append(text);
  bytes_.push_back(static_cast<char>(0xff));
}

void EmissionBytes::sized(const std::string& text) {
  value(text.size());
  bytes_.append(text);
}

void appendCompilationDescriptor(EmissionBytes& out, const SlotDescriptor& descriptor) {
  appendDescriptorFields(out, descriptor);
  appendDescriptorExtension(out, descriptor);
}

CompilationIdentity::CompilationIdentity(int startSlot, int endSlot) {
  bytes_.terminated(kCompilationIdentityPrefix);
  bytes_.value(startSlot);
  bytes_.value(endSlot);
}

void CompilationIdentity::add(const SlotDescriptor& compiled) {
  appendDescriptorFields(bytes_, compiled);
  const size_t begin = bytes_.size();
  appendDescriptorExtension(bytes_, compiled);
  extensions_.emplace_back(begin, bytes_.size());
}

std::string CompilationIdentity::hex() const {
  ContentDigest256 digest;
  digest.mix(bytes().data(), bytes().size());
  return digest.hex();
}

std::string CompilationIdentity::sha256() const { return sha256Hex(bytes().data(), bytes().size()); }

std::string CompilationIdentity::v3AuditHex() const {
  ContentDigest256 digest;
  digest.mixString(kCompilationIdentityV3Prefix);
  const std::string& all = bytes();
  size_t at = std::string(kCompilationIdentityPrefix).size() + 1;
  for (const std::pair<size_t, size_t>& extension : extensions_) {
    digest.mix(all.data() + at, extension.first - at);
    at = extension.second;
  }
  digest.mix(all.data() + at, all.size() - at);
  return digest.hex();
}

std::string bakedBeyondDeclaration(const graph::BakedExtentDeclaration& record,
                                   const graph::BakedExtentDeclaration& declared, const std::vector<int>& ranks) {
  if (declared.everyExtent) return std::string();
  if (record.everyExtent) return "the record bakes every extent and stride; the declaration does not";
  for (size_t row = 0; row < ranks.size(); ++row) {
    const size_t rank = static_cast<size_t>(std::max(ranks[row], 0));
    for (size_t axis = 0; axis < rank; ++axis) {
      if (record.bakes(row, axis) && !declared.bakes(row, axis))
        return "row " + std::to_string(row) + " axis " + std::to_string(axis) +
               ": the record bakes its extent, the declaration does not";
      if (record.bakesStride(row, axis) && !declared.bakesStride(row, axis))
        return "row " + std::to_string(row) + " axis " + std::to_string(axis) +
               ": the record bakes its stride, the declaration does not";
    }
  }
  return std::string();
}

}  // namespace kernelspec
}  // namespace sd
