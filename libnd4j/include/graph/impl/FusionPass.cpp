/* ******************************************************************************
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
// @author Adam Gibson
//

#include <graph/FusionPass.h>
#include <array/ArrayOptions.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/DspDiagnostics.h>
#include <graph/LegacyOpTypeCodes.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/DeclarableOp.h>
#include <ops/declarable/OpDescriptor.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>

#include <ops/declarable/helpers/fusedElementwiseChain.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/EpilogueContracts.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/dispatch/MatmulContractSlot.h>
#include <graph/dispatch/MatmulGemmFlagsSlot.h>
#include <graph/kernelspec/MatmulEpilogueBinding.h>
#include <array/DataTypeUtils.h>

#include <climits>
#include <cmath>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <cctype>
#include <cstring>

namespace sd {
namespace graph {

// Op classification is driven by each resolved op's OpDescriptor traits.

/**
 * Get the op name for a given op hash by looking it up in the OpRegistrator.
 */
static std::string getOpName(sd::LongType opHash) {
    auto op = sd::ops::OpRegistrator::getInstance().getOperation(opHash);
    if (op != nullptr) {
        std::string name = *op->getOpName();
        std::transform(name.begin(), name.end(), name.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return name;
    }
    return "";
}

/**
 * Case-insensitive op-name check without allocating a lowercase std::string copy.
 */
static bool opNameEquals(const NativeSlot& slot, const char* lowerTarget) {
    if (!slot.ident.opName.empty()) {
        const std::string& s = slot.ident.opName;
        size_t i = 0;
        for (; i < s.size() && lowerTarget[i] != '\0'; ++i) {
            if (static_cast<char>(std::tolower(static_cast<unsigned char>(s[i]))) != lowerTarget[i]) {
                return false;
            }
        }
        return i == s.size() && lowerTarget[i] == '\0';
    }
    return getOpName(slot.ident.opHash) == lowerTarget;
}

/**
 * Query traits from a slot's resolved op descriptor.
 */
static bool slotHasTrait(const NativeSlot& slot, uint64_t trait) {
    if (slot.ident.op && slot.ident.op->getOpDescriptor()) {
        return slot.ident.op->getOpDescriptor()->hasAnyTrait(trait);
    }
    return false;
}

// MATMUL describes semantics, not an MmulHelper/cuBLASLt operand ABI.
// Packed/checkpoint linear ops also have the trait but cannot consume a sunk
// activation cast (it changes weight rounding) or a fused epilogue offer. The
// admission is the row's own ABI (kernelspec::isDenseGemmRow: one dense
// two-operand GEMM with the ordinary transpose/alpha/beta arguments) plus the
// central argument gate: SERIAL_FMA fixes a serial K order no vendor GEMM --
// and so no vendor epilogue consumer -- reproduces. A nonzero beta is the
// consumer's own linear part (EpilogueDescriptor::withLinear), not a decline.
static bool isDenseMmulSlot(const NativeSlot& slot) {
    return kernelspec::isDenseGemmRow(kernelspec::metaOpRow(slot)) &&
           slot.wiring.numInputs == 2 && slot.wiring.numOutputs == 1 &&
           kernelspec::matmulArgumentsReason(slot.args,
                                             kernelspec::MatmulLaneCapabilities::EVALUATES_EPILOGUE).empty();
}

// Explicit representability relation, not dtype enum ordering or a float category
// test: HALF and BFLOAT16 cannot represent every value of each other.
static bool isLosslessFloatWidening(DataType source, DataType target) {
    return ((source == HALF || source == BFLOAT16) &&
            (target == FLOAT32 || target == DOUBLE)) ||
           (source == FLOAT32 && target == DOUBLE);
}

// Read only retained shape metadata or the cast's declared target. Never inspect
// saved NDArray pointers: warmup arrays may already have been retired. External
// input dtypes are not part of detectFusions' ABI and must remain UNKNOWN.
static DataType retainedOutputType(const NativeSlot& slot, int output) {
    if (slotHasTrait(slot, sd::ops::OP_TRAIT_CAST) &&
        slot.wiring.numOutputs == 1 && slot.args.numIArgs > 0) {
        return static_cast<DataType>(slot.args.iArgs[0]);
    }
    if (slot.shapeCacheValid() &&
        output < static_cast<int>(slot.shapeCache.cachedOutputShapes.size()) &&
        slot.shapeCache.cachedOutputShapes[output] != nullptr) {
        return ArrayOptions::dataType(slot.shapeCache.cachedOutputShapes[output]);
    }
    if (output < static_cast<int>(slot.shapeCache.staticOutputShapeInfos.size()) &&
        !slot.shapeCache.staticOutputShapeInfos[output].empty()) {
        return ArrayOptions::dataType(slot.shapeCache.staticOutputShapeInfos[output].data());
    }
    return DataType::UNKNOWN;
}

// The activation a chain member computes for this invocation, classified
// from its row's own body with its scalars and tArg-bound inputs held in the
// chain's storage type (kernelspec::classifyActivationRow), never an op name.
static kernelspec::EpilogueDescriptor epilogueMemberActivation(const NativeSlot& slot, DataType storage) {
    return kernelspec::classifyActivationRow(kernelspec::metaOpRow(slot), slot.args.tArgs, slot.args.numTArgs,
                                             storage);
}

// Whether an activation member's row binds one of its tArgs as a TENSOR input
// held in the element storage type (LeakyReLU's alpha, CLAMP's bounds --
// kernelspec::kernelExprTArgInputCount, the same gate EpilogueContracts.cpp's
// storage-aware classifyActivationRow overload uses internally). Such a row's
// bound values round to the producer's real output dtype
// (KernelExprEmitter.h's roundToStorage), so it can never classify with
// storage == UNKNOWN; a row with no tArg-bound tensor inputs (RELU, SIGMOID,
// TANH, ...) always classifies without the real dtype and is never deferred.
static bool activationNeedsRealStorage(const NativeSlot& slot) {
    return kernelspec::kernelExprTArgInputCount(kernelspec::metaOpRow(slot), 1, slot.args.numTArgs) > 0;
}

// The operand of a two-input chain member that is not the chain value
// `chainOutput`, in the raw inputSourceIndices encoding (INT_MIN: none).
static int epilogueMemberOperand(const NativeSlot& slot, int chainOutput) {
    if (slot.wiring.numInputs != 2) return INT_MIN;
    const int a = slot.wiring.inputSourceIndices[0];
    const int b = slot.wiring.inputSourceIndices[1];
    if (a == chainOutput && b != chainOutput) return b;
    if (b == chainOutput && a != chainOutput) return a;
    return INT_MIN;
}

// Resolves a detected producer epilogue chain to the central
// EpilogueDescriptor its first `inPlaceMembers` members compute (ADR-0141 §4,
// epilogue and fusion admission). The chain is the producer followed by
// members with the roles detection recorded (FusionCandidate::epilogueRoles):
// [bias add] [residual add] [activation] [residual add]. Returns how many
// leading members the descriptor carries (0: no offer -- the chain stays the
// plain in-place chain enableChainInPlace installs, which is correct unfused
// execution, not a fallback); a member that cannot be described (an
// activation whose body is no vendor activation) ends the offered prefix,
// and it and every member after it execute as their own in-place ops.
// biasSourceIdx / residualSourceIdx are the operands in the raw
// inputSourceIndices encoding (INT_MIN without that member).
//
// Everything here is row-derived: the adds are rows whose body is exactly
// INPUT(0) + INPUT(1) (kernelspec::isBiasAddRow), the activation is its row's
// own body classified with this invocation's scalars and bound inputs. No
// backend admission happens here: the full descriptor travels on the slots
// (NativeSlot::flags.ltEpilogue, EpiloguePlanRecord) and is offered at
// execution (kernelspec/MatmulEpilogueBinding.h); each vendor consumer admits
// the prefix it reproduces against its own EpilogueConsumerProfile.
static int resolveProducerEpilogue(const NativeSlot* slots, int numSlots, const FusionCandidate& fusion,
                                   int inPlaceMembers, kernelspec::EpilogueDescriptor& offered,
                                   int& biasSourceIdx, int& residualSourceIdx,
                                   int& pendingActivationSlot, int& pendingResidualSlot,
                                   int& pendingResidualOperand) {
    biasSourceIdx = INT_MIN;
    residualSourceIdx = INT_MIN;
    pendingActivationSlot = -1;
    pendingResidualSlot = -1;
    pendingResidualOperand = INT_MIN;
    offered = kernelspec::EpilogueDescriptor();
    const std::vector<int>& chain = fusion.slotIndices;
    if (chain.size() < 2 || fusion.epilogueRoles.size() + 1 != chain.size()) return 0;
    const int producerIdx = chain[0];
    if (producerIdx < 0 || producerIdx >= numSlots) return 0;
    const DataType storage = retainedOutputType(slots[producerIdx], 0);

    kernelspec::EpilogueDescriptor d;
    int described = 0;
    int chainOutput = slots[producerIdx].wiring.outputSlotIndices[0];
    for (int m = 1; m <= inPlaceMembers && static_cast<size_t>(m) < chain.size(); ++m) {
        const int idx = chain[m];
        if (idx < 0 || idx >= numSlots) break;
        const NativeSlot& member = slots[idx];
        const auto role = static_cast<kernelspec::EpilogueMember>(fusion.epilogueRoles[m - 1]);
        bool ok = false;
        switch (role) {
            case kernelspec::EpilogueMember::BIAS: {
                const int operand = epilogueMemberOperand(member, chainOutput);
                // Each add is a separate op: it reads the value stored to the
                // output type.
                if (m == 1 && operand != INT_MIN && operand < 0) {
                    d.bias = true;
                    d.numerics |= kernelspec::EPILOGUE_PRODUCT_STORED;
                    biasSourceIdx = operand;
                    ok = true;
                }
                break;
            }
            case kernelspec::EpilogueMember::RESIDUAL: {
                const int operand = epilogueMemberOperand(member, chainOutput);
                if (operand != INT_MIN && d.residual == kernelspec::EpilogueResidual::NONE) {
                    d.residual = d.activation == kernelspec::EpilogueActivation::NONE
                                     ? kernelspec::EpilogueResidual::BEFORE_ACTIVATION
                                     : kernelspec::EpilogueResidual::AFTER_ACTIVATION;
                    d.residualNumerics = kernelspec::EPILOGUE_PRODUCT_STORED;
                    residualSourceIdx = operand;
                    ok = true;
                }
                break;
            }
            case kernelspec::EpilogueMember::ACTIVATION: {
                const kernelspec::EpilogueDescriptor a = epilogueMemberActivation(member, storage);
                if (a.recognised() && a.activation != kernelspec::EpilogueActivation::NONE &&
                    d.activation == kernelspec::EpilogueActivation::NONE) {
                    d.activation = a.activation;
                    d.activationScale = a.activationScale;
                    d.activationAlpha = a.activationAlpha;
                    d.clampLow = a.clampLow;
                    d.clampHigh = a.clampHigh;
                    d.clampLowCompare = a.clampLowCompare;
                    d.clampHighCompare = a.clampHighCompare;
                    d.clampNan = a.clampNan;
                    d.activationNumerics = a.activationNumerics;
                    d.activationPick = a.activationPick;
                    ok = true;
                } else if (storage == DataType::UNKNOWN && activationNeedsRealStorage(member)) {
                    // The row IS a vendor-recognisable activation (it reached this
                    // switch because FusionPass::extendEpilogueChain already matched
                    // its OP_TRAIT_ACTIVATION trait or an elementwise-recognised body);
                    // it only declined because its tArg-bound tensor inputs (LeakyReLU's
                    // alpha, CLAMP's bounds) round to the producer's real output dtype
                    // (KernelExprEmitter.h's roundToStorage), which detectFusions cannot
                    // know before the producer's first execution (storage is always
                    // UNKNOWN here: retainedOutputType reads a shapeCache no slot has
                    // populated yet on this path). Keep the already-described prefix
                    // (bias [+ a residual before this position]) exactly as today, and
                    // remember this member so MatmulEpilogueBinding.h's first real offer
                    // -- where the producer's actual output NDArray exists -- can finish
                    // classification once and cache it back onto every slot of the chain.
                    // When the activation is the chain's first member (xw_plus_b or a
                    // convolution followed directly by it, described == 0) the producer
                    // carries the pending record with family ordinal 0 (applyFusions).
                    pendingActivationSlot = idx;
                    const int activationOutput = member.wiring.numOutputs > 0 ? member.wiring.outputSlotIndices[0]
                                                                              : INT_MIN;
                    if (static_cast<size_t>(m) < fusion.epilogueRoles.size() &&
                        static_cast<size_t>(m) + 1 < chain.size() &&
                        static_cast<kernelspec::EpilogueMember>(fusion.epilogueRoles[m]) ==
                            kernelspec::EpilogueMember::RESIDUAL) {
                        const int residualIdx = chain[static_cast<size_t>(m) + 1];
                        if (residualIdx >= 0 && residualIdx < numSlots && activationOutput != INT_MIN) {
                            const int residualOperand = epilogueMemberOperand(slots[residualIdx], activationOutput);
                            if (residualOperand != INT_MIN) {
                                pendingResidualSlot = residualIdx;
                                pendingResidualOperand = residualOperand;
                            }
                        }
                    }
                    DSP_DIAG(FUSION,
                             "producer epilogue [%d]: activation slot %d deferred (storage unknown at detection): "
                             "%s%s",
                             producerIdx, idx, a.reason.c_str(),
                             pendingResidualSlot >= 0 ? "; trailing residual slot also deferred" : "");
                } else {
                    DSP_DIAG(FUSION, "producer epilogue [%d]: activation slot %d not offered: %s", producerIdx, idx,
                             a.reason.c_str());
                }
                break;
            }
        }
        if (!ok) break;
        ++described;
        chainOutput = member.wiring.outputSlotIndices[0];
    }
    // The positions detection recorded must be the central chain order.
    // A deferred activation completes on top of exactly this prefix, so it is
    // dropped together with a prefix that is not offered.
    const auto declineAll = [&]() {
        pendingActivationSlot = -1;
        pendingResidualSlot = -1;
        pendingResidualOperand = INT_MIN;
        return 0;
    };
    const std::vector<kernelspec::EpilogueMember> order = kernelspec::epilogueChainOrder(d);
    if (static_cast<int>(order.size()) != described) return declineAll();
    for (int m = 0; m < described; ++m) {
        if (static_cast<int>(order[static_cast<size_t>(m)]) != fusion.epilogueRoles[static_cast<size_t>(m)])
            return declineAll();
    }
    // An empty prefix offers nothing now; a pending first-member activation
    // still travels to the caller.
    if (described == 0) return 0;
    DSP_DIAG(FUSION, "producer epilogue [%d]: %s (output %s, %d of %d members)", producerIdx,
             kernelspec::epilogueDescriptorText(d).c_str(), DataTypeUtils::asString(storage).c_str(), described,
             static_cast<int>(chain.size()) - 1);
    offered = d;
    return described;
}

// Shape info of a slot's output from retained shape metadata only (nullptr: none retained yet).
static const LongType* retainedOutputShapeInfo(const NativeSlot& slot, int output) {
    if (slot.shapeCacheValid() &&
        output < static_cast<int>(slot.shapeCache.cachedOutputShapes.size()) &&
        slot.shapeCache.cachedOutputShapes[output] != nullptr) {
        return slot.shapeCache.cachedOutputShapes[output];
    }
    if (output < static_cast<int>(slot.shapeCache.staticOutputShapeInfos.size()) &&
        !slot.shapeCache.staticOutputShapeInfos[output].empty()) {
        return slot.shapeCache.staticOutputShapeInfos[output].data();
    }
    return nullptr;
}

// Rank of a slot's output from retained shape metadata only (-1 unknown).
static int retainedOutputRank(const NativeSlot& slot, int output) {
    const LongType* info = retainedOutputShapeInfo(slot, output);
    return info != nullptr ? static_cast<int>(shape::rank(info)) : -1;
}

// Fast O(1) lookup tables built once per detectFusions() call to eliminate O(N^2) slot scans.
struct FusionGraphIndex {
    std::vector<std::pair<int, int>> producerOfOutput;  // outputSlotIdx -> {slotIdx, outputOrdinal}
    std::vector<std::vector<int>> consumersOfOutput;    // outputSlotIdx -> sorted ascending consumer slot indices
};

static FusionGraphIndex buildFusionGraphIndex(const NativeSlot* slots, int numSlots) {
    FusionGraphIndex idx;
    int maxOutSlot = -1;
    for (int s = 0; s < numSlots; ++s) {
        const auto& w = slots[s].wiring;
        if (w.outputSlotIndices != nullptr) {
            for (int o = 0; o < w.numOutputs; ++o) {
                if (w.outputSlotIndices[o] > maxOutSlot) maxOutSlot = w.outputSlotIndices[o];
            }
        }
        if (w.inputSourceIndices != nullptr) {
            for (int k = 0; k < w.numInputs; ++k) {
                if (w.inputSourceIndices[k] > maxOutSlot) maxOutSlot = w.inputSourceIndices[k];
            }
        }
    }
    if (maxOutSlot < 0) return idx;
    const size_t tableSize = static_cast<size_t>(maxOutSlot) + 1;
    idx.producerOfOutput.assign(tableSize, {-1, -1});
    idx.consumersOfOutput.resize(tableSize);
    for (int s = 0; s < numSlots; ++s) {
        const auto& w = slots[s].wiring;
        if (w.outputSlotIndices != nullptr) {
            for (int o = 0; o < w.numOutputs; ++o) {
                const int outIdx = w.outputSlotIndices[o];
                if (outIdx >= 0 && idx.producerOfOutput[static_cast<size_t>(outIdx)].first < 0) {
                    idx.producerOfOutput[static_cast<size_t>(outIdx)] = {s, o};
                }
            }
        }
        if (w.inputSourceIndices != nullptr) {
            for (int k = 0; k < w.numInputs; ++k) {
                const int srcIdx = w.inputSourceIndices[k];
                if (srcIdx >= 0) {
                    auto& vec = idx.consumersOfOutput[static_cast<size_t>(srcIdx)];
                    if (vec.empty() || vec.back() != s) {
                        vec.push_back(s);
                    }
                }
            }
        }
    }
    return idx;
}

// Shape info of the value a raw inputSourceIndices entry reads, when the producing slot retained it
// (nullptr: an external input, whose shape detectFusions does not receive, or nothing retained yet).
static const LongType* sourceShapeInfo(const NativeSlot* slots, int numSlots, int sourceIdx,
                                       const FusionGraphIndex* index = nullptr) {
    if (sourceIdx < 0) return nullptr;
    if (index != nullptr) {
        if (static_cast<size_t>(sourceIdx) >= index->producerOfOutput.size()) return nullptr;
        const auto prod = index->producerOfOutput[static_cast<size_t>(sourceIdx)];
        return prod.first >= 0 ? retainedOutputShapeInfo(slots[prod.first], prod.second) : nullptr;
    }
    for (int s = 0; s < numSlots; s++) {
        for (int o = 0; o < slots[s].wiring.numOutputs; o++) {
            if (slots[s].wiring.outputSlotIndices[o] == sourceIdx) return retainedOutputShapeInfo(slots[s], o);
        }
    }
    return nullptr;
}

// Rank of the value a raw inputSourceIndices entry reads (-1 unknown): an
// external input's captured rank, or the retained rank of the producing
// slot's output.
static int sourceRank(const NativeSlot* slots, int numSlots, int sourceIdx,
                      const std::vector<int>& externalInputRanks,
                      const FusionGraphIndex* index = nullptr) {
    if (sourceIdx < 0) {
        const int extIdx = -(sourceIdx + 1);
        return extIdx < static_cast<int>(externalInputRanks.size()) ? externalInputRanks[extIdx] : -1;
    }
    if (index != nullptr) {
        if (static_cast<size_t>(sourceIdx) >= index->producerOfOutput.size()) return -1;
        const auto prod = index->producerOfOutput[static_cast<size_t>(sourceIdx)];
        return prod.first >= 0 ? retainedOutputRank(slots[prod.first], prod.second) : -1;
    }
    for (int s = 0; s < numSlots; s++) {
        for (int o = 0; o < slots[s].wiring.numOutputs; o++) {
            if (slots[s].wiring.outputSlotIndices[o] == sourceIdx) return retainedOutputRank(slots[s], o);
        }
    }
    return -1;
}

// The output axis a rank-1 bias operand `biasOperand` of a bias-add row
// broadcasts along, by the row's own operand alignment
// (KernelOperandAlignment): TRAILING places a rank-1 operand on the last
// axis, CHANNEL (biasadd) on axis (bArg0 ? 1 : rank - 1). -1 for any other
// placement.
static int biasAddAxis(const NativeSlot& addSlot, int biasOperand, int rank) {
    const kernelspec::KernelSpec* row = kernelspec::metaOpRow(addSlot);
    if (row == nullptr || rank < 1) return -1;
    const kernelspec::KernelOperandAlignment alignment =
        biasOperand < static_cast<int>(row->alignments.size()) ? row->alignments[biasOperand]
                                                                : kernelspec::KernelOperandAlignment::TRAILING;
    if (alignment == kernelspec::KernelOperandAlignment::TRAILING) return rank - 1;
    if (alignment == kernelspec::KernelOperandAlignment::CHANNEL) {
        const bool channelFirst = addSlot.args.numBArgs > 0 && addSlot.args.bArgs != nullptr && addSlot.args.bArgs[0];
        return channelFirst ? 1 : rank - 1;
    }
    return -1;
}

// A forward convolution slot a vendor convolution primitive may fuse an
// epilogue into (kernelspec::isDenseConvRow), with its output rank and
// channel axis resolved from the row's own layout decode
// (kernelspec::convolutionChannelsFirst). False when either is unknown.
static bool denseConvolutionSlot(const NativeSlot* slots, int numSlots, const NativeSlot& slot,
                                 const std::vector<int>& externalInputRanks, int& rank, int& channelAxis,
                                 bool& ownBias, const FusionGraphIndex* index = nullptr) {
    const kernelspec::KernelSpec* row = kernelspec::metaOpRow(slot);
    if (!kernelspec::isDenseConvRow(row) || slot.wiring.numOutputs != 1) return false;
    const int dataInput = row->convolutionDataInput;
    if (dataInput < 0 || dataInput >= slot.wiring.numInputs) return false;
    rank = retainedOutputRank(slot, 0);
    if (rank < 0) rank = sourceRank(slots, numSlots, slot.wiring.inputSourceIndices[dataInput], externalInputRanks, index);
    const int spatialRank = row->convolutionSpatialRank > 0 ? row->convolutionSpatialRank : rank - 2;
    if (rank < 3 || spatialRank < 1 || spatialRank > kernelspec::kConvMaxSpatialDims) return false;
    const kernelspec::ConvolutionBindings bindings = kernelspec::describeConvolutionBindings(
        row, std::vector<int>(static_cast<size_t>(slot.wiring.numInputs), -1));
    if (!bindings.reason.empty()) return false;
    ownBias = bindings.bias >= 0;
    channelAxis = kernelspec::convolutionChannelsFirst(row, slot.args.iArgs, slot.args.numIArgs, spatialRank)
                      ? 1
                      : rank - 1;
    return true;
}

// The plan facts a shape judgement reads: every slot (the producers of an operand) and the ranks of the
// external inputs (-1: unknown). detectFusions has both; applyFusions only re-checks members of candidates
// detection already vetted and passes none.
struct ElementwiseShapeFacts {
    const NativeSlot* slots;
    int numSlots;
    const std::vector<int>* externalInputRanks;
    const FusionGraphIndex* index = nullptr;
};

// Whether a slot's one output is laid out like the operands it reads, from retained shape facts only:
//  - a broadcasting member (two or more operands) outputs the rank of its widest operand;
//  - a unary member (one operand) outputs its operand's own extents.
// An op that is elementwise by trait but reshapes (crelu doubles the last extent), or a per-row statistic of a
// [rows, cols] input, is not a same-position MAP and fails this. A fact that is not retained yet (the AUTO_SEAL
// detection runs before the first execution, see extendEpilogueChain) cannot veto: the post-warmup detection at
// the freeze re-derives every chain with the facts in hand.
static bool outputHasInputShape(const NativeSlot& slot, const ElementwiseShapeFacts& facts) {
    const LongType* output = retainedOutputShapeInfo(slot, 0);
    const int numInputs = slot.wiring.numInputs;
    if (output == nullptr || numInputs < 1 || slot.wiring.inputSourceIndices == nullptr) return true;
    const int outputRank = static_cast<int>(shape::rank(output));
    static const std::vector<int> noRanks;
    const std::vector<int>& externalRanks = facts.externalInputRanks != nullptr ? *facts.externalInputRanks : noRanks;

    int widestOperand = -1;
    bool everyRankKnown = true;
    for (int i = 0; i < numInputs; i++) {
        const int rank = sourceRank(facts.slots, facts.numSlots, slot.wiring.inputSourceIndices[i], externalRanks, facts.index);
        if (rank < 0) {
            everyRankKnown = false;
        } else {
            widestOperand = std::max(widestOperand, rank);
        }
    }
    if (widestOperand > outputRank || (everyRankKnown && widestOperand != outputRank)) return false;
    if (numInputs != 1) return true;

    const LongType* operand = sourceShapeInfo(facts.slots, facts.numSlots, slot.wiring.inputSourceIndices[0], facts.index);
    if (operand == nullptr) return true;
    const LongType* outputExtents = shape::shapeOf(output);
    const LongType* operandExtents = shape::shapeOf(operand);
    for (int d = 0; d < outputRank; d++) {
        if (outputExtents[d] != operandExtents[d]) return false;
    }
    return true;
}

// Whether a slot is a same-position elementwise chain member: an elementwise body that publishes exactly one
// output laid out like its input (outputHasInputShape, judged when `facts` is given).
static bool isElementwiseSlot(const NativeSlot& slot, const ElementwiseShapeFacts* facts = nullptr) {
    // OP_TRAIT_OFFSET_READ marks a per-element body that reads an input at a
    // coordinate other than the output's own position (e.g. cross's length-3
    // stencil along the last axis via ExprGraph::inputShifted()). Such a row
    // is truthfully UNARY/BINARY/TERNARY_ELEMENTWISE for admission/category
    // purposes, but it is NEVER a valid same-position chain member: fusing it
    // as a head, tail, or interior link assumes every member reads/writes the
    // same flat position, which an offset read violates. Veto here so every
    // caller (Pass-1 head check, extendElementwiseChain extension check,
    // canChainAfter's B-check) is covered by this one gate.
    if (!slotHasTrait(slot, sd::ops::OP_TRAIT_UNARY_ELEMENTWISE |
                            sd::ops::OP_TRAIT_BINARY_ELEMENTWISE |
                            sd::ops::OP_TRAIT_TERNARY_ELEMENTWISE) ||
        slotHasTrait(slot, sd::ops::OP_TRAIT_OFFSET_READ)) {
        return false;
    }
    // The trait alone does not make a slot a same-position member. fp8_quantize is elementwise by
    // trait but publishes a second output (the per-row scales): a chain would overwrite or skip a value the
    // plan still has to produce, so a member has exactly one output ...
    if (slot.wiring.numOutputs != 1) return false;
    // A slot with an explicit output-dtype D_ARG (e.g. tanh FLOAT -> FLOAT8) changes element dtype, so it
    // cannot share an in-place buffer or single-dtype native FusedChain with its neighbors.
    if (slot.args.numDArgs > 0) return false;
    // ... and that output has its input's shape, which the trait does not promise either.
    return facts == nullptr || outputHasInputShape(slot, *facts);
}

static bool isReductionSlot(const NativeSlot& slot) {
    return slotHasTrait(slot, sd::ops::OP_TRAIT_REDUCTION);
}

static bool isNormalizationSlot(const NativeSlot& slot) {
    return slotHasTrait(slot, sd::ops::OP_TRAIT_NORMALIZATION);
}

/**
 * Check if slot B can be fused after slot A in an element-wise chain.
 *
 * Rules:
 * 1. B must be element-wise (unary or binary) with exactly one output laid out like its
 *    input (isElementwiseSlot)
 * 2. B must have exactly one primary input that comes from A's output
 * 3. B must not be data-dependent (output shape depends on input values)
 * 4. For binary ops, the second input must be external (constant/variable/placeholder)
 */
static bool canChainAfter(const NativeSlot& slotA, const NativeSlot& slotB,
                           int slotAOutputIdx, const ElementwiseShapeFacts& facts) {
    if (!isElementwiseSlot(slotB, &facts)) return false;
    if (slotB.hasValueDependentShape()) return false;

    // Check that B has exactly the right number of inputs. A binary-elementwise op
    // invoked with one runtime input carries its second operand in its arguments
    // (a legacy scalar op's scalar), so it chains as a unary op over that input.
    // Resolve by trait + arity, never by op name.
    bool bIsBinary = slotHasTrait(slotB, sd::ops::OP_TRAIT_BINARY_ELEMENTWISE) &&
                     slotB.wiring.numInputs != 1;
    bool bIsTernary = slotHasTrait(slotB, sd::ops::OP_TRAIT_TERNARY_ELEMENTWISE);

    if (bIsTernary) {
        // Ternary op (where/select): needs exactly 3 inputs
        // At least one input must come from A's output
        if (slotB.wiring.numInputs != 3) return false;
        bool foundAOutput = false;
        for (int i = 0; i < slotB.wiring.numInputs; i++) {
            if (slotB.wiring.inputSourceIndices[i] == slotAOutputIdx) {
                foundAOutput = true;
                break;
            }
        }
        return foundAOutput;
    } else if (bIsBinary) {
        // Binary op: needs exactly 2 inputs
        if (slotB.wiring.numInputs != 2) return false;

        // One input must come from A's output, the other must be external
        bool foundAOutput = false;
        bool foundExternal = false;
        for (int i = 0; i < slotB.wiring.numInputs; i++) {
            int srcIdx = slotB.wiring.inputSourceIndices[i];
            if (srcIdx == slotAOutputIdx) {
                foundAOutput = true;
            } else if (srcIdx < 0) {
                // External input (constant/variable/placeholder)
                foundExternal = true;
            }
        }
        return foundAOutput && foundExternal;
    } else {
        // Unary op: needs exactly 1 input from A's output
        if (slotB.wiring.numInputs != 1) return false;
        return slotB.wiring.inputSourceIndices[0] == slotAOutputIdx;
    }
}

/**
 * Pre-compute consumer counts for all output slot indices.
 * Returns a map from outputSlotIndex → number of slots that consume it.
 * O(total inputs) instead of O(N²) per query.
 */
static std::unordered_map<int, int> buildConsumerCounts(const NativeSlot* slots, int numSlots) {
    std::unordered_map<int, int> counts;
    for (int s = 0; s < numSlots; s++) {
        for (int i = 0; i < slots[s].wiring.numInputs; i++) {
            int srcIdx = slots[s].wiring.inputSourceIndices[i];
            if (srcIdx >= 0) {  // Only count internal slot references, not external inputs
                counts[srcIdx]++;
            }
        }
    }
    return counts;
}

/**
 * Check if a slot's output is only consumed by exactly one other slot.
 * Uses pre-computed consumer counts for O(1) lookup.
 */
static bool isOnlyConsumedOnce(const std::unordered_map<int, int>& consumerCounts,
                                const NativeSlot* slots, int numSlots, int slotIdx) {
    if (slotIdx < 0 || slotIdx >= numSlots) return false;
    int outputSlotIdx = slots[slotIdx].wiring.outputSlotIndices[0];
    auto it = consumerCounts.find(outputSlotIdx);
    return it != consumerCounts.end() && it->second == 1;
}

/**
 * Extend a chain starting from an already-identified head slot by appending
 * consecutive element-wise ops that consume the previous slot's output.
 * Used by reduction→elementwise and normalization→elementwise passes.
 *
 * @param startSlot     Index of the head slot (already in chain)
 * @param slots         Slot array
 * @param numSlots      Total slot count
 * @param fused         Per-slot fused flags (skips already-fused slots)
 * @param consumerCounts Pre-computed consumer counts
 * @param facts         Plan facts the members' shape contract is judged from
 * @return Chain of slot indices (including startSlot). Empty if no extension found.
 */
static std::vector<int> extendElementwiseChain(
        int startSlot,
        const NativeSlot* slots, int numSlots,
        const std::vector<bool>& fused,
        const std::unordered_map<int, int>& consumerCounts,
        const ElementwiseShapeFacts& facts) {

    std::vector<int> chain;
    chain.push_back(startSlot);

    for (int j = startSlot + 1; j < numSlots && chain.size() < static_cast<size_t>(FusionPass::MAX_CHAIN_LENGTH); j++) {
        if (fused[j]) continue;
        if (!isElementwiseSlot(slots[j], &facts)) break;
        if (slots[j].wiring.numInputs < 1) break;

        // The fused elementwise-chain kernel threads its "primary" value through
        // each member's input 0 only (NativeDynamicShapePlan_slotexec.cpp: "the
        // chain value enters at the head's input 0; FusionPass fuses no other
        // head"). Checking every input index here (rather than just index 0)
        // lets a binary member whose SECONDARY operand happens to equal the
        // previous member's output -- e.g. div(primary, denom) where denom is a
        // reduction+epilogue result like sqrt(sum(...)).add(eps) -- be mistaken
        // for a primary-chain continuation. That silently fuses an op whose real
        // primary is a different, unrelated tensor, producing wrong values
        // instead of a shape error (both operands are broadcast-plausible).
        // Only an input-0 match is a legitimate chain continuation.
        int prevOutputIdx = slots[chain.back()].wiring.outputSlotIndices[0];
        bool consumesPrev = slots[j].wiring.numInputs > 0 &&
                             slots[j].wiring.inputSourceIndices[0] == prevOutputIdx;
        if (!consumesPrev) break;
        if (!isOnlyConsumedOnce(consumerCounts, slots, numSlots, static_cast<int>(chain.back()))) break;
        if (slots[j].wiring.numOutputs != 1) break;

        chain.push_back(j);
    }

    return chain;
}

/**
 * Pass 2: Reduction epilogue fusion.
 * Detects: reduce_* → elementwise chain
 * Fuses the elementwise tail into the reduction's epilogue.
 * Complements Pass 6 by adding isOnlyConsumedOnce check and isFusedChainTail marking.
 */
static void fuseReductionEpilogues(NativeSlot* slots, int numSlots,
                                    std::vector<bool>& fused,
                                    const std::unordered_map<int, int>& consumerCounts,
                                    const ElementwiseShapeFacts& facts) {
    for (int s = 0; s < numSlots; s++) {
        if (fused[s]) continue;
        if (!isReductionSlot(slots[s])) continue;
        if (!isOnlyConsumedOnce(consumerCounts, slots, numSlots, s)) continue;

        auto chain = extendElementwiseChain(s, slots, numSlots, fused, consumerCounts, facts);
        if (chain.size() > 1) {
            // Mark chain members as fused (but NOT as isFusedChainTail — no
            // corresponding head is set up, so tail-marking would skip execution).
            for (size_t i = 1; i < chain.size(); i++) {
                fused[chain[i]] = true;
            }
            DSP_DIAG(FUSION, "REDUCTION_EPILOGUE: slots [%d] + %zu elementwise tail ops (reserved, not tail-marked)",
                     s, chain.size() - 1);
        }
    }
}

/**
 * Pass 3: Normalization epilogue fusion.
 * Detects: layer_norm/rms_norm/softmax → elementwise chain
 * Fuses post-norm scaling/bias into the normalization kernel.
 * Complements Pass 7 by adding isOnlyConsumedOnce check and isFusedChainTail marking.
 */
static void fuseNormalizationEpilogues(NativeSlot* slots, int numSlots,
                                        std::vector<bool>& fused,
                                        const std::unordered_map<int, int>& consumerCounts,
                                        const ElementwiseShapeFacts& facts) {
    for (int s = 0; s < numSlots; s++) {
        if (fused[s]) continue;
        if (!isNormalizationSlot(slots[s])) continue;
        if (!isOnlyConsumedOnce(consumerCounts, slots, numSlots, s)) continue;

        auto chain = extendElementwiseChain(s, slots, numSlots, fused, consumerCounts, facts);
        if (chain.size() > 1) {
            // Mark chain members as fused (but NOT as isFusedChainTail — no
            // corresponding head is set up, so tail-marking would skip execution).
            for (size_t i = 1; i < chain.size(); i++) {
                fused[chain[i]] = true;
            }
            DSP_DIAG(FUSION, "NORM_EPILOGUE: slots [%d] + %zu elementwise tail ops (reserved, not tail-marked)",
                     s, chain.size() - 1);
        }
    }
}

// A GEMM producer that consumed its own bias operand (xw_plus_b,
// kernelspec::isBiasedGemmRow): its chain starts after the bias.
static bool isBiasedMmulSlot(const NativeSlot& slot) {
    return kernelspec::isBiasedGemmRow(kernelspec::metaOpRow(slot)) && slot.wiring.numOutputs == 1 &&
           slot.wiring.numInputs == kernelspec::metaOpRow(slot)->numInputs;
}

// The slot whose output `outputIdx` is (-1: an external input or unknown).
static int producerSlotOf(const NativeSlot* slots, int numSlots, int outputIdx,
                          const FusionGraphIndex* index = nullptr) {
    if (outputIdx < 0) return -1;
    if (index != nullptr) {
        if (static_cast<size_t>(outputIdx) >= index->producerOfOutput.size()) return -1;
        return index->producerOfOutput[static_cast<size_t>(outputIdx)].first;
    }
    for (int s = 0; s < numSlots; s++) {
        for (int o = 0; o < slots[s].wiring.numOutputs; o++) {
            if (slots[s].wiring.outputSlotIndices[o] == outputIdx) return s;
        }
    }
    return -1;
}

// The first slot after `after` that reads `outputIdx` (-1: none, or it is
// already part of another fusion).
static int nextConsumerSlot(const NativeSlot* slots, int numSlots, const std::vector<bool>& fused, int after,
                            int outputIdx, const FusionGraphIndex* index = nullptr) {
    if (index != nullptr) {
        if (outputIdx < 0 || static_cast<size_t>(outputIdx) >= index->consumersOfOutput.size()) return -1;
        const auto& consumers = index->consumersOfOutput[static_cast<size_t>(outputIdx)];
        for (int s : consumers) {
            if (s > after) return fused[s] ? -1 : s;
        }
        return -1;
    }
    for (int s = after + 1; s < numSlots; s++) {
        for (int k = 0; k < slots[s].wiring.numInputs; k++) {
            if (slots[s].wiring.inputSourceIndices[k] == outputIdx) return fused[s] ? -1 : s;
        }
    }
    return -1;
}

// First unfused slot after `after` that reads `outputIdx` (-1: none).
static int nextUnfusedConsumerSlot(const FusionGraphIndex& index, const std::vector<bool>& fused, int after,
                                   int outputIdx) {
    if (outputIdx < 0 || static_cast<size_t>(outputIdx) >= index.consumersOfOutput.size()) return -1;
    const auto& consumers = index.consumersOfOutput[static_cast<size_t>(outputIdx)];
    for (int s : consumers) {
        if (s > after && !fused[s]) return s;
    }
    return -1;
}

// Extends a producer epilogue chain from its current tail by the members a
// vendor epilogue can carry, each the sole consumer of the tail:
// [residual add] [activation] [residual add] (at most one residual). An
// activation member reads only the tail and is an activation op or a row
// whose body classifies as one (clip_by_value carries no activation trait).
// A residual add is a row whose body is exactly INPUT(0) + INPUT(1) adding a
// tensor that exists before the producer runs (an external input or an
// earlier slot's output). Detection does not gate this on the producer's
// output rank or the operand's rank: both are retainedOutputRank/sourceRank
// facts the shapeCache has not populated yet on the AUTO_SEAL path (the same
// timing gap that leaves the producer's output dtype UNKNOWN there), so
// requiring them here silently dropped every residual on exactly the plans
// that need this detection. The exact-shape equality (never a broadcast) is
// the consumer's own claim-time check (EpilogueConsumerProfile::residualStages:
// the consumer binds a residual of exactly the output's shape and type): a
// non-residual bias-shaped add admitted here as a candidate simply fails that
// check and executes as its own op, so dropping the rank gate never lets a
// broadcast masquerade as a residual.
// `allowResidual` gates the residual-add member below (default true, every existing
// MATMUL_BIAS_ACTIVATION / CONVOLUTION_BIAS_ACTIVATION call site unchanged). The NORM_ACTIVATION
// candidate (a forward batchnorm's own gamma/beta already applied the chain's affine part) passes
// false: a norm producer's chain is activation-only, never activation-then-residual, so a trailing
// add after the activation must never be folded into the NORM epilogue offer.
static void extendEpilogueChain(const NativeSlot* slots, int numSlots, const std::vector<bool>& fused,
                                const std::unordered_map<int, int>& consumerCounts,
                                const std::vector<int>& externalInputRanks, std::vector<int>& chain,
                                std::vector<int>& roles, bool allowResidual = true,
                                const FusionGraphIndex* index = nullptr) {
    const int producerIdx = chain.front();
    const DataType storage = retainedOutputType(slots[producerIdx], 0);
    // The residual admitted below is not rank-gated (see the function comment). The ranks serve
    // only the shape contract of an elementwise activation member (isElementwiseSlot), which a rank
    // not known yet cannot veto.
    const ElementwiseShapeFacts facts{slots, numSlots, &externalInputRanks, index};
    bool activationSeen = false;
    bool residualSeen = false;
    for (int step = 0; step < 3; step++) {
        const int tailIdx = chain.back();
        if (!isOnlyConsumedOnce(consumerCounts, slots, numSlots, tailIdx)) return;
        const int tailOutput = slots[tailIdx].wiring.outputSlotIndices[0];
        const int next = nextConsumerSlot(slots, numSlots, fused, tailIdx, tailOutput, index);
        if (next < 0 || slots[next].wiring.numOutputs != 1) return;
        const NativeSlot& slot = slots[next];
        // Membership is structural: with the producer's dtype still unknown, a
        // row whose tArg-bound inputs round to it (clip_by_value's bounds) is
        // asked whether its body is an activation with DOUBLE storage, whose
        // rounding changes no tArg. resolveProducerEpilogue defers it and the
        // real dtype classifies it at the first offer.
        const DataType memberStorage =
            storage == DataType::UNKNOWN && activationNeedsRealStorage(slot) ? DataType::DOUBLE : storage;
        if (!activationSeen && slot.wiring.numInputs == 1 && slot.wiring.inputSourceIndices[0] == tailOutput &&
            slot.args.numDArgs == 0 &&
            (slotHasTrait(slot, sd::ops::OP_TRAIT_ACTIVATION) ||
             (isElementwiseSlot(slot, &facts) && epilogueMemberActivation(slot, memberStorage).recognised()))) {
            chain.push_back(next);
            roles.push_back(static_cast<int>(kernelspec::EpilogueMember::ACTIVATION));
            activationSeen = true;
            continue;
        }
        if (allowResidual && !residualSeen && kernelspec::isBiasAddRow(kernelspec::metaOpRow(slot))) {
            const int operand = epilogueMemberOperand(slot, tailOutput);
            if (operand == INT_MIN) return;
            if (operand >= 0) {
                const int source = producerSlotOf(slots, numSlots, operand, index);
                if (source < 0 || source >= producerIdx) return;
            }
            chain.push_back(next);
            roles.push_back(static_cast<int>(kernelspec::EpilogueMember::RESIDUAL));
            residualSeen = true;
            continue;
        }
        return;
    }
}

static FusionCandidate producerEpilogueCandidate(FusionCandidate::FusionType type, const std::vector<int>& chain,
                                                 const std::vector<int>& roles) {
    FusionCandidate candidate;
    candidate.startSlot = chain.front();
    candidate.endSlot = chain.back();
    candidate.type = type;
    candidate.slotIndices = chain;
    candidate.chainLength = static_cast<int>(chain.size());
    candidate.epilogueRoles = roles;
    return candidate;
}

std::vector<FusionCandidate> FusionPass::detectFusions(
        NativeSlot* slots, int numSlots,
        const std::vector<int>& externalInputRanks,
        const int* requestedOutputSlots, int numRequestedOutputs) {

    std::vector<FusionCandidate> candidates;
    if (slots == nullptr || numSlots <= 1) {
        DSP_DIAG(FUSION, "detectFusions: skipped (slots=%p numSlots=%d)", slots, numSlots);
        return candidates;
    }

    DSP_DIAG(FUSION, "detectFusions: BEGIN numSlots=%d castElim=%d castSink=%d",
             numSlots,
             Environment::getInstance().dspCastElimination() ? 1 : 0,
             Environment::getInstance().dspCastSinkMatmul() ? 1 : 0);

    // Pre-compute O(1) producer/consumer lookup tables to avoid O(N^2) scans across passes.
    const FusionGraphIndex graphIndex = buildFusionGraphIndex(slots, numSlots);

    // What an elementwise member's shape contract is judged from (isElementwiseSlot).
    const ElementwiseShapeFacts shapeFacts{slots, numSlots, &externalInputRanks, &graphIndex};

    // Pre-compute consumer counts for O(1) "only consumed once" checks
    auto consumerCounts = buildConsumerCounts(slots, numSlots);
    // Publication is an external consumer: a single-output fusion must not
    // eliminate a value that the caller requested alongside downstream results.
    if (requestedOutputSlots != nullptr) {
        for (int i = 0; i < numRequestedOutputs; ++i) {
            if (requestedOutputSlots[i] >= 0) ++consumerCounts[requestedOutputSlots[i]];
        }
    }

    // Track which slots are already part of a fusion (no overlapping fusions)
    std::vector<bool> fused(numSlots, false);

    // Flat output indices are not producer slot indices. Build dtype evidence
    // once, including multi-output producers, and update it when casts become
    // identities so later decisions cannot use their obsolete target dtype.
    std::unordered_map<int, DataType> outputTypes;
    auto sourceType = [&outputTypes](int source) {
        auto it = outputTypes.find(source);
        return source >= 0 && it != outputTypes.end() ? it->second : DataType::UNKNOWN;
    };
    for (int s = 0; s < numSlots; ++s) {
        for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
            outputTypes[slots[s].wiring.outputSlotIndices[o]] =
                slots[s].isIdentityOp() && slots[s].wiring.numInputs == 1
                ? sourceType(slots[s].wiring.inputSourceIndices[0])
                : retainedOutputType(slots[s], o);
        }
    }

    // Pass 0: Only A→B→A with a proven lossless widening A→B is redundant.
    // Narrowing round trips carry observable rounding/overflow semantics.
    if (Environment::getInstance().dspCastElimination()) {
        int castsEliminated = 0;
        for (int i = 0; i < numSlots; i++) {
            if (fused[i]) continue;
            if (!slotHasTrait(slots[i], sd::ops::OP_TRAIT_CAST) || slots[i].isIdentityOp()) continue;
            if (slots[i].wiring.numOutputs != 1 || slots[i].wiring.numInputs != 1) continue;
            if (slots[i].args.numIArgs < 1) continue;

            const auto inputType = sourceType(slots[i].wiring.inputSourceIndices[0]);
            const auto intermediateType = static_cast<DataType>(slots[i].args.iArgs[0]);
            if (!isLosslessFloatWidening(inputType, intermediateType)) continue;
            if (!isOnlyConsumedOnce(consumerCounts, slots, numSlots, i)) continue;
            int outputIdx = slots[i].wiring.outputSlotIndices[0];
            if (outputIdx < 0 || static_cast<size_t>(outputIdx) >= graphIndex.consumersOfOutput.size()) continue;

            // Find the consumer of this cast's output
            for (int j : graphIndex.consumersOfOutput[static_cast<size_t>(outputIdx)]) {
                if (j <= i || fused[j]) continue;
                if (!slotHasTrait(slots[j], sd::ops::OP_TRAIT_CAST) || slots[j].isIdentityOp()) continue;
                if (slots[j].wiring.numInputs != 1 || slots[j].wiring.numOutputs != 1) continue;
                if (slots[j].args.numIArgs < 1) continue;
                if (slots[j].wiring.inputSourceIndices[0] != outputIdx) continue;

                if (static_cast<DataType>(slots[j].args.iArgs[0]) != inputType) continue;

                // Mark both as identity ops (skip execution, wire through)
                slots[i].addOpTrait(sd::ops::OP_TRAIT_IDENTITY);
                slots[j].addOpTrait(sd::ops::OP_TRAIT_IDENTITY);
                fused[i] = true;
                fused[j] = true;
                outputTypes[outputIdx] = inputType;
                outputTypes[slots[j].wiring.outputSlotIndices[0]] = inputType;
                castsEliminated += 2;
                break;
            }
        }
        if (castsEliminated > 0) {
            DSP_DIAG(FUSION, "cast elimination removed %d redundant cast ops", castsEliminated);
        }
    }

    // Pass 0.5: Sink proven HALF→FLOAT32 casts only into dense mixed-input
    // matmuls. Every consumer must preserve the FLOAT32 output contract and
    // the cast result must not itself be a requested output.
    if (Environment::getInstance().dspCastSinkMatmul()) {
        int castsSunk = 0;
        int castsSkippedNonMatmulConsumer = 0;
        int totalCasts = 0;
        int castsFp32Target = 0;
        int castsNoIArgs = 0;
        int castsMultiIO = 0;
        int castsNoConsumer = 0;
        for (int i = 0; i < numSlots; i++) {
            if (fused[i]) continue;
            if (!slotHasTrait(slots[i], sd::ops::OP_TRAIT_CAST) || slots[i].isIdentityOp()) continue;
            totalCasts++;
            if (slots[i].wiring.numOutputs != 1 || slots[i].wiring.numInputs != 1) { castsMultiIO++; continue; }
            if (slots[i].args.numIArgs < 1) { castsNoIArgs++; continue; }

            int targetType = static_cast<int>(slots[i].args.iArgs[0]);
            if (targetType != static_cast<int>(FLOAT32)) continue;
            castsFp32Target++;
            // Dense mixed HALF/FLOAT32 is supported. DOUBLE→FLOAT32 is
            // narrowing; BF16/integer/unknown inputs have no proven dense ABI.
            if (sourceType(slots[i].wiring.inputSourceIndices[0]) != HALF) continue;

            int outputIdx = slots[i].wiring.outputSlotIndices[0];
            if (requestedOutputSlots != nullptr &&
                std::find(requestedOutputSlots, requestedOutputSlots + numRequestedOutputs,
                          outputIdx) != requestedOutputSlots + numRequestedOutputs) continue;

            // Check ALL consumers of this cast's output — every one must be a matmul
            bool allConsumersAreMatmul = true;
            int consumerCount = 0;
            if (outputIdx >= 0 && static_cast<size_t>(outputIdx) < graphIndex.consumersOfOutput.size()) {
                for (int j : graphIndex.consumersOfOutput[static_cast<size_t>(outputIdx)]) {
                    if (j <= i || fused[j]) continue;

                    consumerCount++;
                    if (!isDenseMmulSlot(slots[j])) {
                        allConsumersAreMatmul = false;
                        break;
                    }
                    // Keep the other operand FLOAT32: sinking both operands would
                    // change matmul's inferred output dtype and rounding to HALF.
                    for (int k = 0; k < slots[j].wiring.numInputs; ++k) {
                        if (slots[j].wiring.inputSourceIndices[k] == outputIdx) {
                            if (sourceType(slots[j].wiring.inputSourceIndices[1 - k]) != FLOAT32 ||
                                slots[j].wiring.inputSourceIndices[1 - k] == outputIdx) {
                                allConsumersAreMatmul = false;
                            }
                        }
                    }
                    if (!allConsumersAreMatmul) break;
                }
            }

            if (consumerCount > 0 && allConsumersAreMatmul) {
                // MmulHelper owns the supported HALF/FLOAT32 conversion.
                slots[i].addOpTrait(sd::ops::OP_TRAIT_IDENTITY);
                fused[i] = true;
                outputTypes[outputIdx] = HALF;
                castsSunk++;
            } else if (consumerCount > 0) {
                castsSkippedNonMatmulConsumer++;
            } else {
                castsNoConsumer++;
            }
        }
        DSP_DIAG(FUSION, "cast sink: total=%d fp32Target=%d sunk=%d skippedNonMatmul=%d noConsumer=%d",
                 totalCasts, castsFp32Target, castsSunk, castsSkippedNonMatmulConsumer, castsNoConsumer);
        if (castsSunk > 0 || castsSkippedNonMatmulConsumer > 0) {
            DSP_DIAG(FUSION, "cast sink through matmul: %d sunk, %d skipped (non-matmul consumer)",
                     castsSunk, castsSkippedNonMatmulConsumer);
        }
    }

    // Pass 5 runs ahead of pass 1's generic element-wise chain detection and
    // pass 4's plain bias+activation detection. Pass 1 starts a chain at ANY
    // element-wise head, including a bias "add" whose other operand is a
    // matmul's output, and extends it through a following activation -- the
    // exact same slots pass 5 wants for MATMUL_BIAS_ACTIVATION. Left after
    // pass 1 (its original position), pass 1 always claims that add+activation
    // pair first (it runs earlier and is strictly more general), so by the
    // time pass 5 looks for an add consuming the matmul's output, that add is
    // already marked fused and pass 5's own `if (fused[j]) continue` skips it
    // -- MATMUL_BIAS_ACTIVATION then never fires for any matmul -> add ->
    // activation chain, only for the bias-only case (chain length 2, no
    // trailing activation for pass 1 to extend into) that pass 1 cannot touch.
    // Running pass 5 first lets the higher-value fused-epilogue candidate
    // claim the chain before pass 1 or pass 4 ever sees it; a matmul-fed add
    // with no activation, or any add with no matmul producer, is left
    // untouched here and still available to passes 1 and 4 exactly as before.
    // Pre-resolve KernelSpec rows once per distinct (opHash, legacyOpType, legacyOpNum) key
    // instead of calling resolveKernelSpec() up to 4x per slot across passes 5/5b/5c.
    struct RowKey {
        LongType opHash;
        int legacyFamily;
        int legacyOpNum;
        bool operator==(const RowKey& o) const {
            return opHash == o.opHash && legacyFamily == o.legacyFamily && legacyOpNum == o.legacyOpNum;
        }
    };
    struct RowKeyHash {
        size_t operator()(const RowKey& k) const {
            size_t h = std::hash<LongType>{}(k.opHash);
            h ^= std::hash<int>{}(k.legacyFamily) + 0x9e3779b9u + (h << 6) + (h >> 2);
            h ^= std::hash<int>{}(k.legacyOpNum) + 0x9e3779b9u + (h << 6) + (h >> 2);
            return h;
        }
    };
    std::unordered_map<RowKey, const kernelspec::KernelSpec*, RowKeyHash> rowCache;
    rowCache.reserve(128);
    std::vector<const kernelspec::KernelSpec*> slotRows(static_cast<size_t>(numSlots), nullptr);
    for (int s = 0; s < numSlots; ++s) {
        const RowKey key{slots[s].ident.opHash, slots[s].legacy.legacyOpType, slots[s].legacy.legacyOpNum};
        auto it = rowCache.find(key);
        if (it != rowCache.end()) {
            slotRows[static_cast<size_t>(s)] = it->second;
        } else {
            const kernelspec::KernelSpec* row = kernelspec::metaOpRow(slots[s]);
            rowCache.emplace(key, row);
            slotRows[static_cast<size_t>(s)] = row;
        }
    }

    // Pass 5: matmul -> add(bias) [-> add(residual)] [-> activation]
    // [-> add(residual)], and a GEMM that consumed its own bias (xw_plus_b,
    // isBiasedMmulSlot) -> [add(residual)] [-> activation] [-> add(residual)].
    // A plain matmul's chain must start with its rank-1 external bias add:
    // a matmul whose consumer is a residual add or an activation stays with
    // passes 1 and 4 exactly as before.
    DSP_DIAG(FUSION, "detectFusions: pass 5 — matmul+bias+activation pattern detection");
    for (int i = 0; i < numSlots; i++) {
        if (fused[i]) continue;
        const kernelspec::KernelSpec* rowI = slotRows[static_cast<size_t>(i)];
        const bool dense = kernelspec::isDenseGemmRow(rowI) &&
                           slots[i].wiring.numInputs == 2 && slots[i].wiring.numOutputs == 1 &&
                           kernelspec::matmulArgumentsReason(
                               slots[i].args, kernelspec::MatmulLaneCapabilities::EVALUATES_EPILOGUE).empty();
        const bool biased = !dense && kernelspec::isBiasedGemmRow(rowI) &&
                            slots[i].wiring.numOutputs == 1 &&
                            slots[i].wiring.numInputs == rowI->numInputs;
        if (!dense && !biased) continue;
        if (slots[i].wiring.numOutputs != 1) continue;
        if (!isOnlyConsumedOnce(consumerCounts, slots, numSlots, i)) continue;

        std::vector<int> chain = {i};
        std::vector<int> roles;
        if (dense) {
            const int matmulOutputIdx = slots[i].wiring.outputSlotIndices[0];
            const int j = nextConsumerSlot(slots, numSlots, fused, i, matmulOutputIdx, &graphIndex);
            // The bias member is a row whose body is exactly INPUT(0) + INPUT(1)
            // adding a rank-1 external input.
            if (j < 0 || !kernelspec::isBiasAddRow(slotRows[static_cast<size_t>(j)]) ||
                slots[j].wiring.numOutputs != 1)
                continue;
            const int biasSrc = epilogueMemberOperand(slots[j], matmulOutputIdx);
            if (biasSrc == INT_MIN || biasSrc >= 0) continue;
            const int extIdx = -(biasSrc + 1);
            if (extIdx >= static_cast<int>(externalInputRanks.size()) || externalInputRanks[extIdx] != 1) continue;
            chain.push_back(j);
            roles.push_back(static_cast<int>(kernelspec::EpilogueMember::BIAS));
        }
        extendEpilogueChain(slots, numSlots, fused, consumerCounts, externalInputRanks, chain, roles,
                            /*allowResidual=*/true, &graphIndex);
        if (chain.size() < 2) continue;
        candidates.push_back(producerEpilogueCandidate(FusionCandidate::MATMUL_BIAS_ACTIVATION, chain, roles));
        for (int idx : chain) fused[idx] = true;
    }

    // Pass 5b: the same producer-epilogue chain for a forward convolution
    // (CONVOLUTION_BIAS_ACTIVATION), ahead of pass 1 for the reason above. A
    // convolution without its own bias operand whose consumer is a bias add
    // offers add(bias) [-> activation] exactly like the matmul chain; any
    // other convolution offers only a following activation (its own bias, if
    // any, is the primitive's operand). The add must place its rank-1 bias on the
    // convolution's channel axis (biasAddAxis vs the row's layout decode): a
    // TRAILING add only for a channel-last layout, biasadd (CHANNEL) only
    // when its own NCHW flag matches the convolution's.
    DSP_DIAG(FUSION, "detectFusions: pass 5b — convolution+bias+activation pattern detection");
    for (int i = 0; i < numSlots; i++) {
        if (fused[i]) continue;
        if (!kernelspec::isDenseConvRow(slotRows[static_cast<size_t>(i)])) continue;
        int rank = -1;
        int channelAxis = -1;
        bool ownBias = false;
        if (!denseConvolutionSlot(slots, numSlots, slots[i], externalInputRanks, rank, channelAxis, ownBias,
                                  &graphIndex)) continue;
        if (!isOnlyConsumedOnce(consumerCounts, slots, numSlots, i)) continue;

        const int convOutputIdx = slots[i].wiring.outputSlotIndices[0];
        std::vector<int> chain = {i};
        std::vector<int> roles;
        if (!ownBias) {
            // The convolution's one consumer, when it is a rank-1 external add,
            // must be a channel bias add to be the bias member; a residual add
            // or an activation may still follow the convolution directly
            // (extendEpilogueChain), anything else ends the chain.
            const int j = nextConsumerSlot(slots, numSlots, fused, i, convOutputIdx, &graphIndex);
            if (j >= 0 && kernelspec::isBiasAddRow(slotRows[static_cast<size_t>(j)]) && slots[j].wiring.numOutputs == 1) {
                const int biasSrc = epilogueMemberOperand(slots[j], convOutputIdx);
                const int extIdx = biasSrc != INT_MIN && biasSrc < 0 ? -(biasSrc + 1) : -1;
                if (extIdx >= 0 && extIdx < static_cast<int>(externalInputRanks.size()) &&
                    externalInputRanks[extIdx] == 1) {
                    const int biasOperand = slots[j].wiring.inputSourceIndices[0] == biasSrc ? 0 : 1;
                    if (biasAddAxis(slots[j], biasOperand, rank) != channelAxis) {
                        DSP_DIAG(FUSION, "conv epilogue [%d]: add slot %d broadcasts its bias off the channel axis %d",
                                 i, j, channelAxis);
                        continue;
                    }
                    chain.push_back(j);
                    roles.push_back(static_cast<int>(kernelspec::EpilogueMember::BIAS));
                }
            }
        }
        extendEpilogueChain(slots, numSlots, fused, consumerCounts, externalInputRanks, chain, roles,
                            /*allowResidual=*/true, &graphIndex);
        if (chain.size() < 2) continue;
        candidates.push_back(producerEpilogueCandidate(FusionCandidate::CONVOLUTION_BIAS_ACTIVATION, chain, roles));
        for (int idx : chain) fused[idx] = true;
    }

    // Pass 5c: forward batchnorm -> activation (NORM_ACTIVATION), ahead of pass 1 and pass 7 for the
    // same reason as pass 5/5b above -- both run the generic OP_TRAIT_NORMALIZATION-based chain
    // detection, which is strictly more general than this producer-epilogue chain and would
    // otherwise claim a bare batchnorm->activation pair first. isDenseNormRow restricts this to
    // forward batchnorm specifically (never BATCHNORM_BP, never softmax/layer_norm/lrn/standardize,
    // which OP_TRAIT_NORMALIZATION alone does not distinguish). The chain is activation-only: a
    // batchnorm's own gamma/beta already applied the affine part a BIAS member would duplicate, and
    // extendEpilogueChain's allowResidual=false keeps a trailing residual add out of the offer (no
    // claiming vendor batchnorm primitive accepts one). A chain of length 1 (no activation follows)
    // is not a candidate -- the plain batchnorm executes as its own op exactly as before.
    DSP_DIAG(FUSION, "detectFusions: pass 5c — batchnorm+activation pattern detection");
    for (int i = 0; i < numSlots; i++) {
        if (fused[i]) continue;
        if (!kernelspec::isDenseNormRow(slotRows[static_cast<size_t>(i)])) continue;
        if (slots[i].wiring.numOutputs != 1) continue;
        if (!isOnlyConsumedOnce(consumerCounts, slots, numSlots, i)) continue;

        std::vector<int> chain = {i};
        std::vector<int> roles;
        extendEpilogueChain(slots, numSlots, fused, consumerCounts, externalInputRanks, chain, roles,
                            /*allowResidual=*/false, &graphIndex);
        if (chain.size() < 2) continue;
        candidates.push_back(producerEpilogueCandidate(FusionCandidate::NORM_ACTIVATION, chain, roles));
        for (int idx : chain) fused[idx] = true;
    }

    // Pass 5d: Cycle-safe horizontal parallel MatMul detection (TVM PR #21313).
    // Groups unfused dense 2-input matmuls sharing the same left activation operand
    // (e.g. Transformer Q/K/V and SwiGLU gate/up projections) only when combining them
    // cannot create a direct or cross-group dependency cycle.
    DSP_DIAG(FUSION, "detectFusions: pass 5d — cycle-safe parallel matmul detection");
    {
        // Map each slot -> direct producer slot indices (from wiring inputSourceIndices >= 0).
        std::vector<std::vector<int>> slotDeps(static_cast<size_t>(numSlots));
        for (int s = 0; s < numSlots; ++s) {
            for (int k = 0; k < slots[s].wiring.numInputs; ++k) {
                const int src = slots[s].wiring.inputSourceIndices[k];
                if (src >= 0 && static_cast<size_t>(src) < graphIndex.producerOfOutput.size()) {
                    const int prod = graphIndex.producerOfOutput[static_cast<size_t>(src)].first;
                    if (prod >= 0 && prod < numSlots) {
                        slotDeps[static_cast<size_t>(s)].push_back(prod);
                    }
                }
            }
        }

        // Check whether combining `group` into one parallel matmul would create a cycle in
        // `slotDeps` (which includes virtual union-of-inputs edges from all previously accepted
        // parallel matmul groups, matching TVM PR #21313).
        auto wouldCreateCycle = [&](const std::vector<int>& group) -> bool {
            std::vector<uint8_t> inGroup(static_cast<size_t>(numSlots), 0);
            for (int s : group) inGroup[static_cast<size_t>(s)] = 1;

            std::vector<uint8_t> visited(static_cast<size_t>(numSlots), 0);
            std::vector<int> stack;
            for (int s : group) {
                for (int dep : slotDeps[static_cast<size_t>(s)]) {
                    if (inGroup[static_cast<size_t>(dep)]) return true;
                    if (!visited[static_cast<size_t>(dep)]) {
                        visited[static_cast<size_t>(dep)] = 1;
                        stack.push_back(dep);
                    }
                }
            }
            while (!stack.empty()) {
                const int cur = stack.back();
                stack.pop_back();
                for (int dep : slotDeps[static_cast<size_t>(cur)]) {
                    if (inGroup[static_cast<size_t>(dep)]) return true;
                    if (!visited[static_cast<size_t>(dep)]) {
                        visited[static_cast<size_t>(dep)] = 1;
                        stack.push_back(dep);
                    }
                }
            }
            return false;
        };

        auto knownSourceRank = [&](int src) -> int {
            if (src < 0) {
                const int extIdx = -(src + 1);
                if (extIdx >= 0 && extIdx < static_cast<int>(externalInputRanks.size())) {
                    return externalInputRanks[static_cast<size_t>(extIdx)];
                }
                return -1;
            }
            if (static_cast<size_t>(src) < graphIndex.producerOfOutput.size()) {
                const auto prod = graphIndex.producerOfOutput[static_cast<size_t>(src)];
                if (prod.first >= 0 && prod.first < numSlots) {
                    const LongType* si = retainedOutputShapeInfo(slots[prod.first], prod.second);
                    if (si != nullptr) return static_cast<int>(shape::rank(si));
                }
            }
            return -1;
        };

        auto sourceProducerSlot = [&](int src) -> int {
            if (src >= 0 && static_cast<size_t>(src) < graphIndex.producerOfOutput.size()) {
                return graphIndex.producerOfOutput[static_cast<size_t>(src)].first;
            }
            return -1;
        };

        auto isParallelMatmulEligible = [&](int s) -> bool {
            if (s < 0 || s >= numSlots || fused[s]) return false;
            const NativeSlot& sl = slots[s];
            if (sl.cf.controlFlowType != CF_NONE || sl.flags.isDynamicShape || sl.frozenConstantSlot()) return false;
            const kernelspec::KernelSpec* row = slotRows[static_cast<size_t>(s)];
            if (!kernelspec::isDenseGemmRow(row) || sl.wiring.numInputs != 2 || sl.wiring.numOutputs != 1) {
                return false;
            }
            kernelspec::MatmulGemmFlags gemmFlags;
            if (!kernelspec::matmulGemmFlags(sl, gemmFlags) || gemmFlags.serialFma || gemmFlags.transposeZ ||
                gemmFlags.alpha != 1.0 || gemmFlags.beta != 0.0) {
                return false;
            }
            const int lhsSrc = sl.wiring.inputSourceIndices[0];
            const int rhsSrc = sl.wiring.inputSourceIndices[1];
            if (lhsSrc == rhsSrc) return false;
            // TVM PR #21407: require a rank-2 tensor weight on the RHS (never a scalar/vector
            // or non-tensor) and a rank >= 2 LHS activation tensor whenever ranks are known.
            const int lhsRank = knownSourceRank(lhsSrc);
            const int rhsRank = knownSourceRank(rhsSrc);
            if (lhsRank >= 0 && lhsRank < 2) return false;
            if (rhsRank >= 0 && rhsRank != 2) return false;
            return true;
        };

        auto sameParallelMatmulContract = [&](int a, int b) -> bool {
            kernelspec::MatmulGemmFlags fa, fb;
            if (!kernelspec::matmulGemmFlags(slots[a], fa) || !kernelspec::matmulGemmFlags(slots[b], fb)) {
                return false;
            }
            return slots[a].wiring.inputSourceIndices[0] == slots[b].wiring.inputSourceIndices[0] &&
                   slots[a].targetDeviceId == slots[b].targetDeviceId &&
                   fa.transposeA == fb.transposeA &&
                   fa.transposeB == fb.transposeB &&
                   fa.transposeZ == fb.transposeZ &&
                   fa.alpha == fb.alpha &&
                   fa.beta == fb.beta &&
                   slots[a].args.numDArgs == 0 &&
                   slots[b].args.numDArgs == 0;
        };

        for (int i = 0; i < numSlots; ++i) {
            if (!isParallelMatmulEligible(i)) continue;
            std::vector<int> group = {i};
            for (int j = i + 1; j < numSlots && static_cast<int>(group.size()) < MAX_PARALLEL_MATMUL; ++j) {
                if (!isParallelMatmulEligible(j)) continue;
                if (!sameParallelMatmulContract(i, j)) continue;
                // Every member's RHS weight must already be available before headSlot (`i`) executes
                // so lowering the combined GEMM at `i` never reads an uncomputed internal weight.
                const int rhsProd = sourceProducerSlot(slots[j].wiring.inputSourceIndices[1]);
                if (rhsProd >= i) continue;
                group.push_back(j);
                if (wouldCreateCycle(group)) {
                    DSP_DIAG(FUSION,
                             "parallel matmul: skipping slot %d for group starting at %d (dependency cycle)",
                             j, i);
                    group.pop_back();
                }
            }
            if (group.size() < 2) continue;

            // TVM PR #21408: detect a downstream concat slot that immediately reassembles
            // all parallel matmul outputs along the trailing axis (`-1` or `lhsRank - 1`).
            // If found, reorder `group` to match the concat's input order (safe because all
            // members share the cycle-checked closure) so the merged GEMM writes the concat
            // output directly with zero split+concat overhead.
            int trailingConcatSlot = -1;
            bool elideBranchOutputs = false;
            const int lhsRank = knownSourceRank(slots[i].wiring.inputSourceIndices[0]);
            std::unordered_map<int, int> outSlotToMember;
            for (int s : group) {
                outSlotToMember[slots[s].wiring.outputSlotIndices[0]] = s;
            }
            for (int c = group.back() + 1; c < numSlots; ++c) {
                if (fused[c]) continue;
                const NativeSlot& cs = slots[c];
                if (!cs.hasOpTrait(sd::ops::OP_TRAIT_CONCAT)) continue;
                if (cs.wiring.numOutputs != 1 || cs.targetDeviceId != slots[i].targetDeviceId ||
                    cs.cf.controlFlowType != CF_NONE || cs.flags.isDynamicShape || cs.frozenConstantSlot() ||
                    cs.flags.outputShapeDependsOnInputValues) {
                    continue;
                }
                if (cs.wiring.numInputs != static_cast<int>(group.size()) || cs.args.numIArgs < 1) continue;
                const LongType concatAxis = cs.args.iArgs[0];
                const bool trailingAxis =
                    (concatAxis == -1) || (lhsRank >= 2 && concatAxis == static_cast<LongType>(lhsRank - 1));
                if (!trailingAxis) continue;

                std::vector<int> orderedGroup;
                orderedGroup.reserve(group.size());
                std::unordered_set<int> seenMembers;
                bool exactBijection = true;
                for (int k = 0; k < cs.wiring.numInputs; ++k) {
                    auto it = outSlotToMember.find(cs.wiring.inputSourceIndices[k]);
                    if (it == outSlotToMember.end() || !seenMembers.insert(it->second).second) {
                        exactBijection = false;
                        break;
                    }
                    orderedGroup.push_back(it->second);
                }
                if (!exactBijection || orderedGroup.size() != group.size()) continue;

                // All member outputs are consumed by `c`; if every branch has consumerCount == 1
                // (remember consumerCounts includes requestedOutputSlots), no split is needed at all.
                bool allSolelyFedToConcat = true;
                for (int s : orderedGroup) {
                    const int outIdx = slots[s].wiring.outputSlotIndices[0];
                    auto cit = consumerCounts.find(outIdx);
                    if (cit == consumerCounts.end() || cit->second != 1) {
                        allSolelyFedToConcat = false;
                        break;
                    }
                }
                group = std::move(orderedGroup);
                trailingConcatSlot = c;
                elideBranchOutputs = allSolelyFedToConcat;
                break;
            }

            // Record virtual combined-input dependencies across all members of this accepted group
            // so later parallel matmul groups cannot introduce a cross-group cycle.
            std::vector<int> combinedDeps;
            for (int s : group) {
                for (int dep : slotDeps[static_cast<size_t>(s)]) {
                    if (std::find(combinedDeps.begin(), combinedDeps.end(), dep) == combinedDeps.end()) {
                        combinedDeps.push_back(dep);
                    }
                }
            }
            for (int s : group) {
                slotDeps[static_cast<size_t>(s)] = combinedDeps;
                fused[s] = true;
            }
            if (trailingConcatSlot >= 0) {
                fused[trailingConcatSlot] = true;
            }

            FusionCandidate candidate;
            candidate.startSlot = *std::min_element(group.begin(), group.end());
            candidate.endSlot = trailingConcatSlot >= 0 ? trailingConcatSlot
                                                        : *std::max_element(group.begin(), group.end());
            candidate.type = FusionCandidate::PARALLEL_MATMUL;
            candidate.slotIndices = std::move(group);
            candidate.chainLength = static_cast<int>(candidate.slotIndices.size());
            candidate.trailingConcatSlot = trailingConcatSlot;
            candidate.elideBranchOutputs = elideBranchOutputs;
            candidates.push_back(std::move(candidate));
        }
    }

    // Pass 1: Detect element-wise chains
    DSP_DIAG(FUSION, "detectFusions: pass 1 — element-wise chain detection");
    for (int i = 0; i < numSlots; i++) {
        if (fused[i]) continue;
        // A head is a single-output op whose output has its input's shape (isElementwiseSlot).
        if (!isElementwiseSlot(slots[i], &shapeFacts)) continue;

        // Try to extend a chain starting at slot i
        std::vector<int> chain;
        chain.push_back(i);
        int current = i;

        while (chain.size() < static_cast<size_t>(MAX_CHAIN_LENGTH)) {
            int outputIdx = slots[current].wiring.outputSlotIndices[0];

            // Find the next slot that consumes this output
            int nextSlot = nextUnfusedConsumerSlot(graphIndex, fused, current, outputIdx);

            if (nextSlot < 0) break;  // No consumer found

            // Check fusibility
            if (!canChainAfter(slots[current], slots[nextSlot], outputIdx, shapeFacts)) break;
            if (!isOnlyConsumedOnce(consumerCounts, slots, numSlots, current)) break;
            if (slots[nextSlot].wiring.numOutputs != 1) break;

            chain.push_back(nextSlot);
            current = nextSlot;
        }

        // Only create a fusion candidate if chain has >= 2 ops
        if (chain.size() >= 2) {
            DSP_DIAG(FUSION, "pass 1: element-wise chain [%d-%d] length=%d head=%s",
                      chain.front(), chain.back(), (int)chain.size(),
                      slots[chain.front()].ident.opName.c_str());
            FusionCandidate candidate;
            candidate.startSlot = chain.front();
            candidate.endSlot = chain.back();
            candidate.type = FusionCandidate::ELEMENTWISE_CHAIN;
            candidate.slotIndices = chain;
            candidate.chainLength = static_cast<int>(chain.size());

            candidates.push_back(candidate);

            // Mark all slots in this chain as fused
            for (int idx : chain) {
                fused[idx] = true;
            }
        }
    }

    // Pass 2: Reduction epilogue fusion (complements Pass 4 with isOnlyConsumedOnce + isFusedChainTail)
    fuseReductionEpilogues(slots, numSlots, fused, consumerCounts, shapeFacts);

    // Pass 3: Normalization epilogue fusion (complements Pass 5 with isOnlyConsumedOnce + isFusedChainTail)
    fuseNormalizationEpilogues(slots, numSlots, fused, consumerCounts, shapeFacts);

    // Pass 4: Detect bias+activation patterns (add -> relu/sigmoid/tanh/gelu)
    DSP_DIAG(FUSION, "detectFusions: pass 4 — bias+activation pattern detection");
    for (int i = 0; i < numSlots - 1; i++) {
        if (fused[i]) continue;

        if (!opNameEquals(slots[i], "add")) continue;
        if (slots[i].wiring.numOutputs != 1) continue;
        if (!isOnlyConsumedOnce(consumerCounts, slots, numSlots, i)) continue;

        int outputIdx = slots[i].wiring.outputSlotIndices[0];
        if (outputIdx < 0 || static_cast<size_t>(outputIdx) >= graphIndex.consumersOfOutput.size()) continue;

        // Find activation consuming this add's output
        for (int j : graphIndex.consumersOfOutput[static_cast<size_t>(outputIdx)]) {
            if (j <= i || fused[j]) continue;
            if (!slotHasTrait(slots[j], sd::ops::OP_TRAIT_ACTIVATION)) continue;
            if (slots[j].wiring.numInputs != 1) continue;
            if (slots[j].wiring.inputSourceIndices[0] != outputIdx) continue;

            FusionCandidate candidate;
            candidate.startSlot = i;
            candidate.endSlot = j;
            candidate.type = FusionCandidate::BIAS_ACTIVATION;
            candidate.slotIndices = {i, j};
            candidate.chainLength = 2;

            candidates.push_back(candidate);
            fused[i] = true;
            fused[j] = true;
            break;
        }
    }

    // Pass 6: Detect reduction → element-wise chains (e.g., reduce_sum → sqrt for norm)
    DSP_DIAG(FUSION, "detectFusions: pass 6 — reduction+element-wise chain detection");
    for (int i = 0; i < numSlots; i++) {
        if (fused[i]) continue;
        if (!isReductionSlot(slots[i])) continue;
        if (slots[i].wiring.numOutputs != 1) continue;

        auto chain = extendElementwiseChain(i, slots, numSlots, fused, consumerCounts, shapeFacts);
        if (chain.size() >= 2) {
            FusionCandidate candidate;
            candidate.startSlot = chain.front();
            candidate.endSlot = chain.back();
            candidate.type = FusionCandidate::ELEMENTWISE_CHAIN;
            candidate.slotIndices = chain;
            candidate.chainLength = static_cast<int>(chain.size());
            candidates.push_back(candidate);
            for (int idx : chain) fused[idx] = true;
        }
    }

    // Pass 7: Detect normalization → element-wise chains (e.g., softmax → log)
    DSP_DIAG(FUSION, "detectFusions: pass 7 — normalization+element-wise chain detection");
    for (int i = 0; i < numSlots; i++) {
        if (fused[i]) continue;
        if (!isNormalizationSlot(slots[i])) continue;
        if (slots[i].wiring.numOutputs != 1) continue;

        auto chain = extendElementwiseChain(i, slots, numSlots, fused, consumerCounts, shapeFacts);
        if (chain.size() >= 2) {
            FusionCandidate candidate;
            candidate.startSlot = chain.front();
            candidate.endSlot = chain.back();
            candidate.type = FusionCandidate::ELEMENTWISE_CHAIN;
            candidate.slotIndices = chain;
            candidate.chainLength = static_cast<int>(chain.size());
            candidates.push_back(candidate);
            for (int idx : chain) fused[idx] = true;
        }
    }

    // Pass 8: Detect softmax compound patterns (reduce_max → sub → exp → reduce_sum → div)
    DSP_DIAG(FUSION, "detectFusions: pass 8 — softmax compound pattern detection");
    for (int i = 0; i < numSlots - 4; i++) {
        if (fused[i]) continue;
        if (!opNameEquals(slots[i], "reduce_max")) continue;
        if (slots[i].wiring.numOutputs != 1) continue;

        int out0 = slots[i].wiring.outputSlotIndices[0];
        if (out0 < 0 || static_cast<size_t>(out0) >= graphIndex.consumersOfOutput.size()) continue;
        // Find sub consuming reduce_max output
        int subSlot = -1;
        for (int j : graphIndex.consumersOfOutput[static_cast<size_t>(out0)]) {
            if (j <= i || fused[j]) continue;
            if (!opNameEquals(slots[j], "subtract")) continue;
            subSlot = j;
            break;
        }
        if (subSlot < 0) continue;

        int outSub = slots[subSlot].wiring.outputSlotIndices[0];
        if (outSub < 0 || static_cast<size_t>(outSub) >= graphIndex.consumersOfOutput.size()) continue;
        // Find exp consuming sub output
        int expSlot = -1;
        for (int j : graphIndex.consumersOfOutput[static_cast<size_t>(outSub)]) {
            if (j <= subSlot || fused[j]) continue;
            if (!opNameEquals(slots[j], "exp")) continue;
            if (slots[j].wiring.numInputs >= 1 && slots[j].wiring.inputSourceIndices[0] == outSub) {
                expSlot = j;
                break;
            }
        }
        if (expSlot < 0) continue;

        int outExp = slots[expSlot].wiring.outputSlotIndices[0];
        if (outExp < 0 || static_cast<size_t>(outExp) >= graphIndex.consumersOfOutput.size()) continue;
        // Find reduce_sum consuming exp output
        int sumSlot = -1;
        for (int j : graphIndex.consumersOfOutput[static_cast<size_t>(outExp)]) {
            if (j <= expSlot || fused[j]) continue;
            if (!opNameEquals(slots[j], "reduce_sum")) continue;
            if (slots[j].wiring.numInputs >= 1 && slots[j].wiring.inputSourceIndices[0] == outExp) {
                sumSlot = j;
                break;
            }
        }
        if (sumSlot < 0) continue;

        int outSum = slots[sumSlot].wiring.outputSlotIndices[0];
        if (outSum < 0 || static_cast<size_t>(outSum) >= graphIndex.consumersOfOutput.size()) continue;
        // Find div consuming exp and sum outputs
        int divSlot = -1;
        for (int j : graphIndex.consumersOfOutput[static_cast<size_t>(outSum)]) {
            if (j <= sumSlot || fused[j]) continue;
            if (!opNameEquals(slots[j], "divide")) continue;
            bool hasExp = false, hasSum = false;
            for (int k = 0; k < slots[j].wiring.numInputs; k++) {
                if (slots[j].wiring.inputSourceIndices[k] == outExp) hasExp = true;
                if (slots[j].wiring.inputSourceIndices[k] == outSum) hasSum = true;
            }
            if (hasExp && hasSum) { divSlot = j; break; }
        }
        if (divSlot < 0) continue;

        // Only the pattern's own consumers may read the intermediates: exp's
        // output feeds reduce_sum and divide, the others feed one member each.
        auto consumersOf = [&consumerCounts](int output) {
            auto it = consumerCounts.find(output);
            return it == consumerCounts.end() ? 0 : it->second;
        };
        if (consumersOf(outSub) != 1 || consumersOf(outExp) != 2 || consumersOf(outSum) != 1) continue;

        // Found softmax compound pattern!
        std::vector<int> chain = {i, subSlot, expSlot, sumSlot, divSlot};
        FusionCandidate candidate;
        candidate.startSlot = chain.front();
        candidate.endSlot = chain.back();
        candidate.type = FusionCandidate::ELEMENTWISE_CHAIN;
        candidate.slotIndices = chain;
        candidate.chainLength = static_cast<int>(chain.size());
        candidates.push_back(candidate);
        for (int idx : chain) fused[idx] = true;

        DSP_DIAG(FUSION, "detected softmax compound pattern, slots %d-%d",
                  chain.front(), chain.back());
    }

    // Sort by startSlot for deterministic ordering
    std::sort(candidates.begin(), candidates.end(),
              [](const FusionCandidate& a, const FusionCandidate& b) {
                  return a.startSlot < b.startSlot;
              });

    // Summary: count by type
    int numElemChain = 0, numBiasAct = 0, numMatmulBias = 0, numConvBias = 0, numNormAct = 0, numParallelMatmul = 0;
    for (const auto& c : candidates) {
        switch (c.type) {
            case FusionCandidate::ELEMENTWISE_CHAIN: numElemChain++; break;
            case FusionCandidate::BIAS_ACTIVATION: numBiasAct++; break;
            case FusionCandidate::MATMUL_BIAS_ACTIVATION: numMatmulBias++; break;
            case FusionCandidate::CONVOLUTION_BIAS_ACTIVATION: numConvBias++; break;
            case FusionCandidate::NORM_ACTIVATION: numNormAct++; break;
            case FusionCandidate::PARALLEL_MATMUL: numParallelMatmul++; break;
        }
    }
    DSP_DIAG(FUSION,
             "detectFusions: END %d candidates (elemChain=%d biasAct=%d matmulBias=%d convBias=%d normAct=%d parallelMatmul=%d)",
             (int)candidates.size(), numElemChain, numBiasAct, numMatmulBias, numConvBias, numNormAct, numParallelMatmul);

    return candidates;
}

#if NOT_EXCLUDED(OP_fused_elementwise_chain)
static_assert(MAX_FUSED_CHAIN == sd::ops::helpers::FUSED_CHAIN_MAX_OPS,
              "FusedChain metadata and the fused kernel must agree on the chain length");

// A fused member must compute exactly what its slot computes eagerly: the eager
// op's functor with the eager parameters, the chain value as the functor's first
// operand, rounded to the storage type. The tables below list only ops whose
// eager kernel is that functor; every other op keeps its own slot.
struct FusedMember {
    int code = -1;
    int secondarySource = FusionPass::FUSED_NO_SECONDARY_SOURCE;
    int8_t policy = FUSED_SECONDARY_NONE;
    // Valid only when policy == FUSED_SECONDARY_CONSTANT: a secondary with no
    // wired array (e.g. relu6's threshold, admitted from a tArg). Consumed
    // the same way a wired secondary is, through fusedChainStep's `s`.
    double secondaryConstant = 0.0;
    bool hasClip = false;
    double clipMin = 0.0;
    double clipMax = 0.0;
};

// The FusedBindingProfile naming rowName as its target or as one of its
// extraTargets (KernelSpec.h's FusedBindingProfile, bound by
// KernelSpecFusedMembers.cpp): the one place a fused member's code comes from,
// for a declarable's row and a legacy tuple's row alike, never a name or opNum
// table.
static bool fusedProfileOfRow(const std::string& rowName, kernelspec::FusedBindingProfile* profile) {
    for (const auto& bound : kernelspec::KernelSpecRegistry::getInstance().fusedBindings()) {
        if (bound.target != rowName &&
            std::find(bound.extraTargets.begin(), bound.extraTargets.end(), rowName) == bound.extraTargets.end())
            continue;
        *profile = bound;
        return true;
    }
    return false;
}

// A two-input member's code: its row's profile. Both operands are wired
// tensors, so no operand is bound from a tArg; whether the code reads the
// second one as its secondary is resolveFusedMember's binary check.
static int metaFusedBinaryCode(const kernelspec::KernelSpec* row) {
    kernelspec::FusedBindingProfile profile;
    if (row == nullptr || !fusedProfileOfRow(row->name, &profile)) return -1;
    return profile.code;
}

// Row-derived unary activation code (ADR-0141 Sec.1): for every row name the
// registry binds a FUSED_* code to (as its primary target or as an extraTarget
// -- KernelSpec.h's FusedBindingProfile -- a row stating the same math as the
// code's target, e.g. "selu" alongside "transform_strict/SELU"), the code and
// any required constant match come from that FusedBindingProfile, never from a
// name, an opNum or a code-identity comparison. The slot's row is
// kernelspec::metaOpRow(slot): a legacy tuple's findLegacy row, a declarable's
// descriptor row. softsign/softplus/selu/hardtanh/relu6,
// the legacy scalar/RELU, scalar/ELU, scalar/MaxPairwise, scalar/MinPairwise
// and transform_same/ClipByValue resolve here as extraTargets
// (KernelSpecFusedMembers.cpp's registerFusedExtraTargetKernelSpecs, run after
// registerOpTableKernelSpecs).
//
// Every operand role other than the chain value is resolved the same way: the
// role says what the member does with the operand, and the slot's own row says
// which tArg (or row default) holds it (kernelspec::metaFusedOperandTArgValue,
// profile position -> the row's operand). No role assumes a tArg position or
// which of the profile's lists states it.
//  - FIXED: a constant the member hard-codes (relu's threshold +0, elu's alpha
//    1); the value the call binds must equal it, sign of zero included.
//  - SECONDARY: fusedChainStep's `s` (relu6's threshold, a leaky alpha, a legacy
//    ScalarMax's scalar). This function is only reached for a slot wired with one
//    input, so there is no second wired array for `s`; the bound value is
//    captured as the member's FUSED_SECONDARY_CONSTANT.
//  - CLIP_MIN / CLIP_MAX: the run's one bound pair (clipbyvalue's inputs 1 and
//    2, tArgs 0 and 1), captured into the member (hasClip/clipMin/clipMax),
//    which buildFusedRuns keeps to one pair per run and fusedChainUnsupportedReason
//    requires at execution. A clip resolved without them would be refused there
//    ("FUSED_CLIP at member m needs clipMin and clipMax") and the run defused.
// An operand the call does not bind (a tensor position, a missing required tArg)
// cannot be captured by a one-input member, so the slot is not one.
static int metaFusedUnaryCode(const std::string& name, const NativeSlot& slot, FusedMember& member) {
    using namespace sd::ops::helpers;
    kernelspec::FusedBindingProfile profile;
    if (!fusedProfileOfRow(name, &profile)) return -1;
    const kernelspec::KernelSpec* row = kernelspec::KernelSpecRegistry::getInstance().find(name);
    if (row == nullptr) return -1;
    const int numT = slot.args.tArgs == nullptr ? 0 : slot.args.numTArgs;
    bool hasClipMin = false, hasClipMax = false, hasSecondary = false;
    double clipMin = 0.0, clipMax = 0.0, secondary = 0.0;
    const size_t positions = profile.inputs.size() + profile.scalars.size();
    for (size_t position = 0; position < positions; ++position) {
        const kernelspec::FusedOperandBinding& binding =
            position < profile.inputs.size() ? profile.inputs[position]
                                             : profile.scalars[position - profile.inputs.size()];
        if (binding.role == kernelspec::FusedOperandRole::CHAIN_VALUE) continue;
        double value = 0.0;
        if (!kernelspec::metaFusedOperandTArgValue(row, position, slot.wiring.numInputs, slot.args.tArgs, numT,
                                                   &value))
            return -1;
        switch (binding.role) {
            case kernelspec::FusedOperandRole::FIXED:
                if (value != binding.value || std::signbit(value) != std::signbit(binding.value)) return -1;
                break;
            case kernelspec::FusedOperandRole::SECONDARY:
                if (std::isnan(value)) return -1;
                hasSecondary = true;
                secondary = value;
                break;
            case kernelspec::FusedOperandRole::CLIP_MIN:
                hasClipMin = true;
                clipMin = value;
                break;
            case kernelspec::FusedOperandRole::CLIP_MAX:
                hasClipMax = true;
                clipMax = value;
                break;
            default:
                return -1;
        }
    }
    if (hasClipMin != hasClipMax) return -1;
    if (hasClipMin) {
        // clip_by_value.cpp's tArg branch requires left < right, NaN refused; so does
        // fusedChainUnsupportedReason.
        if (!(clipMin < clipMax)) return -1;
        member.hasClip = true;
        member.clipMin = clipMin;
        member.clipMax = clipMax;
    }
    if (hasSecondary) {
        member.policy = FUSED_SECONDARY_CONSTANT;
        member.secondaryConstant = secondary;
    }
    return profile.code;
}

/**
 * Resolves one chain member. chainInput is the input that carries the chain
 * value, or -1 for a run head (whose chain value is input 0).
 */
static bool resolveFusedMember(const NativeSlot& slot, int chainInput, FusedMember& member) {
    using namespace sd::ops::helpers;
    member = FusedMember{};
    if (slot.wiring.numOutputs != 1 || slot.hasValueDependentShape() || !isElementwiseSlot(slot) ||
        slot.aliasesInput()) {
        return false;
    }
    const int numInputs = slot.wiring.numInputs;
    if (numInputs < 1 || numInputs > 2 || slot.wiring.inputSourceIndices == nullptr) return false;

    int code = -1;
    int8_t policy = FUSED_SECONDARY_NONE;
    // The slot's row (metaOpRow: a legacy tuple's findLegacy row, a declarable's
    // descriptor row -- never its name, since a lowercased "Pow" is the
    // scalar/Pow row's alias), then that row's FusedBindingProfile.
    const kernelspec::KernelSpec* row = kernelspec::metaOpRow(slot);
    if (row == nullptr) return false;
    if (numInputs == 1) {
        // A legacy SCALAR op's scalar is the row's operand 1, bound from tArg 0 (metaFusedOperandTArgValue).
        code = metaFusedUnaryCode(row->name, slot, member);
    } else {
        // A two-input member's code is its row's profile; the family says how
        // input 1 is read: a legacy scalar op's y as one element, a pairwise
        // op's y at the same shape, a declarable's broadcast.
        switch (slot.legacy.legacyOpType) {
            case LEGACY_NOT_SET:
                policy = FUSED_SECONDARY_BROADCAST;
                break;
            case LEGACY_SCALAR:
                policy = FUSED_SECONDARY_SCALAR;
                break;
            case LEGACY_PAIRWISE_TRANSFORM:
                policy = FUSED_SECONDARY_SAME_SHAPE;
                break;
            default:
                return false;
        }
        code = metaFusedBinaryCode(row);
    }
    if (code < 0 || !isImplementedFusedOp(code)) return false;
    const bool binary = isBinaryFusedOp(static_cast<FusedElemOp>(code));
    if (member.policy == FUSED_SECONDARY_CONSTANT) {
        // A SECONDARY operand bound from a tArg (metaFusedUnaryCode, above:
        // relu6's threshold, a leaky alpha, a legacy ScalarMax's scalar) binds
        // the role fusedChainStep's `s` reads, but has no wired second input to
        // resolve -- the path is numInputs==1 only. member.secondaryConstant/member.policy are
        // already set; like any other unary-wired member it can only be the
        // run's head (there is no input 1 for a later member to read the
        // chain value at).
        if (numInputs != 1 || chainInput > 0) return false;
        member.code = code;
        return true;
    }
    if (binary != (numInputs == 2)) return false;

    if (binary) {
        const int src0 = slot.wiring.inputSourceIndices[0];
        const int src1 = slot.wiring.inputSourceIndices[1];
        if (chainInput <= 0) {
            // A non-head member cannot name the chain value as its secondary:
            // the intermediate is never materialised.
            if (chainInput == 0 && src0 == src1) return false;
            member.secondarySource = src1;
        } else if (chainInput == 1) {
            // A legacy scalar op reads element 0 of input 1; the chain value
            // cannot take that role.
            if (src0 == src1 || policy == FUSED_SECONDARY_SCALAR) return false;
            code = swappedBinaryFusedCode(code);
            if (code < 0) return false;
            member.secondarySource = src0;
        } else {
            return false;
        }
        member.policy = policy;
    } else if (chainInput > 0) {
        return false;
    }
    member.code = code;
    return true;
}

static void commitFusedRun(NativeSlot* slots, const std::vector<int>& run,
                           const std::vector<FusedMember>& members) {
    FusedChain& chain = slots[run.front()].fusedChain;
    chain.clearHead();
    chain.isFusedChainHead = true;
    chain.fusedChainLength = static_cast<int>(run.size());
    for (size_t i = 0; i < run.size(); i++) {
        const FusedMember& member = members[i];
        chain.fusedChainOpCodes[i] = member.code;
        chain.fusedChainSlots[i] = run[i];
        chain.fusedChainSecondaryInputSources[i] = member.secondarySource;
        chain.fusedChainSecondaryPolicy[i] = member.policy;
        chain.fusedChainSecondaryConstant[i] = member.secondaryConstant;
        if (member.hasClip) {
            chain.fusedChainHasClip = true;
            chain.fusedChainClipMin = member.clipMin;
            chain.fusedChainClipMax = member.clipMax;
        }
    }
    for (size_t i = 1; i < run.size(); i++) slots[run[i]].fusedChain.isFusedChainTail = true;
}

/**
 * Splits a candidate chain into fused runs of 2..MAX_FUSED_CHAIN members. A
 * member extends the current run only when it consumes the previous member's
 * sole-consumer output, resolves at that input, keeps the chain's single clip
 * pair and reads a secondary that already exists when the head executes: the
 * whole run executes at the head's position, so an internal secondary must be
 * produced before the head. Anything else ends the run and may start a new one.
 */
static int buildFusedRuns(NativeSlot* slots, int numSlots, const std::vector<int>& chain,
                          const std::unordered_map<int, int>& consumerCounts,
                          const std::unordered_map<int, int>& producerOf) {
    int committed = 0;
    std::vector<int> run;
    std::vector<FusedMember> members;
    auto flush = [&]() {
        if (run.size() >= 2) {
            commitFusedRun(slots, run, members);
            committed++;
            DSP_DIAG(FUSION, "fused kernel dispatch enabled for chain slots %d-%d (%d ops)",
                     run.front(), run.back(), (int)run.size());
        }
        run.clear();
        members.clear();
    };

    for (int slotIdx : chain) {
        if (slotIdx < 0 || slotIdx >= numSlots) {
            flush();
            continue;
        }
        const NativeSlot& slot = slots[slotIdx];
        FusedMember member;
        bool extended = false;
        if (!run.empty() && run.size() < static_cast<size_t>(MAX_FUSED_CHAIN)) {
            const int prevOutput = slots[run.back()].wiring.outputSlotIndices[0];
            auto count = consumerCounts.find(prevOutput);
            int chainInput = -1;
            for (int k = 0; k < slot.wiring.numInputs; k++) {
                if (slot.wiring.inputSourceIndices[k] == prevOutput) {
                    chainInput = k;
                    break;
                }
            }
            if (count != consumerCounts.end() && count->second == 1 && chainInput >= 0 &&
                resolveFusedMember(slot, chainInput, member)) {
                bool compatible = true;
                if (member.hasClip) {
                    for (const FusedMember& earlier : members) {
                        if (earlier.hasClip &&
                            (earlier.clipMin != member.clipMin || earlier.clipMax != member.clipMax)) {
                            compatible = false;
                        }
                    }
                }
                if (compatible && member.secondarySource >= 0) {
                    auto producer = producerOf.find(member.secondarySource);
                    compatible = producer != producerOf.end() && producer->second < run.front();
                }
                if (compatible) {
                    run.push_back(slotIdx);
                    members.push_back(member);
                    extended = true;
                }
            }
        }
        if (!extended) {
            flush();
            if (resolveFusedMember(slot, -1, member)) {
                run.push_back(slotIdx);
                members.push_back(member);
            }
        }
    }
    flush();
    return committed;
}
#endif

int FusionPass::applyFusions(
        NativeSlot* slots, int numSlots,
        const std::vector<FusionCandidate>& candidates,
        const int* requestedOutputSlots, int numRequestedOutputs) {

    int applied = 0;

    DSP_DIAG(FUSION, "applyFusions: BEGIN numSlots=%d candidates=%d", numSlots, (int)candidates.size());
    if (slots == nullptr || numSlots <= 0) return 0;

    // Fused-chain metadata is derived only here. A re-freeze must not inherit a
    // chain an earlier freeze built, even when no candidate survives this time.
    // The producer epilogue record (including a dtype-pending activation) is
    // part of that metadata: a chain the earlier detection offered is re-derived
    // below or not offered at all.
    for (int s = 0; s < numSlots; s++) {
        slots[s].fusedChain.clearHead();
        slots[s].fusedChain.isFusedChainTail = false;
        slots[s].flags.ltEpilogueType = 0;
        slots[s].flags.ltEpilogue = kernelspec::EpiloguePlanRecord();
        slots[s].flags.ltEpilogueMember = 0;
        slots[s].flags.ltEpilogueBiasSourceIdx = -1;
        slots[s].flags.ltEpilogueResidualSourceIdx = INT_MIN;
        slots[s].flags.parallelMatmul.clear();
    }

    // Requested outputs are consumers: a chain must neither overwrite nor skip
    // producing a value the caller reads.
    auto consumerCounts = buildConsumerCounts(slots, numSlots);
    if (requestedOutputSlots != nullptr) {
        for (int i = 0; i < numRequestedOutputs; ++i) {
            if (requestedOutputSlots[i] >= 0) ++consumerCounts[requestedOutputSlots[i]];
        }
    }
    std::unordered_map<int, int> producerOf;
    for (int s = 0; s < numSlots; s++) {
        for (int o = 0; o < slots[s].wiring.numOutputs; o++) producerOf[slots[s].wiring.outputSlotIndices[o]] = s;
    }

    // Member i may overwrite member i-1's output only when it is that output's
    // sole consumer, computes elementwise (reads each element before writing
    // it), and the output is a buffer the producer owns rather than an alias of
    // its input or a frozen constant.
    auto enableChainInPlace = [&](const std::vector<int>& chain) {
        for (size_t i = 1; i < chain.size(); i++) {
            const int slotIdx = chain[i];
            const int prevSlotIdx = chain[i - 1];
            if (slotIdx < 0 || slotIdx >= numSlots || prevSlotIdx < 0 || prevSlotIdx >= numSlots) continue;
            NativeSlot& slot = slots[slotIdx];
            const NativeSlot& prev = slots[prevSlotIdx];
            // A control-flow op publishes an array it does not own (an Enter's input, a
            // loop Merge's carried copy), so nothing may overwrite it in place.
            // Also guard slot.aliasesInput() so a reshape/view consumer can never be
            // rewritten in place onto a live aliased buffer (TVM PR #21295).
            if (!isElementwiseSlot(slot) || slot.aliasesInput() || prev.wiring.numOutputs < 1 || prev.aliasesInput() ||
                prev.frozenConstantSlot() || prev.cf.controlFlowType != CF_NONE) {
                continue;
            }
            const int prevOutputSlot = prev.wiring.outputSlotIndices[0];
            auto count = consumerCounts.find(prevOutputSlot);
            if (count == consumerCounts.end() || count->second != 1) continue;
            for (int k = 0; k < slot.wiring.numInputs; k++) {
                if (slot.wiring.inputSourceIndices[k] == prevOutputSlot) {
                    slot.enableInPlaceFusion(k);
                    break;
                }
            }
        }
    };

    for (const auto& fusion : candidates) {
        // Multi-GPU: never fuse a chain whose slots span a device boundary. assignDevices()
        // partitions ops across GPUs by targetDeviceId, and that partition can fall in the
        // middle of a fusible elementwise run (e.g. add on dev0, tanh on dev1). Fusing across
        // the split makes the cross-device op a fused-chain TAIL, which the shape pre-pass and
        // slot executor skip for independent output allocation — leaving an uninitialized
        // NDArray that crashes at freeze/resegment (buildSegments -> estimateSlotOutputBytes).
        // Leave such ops unfused; they run as separate slots and platformMigrateSegmentInputs
        // handles the cross-device data transfer between them.
        {
            bool crossDevice = false, firstDev = true;
            int chainDev = -1;
            for (int idx : fusion.slotIndices) {
                if (idx < 0 || idx >= numSlots) continue;
                int d = slots[idx].targetDeviceId;
                if (firstDev) { chainDev = d; firstDev = false; }
                else if (d != chainDev) { crossDevice = true; break; }
            }
            if (crossDevice) {
                DSP_DIAG(FUSION, "applyFusions: SKIP cross-device fusion candidate "
                         "(slots span multiple targetDeviceId)");
                continue;
            }
        }
        switch (fusion.type) {

            case FusionCandidate::ELEMENTWISE_CHAIN: {
                if (fusion.slotIndices.size() < 2) break;
                enableChainInPlace(fusion.slotIndices);
#if NOT_EXCLUDED(OP_fused_elementwise_chain)
                buildFusedRuns(slots, numSlots, fusion.slotIndices, consumerCounts, producerOf);
#endif
                applied++;
                DSP_DIAG(FUSION, "applied ELEMENTWISE_CHAIN fusion, slots %d-%d (%d ops)",
                          fusion.startSlot, fusion.endSlot, fusion.chainLength);
                break;
            }

            case FusionCandidate::BIAS_ACTIVATION: {
                // add(x, bias) → activation(result): the activation reuses the add's buffer.
                if (fusion.slotIndices.size() != 2) break;
                const int actSlotIdx = fusion.slotIndices[1];
                if (actSlotIdx < 0 || actSlotIdx >= numSlots) break;
                enableChainInPlace(fusion.slotIndices);
                if (slots[actSlotIdx].isInPlaceFused()) {
                    applied++;
                    DSP_DIAG(FUSION, "applied BIAS_ACTIVATION fusion, slots %d-%d",
                              fusion.startSlot, fusion.endSlot);
                }
                break;
            }

            case FusionCandidate::MATMUL_BIAS_ACTIVATION:
            case FusionCandidate::CONVOLUTION_BIAS_ACTIVATION:
            case FusionCandidate::NORM_ACTIVATION: {
                // producer [-> add(bias)] [-> add(residual)] [-> activation]
                // [-> add(residual)]. enableChainInPlace always installs the
                // in-place chain (every member reuses the producer's buffer).
                // The leading in-place members the central descriptor
                // describes (resolveProducerEpilogue) carry it on every slot of
                // the chain (flags.ltEpilogue, with each member's position);
                // at execution the plan OFFERS it to the producer's vendor
                // primitive (kernelspec/MatmulEpilogueBinding.h). A member
                // skips only when the consumer that ran recorded applying it
                // in that same plan execution (NativeDynamicShapePlan_slotexec
                // .cpp's "Epilogue-elided slot skip"), so no member is ever
                // double-applied or dropped.
                //
                // NORM_ACTIVATION never carries a BIAS or RESIDUAL role (Pass 5c in
                // detectFusions never records either for it), so resolveProducerEpilogue's
                // generic role-driven walk below runs unmodified and simply never sees
                // those cases for this chain -- only EpilogueMember::ACTIVATION.
                const bool matmulChain = fusion.type == FusionCandidate::MATMUL_BIAS_ACTIVATION;
                const bool normChain = fusion.type == FusionCandidate::NORM_ACTIVATION;
                const char* label =
                    matmulChain ? "MATMUL_BIAS_ACTIVATION" : normChain ? "NORM_ACTIVATION" : "CONVOLUTION_BIAS_ACTIVATION";
                if (fusion.slotIndices.size() < 2) break;
                const int producerIdx = fusion.slotIndices[0];
                if (producerIdx < 0 || producerIdx >= numSlots) break;
                kernelspec::EpilogueProducer producer = kernelspec::EpilogueProducer::CONVOLUTION;
                if (matmulChain) {
                    if (isDenseMmulSlot(slots[producerIdx])) producer = kernelspec::EpilogueProducer::MATMUL;
                    else if (isBiasedMmulSlot(slots[producerIdx])) producer = kernelspec::EpilogueProducer::BIASED_MATMUL;
                    else break;
                } else if (normChain) {
                    if (!kernelspec::isDenseNormRow(kernelspec::metaOpRow(slots[producerIdx]))) break;
                    producer = kernelspec::EpilogueProducer::NORM;
                } else if (!kernelspec::isDenseConvRow(kernelspec::metaOpRow(slots[producerIdx]))) {
                    break;
                }
                enableChainInPlace(fusion.slotIndices);

                // Only members that really reuse the producer's buffer can be
                // elided: the offer covers the in-place prefix.
                int inPlaceMembers = 0;
                for (size_t i = 1; i < fusion.slotIndices.size(); i++) {
                    const int idx = fusion.slotIndices[i];
                    if (idx < 0 || idx >= numSlots || !slots[idx].isInPlaceFused()) break;
                    ++inPlaceMembers;
                }
                kernelspec::EpilogueDescriptor offered;
                int biasSourceIdx = INT_MIN;
                int residualSourceIdx = INT_MIN;
                int pendingActivationSlot = -1;
                int pendingResidualSlot = -1;
                int pendingResidualOperand = INT_MIN;
                const int members = resolveProducerEpilogue(slots, numSlots, fusion, inPlaceMembers, offered,
                                                            biasSourceIdx, residualSourceIdx, pendingActivationSlot,
                                                            pendingResidualSlot, pendingResidualOperand);
                const int ltType = members > 0 ? static_cast<int>(kernelspec::epilogueFamily(offered)) : 0;
                if (ltType > 0) {
                    kernelspec::EpiloguePlanRecord record = kernelspec::epiloguePlanRecord(offered);
                    record.producer = static_cast<uint8_t>(producer);
                    // A member that declined only because the producer's real output
                    // dtype was not yet known (see resolveProducerEpilogue's ACTIVATION
                    // case) is not lost here: the member slot and a possible trailing
                    // residual travel on the record so the first real offer
                    // (MatmulEpilogueBinding.h, where the producer's actual output
                    // NDArray exists) can finish classifying it and bake the completed
                    // chain back onto every slot, exactly once.
                    record.activationPending = pendingActivationSlot >= 0 ? 1 : 0;
                    record.activationPendingSlot = pendingActivationSlot;
                    record.residualPendingSlot = pendingResidualSlot;
                    record.residualPendingOperand = pendingResidualOperand;
                    // Only the producer carries the pending activation; its members
                    // hold the offered prefix.
                    kernelspec::EpiloguePlanRecord memberRecord = record;
                    memberRecord.activationPending = 0;
                    memberRecord.activationPendingSlot = -1;
                    memberRecord.residualPendingSlot = -1;
                    memberRecord.residualPendingOperand = INT_MIN;
                    const auto mark = [&](NativeSlot& s, int member) {
                        s.flags.ltEpilogueType = ltType;
                        s.flags.ltEpilogue = member == 0 ? record : memberRecord;
                        s.flags.ltEpilogueMember = member;
                        s.flags.ltEpilogueBiasSourceIdx = biasSourceIdx;
                        s.flags.ltEpilogueResidualSourceIdx = residualSourceIdx;
                    };
                    mark(slots[producerIdx], 0);
                    for (int m = 1; m <= members; m++) mark(slots[fusion.slotIndices[static_cast<size_t>(m)]], m);
                    DSP_DIAG(FUSION, "applied %s epilogue offer family=%s %s%s, slots %d-%d", label,
                             kernelspec::epilogueFamilyName(static_cast<kernelspec::EpilogueFamily>(ltType)),
                             kernelspec::epilogueDescriptorText(offered).c_str(),
                             pendingActivationSlot >= 0 ? " (activation dtype-pending)" : "", fusion.startSlot,
                             fusion.endSlot);
                } else if (pendingActivationSlot >= 0) {
                    // The activation is the chain's first member and waits for the
                    // producer's real dtype: the producer carries the pending record
                    // with family ordinal 0, so nothing is offered or elided until
                    // completePendingEpilogueActivation (NativeDynamicShapePlan_slotexec
                    // .cpp) bakes the completed chain onto the producer and its members.
                    kernelspec::EpiloguePlanRecord record = kernelspec::epiloguePlanRecord(offered);
                    record.producer = static_cast<uint8_t>(producer);
                    record.activationPending = 1;
                    record.activationPendingSlot = pendingActivationSlot;
                    record.residualPendingSlot = pendingResidualSlot;
                    record.residualPendingOperand = pendingResidualOperand;
                    NativeSlot& producerSlot = slots[producerIdx];
                    producerSlot.flags.ltEpilogueType = 0;
                    producerSlot.flags.ltEpilogue = record;
                    producerSlot.flags.ltEpilogueMember = 0;
                    producerSlot.flags.ltEpilogueBiasSourceIdx = INT_MIN;
                    producerSlot.flags.ltEpilogueResidualSourceIdx = INT_MIN;
                    DSP_DIAG(FUSION, "applied %s in-place fusion, activation slot %d dtype-pending, slots %d-%d",
                             label, pendingActivationSlot, fusion.startSlot, fusion.endSlot);
                } else {
                    DSP_DIAG(FUSION, "applied %s in-place fusion (no fused epilogue), slots %d-%d", label,
                             fusion.startSlot, fusion.endSlot);
                }
                applied++;
                break;
            }

            case FusionCandidate::PARALLEL_MATMUL: {
                const int k = static_cast<int>(fusion.slotIndices.size());
                if (k < 2 || k > MAX_PARALLEL_MATMUL) break;
                const int headSlot = *std::min_element(fusion.slotIndices.begin(), fusion.slotIndices.end());
                if (headSlot < 0 || headSlot >= numSlots) break;
                const int dev = slots[headSlot].targetDeviceId;
                bool valid = true;
                for (int s : fusion.slotIndices) {
                    if (s < 0 || s >= numSlots || slots[s].targetDeviceId != dev ||
                        slots[s].fusedChain.isFusedChainHead || slots[s].fusedChain.isFusedChainTail ||
                        slots[s].flags.ltEpilogueType > 0) {
                        valid = false;
                        break;
                    }
                }
                const int concatSlot = fusion.trailingConcatSlot;
                if (concatSlot >= 0) {
                    if (concatSlot >= numSlots || slots[concatSlot].targetDeviceId != dev ||
                        slots[concatSlot].fusedChain.isFusedChainHead ||
                        slots[concatSlot].fusedChain.isFusedChainTail ||
                        slots[concatSlot].flags.ltEpilogueType > 0) {
                        valid = false;
                    }
                }
                if (!valid) break;

                auto& headInfo = slots[headSlot].flags.parallelMatmul;
                headInfo.clear();
                headInfo.isHead = true;
                headInfo.headSlot = headSlot;
                headInfo.numMembers = k;
                for (int m = 0; m < k; ++m) {
                    headInfo.memberSlots[m] = fusion.slotIndices[static_cast<size_t>(m)];
                }
                headInfo.trailingConcatSlot = concatSlot;
                headInfo.elideBranchOutputs = (concatSlot >= 0) && fusion.elideBranchOutputs;

                for (int m = 0; m < k; ++m) {
                    const int s = fusion.slotIndices[static_cast<size_t>(m)];
                    if (s == headSlot) continue;
                    auto& memInfo = slots[s].flags.parallelMatmul;
                    memInfo.clear();
                    memInfo.isMember = true;
                    memInfo.headSlot = headSlot;
                }
                if (concatSlot >= 0) {
                    auto& catInfo = slots[concatSlot].flags.parallelMatmul;
                    catInfo.clear();
                    catInfo.isMember = true;
                    catInfo.isAbsorbedConcat = true;
                    catInfo.headSlot = headSlot;
                }
                DSP_DIAG(FUSION,
                         "applied PARALLEL_MATMUL group head=%d members=%d trailingConcat=%d elideSplit=%d",
                         headSlot, k, concatSlot, headInfo.elideBranchOutputs ? 1 : 0);
                applied++;
                break;
            }
        }
    }

    DSP_DIAG(FUSION, "applyFusions: END applied=%d of %d candidates", applied, (int)candidates.size());

    return applied;
}

}  // namespace graph
}  // namespace sd
