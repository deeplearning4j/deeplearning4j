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

#include <graph/kernelspec/DenseRecurrenceRegionMapping.h>
#include <graph/kernelspec/ProgramCallAttributes.h>

#include <stdexcept>

namespace sd {
namespace kernelspec {

namespace {
void passThroughAttribute(ProgramApiMapping& mapping, const char* name) {
  mapping.attributes.push_back(ProgramAttributeMap{name, name, ProgramAttribute{}});
}
}  // namespace

const std::vector<const char*>& denseRecurrenceAttributeReads() {
  static const std::vector<const char*> reads = {
      "dense_recurrence_operand_roles", "dense_recurrence_output_roles", "dense_recurrence_activation_ids",
      "dense_recurrence_activation_params", "dense_recurrence_clip", "dense_recurrence_flags",
      "dense_recurrence_layout"};
  return reads;
}

ProgramApiMapping denseRecurrenceRegionMapping(const std::string& api, const std::string& entry, int revision,
                                                DataType storage, DenseRecurrenceOpKind op,
                                                bool approximateTranscendental, bool preservesSubnormals,
                                                ProgramRoute route) {
  return denseRecurrenceRegionMapping(api, entry, revision, storage, storage, op, approximateTranscendental,
                                      preservesSubnormals, route);
}

ProgramApiMapping denseRecurrenceRegionMapping(const std::string& api, const std::string& entry, int revision,
                                                DataType storage, DataType compute, DenseRecurrenceOpKind op,
                                                bool approximateTranscendental, bool preservesSubnormals,
                                                ProgramRoute route) {
  ProgramApiMapping mapping;
  mapping.semantic = "DENSE_RECURRENCE/1";
  mapping.route = route;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  // See DenseRecurrenceRegionMapping.h's own comment on these two parameters: set only by vendor
  // rows whose RNN postgemm kernel builds a sigmoid gate activation through oneDNN's shared
  // jit_uni_eltwise_injector (alg_kind::eltwise_logistic), which is both a few-ULP approximation
  // (approximateTranscendental) AND, separately, a hard-zero of any subnormal result
  // (preservesSubnormals=false) instead of producing native's correctly-rounded value (ADR-0155
  // Section 9 item 5's gap, reached here through the RNN postgemm path rather than the standalone
  // eltwise primitive).
  mapping.approximateTranscendental = approximateTranscendental;
  mapping.preservesSubnormals = preservesSubnormals;
  // Unlike LAYOUT/1 or CONTRACT/1 (a fixed-position operand 0/1), DENSE_RECURRENCE's actual wired
  // operand/output count varies per call: lstmLayer's cI/Wp/bRc/seqLen operands and hL/cL outputs
  // are each independently optional (ADR-0148 v1 admission table), so no one row variant has a
  // single fixed arity the way CONCAT/SPLIT_LIKE's registered permutation does. This is exactly
  // the ADR-0159 G6 variadic case (ProgramApiMapping.variadicOperands/variadicResults doc,
  // KernelTemplates.h): every actual central operand/result for THIS call binds in order, and
  // `dense_recurrence_operand_roles`/`dense_recurrence_output_roles` (passed through below) say
  // which bound position plays which role, the same way CONVOLUTION/POOL's `roles` attribute
  // already does for its own optional bias/length/historyOutput operands.
  mapping.variadicOperands = true;
  mapping.variadicResults = true;
  mapping.computeTypes = {compute};
  mapping.storageTypes = {storage};
  const LongType stored = static_cast<LongType>(storage);
  const LongType computed = static_cast<LongType>(compute);
  // No input_storage_0/output_storage_0 constraint: those pin position 0's exact {type,
  // quantFormat} pair for a row with a KNOWN fixed operand 0 (LAYOUT/1, CONTRACT/1's left
  // operand); DENSE_RECURRENCE has no such guaranteed fixed position, so -- exactly like
  // CONVOLUTION/POOL/RESAMPLE's own dispatchProgramMetadata cases, which also project no
  // input_storage_N -- compute_type/storage_type alone pin the op's one storage dtype globally.
  // That global pin is output 0's dtype (DenseRecurrenceProgram::outputType), which native's own
  // int-x-to-FLOAT32-output promotion (lstmLayer.cpp/gru.cpp DECLARE_SHAPE_FN: output is x's dtype
  // when x is real, else FLOAT32) decouples from x's OWN dtype whenever x is admitted but
  // non-float -- storage_type alone then cannot tell a genuine `storage`-dtype call from an
  // INT32/INT64/.../UINT64 one no registration ever claimed. "dense_recurrence_x_storage" (read by
  // ROLE, through the same xSrc "dense_recurrence_operand_roles" already resolves, so it is exact
  // regardless of x's bound ordinal position this call -- RowDispatch.cpp's DENSE_RECURRENCE case)
  // closes that: `storage` is what the one operand this mapping can honestly promise -- x itself --
  // must equal, exactly as every registered row (cuDNN's HALF/FLOAT32/DOUBLE rows, oneDNN's and
  // MIOpen's FLOAT32 rows) already assumes.
  mapping.constraints = {programInts("dense_recurrence_op", {static_cast<LongType>(op)}),
                         programInts("compute_type", {computed}), programInts("storage_type", {stored}),
                         programInts("dense_recurrence_x_storage", {stored})};
  // "dense_recurrence_op" reaches decodeDenseRecurrenceRegion (callAttribute)
  // as a matched constraint (ResolvedProgramCall::constraints). Every attribute the decode reads
  // through the throwing accessors is passed through -- the same list the primitives declare.
  for (const char* name : denseRecurrenceAttributeReads()) passThroughAttribute(mapping, name);
  return mapping;
}

DenseRecurrenceRegion decodeDenseRecurrenceRegion(const ResolvedProgramCall& call) {
  DenseRecurrenceRegion region;
  const ProgramAttribute* op = callAttribute(call, "dense_recurrence_op");
  if (op == nullptr || op->integers.empty()) {
    region.reason = "the call carries no dense_recurrence_op attribute";
    return region;
  }
  region.op = static_cast<DenseRecurrenceOpKind>(op->integers[0]);

  const auto& operandRoles = callInts(call, "dense_recurrence_operand_roles");
  if (operandRoles.size() != 9) {
    region.reason = "dense_recurrence_operand_roles must carry exactly 9 roles";
    return region;
  }
  region.xInput = static_cast<int>(operandRoles[0]);
  region.hIInput = static_cast<int>(operandRoles[1]);
  region.cIInput = static_cast<int>(operandRoles[2]);
  region.wxInput = static_cast<int>(operandRoles[3]);
  region.whInput = static_cast<int>(operandRoles[4]);
  region.bInput = static_cast<int>(operandRoles[5]);
  region.bRcInput = static_cast<int>(operandRoles[6]);
  region.wpInput = static_cast<int>(operandRoles[7]);
  region.seqLenInput = static_cast<int>(operandRoles[8]);

  const auto& outputRoles = callInts(call, "dense_recurrence_output_roles");
  if (outputRoles.size() != 3) {
    region.reason = "dense_recurrence_output_roles must carry exactly 3 roles";
    return region;
  }
  region.hOutput = static_cast<int>(outputRoles[0]);
  region.hLOutput = static_cast<int>(outputRoles[1]);
  region.cLOutput = static_cast<int>(outputRoles[2]);

  const auto& activationIds = callInts(call, "dense_recurrence_activation_ids");
  if (activationIds.size() != 3) {
    region.reason = "dense_recurrence_activation_ids must carry exactly 3 ids";
    return region;
  }
  region.gateAct = static_cast<int>(activationIds[0]);
  region.cellAct = static_cast<int>(activationIds[1]);
  region.outAct = static_cast<int>(activationIds[2]);

  const auto& activationParams = callReals(call, "dense_recurrence_activation_params");
  if (activationParams.size() != 6) {
    region.reason = "dense_recurrence_activation_params must carry exactly 6 values";
    return region;
  }
  region.gateAlpha = activationParams[0]; region.gateBeta = activationParams[1];
  region.cellAlpha = activationParams[2]; region.cellBeta = activationParams[3];
  region.outAlpha = activationParams[4]; region.outBeta = activationParams[5];

  const auto& clip = callReals(call, "dense_recurrence_clip");
  if (clip.empty()) {
    region.reason = "the call carries no dense_recurrence_clip attribute";
    return region;
  }
  region.clipValue = clip[0];

  const auto& flags = callInts(call, "dense_recurrence_flags");
  if (flags.size() != 2) {
    region.reason = "dense_recurrence_flags must carry exactly 2 values (linearBeforeReset, splitBias)";
    return region;
  }
  region.linearBeforeReset = flags[0] != 0;
  region.splitBias = flags[1] != 0;

  const auto& layout = callInts(call, "dense_recurrence_layout");
  if (layout.size() != 2) {
    region.reason = "dense_recurrence_layout must carry exactly 2 values";
    return region;
  }
  region.direction = static_cast<DenseRecurrenceDirection>(layout[0]);
  region.dataFormat = static_cast<DenseRecurrenceDataFormat>(layout[1]);

  return region;
}

DenseRecurrenceNativeGates denseRecurrenceNativeGates(DenseRecurrenceOpKind op, bool splitBias) {
  DenseRecurrenceNativeGates native;
  native.splitBias = splitBias;
  switch (op) {
    case DenseRecurrenceOpKind::LSTM_LAYER:
      native.gates = 4;  // i, f, g, o
      break;
    case DenseRecurrenceOpKind::GRU:
      native.gates = 3;  // r, u, c; bRc is the candidate's hidden-GEMM bias
      native.candidateGate = 2;
      break;
    case DenseRecurrenceOpKind::ELMAN_RNN:
      native.gates = 1;
      break;
    default:
      throw std::invalid_argument("denseRecurrenceNativeGates: the recurrence op has no native gate layout");
  }
  return native;
}

int DenseRecurrenceGateLayout::biasBlocks() const {
  switch (bias) {
    case DenseRecurrenceBiasLayout::DOUBLE:
      return 2 * gates();
    case DenseRecurrenceBiasLayout::CANDIDATE_HIDDEN_BLOCK:
      return gates() + 1;
    case DenseRecurrenceBiasLayout::FOLDED:
      return gates();
  }
  return gates();
}

namespace {

void validateGateLayout(const DenseRecurrenceGateLayout& layout, const char* who) {
  const int gates = layout.gates();
  if (gates <= 0) throw std::invalid_argument(std::string(who) + ": the vendor gate layout declares no gates");
  std::vector<bool> seen(static_cast<size_t>(gates), false);
  for (int nativeGate : layout.vendorGates) {
    if (nativeGate < 0 || nativeGate >= gates || seen[static_cast<size_t>(nativeGate)])
      throw std::invalid_argument(std::string(who) + ": the vendor gate order is not a permutation of the native gates");
    seen[static_cast<size_t>(nativeGate)] = true;
  }
}

bool identityGateOrder(const DenseRecurrenceGateLayout& layout) {
  for (int s = 0; s < layout.gates(); ++s)
    if (layout.vendorGates[static_cast<size_t>(s)] != s) return false;
  return true;
}

// The nOut-element block `block` of direction `direction` of a bias vector holding `blocksPerDirection`
// blocks per direction: rank 1 [D * blocksPerDirection * nOut] or rank 2 [D, blocksPerDirection * nOut].
// A view; the caller deletes it.
NDArray* biasBlockView(NDArray* array, LongType direction, LongType block, LongType blocksPerDirection,
                       LongType nOut) {
  if (array->rankOf() == 1) {
    const LongType start = (direction * blocksPerDirection + block) * nOut;
    return (*array)(std::vector<LongType>{start, start + nOut});
  }
  return (*array)(std::vector<LongType>{direction, direction + 1, block * nOut, (block + 1) * nOut});
}

}  // namespace

NDArray* packDenseRecurrenceWeights(NDArray* weights, const DenseRecurrenceGateLayout& layout) {
  validateGateLayout(layout, "packDenseRecurrenceWeights");
  if (weights == nullptr) throw std::invalid_argument("packDenseRecurrenceWeights: no weights");
  const int rank = weights->rankOf();
  if (rank != 2 && rank != 3)
    throw std::invalid_argument("packDenseRecurrenceWeights: weights must be [inner, G*nOut] or [D, inner, G*nOut]");
  const LongType gates = layout.gates();
  if (weights->sizeAt(-1) % gates != 0)
    throw std::invalid_argument("packDenseRecurrenceWeights: the last weight axis is not a multiple of the gate count");
  const LongType nOut = weights->sizeAt(-1) / gates;
  const bool gateRows = layout.orientation == DenseRecurrenceMatrixOrientation::GATE_ROWS;

  NDArray* oriented = weights;
  if (gateRows) {
    if (rank == 3) {
      std::vector<LongType> dims = {0, 2, 1};
      oriented = weights->permute(dims, false, false);
    } else {
      oriented = weights->transpose();
    }
  }

  NDArray* packed = nullptr;
  if (identityGateOrder(layout)) {
    packed = oriented->dup('c');
  } else {
    std::vector<LongType> shape;
    for (int axis = 0; axis < rank; ++axis) shape.push_back(oriented->sizeAt(axis));
    packed = new NDArray('c', shape, weights->dataType(), weights->getContext());
    const int gateAxis = gateRows ? rank - 2 : rank - 1;
    for (LongType s = 0; s < gates; ++s) {
      const LongType nativeGate = layout.vendorGates[static_cast<size_t>(s)];
      std::vector<LongType> dstRange(static_cast<size_t>(2 * rank), 0);
      std::vector<LongType> srcRange(static_cast<size_t>(2 * rank), 0);
      dstRange[static_cast<size_t>(2 * gateAxis)] = s * nOut;
      dstRange[static_cast<size_t>(2 * gateAxis + 1)] = (s + 1) * nOut;
      srcRange[static_cast<size_t>(2 * gateAxis)] = nativeGate * nOut;
      srcRange[static_cast<size_t>(2 * gateAxis + 1)] = (nativeGate + 1) * nOut;
      NDArray* dst = (*packed)(dstRange);
      NDArray* src = (*oriented)(srcRange);
      dst->assign(src);
      delete dst;
      delete src;
    }
  }
  if (oriented != weights) delete oriented;
  return packed;
}

NDArray* packDenseRecurrenceBias(NDArray* b, NDArray* bRc, NDArray* weights, const DenseRecurrenceNativeGates& native,
                                 const DenseRecurrenceGateLayout& layout) {
  validateGateLayout(layout, "packDenseRecurrenceBias");
  if (weights == nullptr) throw std::invalid_argument("packDenseRecurrenceBias: no weights to size the bias from");
  const int rank = weights->rankOf();
  if (rank != 2 && rank != 3)
    throw std::invalid_argument("packDenseRecurrenceBias: weights must be [inner, G*nOut] or [D, inner, G*nOut]");
  const LongType gates = layout.gates();
  if (native.gates != gates)
    throw std::invalid_argument("packDenseRecurrenceBias: the vendor layout and the native op disagree on the gate count");
  if (weights->sizeAt(-1) % gates != 0)
    throw std::invalid_argument("packDenseRecurrenceBias: the last weight axis is not a multiple of the gate count");
  const LongType nOut = weights->sizeAt(-1) / gates;
  const LongType directions = rank == 3 ? weights->sizeAt(0) : 1;
  const LongType nativeBlocks = native.splitBias ? 2 * gates : gates;
  const LongType blocks = layout.biasBlocks();

  if (b != nullptr) {
    if (b->rankOf() > 2 || b->lengthOf() != directions * nativeBlocks * nOut ||
        (b->rankOf() == 2 && b->sizeAt(0) != directions))
      throw std::invalid_argument("packDenseRecurrenceBias: b is not [D, " + std::to_string(nativeBlocks) + " * nOut]");
  }
  if (bRc != nullptr) {
    if (native.candidateGate < 0)
      throw std::invalid_argument("packDenseRecurrenceBias: the native op has no candidate hidden bias");
    if (bRc->rankOf() > 2 || bRc->lengthOf() != nOut)
      throw std::invalid_argument("packDenseRecurrenceBias: bRc is not [nOut]");
  }
  if (layout.bias == DenseRecurrenceBiasLayout::CANDIDATE_HIDDEN_BLOCK) {
    if (native.candidateGate < 0)
      throw std::invalid_argument("packDenseRecurrenceBias: a candidate hidden-bias layout needs a native candidate gate");
    if (native.splitBias && b != nullptr)
      throw std::invalid_argument(
          "packDenseRecurrenceBias: a candidate hidden-bias layout cannot hold a hidden bias for every gate");
  }

  std::vector<LongType> shape = directions == 1 ? std::vector<LongType>{blocks * nOut}
                                                : std::vector<LongType>{directions, blocks * nOut};
  NDArray* packed = new NDArray('c', shape, weights->dataType(), weights->getContext());
  packed->nullify();

  for (LongType d = 0; d < directions; ++d) {
    for (LongType s = 0; s < gates; ++s) {
      const LongType nativeGate = layout.vendorGates[static_cast<size_t>(s)];
      NDArray* input = b != nullptr ? biasBlockView(b, d, nativeGate, nativeBlocks, nOut) : nullptr;
      NDArray* hidden = nullptr;
      if (native.splitBias && b != nullptr)
        hidden = biasBlockView(b, d, gates + nativeGate, nativeBlocks, nOut);
      else if (bRc != nullptr && nativeGate == native.candidateGate)
        hidden = biasBlockView(bRc, 0, 0, 1, nOut);

      NDArray* inputSlot = biasBlockView(packed, d, s, blocks, nOut);
      if (layout.bias == DenseRecurrenceBiasLayout::FOLDED && input != nullptr && hidden != nullptr) {
        NDArray* sum = (*input) + (*hidden);
        inputSlot->assign(sum);
        delete sum;
      } else if (input != nullptr) {
        inputSlot->assign(input);
      } else if (layout.bias == DenseRecurrenceBiasLayout::FOLDED && hidden != nullptr) {
        inputSlot->assign(hidden);
      }
      delete inputSlot;

      if (hidden != nullptr && layout.bias != DenseRecurrenceBiasLayout::FOLDED) {
        // DOUBLE: the gate's own hidden block; CANDIDATE_HIDDEN_BLOCK: the one trailing block (validated
        // above to be the candidate's).
        const LongType hiddenBlock = layout.bias == DenseRecurrenceBiasLayout::DOUBLE ? gates + s : gates;
        NDArray* hiddenSlot = biasBlockView(packed, d, hiddenBlock, blocks, nOut);
        hiddenSlot->assign(hidden);
        delete hiddenSlot;
      }
      delete input;
      delete hidden;
    }
  }
  return packed;
}

}  // namespace kernelspec
}  // namespace sd
