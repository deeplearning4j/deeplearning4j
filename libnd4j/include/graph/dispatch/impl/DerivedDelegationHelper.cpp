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

#include <graph/dispatch/DerivedDelegationHelper.h>
#include <graph/dispatch/NormContractSlot.h>

#include <array/DataTypeUtils.h>
#include <graph/DspDiagnostics.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/RegistrationProbeDiagnosticsScope.h>
#include <graph/NativeSlotRegion.h>
#include <graph/dispatch/ConstantSourceInput.h>
#include <graph/kernelspec/ContractRegion.h>
#include <graph/kernelspec/ConvolutionContract.h>
#include <graph/kernelspec/EpilogueDescriptor.h>
#include <graph/dispatch/DelegationBackend.h>
#include <graph/dispatch/DelegationCompletion.h>
#include <graph/kernelspec/DelegationVendorOpList.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/dispatch/EagerTranslation.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/NativeTypePolicy.h>
#include <graph/kernelspec/NormContract.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/ProgramApiMappingCheck.h>
#include <graph/kernelspec/ProgramCallAttributes.h>
#include <graph/kernelspec/VendorEdgeFacts.h>
#include <graph/kernelspec/RecurrentLayerContract.h>
#include <graph/dispatch/RecurrentLayerContractSlot.h>
#include <graph/kernelspec/RuntimeScalar.h>
#include <graph/reference/DelegationValueSweep.h>
#include <graph/reference/ReferenceSampleInstance.h>
#include <exceptions/ErrorContextProbeGuard.h>
#include <graph/kernelspec/ContractRegion.h>
#include <graph/kernelspec/EpilogueDescriptor.h>
#include <helpers/MmulHelper.h>
#include <helpers/logger.h>
#include <memory/MemoryUtils.h>
#include <ops/declarable/HelperAdmissionScope.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelperLegacy.h>
#include <ops/declarable/PlatformHelperProviders.h>
#include <ops/declarable/platform/VendorNativeFixup.h>
#include <system/config/DispatchEpoch.h>
#include <system/env_functions.h>

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace sd {
namespace kernelspec {

namespace {
// An eager helper replaces the whole op, so the resolved call must write
// every one of the op's outputs; a region covering fewer (moments' mean
// without its variance) would leave the rest unwritten.
std::string uncoveredOutput(const ResolvedProgramCall& call, size_t outputCount) {
  for (size_t k = 0; k < outputCount; ++k)
    if (std::find(call.outputs.begin(), call.outputs.end(), static_cast<int>(k)) == call.outputs.end())
      return "the resolved call does not write output " + std::to_string(k);
  return {};
}

// The output arity THIS call writes, stated by the op's own contract. The
// descriptor's count is only the op's minimum: an op with optional output
// roles writes an extra output exactly when the operand that implies it is
// bound (conv2d_bp / deconv2d_bp / depthwise_conv2d_bp / conv3dnew_bp declare
// 2 and write gradB as output 2 when the bias role is bound; sconv2d_bp adds
// the pointwise and bias gradients the same way). Collecting only the declared
// count hid gradB from dispatchEager, so the bias gradient's region never
// resolved and every biased call declined. The arity is never inferred from
// environment state (preallocated, stale or lazily allocated arrays): the
// row's contract names its output roles from the call's operands, and the
// fast path's output list is only cross-checked against it -- a mismatch is a
// defect in the call or the contract, never resolved by taking the larger.
// A family with optional outputs states them through its own contract here.
// Returns -1 with `reason` set when the contract cannot state the arity.
//
// The argument-variadic class (ADR-0159 §3k): an op whose output count is a
// function of its own arguments or operand count, each stated by the op's one
// central decode (never by a shape-function call, which may read operand
// values -- a host sync on a device backend):
//   lstmLayer      h / hL / cL per retFullSeq / retLastH / retLastC
//                  (LstmLayerContract::numOutputs; lstmLayer.cpp SHAPELIST);
//   svd            s, plus u and v when calcUV (EagerSvdArguments; svd.cpp:76-94);
//   batchnorm_bp   gradI, gradMean, gradVariance, plus gradGamma / gradBeta per
//                  applyScale / applyOffset (NormArguments; batchnorm.cpp:318-333);
//   layer_norm_bp  dLdx, dLdg, plus dLdb when the bias operand is wired
//                  (layer_norm.cpp:126-131: width 4);
//   cumsum_bp /    dLdx, plus the (always zero) axis gradient when the axis is
//   cumprod_bp     wired as input 1 (width 3; cumsum.cpp:81-92 / 120-137,
//                  cumprod.cpp:99-113 / 156-162; ScanContract's
//                  hasAxisGradientOutput). cumsum_bp declares -1 and its
//                  unwired form projects to PREFIX_SCAN/1, so without this
//                  every such call declined; cumprod_bp declares 1.
// The runtime-count (-1 declared) ops with delegation rows, LAYOUT rows keyed by
// the row's own LayoutExpansion (never the op name), each count read from
// arguments or operand SHAPES only, exactly as LayoutContract.cpp's decode and
// the native shape function read them:
//   SPLIT          num_splits = iArg 0 (split.cpp:99-100; LayoutContract.cpp SPLIT);
//   SPLIT_V        one output per sizes entry: input 1's LENGTH, never its
//                  values (split_v.cpp's shape function);
//   UNSTACK        iArg 1 when given, else the input's extent along iArg 0 (wrapped);
//                  an empty input with a count below 1 still writes one output
//                  (unstack.cpp:70-117).
// The operand-list contraction (MatmulArgSpec::operandLists, batched_gemm), keyed by the row:
//   one output per [A, B] pair, matmulOperandListPairs(width) = (width - 2) / 2
//   (batched_gemm.cpp's shape function); CONTRACT_LIST/1's batch count.
// And the attention ops (no delegation row today; stated so a row can never
// reach the declared -1):
//   dot_product_attention     output, plus the weights when withWeights = iArg 1
//                             (dot_product_attention.cpp:43, 143-146);
//   dot_product_attention_v2  output, scores and logits, plus the dropout mask
//                             when tArg 1 (dropout) > 0 (EagerAttentionArguments;
//                             dot_product_attention_v2.cpp:716-721).
// Every other recurrent op (gru 1, gruCell 4, sru 2, lstmBlock 7, static_rnn /
// dynamic_rnn 2) writes exactly its declared count. Returns `declared` for an op
// outside the class, -1 with `reason` when the op's decode rejects the call.
int argumentVariadicArity(const EagerIdentity& identity, const KernelSpec* row, graph::Context& block, int declared,
                          std::string& reason) {
  const LayoutExpansion layout = row != nullptr ? metaLayoutExpansion(row) : LayoutExpansion::NONE;
  if (layout == LayoutExpansion::SPLIT || layout == LayoutExpansion::SPLIT_V ||
      layout == LayoutExpansion::UNSTACK) {
    EagerInvocation call(identity, block, std::vector<NDArray*>{}, graph::SOURCE_CONSTANT, nullptr);
    const graph::SlotArgs& args = call.slot.args;
    const int numIArgs = args.iArgs != nullptr ? args.numIArgs : 0;
    if (layout == LayoutExpansion::SPLIT) {
      if (numIArgs < 1 || args.iArgs[0] < 1) {
        reason = "split takes a positive num_splits as iArg 0";
        return -1;
      }
      return static_cast<int>(args.iArgs[0]);
    }
    if (layout == LayoutExpansion::SPLIT_V) {
      NDArray* sizes = call.numInputs() > 1 ? call.inputs[1] : nullptr;
      if (sizes == nullptr) {
        reason = "split_v has no sizes operand";
        return -1;
      }
      return static_cast<int>(sizes->lengthOf());
    }
    NDArray* input = call.numInputs() > 0 ? call.inputs[0] : nullptr;
    if (input == nullptr || numIArgs < 1) {
      reason = "unstack takes an input and its axis as iArg 0";
      return -1;
    }
    const int rank = input->rankOf();
    LongType axis = args.iArgs[0];
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) {
      reason = "unstack's axis lies outside the input rank";
      return -1;
    }
    LongType count = numIArgs > 1 ? args.iArgs[1] : input->sizeAt(axis);
    bool emptyInput = input->isEmpty();
    for (int d = 0; d < rank; ++d) emptyInput = emptyInput || input->sizeAt(d) == 0;
    if (emptyInput && count < 1) count = 1;
    return static_cast<int>(count);
  }

  // An operand-list contraction (MatmulArgSpec::operandLists, batched_gemm): one output per
  // [A, B] pair, the count read from the input width alone (matmulOperandListPairs; batched_gemm.cpp's
  // shape function: (width - 2) / 2), never from the matrices' values.
  if (row != nullptr && row->matmulArgs.operandLists) {
    const int pairs = matmulOperandListPairs(static_cast<int>(block.width()));
    if (pairs < 1) {
      reason = "an operand-list contraction takes alpha, beta and two equal non-empty matrix lists";
      return -1;
    }
    return pairs;
  }

  switch (row != nullptr ? row->variadicArityRule : VariadicArityRule::NONE) {
    case VariadicArityRule::NONE:
      return declared;
    case VariadicArityRule::DOT_PRODUCT_ATTENTION: {
      const std::vector<LongType>* iArgs = block.getIArguments();
      if (iArgs == nullptr || iArgs->size() < 2) {
        reason = "dot_product_attention takes {normalization, withWeights} as iArgs";
        return -1;
      }
      return (*iArgs)[1] != 0 ? 2 : 1;
    }
    case VariadicArityRule::WIDTH3_SPLIT_2_1:
      return block.width() == 3 ? 2 : 1;
    case VariadicArityRule::LAYER_NORM_BP:
      return block.width() == 4 ? 3 : 2;
    case VariadicArityRule::LSTM_LAYER: {
      const LstmLayerContract lstm = describeEagerLstmLayerContract(identity.opHash, block);
      if (!lstm.supported()) {
        reason = "the lstmLayer contract cannot bind this call: " + lstm.reason;
        return -1;
      }
      return lstm.numOutputs;
    }
    case VariadicArityRule::SVD: {
      EagerInvocation call(identity, block, std::vector<NDArray*>{}, graph::SOURCE_CONSTANT, nullptr);
      const EagerSvdArguments svd = describeEagerSvdArguments(call);
      if (!svd.reason.empty()) {
        reason = "the svd contract cannot bind this call: " + svd.reason;
        return -1;
      }
      return svd.calcUV ? 3 : 1;
    }
    case VariadicArityRule::DOT_PRODUCT_ATTENTION_V2: {
      EagerInvocation call(identity, block, std::vector<NDArray*>{}, graph::SOURCE_CONSTANT, nullptr);
      const EagerAttentionArguments attention = describeEagerAttentionArguments(call);
      if (!attention.supported()) {
        reason = "the dot_product_attention_v2 contract cannot bind this call: " + attention.reason;
        return -1;
      }
      return attention.dropout > 0 ? 4 : 3;
    }
    case VariadicArityRule::SUPPLIED_MOMENTS_BP: {
      EagerInvocation call(identity, block, std::vector<NDArray*>{}, graph::SOURCE_CONSTANT, nullptr);
      const NormArguments norm = describeEagerNormArguments(call);
      if (!norm.supported()) {
        reason = "the batchnorm_bp contract cannot bind this call: " + norm.reason;
        return -1;
      }
      return 3 + (norm.applyScale ? 1 : 0) + (norm.applyOffset ? 1 : 0);
    }
  }
  return declared;
}

int contractOutputArity(const EagerIdentity& identity, graph::Context& block, int declared, std::string& reason) {
  const KernelSpec* row = metaOpRow(identity.opHash, identity.legacyFamily, identity.legacyOpNum);
  int arity = argumentVariadicArity(identity, row, block, declared, reason);
  if (arity < 0 && !reason.empty()) return -1;
  if (row != nullptr && row->category == KernelCategory::CONVOLUTION) {
    std::vector<int> ranks;
    const int width = static_cast<int>(block.width());
    ranks.reserve(static_cast<size_t>(width));
    for (int i = 0; i < width; ++i) {
      NDArray* operand = block.array(i);
      ranks.push_back(operand != nullptr ? operand->rankOf() : -1);
    }
    const ConvolutionBindings bindings = describeConvolutionBindings(row, ranks);
    if (!bindings.supported()) {
      reason = "the convolution contract cannot bind this call: " + bindings.reason;
      return -1;
    }
    for (int role : {bindings.dataGradientOutput, bindings.weightGradientOutput, bindings.pointwiseGradientOutput,
                     bindings.biasGradientOutput, bindings.historyOutput, bindings.prefixOutput})
      arity = std::max(arity, role + 1);
  }
  if (arity < 0) {
    reason = "the op declares a runtime output count and its contract states none";
    return -1;
  }
  if (block.isFastPath()) {
    const int supplied = static_cast<int>(block.fastpath_out().size());
    // An in-place fast-path call supplies no output list; getZ forwards the inputs.
    const bool inplaceForwarded = supplied == 0 && block.isInplace();
    if (!inplaceForwarded && supplied != arity)
      throw std::runtime_error("Derived delegation helper " + identity.opName + ": the call supplies " +
                               std::to_string(supplied) + " output(s) but the op's contract states " +
                               std::to_string(arity));
  }
  return arity;
}

// The calling thread's DelegationResolutionCapture sink (DelegationValueSweep.h), or null.
thread_local DelegationResolution* tl_resolutionSink = nullptr;

// The call parameters a declared vendor edge may name (VendorEdgeFacts.h's VendorEdgeParam), read off the resolved
// call the way its primitive reads them:
//   - an ELEMENTWISE/1 activation or an ACTIVATION_GRADIENT call: "activation_parameters" {scale, alpha, lo, hi,
//     loCompare, hiCompare} (ProgramCallAttributes.cpp's decodeOfferedActivation, ElementwiseBinaryRegion.cpp's
//     gradient region);
//   - a CONTRACT_EPILOGUE call: "epilogue_parameters" {scale, lo, hi, alpha, loCompare, hiCompare}
//     (ContractRegion.cpp's decodeContractEpilogue);
//   - a value-baked bound ("clamp_bound_inputs"): the bound operand's value, through resolveValueBakedClamp, as the
//     primitive resolves it.
// The bounds are rounded to the leading operand's storage type, the value native compares against (the tie a
// boundary fact describes sits there whichever bound the vendor holds). The alpha stays at FLOAT32, the value the
// vendor multiplies by. A parameter the call does not carry stays NaN, so a fact that names it does not resolve.
VendorEdgeCallParams vendorEdgeCallParams(const ResolvedProgramCall& call, const std::vector<NDArray*>& apiInputs) {
  VendorEdgeCallParams params;
  EpilogueDescriptor clamp;
  clamp.activation = EpilogueActivation::CLAMP;
  bool clampKnown = false;
  double alpha = std::numeric_limits<double>::quiet_NaN();
  const ProgramAttribute* activation = callAttribute(call, "activation_parameters");
  const ProgramAttribute* epilogue = callAttribute(call, "epilogue_parameters");
  if (activation != nullptr && activation->kind == ProgramAttribute::Kind::REALS && activation->reals.size() == 6) {
    alpha = activation->reals[1];
    clamp.clampLow = activation->reals[2];
    clamp.clampHigh = activation->reals[3];
    clampKnown = true;
  } else if (epilogue != nullptr && epilogue->kind == ProgramAttribute::Kind::REALS && epilogue->reals.size() == 6) {
    clamp.clampLow = epilogue->reals[1];
    clamp.clampHigh = epilogue->reals[2];
    alpha = epilogue->reals[3];
    clampKnown = true;
  }
  const ProgramAttribute* boundInputs = callAttribute(call, "clamp_bound_inputs");
  if (clampKnown && boundInputs != nullptr && boundInputs->integers.size() == 2 &&
      (boundInputs->integers[0] >= 0 || boundInputs->integers[1] >= 0)) {
    clamp.clampLowInput = static_cast<int>(boundInputs->integers[0]);
    clamp.clampHighInput = static_cast<int>(boundInputs->integers[1]);
    // resolveValueBakedClamp rounds a tensor bound to input 0's storage itself.
    clampKnown = resolveValueBakedClamp(apiInputs, clamp).empty();
  } else if (clampKnown && !apiInputs.empty() && apiInputs[0] != nullptr &&
             DataTypeUtils::isR(apiInputs[0]->dataType())) {
    clamp.clampLow = roundToStorage(clamp.clampLow, apiInputs[0]->dataType());
    clamp.clampHigh = roundToStorage(clamp.clampHigh, apiInputs[0]->dataType());
  }
  if (clampKnown) {
    params.clampLow = clamp.clampLow;
    params.clampHigh = clamp.clampHigh;
  }
  if (!std::isnan(alpha)) params.activationAlpha = static_cast<double>(static_cast<float>(alpha));
  return params;
}

// The facts of a resolved call DelegationResolutionCapture reports. `describedValues`: the inputs
// whose values the description holds; `declaredControls`: the inputs the op's descriptor declares
// shape-value controls (RowDispatchDescribe.cpp's declaredShapeValueInput, the one test
// describeBoundSlot applies). Both are facts of the cached resolution, so a call served from the
// admission cache reports what its resolution read.
void recordDelegationResolution(int describedValues, int declaredControls, const ResolvedProgramCall& call,
                                const std::vector<NDArray*>& apiInputs) {
  if (tl_resolutionSink == nullptr) return;
  DelegationResolution resolution;
  resolution.captured = true;
  resolution.fingerprint = call.fingerprint;
  resolution.describedValues = describedValues;
  resolution.declaredControls = declaredControls;
  resolution.valueBaked = !valueBakedCacheKeySuffix(call, apiInputs).empty();
  resolution.approximateTranscendental = call.approximateTranscendental;
  // Each fact at this call's own parameters (vendorEdgeResolve): one that names a parameter the call does not carry
  // does not hold for it and is not reported, so the sweep holds those elements to its own rule.
  const VendorEdgeCallParams params = vendorEdgeCallParams(call, apiInputs);
  for (const VendorEdgeFact& fact : call.vendorEdges) {
    VendorEdgeFact resolved;
    if (vendorEdgeResolve(fact, params, resolved)) resolution.vendorEdges.push_back(resolved);
  }
  *tl_resolutionSink = std::move(resolution);
}

// ---------------------------------------------------------------------------
// The cross-call admission cache (ADR-0155 addendum).
//
// An eager call's resolution -- describe, dispatch, region mapping, uncovered
// outputs -- is a function of the call's layout, arguments and declared controls, never of its
// data: describeBoundSlot reads no value of a SOURCE_PLACEHOLDER operand but a declared
// shape-value input's (DelegationValueSweepTest#delegationAdmissionReadsOnlyDeclaredControlValues
// proves it for every registered helper). So it is resolved once per key and reused. The key is
// everything that resolution reads:
//   - the helper's mappings, executor and device (their addresses: each helper owns its own, for
//     the life of the process), the op identity, the output count, the numerics enforcement flag;
//   - DispatchEpoch::fingerprint(): every mutable routing input admission reads live (routing
//     policy, numerics permissions, helper configuration, compile scope);
//   - every input's and output's complete shape information (type, extents, strides, order, empty);
//   - which operands share storage or a bound pointer (describeSameInputViews' test);
//   - the op's integer, floating, boolean, data-type and string arguments, bit for bit;
//   - the values, and whether they are host-current, of every input the op's descriptor may
//     declare a shape-value control.
// What a call reads from its own arrays every time stays outside: the executor's
// capabilityRejection (host residency of a value-baked operand, alignment), the materialized
// scalar operands, the API operand lists and the resolution capture.
// Bounded: the whole map is dropped when it reaches kMaxCachedResolutions, and when helpers are
// (re)registered. A lane table registered after a call resolved is not seen by that entry; lane
// tables register from their backends' static initializers, before any call.
struct CachedDelegationResolution {
  // false: the resolution returned before the capability check with `rejection` (the mapping or
  // an uncovered output declined); `call` is what resolveProgramMapping left in it.
  bool completed = false;
  bool hasMaterializedInputs = false;
  std::string rejection;
  ResolvedProgramCall call;
  int priorOutputInputs = 0;
  int describedValues = 0;
  int declaredControls = 0;
};

struct DelegationResolutionCache {
  std::mutex mutex;
  std::atomic<uint64_t> clearEpoch{1};
  std::unordered_map<std::string, CachedDelegationResolution> entries;
};

constexpr size_t kMaxCachedResolutions = 16384;
constexpr size_t kMaxTlsCachedResolutions = 4096;

struct TlsDelegationCache {
  uint64_t epoch = 0;
  int borrowedDepth = 0;
  bool scratchBusy = false;
  std::unordered_map<std::string, CachedDelegationResolution> entries;
  std::vector<NDArray*> scratchOutputs;
  std::vector<NDArray*> scratchInputs;
  std::vector<NDArray*> scratchOperands;
  std::string scratchKey;
};

TlsDelegationCache& tlsDelegationCache() {
  thread_local TlsDelegationCache cache;
  return cache;
}

// Never destroyed: helpers resolve calls from threads that may outlive static destruction.
DelegationResolutionCache& delegationResolutionCache() {
  static DelegationResolutionCache* cache = new DelegationResolutionCache();
  return *cache;
}

void clearDelegationResolutionCache() {
  DelegationResolutionCache& cache = delegationResolutionCache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  cache.entries.clear();
  cache.clearEpoch.fetch_add(1, std::memory_order_release);
}

void appendKeyBytes(std::string& key, const void* bytes, size_t size) {
  key.append(static_cast<const char*>(bytes), size);
}

template <typename T>
void appendKeyValue(std::string& key, const T& value) {
  appendKeyBytes(key, &value, sizeof(T));
}

template <typename T>
void appendKeyVector(std::string& key, const std::vector<T>* values) {
  const uint64_t count = values != nullptr ? values->size() : 0;
  appendKeyValue(key, count);
  if (count > 0) appendKeyBytes(key, values->data(), static_cast<size_t>(count) * sizeof(T));
}

void appendKeyBools(std::string& key, const std::vector<bool>* values) {
  const uint64_t count = values != nullptr ? values->size() : 0;
  appendKeyValue(key, count);
  for (uint64_t i = 0; i < count; ++i) key.push_back((*values)[static_cast<size_t>(i)] ? '\1' : '\0');
}

void appendKeyStrings(std::string& key, const std::vector<std::string>* values) {
  const uint64_t count = values != nullptr ? values->size() : 0;
  appendKeyValue(key, count);
  for (uint64_t i = 0; i < count; ++i) {
    const std::string& text = (*values)[static_cast<size_t>(i)];
    appendKeyValue(key, static_cast<uint64_t>(text.size()));
    key.append(text);
  }
}

// One operand's layout, then the earlier operands it shares storage or a bound pointer with.
void appendKeyOperand(std::string& key, const std::vector<NDArray*>& operands, size_t i) {
  NDArray* array = operands[i];
  if (array == nullptr) {
    appendKeyValue(key, static_cast<LongType>(-1));
    return;
  }
  const LongType* info = array->shapeInfo();
  appendKeyBytes(key, info, static_cast<size_t>(shape::shapeInfoByteLength(info)));
  for (size_t j = 0; j < i; ++j) {
    NDArray* other = operands[j];
    if (other == nullptr) continue;
    const bool sameStorage =
        array->dataBuffer() != nullptr && array->dataBuffer() == other->dataBuffer() && array->offset() == other->offset();
    const bool sameBoundPointer = array->buffer() != nullptr && array->buffer() == other->buffer();
    if (sameStorage || sameBoundPointer) appendKeyValue(key, static_cast<uint32_t>(j));
  }
  appendKeyValue(key, static_cast<uint32_t>(0xFFFFFFFFu));
}

// The values of every input the descriptor may declare a shape-value control, at either input
// count the invocation can have (with or without prior outputs bound as inputs): over-inclusion
// only splits a key, never merges two.
void appendKeyControls(std::string& key, const EagerIdentity& identity, graph::Context& block,
                       const std::vector<NDArray*>& inputs, int outputCount) {
  const auto* descriptor = identity.op != nullptr ? identity.op->getOpDescriptor() : nullptr;
  if (descriptor == nullptr || !descriptor->declaresShapeValueInputs()) return;
  const std::vector<LongType>* iArgs = block.getIArguments();
  const std::vector<bool>* bArgs = block.getBArguments();
  const int numIArgs = iArgs != nullptr ? static_cast<int>(iArgs->size()) : 0;
  const int numBArgs = bArgs != nullptr ? static_cast<int>(bArgs->size()) : 0;
  // usesInputValuesForShape reads the bArgs as a bool array, the slot's own form (ownedArguments).
  bool stackBits[16];
  struct OwnedBools {
    bool* bits = nullptr;
    bool owned = false;
    ~OwnedBools() {
      if (owned) delete[] bits;
    }
  } bArgBits;
  if (numBArgs > 0) {
    if (numBArgs <= 16) {
      bArgBits.bits = stackBits;
    } else {
      bArgBits.bits = new bool[static_cast<size_t>(numBArgs)];
      bArgBits.owned = true;
    }
    for (int b = 0; b < numBArgs; ++b) bArgBits.bits[b] = (*bArgs)[static_cast<size_t>(b)];
  }
  const int width = static_cast<int>(inputs.size());
  for (int i = 0; i < width; ++i) {
    const bool control =
        descriptor->usesInputValuesForShape(i, width, numIArgs, bArgBits.bits, numBArgs) ||
        descriptor->usesInputValuesForShape(i, width + outputCount, numIArgs, bArgBits.bits, numBArgs);
    if (!control) continue;
    appendKeyValue(key, static_cast<uint32_t>(i));
    NDArray* array = inputs[static_cast<size_t>(i)];
    const bool known = array != nullptr && !DataTypeUtils::isS(array->dataType()) && hostCurrentValues(array);
    key.push_back(known ? '\1' : '\0');
    if (!known) continue;
    const LongType length = array->lengthOf();
    appendKeyValue(key, length);
    for (LongType e = 0; e < length; ++e) appendKeyValue(key, array->e<double>(e));
  }
}

// The admission cache key of one call (see CachedDelegationResolution).
void buildDelegationResolutionKey(std::string& key, std::vector<NDArray*>& operands, const EagerIdentity& identity,
                                  int outputCount, graph::Context& block, const DeviceProfile& device,
                                  const std::vector<ProgramApiMapping>& mappings,
                                  const DelegationMappedExecutor& executor, const std::vector<NDArray*>& inputs,
                                  const std::vector<NDArray*>& outputs) {
  key.clear();
  if (key.capacity() < 512) key.reserve(512);
  appendKeyValue(key, static_cast<const void*>(&mappings));
  appendKeyValue(key, static_cast<const void*>(&executor));
  appendKeyValue(key, static_cast<const void*>(&device));
  appendKeyValue(key, identity.opHash);
  appendKeyValue(key, identity.legacyFamily);
  appendKeyValue(key, identity.legacyOpNum);
  appendKeyValue(key, static_cast<const void*>(identity.resolvedRow));
  appendKeyValue(key, outputCount);
  appendKeyValue(key, config::DispatchEpoch::getInstance().fingerprint());
  appendKeyVector(key, block.getIArguments());
  appendKeyVector(key, block.getTArguments());
  appendKeyBools(key, block.getBArguments());
  appendKeyVector(key, block.getDArguments());
  appendKeyStrings(key, block.getSArguments());
  operands.clear();
  operands.reserve(inputs.size() + outputs.size());
  operands.insert(operands.end(), inputs.begin(), inputs.end());
  operands.insert(operands.end(), outputs.begin(), outputs.end());
  appendKeyValue(key, static_cast<uint32_t>(inputs.size()));
  for (size_t i = 0; i < operands.size(); ++i) appendKeyOperand(key, operands, i);
  appendKeyControls(key, identity, block, inputs, outputCount);
}

// The resolution of one call on a miss: everything before the executor's capability check.
CachedDelegationResolution resolveUncached(const EagerIdentity& identity, graph::Context& block,
                                           const std::vector<NDArray*>& outputs, const DeviceProfile& device,
                                           const std::vector<ProgramApiMapping>& mappings) {
  CachedDelegationResolution resolved;
  // SOURCE_PLACEHOLDER: a resolved call's artifact may be cached by its
  // executor across calls (Section 5), so the invocation's operands must
  // never be tagged as values an artifact may bake in.
  EagerInvocation invocation(identity, block, outputs, graph::SOURCE_PLACEHOLDER, &block.randomGenerator());
  resolved.priorOutputInputs = invocation.priorOutputInputs;
  // Runs inside resolveDelegationCall's AdmissionDeviceScope for this helper's own device.
  const RowDispatch dispatch = dispatchEager(device, invocation);
  for (const SlotOperand& operand : dispatch.slot.inputs)
    if (operand.valuesKnown) ++resolved.describedValues;
  const graph::NativeSlot& slot = invocation.slot;
  const auto* descriptor = slot.ident.op ? slot.ident.op->getOpDescriptor() : nullptr;
  if (descriptor != nullptr && descriptor->declaresShapeValueInputs()) {
    const int numInputs = invocation.numInputs();
    for (int i = 0; i < numInputs; ++i)
      if (descriptor->usesInputValuesForShape(i, numInputs, slot.args.numIArgs, slot.args.bArgs, slot.args.numBArgs))
        ++resolved.declaredControls;
  }
  if (!resolveProgramMapping(dispatch, mappings, resolved.call, resolved.rejection)) return resolved;
  resolved.rejection = uncoveredOutput(resolved.call, invocation.outputs.size());
  resolved.completed = resolved.rejection.empty();
  if (resolved.completed) {
    for (int idx : resolved.call.inputs) {
      if (idx == -1) {
        resolved.hasMaterializedInputs = true;
        break;
      }
    }
  }
  return resolved;
}

// ADR-0159 §3w: the invariants the central commit (commitWidening, applier (A)) relies on for `call`'s
// storage-precision epilogue; "" when they hold (or there is none), otherwise the defect. None is a decline:
// the projection only builds a CONTRACT_EPILOGUE/1 region whose bias flag equals its bias binding
// (RowDispatch.cpp's epilogue.bias == biasOperands), whose classifier bound no residual operand
// (EpilogueContracts.cpp binds only the accumulator and the bias), whose betaTerm is beta times the pre-zeroed
// output (MatmulContract.h), and every activation a native graph classifies as has a native op form
// (VendorNativeFixup.h). A violation is thrown, at admission and again at commit.
std::string storageEpilogueDefect(const ResolvedProgramCall& call, size_t epilogueInputs, size_t stagedOutputs,
                                     EpilogueDescriptor& epilogue) {
  epilogue = EpilogueDescriptor{};
  const auto& widening = call.widening;
  if (widening.storageEpilogue.empty()) return epilogueInputs == 0 ? "" : "epilogue inputs without an epilogue";
  ResolvedProgramCall carrier;
  carrier.api = call.api;
  carrier.entry = call.entry;
  carrier.attributes = widening.storageEpilogue;
  if (!decodeContractEpilogue(carrier, epilogue)) return "the storage-precision epilogue names no epilogue_family";
  if (call.contracts.empty() || stagedOutputs != 1)
    return "a storage-precision epilogue belongs to one staged contraction result";
  if (epilogue.hasBetaTerm && epilogue.betaTerm != 0.0)
    return "the epilogue's betaTerm " + std::to_string(epilogue.betaTerm) +
           " is not beta * the pre-zeroed prior output (MatmulContract.h)";
  if (epilogue.residual != EpilogueResidual::NONE)
    return "a CONTRACT_EPILOGUE region carries no residual input, yet its epilogue names one";
  // The projection binds the bias or an eager GEMM's prior output C (never both: one epilogue parameter).
  const size_t bound = (epilogue.bias ? 1u : 0u) + (epilogue.priorOutput ? 1u : 0u);
  if (epilogueInputs != bound || bound > 1)
    return "the epilogue's bias / prior-output members disagree with the inputs it binds";
  std::string why;
  if (!ops::platforms::vendorfixup::nativeActivationOpAvailable(epilogue, &why))
    return std::string("no native op sequence computes the epilogue activation ") +
           epilogueActivationName(epilogue.activation) + " as the region states it: " + why;
  return "";
}

// ADR-0159 §3w: whether the commit can restore a widened select region's NaN bits from its passthrough input:
// one staged result, and that input a block array of the result's own dtype and shape (pairwise::ReplaceNans
// copies its element unconverted). "" when it can or the call has none.
std::string nanPassthroughRejection(const ResolvedProgramCall& call, const DelegationCallScratch& scratch) {
  const int position = call.widening.nanPassthroughInput;
  if (position < 0) return "";
  if (!call.contracts.empty()) return "a contraction has no NaN-passthrough input";
  if (static_cast<size_t>(position) >= scratch.realInputs.size() || scratch.stagedOutputs.size() != 1)
    return "the NaN-passthrough input or the one staged result it restores is missing";
  NDArray* source = scratch.realInputs[static_cast<size_t>(position)];
  NDArray* real = scratch.stagedOutputs.front().second;
  if (source == nullptr || source->dataType() != real->dataType() ||
      !shape::shapeEquals(source->shapeInfo(), real->shapeInfo()))
    return "the NaN-passthrough input is not of the result's own dtype and shape";
  return "";
}

// ADR-0159 §3w: binds the vendor to the staged arrays a widened call names. Every API operand the adapter
// widens gets a dense C array of the vendor's type (allocated here, filled immediately before the vendor runs,
// executeWithCompletions); every widened result gets one the vendor writes, committed into the block output
// afterwards. The capability check then sees exactly the arrays the vendor runs on.
std::string stageWidening(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                          std::vector<NDArray*>& apiInputs, std::vector<NDArray*>& apiOutputs,
                          DelegationCallScratch& scratch) {
  const auto& widening = call.widening;
  if (widening.inputTypes.size() != apiInputs.size() || widening.outputTypes.size() != apiOutputs.size())
    return "derived delegation helper: the widened call does not describe every API operand and result";
  scratch.realInputs = apiInputs;
  scratch.realOutputs = apiOutputs;
  const auto stage = [&](NDArray* real, DataType type) -> NDArray* {
    std::vector<LongType> shape(real->shapeOf(), real->shapeOf() + real->rankOf());
    scratch.arrays.emplace_back('c', shape, type, real->getContext());
    return &scratch.arrays.back();
  };
  for (size_t p = 0; p < apiInputs.size(); ++p) {
    if (widening.inputTypes[p] == DataType::UNKNOWN) continue;
    NDArray* staged = stage(apiInputs[p], widening.inputTypes[p]);
    // Scalar/1-element staged operands (e.g., clipbyvalue clamp bounds) may be read by capabilityRejection
    // before executeWithCompletions runs, so populate them now instead of exposing zero-initialized scratch.
    if (!apiInputs[p]->isEmpty() && apiInputs[p]->lengthOf() == 1) staged->assign(apiInputs[p]);
    scratch.stagedInputs.emplace_back(apiInputs[p], staged);
    apiInputs[p] = staged;
  }
  for (size_t p = 0; p < apiOutputs.size(); ++p) {
    if (widening.outputTypes[p] == DataType::UNKNOWN) continue;
    NDArray* staged = stage(apiOutputs[p], widening.outputTypes[p]);
    scratch.stagedOutputs.emplace_back(staged, apiOutputs[p]);
    apiOutputs[p] = staged;
  }
  for (int index : widening.epilogueInputs) {
    if (index < 0 || static_cast<size_t>(index) >= inputs.size())
      return "derived delegation helper: the storage-precision epilogue names an input outside the call";
    scratch.epilogueInputs.push_back(inputs[static_cast<size_t>(index)]);
  }
  EpilogueDescriptor epilogue;
  const std::string epilogueDefect =
      storageEpilogueDefect(call, scratch.epilogueInputs.size(), scratch.stagedOutputs.size(), epilogue);
  if (!epilogueDefect.empty())
    throw std::runtime_error("exact widening (" + widening.servedBoundary + "): " + epilogueDefect);
  const std::string passthroughDefect = nanPassthroughRejection(call, scratch);
  if (!passthroughDefect.empty())
    throw std::runtime_error("exact widening (" + widening.servedBoundary + "): " + passthroughDefect);
  return "";
}

// Shared by DerivedDelegationHelper::resolve (canonical identity, below) and
// DerivedDelegationLegacyHelper::resolve (legacy identity, further down): the
// SAME identity -> dispatchEager -> resolveProgramMapping ->
// executor.capabilityRejection stack for both calling conventions (ADR-0155
// Section 9 item 3 -- "no second admission path"). `helper` supplies getZ
// only; it is never stored. Everything before the capability check comes from
// the admission cache when this call's key resolved before.
std::string resolveDelegationCall(const EagerIdentity& identity, int outputCount, graph::Context& block,
                                  const DeviceProfile& device, const std::vector<ProgramApiMapping>& mappings,
                                  DelegationMappedExecutor& executor, ops::platforms::PlatformHelper& helper,
                                  ResolvedProgramCall& call, std::vector<NDArray*>& apiInputs,
                                  std::vector<NDArray*>& apiOutputs, DelegationCallScratch& scratch,
                                  DelegationCallState& state,
                                  const ResolvedProgramCall** outBorrowedCall = nullptr,
                                  bool* outBorrowed = nullptr) {
  // `call` is assigned below: nothing a primitive decoded from an earlier call may reach this one.
  state.reset();
  scratch.clear();
  if (outBorrowedCall != nullptr) *outBorrowedCall = nullptr;
  if (outBorrowed != nullptr) *outBorrowed = false;
  if (!identity.rejection.empty()) return identity.rejection;

  TlsDelegationCache& tls = tlsDelegationCache();
  const bool useTlsScratch = !tls.scratchBusy;
  struct ScratchGuard {
    bool& flag;
    bool active;
    ~ScratchGuard() {
      if (active) flag = false;
    }
  } scratchGuard{tls.scratchBusy, useTlsScratch};
  if (useTlsScratch) tls.scratchBusy = true;

  std::vector<NDArray*> localOutputs;
  std::vector<NDArray*> localInputs;
  std::vector<NDArray*> localOperands;
  std::string localKey;
  std::vector<NDArray*>& outputs = useTlsScratch ? tls.scratchOutputs : localOutputs;
  std::vector<NDArray*>& inputs = useTlsScratch ? tls.scratchInputs : localInputs;
  std::vector<NDArray*>& operands = useTlsScratch ? tls.scratchOperands : localOperands;
  std::string& key = useTlsScratch ? tls.scratchKey : localKey;

  outputs.clear();
  outputs.reserve(static_cast<size_t>(outputCount));
  for (int k = 0; k < outputCount; ++k) {
    NDArray* z = nullptr;
    if (block.isFastPath()) {
      const auto& out = block.fastpath_out();
      z = static_cast<size_t>(k) < out.size() ? out[static_cast<size_t>(k)] : nullptr;
    } else {
      z = helper.getZ(block, k);
    }
    if (z == nullptr) return "derived delegation helper has no resolved output " + std::to_string(k);
    outputs.push_back(z);
  }

  // This helper's own device, never an enclosing admission's, for the whole resolution and the
  // capability check: resolveProgramMapping reads the API list from activeAdmissionDevice() first.
  AdmissionDeviceScope scope(device);

  // The call's inputs as the invocation binds them: the block's, then (a matmul that reads its
  // prior output) the outputs.
  inputs.clear();
  const int width = static_cast<int>(block.width());
  inputs.reserve(static_cast<size_t>(width));
  for (int i = 0; i < width; ++i) inputs.push_back(block.array(i));

  buildDelegationResolutionKey(key, operands, identity, outputCount, block, device, mappings, executor, inputs,
                               outputs);
  DelegationResolutionCache& cache = delegationResolutionCache();
  const uint64_t curEpoch = cache.clearEpoch.load(std::memory_order_acquire);
  if (tls.epoch != curEpoch && tls.borrowedDepth == 0) {
    tls.entries.clear();
    tls.epoch = curEpoch;
  }

  int priorOutputInputs = 0;
  int describedValues = 0;
  int declaredControls = 0;
  bool hasMaterializedInputs = false;
  const ResolvedProgramCall* activeCall = &call;
  bool tlsHit = false;

  if (tls.epoch == curEpoch) {
    const auto found = tls.entries.find(key);
    if (found != tls.entries.end()) {
      const CachedDelegationResolution& entry = found->second;
      if (!entry.completed) {
        if (outBorrowedCall == nullptr) call = entry.call;
        return entry.rejection;
      }
      priorOutputInputs = entry.priorOutputInputs;
      describedValues = entry.describedValues;
      declaredControls = entry.declaredControls;
      hasMaterializedInputs = entry.hasMaterializedInputs;
      if (outBorrowedCall != nullptr && outBorrowed != nullptr) {
        *outBorrowedCall = &entry.call;
        *outBorrowed = true;
        ++tls.borrowedDepth;
        activeCall = &entry.call;
      } else {
        call = entry.call;
        activeCall = &call;
      }
      tlsHit = true;
    }
  }

  if (!tlsHit) {
    CachedDelegationResolution resolved;
    bool globalHit = false;
    {
      std::lock_guard<std::mutex> lock(cache.mutex);
      const auto found = cache.entries.find(key);
      if (found != cache.entries.end()) {
        resolved = found->second;
        globalHit = true;
      }
    }
    if (!globalHit) {
      resolved = resolveUncached(identity, block, outputs, device, mappings);
      {
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (cache.entries.size() >= kMaxCachedResolutions) {
          cache.entries.clear();
          cache.clearEpoch.fetch_add(1, std::memory_order_release);
        }
        cache.entries.emplace(key, resolved);
      }
    }
    const bool completed = resolved.completed;
    priorOutputInputs = resolved.priorOutputInputs;
    describedValues = resolved.describedValues;
    declaredControls = resolved.declaredControls;
    hasMaterializedInputs = resolved.hasMaterializedInputs;

    if (tls.epoch == curEpoch && cache.clearEpoch.load(std::memory_order_acquire) == curEpoch) {
      if (tls.entries.size() >= kMaxTlsCachedResolutions && tls.borrowedDepth == 0) tls.entries.clear();
      if (tls.entries.size() < kMaxTlsCachedResolutions) {
        auto [it, inserted] = tls.entries.emplace(key, std::move(resolved));
        const CachedDelegationResolution& entry = it->second;
        if (!completed) {
          if (outBorrowedCall == nullptr) call = entry.call;
          return entry.rejection;
        }
        if (outBorrowedCall != nullptr && outBorrowed != nullptr) {
          *outBorrowedCall = &entry.call;
          *outBorrowed = true;
          ++tls.borrowedDepth;
          activeCall = &entry.call;
        } else {
          call = entry.call;
          activeCall = &call;
        }
        tlsHit = true;
      }
    }
    if (!tlsHit) {
      call = std::move(resolved.call);
      if (!completed) return resolved.rejection;
      activeCall = &call;
    }
  }
  if (priorOutputInputs > 0) inputs.insert(inputs.end(), outputs.begin(), outputs.end());

  std::vector<LongType> materializedPositions;
  std::vector<double> materializedValues;
  if (hasMaterializedInputs) {
    for (const auto& attribute : activeCall->attributes) {
      if (attribute.name == "materialized_scalar_inputs") materializedPositions = attribute.integers;
      else if (attribute.name == "materialized_scalar_values") materializedValues = attribute.reals;
    }
  }

  apiInputs.clear();
  apiOutputs.clear();
  apiInputs.reserve(activeCall->inputs.size());
  apiOutputs.reserve(activeCall->outputs.size());
  size_t stagedArrays = 0;
  if (activeCall->widening.active) {
    for (DataType type : activeCall->widening.inputTypes) stagedArrays += type != DataType::UNKNOWN ? 1 : 0;
    for (DataType type : activeCall->widening.outputTypes) stagedArrays += type != DataType::UNKNOWN ? 1 : 0;
  }
  // Reserved once: every pointer into `arrays` (apiInputs / apiOutputs, the staging pairs) stays valid.
  if (materializedPositions.size() + stagedArrays > 0) {
    scratch.arrays.reserve(scratch.arrays.size() + materializedPositions.size() + stagedArrays);
  }
  for (size_t i = 0; i < activeCall->inputs.size(); ++i) {
    const int index = activeCall->inputs[i];
    if (index == -1) {
      const auto at =
          std::find(materializedPositions.begin(), materializedPositions.end(), static_cast<LongType>(i));
      if (at == materializedPositions.end() ||
          static_cast<size_t>(at - materializedPositions.begin()) >= materializedValues.size())
        return "derived delegation helper mapping names a materialized input the region never resolved a value for";
      const double value = materializedValues[static_cast<size_t>(at - materializedPositions.begin())];
      const DataType dtype = i < activeCall->operands.size() ? activeCall->operands[i].type : DataType::UNKNOWN;
      std::vector<LongType> materializedShape{1};
      // Runtime-dtype conversion from the resolved double (RuntimeScalar.h): NDArray::p<double> exists only when
      // double is in the build's datatype list.
      scratch.arrays.push_back(runtimeScalar(value, dtype, outputs[0]->getContext(), materializedShape));
      apiInputs.push_back(&scratch.arrays.back());
      continue;
    }
    if (index < 0 || static_cast<size_t>(index) >= inputs.size())
      return "derived delegation helper mapping names an input outside the call";
    apiInputs.push_back(inputs[static_cast<size_t>(index)]);
  }
  for (int index : activeCall->outputs) {
    if (index < 0 || static_cast<size_t>(index) >= outputs.size())
      return "derived delegation helper mapping names an output outside the call";
    apiOutputs.push_back(outputs[static_cast<size_t>(index)]);
  }
  if (activeCall->widening.active) {
    const std::string staging = stageWidening(*activeCall, inputs, apiInputs, apiOutputs, scratch);
    if (!staging.empty()) return staging;
  }

  // Release scratch lock before calling executor.capabilityRejection so nested delegated ops can reuse TLS scratch.
  if (useTlsScratch) {
    tls.scratchBusy = false;
    scratchGuard.active = false;
  }

  const std::string rejection = executor.capabilityRejection(*activeCall, apiInputs, apiOutputs, state);
  if (rejection.empty()) recordDelegationResolution(describedValues, declaredControls, *activeCall, apiInputs);
  return rejection;
}

// ADR-0157 (amended by ADR-0184): the vendor call, then every completion the resolved call's
// policy attributes name -- the output-contract fill a region defines without any vendor computing
// it (a constant-zero output). No completion reads or rewrites what the vendor wrote. A registered
// completion that fails is a defect, never a silent skip.
// ADR-0159 §3w: writes every staged result into its block output (narrowed once; a split region's
// storage-precision epilogue after it). "" on success, otherwise the defect.
std::string commitWidening(const ResolvedProgramCall& call, DelegationCallScratch& scratch);

Status executeWithCompletions(DelegationMappedExecutor& executor, const std::string& opName,
                              const ResolvedProgramCall& call, const std::vector<NDArray*>& apiInputs,
                              std::vector<NDArray*>& apiOutputs, DelegationCallState& state,
                              DelegationCallScratch& scratch) {
  // §3w: each staged operand takes native's own conversion of its block array (NDArray::assign ->
  // simdOps::Assign -> sd_cast, a plain static_cast for every widening pair) right before the vendor reads it.
  for (const auto& staged : scratch.stagedInputs) staged.second->assign(staged.first);
  const Status status = executor.executeMappedCall(call, apiInputs, apiOutputs, state);
  if (status != Status::OK) return status;
  if (call.widening.active) {
    const std::string committed = commitWidening(call, scratch);
    if (!committed.empty())
      throw std::runtime_error("Derived delegation helper " + opName + " exact-widening commit failed: " + committed);
    recordDelegationWidening(call.api, opName, call.widening.servedBoundary);
  }
  // Completions read and fill the block's own arrays, never the staged ones.
  const std::vector<NDArray*>& completionInputs = call.widening.active ? scratch.realInputs : apiInputs;
  std::vector<NDArray*>& completionOutputs = call.widening.active ? scratch.realOutputs : apiOutputs;
  const std::string failure = applyDelegationCompletions(call, completionInputs, completionOutputs);
  if (!failure.empty())
    throw std::runtime_error("Derived delegation helper " + opName + " completion failed: " + failure);
  return status;
}

// ADR-0159 §3w, the central commit (applier (A)): native's own store, bias add and activation, performed as
// the native ops native's unfused graph runs, on whatever backend the vendor ran. Every step is an NDArray
// op: stream-ordered, no host access, no synchronization, no kernel of its own; layout and views are the
// ops' own business. `acc` is the staged accumulator the vendor wrote (owned scratch, rewritten in place).
//
// The linear store is MmulHelper.cpp's usualGemm store, C = T(AccT(alpha) * acc + (beta ? betaZ * C : AccT(0))),
// with C pre-zeroed (the descriptor's betaTerm is beta * +0 in the accumulator type, MatmulContract.h), as two
// scalar ops in the accumulator type A followed by the one conversion into T:
//   acc = acc * A(alpha)        skipped when alpha == 1, where 1 * acc == acc exactly for every value;
//   acc = acc + A(betaTerm|+0)  betaTerm is +0 or -0, never a magnitude (checked);
//   T   <- acc                  NDArray::assign -> simdOps::Assign -> sd_cast, the static_cast of native's store.
// Native's host code is compiled -ffp-contract=off (CompilerOptimizations.cmake; the CUDA host half through
// -Xcompiler=-ffp-contract=off) and without -ffast-math, so native evaluates round(round(alpha*acc) + b) --
// the product rounded, then the add rounded, IEEE signed-zero rules included -- which is exactly the two ops
// below. (Even a contracted fma(alpha, acc, +-0) would give the same value: adding a zero to a nonzero
// rounded product is exact, and an exact zero product is zero before and after rounding.)
//
// An eager GEMM reading its caller-supplied output C (EpilogueDescriptor::priorOutput) stores
// T(AccT(alpha)*acc + AccT(beta)*AccT(C)) instead, with no +0 (MmulHelper.cpp:163's betaPresent branch):
//   Cw  = AccT(C)             a cast copy (exact: C holds the output's storage, narrower or equal to AccT);
//   Cw  = Cw * AccT(beta)
//   acc = acc * AccT(alpha)   (skipped at alpha == 1)
//   acc = acc + Cw            usualGemm's round(round(alpha*acc) + round(beta*C)) under -ffp-contract=off.
// Cw is read before the store, because C IS the block output the store overwrites. usualGemm is native's GEMM for
// every type no BLAS computes (HALF, BFLOAT16, the integers). For FLOAT32/DOUBLE, nd4j-native calls BLAS
// sgemm/dgemm with the beta scalar (MmulHelper.cpp's mmulMxM). On CUDA native evaluates beta*C inside cuBLAS
// (MmulHelper.cu's cublasGemmEx / cublasLtMatmul). Either way it is the vendor GEMM's unspecified epilogue
// rounding. Cells whose beta*C a vendor GEMM computed are judged by MatmulContractionBound (ruling (a)), every
// other cell bit-exactly.
std::string commitContractStore(NDArray& acc, NDArray& real, const EpilogueDescriptor& d, NDArray* bias,
                                NDArray* prior) {
  if (d.priorOutput != (prior != nullptr)) return "the epilogue's prior-output member disagrees with its binding";
  if (d.hasBetaTerm && d.betaTerm != 0.0)
    return "the epilogue's betaTerm " + std::to_string(d.betaTerm) +
           " is not beta * the pre-zeroed prior output (MatmulContract.h)";
  if (d.residual != EpilogueResidual::NONE)
    return "a CONTRACT_EPILOGUE region carries no residual input, yet its epilogue names one";
  if (d.bias != (bias != nullptr)) return "the epilogue's bias flag disagrees with the bias input it binds";
  // An output written in place over the bias it later reads: the bias is read from its own copy.
  NDArray* ownedBias = nullptr;
  if (bias != nullptr && bias->dataBuffer() != nullptr && bias->dataBuffer() == real.dataBuffer()) {
    ownedBias = bias->dup();
    bias = ownedBias;
  }
  const DataType accumulator = acc.dataType();
  // beta * C first: C is the caller's output, which the store below overwrites.
  NDArray* scaledPrior = nullptr;
  if (prior != nullptr) {
    scaledPrior = prior->dataType() == accumulator ? prior->dup() : prior->cast(accumulator);
    scaledPrior->applyScalar(scalar::Multiply, d.priorScale, scaledPrior);
  }
  if (d.alpha != 1.0) acc.applyScalar(scalar::Multiply, d.alpha, &acc);
  if (scaledPrior != nullptr) {
    acc += *scaledPrior;
  } else {
    acc.applyScalar(scalar::Add, d.hasBetaTerm ? d.betaTerm : 0.0, &acc);
  }
  NDArray* biasInAccumulator = nullptr;
  if (bias != nullptr && (d.numerics & EPILOGUE_PRODUCT_STORED) == 0) {
    // The bias joins the accumulator before the one storage rounding: activation(T(alpha*acc + betaTerm + bias)).
    biasInAccumulator = bias->dataType() == accumulator ? nullptr : bias->cast(accumulator);
    acc += biasInAccumulator != nullptr ? *biasInAccumulator : *bias;
  }
  real.assign(&acc);
  if (bias != nullptr && (d.numerics & EPILOGUE_PRODUCT_STORED) != 0) {
    // storageRound(acc) + bias in the storage type: the broadcast Add native's own xw_plus_b runs
    // (xw_plus_b.cpp's addiRowVector / +=, the same pairwise::Add functor either way).
    // A bias of another dtype is converted into the storage type first, as native's own bCast does
    // (xw_plus_b.cpp's shared floating type) before that add.
    NDArray* biasInStorage = bias->dataType() == real.dataType() ? nullptr : bias->cast(real.dataType());
    real += biasInStorage != nullptr ? *biasInStorage : *bias;
    MmulHelper::deleteTemporary(biasInStorage);
  }
  MmulHelper::deleteTemporary(biasInAccumulator);
  MmulHelper::deleteTemporary(ownedBias);
  MmulHelper::deleteTemporary(scaledPrior);
  if (!ops::platforms::vendorfixup::applyNativeActivation(d, real))
    return std::string("no native op computes the epilogue activation ") + epilogueActivationName(d.activation) +
           " as its region states it (an invariant: no native graph classifies as it)";
  return "";
}

std::string commitWidening(const ResolvedProgramCall& call, DelegationCallScratch& scratch) {
  const bool contraction = !call.contracts.empty();
  // The invariants admission (stageWidening) already asserted, asserted again for the call actually run. No
  // epilogue = the identity store.
  EpilogueDescriptor epilogue;
  const std::string invariant =
      storageEpilogueDefect(call, scratch.epilogueInputs.size(), scratch.stagedOutputs.size(), epilogue);
  if (!invariant.empty()) return invariant;
  NDArray* bound = scratch.epilogueInputs.empty() ? nullptr : scratch.epilogueInputs.front();
  NDArray* bias = epilogue.bias ? bound : nullptr;
  NDArray* prior = epilogue.priorOutput ? bound : nullptr;
  for (const auto& staged : scratch.stagedOutputs) {
    if (!contraction) {
      // A widened non-contraction region: the one storage rounding regionExactUnderWidening proved native.
      staged.second->assign(staged.first);
      // A select region returns its passthrough element's own bits where the result is NaN; the widening
      // conversion canonicalized that payload, so the element is copied back unconverted (native's
      // pairwise::ReplaceNans: z = isnan(z) ? source : z).
      const int position = call.widening.nanPassthroughInput;
      if (position >= 0) {
        const std::string invariant = nanPassthroughRejection(call, scratch);
        if (!invariant.empty()) return invariant;
        staged.second->applyPairwiseTransform(pairwise::ReplaceNans, scratch.realInputs[static_cast<size_t>(position)],
                                              staged.second);
      }
      continue;
    }
    const std::string failure = commitContractStore(*staged.first, *staged.second, epilogue, bias, prior);
    if (!failure.empty()) return failure;
  }
  return "";
}

// What one admission resolved: the vendor call and the operand lists it runs on. The lists point at
// the block's arrays and at `scratch`, so the four stay together and are never moved.
struct AdmittedCall {
  ResolvedProgramCall call;
  const ResolvedProgramCall* callPtr = nullptr;
  bool borrowed = false;
  std::vector<NDArray*> apiInputs;
  std::vector<NDArray*> apiOutputs;
  DelegationCallScratch scratch;
  // What the vendor primitive's capability() decoded from `call`, read again by its run().
  DelegationCallState state;

  const ResolvedProgramCall& activeCall() const { return callPtr != nullptr ? *callPtr : call; }

  void releaseBorrow() {
    if (borrowed) {
      --tlsDelegationCache().borrowedDepth;
      borrowed = false;
    }
    callPtr = nullptr;
  }

  ~AdmittedCall() { releaseBorrow(); }
};

// Admitted calls this thread finished with, kept for reuse. A reused call keeps the capacity of
// its vectors and strings, so resolveDelegationCall assigning the cached resolution into it copies
// values in place instead of allocating every attribute, descriptor and string again. A fresh
// AdmittedCall per call made that copy the largest allocation of a lone eager op's admission (perf,
// CPU build 58). Every resolution assigns the whole call before an admitted call is used, so a
// reused call carries nothing over; the operand lists and scratch are cleared on release.
constexpr size_t kMaxPooledAdmittedCalls = 4;

struct AdmittedCallPool {
  std::vector<AdmittedCall*> free;
  ~AdmittedCallPool() {
    for (AdmittedCall* admitted : free) delete admitted;
  }
};

AdmittedCallPool& admittedCallPool() {
  thread_local AdmittedCallPool pool;
  return pool;
}

AdmittedCall* acquireAdmittedCall() {
  AdmittedCallPool& pool = admittedCallPool();
  if (pool.free.empty()) return new AdmittedCall();
  AdmittedCall* admitted = pool.free.back();
  pool.free.pop_back();
  return admitted;
}

void releaseAdmittedCall(AdmittedCall* admitted) {
  admitted->releaseBorrow();
  admitted->apiInputs.clear();
  admitted->apiOutputs.clear();
  admitted->scratch.clear();
  admitted->state.reset();
  AdmittedCallPool& pool = admittedCallPool();
  if (pool.free.size() >= kMaxPooledAdmittedCalls) {
    delete admitted;
    return;
  }
  pool.free.push_back(admitted);
}

void destroyAdmittedCall(void* admitted) { releaseAdmittedCall(static_cast<AdmittedCall*>(admitted)); }

// isUsable's resolution. Inside the isUsable -> invokeHelper span a dispatcher holds for this very
// block (ops::platforms::HelperAdmissionScope) an admitted call is handed to the scope so
// invokeAdmitted below runs exactly what admission resolved; anywhere else (a lone "would a helper
// run?" query, a registration sample, another block's probe inside a dispatch) the resolution is
// dropped here. `resolve` fills an AdmittedCall and returns "" or the decline reason.
template <typename Resolve>
std::string admitCall(const void* helper, graph::Context& block, Resolve&& resolve) {
  if (!ops::platforms::HelperAdmissionScope::admitting(&block)) {
    AdmittedCall local;
    return resolve(local);
  }
  AdmittedCall* admitted = acquireAdmittedCall();
  std::string rejection;
  try {
    rejection = resolve(*admitted);
  } catch (...) {
    releaseAdmittedCall(admitted);
    throw;
  }
  if (!rejection.empty() ||
      !ops::platforms::HelperAdmissionScope::carry(helper, &block, admitted, destroyAdmittedCall))
    releaseAdmittedCall(admitted);
  return rejection;
}

// invokeHelper's execution: the call admission carried for exactly (`helper`, `block`), or -- when no
// dispatcher span carried one -- a fresh resolution. `kind` names the helper class in the message of
// an invocation whose own resolution declines.
template <typename Resolve>
Status invokeAdmitted(const void* helper, graph::Context& block, DelegationMappedExecutor& executor,
                      const std::string& opName, const char* kind, Resolve&& resolve) {
  AdmittedCall* carried =
      static_cast<AdmittedCall*>(ops::platforms::HelperAdmissionScope::take(helper, &block));
  if (carried != nullptr) {
    Status status = Status::KERNEL_FAILURE;
    try {
      status = executeWithCompletions(executor, opName, carried->activeCall(), carried->apiInputs, carried->apiOutputs,
                                      carried->state, carried->scratch);
    } catch (...) {
      releaseAdmittedCall(carried);
      throw;
    }
    releaseAdmittedCall(carried);
    return status;
  }
  AdmittedCall local;
  const std::string rejection = resolve(local);
  if (!rejection.empty())
    throw std::runtime_error(std::string(kind) + " " + opName + " invoked after its admission declined: " +
                             rejection);
  return executeWithCompletions(executor, opName, local.activeCall(), local.apiInputs, local.apiOutputs, local.state,
                                local.scratch);
}

// delegationLastDeclines' store: one entry per (engine, op), overwritten in place, so it is bounded by
// the registered helper count however long the process runs. Its own mutex, never the census mutex:
// admission runs on every call, registration only once. Entries are never erased, so a StoredDecline's
// address is stable for the life of the process.
struct StoredDecline {
  DelegationDeclineEntry entry;            // device/engine/op/reason, guarded by DeclineStore::mutex
  std::atomic<uint64_t> count{0};          // declines recorded for this (engine, op)
  std::atomic<uint64_t> reasonVersion{0};  // bumped under the mutex each time entry.reason changes
};

struct DeclineStore {
  std::mutex mutex;
  std::map<std::pair<int, std::string>, StoredDecline> entries;
};

DeclineStore& declineStore() {
  static DeclineStore store;
  return store;
}

// The decline this thread last recorded per (engine, op): the stored entry, the reason this thread
// passed, and the entry's reasonVersion at that moment. While the version is unchanged the stored
// reason is still that one, so the same decline repeating on this thread (a helper declining every
// call of a loop) only bumps the atomic count and takes no lock.
struct SeenDecline {
  StoredDecline* stored = nullptr;
  uint64_t reasonVersion = 0;
  std::string reason;
};

std::map<std::pair<int, std::string>, SeenDecline>& seenDeclines() {
  thread_local std::map<std::pair<int, std::string>, SeenDecline> seen;
  return seen;
}

// Census-time typed decline capture (admittedDelegationDtypeNames): when non-null, the calling thread's
// next recordDelegationDecline reason is copied here BEFORE the kernelSpecCensusProbeActive() early return
// below, so the census's own per-dtype isUsable probes can state WHY a dtype was declined without
// publishing a production decline (delegationLastDeclines stays untouched during the report).
thread_local std::string* tl_censusDeclineSink = nullptr;
}  // namespace

DelegationDeclineCapture::DelegationDeclineCapture(std::string& reason) : _previous(tl_censusDeclineSink) {
  tl_censusDeclineSink = &reason;
}

DelegationDeclineCapture::~DelegationDeclineCapture() { tl_censusDeclineSink = _previous; }

DelegationResolutionCapture::DelegationResolutionCapture(DelegationResolution& resolution)
    : _previous(tl_resolutionSink) {
  tl_resolutionSink = &resolution;
}

DelegationResolutionCapture::~DelegationResolutionCapture() { tl_resolutionSink = _previous; }

bool hasDelegationResolutionCapture() { return tl_resolutionSink != nullptr || tl_censusDeclineSink != nullptr; }

void recordDelegationDecline(const DeviceProfile& device, samediff::Engine engine, const std::string& op,
                             const std::string& reason) {
  if (tl_censusDeclineSink != nullptr) *tl_censusDeclineSink = reason;
  // The catalog report's own reference-lane cells run each row's real
  // DeclarableOp::execute (ReferenceLaneHarness.cpp's runNative) to compare
  // against the reference oracle; that execution asks every registered
  // platform helper's isUsable(), which lands here on decline. See
  // KernelLaneCoverage.h's KernelSpecCensusProbeScope doc comment -- this is
  // the report's own probing, never a production decline, and the report
  // entry point holds the scope for exactly this reason.
  if (kernelSpecCensusProbeActive()) return;
  const int eng = static_cast<int>(engine);
  struct LastDeclineSlot {
    int engine = -1;
    std::string op;
    std::string reason;
    StoredDecline* stored = nullptr;
    uint64_t reasonVersion = 0;
  };
  thread_local LastDeclineSlot tl_lastDecline;
  if (tl_lastDecline.stored != nullptr && tl_lastDecline.engine == eng && tl_lastDecline.op == op &&
      tl_lastDecline.reason == reason &&
      tl_lastDecline.stored->reasonVersion.load(std::memory_order_relaxed) == tl_lastDecline.reasonVersion) {
    tl_lastDecline.stored->count.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  SeenDecline& seen = seenDeclines()[{eng, op}];
  if (seen.stored != nullptr && seen.reason == reason &&
      seen.stored->reasonVersion.load() == seen.reasonVersion) {
    seen.stored->count.fetch_add(1);
    tl_lastDecline.engine = eng;
    tl_lastDecline.op = op;
    tl_lastDecline.reason = reason;
    tl_lastDecline.stored = seen.stored;
    tl_lastDecline.reasonVersion = seen.reasonVersion;
    return;
  }
  // One report line per entry: a multi-line rejection is folded onto one line.
  std::string folded = reason;
  std::replace(folded.begin(), folded.end(), '\n', ' ');
  DeclineStore& store = declineStore();
  std::lock_guard<std::mutex> lock(store.mutex);
  StoredDecline& stored = store.entries[{static_cast<int>(engine), op}];
  if (stored.entry.op.empty()) {
    stored.entry.device = device.engine;
    stored.entry.engine = static_cast<int>(engine);
    stored.entry.op = op;
  }
  if (stored.entry.reason != folded) {
    stored.entry.reason = std::move(folded);
    stored.reasonVersion.fetch_add(1);
  }
  stored.count.fetch_add(1);
  seen.stored = &stored;
  seen.reasonVersion = stored.reasonVersion.load();
  seen.reason = reason;
}

std::vector<DelegationDeclineEntry> delegationLastDeclines() {
  DeclineStore& store = declineStore();
  std::lock_guard<std::mutex> lock(store.mutex);
  std::vector<DelegationDeclineEntry> out;
  out.reserve(store.entries.size());
  for (const auto& entry : store.entries) {
    out.push_back(entry.second.entry);
    out.back().count = entry.second.count.load();
  }
  return out;
}

namespace {
// delegationWidenedCalls' store, keyed (op, served boundary). Its own mutex: a widened call already stages and
// commits arrays, so one short lock per committed call is noise beside that work.
struct WideningStore {
  std::mutex mutex;
  std::map<std::pair<std::string, std::string>, DelegationWideningEntry> entries;
};

WideningStore& wideningStore() {
  static WideningStore store;
  return store;
}
}  // namespace

void recordDelegationWidening(const std::string& api, const std::string& op, const std::string& served) {
  // The catalog report's reference-lane cells run real executions under its probe scope; those are the report's
  // own probing, never production evidence (recordDelegationDecline's rule).
  if (kernelSpecCensusProbeActive()) return;
  WideningStore& store = wideningStore();
  std::lock_guard<std::mutex> lock(store.mutex);
  DelegationWideningEntry& entry = store.entries[{op, served}];
  if (entry.op.empty()) {
    entry.op = op;
    entry.served = served;
  }
  entry.api = api;
  ++entry.count;
}

std::vector<DelegationWideningEntry> delegationWidenedCalls() {
  WideningStore& store = wideningStore();
  std::lock_guard<std::mutex> lock(store.mutex);
  std::vector<DelegationWideningEntry> out;
  out.reserve(store.entries.size());
  for (const auto& entry : store.entries) out.push_back(entry.second);
  return out;
}

DerivedDelegationHelper::DerivedDelegationHelper(const KernelSpec& row, samediff::Engine engine, DeviceProfile device,
                                                  const std::vector<ProgramApiMapping>& mappings,
                                                  DelegationMappedExecutor& executor)
    : PlatformHelper(row.name.c_str(), engine),
      _identity(eagerOpIdentity(row.descriptorHash)),
      _device(std::move(device)),
      _mappings(mappings),
      _executor(executor) {
  // The row named this helper by its own registered name (PlatformHelper's
  // own ctor hashes it), so a resolution failure here means the row and its
  // DeclarableOp disagree -- a defect in the row, not a per-call decline.
  if (!_identity.rejection.empty())
    THROW_EXCEPTION(("Derived delegation helper " + row.name + ": " + _identity.rejection).c_str());
}

void DelegationCallScratch::clear() {
  // MmulHelper::deleteTemporary's rule for each staged array that owns its storage: retired behind its last
  // consumer on its own stream, without a synchronization, before the wrapper is destroyed.
#ifdef SD_CUDA
  for (NDArray& array : arrays) {
    auto* dataBuffer = array.dataBuffer();
    auto* context = array.getContext();
    if (dataBuffer != nullptr && context != nullptr && array.ownsDataBuffer() && !array.isView() &&
        !dataBuffer->isClosed())
      dataBuffer->freeGpuOnStream(context->getCudaStream());
  }
#endif
  arrays.clear();
  stagedInputs.clear();
  stagedOutputs.clear();
  epilogueInputs.clear();
  realInputs.clear();
  realOutputs.clear();
}

std::string DerivedDelegationHelper::resolve(graph::Context& block, ResolvedProgramCall& call,
                                             std::vector<NDArray*>& apiInputs, std::vector<NDArray*>& apiOutputs,
                                             DelegationCallScratch& scratch, DelegationCallState& state) {
  // Reset here as well as in resolveDelegationCall: a decline below returns before that runs.
  state.reset();
  if (!_identity.rejection.empty()) return _identity.rejection;
  const int declared = _identity.op != nullptr ? _identity.op->getOpDescriptor()->getNumberOfOutputs() : 1;
  std::string arityRejection;
  const int outputCount = contractOutputArity(_identity, block, declared, arityRejection);
  if (outputCount < 0) return arityRejection;
  return resolveDelegationCall(_identity, outputCount, block, _device, _mappings, _executor, *this, call, apiInputs,
                               apiOutputs, scratch, state);
}

bool DerivedDelegationHelper::isUsable(graph::Context& block) {
  const std::string rejection = admitCall(this, block, [&](AdmittedCall& admitted) {
    admitted.state.reset();
    if (!_identity.rejection.empty()) return _identity.rejection;
    const int declared = _identity.op != nullptr ? _identity.op->getOpDescriptor()->getNumberOfOutputs() : 1;
    std::string arityRejection;
    const int outputCount = contractOutputArity(_identity, block, declared, arityRejection);
    if (outputCount < 0) return arityRejection;
    return resolveDelegationCall(_identity, outputCount, block, _device, _mappings, _executor, *this, admitted.call,
                                 admitted.apiInputs, admitted.apiOutputs, admitted.scratch, admitted.state,
                                 &admitted.callPtr, &admitted.borrowed);
  });
  if (!rejection.empty()) {
    recordDelegationDecline(_device, engine(), _identity.opName, rejection);
    if (env_isDebugAndVerbose())
      sd_debug("Derived delegation helper %s (engine %d) declined: %s\n", _identity.opName.c_str(),
               static_cast<int>(engine()), rejection.c_str());
  }
  return rejection.empty();
}

Status DerivedDelegationHelper::invokeHelper(graph::Context& block) {
  return invokeAdmitted(this, block, _executor, _identity.opName, "Derived delegation helper",
                        [&](AdmittedCall& admitted) {
                          admitted.state.reset();
                          if (!_identity.rejection.empty()) return _identity.rejection;
                          const int declared =
                              _identity.op != nullptr ? _identity.op->getOpDescriptor()->getNumberOfOutputs() : 1;
                          std::string arityRejection;
                          const int outputCount = contractOutputArity(_identity, block, declared, arityRejection);
                          if (outputCount < 0) return arityRejection;
                          return resolveDelegationCall(_identity, outputCount, block, _device, _mappings, _executor,
                                                       *this, admitted.call, admitted.apiInputs, admitted.apiOutputs,
                                                       admitted.scratch, admitted.state, &admitted.callPtr,
                                                       &admitted.borrowed);
                        });
}

namespace {

// The legacy families OpRegistrator has a dispatch hook for
// (tryInvokeHelperLegacy / tryInvokeHelperLegacyReduce3), mirrored from
// platform/mlir/mlirUtils.cpp's kHookedLegacyFamilies and
// platform/armcompute/armDerivedEagerHelpers.cpp's kHookedLegacyFamilies: the
// hook is backend-agnostic (keyed by family/opNum/engine, OpRegistrator.cpp),
// so the same four families apply to every derived delegation vendor. A
// family without a hook would register helpers that never run, so none is
// listed ahead of its hook.
struct DerivedLegacyFamily {
  int code;
  ops::platforms::LegacyOpFamily family;
  const char* prefix;
};
constexpr DerivedLegacyFamily kDerivedLegacyFamilies[] = {
    {graph::LEGACY_TRANSFORM_SAME, ops::platforms::LegacyOpFamily::TRANSFORM_SAME, "TRANSFORM_SAME"},
    {graph::LEGACY_TRANSFORM_FLOAT, ops::platforms::LegacyOpFamily::TRANSFORM_FLOAT, "TRANSFORM_FLOAT"},
    {graph::LEGACY_TRANSFORM_STRICT, ops::platforms::LegacyOpFamily::TRANSFORM_STRICT, "TRANSFORM_STRICT"},
    {graph::LEGACY_REDUCE3, ops::platforms::LegacyOpFamily::REDUCE3, "REDUCE3"},
};

// The hooked family of a LEGACY row's legacyFamily code, null when it has no dispatch hook.
const DerivedLegacyFamily* derivedLegacyFamilyOf(int legacyFamily) {
  for (const auto& candidate : kDerivedLegacyFamilies)
    if (candidate.code == legacyFamily) return &candidate;
  return nullptr;
}

// Resolves the deferred helpers of the named rows only (ADR-0155 per-op resolution), so a census asked
// about a few rows costs those rows' probes.
void resolveNamedDelegationRows(const std::set<std::string>& rows) {
  auto& registry = KernelSpecRegistry::getInstance();
  for (const std::string& name : rows) {
    const KernelSpec* row = registry.find(name);
    if (row == nullptr) continue;
    if (row->identity == KernelIdentityKind::CANONICAL && row->descriptorHash != 0) {
      ops::resolveDeferredHelpers(row->descriptorHash, ops::kAnyHelperEngine);
    } else if (row->identity == KernelIdentityKind::LEGACY) {
      const DerivedLegacyFamily* hooked = derivedLegacyFamilyOf(row->legacyFamily);
      if (hooked != nullptr)
        ops::resolveDeferredLegacyHelpers(static_cast<int>(hooked->family), row->legacyOpNum, ops::kAnyHelperEngine);
    }
  }
}

// A census over `rows` (every row when null) states every helper those rows have.
void resolveDelegationCensusRows(const std::set<std::string>* rows) {
  if (rows == nullptr) {
    ops::resolveAllDeferredHelpers();
  } else {
    resolveNamedDelegationRows(*rows);
  }
}

// ADR-0155 Section 9 item 3: a legacy transform call (TRANSFORM_STRICT
// Exp/Mish/LogSigmoid/PreciseGELU, ...) reaches a helper only through
// OpRegistrator::tryInvokeHelperLegacy, keyed by (family, opNum, engine) --
// never by descriptorHash, so DerivedDelegationHelper above (registered via
// registerHelper) is invisible to it. This is that calling convention's own
// admission door onto the SAME identity -> dispatchEager ->
// resolveProgramMapping -> executor stack (resolveDelegationCall above), the
// central generalization of AclEagerLegacyHelper
// (platform/armcompute/armDerivedEagerHelpers.cpp) and MlirEagerLegacyHelper
// (platform/mlir/mlirUtils.cpp) for a pattern-backed vendor. Every hooked
// legacy family is structurally single-output (NativeOpExecutioner's
// tryInvokeHelperLegacy / tryInvokeHelperLegacyReduce3 hooks take exactly one
// hZ pointer), so outputCount is always 1.
class DerivedDelegationLegacyHelper final : public ops::platforms::PlatformHelperLegacy {
 public:
  DerivedDelegationLegacyHelper(const std::string& name, ops::platforms::LegacyOpFamily family, int legacyFamilyCode,
                                int legacyOpNum, samediff::Engine engine, DeviceProfile device,
                                const std::vector<ProgramApiMapping>& mappings, DelegationMappedExecutor& executor)
      : PlatformHelperLegacy(name.c_str(), family, legacyOpNum, engine),
        _identity(eagerLegacyIdentity(legacyFamilyCode, legacyOpNum)),
        _device(std::move(device)),
        _mappings(mappings),
        _executor(executor) {
    // NEVER throw here -- same reasoning as DerivedDelegationHelper's own
    // ctor and AclEagerLegacyHelper/MlirEagerLegacyHelper's: this runs inside
    // the deferred provider's own registration walk, and a throw here would
    // poison every later helper lookup in the process. isUsable() below
    // declines instead when _identity.rejection is non-empty.
  }

  bool isUsable(graph::Context& block) override {
    const std::string rejection = admitCall(this, block, [&](AdmittedCall& admitted) {
      return resolveDelegationCall(_identity, /*outputCount=*/1, block, _device, _mappings, _executor, *this,
                                   admitted.call, admitted.apiInputs, admitted.apiOutputs, admitted.scratch,
                                   admitted.state, &admitted.callPtr, &admitted.borrowed);
    });
    if (!rejection.empty()) {
      recordDelegationDecline(_device, engine(), _identity.opName, rejection);
      if (env_isDebugAndVerbose())
        sd_debug("Derived delegation legacy helper %s (engine %d) declined: %s\n", _identity.opName.c_str(),
                 static_cast<int>(engine()), rejection.c_str());
    }
    return rejection.empty();
  }

  Status invokeHelper(graph::Context& block) override {
    return invokeAdmitted(this, block, _executor, _identity.opName, "Derived delegation legacy helper",
                          [&](AdmittedCall& admitted) {
                            return resolveDelegationCall(_identity, /*outputCount=*/1, block, _device, _mappings,
                                                         _executor, *this, admitted.call, admitted.apiInputs,
                                                         admitted.apiOutputs, admitted.scratch, admitted.state,
                                                         &admitted.callPtr, &admitted.borrowed);
                          });
  }

 private:
  EagerIdentity _identity;
  DeviceProfile _device;
  const std::vector<ProgramApiMapping>& _mappings;
  DelegationMappedExecutor& _executor;

  std::string resolve(graph::Context& block, ResolvedProgramCall& call, std::vector<NDArray*>& apiInputs,
                      std::vector<NDArray*>& apiOutputs, DelegationCallScratch& scratch,
                      DelegationCallState& state) {
    return resolveDelegationCall(_identity, /*outputCount=*/1, block, _device, _mappings, _executor, *this, call,
                                 apiInputs, apiOutputs, scratch, state);
  }
};

// Registration probes a row's SAMPLE only to answer "does some mapping in
// this table shape-match this row's body/dtype", never whether a call may
// run right now. The approximate-transcendental permission gates admission
// (resolveProgramMapping at actual call time, in resolve() above and in
// DerivedDelegationHelper::resolve), never registration. A mapping's accuracy
// facts never decline it (NumericsPermission.h), so the structural probe and
// the real call resolve through the same resolveProgramMapping.
//
// True when the row's own sample, at one of its declared dtypes, dispatches
// to a program whose semantic region resolves one of `mappings` -- the same
// census eagerRowsAdmittedOnLane runs for a lane (describeRowSample ->
// dispatchSlot -> admission). A row no mapping can match gets no helper, so
// its calls never pay this vendor's admission just to decline.
// `why` receives the last decline reason when no sample resolves.
//
// `detail` (optional) records what the registration gate below needs: the
// program family a resolving sample dispatched to, whether ANY declared dtype's
// sample dispatched to a program at all, and -- when none did -- the family
// whose describer declined the sample and why (dispatchSlot names that family
// as the "<RowProgramKind>: " prefix of its nativeReason; a reason without such
// a prefix means the row declares no primitive program, which is not a sample
// defect).
struct SampleResolution {
  RowProgramKind resolvedKind = RowProgramKind::NATIVE;
  bool anyProgram = false;
  RowProgramKind declinedKind = RowProgramKind::NATIVE;
  std::string declineReason;
  // The ResolvedProgramCall's own (api, entry) on a successful resolution (ADR-0159/ADR-0141
  // eager-vendor numerics facts): the ONE structurally-proven link between this row and the
  // specific ProgramApiMapping entry that resolved it, out of a `mappings` table whose entries
  // mostly share one `semantic` region family (KernelTemplates.h) and so cannot be told apart by
  // row name alone. Empty when resolution failed.
  std::string resolvedApi;
  std::string resolvedEntry;
};

// Attribute an opt-in registered-row probe's process RSS before sample
// materialization and after its mapping/capability check. This mirrors the
// catalog coverage diagnostics' MemoryUtils/MemoryReport byte measurement;
// it retains no probe state and performs no RSS query unless MEMORY is enabled.
long long registrationProbeRssBytes() {
  memory::MemoryReport report;
  return memory::MemoryUtils::retrieveMemoryStatistics(report) ? static_cast<long long>(report.getRSS()) : -1;
}

class RegistrationProbeRssScope {
 public:
  RegistrationProbeRssScope(const char* sweep, const KernelSpec& row, DataType dtype,
                            const DeviceProfile& device)
      : sweep_(sweep),
        row_(row),
        dtype_(dtype),
        engine_(device.engine),
        memoryEnabled_(DSP_DIAG_ENABLED(MEMORY)),
        dtypeName_(memoryEnabled_ ? DataTypeUtils::asString(dtype_) : std::string()),
        before_(memoryEnabled_ ? registrationProbeRssBytes() : -1) {
    if (before_ >= 0) {
      DSP_DIAG(MEMORY,
               "catalog registration probe begin: sweep=%s engine=%s row=%s opHash=%llu dtype=%s rssBytes=%lld",
               sweep_, engine_.c_str(), row_.name.c_str(),
               static_cast<unsigned long long>(row_.descriptorHash), dtypeName_.c_str(), before_);
    }
  }

  ~RegistrationProbeRssScope() {
    if (before_ < 0) return;
    const long long after = registrationProbeRssBytes();
    const long long delta = after >= 0 ? after - before_ : -1;
    DSP_DIAG(MEMORY,
             "catalog registration probe end: sweep=%s engine=%s row=%s opHash=%llu dtype=%s outcome=%s "
             "rssDeltaBytes=%lld rssBytes=%lld",
             sweep_, engine_.c_str(), row_.name.c_str(), static_cast<unsigned long long>(row_.descriptorHash),
             dtypeName_.c_str(), outcome_, delta, after);
  }

  RegistrationProbeRssScope(const RegistrationProbeRssScope&) = delete;
  RegistrationProbeRssScope& operator=(const RegistrationProbeRssScope&) = delete;

  void setOutcome(const char* outcome) { outcome_ = outcome; }

 private:
  const char* sweep_;
  const KernelSpec& row_;
  DataType dtype_;
  const std::string& engine_;
  bool memoryEnabled_;
  std::string dtypeName_;
  long long before_;
  const char* outcome_ = "incomplete";
};

RowProgramKind describerDeclinedKind(const std::string& nativeReason) {
  for (int k = static_cast<int>(RowProgramKind::NATIVE) + 1; k < kRowProgramKindCount; ++k) {
    const auto kind = static_cast<RowProgramKind>(k);
    const std::string prefix = std::string(rowProgramKindName(kind)) + ": ";
    if (nativeReason.compare(0, prefix.size(), prefix) == 0) return kind;
  }
  return RowProgramKind::NATIVE;
}

// The operand placements a row's registration is probed at, the row's default sample first.
// Admission is per placement: a vendor may map a broadcasting binary row only where its second
// operand is one element (dnnl eltwise_pow takes one exponent) or broadcasts along one axis, and a
// registration probed only at two identically shaped operands never registers such a row. A form is
// kept only when it changes the row's probe shapes, so a row that declares its own sample shapes, or
// has no operand the forms move, is probed once.
//
// A NEAREST resize row whose target size is its iArgs 0 / 1 (resize_nearest_neighbor) is also probed at an
// integer-factor upscale. A vendor's nearest index can equal the op's at some sizes and not others, and says
// so by claiming RESAMPLE/1's "nearest_index_rule" (RowDispatch.cpp): the declared sample's non-integer 1.5 and
// 1.25 scales give the default rule an index sequence the half-pixel rule does not (4 -> 6, y = 1: 0 against 1),
// so that sample misses such a mapping, and a registration probed only there would never register the claim or
// reach its mapping (DELEGATION_MAPPING_UNREACHED). At twice the extent the default rule's sequence equals the
// half-pixel rule's exactly (floor(y / 2) both ways, in binary floats), the call a real 2x upsampling makes.
std::vector<ProbeExtents> registrationProbeForms(const KernelSpec& row) {
  std::vector<ProbeExtents> forms{ProbeExtents{}};
  if (row.category == KernelCategory::DATA_MOVEMENT && row.resizeExpansion == ResizeExpansion::NEAREST &&
      row.literalIntInputs.empty()) {
    ProbeExtents upscale;
    upscale.name = "integer-factor upscale";
    upscale.resizeUpscale = 2;
    forms.push_back(upscale);
    return forms;
  }
  if (row.category != KernelCategory::BINARY_ELEMENTWISE) return forms;
  const std::vector<std::vector<LongType>> defaultShapes = kernelCoverageProbeInputShapes(&row, 0, forms.front());
  ProbeExtents oneElement;
  oneElement.name = "one-element operand";
  oneElement.oneElementOperand = true;
  ProbeExtents broadcastColumns;
  broadcastColumns.name = "operand broadcast along axis 1";
  broadcastColumns.broadcastAxis = 1;
  ProbeExtents broadcastRows;
  broadcastRows.name = "operand broadcast along axis 0";
  broadcastRows.broadcastAxis = 0;
  for (const ProbeExtents& form : {oneElement, broadcastColumns, broadcastRows})
    if (kernelCoverageProbeInputShapes(&row, 0, form) != defaultShapes) forms.push_back(form);
  return forms;
}

// A dtype's name in a registration reason, tagged with the probe form when it is not the default.
std::string probeFormLabel(const std::string& dtypeName, const ProbeExtents& form, bool defaultForm) {
  return defaultForm ? dtypeName : dtypeName + "[" + form.name + "]";
}

bool sampleResolvesMapping(const KernelSpec& row, const DeviceProfile& device,
                           const std::vector<ProgramApiMapping>& mappings, std::string& why,
                           SampleResolution* detail = nullptr) {
  // A provider can run inside another helper's admission (deferred providers
  // run on first lookup); the census resolves against this vendor's device.
  AdmissionDeviceScope scope(device);
  // Each sample's region is recorded as the vocabulary the mapping tables are checked against
  // (ProgramApiMappingCheck.h).
  RegionVocabularyRecordingScope vocabularyScope;
  // Every declared dtype's reason, in dtype order, the dtypes that share one reason listed
  // together: a row whose FLOAT32 sample misses for one reason and whose integer samples miss for
  // another states both, not only the last dtype's.
  std::vector<std::pair<std::string, std::string>> reasons;
  // The default form over every dtype first, then each further placement: a row that resolves at its
  // default sample resolves exactly as it did before the further forms existed.
  const uint32_t admitted = sd::kernelspec::effectiveKernelSpecDtypes(&row);
  const std::vector<ProbeExtents> forms = registrationProbeForms(row);
  // A further form's reason is stated only where it differs from the same dtype's at the default
  // form: a row no placement changes anything for reads exactly as it did with one form.
  std::vector<std::pair<std::string, std::string>> defaultReasons;
  size_t notedForm = 0;
  const auto note = [&](const std::string& dtypeName, const std::string& reason) {
    if (notedForm == 0) {
      defaultReasons.emplace_back(dtypeName, reason);
    } else {
      for (const auto& stated : defaultReasons)
        if (stated.first == dtypeName && stated.second == reason) return;
    }
    const std::string label = probeFormLabel(dtypeName, forms[notedForm], notedForm == 0);
    for (auto& entry : reasons) {
      if (entry.first != reason) continue;
      entry.second += "," + label;
      return;
    }
    reasons.emplace_back(reason, label);
  };
  for (size_t f = 0; f < forms.size(); ++f) {
    notedForm = f;
    for (const auto& bit : kernelDTypeBitNames()) {
      if ((admitted & bit.first) == 0) continue;
      const DataType type = kernelDTypeBitToDataType(bit.first);
      if (type == DataType::UNKNOWN) continue;
      const std::string& label = bit.second;
      RegistrationProbeRssScope rssScope("derived-mapping", row, type, device);
      // The probe's own work is a dry run, not an event of the plan whose helper lookup triggered it: it stays out
      // of the plan-execution ring (RegistrationProbeDiagnosticsScope.h). Declared after rssScope, so the begin/end
      // attribution markers bracketing it are still recorded.
      const graph::RegistrationProbeDiagnosticsScope registrationProbeDiagnostics;
      // Only the descriptor is read: the sample is described on borrowed storage.
      SlotDescriptor sample = describeRowSample(row, type, device, forms[f]);
      sample.device = device;
      if (!sample.rejection.empty()) {
        rssScope.setOutcome("sample-rejected");
        why = sample.rejection;
        note(label, why);
        continue;
      }
      const RowDispatch dispatch = dispatchSlot(sample);
      if (!dispatch.hasProgram()) {
        rssScope.setOutcome("no-program");
        why = "the sample dispatches to no program: " +
              (dispatch.nativeReason.empty() ? std::string("NATIVE program kind") : dispatch.nativeReason);
        note(label, why);
        if (detail != nullptr && detail->declinedKind == RowProgramKind::NATIVE) {
          detail->declinedKind = describerDeclinedKind(dispatch.nativeReason);
          if (detail->declinedKind != RowProgramKind::NATIVE) {
            const bool nativeOpResolved = row.descriptorHash != 0 &&
                ops::OpRegistrator::getInstance().getOperation(row.descriptorHash) != nullptr;
            detail->declineReason = DataTypeUtils::asString(type) + " sample: " + dispatch.nativeReason +
                                   " [nativeOpAtDispatch=" + (nativeOpResolved ? "resolved" : "unresolved") +
                                   " descriptorHash=" + std::to_string(row.descriptorHash) + "]";
          }
        }
        continue;
      }
      if (detail != nullptr) detail->anyProgram = true;
      ResolvedProgramCall call;
      if (!resolveProgramMapping(dispatch, mappings, call, why)) {
        rssScope.setOutcome("mapping-miss");
        note(label, why);
        continue;
      }
      why = uncoveredOutput(call, sample.outputs.size());
      if (why.empty()) {
        rssScope.setOutcome("mapping-hit");
        if (detail != nullptr) {
          detail->resolvedKind = dispatch.kind;
          detail->resolvedApi = call.api;
          detail->resolvedEntry = call.entry;
        }
        return true;
      }
      rssScope.setOutcome("output-contract-miss");
      note(label, why);
    }
  }
  why.clear();
  for (const auto& entry : reasons) why += (why.empty() ? "" : " | ") + entry.second + ": " + entry.first;
  return false;
}

// Reporting-only counterpart of sampleResolvesMapping above: that function stops at the first
// dtype bit that resolves (a row either has a usable mapping or it does not); this one enumerates
// EVERY declared dtype bit so the catalog report can state which specific dtypes a row's mapping
// actually admits.
//
// This used to re-derive admission structurally (describeRowSample/dispatchSlot/
// resolveProgramMapping/uncoveredOutput, stopping short of the vendor's own capabilityRejection
// stack), which is why batchnorm_bp and reduce_mean/prod/sum reported ADMITTED here while their
// real per-call path (DelegationBackend.cpp's operand adapters, value-baked gates, then
// op->primitive->capability()) declined every one of them -- a second, weaker predicate that could
// drift from the real one, and did. It now asks the question the only way that cannot drift: run
// the row's own per-dtype sample (buildRowSampleInstance, the SAME sample
// checkRegistrationSamples builds for registration) through `helper`'s own
// isUsableWithVersionCheck -- the EXACT virtual gate OpRegistrator's real dispatch calls before
// invokeHelper (OpRegistrator.cpp's canonical helper loop and invokeLegacyHelpers) -- on the SAME
// helper object now registered to serve `row` on this engine.
// That single call IS the real call's own admission, not a parallel reimplementation of it, so it
// answers identically for every registration shape this file produces: a DERIVED single-call row
// (DerivedDelegationHelper::isUsable -> resolve -> resolveDelegationCall), a DERIVED legacy row (DerivedDelegationLegacyHelper::isUsable, same stack), and a
// HAND_WRITTEN row (canonical or legacy) -- whose own hand-maintained isUsable is "the equivalent
// authority the real call uses" for a row with no derived helper object to probe. `helper` is null
// only when no helper object exists for `row` on this engine at all, in which case it reports no
// admitted dtypes.
//
// `declined` (optional) receives one (dtype name, reason) per swept dtype that was NOT admitted, the
// reason being the REAL cause: the sample-build exception text, the sample/descriptor rejection text,
// or the rejection recordDelegationDecline saw during helper->isUsableWithVersionCheck (captured
// through tl_censusDeclineSink; recordDelegationDecline itself stays silent under the census probe
// scope). When isUsable returned false but nothing was captured -- a hand-written PLATFORM_CHECK
// that never calls recordDelegationDecline -- NO entry is pushed: a synthesized generic string would
// make DelegationCatalogParityTest's "every missing dtype carries a recorded decline" check vacuous,
// so the dtype must stay unexplained and be reported as such.
std::vector<std::pair<std::string, std::string>> admittedDelegationDtypeNames(
    const KernelSpec& row, const DeviceProfile& device, ops::platforms::PlatformHelper* helper,
    std::vector<std::pair<std::string, std::string>>* declined = nullptr) {
  std::vector<std::pair<std::string, std::string>> names;
  if (helper == nullptr) return names;
  const graph::RegistrationProbeDiagnosticsScope registrationProbeDiagnostics;
  AdmissionDeviceScope scope(device);
  const uint32_t admitted = sd::kernelspec::effectiveKernelSpecDtypes(&row);
  const std::vector<ProbeExtents> forms = registrationProbeForms(row);
  // Whether `helper` takes the row's sample at `type` in one probe form; `reason` receives the real
  // cause when it does not (empty when isUsable returned false and recorded nothing).
  const auto usableAt = [&](DataType type, const ProbeExtents& form, std::string& reason) -> bool {
    reason.clear();
    RowSampleInstance instance;
    try {
      buildRowSampleInstance(row, type, device, form, instance);
    } catch (const std::exception& e) {
      reason = std::string("sample build threw: ") + e.what();
      return false;
    }
    if (!instance.rejection.empty() || !instance.descriptor.rejection.empty()) {
      reason = "sample rejected: " + (!instance.rejection.empty() ? instance.rejection : instance.descriptor.rejection);
      return false;
    }
    graph::Context block(1);
    for (size_t i = 0; i < instance.inputs.size(); ++i) block.setInputArray(static_cast<int>(i), instance.inputs[i]);
    for (size_t k = 0; k < instance.outputs.size(); ++k)
      block.setOutputArray(static_cast<int>(k), instance.outputs[k]);
    graph::setSlotArguments(block, instance.slot.args, instance.slot.legacy.legacyOpType);
    bool usable;
    std::string captured;
    {
      // The capture ends with this block on every path: an exception that is not a std::exception
      // keeps propagating exactly as it did before the capture existed.
      DelegationDeclineCapture capture(captured);
      try {
        usable = helper->isUsableWithVersionCheck(block);
      } catch (const std::exception& e) {
        usable = false;
        captured = std::string("isUsable threw: ") + e.what();
      }
    }
    if (!usable) {
      // One report line per entry: a multi-line rejection is folded onto one line.
      std::replace(captured.begin(), captured.end(), '\n', ' ');
      std::replace(captured.begin(), captured.end(), '\r', ' ');
      reason = captured;
    }
    return usable;
  };
  for (const auto& bit : kernelDTypeBitNames()) {
    if ((admitted & bit.first) == 0) continue;
    const DataType type = kernelDTypeBitToDataType(bit.first);
    if (type == DataType::UNKNOWN) continue;
    // A dtype is admitted when the helper takes it at any placement the registration probes; one it
    // takes at none is explained by its default sample's reason.
    bool usable = false;
    std::string winningForm;
    std::string defaultReason;
    for (size_t f = 0; f < forms.size() && !usable; ++f) {
      std::string reason;
      usable = usableAt(type, forms[f], reason);
      if (usable && f > 0) winningForm = forms[f].name;
      if (f == 0) defaultReason = reason;
    }
    if (usable)
      names.push_back({bit.second, std::move(winningForm)});
    else if (declined != nullptr && !defaultReason.empty())
      declined->push_back({bit.second, defaultReason});
  }
  return names;
}

std::mutex& censusMutex() {
  static std::mutex mutex;
  return mutex;
}

std::vector<DelegationCensusEntry>& censusEntries() {
  static std::vector<DelegationCensusEntry> entries;
  return entries;
}

// One censused row with the helper registered to serve it, guarded by censusMutex(). The dtype
// census asks these when it is read (derivedDelegationCensusDtypes), never once at registration:
// admission reads the approximate-transcendental permission, which a process grants and withdraws at
// run time, so a row asked while its provider registered would report that moment's permission for
// the rest of the process. `row` is the registry's own entry and `helper` stays registered for the
// life of the process; `helper` is null when no helper object exists for the row on the engine.
struct CensusProbe {
  const KernelSpec* row;
  DeviceProfile device;
  int engine;
  ops::platforms::PlatformHelper* helper;
};

std::vector<CensusProbe>& censusProbes() {
  static std::vector<CensusProbe> probes;
  return probes;
}

// `row` must be the registry's own entry: the census keeps its address.
// `api`/`entry`: the vendor function the row's registration sample resolved. Every censused row is
// served by one vendor call.
void recordCensus(const DeviceProfile& device, samediff::Engine engine, const KernelSpec& row,
                  DelegationCensusState state, ops::platforms::PlatformHelper* helper, const std::string& api,
                  const std::string& entry) {
  DelegationCensusEntry census;
  census.device = device.engine;
  census.engine = static_cast<int>(engine);
  census.row = row.name;
  census.state = state;
  census.api = api;
  census.entry = entry;
  std::lock_guard<std::mutex> lock(censusMutex());
  censusEntries().push_back(std::move(census));
  censusProbes().push_back({&row, device, static_cast<int>(engine), helper});
}

// The census probes of `rows` (every probe when null), copied out of the lock: a probe runs a
// helper's own admission, which must not hold the census lock.
std::vector<CensusProbe> censusProbesOf(const std::set<std::string>* rows) {
  std::vector<CensusProbe> selected;
  std::lock_guard<std::mutex> lock(censusMutex());
  for (const CensusProbe& probe : censusProbes())
    if (rows == nullptr || rows->count(probe.row->name) != 0) selected.push_back(probe);
  return selected;
}

std::vector<DelegationRegistrationDefect>& registrationDefects() {
  static std::vector<DelegationRegistrationDefect> defects;
  return defects;
}

// delegationUnservedUnresolvedSamples' store, guarded by censusMutex(): one entry per row.
std::vector<DelegationUnservedSampleEntry>& unservedUnresolvedSamples() {
  static std::vector<DelegationUnservedSampleEntry> entries;
  return entries;
}

void recordUnservedUnresolvedSample(const std::string& row, const char* kind, const std::string& device,
                                    const std::string& reason) {
  std::string folded = reason;
  std::replace(folded.begin(), folded.end(), '\n', ' ');
  std::replace(folded.begin(), folded.end(), '\r', ' ');
  std::lock_guard<std::mutex> lock(censusMutex());
  for (DelegationUnservedSampleEntry& entry : unservedUnresolvedSamples()) {
    if (entry.row != row) continue;
    if (("," + entry.devices + ",").find("," + device + ",") == std::string::npos) entry.devices += "," + device;
    return;
  }
  unservedUnresolvedSamples().push_back({row, kind, device, folded});
}

// Every mapping table a vendor registered derived helpers from, with the vendor's engine name, guarded
// by censusMutex(). A provider's table has static storage (the helpers hold it by reference), so the
// pointer stays valid for the life of the process. formatDelegationMappingVocabularyReport reads it.
struct RegisteredMappingTable {
  std::string engine;
  const std::vector<ProgramApiMapping>* mappings;
  DeviceProfile device;  // the device the vendor registered the table for
};
std::vector<RegisteredMappingTable>& registeredMappingTables() {
  static std::vector<RegisteredMappingTable> tables;
  return tables;
}

// Every distinct api/revision a backend's rows name must be one its own device enumerates; otherwise
// resolveProgramRegionMapping's hasApi check rejects every call to those rows and the op silently runs native.
void recordUnenumeratedApis(const DeviceProfile& device, const std::vector<ProgramApiMapping>& mappings) {
  std::set<std::pair<std::string, int>> seen;
  std::lock_guard<std::mutex> lock(censusMutex());
  bool tableKnown = false;
  for (const RegisteredMappingTable& table : registeredMappingTables())
    tableKnown = tableKnown || (table.mappings == &mappings && table.engine == device.engine);
  if (!tableKnown) registeredMappingTables().push_back({device.engine, &mappings, device});
  // A mapping that can resolve no region at all (programApiMappingDefect: the resolver's own rules
  // that do not depend on the call) declines every call it is tried for. Found here, once, when the
  // table is registered, instead of as one decline line per op on first use.
  for (const ProgramApiMapping& mapping : mappings) {
    const std::string defect = programApiMappingDefect(mapping);
    if (defect.empty()) continue;
    registrationDefects().push_back(
        {device.engine + " " + mapping.api + "/" + mapping.entry, "DELEGATION_MAPPING_MALFORMED",
         "the " + mapping.semantic + " mapping " + mapping.api + "/" + mapping.entry + " " + defect +
             ": it can resolve no region, so every call it is tried for is rejected"});
  }
  for (const ProgramApiMapping& mapping : mappings) {
    if (!seen.insert({mapping.api, mapping.revision}).second) continue;
    if (device.hasApi(mapping.api, mapping.revision)) continue;
    registrationDefects().push_back(
        {device.engine + " " + mapping.api, "DELEGATION_API_NOT_ENUMERATED",
         "delegation rows (first: " + mapping.semantic + " " + mapping.entry + ") name api " + mapping.api +
             " revision " + std::to_string(mapping.revision) + ", which device " + device.engine +
             " does not enumerate: every call to them is rejected"});
  }
}

// valueBakedReplayRejection's contract on synthetic calls: a vendor that re-runs host code on every call never
// declines; a replaying vendor declines a value-read input ("value_baked_inputs" / "clamp_bound_inputs") the plan did
// not prove stable ("value_stable_inputs") and admits one it did.
void checkValueGate(std::vector<DelegationRegistrationDefect>& defects) {
  const auto call = [](std::initializer_list<std::pair<const char*, std::vector<LongType>>> attributes) {
    ResolvedProgramCall resolved;
    for (const auto& attribute : attributes) resolved.attributes.push_back(programInts(attribute.first, attribute.second));
    return resolved;
  };
  const auto expect = [&](const char* name, const ResolvedProgramCall& resolved, bool replays, bool declines) {
    const bool declined = !valueBakedReplayRejection(resolved, replays).empty();
    if (declined != declines)
      defects.push_back({std::string("valueBakedReplayRejection/") + name, "DELEGATION_VALUE_GATE_SELF_CHECK",
                         std::string("expected the gate to ") + (declines ? "decline" : "admit") + " but it " +
                             (declined ? "declined" : "admitted")});
  };
  const ResolvedProgramCall unstable = call({{"value_baked_inputs", {1}}});
  const ResolvedProgramCall stable = call({{"value_baked_inputs", {1}}, {"value_stable_inputs", {1}}});
  const ResolvedProgramCall clampUnstable = call({{"clamp_bound_inputs", {-1, 2}}, {"value_stable_inputs", {1}}});
  const ResolvedProgramCall clampStable = call({{"clamp_bound_inputs", {-1, 2}}, {"value_stable_inputs", {2}}});
  const ResolvedProgramCall none = call({});
  expect("replaying-unstable", unstable, true, true);
  expect("rerunning-unstable", unstable, false, false);
  expect("replaying-stable", stable, true, false);
  expect("replaying-clamp-unstable", clampUnstable, true, true);
  expect("replaying-clamp-stable", clampStable, true, false);
  expect("replaying-no-value-read", none, true, false);
}

// ---- The per-row registration gate (ADR-0159 §3k) ----
//
// The ONE allow-list for the per-row registration findings below
// (DELEGATION_ROW_SHADOWED_BY_HAND_HELPER, DELEGATION_ROW_SAMPLE_DECLINED,
// DELEGATION_ROW_SAMPLE_UNRESOLVED). The two sample findings are the two ends of
// one row's registration: UNRESOLVED -- the row's own sample produces no central
// program in a family this vendor serves, so the row never registers and every
// call silently runs native; DECLINED -- the row registered, but its own sample
// then declines end-to-end through the vendor's capability. An entry is a
// justified, reviewed exception keyed by (kind, KernelSpec row, DeviceProfile::engine); anything
// not listed here is a catalog ISSUE.
struct RegistrationGateAllowance {
  const char* kind;
  const char* row;
  const char* device;
  const char* justification;
};

const std::vector<RegistrationGateAllowance>& registrationGateAllowList() {
  // No row is allowed: every row's own registration sample reaches a central program. The one entry
  // this list held -- distillation_kl_loss on oneDNN, "no single-stream REDUCE/1 monoid can express two
  // data operands folded through log-softmax" -- named a missing primitive, and the primitive now
  // exists: the row is the row-statistics NORM program (NormExpansion::DISTILLATION_KL, NormContract.h,
  // and its gradient distillation_kl_loss_grad, DISTILLATION_KL_BP), so its sample resolves a program
  // (RowProgramKind::NORM) and a vendor that has no row-statistics region declines it by the exact
  // missing primitive (classifyNormRegionKind, NormRegion.cpp) instead of the row failing to describe.
  static const std::vector<RegistrationGateAllowance> allowances = {};
  return allowances;
}

bool rowDefectAllowed(const char* kind, const std::string& row, const std::string& device) {
  for (const RegistrationGateAllowance& allowance : registrationGateAllowList())
    if (kind == std::string(allowance.kind) && row == allowance.row && device == allowance.device) return true;
  return false;
}

// Registration-time findings go to the process store (each registration runs once).
void recordRowDefect(const char* kind, const std::string& row, const std::string& device, const std::string& detail) {
  if (rowDefectAllowed(kind, row, device)) return;
  std::lock_guard<std::mutex> lock(censusMutex());
  registrationDefects().push_back({device + " " + row, kind, detail});
}

// Check-time findings go to the caller's list (the check re-runs on every catalog report).
void addRowDefect(std::vector<DelegationRegistrationDefect>& defects, const char* kind, const std::string& row,
                  const std::string& device, const std::string& detail) {
  if (rowDefectAllowed(kind, row, device)) return;
  defects.push_back({device + " " + row, kind, detail});
}

// One DERIVED canonical registration, kept so the catalog check can run the row's own registration
// sample end-to-end (delegationRegistrationDefects). The mappings and executor are the provider's
// own process-lifetime objects -- the registered helper already holds them by reference.
struct DerivedRegistration {
  const KernelSpec* row = nullptr;
  DeviceProfile device;
  const std::vector<ProgramApiMapping>* mappings = nullptr;
  DelegationMappedExecutor* executor = nullptr;
  ops::platforms::PlatformHelper* helper = nullptr;
  // `row`'s own resolved (api, entry) off the SAME structural resolution
  // (sampleResolvesMapping -> resolveProgramMapping) that justified registering this row's
  // helper in the first place -- never a second, independent row-to-mapping guess. Empty for a
  // registration this probe could not re-derive (e.g. a still-nullptr device scope at the time of
  // the original registration); derivedDelegationNumericsFacts() skips those rather than guessing
  // which of `mappings`' several entries (sharing one `semantic` family, KernelTemplates.h) is
  // `row`'s own.
  std::string resolvedApi;
  std::string resolvedEntry;
};

std::vector<DerivedRegistration>& derivedRegistrations() {
  static std::vector<DerivedRegistration> registrations;
  return registrations;
}

// One DERIVED legacy registration (registerHelperLegacy, keyed by (family, opNum)). Kept apart from
// derivedRegistrations(): delegationRegistrationDefects probes those through the DeclarableOp a
// descriptorHash names, which a LEGACY-identity row does not have. `helper` stays null. Only
// derivedDelegationNumericsFacts() reads these, so a legacy row ("exp", "mish", "logsigmoid", ...) states the
// same fmaPolicy / subnormal / approximate-transcendental facts (COVERAGE_DELEGATION_*) a canonical row does.
std::vector<DerivedRegistration>& derivedLegacyRegistrations() {
  static std::vector<DerivedRegistration> registrations;
  return registrations;
}

// The registration sample as one eager call through the SAME stack a real call takes
// (contractOutputArity -> resolveDelegationCall -> executor.capabilityRejection). The numerics
// permission is not consulted: it gates admission per process, never what a row can express. ""
// when admitted, else the decline (or the exception a defect in the call/contract throws).
std::string probeEagerSample(const DerivedRegistration& r, const graph::NativeSlot& slot,
                             const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& outputs) {
  try {
    graph::Context block(1);
    for (size_t i = 0; i < inputs.size(); ++i) block.setInputArray(static_cast<int>(i), inputs[i]);
    for (size_t k = 0; k < outputs.size(); ++k) block.setOutputArray(static_cast<int>(k), outputs[k]);
    graph::setSlotArguments(block, slot.args, slot.legacy.legacyOpType);
    const EagerIdentity identity = eagerOpIdentity(r.row->descriptorHash);
    if (!identity.rejection.empty()) return identity.rejection;
    const int declared = identity.op != nullptr ? identity.op->getOpDescriptor()->getNumberOfOutputs() : 1;
    std::string arityRejection;
    const int outputCount = contractOutputArity(identity, block, declared, arityRejection);
    if (outputCount < 0) return arityRejection;
    ResolvedProgramCall call;
    std::vector<NDArray*> apiInputs, apiOutputs;
    DelegationCallScratch scratch;
    DelegationCallState state;
    return resolveDelegationCall(identity, outputCount, block, r.device, *r.mappings, *r.executor, *r.helper, call,
                                 apiInputs, apiOutputs, scratch, state);
  } catch (const std::exception& e) {
    return std::string("the call threw: ") + e.what();
  }
}

// The optional-operand variant a row's declared sample omits: an ordinary (non-separable,
// non-causal) convolution row's optional bias, which binds input 2 and -- for a gradient row --
// adds gradB as output 2 (describeConvolutionBindings). The bias length is the output channel
// count: the forward output's (or the upstream gradient's) channel axis. Fills `inputs` /
// `outputs` with the variant's operands, the new arrays in `owned`; false when the row has none.
bool convolutionBiasVariant(const KernelSpec& row, const graph::NativeSlot& slot, std::vector<NDArray*>& inputs,
                            std::vector<NDArray*>& outputs, std::vector<NDArray*>& owned) {
  if (row.category != KernelCategory::CONVOLUTION || row.convolutionCausal) return false;
  bool backward = false;
  switch (row.convolutionExpansion) {
    case ConvolutionExpansion::CONV_IM2COL_GEMM:
    case ConvolutionExpansion::DECONV_GEMM_COL2IM:
    case ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM:
      break;
    case ConvolutionExpansion::CONV_IM2COL_GEMM_BP:
    case ConvolutionExpansion::DECONV_GEMM_COL2IM_BP:
    case ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM_BP:
      backward = true;
      break;
    default:
      return false;
  }
  std::vector<int> ranks;
  for (NDArray* input : inputs) ranks.push_back(input != nullptr ? input->rankOf() : -1);
  const ConvolutionBindings bindings = describeConvolutionBindings(&row, ranks);
  if (!bindings.supported() || bindings.bias >= 0 || bindings.outputShape >= 0) return false;
  if (inputs.size() < 2 || outputs.empty()) return false;
  NDArray* channelSource = nullptr;
  if (backward) {
    if (bindings.gradient < 0 || static_cast<size_t>(bindings.gradient) >= inputs.size()) return false;
    channelSource = inputs[static_cast<size_t>(bindings.gradient)];
  } else {
    channelSource = outputs[0];
  }
  if (channelSource == nullptr || channelSource->rankOf() < 3) return false;
  const int rank = channelSource->rankOf();
  const bool channelsFirst = convolutionChannelsFirst(&row, slot.args.iArgs, slot.args.numIArgs, rank - 2);
  const LongType channels = channelSource->sizeAt(channelsFirst ? 1 : rank - 1);
  if (channels < 1) return false;
  std::vector<LongType> biasShape = {channels};
  // The bias is added to the output, so it has the output's type: the type every convolution's
  // descriptor and kernel accept for it. Typed as input 0 it was the same array for a uniform floating
  // sample, and a call native rejects for a quantized one (INT8 data and weights write FLOAT32 and take
  // a FLOAT32 bias, QuantizedConvolutionContract.h).
  NDArray* bias = new NDArray('c', biasShape, outputs[0]->dataType(), LaunchContext::defaultContext());
  owned.push_back(bias);
  inputs.insert(inputs.begin() + 2, bias);
  if (backward) {
    NDArray* gradB = new NDArray('c', biasShape, outputs[0]->dataType(), LaunchContext::defaultContext());
    owned.push_back(gradB);
    outputs.insert(outputs.begin() + std::min<size_t>(2, outputs.size()), gradB);
  }
  return true;
}

// Every DERIVED canonical registration's own sample, at each declared dtype whose sample
// structurally resolves the vendor's mappings (the registration's own proof), run end-to-end --
// plus the optional-operand variant the declared sample omits. A registration whose own sample
// then declines claims a shape class it never takes: every such call silently runs native (the
// conv2d_bp-with-bias class: outputs sized from the descriptor's declared count hid gradB).
void checkRegistrationSamples(const std::vector<DerivedRegistration>& registrations,
                              std::vector<DelegationRegistrationDefect>& defects) {
  for (const DerivedRegistration& r : registrations) {
    if (r.row == nullptr || r.mappings == nullptr || r.executor == nullptr || r.helper == nullptr) continue;
    AdmissionDeviceScope scope(r.device);
    const uint32_t admitted = sd::kernelspec::effectiveKernelSpecDtypes(r.row);
    const std::vector<ProbeExtents> forms = registrationProbeForms(*r.row);
    for (size_t f = 0; f < forms.size(); ++f) {
      for (const auto& bit : kernelDTypeBitNames()) {
        if ((admitted & bit.first) == 0) continue;
        const DataType type = kernelDTypeBitToDataType(bit.first);
        if (type == DataType::UNKNOWN) continue;
        RegistrationProbeRssScope rssScope("registered-capability-check", *r.row, type, r.device);
        const graph::RegistrationProbeDiagnosticsScope registrationProbeDiagnostics;
        RowSampleInstance instance;
        try {
          buildRowSampleInstance(*r.row, type, r.device, forms[f], instance);
        } catch (const std::exception&) {
          rssScope.setOutcome("sample-build-exception");
          continue;  // an unbuildable sample is the coverage census's finding, not this gate's
        }
        if (!instance.rejection.empty() || !instance.descriptor.rejection.empty()) {
          rssScope.setOutcome("sample-rejected");
          continue;
        }
        SlotDescriptor sample = instance.descriptor;
        sample.device = r.device;
        const RowDispatch dispatch = dispatchSlot(sample);
        if (!dispatch.hasProgram()) {
          rssScope.setOutcome("no-program");
          continue;
        }
        ResolvedProgramCall structural;
        std::string structuralWhy;
        if (!resolveProgramMapping(dispatch, *r.mappings, structural, structuralWhy)) {
          rssScope.setOutcome("mapping-miss");
          continue;  // this dtype at this placement is not one the registration claimed
        }

        const std::string typeName = probeFormLabel(DataTypeUtils::asString(type), forms[f], f == 0);
        const std::string declined = probeEagerSample(r, instance.slot, instance.inputs, instance.outputs);
        bool sampleDeclined = false;
        if (!declined.empty()) {
          sampleDeclined = true;
          addRowDefect(defects, "DELEGATION_ROW_SAMPLE_DECLINED", r.row->name, r.device.engine,
                       "the row's own registration sample (" + typeName + ") declines end-to-end: " + declined);
        }

        std::vector<NDArray*> inputs = instance.inputs;
        std::vector<NDArray*> outputs = instance.outputs;
        std::vector<NDArray*> owned;
        if (convolutionBiasVariant(*r.row, instance.slot, inputs, outputs, owned)) {
          const std::string variantDeclined = probeEagerSample(r, instance.slot, inputs, outputs);
          if (!variantDeclined.empty()) {
            sampleDeclined = true;
            addRowDefect(defects, "DELEGATION_ROW_SAMPLE_DECLINED", r.row->name, r.device.engine,
                         "the row's registration sample with its optional bias bound (" + typeName +
                             ") declines end-to-end: " + variantDeclined);
          }
        }
        for (NDArray* array : owned) delete array;
        rssScope.setOutcome(sampleDeclined ? "sample-declined" : "sample-admitted");
      }
    }
  }
}
}  // namespace

bool delegationSampleBiasVariant(const KernelSpec& row, const graph::NativeSlot& slot, std::vector<NDArray*>& inputs,
                                 std::vector<NDArray*>& outputs, std::vector<NDArray*>& owned) {
  return convolutionBiasVariant(row, slot, inputs, outputs, owned);
}

TransientDelegationRun runDerivedDelegationOnRow(const std::string& device, const std::string& registeredRow,
                                                 const KernelSpec& row, const graph::NativeSlot& slot,
                                                 const std::vector<NDArray*>& inputs,
                                                 const std::vector<NDArray*>& outputs) {
  TransientDelegationRun run;
  ops::runDeferredHelperProviders();
  ops::resolveAllDeferredHelpers();
  DerivedRegistration registration;
  bool found = false;
  {
    std::lock_guard<std::mutex> lock(censusMutex());
    for (const DerivedRegistration& r : derivedRegistrations()) {
      if (r.row == nullptr || r.row->name != registeredRow || r.device.engine != device) continue;
      registration = r;
      found = true;
      break;
    }
  }
  if (!found || registration.mappings == nullptr || registration.executor == nullptr ||
      registration.helper == nullptr) {
    run.failure = "NOT_REGISTERED no derived " + device + " delegation serves " + registeredRow;
    return run;
  }
  try {
    graph::Context block(1);
    for (size_t i = 0; i < inputs.size(); ++i) block.setInputArray(static_cast<int>(i), inputs[i]);
    for (size_t k = 0; k < outputs.size(); ++k) block.setOutputArray(static_cast<int>(k), outputs[k]);
    graph::setSlotArguments(block, slot.args, slot.legacy.legacyOpType);
    EagerIdentity identity = eagerOpIdentity(registration.row->descriptorHash);
    if (!identity.rejection.empty()) {
      run.failure = "DECLINED " + identity.rejection;
      return run;
    }
    // The variant itself, dispatched by pointer: dispatchEager describes its region, never the registered row's,
    // and the admission cache keys on the pointer (delegationResolutionKey).
    identity.resolvedRow = &row;
    const int declared = identity.op != nullptr ? identity.op->getOpDescriptor()->getNumberOfOutputs() : 1;
    std::string arityRejection;
    const int outputCount = contractOutputArity(identity, block, declared, arityRejection);
    if (outputCount < 0) {
      run.failure = "DECLINED " + arityRejection;
      return run;
    }
    AdmittedCall admitted;
    const std::string rejection =
        resolveDelegationCall(identity, outputCount, block, registration.device, *registration.mappings,
                              *registration.executor, *registration.helper, admitted.call, admitted.apiInputs,
                              admitted.apiOutputs, admitted.scratch, admitted.state);
    run.api = admitted.call.api;
    run.entry = admitted.call.entry;
    EpilogueDescriptor own;
    if (!run.api.empty()) {
      if (decodeContractEpilogue(admitted.call, own)) {
        run.epilogue = epilogueDescriptorText(own);
      } else if (admitted.call.widening.active && !admitted.call.widening.storageEpilogue.empty()) {
        ResolvedProgramCall carrier;
        carrier.api = admitted.call.api;
        carrier.entry = admitted.call.entry;
        carrier.attributes = admitted.call.widening.storageEpilogue;
        if (decodeContractEpilogue(carrier, own)) run.epilogue = epilogueDescriptorText(own);
      }
    }
    if (!rejection.empty()) {
      // A device that registers no mapping of this semantic at the call's storage type computes none there.
      const DataType storage = outputs.empty() || outputs[0] == nullptr ? DataType::UNKNOWN : outputs[0]->dataType();
      bool mapped = false;
      for (const ProgramApiMapping& mapping : *registration.mappings)
        if (mapping.semantic == "CONTRACT_EPILOGUE/1" &&
            std::find(mapping.storageTypes.begin(), mapping.storageTypes.end(), storage) != mapping.storageTypes.end())
          mapped = true;
      run.notComputed = !mapped;
      run.failure = (mapped ? "DECLINED " : "NOT_COMPUTED " + device + " registers no CONTRACT_EPILOGUE/1 mapping at " +
                                                DataTypeUtils::asString(storage) + ": ") +
                    rejection;
      return run;
    }
    const Status status = executeWithCompletions(*registration.executor, row.name, admitted.call, admitted.apiInputs,
                                                 admitted.apiOutputs, admitted.state, admitted.scratch);
    if (status != Status::OK) run.failure = "FAILED status " + std::to_string(static_cast<int>(status));
  } catch (const std::exception& e) {
    run.failure = std::string("THREW ") + e.what();
  }
  return run;
}

const char* delegationCensusStateName(DelegationCensusState state) {
  switch (state) {
    case DelegationCensusState::DERIVED: return "DERIVED";
    case DelegationCensusState::HAND_WRITTEN: return "HAND_WRITTEN";
  }
  return "UNKNOWN";
}

std::vector<DelegationCensusEntry> derivedDelegationCensus() {
  // Outside the census lock: a provider records its own entries, and each row's on resolution.
  ops::runDeferredHelperProviders();
  ops::resolveAllDeferredHelpers();
  std::lock_guard<std::mutex> lock(censusMutex());
  return censusEntries();
}

std::vector<DelegationCensusDtypeEntry> derivedDelegationCensusDtypes(const std::set<std::string>* rows) {
  // Outside the census lock: a provider records its own entries, and each row's on resolution.
  ops::runDeferredHelperProviders();
  resolveDelegationCensusRows(rows);
  // Every censused helper is asked now, through the same isUsableWithVersionCheck gate a real call
  // takes (admittedDelegationDtypeNames). That gate reads the approximate-transcendental permission
  // (NumericsPermission.h), which a process grants and withdraws at run time, so the census states
  // the permission of this moment -- for a single-call row, a legacy row and a hand-written helper
  // alike.
  std::vector<DelegationCensusDtypeEntry> out;
  for (const CensusProbe& probe : censusProbesOf(rows))
    for (const auto& entry : admittedDelegationDtypeNames(*probe.row, probe.device, probe.helper))
      out.push_back({probe.device.engine, probe.engine, probe.row->name, entry.first, entry.second});
  return out;
}

std::vector<DelegationCensusDtypeDeclineEntry> derivedDelegationCensusDtypeDeclines(
    const std::set<std::string>* rows) {
  // Mirrors derivedDelegationCensusDtypes above: the same probes, asked at the same moment, so a
  // decline's cause states the current permission.
  ops::runDeferredHelperProviders();
  resolveDelegationCensusRows(rows);
  std::vector<DelegationCensusDtypeDeclineEntry> out;
  for (const CensusProbe& probe : censusProbesOf(rows)) {
    std::vector<std::pair<std::string, std::string>> declined;
    admittedDelegationDtypeNames(*probe.row, probe.device, probe.helper, &declined);
    for (const auto& decline : declined)
      out.push_back({probe.device.engine, probe.engine, probe.row->name, decline.first, decline.second});
  }
  return out;
}

std::vector<DelegationNumericsFactEntry> derivedDelegationNumericsFacts() {
  // Outside the census lock: a provider records its own entries, and each row's on resolution.
  ops::runDeferredHelperProviders();
  ops::resolveAllDeferredHelpers();
  std::vector<DerivedRegistration> registrations;
  {
    std::lock_guard<std::mutex> lock(censusMutex());
    registrations = derivedRegistrations();
    const std::vector<DerivedRegistration>& legacy = derivedLegacyRegistrations();
    registrations.insert(registrations.end(), legacy.begin(), legacy.end());
  }
  std::vector<DelegationNumericsFactEntry> out;
  for (const auto& reg : registrations) {
    // `resolvedApi`/`resolvedEntry` is the ONE structurally-proven (api, entry) sampleResolvesMapping
    // found for `row` at registration time (above); without it, `mappings` cannot be narrowed to
    // the one entry that is actually `row`'s own -- most entries share one `semantic` region
    // family (KernelTemplates.h) and are not distinguishable by row name alone.
    if (reg.row == nullptr || reg.mappings == nullptr || reg.resolvedApi.empty()) continue;
    for (const ProgramApiMapping& mapping : *reg.mappings) {
      if (mapping.route != ProgramRoute::DELEGATE) continue;
      if (mapping.api != reg.resolvedApi || mapping.entry != reg.resolvedEntry) continue;
      DelegationNumericsFactEntry fact{reg.device.engine, reg.row->name, mapping.fmaPolicy,
                                       mapping.preservesSubnormals, mapping.approximateTranscendental,
                                       mapping.transcendentalEvaluator};
      // A vendor fold's own epilogue rounding count, declared on the mapping as a literal (onednnOps.cpp's
      // softmax), never a per-engine table here.
      for (const ProgramAttributeMap& attribute : mapping.attributes) {
        if (attribute.target == "fold_epilogue_roundings" && attribute.source.empty() &&
            attribute.literal.kind == ProgramAttribute::Kind::INTEGERS && attribute.literal.integers.size() == 1)
          fact.foldEpilogueRoundings = static_cast<int>(attribute.literal.integers[0]);
      }
      fact.vendorEdges = mapping.vendorEdges;
      out.push_back(fact);
      break;
    }
  }
  return out;
}

std::vector<DelegationUnservedSampleEntry> delegationUnservedUnresolvedSamples() {
  // Outside the census lock: the entries are recorded once every row of a table has resolved.
  ops::runDeferredHelperProviders();
  ops::resolveAllDeferredHelpers();
  std::lock_guard<std::mutex> lock(censusMutex());
  return unservedUnresolvedSamples();
}

// DelegationVendorOpList.h.
std::vector<EagerVendorMappingTable> eagerDelegationMappingTables() {
  // Outside the lock: a vendor registers its table the first time its provider runs.
  ops::runDeferredHelperProviders();
  std::vector<EagerVendorMappingTable> tables;
  std::lock_guard<std::mutex> lock(censusMutex());
  for (const RegisteredMappingTable& registered : registeredMappingTables()) {
    EagerVendorMappingTable table;
    table.engine = registered.engine;
    table.mappings = *registered.mappings;
    table.apis = registered.device.apis;
    tables.push_back(std::move(table));
  }
  return tables;
}

// ProgramApiMappingCheck.h.
std::string formatDelegationMappingVocabularyReport() {
  // Outside the lock: a provider registers its table, and its rows' samples fill the vocabulary, here.
  ops::runDeferredHelperProviders();
  ops::resolveAllDeferredHelpers();
  std::vector<RegisteredMappingTable> tables;
  {
    std::lock_guard<std::mutex> lock(censusMutex());
    tables = registeredMappingTables();
  }
  const RegionVocabulary vocabulary = regionVocabularySnapshot();
  const auto kindNames = [](unsigned kinds) {
    static const char* const kNames[] = {"INTEGERS", "REALS", "TEXT"};
    std::string text;
    for (unsigned k = 0; k < 3; ++k) {
      if ((kinds & (1u << k)) == 0) continue;
      text += (text.empty() ? "" : "|") + std::string(kNames[k]);
    }
    return text.empty() ? std::string("NONE") : text;
  };
  const auto token = [](std::string text) {
    for (char& c : text)
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') c = '_';
    return text.empty() ? std::string("-") : text;
  };
  std::ostringstream out;
  for (const auto& region : vocabulary) {
    out << "REGION_VOCABULARY " << token(region.first) << ' ';
    bool first = true;
    for (const auto& attribute : region.second) {
      out << (first ? "" : ",") << token(attribute.first) << ':' << kindNames(attribute.second);
      first = false;
    }
    if (first) out << '-';
    out << '\n';
  }
  size_t mappingCount = 0;
  size_t semanticUnseen = 0;
  size_t attributeUnseen = 0;
  size_t kindMismatch = 0;
  size_t attributeCallCarried = 0;
  size_t unreached = 0;
  size_t sampleErrors = 0;
  for (const RegisteredMappingTable& table : tables) {
    for (const ProgramApiMapping& mapping : *table.mappings) {
      ++mappingCount;
      const std::string where = token(table.engine) + ' ' + token(mapping.api + "/" + mapping.entry) + ' ' +
                                token(mapping.semantic);
      const auto region = vocabulary.find(mapping.semantic);
      if (region == vocabulary.end()) {
        out << "DELEGATION_MAPPING_SEMANTIC_UNSEEN " << where << '\n';
        ++semanticUnseen;
        continue;
      }
      for (const ProgramAttribute& constraint : mapping.constraints) {
        const auto seen = region->second.find(constraint.name);
        if (seen == region->second.end()) {
          out << "DELEGATION_MAPPING_ATTRIBUTE_UNSEEN " << where << " constraint " << token(constraint.name) << '\n';
          ++attributeUnseen;
        } else if ((seen->second & (1u << static_cast<unsigned>(constraint.kind))) == 0) {
          out << "DELEGATION_MAPPING_ATTRIBUTE_KIND " << where << " constraint " << token(constraint.name)
              << " states " << kindNames(1u << static_cast<unsigned>(constraint.kind)) << " projected "
              << kindNames(seen->second) << '\n';
          ++kindMismatch;
        }
      }
      for (const ProgramAttributeMap& projection : mapping.attributes) {
        if (projection.source.empty() || region->second.count(projection.source) != 0) continue;
        out << "DELEGATION_MAPPING_ATTRIBUTE_UNSEEN " << where << " source " << token(projection.source) << '\n';
        ++attributeUnseen;
      }
      // The other direction: what this key's recorded regions state and the mapping neither
      // constrains nor projects. Only the common tail can be left that way and still resolve
      // (programCallCarriesAttribute: the resolved call holds those facts itself); any other
      // unconsumed name declines the region ("API mapping omits semantic attribute"). Each line
      // names an operand fact -- strides, order, storage type -- that no mapping constraint admits
      // for this entry, so the vendor primitive's own capability check is its only gate.
      std::set<std::string> consumed;
      for (const ProgramAttribute& constraint : mapping.constraints) consumed.insert(constraint.name);
      for (const ProgramAttributeMap& projection : mapping.attributes)
        if (!projection.source.empty()) consumed.insert(projection.source);
      // A per-operand name counts for this mapping only when the mapping binds that operand at a
      // fixed position: the key's vocabulary also holds the names of regions with other arities.
      const auto bindsOperandOf = [&mapping](const std::string& name) {
        const size_t digits = name.find_last_not_of("0123456789") + 1;
        if (digits == name.size()) return true;  // compute_type, storage_type
        const size_t index = static_cast<size_t>(std::stoul(name.substr(digits)));
        return name.compare(0, 6, "input_") == 0 ? (!mapping.variadicOperands && index < mapping.operands.size())
                                                 : (!mapping.variadicResults && index < mapping.results.size());
      };
      for (const auto& stated : region->second) {
        if (consumed.count(stated.first) != 0 || !programCallCarriesAttribute(stated.first) ||
            !bindsOperandOf(stated.first))
          continue;
        out << "DELEGATION_MAPPING_ATTRIBUTE_CALL_CARRIED " << where << ' ' << token(stated.first) << '\n';
        ++attributeCallCarried;
      }
    }
  }
  // Which mappings some catalog row's own sample resolves. Every row is dispatched at each dtype
  // it declares, on the table's device, and put against each mapping of its region's key alone:
  // resolution over the whole table stops at the first mapping that takes the region, so a later
  // one is never asked. resolveProgramMapping is the resolution a real call runs, so nothing here
  // restates its rules.
  const auto typeList = [](const std::vector<DataType>& types) {
    std::string text;
    for (DataType type : types) text += (text.empty() ? "" : ",") + DataTypeUtils::asString(type);
    return text.empty() ? std::string("-") : text;
  };
  for (const RegisteredMappingTable& table : tables) {
    std::vector<std::vector<ProgramApiMapping>> alone;
    alone.reserve(table.mappings->size());
    for (const ProgramApiMapping& mapping : *table.mappings) alone.push_back({mapping});
    std::vector<bool> reached(alone.size(), false);
    {
      const graph::RegistrationProbeDiagnosticsScope registrationProbeDiagnostics;
      AdmissionDeviceScope scope(table.device);
      for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
        if (row == nullptr) continue;
        const uint32_t declared = sd::kernelspec::effectiveKernelSpecDtypes(row);
        // Every placement registration probes: a mapping only a non-default placement reaches (a power
        // by one exponent) is reached.
        const std::vector<ProbeExtents> forms = registrationProbeForms(*row);
        for (const auto& bit : kernelDTypeBitNames()) {
          if ((declared & bit.first) == 0) continue;
          const DataType type = kernelDTypeBitToDataType(bit.first);
          if (type == DataType::UNKNOWN) continue;
          for (const ProbeExtents& form : forms) {
            try {
              RowSampleInstance instance;
              buildRowSampleInstance(*row, type, table.device, form, instance);
              SlotDescriptor sample = std::move(instance.descriptor);
              sample.device = table.device;
              if (!sample.rejection.empty()) continue;
              const RowDispatch dispatch = dispatchSlot(sample);
              if (!dispatch.hasProgram()) continue;
              const std::string key = dispatchProgramMetadata(dispatch).semantic;
              for (size_t m = 0; m < alone.size(); ++m) {
                const std::string& semantic = alone[m].front().semantic;
                // CALIBRATED_CONTRACT/1 is resolved from the row's dispatch, not from its generic region.
                if (reached[m] || (semantic != key && semantic != "CALIBRATED_CONTRACT/1")) continue;
                ResolvedProgramCall call;
                std::string why;
                if (resolveProgramMapping(dispatch, alone[m], call, why))
                  reached[m] = true;
              }
            } catch (const std::exception&) {
              // An unbuildable sample is the coverage census's finding, counted once per (row, dtype).
              if (&form == &forms.front()) ++sampleErrors;
            }
          }
        }
      }
    }
    for (size_t m = 0; m < alone.size(); ++m) {
      if (reached[m]) continue;
      const ProgramApiMapping& mapping = alone[m].front();
      out << "DELEGATION_MAPPING_UNREACHED " << token(table.engine) << ' ' << token(mapping.api + "/" + mapping.entry)
          << ' ' << token(mapping.semantic) << " compute=" << typeList(mapping.computeTypes)
          << " storage=" << typeList(mapping.storageTypes) << '\n';
      ++unreached;
    }
  }
  out << "DELEGATION_MAPPING_VOCABULARY_TOTAL regionKeys=" << vocabulary.size() << " mappings=" << mappingCount
      << " semanticUnseen=" << semanticUnseen << " attributeUnseen=" << attributeUnseen
      << " kindMismatch=" << kindMismatch << " attributeCallCarried=" << attributeCallCarried
      << " unreached=" << unreached << " sampleErrors=" << sampleErrors << '\n';
  return out.str();
}

std::vector<DelegationRegistrationDefect> delegationRegistrationDefects() {
  // Outside the lock: a provider records its own defects while registering, and each row while resolving.
  ops::runDeferredHelperProviders();
  ops::resolveAllDeferredHelpers();
  std::vector<DelegationRegistrationDefect> defects;
  std::vector<DerivedRegistration> registrations;
  {
    std::lock_guard<std::mutex> lock(censusMutex());
    defects = registrationDefects();
    registrations = derivedRegistrations();
  }
  checkValueGate(defects);
  // Outside the lock: a vendor capability() may itself resolve helpers.
  checkRegistrationSamples(registrations, defects);
  return defects;
}

namespace {

// ADR-0155 per-op resolution. registerDerivedDelegationHelpers indexes a vendor table's rows; a row is
// probed (sampleResolvesMapping) and its helper registered only when a helper lookup names its op
// (ops::resolveDeferredHelpers, PlatformHelperProviders.h). A process pays for the ops it looks up,
// not for every row x dtype x placement probe of the catalog on its first lookup.

// DELEGATION_ROW_SAMPLE_UNRESOLVED: the program families this vendor's
// mappings demonstrably serve (some row's own sample resolved one), and the
// rows whose own sample never reached a program because that family's
// describer declined it (lrn without its window/bias/alpha/beta arguments,
// cpuB2). A row is a defect only for a family the vendor serves -- a family
// no mapping here covers is not this vendor's finding. The served evidence
// comes from samples too, so a family in which EVERY row's sample is
// unresolved shows none: those rows are recorded instead of dropped
// (delegationUnservedUnresolvedSamples, a report line per row), because a
// sample that never reaches its own family's program is the row's defect
// whichever vendor would have served it. Known once every row of the table
// has resolved (recordDelegationSampleFindings).
struct UnresolvedRow {
  const KernelSpec* row;
  RowProgramKind kind;
  std::string reason;
};

// One registered vendor table and its rows still to resolve. `mappings` and `executor` are the
// provider's process-lifetime objects; the registered helpers hold them by reference.
struct PendingDelegation {
  samediff::Engine engine = samediff::Engine::ENGINE_CPU;
  DeviceProfile device;
  const std::vector<ProgramApiMapping>* mappings = nullptr;
  DelegationMappedExecutor* executor = nullptr;
  // CANONICAL rows by descriptorHash and LEGACY rows by (LegacyOpFamily, opNum), registry order within
  // a key. A key leaves its map when its resolution starts.
  std::unordered_map<LongType, std::vector<const KernelSpec*>> canonical;
  std::map<std::pair<int, int>, std::vector<const KernelSpec*>> legacy;
  std::set<RowProgramKind> servedKinds;
  std::vector<UnresolvedRow> unresolvedRows;
  bool sampleFindingsRecorded = false;
};

// Recursive: a row's probe can look up another op's helper (nativeHelperEngineFor), which resolves that
// op on the same thread. Never destroyed: lookups run from threads that may outlive static destruction.
std::recursive_mutex& delegationResolutionMutex() {
  static auto* mutex = new std::recursive_mutex();
  return *mutex;
}

// Every indexed table, in registration order: the order that decides which table's helper a shared
// (op, engine) gets, as in the eager walk.
std::vector<PendingDelegation*>& pendingDelegations() {
  static auto* pending = new std::vector<PendingDelegation*>();
  return *pending;
}

// True while any table holds a row to resolve: a lookup's fast path once everything has resolved.
std::atomic<bool>& delegationRowsPending() {
  static std::atomic<bool> pending{false};
  return pending;
}

// Probes `row` against `p`'s table and registers its helper. Called with delegationResolutionMutex() held.
void resolveDelegationRow(PendingDelegation& p, const KernelSpec* row) {
  const samediff::Engine engine = p.engine;
  const DeviceProfile& device = p.device;
  const std::vector<ProgramApiMapping>& mappings = *p.mappings;
  DelegationMappedExecutor& executor = *p.executor;
  auto& registrator = ops::OpRegistrator::getInstance();
  const auto noteSample = [&p](const KernelSpec& sampled, bool resolved, const SampleResolution& detail) {
    if (resolved) {
      p.servedKinds.insert(detail.resolvedKind);
    } else if (!detail.anyProgram && detail.declinedKind != RowProgramKind::NATIVE) {
      p.unresolvedRows.push_back({&sampled, detail.declinedKind, detail.declineReason});
    }
  };

    // Canonical dispatch: keyed by descriptorHash, reached through the row's
    // own registered DeclarableOp.
    if (row->identity == KernelIdentityKind::CANONICAL && row->descriptorHash != 0 &&
        registrator.getOperation(row->descriptorHash) != nullptr) {
      std::string why;
      SampleResolution sample;
      const bool resolved = sampleResolvesMapping(*row, device, mappings, why, &sample);
      noteSample(*row, resolved, sample);
      if (!resolved) {
        // No single-region mapping shape-matches this row (e.g. xw_plus_b_bp's row: its three
        // gradients are a fixed, ordered sequence of regions, not one region a single vendor
        // primitive executes directly). A vendor serves one op by one vendor op: the row has no
        // helper on this engine and its calls run native.
        if (env_isDebugAndVerbose())
          sd_debug("Derived delegation helper skipped: %s on engine %d (%s): %s\n", row->name.c_str(),
                   static_cast<int>(engine), device.engine.c_str(), why.c_str());
      } else if (registrator.hasHelper(row->descriptorHash, engine)) {
        // ADR-0155 (Section 9): a row that already has a hand-written
        // helper on `engine` keeps it -- OpRegistrator::registerHelper throws
        // on a duplicate (hash, engine) registration, and the hand-written
        // file is converted or removed only after the coordinator approves
        // it, never silently overwritten here. The census records it as
        // HAND_WRITTEN: a row this provider's mappings resolve but that a
        // hand-written helper still serves -- probed through that SAME
        // hand-written helper's own isUsableWithVersionCheck (the real call's
        // gate), never this provider's structural resolution.
        ops::platforms::PlatformHelper* hand = registrator.getPlatformHelper(row->descriptorHash, engine);
        recordCensus(device, engine, *row, DelegationCensusState::HAND_WRITTEN, hand, sample.resolvedApi,
                     sample.resolvedEntry);
        // ADR-0159 §3k: a derived row the hand helper shadows never runs, so the hand helper
        // bypasses the central admission (the oneDNN/ACL LRN numerics-permission bypass) -- an
        // ISSUE unless registrationGateAllowList() justifies it.
        recordRowDefect("DELEGATION_ROW_SHADOWED_BY_HAND_HELPER", row->name, device.engine,
                        "the derived row resolves this vendor's mappings, but the hand-written helper " +
                            (hand != nullptr ? hand->name() : std::string("(unnamed)")) + " on engine " +
                            std::to_string(static_cast<int>(engine)) +
                            " serves every call instead, bypassing the central admission gates");
        if (env_isDebugAndVerbose())
          sd_debug(
              "Derived delegation helper skipped (hand-written helper already registered): %s on engine %d (%s)\n",
              row->name.c_str(), static_cast<int>(engine), device.engine.c_str());
      } else {
        // Structural resolution (sampleResolvesMapping above) only proves a program shape exists; it
        // never asks the vendor's capability() whether a given call can run. Each real call is
        // admitted on its own operands, and the row's own registration sample is the claim
        // checkRegistrationSamples holds the registration to (DELEGATION_ROW_SAMPLE_DECLINED).
        auto* helper = new DerivedDelegationHelper(*row, engine, device, mappings, executor);
        registrator.registerHelper(helper);
        {
          std::lock_guard<std::mutex> lock(censusMutex());
          derivedRegistrations().push_back(
              {row, device, &mappings, &executor, helper, sample.resolvedApi, sample.resolvedEntry});
        }
        recordCensus(device, engine, *row, DelegationCensusState::DERIVED, helper, sample.resolvedApi,
                     sample.resolvedEntry);
        if (env_isDebugAndVerbose())
          sd_debug("Derived delegation helper registered: %s on engine %d (%s)\n", row->name.c_str(),
                   static_cast<int>(engine), device.engine.c_str());
      }
    }

    // Legacy dispatch (ADR-0155 Section 9 item 3): a LEGACY-identity row
    // ("exp"/"mish"/"logsigmoid"/"precise_gelu"/...) is reached only through
    // its (family, opNum) legacy call, never through a DeclarableOp's
    // descriptorHash; KernelSpec::validate makes legacyFamily set exactly for
    // LEGACY identity. Resolved the same way (sampleResolvesMapping over the
    // SAME row), through the SAME mappings, but registered under (family,
    // opNum, engine) via registerHelperLegacy.
    if (row->identity != KernelIdentityKind::LEGACY || row->legacyFamily == graph::LEGACY_NOT_SET) return;
    const DerivedLegacyFamily* hooked = derivedLegacyFamilyOf(row->legacyFamily);
    if (hooked == nullptr) return;  // no dispatch hook for this family: never reached
    std::string legacyWhy;
    SampleResolution legacySample;
    const bool legacyResolved = sampleResolvesMapping(*row, device, mappings, legacyWhy, &legacySample);
    noteSample(*row, legacyResolved, legacySample);
    if (!legacyResolved) {
      if (env_isDebugAndVerbose())
        sd_debug("Derived delegation legacy helper skipped: %s on engine %d (%s): %s\n", row->name.c_str(),
                 static_cast<int>(engine), device.engine.c_str(), legacyWhy.c_str());
      return;
    }
    ops::platforms::PlatformHelperLegacy* handLegacy =
        registrator.getPlatformHelperLegacy(hooked->family, row->legacyOpNum, engine);
    if (handLegacy != nullptr) {
      // Probed through the hand-written legacy helper's own isUsableWithVersionCheck -- the
      // equivalent real-call authority for a row with no derived helper object to probe.
      recordCensus(device, engine, *row, DelegationCensusState::HAND_WRITTEN, handLegacy, legacySample.resolvedApi,
                   legacySample.resolvedEntry);
      recordRowDefect("DELEGATION_ROW_SHADOWED_BY_HAND_HELPER", row->name, device.engine,
                      "the derived legacy row resolves this vendor's mappings, but a hand-written legacy helper on "
                      "engine " +
                          std::to_string(static_cast<int>(engine)) +
                          " serves every call instead, bypassing the central admission gates");
      if (env_isDebugAndVerbose())
        sd_debug(
            "Derived delegation legacy helper skipped (hand-written legacy helper already registered): %s on "
            "engine %d (%s)\n",
            row->name.c_str(), static_cast<int>(engine), device.engine.c_str());
      return;
    }
    const std::string name =
        std::string(hooked->prefix) + "_" + std::to_string(row->legacyOpNum) + "_" + row->name + "_DERIVED";
    auto* legacyHelper = new DerivedDelegationLegacyHelper(name, hooked->family, row->legacyFamily,
                                                           row->legacyOpNum, engine, device, mappings, executor);
    registrator.registerHelperLegacy(legacyHelper);
    {
      std::lock_guard<std::mutex> lock(censusMutex());
      derivedLegacyRegistrations().push_back({row, device, &mappings, &executor, /*helper=*/nullptr,
                                              legacySample.resolvedApi, legacySample.resolvedEntry});
    }
    recordCensus(device, engine, *row, DelegationCensusState::DERIVED, legacyHelper, legacySample.resolvedApi,
                 legacySample.resolvedEntry);
    if (env_isDebugAndVerbose())
      sd_debug("Derived delegation legacy helper registered: %s on engine %d (%s)\n", row->name.c_str(),
               static_cast<int>(engine), device.engine.c_str());
}

// The table's sample findings, once every row of `p` has resolved. Called with
// delegationResolutionMutex() held.
void recordDelegationSampleFindings(PendingDelegation& p) {
  if (p.sampleFindingsRecorded || !p.canonical.empty() || !p.legacy.empty()) return;
  p.sampleFindingsRecorded = true;
  for (const UnresolvedRow& unresolved : p.unresolvedRows) {
    // A RowGraph composite (ROW_GRAPH) runs every node through its own row's central program: a sample that never
    // reaches a program is the row's graph, or its registration sample, failing to lower, whatever this vendor
    // serves. It is never a vendor capability gap, so it is a row defect even when no ROW_GRAPH row resolved here.
    if (unresolved.kind == RowProgramKind::ROW_GRAPH) {
      recordRowDefect("DELEGATION_ROW_SAMPLE_UNRESOLVED", unresolved.row->name, p.device.engine,
                      std::string("the row's RowGraph never lowers on its own registration sample (") +
                          unresolved.reason +
                          "): every node runs its own row's central program, so the row never registers and every "
                          "call runs native: fix the row's graph or give the row the sample arguments its nodes need");
      continue;
    }
    if (p.servedKinds.count(unresolved.kind) == 0) {
      recordUnservedUnresolvedSample(unresolved.row->name, rowProgramKindName(unresolved.kind), p.device.engine,
                                     unresolved.reason);
      continue;
    }
    recordRowDefect("DELEGATION_ROW_SAMPLE_UNRESOLVED", unresolved.row->name, p.device.engine,
                    std::string("this vendor serves ") + rowProgramKindName(unresolved.kind) +
                        " rows, but the row's own registration sample never reaches a program (" +
                        unresolved.reason +
                        "), so the row never registers and every call runs native: give the row the sample "
                        "arguments its describer needs");
  }
}

// Clears the fast-path flag once no table holds a row. Called with delegationResolutionMutex() held.
void refreshDelegationRowsPending() {
  for (const PendingDelegation* p : pendingDelegations())
    if (!p->canonical.empty() || !p->legacy.empty()) return;
  delegationRowsPending().store(false, std::memory_order_release);
}

// Takes the rows `key` names out of every table `engine` selects (`rowsOf` picks the canonical or the
// legacy map), then resolves them table by table in registration order. Every table's rows leave before
// the first probe: a lookup of the same op from inside a probe (the hand-written-helper check) then finds
// nothing pending, so a later table can never register ahead of an earlier one and take its (op, engine).
// True when it probed any row.
template <typename RowsOf, typename Key>
bool resolveDelegationKey(int engine, RowsOf rowsOf, const Key& key) {
  std::vector<std::pair<PendingDelegation*, std::vector<const KernelSpec*>>> work;
  for (PendingDelegation* p : pendingDelegations()) {
    if (engine != ops::kAnyHelperEngine && static_cast<int>(p->engine) != engine) continue;
    auto& rows = rowsOf(*p);
    const auto found = rows.find(key);
    if (found == rows.end()) continue;
    work.emplace_back(p, std::move(found->second));
    rows.erase(found);
  }
  if (work.empty()) return false;
  // The probes run inside whichever lookup named the op; their handled declines are not its errors.
  const ErrorContextProbeGuard callerError;
  for (const auto& item : work)
    for (const KernelSpec* row : item.second) resolveDelegationRow(*item.first, row);
  return true;
}

auto& canonicalRowsOf(PendingDelegation& p) { return p.canonical; }
auto& legacyRowsOf(PendingDelegation& p) { return p.legacy; }

// DeferredHelperResolver::resolveOp.
void resolveDelegationOp(LongType hash, int engine) {
  if (!delegationRowsPending().load(std::memory_order_acquire)) return;
  std::lock_guard<std::recursive_mutex> lock(delegationResolutionMutex());
  if (resolveDelegationKey(engine, &canonicalRowsOf, hash)) refreshDelegationRowsPending();
}

// DeferredHelperResolver::resolveLegacy.
void resolveDelegationLegacy(int family, int opNum, int engine) {
  if (!delegationRowsPending().load(std::memory_order_acquire)) return;
  std::lock_guard<std::recursive_mutex> lock(delegationResolutionMutex());
  if (resolveDelegationKey(engine, &legacyRowsOf, std::make_pair(family, opNum))) refreshDelegationRowsPending();
}

// DeferredHelperResolver::resolveAll: every row in registry order, each across the tables in registration
// order, then each table's sample findings.
void resolveAllDelegations() {
  std::lock_guard<std::recursive_mutex> lock(delegationResolutionMutex());
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
    if (row == nullptr) continue;
    if (row->identity == KernelIdentityKind::CANONICAL) {
      resolveDelegationKey(ops::kAnyHelperEngine, &canonicalRowsOf, row->descriptorHash);
    } else if (row->identity == KernelIdentityKind::LEGACY) {
      const DerivedLegacyFamily* hooked = derivedLegacyFamilyOf(row->legacyFamily);
      if (hooked != nullptr)
        resolveDelegationKey(ops::kAnyHelperEngine, &legacyRowsOf,
                             std::make_pair(static_cast<int>(hooked->family), row->legacyOpNum));
    }
  }
  for (PendingDelegation* p : pendingDelegations()) recordDelegationSampleFindings(*p);
  refreshDelegationRowsPending();
}

}  // namespace

void registerDerivedDelegationHelpers(samediff::Engine engine, const DeviceProfile& device,
                                      const std::vector<ProgramApiMapping>& mappings,
                                      DelegationMappedExecutor& executor) {
  // A cached resolution names helpers and mappings by address: none survives a registration.
  clearDelegationResolutionCache();
  recordUnenumeratedApis(device, mappings);
  // A provider can run before anything else has populated the catalog.
  registerBuiltinKernelSpecs();
  static const bool resolverRegistered = ops::registerDeferredHelperResolver(
      "derived delegation helpers", {&resolveDelegationOp, &resolveDelegationLegacy, &resolveAllDelegations});
  (void)resolverRegistered;
  auto& registrator = ops::OpRegistrator::getInstance();
  auto* pending = new PendingDelegation();
  pending->engine = engine;
  pending->device = device;
  pending->mappings = &mappings;
  pending->executor = &executor;
  // The rows the eager walk probed: a CANONICAL row reached through its own registered DeclarableOp, and a
  // LEGACY row whose family has a dispatch hook. Indexing probes nothing.
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
    if (row == nullptr) continue;
    if (row->identity == KernelIdentityKind::CANONICAL && row->descriptorHash != 0 &&
        registrator.getOperation(row->descriptorHash) != nullptr)
      pending->canonical[row->descriptorHash].push_back(row);
    if (row->identity != KernelIdentityKind::LEGACY || row->legacyFamily == graph::LEGACY_NOT_SET) continue;
    const DerivedLegacyFamily* hooked = derivedLegacyFamilyOf(row->legacyFamily);
    if (hooked != nullptr) pending->legacy[{static_cast<int>(hooked->family), row->legacyOpNum}].push_back(row);
  }
  std::lock_guard<std::recursive_mutex> lock(delegationResolutionMutex());
  pendingDelegations().push_back(pending);
  delegationRowsPending().store(true, std::memory_order_release);
}

void auditDelegatedAttributeReads(const DeviceProfile& device, const std::vector<DelegatedOp>& ops) {
  for (const DelegatedOp& op : ops) {
    if (op.primitive == nullptr) continue;  // registerDelegationBackend throws on this first
    std::set<std::string> provided;
    for (const ProgramAttributeMap& projection : op.mapping.attributes) provided.insert(projection.target);
    for (const ProgramAttribute& constraint : op.mapping.constraints) provided.insert(constraint.name);
    const auto audit = [&](const std::string& reader, const std::vector<const char*>& reads) {
      for (const char* read : reads) {
        if (read == nullptr || provided.count(read) != 0) continue;
        recordRowDefect("DELEGATION_CALL_ATTRIBUTE_UNPROVIDED",
                        op.mapping.api + ":" + op.mapping.entry + " (" + op.mapping.semantic + ")", device.engine,
                        reader + " reads '" + read +
                            "' through callInts/callReals/callText, but the mapping neither projects nor "
                            "constrains it, so every resolved call throws at run time: project or constrain it "
                            "in the mapping");
      }
    };
    audit(std::string("primitive ") + op.primitive->name(), op.primitive->attributeReads(op.mapping));
    for (const auto* bindings : {&op.inputs, &op.outputs})
      for (const OperandBinding& binding : *bindings)
        for (const OperandAdapter* adapter : binding)
          if (adapter != nullptr)
            audit(std::string("adapter ") + adapter->name(), adapter->attributeReads(op.mapping));
  }
}

}  // namespace kernelspec
}  // namespace sd
