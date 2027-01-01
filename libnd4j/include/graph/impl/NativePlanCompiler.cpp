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

#include <array/ByteOrderUtils.h>
#include <array/DataTypeConversions.h>
#include <array/DataTypeUtils.h>
#include <graph/NativePlanCompiler.h>
#include <graph/impl/AttentionWriteContract.h>
#include <graph/DspLoopStructure.h>
#include <graph/PlanDefinition.h>
#include <graph/ExecutionState.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspSegmentOutputUtils.h>
#include <graph/GraphBackendResolver.h>
#include <graph/Node.h>
#include <graph/generated/graph_generated.h>
#include <helpers/helper_hash.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/OpTraitArity.h>
#include <system/common.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <deque>
#include <functional>
#include <queue>
#include <string_view>
#include <unordered_set>

// Bring in FlatBuffer-generated types from the ::graph namespace
using namespace ::graph;

namespace sd {
namespace graph {

int legacyOpTypeForFlatOp(::graph::OpType opType, int numInputs) noexcept {
  switch (opType) {
    case ::graph::OpType_TRANSFORM_FLOAT:
      return numInputs > 1 ? LEGACY_PAIRWISE_TRANSFORM
                           : LEGACY_TRANSFORM_FLOAT;
    case ::graph::OpType_TRANSFORM_SAME:
      return numInputs > 1 ? LEGACY_PAIRWISE_TRANSFORM
                           : LEGACY_TRANSFORM_SAME;
    case ::graph::OpType_TRANSFORM_STRICT:
      return numInputs > 1 ? LEGACY_PAIRWISE_TRANSFORM
                           : LEGACY_TRANSFORM_STRICT;
    case ::graph::OpType_TRANSFORM_ANY:
      return numInputs > 1 ? LEGACY_PAIRWISE_TRANSFORM
                           : LEGACY_TRANSFORM_ANY;
    case ::graph::OpType_TRANSFORM_BOOL:
      return LEGACY_TRANSFORM_BOOL;
    case ::graph::OpType_PAIRWISE:
      return LEGACY_PAIRWISE_TRANSFORM;
    case ::graph::OpType_PAIRWISE_BOOL:
      return LEGACY_PAIRWISE_BOOL;
    case ::graph::OpType_SCALAR:
      return LEGACY_SCALAR;
    case ::graph::OpType_SCALAR_BOOL:
      return LEGACY_SCALAR_BOOL;
    case ::graph::OpType_REDUCE_FLOAT:
      return LEGACY_REDUCE_FLOAT;
    case ::graph::OpType_REDUCE_SAME:
      return LEGACY_REDUCE_SAME;
    case ::graph::OpType_REDUCE_BOOL:
      return LEGACY_REDUCE_BOOL;
    case ::graph::OpType_REDUCE_LONG:
      return LEGACY_REDUCE_LONG;
    case ::graph::OpType_REDUCE_3:
      return LEGACY_REDUCE3;
    case ::graph::OpType_SUMMARYSTATS:
      return LEGACY_STATS;
    case ::graph::OpType_INDEX_REDUCE:
      return LEGACY_INDEX_REDUCE;
    case ::graph::OpType_BROADCAST:
      return LEGACY_BROADCAST;
    case ::graph::OpType_BROADCAST_BOOL:
      return LEGACY_BROADCAST_BOOL;
    case ::graph::OpType_RANDOM:
      return LEGACY_RANDOM;
    default:
      return LEGACY_NOT_SET;
  }
}

namespace {
bool asciiEqIgnoreCase(const char* a, const char* lowerB) noexcept {
  if (a == nullptr || lowerB == nullptr) return false;
  while (*a != '\0' && *lowerB != '\0') {
    unsigned char ca = static_cast<unsigned char>(*a++);
    if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + ('a' - 'A'));
    if (static_cast<char>(ca) != *lowerB++) return false;
  }
  return *a == '\0' && *lowerB == '\0';
}

bool asciiStartsWithIgnoreCase(const char* a, const char* lowerPrefix) noexcept {
  if (a == nullptr || lowerPrefix == nullptr) return false;
  while (*lowerPrefix != '\0') {
    if (*a == '\0') return false;
    unsigned char ca = static_cast<unsigned char>(*a++);
    if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + ('a' - 'A'));
    if (static_cast<char>(ca) != *lowerPrefix++) return false;
  }
  return true;
}

ControlFlowType classifyControlFlowOpName(const char* name) noexcept {
  if (name == nullptr || name[0] == '\0') return CF_NONE;
  const char c0 = (name[0] >= 'A' && name[0] <= 'Z') ? static_cast<char>(name[0] + ('a' - 'A')) : name[0];
  switch (c0) {
    case 's': return asciiEqIgnoreCase(name, "switch") ? CF_SWITCH : CF_NONE;
    case 'm': return asciiEqIgnoreCase(name, "merge") ? CF_MERGE : CF_NONE;
    case 'e':
      if (asciiEqIgnoreCase(name, "enter")) return CF_ENTER;
      if (asciiEqIgnoreCase(name, "exit")) return CF_EXIT;
      return CF_NONE;
    case 'n': return asciiEqIgnoreCase(name, "next_iteration") ? CF_NEXT_ITERATION : CF_NONE;
    case 'l': return asciiEqIgnoreCase(name, "loop_cond") ? CF_LOOP_COND : CF_NONE;
    default: return CF_NONE;
  }
}

bool isTensorArrayOpName(const char* name) noexcept {
  if (name == nullptr || (name[0] != 't' && name[0] != 'T')) return false;
  return asciiStartsWithIgnoreCase(name, "tensorarray") ||
         asciiStartsWithIgnoreCase(name, "tensor_array");
}

inline const char* rawNodeOpNameCStr(const FlatNode* node) noexcept {
  if (node->opName() != nullptr) return node->opName()->c_str();
  if (node->name() != nullptr) return node->name()->c_str();
  return "";
}

bool flatScalarAsDouble(const ::graph::FlatArray* flatScalar, double* value,
                        std::string* errorMessage) {
  if (flatScalar == nullptr || value == nullptr) {
    if (errorMessage != nullptr) *errorMessage = "FlatNode scalar is null";
    return false;
  }
  auto* buffer = flatScalar->buffer();
  if (buffer == nullptr) {
    if (errorMessage != nullptr) *errorMessage = "FlatNode scalar has no data buffer";
    return false;
  }

  try {
    const auto dataType = sd::DataTypeUtils::fromFlatDataType(flatScalar->dtype());
    const auto elementSize = sd::DataTypeUtils::sizeOf(dataType);
    if (elementSize == 0 || buffer->size() < elementSize) {
      if (errorMessage != nullptr) {
        *errorMessage = "FlatNode scalar buffer is smaller than its declared data type";
      }
      return false;
    }
    sd::DataTypeConversions<double>::convertType(
        value, const_cast<int8_t*>(buffer->data()), dataType,
        sd::ByteOrderUtils::fromFlatByteOrder(flatScalar->byteOrder()), 1);
    return true;
  } catch (const std::exception& error) {
    safeSetErrorContext(1, error.what());
    if (errorMessage != nullptr) *errorMessage = error.what();
    return false;
  }
}
}  // namespace

// Op classification is owned by each operation's OpDescriptor.

static bool hasOpTrait(sd::ops::DeclarableOp* op, uint64_t trait) {
  if (op && op->getOpDescriptor()) {
    return op->getOpDescriptor()->hasAnyTrait(trait);
  }
  return false;
}

// ─── Compile FlatGraph → NativeDynamicShapePlan ─────────────────────────────

NativeDynamicShapePlan* NativePlanCompiler::compile(
    const ::graph::FlatGraph* graph,
    const std::unordered_map<std::string, NDArray*>& variables,
    const std::vector<std::string>& requestedOutputs,
    GraphExecutionMode mode,
    std::string* errorMessage,
    const NativePlanCompileOptions& compileOptions) {

  if (errorMessage != nullptr) errorMessage->clear();
  auto fail = [&](const std::string& message) -> NativeDynamicShapePlan* {
    if (errorMessage != nullptr) *errorMessage = message;
    DSP_DIAG(COMPILE, "NativePlanCompiler::compile: %s", message.c_str());
    return nullptr;
  };

  if (!graph) return fail("FlatGraph is null");

  auto* nodes = graph->nodes();
  auto* flatVars = graph->variables();
  if (!nodes || nodes->size() == 0) return fail("FlatGraph has no nodes");

  DSP_DIAG(COMPILE, "NativePlanCompiler::compile: ENTER nodes=%d vars=%d requestedOutputs=%d",
           (int)nodes->size(), flatVars ? (int)flatVars->size() : 0, (int)requestedOutputs.size());

  // ── Step 1: Build variable type and exact identity maps ───────────────────
  std::unordered_set<std::string> constants;
  std::unordered_set<std::string> placeholders;
  std::unordered_set<std::string> variableNames;

  auto pairKey = [](int first, int second) -> uint64_t {
    return (static_cast<uint64_t>(static_cast<uint32_t>(first)) << 32U) |
           static_cast<uint32_t>(second);
  };
  std::unordered_map<uint64_t, const ::graph::FlatVariable*> variableByPair;

  if (flatVars) {
    const size_t nVars = flatVars->size();
    variableByPair.reserve(nVars * 2 + 16);
    constants.reserve(nVars / 2 + 16);
    placeholders.reserve(64);
    variableNames.reserve(nVars / 2 + 16);
    for (unsigned int i = 0; i < flatVars->size(); i++) {
      auto* fv = flatVars->Get(i);
      if (!fv || !fv->name()) continue;
      std::string name = fv->name()->str();
      if (fv->id()) {
        variableByPair[pairKey(fv->id()->first(), fv->id()->second())] = fv;
      }
      auto vtype = fv->variabletype();
      switch (vtype) {
        case VarType_CONSTANT: constants.insert(std::move(name)); break;
        case VarType_PLACEHOLDER: placeholders.insert(std::move(name)); break;
        case VarType_VARIABLE: variableNames.insert(std::move(name)); break;
        default: break;
      }
    }
  }

  // ── Step 2: Index executable nodes and their exact outputs ────────────────
  const size_t rawNodeCount = nodes->size();
  std::vector<const FlatNode*> serializedOpNodes;
  serializedOpNodes.reserve(rawNodeCount);
  std::unordered_map<int, const FlatNode*> nodeById;
  nodeById.reserve(rawNodeCount * 2 + 16);
  std::unordered_map<const FlatNode*, int> serializedIndex;
  serializedIndex.reserve(rawNodeCount * 2 + 16);
  for (unsigned int i = 0; i < nodes->size(); i++) {
    auto* node = nodes->Get(i);
    if (!node) continue;
    auto opType = node->opType();
    // Skip VARIABLE and LOGIC types
    if (opType == OpType_VARIABLE || opType == OpType_LOGIC) continue;
    if (!nodeById.emplace(node->id(), node).second) {
      return fail("duplicate executable node id: " + std::to_string(node->id()));
    }
    serializedIndex.emplace(node, static_cast<int>(serializedOpNodes.size()));
    serializedOpNodes.push_back(node);
  }

  if (serializedOpNodes.empty()) {
    return fail("FlatGraph has no executable operation nodes");
  }

  auto outputCountFor = [](const FlatNode* node) -> int {
    auto* names = node->outputNames();
    return names != nullptr && names->size() > 0
               ? static_cast<int>(names->size())
               : 1;
  };
  auto outputNameFor = [&](const FlatNode* node, int outputIndex) -> std::string {
    auto* names = node->outputNames();
    if (names != nullptr && outputIndex >= 0 &&
        outputIndex < static_cast<int>(names->size()) &&
        names->Get(outputIndex) != nullptr) {
      return names->Get(outputIndex)->str();
    }
    auto variableIt = variableByPair.find(pairKey(node->id(), outputIndex));
    if (variableIt != variableByPair.end() && variableIt->second->name()) {
      return variableIt->second->name()->str();
    }
    std::string name = node->name() ? node->name()->str()
                                    : ("node_" + std::to_string(node->id()));
    if (outputIndex > 0) name += ":" + std::to_string(outputIndex);
    return name;
  };

  const size_t numSerialized = serializedOpNodes.size();
  std::unordered_map<uint64_t, int> producerIdxByPair;
  producerIdxByPair.reserve(numSerialized * 2 + 16);
  std::unordered_map<std::string, int> producerIdxByOutputName;
  producerIdxByOutputName.reserve(numSerialized * 2 + 16);
  std::vector<std::vector<std::string>> nodeOutputNamesByIdx(numSerialized);
  for (size_t serIdx = 0; serIdx < numSerialized; ++serIdx) {
    const auto* node = serializedOpNodes[serIdx];
    auto& outputNames = nodeOutputNamesByIdx[serIdx];
    const int outputCount = outputCountFor(node);
    outputNames.reserve(outputCount);
    for (int outputIndex = 0; outputIndex < outputCount; outputIndex++) {
      auto name = outputNameFor(node, outputIndex);
      if (name.empty()) {
        return fail("empty output variable name for node id " +
                    std::to_string(node->id()));
      }
      if (!producerIdxByOutputName.emplace(name, static_cast<int>(serIdx)).second) {
        return fail("duplicate output variable name: " + name);
      }
      const auto key = pairKey(node->id(), outputIndex);
      if (!producerIdxByPair.emplace(key, static_cast<int>(serIdx)).second) {
        return fail("duplicate executable output identity (" +
                    std::to_string(node->id()) + "," +
                    std::to_string(outputIndex) + ")");
      }
      outputNames.push_back(std::move(name));
    }
  }

  struct InputBinding {
    bool valid = false;
    int sourceId = 0;
    int outputIndex = 0;
    std::string name;
    const FlatNode* producer = nullptr;
    const ::graph::FlatVariable* variable = nullptr;
  };

  auto inputCountFor = [](const FlatNode* node) -> int {
    auto* paired = node->inputPaired();
    if (paired != nullptr && paired->size() > 0) {
      return static_cast<int>(paired->size());
    }
    auto* legacy = node->input();
    return legacy != nullptr ? static_cast<int>(legacy->size()) : 0;
  };

  // Zero-alloc input resolution used by reachability DFS and Kahn topological sort.
  auto resolveInputProducerIdx = [&](const FlatNode* node, int inputIndex, int& outProducerIdx) -> bool {
    outProducerIdx = -1;
    int sourceId = 0;
    int outputIndex = 0;
    auto* paired = node->inputPaired();
    if (paired != nullptr && paired->size() > 0) {
      if (inputIndex < 0 || inputIndex >= static_cast<int>(paired->size()) ||
          paired->Get(inputIndex) == nullptr) {
        return false;
      }
      sourceId = paired->Get(inputIndex)->first();
      outputIndex = paired->Get(inputIndex)->second();
    } else {
      auto* legacy = node->input();
      if (legacy == nullptr || inputIndex < 0 ||
          inputIndex >= static_cast<int>(legacy->size())) {
        return false;
      }
      sourceId = legacy->Get(inputIndex);
      outputIndex = 0;
    }

    const auto key = pairKey(sourceId, outputIndex);
    const ::graph::FlatVariable* variable = nullptr;
    auto variableIt = variableByPair.find(key);
    if (variableIt != variableByPair.end()) {
      variable = variableIt->second;
      if (variable->variabletype() != VarType_ARRAY) {
        return variable->name() != nullptr && variable->name()->size() > 0;
      }
    }

    auto producerIt = producerIdxByPair.find(key);
    if (producerIt != producerIdxByPair.end()) {
      const int prodIdx = producerIt->second;
      const auto& names = nodeOutputNamesByIdx[prodIdx];
      if (outputIndex >= 0 && outputIndex < static_cast<int>(names.size())) {
        outProducerIdx = prodIdx;
        return true;
      }
    }

    return variable != nullptr && variable->name() != nullptr && variable->name()->size() > 0;
  };

  auto resolveInput = [&](const FlatNode* node, int inputIndex) -> InputBinding {
    InputBinding binding;
    auto* paired = node->inputPaired();
    if (paired != nullptr && paired->size() > 0) {
      if (inputIndex < 0 || inputIndex >= static_cast<int>(paired->size()) ||
          paired->Get(inputIndex) == nullptr) {
        return binding;
      }
      binding.sourceId = paired->Get(inputIndex)->first();
      binding.outputIndex = paired->Get(inputIndex)->second();
    } else {
      auto* legacy = node->input();
      if (legacy == nullptr || inputIndex < 0 ||
          inputIndex >= static_cast<int>(legacy->size())) {
        return binding;
      }
      binding.sourceId = legacy->Get(inputIndex);
      binding.outputIndex = 0;
    }

    const auto key = pairKey(binding.sourceId, binding.outputIndex);
    auto variableIt = variableByPair.find(key);
    if (variableIt != variableByPair.end()) {
      binding.variable = variableIt->second;
      // PLACEHOLDER/CONSTANT/VARIABLE identities are external even when their
      // first ID collides with an executable node ID. ARRAY identities describe
      // operation outputs and therefore defer to an exact producer when present.
      if (binding.variable->variabletype() != VarType_ARRAY) {
        binding.name = binding.variable->name() ? binding.variable->name()->str() : "";
        binding.valid = !binding.name.empty();
        return binding;
      }
    }

    auto producerIt = producerIdxByPair.find(key);
    if (producerIt != producerIdxByPair.end()) {
      const int prodIdx = producerIt->second;
      binding.producer = serializedOpNodes[prodIdx];
      const auto& names = nodeOutputNamesByIdx[prodIdx];
      if (binding.outputIndex >= 0 &&
          binding.outputIndex < static_cast<int>(names.size())) {
        binding.name = names[binding.outputIndex];
        binding.valid = true;
        return binding;
      }
    }

    if (binding.variable != nullptr && binding.variable->name()) {
      binding.name = binding.variable->name()->str();
      binding.valid = !binding.name.empty();
    }
    return binding;
  };

  // ── Step 3: Retain only operations needed by the requested outputs ────────
  std::vector<uint8_t> reachableFlags(numSerialized, 0);
  size_t reachableCount = 0;
  std::vector<int> pending;
  if (requestedOutputs.empty()) {
    pending.resize(numSerialized);
    for (size_t i = 0; i < numSerialized; ++i) pending[i] = static_cast<int>(i);
  } else {
    pending.reserve(requestedOutputs.size() * 4);
    for (const auto& output : requestedOutputs) {
      auto producerIt = producerIdxByOutputName.find(output);
      if (producerIt == producerIdxByOutputName.end()) {
        return fail("requested output is not produced by the graph: " + output);
      }
      pending.push_back(producerIt->second);
    }
  }
  while (!pending.empty()) {
    const int nodeIdx = pending.back();
    pending.pop_back();
    if (reachableFlags[nodeIdx]) continue;
    reachableFlags[nodeIdx] = 1;
    ++reachableCount;
    const FlatNode* node = serializedOpNodes[nodeIdx];
    const int inputCount = inputCountFor(node);
    for (int inputIndex = 0; inputIndex < inputCount; inputIndex++) {
      int producerIdx = -1;
      if (!resolveInputProducerIdx(node, inputIndex, producerIdx)) {
        return fail("cannot resolve input " + std::to_string(inputIndex) +
                    " of node id " + std::to_string(node->id()));
      }
      if (producerIdx >= 0 && producerIdx != nodeIdx && !reachableFlags[producerIdx]) {
        pending.push_back(producerIdx);
      }
    }
  }

  // Stable Kahn ordering preserves serialized order for independent operations
  // while guaranteeing that every ordinary producer precedes its consumers.
  std::vector<int> indegree(numSerialized, 0);
  std::vector<std::vector<int>> consumers(numSerialized);
  for (int consumerIndex = 0; consumerIndex < static_cast<int>(numSerialized); ++consumerIndex) {
    if (!reachableFlags[consumerIndex]) continue;
    const FlatNode* node = serializedOpNodes[consumerIndex];
    int seenInline[8];
    int seenInlineCount = 0;
    std::vector<int> seenOverflow;
    const int inputCount = inputCountFor(node);
    for (int inputIndex = 0; inputIndex < inputCount; inputIndex++) {
      int producerIndex = -1;
      if (!resolveInputProducerIdx(node, inputIndex, producerIndex) ||
          producerIndex < 0 || producerIndex == consumerIndex ||
          !reachableFlags[producerIndex]) {
        continue;
      }
      bool dup = false;
      for (int k = 0; k < seenInlineCount; ++k) {
        if (seenInline[k] == producerIndex) {
          dup = true;
          break;
        }
      }
      if (!dup && !seenOverflow.empty()) {
        for (int prev : seenOverflow) {
          if (prev == producerIndex) {
            dup = true;
            break;
          }
        }
      }
      if (!dup) {
        if (seenInlineCount < 8) {
          seenInline[seenInlineCount++] = producerIndex;
        } else {
          seenOverflow.push_back(producerIndex);
        }
        indegree[consumerIndex]++;
        consumers[producerIndex].push_back(consumerIndex);
      }
    }
  }

  std::priority_queue<int, std::vector<int>, std::greater<int>> ready;
  for (int index = 0; index < static_cast<int>(numSerialized); index++) {
    if (reachableFlags[index] && indegree[index] == 0) {
      ready.push(index);
    }
  }
  std::vector<const FlatNode*> opNodes;
  opNodes.reserve(reachableCount);
  while (!ready.empty()) {
    const int index = ready.top();
    ready.pop();
    opNodes.push_back(serializedOpNodes[index]);
    for (const int consumer : consumers[index]) {
      if (--indegree[consumer] == 0) ready.push(consumer);
    }
  }
  if (opNodes.size() != reachableCount) {
    bool hasControlFlowCycle = false;
    for (int index = 0; index < static_cast<int>(numSerialized); index++) {
      if (!reachableFlags[index] || indegree[index] == 0) continue;
      const auto* node = serializedOpNodes[index];
      if (classifyControlFlowOpName(rawNodeOpNameCStr(node)) != CF_NONE) {
        hasControlFlowCycle = true;
        break;
      }
    }
    if (!hasControlFlowCycle) {
      return fail("cycle detected while topologically ordering requested graph operations");
    }
    // Control-flow loop backedges are intentionally cyclic. Keep the acyclic
    // prefix and append the remaining loop operations in serialized order.
    std::vector<uint8_t> alreadyOrdered(numSerialized, 0);
    for (const auto* node : opNodes) alreadyOrdered[serializedIndex.at(node)] = 1;
    for (size_t index = 0; index < numSerialized; ++index) {
      if (reachableFlags[index] && !alreadyOrdered[index]) opNodes.push_back(serializedOpNodes[index]);
    }
  }

  // Cache custom DeclarableOp* resolved during Step 3b/Step 6 so repeated op
  // names across hundreds of graph nodes resolve in O(1) without constructing
  // temporary std::strings or acquiring OpRegistrator's mutex per node.
  std::deque<std::string> cachedOpNameStorage;
  std::unordered_map<std::string_view, sd::ops::DeclarableOp*> cachedOpByName;
  cachedOpByName.reserve(128);
  std::unordered_map<LongType, sd::ops::DeclarableOp*> cachedOpByHash;
  cachedOpByHash.reserve(64);
  auto resolveDeclarableOpByName = [&](const char* nameCStr) -> sd::ops::DeclarableOp* {
    if (nameCStr == nullptr || nameCStr[0] == '\0') return nullptr;
    const std::string_view sv(nameCStr);
    auto it = cachedOpByName.find(sv);
    if (it != cachedOpByName.end()) return it->second;
    sd::ops::DeclarableOp* op = sd::ops::OpRegistrator::getInstance().getOperation(nameCStr);
    cachedOpNameStorage.emplace_back(sv.data(), sv.size());
    cachedOpByName.emplace(std::string_view(cachedOpNameStorage.back()), op);
    return op;
  };
  auto resolveDeclarableOpByHash = [&](LongType opHash) -> sd::ops::DeclarableOp* {
    auto it = cachedOpByHash.find(opHash);
    if (it != cachedOpByHash.end()) return it->second;
    sd::ops::DeclarableOp* op = sd::ops::OpRegistrator::getInstance().getOperation(opHash);
    cachedOpByHash.emplace(opHash, op);
    return op;
  };
  std::vector<sd::ops::DeclarableOp*> resolvedCustomOpBySerIdx(numSerialized, nullptr);
  std::vector<uint8_t> resolvedCustomOpDoneBySerIdx(numSerialized, 0);

  // Capturability-aware two-wave hysteresis Kahn scheduler (mirrors Java
  // DynamicShapePlanCompiler::coalesceCapturableSchedule). Groups independent
  // non-capturable ops (dynamic-output-size, runtime-tensor strided_slice,
  // native-host-loop) away from capturable compute ops to avoid segment
  // fragmentation while strictly preserving all RAW and stateful/RNG/in-place
  // alias ordering constraints. Fast-exits untouched when there are <= 2
  // capturable/non-capturable transitions or any control-flow / tensor-array ops.
  if (opNodes.size() == reachableCount && opNodes.size() > 3) {
    const size_t nNodes = opNodes.size();
    std::vector<uint8_t> nodeCapturable(nNodes, 1);
    std::vector<uint8_t> nodeBarrier(nNodes, 0);
    std::vector<uint8_t> nodeView(nNodes, 0);
    bool canCoalesce = true;
    for (size_t i = 0; i < nNodes; ++i) {
      const FlatNode* node = opNodes[i];
      const char* rawName = rawNodeOpNameCStr(node);
      if (classifyControlFlowOpName(rawName) != CF_NONE || isTensorArrayOpName(rawName)) {
        canCoalesce = false;
        break;
      }
      const int numInputs = inputCountFor(node);
      uint64_t opTraits = 0;
      bool customWritesInput = false;
      if (node->opType() == OpType_CUSTOM) {
        auto* declOp = resolveDeclarableOpByName(rawName);
        if (!declOp) {
          declOp = resolveDeclarableOpByHash(node->opNum());
        }
        const int serIdx = serializedIndex.at(node);
        resolvedCustomOpBySerIdx[serIdx] = declOp;
        resolvedCustomOpDoneBySerIdx[serIdx] = 1;
        if (declOp != nullptr && declOp->getOpDescriptor() != nullptr) {
          const auto* desc = declOp->getOpDescriptor();
          opTraits = desc->getTraits64();
          for (int inp = 0; inp < numInputs; ++inp) {
            if (desc->writesInputInPlace(inp, numInputs)) {
              customWritesInput = true;
              break;
            }
          }
        }
      }
      const bool fixedExtentTernary =
          (opTraits & sd::ops::OP_TRAIT_TERNARY_ELEMENTWISE) != 0 && numInputs == 3;
      const bool dynamicOutputSize =
          (opTraits & sd::ops::OP_TRAIT_DYNAMIC_OUTPUT_SIZE) != 0 && !fixedExtentTernary;
      const bool runtimeSlice =
          (opTraits & sd::ops::OP_TRAIT_SLICE) != 0 &&
          (opTraits & sd::ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE) != 0 &&
          numInputs > 1;
      const bool hostLoop = (opTraits & sd::ops::OP_TRAIT_NATIVE_HOST_LOOP) != 0;
      nodeCapturable[i] = (!dynamicOutputSize && !runtimeSlice && !hostLoop) ? 1 : 0;
      nodeView[i] = (opTraits & sd::ops::OP_TRAIT_VIEW_PRODUCING) != 0 ? 1 : 0;
      nodeBarrier[i] = ((opTraits & sd::ops::OP_TRAIT_STATEFUL) != 0 ||
                        node->opType() == OpType_RANDOM ||
                        customWritesInput) ? 1 : 0;
    }

    size_t origTransitions = 0;
    if (canCoalesce) {
      for (size_t i = 1; i < nNodes; ++i) {
        if (nodeCapturable[i] != nodeCapturable[i - 1]) ++origTransitions;
      }
    }
    if (canCoalesce && origTransitions > 2) {
      std::unordered_map<const FlatNode*, size_t> posMap;
      posMap.reserve(nNodes * 2);
      for (size_t i = 0; i < nNodes; ++i) posMap[opNodes[i]] = i;

      std::vector<std::vector<size_t>> adj(nNodes);
      std::vector<std::unordered_set<size_t>> adjSet(nNodes);
      std::vector<int> inDeg(nNodes, 0);
      auto addEdge = [&](size_t u, size_t v) {
        if (u != v && adjSet[u].insert(v).second) {
          adj[u].push_back(v);
          inDeg[v]++;
        }
      };

      bool anyBarrier = false;
      for (size_t v = 0; v < nNodes; ++v) {
        if (nodeBarrier[v]) anyBarrier = true;
        const FlatNode* node = opNodes[v];
        const int inputCount = inputCountFor(node);
        for (int inputIndex = 0; inputIndex < inputCount; ++inputIndex) {
          int producerSerIdx = -1;
          if (!resolveInputProducerIdx(node, inputIndex, producerSerIdx) || producerSerIdx < 0) continue;
          const FlatNode* prodNode = serializedOpNodes[producerSerIdx];
          if (prodNode == node) continue;
          auto pit = posMap.find(prodNode);
          if (pit != posMap.end()) addEdge(pit->second, v);
        }
      }

      if (anyBarrier) {
        // Conservatively serialize every barrier node against all prior/subsequent
        // barriers and all nodes sharing any touched variable or alias root.
        std::unordered_map<std::string, std::string> aliasParent;
        std::unordered_map<std::string, std::vector<size_t>> varTouchers;
        for (size_t i = 0; i < nNodes; ++i) {
          const FlatNode* node = opNodes[i];
          const int inputCount = inputCountFor(node);
          std::string in0Key;
          for (int inputIndex = 0; inputIndex < inputCount; ++inputIndex) {
            const auto binding = resolveInput(node, inputIndex);
            if (!binding.valid) continue;
            const std::string key = binding.producer != nullptr
                ? ("n:" + std::to_string(binding.producer->id()) + ":" + std::to_string(binding.outputIndex))
                : ("e:" + binding.name);
            if (inputIndex == 0) in0Key = key;
            varTouchers[key].push_back(i);
          }
          const auto& outs = nodeOutputNamesByIdx[serializedIndex.at(node)];
          for (size_t oi = 0; oi < outs.size(); ++oi) {
            const std::string outKey = "n:" + std::to_string(node->id()) + ":" + std::to_string(oi);
            varTouchers[outKey].push_back(i);
            if (nodeView[i] && oi == 0 && !in0Key.empty()) {
              aliasParent[outKey] = in0Key;
            }
          }
        }
        auto findRoot = [&](const std::string& k) -> std::string {
          std::string cur = k;
          for (int depth = 0; depth < 64; ++depth) {
            auto it = aliasParent.find(cur);
            if (it == aliasParent.end()) break;
            cur = it->second;
          }
          return cur;
        };
        std::unordered_map<std::string, std::vector<size_t>> classTouchers;
        for (const auto& kv : varTouchers) {
          const std::string root = findRoot(kv.first);
          auto& dst = classTouchers[root];
          dst.insert(dst.end(), kv.second.begin(), kv.second.end());
        }
        for (auto& kv : classTouchers) {
          auto& touchers = kv.second;
          std::sort(touchers.begin(), touchers.end());
          touchers.erase(std::unique(touchers.begin(), touchers.end()), touchers.end());
          bool hasBar = false;
          for (size_t idx : touchers) {
            if (nodeBarrier[idx]) { hasBar = true; break; }
          }
          if (!hasBar) continue;
          for (size_t t = 1; t < touchers.size(); ++t) {
            addEdge(touchers[t - 1], touchers[t]);
          }
        }
        size_t prevBar = nNodes;
        for (size_t i = 0; i < nNodes; ++i) {
          if (nodeBarrier[i]) {
            if (prevBar < nNodes) addEdge(prevBar, i);
            prevBar = i;
          }
        }
      }

      std::priority_queue<size_t, std::vector<size_t>, std::greater<size_t>> readyCap;
      std::priority_queue<size_t, std::vector<size_t>, std::greater<size_t>> readyNonCap;
      for (size_t i = 0; i < nNodes; ++i) {
        if (inDeg[i] == 0) {
          if (nodeCapturable[i]) readyCap.push(i);
          else readyNonCap.push(i);
        }
      }
      bool curCap = !readyCap.empty() && (readyNonCap.empty() || readyCap.top() < readyNonCap.top());
      std::vector<const FlatNode*> coalesced;
      coalesced.reserve(nNodes);
      size_t newTransitions = 0;
      uint8_t prevCap = 2;
      while (!readyCap.empty() || !readyNonCap.empty()) {
        if (curCap && readyCap.empty()) curCap = false;
        else if (!curCap && readyNonCap.empty()) curCap = true;
        auto& q = curCap ? readyCap : readyNonCap;
        const size_t u = q.top();
        q.pop();
        coalesced.push_back(opNodes[u]);
        if (prevCap != 2 && nodeCapturable[u] != prevCap) ++newTransitions;
        prevCap = nodeCapturable[u];
        for (size_t v : adj[u]) {
          if (--inDeg[v] == 0) {
            if (nodeCapturable[v]) readyCap.push(v);
            else readyNonCap.push(v);
          }
        }
      }
      if (coalesced.size() == nNodes && newTransitions < origTransitions) {
        DSP_DIAG(COMPILE,
                 "NativePlanCompiler: coalesced capturable schedule transitions %zu -> %zu (%zu ops)",
                 origTransitions, newTransitions, nNodes);
        opNodes = std::move(coalesced);
      }
    }
  }

  const int numSteps = static_cast<int>(opNodes.size());

  // ── Step 4: Build external input index map on first reachable use ─────────
  std::vector<std::string> externalInputKeys;
  externalInputKeys.reserve(static_cast<size_t>(numSteps / 2 + 32));
  std::unordered_map<std::string, int> externalIndexMap;
  externalIndexMap.reserve(static_cast<size_t>(numSteps + 64));

  auto addExternal = [&](const std::string& name) -> int {
    const int nextIdx = static_cast<int>(externalInputKeys.size());
    auto [it, inserted] = externalIndexMap.emplace(name, nextIdx);
    if (!inserted) return it->second;
    externalInputKeys.push_back(name);
    return nextIdx;
  };

  // ── Step 5: Assign output slot indices ────────────────────────────────────
  std::unordered_map<std::string, int> varToOutputSlot;
  varToOutputSlot.reserve(static_cast<size_t>(numSteps) * 2 + 16);
  int totalOutputSlots = 0;

  for (int stepIdx = 0; stepIdx < numSteps; stepIdx++) {
    auto* node = opNodes[stepIdx];
    for (const auto& name : nodeOutputNamesByIdx[serializedIndex.at(node)]) {
      varToOutputSlot.emplace(name, totalOutputSlots);
      totalOutputSlots++;
    }
  }

  // ── Step 6: Build slots ───────────────────────────────────────────────────
  auto* plan = new NativeDynamicShapePlan();
  plan->setGraphExecutionMode(mode);
  plan->setRuntimeCompilationAllowed(
      compileOptions.runtimeCompilationAllowed);
  plan->setRuntimeArtifactDirectory(
      compileOptions.runtimeArtifactDirectory);
  plan->setDeviceCompilationCacheDirectory(
      compileOptions.deviceCompilationCacheDirectory);
  plan->setDeviceCompilationCacheModelKey(
      compileOptions.deviceCompilationCacheModelKey);
  plan->numSlots_ = numSteps;
  plan->totalOutputSlots_ = totalOutputSlots;
  plan->dirtySlotGenerations_.resize(totalOutputSlots, 0);
  plan->slots_ = new NativeSlot[numSteps];

  std::vector<int> slotLastConsumerStep(totalOutputSlots, -1);
  std::vector<int> slotProducerStep(totalOutputSlots, -1);

  for (int stepIdx = 0; stepIdx < numSteps; stepIdx++) {
    auto* node = opNodes[stepIdx];
    NativeSlot& slot = plan->slots_[stepIdx];

    // Op identification — resolve by name first since FlatGraph hashes may differ.
    LongType serializedOpHash = node->opNum();
    slot.ident.opHash = serializedOpHash;
    slot.ident.opName = node->opName() ? node->opName()->str() :
                  (node->name() ? node->name()->str() : "unknown");
    const int numInputs = inputCountFor(node);
    slot.flags.isCustomOp = (node->opType() == OpType_CUSTOM);
    slot.legacy.legacyOpType =
        legacyOpTypeForFlatOp(node->opType(), numInputs);
    slot.legacy.legacyOpNum = slot.legacy.legacyOpType != LEGACY_NOT_SET
                                  ? static_cast<int>(node->opNum())
                                  : -1;

    // Early control flow detection — CF ops are not registered as declarable ops
    // in OpRegistrator, so we must identify them before op resolution.
    {
      slot.cf.controlFlowType = classifyControlFlowOpName(slot.ident.opName.c_str());
      slot.cf.loopBackTarget = -1;
      slot.cf.loopRegionIndex = -1;
    }

    // Resolve op — legacy FlatGraph families carry an enum op number, not a
    // declarable-op hash. Construct their wrapper explicitly and retain it for
    // the lifetime of the compiled plan. Control-flow nodes are data routing.
    slot.ident.op = nullptr;
    if (slot.cf.controlFlowType == CF_NONE &&
        slot.legacy.legacyOpType != LEGACY_NOT_SET) {
      auto legacyFlatOpType = node->opType();
      if (slot.legacy.legacyOpType == LEGACY_PAIRWISE_TRANSFORM) {
        legacyFlatOpType = OpType_PAIRWISE;
      }
      try {
        slot.ident.op = Node::buildOpByType(
            legacyFlatOpType, numInputs, 0, 0,
            slot.legacy.legacyOpNum, nullptr);
      } catch (...) {
        safeSetErrorContext(1, "NativePlanCompiler: failed to construct legacy operation");
        slot.ident.op = nullptr;
      }
      if (!slot.ident.op) {
        delete plan;
        return fail("cannot construct legacy operation '" + slot.ident.opName +
                    "' (flat op type " +
                    std::to_string(static_cast<int>(node->opType())) +
                    ", op number " +
                    std::to_string(slot.legacy.legacyOpNum) + ")");
      }
      plan->ownedLegacyOps_.push_back(slot.ident.op);
      slot.ident.op->getOpDescriptor()->setHash(
          legacyOpIdentityHash(slot.legacy.legacyOpType, slot.legacy.legacyOpNum));
      slot.ident.opHash = slot.ident.op->getOpDescriptor()->getHash();
    } else if (slot.cf.controlFlowType == CF_NONE) {
      const int serIdx = serializedIndex.at(node);
      if (slot.flags.isCustomOp && resolvedCustomOpDoneBySerIdx[serIdx]) {
        slot.ident.op = resolvedCustomOpBySerIdx[serIdx];
      } else {
        if (!slot.ident.opName.empty()) {
          slot.ident.op = resolveDeclarableOpByName(slot.ident.opName.c_str());
        }
        // Fallback to serialized hash for graphs that carry native hashes already.
        if (!slot.ident.op) {
          slot.ident.op = resolveDeclarableOpByHash(serializedOpHash);
        }
      }
      if (!slot.ident.op) {
        DSP_DIAG(COMPILE, "NativePlanCompiler: cannot resolve op hash=%lld name=%s",
                  serializedOpHash, slot.ident.opName.c_str());
        delete plan;
        return fail("cannot resolve operation '" + slot.ident.opName +
                    "' (serialized hash " +
                    std::to_string(serializedOpHash) + ")");
      }
      slot.ident.opHash = slot.ident.op->getOpDescriptor()->getHash();
    } else {
      // CF ops don't need an op pointer or hash — they're pure data routing.
      slot.ident.opHash = 0;
      DSP_DIAG(COMPILE, "slot %d: control flow op '%s' (type=%d)",
                stepIdx, slot.ident.opName.c_str(), (int)slot.cf.controlFlowType);
    }

    slot.disableInPlaceFusion();
    slot.fusedChain.clearHead();
    slot.fusedChain.isFusedChainTail = false;

    // Build input wiring from exact paired identities or legacy node IDs.

    // Copy intrinsic classification from the resolved operation. The descriptor
    // is the single source of truth; opName remains diagnostics-only.
    if (slot.ident.op != nullptr && slot.ident.op->getOpDescriptor() != nullptr) {
      slot.opTraits_ = slot.ident.op->getOpDescriptor()->getTraits64();
    }
    // The traits this call carries at its wired arity (a 3-input ternary-elementwise op is not
    // data-dependent / dynamic-output): the one shared rule, OpTraitArity.h.
    slot.opTraits_ = sd::ops::opTraitsAtArity(slot.opTraits_, numInputs);
    slot.wiring.numInputs = numInputs;
    slot.wiring.inputSourceIndices = new int[numInputs];
    slot.wiring.inputSourceTypes = new int8_t[numInputs];

    bool hasIntLong = false;
    for (int i = 0; i < numInputs; i++) {
      const auto binding = resolveInput(node, i);
      if (!binding.valid) {
        delete plan;
        return fail("cannot resolve input " + std::to_string(i) +
                    " of node id " + std::to_string(node->id()));
      }
      if (!hasIntLong && binding.variable != nullptr) {
        auto dt = binding.variable->dtype();
        if (dt == DType_INT32 || dt == DType_INT64) hasIntLong = true;
      }

      auto slotIt = binding.producer != nullptr && binding.producer != node
                        ? varToOutputSlot.find(binding.name)
                        : varToOutputSlot.end();
      if (slotIt != varToOutputSlot.end()) {
        slot.wiring.inputSourceIndices[i] = slotIt->second;
        slot.wiring.inputSourceTypes[i] = SOURCE_OP_OUTPUT;
        if (stepIdx > slotLastConsumerStep[slotIt->second]) {
          slotLastConsumerStep[slotIt->second] = stepIdx;
        }
      } else {
        if (binding.producer != nullptr && binding.producer != node) {
          delete plan;
          return fail("reachable producer output was not assigned a slot: " +
                      binding.name);
        }
        int extIdx = addExternal(binding.name);
        slot.wiring.inputSourceIndices[i] = -(extIdx + 1);
        if (constants.count(binding.name)) {
          slot.wiring.inputSourceTypes[i] = SOURCE_CONSTANT;
        } else if (variableNames.count(binding.name)) {
          slot.wiring.inputSourceTypes[i] = SOURCE_VARIABLE;
        } else {
          slot.wiring.inputSourceTypes[i] = SOURCE_PLACEHOLDER;
        }
        // Check external input NDArray dtype for INT/LONG detection
        if (!hasIntLong) {
          auto varIt2 = variables.find(binding.name);
          if (varIt2 != variables.end() && varIt2->second != nullptr) {
            auto dt = varIt2->second->dataType();
            if (dt == INT32 || dt == INT64) {
              hasIntLong = true;
            }
          }
        }
      }
    }
    slot.flags.needsIntLongSync = hasIntLong || slot.isDataDependent();
    // VALUE_DEPENDENT_SHAPE trait: ops whose output shapes depend on input VALUES
    // (not just shapes). Drives shapeStatic=false and shape key value-hashing.
    // DATA_DEPENDENT is orthogonal: it means the op's result depends on data,
    // not that the output shape depends on data. argmax/argmin are data-dependent
    // but their output shapes are determined by input shapes + axis iArgs.
    // Stored as a boolean because it can be cleared per-instance below.
    slot.flags.outputShapeDependsOnInputValues =
        slot.hasOpTrait(sd::ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE);

    // Build output wiring from the same exact names used for dependency binding.
    const auto& outputNames = nodeOutputNamesByIdx[serializedIndex.at(node)];
    int numOutputs = static_cast<int>(outputNames.size());
    slot.wiring.numOutputs = numOutputs;
    slot.wiring.outputSlotIndices = new int[numOutputs];

    for (int i = 0; i < numOutputs; i++) {
      const std::string& outName = outputNames[i];
      auto it = varToOutputSlot.find(outName);
      slot.wiring.outputSlotIndices[i] = (it != varToOutputSlot.end()) ? it->second : -1;
      if (it != varToOutputSlot.end()) {
        slotProducerStep[it->second] = stepIdx;
      }
    }

    // Freeze arguments from FlatNode
    // For reduce ops, dimensions are stored in the 'dimensions' field, not 'extraInteger'
    auto* dimensions = node->dimensions();
    if (dimensions && dimensions->size() > 0) {
      slot.args.numIArgs = dimensions->size();
      slot.args.iArgs = new LongType[slot.args.numIArgs];
      for (int i = 0; i < slot.args.numIArgs; i++) {
        slot.args.iArgs[i] = dimensions->Get(i);
      }
    } else {
      auto* extraInteger = node->extraInteger();
      if (extraInteger && extraInteger->size() > 0) {
        int numToUse = extraInteger->size();
        // Structural argument metadata belongs to the resolved operation.
        slot.flags.structuralIArgCount =
            slot.ident.op != nullptr
                ? slot.ident.op->getOpDescriptor()->getNumberOfStructuralIArgs()
                : -1;

        // Cap iArgs to structural-only when data comes from input tensors.
        // Ops like strided_slice have structural iArgs (masks, flags) followed by
        // data iArgs (begin/end/strides) — cap so the op reads data from inputs.
        if (slot.flags.structuralIArgCount >= 0 && numToUse > slot.flags.structuralIArgCount
            && slot.wiring.numInputs > 1) {
          DSP_DIAG(COMPILE, "Capping iArgs for op %s from %d to %d (structural only, data from inputs)",
                   slot.ident.opName.c_str(), numToUse, slot.flags.structuralIArgCount);
          numToUse = slot.flags.structuralIArgCount;
        }
        slot.args.numIArgs = numToUse;
        slot.args.iArgs = new LongType[slot.args.numIArgs];
        for (int i = 0; i < slot.args.numIArgs; i++) {
          slot.args.iArgs[i] = extraInteger->Get(i);
        }
      }
    }

    auto* extraParams = node->extraParams();
    auto* flatScalar = node->scalar();
    const int scalarArgCount = flatScalar == nullptr ? 0 : 1;
    const int extraParamCount =
        extraParams == nullptr ? 0 : static_cast<int>(extraParams->size());
    if (scalarArgCount + extraParamCount > 0) {
      slot.args.numTArgs = scalarArgCount + extraParamCount;
      slot.args.tArgs = new double[slot.args.numTArgs];
      if (flatScalar != nullptr) {
        std::string scalarError;
        if (!flatScalarAsDouble(flatScalar, &slot.args.tArgs[0], &scalarError)) {
          delete plan;
          return fail("cannot decode serialized scalar for node id " +
                      std::to_string(node->id()) + ": " + scalarError);
        }
      }
      for (int i = 0; i < extraParamCount; i++) {
        slot.args.tArgs[scalarArgCount + i] = extraParams->Get(i);
      }
    }

    auto* extraBools = node->extraBools();
    if (extraBools && extraBools->size() > 0) {
      slot.args.numBArgs = extraBools->size();
      slot.args.bArgs = new bool[slot.args.numBArgs];
      for (int i = 0; i < slot.args.numBArgs; i++) {
        slot.args.bArgs[i] = extraBools->Get(i);
      }
    }
    // matmul's descriptor declares FULLY_WRITING unconditionally -- it cannot know beta
    // at descriptor-registration time, only once this slot's args are bound. A slot whose
    // args make it read its output (beta != 0, the KernelSpec row's GEMM contract) is NOT
    // fully-writing: resolve per-slot, from the args, never from the op name. It must follow
    // the I/T argument binding above: decided before it, beta read as absent, the slot stayed
    // fully-writing, was never pre-zeroed (needsPrezero), and a plan-reused output carried
    // beta * (the previous execution's result) into every replay. The deserializing compiler
    // (NativeDynamicShapePlan.cpp) reads its arguments before this check for the same reason.
    if (slot.hasOpTrait(sd::ops::OP_TRAIT_FULLY_WRITING) && dsp::matmulReadsOutputBuffer(slot)) {
      slot.clearOpTrait(sd::ops::OP_TRAIT_FULLY_WRITING);
    }
    // Argument-gated random ops keep OP_TRAIT_STATEFUL only when these frozen
    // T/B arguments draw from the context generator (training dropout).
    slot.resolveArgumentGatedRandomState();

    auto* extraTypes = node->extraTypes();
    if (extraTypes && extraTypes->size() > 0) {
      slot.args.numDArgs = extraTypes->size();
      slot.args.dArgs = new DataType[slot.args.numDArgs];
      for (int i = 0; i < slot.args.numDArgs; i++) {
        // Convert FlatBuffer DType to native DataType
        slot.args.dArgs[i] = static_cast<DataType>(extraTypes->Get(i));
      }
    }

    auto* extraStrings = node->extraStrings();
    if (extraStrings && extraStrings->size() > 0) {
      slot.args.numSArgs = extraStrings->size();
      slot.args.sArgs = new std::string[slot.args.numSArgs];
      for (int i = 0; i < slot.args.numSArgs; i++) {
        slot.args.sArgs[i] = extraStrings->Get(i)->str();
      }
    }

    slot.targetDeviceId = node->device();

    // Resolve the intrinsic value-dependent-shape trait for this concrete
    // invocation using descriptor traits, operand arity, and frozen arguments.
    // Operation names are diagnostic-only and never participate in semantics.
    if (slot.flags.outputShapeDependsOnInputValues) {
      const bool hasNoRuntimeInputs = slot.wiring.numInputs == 0;
      const bool argumentShapedView =
          slot.isViewCapableOp() && slot.wiring.numInputs <= 1 &&
          slot.args.numIArgs > 0;
      // Argument-shaped non-view form (tile, broadcast_to): the op carries
      // OP_TRAIT_VALUE_DEPENDENT_SHAPE for its tensor-reps variant, but when the
      // controlling parameters are baked as frozen iArgs the shape function
      // depends on input SHAPES + iArgs only — same argument the trait table
      // already accepts for gather/repeat. Classify exactly: requires TILE (or
      // BROADCAST via the shared DATA_MOVE+VALDEP family guard below), a single
      // tensor input (width==1), and at least one frozen iArg. A tensor-reps
      // invocation has width==2 and keeps full value-dependent treatment.
      const bool argumentShapedTile =
          slot.hasOpTrait(sd::ops::OP_TRAIT_TILE) &&
          !slot.hasDynamicOutputSize() &&
          slot.wiring.numInputs == 1 &&
          slot.args.numIArgs > 0;
      // slice is DATA_MOVEMENT, not view-producing, so the view rule above
      // never reaches it. Its begin/size-tensor form has width==3; the width==1
      // form carries begin/size as frozen iArgs and is argument-shaped.
      const bool argumentShapedSlice =
          slot.hasOpTrait(sd::ops::OP_TRAIT_SLICE) &&
          !slot.hasDynamicOutputSize() &&
          slot.wiring.numInputs == 1 &&
          slot.args.numIArgs > 0;
      // onehot's depth is mutually exclusive between two forms: a frozen iArg
      // (block.numI() > 1 reads iArgs[1], axis is iArgs[0]) or, only when no
      // depth iArg is present, a tensor at INPUT_VARIABLE(1) (block.width() > 1).
      // Width==1 means only the index tensor is wired (no depth tensor), so
      // numIArgs > 1 (axis + depth both frozen) proves this invocation's shape
      // function reads only the index tensor's SHAPE plus iArgs — never a tensor
      // value. A tensor-depth invocation has width==2 and keeps full
      // value-dependent treatment.
      const bool argumentShapedOneHot =
          slot.hasOpTrait(sd::ops::OP_TRAIT_ONEHOT) &&
          slot.wiring.numInputs == 1 &&
          slot.args.numIArgs > 1;
      // OP_TRAIT_OPTIONAL_SHAPE_TENSOR (resize_*): the only value-bearing shape
      // control is the optional INPUT_VARIABLE(1). Width==1 with frozen iArgs is
      // the argument form; a wired size tensor keeps value-dependent treatment.
      const bool argumentShapedOptionalTensor =
          slot.hasOpTrait(sd::ops::OP_TRAIT_OPTIONAL_SHAPE_TENSOR) &&
          !slot.hasDynamicOutputSize() &&
          slot.wiring.numInputs == 1 &&
          slot.args.numIArgs > 0;
      if (hasNoRuntimeInputs || argumentShapedView || argumentShapedTile ||
          argumentShapedSlice || argumentShapedOneHot ||
          argumentShapedOptionalTensor) {
        slot.flags.outputShapeDependsOnInputValues = false;
      }
    }
    if (!slot.flags.outputShapeDependsOnInputValues) {
      const bool tensorAxisConcat =
          slot.hasOpTrait(sd::ops::OP_TRAIT_CONCAT) &&
          slot.args.numBArgs > 0 && slot.args.bArgs[0];
      const bool tensorControlledView =
          slot.isViewCapableOp() && slot.isDataDependent() &&
          slot.wiring.numInputs > 1 && slot.args.numIArgs == 0;
      const bool tensorControlledReduction =
          slot.hasOpTrait(sd::ops::OP_TRAIT_REDUCTION) &&
          slot.isDataDependent() && slot.wiring.numInputs > 1;
      slot.flags.outputShapeDependsOnInputValues =
          tensorAxisConcat || tensorControlledView ||
          tensorControlledReduction;
    }

    if (slot.flags.outputShapeDependsOnInputValues && slot.ident.op != nullptr &&
        !slot.ident.op->getOpDescriptor()->hasShapeValueInputs(slot.wiring.numInputs, slot.args.numIArgs,
                                                               slot.args.bArgs, slot.args.numBArgs)) {
      slot.flags.outputShapeDependsOnInputValues = false;
    }

    // A genuinely dynamic output extent is necessarily value-dependent and needs
    // fresh shape inference/output allocation on each execution. Store that fact
    // in the canonical per-slot flag in addition to isDynamicShape; the latter also
    // propagates to downstream slots and therefore is too broad for deciding which
    // individual gap actions require full shape-aware execution.
    if (slot.hasDynamicOutputSize()) {
      slot.flags.outputShapeDependsOnInputValues = true;
      slot.markDynamicShape();
    }
  }

  // ── Seed isDynamicShape for every slot transitively downstream of a
  // hasDynamicOutputSize() producer ───────────────────────────────────────
  // isDynamicShape means "this slot's own output extent must be re-proved on
  // every execution." Above, only the producer itself (the op that directly
  // carries OP_TRAIT_DYNAMIC_OUTPUT_SIZE) gets markDynamicShape(). Consumers
  // downstream of it (gather/size/abs/sum on a NMS selection, etc.) need the
  // SAME guarantee — the frozen-fast-path checks in slot execution
  // (NativeDynamicShapePlan_slotexec.cpp) trust isDynamicShape alone to decide
  // whether a slot's shape may be reused once sealed, and nothing else reaches
  // every downstream consumer: the transitive drift-propagation in
  // phaseWarmup() never runs on the AUTO_SEAL execute() path, and the runtime
  // drift detector only promotes a slot when its OWN observed shape changes
  // during warmup — it stays silent for a consumer whose shape happens to be
  // stable for the first few steps and only diverges later (e.g. an NMS
  // selection count that is unchanged across warmup and only drops to zero on
  // a later step). Seed from the SAME narrow, backend-generic closure that
  // buildSegments() and detectFrozenConstants() already consult — computed
  // fresh here, read-only, no slot state feeds into it. The direction stays
  // one-way: this closure seeds isDynamicShape; isDynamicShape (whether from
  // this seed or later runtime drift/KV-cache-slice promotion) must never
  // feed back into the closure itself.
  {
    const std::vector<bool> dynOutputSizeTainted =
        dsp::computeDynamicOutputSizeTaintedSlots(plan->slots_, numSteps, totalOutputSlots);
    for (int s = 0; s < numSteps; s++) {
      if (dynOutputSizeTainted[s] && plan->slots_[s].markDynamicShape()) {
        DSP_DIAG(SHAPE,
                 "DYN_OUTPUT_SIZE_CLOSURE: slot %d (%s) marked isDynamicShape (static closure)",
                 s, plan->slots_[s].ident.opName.c_str());
      }
    }
    // A shape-value input fed by an external placeholder changes per call with no
    // plan-internal producer to observe, so the same guarantee applies to it and
    // its consumers (DspAnalysisUtils.h computeExternalShapeControlTaintedSlots).
    const std::vector<bool> externalShapeControlTainted =
        dsp::computeExternalShapeControlTaintedSlots(plan->slots_, numSteps, totalOutputSlots);
    for (int s = 0; s < numSteps; s++) {
      if (externalShapeControlTainted[s] && plan->slots_[s].markDynamicShape()) {
        DSP_DIAG(SHAPE,
                 "EXTERNAL_SHAPE_CONTROL_CLOSURE: slot %d (%s) marked isDynamicShape (static closure)",
                 s, plan->slots_[s].ident.opName.c_str());
      }
    }
    // An internal live-value shape-control producer (e.g. Kokoro's range(0, sum(pred_dur), 1)
    // where pred_dur is computed from input tokens) produces a data-dependent output extent
    // that can vary between two calls with IDENTICAL external input shapes. Unlike a pure
    // shape_of -> gather -> stack chain (where computeLiveValueOutputSlots marks the source
    // 0 = shape-invariant), a live shape-value input cannot be frozen: mark it and every
    // transitive consumer isDynamicShape so frozen-context fast paths re-prove and resize
    // downstream buffers (e.g. alignment matmul / decoder reshape) on every call.
    const std::vector<uint8_t> liveValueOutputs =
        dsp::computeLiveValueOutputSlots(plan->slots_, numSteps, totalOutputSlots);
    const std::vector<bool> liveShapeControlTainted = dsp::computeTaintedSlotClosure(
        plan->slots_, numSteps, totalOutputSlots,
        [&liveValueOutputs, totalOutputSlots](const NativeSlot& slot) -> bool {
          if (!slot.flags.outputShapeDependsOnInputValues || slot.ident.op == nullptr ||
              slot.wiring.inputSourceIndices == nullptr) {
            return false;
          }
          const auto* descriptor = slot.ident.op->getOpDescriptor();
          if (descriptor == nullptr || !descriptor->declaresShapeValueInputs()) {
            return false;
          }
          for (int i = 0; i < slot.wiring.numInputs; ++i) {
            if (!descriptor->usesInputValuesForShape(i, slot.wiring.numInputs, slot.args.numIArgs,
                                                     slot.args.bArgs, slot.args.numBArgs)) {
              continue;
            }
            const int srcIdx = slot.wiring.inputSourceIndices[i];
            if (srcIdx >= 0 && srcIdx < totalOutputSlots && liveValueOutputs[static_cast<size_t>(srcIdx)] != 0) {
              return true;
            }
          }
          return false;
        });
    for (int s = 0; s < numSteps; s++) {
      if (liveShapeControlTainted[s] && plan->slots_[s].markDynamicShape()) {
        DSP_DIAG(SHAPE,
                 "LIVE_VALUE_SHAPE_CONTROL_CLOSURE: slot %d (%s) marked isDynamicShape (static closure)",
                 s, plan->slots_[s].ident.opName.c_str());
      }
    }
  }

  plan->numExternalInputs_ = static_cast<int>(externalInputKeys.size());
  plan->externalInputNames_ = externalInputKeys;

  // ── Step 5b: Buffer aliasing — mark unary elementwise ops for in-place execution.
  // When an op is UNARY_ELEMENTWISE | FULLY_WRITING and its single op-output input
  // has only one consumer (this op), the op can write directly into its input buffer
  // instead of allocating a separate output buffer. This reduces peak memory.
  {
    // Compute consumer count per output slot
    std::vector<int> slotConsumerCount(totalOutputSlots, 0);
    for (int s = 0; s < numSteps; s++) {
      auto& sl = plan->slots_[s];
      for (int i = 0; i < sl.wiring.numInputs; i++) {
        int srcIdx = sl.wiring.inputSourceIndices[i];
        if (srcIdx >= 0 && srcIdx < totalOutputSlots) {
          slotConsumerCount[srcIdx]++;
        }
      }
    }

    // Build dense requested output slot flags so we never mark in-place when the source
    // slot is a user-requested output. Without this, chains like mmul→add→sigmoid
    // all share the same buffer and the final op's values overwrite intermediates.
    std::vector<uint8_t> isRequestedOutputSlot(totalOutputSlots, 0);
    for (size_t ri = 0; ri < requestedOutputs.size(); ri++) {
      auto it = varToOutputSlot.find(requestedOutputs[ri]);
      if (it != varToOutputSlot.end() && it->second >= 0 && it->second < totalOutputSlots) {
        isRequestedOutputSlot[it->second] = 1;
      }
    }

    int aliasCount = 0;
    for (int s = 0; s < numSteps; s++) {
      auto& sl = plan->slots_[s];
      // Must have exactly 1 input and be a fully writing unary elementwise
      // invocation. A binary-elementwise op invoked with one runtime input carries
      // its second operand in its arguments (a legacy scalar op's scalar), so it
      // computes elementwise over that input. Resolve by trait + arity.
      if (sl.wiring.numInputs != 1) continue;
      if (!sl.hasOpTrait(sd::ops::OP_TRAIT_UNARY_ELEMENTWISE | sd::ops::OP_TRAIT_BINARY_ELEMENTWISE) ||
          !sl.hasOpTrait(sd::ops::OP_TRAIT_FULLY_WRITING) || sl.aliasesInput()) continue;
      // An offset-read body reads its input at another element's position, which an aliased output has
      // already overwritten (OpDescriptor.h OP_TRAIT_OFFSET_READ: never an in-place-alias member).
      if (sl.hasOpTrait(sd::ops::OP_TRAIT_OFFSET_READ)) continue;
      // Input must come from another op's output (not external)
      int srcSlot = sl.wiring.inputSourceIndices[0];
      if (srcSlot < 0 || srcSlot >= totalOutputSlots) continue;
      // Multi-GPU: in-place aliasing reuses the INPUT slot's buffer as this op's output.
      // Output slot IDs and plan-step IDs are different domains for multi-output ops;
      // resolve the producer step before comparing device placement.
      const int producerStep = slotProducerStep[srcSlot];
      if (producerStep < 0 || producerStep >= numSteps) continue;
      const auto& sourceProducer = plan->slots_[producerStep];
      if (sl.targetDeviceId != sourceProducer.targetDeviceId) continue;
      // The in-place output becomes another publication of the source NDArray.
      // A view/identity producer can publish borrowed external storage or mint a
      // fresh wrapper on every execution, so its pointer is not stable enough to
      // become a frozen in-place output. Besides violating the frozen-slot
      // contract, treating that borrowed array as a plan-owned output can make
      // teardown release memory owned by the caller.
      if (sourceProducer.aliasesInput() || sourceProducer.frozenConstantSlot()) continue;
      // A control-flow op publishes an array it does not own: an Enter's input, a Switch's
      // data, a loop Merge's carried copy, which later passes and Exits still read.
      if (sourceProducer.cf.controlFlowType != CF_NONE) continue;
      // Input slot must have only this op as consumer (safe to overwrite)
      if (slotConsumerCount[srcSlot] != 1) continue;
      // Skip if this slot is already marked (e.g., from fusion pass)
      if (sl.isInPlaceFused()) continue;
      // Source slot is a user-requested output — must preserve its value
      if (isRequestedOutputSlot[srcSlot]) continue;
      // Skip ops that change dtype. The runtime in-place path validates dtype
      // match (line ~4130), but skipping at compile time avoids wasted attempts.
      // CAST, COMPARISON, and LOGICAL ops all produce a different dtype than input.
      if (sl.hasOpTrait(sd::ops::OP_TRAIT_CAST) ||
          sl.hasOpTrait(sd::ops::OP_TRAIT_COMPARISON) ||
          sl.hasOpTrait(sd::ops::OP_TRAIT_LOGICAL)) continue;

      // The input buffer will be reused as the output. Extend the input slot's
      // lifetime to match the output slot's lifetime so the release schedule
      // doesn't free the shared buffer while the output is still live.
      int outSlot = (sl.wiring.numOutputs > 0) ? sl.wiring.outputSlotIndices[0] : -1;
      if (outSlot >= 0 && outSlot < totalOutputSlots) {
        int outLastConsumer = slotLastConsumerStep[outSlot];
        if (outLastConsumer > slotLastConsumerStep[srcSlot]) {
          slotLastConsumerStep[srcSlot] = outLastConsumer;
        }
      }

      sl.enableInPlaceFusion(0);
      aliasCount++;
    }

    if (aliasCount > 0) {
      DSP_DIAG(COMPILE, "Buffer aliasing: marked %d unary elementwise ops for in-place execution", aliasCount);
    }

    // Post-pass: disable ALL in-place fused ops (including those set by FusionPass)
    // when their source slot is a requested output. The FusionPass doesn't have
    // access to requestedOutputs, so we must clean up here at compile time.
    // Without this, chains like mmul→add→sigmoid share one buffer and the final
    // op overwrites intermediate values that outputAll() needs to return.
    int disabledForOutput = 0;
    for (int s = 0; s < numSteps; s++) {
      auto& sl = plan->slots_[s];
      int srcSlot = sl.inPlaceSourceSlot();
      if (srcSlot < 0 || srcSlot >= totalOutputSlots) continue;
      if (isRequestedOutputSlot[srcSlot]) {
        sl.disableInPlaceFusion();
        disabledForOutput++;
      }
    }
    if (disabledForOutput > 0) {
      DSP_DIAG(COMPILE, "Buffer aliasing: disabled %d in-place ops whose source is a requested output", disabledForOutput);
    }
  }

  // ── Step 6: Build release schedule ────────────────────────────────────────
  // Identify requested output slots
  std::vector<uint8_t> isFinalOutputSlot(totalOutputSlots, 0);
  plan->numRequestedOutputs_ = static_cast<int>(requestedOutputs.size());
  plan->requestedOutputSlotIndices_ = new int[plan->numRequestedOutputs_];
  for (int i = 0; i < plan->numRequestedOutputs_; i++) {
    auto it = varToOutputSlot.find(requestedOutputs[i]);
    if (it != varToOutputSlot.end()) {
      plan->requestedOutputSlotIndices_[i] = it->second;
      if (it->second >= 0 && it->second < totalOutputSlots) {
        isFinalOutputSlot[it->second] = 1;
      }
      slotLastConsumerStep[it->second] = INT32_MAX;
    } else {
      delete plan;
      return fail("requested output has no valid producer/output slot: " +
                  requestedOutputs[i]);
    }
  }

  // Demand-aware optional output elision (mirrors DynamicShapePlanCompiler.java):
  // keep logical output positions intact, but mark dead auxiliary outputs in
  // slot.wiring.optionalOutputMask so native slot execution and compiled lanes
  // skip materializing and computing unconsumed attention scores/logits, ONNX
  // MHA present_key/present_value, and recurrent prefix checkpoints.
  {
    auto markOptionalOutput = [](NativeSlot& slot, int outputIdx) {
      if (slot.wiring.optionalOutputMask == nullptr) {
        slot.wiring.optionalOutputMask = new uint8_t[slot.wiring.numOutputs]();
      }
      slot.wiring.optionalOutputMask[outputIdx] = 1;
    };
    int optionalAttentionOutputs = 0;
    int optionalMhaOutputs = 0;
    int optionalRecurrentPrefixOutputs = 0;
    for (int s = 0; s < numSteps; s++) {
      auto& slot = plan->slots_[s];
      if (slot.wiring.outputSlotIndices == nullptr || slot.wiring.numOutputs <= 1) continue;
      const std::string& opName = slot.ident.opName;
      if (opName == "dot_product_attention_v2") {
        const bool training = slot.args.bArgs != nullptr && slot.args.numBArgs > 1 && slot.args.bArgs[1];
        const bool useFlash = slot.args.bArgs == nullptr || slot.args.numBArgs <= 2 || slot.args.bArgs[2];
        if (training || !useFlash) continue;
        for (int o = 1; o <= 3 && o < slot.wiring.numOutputs; o++) {
          const int outSlot = slot.wiring.outputSlotIndices[o];
          if (outSlot >= 0 && outSlot < totalOutputSlots && slotLastConsumerStep[outSlot] < 0) {
            markOptionalOutput(slot, o);
            optionalAttentionOutputs++;
          }
        }
      } else if (opName == "onnx_multi_head_attention") {
        for (int o = 1; o <= 2 && o < slot.wiring.numOutputs; o++) {
          const int outSlot = slot.wiring.outputSlotIndices[o];
          if (outSlot >= 0 && outSlot < totalOutputSlots && slotLastConsumerStep[outSlot] < 0) {
            markOptionalOutput(slot, o);
            optionalMhaOutputs++;
          }
        }
      } else if (opName == "gated_delta_rule_with_prefix" || opName == "causal_conv1d_with_prefix") {
        if (slot.wiring.numOutputs > 2) {
          const int outSlot = slot.wiring.outputSlotIndices[2];
          if (outSlot >= 0 && outSlot < totalOutputSlots && slotLastConsumerStep[outSlot] < 0) {
            markOptionalOutput(slot, 2);
            optionalRecurrentPrefixOutputs++;
          }
        }
      }
    }
    if (optionalAttentionOutputs > 0) {
      DSP_DIAG(COMPILE, "NativePlanCompiler: eliding %d dead dot_product_attention_v2 score/logit outputs",
               optionalAttentionOutputs);
    }
    if (optionalMhaOutputs > 0) {
      DSP_DIAG(COMPILE, "NativePlanCompiler: eliding %d dead onnx_multi_head_attention present_key/present_value outputs",
               optionalMhaOutputs);
    }
    if (optionalRecurrentPrefixOutputs > 0) {
      DSP_DIAG(COMPILE, "NativePlanCompiler: eliding %d dead recurrent prefix checkpoint outputs",
               optionalRecurrentPrefixOutputs);
    }
  }

  // Build external input classification. externalInputIsVariable_ is the
  // replay/staging class (PLACEHOLDER inputs need refresh before graph replay).
  // externalInputIsPlaceholder_ is the lifecycle class (placeholders are not
  // protected model weights).
  plan->externalInputIsVariable_.resize(plan->numExternalInputs_, false);
  plan->externalInputIsPlaceholder_.resize(plan->numExternalInputs_, false);
  for (int s = 0; s < numSteps; s++) {
    auto& slot = plan->slots_[s];
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      int srcIdx = slot.wiring.inputSourceIndices[i];
      if (srcIdx < 0) {
        int extIdx = -(srcIdx + 1);
        if (extIdx < plan->numExternalInputs_) {
          if (slot.wiring.inputSourceTypes[i] == SOURCE_PLACEHOLDER) {
            plan->externalInputIsVariable_[extIdx] = true;
            plan->externalInputIsPlaceholder_[extIdx] = true;
          }
          // NOTE: SOURCE_VARIABLE inputs (trainable weights) are NOT marked
          // variable here. During inference (generation), weights are constants —
          // they never change between decode steps. Marking all 297 weights as
          // variable would cause computeSlotVariableDependency() to mark ALL
          // decoder slots as variable-dependent, preventing detectFrozenConstants()
          // from freezing shape/range ops, and causing unnecessary D2D staging
          // copies in pre-replay sync that corrupt CUDA graph baked-in addresses.
          //
          // For training (calculateGradients), the Java side calls
          // markPlanExternalInputVariable() for weights that the optimizer updates.
          // This is the correct entry point — it handles invalidation properly.
        }
      }
    }
  }

  // In-place attention state is not an input-only placeholder. Seven-input ONNX
  // MHA writes past_key/past_value (inputs 4/5), and dot_product_attention_v2
  // with cache_position writes its key/value caches (inputs 5/6) and INT8 scale
  // caches (9/10). Those canonical external buffers are both inputs and
  // persistent state: staging them would strand the captured write in a
  // plan-owned copy and the next decode would read stale KV. Classify them
  // AFTER all readers, so a later read-only consumer cannot undo the writer's
  // classification — the same pass fromSerializedPlan runs, so a compiled and
  // a disk-cached plan agree.
  for (int s = 0; s < numSteps; s++) {
    const auto& slot = plan->slots_[s];
    for (int i = 0; i < slot.wiring.numInputs; i++) {
      // writesCallerOwnedAttentionState (AttentionWriteContract.h) is the one
      // predicate shared with NativeDynamicShapePlan_multidevice.cpp's
      // homeWritableStateOnConsumerDevices, so the dpaKv/onnxKv op-name +
      // input-index contract cannot drift between the two call sites.
      if (!writesCallerOwnedAttentionState(slot, i)) continue;
      const int srcIdx = slot.wiring.inputSourceIndices[i];
      if (srcIdx >= 0) continue;
      const int extIdx = -(srcIdx + 1);
      if (extIdx >= plan->numExternalInputs_) continue;
      plan->externalInputIsVariable_[extIdx] = true;
      plan->externalInputIsPlaceholder_[extIdx] = false;
    }
  }

  // Compute transitive variable dependency for the frozen fast-path gate.
  plan->computeSlotVariableDependency();

  // Propagate lifetimes transitively across in-place fusion chains and zero-copy
  // view/reshape aliases (TVM PR #21295 / #21378): when slot B reuses or views slot A's
  // underlying DataBuffer, A must stay live at least as long as B's last consumer
  // (including INT32_MAX when B is a requested final output). Reverse topological order
  // closes arbitrary-length chains A -> B(in-place) -> C(reshape) -> consumer in one pass.
  for (int s = numSteps - 1; s >= 0; --s) {
    const auto& sl = plan->slots_[s];
    if (sl.isInPlaceFused() && sl.wiring.numOutputs >= 1) {
      const int srcSlot = sl.inPlaceSourceSlot();
      const int outSlot = sl.wiring.outputSlotIndices[0];
      if (srcSlot >= 0 && srcSlot < totalOutputSlots && outSlot >= 0 && outSlot < totalOutputSlots) {
        if (slotLastConsumerStep[outSlot] > slotLastConsumerStep[srcSlot]) {
          slotLastConsumerStep[srcSlot] = slotLastConsumerStep[outSlot];
        }
      }
    } else if (sl.aliasesInput() && sl.wiring.numInputs >= 1) {
      const int srcSlot = sl.wiring.inputSourceIndices[0];
      if (srcSlot >= 0 && srcSlot < totalOutputSlots) {
        for (int o = 0; o < sl.wiring.numOutputs; ++o) {
          const int outSlot = sl.wiring.outputSlotIndices[o];
          if (outSlot >= 0 && outSlot < totalOutputSlots &&
              slotLastConsumerStep[outSlot] > slotLastConsumerStep[srcSlot]) {
            slotLastConsumerStep[srcSlot] = slotLastConsumerStep[outSlot];
          }
        }
      }
    }
  }

  plan->releaseAtStep_ = new int*[numSteps];
  plan->releaseAtStepCounts_ = new int[numSteps]();

  // Two-pass O(numSteps + totalOutputSlots) scatter preserves exact ascending slotIdx
  // order per step without the O(numSteps * totalOutputSlots) nested scan or per-step vectors.
  for (int slotIdx = 0; slotIdx < totalOutputSlots; slotIdx++) {
    const int step = slotLastConsumerStep[slotIdx];
    if (step >= 0 && step < numSteps && !isFinalOutputSlot[slotIdx]) {
      plan->releaseAtStepCounts_[step]++;
    }
  }
  std::vector<int> releaseWritePos(numSteps, 0);
  for (int step = 0; step < numSteps; step++) {
    const int count = plan->releaseAtStepCounts_[step];
    plan->releaseAtStep_[step] = count > 0 ? new int[count] : nullptr;
  }
  for (int slotIdx = 0; slotIdx < totalOutputSlots; slotIdx++) {
    const int step = slotLastConsumerStep[slotIdx];
    if (step >= 0 && step < numSteps && !isFinalOutputSlot[slotIdx]) {
      plan->releaseAtStep_[step][releaseWritePos[step]++] = slotIdx;
    }
  }

  // ── Step 6b: Persist slot liveness data for buffer coloring ─────────────
  {
    auto* liveness = new SlotLivenessData();
    liveness->totalOutputSlots = totalOutputSlots;
    liveness->producerStep = new int[totalOutputSlots];
    liveness->lastConsumerStep = new int[totalOutputSlots];
    std::copy(slotProducerStep.begin(), slotProducerStep.end(), liveness->producerStep);
    std::copy(slotLastConsumerStep.begin(), slotLastConsumerStep.end(), liveness->lastConsumerStep);
    plan->slotLiveness_ = liveness;
    DSP_DIAG(COMPILE, "Persisted slot liveness data: %d output slots", totalOutputSlots);
  }

  // ── Step 7: Allocate execution state ──────────────────────────────────────
  plan->outputSlots_ = new NDArray*[totalOutputSlots];
  std::memset(plan->outputSlots_, 0, sizeof(NDArray*) * totalOutputSlots);

  // slotIsViewProducer_ replaced by slots_[i].slotPhase.isViewProducer (value-initialized with slots_)

  plan->slotOwnership_ = new SlotBufferInfo[totalOutputSlots]();  // value-initialized to UNSET

  plan->contextPool_ = new Context*[numSteps];
  for (int i = 0; i < numSteps; i++) {
    plan->contextPool_[i] = new Context(1);
  }

  // ── Control flow detection and loop region setup ────────────────────────
  plan->hasControlFlow_ = false;
  plan->loopRegions_ = nullptr;
  plan->numLoopRegions_ = 0;
  plan->cfLoopBackStep_ = -1;
  for (int s = 0; s < numSteps; s++) {
    if (plan->slots_[s].cf.controlFlowType != CF_NONE) {
      plan->hasControlFlow_ = true;
      break;
    }
  }

  // Allocate dead-slot tracking for control flow
  plan->slotIsDeadSize_ = totalOutputSlots;
  plan->slotIsDead_ = new bool[plan->slotIsDeadSize_];
  std::memset(plan->slotIsDead_, 0, sizeof(bool) * plan->slotIsDeadSize_);

  if (plan->hasControlFlow_) {
    DSP_DIAG(COMPILE, "control flow detected in FlatGraph-compiled plan");

    // The plan runs each while loop as the region its wiring defines (DspLoopStructure.h)
    std::vector<LoopRegion> regions;
    std::string loopError;
    if (!dspBuildLoopRegions(plan->slots_, numSteps, totalOutputSlots, &regions, &loopError)) {
      delete plan;
      return fail(loopError);
    }
    if (!regions.empty()) {
      plan->numLoopRegions_ = static_cast<int>(regions.size());
      plan->loopRegions_ = new LoopRegion[plan->numLoopRegions_];
      std::copy(regions.begin(), regions.end(), plan->loopRegions_);
      DSP_DIAG(COMPILE, "built %d loop region(s)", plan->numLoopRegions_);
    }
  }

  // ── Shape static analysis (same as fromSerializedPlan) ──────────────────
  {
    std::vector<int> outputSlotToStepIndex(totalOutputSlots, -1);
    for (int s = 0; s < numSteps; s++) {
      NativeSlot& slot = plan->slots_[s];
      for (int i = 0; i < slot.wiring.numOutputs; i++) {
        int si = slot.wiring.outputSlotIndices[i];
        if (si >= 0 && si < totalOutputSlots) {
          outputSlotToStepIndex[si] = s;
        }
      }
    }

    int staticCount = 0, dynamicCount = 0;
    for (int s = 0; s < numSteps; s++) {
      NativeSlot& slot = plan->slots_[s];
      slot.shapeCache.shapeStatic = true;

      if (slot.hasValueDependentShape()) {
        slot.shapeCache.shapeStatic = false;
        dynamicCount++;
        continue;
      }

      for (int i = 0; i < slot.wiring.numInputs; i++) {
        int srcIdx = slot.wiring.inputSourceIndices[i];
        if (srcIdx < 0) {
          if (slot.wiring.inputSourceTypes[i] == SOURCE_PLACEHOLDER) {
            slot.shapeCache.shapeStatic = false;
            break;
          }
        } else {
          if (srcIdx < totalOutputSlots) {
            int producerStep = outputSlotToStepIndex[srcIdx];
            if (producerStep >= 0 && !plan->slots_[producerStep].shapeCache.shapeStatic) {
              slot.shapeCache.shapeStatic = false;
              break;
            }
          }
        }
      }

      if (slot.shapeCache.shapeStatic) staticCount++;
      else dynamicCount++;
    }

    DSP_DIAG(SHAPE, "shape analysis: %d static, %d dynamic out of %d slots",
              staticCount, dynamicCount, numSteps);
  }

  // Build CUDA graph segments
  plan->buildSegments();

  {
    const auto request = plan->makeGraphBackendRequest();
    const auto calibrationOutputs =
        dsp::collectPrecommitCalibrationOutputSlots(
            request, plan->getGraphBackendCandidates(), plan->slots_,
            plan->numSlots_, plan->totalOutputSlots_);
    const int disabledForCalibration =
        dsp::disableInPlaceConsumersOfSlots(
            plan->slots_, plan->numSlots_, calibrationOutputs);
    if (disabledForCalibration > 0) {
      DSP_DIAG(
          FUSION,
          "compiler calibration: preserved %zu backend outputs by disabling "
          "%d in-place consumers",
          calibrationOutputs.size(), disabledForCalibration);
    }
  }

  // ── Build shared immutable PlanDefinition ───────────────────────────────
  {
    auto builder = PlanDefinition::Builder();
    builder.setNumSlots(plan->numSlots_)
           .setTotalOutputSlots(plan->totalOutputSlots_)
           .setNumExternalInputs(plan->numExternalInputs_)
           .setNumRequestedOutputs(plan->numRequestedOutputs_)
           .setRequestedOutputSlotIndices(plan->requestedOutputSlotIndices_,
                                          plan->numRequestedOutputs_)
           .setExternalInputNames(plan->externalInputNames_)
           .setExternalInputIsVariable(plan->externalInputIsVariable_)
           .setHasControlFlow(plan->hasControlFlow_)
           .setNumLoopRegions(plan->numLoopRegions_)
           .setBackendPriority(plan->backendPriority_);
    plan->planDef_ = builder.build();
    DSP_DIAG(COMPILE, "PlanDefinition created: %d slots, %d outputs, %d ext inputs, refCount=%d",
             plan->planDef_->numSlots(), plan->planDef_->totalOutputSlots(),
             plan->planDef_->numExternalInputs(), plan->planDef_->refCount());
  }

  // ── Create per-instance ExecutionState ──────────────────────────────────
  plan->execState_ = new ExecutionState(plan->totalOutputSlots_);
  DSP_DIAG(COMPILE, "ExecutionState created: %d output slots", plan->totalOutputSlots_);

  // Diagnostic: count how many slots need zeroed output and compilation summary
  if (DSP_DIAG_ENABLED(COMPILE) || DSP_DIAG_ENABLED(SHAPE)) {
    int needsZero = 0, skipZero = 0, customOps = 0, cfOps = 0;
    int dataDep = 0, valueDep = 0, identityOps = 0, fusedChains = 0;
    for (int i = 0; i < plan->numSlots_; i++) {
      if (plan->slots_[i].needsZeroedOutput()) needsZero++;
      else skipZero++;
      if (plan->slots_[i].flags.isCustomOp) customOps++;
      if (plan->slots_[i].cf.controlFlowType != CF_NONE) cfOps++;
      if (plan->slots_[i].isDataDependent()) dataDep++;
      if (plan->slots_[i].flags.outputShapeDependsOnInputValues) valueDep++;
      if (plan->slots_[i].isIdentityOp()) identityOps++;
      if (plan->slots_[i].fusedChain.isFusedChainHead) fusedChains++;
    }
    DSP_DIAG(SHAPE, "%d/%d slots need zeroed output (%d can skip nullify)",
              needsZero, plan->numSlots_, skipZero);
    DSP_DIAG(COMPILE, "NativePlanCompiler::compile: DONE %d slots, %d outputSlots, %d ext inputs, "
             "%d segments, %d custom, %d CF, %d dataDep, %d valueDep, %d identity, %d fusedChains",
             plan->numSlots_, plan->totalOutputSlots_, plan->numExternalInputs_,
             (int)plan->segments_.size(), customOps, cfOps, dataDep, valueDep,
             identityOps, fusedChains);
  }

  return plan;
}

}  // namespace graph
}  // namespace sd
