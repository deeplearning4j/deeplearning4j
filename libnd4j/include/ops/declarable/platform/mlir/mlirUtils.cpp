/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>
#include <ops/declarable/platform/mlir/mlirUtils.h>

#if defined(HAVE_MLIR) && HAVE_MLIR
#include <graph/cpu/MlirCpuGraphBackend.h>
#include <graph/GraphBackendCommon.h>
#include <graph/DspDiagnostics.h>
#include <graph/GraphBackendCostModel.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/EagerLaneHelperEngines.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/dispatch/EagerDispatch.h>
#include <graph/kernelspec/EmissionIdentity.h>
#include <graph/kernelspec/RowDispatch.h>
#include <helpers/ContentDigest.h>
#include <helpers/KernelSelectionEnvironment.h>
#include <ops/declarable/HelperAdmissionScope.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/PlatformHelperLegacy.h>
#include <ops/declarable/PlatformHelperProviders.h>
#include <system/Environment.h>
#include <system/config/RoutingPolicy.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iomanip>
#include <list>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN
namespace {

// ADR-0194 section 6d (rulings 912b5dc8, 093fef56): the lane bakes layouts and alias relationships, NOT buffer
// addresses (keying addresses would recompile on each NDArray allocation). The key is the call's emission identity
// (kernelspec::CompilationIdentity over compilationSlotDescriptor(dispatchEager(device, call)): op identity, device
// profile, every operand's type, order, extents and strides, every argument with a runtime IArg or tArg as its class
// only, the flags including the prior-output inputs) followed by the binding's storage relations. Its declaration is
// every(): it folds every extent and stride and no element-wise-stride word (INC-8937b0e9d3c2).
std::string helperKey(const kernelspec::DeviceProfile& device, const kernelspec::EagerInvocation& call,
                      const graph::FusedKernelBinding& binding) {
    kernelspec::CompilationIdentity identity(0, 0);
    identity.add(kernelspec::compilationSlotDescriptor(kernelspec::dispatchEager(device, call)));
    kernelspec::EmissionBytes key;
    key.sized(identity.bytes());
    key.value(binding.aliasing.size());
    for (const auto value : binding.aliasing) key.value(value);
    return key.bytes();
}

// Fast exact key for thread-local eager helper lookup when COMPILE diagnostics are off.
// Discriminates on every field that can affect helperKey (op identity, all context args,
// every operand's dtype/order/offset/rank/shape/strides, and exact pairwise host buffer
// overlap relations), avoiding repeated EagerInvocation + analyzeSegment + dispatchEager
// + SHA-256 on steady-state replay calls (~200us -> <1us).
struct FastMlirKey {
    LongType opHash = 0;
    int legacyFamily = 0;
    int legacyOpNum = -1;
    uintptr_t resolvedRowPtr = 0;
    uint8_t isInplace = 0;
    uint32_t numInputs = 0;
    uint32_t numOutputs = 0;
    std::vector<LongType> iArgs;
    std::vector<uint64_t> tArgBits;
    std::vector<uint8_t> bArgs;
    std::vector<int> dArgs;
    std::vector<std::string> sArgs;
    std::vector<LongType> operandDesc;
    std::vector<int64_t> aliasRel;
    size_t cachedHash = 0;

    bool operator==(const FastMlirKey& o) const {
        return cachedHash == o.cachedHash && opHash == o.opHash && legacyFamily == o.legacyFamily &&
               legacyOpNum == o.legacyOpNum && resolvedRowPtr == o.resolvedRowPtr && isInplace == o.isInplace &&
               numInputs == o.numInputs && numOutputs == o.numOutputs && iArgs == o.iArgs &&
               tArgBits == o.tArgBits && bArgs == o.bArgs && dArgs == o.dArgs && sArgs == o.sArgs &&
               operandDesc == o.operandDesc && aliasRel == o.aliasRel;
    }
};

struct FastMlirKeyHash {
    size_t operator()(const FastMlirKey& k) const noexcept { return k.cachedHash; }
};

static inline void hashCombine64(uint64_t& h, uint64_t v) noexcept {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
}

FastMlirKey buildFastMlirKey(const kernelspec::EagerIdentity& identity, graph::Context& block,
                             const std::vector<NDArray*>& outputs) {
    FastMlirKey k;
    k.opHash = identity.opHash;
    k.legacyFamily = identity.legacyFamily;
    k.legacyOpNum = identity.legacyOpNum;
    k.resolvedRowPtr = reinterpret_cast<uintptr_t>(identity.resolvedRow);
    k.isInplace = block.isInplace() ? 1 : 0;

    std::vector<NDArray*> inputs = kernelspec::eagerContextInputs(block);
    k.numInputs = static_cast<uint32_t>(inputs.size());
    k.numOutputs = static_cast<uint32_t>(outputs.size());

    uint64_t h = 0xcbf29ce484222325ULL;
    hashCombine64(h, static_cast<uint64_t>(k.opHash));
    hashCombine64(h, static_cast<uint64_t>(static_cast<uint32_t>(k.legacyFamily)));
    hashCombine64(h, static_cast<uint64_t>(static_cast<uint32_t>(k.legacyOpNum)));
    hashCombine64(h, static_cast<uint64_t>(k.resolvedRowPtr));
    hashCombine64(h, (static_cast<uint64_t>(k.isInplace) << 40) | (static_cast<uint64_t>(k.numInputs) << 20) |
                         static_cast<uint64_t>(k.numOutputs));

    if (const auto* ia = block.getIArguments(); ia != nullptr && !ia->empty()) {
        k.iArgs = *ia;
        for (LongType v : k.iArgs) hashCombine64(h, static_cast<uint64_t>(v));
    }
    if (const auto* ta = block.getTArguments(); ta != nullptr && !ta->empty()) {
        k.tArgBits.resize(ta->size());
        for (size_t i = 0; i < ta->size(); ++i) {
            uint64_t bits = 0;
            const double val = (*ta)[i];
            std::memcpy(&bits, &val, sizeof(bits));
            k.tArgBits[i] = bits;
            hashCombine64(h, bits);
        }
    }
    if (const auto* ba = block.getBArguments(); ba != nullptr && !ba->empty()) {
        k.bArgs.resize(ba->size());
        for (size_t i = 0; i < ba->size(); ++i) {
            k.bArgs[i] = (*ba)[i] ? 1 : 0;
            hashCombine64(h, k.bArgs[i]);
        }
    }
    if (const auto* da = block.getDArguments(); da != nullptr && !da->empty()) {
        k.dArgs.resize(da->size());
        for (size_t i = 0; i < da->size(); ++i) {
            k.dArgs[i] = static_cast<int>((*da)[i]);
            hashCombine64(h, static_cast<uint64_t>(static_cast<uint32_t>(k.dArgs[i])));
        }
    }
    if (const auto* sa = block.getSArguments(); sa != nullptr && !sa->empty()) {
        k.sArgs = *sa;
        for (const auto& s : k.sArgs) {
            hashCombine64(h, static_cast<uint64_t>(s.size()));
            for (unsigned char c : s) hashCombine64(h, static_cast<uint64_t>(c));
        }
    }

    const size_t totalOps = inputs.size() + outputs.size();
    k.operandDesc.reserve(totalOps * 12);
    auto appendOperand = [&](NDArray* arr) {
        if (arr == nullptr) {
            k.operandDesc.push_back(-1);
            hashCombine64(h, ~0ULL);
            return;
        }
        const int rank = arr->rankOf();
        const LongType dt = static_cast<LongType>(arr->dataType());
        const LongType ord = static_cast<LongType>(static_cast<unsigned char>(arr->ordering()));
        const LongType off = arr->offset();
        k.operandDesc.push_back(dt);
        k.operandDesc.push_back(ord);
        k.operandDesc.push_back(off);
        k.operandDesc.push_back(rank);
        hashCombine64(h, static_cast<uint64_t>(dt));
        hashCombine64(h, static_cast<uint64_t>(ord));
        hashCombine64(h, static_cast<uint64_t>(off));
        hashCombine64(h, static_cast<uint64_t>(rank));
        const LongType* shp = arr->shapeOf();
        const LongType* str = arr->stridesOf();
        for (int d = 0; d < rank; ++d) {
            k.operandDesc.push_back(shp[d]);
            k.operandDesc.push_back(str[d]);
            hashCombine64(h, static_cast<uint64_t>(shp[d]));
            hashCombine64(h, static_cast<uint64_t>(str[d]));
        }
    };
    for (NDArray* arr : inputs) appendOperand(arr);
    for (NDArray* arr : outputs) appendOperand(arr);

    // Pairwise storage overlap / aliasing relation across [inputs..., outputs...].
    auto opAt = [&](size_t idx) -> NDArray* {
        return idx < inputs.size() ? inputs[idx] : outputs[idx - inputs.size()];
    };
    for (size_t i = 0; i < totalOps; ++i) {
        NDArray* a = opAt(i);
        if (a == nullptr || a->dataBuffer() == nullptr) continue;
        auto* dbA = a->dataBuffer();
        const auto pA = reinterpret_cast<uintptr_t>(a->buffer());
        const uintptr_t baseA = reinterpret_cast<uintptr_t>(dbA->primary());
        const size_t lenA = dbA->getLenInBytes();
        for (size_t j = i + 1; j < totalOps; ++j) {
            NDArray* b = opAt(j);
            if (b == nullptr || b->dataBuffer() == nullptr) continue;
            auto* dbB = b->dataBuffer();
            const bool sameDb = (dbA == dbB);
            bool overlap = sameDb;
            if (!overlap && baseA != 0 && lenA > 0) {
                const uintptr_t baseB = reinterpret_cast<uintptr_t>(dbB->primary());
                const size_t lenB = dbB->getLenInBytes();
                if (baseB != 0 && lenB > 0) {
                    overlap = (baseA < baseB + lenB) && (baseB < baseA + lenA);
                }
            }
            if (overlap) {
                const int64_t delta = static_cast<int64_t>(reinterpret_cast<intptr_t>(b->buffer()) -
                                                           static_cast<intptr_t>(pA));
                k.aliasRel.push_back(static_cast<int64_t>(i));
                k.aliasRel.push_back(static_cast<int64_t>(j));
                k.aliasRel.push_back(sameDb ? 1 : 0);
                k.aliasRel.push_back(delta);
                hashCombine64(h, (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(j));
                hashCombine64(h, static_cast<uint64_t>(delta));
            }
        }
    }
    k.cachedHash = static_cast<size_t>(h);
    return k;
}

// One compiled helper: its key's exact bytes, found by their SHA-256.
struct CachedMlirHelper {
    std::string digest;
    std::string key;
    graph::GraphSegment segment;
    std::vector<FastMlirKey> fastKeys;
};

// The GraphSegment owns the lane's compiled artifact. Thread-local ownership
// avoids cross-thread segment mutation; LRU eviction releases machine code.
thread_local std::list<CachedMlirHelper> helperCache;
thread_local std::unordered_map<FastMlirKey, std::list<CachedMlirHelper>::iterator, FastMlirKeyHash> fastHelperCache;

struct CarriedMlirHelper {
    CachedMlirHelper* compiled = nullptr;
    std::vector<NDArray*> outputs;
};

static void destroyCarriedMlirHelper(void* payload) {
    delete static_cast<CarriedMlirHelper*>(payload);
}

// INC-8937 diagnostics: one DSP_DIAG(COMPILE) line per compileHelper lookup, every helperKey field printed in
// helperKey's own order with fixed labels, so two lines diff field by field. Built only when the knob is on
// (DSP_DIAG_ENABLED); no sync API, no module text, no buffer addresses.
std::string helperKeyLine(const kernelspec::EagerInvocation& call, const graph::FusedKernelBinding& binding,
                          bool fastPath, uint64_t seq, size_t cacheSize, const char* result, const std::string& digest) {
    const auto& slot = call.slot;
    std::ostringstream line;
    line << "mlir-eager-key tid=" << std::hex << std::hash<std::thread::id>{}(std::this_thread::get_id()) << std::dec
         << " origin=" << (fastPath ? "fastpath" : "graphvars") << " call=" << seq << " cacheSize=" << cacheSize
         << " result=" << result << " op=" << slot.ident.opName << " opHash=" << slot.ident.opHash
         << " legacy=" << slot.legacy.legacyOpType << ':' << slot.legacy.legacyOpNum
         << " n=" << slot.wiring.numInputs << ':' << slot.wiring.numOutputs << ':' << slot.flags.priorOutputInputs;
    line << " i=" << slot.args.numIArgs << '[';
    for (int i = 0; i < slot.args.numIArgs; ++i) line << (i ? "," : "") << slot.args.iArgs[i];
    line << "] t=" << slot.args.numTArgs << '[';
    for (int i = 0; i < slot.args.numTArgs; ++i) {
        uint64_t bits;
        std::memcpy(&bits, &slot.args.tArgs[i], sizeof(bits));
        line << (i ? "," : "") << std::hex << bits << std::dec;
    }
    line << "] b=" << slot.args.numBArgs << '[';
    for (int i = 0; i < slot.args.numBArgs; ++i) line << (i ? "," : "") << (slot.args.bArgs[i] ? 1 : 0);
    line << "] d=" << slot.args.numDArgs << '[';
    for (int i = 0; i < slot.args.numDArgs; ++i) line << (i ? "," : "") << static_cast<int>(slot.args.dArgs[i]);
    line << "] s=" << slot.args.numSArgs << '[';
    for (int i = 0; i < slot.args.numSArgs; ++i)
        line << (i ? "," : "") << slot.args.sArgs[i].size() << ':' << slot.args.sArgs[i];
    line << "] layouts=" << binding.layouts.size() << '[';
    bool firstLayout = true;
    for (const auto& layout : binding.layouts) {
        line << (firstLayout ? "" : " ; ") << layout.size() << '[';
        firstLayout = false;
        bool firstValue = true;
        for (auto value : layout) {
            line << (firstValue ? "" : ",") << value;
            firstValue = false;
        }
        line << ']';
    }
    line << "] alias=" << binding.aliasing.size() << '[';
    bool firstAlias = true;
    for (auto value : binding.aliasing) {
        line << (firstAlias ? "" : ",") << value;
        firstAlias = false;
    }
    // The key's SHA-256: two lookups share a compiled helper exactly when their keyHash (and key bytes) are equal.
    line << "] keyHash=" << digest;
    return line.str();
}

CachedMlirHelper* compileHelper(kernelspec::EagerInvocation& call, bool fastPath) {
    // The registered profile of the slot's device, resolved exactly as the
    // backend's compileSegment resolves it, so this pre-check and the compile
    // below admit against the same profile.
    auto& backend = graph::MlirCpuGraphBackend::getInstance();
    kernelspec::DeviceProfile device;
    if (!backend.slotDeviceProfile(graph::GraphBackendRequest{graph::GraphExecutionMode::GEM_AUTO},
                                   &call.slot, 0, device).empty())
        return nullptr;
    auto analysis = graph::CpuIRBuilder::analyzeSegment(
        device, &call.slot, 0, 0, 1, call.inputData(), call.numInputs(), call.outputData(), call.numOutputs());
    if (!analysis.canCompile) return nullptr;

    auto mappings = graph::buildArgMappings(&call.slot, 0, 0, call.inputData(), call.numInputs(),
        call.outputData(), call.numOutputs(), 1, graph::CpuIRBuilder::computeExternallyVisibleOutputs);
    graph::FusedKernelBinding binding;
    std::string reason;
    if (!graph::captureFusedKernelBinding(mappings, call.inputData(), call.numInputs(), call.outputData(),
                                          call.numOutputs(), &binding, &reason))
        throw std::runtime_error("MLIR eager binding failed after admission: " + reason);
    const std::string key = helperKey(device, call, binding);
    const std::string digest = sha256Hex(key.data(), key.size());
    static thread_local uint64_t lookupSeq = 0;
    const uint64_t seq = ++lookupSeq;
    const size_t cacheSizeAtLookup = helperCache.size();
    for (auto entry = helperCache.begin(); entry != helperCache.end(); ++entry) {
        if (entry->digest != digest || entry->key != key) continue;
        helperCache.splice(helperCache.begin(), helperCache, entry);
        if (DSP_DIAG_ENABLED(COMPILE))
            DSP_DIAG(COMPILE, "%s",
                     helperKeyLine(call, binding, fastPath, seq, cacheSizeAtLookup, "HIT", digest).c_str());
        return &helperCache.front();
    }
    if (DSP_DIAG_ENABLED(COMPILE))
        DSP_DIAG(COMPILE, "%s",
                 helperKeyLine(call, binding, fastPath, seq, cacheSizeAtLookup, "MISS", digest).c_str());

    helperCache.emplace_front();
    auto& entry = helperCache.front();
    entry.digest = digest;
    entry.key = key;
    entry.segment.def.startSlot = 0;
    entry.segment.def.endSlot = 0;
    entry.segment.def.rangeHasDataDependentExtent = call.slot.hasDynamicOutputSize();
    try {
        if (!graph::MlirCpuGraphBackend::getInstance().compileSegment(entry.segment, &call.slot, call.inputData(),
                                                                       call.numInputs(), call.outputData(),
                                                                       call.numOutputs(), 0, 1))
            throw std::runtime_error("MLIR eager build declined after admission: " + call.slot.ident.opName);
        // ADR-0194 section 6d: the key folds every extent and stride (its declaration is every()), so the compiled
        // record cannot bake beyond it today. A key that narrows keeps this check ahead of serving the entry.
        std::vector<int> crossInputs;
        std::vector<int> ranks;
        for (int i = 0; i < call.numInputs(); ++i) {
            crossInputs.push_back(-(i + 1));
            ranks.push_back(call.inputData()[i] != nullptr ? call.inputData()[i]->rankOf() : 0);
        }
        const std::string beyond = kernelspec::bakedBeyondDeclaration(
            backend.bakedExtents(entry.segment, crossInputs), graph::BakedExtentDeclaration::every(), ranks);
        if (!beyond.empty())
            throw std::runtime_error("MLIR eager helper " + call.slot.ident.opName +
                                     ": its compiled record bakes beyond the helper key's declaration: " + beyond);
    } catch (...) {
        helperCache.pop_front();
        throw;
    }
    if (DSP_DIAG_ENABLED(COMPILE))
        DSP_DIAG(COMPILE, "%s",
                 helperKeyLine(call, binding, fastPath, seq, cacheSizeAtLookup, "COMPILED", digest).c_str());
    constexpr size_t maxCachedHelpers = 256;
    if (helperCache.size() > maxCachedHelpers) {
        for (const auto& fk : helperCache.back().fastKeys) {
            fastHelperCache.erase(fk);
        }
        helperCache.pop_back();
    }
    return &helperCache.front();
}

CachedMlirHelper* lookupOrCompileMlirHelper(const kernelspec::EagerIdentity& identity, graph::Context& block,
                                            const std::vector<NDArray*>& outputs) {
    const bool diagCompile = DSP_DIAG_ENABLED(COMPILE);
    FastMlirKey fastKey;
    if (!diagCompile) {
        fastKey = buildFastMlirKey(identity, block, outputs);
        auto it = fastHelperCache.find(fastKey);
        if (it != fastHelperCache.end()) {
            helperCache.splice(helperCache.begin(), helperCache, it->second);
            return &helperCache.front();
        }
    }
    kernelspec::EagerInvocation call(identity, block, outputs, graph::SOURCE_PLACEHOLDER, &block.randomGenerator());
    CachedMlirHelper* compiled = compileHelper(call, block.isFastPath());
    if (compiled != nullptr && !diagCompile) {
        auto frontIt = helperCache.begin();
        frontIt->fastKeys.push_back(fastKey);
        fastHelperCache[std::move(fastKey)] = frontIt;
    }
    return compiled;
}

class EagerDynamicOutputResizer final : public graph::DynamicOutputResizer {
    std::vector<NDArray*>& slots_;
    std::vector<NDArray*> owned_;

public:
    explicit EagerDynamicOutputResizer(std::vector<NDArray*>& slots) : slots_(slots) {}
    ~EagerDynamicOutputResizer() override {
        for (NDArray* arr : owned_) delete arr;
    }

    NDArray* resizeDynamicOutputSlot(int slotIdx, const LongType* newShapeInfo) override {
        if (slotIdx < 0 || static_cast<size_t>(slotIdx) >= slots_.size() || newShapeInfo == nullptr) {
            THROW_EXCEPTION("EagerDynamicOutputResizer: invalid slot index or null shapeInfo");
        }
        NDArray* current = slots_[static_cast<size_t>(slotIdx)];
        const LongType neededElems = shape::length(newShapeInfo);
        const DataType dtype = ArrayOptions::dataType(newShapeInfo);
        const size_t neededBytes = static_cast<size_t>(neededElems) * DataTypeUtils::sizeOf(dtype);
        const bool isOwned = std::find(owned_.begin(), owned_.end(), current) != owned_.end();
        if (isOwned && current != nullptr && current->dataType() == dtype &&
            current->dataBuffer() != nullptr && current->dataBuffer()->getLenInBytes() >= neededBytes) {
            current->setShapeInfo(const_cast<LongType*>(newShapeInfo));
            return current;
        }
        NDArray* fresh = new NDArray(const_cast<LongType*>(newShapeInfo), false, LaunchContext::defaultContext());
        owned_.push_back(fresh);
        slots_[static_cast<size_t>(slotIdx)] = fresh;
        return fresh;
    }
};

Status executeCompiledMlirHelper(const kernelspec::EagerIdentity& identity, graph::Context& block,
                                 CachedMlirHelper* compiled, const std::vector<NDArray*>& outputs) {
    kernelspec::EagerInvocation call(identity, block, outputs, graph::SOURCE_PLACEHOLDER, &block.randomGenerator());
    Status status;
    if (compiled->segment.def.rangeHasDataDependentExtent) {
        std::vector<NDArray*> stagedOutputs(call.outputData(), call.outputData() + call.numOutputs());
        EagerDynamicOutputResizer resizer(stagedOutputs);
        status = graph::MlirCpuGraphBackend::getInstance().executeSegment(
            graph::GraphBackendRequest{graph::GraphExecutionMode::GEM_AUTO}, compiled->segment, &call.slot,
            call.inputData(), call.numInputs(), stagedOutputs.data(), call.numOutputs(), nullptr, &resizer);
        if (status == Status::OK) {
            for (int k = 0; k < call.numOutputs(); ++k) {
                if (stagedOutputs[static_cast<size_t>(k)] != outputs[static_cast<size_t>(k)] &&
                    stagedOutputs[static_cast<size_t>(k)] != nullptr && outputs[static_cast<size_t>(k)] != nullptr) {
                    outputs[static_cast<size_t>(k)]->assign(stagedOutputs[static_cast<size_t>(k)]);
                }
            }
        }
    } else {
        status = graph::MlirCpuGraphBackend::getInstance().executeSegment(
            compiled->segment, &call.slot, call.inputData(), call.numInputs(), call.outputData(), call.numOutputs(),
            nullptr);
    }
    if (status != Status::OK)
        throw std::runtime_error("MLIR eager execution failed after admission: " + identity.opName);
    return status;
}

// The caller's outputs of an eager call: the fast-path outputs (an in-place
// call's output k is its input k), otherwise the graph variables. Empty when
// any output is unresolved; the helper then declines before invocation.
std::vector<NDArray*> eagerOutputs(PlatformHelper& helper, graph::Context& block, int count) {
    std::vector<NDArray*> outputs;
    if (count <= 0) return outputs;
    if (block.isFastPath()) {
        const auto& out = block.fastpath_out();
        const auto& in = block.fastpath_in();
        for (int k = 0; k < count; ++k) {
            NDArray* z = static_cast<size_t>(k) < out.size()
                             ? out[static_cast<size_t>(k)]
                             : (block.isInplace() && static_cast<size_t>(k) < in.size() ? in[static_cast<size_t>(k)]
                                                                                       : nullptr);
            if (z == nullptr) return {};
            outputs.push_back(z);
        }
        return outputs;
    }
    for (int k = 0; k < count; ++k) {
        NDArray* z = helper.getZ(block, k);
        if (z == nullptr) return {};
        outputs.push_back(z);
    }
    return outputs;
}

// One ENGINE_MLIR helper per canonical row the CPU-MLIR lane admits. The
// identity is resolved once (process-lifetime op); arguments, math and
// contracts all come from the row through the shared lane.
class MlirEagerHelper final : public PlatformHelper {
    kernelspec::EagerIdentity _identity;
    bool _deferToNativeWhenUnforced = false;

    static bool hasFasterNativeVectorizedCpuKernel(const std::string& opName) {
        return opName == "matmul" || opName == "mmul" || opName == "gemm" || opName == "gemv" || opName == "dot" ||
               opName == "batched_gemm" || opName == "xw_plus_b" ||
               opName == "conv1d" || opName == "conv2d" || opName == "conv3dnew" ||
               opName == "deconv2d" || opName == "deconv3d" ||
               opName == "depthwise_conv2d" || opName == "sconv2d" || opName == "pointwise_conv2d" ||
               opName == "causal_conv1d" || opName == "causal_conv1d_with_prefix" ||
               opName == "gated_delta_rule" || opName == "gated_delta_rule_with_prefix" ||
               opName == "rms_norm" || opName == "skip_rms_norm" || opName == "fused_rope" ||
               opName == "layer_norm" || opName == "fused_layer_norm" ||
               opName == "softmax" || opName == "log_softmax" ||
               opName == "swish_mul" || opName == "silu_and_mul" ||
               opName == "add" || opName == "multiply" || opName == "subtract" || opName == "divide" ||
               opName == "realdiv" || opName == "floordiv" || opName == "floormod" ||
               opName == "assign" || opName == "reshape" || opName == "reshape_no_copy" || opName == "cast" ||
               opName == "sigmoid" || opName == "tanh" || opName == "relu" || opName == "leakyrelu" ||
               opName == "elu" || opName == "selu" || opName == "softplus" || opName == "erf" ||
               opName == "exp" || opName == "log" || opName == "sqrt" || opName == "rsqrt" ||
               opName == "abs" || opName == "neg" || opName == "sin" || opName == "cos" ||
               opName == "ceil" || opName == "floor" || opName == "round" ||
               opName == "Pow" || opName == "pow" || opName == "clipbyvalue" || opName == "ClipByValue" ||
               opName == "less" || opName == "less_equal" || opName == "greater" || opName == "greater_equal" ||
               opName == "lessthan_scalar" || opName == "boolean_and" ||
               opName == "equals" || opName == "not_equals" || opName == "maximum" || opName == "minimum" ||
               opName == "reduce_mean" || opName == "reduce_sum" || opName == "reduce_max" ||
               opName == "reduce_min" || opName == "reduce_prod" || opName == "mean_square" ||
               opName == "cumsum" || opName == "cumprod" ||
               opName == "zeros_as" || opName == "zeroslike" || opName == "ones_as" || opName == "create" ||
               opName == "range" || opName == "broadcast_to" ||
               opName == "split" || opName == "split_v" || opName == "concat" || opName == "stack" ||
               opName == "unstack" || opName == "slice" || opName == "strided_slice" || opName == "gather" ||
               opName == "gather_nd" || opName == "permute" || opName == "transpose" || opName == "squeeze" ||
               opName == "expand_dims" || opName == "tile" || opName == "pad" || opName == "scatter_nd_update" ||
               opName == "where_np" || opName == "where" || opName == "Where" || opName == "unique" ||
               opName == "unique_with_counts" || opName == "listdiff" ||
               opName == "reverse" || opName == "reverse_v2" ||
               opName == "stft" || opName == "dft" || opName == "hann_window" ||
               opName == "hamming_window" || opName == "blackman_window" ||
               opName == "image_resize" || opName == "atan" || opName == "atan2" ||
               opName == "dot_product_attention_v2" || opName == "lstmLayer" ||
               opName == "random_normal" || opName == "randomnormal" || opName == "randomuniform" ||
               opName == "random_bernoulli" || opName == "random_exponential" || opName == "random_gamma" ||
               opName == "ggml_dequantize" || opName == "ggml_qmatmul";
    }

    int outputCount(graph::Context& block) {
        int count = _identity.op->getOpDescriptor()->getNumberOfOutputs();
        if (block.isFastPath()) count = std::max(count, static_cast<int>(block.fastpath_out().size()));
        return count;
    }

public:
    explicit MlirEagerHelper(const kernelspec::EagerLaneRow& row)
        : PlatformHelper(row.opName.c_str(), samediff::ENGINE_MLIR),
          _identity(kernelspec::eagerOpIdentity(row.opHash)),
          _deferToNativeWhenUnforced(hasFasterNativeVectorizedCpuKernel(row.opName)) {
        // Keyed by the descriptor hash the op dispatches under (identical to
        // the name hash for every op registered by name).
        _hash = row.opHash;
        if (!_identity.rejection.empty())
            THROW_EXCEPTION(("MLIR eager helper " + row.opName + ": " + _identity.rejection).c_str());
    }

    bool isUsable(graph::Context& block) override {
        // Under default unforced eager dispatch (with native CPU enabled and no
        // explicit MLIR routing/priority override), defer ops that have dedicated
        // BLAS / AVX2+F16C native CPU kernels to native instead of scalar CPU-MLIR.
        if (_deferToNativeWhenUnforced &&
            !KernelSelectionEnvironment::hasForcedEngine() &&
            !KernelSelectionEnvironment::isEngineDisabled(samediff::ENGINE_CPU) &&
            !sd::config::RoutingPolicy::getInstance().hasRules(sd::config::RoutingLevel::EAGER_HELPER) &&
            sd::Environment::getInstance().core().helperEnginePriorityOrder().empty()) {
            // oneDNN does not admit DOUBLE softmax/log_softmax; keep CPU-MLIR active for
            // DOUBLE softmax/log_softmax while deferring FLOAT/HALF/BFLOAT16 to oneDNN.
            NDArray* in0 = block.isFastPath()
                               ? (block.fastpath_in().empty() ? nullptr : block.fastpath_in()[0])
                               : (block.width() > 0 && block.variable(0) != nullptr ? block.variable(0)->getNDArray() : nullptr);
            const bool keepMlirDoubleSoftmax =
                (_identity.opName == "softmax" || _identity.opName == "log_softmax") &&
                in0 != nullptr && in0->dataType() == DataType::DOUBLE;
            if (!keepMlirDoubleSoftmax) return false;
        }
        auto outputs = eagerOutputs(*this, block, outputCount(block));
        if (outputs.empty() || outputs[0] == nullptr || !_identity.rejection.empty() ||
            !graph::GraphBackendCostModel::clearsEagerElementFloor(outputs[0]->lengthOf()))
            return false;
        CachedMlirHelper* compiled = lookupOrCompileMlirHelper(_identity, block, outputs);
        if (compiled == nullptr) return false;
        if (HelperAdmissionScope::admitting(&block)) {
            HelperAdmissionScope::carry(this, &block, new CarriedMlirHelper{compiled, std::move(outputs)},
                                        &destroyCarriedMlirHelper);
        }
        return true;
    }

    Status invokeHelper(graph::Context& block) override {
        if (auto* carried = static_cast<CarriedMlirHelper*>(HelperAdmissionScope::take(this, &block))) {
            struct Guard {
                CarriedMlirHelper* ptr;
                ~Guard() { delete ptr; }
            } guard{carried};
            return executeCompiledMlirHelper(_identity, block, carried->compiled, carried->outputs);
        }
        const auto outputs = eagerOutputs(*this, block, outputCount(block));
        if (outputs.empty())
            throw std::runtime_error("MLIR eager invocation lost its admitted outputs: " + _identity.opName);
        return executeMlirHelper(_identity, block, outputs);
    }
};

// One ENGINE_MLIR legacy helper per native legacy tuple of a hooked family
// whose row the lane admits. The hook's Context carries the operands as
// inputs (x, or x and y for REDUCE3) and output 0.
// An element-wise legacy call is admitted the way OpRegistrator::tryInvokeHelperLegacy used to admit every one
// before it began offering order-differing packed operands and the exact in-place alias to the helpers: x and z of
// one order, their buffers disjoint (the hook already proved both packed and one shape). The CPU-MLIR lane's own
// legacy admission of those two forms is a separate, measured widening.
static bool mlirLegacyOperandsSameOrderDisjoint(NDArray* x, NDArray* z) {
    if (x == nullptr || z == nullptr || x->ordering() != z->ordering()) return false;
    const LongType bytes = x->lengthOf() * std::max(x->sizeOfT(), z->sizeOfT());
    return !legacyBuffersOverlap(x->buffer(), z->buffer(), bytes) &&
           !legacyBuffersOverlap(x->specialBuffer(), z->specialBuffer(), bytes);
}

class MlirEagerLegacyHelper final : public PlatformHelperLegacy {
    kernelspec::EagerIdentity _identity;
    bool _deferToNativeWhenUnforced = false;

    static bool hasFasterNativeLegacyCpuKernel(const std::string& opName) {
        // Legacy KernelSpec row names have the form "<family>/<Functor>" (e.g.
        // "transform_strict/Sin", "transform_same/Round", "scalar/Pow",
        // "transform_strict/Cosine", "transform_same/ClipByValue"). Strip any
        // family prefix and compare lowercase so unforced CPU dispatch defers
        // these ops to our multi-threaded AVX2/NEON native kernels instead of
        // single-threaded scalar CPU-MLIR.
        const size_t slash = opName.rfind('/');
        std::string base = (slash != std::string::npos) ? opName.substr(slash + 1) : opName;
        for (char& ch : base) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        }
        return base == "add" || base == "multiply" || base == "subtract" || base == "divide" ||
               base == "reversesubtract" || base == "reversedivide" || base == "assign" ||
               base == "add_scalar" || base == "multiply_scalar" ||
               base == "subtract_scalar" || base == "divide_scalar" ||
               base == "sigmoid" || base == "tanh" || base == "exp" || base == "log" ||
               base == "sqrt" || base == "rsqrt" || base == "abs" || base == "neg" || base == "negative" ||
               base == "sin" || base == "cos" || base == "cosine" || base == "atan" || base == "atan2" ||
               base == "relu" || base == "leakyrelu" ||
               base == "softplus" || base == "erf" || base == "ceil" || base == "ceiling" ||
               base == "floor" || base == "round" || base == "rint" || base == "clipbyvalue" ||
               base == "pow" || base == "square" || base == "cube" || base == "reciprocal" ||
               base == "mean" || base == "sum" || base == "max" || base == "min" || base == "prod" ||
               base == "less" || base == "lessthan" || base == "less_equal" || base == "lessthanorequal" ||
               base == "greater" || base == "greaterthan" || base == "greater_equal" || base == "greaterthanorequal" ||
               base == "equals" || base == "equalto" || base == "not_equals" || base == "notequalto" ||
               base == "maximum" || base == "minimum" ||
               base == "floordiv" || base == "floormod";
    }

public:
    MlirEagerLegacyHelper(const std::string& name, LegacyOpFamily family, const kernelspec::EagerLaneRow& row)
        : PlatformHelperLegacy(name.c_str(), family, row.legacyOpNum, samediff::ENGINE_MLIR),
          _identity(kernelspec::eagerLegacyIdentity(row.legacyFamily, row.legacyOpNum)),
          _deferToNativeWhenUnforced(hasFasterNativeLegacyCpuKernel(row.opName)) {
        if (!_identity.rejection.empty())
            THROW_EXCEPTION(("MLIR eager legacy helper " + name + ": " + _identity.rejection).c_str());
    }

    bool isUsable(graph::Context& block) override {
        if (_deferToNativeWhenUnforced &&
            !KernelSelectionEnvironment::hasForcedEngine() &&
            !KernelSelectionEnvironment::isEngineDisabled(samediff::ENGINE_CPU) &&
            !sd::config::RoutingPolicy::getInstance().hasRules(sd::config::RoutingLevel::EAGER_HELPER) &&
            sd::Environment::getInstance().core().helperEnginePriorityOrder().empty()) {
            return false;
        }
        auto outputs = eagerOutputs(*this, block, 1);
        if (outputs.empty() || outputs[0] == nullptr || !_identity.rejection.empty() ||
            !graph::GraphBackendCostModel::clearsEagerElementFloor(outputs[0]->lengthOf()))
            return false;
        if (getEntry().family != LegacyOpFamily::REDUCE3 &&
            !mlirLegacyOperandsSameOrderDisjoint(block.array(0), outputs[0]))
            return false;
        CachedMlirHelper* compiled = lookupOrCompileMlirHelper(_identity, block, outputs);
        if (compiled == nullptr) return false;
        if (HelperAdmissionScope::admitting(&block)) {
            HelperAdmissionScope::carry(this, &block, new CarriedMlirHelper{compiled, std::move(outputs)},
                                        &destroyCarriedMlirHelper);
        }
        return true;
    }

    Status invokeHelper(graph::Context& block) override {
        if (auto* carried = static_cast<CarriedMlirHelper*>(HelperAdmissionScope::take(this, &block))) {
            struct Guard {
                CarriedMlirHelper* ptr;
                ~Guard() { delete ptr; }
            } guard{carried};
            return executeCompiledMlirHelper(_identity, block, carried->compiled, carried->outputs);
        }
        const auto outputs = eagerOutputs(*this, block, 1);
        if (outputs.empty())
            throw std::runtime_error("MLIR eager invocation lost its admitted output: " + _identity.opName);
        return executeMlirHelper(_identity, block, outputs);
    }
};

// The deferred provider: enumerate the central rows the CPU-MLIR lane admits
// on the host profile and register one helper per eager identity.
void registerDerivedMlirHelpers() {
    auto& backend = graph::MlirCpuGraphBackend::getInstance();  // registers the host profile
    (void)backend;
    kernelspec::DeviceProfile device;
    const std::string missing = kernelspec::findDeviceProfile(kernelspec::kEngineCpuMlir, 0, device);
    if (!missing.empty()) THROW_EXCEPTION(("MLIR eager helper registration: " + missing).c_str());

    // The one shared hook registry (PlatformHelperLegacy.h), not a locally
    // re-declared copy of the same four families armDerivedEagerHelpers.cpp
    // also reads.
    const std::vector<int> families = hookedLegacyFamilyCodes();
    size_t hookedCount = 0;
    const HookedLegacyFamily* hookedFamilies = hookedLegacyFamilies(hookedCount);
    auto& registrator = OpRegistrator::getInstance();
    for (const auto& row : kernelspec::eagerRowsAdmittedOnLane(kernelspec::kEngineCpuMlir, device, families)) {
        if (row.legacyFamily == graph::LEGACY_NOT_SET) {
            registrator.registerHelper(new MlirEagerHelper(row));
            continue;
        }
        for (size_t i = 0; i < hookedCount; ++i) {
            const auto& hooked = hookedFamilies[i];
            if (hooked.code != row.legacyFamily) continue;
            const std::string name = std::string(hooked.prefix) + "_" + std::to_string(row.legacyOpNum) + "_" +
                                     row.opName + "_ENGINE_MLIR";
            registrator.registerHelperLegacy(new MlirEagerLegacyHelper(name, hooked.family, row));
        }
    }
}

// Registered from this translation unit's static initializer: the same
// point the hand-written PLATFORM_IMPL helpers registered from.
[[maybe_unused]] const bool mlirEagerProviderRegistered =
    registerDeferredHelperProvider("CPU-MLIR eager helpers", &registerDerivedMlirHelpers,
                                   DeferredHelperPhase::LANE_COVERAGE);
// Every ENGINE_MLIR helper above runs its row on the CPU-MLIR lane: the engine is that lane's eager form.
[[maybe_unused]] const bool mlirEagerLaneRecorded =
    kernelspec::registerEagerLaneHelperEngine(samediff::ENGINE_MLIR, kernelspec::kEngineCpuMlir);

} // namespace

bool mlirHelperUsable(const kernelspec::EagerIdentity& identity, graph::Context& block,
                      const std::vector<NDArray*>& outputs) {
    // Preserve the eager profitability floor, not per-op dtype/layout lists.
    // The shared lane decides all exactness and parallel lowering. The floor
    // itself reads graph::GraphBackendCostModel::clearsEagerElementFloor
    // (one definition) instead of a literal re-declared here -- the same
    // consolidation clearsProfitabilityFloor() already did for the
    // GRAPH/segment-size path.
    if (!identity.rejection.empty() || outputs.empty() || outputs[0] == nullptr ||
        !graph::GraphBackendCostModel::clearsEagerElementFloor(outputs[0]->lengthOf()))
        return false;
    return lookupOrCompileMlirHelper(identity, block, outputs) != nullptr;
}

Status executeMlirHelper(const kernelspec::EagerIdentity& identity, graph::Context& block,
                         const std::vector<NDArray*>& outputs) {
    auto* compiled = lookupOrCompileMlirHelper(identity, block, outputs);
    if (compiled == nullptr)
        throw std::runtime_error("MLIR eager invocation no longer satisfies its admitted KernelSpec contract: " +
                                 identity.opName);
    return executeCompiledMlirHelper(identity, block, compiled, outputs);
}

SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
} // namespace platforms
} // namespace ops
} // namespace sd
#endif // HAVE_MLIR
