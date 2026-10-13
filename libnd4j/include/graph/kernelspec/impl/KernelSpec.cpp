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

#include <graph/kernelspec/KernelSpec.h>
#include <loops/legacy_ops.h>
#include <ops/declarable/LegacyBroadcastBoolOp.h>
#include <ops/declarable/LegacyBroadcastOp.h>
#include <ops/declarable/LegacyIndexReduceOp.h>
#include <ops/declarable/LegacyPairwiseTransformBoolOp.h>
#include <ops/declarable/LegacyPairwiseTransformOp.h>
#include <ops/declarable/LegacyRandomOp.h>
#include <ops/declarable/LegacyReduce3Op.h>
#include <ops/declarable/LegacyReduceBoolOp.h>
#include <ops/declarable/LegacyReduceFloatOp.h>
#include <ops/declarable/LegacyReduceLongOp.h>
#include <ops/declarable/LegacyReduceSameOp.h>
#include <ops/declarable/LegacyScalarBoolOp.h>
#include <ops/declarable/LegacyScalarOp.h>
#include <ops/declarable/LegacyStatsOp.h>
#include <ops/declarable/LegacyTransformAnyOp.h>
#include <ops/declarable/LegacyTransformBoolOp.h>
#include <ops/declarable/LegacyTransformFloatOp.h>
#include <ops/declarable/LegacyTransformSameOp.h>
#include <ops/declarable/LegacyTransformStrictOp.h>
#include <ops/declarable/OpRegistrator.h>
#include <system/op_boilerplate.h>

#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <utility>

namespace sd {
namespace kernelspec {

const char* kernelCategoryName(KernelCategory c) {
  switch (c) {
    case KernelCategory::UNARY_ELEMENTWISE: return "UNARY_ELEMENTWISE";
    case KernelCategory::BINARY_ELEMENTWISE: return "BINARY_ELEMENTWISE";
    case KernelCategory::TERNARY_ELEMENTWISE: return "TERNARY_ELEMENTWISE";
    case KernelCategory::COMPARISON: return "COMPARISON";
    case KernelCategory::LOGICAL: return "LOGICAL";
    case KernelCategory::REDUCTION: return "REDUCTION";
    case KernelCategory::IDENTITY: return "IDENTITY";
  }
  return "?";
}

namespace {
bool categoryNeedsBody(KernelCategory c) { return c != KernelCategory::REDUCTION; }

bool knownLegacyFamily(int family) {
  return (family >= graph::LEGACY_TRANSFORM_SAME && family <= graph::LEGACY_TRANSFORM_ANY) ||
         family == graph::LEGACY_BROADCAST_INT || family == graph::LEGACY_PAIRWISE_INT ||
         family == graph::LEGACY_SCALAR_INT;
}

// Tuple numbers, not contiguous ranges or generated OpType values, are the
// native legacy identity authority. In particular the private integer families
// must not accept an op number from the ordinary scalar/pairwise/broadcast list.
#define SD_KERNELSPEC_LEGACY_NUMBER(tuple) SD_KERNELSPEC_LEGACY_NUMBER_IMPL tuple
#define SD_KERNELSPEC_LEGACY_NUMBER_IMPL(number, token) number
#define SD_KERNELSPEC_LEGACY_CASE(unused, tuple) case SD_KERNELSPEC_LEGACY_NUMBER(tuple): return true;
#define SD_KERNELSPEC_LEGACY_NUMBERS(list) \
  switch (opNum) { FOR_EACH_DIRECT(SD_KERNELSPEC_LEGACY_CASE, unused, OPS_A(list)) default: return false; }

bool knownLegacyOpNum(int family, int opNum) {
  switch (family) {
    case graph::LEGACY_TRANSFORM_SAME: SD_KERNELSPEC_LEGACY_NUMBERS(TRANSFORM_SAME_OPS)
    case graph::LEGACY_TRANSFORM_STRICT: SD_KERNELSPEC_LEGACY_NUMBERS(TRANSFORM_STRICT_OPS)
    case graph::LEGACY_TRANSFORM_FLOAT: SD_KERNELSPEC_LEGACY_NUMBERS(TRANSFORM_FLOAT_OPS)
    case graph::LEGACY_TRANSFORM_BOOL: SD_KERNELSPEC_LEGACY_NUMBERS(TRANSFORM_BOOL_OPS)
    case graph::LEGACY_TRANSFORM_ANY: SD_KERNELSPEC_LEGACY_NUMBERS(TRANSFORM_ANY_OPS)
    case graph::LEGACY_SCALAR: SD_KERNELSPEC_LEGACY_NUMBERS(SCALAR_OPS)
    case graph::LEGACY_PAIRWISE_TRANSFORM: SD_KERNELSPEC_LEGACY_NUMBERS(PAIRWISE_TRANSFORM_OPS)
    case graph::LEGACY_SCALAR_BOOL: SD_KERNELSPEC_LEGACY_NUMBERS(SCALAR_BOOL_OPS)
    case graph::LEGACY_PAIRWISE_BOOL: SD_KERNELSPEC_LEGACY_NUMBERS(PAIRWISE_BOOL_OPS)
    case graph::LEGACY_REDUCE_FLOAT: SD_KERNELSPEC_LEGACY_NUMBERS(REDUCE_FLOAT_OPS)
    case graph::LEGACY_REDUCE_SAME: SD_KERNELSPEC_LEGACY_NUMBERS(REDUCE_SAME_OPS)
    case graph::LEGACY_REDUCE_BOOL: SD_KERNELSPEC_LEGACY_NUMBERS(REDUCE_BOOL_OPS)
    case graph::LEGACY_REDUCE_LONG: SD_KERNELSPEC_LEGACY_NUMBERS(REDUCE_LONG_OPS)
    case graph::LEGACY_REDUCE3: SD_KERNELSPEC_LEGACY_NUMBERS(REDUCE3_OPS)
    case graph::LEGACY_STATS: SD_KERNELSPEC_LEGACY_NUMBERS(SUMMARY_STATS_OPS)
    case graph::LEGACY_INDEX_REDUCE: SD_KERNELSPEC_LEGACY_NUMBERS(INDEX_REDUCE_OPS)
    case graph::LEGACY_BROADCAST: SD_KERNELSPEC_LEGACY_NUMBERS(BROADCAST_OPS)
    case graph::LEGACY_BROADCAST_BOOL: SD_KERNELSPEC_LEGACY_NUMBERS(BROADCAST_BOOL_OPS)
    case graph::LEGACY_RANDOM: SD_KERNELSPEC_LEGACY_NUMBERS(RANDOM_OPS)
    case graph::LEGACY_BROADCAST_INT: SD_KERNELSPEC_LEGACY_NUMBERS(BROADCAST_INT_OPS)
    case graph::LEGACY_PAIRWISE_INT: SD_KERNELSPEC_LEGACY_NUMBERS(PAIRWISE_INT_OPS)
    case graph::LEGACY_SCALAR_INT: SD_KERNELSPEC_LEGACY_NUMBERS(SCALAR_INT_OPS)
    default: return false;
  }
}

#undef SD_KERNELSPEC_LEGACY_NUMBERS
#undef SD_KERNELSPEC_LEGACY_CASE
#undef SD_KERNELSPEC_LEGACY_NUMBER_IMPL
#undef SD_KERNELSPEC_LEGACY_NUMBER

uint64_t categoryTrait(KernelCategory category) {
  switch (category) {
    case KernelCategory::UNARY_ELEMENTWISE: return ops::OP_TRAIT_UNARY_ELEMENTWISE;
    case KernelCategory::BINARY_ELEMENTWISE: return ops::OP_TRAIT_BINARY_ELEMENTWISE;
    case KernelCategory::TERNARY_ELEMENTWISE: return ops::OP_TRAIT_TERNARY_ELEMENTWISE;
    case KernelCategory::COMPARISON: return ops::OP_TRAIT_COMPARISON;
    case KernelCategory::LOGICAL: return ops::OP_TRAIT_LOGICAL;
    case KernelCategory::REDUCTION: return ops::OP_TRAIT_REDUCTION;
    case KernelCategory::IDENTITY: return ops::OP_TRAIT_IDENTITY;
  }
  return 0;
}

template <typename LegacyOp>
uint64_t legacyTraits(int opNum) {
  // Read the real wrapper, including its per-op-number addTraits() policy.
  LegacyOp op(opNum);
  return op.getOpDescriptor()->getTraits64();
}

uint64_t legacyDescriptorTraits(int family, int opNum) {
  switch (family) {
    case graph::LEGACY_TRANSFORM_SAME: return legacyTraits<ops::LegacyTransformSameOp>(opNum);
    case graph::LEGACY_TRANSFORM_STRICT: return legacyTraits<ops::LegacyTransformStrictOp>(opNum);
    case graph::LEGACY_TRANSFORM_FLOAT: return legacyTraits<ops::LegacyTransformFloatOp>(opNum);
    case graph::LEGACY_TRANSFORM_BOOL: return legacyTraits<ops::LegacyTransformBoolOp>(opNum);
    case graph::LEGACY_TRANSFORM_ANY: return legacyTraits<ops::LegacyTransformAnyOp>(opNum);
    case graph::LEGACY_SCALAR: return legacyTraits<ops::LegacyScalarOp>(opNum);
    case graph::LEGACY_PAIRWISE_TRANSFORM: return legacyTraits<ops::LegacyPairwiseTransformOp>(opNum);
    case graph::LEGACY_SCALAR_BOOL: return legacyTraits<ops::LegacyScalarBoolOp>(opNum);
    case graph::LEGACY_PAIRWISE_BOOL: return legacyTraits<ops::LegacyPairwiseTransformBoolOp>(opNum);
    case graph::LEGACY_REDUCE_FLOAT: return legacyTraits<ops::LegacyReduceFloatOp>(opNum);
    case graph::LEGACY_REDUCE_SAME: return legacyTraits<ops::LegacyReduceSameOp>(opNum);
    case graph::LEGACY_REDUCE_BOOL: return legacyTraits<ops::LegacyReduceBoolOp>(opNum);
    case graph::LEGACY_REDUCE_LONG: return legacyTraits<ops::LegacyReduceLongOp>(opNum);
    case graph::LEGACY_REDUCE3: return legacyTraits<ops::LegacyReduce3Op>(opNum);
    case graph::LEGACY_STATS: return legacyTraits<ops::LegacyStatsOp>(opNum);
    case graph::LEGACY_INDEX_REDUCE: return legacyTraits<ops::LegacyIndexReduceOp>(opNum);
    case graph::LEGACY_BROADCAST: return legacyTraits<ops::LegacyBroadcastOp>(opNum);
    case graph::LEGACY_BROADCAST_BOOL: return legacyTraits<ops::LegacyBroadcastBoolOp>(opNum);
    case graph::LEGACY_RANDOM: return legacyTraits<ops::LegacyRandomOp>(opNum);
    // Same descriptor authorities as VulkanKernelEmitterCatalog's typed integer
    // families. Identity is still the explicit negative family, never a dtype inference.
    case graph::LEGACY_BROADCAST_INT: return legacyTraits<ops::LegacyBroadcastOp>(opNum);
    case graph::LEGACY_PAIRWISE_INT: return legacyTraits<ops::LegacyPairwiseTransformOp>(opNum);
    case graph::LEGACY_SCALAR_INT: return legacyTraits<ops::LegacyScalarOp>(opNum);
  }
  return 0;  // unreachable for a validated family
}

std::string reportQuote(const std::string& value) {
  std::string result = "\"";
  constexpr char hex[] = "0123456789abcdef";
  for (unsigned char c : value) {
    if (c == '\\' || c == '"') {
      result += '\\';
      result += static_cast<char>(c);
    } else if (c < 0x20) {
      result += "\\u00";
      result += hex[c >> 4];
      result += hex[c & 0xf];
    } else {
      result += static_cast<char>(c);
    }
  }
  return result + '"';
}
}  // namespace

std::string KernelSpec::validate() const {
  if (name.empty()) return "spec has no name";
  std::set<std::string> aliasNames;
  for (const auto& a : aliases) {
    if (a.empty()) return name + ": empty alias";
    if (a == name) return name + ": alias is the primary name";
    if (!aliasNames.insert(a).second) return name + ": duplicate alias '" + a + "'";
  }
  if (categoryTrait(category) == 0) return name + ": unknown category";
  if (legacyFamily == graph::LEGACY_NOT_SET) {
    if (legacyOpNum != -1) return name + ": legacy op number requires a family";
  } else {
    if (!knownLegacyFamily(legacyFamily)) return name + ": unknown legacy family";
    if (legacyOpNum < 0) return name + ": legacy family requires a nonnegative op number";
    if (!knownLegacyOpNum(legacyFamily, legacyOpNum)) return name + ": unknown op number for legacy family";
    if (descriptorHash != 0) return name + ": explicit legacy spec must not claim a descriptor hash";
    const uint64_t descriptorTraits = legacyDescriptorTraits(legacyFamily, legacyOpNum);
    if ((descriptorTraits & categoryTrait(category)) == 0)
      return name + ": category is not supported by the op-local legacy wrapper descriptor";
    if ((descriptorTraits & traits) != traits)
      return name + ": KernelSpec traits are not an op-local legacy descriptor subset";
  }
  if (reduction.accType != KernelAccType::IMPLICIT) return name + ": unknown accumulator policy";
  if (numInputs < 0) return name + ": negative numInputs";
  if (dtypes == 0) return name + ": empty dtype mask";

  std::set<int> tArgIndices;
  for (const auto& s : scalars) {
    if (s.name.empty()) return name + ": scalar param with empty name";
    if (s.tArgIndex < 0) return name + ": scalar param '" + s.name + "' has negative tArg index";
    if (!tArgIndices.insert(s.tArgIndex).second)
      return name + ": duplicate tArg index " + std::to_string(s.tArgIndex);
  }
  const auto numScalars = static_cast<int32_t>(scalars.size());

  if (categoryNeedsBody(category)) {
    if (!hasBody) return name + ": category " + kernelCategoryName(category) + " requires a body";
    if (reduction.present) return name + ": non-reduction spec must not carry a reduction triple";
    auto err = body.validate();
    if (!err.empty()) return name + ": body: " + err;
    if (body.inputArity() != numInputs)
      return name + ": body references " + std::to_string(body.inputArity()) +
             " inputs but numInputs is " + std::to_string(numInputs);
    if (body.scalarArity() > numScalars)
      return name + ": body references scalar param " + std::to_string(body.scalarArity() - 1) +
             " but only " + std::to_string(numScalars) + " scalar params are declared";
    return "";
  }

  // REDUCTION
  if (hasBody) return name + ": reduction spec must not carry an elementwise body";
  if (!reduction.present) return name + ": reduction spec requires an (init, combine, finalize) triple";

  auto err = reduction.init.validate();
  if (!err.empty()) return name + ": reduction init: " + err;
  if (reduction.init.inputArity() != 0)
    return name + ": reduction init must not reference inputs";

  err = reduction.combine.validate();
  if (!err.empty()) return name + ": reduction combine: " + err;
  if (reduction.combine.inputArity() != 2)
    return name + ": reduction combine must reference exactly INPUT(0)=accumulator and INPUT(1)=element";

  err = reduction.finalize.validate();
  if (!err.empty()) return name + ": reduction finalize: " + err;
  if (reduction.finalize.inputArity() < 1 || reduction.finalize.inputArity() > 2)
    return name + ": reduction finalize must reference INPUT(0)=accumulator (and optionally INPUT(1)=count)";

  for (const ExprGraph* g : {&reduction.init, &reduction.combine, &reduction.finalize})
    if (g->scalarArity() > numScalars)
      return name + ": reduction triple references an undeclared scalar param";

  return "";
}

// ── registry ────────────────────────────────────────────────────────────────

struct KernelSpecRegistry::Impl {
  mutable std::mutex mutex;
  std::map<std::string, KernelSpec> specs;          // primary name -> spec
  std::map<std::string, std::string> aliasToName;   // alias -> primary name
  std::map<LongType, std::string> hashToName;       // canonical or legacy-alias descriptor hash -> primary name
  std::map<std::pair<int, int>, std::string> legacyToName;
  std::map<int, std::string> fusedToName;

  // Call only while holding mutex. std::map nodes are insertion-only, so every
  // pointer returned by the public lookups remains stable after unlocking.
  const KernelSpec* byName(const std::string& nameOrAlias) const {
    auto primary = specs.find(nameOrAlias);
    if (primary != specs.end()) return &primary->second;
    auto alias = aliasToName.find(nameOrAlias);
    if (alias == aliasToName.end()) return nullptr;
    primary = specs.find(alias->second);
    return primary == specs.end() ? nullptr : &primary->second;
  }

  template <typename Key>
  const KernelSpec* byKey(const std::map<Key, std::string>& index, const Key& key) const {
    auto entry = index.find(key);
    if (entry == index.end()) return nullptr;
    auto primary = specs.find(entry->second);
    return primary == specs.end() ? nullptr : &primary->second;
  }

  size_t canonicalHashCount() const {
    size_t count = 0;
    for (const auto& entry : hashToName) {
      const auto* spec = byKey(hashToName, entry.first);
      if (spec != nullptr && spec->legacyFamily == graph::LEGACY_NOT_SET &&
          spec->descriptorHash == entry.first) ++count;
    }
    return count;
  }
};

KernelSpecRegistry& KernelSpecRegistry::getInstance() {
  static KernelSpecRegistry instance;
  return instance;
}

KernelSpecRegistry::Impl& KernelSpecRegistry::impl() const {
  static Impl instance;
  return instance;
}

bool KernelSpecRegistry::add(const KernelSpec& spec, std::string* error) {
  KernelSpec resolved = spec;
  const bool explicitLegacy = spec.legacyFamily != graph::LEGACY_NOT_SET;
  if (!explicitLegacy) {
    auto* op = sd::ops::OpRegistrator::getInstance().getOperation(spec.name.c_str());
    if (op == nullptr || op->getOpDescriptor() == nullptr) {
      if (error) *error = spec.name + ": no canonical registered operation";
      return false;
    }
    auto* descriptor = op->getOpDescriptor();
    resolved.descriptorHash = descriptor->getHash();
    const uint64_t descriptorTraits = descriptor->getTraits64();
    if ((descriptorTraits & resolved.traits) != resolved.traits) {
      if (error) *error = spec.name + ": KernelSpec traits are not an op-local descriptor subset";
      return false;
    }
  }
  // Legacy names are diagnostic only (e.g. Mish has no declarable operation).
  // validate() checks the explicit family's real wrapper descriptor instead.
  auto err = resolved.validate();
  if (!err.empty()) {
    if (error) *error = err;
    return false;
  }
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  if (state.specs.count(resolved.name) || state.aliasToName.count(resolved.name)) {
    if (error) *error = spec.name + ": name already registered";
    return false;
  }
  const auto legacyKey = std::make_pair(resolved.legacyFamily, resolved.legacyOpNum);
  if (explicitLegacy) {
    if (state.legacyToName.count(legacyKey)) {
      if (error) *error = resolved.name + ": legacy key already registered";
      return false;
    }
  } else if (state.hashToName.count(resolved.descriptorHash)) {
    if (error) *error = resolved.name + ": descriptor hash already registered";
    return false;
  }
  for (const auto& a : spec.aliases) {
    if (state.specs.count(a) || state.aliasToName.count(a)) {
      if (error) *error = spec.name + ": alias '" + a + "' already registered";
      return false;
    }
  }
  // All semantic and collision checks precede the first index mutation.
  // Each incoming key was absent under this same lock. If allocation fails,
  // remove only this registration's keys so a retry sees a consistent registry.
#if defined(__cpp_exceptions)
  try {
#endif
    state.specs.emplace(resolved.name, resolved);
    for (const auto& a : resolved.aliases) state.aliasToName.emplace(a, resolved.name);
    if (explicitLegacy) state.legacyToName.emplace(legacyKey, resolved.name);
    else state.hashToName.emplace(resolved.descriptorHash, resolved.name);
#if defined(__cpp_exceptions)
  } catch (...) {
    for (const auto& a : resolved.aliases) state.aliasToName.erase(a);
    if (explicitLegacy) state.legacyToName.erase(legacyKey);
    else state.hashToName.erase(resolved.descriptorHash);
    state.specs.erase(resolved.name);
    throw;
  }
#endif
  return true;
}

bool KernelSpecRegistry::addDescriptorAlias(LongType descriptorHash, const std::string& specName,
                                            std::string* error) {
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  auto target = state.specs.find(specName);
  if (target == state.specs.end()) {
    if (error) *error = specName + ": descriptor alias targets an unregistered spec";
    return false;
  }
  if (target->second.legacyFamily != graph::LEGACY_NOT_SET || descriptorHash == 0) {
    if (error) *error = specName + ": descriptor alias requires a canonical spec and nonzero hash";
    return false;
  }
  if (state.hashToName.count(descriptorHash)) {
    if (error) *error = specName + ": descriptor alias hash already registered";
    return false;
  }
  state.hashToName.emplace(descriptorHash, specName);
  return true;
}

const KernelSpec* KernelSpecRegistry::find(const std::string& nameOrAlias) const {
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  return state.byName(nameOrAlias);
}

const KernelSpec* KernelSpecRegistry::find(LongType descriptorHash) const {
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  return state.byKey(state.hashToName, descriptorHash);
}

const KernelSpec* KernelSpecRegistry::findLegacy(int legacyFamily, int legacyOpNum) const {
  if (!knownLegacyFamily(legacyFamily) || legacyOpNum < 0 ||
      !knownLegacyOpNum(legacyFamily, legacyOpNum)) return nullptr;
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  return state.byKey(state.legacyToName, std::make_pair(legacyFamily, legacyOpNum));
}

const KernelSpec* KernelSpecRegistry::findFused(int code) const {
  if (code < 0) return nullptr;
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  return state.byKey(state.fusedToName, code);
}

bool KernelSpecRegistry::bindFusedCode(int code, const std::string& nameOrAlias, std::string* error) {
  if (code < 0) {
    if (error) *error = "FUSED code must be nonnegative";
    return false;
  }
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  const auto* spec = state.byName(nameOrAlias);
  if (spec == nullptr) {
    if (error) *error = nameOrAlias + ": FUSED target is not registered";
    return false;
  }
  if (state.fusedToName.count(code)) {
    if (error) *error = "FUSED code " + std::to_string(code) + " already registered";
    return false;
  }
  state.fusedToName.emplace(code, spec->name);
  return true;
}

std::vector<const KernelSpec*> KernelSpecRegistry::all() const {
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  std::vector<const KernelSpec*> result;
  result.reserve(state.specs.size());
  for (const auto& entry : state.specs) result.push_back(&entry.second);
  return result;
}

size_t KernelSpecRegistry::size() const {
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  return state.specs.size();
}

size_t KernelSpecRegistry::hashIndexedSize() const {
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  return state.canonicalHashCount();
}

std::string KernelSpecRegistry::indexReport(size_t* specCount) const {
  auto& state = impl();
  std::lock_guard<std::mutex> lock(state.mutex);
  if (specCount != nullptr) *specCount = state.specs.size();
  std::ostringstream rows;
  rows.imbue(std::locale::classic());
  rows << std::setprecision(std::numeric_limits<double>::max_digits10);
  size_t lookupFailures = 0;
  auto checked = [&lookupFailures](bool resolved) {
    if (!resolved) ++lookupFailures;
    return resolved ? 1 : 0;
  };
  // Use the same unlocked lookup helpers as find/findLegacy/findFused. Calling
  // the public methods here would recursively lock the registry mutex.
  for (const auto& entry : state.specs) {
    const auto* spec = &entry.second;
    const bool legacy = spec->legacyFamily != graph::LEGACY_NOT_SET;
    const int nameResolved = checked(state.byName(spec->name) == spec);
    bool aliasesResolved = true;
    for (const auto& alias : spec->aliases)
      if (!checked(state.byName(alias) == spec)) aliasesResolved = false;
    rows << "spec name=" << reportQuote(spec->name) << " hash=" << spec->descriptorHash
         << " category=" << kernelCategoryName(spec->category)
         << " legacy=" << spec->legacyFamily << ':' << spec->legacyOpNum << " scalars=[";
    for (size_t i = 0; i < spec->scalars.size(); ++i) {
      if (i != 0) rows << ',';
      const auto& scalar = spec->scalars[i];
      rows << "{\"name\":" << reportQuote(scalar.name) << ",\"tArgIndex\":" << scalar.tArgIndex
           << ",\"default\":" << scalar.defaultValue
           << ",\"required\":" << (scalar.required ? "true" : "false") << '}';
    }
    rows << "] acc=" << (spec->reduction.present
                            ? (spec->reduction.accType == KernelAccType::IMPLICIT ? "IMPLICIT" : "?")
                            : "n/a")
         << " nameResolved=" << nameResolved << " hashResolved=";
    if (legacy) rows << "n/a";
    else rows << checked(state.byKey(state.hashToName, spec->descriptorHash) == spec);
    rows << " legacyResolved=";
    if (!legacy) rows << "n/a";
    else rows << checked(knownLegacyFamily(spec->legacyFamily) && spec->legacyOpNum >= 0 &&
                         knownLegacyOpNum(spec->legacyFamily, spec->legacyOpNum) &&
                         state.byKey(state.legacyToName,
                                     std::make_pair(spec->legacyFamily, spec->legacyOpNum)) == spec);
    rows << " aliasesResolved=" << (aliasesResolved ? 1 : 0) << '\n';
  }
  // Audit both directions: every index row must resolve to its owned primary
  // node, and every named alias must actually belong to that spec.
  for (const auto& entry : state.aliasToName) {
    const auto* spec = state.byName(entry.second);
    bool declared = false;
    if (spec != nullptr)
      for (const auto& alias : spec->aliases) if (alias == entry.first) declared = true;
    checked(spec != nullptr && entry.second == spec->name && declared &&
            state.byName(entry.first) == spec);
  }
  size_t descriptorAliases = 0;
  for (const auto& entry : state.hashToName) {
    const auto* spec = state.byName(entry.second);
    const int resolved = checked(spec != nullptr && entry.second == spec->name &&
                                 spec->legacyFamily == graph::LEGACY_NOT_SET &&
                                 state.byKey(state.hashToName, entry.first) == spec);
    if (spec == nullptr || entry.first != spec->descriptorHash) {
      ++descriptorAliases;
      rows << "descriptorAlias hash=" << entry.first << " target=" << reportQuote(entry.second)
           << " resolved=" << resolved << '\n';
    }
  }
  for (const auto& entry : state.legacyToName) {
    const auto* spec = state.byName(entry.second);
    checked(spec != nullptr && entry.second == spec->name &&
            knownLegacyFamily(entry.first.first) && entry.first.second >= 0 &&
            knownLegacyOpNum(entry.first.first, entry.first.second) &&
            spec->legacyFamily == entry.first.first && spec->legacyOpNum == entry.first.second &&
            spec->descriptorHash == 0 && state.byKey(state.legacyToName, entry.first) == spec);
  }
  for (const auto& entry : state.fusedToName) {
    const auto* spec = state.byName(entry.second);
    const int resolved = checked(entry.first >= 0 && spec != nullptr && entry.second == spec->name &&
                                 state.byKey(state.fusedToName, entry.first) == spec);
    rows << "fused code=" << entry.first << " target=" << reportQuote(entry.second)
         << " resolved=" << resolved << '\n';
  }
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << "indexes hash=" << state.canonicalHashCount() << " legacy=" << state.legacyToName.size()
      << " fused=" << state.fusedToName.size() << " descriptorAliases=" << descriptorAliases
      << " hashEntries=" << state.hashToName.size() << " lookupFailures=" << lookupFailures << '\n';
  out << rows.str();
  return out.str();
}

// ── builder ─────────────────────────────────────────────────────────────────

namespace {
int defaultInputsFor(KernelCategory c) {
  switch (c) {
    case KernelCategory::UNARY_ELEMENTWISE:
    case KernelCategory::IDENTITY:
    case KernelCategory::REDUCTION:
      return 1;
    case KernelCategory::BINARY_ELEMENTWISE:
    case KernelCategory::COMPARISON:
    case KernelCategory::LOGICAL:
      return 2;
    case KernelCategory::TERNARY_ELEMENTWISE:
      return 3;
  }
  return 1;
}
}  // namespace

KernelSpecBuilder::KernelSpecBuilder(std::string name) { spec_.name = std::move(name); }

KernelSpecBuilder& KernelSpecBuilder::alias(std::string a) {
  spec_.aliases.push_back(std::move(a));
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::category(KernelCategory c) {
  spec_.category = c;
  spec_.numInputs = defaultInputsFor(c);
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::traits(uint64_t traitMask) {
  spec_.traits = traitMask;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::dtypes(uint32_t dtypeMask) {
  spec_.dtypes = dtypeMask;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::inputs(int n) {
  spec_.numInputs = n;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::scalar(std::string name, int tArgIndex, double defaultValue) {
  return scalar(std::move(name), tArgIndex, defaultValue, false);
}

KernelSpecBuilder& KernelSpecBuilder::scalar(std::string name, int tArgIndex, double defaultValue,
                                            bool required) {
  ScalarParamSpec s;
  s.name = std::move(name);
  s.tArgIndex = tArgIndex;
  s.defaultValue = defaultValue;
  s.required = required;
  spec_.scalars.push_back(std::move(s));
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::body(const std::function<Expr(ExprGraph&)>& build) {
  spec_.body = ExprGraph();
  Expr root = build(spec_.body);
  spec_.body.setRoot(root);
  spec_.hasBody = true;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::reduction(const std::function<Expr(ExprGraph&)>& init,
                                                const std::function<Expr(ExprGraph&)>& combine,
                                                const std::function<Expr(ExprGraph&)>& finalize) {
  spec_.reduction = ReductionTripleSpec();
  spec_.reduction.init.setRoot(init(spec_.reduction.init));
  spec_.reduction.combine.setRoot(combine(spec_.reduction.combine));
  spec_.reduction.finalize.setRoot(finalize(spec_.reduction.finalize));
  spec_.reduction.present = true;
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::handWritten(std::string engine) {
  spec_.handWrittenOverride.push_back(std::move(engine));
  return *this;
}

KernelSpecBuilder& KernelSpecBuilder::notes(std::string text) {
  spec_.notes = std::move(text);
  return *this;
}

bool KernelSpecBuilder::registerSpec(std::string* error) {
  return KernelSpecRegistry::getInstance().add(spec_, error);
}

KernelSpec KernelSpecBuilder::build() const { return spec_; }

}  // namespace kernelspec
}  // namespace sd
