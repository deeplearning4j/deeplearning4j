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

#include <array/DataTypeUtils.h>
#include <execution/ErrorReference.h>
#include <execution/LaunchContext.h>
#include <graph/Context.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/dispatch/EagerDispatch.h>
#include <graph/kernelspec/KernelDTypeBits.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/KernelSpecSideLoader.h>
#include <graph/kernelspec/KernelTuningRegistry.h>
#include <graph/kernelspec/LossReductionContract.h>
#include <graph/kernelspec/NormContract.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/RowGraph.h>
#include <graph/kernelspec/ScanContract.h>
#include <graph/reference/ReferenceLaneHarness.h>
#include <helpers/SimpleJson.h>
#include <ops/declarable/OpRegistrationEpoch.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/SideLoadedDeclarableOp.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {
namespace {

using json::JsonKind;
using json::JsonValue;

// ---------------------------------------------------------------------------
// Global side-loader state & process-lifetime arenas
// ---------------------------------------------------------------------------

struct ActiveBundleMeta {
  std::string bundleId;
  std::string sourceHint;
  std::string canonicalDigest;
  std::vector<std::string> opNames;
  std::vector<LongType> overriddenHashes;
  std::vector<std::pair<int, int>> overriddenLegacy;
  size_t newOps = 0;
  size_t overriddenOps = 0;
  size_t tuningCount = 0;
};

struct SideLoaderState {
  mutable std::mutex mutex;
  std::atomic<uint64_t> generation{0};
  std::atomic<size_t> activeOverrideCount{0};
  uint64_t nextSpecSeq = 1;

  // Append-only arenas for pointer stability (const RowGraph*, opLabel const char*,
  // SideLoadedDeclarableOp*, authored NormProgram / LossElementProgram).
  std::deque<RowGraph> rowGraphArena;
  std::deque<std::string> stringArena;
  std::deque<NormProgram> normProgramArena;
  std::deque<LossElementProgram> lossProgramArena;

  // Keyed by KernelSpec::sourceAuthority ("sideload:<bundleId>#<seq>") -> arena pointer.
  // Guarded by its own mutex so resolveSideLoadedNormProgram / resolveSideLoadedLossElementProgram
  // can be called during KernelSpec::validate() while `mutex` is held (no self-deadlock).
  mutable std::mutex authoredMutex;
  std::unordered_map<std::string, const NormProgram*> authoredNormByAuthority;
  std::unordered_map<std::string, const LossElementProgram*> authoredLossByAuthority;

  // Active override lookup sets (rebuilt on load/unload/reset).
  std::unordered_set<LongType> activeOverriddenHashes;
  std::set<std::pair<int, int>> activeOverriddenLegacy;
  // Names of DeclarableOps created by the side-loader itself (so unloading & reloading a custom
  // op is allowed without requiring "override", while genuine in-tree ops remain protected).
  std::unordered_set<std::string> createdSideLoadedOpNames;
  std::vector<ActiveBundleMeta> activeBundles;
  std::string combinedDigest;

  const char* internString(std::string s) {
    stringArena.push_back(std::move(s));
    return stringArena.back().c_str();
  }

  void rebuildActiveSummariesLocked() {
    activeOverriddenHashes.clear();
    activeOverriddenLegacy.clear();
    for (const auto& b : activeBundles) {
      for (LongType h : b.overriddenHashes) activeOverriddenHashes.insert(h);
      for (const auto& leg : b.overriddenLegacy) activeOverriddenLegacy.insert(leg);
    }
    activeOverrideCount.store(activeOverriddenHashes.size() + activeOverriddenLegacy.size(),
                              std::memory_order_release);

    if (activeBundles.empty()) {
      combinedDigest.clear();
      return;
    }
    // Deterministic FNV-1a 128-bit (two 64-bit lanes) over active bundles' digests in load order.
    uint64_t h1 = 1469598103934665603ULL;
    uint64_t h2 = 1099511628211ULL ^ 0x9e3779b97f4a7c15ULL;
    auto mixStr = [&](const std::string& s) {
      for (unsigned char c : s) {
        h1 ^= c;
        h1 *= 1099511628211ULL;
        h2 ^= static_cast<uint64_t>(c) + 0x9e3779b97f4a7c15ULL + (h2 << 6) + (h2 >> 2);
      }
      h1 ^= 0xffULL;
      h1 *= 1099511628211ULL;
    };
    for (const auto& b : activeBundles) {
      mixStr(b.bundleId);
      mixStr(b.canonicalDigest);
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << h1 << std::setw(16) << h2;
    combinedDigest = oss.str();
  }
};

SideLoaderState& sideLoaderState() {
  static SideLoaderState state;
  return state;
}

std::string computeFnvHex(const std::string& text) {
  uint64_t h1 = 1469598103934665603ULL;
  uint64_t h2 = 0xcbf29ce484222325ULL ^ 0x517cc1b727220a95ULL;
  for (unsigned char c : text) {
    h1 ^= c;
    h1 *= 1099511628211ULL;
    h2 ^= c;
    h2 *= 1099511628211ULL;
    h2 = (h2 << 13) | (h2 >> 51);
  }
  std::ostringstream oss;
  oss << std::hex << std::setfill('0') << std::setw(16) << h1 << std::setw(16) << h2;
  return oss.str();
}

std::string toUpperAscii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return s;
}

std::string toLowerAscii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

bool getStringField(const JsonValue& obj, const std::string& key, std::string* out) {
  const JsonValue* v = obj.find(key);
  if (v == nullptr || !v->isString()) return false;
  *out = v->string;
  return true;
}

bool getIntField(const JsonValue& obj, const std::string& key, int64_t* out) {
  const JsonValue* v = obj.find(key);
  if (v == nullptr || !v->isNumber()) return false;
  *out = v->isInteger ? v->integer : static_cast<int64_t>(v->number);
  return true;
}

bool getDoubleField(const JsonValue& obj, const std::string& key, double* out) {
  const JsonValue* v = obj.find(key);
  if (v == nullptr || !v->isNumber()) return false;
  *out = v->number;
  return true;
}

bool getBoolField(const JsonValue& obj, const std::string& key, bool* out) {
  const JsonValue* v = obj.find(key);
  if (v == nullptr || !v->isBool()) return false;
  *out = v->boolean;
  return true;
}

// ---------------------------------------------------------------------------
// Enum parsers
// ---------------------------------------------------------------------------

bool parseDataTypeName(const std::string& raw, DataType* out) {
  const std::string u = toUpperAscii(raw);
  if (u == "F32" || u == "FLOAT" || u == "FLOAT32") { *out = DataType::FLOAT32; return true; }
  if (u == "F16" || u == "HALF" || u == "FLOAT16") { *out = DataType::HALF; return true; }
  if (u == "BF16" || u == "BFLOAT16") { *out = DataType::BFLOAT16; return true; }
  if (u == "F64" || u == "DOUBLE" || u == "FLOAT64") { *out = DataType::DOUBLE; return true; }
  if (u == "I8" || u == "INT8") { *out = DataType::INT8; return true; }
  if (u == "U8" || u == "UINT8") { *out = DataType::UINT8; return true; }
  if (u == "I16" || u == "INT16") { *out = DataType::INT16; return true; }
  if (u == "U16" || u == "UINT16") { *out = DataType::UINT16; return true; }
  if (u == "I32" || u == "INT32") { *out = DataType::INT32; return true; }
  if (u == "U32" || u == "UINT32") { *out = DataType::UINT32; return true; }
  if (u == "I64" || u == "INT64") { *out = DataType::INT64; return true; }
  if (u == "U64" || u == "UINT64") { *out = DataType::UINT64; return true; }
  if (u == "BOOL" || u == "BOOLEAN") { *out = DataType::BOOL; return true; }
  if (u == "FP8" || u == "FLOAT8" || u == "FP8_E4M3") { *out = DataType::FLOAT8; return true; }
  if (u == "FP8_E5M2" || u == "FLOAT8_E5M2") { *out = DataType::FLOAT8_E5M2; return true; }
  if (u == "UNKNOWN" || u == "INHERIT") { *out = DataType::UNKNOWN; return true; }
  return false;
}

bool parseDTypeMaskToken(const std::string& raw, uint32_t* out) {
  const std::string u = toUpperAscii(raw);
  if (u == "F32" || u == "FLOAT" || u == "FLOAT32") { *out = KDT_F32; return true; }
  if (u == "F16" || u == "HALF" || u == "FLOAT16") { *out = KDT_F16; return true; }
  if (u == "BF16" || u == "BFLOAT16") { *out = KDT_BF16; return true; }
  if (u == "F64" || u == "DOUBLE" || u == "FLOAT64") { *out = KDT_F64; return true; }
  if (u == "I32" || u == "INT32") { *out = KDT_I32; return true; }
  if (u == "I64" || u == "INT64") { *out = KDT_I64; return true; }
  if (u == "BOOL" || u == "BOOLEAN") { *out = KDT_BOOL; return true; }
  if (u == "I8" || u == "INT8") { *out = KDT_I8; return true; }
  if (u == "I16" || u == "INT16") { *out = KDT_I16; return true; }
  if (u == "U8" || u == "UINT8") { *out = KDT_U8; return true; }
  if (u == "U16" || u == "UINT16") { *out = KDT_U16; return true; }
  if (u == "U32" || u == "UINT32") { *out = KDT_U32; return true; }
  if (u == "U64" || u == "UINT64") { *out = KDT_U64; return true; }
  if (u == "FP8" || u == "FLOAT8" || u == "FP8_E4M3" || u == "F8") { *out = KDT_F8; return true; }
  if (u == "FP8_E5M2" || u == "FLOAT8_E5M2" || u == "F8_E5M2") { *out = KDT_F8_E5M2; return true; }
  if (u == "ALL_FLOATS" || u == "FLOATS") { *out = KDT_F32 | KDT_F16 | KDT_BF16 | KDT_F64; return true; }
  if (u == "ALL_INTS" || u == "INTS") {
    *out = KDT_I8 | KDT_I16 | KDT_I32 | KDT_I64 | KDT_U8 | KDT_U16 | KDT_U32 | KDT_U64;
    return true;
  }
  if (u == "ALL_NUMERIC" || u == "NUMERIC") {
    *out = KDT_F32 | KDT_F16 | KDT_BF16 | KDT_F64 | KDT_I8 | KDT_I16 | KDT_I32 | KDT_I64 |
           KDT_U8 | KDT_U16 | KDT_U32 | KDT_U64;
    return true;
  }
  return false;
}

bool parseDTypeMaskValue(const JsonValue& v, uint32_t* out, std::string* error) {
  uint32_t mask = 0;
  if (v.isArray()) {
    for (const auto& elem : v.array) {
      if (!elem.isString()) {
        if (error) *error = "dtype mask array elements must be strings";
        return false;
      }
      uint32_t bit = 0;
      if (!parseDTypeMaskToken(elem.string, &bit)) {
        if (error) *error = "unknown dtype '" + elem.string + "'";
        return false;
      }
      mask |= bit;
    }
    *out = mask;
    return true;
  }
  if (v.isString()) {
    std::stringstream ss(v.string);
    std::string tok;
    while (std::getline(ss, tok, '|')) {
      while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.front()))) tok.erase(tok.begin());
      while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) tok.pop_back();
      if (tok.empty()) continue;
      uint32_t bit = 0;
      if (!parseDTypeMaskToken(tok, &bit)) {
        if (error) *error = "unknown dtype '" + tok + "'";
        return false;
      }
      mask |= bit;
    }
    *out = mask;
    return true;
  }
  if (error) *error = "dtype mask must be a string or array of strings";
  return false;
}

bool parseKernelCategoryName(const std::string& raw, KernelCategory* out) {
  const std::string u = toUpperAscii(raw);
  for (int i = 0; i < kKernelCategoryCount - 1; ++i) {
    const auto cat = static_cast<KernelCategory>(i);
    if (u == toUpperAscii(kernelCategoryName(cat))) {
      *out = cat;
      return true;
    }
  }
  return false;
}

bool parseExprOpName(const std::string& raw, ExprOp* out) {
  static const std::unordered_map<std::string, ExprOp> table = [] {
    std::unordered_map<std::string, ExprOp> m;
    for (int i = 0; i <= static_cast<int>(ExprOp::HIGH_WORD_64); ++i) {
      const auto op = static_cast<ExprOp>(i);
      const char* nm = exprOpName(op);
      if (nm != nullptr && nm[0] != '?') {
        m[toLowerAscii(nm)] = op;
      }
    }
    // Enumerator aliases for comparison and common spellings.
    m["cmp_lt"] = ExprOp::CMP_LT;
    m["cmp_le"] = ExprOp::CMP_LE;
    m["cmp_gt"] = ExprOp::CMP_GT;
    m["cmp_ge"] = ExprOp::CMP_GE;
    m["cmp_eq"] = ExprOp::CMP_EQ;
    m["cmp_ne"] = ExprOp::CMP_NE;
    m["const_f"] = ExprOp::CONST_F;
    m["scalar_param"] = ExprOp::SCALAR_PARAM;
    return m;
  }();
  auto it = table.find(toLowerAscii(raw));
  if (it == table.end()) return false;
  *out = it->second;
  return true;
}

bool parseReduceMonoidName(const std::string& raw, ReduceMonoid* out) {
  const std::string u = toUpperAscii(raw);
  if (u == "SUM") { *out = ReduceMonoid::SUM; return true; }
  if (u == "PROD" || u == "PRODUCT") { *out = ReduceMonoid::PROD; return true; }
  if (u == "MAX") { *out = ReduceMonoid::MAX; return true; }
  if (u == "MIN") { *out = ReduceMonoid::MIN; return true; }
  if (u == "ARGMAX") { *out = ReduceMonoid::ARGMAX; return true; }
  if (u == "ARGMIN") { *out = ReduceMonoid::ARGMIN; return true; }
  if (u == "MOMENTS") { *out = ReduceMonoid::MOMENTS; return true; }
  if (u == "FIRST_MATCH") { *out = ReduceMonoid::FIRST_MATCH; return true; }
  if (u == "LAST_MATCH") { *out = ReduceMonoid::LAST_MATCH; return true; }
  if (u == "ONLINE_SOFTMAX") { *out = ReduceMonoid::ONLINE_SOFTMAX; return true; }
  return false;
}

bool parseReduceAxesArgName(const std::string& raw, ReduceAxesArg* out) {
  const std::string u = toUpperAscii(raw);
  if (u == "INPUT_THEN_IARGS") { *out = ReduceAxesArg::INPUT_THEN_IARGS; return true; }
  if (u == "IARGS_THEN_INPUT") { *out = ReduceAxesArg::IARGS_THEN_INPUT; return true; }
  if (u == "LAST_AXIS") { *out = ReduceAxesArg::LAST_AXIS; return true; }
  if (u == "ALL_AXES" || u == "NONE" || u == "ALL") { *out = ReduceAxesArg::ALL_AXES; return true; }
  return false;
}

bool parseReduceKeepDimsArgName(const std::string& raw, ReduceKeepDimsArg* out) {
  const std::string u = toUpperAscii(raw);
  if (u == "BARG_THEN_TARG") { *out = ReduceKeepDimsArg::BARG_THEN_TARG; return true; }
  if (u == "TARG") { *out = ReduceKeepDimsArg::TARG; return true; }
  if (u == "BARG" || u == "BARG_ONLY") { *out = ReduceKeepDimsArg::BARG; return true; }
  if (u == "IARG_DEFAULT_TRUE") { *out = ReduceKeepDimsArg::IARG_DEFAULT_TRUE; return true; }
  return false;
}

bool parseReduceExpansionName(const std::string& raw, ReduceExpansion* out) {
  const std::string u = toUpperAscii(raw);
  for (int i = 0; i <= static_cast<int>(ReduceExpansion::LAST_MATCH); ++i) {
    const auto e = static_cast<ReduceExpansion>(i);
    const char* nm = reduceExpansionName(e);
    if (nm != nullptr && u == toUpperAscii(nm)) {
      *out = e;
      return true;
    }
  }
  return false;
}

bool parseNormExpansionName(const std::string& raw, NormExpansion* out) {
  const std::string u = toUpperAscii(raw);
  if (u == "NONE") { *out = NormExpansion::NONE; return true; }
  for (int i = 0; i < 64; ++i) {
    const auto e = static_cast<NormExpansion>(i);
    const char* nm = normExpansionName(e);
    if (nm != nullptr && nm[0] != '?' && u == toUpperAscii(nm)) {
      *out = e;
      return true;
    }
  }
  return false;
}

bool parseScanMonoidName(const std::string& raw, ScanMonoid* out) {
  const std::string u = toUpperAscii(raw);
  if (u == "ADD" || u == "SUM") { *out = ScanMonoid::ADD; return true; }
  if (u == "MUL" || u == "PROD") { *out = ScanMonoid::MUL; return true; }
  if (u == "AFFINE") { *out = ScanMonoid::AFFINE; return true; }
  return false;
}

bool parseKernelComputeTypeName(const std::string& raw, KernelComputeType* out) {
  const std::string u = toUpperAscii(raw);
  for (int i = 0; i < 16; ++i) {
    const auto ct = static_cast<KernelComputeType>(i);
    const char* nm = kernelComputeTypeName(ct);
    if (nm != nullptr && nm[0] != '?' && u == toUpperAscii(nm)) {
      *out = ct;
      return true;
    }
  }
  return false;
}

bool parseKernelOutputRuleName(const std::string& raw, KernelOutputRule* out) {
  const std::string u = toUpperAscii(raw);
  if (u == "SAME_AS_INPUT0") { *out = KernelOutputRule::SAME_AS_INPUT0; return true; }
  if (u == "ANY_IN_MASK") { *out = KernelOutputRule::ANY_IN_MASK; return true; }
  return false;
}

bool parseKernelOperandAlignmentName(const std::string& raw, KernelOperandAlignment* out) {
  const std::string u = toUpperAscii(raw);
  for (int i = 0; i < 16; ++i) {
    const auto a = static_cast<KernelOperandAlignment>(i);
    const char* nm = kernelOperandAlignmentName(a);
    if (nm != nullptr && nm[0] != '?' && u == toUpperAscii(nm)) {
      *out = a;
      return true;
    }
  }
  return false;
}

bool parseOpTraitToken(const std::string& raw, uint64_t* out) {
  std::string u = toUpperAscii(raw);
  if (u.rfind("OP_TRAIT_", 0) == 0) u = u.substr(9);
  static const std::unordered_map<std::string, uint64_t> map = {
      {"NONE", ops::OP_TRAIT_NONE},
      {"UNARY_ELEMENTWISE", ops::OP_TRAIT_UNARY_ELEMENTWISE},
      {"BINARY_ELEMENTWISE", ops::OP_TRAIT_BINARY_ELEMENTWISE},
      {"TERNARY_ELEMENTWISE", ops::OP_TRAIT_TERNARY_ELEMENTWISE},
      {"REDUCTION", ops::OP_TRAIT_REDUCTION},
      {"NORMALIZATION", ops::OP_TRAIT_NORMALIZATION},
      {"MATMUL", ops::OP_TRAIT_MATMUL},
      {"FULLY_WRITING", ops::OP_TRAIT_FULLY_WRITING},
      {"VIEW_PRODUCING", ops::OP_TRAIT_VIEW_PRODUCING},
      {"VALUE_DEPENDENT_SHAPE", ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE},
      {"DATA_DEPENDENT", ops::OP_TRAIT_DATA_DEPENDENT},
      {"SHAPE_ONLY_OUTPUT", ops::OP_TRAIT_SHAPE_ONLY_OUTPUT},
      {"ACTIVATION", ops::OP_TRAIT_ACTIVATION},
      {"COMPARISON", ops::OP_TRAIT_COMPARISON},
      {"LOGICAL", ops::OP_TRAIT_LOGICAL},
      {"IDENTITY", ops::OP_TRAIT_IDENTITY},
      {"DATA_MOVEMENT", ops::OP_TRAIT_DATA_MOVEMENT},
      {"CONSTANT_GENERATION", ops::OP_TRAIT_CONSTANT_GENERATION},
      {"ATTENTION", ops::OP_TRAIT_ATTENTION},
      {"CAST", ops::OP_TRAIT_CAST},
      {"BACKWARD", ops::OP_TRAIT_BACKWARD},
      {"OFFSET_READ", ops::OP_TRAIT_OFFSET_READ},
      {"SAME_SHAPE_OPERANDS", ops::OP_TRAIT_SAME_SHAPE_OPERANDS},
      {"SCALAR_OR_SAME_SHAPE_OPERANDS", ops::OP_TRAIT_SCALAR_OR_SAME_SHAPE_OPERANDS},
      {"FIRST_ELEMENT_OPERANDS", ops::OP_TRAIT_FIRST_ELEMENT_OPERANDS},
      {"STAGED_FLOAT_OUTPUT", ops::OP_TRAIT_STAGED_FLOAT_OUTPUT},
      {"SPECTRAL", ops::OP_TRAIT_SPECTRAL},
      {"STRUCTURAL_MOVE", ops::OP_TRAIT_STRUCTURAL_MOVE},
      {"BITWISE_EXACT", ops::OP_TRAIT_BITWISE_EXACT},
  };
  auto it = map.find(u);
  if (it == map.end()) return false;
  *out = it->second;
  return true;
}

template <typename Enum, typename NameFn>
bool parseNamedEnum(const std::string& raw, NameFn nameFn, int maxOrd, Enum* out) {
  const std::string u = toUpperAscii(raw);
  for (int i = 0; i <= maxOrd; ++i) {
    const auto val = static_cast<Enum>(i);
    const char* nm = nameFn(val);
    if (nm == nullptr || nm[0] == '?') break;
    if (u == toUpperAscii(nm)) {
      *out = val;
      return true;
    }
  }
  return false;
}

bool parseShapeRuleName(const std::string& raw, ops::SideLoadedShapeRule* out) {
  const std::string u = toUpperAscii(raw);
  if (u == "AUTO") { *out = ops::SideLoadedShapeRule::AUTO; return true; }
  if (u == "SAME_AS_INPUT0") { *out = ops::SideLoadedShapeRule::SAME_AS_INPUT0; return true; }
  if (u == "BROADCAST_INPUTS" || u == "BROADCAST") { *out = ops::SideLoadedShapeRule::BROADCAST_INPUTS; return true; }
  if (u == "REDUCE") { *out = ops::SideLoadedShapeRule::REDUCE; return true; }
  if (u == "ROW_GRAPH_PROPAGATE" || u == "ROW_GRAPH") {
    *out = ops::SideLoadedShapeRule::ROW_GRAPH_PROPAGATE;
    return true;
  }
  if (u == "LAST_AXIS_HALVES") { *out = ops::SideLoadedShapeRule::LAST_AXIS_HALVES; return true; }
  if (u == "LOSS_REDUCTION") { *out = ops::SideLoadedShapeRule::LOSS_REDUCTION; return true; }
  if (u == "MULTI_OUTPUT_LIKE_INPUTS") { *out = ops::SideLoadedShapeRule::MULTI_OUTPUT_LIKE_INPUTS; return true; }
  if (u == "MATMUL") { *out = ops::SideLoadedShapeRule::MATMUL; return true; }
  if (u == "LAST_AXIS_SCALE") { *out = ops::SideLoadedShapeRule::LAST_AXIS_SCALE; return true; }
  return false;
}

bool parseLegacyFamilyValue(const JsonValue& v, int* out) {
  if (v.isNumber()) {
    *out = static_cast<int>(v.isInteger ? v.integer : static_cast<int64_t>(v.number));
    return true;
  }
  if (!v.isString()) return false;
  const std::string u = toUpperAscii(v.string);
  if (u == "TRANSFORM_SAME" || u == "LEGACY_TRANSFORM_SAME") { *out = graph::LEGACY_TRANSFORM_SAME; return true; }
  if (u == "TRANSFORM_FLOAT" || u == "LEGACY_TRANSFORM_FLOAT") { *out = graph::LEGACY_TRANSFORM_FLOAT; return true; }
  if (u == "TRANSFORM_STRICT" || u == "LEGACY_TRANSFORM_STRICT") { *out = graph::LEGACY_TRANSFORM_STRICT; return true; }
  if (u == "TRANSFORM_BOOL" || u == "LEGACY_TRANSFORM_BOOL") { *out = graph::LEGACY_TRANSFORM_BOOL; return true; }
  if (u == "TRANSFORM_ANY" || u == "LEGACY_TRANSFORM_ANY") { *out = graph::LEGACY_TRANSFORM_ANY; return true; }
  if (u == "SCALAR" || u == "LEGACY_SCALAR") { *out = graph::LEGACY_SCALAR; return true; }
  if (u == "SCALAR_BOOL" || u == "LEGACY_SCALAR_BOOL") { *out = graph::LEGACY_SCALAR_BOOL; return true; }
  if (u == "PAIRWISE" || u == "LEGACY_PAIRWISE" || u == "LEGACY_PAIRWISE_TRANSFORM") {
    *out = graph::LEGACY_PAIRWISE_TRANSFORM;
    return true;
  }
  if (u == "PAIRWISE_BOOL" || u == "LEGACY_PAIRWISE_BOOL") { *out = graph::LEGACY_PAIRWISE_BOOL; return true; }
  if (u == "BROADCAST" || u == "LEGACY_BROADCAST") { *out = graph::LEGACY_BROADCAST; return true; }
  if (u == "BROADCAST_BOOL" || u == "LEGACY_BROADCAST_BOOL") { *out = graph::LEGACY_BROADCAST_BOOL; return true; }
  if (u == "REDUCE_SAME" || u == "LEGACY_REDUCE_SAME") { *out = graph::LEGACY_REDUCE_SAME; return true; }
  if (u == "REDUCE_FLOAT" || u == "LEGACY_REDUCE_FLOAT") { *out = graph::LEGACY_REDUCE_FLOAT; return true; }
  if (u == "REDUCE_BOOL" || u == "LEGACY_REDUCE_BOOL") { *out = graph::LEGACY_REDUCE_BOOL; return true; }
  if (u == "REDUCE_LONG" || u == "LEGACY_REDUCE_LONG") { *out = graph::LEGACY_REDUCE_LONG; return true; }
  if (u == "REDUCE3" || u == "LEGACY_REDUCE3") { *out = graph::LEGACY_REDUCE3; return true; }
  if (u == "INDEX_REDUCE" || u == "LEGACY_INDEX_REDUCE") { *out = graph::LEGACY_INDEX_REDUCE; return true; }
  if (u == "STATS" || u == "LEGACY_STATS" || u == "VARIANCE" || u == "LEGACY_VARIANCE") {
    *out = graph::LEGACY_STATS;
    return true;
  }
  if (u == "RANDOM" || u == "LEGACY_RANDOM") { *out = graph::LEGACY_RANDOM; return true; }
  return false;
}

// ---------------------------------------------------------------------------
// ExprGraph JSON translator
// ---------------------------------------------------------------------------

bool parseExprGraph(const JsonValue& val, ExprGraph* outGraph, std::string* error, const std::string& ctx);

bool parseExprNode(const JsonValue& nodeVal, ExprGraph& g,
                   const std::unordered_map<std::string, Expr>& env,
                   const std::map<std::string, JsonValue>* letDefs,
                   std::unordered_map<std::string, Expr>& resolvedLets,
                   std::unordered_set<std::string>& visitingLets,
                   Expr* outExpr, std::string* error, const std::string& ctx) {
  auto fail = [&](const std::string& msg) {
    if (error) *error = ctx + ": " + msg;
    return false;
  };
  if (nodeVal.isNumber()) {
    *outExpr = g.c(nodeVal.number);
    return true;
  }
  if (!nodeVal.isObject()) return fail("expression node must be a JSON object or number");

  Expr expr;
  bool produced = false;

  if (const JsonValue* refVal = nodeVal.find("ref")) {
    if (!refVal->isString()) return fail("'ref' must be a string");
    const std::string& name = refVal->string;
    auto it = env.find(name);
    if (it != env.end()) {
      *outExpr = it->second;
      return true;
    }
    auto rit = resolvedLets.find(name);
    if (rit != resolvedLets.end()) {
      *outExpr = rit->second;
      return true;
    }
    if (letDefs != nullptr) {
      auto dit = letDefs->find(name);
      if (dit != letDefs->end()) {
        if (visitingLets.count(name) > 0) return fail("cyclic 'let' reference '" + name + "'");
        visitingLets.insert(name);
        Expr bound;
        if (!parseExprNode(dit->second, g, env, letDefs, resolvedLets, visitingLets, &bound, error,
                           ctx + ".let." + name)) {
          return false;
        }
        visitingLets.erase(name);
        resolvedLets[name] = bound;
        *outExpr = bound;
        return true;
      }
    }
    return fail("unresolved 'ref' '" + name + "'");
  }

  auto parseChild = [&](const JsonValue& childVal, Expr* childOut, const std::string& childCtx) {
    return parseExprNode(childVal, g, env, letDefs, resolvedLets, visitingLets, childOut, error, childCtx);
  };

  if (const JsonValue* inVal = nodeVal.find("input")) {
    if (!inVal->isNumber()) return fail("'input' must be an integer ordinal");
    expr = g.input(static_cast<int32_t>(inVal->isInteger ? inVal->integer : static_cast<int64_t>(inVal->number)));
    produced = true;
  } else if (const JsonValue* scVal = nodeVal.find("scalar")) {
    if (!scVal->isNumber()) return fail("'scalar' must be an integer ordinal");
    expr = g.scalarParam(static_cast<int32_t>(scVal->isInteger ? scVal->integer : static_cast<int64_t>(scVal->number)));
    produced = true;
  } else if (const JsonValue* cVal = nodeVal.find("const")) {
    if (!cVal->isNumber()) return fail("'const' must be a number");
    expr = g.c(cVal->number);
    bool flag = false;
    if (getBoolField(nodeVal, "positionCarrierConst", &flag) && flag) g.markPositionCarrierConst(expr);
    if (getBoolField(nodeVal, "computeCastConst", &flag) && flag) g.markComputeCastConst(expr);
    produced = true;
  } else if (const JsonValue* pwVal = nodeVal.find("positionWord")) {
    if (!pwVal->isNumber()) return fail("'positionWord' must be 0 or 1");
    expr = g.positionWord(static_cast<int32_t>(pwVal->isInteger ? pwVal->integer : static_cast<int64_t>(pwVal->number)));
    produced = true;
  } else if (const JsonValue* ocVal = nodeVal.find("outputCoord")) {
    if (!ocVal->isNumber()) return fail("'outputCoord' must be an axis integer");
    expr = g.outputCoord(static_cast<int32_t>(ocVal->isInteger ? ocVal->integer : static_cast<int64_t>(ocVal->number)));
    produced = true;
  } else if (const JsonValue* oeVal = nodeVal.find("outputExtent")) {
    if (!oeVal->isNumber()) return fail("'outputExtent' must be an axis integer");
    expr = g.outputExtent(static_cast<int32_t>(oeVal->isInteger ? oeVal->integer : static_cast<int64_t>(oeVal->number)));
    produced = true;
  } else if (nodeVal.find("reducePosition") != nullptr) {
    expr = g.reducePosition();
    produced = true;
  } else if (const JsonValue* lcVal = nodeVal.find("loopCarried")) {
    if (!lcVal->isNumber()) return fail("'loopCarried' must be an integer slot");
    bool isBool = false;
    getBoolField(nodeVal, "isBoolean", &isBool);
    expr = g.loopCarried(static_cast<int32_t>(lcVal->isInteger ? lcVal->integer : static_cast<int64_t>(lcVal->number)),
                         isBool);
    produced = true;
  } else if (const JsonValue* isVal = nodeVal.find("inputShifted")) {
    if (!isVal->isObject()) return fail("'inputShifted' must be an object {input, offset}");
    int64_t inp = 0, off = 0;
    if (!getIntField(*isVal, "input", &inp) || !getIntField(*isVal, "offset", &off))
      return fail("'inputShifted' requires integer 'input' and 'offset'");
    expr = g.inputShifted(static_cast<int32_t>(inp), static_cast<int32_t>(off));
    produced = true;
  } else if (const JsonValue* ieVal = nodeVal.find("inputExtent")) {
    if (!ieVal->isObject()) return fail("'inputExtent' must be an object {input, axis|selector}");
    int64_t inp = 0, ax = 0;
    if (!getIntField(*ieVal, "input", &inp)) return fail("'inputExtent' requires integer 'input'");
    std::string sel;
    if (getStringField(*ieVal, "selector", &sel)) {
      const std::string u = toUpperAscii(sel);
      if (u == "NUMEL") expr = g.inputNumel(static_cast<int32_t>(inp));
      else if (u == "RANK") expr = g.inputRank(static_cast<int32_t>(inp));
      else return fail("unknown inputExtent selector '" + sel + "'");
    } else if (getIntField(*ieVal, "axis", &ax)) {
      expr = g.inputExtent(static_cast<int32_t>(inp), static_cast<int32_t>(ax));
    } else {
      return fail("'inputExtent' requires 'axis' or 'selector'");
    }
    produced = true;
  } else if (const JsonValue* apVal = nodeVal.find("argParam")) {
    if (!apVal->isObject()) return fail("'argParam' must be an object {source, index}");
    std::string srcStr;
    int64_t idx = 0;
    if (!getStringField(*apVal, "source", &srcStr) || !getIntField(*apVal, "index", &idx))
      return fail("'argParam' requires 'source' and 'index'");
    const std::string u = toUpperAscii(srcStr);
    ExprArgSource src = ExprArgSource::IARG;
    if (u == "IARG") src = ExprArgSource::IARG;
    else if (u == "BARG") src = ExprArgSource::BARG;
    else if (u == "SLICE_WINDOW_BEGIN") src = ExprArgSource::SLICE_WINDOW_BEGIN;
    else if (u == "SLICE_WINDOW_STRIDE") src = ExprArgSource::SLICE_WINDOW_STRIDE;
    else if (u == "SLICE_WINDOW_COUNT") src = ExprArgSource::SLICE_WINDOW_COUNT;
    else return fail("unknown argParam source '" + srcStr + "'");
    expr = g.argParam(src, static_cast<int32_t>(idx));
    produced = true;
  } else if (const JsonValue* opVal = nodeVal.find("op")) {
    if (!opVal->isString()) return fail("'op' must be a string");
    ExprOp op;
    if (!parseExprOpName(opVal->string, &op)) return fail("unknown ExprOp '" + opVal->string + "'");

    if (op == ExprOp::CONVERT) {
      std::string toStr;
      DataType toDt = DataType::UNKNOWN;
      if (!getStringField(nodeVal, "to", &toStr) || !parseDataTypeName(toStr, &toDt) || toDt == DataType::UNKNOWN)
        return fail("CONVERT requires valid 'to' dtype");
      const JsonValue* args = nodeVal.find("args");
      if (args == nullptr || !args->isArray() || args->array.size() != 1)
        return fail("CONVERT requires 'args' array of length 1");
      Expr a;
      if (!parseChild(args->array[0], &a, ctx + ".args[0]")) return false;
      expr = g.convert(a, toDt);
      produced = true;
    } else if (op == ExprOp::INPUT_LAST_AXIS_AT) {
      int64_t inp = 0;
      const JsonValue* coordVal = nodeVal.find("coord");
      if (!getIntField(nodeVal, "input", &inp) || coordVal == nullptr)
        return fail("INPUT_LAST_AXIS_AT requires integer 'input' and expression 'coord'");
      Expr coord;
      if (!parseChild(*coordVal, &coord, ctx + ".coord")) return false;
      expr = g.inputLastAxisAt(static_cast<int32_t>(inp), coord);
      produced = true;
    } else if (op == ExprOp::INPUT_GATHER) {
      int64_t inp = 0;
      const JsonValue* coordsVal = nodeVal.find("coords");
      if (!getIntField(nodeVal, "input", &inp) || coordsVal == nullptr || !coordsVal->isArray())
        return fail("INPUT_GATHER requires integer 'input' and array 'coords'");
      std::vector<Expr> coords;
      coords.reserve(coordsVal->array.size());
      for (size_t i = 0; i < coordsVal->array.size(); ++i) {
        Expr c;
        if (!parseChild(coordsVal->array[i], &c, ctx + ".coords[" + std::to_string(i) + "]")) return false;
        coords.push_back(c);
      }
      expr = g.inputGather(static_cast<int32_t>(inp), coords);
      produced = true;
    } else if (op == ExprOp::BOUNDED_LOOP) {
      int64_t cap = 0;
      const JsonValue* initVal = nodeVal.find("initial");
      const JsonValue* bodyVal = nodeVal.find("body");
      if (!getIntField(nodeVal, "cap", &cap) || cap <= 0 || initVal == nullptr || !initVal->isArray() ||
          bodyVal == nullptr) {
        return fail("BOUNDED_LOOP requires positive 'cap', array 'initial', and ExprGraph 'body'");
      }
      std::vector<Expr> initExprs;
      initExprs.reserve(initVal->array.size());
      for (size_t i = 0; i < initVal->array.size(); ++i) {
        Expr ie;
        if (!parseChild(initVal->array[i], &ie, ctx + ".initial[" + std::to_string(i) + "]")) return false;
        initExprs.push_back(ie);
      }
      ExprGraph loopBody;
      if (!parseExprGraph(*bodyVal, &loopBody, error, ctx + ".body")) return false;
      expr = g.boundedLoop(cap, initExprs, std::move(loopBody));
      produced = true;
    } else if (op == ExprOp::LOOP_RESULT) {
      int64_t slot = 0;
      const JsonValue* loopVal = nodeVal.find("loop");
      if (!getIntField(nodeVal, "slot", &slot) || loopVal == nullptr)
        return fail("LOOP_RESULT requires 'loop' expression and integer 'slot'");
      Expr loopExpr;
      if (!parseChild(*loopVal, &loopExpr, ctx + ".loop")) return false;
      expr = g.loopResult(loopExpr, static_cast<int32_t>(slot));
      produced = true;
    } else {
      const int arity = exprOpArity(op);
      const JsonValue* args = nodeVal.find("args");
      if (args == nullptr || !args->isArray() || static_cast<int>(args->array.size()) != arity) {
        return fail(std::string("op '") + opVal->string + "' requires 'args' array of length " + std::to_string(arity));
      }
      if (arity == 1) {
        Expr a;
        if (!parseChild(args->array[0], &a, ctx + ".args[0]")) return false;
        expr = g.unary(op, a);
        produced = true;
      } else if (arity == 2) {
        Expr a, b;
        if (!parseChild(args->array[0], &a, ctx + ".args[0]") ||
            !parseChild(args->array[1], &b, ctx + ".args[1]"))
          return false;
        expr = g.binary(op, a, b);
        produced = true;
      } else if (arity == 3) {
        Expr a, b, c;
        if (!parseChild(args->array[0], &a, ctx + ".args[0]") ||
            !parseChild(args->array[1], &b, ctx + ".args[1]") ||
            !parseChild(args->array[2], &c, ctx + ".args[2]"))
          return false;
        expr = g.ternary(op, a, b, c);
        produced = true;
      } else {
        return fail("op '" + opVal->string + "' cannot be constructed with generic args");
      }
    }
  }

  if (!produced) return fail("unrecognized expression node (expected 'op', 'input', 'scalar', 'const', or 'ref')");

  // Optional per-node compute policy.
  DataType nodeCompute = DataType::UNKNOWN;
  bool noContract = false;
  bool hasPolicy = false;
  std::string ctStr;
  if (getStringField(nodeVal, "computeType", &ctStr)) {
    if (!parseDataTypeName(ctStr, &nodeCompute)) return fail("unknown node computeType '" + ctStr + "'");
    hasPolicy = true;
  }
  if (getBoolField(nodeVal, "noContraction", &noContract)) hasPolicy = true;
  if (hasPolicy) g.setNodePolicy(expr, nodeCompute, noContract);

  *outExpr = expr;
  return true;
}

bool parseExprGraph(const JsonValue& val, ExprGraph* outGraph, std::string* error, const std::string& ctx) {
  ExprGraph g;
  std::unordered_map<std::string, Expr> env;
  std::unordered_map<std::string, Expr> resolvedLets;
  std::unordered_set<std::string> visitingLets;

  const std::map<std::string, JsonValue>* letDefs = nullptr;
  const JsonValue* rootVal = &val;
  const JsonValue* extraOuts = nullptr;

  if (val.isObject() && (val.has("root") || val.has("let"))) {
    if (const JsonValue* letVal = val.find("let")) {
      if (!letVal->isObject()) {
        if (error) *error = ctx + ".let must be a JSON object";
        return false;
      }
      letDefs = &letVal->object;
    }
    rootVal = val.find("root");
    if (rootVal == nullptr) {
      if (error) *error = ctx + ": graph object missing 'root'";
      return false;
    }
    extraOuts = val.find("extraOutputs");
  }

  Expr root;
  if (!parseExprNode(*rootVal, g, env, letDefs, resolvedLets, visitingLets, &root, error, ctx + ".root")) {
    return false;
  }
  g.setRoot(root);

  if (extraOuts != nullptr) {
    if (!extraOuts->isArray()) {
      if (error) *error = ctx + ".extraOutputs must be an array";
      return false;
    }
    for (size_t i = 0; i < extraOuts->array.size(); ++i) {
      Expr eo;
      if (!parseExprNode(extraOuts->array[i], g, env, letDefs, resolvedLets, visitingLets, &eo, error,
                         ctx + ".extraOutputs[" + std::to_string(i) + "]")) {
        return false;
      }
      g.addOutput(eo);
    }
  }

  const std::string err = g.validate();
  if (!err.empty()) {
    if (error) *error = ctx + ": invalid ExprGraph: " + err;
    return false;
  }
  *outGraph = std::move(g);
  return true;
}

// ---------------------------------------------------------------------------
// NormProgram & LossElementProgram JSON translators
// ---------------------------------------------------------------------------

bool parseReducePass(const JsonValue& v, ReducePass* out, std::string* error, const std::string& ctx) {
  if (!v.isObject()) {
    if (error) *error = ctx + " must be a JSON object";
    return false;
  }
  ReducePass p;
  std::string monoidStr;
  if (!getStringField(v, "monoid", &monoidStr) || !parseReduceMonoidName(monoidStr, &p.monoid)) {
    if (error) *error = ctx + ": missing or unknown 'monoid'";
    return false;
  }
  if (!getDoubleField(v, "start", &p.start)) {
    p.start = reduceMonoidIsIndex(p.monoid) ? 0.0 : reduceMonoidIdentity(p.monoid);
  }
  if (const JsonValue* mapV = v.find("map")) {
    if (!parseExprGraph(*mapV, &p.map, error, ctx + ".map")) return false;
  }
  if (const JsonValue* finV = v.find("finalize")) {
    if (!parseExprGraph(*finV, &p.finalize, error, ctx + ".finalize")) return false;
  }
  getBoolField(v, "mapMaterialized", &p.mapMaterialized);
  getBoolField(v, "materializeMap", &p.mapMaterialized);
  if (const JsonValue* extrasV = v.find("extras")) {
    if (!extrasV->isArray()) {
      if (error) *error = ctx + ".extras must be an array";
      return false;
    }
    for (size_t i = 0; i < extrasV->array.size(); ++i) {
      const JsonValue& ev = extrasV->array[i];
      if (!ev.isObject()) {
        if (error) *error = ctx + ".extras[" + std::to_string(i) + "] must be an object";
        return false;
      }
      ReduceExtra ex;
      std::string em;
      if (!getStringField(ev, "monoid", &em) || !parseReduceMonoidName(em, &ex.monoid)) {
        if (error) *error = ctx + ".extras[" + std::to_string(i) + "]: missing or unknown 'monoid'";
        return false;
      }
      if (!getDoubleField(ev, "start", &ex.start)) {
        ex.start = reduceMonoidIsIndex(ex.monoid) ? 0.0 : reduceMonoidIdentity(ex.monoid);
      }
      if (const JsonValue* emap = ev.find("map")) {
        if (!parseExprGraph(*emap, &ex.map, error, ctx + ".extras[" + std::to_string(i) + "].map")) return false;
      }
      p.extras.push_back(std::move(ex));
    }
  }
  *out = std::move(p);
  return true;
}

bool parseNormProgram(const JsonValue& v, NormProgram* out, std::string* error, const std::string& ctx) {
  if (!v.isObject()) {
    if (error) *error = ctx + " must be a JSON object";
    return false;
  }
  NormProgram prog;
  int64_t streams = 1;
  if (getIntField(v, "streams", &streams)) prog.streams = static_cast<int>(streams);
  getBoolField(v, "windowed", &prog.windowed);
  if (const JsonValue* proV = v.find("prologue")) {
    if (!parseExprGraph(*proV, &prog.prologue, error, ctx + ".prologue")) return false;
  }
  const JsonValue* passesV = v.find("passes");
  if (passesV != nullptr) {
    if (!passesV->isArray()) {
      if (error) *error = ctx + ".passes must be an array";
      return false;
    }
    for (size_t i = 0; i < passesV->array.size(); ++i) {
      ReducePass rp;
      if (!parseReducePass(passesV->array[i], &rp, error, ctx + ".passes[" + std::to_string(i) + "]")) return false;
      prog.passes.push_back(std::move(rp));
    }
  }
  const JsonValue* epiV = v.find("epilogue");
  if (epiV == nullptr) {
    if (error) *error = ctx + ": missing 'epilogue' ExprGraph";
    return false;
  }
  if (!parseExprGraph(*epiV, &prog.epilogue, error, ctx + ".epilogue")) return false;

  if (const JsonValue* poV = v.find("paramOutputs")) {
    if (!poV->isArray()) {
      if (error) *error = ctx + ".paramOutputs must be an array";
      return false;
    }
    for (size_t i = 0; i < poV->array.size(); ++i) {
      const JsonValue& item = poV->array[i];
      if (!item.isObject()) {
        if (error) *error = ctx + ".paramOutputs[" + std::to_string(i) + "] must be an object";
        return false;
      }
      NormParamOutput npo;
      int64_t like = 0;
      if (getIntField(item, "like", &like)) npo.like = static_cast<int>(like);
      getBoolField(item, "direct", &npo.direct);
      getBoolField(item, "perSlice", &npo.perSlice);
      const JsonValue* termV = item.find("term");
      if (termV == nullptr) {
        if (error) *error = ctx + ".paramOutputs[" + std::to_string(i) + "] missing 'term'";
        return false;
      }
      if (!parseExprGraph(*termV, &npo.term, error, ctx + ".paramOutputs[" + std::to_string(i) + "].term"))
        return false;
      prog.paramOutputs.push_back(std::move(npo));
    }
  }
  *out = std::move(prog);
  return true;
}

bool parseLossElementProgram(const JsonValue& v, LossElementProgram* out, std::string* error, const std::string& ctx) {
  if (!v.isObject()) {
    if (error) *error = ctx + " must be a JSON object";
    return false;
  }
  LossElementProgram prog;
  const JsonValue* elemV = v.find("element");
  if (elemV == nullptr) {
    if (error) *error = ctx + ": missing 'element' ExprGraph";
    return false;
  }
  if (!parseExprGraph(*elemV, &prog.element, error, ctx + ".element")) return false;
  if (const JsonValue* dpV = v.find("dElementDPred")) {
    if (!parseExprGraph(*dpV, &prog.dElementDPred, error, ctx + ".dElementDPred")) return false;
  }
  if (const JsonValue* dlV = v.find("dElementDLabels")) {
    if (!parseExprGraph(*dlV, &prog.dElementDLabels, error, ctx + ".dElementDLabels")) return false;
    prog.hasExplicitDLabels = true;
  }
  *out = std::move(prog);
  return true;
}

// ---------------------------------------------------------------------------
// RowGraph JSON translator
// ---------------------------------------------------------------------------

bool parseRowValue(const JsonValue& v, RowValue* out, std::string* error, const std::string& ctx) {
  if (!v.isObject()) {
    if (error) *error = ctx + " must be a JSON object";
    return false;
  }
  RowValue rv;
  int64_t idx = 0;
  if (getIntField(v, "input", &idx)) {
    rv = RowValue::input(static_cast<int>(idx));
  } else if (getIntField(v, "node", &idx)) {
    rv = RowValue::node(static_cast<int>(idx));
  } else if (getIntField(v, "output", &idx)) {
    rv = RowValue::output(static_cast<int>(idx));
  } else {
    if (error) *error = ctx + ": RowValue must specify 'input', 'node', or 'output'";
    return false;
  }
  int64_t res = 0;
  if (getIntField(v, "result", &res)) rv.result = static_cast<int>(res);
  getBoolField(v, "liftRank", &rv.liftRank);
  getBoolField(v, "foldLeadingRank", &rv.foldLeadingRank);
  int64_t guardIdx = -1, altIdx = -1;
  if (getIntField(v, "guardArgIndex", &guardIdx)) {
    rv.guardArgIndex = static_cast<int>(guardIdx);
    getBoolField(v, "guardNegate", &rv.guardNegate);
    if (getIntField(v, "guardAltIndex", &altIdx)) rv.guardAltIndex = static_cast<int>(altIdx);
    std::string gs;
    if (getStringField(v, "guardSource", &gs)) {
      const std::string u = toUpperAscii(gs);
      if (u == "BARG") rv.guardSource = RowValue::GuardSource::BARG;
      else if (u == "IARG") rv.guardSource = RowValue::GuardSource::IARG;
      else if (u == "OUTPUT_INTEGRAL") rv.guardSource = RowValue::GuardSource::OUTPUT_INTEGRAL;
      else {
        if (error) *error = ctx + ": unknown guardSource '" + gs + "'";
        return false;
      }
    }
  }
  *out = rv;
  return true;
}

bool parseArgBinding(const JsonValue& v, bool isDoubleSlot, bool isBoolSlot, ArgBinding* out, std::string* error,
                     const std::string& ctx) {
  ArgBinding b;
  if (v.isNumber()) {
    b.kind = ArgBinding::Kind::LITERAL;
    if (isDoubleSlot) b.literalDouble = v.number;
    else b.literalInt = v.isInteger ? v.integer : static_cast<LongType>(v.number);
    *out = b;
    return true;
  }
  if (v.isBool()) {
    b.kind = ArgBinding::Kind::LITERAL;
    b.literalBool = v.boolean;
    b.literalInt = v.boolean ? 1 : 0;
    *out = b;
    return true;
  }
  if (!v.isObject()) {
    if (error) *error = ctx + " must be a literal or ArgBinding object";
    return false;
  }
  int64_t idx = 0;
  if (getIntField(v, "parentIArg", &idx)) {
    b.kind = ArgBinding::Kind::PARENT_IARG;
    b.parentIndex = static_cast<int>(idx);
    int64_t defI = 0;
    if (getIntField(v, "default", &defI)) b.defaultInt = defI;
    getBoolField(v, "negate", &b.negate);
    getBoolField(v, "boolToInt", &b.boolToInt);
  } else if (getIntField(v, "parentTArg", &idx)) {
    b.kind = ArgBinding::Kind::PARENT_TARG;
    b.parentIndex = static_cast<int>(idx);
    double defD = 1.0;
    if (getDoubleField(v, "default", &defD)) b.defaultDouble = defD;
    getBoolField(v, "negate", &b.negate);
  } else if (getIntField(v, "parentBArg", &idx)) {
    b.kind = ArgBinding::Kind::PARENT_BARG;
    b.parentIndex = static_cast<int>(idx);
    bool defB = false;
    if (getBoolField(v, "default", &defB)) b.defaultBool = defB;
    getBoolField(v, "negate", &b.negate);
    getBoolField(v, "boolToInt", &b.boolToInt);
    if (!isBoolSlot && !v.has("boolToInt")) b.boolToInt = true;
  } else if (const JsonValue* shV = v.find("shape")) {
    if (!shV->isObject()) {
      if (error) *error = ctx + ".shape must be an object";
      return false;
    }
    b.kind = ArgBinding::Kind::SHAPE;
    int64_t target = -1;
    if (getIntField(*shV, "input", &target)) b.shapeValueInput = static_cast<int>(target);
    if (getIntField(*shV, "node", &target)) b.shapeValueNode = static_cast<int>(target);
    if (getIntField(*shV, "output", &target)) b.shapeValueOutput = static_cast<int>(target);
    getBoolField(*shV, "allDims", &b.allDims);
    getBoolField(*shV, "leadingProduct", &b.leadingProduct);
    getBoolField(*shV, "trailingDim", &b.trailingDim);
    int64_t lo = 0, hi = 0;
    if (getIntField(*shV, "loAxis", &lo)) b.loAxis = static_cast<int>(lo);
    if (getIntField(*shV, "hiAxis", &hi)) b.hiAxis = static_cast<int>(hi);
  } else if (const JsonValue* dtV = v.find("dtype")) {
    if (!dtV->isObject()) {
      if (error) *error = ctx + ".dtype must be an object";
      return false;
    }
    b.kind = ArgBinding::Kind::DTYPE;
    if (const JsonValue* ins = dtV->find("inputs")) {
      if (ins->isArray()) {
        for (const auto& e : ins->array) {
          if (e.isNumber()) b.typeInputs.push_back(static_cast<int>(e.isInteger ? e.integer : static_cast<int64_t>(e.number)));
        }
      }
    }
    if (const JsonValue* outs = dtV->find("outputs")) {
      if (outs->isArray()) {
        for (const auto& e : outs->array) {
          if (e.isNumber()) b.typeOutputs.push_back(static_cast<int>(e.isInteger ? e.integer : static_cast<int64_t>(e.number)));
        }
      }
    }
    getBoolField(*dtV, "accumulator", &b.typeAccumulator);
    getBoolField(*dtV, "floatingJoin", &b.typeFloatingJoin);
  } else if (getIntField(v, "inputScalar", &idx)) {
    b = ArgBinding::inputScalar(static_cast<int>(idx));
  } else if (const JsonValue* axV = v.find("axisSet")) {
    b.kind = ArgBinding::Kind::AXIS_SET;
    std::string formStr;
    if (axV->isString()) {
      formStr = axV->string;
    } else if (axV->isObject()) {
      getStringField(*axV, "form", &formStr);
      int64_t shIn = 0, fa = 0, inp = -1;
      if (getIntField(*axV, "shapeInput", &shIn)) b.axisShapeInput = static_cast<int>(shIn);
      if (getIntField(*axV, "input", &inp)) {
        b.axisSource.kind = AxisSetSource::Kind::INPUT_VALUES;
        b.axisSource.input = static_cast<int>(inp);
      } else {
        b.axisSource.kind = AxisSetSource::Kind::IARGS;
        if (getIntField(*axV, "firstArg", &fa)) b.axisSource.firstArg = static_cast<int>(fa);
      }
      std::string we;
      if (getStringField(*axV, "whenEmpty", &we) && toUpperAscii(we) == "ALL_AXES") {
        b.axisSource.whenEmpty = AxisSetSource::WhenEmpty::ALL_AXES;
      }
      std::string ws;
      if (getStringField(*axV, "wholeArraySentinel", &ws) && toUpperAscii(ws) == "SOLE_INT_MAX") {
        b.axisSource.wholeArraySentinel = AxisSetSource::WholeArraySentinel::SOLE_INT_MAX;
      }
    } else {
      if (error) *error = ctx + ".axisSet must be a form name string or object";
      return false;
    }
    const std::string u = toUpperAscii(formStr);
    if (u == "AXES") b.axisForm = AxisSetForm::AXES;
    else if (u == "PERMUTE_TO_END") b.axisForm = AxisSetForm::PERMUTE_TO_END;
    else if (u == "INVERSE_PERMUTE_TO_END") b.axisForm = AxisSetForm::INVERSE_PERMUTE_TO_END;
    else if (u == "PERMUTED_DIMS") b.axisForm = AxisSetForm::PERMUTED_DIMS;
    else if (u == "FLATTENED_DIMS") b.axisForm = AxisSetForm::FLATTENED_DIMS;
    else if (u == "EXTENT_PRODUCT") b.axisForm = AxisSetForm::EXTENT_PRODUCT;
    else {
      if (error) *error = ctx + ": unknown axisSet form '" + formStr + "'";
      return false;
    }
  } else if (v.find("roundOrdinal") != nullptr) {
    b.kind = ArgBinding::Kind::ROUND_ORDINAL;
  } else if (const JsonValue* lit = v.find("literal")) {
    return parseArgBinding(*lit, isDoubleSlot, isBoolSlot, out, error, ctx + ".literal");
  } else {
    if (error) *error = ctx + ": unrecognized ArgBinding object";
    return false;
  }
  *out = std::move(b);
  return true;
}

bool parseRowGraph(const JsonValue& v, const std::string& label, RowGraph* out,
                   std::deque<std::string>& stringArena, std::string* error, const std::string& ctx) {
  if (!v.isObject()) {
    if (error) *error = ctx + " must be a JSON object";
    return false;
  }
  RowGraph rg;
  stringArena.push_back(label);
  rg.opLabel = stringArena.back().c_str();

  int64_t ri = 0, ro = 1, rk = 2;
  if (getIntField(v, "realInputs", &ri)) rg.realInputs = static_cast<int>(ri);
  if (getIntField(v, "realOutputs", &ro)) rg.realOutputs = static_cast<int>(ro);
  if (getIntField(v, "rank", &rk)) rg.rank = static_cast<int>(rk);

  if (const JsonValue* irV = v.find("inputRanks")) {
    if (!irV->isArray()) {
      if (error) *error = ctx + ".inputRanks must be an array";
      return false;
    }
    for (const auto& e : irV->array) {
      if (!e.isNumber()) {
        if (error) *error = ctx + ".inputRanks elements must be integers";
        return false;
      }
      rg.inputRanks.push_back(static_cast<int>(e.isInteger ? e.integer : static_cast<int64_t>(e.number)));
    }
  }

  if (const JsonValue* sisV = v.find("sampleInputShapes")) {
    if (sisV->isArray()) {
      for (const auto& shapeV : sisV->array) {
        if (!shapeV.isArray()) continue;
        std::vector<LongType> sh;
        for (const auto& d : shapeV.array) {
          if (d.isNumber()) sh.push_back(d.isInteger ? d.integer : static_cast<LongType>(d.number));
        }
        rg.sampleInputShapes.push_back(std::move(sh));
      }
    }
  }

  const JsonValue* nodesV = v.find("nodes");
  if (nodesV == nullptr || !nodesV->isArray() || nodesV->array.empty()) {
    if (error) *error = ctx + ": RowGraph requires non-empty 'nodes' array";
    return false;
  }
  const size_t nNodes = nodesV->array.size();
  rg.nodes.reserve(nNodes);
  for (size_t i = 0; i < nNodes; ++i) {
    const JsonValue& nv = nodesV->array[i];
    const std::string nctx = ctx + ".nodes[" + std::to_string(i) + "]";
    if (!nv.isObject()) {
      if (error) *error = nctx + " must be a JSON object";
      return false;
    }
    RowGraphNode node;
    std::string kindStr;
    if (getStringField(nv, "kind", &kindStr)) {
      const std::string u = toUpperAscii(kindStr);
      if (u == "CALL") node.nodeKind = RowGraphNode::Kind::CALL;
      else if (u == "LOOP") node.nodeKind = RowGraphNode::Kind::LOOP;
      else if (u == "STORE_AT") node.nodeKind = RowGraphNode::Kind::STORE_AT;
      else if (u == "KEYED_FOLD") node.nodeKind = RowGraphNode::Kind::KEYED_FOLD;
      else {
        if (error) *error = nctx + ": unknown node kind '" + kindStr + "'";
        return false;
      }
    }
    if (node.nodeKind == RowGraphNode::Kind::CALL) {
      if (!getStringField(nv, "row", &node.rowName) && !getStringField(nv, "rowName", &node.rowName)) {
        if (error) *error = nctx + ": CALL node requires 'row' (or 'rowName')";
        return false;
      }
    }
    if (const JsonValue* opsV = nv.find("operands")) {
      if (!opsV->isArray()) {
        if (error) *error = nctx + ".operands must be an array";
        return false;
      }
      for (size_t j = 0; j < opsV->array.size(); ++j) {
        RowValue rv;
        if (!parseRowValue(opsV->array[j], &rv, error, nctx + ".operands[" + std::to_string(j) + "]")) return false;
        if (rv.kind == RowValue::Kind::NODE && rv.index >= static_cast<int>(i)) {
          if (error) *error = nctx + ": forward/cyclic reference to node " + std::to_string(rv.index);
          return false;
        }
        node.operands.push_back(rv);
      }
    }
    if (const JsonValue* resV = nv.find("result")) {
      if (!parseRowValue(*resV, &node.result, error, nctx + ".result")) return false;
    } else {
      // Default: last node writes output 0; earlier nodes produce intermediate node(i).
      node.result = (i + 1 == nNodes) ? RowValue::output(0) : RowValue::node(static_cast<int>(i));
    }
    if (const JsonValue* mrV = nv.find("moreResults")) {
      if (!mrV->isArray()) {
        if (error) *error = nctx + ".moreResults must be an array";
        return false;
      }
      for (size_t j = 0; j < mrV->array.size(); ++j) {
        RowValue mr;
        if (!parseRowValue(mrV->array[j], &mr, error, nctx + ".moreResults[" + std::to_string(j) + "]")) return false;
        node.moreResults.push_back(mr);
      }
    }
    if (const JsonValue* iV = nv.find("iArgs")) {
      if (!iV->isArray()) {
        if (error) *error = nctx + ".iArgs must be an array";
        return false;
      }
      for (size_t j = 0; j < iV->array.size(); ++j) {
        ArgBinding ab;
        if (!parseArgBinding(iV->array[j], false, false, &ab, error, nctx + ".iArgs[" + std::to_string(j) + "]"))
          return false;
        node.iArgs.push_back(std::move(ab));
      }
    } else if (node.rowName == "matmul") {
      // RowDispatchSelect requires GEMM nodes to carry transA/transB iArgs; default to [0, 0].
      node.iArgs.push_back(ArgBinding::literal(static_cast<LongType>(0)));
      node.iArgs.push_back(ArgBinding::literal(static_cast<LongType>(0)));
    }
    if (const JsonValue* tV = nv.find("tArgs")) {
      if (!tV->isArray()) {
        if (error) *error = nctx + ".tArgs must be an array";
        return false;
      }
      for (size_t j = 0; j < tV->array.size(); ++j) {
        ArgBinding ab;
        if (!parseArgBinding(tV->array[j], true, false, &ab, error, nctx + ".tArgs[" + std::to_string(j) + "]"))
          return false;
        node.tArgs.push_back(std::move(ab));
      }
    }
    if (const JsonValue* bV = nv.find("bArgs")) {
      if (!bV->isArray()) {
        if (error) *error = nctx + ".bArgs must be an array";
        return false;
      }
      for (size_t j = 0; j < bV->array.size(); ++j) {
        ArgBinding ab;
        if (!parseArgBinding(bV->array[j], false, true, &ab, error, nctx + ".bArgs[" + std::to_string(j) + "]"))
          return false;
        node.bArgs.push_back(std::move(ab));
      }
    }
    if (node.nodeKind == RowGraphNode::Kind::LOOP) {
      int64_t ci = 0, co = 0, oi = -1;
      if (getIntField(nv, "carriedInputs", &ci)) node.carriedInputs = static_cast<int>(ci);
      if (getIntField(nv, "carriedOutputs", &co)) node.carriedOutputs = static_cast<int>(co);
      if (getIntField(nv, "ordinalInput", &oi)) node.ordinalInput = static_cast<int>(oi);
      const JsonValue* lbV = nv.find("loopBody");
      if (lbV == nullptr) {
        if (error) *error = nctx + ": LOOP node requires 'loopBody'";
        return false;
      }
      RowGraph bodyGraph;
      if (!parseRowGraph(*lbV, label + ".loop" + std::to_string(i), &bodyGraph, stringArena, error,
                         nctx + ".loopBody")) {
        return false;
      }
      node.loopBodies.push_back(std::move(bodyGraph));
    }
    if (const JsonValue* scV = nv.find("storeCoords")) {
      if (!scV->isArray()) {
        if (error) *error = nctx + ".storeCoords must be an array";
        return false;
      }
      for (size_t j = 0; j < scV->array.size(); ++j) {
        ArgBinding ab;
        if (!parseArgBinding(scV->array[j], false, false, &ab, error, nctx + ".storeCoords[" + std::to_string(j) + "]"))
          return false;
        node.storeCoords.push_back(std::move(ab));
      }
    }
    rg.nodes.push_back(std::move(node));
  }

  *out = std::move(rg);
  return true;
}

// ---------------------------------------------------------------------------
// Signatures, scalars, and math-patch helpers
// ---------------------------------------------------------------------------

void clearProgramFields(KernelSpec& spec) {
  spec.body = ExprGraph{};
  spec.hasBody = false;
  spec.outputs.clear();
  spec.reduction = ReductionTripleSpec{};
  spec.reduceArgs.expansion = ReduceExpansion::NONE;
  spec.reduceOutputRows.clear();
  spec.lossReductionAuthored = LossReductionAuthoredSpec{};
  spec.normExpansion = NormExpansion::NONE;
  spec.normAuthored = NormAuthoredSpec{};
  spec.matmulExpansion = MatmulExpansion::NONE;
  spec.matmulEpilogue = ExprGraph{};
  spec.lastAxisHalves = ExprGraph{};
  spec.rotationElement = ExprGraph{};
  spec.rotationAngle = ExprGraph{};
  spec.positionBias = ExprGraph{};
  spec.argumentBody = ExprGraph{};
  spec.stochasticBiasSum = false;
  spec.convolutionEpilogue = nullptr;
  spec.composite = nullptr;
  spec.compositeAlternatives.clear();
}

void addDefaultFloatSignatures(KernelSpec& spec) {
  if (!spec.signatures.empty()) return;
  const uint32_t floatBits = spec.dtypes & (KDT_F32 | KDT_F16 | KDT_BF16 | KDT_F64);
  const uint32_t intBits = spec.dtypes & (KDT_I8 | KDT_I16 | KDT_I32 | KDT_I64 | KDT_U8 | KDT_U16 | KDT_U32 | KDT_U64);
  const uint32_t boolBit = spec.dtypes & KDT_BOOL;
  const bool boolOut = (spec.category == KernelCategory::COMPARISON || spec.category == KernelCategory::LOGICAL);

  auto pushSig = [&](uint32_t inMask, uint32_t outMask, KernelOutputRule rule, KernelComputeType ct, bool described) {
    if (inMask == 0) return;
    KernelTypeSignature sig;
    sig.inputs.assign(static_cast<size_t>(std::max(1, spec.numInputs)), inMask);
    sig.sameInputTypes = true;
    sig.output = outMask;
    sig.outputRule = rule;
    sig.compute = ct;
    sig.bodyDescribes = described;
    spec.signatures.push_back(std::move(sig));
  };

  // Mirror KernelSpec::validate(): expression/graph rows carry body-described signatures,
  // while composite RowGraph rows carry non-body-described signatures (authored norm/loss
  // rows leave signatures empty and use OpDescriptor DECLARE_TYPES).
  const bool hasExprBody = spec.hasBody || spec.reduction.present ||
                           spec.reduceArgs.expansion != ReduceExpansion::NONE ||
                           !spec.lastAxisHalves.empty() ||
                           !spec.positionBias.empty();
  if (floatBits != 0) {
    pushSig(floatBits, boolOut ? KDT_BOOL : floatBits,
            boolOut ? KernelOutputRule::ANY_IN_MASK : KernelOutputRule::SAME_AS_INPUT0,
            KernelComputeType::NATIVE_FLOAT, hasExprBody);
  }
  if (intBits != 0) {
    pushSig(intBits, boolOut ? KDT_BOOL : intBits,
            boolOut ? KernelOutputRule::ANY_IN_MASK : KernelOutputRule::SAME_AS_INPUT0,
            KernelComputeType::INTEGRAL, hasExprBody);
  }
  if (boolBit != 0) {
    pushSig(boolBit, KDT_BOOL, KernelOutputRule::SAME_AS_INPUT0, KernelComputeType::INTEGRAL, hasExprBody);
  }
}

bool parseSignaturesArray(const JsonValue& sigsV, int numInputs, std::vector<KernelTypeSignature>* out,
                          std::string* error, const std::string& ctx) {
  if (!sigsV.isArray()) {
    if (error) *error = ctx + " must be an array";
    return false;
  }
  out->clear();
  for (size_t i = 0; i < sigsV.array.size(); ++i) {
    const JsonValue& sv = sigsV.array[i];
    const std::string sctx = ctx + "[" + std::to_string(i) + "]";
    if (!sv.isObject()) {
      if (error) *error = sctx + " must be an object";
      return false;
    }
    KernelTypeSignature sig;
    const JsonValue* insV = sv.find("inputs");
    if (insV != nullptr && insV->isArray()) {
      for (size_t j = 0; j < insV->array.size(); ++j) {
        uint32_t m = 0;
        if (!parseDTypeMaskValue(insV->array[j], &m, error)) {
          if (error) *error = sctx + ".inputs[" + std::to_string(j) + "]: " + *error;
          return false;
        }
        sig.inputs.push_back(m);
      }
    } else if (const JsonValue* inMaskV = sv.find("inputMask")) {
      uint32_t m = 0;
      if (!parseDTypeMaskValue(*inMaskV, &m, error)) {
        if (error) *error = sctx + ".inputMask: " + *error;
        return false;
      }
      sig.inputs.assign(static_cast<size_t>(std::max(1, numInputs)), m);
    } else {
      if (error) *error = sctx + ": requires 'inputs' or 'inputMask'";
      return false;
    }
    getBoolField(sv, "sameInputTypes", &sig.sameInputTypes);
    const JsonValue* outV = sv.find("output");
    if (outV != nullptr) {
      if (!parseDTypeMaskValue(*outV, &sig.output, error)) {
        if (error) *error = sctx + ".output: " + *error;
        return false;
      }
    } else if (!sig.inputs.empty()) {
      sig.output = sig.inputs[0];
    }
    std::string ruleStr;
    if (getStringField(sv, "outputRule", &ruleStr)) {
      if (!parseKernelOutputRuleName(ruleStr, &sig.outputRule)) {
        if (error) *error = sctx + ": unknown outputRule '" + ruleStr + "'";
        return false;
      }
    }
    std::string ctStr;
    if (getStringField(sv, "compute", &ctStr)) {
      if (!parseKernelComputeTypeName(ctStr, &sig.compute)) {
        if (error) *error = sctx + ": unknown compute '" + ctStr + "'";
        return false;
      }
    }
    sig.bodyDescribes = true;
    getBoolField(sv, "bodyDescribes", &sig.bodyDescribes);
    getStringField(sv, "note", &sig.note);
    out->push_back(std::move(sig));
  }
  return true;
}

bool parseScalarsArray(const JsonValue& scalarsV, std::vector<ScalarParamSpec>* out, std::string* error,
                       const std::string& ctx) {
  if (!scalarsV.isArray()) {
    if (error) *error = ctx + " must be an array";
    return false;
  }
  out->clear();
  for (size_t i = 0; i < scalarsV.array.size(); ++i) {
    const JsonValue& sv = scalarsV.array[i];
    const std::string sctx = ctx + "[" + std::to_string(i) + "]";
    if (!sv.isObject()) {
      if (error) *error = sctx + " must be an object";
      return false;
    }
    ScalarParamSpec sp;
    if (!getStringField(sv, "name", &sp.name)) sp.name = "p" + std::to_string(i);
    int64_t tIdx = static_cast<int64_t>(i);
    getIntField(sv, "tArgIndex", &tIdx);
    sp.tArgIndex = static_cast<int>(tIdx);
    getDoubleField(sv, "default", &sp.defaultValue);
    getBoolField(sv, "required", &sp.required);
    getBoolField(sv, "exactCompare", &sp.exactCompare);
    out->push_back(std::move(sp));
  }
  return true;
}

enum class OverrideMode : uint8_t { NONE = 0, MATH, REPLACE };

bool parseOverrideMode(const JsonValue& opObj, OverrideMode* out, std::string* error, const std::string& ctx) {
  const JsonValue* ov = opObj.find("override");
  if (ov == nullptr || ov->isNull()) {
    *out = OverrideMode::NONE;
    return true;
  }
  if (ov->isBool()) {
    *out = ov->boolean ? OverrideMode::MATH : OverrideMode::NONE;
    return true;
  }
  if (ov->isString()) {
    const std::string u = toUpperAscii(ov->string);
    if (u == "NONE" || u == "FALSE") { *out = OverrideMode::NONE; return true; }
    if (u == "MATH" || u == "PATCH" || u == "TRUE") { *out = OverrideMode::MATH; return true; }
    if (u == "REPLACE" || u == "FULL") { *out = OverrideMode::REPLACE; return true; }
  }
  if (error) *error = ctx + ": 'override' must be false, true, \"math\", or \"replace\"";
  return false;
}

struct PendingNewOp {
  ops::SideLoadedOpConfig config;
  std::vector<std::string> aliases;
};

struct StagedEntry {
  KernelSpec spec;
  bool isOverride = false;
  bool isLegacyOverride = false;
  int legacyFamily = graph::LEGACY_NOT_SET;
  int legacyOpNum = -1;
  bool needsNewDeclarableOp = false;
  PendingNewOp newOp;
  bool hasAuthoredNorm = false;
  NormProgram authoredNorm;
  bool hasAuthoredLoss = false;
  LossElementProgram authoredLoss;
  bool hasComposite = false;
  RowGraph compositeGraph;
  std::vector<RowGraph> compositeAlts;
};

bool stageSingleOp(const JsonValue& opObj, const std::string& bundleId, uint64_t seq,
                   std::deque<std::string>& tempStringArena, StagedEntry* out, std::string* error,
                   const std::string& ctx) {
  auto fail = [&](const std::string& msg) {
    if (error) *error = ctx + ": " + msg;
    return false;
  };
  if (!opObj.isObject()) return fail("op entry must be a JSON object");

  std::string name;
  if (!getStringField(opObj, "name", &name) || name.empty()) return fail("missing non-empty string 'name'");

  OverrideMode ovMode = OverrideMode::NONE;
  if (!parseOverrideMode(opObj, &ovMode, error, ctx)) return false;

  // Check if targeting an explicit legacy tuple.
  int legacyFamily = graph::LEGACY_NOT_SET;
  int legacyOpNum = -1;
  bool hasLegacyTuple = false;
  if (const JsonValue* legV = opObj.find("legacy")) {
    if (!legV->isObject()) return fail("'legacy' must be an object {family, opNum}");
    const JsonValue* famV = legV->find("family");
    int64_t opNum64 = -1;
    if (famV == nullptr || !parseLegacyFamilyValue(*famV, &legacyFamily) || !getIntField(*legV, "opNum", &opNum64) ||
        opNum64 < 0) {
      return fail("'legacy' requires valid 'family' and nonnegative 'opNum'");
    }
    legacyOpNum = static_cast<int>(opNum64);
    hasLegacyTuple = true;
  }

  const KernelSpec* existingBuiltin =
      hasLegacyTuple ? sideload_detail::findBuiltinSpecByLegacy(legacyFamily, legacyOpNum)
                     : sideload_detail::findBuiltinSpecByName(name);
  const KernelSpec* existingActive =
      hasLegacyTuple ? KernelSpecRegistry::getInstance().findLegacy(legacyFamily, legacyOpNum)
                     : KernelSpecRegistry::getInstance().find(name);
  ops::DeclarableOp* existingOp =
      hasLegacyTuple ? nullptr : ops::OpRegistrator::getInstance().getOperation(name.c_str());

  StagedEntry entry;
  entry.isLegacyOverride = hasLegacyTuple;
  entry.legacyFamily = legacyFamily;
  entry.legacyOpNum = legacyOpNum;

  const bool isInTreeDeclarableOp =
      (existingOp != nullptr && sideLoaderState().createdSideLoadedOpNames.count(name) == 0);
  const bool targetExists = (existingBuiltin != nullptr || existingActive != nullptr || isInTreeDeclarableOp);
  if (ovMode == OverrideMode::NONE && targetExists) {
    return fail("op '" + name + "' already exists (set \"override\": \"math\" or \"replace\" to override it)");
  }
  if (ovMode != OverrideMode::NONE && !targetExists) {
    return fail("op '" + name + "' does not exist to override");
  }

  entry.isOverride = (ovMode != OverrideMode::NONE);
  const std::string authorityTag = "sideload:" + bundleId + "#" + std::to_string(seq);

  KernelSpec spec;
  if (ovMode == OverrideMode::MATH) {
    const KernelSpec* base = existingActive != nullptr ? existingActive : existingBuiltin;
    if (base != nullptr) {
      spec = *base;
    } else {
      spec.name = name;
      spec.identity = hasLegacyTuple ? KernelIdentityKind::LEGACY : KernelIdentityKind::CANONICAL;
      if (hasLegacyTuple) {
        spec.legacyFamily = legacyFamily;
        spec.legacyOpNum = legacyOpNum;
      } else if (existingOp != nullptr && existingOp->getOpDescriptor() != nullptr) {
        spec.descriptorHash = existingOp->getOpDescriptor()->getHash();
        spec.traits = existingOp->getOpDescriptor()->getTraits64();
        spec.numInputs = std::max(1, existingOp->getOpDescriptor()->getNumberOfInputs());
      }
    }
  } else {
    spec.name = name;
    if (hasLegacyTuple) {
      spec.identity = KernelIdentityKind::LEGACY;
      spec.legacyFamily = legacyFamily;
      spec.legacyOpNum = legacyOpNum;
    } else {
      spec.identity = KernelIdentityKind::CANONICAL;
      if (existingOp != nullptr && existingOp->getOpDescriptor() != nullptr) {
        spec.descriptorHash = existingOp->getOpDescriptor()->getHash();
        spec.traits = existingOp->getOpDescriptor()->getTraits64();
        spec.numInputs = std::max(1, existingOp->getOpDescriptor()->getNumberOfInputs());
      }
    }
  }

  spec.sourceAuthority = authorityTag;
  if (entry.isOverride) {
    std::string customDiv;
    if (getStringField(opObj, "nativeDivergence", &customDiv) && !customDiv.empty()) {
      spec.nativeDivergenceReason = customDiv;
    } else if (spec.nativeDivergenceReason.empty()) {
      spec.nativeDivergenceReason = "side-loaded math override from bundle '" + bundleId + "'";
    }
  }

  // Category
  std::string catStr;
  if (getStringField(opObj, "category", &catStr)) {
    if (!parseKernelCategoryName(catStr, &spec.category)) return fail("unknown category '" + catStr + "'");
  } else if (ovMode != OverrideMode::MATH) {
    if (opObj.has("reduction") || opObj.has("lossReductionAuthored") || opObj.has("reduceOutputRows")) {
      spec.category = KernelCategory::REDUCTION;
    } else if (opObj.has("normAuthored") || opObj.has("normExpansion")) {
      spec.category = KernelCategory::NORMALIZATION;
    } else if (opObj.has("scanArgs")) {
      spec.category = KernelCategory::SCAN;
    } else if (opObj.has("composite") || opObj.has("matmulEpilogue") || opObj.has("matmulExpansion")) {
      spec.category = KernelCategory::MATMUL;
    } else if (opObj.has("lastAxisHalves")) {
      spec.category = KernelCategory::FUSED_LLM;
    } else if (opObj.has("rotationPrograms")) {
      spec.category = KernelCategory::ROPE;
    } else if (opObj.has("positionBias")) {
      spec.category = KernelCategory::FUSED_ATTENTION;
    } else {
      int64_t ni = 1;
      getIntField(opObj, "numInputs", &ni);
      if (ni == 2) spec.category = KernelCategory::BINARY_ELEMENTWISE;
      else if (ni == 3) spec.category = KernelCategory::TERNARY_ELEMENTWISE;
      else spec.category = KernelCategory::UNARY_ELEMENTWISE;
    }
  }

  // Inputs / aliases / dtypes / traits / scalars / alignments / signatures
  int64_t numInputs64 = spec.numInputs;
  if (getIntField(opObj, "numInputs", &numInputs64)) {
    if (numInputs64 < 0) return fail("'numInputs' must be nonnegative");
    spec.numInputs = static_cast<int>(numInputs64);
  }

  if (const JsonValue* aliasesV = opObj.find("aliases")) {
    if (!aliasesV->isArray()) return fail("'aliases' must be an array of strings");
    if (ovMode == OverrideMode::REPLACE || !entry.isOverride) spec.aliases.clear();
    for (const auto& a : aliasesV->array) {
      if (!a.isString() || a.string.empty()) return fail("alias entries must be non-empty strings");
      if (std::find(spec.aliases.begin(), spec.aliases.end(), a.string) == spec.aliases.end()) {
        spec.aliases.push_back(a.string);
      }
    }
  }

  if (const JsonValue* dtV = opObj.find("dtypes")) {
    if (!parseDTypeMaskValue(*dtV, &spec.dtypes, error)) return fail("invalid 'dtypes': " + *error);
  }

  uint64_t explicitTraits = 0;
  bool hasExplicitTraits = false;
  if (const JsonValue* trV = opObj.find("traits")) {
    if (!trV->isArray()) return fail("'traits' must be an array of trait names");
    hasExplicitTraits = true;
    for (const auto& t : trV->array) {
      if (!t.isString()) return fail("trait entries must be strings");
      uint64_t bit = 0;
      if (!parseOpTraitToken(t.string, &bit)) return fail("unknown trait '" + t.string + "'");
      explicitTraits |= bit;
    }
  }
  if (hasExplicitTraits) {
    spec.traits = explicitTraits;
  } else if (!entry.isOverride) {
    spec.traits = kernelCategoryTrait(spec.category) | ops::OP_TRAIT_FULLY_WRITING;
  }

  if (const JsonValue* scV = opObj.find("scalars")) {
    if (!parseScalarsArray(*scV, &spec.scalars, error, ctx + ".scalars")) return false;
  }

  if (const JsonValue* alV = opObj.find("alignments")) {
    if (!alV->isArray()) return fail("'alignments' must be an array");
    spec.alignments.clear();
    for (const auto& a : alV->array) {
      if (!a.isString()) return fail("alignment entries must be strings");
      KernelOperandAlignment rule;
      if (!parseKernelOperandAlignmentName(a.string, &rule)) return fail("unknown alignment '" + a.string + "'");
      spec.alignments.push_back(rule);
    }
  }

  // Detect which math sections are present in JSON.
  const bool hasBodyJson = opObj.has("body") || opObj.has("bodyOutputs");
  const bool hasReduceJson = opObj.has("reduction") || opObj.has("reduceOutputRows");
  const bool hasNormJson = opObj.has("normAuthored") || opObj.has("normExpansion");
  const bool hasLossJson = opObj.has("lossReductionAuthored");
  const bool hasScanJson = opObj.has("scanArgs");
  const bool hasCompositeJson = opObj.has("composite") || opObj.has("compositeAlternatives");
  const bool hasLastAxisHalvesJson = opObj.has("lastAxisHalves");
  const bool hasMatmulEpiJson = opObj.has("matmulEpilogue");
  const bool hasConvEpiJson = opObj.has("convolutionEpilogue");
  const bool hasRotationJson = opObj.has("rotationPrograms");
  const bool hasPosBiasJson = opObj.has("positionBias");
  const bool hasArgBodyJson = opObj.has("argumentBody");

  const bool replacesPrimaryMath = hasBodyJson || hasReduceJson || hasNormJson || hasLossJson || hasCompositeJson ||
                                   hasLastAxisHalvesJson || hasRotationJson || hasPosBiasJson || hasArgBodyJson;
  if (ovMode == OverrideMode::MATH && replacesPrimaryMath) {
    clearProgramFields(spec);
  }

  // 1. Elementwise / shape-mapped body (+ multi-output bodyOutputs)
  if (const JsonValue* bodyV = opObj.find("body")) {
    if (!parseExprGraph(*bodyV, &spec.body, error, ctx + ".body")) return false;
    spec.hasBody = true;
    int64_t idxSpace = -1;
    if (getIntField(opObj, "indexSpaceInput", &idxSpace)) spec.indexSpaceInput = static_cast<int>(idxSpace);
    int64_t reqRank = -1;
    if (getIntField(opObj, "requiredOutputRank", &reqRank) || getIntField(opObj, "bodyRequiredOutputRank", &reqRank)) {
      spec.requiredOutputRank = static_cast<int>(reqRank);
    }
  }
  if (const JsonValue* outputsV = opObj.find("outputs")) {
    if (!outputsV->isArray()) return fail("'outputs' must be an array");
    spec.outputs.clear();
    for (size_t i = 0; i < outputsV->array.size(); ++i) {
      const JsonValue& ov = outputsV->array[i];
      if (!ov.isObject()) return fail("outputs[" + std::to_string(i) + "] must be an object");
      KernelOutputSpec kos;
      int64_t like = 0;
      if (getIntField(ov, "likeInput", &like)) kos.likeInput = static_cast<int>(like);
      getBoolField(ov, "sumsBroadcastAxes", &kos.sumsBroadcastAxes);
      if (const JsonValue* epi = ov.find("epilogue")) {
        if (!parseExprGraph(*epi, &kos.epilogue, error, ctx + ".outputs[" + std::to_string(i) + "].epilogue"))
          return false;
      }
      spec.outputs.push_back(std::move(kos));
    }
  }

  // 2. Reduction triple + reduceArgs + reduceOutputRows
  if (const JsonValue* redV = opObj.find("reduction")) {
    if (!redV->isObject()) return fail("'reduction' must be an object");
    ReductionTripleSpec triple;
    const JsonValue* initV = redV->find("init");
    const JsonValue* combV = redV->find("combine");
    const JsonValue* finV = redV->find("finalize");
    if (initV == nullptr || combV == nullptr || finV == nullptr)
      return fail("'reduction' requires 'init', 'combine', and 'finalize'");
    if (!parseExprGraph(*initV, &triple.init, error, ctx + ".reduction.init")) return false;
    if (!parseExprGraph(*combV, &triple.combine, error, ctx + ".reduction.combine")) return false;
    if (!parseExprGraph(*finV, &triple.finalize, error, ctx + ".reduction.finalize")) return false;
    int64_t ds = 1;
    if (getIntField(*redV, "dataStreams", &ds)) triple.dataStreams = static_cast<int>(ds);
    if (const JsonValue* extrasV = redV->find("extras")) {
      if (!extrasV->isArray()) return fail("'reduction.extras' must be an array");
      for (size_t i = 0; i < extrasV->array.size(); ++i) {
        const JsonValue& ev = extrasV->array[i];
        if (!ev.isObject()) return fail("reduction.extras[" + std::to_string(i) + "] must be an object");
        ReductionExtraTripleSpec ex;
        const JsonValue* ei = ev.find("init");
        const JsonValue* ec = ev.find("combine");
        if (ei == nullptr || ec == nullptr) return fail("reduction extra requires 'init' and 'combine'");
        if (!parseExprGraph(*ei, &ex.init, error, ctx + ".reduction.extras[" + std::to_string(i) + "].init"))
          return false;
        if (!parseExprGraph(*ec, &ex.combine, error, ctx + ".reduction.extras[" + std::to_string(i) + "].combine"))
          return false;
        ex.present = true;
        triple.extras.push_back(std::move(ex));
      }
    }
    triple.present = true;
    spec.reduction = std::move(triple);
  }
  if (const JsonValue* raV = opObj.find("reduceArgs")) {
    if (!raV->isObject()) return fail("'reduceArgs' must be an object");
    std::string s;
    if (getStringField(*raV, "axes", &s) && !parseReduceAxesArgName(s, &spec.reduceArgs.axes))
      return fail("unknown reduceArgs.axes '" + s + "'");
    if (getStringField(*raV, "keepDims", &s) && !parseReduceKeepDimsArgName(s, &spec.reduceArgs.keepDims))
      return fail("unknown reduceArgs.keepDims '" + s + "'");
    getBoolField(*raV, "emptyAxesIsIdentity", &spec.reduceArgs.emptyAxesIsIdentity);
    if (getStringField(*raV, "expansion", &s) && !parseReduceExpansionName(s, &spec.reduceArgs.expansion))
      return fail("unknown reduceArgs.expansion '" + s + "'");
    if (const JsonValue* imV = raV->find("indexMap")) {
      if (!parseExprGraph(*imV, &spec.reduceArgs.indexMap, error, ctx + ".reduceArgs.indexMap")) return false;
    }
  }
  if (const JsonValue* rorV = opObj.find("reduceOutputRows")) {
    if (!rorV->isArray()) return fail("'reduceOutputRows' must be an array of row names");
    spec.reduceOutputRows.clear();
    for (const auto& m : rorV->array) {
      if (!m.isString() || m.string.empty()) return fail("reduceOutputRows entries must be non-empty strings");
      spec.reduceOutputRows.push_back(m.string);
    }
  }

  // 3. Scan args
  if (hasScanJson) {
    const JsonValue* saV = opObj.find("scanArgs");
    if (!saV->isObject()) return fail("'scanArgs' must be an object");
    std::string monoidStr;
    if (getStringField(*saV, "monoid", &monoidStr)) {
      if (!parseScanMonoidName(monoidStr, &spec.scanArgs.monoid))
        return fail("unknown scanArgs.monoid '" + monoidStr + "'");
    }
    int64_t di = 0;
    if (getIntField(*saV, "dataOperandIndex", &di) || getIntField(*saV, "dataInput", &di)) {
      spec.scanArgs.dataOperandIndex = static_cast<int>(di);
    }
    getBoolField(*saV, "negateReverse", &spec.scanArgs.negateReverse);
  }

  // 4. Normalization (closed expansion or authored NormProgram)
  if (const JsonValue* neV = opObj.find("normExpansion")) {
    if (!neV->isString() || !parseNormExpansionName(neV->string, &spec.normExpansion))
      return fail("unknown 'normExpansion'");
  }
  if (const JsonValue* naV = opObj.find("normAuthored")) {
    if (!naV->isObject()) return fail("'normAuthored' must be an object");
    NormAuthoredSpec nas;
    int64_t di = 0, np = 0, axArg = 0, extraP = 0;
    if (getIntField(*naV, "dataInput", &di)) nas.dataInput = static_cast<int>(di);
    if (getIntField(*naV, "numParams", &np)) nas.numParams = static_cast<int>(np);
    getBoolField(*naV, "suppliedMoments", &nas.suppliedMoments);
    if (getIntField(*naV, "axisIArg", &axArg)) nas.axisIArg = static_cast<int>(axArg);
    getBoolField(*naV, "readsEpsilon", &nas.readsEpsilon);
    getDoubleField(*naV, "epsilonDefault", &nas.epsilonDefault);
    if (getIntField(*naV, "suppliedMomentsExtraParams", &extraP)) nas.suppliedMomentsExtraParams = static_cast<int>(extraP);
    getBoolField(*naV, "storesParamGradients", &nas.storesParamGradients);
    getBoolField(*naV, "nativeRowKernel", &nas.nativeRowKernel);

    const JsonValue* progV = naV->find("program");
    if (progV == nullptr) return fail("'normAuthored' requires 'program'");
    if (!parseNormProgram(*progV, &entry.authoredNorm, error, ctx + ".normAuthored.program")) return false;
    nas.build = &sideLoadedNormProgramSentinel;
    spec.normAuthored = nas;
    spec.normExpansion = NormExpansion::NONE;
    entry.hasAuthoredNorm = true;
  }

  // 5. Authored Loss Reduction
  if (const JsonValue* lraV = opObj.find("lossReductionAuthored")) {
    if (!lraV->isObject()) return fail("'lossReductionAuthored' must be an object");
    LossReductionAuthoredSpec las;
    int64_t pi = 0, wi = 1, li = 2, oc = 1;
    if (getIntField(*lraV, "predictionsInput", &pi)) las.predictionsInput = static_cast<int>(pi);
    if (getIntField(*lraV, "weightsInput", &wi)) las.weightsInput = static_cast<int>(wi);
    if (getIntField(*lraV, "labelsInput", &li)) las.labelsInput = static_cast<int>(li);
    if (getIntField(*lraV, "outputCount", &oc)) las.outputCount = static_cast<int>(oc);
    if (!parseLossElementProgram(*lraV, &entry.authoredLoss, error, ctx + ".lossReductionAuthored")) return false;
    las.build = &sideLoadedLossElementProgramSentinel;
    spec.lossReductionAuthored = las;
    entry.hasAuthoredLoss = true;
  }

  // 6. Specialized ExprGraph hooks
  if (const JsonValue* lahV = opObj.find("lastAxisHalves")) {
    if (!parseExprGraph(*lahV, &spec.lastAxisHalves, error, ctx + ".lastAxisHalves")) return false;
  }
  if (hasMatmulEpiJson) {
    if (!parseExprGraph(*opObj.find("matmulEpilogue"), &spec.matmulEpilogue, error, ctx + ".matmulEpilogue"))
      return false;
  }
  if (hasConvEpiJson) {
    ExprGraph convEpi;
    if (!parseExprGraph(*opObj.find("convolutionEpilogue"), &convEpi, error, ctx + ".convolutionEpilogue"))
      return false;
    spec.convolutionEpilogue = [convEpi](int) { return convEpi; };
  }
  if (hasRotationJson) {
    const JsonValue* rotV = opObj.find("rotationPrograms");
    if (!rotV->isObject()) return fail("'rotationPrograms' must be an object {element, angle}");
    const JsonValue* elV = rotV->find("element");
    const JsonValue* anV = rotV->find("angle");
    if (elV == nullptr || anV == nullptr) return fail("'rotationPrograms' requires 'element' and 'angle'");
    if (!parseExprGraph(*elV, &spec.rotationElement, error, ctx + ".rotationPrograms.element")) return false;
    if (!parseExprGraph(*anV, &spec.rotationAngle, error, ctx + ".rotationPrograms.angle")) return false;
  }
  if (hasPosBiasJson) {
    if (!parseExprGraph(*opObj.find("positionBias"), &spec.positionBias, error, ctx + ".positionBias")) return false;
  }
  if (hasArgBodyJson) {
    if (!parseExprGraph(*opObj.find("argumentBody"), &spec.argumentBody, error, ctx + ".argumentBody")) return false;
    bool sbs = true;
    getBoolField(opObj, "stochasticBiasSum", &sbs);
    spec.stochasticBiasSum = sbs;
  }

  // 6b. Closed-enum expansion fields & contract metadata (100% KernelSpec surface coverage)
  {
    std::string enumStr;
    if (getStringField(opObj, "matmulExpansion", &enumStr)) {
      if (!parseNamedEnum(enumStr, matmulExpansionName, 32, &spec.matmulExpansion))
        return fail("unknown matmulExpansion '" + enumStr + "'");
    }
    if (const JsonValue* maV = opObj.find("matmulArgs")) {
      if (!maV->isObject()) return fail("'matmulArgs' must be an object");
      int64_t iv = 0;
      if (getIntField(*maV, "biasInput", &iv)) spec.matmulArgs.biasInput = static_cast<int>(iv);
      if (getIntField(*maV, "packedWeightFormatIArg", &iv)) spec.matmulArgs.packedWeightFormatIArg = static_cast<int>(iv);
      if (getIntField(*maV, "leftRowDims", &iv)) spec.matmulArgs.leftRowDims = static_cast<int>(iv);
      getBoolField(*maV, "axesFromIArgs", &spec.matmulArgs.axesFromIArgs);
      getBoolField(*maV, "operandLists", &spec.matmulArgs.operandLists);
      getBoolField(*maV, "rmsNormContractions", &spec.matmulArgs.rmsNormContractions);
      getBoolField(*maV, "optionalBias", &spec.matmulArgs.optionalBias);
      getBoolField(*maV, "mixedStorage", &spec.matmulArgs.mixedStorage);
      getBoolField(*maV, "emptyContractionFills", &spec.matmulArgs.emptyContractionFills);
    }
    if (getStringField(opObj, "convolutionExpansion", &enumStr)) {
      if (!parseNamedEnum(enumStr, convolutionExpansionName, 32, &spec.convolutionExpansion))
        return fail("unknown convolutionExpansion '" + enumStr + "'");
    }
    {
      int64_t iv = 0;
      if (getIntField(opObj, "convolutionSpatialRank", &iv)) spec.convolutionSpatialRank = static_cast<int>(iv);
      if (getIntField(opObj, "convolutionDataInput", &iv)) spec.convolutionDataInput = static_cast<int>(iv);
      getBoolField(opObj, "convolutionCausal", &spec.convolutionCausal);
      getBoolField(opObj, "convolutionKernelFromColumns", &spec.convolutionKernelFromColumns);
      getBoolField(opObj, "convolutionPrefix", &spec.convolutionPrefix);
      getBoolField(opObj, "convolutionCausalAdapter", &spec.convolutionCausalAdapter);
    }
    if (getStringField(opObj, "recurrentScanExpansion", &enumStr)) {
      if (!parseNamedEnum(enumStr, recurrentScanExpansionName, 32, &spec.recurrentScanExpansion))
        return fail("unknown recurrentScanExpansion '" + enumStr + "'");
    }
    if (getStringField(opObj, "denseRecurrenceExpansion", &enumStr)) {
      if (!parseNamedEnum(enumStr, denseRecurrenceExpansionName, 32, &spec.denseRecurrenceExpansion))
        return fail("unknown denseRecurrenceExpansion '" + enumStr + "'");
    }
    if (getStringField(opObj, "updaterKind", &enumStr) || getStringField(opObj, "optimizerUpdaterKind", &enumStr)) {
      if (!parseNamedEnum(enumStr, optimizerUpdaterKindName, 32, &spec.updaterKind))
        return fail("unknown updaterKind '" + enumStr + "'");
    }
    if (getStringField(opObj, "tokenSamplerExpansion", &enumStr)) {
      if (!parseNamedEnum(enumStr, tokenSamplerExpansionName, 32, &spec.tokenSamplerExpansion))
        return fail("unknown tokenSamplerExpansion '" + enumStr + "'");
    }
    if (getStringField(opObj, "kvCacheExpansion", &enumStr)) {
      if (!parseNamedEnum(enumStr, kvCacheExpansionName, 32, &spec.kvCacheExpansion))
        return fail("unknown kvCacheExpansion '" + enumStr + "'");
    }
    getBoolField(opObj, "kvScatterDynamic", &spec.kvScatterDynamic);
    getBoolField(opObj, "visionEmbeddingMerge", &spec.visionEmbeddingMerge);
    if (getStringField(opObj, "resizeExpansion", &enumStr)) {
      if (!parseNamedEnum(enumStr, resizeExpansionName, 32, &spec.resizeExpansion))
        return fail("unknown resizeExpansion '" + enumStr + "'");
    }
    {
      int64_t iv = -1;
      if (getIntField(opObj, "resizeMethodIArgIndex", &iv)) spec.resizeMethodIArgIndex = static_cast<int>(iv);
    }
    if (getStringField(opObj, "blockRearrangeExpansion", &enumStr)) {
      if (!parseNamedEnum(enumStr, blockRearrangeExpansionName, 32, &spec.blockRearrangeExpansion))
        return fail("unknown blockRearrangeExpansion '" + enumStr + "'");
    }
    if (getStringField(opObj, "colorSpaceExpansion", &enumStr)) {
      if (!parseNamedEnum(enumStr, colorSpaceExpansionName, 32, &spec.colorSpaceExpansion))
        return fail("unknown colorSpaceExpansion '" + enumStr + "'");
    }
    if (getStringField(opObj, "layoutExpansion", &enumStr)) {
      if (!parseNamedEnum(enumStr, layoutExpansionName, 64, &spec.layoutExpansion))
        return fail("unknown layoutExpansion '" + enumStr + "'");
    }
    if (getStringField(opObj, "layoutBoundary", &enumStr)) {
      if (!parseNamedEnum(enumStr, layoutBoundaryRuleName, 16, &spec.layoutBoundary))
        return fail("unknown layoutBoundary '" + enumStr + "'");
    }
    if (getStringField(opObj, "sourceCoordKind", &enumStr)) {
      if (!parseNamedEnum(enumStr, sourceCoordKindName, 16, &spec.sourceCoordKind))
        return fail("unknown sourceCoordKind '" + enumStr + "'");
    }
    {
      int64_t iv = 0;
      if (getIntField(opObj, "layoutDataInput", &iv)) spec.layoutDataInput = static_cast<int>(iv);
      getBoolField(opObj, "layoutRawBytes", &spec.layoutRawBytes);
      getBoolField(opObj, "layoutReinterpret", &spec.layoutReinterpret);
      getBoolField(opObj, "layoutUpperTriangle", &spec.layoutUpperTriangle);
      getBoolField(opObj, "layoutWindowUnpartition", &spec.layoutWindowUnpartition);
      getBoolField(opObj, "layoutFlattenOrder", &spec.layoutFlattenOrder);
      getBoolField(opObj, "sliceWindowScatter", &spec.sliceWindowScatter);
      getBoolField(opObj, "coordinateCompaction", &spec.coordinateCompaction);
    }
    if (getStringField(opObj, "constantGenExpansion", &enumStr)) {
      if (!parseNamedEnum(enumStr, constantGenExpansionName, 32, &spec.constantGenExpansion))
        return fail("unknown constantGenExpansion '" + enumStr + "'");
    }
    if (getStringField(opObj, "constantGenIotaKind", &enumStr)) {
      if (!parseNamedEnum(enumStr, constantGenIotaKindName, 32, &spec.constantGenIotaKind))
        return fail("unknown constantGenIotaKind '" + enumStr + "'");
    }
    if (getStringField(opObj, "constantGenRngKind", &enumStr)) {
      if (!parseNamedEnum(enumStr, constantGenRngKindName, 32, &spec.constantGenRngKind))
        return fail("unknown constantGenRngKind '" + enumStr + "'");
    }
    getBoolField(opObj, "constantGenReadsInitBArg0", &spec.constantGenReadsInitBArg0);

    if (const JsonValue* aaV = opObj.find("attentionArgs")) {
      if (!aaV->isObject()) return fail("'attentionArgs' must be an object");
      spec.attentionArgs.present = true;
      int64_t iv = 0;
      if (getIntField(*aaV, "queryInput", &iv)) spec.attentionArgs.queryInput = static_cast<int>(iv);
      if (getIntField(*aaV, "keyInput", &iv)) spec.attentionArgs.keyInput = static_cast<int>(iv);
      if (getIntField(*aaV, "valueInput", &iv)) spec.attentionArgs.valueInput = static_cast<int>(iv);
      if (getIntField(*aaV, "biasInput", &iv)) spec.attentionArgs.biasInput = static_cast<int>(iv);
      if (getIntField(*aaV, "windowIArg", &iv)) spec.attentionArgs.windowIArg = static_cast<int>(iv);
      if (getIntField(*aaV, "causalBArg", &iv)) spec.attentionArgs.causalBArg = static_cast<int>(iv);
      if (getIntField(*aaV, "maxInputs", &iv)) spec.attentionArgs.maxInputs = static_cast<int>(iv);
      getBoolField(*aaV, "present", &spec.attentionArgs.present);
      getBoolField(*aaV, "cacheWrite", &spec.attentionArgs.cacheWrite);
      getBoolField(*aaV, "packedHeads", &spec.attentionArgs.packedHeads);
      getBoolField(*aaV, "backward", &spec.attentionArgs.backward);
      getBoolField(*aaV, "channelFirst", &spec.attentionArgs.channelFirst);
      getBoolField(*aaV, "causalDefault", &spec.attentionArgs.causalDefault);
    }
    if (const JsonValue* raV = opObj.find("rotaryArgs")) {
      if (!raV->isObject()) return fail("'rotaryArgs' must be an object");
      int64_t iv = 0;
      if (getIntField(*raV, "dataInput", &iv)) spec.rotaryArgs.dataInput = static_cast<int>(iv);
      if (getIntField(*raV, "positionInput", &iv)) spec.rotaryArgs.positionInput = static_cast<int>(iv);
      if (getIntField(*raV, "cachedInputsStart", &iv)) spec.rotaryArgs.cachedInputsStart = static_cast<int>(iv);
      getBoolField(*raV, "backward", &spec.rotaryArgs.backward);
      getBoolField(*raV, "sectioned", &spec.rotaryArgs.sectioned);
      getBoolField(*raV, "selectedFrequencies", &spec.rotaryArgs.selectedFrequencies);
    }
    if (getStringField(opObj, "integerOverflow", &enumStr)) {
      if (!parseNamedEnum(enumStr, integerOverflowName, 8, &spec.integerOverflow))
        return fail("unknown integerOverflow '" + enumStr + "'");
    }
    getBoolField(opObj, "usesOffsetRead", &spec.usesOffsetRead);
    {
      int64_t iv = -1;
      if (getIntField(opObj, "offsetReadAxis", &iv)) spec.offsetReadAxis = static_cast<int32_t>(iv);
      if (getIntField(opObj, "requiredOutputRank", &iv)) spec.requiredOutputRank = static_cast<int32_t>(iv);
    }
    if (const JsonValue* iaV = opObj.find("iArgDefaults")) {
      if (!iaV->isArray()) return fail("'iArgDefaults' must be an array");
      spec.iArgDefaults.clear();
      for (size_t idx = 0; idx < iaV->array.size(); ++idx) {
        const JsonValue& item = iaV->array[idx];
        if (!item.isObject()) return fail("'iArgDefaults' entries must be objects");
        IArgParamSpec ip;
        getStringField(item, "name", &ip.name);
        int64_t iIdx = static_cast<int64_t>(idx), defV = 0;
        if (getIntField(item, "iArgIndex", &iIdx)) ip.iArgIndex = static_cast<int>(iIdx);
        else ip.iArgIndex = static_cast<int>(idx);
        if (getIntField(item, "default", &defV)) ip.defaultValue = defV;
        spec.iArgDefaults.push_back(std::move(ip));
      }
    }
  }

  // 7. Composite RowGraph (+ compositeAlternatives)
  if (const JsonValue* compV = opObj.find("composite")) {
    if (!parseRowGraph(*compV, name, &entry.compositeGraph, tempStringArena, error, ctx + ".composite")) return false;
    entry.hasComposite = true;
  }
  if (const JsonValue* altsV = opObj.find("compositeAlternatives")) {
    if (!altsV->isArray()) return fail("'compositeAlternatives' must be an array");
    for (size_t i = 0; i < altsV->array.size(); ++i) {
      RowGraph alt;
      if (!parseRowGraph(altsV->array[i], name + "#alt" + std::to_string(i), &alt, tempStringArena, error,
                         ctx + ".compositeAlternatives[" + std::to_string(i) + "]")) {
        return false;
      }
      entry.compositeAlts.push_back(std::move(alt));
    }
  }

  // 8. ReduceBlockSpec (explicit or category default so every fold/norm row states its reduction block)
  std::string rbStr;
  if (getStringField(opObj, "reduceBlock", &rbStr)) {
    std::string u = toUpperAscii(rbStr);
    if (u == "DEFAULT" || u == "REDUCE" || u == "REDUCE_KERNEL") {
      spec.reduceBlock = reduceKernelBlock();
    } else if (u == "RMS_NORM") {
      spec.reduceBlock = rmsNormRowBlock();
    } else if (u == "LAYER_NORM") {
      spec.reduceBlock = layerNormRowBlock();
    } else if (u == "SOFTMAX") {
      spec.reduceBlock = softmaxRowBlock();
    } else if (u == "BATCH_NORM") {
      spec.reduceBlock = batchNormRowBlock();
    } else if (u == "LRN") {
      spec.reduceBlock = lrnRowBlock();
    } else if (u == "SUMMARY_STATS") {
      spec.reduceBlock = summaryStatsKernelBlock();
    } else {
      return fail("unknown reduceBlock '" + rbStr + "'");
    }
  } else if (spec.reduceBlock.tiers.empty()) {
    if (spec.category == KernelCategory::NORMALIZATION || entry.hasAuthoredNorm ||
        spec.normExpansion != NormExpansion::NONE ||
        spec.matmulExpansion == MatmulExpansion::RMS_NORM_LINEAR) {
      spec.reduceBlock = spec.normAuthored.suppliedMoments ? batchNormRowBlock() : rmsNormRowBlock();
    } else if (spec.category == KernelCategory::REDUCTION || spec.reduction.present || entry.hasAuthoredLoss) {
      spec.reduceBlock = reduceKernelBlock();
    }
  }

  // 9. Signatures (explicit or synthesized)
  if (const JsonValue* sigsV = opObj.find("signatures")) {
    if (!parseSignaturesArray(*sigsV, spec.numInputs, &spec.signatures, error, ctx + ".signatures")) return false;
  } else if (ovMode != OverrideMode::MATH || hasBodyJson || hasReduceJson) {
    if (ovMode == OverrideMode::MATH && (hasBodyJson || hasReduceJson) && !spec.signatures.empty()) {
      // Keep inherited signatures when patching math of an existing row unless dtypes explicitly changed.
      if (opObj.has("dtypes")) {
        spec.signatures.clear();
        addDefaultFloatSignatures(spec);
      }
    } else if (!entry.hasAuthoredNorm && !entry.hasAuthoredLoss && spec.normExpansion == NormExpansion::NONE) {
      addDefaultFloatSignatures(spec);
    }
  }

  // 9. Prepare SideLoadedDeclarableOp config for brand-new canonical ops.
  if (!entry.isOverride && !hasLegacyTuple) {
    entry.needsNewDeclarableOp = true;
    ops::SideLoadedOpConfig cfg;
    cfg.name = spec.name;
    cfg.numInputs = spec.numInputs;
    if (spec.composite != nullptr || entry.hasComposite) {
      cfg.numOutputs = std::max(1, entry.compositeGraph.realOutputs);
    } else if (!spec.outputs.empty()) {
      cfg.numOutputs = static_cast<int>(spec.outputs.size());
    } else if (entry.hasAuthoredLoss) {
      cfg.numOutputs = std::max(1, spec.lossReductionAuthored.outputCount);
    } else {
      cfg.numOutputs = 1;
    }
    int64_t numOutOverride = cfg.numOutputs;
    if (getIntField(opObj, "numOutputs", &numOutOverride) && numOutOverride >= 1) {
      cfg.numOutputs = static_cast<int>(numOutOverride);
    }
    getBoolField(opObj, "allowsInplace", &cfg.allowsInplace);
    cfg.minTArgs = 0;
    for (const auto& sc : spec.scalars) {
      if (sc.required) cfg.minTArgs = std::max(cfg.minTArgs, sc.tArgIndex + 1);
    }
    int64_t minT = cfg.minTArgs, minI = 0;
    if (getIntField(opObj, "minTArgs", &minT)) cfg.minTArgs = static_cast<int>(minT);
    if (getIntField(opObj, "minIArgs", &minI)) cfg.minIArgs = static_cast<int>(minI);
    cfg.traits = spec.traits;
    cfg.dtypeMask = spec.dtypes;
    cfg.category = spec.category;
    std::string srStr;
    if (getStringField(opObj, "shapeRule", &srStr)) {
      if (!parseShapeRuleName(srStr, &cfg.shapeRule)) return fail("unknown shapeRule '" + srStr + "'");
    }
    int64_t scaleNum = 1, scaleDen = 1, scaleOff = 0;
    if (getIntField(opObj, "lastAxisScaleNum", &scaleNum)) cfg.lastAxisScaleNum = scaleNum;
    if (getIntField(opObj, "lastAxisScaleDen", &scaleDen)) cfg.lastAxisScaleDen = scaleDen;
    if (getIntField(opObj, "lastAxisOffset", &scaleOff)) cfg.lastAxisOffset = scaleOff;
    std::string outDtStr;
    if (getStringField(opObj, "outputDtype", &outDtStr)) {
      if (!parseDataTypeName(outDtStr, &cfg.fixedOutputType)) return fail("unknown outputDtype '" + outDtStr + "'");
    }
    for (const auto& kos : spec.outputs) cfg.outputLikeInputs.push_back(kos.likeInput);
    entry.newOp.config = std::move(cfg);
    entry.newOp.aliases = spec.aliases;
  }

  entry.spec = std::move(spec);
  *out = std::move(entry);
  return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Public sentinel & lookup hooks for authored Norm / Loss programs
// ---------------------------------------------------------------------------

NormProgram sideLoadedNormProgramSentinel(int /*numParams*/) {
  NormProgram p;
  p.error = "sideLoadedNormProgramSentinel invoked directly without resolveSideLoadedNormProgram";
  return p;
}

LossElementProgram sideLoadedLossElementProgramSentinel() {
  LossElementProgram p;
  p.error = "sideLoadedLossElementProgramSentinel invoked directly without resolveSideLoadedLossElementProgram";
  return p;
}

NormProgram resolveSideLoadedNormProgram(const KernelSpec& row, int /*numParams*/) {
  auto& st = sideLoaderState();
  std::lock_guard<std::mutex> lock(st.authoredMutex);
  auto it = st.authoredNormByAuthority.find(row.sourceAuthority);
  if (it == st.authoredNormByAuthority.end() || it->second == nullptr) {
    NormProgram p;
    p.error = row.name + ": side-loaded NormProgram not found for authority '" + row.sourceAuthority + "'";
    return p;
  }
  return *it->second;
}

LossElementProgram resolveSideLoadedLossElementProgram(const KernelSpec& row) {
  auto& st = sideLoaderState();
  std::lock_guard<std::mutex> lock(st.authoredMutex);
  auto it = st.authoredLossByAuthority.find(row.sourceAuthority);
  if (it == st.authoredLossByAuthority.end() || it->second == nullptr) {
    LossElementProgram p;
    p.error = row.name + ": side-loaded LossElementProgram not found for authority '" + row.sourceAuthority + "'";
    return p;
  }
  return *it->second;
}

// ---------------------------------------------------------------------------
// Per-backend KernelTuning JSON v2 parser
// ---------------------------------------------------------------------------

namespace {

bool parseShapeBoundPair(const JsonValue& shapeObj, const char* key, int64_t* minOut, int64_t* maxOut,
                         std::string* error, const std::string& ctx) {
  const JsonValue* v = shapeObj.find(key);
  if (v == nullptr) return true;
  if (!v->isArray() || v->array.size() != 2) {
    if (error != nullptr) *error = ctx + "." + key + " must be a 2-element array [min, max]";
    return false;
  }
  const auto& lo = v->array[0];
  const auto& hi = v->array[1];
  if (!lo.isNull()) {
    if (!lo.isNumber()) {
      if (error != nullptr) *error = ctx + "." + key + "[0] must be an integer or null";
      return false;
    }
    *minOut = static_cast<int64_t>(lo.number);
  }
  if (!hi.isNull()) {
    if (!hi.isNumber()) {
      if (error != nullptr) *error = ctx + "." + key + "[1] must be an integer or null";
      return false;
    }
    *maxOut = static_cast<int64_t>(hi.number);
  }
  return true;
}

bool parseKernelTuningRuleJson(const JsonValue& obj, const std::string& bundleId, size_t idx, KernelTuningRule* out,
                               std::string* error) {
  const std::string ctx = "tunings[" + std::to_string(idx) + "]";
  auto fail = [&](const std::string& msg) {
    if (error != nullptr) *error = ctx + ": " + msg;
    return false;
  };
  if (!obj.isObject()) return fail("tuning entry must be a JSON object");

  KernelTuningRule rule;
  rule.bundleId = bundleId;
  if (!getStringField(obj, "id", &rule.id) || rule.id.empty()) {
    rule.id = bundleId + ":tuning[" + std::to_string(idx) + "]";
  }
  int64_t iv = 0;
  if (getIntField(obj, "priority", &iv)) rule.priority = static_cast<int>(iv);

  if (const JsonValue* mv = obj.find("match")) {
    if (!mv->isObject()) return fail("'match' must be an object");
    getStringField(*mv, "backend", &rule.match.backend);
    if (!getStringField(*mv, "device", &rule.match.devicePattern)) {
      getStringField(*mv, "devicePattern", &rule.match.devicePattern);
    }
    getStringField(*mv, "vendorId", &rule.match.vendorId);
    getStringField(*mv, "deviceId", &rule.match.deviceId);
    getStringField(*mv, "computeCap", &rule.match.computeCap);
    if (getIntField(*mv, "minSubgroupSize", &iv)) rule.match.minSubgroupSize = static_cast<int>(iv);
    if (getIntField(*mv, "maxSubgroupSize", &iv)) rule.match.maxSubgroupSize = static_cast<int>(iv);
    getStringField(*mv, "op", &rule.match.op);
    getStringField(*mv, "category", &rule.match.category);
    getStringField(*mv, "quantFormat", &rule.match.quantFormat);
    if (const JsonValue* dtv = mv->find("dtype")) {
      if (dtv->isString()) {
        rule.match.dtypes.push_back(dtv->string);
      } else if (dtv->isArray()) {
        for (const auto& elem : dtv->array) {
          if (!elem.isString()) return fail("match.dtype array elements must be strings");
          rule.match.dtypes.push_back(elem.string);
        }
      } else {
        return fail("match.dtype must be a string or array of strings");
      }
    }
    if (const JsonValue* dtsv = mv->find("dtypes")) {
      if (!dtsv->isArray()) return fail("match.dtypes must be an array of strings");
      for (const auto& elem : dtsv->array) {
        if (!elem.isString()) return fail("match.dtypes elements must be strings");
        rule.match.dtypes.push_back(elem.string);
      }
    }
    if (getIntField(*mv, "minNumel", &iv)) rule.match.minNumel = iv;
    if (getIntField(*mv, "maxNumel", &iv)) rule.match.maxNumel = iv;
    if (getIntField(*mv, "minRows", &iv)) rule.match.minRows = iv;
    if (getIntField(*mv, "maxRows", &iv)) rule.match.maxRows = iv;
    if (getIntField(*mv, "minCols", &iv)) rule.match.minCols = iv;
    if (getIntField(*mv, "maxCols", &iv)) rule.match.maxCols = iv;
    if (const JsonValue* sv = mv->find("shape")) {
      if (!sv->isObject()) return fail("match.shape must be an object");
      if (!parseShapeBoundPair(*sv, "numel", &rule.match.minNumel, &rule.match.maxNumel, error, ctx + ".match.shape"))
        return false;
      if (!parseShapeBoundPair(*sv, "rows", &rule.match.minRows, &rule.match.maxRows, error, ctx + ".match.shape"))
        return false;
      if (!parseShapeBoundPair(*sv, "m", &rule.match.minRows, &rule.match.maxRows, error, ctx + ".match.shape"))
        return false;
      if (!parseShapeBoundPair(*sv, "cols", &rule.match.minCols, &rule.match.maxCols, error, ctx + ".match.shape"))
        return false;
      if (!parseShapeBoundPair(*sv, "k", &rule.match.minCols, &rule.match.maxCols, error, ctx + ".match.shape"))
        return false;
    }
  }

  auto& cfg = rule.config;
  std::string singleLane;
  if (getStringField(obj, "lane", &singleLane) && !singleLane.empty()) {
    cfg.lanes.push_back(singleLane);
  }
  if (const JsonValue* lv = obj.find("lanes")) {
    if (!lv->isArray()) return fail("'lanes' must be an array of strings");
    for (const auto& elem : lv->array) {
      if (!elem.isString()) return fail("'lanes' elements must be strings");
      cfg.lanes.push_back(elem.string);
    }
  }

  auto parseScheduleFields = [&](const JsonValue& src) {
    int64_t v = 0;
    if (getIntField(src, "preferredWorkgroupSize", &v)) cfg.preferredWorkgroupSize = v;
    if (getIntField(src, "blockSize", &v)) cfg.preferredWorkgroupSize = v;
    if (getIntField(src, "maxWorkgroupSize", &v)) cfg.maxWorkgroupSize = v;
    if (getIntField(src, "positionsPerProgram", &v)) cfg.positionsPerProgram = v;
    if (getIntField(src, "minTileAxis", &v)) cfg.minTileAxis = v;
    if (getIntField(src, "reduceThreads", &v)) cfg.reduceThreads = static_cast<int>(v);
    if (getIntField(src, "reduceMaxBlocks", &v)) cfg.reduceMaxBlocks = static_cast<int>(v);
    if (getIntField(src, "scanThreads", &v)) cfg.scanThreads = static_cast<int>(v);
    if (getIntField(src, "scanSharedBytesBudget", &v)) cfg.scanSharedBytesBudget = v;
  };
  parseScheduleFields(obj);
  if (const JsonValue* sc = obj.find("schedule")) {
    if (!sc->isObject()) return fail("'schedule' must be an object");
    parseScheduleFields(*sc);
  }

  auto parseCudaOrTriton = [&](const JsonValue& src) -> bool {
    parseScheduleFields(src);
    int64_t v = 0;
    if (getIntField(src, "tileM", &v)) cfg.tileM = static_cast<int>(v);
    if (getIntField(src, "tileN", &v)) cfg.tileN = static_cast<int>(v);
    if (getIntField(src, "tileK", &v)) cfg.tileK = static_cast<int>(v);
    if (getIntField(src, "numWarps", &v)) cfg.numWarps = static_cast<int>(v);
    if (getIntField(src, "numStages", &v)) cfg.numStages = static_cast<int>(v);
    if (getIntField(src, "splitK", &v)) cfg.splitK = static_cast<int>(v);
    if (const JsonValue* ld = src.find("launchDims")) {
      if (!ld->isObject()) return fail("launchDims must be an object");
      if (!getStringField(*ld, "key", &cfg.launchDimsKey) || cfg.launchDimsKey.empty())
        return fail("launchDims requires a non-empty 'key'");
      if (getIntField(*ld, "x", &v) && v > 0) cfg.launchX = static_cast<unsigned int>(v);
      if (getIntField(*ld, "y", &v) && v > 0) cfg.launchY = static_cast<unsigned int>(v);
      if (getIntField(*ld, "z", &v) && v > 0) cfg.launchZ = static_cast<unsigned int>(v);
    }
    return true;
  };
  if (const JsonValue* cv = obj.find("cuda")) {
    if (!cv->isObject()) return fail("'cuda' must be an object");
    if (!parseCudaOrTriton(*cv)) return false;
  }
  if (const JsonValue* tv = obj.find("triton")) {
    if (!tv->isObject()) return fail("'triton' must be an object");
    if (!parseCudaOrTriton(*tv)) return false;
  }
  if (const JsonValue* vv = obj.find("vulkan")) {
    if (!vv->isObject()) return fail("'vulkan' must be an object");
    parseScheduleFields(*vv);
    int64_t v = 0;
    bool b = false;
    if (getIntField(*vv, "maxFusedOps", &v)) cfg.maxFusedOps = static_cast<int>(v);
    if (getIntField(*vv, "maxFusedExprWeight", &v)) cfg.maxFusedExprWeight = static_cast<int>(v);
    if (getIntField(*vv, "vecWidth", &v)) cfg.vecWidth = static_cast<int>(v);
    if (getBoolField(*vv, "subgroupPerRow", &b)) cfg.subgroupPerRow = b ? 1 : 0;
    if (getIntField(*vv, "tiledGemmMinTiles", &v)) cfg.tiledGemmMinTiles = static_cast<int>(v);
    if (getIntField(*vv, "tileM", &v)) cfg.tileM = static_cast<int>(v);
    if (getIntField(*vv, "tileN", &v)) cfg.tileN = static_cast<int>(v);
    if (getIntField(*vv, "tileK", &v)) cfg.tileK = static_cast<int>(v);
    if (getIntField(*vv, "convTileTier", &v)) cfg.convTileTier = static_cast<int>(v);
    if (getBoolField(*vv, "convWPack", &b)) cfg.convWPack = b ? 1 : 0;
  }
  if (const JsonValue* cpv = obj.find("cpu")) {
    if (!cpv->isObject()) return fail("'cpu' must be an object");
    parseScheduleFields(*cpv);
  }
  auto parsePolicyFields = [&](const JsonValue& src) -> bool {
    bool b = false;
    int64_t v = 0;
    std::string ps;
    if (getBoolField(src, "allowGraphCapture", &b)) cfg.allowGraphCapture = b ? 1 : 0;
    if (getStringField(src, "forceComputePrecision", &ps) && !ps.empty()) {
      const std::string up = toUpperAscii(ps);
      if (up == "F32" || up == "FP32" || up == "FLOAT" || up == "FLOAT32") {
        cfg.forceComputePrecision = 1;
      } else if (up == "AUTO") {
        cfg.forceComputePrecision = 0;
      } else {
        return fail("unsupported forceComputePrecision '" + ps + "' (expected AUTO or F32)");
      }
    } else if (getIntField(src, "forceComputePrecision", &v)) {
      cfg.forceComputePrecision = static_cast<int>(v);
    }
    if (getIntField(src, "workspaceBudgetBytes", &v)) cfg.workspaceBudgetBytes = v;
    if (getIntField(src, "workspaceBudgetMB", &v) && v >= 0) cfg.workspaceBudgetBytes = v * 1024LL * 1024LL;
    return true;
  };
  if (!parsePolicyFields(obj)) return false;
  if (const JsonValue* pv = obj.find("policy")) {
    if (!pv->isObject()) return fail("'policy' must be an object");
    if (!parsePolicyFields(*pv)) return false;
  }
  getStringField(obj, "deviceProfileOverride", &cfg.deviceProfileOverride);

  const std::string valErr = validateKernelTuningRule(rule);
  if (!valErr.empty()) return fail(valErr);

  *out = std::move(rule);
  return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Public Side-Loader API
// ---------------------------------------------------------------------------

SideLoadResult loadSideLoadedKernelSpecsFromJson(const std::string& jsonText, const std::string& sourceHint) {
  SideLoadResult res;
  registerBuiltinKernelSpecs();

  JsonValue root;
  std::string parseErr;
  if (!json::parseJson(jsonText, &root, &parseErr)) {
    res.error = parseErr;
    return res;
  }
  if (!root.isObject()) {
    res.error = "kernel spec bundle root must be a JSON object";
    return res;
  }
  int64_t schemaVersion = 1;
  if (getIntField(root, "schemaVersion", &schemaVersion) && schemaVersion != 1 && schemaVersion != 2) {
    res.error = "unsupported schemaVersion " + std::to_string(schemaVersion) + " (expected 1 or 2)";
    return res;
  }

  std::string bundleId;
  if (!getStringField(root, "bundleId", &bundleId) || bundleId.empty()) {
    bundleId = !sourceHint.empty() ? sourceHint : ("bundle-" + computeFnvHex(jsonText).substr(0, 12));
  }
  res.bundleId = bundleId;

  const JsonValue* opsV = root.find("ops");
  const JsonValue* tuningsV = root.find("tunings");
  const JsonValue* policiesV = root.find("policies");
  if (opsV != nullptr && !opsV->isArray()) {
    res.error = "bundle '" + bundleId + "' field 'ops' must be an array";
    return res;
  }
  if (tuningsV != nullptr && !tuningsV->isArray()) {
    res.error = "bundle '" + bundleId + "' field 'tunings' must be an array";
    return res;
  }
  if (policiesV != nullptr && !policiesV->isArray()) {
    res.error = "bundle '" + bundleId + "' field 'policies' must be an array";
    return res;
  }
  const bool hasOps = opsV != nullptr && !opsV->array.empty();
  const bool hasTunings = tuningsV != nullptr && !tuningsV->array.empty();
  const bool hasPolicies = policiesV != nullptr && !policiesV->array.empty();
  if (!hasOps && !hasTunings && !hasPolicies) {
    res.error = "bundle '" + bundleId + "' requires a non-empty 'ops', 'tunings', and/or 'policies' array";
    return res;
  }

  std::vector<KernelTuningRule> parsedTunings;
  if (hasTunings) {
    parsedTunings.reserve(tuningsV->array.size() + (hasPolicies ? policiesV->array.size() : 0));
    for (size_t i = 0; i < tuningsV->array.size(); ++i) {
      KernelTuningRule rule;
      std::string err;
      if (!parseKernelTuningRuleJson(tuningsV->array[i], bundleId, i, &rule, &err)) {
        res.error = err;
        return res;
      }
      parsedTunings.push_back(std::move(rule));
    }
  }
  if (hasPolicies) {
    const size_t baseIdx = parsedTunings.size();
    for (size_t i = 0; i < policiesV->array.size(); ++i) {
      KernelTuningRule rule;
      std::string err;
      if (!parseKernelTuningRuleJson(policiesV->array[i], bundleId, baseIdx + i, &rule, &err)) {
        res.error = err;
        return res;
      }
      parsedTunings.push_back(std::move(rule));
    }
  }

  const std::string canonicalText = json::canonicalJsonString(root);
  const std::string bundleDigest = computeFnvHex(canonicalText);

  auto& st = sideLoaderState();
  std::lock_guard<std::mutex> lock(st.mutex);

  for (const auto& active : st.activeBundles) {
    if (active.bundleId == bundleId) {
      res.error = "side-loaded bundle '" + bundleId + "' is already loaded (unload it first)";
      return res;
    }
  }

  // Phase 1: parse & stage every op without mutating OpRegistrator or KernelSpecRegistry.
  std::vector<StagedEntry> staged;
  if (hasOps) staged.reserve(opsV->array.size());
  std::set<std::string> bundleOpNames;
  std::deque<std::string> tempStringArena;
  uint64_t seqCursor = st.nextSpecSeq;

  if (hasOps) {
    for (size_t i = 0; i < opsV->array.size(); ++i) {
      StagedEntry entry;
      std::string err;
      if (!stageSingleOp(opsV->array[i], bundleId, seqCursor++, tempStringArena, &entry, &err,
                         "ops[" + std::to_string(i) + "]")) {
        res.error = err;
        return res;
      }
      if (!bundleOpNames.insert(entry.spec.name).second) {
        res.error = "bundle '" + bundleId + "' declares duplicate op '" + entry.spec.name + "'";
        return res;
      }
      staged.push_back(std::move(entry));
    }
  }

  // Phase 2: validate RowGraph row targets (each CALL node must name either an already-registered
  // row or an earlier op in this same bundle), materialize arena pointers for RowGraph / NormProgram /
  // LossElementProgram, and validate every KernelSpec atomically.
  const size_t rowGraphCheckpoint = st.rowGraphArena.size();
  const size_t strArenaCheckpoint = st.stringArena.size();
  const size_t normCheckpoint = st.normProgramArena.size();
  const size_t lossCheckpoint = st.lossProgramArena.size();
  std::vector<std::string> addedNormAuthorities;
  std::vector<std::string> addedLossAuthorities;

  auto rollbackStagingArenas = [&]() {
    {
      std::lock_guard<std::mutex> alock(st.authoredMutex);
      for (const auto& a : addedNormAuthorities) st.authoredNormByAuthority.erase(a);
      for (const auto& a : addedLossAuthorities) st.authoredLossByAuthority.erase(a);
    }
    st.rowGraphArena.resize(rowGraphCheckpoint);
    st.stringArena.resize(strArenaCheckpoint);
    st.normProgramArena.resize(normCheckpoint);
    st.lossProgramArena.resize(lossCheckpoint);
  };

  std::set<std::string> seenInBundle;
  for (auto& entry : staged) {
    auto checkRowGraphCalls = [&](const RowGraph& rg, const std::string& label) -> bool {
      for (size_t ni = 0; ni < rg.nodes.size(); ++ni) {
        const auto& n = rg.nodes[ni];
        if (n.nodeKind != RowGraphNode::Kind::CALL) continue;
        if (n.rowName == entry.spec.name) {
          res.error = label + ": node " + std::to_string(ni) + " cannot recursively call itself ('" + n.rowName + "')";
          return false;
        }
        if (seenInBundle.count(n.rowName) == 0 && KernelSpecRegistry::getInstance().find(n.rowName) == nullptr) {
          res.error = label + ": node " + std::to_string(ni) + " references unregistered row '" + n.rowName + "'";
          return false;
        }
      }
      return true;
    };

    if (entry.hasComposite) {
      if (!checkRowGraphCalls(entry.compositeGraph, entry.spec.name + ".composite")) {
        rollbackStagingArenas();
        return res;
      }
      // Re-intern opLabel in permanent arena.
      entry.compositeGraph.opLabel = st.internString(entry.compositeGraph.opLabel);
      st.rowGraphArena.push_back(entry.compositeGraph);
      entry.spec.composite = &st.rowGraphArena.back();
    }
    for (size_t ai = 0; ai < entry.compositeAlts.size(); ++ai) {
      if (!checkRowGraphCalls(entry.compositeAlts[ai],
                              entry.spec.name + ".compositeAlternatives[" + std::to_string(ai) + "]")) {
        rollbackStagingArenas();
        return res;
      }
      entry.compositeAlts[ai].opLabel = st.internString(entry.compositeAlts[ai].opLabel);
      st.rowGraphArena.push_back(entry.compositeAlts[ai]);
      entry.spec.compositeAlternatives.push_back(&st.rowGraphArena.back());
    }
    if (entry.hasAuthoredNorm) {
      st.normProgramArena.push_back(entry.authoredNorm);
      {
        std::lock_guard<std::mutex> alock(st.authoredMutex);
        st.authoredNormByAuthority[entry.spec.sourceAuthority] = &st.normProgramArena.back();
      }
      addedNormAuthorities.push_back(entry.spec.sourceAuthority);
    }
    if (entry.hasAuthoredLoss) {
      st.lossProgramArena.push_back(entry.authoredLoss);
      {
        std::lock_guard<std::mutex> alock(st.authoredMutex);
        st.authoredLossByAuthority[entry.spec.sourceAuthority] = &st.lossProgramArena.back();
      }
      addedLossAuthorities.push_back(entry.spec.sourceAuthority);
    }
    seenInBundle.insert(entry.spec.name);
  }

  // Validate overrides & pre-check new specs BEFORE mutating OpRegistrator.
  // For new ops, validate the standalone KernelSpec::validate() first (temporarily without descriptorHash)
  // so invalid JSON never pollutes OpRegistrator!
  for (const auto& entry : staged) {
    if (entry.needsNewDeclarableOp) {
      const std::string err = entry.spec.validate();
      if (!err.empty()) {
        rollbackStagingArenas();
        res.error = err;
        return res;
      }
    }
  }

  // Register any brand-new SideLoadedDeclarableOps into OpRegistrator so
  // validateAndPrepareSideLoadedSpec sees their live OpDescriptor/hash/traits.
  for (const auto& entry : staged) {
    if (!entry.needsNewDeclarableOp) continue;
    auto* op = new ops::SideLoadedDeclarableOp(entry.newOp.config);
    ops::OpRegistrator::getInstance().registerOperation(op);
    st.createdSideLoadedOpNames.insert(entry.newOp.config.name);
    for (const auto& alias : entry.newOp.aliases) {
      ops::OpRegistrator::getInstance().registerOperation(alias.c_str(), op);
      st.createdSideLoadedOpNames.insert(alias);
    }
  }

  // Run full registry validation on every entry.
  // Note: validateAndPrepareSideLoadedSpec calls KernelSpec::validate() which may call
  // resolveSideLoadedNormProgram / resolveSideLoadedLossElementProgram; release lock around
  // validation or keep a re-entrant-free design. Since resolveSideLoaded* acquires st.mutex,
  // we temporarily copy the needed pointers or avoid re-locking!
  // Wait: let's unlock st.mutex around validateAndPrepareSideLoadedSpec? Even cleaner:
  // move authoredNormByAuthority / authoredLossByAuthority behind their own dedicated mutex,
  // OR validate after unlocking! Let's check: st.mutex protects activeBundles and arenas.
  // Let's release st.mutex? No, keep validation clean by validating norm/loss directly or using
  // a separate mutex for authored program lookup!
  // (Handled below via authoredProgramMutex() — zero deadlock possible.)
  std::vector<sideload_detail::PreparedSideLoadedSpec> prepared;
  prepared.reserve(staged.size());
  for (const auto& entry : staged) {
    sideload_detail::PreparedSideLoadedSpec prep;
    prep.isOverride = entry.isOverride;
    prep.isLegacyOverride = entry.isLegacyOverride;
    prep.legacyFamily = entry.legacyFamily;
    prep.legacyOpNum = entry.legacyOpNum;
    std::string err;
    if (!sideload_detail::validateAndPrepareSideLoadedSpec(entry.spec, entry.isOverride, &prep.spec, &err)) {
      rollbackStagingArenas();
      res.error = err;
      return res;
    }
    prepared.push_back(std::move(prep));
  }

  if (!prepared.empty()) {
    std::string installErr;
    if (!sideload_detail::installSideLoadedBundleInRegistry(bundleId, prepared, &installErr)) {
      rollbackStagingArenas();
      res.error = installErr;
      return res;
    }
  }
  if (!parsedTunings.empty()) {
    std::string tuningErr;
    if (!registerKernelTuningBundle(bundleId, parsedTunings, &tuningErr)) {
      if (!prepared.empty()) {
        std::string ignoreErr;
        sideload_detail::removeSideLoadedBundleFromRegistry(bundleId, &ignoreErr);
      }
      rollbackStagingArenas();
      res.error = tuningErr;
      return res;
    }
  }

  st.nextSpecSeq = seqCursor;
  ActiveBundleMeta meta;
  meta.bundleId = bundleId;
  meta.sourceHint = sourceHint;
  meta.canonicalDigest = bundleDigest;
  meta.tuningCount = parsedTunings.size();
  for (const auto& prep : prepared) {
    meta.opNames.push_back(prep.spec.name);
    if (prep.isOverride) {
      ++meta.overriddenOps;
      if (prep.spec.identity == KernelIdentityKind::CANONICAL && prep.spec.descriptorHash != 0) {
        meta.overriddenHashes.push_back(prep.spec.descriptorHash);
      }
      if (prep.isLegacyOverride || prep.spec.identity == KernelIdentityKind::LEGACY) {
        const int fam = prep.isLegacyOverride ? prep.legacyFamily : prep.spec.legacyFamily;
        const int num = prep.isLegacyOverride ? prep.legacyOpNum : prep.spec.legacyOpNum;
        if (fam != graph::LEGACY_NOT_SET && num >= 0) meta.overriddenLegacy.emplace_back(fam, num);
      }
    } else {
      ++meta.newOps;
    }
  }

  res.loadedOps = prepared.size();
  res.newOps = meta.newOps;
  res.overriddenOps = meta.overriddenOps;
  st.activeBundles.push_back(std::move(meta));
  st.rebuildActiveSummariesLocked();
  st.generation.fetch_add(1, std::memory_order_release);
  ops::advanceOpRegistrationEpoch();
  res.ok = true;
  return res;
}

SideLoadResult loadSideLoadedKernelSpecsFromFile(const std::string& path) {
  SideLoadResult res;
  std::ifstream in(path);
  if (!in.is_open()) {
    res.error = "unable to open kernel spec file: " + path;
    return res;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return loadSideLoadedKernelSpecsFromJson(ss.str(), path);
}

SideLoadResult loadSideLoadedKernelSpecsFromPathList(const std::string& pathList) {
  SideLoadResult total;
  total.ok = true;
  if (pathList.empty()) return total;

#ifdef _WIN32
  const char sep = ';';
#else
  const char sep = ':';
#endif

  std::vector<std::string> files;
  std::stringstream ss(pathList);
  std::string item;
  while (std::getline(ss, item, sep)) {
    while (!item.empty() && std::isspace(static_cast<unsigned char>(item.front()))) item.erase(item.begin());
    while (!item.empty() && std::isspace(static_cast<unsigned char>(item.back()))) item.pop_back();
    if (item.empty()) continue;

    std::error_code ec;
    const std::filesystem::path p(item);
    if (!std::filesystem::exists(p, ec)) {
      total.ok = false;
      total.error = "kernel spec path does not exist: " + item;
      return total;
    }
    if (std::filesystem::is_directory(p, ec)) {
      std::vector<std::string> dirFiles;
      for (const auto& de : std::filesystem::directory_iterator(p, ec)) {
        if (de.is_regular_file(ec) && de.path().extension() == ".json") {
          dirFiles.push_back(de.path().string());
        }
      }
      std::sort(dirFiles.begin(), dirFiles.end());
      for (auto& f : dirFiles) files.push_back(std::move(f));
    } else {
      files.push_back(item);
    }
  }

  for (const auto& f : files) {
    SideLoadResult one = loadSideLoadedKernelSpecsFromFile(f);
    if (!one.ok) return one;
    total.loadedOps += one.loadedOps;
    total.newOps += one.newOps;
    total.overriddenOps += one.overriddenOps;
  }
  return total;
}

void autoLoadSideLoadedKernelSpecsFromEnv() {
  static std::once_flag envOnce;
  std::call_once(envOnce, []() {
    const char* envPath = std::getenv("SD_CUSTOM_KERNELS_PATH");
    if (envPath == nullptr || envPath[0] == '\0') return;
    const SideLoadResult res = loadSideLoadedKernelSpecsFromPathList(envPath);
    if (!res.ok) {
      THROW_EXCEPTION(("SD_CUSTOM_KERNELS_PATH side-load failed: " + res.error).c_str());
    }
  });
}

bool unloadSideLoadedKernelSpecBundle(const std::string& bundleId, std::string* error) {
  auto& st = sideLoaderState();
  std::lock_guard<std::mutex> lock(st.mutex);
  auto it = std::find_if(st.activeBundles.begin(), st.activeBundles.end(),
                         [&](const ActiveBundleMeta& m) { return m.bundleId == bundleId; });
  if (it == st.activeBundles.end()) {
    if (error != nullptr) *error = "unknown side-loaded bundle '" + bundleId + "'";
    return false;
  }
  const bool hadOps = !it->opNames.empty();
  if (hadOps && !sideload_detail::removeSideLoadedBundleFromRegistry(bundleId, error)) {
    return false;
  }
  unregisterKernelTuningBundle(bundleId);
  st.activeBundles.erase(it);
  st.rebuildActiveSummariesLocked();
  st.generation.fetch_add(1, std::memory_order_release);
  ops::advanceOpRegistrationEpoch();
  return true;
}

void resetSideLoadedKernelSpecs() {
  auto& st = sideLoaderState();
  std::lock_guard<std::mutex> lock(st.mutex);
  sideload_detail::resetSideLoadedBundlesInRegistry();
  resetKernelTunings();
  if (st.activeBundles.empty()) return;
  st.activeBundles.clear();
  st.rebuildActiveSummariesLocked();
  st.generation.fetch_add(1, std::memory_order_release);
  ops::advanceOpRegistrationEpoch();
}

std::string describeSideLoadedKernelSpecs() {
  auto& st = sideLoaderState();
  std::lock_guard<std::mutex> lock(st.mutex);
  std::ostringstream oss;
  oss << "sideLoadedBundles=" << st.activeBundles.size()
      << " activeOverrides=" << st.activeOverrideCount.load(std::memory_order_acquire)
      << " generation=" << st.generation.load(std::memory_order_acquire)
      << " digest=" << (st.combinedDigest.empty() ? "none" : st.combinedDigest)
      << " " << describeKernelTunings();
  for (const auto& b : st.activeBundles) {
    oss << "\nbundle id=" << b.bundleId << " ops=" << b.opNames.size()
        << " new=" << b.newOps << " overrides=" << b.overriddenOps
        << " tunings=" << b.tuningCount
        << " digest=" << b.canonicalDigest << " names=[";
    for (size_t i = 0; i < b.opNames.size(); ++i) {
      if (i > 0) oss << ',';
      oss << b.opNames[i];
    }
    oss << ']';
  }
  return oss.str();
}

bool hasAnySideLoadedOverride() noexcept {
  return sideLoaderState().activeOverrideCount.load(std::memory_order_acquire) > 0;
}

bool hasSideLoadedOverride(LongType descriptorHash) {
  auto& st = sideLoaderState();
  if (st.activeOverrideCount.load(std::memory_order_acquire) == 0) return false;
  std::lock_guard<std::mutex> lock(st.mutex);
  return st.activeOverriddenHashes.count(descriptorHash) > 0;
}

bool hasSideLoadedLegacyOverride(int legacyFamily, int legacyOpNum) {
  auto& st = sideLoaderState();
  if (st.activeOverrideCount.load(std::memory_order_acquire) == 0) return false;
  std::lock_guard<std::mutex> lock(st.mutex);
  return st.activeOverriddenLegacy.count(std::make_pair(legacyFamily, legacyOpNum)) > 0;
}

uint64_t sideLoadedGeneration() noexcept {
  return sideLoaderState().generation.load(std::memory_order_acquire);
}

std::string sideLoadedCatalogDigest() {
  auto& st = sideLoaderState();
  std::lock_guard<std::mutex> lock(st.mutex);
  return st.combinedDigest;
}

sd::Status executeSideLoadedOpEager(LongType descriptorHash, graph::Context& block) {
  registerBuiltinKernelSpecs();
  const EagerIdentity identity = eagerOpIdentity(descriptorHash);
  if (!identity.rejection.empty()) {
    const std::string msg = "side-loaded eager execution rejected: " + identity.rejection;
    if (block.launchContext() != nullptr && block.launchContext()->errorReference() != nullptr) {
      block.launchContext()->errorReference()->setErrorCode(static_cast<int>(sd::Status::KERNEL_FAILURE));
      block.launchContext()->errorReference()->setErrorMessage(msg);
    }
    return sd::Status::KERNEL_FAILURE;
  }

  std::vector<NDArray*> outputs;
  if (block.isFastPath()) {
    outputs = block.fastpath_out();
  } else if (block.getVariableSpace() != nullptr) {
    auto* vs = block.getVariableSpace();
    for (int i = 0; vs->hasVariable(block.nodeId(), i); ++i) {
      auto* var = vs->getVariable(block.nodeId(), i);
      if (var != nullptr && var->getNDArray() != nullptr) outputs.push_back(var->getNDArray());
    }
  }

  EagerInvocation call(identity, block, outputs, graph::SOURCE_CONSTANT, &block.randomGenerator());
  const std::string err = reference::evaluateEagerCallOnReferenceLane(call);
  if (!err.empty()) {
    const std::string msg = "side-loaded op '" + identity.opName + "' eager execution failed: " + err;
    if (block.launchContext() != nullptr && block.launchContext()->errorReference() != nullptr) {
      block.launchContext()->errorReference()->setErrorCode(static_cast<int>(sd::Status::KERNEL_FAILURE));
      block.launchContext()->errorReference()->setErrorMessage(msg);
    }
    return sd::Status::KERNEL_FAILURE;
  }
  return sd::Status::OK;
}

}  // namespace kernelspec
}  // namespace sd
