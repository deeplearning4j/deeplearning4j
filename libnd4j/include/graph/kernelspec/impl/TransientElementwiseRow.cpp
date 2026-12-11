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

#include <graph/kernelspec/TransientElementwiseRow.h>

#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <graph/kernelspec/ReduceContract.h>
#include <helpers/helper_hash.h>
#include <ops/declarable/OpDescriptor.h>

#include <cmath>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <tuple>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

std::string transientRowName(ExprOp op, int arity, DataType storage) {
  std::ostringstream name;
  name << "__transient_elementwise_op" << static_cast<int>(op) << "_arity" << arity << "_dtype"
       << static_cast<int>(storage);
  return name.str();
}

using TransientKey = std::tuple<ExprOp, int, DataType>;
// (op, storage, target) -- target is only meaningful for CONVERT/BITCAST;
// every other op is keyed with target == DataType::UNKNOWN.
using PrimitiveKey = std::tuple<ExprOp, DataType, DataType>;
// (TensorRowGroup, storage) -- declared here (ahead of TensorRowGroup's own
// definition further below) only as the plain int half of the key; the enum
// class itself is forward-declared next to it so this map's key type does
// not need TensorRowGroup's full definition at this point in the file.
enum class TensorRowGroup : int;
using TensorGroupKey = std::pair<TensorRowGroup, DataType>;

// Every transient row, by (op, arity, storage), by (op, storage, target), by
// (TensorRowGroup, storage), by its unique name and by its synthetic
// descriptorHash. All five indexes hold the same process-lifetime pointers.
struct TransientRows {
  std::mutex mutex;
  std::map<TransientKey, KernelSpec*> byKey;
  std::map<PrimitiveKey, KernelSpec*> byPrimitiveKey;
  std::map<TensorGroupKey, KernelSpec*> byTensorGroupKey;
  std::map<std::pair<int, DataType>, KernelSpec*> byWidthKey;
  std::map<int, KernelSpec*> byDerivedKey;
  std::map<std::string, KernelSpec*> byName;
  std::map<int64_t, KernelSpec*> byHash;
};

TransientRows& transientRows() {
  static TransientRows rows;
  return rows;
}

// Indexes `owned` by its name, its program identity (ADR-0194 section 6d, R-1: programIdentityName). A name a
// registered row or another transient row already holds THROWs: a second row under one name would be keyed as the
// first.
void indexTransientName(TransientRows& rows, KernelSpec* owned) {
  if (KernelSpecRegistry::getInstance().find(owned->name) != nullptr) {
    const std::string message = "transient row " + owned->name + " names a registered row";
    THROW_EXCEPTION(message.c_str());
  }
  if (!rows.byName.emplace(owned->name, owned).second) {
    const std::string message = "transient row " + owned->name + " names another transient row";
    THROW_EXCEPTION(message.c_str());
  }
}

// A deterministic 64-bit hash of `seed`, reusing the exact HashHelper every
// registered op's own descriptorHash is computed with (OpDescriptor.cpp), so
// a transient row's hash lands in the same space a real op's hash would --
// never a reserved bit pattern this file would have to prove disjoint from
// HashHelper's own output range by construction. Collision-safety instead
// comes from the caller (assignSyntheticDescriptorHash below), which checks
// the one registry a resolved hash is ever looked up against
// (KernelSpecRegistry::find) plus this file's own byHash index, and salts the
// seed until both report nothing -- a cheap, verified guarantee instead of an
// unverifiable one.
int64_t hashOf(const std::string& seed) {
  std::string mutableSeed = seed;
  return ops::HashHelper::getInstance().getLongHash(mutableSeed);
}

// Stamps `row.descriptorHash` with a value KernelSpecRegistry::find() and
// this file's own byHash index both currently resolve to nothing, so the
// value can never collide with a real registered op's hash or with another
// transient row's hash (`rows.mutex` is already held by every caller, so the
// byHash probe below is race-free against a concurrent assignment). Must
// never assign 0: KernelSpec::descriptorHash defaults to 0 for a row that was
// never given one (TransientElementwiseRow.h's own "defaults to CANONICAL/
// opHash==0" contract for a row dispatched only by pointer), so 0 staying
// unassigned keeps that default meaningful for every OTHER transient row
// built before this change and still dispatched purely by pointer.
void assignSyntheticDescriptorHash(TransientRows& rows, KernelSpec& row, const std::string& seed) {
  std::string candidateSeed = seed;
  int64_t candidate = hashOf(candidateSeed);
  while (candidate == 0 || KernelSpecRegistry::getInstance().find(candidate) != nullptr ||
         rows.byHash.find(candidate) != rows.byHash.end()) {
    candidateSeed += "#";
    candidate = hashOf(candidateSeed);
  }
  row.descriptorHash = candidate;
  rows.byHash.emplace(candidate, &row);
}

// Equal element for element, a NaN equal to a NaN (a sample value or TArg of NaN is the same content as itself).
bool sameSampleDoubles(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (!(a[i] == b[i] || (std::isnan(a[i]) && std::isnan(b[i])))) return false;
  return true;
}

// The first field in which `offered` differs from `adopted` (the row adoptTransientRow adopted earlier under the
// same name), or "" when they agree. adoptTransientRow adopts a composite row only, so these are every field such a
// row states: its placement (category, traits, dtype mask, input count), its program (the composite and its
// alternatives, by RowGraph identity -- each is a static table entry) and its sample (input shapes and values,
// literal integer inputs, default iArgs, the TArg / BArg / SArg / DArg sample and the output shapes).
static bool sameLiteralInputs(const std::vector<LiteralIntInputSpec>& adopted,
                              const std::vector<LiteralIntInputSpec>& offered) {
  if (adopted.size() != offered.size()) return false;
  for (size_t i = 0; i < adopted.size(); ++i) {
    const LiteralIntInputSpec& a = adopted[i];
    const LiteralIntInputSpec& b = offered[i];
    if (a.operandIndex != b.operandIndex || a.values != b.values || a.dtype != b.dtype || a.shape != b.shape ||
        a.atProbeDType != b.atProbeDType)
      return false;
  }
  return true;
}

std::string adoptedRowContentDifference(const KernelSpec& adopted, const KernelSpec& offered) {
  if (adopted.category != offered.category) return "category";
  if (adopted.traits != offered.traits) return "traits";
  if (adopted.dtypes != offered.dtypes) return "dtypes";
  if (adopted.numInputs != offered.numInputs) return "numInputs";
  if (adopted.composite != offered.composite) return "composite";
  if (adopted.compositeAlternatives != offered.compositeAlternatives) return "compositeAlternatives";
  if (adopted.sampleInputShapes != offered.sampleInputShapes) return "sampleInputShapes";
  if (adopted.alternativeSampleInputShapes != offered.alternativeSampleInputShapes)
    return "alternativeSampleInputShapes";
  if (adopted.alternativeSampleIArgs != offered.alternativeSampleIArgs) return "alternativeSampleIArgs";
  if (adopted.alternativeSampleBArgs != offered.alternativeSampleBArgs) return "alternativeSampleBArgs";
  if (adopted.alternativeSampleSArgs != offered.alternativeSampleSArgs) return "alternativeSampleSArgs";
  if (adopted.alternativeSampleLiterals.size() != offered.alternativeSampleLiterals.size())
    return "alternativeSampleLiterals";
  for (size_t s = 0; s < adopted.alternativeSampleLiterals.size(); ++s)
    if (!sameLiteralInputs(adopted.alternativeSampleLiterals[s], offered.alternativeSampleLiterals[s]))
      return "alternativeSampleLiterals";
  if (adopted.alternativeSampleTArgs.size() != offered.alternativeSampleTArgs.size()) return "alternativeSampleTArgs";
  for (size_t s = 0; s < adopted.alternativeSampleTArgs.size(); ++s)
    if (!sameSampleDoubles(adopted.alternativeSampleTArgs[s], offered.alternativeSampleTArgs[s]))
      return "alternativeSampleTArgs";
  if (adopted.sampleOperandRelations.size() != offered.sampleOperandRelations.size()) return "sampleOperandRelations";
  for (size_t r = 0; r < adopted.sampleOperandRelations.size(); ++r) {
    const SampleOperandRelation& a = adopted.sampleOperandRelations[r];
    const SampleOperandRelation& b = offered.sampleOperandRelations[r];
    if (a.operand != b.operand || a.of != b.of || a.period != b.period || a.phase != b.phase ||
        !sameSampleDoubles({a.offset}, {b.offset}) || a.wholeSlices != b.wholeSlices)
      return "sampleOperandRelations";
  }
  if (adopted.sampleInputValues.size() != offered.sampleInputValues.size()) return "sampleInputValues";
  for (size_t i = 0; i < adopted.sampleInputValues.size(); ++i)
    if (!sameSampleDoubles(adopted.sampleInputValues[i], offered.sampleInputValues[i])) return "sampleInputValues";
  if (!sameLiteralInputs(adopted.literalIntInputs, offered.literalIntInputs)) return "literalIntInputs";
  if (adopted.iArgDefaults.size() != offered.iArgDefaults.size()) return "iArgDefaults";
  for (size_t i = 0; i < adopted.iArgDefaults.size(); ++i) {
    const IArgParamSpec& a = adopted.iArgDefaults[i];
    const IArgParamSpec& b = offered.iArgDefaults[i];
    if (a.name != b.name || a.iArgIndex != b.iArgIndex || a.defaultValue != b.defaultValue ||
        a.isLayoutArg != b.isLayoutArg || a.typeOfCode != b.typeOfCode || a.codeOfType != b.codeOfType)
      return "iArgDefaults";
  }
  if (!sameSampleDoubles(adopted.sampleTArgs, offered.sampleTArgs)) return "sampleTArgs";
  if (adopted.sampleBArgs != offered.sampleBArgs) return "sampleBArgs";
  if (adopted.sampleStringArgs != offered.sampleStringArgs) return "sampleStringArgs";
  if (adopted.sampleDTypeArgumentCount != offered.sampleDTypeArgumentCount) return "sampleDTypeArgumentCount";
  if (adopted.sampleOutputShapes != offered.sampleOutputShapes) return "sampleOutputShapes";
  if (adopted.sampleOutputTypes != offered.sampleOutputTypes) return "sampleOutputTypes";
  return "";
}

}  // namespace

const KernelSpec* resolvedRowByName(const std::string& name) {
  {
    TransientRows& rows = transientRows();
    std::lock_guard<std::mutex> lock(rows.mutex);
    auto found = rows.byName.find(name);
    if (found != rows.byName.end()) return found->second;
  }
  return KernelSpecRegistry::getInstance().find(name);
}

const KernelSpec* resolvedRowByHash(int64_t hash) {
  TransientRows& rows = transientRows();
  std::lock_guard<std::mutex> lock(rows.mutex);
  auto found = rows.byHash.find(hash);
  return found != rows.byHash.end() ? found->second : nullptr;
}

const KernelSpec* adoptTransientRow(KernelSpec row) {
  if (row.name.empty()) THROW_EXCEPTION("adoptTransientRow: a transient row needs a name");
  if (KernelSpecRegistry::getInstance().find(row.name) != nullptr) {
    const std::string message = "adoptTransientRow: " + row.name + " names a registered row";
    THROW_EXCEPTION(message.c_str());
  }
  // A composite is the one program whose content adoptedRowContentDifference can compare (a RowGraph by identity);
  // a body or a reduction triple has no such comparison, so a second adopt could not tell a stale row from its twin.
  if (row.composite == nullptr || row.hasBody || row.reduction.present) {
    const std::string message = "adoptTransientRow: " + row.name +
                                " must be a composite row (a RowGraph program, no body and no reduction triple)";
    THROW_EXCEPTION(message.c_str());
  }
  // The check KernelSpecRegistry::add runs on every registered row, which a transient row never reaches.
  const std::string defect = row.validate();
  if (!defect.empty()) {
    const std::string message = "adoptTransientRow: " + defect;
    THROW_EXCEPTION(message.c_str());
  }
  TransientRows& rows = transientRows();
  std::lock_guard<std::mutex> lock(rows.mutex);
  auto found = rows.byName.find(row.name);
  if (found != rows.byName.end()) {
    const std::string difference = adoptedRowContentDifference(*found->second, row);
    if (!difference.empty()) {
      const std::string message =
          "adoptTransientRow: " + row.name + " was adopted earlier with a different " + difference;
      THROW_EXCEPTION(message.c_str());
    }
    return found->second;
  }
  KernelSpec* owned = new KernelSpec(std::move(row));
  assignSyntheticDescriptorHash(rows, *owned, owned->name);
  indexTransientName(rows, owned);
  return owned;
}

const KernelSpec* transientElementwiseRow(ExprOp op, int arity, DataType storage) {
  if (arity != 1 && arity != 2) THROW_EXCEPTION("transientElementwiseRow: arity must be 1 (unary) or 2 (binary)");

  TransientRows& rows = transientRows();
  const TransientKey key{op, arity, storage};
  std::lock_guard<std::mutex> lock(rows.mutex);
  auto found = rows.byKey.find(key);
  if (found != rows.byKey.end()) return found->second;

  // The same float-only signature convention every minimal builtin
  // elementwise row uses (KernelSpecBuiltinRegistration.h's
  // builtinNativeFloatSignature, not reused directly here: that header is
  // documented internal to the builtin catalog translation units).
  KernelTypeSignature signature;
  signature.inputs.assign(static_cast<size_t>(arity), KDT_FLOAT_TYPES);
  signature.output = KDT_FLOAT_TYPES;
  signature.bodyDescribes = true;

  const bool unary = arity == 1;
  KernelSpecBuilder builder(transientRowName(op, arity, storage));
  builder.category(unary ? KernelCategory::UNARY_ELEMENTWISE : KernelCategory::BINARY_ELEMENTWISE)
      .traits(unary ? (ops::OP_TRAIT_UNARY_ELEMENTWISE | ops::OP_TRAIT_FULLY_WRITING)
                    : (ops::OP_TRAIT_BINARY_ELEMENTWISE | ops::OP_TRAIT_FULLY_WRITING))
      .inputs(arity)
      .dtypes(KDT_FLOAT_TYPES)
      .signature(signature)
      .body([op, unary](ExprGraph& g) -> Expr {
        return unary ? g.unary(op, g.input(0)) : g.binary(op, g.input(0), g.input(1));
      });

  KernelSpec* owned = new KernelSpec(builder.build());
  assignSyntheticDescriptorHash(rows, *owned, transientRowName(op, arity, storage));
  rows.byKey.emplace(key, owned);
  indexTransientName(rows, owned);
  return owned;
}

namespace {

std::string transientPrimitiveRowName(ExprOp op, DataType storage, DataType target) {
  std::ostringstream name;
  name << "__transient_primitive_op" << static_cast<int>(op) << "_dtype" << static_cast<int>(storage);
  if (target != DataType::UNKNOWN) name << "_to" << static_cast<int>(target);
  return name.str();
}

// The numeric (non-boolean, non-target-dtype) mask every primitive outside
// the explicit special cases below declares for both its inputs and its
// output: derived from the SAME two predicates the framework's own integral-
// promotion/rejection walk reads (KernelExpr.h), never a hand-picked list.
uint32_t primitiveNumericMask(ExprOp op) {
  if (exprOpIsIntegralOnly(op)) return KDT_INTEGER_TYPES;
  if (exprOpHasIntegralMeaning(op)) return KDT_COMMON_TYPES;
  return KDT_FLOAT_TYPES;
}

// One isolating KernelSpec body per op family. `storage`/`target` are only
// read where the op itself cares (leaves, CONVERT/BITCAST); every ordinary
// unary/binary/ternary math op ignores them (its signature already pins the
// dtype class through primitiveNumericMask).
struct PrimitiveShape {
  KernelCategory category = KernelCategory::UNARY_ELEMENTWISE;
  int arity = 1;
  // inputMask[i] applies to declared input i; condInputIndex (if >= 0) is
  // instead typed KDT_BOOL regardless of what inputMask says for that slot.
  uint32_t inputMask = 0;
  int condInputIndex = -1;
  uint32_t outputMask = 0;
  std::function<Expr(ExprGraph&)> body;
  // The row's signatures when they are not the uniform "every input and the
  // output share one value type" shape transientPrimitiveRow derives from the
  // masks above: a predicate's (BOOL output independent of the compared type)
  // or a selection's (a condition typed apart from the value).
  std::vector<KernelTypeSignature> signatures;
  // The body reads an input off the output's own position (INPUT_SHIFTED):
  // the row states KernelSpec::usesOffsetRead and OP_TRAIT_OFFSET_READ, as
  // KernelExpr.h requires of every row whose body uses that leaf.
  bool offsetRead = false;
};

// One signature whose output type is pinned apart from the type the body
// computes on: the inputs share one storage type out of `values`, the output
// is any type of `output`. The default SAME_AS_INPUT0 output rule answers
// "the output has input 0's type" whatever `output` says, so a row left on it
// is never matched for a (T, T) -> U call (every lane declines it with
// "declares no signature") and its sample output is allocated at T
// (KernelLaneCoverage.cpp's resolveProbeOutputType).
KernelTypeSignature independentOutputSignature(int arity, uint32_t values, uint32_t output,
                                               KernelComputeType compute) {
  KernelTypeSignature signature;
  signature.inputs.assign(static_cast<size_t>(arity), values);
  signature.output = output;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.independentOutputType = true;
  signature.compute = compute;
  signature.bodyDescribes = true;
  return signature;
}

// The signatures of a body that computes on `inputs` and stores into `output`
// independently of them, split by compute class the way every registered row
// states it (KernelSpecOpTable.cpp's predicateSignature, as binaryPredicateRow
// applies it): float and bool storage reads in NATIVE_FLOAT (a bool reads 0
// or 1 exactly), integer storage computes in its own type (INTEGRAL).
std::vector<KernelTypeSignature> independentOutputSignatures(int arity, uint32_t inputs, uint32_t output) {
  std::vector<KernelTypeSignature> signatures;
  const uint32_t integerValues = inputs & KDT_INTEGER_TYPES;
  const uint32_t otherValues = inputs & ~static_cast<uint32_t>(KDT_INTEGER_TYPES);
  if (otherValues != 0)
    signatures.push_back(independentOutputSignature(arity, otherValues, output, KernelComputeType::NATIVE_FLOAT));
  if (integerValues != 0)
    signatures.push_back(independentOutputSignature(arity, integerValues, output, KernelComputeType::INTEGRAL));
  return signatures;
}

// A predicate's signatures over `inputs`: the inputs share one storage type
// and the output is BOOL, independent of it.
std::vector<KernelTypeSignature> predicateSignatures(int arity, uint32_t inputs) {
  return independentOutputSignatures(arity, inputs, KDT_BOOL);
}

// Whether an ExprOp::BITCAST primitive cell over `from` storage stores into
// `target` (UNKNOWN: the op's own result type, kspecBitcastResultType): a
// float's integer pattern stores into either integer type of that width (the
// modular same-width store), an integer reaches only its IEEE float. This is
// the primitive applied to a COMPUTED value, not the registered bitcast row:
// that row reinterprets stored elements as an identity copy over storage views
// (RowDispatchSelect.cpp's describeBitcastElementwise, ADR-0141 "A
// storage-view operand") and contains no BITCAST node.
//
// A HALF / BFLOAT16 source has no cell here. BITCAST reinterprets the value
// the program computes in, and no program computes in a narrow float
// (bindTypes widens it to FLOAT32 on load): the op over such an operand yields
// the FLOAT32 pattern of the widened value, which no 16-bit type holds.
bool bitcastPairSupported(DataType from, DataType target) {
  const DataType result = kspecBitcastResultType(from);
  if (result == DataType::UNKNOWN) return false;
  const ElementTypeInfo& source = elementTypeInfo(from);
  if (source.isNarrowFloat()) return false;
  if (target == DataType::UNKNOWN || target == result) return true;
  const ElementTypeInfo& stored = elementTypeInfo(target);
  return source.isFloat() && stored.isInteger() && stored.storageBits == source.storageBits;
}

// A selection's signatures over `values`, one per value type, as the
// registered select row states them (KernelSpecOpTable.cpp's
// selectionSignature / integralSelectionSignature): x, y and z share the one
// value type, the condition is a declared predicate read in its own type
// (BOOL, or the value type the sample binds every operand to), and an integer
// or bool value computes INTEGRAL.
std::vector<KernelTypeSignature> selectionSignatures(uint32_t values) {
  std::vector<KernelTypeSignature> signatures;
  for (uint32_t value = 1; value != 0 && value <= values; value <<= 1) {
    if ((values & value) == 0) continue;
    KernelTypeSignature signature;
    signature.inputs.assign(3, value);
    signature.inputs[0] = static_cast<uint32_t>(KDT_BOOL) | value;
    signature.sameInputTypes = false;
    signature.output = value;
    signature.outputRule = KernelOutputRule::ANY_IN_MASK;
    signature.predicateInputs = 1u << 0;
    if ((value & KDT_FLOAT_TYPES) == 0) signature.compute = KernelComputeType::INTEGRAL;
    signature.bodyDescribes = true;
    signatures.push_back(std::move(signature));
  }
  return signatures;
}

// Builds `op`'s isolating body/category/arity/signature. Returns false (and
// leaves `out` unspecified) for an op transientPrimitiveRowSupported excludes
// -- see that function's own doc comment for the current list and why.
bool planPrimitiveShape(ExprOp op, DataType storage, DataType target, PrimitiveShape& out) {
  const uint32_t numeric = primitiveNumericMask(op);
  switch (op) {
    // ---- leaves: arity 1, the declared input is a pure shape carrier ----
    case ExprOp::INPUT:
      out = {KernelCategory::UNARY_ELEMENTWISE, 1, numeric, -1, numeric,
             [](ExprGraph& g) -> Expr { return g.input(0); }};
      return true;
    case ExprOp::SCALAR_PARAM:
      out = {KernelCategory::UNARY_ELEMENTWISE, 1, numeric, -1, numeric,
             [](ExprGraph& g) -> Expr { return g.scalarParam(0); }};
      return true;
    case ExprOp::CONST_F:
      out = {KernelCategory::UNARY_ELEMENTWISE, 1, numeric, -1, numeric,
             [](ExprGraph& g) -> Expr { return g.c(1.0); }};
      return true;
    case ExprOp::POSITION_WORD:
      out = {KernelCategory::UNARY_ELEMENTWISE, 1, numeric, -1, numeric,
             [](ExprGraph& g) -> Expr { return g.positionWord(0); }};
      return true;
    case ExprOp::OUTPUT_COORD:
      out = {KernelCategory::UNARY_ELEMENTWISE, 1, numeric, -1, numeric,
             [](ExprGraph& g) -> Expr { return g.outputCoord(0); }};
      return true;
    // OUTPUT_EXTENT: the sum of the two axes' extents of the row's own [uniformRows, uniformCols] sample, one
    // named from the front (axis 0) and one from the end (axis -1), so a lane that resolves either encoding
    // wrongly -- or both onto one axis -- answers a different value than the reference lane. The ADD is the
    // only arithmetic and every lane maps it.
    case ExprOp::OUTPUT_EXTENT:
      out = {KernelCategory::UNARY_ELEMENTWISE, 1, numeric, -1, numeric, [](ExprGraph& g) -> Expr {
               return g.binary(ExprOp::ADD, g.outputExtent(0), g.outputExtent(-1));
             }};
      return true;
    // SCALAR_INTEGRAL / INPUT_EXTENT / ARG_PARAM: RowDispatchSelect's resolveCallScalars restates INPUT_EXTENT and
    // ARG_PARAM into SCALAR_INTEGRAL(0) in describeMap before any lane admits or emits it, so every lane is probed
    // on its real call-scalar restatement and SCALAR_INTEGRAL path.
    case ExprOp::SCALAR_INTEGRAL:
    case ExprOp::INPUT_EXTENT:
      out = {KernelCategory::UNARY_ELEMENTWISE, 1, numeric, -1, numeric, [](ExprGraph& g) -> Expr {
               return g.inputExtent(0, 0);
             }};
      return true;
    case ExprOp::ARG_PARAM:
      out = {KernelCategory::UNARY_ELEMENTWISE, 1, numeric, -1, numeric, [](ExprGraph& g) -> Expr {
               return g.argParam(ExprArgSource::IARG, 0);
             }};
      return true;
    // INPUT_GATHER: identity gather over the row's own [uniformRows,
    // uniformCols] sample shape (ReferenceSampleInstance.h's ProbeExtents --
    // every UNARY/BINARY/TERNARY_ELEMENTWISE sample is rank 2), one
    // outputCoord() per axis so a validly-shaped sample never reads out of
    // range (ExprOp::INPUT_GATHER's own doc comment: an out-of-range
    // coordinate is the caller's responsibility, never the leaf's).
    case ExprOp::INPUT_GATHER:
      out = {KernelCategory::UNARY_ELEMENTWISE, 1, numeric, -1, numeric, [](ExprGraph& g) -> Expr {
               return g.inputGather(0, {g.outputCoord(0), g.outputCoord(1)});
             }};
      return true;
    // INPUT_LAST_AXIS_AT: the row's own [uniformRows, uniformCols] sample read at ONE column to the right, wrapping
    // (j + 1) mod extent, the coordinate built from OUTPUT_COORD(-1) and OUTPUT_EXTENT(-1) in INT64 -- a lane that
    // resolves the resolved gather's coordinate wrongly, or an extent that is not the output's last, answers a
    // different value than the reference lane. Like INPUT_GATHER the declared input is read only through the leaf,
    // so it is placed GATHERED (transientPrimitiveRow); the central dispatcher resolves the leaf into an INPUT_GATHER
    // over the sample's two axes before any lane walks the body.
    case ExprOp::INPUT_LAST_AXIS_AT:
      out = {KernelCategory::UNARY_ELEMENTWISE, 1, numeric, -1, numeric, [](ExprGraph& g) -> Expr {
               const auto scoped = [&g](Expr node) {
                 g.setNodePolicy(node, DataType::INT64, false);
                 return node;
               };
               const Expr next = scoped(g.binary(ExprOp::ADD, scoped(g.outputCoord(-1)), scoped(g.c(1.0))));
               const Expr extent = scoped(g.outputExtent(-1));
               const Expr whole = scoped(g.binary(ExprOp::MUL, scoped(g.binary(ExprOp::DIV, next, extent)), extent));
               return g.inputLastAxisAt(0, scoped(g.binary(ExprOp::SUB, next, whole)));
             }};
      return true;
    case ExprOp::INPUT_SHIFTED:
      out = {KernelCategory::UNARY_ELEMENTWISE, 1, numeric, -1, numeric,
             [](ExprGraph& g) -> Expr { return g.inputShifted(0, 1); }};
      // Without the declaration the central dispatcher never rewrites the
      // leaf into its extra operand (RowDispatchSelect.cpp's describeMap is
      // gated on usesOffsetRead) and every lane declines the raw leaf: "never
      // walks INPUT_SHIFTED: the central dispatcher rewrites it".
      out.offsetRead = true;
      return true;

    // ---- control flow: BOUNDED_LOOP/LOOP_CARRIED/LOOP_RESULT are
    // inseparable (LOOP_CARRIED only has meaning inside a BOUNDED_LOOP body,
    // LOOP_RESULT only reads a BOUNDED_LOOP's own output) -- one row probes
    // all three, each reported under its own primitive name against this
    // SAME row name. A 3-iteration counter started from the input, "still
    // open" while the carried value is still below the input: a real,
    // bounded, per-element masked loop, not a degenerate always-false one. ----
    case ExprOp::BOUNDED_LOOP:
    case ExprOp::LOOP_CARRIED:
    case ExprOp::LOOP_RESULT:
      out = {KernelCategory::UNARY_ELEMENTWISE, 1, numeric, -1, numeric, [](ExprGraph& g) -> Expr {
               Expr seed = g.input(0);
               ExprGraph body;
               Expr carried = body.loopCarried(0);
               Expr next = body.binary(ExprOp::ADD, carried, body.c(1.0));
               // Self-contained (no outer-graph reference): stops once the
               // carried value reaches 2, strictly before the cap of 3, so
               // both the "still open -> false" path and the cap itself are
               // real (never-taken) possibilities a lane must still admit.
               Expr stillOpen = body.binary(ExprOp::CMP_LT, carried, body.c(2.0));
               body.setRoot(next);
               body.addOutput(stillOpen);
               Expr loop = g.boundedLoop(3, {seed}, std::move(body));
               return g.loopResult(loop, 0);
             }};
      return true;

    // ---- comparisons: COMPARISON category, numeric in, bool out ----
    case ExprOp::CMP_LT:
    case ExprOp::CMP_LE:
    case ExprOp::CMP_GT:
    case ExprOp::CMP_GE:
    case ExprOp::CMP_EQ:
    case ExprOp::CMP_NE:
      out = {KernelCategory::COMPARISON, 2, KDT_COMMON_TYPES, -1, KDT_BOOL,
             [op](ExprGraph& g) -> Expr { return g.binary(op, g.input(0), g.input(1)); }};
      out.signatures = predicateSignatures(2, KDT_COMMON_TYPES);
      return true;

    // ---- logical: LOGICAL category, bool in/out (TRUTH: numeric in). A
    // logical op's operands are boolean VALUES, and a stored operand is one
    // only through truthy() (ExprOp::TRUTH) -- the registered boolean_and /
    // boolean_or / boolean_not bodies, KernelSpecOpTable.cpp. A bare INPUT
    // under AND / OR / NOT is the body every lane's walk rejects as
    // "invalid KernelExpr: node 1 (not): operand must be boolean", so the
    // cell reached no lane's logical statement. ----
    case ExprOp::AND:
    case ExprOp::OR:
      out = {KernelCategory::LOGICAL, 2, KDT_BOOL, -1, KDT_BOOL,
             [op](ExprGraph& g) -> Expr { return g.binary(op, truthy(g.input(0)), truthy(g.input(1))); }};
      out.signatures = predicateSignatures(2, KDT_BOOL);
      return true;
    case ExprOp::NOT:
      out = {KernelCategory::LOGICAL, 1, KDT_BOOL, -1, KDT_BOOL,
             [](ExprGraph& g) -> Expr { return g.unary(ExprOp::NOT, truthy(g.input(0))); }};
      out.signatures = predicateSignatures(1, KDT_BOOL);
      return true;
    case ExprOp::TRUTH:
      out = {KernelCategory::LOGICAL, 1, KDT_COMMON_TYPES, -1, KDT_BOOL,
             [](ExprGraph& g) -> Expr { return truthy(g.input(0)); }};
      out.signatures = predicateSignatures(1, KDT_COMMON_TYPES);
      return true;

    // ---- ternary ----
    case ExprOp::SELECT:
      // Input 0 is the condition, a declared predicate read through truthy()
      // in its own storage type -- the registered select row's body and
      // signatures (KernelSpecOpTable.cpp). A bare INPUT in the condition
      // position is not a boolean value ("node 3 (select): condition must be
      // boolean"), and one uniform signature under sameInputTypes covers no
      // call whose value type differs from the condition's.
      out = {KernelCategory::TERNARY_ELEMENTWISE, 3, numeric, 0, numeric, [](ExprGraph& g) -> Expr {
               return g.ternary(ExprOp::SELECT, truthy(g.input(0)), g.input(1), g.input(2));
             }};
      out.signatures = selectionSignatures(numeric);
      return true;
    case ExprOp::FMA:
      out = {KernelCategory::TERNARY_ELEMENTWISE, 3, numeric, -1, numeric,
             [](ExprGraph& g) -> Expr { return g.ternary(ExprOp::FMA, g.input(0), g.input(1), g.input(2)); }};
      return true;

    // ---- conversion barriers: target dtype baked into the body, not a
    // second real tensor input ----
    // The output is the conversion's target, not the converted type: an
    // independent output type, as a predicate's BOOL is. On the default
    // SAME_AS_INPUT0 rule every "<from>to<to>" cell allocated its output at
    // <from> and stored the converted value back into the source type.
    case ExprOp::CONVERT: {
      const DataType to = target != DataType::UNKNOWN ? target : storage;
      out = {KernelCategory::UNARY_ELEMENTWISE, 1, numeric, -1, kernelDTypeBit(to),
             [to](ExprGraph& g) -> Expr { return g.convert(g.input(0), to); }};
      out.signatures = independentOutputSignatures(1, numeric, kernelDTypeBit(to));
      return true;
    }
    // BITCAST derives its result type from its operand alone, so the row
    // stores into that type (or the type `target` names, where the op's bits
    // store into it) and carries only the storage types the op has a result
    // for. It computes in STORAGE, as the registered bitcast row's elementwise
    // program does (RowDispatchSelect.cpp's describeBitcastElementwise), so an
    // integer operand is reinterpreted at its own width; a narrow-float operand
    // has no cell (bitcastPairSupported). The plain "<T>" cell used to name T
    // as its own output type: a FLOAT32 operand's INT32 pattern stored into
    // FLOAT32.
    case ExprOp::BITCAST: {
      if (!bitcastPairSupported(storage, target)) return false;
      const DataType to = target != DataType::UNKNOWN ? target : kspecBitcastResultType(storage);
      const uint32_t sources = KDT_F32 | KDT_F64 | (KDT_INTEGER_TYPES & ~static_cast<uint32_t>(KDT_I8 | KDT_U8));
      out = {KernelCategory::UNARY_ELEMENTWISE, 1, sources, -1, kernelDTypeBit(to),
             [](ExprGraph& g) -> Expr { return bitcast(g.input(0)); }};
      out.signatures = {independentOutputSignature(1, sources, kernelDTypeBit(to), KernelComputeType::STORAGE)};
      return true;
    }
    case ExprOp::STORAGE_ROUND:
      out = {KernelCategory::UNARY_ELEMENTWISE, 1, numeric, -1, numeric,
             [](ExprGraph& g) -> Expr { return storageRound(g.input(0)); }};
      return true;

    // ---- EXP_SCALED: scale is a baked-in constant, not a real operand
    // (ExprOp::EXP_SCALED's own doc: "scale must be an exact integer-valued
    // constant") ----
    case ExprOp::EXP_SCALED:
      out = {KernelCategory::UNARY_ELEMENTWISE, 1, numeric, -1, numeric,
             [](ExprGraph& g) -> Expr { return expScaled(g.input(0), g.c(2.0)); }};
      return true;

    // ---- plain n-ary math: every remaining ExprOp maps directly onto
    // ExprGraph::unary/binary, arity decided by its own real signature ----
    case ExprOp::NEG:
    case ExprOp::ABS:
    case ExprOp::EXP:
    case ExprOp::LOG:
    case ExprOp::LOG10:
    case ExprOp::LOG2:
    case ExprOp::SQRT:
    case ExprOp::TANH:
    case ExprOp::SIN:
    case ExprOp::COS:
    case ExprOp::ERF:
    case ExprOp::FLOOR:
    case ExprOp::CEIL:
    case ExprOp::ROUND:
    case ExprOp::EXPM1:
    case ExprOp::LOG1P:
    case ExprOp::ERFC:
    case ExprOp::RINT:
    case ExprOp::ASIN:
    case ExprOp::ACOS:
    case ExprOp::ATAN:
    case ExprOp::SINH:
    case ExprOp::COSH:
    case ExprOp::ASINH:
    case ExprOp::ACOSH:
    case ExprOp::ATANH:
    case ExprOp::TRUNC:
    case ExprOp::TAN:
    case ExprOp::BIT_NOT:
    case ExprOp::FAST_EXP:
    case ExprOp::FAST_EXP_APPROX:
    case ExprOp::LGAMMA:
    case ExprOp::DIGAMMA:
    // SQRT_SEED (KernelExpr.h) is the lane's own square root with no rounding promise, authored by no registered
    // row: the seed exprComposition(SQRT) refines. Its row is its own isolated body; what the probe holds a lane's
    // seed to is the accuracy composeRoundedSqrt's Newton step needs (KernelPrimitiveLaneProbe.cpp's seed contract),
    // not the correctly rounded root.
    case ExprOp::SQRT_SEED:
      out = {KernelCategory::UNARY_ELEMENTWISE, 1, numeric, -1, numeric,
             [op](ExprGraph& g) -> Expr { return g.unary(op, g.input(0)); }};
      return true;
    case ExprOp::HIGH_WORD_64:
      out = {KernelCategory::UNARY_ELEMENTWISE, 1, KDT_I64 | KDT_U64, -1, KDT_I64 | KDT_U64,
             [](ExprGraph& g) -> Expr { return highWord64(g.input(0)); }};
      return true;
    case ExprOp::WORDS_TO_64:
      out = {KernelCategory::BINARY_ELEMENTWISE, 2, KDT_I64 | KDT_U64, -1, KDT_I64 | KDT_U64,
             [](ExprGraph& g) -> Expr { return wordsTo64(g.input(0), g.input(1)); }};
      return true;

    case ExprOp::ADD:
    case ExprOp::SUB:
    case ExprOp::MUL:
    case ExprOp::DIV:
    case ExprOp::POW:
    case ExprOp::MIN:
    case ExprOp::MAX:
    case ExprOp::ATAN2:
    case ExprOp::FMOD:
    case ExprOp::BIT_AND:
    case ExprOp::BIT_OR:
    case ExprOp::BIT_XOR:
    case ExprOp::SHL:
    case ExprOp::SHR:
    case ExprOp::MUL_HI:
    case ExprOp::REMAINDER:
    case ExprOp::ROTL:
    case ExprOp::ROTR:
    case ExprOp::POLYGAMMA:
    case ExprOp::IGAMMA:
    case ExprOp::IGAMMAC:
      out = {KernelCategory::BINARY_ELEMENTWISE, 2, numeric, -1, numeric,
             [op](ExprGraph& g) -> Expr { return g.binary(op, g.input(0), g.input(1)); }};
      return true;

    // ---- genuinely deferred: every remaining op falls through to the
    // default below. REDUCE_POSITION is NOT deferred any more -- see
    // buildReducePositionRow below and the special case in
    // transientPrimitiveRow/transientPrimitiveRowSupported, which intercept
    // it before this switch runs (it needs a REDUCTION-category row with a
    // reduceArgs triple, not a `.body()` this function's uniform
    // UNARY/BINARY/TERNARY_ELEMENTWISE assembly can express). ----
    default:
      return false;
  }
}

// ExprOp::REDUCE_POSITION only has meaning inside a REDUCTION row's own
// combine/finalize region (its own doc comment, KernelExpr.h). The ONE real
// production path that ever builds a ExprGraph node naming it is
// ReduceContract.cpp's matchPositionProgram, reached exactly when
// row.reduceArgs.expansion is FIRST_MATCH or LAST_MATCH (ReduceContract.cpp's
// reduceProgramOf: "case FIRST_MATCH: case LAST_MATCH: return
// matchPositionProgram(row);", checked BEFORE row.reduction.present, so no
// `.reduction(...)` triple is needed at all) -- matchPositionProgram itself
// builds `select(cond <= 0.0, sentinel, g.reducePosition())` from
// row.reduceArgs.indexMap alone (ReduceContract.cpp line ~531-538). This row
// mirrors the real FirstIndex/LastIndex legacy rows' own ReduceArgSpec shape
// (KernelSpecOpTable.cpp's matchIndexArgs / KernelSpecPilots.cpp's "argmax"
// pattern for the plain, non-legacy KernelSpecBuilder shape) but needs none
// of legacyRow's native-op binding: a transient row is never passed to
// add()/registerSpec(), so it carries reduceArgs directly.
KernelSpec buildReducePositionRow(DataType storage) {
  const uint32_t numeric = primitiveNumericMask(ExprOp::REDUCE_POSITION);
  KernelTypeSignature signature;
  signature.inputs = {numeric};
  signature.output = KDT_I64;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.bodyDescribes = true;

  ReduceArgSpec args;
  args.axes = ReduceAxesArg::INPUT_THEN_IARGS;
  args.keepDims = ReduceKeepDimsArg::BARG_THEN_TARG;
  // The index map is the match condition as 1.0 / 0.0 (FirstIndex's own
  // shape): input(0) > 0 means "matched", mirroring matchIndexArgs'
  // matchConditionWhenBound-based indexMap without needing that bound-tArg
  // machinery a transient row has no scalar group for.
  args.indexMap = exprGraphOf([](ExprGraph& g) -> Expr {
    return g.ternary(ExprOp::SELECT, g.binary(ExprOp::CMP_GT, g.input(0), g.c(0.0)), g.c(1.0), g.c(0.0));
  });
  args.expansion = ReduceExpansion::FIRST_MATCH;

  KernelSpecBuilder builder(transientPrimitiveRowName(ExprOp::REDUCE_POSITION, storage, DataType::UNKNOWN));
  builder.category(KernelCategory::REDUCTION)
      .traits(kernelCategoryTrait(KernelCategory::REDUCTION) | ops::OP_TRAIT_FULLY_WRITING)
      .inputs(1)
      .dtypes(numeric)
      .signature(signature)
      .reduceArgs(args)
      .reduceBlock(reduceKernelBlock());
  return builder.build();
}

}  // namespace

bool transientPrimitiveRowSupported(ExprOp op) {
  if (op == ExprOp::REDUCE_POSITION) return true;
  PrimitiveShape probe;
  return planPrimitiveShape(op, DataType::FLOAT32, DataType::UNKNOWN, probe);
}

bool transientPrimitiveRowSupported(ExprOp op, DataType storage, DataType target) {
  if (op == ExprOp::REDUCE_POSITION) return true;
  PrimitiveShape probe;
  return planPrimitiveShape(op, storage, target, probe);
}

const KernelSpec* transientPrimitiveRow(ExprOp op, DataType storage, DataType target) {
  TransientRows& rows = transientRows();
  const PrimitiveKey key{op, storage, target};
  std::lock_guard<std::mutex> lock(rows.mutex);
  auto found = rows.byPrimitiveKey.find(key);
  if (found != rows.byPrimitiveKey.end()) return found->second;

  if (op == ExprOp::REDUCE_POSITION) {
    KernelSpec* owned = new KernelSpec(buildReducePositionRow(storage));
    assignSyntheticDescriptorHash(rows, *owned, transientPrimitiveRowName(op, storage, target));
    rows.byPrimitiveKey.emplace(key, owned);
    indexTransientName(rows, owned);
    return owned;
  }

  PrimitiveShape shape;
  if (!planPrimitiveShape(op, storage, target, shape))
    THROW_EXCEPTION(("transientPrimitiveRow: ExprOp " + std::to_string(static_cast<int>(op)) +
                      " is not yet isolated by this factory (see transientPrimitiveRowSupported)")
                         .c_str());

  // One signature per compute class the value mask spans, the split every
  // registered row states (KernelSpecBuiltinRegistration.h's
  // builtinNativeFloatSignature beside builtinIntegerSignature): integer
  // storage computes in its own type (INTEGRAL), the rest in the float type
  // NATIVE_FLOAT gives it. A signature's compute defaults to NATIVE_FLOAT, and
  // admitKernelExpr (KernelExprEmitter.cpp) takes the compute type from the
  // first signature that covers the dtypes, so one default signature over an
  // integer mask computed an INT8 BIT_NOT in FLOAT32 -- the row
  // KernelSpec::validate() rejects ("computes in float, but the body reaches
  // integer-only ..."), which KernelSpecRegistry::add never gets to check for
  // a transient row, and which no lane's integer-only statement is written
  // for.
  const auto signatureOver = [&shape](uint32_t values, KernelComputeType compute) {
    KernelTypeSignature signature;
    signature.inputs.assign(static_cast<size_t>(shape.arity), values);
    if (shape.condInputIndex >= 0) signature.inputs[static_cast<size_t>(shape.condInputIndex)] = KDT_BOOL;
    signature.output = shape.outputMask == shape.inputMask ? values : shape.outputMask;
    signature.compute = compute;
    signature.bodyDescribes = true;
    return signature;
  };
  const uint32_t integerValues = shape.inputMask & KDT_INTEGER_TYPES;
  const uint32_t otherValues = shape.inputMask & ~static_cast<uint32_t>(KDT_INTEGER_TYPES);

  KernelSpecBuilder builder(transientPrimitiveRowName(op, storage, target));
  builder.category(shape.category)
      .traits(kernelCategoryTrait(shape.category) | ops::OP_TRAIT_FULLY_WRITING |
              (shape.offsetRead ? ops::OP_TRAIT_OFFSET_READ : 0))
      .usesOffsetRead(shape.offsetRead)
      .inputs(shape.arity)
      .dtypes(shape.inputMask)
      .body(shape.body);
  if (!shape.signatures.empty()) {
    for (const KernelTypeSignature& signature : shape.signatures) builder.signature(signature);
  } else {
    if (otherValues != 0) builder.signature(signatureOver(otherValues, KernelComputeType::NATIVE_FLOAT));
    if (integerValues != 0) builder.signature(signatureOver(integerValues, KernelComputeType::INTEGRAL));
  }
  if (op == ExprOp::SCALAR_PARAM) builder.scalar("value", 0, 1.0);
  if (op == ExprOp::ARG_PARAM) builder.iArgDefault("value", 0, 1);
  // INPUT_GATHER's single declared input is never read positionally -- the body above reads it
  // exclusively through the g.inputGather(0, ...) leaf, exactly the shape RowDispatchSelect.cpp's
  // real gather-reading rows (resize/crop/select) declare explicitly via
  // resolved.alignments = {KernelOperandAlignment::GATHERED}. Leaving this unset defaults input 0
  // to TRAILING (KernelSpecBuilder::alignments' documented empty-vector default), so the
  // closure-deriving admission walk tries to bind it as an ordinary positionally-broadcast operand
  // and rejects the body outright -- the exact cause of __transient_primitive_op73_dtype5's
  // "could not derive a tensor closure" failure.
  if (op == ExprOp::INPUT_GATHER || op == ExprOp::INPUT_LAST_AXIS_AT)
    builder.alignments({KernelOperandAlignment::GATHERED});

  KernelSpec* owned = new KernelSpec(builder.build());
  assignSyntheticDescriptorHash(rows, *owned, transientPrimitiveRowName(op, storage, target));
  rows.byPrimitiveKey.emplace(key, owned);
  indexTransientName(rows, owned);
  return owned;
}

// ── TensorOp factory (PRIMITIVE conformance addendum, TensorOp half) ───────
// A TensorOp names no ExprGraph body of its own; it is a structural,
// body-less admission token a category's own admission function asks a
// lane's TensorLaneTable for via requireTokens(tables.tensors, {...})
// (KernelTemplates.h/MapTemplates.h/ReduceContract.h/the matmul contract
// family). Several tokens are only ever requested TOGETHER, never singly
// (confirmed by an exhaustive, multiline-aware grep of every
// requireTokens(tables.tensors, ...) call site under libnd4j/include/graph
// -- see /tmp/primitive-suite-c.md's own table), so this factory groups
// them onto the one row whose dispatch reaches that combined ask -- the
// genuinely smallest row for each token in the group, not an arbitrary
// kitchen-sink choice. KernelPrimitiveLaneProbe.cpp's
// assertRowRequestsTensorToken proves this at the point each row is first
// minted (buildProbeResultsLocked's TENSOR loop) via the same single-token
// ablation technique /tmp/primitive-closure-tensor.md's Tier 6 TENSOR-
// closure derivation uses; that proof lives in graph/reference (where
// RefWholeLane/admitDispatch's reference-lane instantiation already live),
// not here, so this file stays free of a graph/reference dependency.
namespace {

enum class TensorRowGroup : int {
  // WIDEN/NARROW/BROADCAST/READ: admitBody's own unconditional per-element
  // MAP ask (MapTemplates.h:245, `requireTokens(tables.tensors, {reads,
  // WIDEN, BROADCAST})` with reads == TensorOp::READ for an ordinary row,
  // plus the unconditional NARROW ask whenever any output is non-boolean,
  // MapTemplates.h:247) -- reached by ANY ordinary unary per-element row.
  PLAIN_MAP,
  // FILL/TAKE/OFFSET/SELECT: admitIndexRead's own unconditional ask
  // (MapTemplates.h:172-179, `requireTokens(tables.tensors, {OFFSET, TAKE,
  // BROADCAST})` plus SELECT/FILL/NARROW once `!read.clamp`, which
  // ExprOp::INPUT_GATHER's own doc comment states is always true: "never a
  // silent clamp inside this leaf") -- NOT reached by delegating to this
  // file's ExprOp::INPUT_GATHER case (that row's body is a bare, always-
  // in-range gather that admitBody's unconditional ask alone admits without
  // ever routing through admitIndexRead, so FILL/TAKE/OFFSET/SELECT would
  // never be asked for through it -- see the dedicated buildGatherRow below,
  // built with its own sourceCoordKind(INDIRECT)/indexMovement declaration).
  GATHER,
  // REDUCE/CHUNK/LOOP/HALVES/BELOW/RESHAPE: a plain SUM REDUCTION row's own
  // EXPAND-sweep admission (reduceExpands/admitStreamedReduce's combined
  // ask, identical at every one of MapTemplates.h:545 /
  // KernelTemplates.h:5313,5689,5771,5979,6078,6626 -- the one shared
  // helper every EXPANDed-REDUCE category routes through:
  // `requireTokens(tables.tensors, {CHUNK, LOOP, WIDEN, NARROW, FILL,
  // BROADCAST, RESHAPE, HALVES, SELECT, BELOW})`).
  SUM_REDUCE,
  // POSITIONS/PRECEDES: an ARGMAX REDUCTION row's own EXPAND-sweep index
  // fold (KernelTemplates.h:3239, `requireTokens(tables.tensors, {POSITIONS,
  // PRECEDES, SELECT})`, reached only when REDUCE is EXPANDed AND the pass
  // monoid is an index monoid -- reduceMonoidIsIndex(ARGMAX) is true, unlike
  // FIRST_MATCH/LAST_MATCH's plain MIN/MAX).
  ARGMAX_REDUCE,
  // CONTRACT: a bare MATMUL row's own admitContractProgram (KernelTemplates.h:6260,
  // `requireTokens(tables.tensors, {CONTRACT})`) -- mirrors the real
  // "einsum" row's own minimal shape (KernelSpecOpTable.cpp: category
  // MATMUL, .einsumContraction(), .sampleStringArgs/.sampleInputShapes to
  // give describeRowSample a concrete shape with no fixed matmulArgs).
  CONTRACT_MATMUL,
  // WHEN: ScanStageHooks.h's admitFamilyStage<RowProgramKind::SCAN> own
  // unconditional per-stage ask (`requireTokens(tables.tensors, {LOOP, WHEN,
  // FILL, WIDEN, NARROW, RESHAPE})`, ScanStageHooks.h:396-397) -- reached by
  // a plain whole-array ADD scan the same minimal shape the real "cumsum" row
  // declares (KernelSpecOpTable.cpp: category SCAN, default ScanArgSpec --
  // ADD monoid, dataOperandIndex 0, no axis input/iArgs, which scans the
  // whole flattened array). Only reachable on a lane KernelPrimitiveLaneProbe.cpp's
  // closure probe admits against that is NOT whole-space (see that file's own
  // doc comment on admitting against every reference lane presentation).
  SCAN_WHEN,
  // PAD: admitGeometry's own ask (KernelTemplates.h, `requireTokens(tensors, {TensorOp::PAD})`), made only
  // where a lane EXPANDs REDUCE over a presented last-axis extent that is not a power of two. The SUM_REDUCE
  // row does not reach it: its sample is the default probe shape [4, 64], whose whole reduction names both
  // axes (a whole-space lane expands REDUCE over the last axis only) and whose extents are powers of two.
  // This row is the same plain SUM reduction over a declared rank-1 sample of 6 elements: its one reduced
  // axis is the last axis, and the expanded fold pads 6 to 8. PAD is the one optional token
  // (TensorLaneTable::seal): a lane with no padding statement declines this row where it expands REDUCE,
  // and runs it as an ordinary reduction where it emits REDUCE.
  PAD_REDUCE,
  // WINDOW: admitNorm's whole-space windowed branch (KernelTemplates.h, `requireTokens(tables.tensors, {WINDOW,
  // TREE_FOLD})`), reached by a lane whose whole-space NORM lowerings are implemented (wholeSpaceNormReady: the
  // reference whole lane). The registered "lrn" row itself (KernelSpecPilots.cpp), whose windowed program is the
  // family's only one, at its own rank-4 sample with its depth IArg and {bias, alpha, beta} TArgs.
  NORM_WINDOW,
  // TREE_FOLD, GATHER_ROW, CLASS_POSITION: admitNorm's whole-space row-statistics branch (`requireTokens(tables.tensors,
  // {TREE_FOLD, GATHER_ROW, CLASS_POSITION})`). The registered "distillation_kl_loss_grad" row's program
  // (KernelSpecOpTable.cpp), sampled WITH its hard labels -- input 2, one per row, and alpha < 1 (tArg 1 = 0.5, the
  // op's default) -- so the gradient gathers each row's labelled logit (GATHER_ROW) and names every element's own
  // class (CLASS_POSITION, positionInput); the registered row samples the two logits only.
  NORM_ROW_STATISTICS,
};

bool tensorRowGroupOf(TensorOp op, TensorRowGroup& group) {
  switch (op) {
    case TensorOp::WIDEN:
    case TensorOp::NARROW:
    case TensorOp::BROADCAST:
    case TensorOp::READ:
      group = TensorRowGroup::PLAIN_MAP;
      return true;
    case TensorOp::FILL:
    case TensorOp::TAKE:
    case TensorOp::OFFSET:
    case TensorOp::SELECT:
      group = TensorRowGroup::GATHER;
      return true;
    case TensorOp::REDUCE:
    case TensorOp::CHUNK:
    case TensorOp::LOOP:
    case TensorOp::HALVES:
    case TensorOp::BELOW:
    case TensorOp::RESHAPE:
      group = TensorRowGroup::SUM_REDUCE;
      return true;
    case TensorOp::POSITIONS:
    case TensorOp::PRECEDES:
      group = TensorRowGroup::ARGMAX_REDUCE;
      return true;
    case TensorOp::CONTRACT:
      group = TensorRowGroup::CONTRACT_MATMUL;
      return true;
    // PERMUTE, PREFIX: never named by any requireTokens(tables.tensors, ...) call
    // site directly -- they are seal()-enforced structural prerequisites of an
    // EXPANDed READ (KernelTemplates.h's structuralPrimitives(READ) ==
    // {PERMUTE, PREFIX, RESHAPE, BROADCAST}, :1233-1240), proved by
    // TensorLaneTable::legality()'s own EXPAND branch recursing into them
    // (:1537-1541). The SAME PLAIN_MAP row (the NEG elementwise row, admitted
    // through admitBody(..., TensorOp::READ)'s unconditional
    // `requireTokens(tables.tensors, {READ, WIDEN, BROADCAST})`) isolates
    // them by composition: KernelPrimitiveLaneProbe.cpp's closure probe now
    // runs an additional sweep that EXPANDs READ/OFFSET/BELOW (derived from
    // tensorOpExpandsStructurally(), never a hand-written list) instead of
    // EMITting them, so legality(READ) genuinely recurses into
    // legality(PERMUTE)/legality(PREFIX) during this row's own admission --
    // ablating either one (which cascades to rejecting READ itself, since a
    // lane without the primitive cannot seal() an EXPANDed READ either) flips
    // this row's admission from PASS to FAIL, the same single-token-ablation
    // proof every other token here uses. No second row needed: PERMUTE/PREFIX
    // are only ever reached through this one composition, never emitted on
    // their own.
    case TensorOp::PERMUTE:
    case TensorOp::PREFIX:
      group = TensorRowGroup::PLAIN_MAP;
      return true;
    // IOTA: likewise never named directly -- it is a structural prerequisite
    // of an EXPANDed OFFSET (structuralPrimitives(OFFSET) == {IOTA,
    // BROADCAST, FILL}) and of an EXPANDed BELOW. The EXISTING GATHER row
    // (admitted through admitIndexRead's unconditional
    // `requireTokens(tables.tensors, {OFFSET, TAKE, BROADCAST})` plus its
    // own unconditional `admitOffset(...)` call, MapTemplates.h:172-186)
    // already reaches legality(OFFSET); the same new EXPAND(READ/OFFSET/
    // BELOW) sweep above makes that recursion reach legality(IOTA) too, and
    // ablating IOTA cascades to rejecting OFFSET for the identical reason
    // PERMUTE/PREFIX cascade to rejecting READ. CarriedStageHooks.h's
    // RowProgramKind::DENSE_RECURRENCE path (which also names IOTA, for a
    // whole-space SRU lane) is NOT this mechanism: neither reference lane
    // declares a TensorizedCarriedRegionProvider, so that admission path
    // declines before ever naming a token, on either reference lane, for any
    // row -- IOTA's only reachable proof here is the OFFSET/BELOW
    // composition above, so IOTA joins the GATHER group rather than minting
    // an unreachable DENSE_RECURRENCE row.
    case TensorOp::IOTA:
      group = TensorRowGroup::GATHER;
      return true;
    // WHEN: ScanStageHooks.h's admitFamilyStage<RowProgramKind::SCAN> declines
    // immediately for a whole-space lane ("scan collective phases require
    // position IO...", ScanStageHooks.h:390-391) BEFORE ever reaching its own
    // requireTokens(tables.tensors, {..., WHEN, ...}) call at
    // ScanStageHooks.h:396-397 -- unless the lane also has a tensorized
    // carried-region provider (HasTensorizedCarriedRegion), which neither
    // reference lane declares. A streamed (non-whole-space) lane with an
    // exact scalar index/value bridge (LaneIndexBridge::available) takes the
    // OTHER branch instead and reaches that requireTokens call directly.
    // reference_streamed's own real table EMITs WHEN (ReferenceKernelLane.cpp:
    // 2407), confirming the primitive is real, lane-consumed vocabulary tied
    // to RefStreamedLane specifically. KernelPrimitiveLaneProbe.cpp's closure
    // probe now admits every transient row against EVERY reference lane
    // presentation (RefWholeLane AND RefStreamedLane), unioning each
    // presentation's own ablation closure, so a SCAN_WHEN row's admission
    // against RefStreamedLane alone is enough to witness WHEN.
    case TensorOp::WHEN:
      group = TensorRowGroup::SCAN_WHEN;
      return true;
    case TensorOp::PAD:
      group = TensorRowGroup::PAD_REDUCE;
      return true;
    // HALVING_LOOP: optional, and asked by no admission (a lane without it unrolls a tree's levels through HALVES,
    // kernel_templates::foldTrees), so no ablation flips any row's admission; KernelPrimitiveLaneProbe.cpp's
    // assertRowRequestsTensorToken proves it by RefStreamedLane's emission instead (it EMITs HALVING_LOOP,
    // ReferenceKernelLane.cpp). The witness must fold through a tree of more than two levels on EVERY artifact, and a
    // REDUCE row cannot: the reference lanes fold in nativeArtifactFoldOrder(), and on a HOST_CHUNKS artifact
    // dispatchFoldOrder gives a REDUCE nativeCpuReduceOrder -- chunks merged linearly (chunkedFold) or one serial
    // accumulator, never a tree (lanes stay 1). The row-statistics row's class fold is the row's declared
    // distillationRowBlock tree on both natives (nativeNormOrder / nativeCpuNormOrder resolve the same
    // nativeOrderOf), so its emission reaches foldTrees' HALVING_LOOP on CPU and device artifacts alike.
    case TensorOp::HALVING_LOOP:
      group = TensorRowGroup::NORM_ROW_STATISTICS;
      return true;
    case TensorOp::WINDOW:
      group = TensorRowGroup::NORM_WINDOW;
      return true;
    case TensorOp::TREE_FOLD:
    case TensorOp::GATHER_ROW:
    case TensorOp::CLASS_POSITION:
      group = TensorRowGroup::NORM_ROW_STATISTICS;
      return true;
    default:
      return false;
  }
}

std::string tensorRowGroupName(TensorRowGroup group) {
  switch (group) {
    case TensorRowGroup::PLAIN_MAP: return "plain_map";
    case TensorRowGroup::GATHER: return "gather";
    case TensorRowGroup::SUM_REDUCE: return "sum_reduce";
    case TensorRowGroup::ARGMAX_REDUCE: return "argmax_reduce";
    case TensorRowGroup::CONTRACT_MATMUL: return "contract_matmul";
    case TensorRowGroup::SCAN_WHEN: return "scan_when";
    case TensorRowGroup::PAD_REDUCE: return "pad_reduce";
    case TensorRowGroup::NORM_WINDOW: return "norm_window";
    case TensorRowGroup::NORM_ROW_STATISTICS: return "norm_row_statistics";
  }
  return "unknown";
}

std::string transientTensorRowName(TensorRowGroup group, DataType storage) {
  std::ostringstream name;
  name << "__transient_tensor_row_" << tensorRowGroupName(group) << "_dtype" << static_cast<int>(storage);
  return name.str();
}

// `sampleShapes` empty leaves the row at the default probe sample (SUM_REDUCE); PAD_REDUCE declares its own.
KernelSpec buildSumReduceRow(const std::string& name, uint32_t numeric,
                             const std::vector<std::vector<int64_t>>& sampleShapes) {
  KernelTypeSignature signature;
  signature.inputs = {numeric};
  signature.output = numeric;
  signature.bodyDescribes = true;
  KernelSpecBuilder builder(name);
  builder.category(KernelCategory::REDUCTION)
      .traits(kernelCategoryTrait(KernelCategory::REDUCTION) | ops::OP_TRAIT_FULLY_WRITING)
      .inputs(1)
      .dtypes(numeric)
      .signature(signature)
      .reduction([](ExprGraph& g) -> Expr { return g.c(0.0); },
                 [](ExprGraph& g) -> Expr { return g.input(0) + g.input(1); },
                 [](ExprGraph& g) -> Expr { return g.input(0); })
      .reduceBlock(reduceKernelBlock());
  if (!sampleShapes.empty()) builder.sampleInputShapes(sampleShapes);
  return builder.build();
}

KernelSpec buildArgmaxReduceRow(const std::string& name, uint32_t numeric) {
  KernelTypeSignature signature;
  signature.inputs = {numeric};
  signature.output = KDT_I64;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.bodyDescribes = true;
  ReduceArgSpec args;
  args.axes = ReduceAxesArg::IARGS_THEN_INPUT;
  args.keepDims = ReduceKeepDimsArg::BARG;
  args.expansion = ReduceExpansion::ARGMAX;
  KernelSpecBuilder builder(name);
  builder.category(KernelCategory::REDUCTION)
      .traits(kernelCategoryTrait(KernelCategory::REDUCTION) | ops::OP_TRAIT_FULLY_WRITING)
      .inputs(1)
      .dtypes(numeric)
      .signature(signature)
      .reduceArgs(args)
      .reduceBlock(reduceKernelBlock());
  return builder.build();
}

KernelSpec buildContractMatmulRow(const std::string& name, uint32_t numeric) {
  KernelTypeSignature signature;
  signature.inputs = {numeric, numeric};
  signature.sameInputTypes = true;
  signature.output = numeric;
  signature.bodyDescribes = false;
  KernelSpecBuilder builder(name);
  builder.category(KernelCategory::MATMUL)
      .traits(kernelCategoryTrait(KernelCategory::MATMUL) | ops::OP_TRAIT_MATMUL | ops::OP_TRAIT_FULLY_WRITING)
      .inputs(2)
      .dtypes(numeric)
      .signature(signature)
      .einsumContraction()
      .sampleStringArgs({"ij,jk->ik"})
      .sampleInputShapes({{8, 16}, {16, 6}});
  return builder.build();
}

// Unlike ExprOp::INPUT_GATHER's own isolation row (a bare, lane-bound
// gather read whose coordinates are the row's own outputCoord()s -- always
// in range by construction, exactly describeBlockRearrange's "no bounds
// check needed" shape, RowDispatchSelect.cpp), the GATHER TensorRowGroup
// needs a row whose real admission actually resolves a
// KernelExprIndexRead (MapTemplates.h's admitIndexRead): a declared
// SourceCoordKind::INDIRECT + IndexMovement, the same contract real
// (data, indices) ops like "gather" register (KernelSpecOpTable.cpp).
// clampOutOfRange stays at its IndexMovement default (false), matching
// ExprOp::INPUT_GATHER's own "never a silent clamp" contract, so
// admitIndexRead's `!read.clamp` branch -- the one that actually asks a
// lane for SELECT/FILL/NARROW -- is the one this row exercises.
KernelSpec buildGatherRow(const std::string& name, uint32_t numeric) {
  KernelTypeSignature signature;
  signature.inputs = {numeric, KDT_I32 | KDT_I64};
  signature.output = numeric;
  signature.bodyDescribes = false;
  IndexMovement movement;
  movement.axis = 0;
  movement.indexOperand = 1;
  movement.dataOperand = 0;
  KernelSpecBuilder builder(name);
  builder.category(KernelCategory::DATA_MOVEMENT)
      .traits(kernelCategoryTrait(KernelCategory::DATA_MOVEMENT) | ops::OP_TRAIT_FULLY_WRITING)
      .inputs(2)
      .dtypes(numeric)
      .signature(signature)
      .sourceCoordKind(SourceCoordKind::INDIRECT)
      .indexMovement(movement)
      .sampleInputShapes({{64}, {64}});
  return builder.build();
}

// SCAN_WHEN: the real "cumsum" row's own minimal shape (KernelSpecOpTable.cpp,
// category SCAN) with a default-constructed ScanArgSpec -- ADD monoid,
// dataOperandIndex 0, expansion NONE, no axis input and no trailing iArgs, so
// it scans the whole flattened sample array, exactly like cumsum.cpp's own
// no-axis convention. Unlike CONTRACT_MATMUL/GATHER above, this needs no
// signature.bodyDescribes/body at all: SCAN's math comes entirely from
// ScanContract.cpp's scanProgramOfMonoid, read off row->scanArgs by
// describeScanContract, never authored here. The exclusive/reverse iArgs are
// declared (defaulted to 0/0, i.e. inclusive forward) because
// describeScanContract itself declines outright with fewer than 2 wired
// iArgs (ScanContract.cpp's own "a scan requires at least the exclusive/
// reverse iArgs" rejection) -- the same two cumsum.cpp always reads.
KernelSpec buildScanWhenRow(const std::string& name, uint32_t numeric) {
  KernelTypeSignature signature;
  signature.inputs = {numeric};
  signature.output = numeric;
  signature.bodyDescribes = false;
  ScanArgSpec scan;
  KernelSpecBuilder builder(name);
  builder.category(KernelCategory::SCAN)
      .traits(kernelCategoryTrait(KernelCategory::SCAN) | ops::OP_TRAIT_FULLY_WRITING)
      .inputs(1)
      .dtypes(numeric)
      .signature(signature)
      .scanArgs(scan)
      .iArgDefault("exclusive", 0, 0)
      .iArgDefault("reverse", 1, 0)
      .sampleInputShapes({{8}});
  return builder.build();
}

}  // namespace

bool transientPrimitiveTensorRowSupported(TensorOp op) {
  TensorRowGroup group;
  return tensorRowGroupOf(op, group);
}

const KernelSpec* transientPrimitiveTensorRow(TensorOp op, DataType storage) {
  TensorRowGroup group;
  if (!tensorRowGroupOf(op, group))
    THROW_EXCEPTION(("transientPrimitiveTensorRow: TensorOp " + std::to_string(static_cast<int>(op)) +
                      " is not yet isolated by this factory (see transientPrimitiveTensorRowSupported)")
                         .c_str());

  // PLAIN_MAP delegates to an already-built, already-hashed ExprOp row
  // (ExprOp::NEG) rather than minting a second, independently-constructed
  // row of the identical shape: the ExprOp factory above already proves
  // this body admits correctly (WIDEN/BROADCAST/READ/NARROW -- admitBody's
  // own unconditional ask, MapTemplates.h -- apply to any ordinary
  // per-element row regardless of its body), so reusing it removes,
  // rather than merely hides, the risk of the two factories drifting into
  // two subtly different "plain unary" shapes over time. GATHER cannot
  // reuse ExprOp::INPUT_GATHER's row the same way: that row's body is a
  // bare, always-in-range gather (see buildGatherRow's doc comment below),
  // which admitBody's unconditional ask alone admits without ever routing
  // through admitIndexRead, so FILL/TAKE/OFFSET/SELECT are never asked for.
  if (group == TensorRowGroup::PLAIN_MAP) return transientPrimitiveRow(ExprOp::NEG, storage, DataType::UNKNOWN);

  TransientRows& rows = transientRows();
  const TensorGroupKey key{group, storage};
  std::lock_guard<std::mutex> lock(rows.mutex);
  auto found = rows.byTensorGroupKey.find(key);
  if (found != rows.byTensorGroupKey.end()) return found->second;

  const std::string name = transientTensorRowName(group, storage);
  const uint32_t numeric = KDT_FLOAT_TYPES;
  // The NORM groups are the registered row's own program at the sample that reaches the token: a copy of that row
  // keeping its descriptor hash, so the sample is described by the op's own shape function (a NORM row's outputs are
  // the op's, never an index-space placeholder) and dispatched to the registered program.
  if (group == TensorRowGroup::NORM_WINDOW || group == TensorRowGroup::NORM_ROW_STATISTICS) {
    const char* source = group == TensorRowGroup::NORM_WINDOW ? "lrn" : "distillation_kl_loss_grad";
    const KernelSpec* registered = KernelSpecRegistry::getInstance().find(source);
    if (registered == nullptr)
      THROW_EXCEPTION((std::string("transientPrimitiveTensorRow: the ") + tensorRowGroupName(group) +
                       " row copies the registered \"" + source + "\" row, which this build does not register")
                          .c_str());
    KernelSpec* copy = new KernelSpec(*registered);
    copy->name = name;
    copy->dtypes = numeric;
    if (group == TensorRowGroup::NORM_ROW_STATISTICS) {
      // student, teacher, and the hard labels: one per row of the [4, 6] logits.
      copy->numInputs = 3;
      copy->sampleInputShapes = {{4, 6}, {4, 6}, {4}};
      copy->sampleTArgs = {4.0, 0.5};
    }
    rows.byTensorGroupKey.emplace(key, copy);
    indexTransientName(rows, copy);
    return copy;
  }
  KernelSpec* owned = nullptr;
  switch (group) {
    case TensorRowGroup::SUM_REDUCE: owned = new KernelSpec(buildSumReduceRow(name, numeric, {})); break;
    case TensorRowGroup::PAD_REDUCE: owned = new KernelSpec(buildSumReduceRow(name, numeric, {{6}})); break;
    case TensorRowGroup::ARGMAX_REDUCE: owned = new KernelSpec(buildArgmaxReduceRow(name, numeric)); break;
    case TensorRowGroup::CONTRACT_MATMUL: owned = new KernelSpec(buildContractMatmulRow(name, numeric)); break;
    case TensorRowGroup::GATHER: owned = new KernelSpec(buildGatherRow(name, numeric)); break;
    case TensorRowGroup::SCAN_WHEN: owned = new KernelSpec(buildScanWhenRow(name, numeric)); break;
    case TensorRowGroup::PLAIN_MAP:
      THROW_EXCEPTION("transientPrimitiveTensorRow: unreachable -- PLAIN_MAP already returned above");
    case TensorRowGroup::NORM_WINDOW:
    case TensorRowGroup::NORM_ROW_STATISTICS:
      THROW_EXCEPTION("transientPrimitiveTensorRow: unreachable -- the NORM groups already returned above");
  }

  assignSyntheticDescriptorHash(rows, *owned, name);
  rows.byTensorGroupKey.emplace(key, owned);
  indexTransientName(rows, owned);
  return owned;
}

// ── Narrow-integral coordinate-width rows (TransientElementwiseRow.h) ───────

const char* coordinateWidthCaseName(CoordinateWidthCase c) {
  switch (c) {
    case CoordinateWidthCase::SELECT_LT_COORD: return "select_lt_coord";
    case CoordinateWidthCase::ADD_COORD_LT: return "add_coord_lt";
    case CoordinateWidthCase::EXTENT_GT: return "extent_gt";
  }
  return "unknown";
}

bool coordinateWidthCaseOf(const std::string& name, CoordinateWidthCase& out) {
  for (CoordinateWidthCase c :
       {CoordinateWidthCase::SELECT_LT_COORD, CoordinateWidthCase::ADD_COORD_LT, CoordinateWidthCase::EXTENT_GT}) {
    if (name == coordinateWidthCaseName(c)) {
      out = c;
      return true;
    }
  }
  return false;
}

bool coordinateWidthStorage(DataType storage) {
  return coordinateWidthWraps(storage) || storage == DataType::INT32 || storage == DataType::UINT32;
}

bool coordinateWidthWraps(DataType storage) {
  return storage == DataType::INT8 || storage == DataType::UINT8 || storage == DataType::INT16 ||
         storage == DataType::UINT16;
}

// Each pair makes every case differ when the coordinate or extent is held in the storage type: the extent exceeds the
// storage's largest value (so late coordinates wrap -- to negatives, or for an unsigned storage to small values below
// K), and the wrapped extent itself (300 -> 44 in 8 bits, 40000 -> -25536 in INT16, 70000 -> 4464 in UINT16) is not
// above K. K fits the storage type, so the literal resolves exactly.
int64_t coordinateWidthThreshold(DataType storage) {
  switch (storage) {
    case DataType::INT8:
    case DataType::UINT8:
    case DataType::INT32:
    case DataType::UINT32: return 100;
    case DataType::INT16: return 1000;
    case DataType::UINT16: return 5000;
    default: return 0;
  }
}

int64_t coordinateWidthExtent(DataType storage) {
  switch (storage) {
    case DataType::INT8:
    case DataType::UINT8:
    case DataType::INT32:
    case DataType::UINT32: return 300;
    case DataType::INT16: return 40000;
    case DataType::UINT16: return 70000;
    default: return 0;
  }
}

const KernelSpec* transientCoordinateWidthRow(CoordinateWidthCase c, DataType storage) {
  if (!coordinateWidthStorage(storage))
    THROW_EXCEPTION(("transientCoordinateWidthRow: DataType " + std::to_string(static_cast<int>(storage)) +
                     " is not an 8-, 16- or 32-bit integer storage")
                        .c_str());
  TransientRows& rows = transientRows();
  const std::pair<int, DataType> key{static_cast<int>(c), storage};
  std::lock_guard<std::mutex> lock(rows.mutex);
  auto found = rows.byWidthKey.find(key);
  if (found != rows.byWidthKey.end()) return found->second;

  const uint32_t bit = kernelDTypeBit(storage);
  const double threshold = static_cast<double>(coordinateWidthThreshold(storage));
  KernelTypeSignature signature;
  signature.inputs = {bit};
  signature.output = bit;
  signature.compute = KernelComputeType::INTEGRAL;
  signature.bodyDescribes = true;

  std::ostringstream name;
  name << "__transient_coord_width_" << coordinateWidthCaseName(c) << "_dtype" << static_cast<int>(storage);
  KernelSpecBuilder builder(name.str());
  builder.category(KernelCategory::UNARY_ELEMENTWISE)
      .traits(kernelCategoryTrait(KernelCategory::UNARY_ELEMENTWISE) | ops::OP_TRAIT_FULLY_WRITING)
      .inputs(1)
      .dtypes(bit)
      .signature(signature)
      .sampleInputShapes(std::vector<std::vector<int64_t>>{{coordinateWidthExtent(storage)}})
      .body([c, threshold](ExprGraph& g) -> Expr {
        switch (c) {
          case CoordinateWidthCase::SELECT_LT_COORD:
            return g.ternary(ExprOp::SELECT, g.binary(ExprOp::CMP_LT, g.outputCoord(0), g.c(threshold)), g.input(0),
                             g.c(0.0));
          case CoordinateWidthCase::ADD_COORD_LT:
            return g.ternary(ExprOp::SELECT,
                             g.binary(ExprOp::CMP_LT, g.binary(ExprOp::ADD, g.outputCoord(0), g.input(0)),
                                      g.c(threshold)),
                             g.c(1.0), g.c(0.0));
          case CoordinateWidthCase::EXTENT_GT:
            return g.ternary(ExprOp::SELECT, g.binary(ExprOp::CMP_GT, g.outputExtent(0), g.c(threshold)), g.input(0),
                             g.c(0.0));
        }
        THROW_EXCEPTION("transientCoordinateWidthRow: unknown case");
      });

  KernelSpec* owned = new KernelSpec(builder.build());
  assignSyntheticDescriptorHash(rows, *owned, name.str());
  rows.byWidthKey.emplace(key, owned);
  indexTransientName(rows, owned);
  return owned;
}

// ── Derived-position rows (TransientElementwiseRow.h) ───────────────────────

const char* derivedPositionCaseName(DerivedPositionCase c) {
  return c == DerivedPositionCase::FITS ? "fits" : "exceeds";
}

bool derivedPositionCaseOf(const std::string& name, DerivedPositionCase& out) {
  if (name == "fits") {
    out = DerivedPositionCase::FITS;
    return true;
  }
  if (name == "exceeds") {
    out = DerivedPositionCase::EXCEEDS;
    return true;
  }
  return false;
}

int64_t derivedPositionExtent(DerivedPositionCase c) { return c == DerivedPositionCase::FITS ? 50 : 200; }

const KernelSpec* transientDerivedPositionRow(DerivedPositionCase c) {
  TransientRows& rows = transientRows();
  const int key = static_cast<int>(c);
  std::lock_guard<std::mutex> lock(rows.mutex);
  auto found = rows.byDerivedKey.find(key);
  if (found != rows.byDerivedKey.end()) return found->second;

  const uint32_t bit = kernelDTypeBit(DataType::INT32);
  KernelTypeSignature signature;
  signature.inputs = {bit};
  signature.output = bit;
  signature.compute = KernelComputeType::INTEGRAL;
  signature.bodyDescribes = true;

  std::ostringstream name;
  name << "__transient_derived_position_" << derivedPositionCaseName(c);
  KernelSpecBuilder builder(name.str());
  builder.category(KernelCategory::UNARY_ELEMENTWISE)
      .traits(kernelCategoryTrait(KernelCategory::UNARY_ELEMENTWISE) | ops::OP_TRAIT_FULLY_WRITING)
      .inputs(1)
      .dtypes(bit)
      .signature(signature)
      .sampleInputShapes(std::vector<std::vector<int64_t>>{{derivedPositionExtent(c)}})
      .body([](ExprGraph& g) -> Expr {
        const Expr sum =
            g.binary(ExprOp::ADD, g.outputCoord(0), g.c(static_cast<double>(kDerivedPositionOffset)));
        return g.ternary(ExprOp::SELECT,
                         g.binary(ExprOp::CMP_GE, sum, g.c(static_cast<double>(kDerivedPositionThreshold))),
                         g.input(0), g.c(0.0));
      });

  KernelSpec* owned = new KernelSpec(builder.build());
  assignSyntheticDescriptorHash(rows, *owned, name.str());
  rows.byDerivedKey.emplace(key, owned);
  indexTransientName(rows, owned);
  return owned;
}

}  // namespace kernelspec
}  // namespace sd
