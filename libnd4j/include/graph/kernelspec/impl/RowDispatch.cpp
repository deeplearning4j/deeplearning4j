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

#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/DspDiagnostics.h>
#include <helpers/ContentDigest.h>
#include <execution/OpIdentityKey.h>
#include <system/config/RoutingPolicy.h>
#include <graph/kernelspec/AttentionRegionMapping.h>
#include <graph/kernelspec/CalibratedContraction.h>
#include <graph/kernelspec/ConvolutionWeightAxes.h>
#include <graph/kernelspec/ProgramCallAttributes.h>
#include <graph/kernelspec/EagerLaneHelperEngines.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/ElidedOutputs.h>
#include <graph/kernelspec/ElementwiseBinaryRegion.h>
#include <graph/kernelspec/EpilogueContracts.h>
#include <graph/kernelspec/ExprGraphLane.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/IndexReadRegionMapping.h>
#include <graph/kernelspec/IntegralPromotedComputeType.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <graph/kernelspec/LegacyIdentityKeys.h>
#include <graph/kernelspec/LoweringContractIdentity.h>
#include <graph/kernelspec/NormRegion.h>
#include <graph/kernelspec/RoutingIdentityKeys.h>
#include <graph/kernelspec/NumericsPermission.h>
#include <graph/kernelspec/OrderRegionMapping.h>
#include <graph/kernelspec/ProgramApiMappingCheck.h>
#include <graph/kernelspec/ProgramIdioms.h>
#include <graph/kernelspec/ResampleRegionMapping.h>
#include <graph/kernelspec/TernarySelectRegion.h>
#include <graph/kernelspec/RuntimeOracles.h>
#include <ops/declarable/helpers/convolution_output_type.h>
#include <ops/declarable/helpers/matmul.h>
#include <ops/declarable/helpers/resize_nearest_index.h>

#include <atomic>
#include <cstdio>
#include <mutex>
#include <algorithm>
#include <cctype>
#include <cstring>
#include <locale>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>

namespace sd {
namespace kernelspec {

// Defined in graph/dispatch/impl/RuntimeOracles.cpp; forward-declared here to keep
// kernelspec/ independent of graph/dispatch/ (CheckLoweringAbiClosure).
SD_LIB_EXPORT uint64_t emissionOracleStamp();

LongType SlotOperand::elements() const {
  LongType n = 1;
  for (LongType d : shape) n *= d;
  return n;
}

bool operandBindsLive(const SlotOperand& operand, DataType live) {
  if (live == operand.type) return true;
  if (operand.liveType == DataType::UNKNOWN || live != operand.liveType) return false;
  // A view reads the live array's bytes as `type`, so the two must occupy the
  // same storage width; viewAsStorageInteger only ever records such a pair.
  const ElementTypeInfo& viewed = elementTypeInfo(operand.type);
  const ElementTypeInfo& bound = elementTypeInfo(live);
  return viewed.known() && bound.known() && viewed.storageBits == bound.storageBits;
}

DataType operandLiveType(const SlotOperand& operand) {
  return operand.liveType != DataType::UNKNOWN ? operand.liveType : operand.type;
}

const KernelSpec* slotRow(const SlotDescriptor& slot) {
  return slot.resolvedRow != nullptr ? slot.resolvedRow : metaOpRow(slot.opHash, slot.legacyFamily, slot.legacyOpNum);
}

bool slotHasValueDependentShape(const SlotDescriptor& slot) {
  return slot.flags.outputShapeDependsOnInputValues || (slot.opTraits & ops::OP_TRAIT_DYNAMIC_OUTPUT_SIZE) != 0;
}

bool viewAsStorageInteger(SlotOperand& operand) {
  const DataType live = operandLiveType(operand);
  const ElementTypeInfo& info = elementTypeInfo(live);
  if (!info.known()) return false;
  if (info.isInteger()) return true;  // already read as its own integer storage
  const DataType view = integerDataType(info.storageBits, /*isSigned=*/true);
  if (view == DataType::UNKNOWN) return false;
  operand.type = view;
  operand.liveType = live;
  return true;
}

const char* rowProgramKindName(RowProgramKind kind) {
  switch (kind) {
    case RowProgramKind::NATIVE: return "NATIVE";
    case RowProgramKind::MAP: return "MAP";
    case RowProgramKind::CAST: return "CAST";
    case RowProgramKind::REDUCE: return "REDUCE";
    case RowProgramKind::NORM: return "NORM";
    case RowProgramKind::LOSS_REDUCTION: return "LOSS_REDUCTION";
    case RowProgramKind::MATMUL: return "MATMUL";
    case RowProgramKind::ORDER: return "ORDER";
    case RowProgramKind::ATTENTION: return "ATTENTION";
    case RowProgramKind::RECURRENT_SCAN: return "RECURRENT_SCAN";
    case RowProgramKind::SCAN: return "SCAN";
    case RowProgramKind::ARITHMETIC_SEQUENCE: return "ARITHMETIC_SEQUENCE";
    case RowProgramKind::ROTATION: return "ROTATION";
    case RowProgramKind::POSITION_BIAS: return "POSITION_BIAS";
    case RowProgramKind::LAYOUT: return "LAYOUT";
    case RowProgramKind::ONE_HOT: return "ONE_HOT";
    case RowProgramKind::EYE: return "EYE";
    case RowProgramKind::SEQUENCE_MASK: return "SEQUENCE_MASK";
    case RowProgramKind::LINSPACE: return "LINSPACE";
    case RowProgramKind::SHAPE_METADATA: return "SHAPE_METADATA";
    case RowProgramKind::BROADCAST_SHAPE: return "BROADCAST_SHAPE";
    case RowProgramKind::REDUCTION_SHAPE: return "REDUCTION_SHAPE";
    case RowProgramKind::DTYPE_LIMIT: return "DTYPE_LIMIT";
    case RowProgramKind::FILL: return "FILL";
    case RowProgramKind::SCALAR_FILL: return "SCALAR_FILL";
    case RowProgramKind::TOKEN_FILTER: return "TOKEN_FILTER";
    case RowProgramKind::TOKEN_SAMPLER: return "TOKEN_SAMPLER";
    case RowProgramKind::ATTENTION_BP: return "ATTENTION_BP";
    case RowProgramKind::CONVOLUTION: return "CONVOLUTION";
    case RowProgramKind::WINDOW: return "WINDOW";
    case RowProgramKind::EINSUM: return "EINSUM";
    case RowProgramKind::TRIANGULAR_SOLVE: return "TRIANGULAR_SOLVE";
    case RowProgramKind::DENSE_RECURRENCE: return "DENSE_RECURRENCE";
    case RowProgramKind::COMPACTION: return "COMPACTION";
    case RowProgramKind::SCATTER_UPDATE: return "SCATTER_UPDATE";
    case RowProgramKind::OPTIMIZER_UPDATER: return "OPTIMIZER_UPDATER";
    case RowProgramKind::RANDOM_GENERATION: return "RANDOM_GENERATION";
    case RowProgramKind::SCATTER_INDEX: return "SCATTER_INDEX";
    case RowProgramKind::LINALG: return "LINALG";
    case RowProgramKind::CTC: return "CTC";
    case RowProgramKind::SPATIAL_TRANSFORM: return "SPATIAL_TRANSFORM";
    case RowProgramKind::KV_CACHE_UPDATE: return "KV_CACHE_UPDATE";
    case RowProgramKind::KV_SCATTER: return "KV_SCATTER";
    case RowProgramKind::KV_SCATTER_DYNAMIC: return "KV_SCATTER_DYNAMIC";
    case RowProgramKind::PAGED_KV_APPEND: return "PAGED_KV_APPEND";
    case RowProgramKind::ROW_GRAPH: return "ROW_GRAPH";
    case RowProgramKind::VISION_EMBEDDING_MERGE: return "VISION_EMBEDDING_MERGE";
    case RowProgramKind::TAD_SLOT_MOVE: return "TAD_SLOT_MOVE";
    case RowProgramKind::INDEPENDENT_COPY: return "INDEPENDENT_COPY";
  }
  return "UNKNOWN";
}

const char* primitiveTranslationName(PrimitiveTranslation translation) {
  switch (translation) {
    case PrimitiveTranslation::TRANSLATED: return "TRANSLATED";
    case PrimitiveTranslation::COMPOSED: return "COMPOSED";
    case PrimitiveTranslation::NOT_TRANSLATED: return "NOT_TRANSLATED";
    case PrimitiveTranslation::SUPPLIED: return "SUPPLIED";
  }
  return "UNKNOWN";
}

namespace {

// Length-delimited fields and bit-exact doubles, never diagnostic graph text:
// primitive scope/rounding and signed zero are part of semantic equivalence.
void field(std::ostream& out, const std::string& value) { out << value.size() << ':' << value; }
void realBits(std::ostream& out, double value) {
  uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  out << bits << ',';
}
std::string graphKey(const ExprGraph& graph) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << graph.rootIndex() << ';';
  int nodeIndex = 0;
  for (const ExprNode& node : graph.nodes()) {
    out << static_cast<int>(node.op) << ',' << node.a << ',' << node.b << ',' << node.c << ',' << node.index << ','
        << static_cast<int>(node.computeType) << ',' << node.noContraction << ',';
    // Appended only when set, so every key without one is unchanged.
    if (node.computeCastConst) out << "cc,";
    realBits(out, node.f);
    if (node.op == ExprOp::LOOP_CARRIED) out << graph.loopCarriedIsBoolean(node.index) << ';';
    if (node.op == ExprOp::BOUNDED_LOOP) {
      const auto& loop = graph.loopBody(nodeIndex);
      out << loop.cap << ';';
      for (int initial : loop.initialValues) out << initial << ',';
      field(out, graphKey(loop.body));
    }
    ++nodeIndex;
  }
  out << ';' << graph.outputCount() << ';';
  for (int k = 0; k < graph.outputCount(); ++k) out << graph.outputIndex(k) << ',';
  return out.str();
}
ProgramAttribute ints(const std::string& name, std::vector<LongType> values) {
  ProgramAttribute result;
  result.name = name;
  result.integers = std::move(values);
  return result;
}
ProgramAttribute text(const std::string& name, const std::string& value) {
  ProgramAttribute result;
  result.name = name;
  result.kind = ProgramAttribute::Kind::TEXT;
  result.text = value;
  return result;
}
ProgramAttribute reals(const std::string& name, const std::vector<double>& values) {
  ProgramAttribute result;
  result.name = name;
  result.kind = ProgramAttribute::Kind::REALS;
  result.reals = values;
  return result;
}
void attributeKey(std::ostream& out, const ProgramAttribute& attribute) {
  field(out, attribute.name);
  out << static_cast<int>(attribute.kind) << ';' << attribute.integers.size() << ';';
  for (LongType value : attribute.integers) out << value << ',';
  out << ';' << attribute.reals.size() << ';';
  for (double value : attribute.reals) realBits(out, value);
  field(out, attribute.text);
}
// Value equality, names aside -- exactly what comparing the two attributeKey() renderings with the
// name cleared decides (kind, the integers, the reals bit for bit as realBits writes them, the text),
// without building two streams and two copies per constraint per mapping per call: mapping
// resolution asks this for every constraint of every mapping that shares a region's semantic.
bool sameAttribute(const ProgramAttribute& a, const ProgramAttribute& b) {
  if (a.kind != b.kind || a.integers != b.integers || a.reals.size() != b.reals.size() || a.text != b.text)
    return false;
  return a.reals.empty() || std::memcmp(a.reals.data(), b.reals.data(), a.reals.size() * sizeof(double)) == 0;
}

// A mapping attribute's value as a decline message states it.
std::string attributeValueText(const ProgramAttribute& attribute) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  switch (attribute.kind) {
    case ProgramAttribute::Kind::TEXT:
      out << '"' << attribute.text << '"';
      break;
    case ProgramAttribute::Kind::REALS:
      out << '[';
      for (size_t i = 0; i < attribute.reals.size(); ++i) out << (i != 0 ? "," : "") << attribute.reals[i];
      out << ']';
      break;
    case ProgramAttribute::Kind::INTEGERS:
      out << '[';
      for (size_t i = 0; i < attribute.integers.size(); ++i) out << (i != 0 ? "," : "") << attribute.integers[i];
      out << ']';
      break;
  }
  return out.str();
}

// Why one mapping's attributes did not fit a region, kept as pointers while candidates are tried
// (most mappings sharing a semantic fail here on every call, and nearly all of those failures are
// never reported) and rendered by describeMappingMismatch only for the one rejection a caller is
// told about. Every pointer refers to the mapping or the region of the resolution in progress.
struct MappingMismatch {
  enum class Kind : uint8_t {
    NONE = 0,
    CONSTRAINT_NOT_PROJECTED,  // the mapping constrains an attribute the region does not project
    CONSTRAINT_DIFFERS,        // the region projects it with another value
    SOURCE_NOT_PROJECTED,      // the mapping projects from an attribute the region does not project
    TARGET_INVALID,            // an empty or repeated projection target
  };
  // The check resolution was at when this mapping failed, in the order resolveAgainstMapping runs
  // them. Among the mappings a caller could be told about, the one that got furthest is the nearest
  // miss: a mapping that binds every operand and then differs in one constraint says more about the
  // region than one whose operand count never fitted.
  enum class Stage : uint8_t { ADMISSION = 0, TYPES, BINDING, CONSTRAINT, PROJECTION, CALL_ATTRIBUTES };
  Kind kind = Kind::NONE;
  Stage stage = Stage::ADMISSION;
  const ProgramApiMapping* mapping = nullptr;
  const ProgramAttribute* required = nullptr;  // the mapping's constraint
  const ProgramAttribute* stated = nullptr;    // the region's attribute of that name
  const ProgramAttributeMap* projection = nullptr;
};

// "" for NONE; otherwise ": <what did not fit>", appended to the rejection the resolver reports. An
// attribute is addressed by name on both sides, so a constraint or projection that names nothing the
// region projects (a misspelt or renamed attribute) declines every call exactly like a real value
// mismatch; this is where the two are told apart.
std::string describeMappingMismatch(const MappingMismatch& mismatch, const DispatchProgramMetadata& region) {
  if (mismatch.kind == MappingMismatch::Kind::NONE || mismatch.mapping == nullptr) return std::string();
  const std::string mapping = mismatch.mapping->api + "/" + mismatch.mapping->entry;
  switch (mismatch.kind) {
    case MappingMismatch::Kind::CONSTRAINT_NOT_PROJECTED:
      return ": mapping " + mapping + " constrains attribute '" + mismatch.required->name + "', which this " +
             region.semantic + " region does not project";
    case MappingMismatch::Kind::CONSTRAINT_DIFFERS:
      return ": mapping " + mapping + " requires " + mismatch.required->name + " = " +
             attributeValueText(*mismatch.required) + "; the region states " + attributeValueText(*mismatch.stated);
    case MappingMismatch::Kind::SOURCE_NOT_PROJECTED:
      return ": mapping " + mapping + " projects '" + mismatch.projection->target + "' from attribute '" +
             mismatch.projection->source + "', which this " + region.semantic + " region does not project";
    case MappingMismatch::Kind::TARGET_INVALID:
      return ": mapping " + mapping + " has an empty or repeated projection target '" +
             mismatch.projection->target + "'";
    case MappingMismatch::Kind::NONE:
      break;
  }
  return std::string();
}
std::string passesKey(const std::vector<ReducePass>& passes) {
  std::ostringstream out;
  out << passes.size() << ';';
  for (const auto& pass : passes) {
    out << static_cast<int>(pass.monoid) << ',' << pass.mapMaterialized << ';';
    realBits(out, pass.start);
    field(out, graphKey(pass.map)); field(out, graphKey(pass.finalize));
    out << pass.extras.size() << ';';
    for (const auto& extra : pass.extras) {
      out << static_cast<int>(extra.monoid) << ';';
      realBits(out, extra.start);
      field(out, graphKey(extra.map));
    }
  }
  return out.str();
}

// True when `g`'s root is the bare operand INPUT(index): a map that reads
// the element with no transform (sum/mean/prod's map, never ASum/NormP's
// abs(element) or x*x). The one structural check a REDUCE/1 mapping needs to
// decline a row whose combine wraps its mapped element, since the monoid
// alone (SUM) cannot tell reduce_sum apart from reduce_norm1.
bool reduceGraphIsBareInput(const ExprGraph& g, int32_t index) {
  const auto& nodes = g.nodes();
  if (g.rootIndex() < 0 || static_cast<size_t>(g.rootIndex()) >= nodes.size()) return false;
  const ExprNode& root = nodes[static_cast<size_t>(g.rootIndex())];
  return root.op == ExprOp::INPUT && root.index == index;
}

// reduceProgramOfTriple's finalize convention is INPUT(0) = accumulator,
// INPUT(1) = reduced element count (ReduceContract.h's ReducePass doc). This
// classifies the two shapes a plain single-primitive reduction vendor can
// reproduce without reading native's own finalize math: the bare
// accumulator (sum/max/min/prod), the accumulator divided by the count
// (mean), or (ADR-0159 Section 5 G16) the accumulator's square root --
// NormFrobenius's actual finalize lambda (KernelSpecOpTable.cpp's
// "reduce_float"/NormFrobenius row: `[](ExprGraph& g) { return
// sqrt(g.input(0)); }`, native's reduce_norm2). NormP's general pow finalize
// is OTHER: no reduceRegionMapping / reducePreMapRegionMapping entry may
// claim it.
ReduceFinalizeShape reduceFinalizeShapeOf(const ExprGraph& finalize) {
  if (reduceGraphIsBareInput(finalize, 0)) return ReduceFinalizeShape::IDENTITY;
  const auto& nodes = finalize.nodes();
  if (finalize.rootIndex() < 0 || static_cast<size_t>(finalize.rootIndex()) >= nodes.size())
    return ReduceFinalizeShape::OTHER;
  const ExprNode& root = nodes[static_cast<size_t>(finalize.rootIndex())];
  const auto isInput = [&](int32_t i, int32_t index) {
    return i >= 0 && static_cast<size_t>(i) < nodes.size() && nodes[static_cast<size_t>(i)].op == ExprOp::INPUT &&
           nodes[static_cast<size_t>(i)].index == index;
  };
  if (root.op == ExprOp::DIV && isInput(root.a, 0) && isInput(root.b, 1)) return ReduceFinalizeShape::DIVIDE_BY_COUNT;
  if (root.op == ExprOp::SQRT && isInput(root.a, 0)) return ReduceFinalizeShape::SQRT;
  return ReduceFinalizeShape::OTHER;
}

// REDUCE/1's own pre-map shape (ADR-0159 Section 5 G16, RowDispatch.h's
// ReducePreMap doc): reduceProgramOfTriple's map convention is INPUT(0) =
// the one stream element (reduceGraphIsBareInput's identical leaf).
// KernelSpecOpTable.cpp's actual "reduce_float"/NormFrobenius row (native's
// legacy reduce::NormFrobenius, reduce_norm2's own op) combines
// `acc + v * v` where `v = abs(input(1))` -- decodeCombineMonoid
// (ReduceContract.cpp) extracts `v * v` as the mapped subtree, so the real
// SQUARE shape here is MUL(ABS(x), ABS(x)), not a bare MUL(x, x): |x|^2 and
// x^2 are the same real value, so this recognises either spelling as the
// identical idiom. ASum's row (`acc + abs(input(1))`) extracts to a bare
// ABS(x), matching the ABS case directly. Mirrors classifyUnaryMathDispatch's
// own square idiom check (checked by what each operand IS, never by shared
// node index) and its `computeType`/`noContraction` guard, since a
// precision-scoped or non-contraction-boundary root is not the plain
// primitive either classifier proves.
ReducePreMap classifyReducePreMap(const ExprGraph& map) {
  if (reduceGraphIsBareInput(map, 0)) return ReducePreMap::NONE;
  const auto& nodes = map.nodes();
  if (map.rootIndex() < 0 || static_cast<size_t>(map.rootIndex()) >= nodes.size()) return ReducePreMap::OTHER;
  const ExprNode& root = nodes[static_cast<size_t>(map.rootIndex())];
  if (root.computeType != DataType::UNKNOWN || root.noContraction) return ReducePreMap::OTHER;
  const auto isElement = [&](int32_t index) {
    return index >= 0 && static_cast<size_t>(index) < nodes.size() &&
           nodes[static_cast<size_t>(index)].op == ExprOp::INPUT && nodes[static_cast<size_t>(index)].index == 0;
  };
  // Accepts the bare element OR a bare ABS of it -- |x| and x feed an
  // identical SQUARE result, and NormFrobenius's real map wraps each operand
  // in ABS (see doc above).
  const auto isElementOrAbsElement = [&](int32_t index) {
    if (isElement(index)) return true;
    if (index < 0 || static_cast<size_t>(index) >= nodes.size()) return false;
    const ExprNode& node = nodes[static_cast<size_t>(index)];
    return node.op == ExprOp::ABS && node.computeType == DataType::UNKNOWN && !node.noContraction &&
           isElement(node.a);
  };
  if (root.op == ExprOp::ABS && isElement(root.a)) return ReducePreMap::ABS;
  if (root.op == ExprOp::MUL && isElementOrAbsElement(root.a) && isElementOrAbsElement(root.b))
    return ReducePreMap::SQUARE;
  return ReducePreMap::OTHER;
}

// Whether the user permits a rounded contraction reading. Lane-neutral: the
// one place any lane's CONTRACT precision permission comes from; no lane
// statement reads an environment flag.
//   RIGHT_STORAGE: dspFp16Compute ("FP32 matmul inputs auto-cast to 16-bit
//     for a tensor-core GEMM with FP32 accumulation"): the FP32 operand of an
//     FP32 x HALF/BF16 product is read in the 16-bit storage.
//   TF32: the user's TF32 opt-in for FLOAT32 GEMM inputs -- the native
//     reference's own (cublasTf32Enabled, which sets the cuBLAS TF32 tensor-op
//     math mode, cublasHelper.cu:432-450) or the legacy compiled-lane spelling
//     of the same opt-in (tritonTf32Enabled). Either one permits it.
// Both default off: the default reading is EXACT, which is the native
// reference semantics (MmulHelper.cu widens a HALF/BF16 operand to FLOAT32
// and never narrows the FLOAT32 operand; MmulHelper.cpp likewise).
bool contractReadingPermitted(ContractInputPrecision reading) {
  // Both opt-ins are runtime oracles (RuntimeOracles.h).
  switch (reading) {
    case ContractInputPrecision::EXACT: return true;
    case ContractInputPrecision::RIGHT_STORAGE: return fp16ComputePermitted();
    case ContractInputPrecision::TF32: return tf32Permitted();
  }
  return false;
}

// The coarsest operand reading (ContractInputPrecision) permitted for one
// dense contraction request (contractReadingPermitted), applied only where
// the reading is defined for the tuple (contractSignatureDefect). A lane
// offering only the exact reading still satisfies the request
// (contractSatisfies). The permission is read here, at the request, never
// inside a lane's statement.
ContractInputPrecision permittedContractReading(const ContractSignature& signature) {
  if (signature.association != MatmulProgramKind::TILED_DOT || signature.rounding != ContractRounding::NATIVE_DOT)
    return ContractInputPrecision::EXACT;
  for (const auto reading : {ContractInputPrecision::RIGHT_STORAGE, ContractInputPrecision::TF32}) {
    if (!contractReadingPermitted(reading)) continue;
    ContractSignature rounded = signature;
    rounded.inputPrecision = reading;
    if (contractSignatureDefect(rounded).empty()) return reading;
  }
  return ContractInputPrecision::EXACT;
}

// One contraction operand's addressing folded to {b, outer, inner}: its
// non-unit dims, read last to first, must be `inner` digits, then `outer`
// digits, then BATCH digits (no interleaving), each component a complete
// C-order decomposition (a digit's divisor is the product of the extents of the
// same component's digits after it). b is the batch when the operand carries
// every batch digit and 1 when it carries none (shared across the batch); a
// partially broadcast batch does not fold. Extent-1 dims address nothing and
// are skipped.
bool presentContractOperand(const std::vector<MatmulDim>& dims, const MatmulAddressing& a,
                            MatmulDim::Component outer, MatmulDim::Component inner,
                            std::vector<LongType>& presented) {
  const MatmulDim::Component order[3] = {MatmulDim::BATCH, outer, inner};
  const LongType extents[3] = {a.batch, outer == MatmulDim::M ? a.m : outer == MatmulDim::K ? a.k : a.n,
                               inner == MatmulDim::M ? a.m : inner == MatmulDim::K ? a.k : a.n};
  LongType product[3] = {1, 1, 1};
  int stage = 2;
  for (size_t i = dims.size(); i-- > 0;) {
    const MatmulDim& dim = dims[i];
    if (dim.extent == 1) continue;
    while (stage >= 0 && order[stage] != dim.component) --stage;
    if (stage < 0 || dim.divisor != product[stage]) return false;
    product[stage] *= dim.extent;
  }
  if (product[1] != extents[1] || product[2] != extents[2]) return false;
  if (product[0] != 1 && product[0] != a.batch) return false;
  presented = {product[0], product[1], product[2]};
  return true;
}

// Whether `mapping` declares coverage for the SAME op the region describes,
// never a different op that happens to share `region.semantic` (ELEMENTWISE/1
// covers both activation mappings keyed by "activation" and unary-math
// mappings keyed by "unary_op"; ELEMENTWISE_BINARY/1 covers both binary-op
// mappings keyed by "binary_op" and activation-gradient mappings keyed by
// "elementwise_body"+"activation"; LAYOUT/1 covers every LayoutExpansion kind
// keyed by "expansion"; NORM/1 covers every NormRegionKind keyed by
// "norm_kind"). A mapping's `constraints` are the only vocabulary that pins it
// to one op's identity (ProgramApiMapping::semantic documents that the
// semantic key never carries an op name/hash); this is the exact equality
// test the per-mapping admission constraint check below already applies, run
// early so a caller can tell an op-identical candidate's own failure from an
// unrelated mapping's. A mapping with no constraints at all (a GEMM-shaped
// CONTRACT/1 primitive, fungible across every matmul-like row) matches
// vacuously: it never discriminates by op, so it never misattributes one.
bool mappingIdentityMatches(const ProgramApiMapping& mapping, const DispatchProgramMetadata& region) {
  for (const auto& constraint : mapping.constraints) {
    const ProgramAttribute* value = nullptr;
    for (const auto& attribute : region.attributes) {
      if (attribute.name == constraint.name) { value = &attribute; break; }
    }
    if (value == nullptr || !sameAttribute(*value, constraint)) return false;
  }
  return true;
}

// A short, human-readable rendering of the attributes that distinguish ONE op
// from the others `region.semantic` is shared with (see mappingIdentityMatches
// above for the actual op-identity vocabulary). Used only to name the op in a
// decline reason when no mapping in the table even claims it; falls back to
// the bare semantic key when the region carries none of the known
// identity-bearing attribute names (every other region is the only op its
// semantic ever describes, so there is nothing to disambiguate).
constexpr const char* kIdentityAttributeNames[] = {
    "activation", "unary_op", "binary_op", "norm_kind", "expansion", "elementwise_body"};

// Whether `mapping` pins one of those attributes to a value the region does not state: it is a
// mapping for another op of the same semantic (oneDNN's permute mapping beside a STACK region), so
// whichever of its checks fails first says nothing about this op.
bool mappingNamesAnotherOp(const ProgramApiMapping& mapping, const DispatchProgramMetadata& region) {
  for (const auto& constraint : mapping.constraints) {
    if (std::none_of(std::begin(kIdentityAttributeNames), std::end(kIdentityAttributeNames),
                     [&](const char* name) { return constraint.name == name; }))
      continue;
    const auto stated = std::find_if(region.attributes.begin(), region.attributes.end(),
                                     [&](const ProgramAttribute& value) { return value.name == constraint.name; });
    if (stated == region.attributes.end() || !sameAttribute(*stated, constraint)) return true;
  }
  return false;
}

std::string describeRegionIdentity(const DispatchProgramMetadata& region) {
  std::ostringstream out;
  bool first = true;
  for (const char* name : kIdentityAttributeNames) {
    for (const auto& attribute : region.attributes) {
      if (attribute.name != name) continue;
      if (!first) out << ",";
      first = false;
      out << name << "=";
      if (attribute.kind == ProgramAttribute::Kind::INTEGERS && attribute.integers.size() == 1)
        out << attribute.integers[0];
      else if (attribute.kind == ProgramAttribute::Kind::TEXT)
        out << attribute.text;
      else
        out << "(" << attribute.integers.size() << " values)";
    }
  }
  return first ? region.semantic : out.str();
}

const char* contractRoundingName(ContractRounding rounding) {
  switch (rounding) {
    case ContractRounding::COMPUTE_EACH_STEP: return "COMPUTE_EACH_STEP";
    case ContractRounding::NATIVE_DOT: return "NATIVE_DOT";
    case ContractRounding::SEPARATE_MUL_ADD: return "SEPARATE_MUL_ADD";
  }
  return "UNKNOWN";
}

const char* contractInputPrecisionName(ContractInputPrecision precision) {
  switch (precision) {
    case ContractInputPrecision::EXACT: return "EXACT";
    case ContractInputPrecision::TF32: return "TF32";
    case ContractInputPrecision::RIGHT_STORAGE: return "RIGHT_STORAGE";
  }
  return "UNKNOWN";
}

// Every offered tuple failed contractSatisfies(offered, requested) (the loop
// just above this call site): name the exact boundary/rounding/association
// fields involved so the decline states what was asked and what the closest
// offered tuple holds instead of the one-sentence summary every CONTRACT
// region used to share regardless of row. "Closest" is the offered tuple
// agreeing with the request on the most of {left, right, compute, result,
// association, rounding, inputPrecision}; ties keep registration order.
std::string contractTupleMismatchReason(const ContractSignature& requested,
                                        const std::vector<ContractSignature>& offered) {
  std::ostringstream out;
  out << "requested boundary left=" << DataTypeUtils::asString(requested.left)
      << " right=" << DataTypeUtils::asString(requested.right)
      << " compute=" << DataTypeUtils::asString(requested.compute)
      << " result=" << DataTypeUtils::asString(requested.result)
      << " association=" << matmulProgramKindName(requested.association)
      << " rounding=" << contractRoundingName(requested.rounding)
      << " inputPrecision=" << contractInputPrecisionName(requested.inputPrecision);
  if (offered.empty()) {
    out << "; mapping declares no CONTRACT tuple";
    return out.str();
  }
  const ContractSignature* best = &offered.front();
  int bestScore = -1;
  for (const auto& candidate : offered) {
    const int score = (candidate.left == requested.left) + (candidate.right == requested.right) +
                       (candidate.compute == requested.compute) + (candidate.result == requested.result) +
                       (candidate.association == requested.association) +
                       (candidate.rounding == requested.rounding) +
                       (candidate.inputPrecision == requested.inputPrecision);
    if (score > bestScore) { bestScore = score; best = &candidate; }
  }
  out << "; closest mapping tuple offers left=" << DataTypeUtils::asString(best->left)
      << " right=" << DataTypeUtils::asString(best->right)
      << " compute=" << DataTypeUtils::asString(best->compute)
      << " result=" << DataTypeUtils::asString(best->result)
      << " association=" << matmulProgramKindName(best->association)
      << " rounding=" << contractRoundingName(best->rounding)
      << " inputPrecision=" << contractInputPrecisionName(best->inputPrecision);
  return out.str();
}

}  // namespace

// ADR-0155 Section 1 (item G): public forwarders for the anonymous-namespace
// ProgramAttribute builders above, so another region-projection file (e.g.
// ElementwiseBinaryRegion.cpp) building its own DispatchProgramMetadata/
// ProgramApiMapping attributes shares this ONE ints/text/reals
// implementation instead of a per-file copy. Named programInts/programText/
// programReals (not the bare `ints`/`text`/`reals` the 120+ call sites in
// this file already use) because those names are common enough to risk an
// ODR collision once given external linkage; everything inside this
// translation unit keeps calling the short anonymous-namespace names
// unchanged.
ProgramAttribute programInts(const std::string& name, std::vector<LongType> values) {
  return ints(name, std::move(values));
}
ProgramAttribute programText(const std::string& name, const std::string& value) { return text(name, value); }
ProgramAttribute programReals(const std::string& name, const std::vector<double>& values) {
  return reals(name, values);
}

ContractSignature dispatchContractSignature(const RowDispatch& d, size_t right, bool accumulatorResult) {
  ContractSignature signature;
  const auto& a = d.matmulAddressing;
  const auto& left = d.slot.inputs.at(static_cast<size_t>(a.leftInput));
  const auto& weight = d.slot.inputs.at(static_cast<size_t>(a.rightInputs.at(right)));
  signature.left = d.matmulProgram.hasLeftPrologue() ? d.compute : left.type;
  signature.leftQuant = d.matmulProgram.hasLeftPrologue() ? QuantFormat::NONE : left.quantFormat;
  signature.right = weight.type; signature.rightQuant = weight.quantFormat;
  signature.compute = signature.accumulator = d.compute;
  signature.result = accumulatorResult ? d.compute : d.storage;
  signature.association = d.matmul.kind;
  signature.rounding = d.matmul.kind == MatmulProgramKind::SERIAL_FMA ?
      ContractRounding::COMPUTE_EACH_STEP : ContractRounding::NATIVE_DOT;
  signature.narrowing = signature.result == signature.accumulator ? ContractNarrowing::NONE : ContractNarrowing::STORAGE_ROUND;
  signature.inputPrecision = permittedContractReading(signature);
  return signature;
}

// CONTRACT_LIST/1 (ADR-0159 Section 5 G5): the operand-list contraction
// (MatmulArgSpec::operandLists, batched_gemm) as ONE central region with a batch
// count, the CONTRACT family's list form. Pair p contracts region input p (A_p)
// with region input pairs + p (B_p) into region output p; region inputs 2p and
// 2p + 1 are alpha and beta (empty = BLAS 1 / 0, one value = every pair, else one
// per pair). Every pair carries the same bare TILED_DOT ContractSignature, so
// `contracts` holds it once. Attributes: transpose {tA, tB}, contraction_order,
// extent {pairs, M, K, N}, contract_list {pairs, alpha position, beta position},
// value_baked_inputs {alpha, beta} (a vendor reads both on the host) and
// value_stable_inputs for whichever the plan proved fixed. It is a distinct
// semantic, not CONTRACT/1: CONTRACT/1 is exactly two operands and one result,
// and the MATMUL epilogue claim (DelegationBackend.cpp) is keyed on it.
static bool projectContractListRegion(const RowDispatch& d, DispatchProgramMetadata& result) {
  const auto& c = d.matmul;
  const int pairs = c.listPairs();
  if (pairs < 1 || c.rightInputs.size() != static_cast<size_t>(pairs) || c.alphaInput < 0 || c.betaInput < 0 ||
      d.slot.outputs.size() != static_cast<size_t>(pairs)) {
    result.reason = "the operand-list contraction does not wire alpha, beta, p left, p right and p results";
    return false;
  }
  const auto inputAt = [&](int index) -> const SlotOperand* {
    return index >= 0 && static_cast<size_t>(index) < d.slot.inputs.size() ? &d.slot.inputs[static_cast<size_t>(index)]
                                                                           : nullptr;
  };
  const SlotOperand* a0 = inputAt(c.leftInputs[0]);
  const SlotOperand* b0 = inputAt(c.rightInputs[0]);
  if (a0 == nullptr || b0 == nullptr || inputAt(c.alphaInput) == nullptr || inputAt(c.betaInput) == nullptr) {
    result.reason = "an operand-list input is outside the slot";
    return false;
  }
  if (a0->shape.size() != 2 || b0->shape.size() != 2) {
    result.reason = "operand-list matrices are rank 2";
    return false;
  }
  const LongType m = c.transposeA ? a0->shape[1] : a0->shape[0];
  const LongType k = c.transposeA ? a0->shape[0] : a0->shape[1];
  const LongType n = c.transposeB ? b0->shape[0] : b0->shape[1];
  if ((c.transposeB ? b0->shape[1] : b0->shape[0]) != k) {
    result.reason = "the first pair's contraction extents disagree";
    return false;
  }
  for (int pair = 0; pair < pairs; ++pair) {
    const SlotOperand* a = inputAt(c.leftInputs[static_cast<size_t>(pair)]);
    const SlotOperand* b = inputAt(c.rightInputs[static_cast<size_t>(pair)]);
    const SlotOperand& out = d.slot.outputs[static_cast<size_t>(pair)];
    if (a == nullptr || b == nullptr) {
      result.reason = "an operand-list matrix is outside the slot";
      return false;
    }
    if (a->type != a0->type || b->type != b0->type || out.type != d.storage || a->quantFormat != a0->quantFormat ||
        b->quantFormat != b0->quantFormat || out.quantFormat != QuantFormat::NONE) {
      result.reason = "every pair shares one boundary signature";
      return false;
    }
    if (a->shape != a0->shape || b->shape != b0->shape || out.shape != std::vector<LongType>{m, n}) {
      result.reason = "every pair contracts the same [M, K] x [K, N] -> [M, N] extents";
      return false;
    }
  }
  ContractSignature signature;
  signature.left = a0->type; signature.leftQuant = a0->quantFormat;
  signature.right = b0->type; signature.rightQuant = b0->quantFormat;
  signature.compute = signature.accumulator = d.compute;
  signature.result = d.storage;
  signature.association = c.kind;
  signature.rounding = c.kind == MatmulProgramKind::SERIAL_FMA ? ContractRounding::COMPUTE_EACH_STEP
                                                               : ContractRounding::NATIVE_DOT;
  signature.narrowing = signature.result == signature.accumulator ? ContractNarrowing::NONE
                                                                  : ContractNarrowing::STORAGE_ROUND;
  signature.inputPrecision = permittedContractReading(signature);

  const LongType alphaPosition = 2 * pairs, betaPosition = 2 * pairs + 1;
  result.semantic = "CONTRACT_LIST/1";
  result.contracts = {signature};
  result.inputs.assign(c.leftInputs.begin(), c.leftInputs.end());
  result.inputs.insert(result.inputs.end(), c.rightInputs.begin(), c.rightInputs.end());
  result.inputs.push_back(c.alphaInput);
  result.inputs.push_back(c.betaInput);
  for (int pair = 0; pair < pairs; ++pair) result.outputs.push_back(pair);
  result.variadicInputs = result.variadicOutputs = true;
  result.attributes = {ints("transpose", {c.transposeA, c.transposeB}),
      ints("contraction_order", {static_cast<LongType>(c.kind)}),
      ints("extent", {pairs, m, k, n}),
      ints("contract_list", {pairs, alphaPosition, betaPosition}),
      ints("value_baked_inputs", {alphaPosition, betaPosition})};
  std::vector<LongType> stable;
  if (inputAt(c.alphaInput)->valuesKeyed) stable.push_back(alphaPosition);
  if (inputAt(c.betaInput)->valuesKeyed) stable.push_back(betaPosition);
  if (!stable.empty()) result.attributes.push_back(ints("value_stable_inputs", std::move(stable)));
  return true;
}

// CAST/1 / CAST_PAIRS/1 (ADR-0141, RowDispatch.h's own doc comment above this
// declaration): each output forwards the input describeCast recorded
// (RowDispatchSelect.cpp), same shape on both sides of every pair -- proved by
// its own kernelExprCopyRead before d.kind ever became RowProgramKind::CAST --
// so this projection carries no placement/broadcast attributes, only each
// pair's central (step, from, to) CastProgram.
bool projectCastRegion(const RowDispatch& d, DispatchProgramMetadata& result) {
  if (d.castPairs.empty() || d.castPairs.size() != d.slot.outputs.size()) {
    result.reason = "CAST needs one recorded forwarded input per output in the slot";
    return false;
  }
  std::vector<LongType> steps, from, to;
  std::vector<int> sources;
  for (const RowDispatch::CastPair& pair : d.castPairs) {
    if (pair.source < 0 || static_cast<size_t>(pair.source) >= d.slot.inputs.size()) {
      result.reason = "CAST forwards input " + std::to_string(pair.source) + ", which is not a slot input";
      return false;
    }
    sources.push_back(pair.source);
    steps.push_back(static_cast<LongType>(pair.program.step));
    from.push_back(static_cast<LongType>(pair.program.from));
    to.push_back(static_cast<LongType>(pair.program.to));
  }
  result.attributes = {ints("cast_step", steps), ints("cast_from", from), ints("cast_to", to)};
  if (d.castPairs.size() == 1) {
    result.semantic = "CAST/1";
    result.inputs = sources;
    result.outputs = {0};
    return true;
  }
  // Several independent pairs (identity_n): output k forwards inputs[k]. The
  // arity varies per call, so the per-operand attributes are not projected.
  result.semantic = "CAST_PAIRS/1";
  result.inputs = sources;
  for (size_t k = 0; k < d.castPairs.size(); ++k) result.outputs.push_back(static_cast<int>(k));
  result.variadicInputs = true;
  result.variadicOutputs = true;
  return true;
}

// A cast does no arithmetic: emitDispatch reads the source in its own storage
// and NARROWs it straight into the output's storage, so the bound compute type
// only states how a lane holds an output value. HALF / BFLOAT16 are storage
// formats held widened to FLOAT32 (ADR-0154), exactly as a MAP row's OUTPUT
// compute resolves them (nativeFloatCompute); binding them as the compute type
// made every lane that holds 16-bit floats only as storage (CPU-MLIR, Triton)
// refuse a cast into them. Every other output type is its own compute type.
//
// FLOAT8 / FLOAT8_E5M2 outputs are the same story with a different carrier:
// their storage is the one-byte FP8 code (ConversionCompositions.h's
// FP8_NARROW decodes/encodes that byte; cpuFusedKernelElementBits and
// ElementTypeMlir.h's kspecElementType asStorage spelling both hold it as
// i8/UINT8), never a real MLIR float. Binding FLOAT8 as compute made
// CpuLaneTypeMetadata::bindTypes reject the row outright ("computes in
// FLOAT32, DOUBLE or an integer / BOOL type, not FLOAT8") because FP8 is
// neither of those, so a CPU-MLIR-pinned FP8 cast failed admission before the
// lane's own storedFp8 storage handling (CpuKernelExprLane.cpp) was ever
// reached (Fp8ConversionLaneParityTest.cpuMlirNarrowAndWiden). FP8 outputs
// therefore bind the UINT8 byte carrier as compute, with the FLOAT8 dtype
// staying in storage where every lane's FP8 handling already lives.
DataType castBoundCompute(DataType output) {
  if (output == DataType::FLOAT8 || output == DataType::FLOAT8_E5M2) return DataType::UINT8;
  return floatAccumulatorOf(output, FloatAccumulatorPolicy::WIDEN_HALF_BF16);
}

namespace {
// The names of dispatchProgramMetadata's common tail: the region's compute and storage types, and
// <stem><i> for the shape, strides, order and storage of input or output i of a fixed-arity side.
// One list, read by the tail that states them and by programCallCarriesAttribute, so the two
// cannot name different attributes.
enum TailFact { TAIL_SHAPE = 0, TAIL_STRIDES, TAIL_ORDER, TAIL_STORAGE };
constexpr const char* kTailComputeType = "compute_type";
constexpr const char* kTailStorageType = "storage_type";
constexpr const char* kTailInputStems[] = {"input_shape_", "input_strides_", "input_order_", "input_storage_"};
constexpr const char* kTailOutputStems[] = {"output_shape_", "output_strides_", "output_order_", "output_storage_"};

// A region input with no backing operand (-1 in DispatchProgramMetadata::inputs: a bound tArg
// literal, ElementwiseBinaryRegion.cpp's bound-operand branch, named by the region's own
// "materialized_scalar_inputs") as the delegation executor materializes it -- one element, C order,
// the region's storage type (resolveDelegationCall). The tail states it and the
// resolved call describes it from this one place, so a mapping reads the array it is handed.
constexpr const char* kMaterializedScalarInputs = "materialized_scalar_inputs";
ProgramTensorDescriptor materializedScalarOperand(DataType storage) {
  return ProgramTensorDescriptor{{1}, {1}, storage, QuantFormat::NONE, 'c'};
}

// RESAMPLE/1's "nearest_index_rule" (ResampleRegionMapping.h): whether this NEAREST call's own source-index
// sequence equals the half-pixel-centers rule floor((y + 1/2) * in / out) on BOTH spatial axes, stated once here
// so no vendor re-derives it and each vendor's mapping constrains the fact instead of one coordinate transform.
//
// The comparison is exact where the two sides are exact:
//  - the op's side is helpers::resizeNearestSourceIndex(y, in, out, align_corners, half_pixel_centers), the
//    index resizeNeighborImpl reads for the op's three modes with the op's own float arithmetic and clamp;
//  - the rule's side is floor((2y + 1) * in / (2 * out)) in integer arithmetic. Every term is non-negative, so
//    C++ truncating division is the floor; (2y + 1) < 2^25 and in <= 2^24 keep the product below 2^49, so no
//    overflow and no rounding enter on this side.
// "half_pixel_floor/1" therefore means the two sequences are identical for every y on both axes; the
// descriptor says nothing weaker and nothing a float evaluation order could change.
//
// resizeNearestSourceIndex is the op's index only for the resize_nearest_neighbor argument convention at a
// float work type, so any other call is "op_rule/1" without a comparison: image_resize states its coordinate
// transform and nearest mode itself (ResizeProgram::imageResizeContract; its align_corners/half_pixel_centers
// stay false and say nothing of its index), and a DOUBLE work type evaluates the scale in double where the
// function evaluates it in float. An extent outside [1, 2^24] is likewise not compared: it keeps the integer
// side overflow-free and bounds the loop, and it is the bound the vendor primitives' own per-axis index checks
// already apply (sameNearestIndices), so no call a vendor could take is lost. The result is a function of
// (in, out, align_corners, half_pixel_centers) per axis plus those two call properties; the cost is one pass
// over each output axis, the pass those vendor checks make again per admitted call.
const char* resampleNearestIndexRule(const ResizeProgram& p) {
  if (p.imageResizeContract || p.computeType() == DataType::DOUBLE) return kResampleNearestOpRule;
  constexpr LongType kExtentLimit = LongType{1} << 24;
  for (size_t axis = 1; axis <= 2; ++axis) {
    const LongType in = p.inputShape[axis], out = p.outputShape[axis];
    if (in < 1 || out < 1 || in > kExtentLimit || out > kExtentLimit) return kResampleNearestOpRule;
    for (LongType y = 0; y < out; ++y) {
      const LongType halfPixelFloor = ((2 * y + 1) * in) / (2 * out);
      if (ops::helpers::resizeNearestSourceIndex(y, in, out, p.alignCorners, p.halfPixelCenters) != halfPixelFloor)
        return kResampleNearestOpRule;
    }
  }
  return kResampleNearestHalfPixelFloor;
}

// kWindowMaxNanFirstPolicy (RowDispatch.h) is native's max-pool rule (pooling ADR 0181 rules 1 and 5, ADR 0182). It
// is projected for a max-pool region where kWindowMaxPolicy's seed composition (seed_pick(vendorMax(seed_pick(tap))),
// the rule native had before ADR 0182) differs from it, so a mapping pinned to kWindowMaxPolicy never matches such a
// region; a mapping whose translator folds the rule itself states it (WindowRegionTuple::maxPolicy, windowTapPlan).

// True when some output cell's window holds no in-range tap (rule 1). Decided from the geometry alone, the same
// walk onednnPrimitives.cpp's poolWindowsCanBeEmpty makes over a decoded region.
bool poolWindowsCanBeEmpty(const ConvolutionContract& c, const std::vector<LongType>& spatialInput,
                           const std::vector<LongType>& spatialOutput) {
  for (size_t i = 0; i < spatialInput.size() && i < spatialOutput.size(); ++i) {
    const LongType in = spatialInput[i], out = spatialOutput[i];
    const LongType k = c.kernel[i], s = c.stride[i], p = c.padBefore[i], dil = c.dilation[i];
    for (LongType o = 0; o < out; ++o) {
      bool anyTap = false;
      for (LongType t = 0; t < k && !anyTap; ++t) {
        const LongType position = o * s - p + t * dil;
        anyTap = position >= 0 && position < in;
      }
      if (!anyTap) return true;
    }
  }
  return false;
}

// The max policy a POOL/1 region states. The seed composition equals native exactly when the storage has no NaN and
// no -inf (an integer or bool type: the seed is its lowest value, which only a tap equal to it reaches, and first-tap
// ties agree) and every window holds an in-range tap. A float max fold differs on NaN (native keeps the first NaN,
// the composition drops it) and on an all -inf window (native -inf, the composition the finite seed). An average
// pool never reads the max rule (a p-norm pool states no POOL/1 region at all: poolRegionRejection).
const char* windowMaxPolicyOf(bool maximum, const ConvolutionContract& c, const std::vector<LongType>& spatialInput,
                              const std::vector<LongType>& spatialOutput) {
  if (!maximum) return kWindowMaxPolicy;
  if (elementTypeInfo(c.inputType).isFloat()) return kWindowMaxNanFirstPolicy;
  if (poolWindowsCanBeEmpty(c, spatialInput, spatialOutput)) return kWindowMaxNanFirstPolicy;
  return kWindowMaxPolicy;
}

// What POOL/1 can state about a window program: a max or an average pool over one data operand, the one gradient operand a
// backward row binds, and one pooled result. Its `pool` tuple is (average, backward, includePad, forwardDivides) and its
// `roles` name a data and a gradient operand, so a program outside that vocabulary would be described as another one: a
// forward p-norm pool as the max pool whose tuple it shares (no attribute carries its exponent or epsilon), a second
// operand summed at each window's winning taps or an index result as an operand or a result no role names. Such a row
// states no region (ROWREGION NONE:<reason>, as every other projection that cannot express a row declines) rather than
// leaving every vendor mapping to refuse it through an `expansion` pin and an operand count its own table happens to carry.
std::string poolRegionRejection(const PoolingProgram& p) {
  if (p.pnorm()) return "POOL/1 states no p-norm exponent or epsilon, so a p-norm pool has no region";
  if (p.secondOperandAtWinningTap)
    return "POOL/1 names no second operand summed at the winning taps, so adaptive max pooling's second-order gradient has "
           "no region";
  if (p.argmaxOutSlot >= 0) return "POOL/1 names no index result, so a max pool with an argmax output has no region";
  return {};
}
}  // namespace

// ProgramApiMappingCheck.h.
bool programCallCarriesAttribute(const std::string& name) {
  if (name == kTailComputeType || name == kTailStorageType) return true;
  const auto indexed = [&name](const char* stem) {
    const size_t length = std::strlen(stem);
    return name.size() > length && name.compare(0, length, stem) == 0 &&
           std::all_of(name.begin() + static_cast<std::ptrdiff_t>(length), name.end(),
                       [](unsigned char c) { return std::isdigit(c) != 0; });
  };
  for (const char* stem : kTailInputStems)
    if (indexed(stem)) return true;
  for (const char* stem : kTailOutputStems)
    if (indexed(stem)) return true;
  return false;
}

// LoweringContractIdentity.h: the tail's per-operand extents and strides, from the stems the tail writes.
bool programAttributeIsOperandExtent(const std::string& name) {
  const auto indexed = [&name](const char* stem) {
    const size_t length = std::strlen(stem);
    return name.size() > length && name.compare(0, length, stem) == 0 &&
           std::all_of(name.begin() + static_cast<std::ptrdiff_t>(length), name.end(),
                       [](unsigned char c) { return std::isdigit(c) != 0; });
  };
  return indexed(kTailInputStems[TAIL_SHAPE]) || indexed(kTailInputStems[TAIL_STRIDES]) ||
         indexed(kTailOutputStems[TAIL_SHAPE]) || indexed(kTailOutputStems[TAIL_STRIDES]);
}

DispatchProgramMetadata dispatchProgramMetadata(const RowDispatch& d) {
  DispatchProgramMetadata result;
  if (!d.hasProgram()) { result.reason = d.nativeReason; return result; }
  // These are shared family projections, not backend adapters or op matches.
  // A family without a complete projection cannot match any API mapping.
  switch (d.kind) {
    case RowProgramKind::MATMUL: {
      const auto& c = d.matmul;
      const auto& p = d.matmulProgram;
      // An operand list (batched_gemm) projects as ONE CONTRACT_LIST/1 region
      // even though its central program is one GEMM part per pair
      // (matmulParts): a delegation lane maps the whole list onto its batched
      // primitive, and a lane without that mapping runs the parts.
      if (c.arguments.operandLists) {
        if (!projectContractListRegion(d, result)) return result;
        break;
      }
      if (!d.matmulParts.empty()) {
        result.reason = "a backward pair has no one-region projection; each part projects as its own forward GEMM "
                        "(matmulParts)";
        return result;
      }
      // Only a bare reusable contraction can map to a bare API. Prologues,
      // side reductions and epilogues remain central primitive regions; an
      // opaque MATMUL/1 attribute blob is not executable by a MatMul ABI.
      // The one exception is an epilogue that is exactly one vendor epilogue
      // family (EpilogueDescriptor.h: LINEAR alpha/beta, BIAS, BIAS +
      // RELU / sigmoid GELU / SILU / CLAMP, xw_plus_b's storageRound(acc) +
      // bias): it projects as CONTRACT_EPILOGUE/1 -- the CONTRACT/1 region
      // plus the epilogue_* family attributes, with the bias as a third input
      // -- so a DELEGATION lane can map it onto its fused GEMM primitive
      // (post-ops, fused activation codes) from the central description.
      EpilogueDescriptor epilogue;
      bool epilogueRegion = false;
      // ADR-0155 Section 1 fix: matmulGemmProgram (MatmulContract.cpp) always
      // builds at least a one-node identity epilogue graph (`return
      // g.input(0);`, pushed as an ExprOp::INPUT node), so `p.epilogue.empty()`
      // is never true and cannot tell "no epilogue" apart from "a real
      // epilogue". The shared bare-input predicate REDUCE/1's projection
      // already uses for the identical question (reduceGraphIsBareInput,
      // defined above) classifies a graph that is exactly `input(0)` as
      // carrying no epilogue, so a plain GEMM (alpha=1, beta=0, no bias/
      // activation/residual) projects CONTRACT/1 and an alpha/beta GEMM
      // projects CONTRACT_EPILOGUE/1 -- the same predicate a lane reads from
      // the epilogue graph directly, never a second ad hoc identity test.
      const bool hasRealEpilogue = !p.epilogue.empty() && !reduceGraphIsBareInput(p.epilogue, 0);
      // The contraction's operands as MatmulContract states them: {left, right}, or, for a biased
      // contraction (xw_plus_b), {left, bias, right} with the bias its one epilogue parameter
      // (numParams == 1). The bias binds as the region's third input below, never as a contraction operand.
      const bool plainOperands = c.numParams == 0 && c.operandInputs.size() == 2;
      const bool biasOperands = c.numParams == 1 && c.biasInput >= 0 && c.operandInputs.size() == 3 &&
                                c.operandInputs[1] == c.biasInput;
      // An eager GEMM whose nonzero beta reads its caller-supplied output: {left, C, right}, C the one epilogue
      // parameter (MatmulContract::priorOutputInput, matmulGemmPriorOutputProgram).
      const bool priorOperands = c.numParams == 1 && c.priorOutputInput >= 0 && c.operandInputs.size() == 3 &&
                                 c.operandInputs[1] == c.priorOutputInput;
      if (p.leftPrologue.empty() && p.passes.empty() && p.extraAccumulators == 0 &&
          (plainOperands || biasOperands || priorOperands) && hasRealEpilogue) {
        epilogue = classifyMatmulContractEpilogue(c);
        // The epilogue reads the bias exactly when the contraction carries one, and the prior output exactly
        // when the contraction reads it.
        epilogueRegion = epilogue.recognised() && epilogueFamily(epilogue) != EpilogueFamily::NONE &&
                         epilogue.bias == biasOperands && epilogue.priorOutput == priorOperands;
      }
      if (!epilogueRegion &&
          (!p.leftPrologue.empty() || hasRealEpilogue || !p.passes.empty() ||
           p.extraAccumulators != 0 || c.numParams != 0 || c.operandInputs.size() != 2)) {
        result.reason = "composite contraction requires central prologue/fold/contract/epilogue regions";
        if (hasRealEpilogue && !epilogue.reason.empty()) result.reason += " (epilogue: " + epilogue.reason + ")";
        return result;
      }
      const auto& addressing = d.matmulAddressing;
      // Every operand is presented as [b, rows, cols] folded from its own
      // addressing (presentContractOperand): b = batch, or 1 for an operand
      // shared across the batch (a rank-2 weight against a batched
      // activation); rows/cols the C-order fold of its outer/inner digits
      // (xw_plus_b's [B, S, K] activation is [B*S, K]). A transposed operand is
      // presented as stored ([K, M] / [N, K]) with the `transpose` attribute
      // saying so; the logical extents stay M, K, N. The fold is the region's
      // `contract_presentation`, which a delegation lane applies as a reshape
      // (DelegationBackend.h's contractPresentation adapter).
      std::vector<LongType> leftPresented, rightPresented, outputPresented;
      if (addressing.rightInputs.size() != 1 || addressing.rights.size() != 1 ||
          !presentContractOperand(addressing.left, addressing, c.transposeA ? MatmulDim::K : MatmulDim::M,
                                  c.transposeA ? MatmulDim::M : MatmulDim::K, leftPresented) ||
          !presentContractOperand(addressing.rights[0], addressing, c.transposeB ? MatmulDim::N : MatmulDim::K,
                                  c.transposeB ? MatmulDim::K : MatmulDim::N, rightPresented) ||
          !presentContractOperand(addressing.output, addressing, MatmulDim::M, MatmulDim::N, outputPresented) ||
          outputPresented[0] != addressing.batch) {
        result.reason = "contraction operands do not fold to a [batch, rows, cols] presentation (a partially "
                        "broadcast batch or interleaved axes need central TAKE/RESHAPE regions)";
        return result;
      }
      result.semantic = epilogueRegion ? "CONTRACT_EPILOGUE/1" : "CONTRACT/1";
      result.contracts = {dispatchContractSignature(d, 0, false)};
      // The contraction's own two operands (a biased contraction's bias, or a prior-output GEMM's C, sits
      // between them in operandInputs), then that epilogue parameter as the third input.
      result.inputs = {c.operandInputs.front(), c.operandInputs.back()};
      if (epilogueRegion && epilogue.bias) result.inputs.push_back(c.biasInput);
      if (epilogueRegion && epilogue.priorOutput) result.inputs.push_back(c.priorOutputInput);
      result.outputs = {0};
      result.attributes = {ints("transpose", {c.transposeA, c.transposeB}),
          ints("contraction_order", {static_cast<LongType>(c.kind)}),
          ints("parameters", {c.numParams, p.extraAccumulators, p.epilogueParams()}),
          ints("rounding", {p.roundEachNode, p.noContraction}),
          ints("axes", {-1, -2})};
      if (epilogueRegion)
        for (auto& attribute : epilogueProgramAttributes(epilogue)) result.attributes.push_back(std::move(attribute));
      // Addressing (including counted-axis contractions and vector promotions)
      // is part of the region, not inferred by a vendor hook from tensor rank.
      const auto& a = d.matmulAddressing;
      result.attributes.push_back(ints("extent", {a.batch, a.m, a.k, a.n}));
      std::vector<LongType> presentation = leftPresented;
      presentation.insert(presentation.end(), rightPresented.begin(), rightPresented.end());
      presentation.insert(presentation.end(), outputPresented.begin(), outputPresented.end());
      result.attributes.push_back(ints("contract_presentation", std::move(presentation)));
      const auto dims = [&](const std::string& name, const std::vector<MatmulDim>& values) {
        std::vector<LongType> encoded;
        for (const auto& dim : values) {
          encoded.push_back(static_cast<LongType>(dim.component));
          encoded.push_back(dim.divisor); encoded.push_back(dim.extent);
        }
        result.attributes.push_back(ints(name, std::move(encoded)));
      };
      dims("left_address", a.left); dims("output_address", a.output);
      for (size_t i = 0; i < a.rights.size(); ++i) dims("right_address_" + std::to_string(i), a.rights[i]);
      for (size_t i = 0; i < a.params.size(); ++i) dims("parameter_address_" + std::to_string(i), a.params[i]);
      break;
    }
    case RowProgramKind::SCAN: {
      const auto& c = d.scan;
      const auto& p = d.row->scanArgs;
      if (c.expansion != ScanExpansion::NONE || c.hasAxisGradientOutput) {
        result.reason = "scan derivatives require central multiply/prefix/divide/zero regions";
        return result;
      }
      result.semantic = "PREFIX_SCAN/1";
      result.inputs = {dispatchInputOf(d, c.dataSrc)};
      if (c.expansion != ScanExpansion::NONE) result.inputs.push_back(dispatchInputOf(d, c.gradSrc));
      result.outputs = {dispatchOutputOf(d, c.outSlot)};
      if (c.hasAxisGradientOutput) result.outputs.push_back(dispatchOutputOf(d, c.axisGradientOutSlot));
      result.attributes = {ints("axes", std::vector<LongType>(c.dims.begin(), c.dims.end())),
          ints("scan", {static_cast<LongType>(c.expansion), c.wholeArray, c.exclusive, c.reverse,
                        c.gradIsScalarBroadcast, c.hasAxisGradientOutput}),
          ints("monoid", {static_cast<LongType>(p.monoid)}),
          text("association", "native_scan_block/1"), reals("scalars", d.scalars)};
      break;
    }
    case RowProgramKind::WINDOW:
    case RowProgramKind::CONVOLUTION: {
      const bool window = d.kind == RowProgramKind::WINDOW;
      for (size_t i = 0; i < d.slot.inputs.size(); ++i) result.inputs.push_back(static_cast<int>(i));
      for (size_t i = 0; i < d.slot.outputs.size(); ++i) result.outputs.push_back(static_cast<int>(i));
      if (window && !d.window.pooling) {
        const auto& p = d.window.resize;
        result.reason = p.rejection();
        if (!result.reason.empty()) return result;
        result.semantic = "RESAMPLE/1";
        // The region binds the image only. A resize call's optional second operand is its size, read by the
        // shape function alone (WindowInvocation.h builds the ResizeProgram from inputs[0] and outputs[0]); the
        // output_shape below already states what it selected, so no mapping has an operand to bind it to.
        result.inputs = {0};
        result.attributes = {ints("method", {static_cast<LongType>(p.kind)}),
            ints("input_shape", p.inputShape), ints("output_shape", p.outputShape), text("data_layout", "NHWC"),
            ints("coordinate_transform", {p.alignCorners, p.halfPixelCenters}),
            reals("spatial_scales", {p.scale(1), p.scale(2)}),
            text("index_rounding", p.nearest() ? "aligned_round_prefer_ceil_otherwise_floor_clamp/1" : "floor_clamp/1"),
            text("arithmetic", p.nearest() ? "raw_storage_copy/1" : "separate_linear_interpolation/1"),
            ints("types", {static_cast<LongType>(p.inputType), static_cast<LongType>(d.compute), static_cast<LongType>(p.outputType)})};
        // A NEAREST call states which index rule its sequence equals (resampleNearestIndexRule); the other
        // methods have no nearest index and omit it, so a mapping for them neither constrains nor projects it.
        if (p.nearest()) result.attributes.push_back(text("nearest_index_rule", resampleNearestIndexRule(p)));
        break;
      }
      const auto& c = window ? d.window.pool.contract : d.convolution;
      if (!c.supported()) { result.reason = c.reason; return result; }
      const int rank = static_cast<int>(c.rank);
      if (rank < 1 || rank > kConvMaxSpatialDims) { result.reason = "window spatial rank is outside its contract"; return result; }
      // An output-shape row's data geometry is its data-gradient output's
      // (ConvolutionBindings::outputShape); its shape operand is a vector. So is
      // a gradient DATA view that binds no data operand: its dataGradientOutput
      // references its own declared output (dispatchSeparableConvolutionParts'
      // pointwise and depthwise data views), the same rule
      // convolutionGradientScheduleOf reads (ConvolutionSchedule.cpp: hasData ?
      // inputs[data] : outputs[dataGradientOutput]).
      const bool dataFromGradientOutput = !window && (c.bindings.outputShape >= 0 || c.bindings.data < 0);
      if (!window) {
        const int geometry = dataFromGradientOutput ? c.bindings.dataGradientOutput : c.bindings.data;
        const size_t bound = dataFromGradientOutput ? d.slot.outputs.size() : d.slot.inputs.size();
        if (geometry < 0 || static_cast<size_t>(geometry) >= bound) {
          result.reason = dataFromGradientOutput
                              ? "a convolution without a data operand binds no data-gradient output to take its geometry from"
                              : "a convolution's data binding names no slot input";
          return result;
        }
      }
      const auto& input = window ? d.window.pool.inputShape
                          : dataFromGradientOutput
                              ? d.slot.outputs.at(static_cast<size_t>(c.bindings.dataGradientOutput)).shape
                              : d.slot.inputs.at(static_cast<size_t>(c.bindings.data)).shape;
      const auto& output = window ? d.window.pool.pooledShape : c.bindings.gradient >= 0 ?
          d.slot.inputs.at(static_cast<size_t>(c.bindings.gradient)).shape : d.slot.outputs.at(0).shape;
      std::vector<LongType> spatialInput, spatialOutput;
      for (int axis = 0; axis < rank; ++axis) {
        const size_t at = static_cast<size_t>(c.isNCHW ? 2 + axis : 1 + axis);
        const bool columnsIn = c.expansion == ConvolutionExpansion::COL2IM;
        const bool columnsOut = c.expansion == ConvolutionExpansion::IM2COL;
        spatialInput.push_back(input.at(columnsIn ? 4 + axis : at));
        spatialOutput.push_back(output.at(columnsOut ? 4 + axis : at));
      }
      result.semantic = window ? "POOL/1" : "CONVOLUTION/1";
      // unit_dilation (ADR-0159): the rank-independent derived fact
      // windowRegionMapping's rank-0 WindowDilation::UNIT branch constrains
      // against -- a plain all(dilation == 1) over the row's own real
      // geometry, computed exactly once here rather than re-derived by every
      // mapping that reads it.
      const bool unitDilationGeometry =
          std::all_of(c.dilation, c.dilation + rank, [](LongType d) { return d == 1; });
      result.attributes = {ints("expansion", {static_cast<LongType>(c.expansion)}), ints("spatial_rank", {rank}),
          ints("kernel", std::vector<LongType>(c.kernel, c.kernel + rank)),
          ints("strides", std::vector<LongType>(c.stride, c.stride + rank)),
          ints("dilations", std::vector<LongType>(c.dilation, c.dilation + rank)),
          ints("unit_dilation", {unitDilationGeometry ? 1 : 0}),
          ints("pads_begin", std::vector<LongType>(c.padBefore, c.padBefore + rank)),
          ints("pads_end", std::vector<LongType>(c.padAfter, c.padAfter + rank)),
          ints("padding_mode", {static_cast<LongType>(c.padMode)}), ints("spatial_input", spatialInput), ints("spatial_output", spatialOutput),
          text("data_layout", c.isNCHW ? "NCX" : "NXC"), ints("weight_layout", {c.wFormat}),
          ints("types", {static_cast<LongType>(c.inputType), static_cast<LongType>(c.weightType),
                         static_cast<LongType>(c.accumulatorType), static_cast<LongType>(c.outputType)}),
          ints("roles", {c.bindings.data, c.bindings.weights, c.bindings.bias, c.bindings.history, c.bindings.length, c.bindings.historyOutput}),
          ints("extended_roles", {c.bindings.pointwise, c.bindings.gradient, c.bindings.dataGradientOutput,
              c.bindings.weightGradientOutput, c.bindings.pointwiseGradientOutput, c.bindings.biasGradientOutput}),
          ints("channels", {c.depthMultiplier, c.hasBias}), ints("history", {c.temporalHistory, static_cast<LongType>(c.stateType)}),
          ints("activation", {c.activation}), text("epilogue", graphKey(c.epilogue)), reals("scalars", c.scalars)};
      if (window) {
        const auto& p = d.window.pool;
        result.reason = p.rejection();
        if (!result.reason.empty()) { result.semantic.clear(); return result; }
        // The program is valid (the central window program runs it on every lane), but POOL/1 cannot state it.
        result.reason = poolRegionRejection(p);
        if (!result.reason.empty()) { result.semantic.clear(); return result; }
        const auto native = window_family::windowPoolingNative();
        result.attributes.push_back(ints("pool", {p.average(), p.backward(), c.avgPoolIncludePad,
                                                     poolingForwardDivides(p, native)}));
        // Pooling ADR 0181 rule 2: the window's arithmetic type (AccT for every backward and every average, storage
        // for a max forward), the one value windowRegionMapping's compute_type constraint states for a pool tuple.
        result.attributes.push_back(ints("compute_type", {static_cast<LongType>(p.accumulateType())}));
        result.attributes.push_back(text("association", kWindowPoolAssociationPolicy));
        result.attributes.push_back(text("max_policy", windowMaxPolicyOf(p.maximum(), c, spatialInput, spatialOutput)));
        // An average pool never reads the seed; rejection() above declines a
        // max pool whose input type has none.
        result.attributes.push_back(reals("max_seed", {hasNativeMaxSeed(c.inputType)
                                                           ? nativeMaxSeed(c.inputType)
                                                           : 0.0}));
        result.attributes.push_back(text("gradient", kWindowGradientPolicy));
      } else {
        if (c.expansion == ConvolutionExpansion::IM2COL || c.expansion == ConvolutionExpansion::COL2IM) {
          const auto program = dispatchColumnProgram(d);
          if (!program.ok()) { result.semantic.clear(); result.reason = program.rejection; return result; }
          result.attributes.push_back(text("column_address", graphKey(program.address)));
          result.attributes.push_back(text("column_combine", graphKey(program.add)));
          result.attributes.push_back(ints("column_geometry", {program.reverse, program.emptySource, program.positions, program.rounds,
              static_cast<LongType>(program.storage), static_cast<LongType>(program.accumulator)}));
          result.attributes.push_back(reals("column_padding", {program.padding}));
        }
        result.attributes.push_back(text("association", kConvolutionAssociationPolicy));
        result.attributes.push_back(text("rounding", kConvolutionRoundingPolicy));
        result.attributes.push_back(text("padding_value", kConvolutionPaddingValuePolicy));
      }
      break;
    }
    case RowProgramKind::REDUCE: {
      const auto& c = d.reduce;
      const auto& p = d.reduceProgram;
      if (p.passes.empty()) {
        result.reason = "the reduction has no program to project";
        return result;
      }
      // Multi-stream (REDUCE3's x/y), multi-pass (LOG_SUM_EXP's MAX-then-SUM)
      // and extra-accumulator (VARIANCE/STANDARD_DEVIATION's MOMENTS extras,
      // reduce3Pair's cosine/Jaccard extras) reductions were, until now,
      // declined here and stayed NATIVE: this pilot projected only the bare
      // single-stream/single-pass/no-extras triple below. `simple` is that
      // exact original admission test; a `simple` row's attribute set below
      // is BYTE IDENTICAL to what this case produced before (same names, same
      // order, nothing added) -- every existing mapping/registration that
      // matches on it is unaffected. A non-simple row instead falls through
      // to the full-program projection appended after it (ADR-0159's central
      // fold-merge region gap): the pass list, each pass's own monoid/map/
      // finalize/extras and the stream count, so a vendor lane can admit a
      // multi-pass or multi-stream or extra-accumulator reduction centrally
      // instead of every lane re-deriving ReduceProgram structure itself.
      const bool simple = c.dataSrcs.size() == 1 && p.passes.size() == 1 && p.passes[0].extras.empty();
      const auto& pass = p.passes[0];
      // Native's NaN rule follows the monoid alone (ReduceContract.h's
      // LibraryNanRule / the doc above ReduceMonoid): SUM/PROD propagate;
      // MAX/MIN are first-NaN-exact (ADR-0182: the first NaN wins with its
      // exact bits); ARGMAX/ARGMIN join them here (ADR-0159 Section 5 G16) --
      // native's IndexMax/IndexMin pick the position of the FIRST NaN element
      // (an all-NaN slice yields position 0), the identical rule with a
      // position instead of the value (ReduceContract.h's own ReduceMonoid doc
      // comment). This is order-independent, so it is stated regardless of whether a
      // mapping also pins the fold-order policy. For a non-simple row this
      // is still pass 0's own rule (the primary pass), exactly as the single
      // top-level "monoid"/"reduce_finalize"/etc attributes below are still
      // pass 0's own -- the per-pass attributes appended afterward restate
      // every pass (including pass 0) individually for a lane that needs the
      // whole program rather than just its first pass.
      const bool firstNanExact = pass.monoid == ReduceMonoid::MAX || pass.monoid == ReduceMonoid::MIN ||
                                 pass.monoid == ReduceMonoid::ARGMAX || pass.monoid == ReduceMonoid::ARGMIN;
      result.semantic = "REDUCE/1";
      result.inputs = {dispatchInputOf(d, c.dataSrcs[0])};
      for (size_t stream = 1; stream < c.dataSrcs.size(); ++stream)
        result.inputs.push_back(dispatchInputOf(d, c.dataSrcs[stream]));
      result.outputs = {dispatchOutputOf(d, c.outSlot)};
      result.attributes = {
          ints("axes", std::vector<LongType>(c.axes.begin(), c.axes.end())),
          ints("reduce", {c.keepDims ? 1 : 0, c.identity ? 1 : 0, c.count}),
          ints("monoid", {static_cast<LongType>(pass.monoid)}),
          ints("reduce_map", {reduceGraphIsBareInput(pass.map, 0) ? 1 : 0}),
          // reduce_premap (ADR-0159 Section 5 G16): the derived pre-map
          // shape reducePreMapRegionMapping constrains against, rank-
          // independent of reduce_map the same way unit_dilation (window
          // branch, above) is independent of spatial_rank -- always
          // projected so every reduceRegionMapping-built mapping (which
          // never reads it) still consumes it via its own pass-through list.
          ints("reduce_premap", {static_cast<LongType>(classifyReducePreMap(pass.map))}),
          ints("reduce_finalize", {static_cast<LongType>(reduceFinalizeShapeOf(pass.finalize))}),
          ints("accumulator", {static_cast<LongType>(c.accumulatorType)}),
          text("association", kReduceSequentialFoldPolicy),
          text("nan_policy", firstNanExact ? kReduceNanFirstExactPolicy : kReduceNanPropagatesPolicy),
          reals("scalars", c.scalars)};
      if (!simple) {
        // Full-program projection (ADR-0159 central fold-merge region gap):
        // every pass in order, each with its own monoid/map/finalize/extras,
        // plus the stream count and the row's bias-correction scalar (the
        // MOMENTS finalize's scalarParam(0), ReduceContract.h's
        // momentsFinalize doc) exposed by name instead of only by position in
        // the pass-through "scalars" reals list above. Attribute names are
        // indexed ("pass_<i>_...", "pass_<i>_extra_<e>_...") the same way the
        // MATMUL case above indexes "right_address_<i>"/"parameter_address_<i>":
        // a fixed-name registration (momentsReduceRegionMapping,
        // logSumExpReduceRegionMapping, RowDispatch.h) constrains the indices
        // its own program shape fixes (pass 0's extra 0/1 for MOMENTS, pass
        // 0/1 for LOG_SUM_EXP) and reads the rest through decodeReduceProgramRegion.
        result.attributes.push_back(ints("stream_count", {static_cast<LongType>(c.dataSrcs.size())}));
        result.attributes.push_back(ints("pass_count", {static_cast<LongType>(p.passes.size())}));
        result.attributes.push_back(
            ints("bias_correction", {!c.scalars.empty() && c.scalars[0] != 0.0 ? 1 : 0}));
        for (size_t i = 0; i < p.passes.size(); ++i) {
          const ReducePass& ps = p.passes[i];
          const std::string prefix = "pass_" + std::to_string(i) + "_";
          result.attributes.push_back(ints(prefix + "monoid", {static_cast<LongType>(ps.monoid)}));
          result.attributes.push_back(text(prefix + "map", graphKey(ps.map)));
          result.attributes.push_back(text(prefix + "finalize", graphKey(ps.finalize)));
          result.attributes.push_back(ints(prefix + "premap", {static_cast<LongType>(classifyReducePreMap(ps.map))}));
          result.attributes.push_back(
              ints(prefix + "finalize_shape", {static_cast<LongType>(reduceFinalizeShapeOf(ps.finalize))}));
          result.attributes.push_back(reals(prefix + "start", {ps.start}));
          result.attributes.push_back(ints(prefix + "map_materialized", {ps.mapMaterialized ? 1 : 0}));
          result.attributes.push_back(ints(prefix + "extra_count", {static_cast<LongType>(ps.extras.size())}));
          for (size_t e = 0; e < ps.extras.size(); ++e) {
            const ReduceExtra& extra = ps.extras[e];
            const std::string extraPrefix = prefix + "extra_" + std::to_string(e) + "_";
            // Every extra folds in the SAME contract.accumulatorType as its
            // pass's own accumulator (ReduceContract.h's doc on
            // ReduceMonoid::MOMENTS: "all f64 regardless of the input type" --
            // accumulatorType is already resolved to DOUBLE for a MOMENTS row
            // by reduceProgramOf(contract)), so no per-extra accumulator-type
            // attribute is projected beside the top-level "accumulator" one.
            result.attributes.push_back(ints(extraPrefix + "monoid", {static_cast<LongType>(extra.monoid)}));
            result.attributes.push_back(text(extraPrefix + "map", graphKey(extra.map)));
            result.attributes.push_back(reals(extraPrefix + "start", {extra.start}));
          }
        }
      }
      break;
    }
    case RowProgramKind::MAP: {
      // MAP regions project their shared program, never operation identity.
      // An indexed read is INDEX_READ/1. Scalar bodies split by stream count
      // into ELEMENTWISE/1, ELEMENTWISE_BINARY/1 and TERNARY_SELECT/1 below;
      // a body without a complete family projection declines.
      const auto& plan = d.map;
      if (!plan.admitted()) {
        result.reason = plan.rejection.empty() ? "the MAP body is not admitted" : plan.rejection;
        return result;
      }
      if (plan.indexRead.present) {
        if (!projectIndexReadRegion(d, result)) return result;
        break;
      }
      if (plan.outputs.size() != 1) {
        result.reason = "ELEMENTWISE/1 is a single-output per-element map";
        return result;
      }
      const auto& output = plan.outputs[0];
      if (output.summed) {
        result.reason = "a reduced MAP output has no central ELEMENTWISE/1 projection";
        return result;
      }
      // ELEMENTWISE_BINARY/1 (item F): a two-tensor-stream MAP body splits
      // onto the sibling region ElementwiseBinaryRegion.h projects, purely on
      // stream count -- never on op name. Three streams split onto
      // TERNARY_SELECT/1 (TernarySelectRegion.h, ADR-0159 G18), which only a
      // truth(c) ? x : y body satisfies; four or more has no central
      // per-element region.
      // A valueBaked input (KernelExprMapInput.h) is a real tensor operand,
      // but the vendor reads its VALUE once and bakes it into the artifact
      // (clipbyvalue's dynamic min/max) rather than streaming it per element
      // -- it counts the same as a `bound` tArg-literal here, never as a
      // tensor stream.
      int streamInputCount = 0;
      for (size_t i = 0; i < plan.inputs.size(); ++i)
        if (!plan.inputs[i].bound && !plan.inputs[i].valueBaked) ++streamInputCount;
      if (streamInputCount == 3) {
        if (!projectTernarySelectRegion(d, result)) return result;
        break;
      }
      if (streamInputCount > 3) {
        result.reason = "a per-element MAP region admits at most three tensor stream inputs";
        return result;
      }
      if (streamInputCount == 2) {
        if (!projectElementwiseBinaryRegion(d, result)) return result;
        break;
      }
      int streamInput = -1;
      for (size_t i = 0; i < plan.inputs.size(); ++i)
        if (!plan.inputs[i].bound && !plan.inputs[i].valueBaked) streamInput = static_cast<int>(i);
      if (streamInput < 0) {
        result.reason = "ELEMENTWISE/1 needs one tensor stream input";
        return result;
      }
      const auto& input = plan.inputs[static_cast<size_t>(streamInput)];
      if (input.rawTruthiness || input.viaOutput) {
        result.reason = "a selection-condition or OUTPUT-compute MAP input has no central ELEMENTWISE/1 projection";
        return result;
      }
      if (!input.shapeKnown || input.shape != output.shape ||
          !kernelExprReadIsIndex(input.shape, input.read, plan.space)) {
        result.reason = "ELEMENTWISE/1 needs its one tensor input placed elementwise, identically shaped, "
                         "over the full output space";
        return result;
      }
      // A one-stream MAP whose body is a plain binary op over its one stream and a bound
      // (tArg-literal) second operand -- mul_scalar/add_scalar/sub_scalar/div_scalar/
      // rdiv_scalar/rsub_scalar/pow/MaxPairwise/MinPairwise and every *_scalar comparison -- is
      // the SAME ELEMENTWISE_BINARY/1 shape two real tensor streams already project
      // (ElementwiseBinaryRegion.cpp's own bound-operand branch materializes the missing operand
      // centrally). Tried first because it is the more specific shape; every real one-stream
      // activation/unary-math row's body is never ADD/SUB/MUL/DIV/POW/CMP_*/MIN/MAX over a bound
      // literal, so this never fires for them and the attempt only mutates `result.reason` on
      // decline, which the activation/unary-math attempts below overwrite anyway.
      if (projectElementwiseBinaryRegion(d, result)) break;
      // The region is keyed on the SAME central activation classifier the
      // fused-epilogue consumers use (EpilogueContracts.h), never on op names
      // or graph text -- this is the one projection every activation-
      // delegating vendor (oneDNN, cuDNN, MIOpen, MPS, ACL) reuses. FIX C
      // (ADR-0155 Section 1): a body the activation classifier does not
      // recognise may still be a bare unary math primitive
      // (classifyUnaryMathDispatch) -- abs/neg/sqrt/square/rint/round/
      // reciprocal/logical_not and the transcendentals exp/log/expm1/log1p/
      // sin/cos/tan/asin/acos/atan/sinh/cosh/asinh/acosh/atanh. Exactly one of the two
      // classifiers can ever recognise a given body (classifyUnaryMathDispatch's
      // own doc comment), so the `elementwise_body` attribute below
      // unambiguously tells an ACTIVATION-shaped region apart from a
      // UNARY_MATH-shaped one for every mapping lane.
      const EpilogueDescriptor activation = classifyActivationDispatch(d);
      if (activation.recognised()) {
        result.semantic = "ELEMENTWISE/1";
        result.inputs = {input.stream};
        result.outputs = {0};
        // A value-baked CLAMP (clipbyvalue's dynamic min/max, never a tArg
        // literal) carries NaN in activation_parameters' clampLow/clampHigh
        // slots -- a loud, unmistakable placeholder for any consumer that
        // does not also read clamp_bound_inputs below, rather than a
        // plausible-looking [0, 0] bound. The real value lives in the extra
        // operand this appends to result.inputs; a consumer that cares
        // (oneDnnPrimitives.cpp's OneDnnEltwisePrimitive) reads it there and
        // folds it into the artifact cache key (DelegationBackend.h's
        // valueBakedCacheKeySuffix) so a different bound re-keys the cache
        // instead of silently replaying a stale artifact.
        LongType lowBoundInput = -1, highBoundInput = -1;
        double clampLow = activation.clampLow, clampHigh = activation.clampHigh;
        if (activation.clampLowInput >= 0 || activation.clampHighInput >= 0) {
          clampLow = clampHigh = std::numeric_limits<double>::quiet_NaN();
          if (activation.clampLowInput >= 0) {
            lowBoundInput = static_cast<LongType>(result.inputs.size());
            result.inputs.push_back(activation.clampLowInput);
          }
          if (activation.clampHighInput >= 0) {
            highBoundInput = static_cast<LongType>(result.inputs.size());
            result.inputs.push_back(activation.clampHighInput);
          }
        }
        result.attributes = {
            ints("elementwise_body", {static_cast<LongType>(ElementwiseMapBody::ACTIVATION)}),
            ints("activation", {static_cast<LongType>(activation.activation)}),
            // {scale, alpha, clampLow, clampHigh, clampLowCompare, clampHighCompare}: a value-baked bound's
            // compare is NaN with its value (resolveValueBakedClamp sets compare = value).
            reals("activation_parameters",
                  {activation.activationScale, activation.activationAlpha, clampLow, clampHigh,
                   activation.clampLowInput >= 0 || activation.clampHighInput >= 0
                       ? std::numeric_limits<double>::quiet_NaN()
                       : activation.clampLowCompare,
                   activation.clampLowInput >= 0 || activation.clampHighInput >= 0
                       ? std::numeric_limits<double>::quiet_NaN()
                       : activation.clampHighCompare}),
            ints("clamp_nan", {static_cast<LongType>(activation.clampNan)}),
            ints("activation_numerics", {static_cast<LongType>(activation.activationNumerics)}),
            ints("clamp_bound_inputs", {lowBoundInput, highBoundInput})};
        // ADR-0159 item E (value-stable bounds): "clamp_bound_inputs" marks WHICH
        // API input(s) carry a dynamic bound; it says nothing about whether that bound is stable
        // across the plan's lifetime. "value_stable_inputs" is that separate fact (API input
        // index space, matching clamp_bound_inputs' own indices), read from
        // SlotOperand::valuesKeyed on the ORIGINAL slot-space index (activation.clampLowInput/
        // clampHighInput, before the lowBoundInput/highBoundInput remap into API-input-order) --
        // the same frozen-constant-or-external-shape-control fact describeSlot already computes.
        // See ElementwiseBinaryRegion.cpp's identical addition for pow's SINGLE_ELEMENT exponent.
        {
          std::vector<LongType> stableApiIndices;
          const auto keyed = [&](LongType slotIndex) {
            return slotIndex >= 0 && static_cast<size_t>(slotIndex) < d.slot.inputs.size() &&
                   d.slot.inputs[static_cast<size_t>(slotIndex)].valuesKeyed;
          };
          if (lowBoundInput >= 0 && keyed(activation.clampLowInput)) stableApiIndices.push_back(lowBoundInput);
          if (highBoundInput >= 0 && keyed(activation.clampHighInput)) stableApiIndices.push_back(highBoundInput);
          if (!stableApiIndices.empty()) result.attributes.push_back(ints("value_stable_inputs", stableApiIndices));
        }
        break;
      }
      ExprOp unaryOp;
      double unaryExponent = 0.0;
      if (classifyUnaryMathDispatch(d, unaryOp, unaryExponent)) {
        result.semantic = "ELEMENTWISE/1";
        result.inputs = {input.stream};
        result.outputs = {0};
        result.attributes = {ints("elementwise_body", {static_cast<LongType>(ElementwiseMapBody::UNARY_MATH)}),
                             ints("unary_op", {static_cast<LongType>(unaryOp)}),
                             reals("unary_exponent", {unaryExponent})};
        break;
      }
      result.reason = activation.reason;
      return result;
    }
    case RowProgramKind::LAYOUT: {
      // LAYOUT/1 (ADR-0159): projected from d.layout
      // (describeLayoutContract), the same LayoutContract struct the eager
      // helper path already decodes via describeEagerLayoutContract. CONCAT
      // and STACK (N data inputs -> 1 output; stack.cpp takes every input as
      // data, LayoutContract.cpp's STACK decode pushes one dataSrcs entry per
      // input) and SPLIT/SPLIT_V/UNSTACK (1 data input -> N outputs) are the
      // variadic-arity sub-kinds (G6); a variadic side carries no per-index
      // attribute set (the common tail below), which no fixed registration
      // could name for every N. Every other expansion has a fixed operand
      // list, matching the existing fixedArityLayoutEnvelope registrations
      // (LayoutRegionMapping.cpp) unchanged.
      const auto& c = d.layout;
      if (!c.supported()) { result.reason = c.reason; return result; }
      const bool permuteLike = c.expansion == LayoutExpansion::PERMUTE || c.expansion == LayoutExpansion::TRANSPOSE;
      const bool concatLike = c.expansion == LayoutExpansion::CONCAT || c.expansion == LayoutExpansion::STACK;
      const bool splitLike = c.expansion == LayoutExpansion::SPLIT || c.expansion == LayoutExpansion::SPLIT_V ||
                             c.expansion == LayoutExpansion::UNSTACK;
      result.semantic = "LAYOUT/1";
      result.variadicInputs = concatLike;
      result.variadicOutputs = splitLike;
      for (int src : c.dataSrcs) result.inputs.push_back(dispatchInputOf(d, src));
      // A variadic side states one storage type for all its operands (the common tail's storage_type; no per-index
      // input_storage_<i>), so a library mapping would read every input in the output's storage. An input of another
      // dtype converts per read on the shared position program (emitPosition's NARROW); such a call has no region.
      if (concatLike) {
        const DataType stored = d.slot.outputs.at(static_cast<size_t>(dispatchOutputOf(d, c.outSlot))).type;
        for (int input : result.inputs) {
          if (input >= 0 && d.slot.inputs.at(static_cast<size_t>(input)).type != stored) {
            result.reason = "a variadic layout region states one storage type, and an input converts into the output's";
            return result;
          }
        }
      }
      if (splitLike) {
        for (int slot : c.outSlots) result.outputs.push_back(dispatchOutputOf(d, slot));
      } else {
        result.outputs = {dispatchOutputOf(d, c.outSlot)};
      }
      result.attributes = {ints("expansion", {static_cast<LongType>(c.expansion)}),
                           ints("storage_action", {static_cast<LongType>(c.storageAction)})};
      if (permuteLike) {
        result.attributes.push_back(
            ints("permutation", std::vector<LongType>(c.permutation.begin(), c.permutation.end())));
      } else if (c.expansion == LayoutExpansion::RESHAPE) {
        result.attributes.push_back(ints("flat_copy", {c.flatCopy}));
        result.attributes.push_back(ints("fortran_order_flatten", {c.fortranOrderFlatten}));
        // The traversal order of both operands (LayoutContract::copyOrder, 'c' or 'f' as its character code): a
        // mapping that copies in one order states it as a constraint (flatCopyLayoutMapping).
        result.attributes.push_back(ints("copy_order", {static_cast<LongType>(c.copyOrder)}));
      } else if (concatLike || splitLike) {
        result.attributes.push_back(ints("axis", {static_cast<LongType>(c.axis)}));
        if (splitLike) result.attributes.push_back(ints("chunk_extents", c.chunkExtents));
      } else if (c.expansion == LayoutExpansion::PAD) {
        // pad / mirror_pad (LayoutContract::padAxes, already resolved from
        // the paddings tensor and keyed by the plan): "paddings" is the
        // native (rank, 2) before/after layout flattened row-major; the mode
        // is the runtime-selected LayoutBoundaryRule. CONSTANT's fill is
        // either the resolved "pad_constant", or -- when "pad_value_input"
        // is >= 0 -- the region input at that position, a runtime operand
        // whose value is never baked.
        std::vector<LongType> paddings;
        paddings.reserve(c.padAxes.size() * 2);
        for (const LayoutPadAxis& axis : c.padAxes) {
          paddings.push_back(axis.before);
          paddings.push_back(axis.after);
        }
        result.attributes.push_back(ints("paddings", paddings));
        result.attributes.push_back(ints("pad_mode", {static_cast<LongType>(c.boundary)}));
        result.attributes.push_back(reals("pad_constant", {c.padConstant}));
        result.attributes.push_back(ints("pad_value_input", {static_cast<LongType>(c.padValueInput)}));
        result.attributes.push_back(ints("pad_linear", {c.padLinear ? 1 : 0}));
      } else if (c.expansion == LayoutExpansion::REVERSE) {
        // reverse (LayoutContract::axes, normalized, sorted, deduplicated):
        // "axes" when fixed; "axes_input" >= 0 names the region input holding
        // a runtime axes operand instead (then "axes" is empty).
        result.attributes.push_back(ints("axes", std::vector<LongType>(c.axes.begin(), c.axes.end())));
        result.attributes.push_back(ints("axes_input", {static_cast<LongType>(c.axesInput)}));
      } else if (c.expansion == LayoutExpansion::SLICE) {
        // slice / strided_slice (LayoutContract::sliceBegin/sliceEnd/
        // sliceStride/sliceOutputAxis): one entry per INPUT axis, already
        // fully resolved -- BEGIN_SIZE's direct begin/size convention and
        // MASKED_BEGIN_END_STRIDE's five TF masks (begin/end/ellipsis/
        // new_axis/shrink_axis) are both folded in centrally by
        // LayoutContract.cpp's own SLICE case (via the shared
        // _preprocess_strided_slice core for the masked form), so no mask
        // ever reaches a vendor. sliceOutputAxis[i] names the output axis
        // input axis i maps to, or -1 when the resolved window shrinks that
        // axis away (no output axis). begin/end/stride are host values (a
        // constant or a keyed shape-value input), except a BEGIN_SIZE begin
        // tensor whose values are not held: "slice_begin_input" >= 0 then
        // names the region input read at runtime, and "slice_begin" /
        // "slice_end" are empty (LayoutContract::sliceBeginInput).
        result.attributes.push_back(ints("slice_begin", c.sliceBegin));
        result.attributes.push_back(ints("slice_end", c.sliceEnd));
        result.attributes.push_back(ints("slice_stride", c.sliceStride));
        result.attributes.push_back(
            ints("slice_output_axis", std::vector<LongType>(c.sliceOutputAxis.begin(), c.sliceOutputAxis.end())));
        result.attributes.push_back(ints("slice_begin_input", {static_cast<LongType>(c.sliceBeginInput)}));
      }
      break;
    }
    case RowProgramKind::DENSE_RECURRENCE: {
      // DENSE_RECURRENCE/1 (ADR-0159 item E): projected from
      // d.denseRecurrence (describeDenseRecurrenceContract, already classified by
      // RowDispatchSelect.cpp). Each optional operand/output (cI, Wp, bRc, seqLen; hL, cL) is
      // independently present or absent per call (ADR-0148 v1 admission table), so -- unlike
      // CONVOLUTION/POOL's fixed-arity-per-registration bias/no-bias sub-variants -- one
      // DENSE_RECURRENCE/1 registration must match every combination. result.inputs/outputs are
      // the row's own real (already-compacted) operand/output list, marked variadic so the common
      // tail below skips a fixed per-index attribute set no single registration could name; the
      // `dense_recurrence_operand_roles`/`dense_recurrence_output_roles` attributes say which bound
      // position plays which semantic role (-1: that role is absent for this call), the same way
      // CONVOLUTION/POOL's own `roles` attribute already does for its optional bias/length operand.
      const auto& c = d.denseRecurrence;
      if (!c.supported()) { result.reason = c.reason; return result; }
      result.semantic = "DENSE_RECURRENCE/1";
      result.variadicInputs = true;
      result.variadicOutputs = true;
      for (size_t i = 0; i < d.slot.inputs.size(); ++i) result.inputs.push_back(static_cast<int>(i));
      for (size_t i = 0; i < d.slot.outputs.size(); ++i) result.outputs.push_back(static_cast<int>(i));
      const int seqLenApiIndex = dispatchInputOf(d, c.seqLenMaskSrc);
      const int xApiIndex = dispatchInputOf(d, c.xSrc);
      result.attributes = {
          ints("dense_recurrence_op", {static_cast<LongType>(c.program.kind)}),
          ints("dense_recurrence_operand_roles",
               {xApiIndex, dispatchInputOf(d, c.hISrc), dispatchInputOf(d, c.cISrc),
                dispatchInputOf(d, c.wxSrc), dispatchInputOf(d, c.whSrc), dispatchInputOf(d, c.bSrc),
                dispatchInputOf(d, c.bRcSrc), dispatchInputOf(d, c.wpSrc), seqLenApiIndex}),
          ints("dense_recurrence_output_roles",
               {dispatchOutputOf(d, c.outSlot), c.hasLastH ? dispatchOutputOf(d, c.lastHSlot) : -1,
                c.hasLastC ? dispatchOutputOf(d, c.lastCSlot) : -1}),
          ints("dense_recurrence_activation_ids", {c.gateAct, c.cellAct, c.outAct}),
          reals("dense_recurrence_activation_params",
                {c.gateAlpha, c.gateBeta, c.cellAlpha, c.cellBeta, c.outAlpha, c.outBeta}),
          reals("dense_recurrence_clip", {c.clipValue}),
          ints("dense_recurrence_flags", {c.linearBeforeReset ? 1 : 0, c.splitBias ? 1 : 0}),
          ints("dense_recurrence_layout", {static_cast<LongType>(c.direction), static_cast<LongType>(c.dataFormat)}),
          // x's OWN real storage dtype -- never the possibly-promoted output/compute dtype
          // (DenseRecurrenceProgram::outputType is FLOAT32 for every non-float x per lstmLayer.cpp/
          // gru.cpp's own DECLARE_SHAPE_FN). A vendor's mapping constrains this to the one dtype its
          // registration actually claims (DenseRecurrenceRegionMapping.cpp's
          // "dense_recurrence_x_storage" constraint), so resolution can no longer structurally admit
          // an INT32/INT64/.../UINT64 x merely because its output was promoted to a float the
          // mapping does declare.
          ints("dense_recurrence_x_storage",
               {static_cast<LongType>(d.slot.inputs.at(static_cast<size_t>(xApiIndex)).type)})};
      // ADR-0159 item E (value-baked/value-stable inputs): seqLen is always
      // projected as "value_baked_inputs" when present (a vendor may need to read its host VALUE
      // regardless of stability -- oneDNN simply declines on seqLenInput >= 0 outright, never
      // reaching this). Stability (c.seqLenIsConstantSource, from SlotOperand::valuesKeyed, set
      // by RowDispatchSelect.cpp) is a SEPARATE fact, "value_stable_inputs": the shared
      // DelegationBackend.cpp admission gate (valueBakedReplayRejection) declines a
      // capture-replaying vendor (VendorPrimitive::replaysWithoutHostRerun) on any value-baked
      // index absent from this list, so a vendor like cuDNN that bakes seqLen into a descriptor
      // reused across CUDA graph replays can never do so with a value the plan could not prove
      // stable for the plan's lifetime.
      if (seqLenApiIndex >= 0) {
        result.attributes.push_back(ints("value_baked_inputs", {static_cast<LongType>(seqLenApiIndex)}));
        if (c.seqLenIsConstantSource)
          result.attributes.push_back(ints("value_stable_inputs", {static_cast<LongType>(seqLenApiIndex)}));
      }
      break;
    }
    case RowProgramKind::LINALG: {
      // LINALG/1 (ADR-0159 Section 3p): projected from d.linalg (describeLinalgContract, classified by
      // RowDispatchSelect.cpp). Exactly the vocabulary LinalgRegionMapping.h states and decodeLinalgRegion
      // reads; the tail below adds compute_type (the work type) and storage_type. solve has two inputs and
      // every other op one; svd has one or three outputs and lu two -- so both sides are variadic (G6) and
      // bind in the native op's own order. No operand is value-read: every info word stays on the device.
      const auto& c = d.linalg;
      if (!c.supported()) { result.reason = c.reason; return result; }
      result.semantic = "LINALG/1";
      result.variadicInputs = true;
      result.variadicOutputs = true;
      for (size_t i = 0; i < d.slot.inputs.size(); ++i) result.inputs.push_back(static_cast<int>(i));
      for (size_t i = 0; i < d.slot.outputs.size(); ++i) result.outputs.push_back(static_cast<int>(i));
      result.attributes = {
          ints("linalg_op", {static_cast<LongType>(c.op)}),
          ints("linalg_extents", {c.batch, c.m, c.n, c.k, c.nrhs, c.matrixStride, c.uCols, c.vCols}),
          ints("linalg_flags", {c.flags.fullMatrices ? 1 : 0, c.flags.computeUV ? 1 : 0, c.flags.adjoint ? 1 : 0}),
          reals("linalg_least_squares", {c.flags.fast ? 1.0 : 0.0, c.flags.l2}),
          ints("linalg_pivot", {static_cast<LongType>(c.pivotOutput), static_cast<LongType>(c.pivotType)}),
          ints("linalg_layout", {c.factorRawBuffer ? 1 : 0, static_cast<LongType>(c.vendorUplo), c.swapUV ? 1 : 0,
                                 c.normalizeRSigns ? 1 : 0, static_cast<LongType>(c.batchPolicy)})};
      break;
    }
    case RowProgramKind::CTC: {
      // CTC/1 (ADR-0159 Section 3p): projected from d.ctc (describeCtcContract). Exactly the vocabulary
      // CtcRegionMapping.h states and decodeCtcRegion reads. Fixed arity -- labels, logits, labelLengths,
      // inputLengths -> one output -- so the tail below also projects every operand's layout. The length
      // arrays stay device operands (never value_baked_inputs): a CTC/1 call is capture-safe by construction.
      const auto& c = d.ctc;
      if (!c.supported()) { result.reason = c.reason; return result; }
      result.semantic = "CTC/1";
      result.inputs = {0, 1, 2, 3};
      result.outputs = {0};
      result.attributes = {
          ints("ctc_op", {static_cast<LongType>(c.op)}),
          ints("ctc_extents", {c.batch, c.maxFrames, c.classes, c.maxLabels}),
          ints("ctc_blank", {c.rawBlank, c.blank}),
          ints("ctc_index_types", {static_cast<LongType>(c.labelType), static_cast<LongType>(c.inputLengthType),
                                   static_cast<LongType>(c.labelLengthType)}),
          ints("ctc_normalization", {static_cast<LongType>(c.normalization)}),
          ints("ctc_results", {c.emptyLossIsNegativeInfinity ? 1 : 0, c.zeroGradientOutsideFrames ? 1 : 0})};
      break;
    }
    case RowProgramKind::SPATIAL_TRANSFORM: {
      // SPATIAL_TRANSFORM/1 (ADR-0159): projected from d.spatialTransformer (describeSpatialTransformerContract).
      // Exactly the vocabulary SpatialTransformRegionMapping.h states and decodeSpatialTransformRegion reads.
      // affine_grid binds theta only: its size operand is read by the shape function alone, so no value is ever
      // baked into a call. grid_sample binds input and grid. One output either way.
      const auto& c = d.spatialTransformer;
      if (!c.supported()) { result.reason = c.reason; return result; }
      // SPATIAL_TRANSFORM/1 states affine_grid and grid_sample (SpatialTransformRegionMapping.h): no vendor primitive
      // takes deformable_conv2d's offsets, mask and grouped contraction, so the compiled lanes' own position program
      // (SpatialTransformStageHooks.h's deformableConv2dGraph) is its one program.
      if (c.kind == SpatialTransformerKind::DEFORMABLE_CONV2D) {
        result.reason = "SPATIAL_TRANSFORM/1 states affine_grid and grid_sample; deformable_conv2d has no vendor region";
        return result;
      }
      result.semantic = "SPATIAL_TRANSFORM/1";
      if (c.kind == SpatialTransformerKind::AFFINE_GRID)
        result.inputs = {c.thetaInput};
      else
        result.inputs = {c.dataInput, c.gridInput};
      result.outputs = {0};
      result.attributes = {
          ints("spatial_transform_op", {static_cast<LongType>(c.kind)}),
          ints("spatial_transform_extents", {static_cast<LongType>(c.spatialRank), c.batch, c.channels}),
          ints("spatial_transform_input", c.inputSpatial),
          ints("spatial_transform_output", c.outputSpatial),
          ints("spatial_transform_sampling",
               {static_cast<LongType>(c.mode), static_cast<LongType>(c.paddingMode), c.alignCorners ? 1 : 0})};
      break;
    }
    case RowProgramKind::ATTENTION:
      // ATTENTION/1 (ADR-0159 Section 3t): projected from d.attention, the one shared
      // AttentionContract (AttentionRegionMapping.h states the vocabulary and its declines).
      if (!projectAttentionRegion(d, result)) return result;
      break;
    case RowProgramKind::ORDER:
      // ORDER/1 (ADR-0159 gap G8): projected from d.order, the one shared OrderContract
      // (OrderRegionMapping.h states the vocabulary). Until this case existed every sort/
      // top_k/in_top_k row fell into default below with no central projection at all.
      if (!projectOrderRegion(d, result)) return result;
      break;
    case RowProgramKind::NORM:
      // NORM/1 (ADR-0158): projected from d.norm / d.normProgram and the row's
      // ReduceBlockSpec; the common tail below appends the operand attributes.
      if (!projectNormRegion(d, result)) return result;
      break;
    case RowProgramKind::FILL:
      result.semantic = "FILL/1"; result.outputs = {0};
      result.attributes = {reals("value", {d.fill.fillValue})};
      break;
    case RowProgramKind::SCALAR_FILL:
      result.semantic = "SCALAR_FILL/1";
      result.outputs = {0};
      if (d.scalarFill.tensorValueInput >= 0) result.inputs = {d.scalarFill.tensorValueInput};
      result.attributes = {ints("integer_value", {d.scalarFill.integerValued, d.scalarFill.integerValue}),
                           reals("value", {d.scalarFill.value})};
      break;
    case RowProgramKind::COMPACTION:
      // in_top_k routes to COMPACTION for streamed lanes, and projects ORDER/1
      // for whole-space lanes (MLX, StableHLO) that register inTopKRegionMapping.
      if (d.compaction.kind == KernelSpec::CompactionKind::IN_TOP_K) {
        RowDispatch orderView = d;
        orderView.order = describeOrderContract(d.slot);
        if (!projectOrderRegion(orderView, result)) return result;
        const DataType keyCompute =
            floatAccumulatorOf(orderView.order.inputType, FloatAccumulatorPolicy::WIDEN_HALF_BF16);
        result.attributes.push_back(ints(kTailComputeType, {static_cast<LongType>(keyCompute)}));
        break;
      }
      // Only the three-input element selection (Where) has a central API
      // projection: TERNARY_SELECT/1 (TernarySelectRegion.h, ADR-0159 G18).
      if (!projectCompactionSelectRegion(d, result)) return result;
      break;
    case RowProgramKind::CAST:
      // CAST/1: a genuinely runtime, data-dependent conversion
      // (multi_lora_matmul's validBool->validFloat mask).
      if (!projectCastRegion(d, result)) return result;
      break;
    default:
      result.reason = std::string(rowProgramKindName(d.kind)) + " has no complete central API projection";
      return result;
  }
  // A family that states its own compute type (POOL/1's window compute type)
  // keeps it: one attribute per name, never a second silently shadowed value.
  const auto stated = [&](const char* name) {
    return std::any_of(result.attributes.begin(), result.attributes.end(),
                       [&](const ProgramAttribute& attribute) { return attribute.name == name; });
  };
  if (!stated(kTailComputeType))
    result.attributes.push_back(ints(kTailComputeType, {static_cast<LongType>(d.compute)}));
  if (!stated(kTailStorageType))
    result.attributes.push_back(ints(kTailStorageType, {static_cast<LongType>(d.storage)}));
  // ADR-0159 G6: a variadic side still has every index bounds-checked (the
  // exact same rejection a fixed-arity region raises), but skips projecting
  // a per-index attribute set a registered mapping could never declare a
  // fixed name for (the index count varies per call).
  if (!result.variadicInputs) {
    // The positions the region itself resolved to a value with no backing operand (a bound scalar:
    // mul_scalar and every other legacy scalar row, and each composition step built from one).
    // Such an input is -1, the convention resolveAgainstMapping and both delegation executors
    // follow, and is stated as the one-element array it is materialized as. Any other index
    // outside the slot is a defect in the region and is refused.
    const auto materialized = [&result](size_t position) {
      for (const ProgramAttribute& attribute : result.attributes)
        if (attribute.name == kMaterializedScalarInputs)
          return std::find(attribute.integers.begin(), attribute.integers.end(),
                           static_cast<LongType>(position)) != attribute.integers.end();
      return false;
    };
    for (size_t i = 0; i < result.inputs.size(); ++i) {
      const int index = result.inputs[i];
      ProgramTensorDescriptor operand;
      if (index == -1 && materialized(i)) {
        operand = materializedScalarOperand(d.storage);
      } else if (index < 0 || static_cast<size_t>(index) >= d.slot.inputs.size()) {
        result.semantic.clear(); result.reason = "a central region input is outside the slot"; return result;
      } else {
        const auto& input = d.slot.inputs[static_cast<size_t>(index)];
        operand = ProgramTensorDescriptor{input.shape, input.strides, input.type, input.quantFormat, input.order};
      }
      const std::string at = std::to_string(i);
      result.attributes.push_back(ints(kTailInputStems[TAIL_SHAPE] + at, operand.shape));
      result.attributes.push_back(ints(kTailInputStems[TAIL_STRIDES] + at, operand.strides));
      result.attributes.push_back(ints(kTailInputStems[TAIL_ORDER] + at, {operand.order}));
      result.attributes.push_back(ints(kTailInputStems[TAIL_STORAGE] + at,
                                      {static_cast<LongType>(operand.type), static_cast<LongType>(operand.quantFormat)}));
    }
  } else {
    for (int index : result.inputs) {
      if (index < 0 || static_cast<size_t>(index) >= d.slot.inputs.size()) {
        result.semantic.clear(); result.reason = "a central region input is outside the slot"; return result;
      }
    }
  }
  if (!result.variadicOutputs) {
    for (size_t i = 0; i < result.outputs.size(); ++i) {
      const int index = result.outputs[i];
      if (index < 0 || static_cast<size_t>(index) >= d.slot.outputs.size()) {
        result.semantic.clear(); result.reason = "a central region output is outside the slot"; return result;
      }
      const auto& output = d.slot.outputs[static_cast<size_t>(index)];
      const std::string at = std::to_string(i);
      result.attributes.push_back(ints(kTailOutputStems[TAIL_SHAPE] + at, output.shape));
      result.attributes.push_back(ints(kTailOutputStems[TAIL_STRIDES] + at, output.strides));
      result.attributes.push_back(ints(kTailOutputStems[TAIL_ORDER] + at, {output.order}));
      result.attributes.push_back(ints(kTailOutputStems[TAIL_STORAGE] + at, {static_cast<LongType>(output.type)}));
    }
  } else {
    for (int index : result.outputs) {
      if (index < 0 || static_cast<size_t>(index) >= d.slot.outputs.size()) {
        result.semantic.clear(); result.reason = "a central region output is outside the slot"; return result;
      }
    }
  }
  return result;
}

bool resolveProgramMapping(const RowDispatch& d, const std::vector<ProgramApiMapping>& mappings,
                           ResolvedProgramCall& call, std::string& rejection) {
  const DeviceProfile* active = activeAdmissionDevice();
  const DeviceProfile& device = active != nullptr ? *active : d.slot.device;
  // A row the central describer recognizes as a calibrated quantized
  // contraction is also the semantic region CALIBRATED_CONTRACT/1. Its
  // activation/result are dense floating tensors while its contract tuple is
  // AFFINE_SYMM_I8, so the generic CONTRACT/1 projection cannot express it;
  // the region is resolved here, for every lane, against that lane's own
  // registered mappings. A lane without a CALIBRATED_CONTRACT/1 mapping
  // resolves the row through the generic region exactly as before.
  std::string calibratedRejection;
  if (!mappings.empty() && describeCalibratedContraction(d).supported()) {
    if (resolveProgramRegionMapping(calibratedContractionMetadata(d), d.compute, d.storage, device,
                                    d.slot.inputs, d.slot.outputs, mappings, call, calibratedRejection))
      return true;
  }
  const DataType regionCompute =
      d.kind == RowProgramKind::COMPACTION && d.compaction.kind == KernelSpec::CompactionKind::IN_TOP_K &&
              !d.compaction.inputTypes.empty()
          ? floatAccumulatorOf(d.compaction.inputTypes[0], FloatAccumulatorPolicy::WIDEN_HALF_BF16)
          : d.compute;
  if (resolveProgramRegionMapping(dispatchProgramMetadata(d), regionCompute, d.storage, device, d.slot.inputs,
                                  d.slot.outputs, mappings, call, rejection))
    return true;
  if (!calibratedRejection.empty())
    rejection = "CALIBRATED_CONTRACT/1: " + calibratedRejection + "; generic region: " + rejection;
  return false;
}

namespace {
std::string toLowerAscii(const std::string& s) {
  std::string out = s;
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}
bool isMappedChoice(const std::string& s) { return toLowerAscii(s) == "mapped"; }
bool isTranslatedChoice(const std::string& s) { return toLowerAscii(s) == "translated"; }

// Shared by resolveInLaneRouteDecision() and describeInLaneRoutePolicy(): the
// matched nd4j.dsp.opLaneRoute rule for (rowName, dtypeToken, laneName), with
// every choice's optional "<lane>/" qualifier resolved against `laneName`
// (a choice scoped to a different lane is dropped, not an error -- one rule
// may legitimately name several lanes). Returns a default (hasRule == false)
// decision when nothing matches, or when every choice was scoped elsewhere.
sd::kernelspec::InLaneRouteDecision resolveInLaneRouteDecisionByName(const std::string& rowName,
                                                                      const std::string& dtypeToken,
                                                                      const std::string& laneName) {
  sd::kernelspec::InLaneRouteDecision out;
  if (!sd::config::RoutingPolicy::getInstance().hasRules(sd::config::RoutingLevel::DSP_LANE_ROUTE)) return out;
  const sd::config::RoutingDecision decision = sd::config::RoutingPolicy::getInstance().resolve(
      sd::config::RoutingLevel::DSP_LANE_ROUTE, rowName, dtypeToken, sd::execution::currentArtifactDeviceProfileName());
  if (!decision.hasRule) return out;

  for (const std::string& choice : decision.choices) {
    std::string route = choice;
    const size_t slash = choice.find('/');
    if (slash != std::string::npos) {
      const std::string qualifiedLane = toLowerAscii(choice.substr(0, slash));
      if (qualifiedLane != toLowerAscii(laneName)) continue;
      route = choice.substr(slash + 1);
    }
    if (isMappedChoice(route)) out.choices.push_back("mapped");
    else if (isTranslatedChoice(route)) out.choices.push_back("translated");
  }
  if (out.choices.empty()) return sd::kernelspec::InLaneRouteDecision{};  // every choice scoped elsewhere
  out.hasRule = true;
  out.ruleText = decision.ruleText;
  return out;
}
}  // namespace

InLaneRouteDecision resolveInLaneRouteDecision(const RowDispatch& d, const std::string& laneName) {
  if (d.row == nullptr) return InLaneRouteDecision{};
  // Lock-free "no rules" fast path before any key is derived (admission runs per slot per lane).
  if (!sd::config::RoutingPolicy::getInstance().hasRules(sd::config::RoutingLevel::DSP_LANE_ROUTE))
    return InLaneRouteDecision{};
  const std::string dtype = sd::execution::dtypeToken(d.storage);
  // ADR-0167: a rule may name the slot's census identity -- legacy/<FAMILY>/<opNumber> for a legacy
  // native entry point (the same key nativeCoverageLegacyKeyIndex gives the census and the execution
  // ledger), declarable/<name> otherwise -- or its KernelSpec row. The identity is the more specific
  // key (a row is shared by every declarable and legacy alias that lowers to it), so it is consulted
  // first; a slot with no identity rule falls through to the row rule exactly as before.
  // Most specific first: the legacy key, then the declarable key of the slot's op name, then the row --
  // the one order every routing level resolves (RoutingIdentityKeys.h).
  for (const std::string& key :
       routingIdentityKeys(d.slot.legacyFamily, d.slot.legacyOpNum, d.slot.opName, d.row->name)) {
    const InLaneRouteDecision decision = resolveInLaneRouteDecisionByName(key, dtype, laneName);
    if (decision.hasRule) return decision;
  }
  return InLaneRouteDecision{};
}

std::string describeInLaneRoutePolicy(const std::string& rowName, const std::string& dtypeToken,
                                       const std::string& laneName) {
  const InLaneRouteDecision decision = resolveInLaneRouteDecisionByName(rowName, dtypeToken, laneName);
  return decision.hasRule ? decision.ruleText : "DEFAULT";
}

// ---- Region vocabulary (ProgramApiMappingCheck.h) ----
namespace {
struct RegionVocabularyStore {
  std::mutex mutex;
  RegionVocabulary vocabulary;
};
RegionVocabularyStore& regionVocabularyStore() {
  static RegionVocabularyStore store;
  return store;
}
// Consolidated TLS for RowDispatch admission & vocabulary recording: collapses 7
// separate __emutls_get_address lookups on Android (minSdk=28) into one anchor.
struct RowDispatchTls {
  int regionVocabularyRecording = 0;
  std::unordered_map<LongType, int> seenOverflow;
  std::string rangeKeyBuf;
  std::string boundedRangeKeyBuf;
  std::string keyBuf;
  std::string boundedKeyBuf;
  std::string digestBuf;
};
std::atomic<int> g_activeRegionVocabRecording{0};
RowDispatchTls& rowDispatchTls() {
  static thread_local RowDispatchTls tls;
  return tls;
}

void recordRegionVocabulary(const DispatchProgramMetadata& region) {
  RegionVocabularyStore& store = regionVocabularyStore();
  std::lock_guard<std::mutex> lock(store.mutex);
  std::map<std::string, unsigned>& names = store.vocabulary[region.semantic];
  for (const ProgramAttribute& attribute : region.attributes)
    names[attribute.name] |= 1u << static_cast<unsigned>(attribute.kind);
}
}  // namespace

RegionVocabularyRecordingScope::RegionVocabularyRecordingScope() {
  g_activeRegionVocabRecording.fetch_add(1, std::memory_order_relaxed);
  ++rowDispatchTls().regionVocabularyRecording;
}
RegionVocabularyRecordingScope::~RegionVocabularyRecordingScope() {
  --rowDispatchTls().regionVocabularyRecording;
  g_activeRegionVocabRecording.fetch_sub(1, std::memory_order_relaxed);
}

RegionVocabulary regionVocabularySnapshot() {
  RegionVocabularyStore& store = regionVocabularyStore();
  std::lock_guard<std::mutex> lock(store.mutex);
  return store.vocabulary;
}

// The exact resolution of `region`: a mapping matches it as stated, or none does. resolveProgramRegionMapping
// below adds the ADR-0159 §3w views on top of it.
static bool resolveProgramRegionMappingExact(const DispatchProgramMetadata& region, DataType compute,
    DataType storage, const DeviceProfile& device, const std::vector<SlotOperand>& inputs,
    const std::vector<SlotOperand>& outputs, const std::vector<ProgramApiMapping>& mappings,
    ResolvedProgramCall& call, std::string& rejection) {
  call = {};
  // A registration sample's region is what the central projection really produces for that region
  // key: recorded (only inside a RegionVocabularyRecordingScope; one relaxed atomic load otherwise) so
  // the mapping tables can be checked against the attribute names and kinds that exist.
  if (g_activeRegionVocabRecording.load(std::memory_order_relaxed) > 0 &&
      rowDispatchTls().regionVocabularyRecording > 0 && !region.semantic.empty())
    recordRegionVocabulary(region);
  rejection = "the lane declares no matching API mapping";
  if (mappings.empty()) return false;
  if (region.semantic.empty()) { rejection = region.reason; return false; }
  if (!region.contracts.empty() && region.semantic == "CONTRACT_LIST/1") {
    // CONTRACT_LIST/1 (projectContractListRegion): p lefts, p rights, alpha,
    // beta and p results, every pair under the one stated signature.
    const size_t pairs = region.outputs.size();
    if (region.contracts.size() != 1 || pairs == 0 || region.inputs.size() != 2 * pairs + 2) {
      rejection = "a CONTRACT_LIST primitive region must name p left, p right, alpha, beta and p results";
      return false;
    }
    const auto& tuple = region.contracts.front();
    rejection = contractSignatureDefect(tuple);
    if (!rejection.empty()) return false;
    for (size_t pair = 0; pair < pairs; ++pair) {
      const auto& left = inputs.at(static_cast<size_t>(region.inputs[pair]));
      const auto& right = inputs.at(static_cast<size_t>(region.inputs[pairs + pair]));
      const auto& result = outputs.at(static_cast<size_t>(region.outputs[pair]));
      if (tuple.left != left.type || tuple.leftQuant != left.quantFormat || tuple.right != right.type ||
          tuple.rightQuant != right.quantFormat || tuple.compute != compute || tuple.result != result.type ||
          tuple.resultQuant != result.quantFormat) {
        rejection = "CONTRACT_LIST signature disagrees with a pair's actual boundary descriptors"; return false;
      }
    }
  } else if (!region.contracts.empty()) {
    // Operands 0/1 are the contraction's; a CONTRACT_EPILOGUE/1 region names
    // its epilogue bias after them.
    const size_t contractInputs = region.semantic == "CONTRACT_EPILOGUE/1" ? 3u : 2u;
    if (region.contracts.size() != 1 || region.inputs.size() < 2 || region.inputs.size() > contractInputs ||
        region.outputs.size() != 1) {
      rejection = "a CONTRACT primitive region must name two operands (plus an epilogue bias) and one result";
      return false;
    }
    const auto& tuple = region.contracts.front();
    rejection = contractSignatureDefect(tuple);
    if (!rejection.empty()) return false;
    const auto& left = inputs.at(static_cast<size_t>(region.inputs[0]));
    const auto& right = inputs.at(static_cast<size_t>(region.inputs[1]));
    const auto& result = outputs.at(static_cast<size_t>(region.outputs[0]));
    if (tuple.left != left.type || tuple.leftQuant != left.quantFormat || tuple.right != right.type ||
        tuple.rightQuant != right.quantFormat || tuple.compute != compute || tuple.result != result.type ||
        tuple.resultQuant != result.quantFormat) {
      rejection = "CONTRACT signature disagrees with its actual region boundary descriptors"; return false;
    }
  }
  // Resolve ONE mapping against `region`; failure writes `outRejection`,
  // success writes `outCall`. Every `continue` the old flat loop took here is
  // a `return false`: the OUTER loop below, not this lambda, decides which
  // mapping's failure text a caller is told about.
  const auto resolveAgainstMapping = [&](const ProgramApiMapping& mapping, ResolvedProgramCall& outCall,
                                         std::string& outRejection, MappingMismatch& outMismatch) -> bool {
    outMismatch = MappingMismatch{};
    outMismatch.mapping = &mapping;
    // A vendor that implements the region runs it: approximateTranscendental and
    // preservesSubnormals are accuracy facts a parity test reads for its tolerance
    // (NumericsPermission.h), never a reason to decline the mapping.
    if ((region.semantic == "CONTRACT/1" || region.semantic == "CONTRACT_EPILOGUE/1" ||
         region.semantic == "CONTRACT_LIST/1") && region.contracts.empty()) {
      outRejection = "central CONTRACT metadata has no boundary signature"; return false;
    }
    bool tupleMatches = true;
    for (const auto& tuple : region.contracts)
      if (std::none_of(mapping.contracts.begin(), mapping.contracts.end(),
                       [&](const ContractSignature& offered) { return contractSatisfies(offered, tuple); }))
        tupleMatches = false;
    if (!tupleMatches) {
      // region.contracts always holds exactly one requested tuple by the time a CONTRACT/
      // CONTRACT_LIST/CONTRACT_EPILOGUE region reaches here (the region-level checks above
      // reject any other size); name its boundary/rounding/association fields against the
      // mapping's closest offered tuple instead of the one sentence every CONTRACT decline
      // used to share regardless of row.
      outRejection = region.contracts.empty()
          ? "API CONTRACT mapping does not cover the exact boundary/rounding/association tuple"
          : contractTupleMismatchReason(region.contracts.front(), mapping.contracts);
      return false;
    }
    ResolvedProgramCall candidate;
    candidate.contracts = region.contracts;
    candidate.route = mapping.route; candidate.api = mapping.api; candidate.entry = mapping.entry;
    candidate.revision = mapping.revision;
    candidate.approximateTranscendental = mapping.approximateTranscendental;
    candidate.vendorEdges = mapping.vendorEdges;
    outRejection = device.lacks(mapping.capabilities);
    if (!outRejection.empty()) return false;
    if (mapping.api.empty() || mapping.entry.empty() || mapping.revision <= 0) {
      outRejection = "API mapping has no versioned ABI/entry point"; return false;
    }
    if (!device.hasApi(mapping.api, mapping.revision)) {
      outRejection = "device has not enumerated API " + mapping.api + " revision " + std::to_string(mapping.revision);
      return false;
    }
    outMismatch.stage = MappingMismatch::Stage::TYPES;
    if ((!mapping.computeTypes.empty() && std::find(mapping.computeTypes.begin(), mapping.computeTypes.end(), compute) == mapping.computeTypes.end()) ||
        (!mapping.storageTypes.empty() && std::find(mapping.storageTypes.begin(), mapping.storageTypes.end(), storage) == mapping.storageTypes.end())) {
      // Name both sides: the region's pair and the mapping's declared sets. Without
      // them this rejection reads identically for every type mismatch, and the caller
      // (a composition builder) cannot tell a writable mapping from a region that
      // asks for a type the vendor never declared.
      std::string declared;
      for (size_t t = 0; t < mapping.computeTypes.size(); ++t)
        declared += (t != 0 ? "," : "") + DataTypeUtils::asString(mapping.computeTypes[t]);
      declared += " / ";
      for (size_t t = 0; t < mapping.storageTypes.size(); ++t)
        declared += (t != 0 ? "," : "") + DataTypeUtils::asString(mapping.storageTypes[t]);
      outRejection = "API mapping does not cover the region's compute/storage types: region asks compute=" +
                  DataTypeUtils::asString(compute) + " storage=" + DataTypeUtils::asString(storage) +
                  "; mapping " + mapping.api + "/" + mapping.entry + " declares compute/storage " + declared;
      return false;
    }
    // ADR-0159 G6: a variadic mapping (concatLayoutMapping / splitLikeLayoutMapping)
    // registers no literal operand/result permutation -- `order` is unused and
    // every actual `sources` entry for THIS call binds once, in call order,
    // instead of through a registered ordinal list. Every other mapping (the
    // overwhelming majority) leaves both flags false and keeps the exact
    // one-to-one permutation binding unchanged.
    const auto project = [&](const std::vector<int>& order, const std::vector<int>& sources,
                             std::vector<int>& target, bool variadic) -> bool {
      if (variadic) { target = sources; return true; }
      std::set<int> used;
      for (int ordinal : order) {
        if (ordinal < 0 || static_cast<size_t>(ordinal) >= sources.size() || !used.insert(ordinal).second) return false;
        target.push_back(sources[static_cast<size_t>(ordinal)]);
      }
      return used.size() == sources.size();
    };
    // The API operand order as region input positions: the mapping's own, then every value-baked
    // CLAMP bound the mapping does not order. Such a bound (clipbyvalue's min/max tensors, which
    // the MAP case appends to the region's inputs and names in "clamp_bound_inputs") is not a
    // tensor stream a mapping places: one CLAMP entry serves the bound whether it arrives as an
    // activation_parameters literal or as an input, and the shared decode (DelegationBackend.h
    // decodeOfferedActivation / resolveValueBakedClamp) reads it at the API position the
    // value-read forward below gives it. Resolution binds it itself, after the mapping's operands.
    std::vector<int> operandOrder = mapping.operands;
    if (!mapping.variadicOperands) {
      for (const auto& value : region.attributes) {
        if (value.name != "clamp_bound_inputs") continue;
        for (LongType position : value.integers) {
          if (position < 0) continue;
          if (std::find(operandOrder.begin(), operandOrder.end(), static_cast<int>(position)) == operandOrder.end())
            operandOrder.push_back(static_cast<int>(position));
        }
      }
    }
    outMismatch.stage = MappingMismatch::Stage::BINDING;
    if (!project(operandOrder, region.inputs, candidate.inputs, mapping.variadicOperands) ||
        !project(mapping.results, region.outputs, candidate.outputs, mapping.variadicResults)) {
      // Name the mapping and both counts: the sentence alone reads the same for a mapping of the
      // wrong arity and for one whose ordinals repeat or skip.
      outRejection = "API mapping must bind every central operand/result exactly once: mapping " + mapping.api + "/" +
                     mapping.entry + " orders " + std::to_string(operandOrder.size()) + " operand(s) and " +
                     std::to_string(mapping.results.size()) + " result(s); the region has " +
                     std::to_string(region.inputs.size()) + " input(s) and " +
                     std::to_string(region.outputs.size()) + " output(s)";
      return false;
    }
    outMismatch.stage = MappingMismatch::Stage::CONSTRAINT;
    const auto descriptor = [](const SlotOperand& operand) {
      return ProgramTensorDescriptor{operand.shape, operand.strides, operand.type, operand.quantFormat, operand.order};
    };
    // -1 (never a legitimate slot index otherwise) marks an API input the region resolved from a
    // bound tArg literal with no backing SlotOperand at all (ElementwiseBinaryRegion.cpp's
    // bound-operand branch): describe it as the array it is materialized as
    // (materializedScalarOperand) instead of indexing `inputs`, which has no entry for it. The
    // storage type comes from the region's own compute/storage resolution (d.storage), the same
    // type the materialized value was already rounded to (bindKernelExprTArgInputs's
    // roundToStorage).
    for (int input : candidate.inputs) {
      if (input == -1) {
        candidate.operands.push_back(materializedScalarOperand(storage));
        continue;
      }
      candidate.operands.push_back(descriptor(inputs.at(static_cast<size_t>(input))));
    }
    for (int output : candidate.outputs) candidate.results.push_back(descriptor(outputs.at(static_cast<size_t>(output))));
    const auto attribute = [&](const std::string& name) -> const ProgramAttribute* {
      for (const auto& value : region.attributes) if (value.name == name) return &value;
      return nullptr;
    };
    std::set<std::string> consumed, targets;
    bool valid = true;
    for (const auto& constraint : mapping.constraints) {
      const auto* value = attribute(constraint.name);
      if (value == nullptr || !sameAttribute(*value, constraint)) {
        outMismatch.kind = value == nullptr ? MappingMismatch::Kind::CONSTRAINT_NOT_PROJECTED
                                            : MappingMismatch::Kind::CONSTRAINT_DIFFERS;
        outMismatch.required = &constraint;
        outMismatch.stated = value;
        valid = false;
        break;
      }
      consumed.insert(constraint.name);
      // A matched constraint has one exact known value: carried on the call's
      // own `constraints` (never `attributes`, the lane-exact ABI list) so an
      // eager primitive reads it through callAttribute/callInts like any
      // projection. The fingerprint already folds the mapping's constraints.
      ProgramAttribute carried = *value;
      carried.name = constraint.name;
      candidate.constraints.push_back(std::move(carried));
    }
    if (!valid) { outRejection = "API mapping semantic constraint does not match"; return false; }
    outMismatch.stage = MappingMismatch::Stage::PROJECTION;
    for (const auto& projection : mapping.attributes) {
      if (projection.target.empty() || !targets.insert(projection.target).second) {
        outMismatch.kind = MappingMismatch::Kind::TARGET_INVALID;
        outMismatch.projection = &projection;
        valid = false;
        break;
      }
      ProgramAttribute value = projection.literal;
      if (!projection.source.empty()) {
        const auto* source = attribute(projection.source);
        if (source == nullptr) {
          outMismatch.kind = MappingMismatch::Kind::SOURCE_NOT_PROJECTED;
          outMismatch.projection = &projection;
          valid = false;
          break;
        }
        value = *source; consumed.insert(projection.source);
      }
      value.name = projection.target;
      candidate.attributes.push_back(std::move(value));
    }
    if (!valid) { outRejection = "API mapping has an invalid or duplicate attribute projection"; return false; }
    outMismatch.stage = MappingMismatch::Stage::CALL_ATTRIBUTES;
    // Value-read admission facts (ADR-0159 item E): "clamp_bound_inputs", "value_baked_inputs"
    // and "value_stable_inputs" name region INPUT POSITIONS whose host value a delegated vendor
    // reads, and whether the plan proved that value stable (SlotOperand::valuesKeyed). They are
    // read only by DelegationBackend.cpp's shared gates (valueBakedInputIndices,
    // valueBakedDeviceResidentRejection, valueBakedReplayRejection, decodeOfferedActivation),
    // never re-derived by a vendor mapping, so resolution forwards them itself -- remapped from
    // region-input position to API operand position through this mapping's own binding -- instead
    // of requiring every mapping builder to project them. -1 placeholders keep their position
    // (clamp_bound_inputs' {low, high} pair is positional).
    // "materialized_scalar_inputs"/"materialized_scalar_values" (ElementwiseBinaryRegion.cpp's
    // bound-operand branch) are the same kind of central-only fact: which API input position has
    // no backing operand at all and the value to materialize for it, read only by
    // DerivedDelegationHelper.cpp's resolveDelegationCall -- never by a vendor mapping. "_inputs"
    // is positional like the three facts above and gets the same remap; "_values" carries per-call
    // constants, never positions, so it is forwarded verbatim.
    for (const auto& value : region.attributes) {
      if (value.name != "clamp_bound_inputs" && value.name != "value_baked_inputs" &&
          value.name != "value_stable_inputs" && value.name != "materialized_scalar_inputs" &&
          value.name != "materialized_scalar_values")
        continue;
      if (consumed.count(value.name) != 0 || !targets.insert(value.name).second) continue;
      ProgramAttribute forwarded = value;
      if (value.name != "materialized_scalar_values") {
        for (LongType& index : forwarded.integers) {
          if (index < 0) continue;
          if (mapping.variadicOperands) continue;  // every region input binds once, in order
          const auto at = std::find(operandOrder.begin(), operandOrder.end(), static_cast<int>(index));
          index = at == operandOrder.end() ? -1 : static_cast<LongType>(at - operandOrder.begin());
        }
      }
      consumed.insert(value.name);
      candidate.attributes.push_back(std::move(forwarded));
    }
    // The common tail (programCallCarriesAttribute) restates facts this call already holds:
    // candidate.operands / results carry each bound operand's shape, strides, order, type and
    // quant format, and the region's compute and storage types were matched against the mapping's
    // declared sets above. A mapping may constrain or project one of them; one it leaves alone is
    // not an omission, and the vendor primitive's own capability check reads the operand. Requiring
    // every builder to restate them left the builders that did not (the variadic layout envelope's
    // fixed side, the index-read, resample and cast mappings) resolving no region on any host.
    // Two facts are not the call's own and stay the mapping's to state: a compute or storage type
    // the region's family states itself with another value than the pair matched above (POOL/1's
    // window compute type), and packed storage -- no mapping takes a quantized operand by silence.
    for (const auto& value : region.attributes) {
      if (consumed.count(value.name) != 0 || !programCallCarriesAttribute(value.name)) continue;
      const bool integers = value.kind == ProgramAttribute::Kind::INTEGERS;
      if (value.name == kTailComputeType || value.name == kTailStorageType) {
        const LongType matched = static_cast<LongType>(value.name == kTailComputeType ? compute : storage);
        if (!integers || value.integers.size() != 1 || value.integers[0] != matched) continue;
      } else if (value.name.compare(0, std::strlen(kTailInputStems[TAIL_STORAGE]), kTailInputStems[TAIL_STORAGE]) == 0 &&
                 (!integers || value.integers.size() != 2 ||
                  value.integers[1] != static_cast<LongType>(QuantFormat::NONE))) {
        valid = false;
        outRejection = "API mapping does not state the packed storage of " + value.name;
        break;
      }
      consumed.insert(value.name);
    }
    if (!valid) return false;
    for (const auto& value : region.attributes) {
      if (consumed.count(value.name) == 0) { valid = false; outRejection = "API mapping omits semantic attribute " + value.name; break; }
    }
    if (!valid) return false;
    std::ostringstream key;
    key.imbue(std::locale::classic());
    field(key, region.semantic); field(key, mapping.api); field(key, mapping.entry);
    key << static_cast<int>(mapping.route) << ';' << mapping.revision << ';' << mapping.capabilities << ';';
    // The accuracy fact is part of the mapping's own identity in the key.
    key << mapping.approximateTranscendental << ';';
    field(key, device.profileKey());
    const auto descriptorKey = [&](const ProgramTensorDescriptor& descriptor) {
      key << static_cast<int>(descriptor.type) << ',' << static_cast<int>(descriptor.quantFormat) << ','
          << static_cast<int>(descriptor.order) << ';';
      key << descriptor.shape.size() << ';';
      for (auto extent : descriptor.shape) key << extent << ',';
      key << ';' << descriptor.strides.size() << ';';
      for (auto stride : descriptor.strides) key << stride << ',';
    };
    for (const auto& operand : candidate.operands) descriptorKey(operand);
    key << ';';
    for (const auto& result : candidate.results) descriptorKey(result);
    for (const auto& value : region.attributes) attributeKey(key, value);
    key << ';'; for (int input : candidate.inputs) key << input << ',';
    key << ';'; for (int output : candidate.outputs) key << output << ',';
    for (const auto& value : candidate.attributes) attributeKey(key, value);
    // Include source projections even when two source attributes happen to
    // have identical values in this invocation.
    key << ';' << mapping.attributes.size() << ';';
    for (const auto& projection : mapping.attributes) {
      field(key, projection.target); field(key, projection.source); attributeKey(key, projection.literal);
    }
    // Constraints themselves are part of the mapping, not just today's values.
    key << ';' << mapping.constraints.size() << ';';
    for (const auto& value : mapping.constraints) attributeKey(key, value);
    const auto tupleKey = [&](const ContractSignature& t) {
      key << static_cast<int>(t.left) << ',' << static_cast<int>(t.right) << ','
          << static_cast<int>(t.leftQuant) << ',' << static_cast<int>(t.rightQuant) << ','
          << static_cast<int>(t.compute) << ',' << static_cast<int>(t.accumulator) << ',' << static_cast<int>(t.result) << ','
          << static_cast<int>(t.resultQuant) << ',' << static_cast<int>(t.association) << ','
          << static_cast<int>(t.rounding) << ',' << static_cast<int>(t.narrowing) << ','
          << static_cast<int>(t.inputPrecision) << ',' << t.fusedMultiplyAdd << ';';
    };
    for (const auto& tuple : region.contracts) tupleKey(tuple);
    for (const auto& tuple : mapping.contracts) tupleKey(tuple);
    for (auto type : mapping.computeTypes) key << static_cast<int>(type) << ',';
    key << ';'; for (auto type : mapping.storageTypes) key << static_cast<int>(type) << ',';
    candidate.fingerprint = key.str();
    outCall = std::move(candidate);
    return true;
  };

  // Among every mapping sharing `region.semantic`, report the op-identical
  // candidate's own outcome (mappingIdentityMatches, above): several
  // different ops project to the SAME semantic (ELEMENTWISE/1's activations
  // alongside its unary-math ops, ELEMENTWISE_BINARY/1's binary ops alongside
  // activation gradients, LAYOUT/1's reshape/permute/squeeze alongside
  // concat/unstack, NORM/1's softmax/lrn alongside BatchNormBackward), and a
  // mapping for one of the OTHER ops under the same semantic must never
  // overwrite this op's own decline reason -- that was the root cause of
  // e.g. relu's decline reading "vml_erfc is not correctly rounded" (erfc's
  // mapping, visited after relu's own, simply ran last in the lane's table).
  // `identityRejection` keeps the op-identical candidate that got furthest
  // (MappingMismatch::Stage), the LAST one among equals (this function's
  // historical tie-break, scoped to candidates that are actually for this op).
  // `fallbackRejection` (the closest structural match) is read only when no
  // mapping identifies this op at all; of the mappings not pinned to another op
  // (mappingNamesAnotherOp) it keeps the one that got furthest, the FIRST among
  // equals. Keeping simply the first hid the mapping written for the region
  // behind a sibling's: an output-shape convolution gradient (conv2d_input_bp,
  // deconv2d_tf) reported the 4-operand weight-gradient mapping's binding, never
  // the constraint its own 3-operand data-gradient mapping differed in. When
  // every mapping of the semantic is another op's, the vendor has none for this
  // op and the last branch says so.
  std::string identityRejection, fallbackRejection;
  MappingMismatch identityMismatch, fallbackMismatch;
  bool haveIdentity = false, haveFallback = false;
  for (const auto& mapping : mappings) {
    if (mapping.semantic != region.semantic) continue;
    const bool identity = mappingIdentityMatches(mapping, region);
    ResolvedProgramCall candidate;
    std::string localRejection;
    MappingMismatch localMismatch;
    if (resolveAgainstMapping(mapping, candidate, localRejection, localMismatch)) {
      call = std::move(candidate);
      rejection.clear();
      return true;
    }
    if (identity) {
      if (!haveIdentity || localMismatch.stage >= identityMismatch.stage) {
        identityRejection = std::move(localRejection);
        identityMismatch = localMismatch;
      }
      haveIdentity = true;
    } else if ((!haveFallback || localMismatch.stage > fallbackMismatch.stage) &&
               !mappingNamesAnotherOp(mapping, region)) {
      fallbackRejection = std::move(localRejection);
      fallbackMismatch = localMismatch;
      haveFallback = true;
    }
  }
  // The one rejection reported names the attribute that did not fit (describeMappingMismatch).
  if (haveIdentity) { rejection = identityRejection + describeMappingMismatch(identityMismatch, region); return false; }
  if (haveFallback) { rejection = fallbackRejection + describeMappingMismatch(fallbackMismatch, region); return false; }
  // No mapping anywhere in the table even declared this op's own identity
  // attributes: name the vendor (every mapping in one lane's table shares an
  // "api.category" prefix, e.g. "onednn.elementwise") and the region's own
  // identity-bearing attributes instead of pointing at an unrelated mapping.
  std::string vendor;
  if (!mappings.empty()) vendor = mappings.front().api.substr(0, mappings.front().api.find('.'));
  rejection = (vendor.empty() ? std::string("no mapping") : ("no " + vendor + " mapping")) +
              " for " + describeRegionIdentity(region) + " under semantic " + region.semantic;
  return false;
}

// ── ADR-0159 §3w: the exact-widening boundary adapter and the storage-precision epilogue split ──
namespace {

ProgramAttribute* findRegionAttribute(std::vector<ProgramAttribute>& attributes, const std::string& name) {
  for (auto& attribute : attributes)
    if (attribute.name == name) return &attribute;
  return nullptr;
}

const ProgramAttribute* findRegionAttribute(const std::vector<ProgramAttribute>& attributes, const std::string& name) {
  for (const auto& attribute : attributes)
    if (attribute.name == name) return &attribute;
  return nullptr;
}

// The C-order strides of a dense array of `shape`: what the central staging allocates for a widened operand.
std::vector<LongType> denseCStrides(const std::vector<LongType>& shape) {
  std::vector<LongType> strides(shape.size(), 1);
  for (size_t i = shape.size(); i-- > 1;) strides[i - 1] = strides[i] * shape[i];
  return strides;
}

// Retypes the region operand at API `position` (slot operand `slot`) to `wide`, laid out dense in C order --
// the array the central staging hands the vendor -- in both its SlotOperand and its per-operand attributes.
void widenRegionOperand(std::vector<ProgramAttribute>& attributes, std::vector<SlotOperand>& operands, int slot,
                        size_t position, bool output, DataType wide) {
  SlotOperand& operand = operands.at(static_cast<size_t>(slot));
  operand.type = wide;
  operand.strides = denseCStrides(operand.shape);
  operand.order = 'c';
  const char* const* stems = output ? kTailOutputStems : kTailInputStems;
  const std::string at = std::to_string(position);
  if (ProgramAttribute* strides = findRegionAttribute(attributes, stems[TAIL_STRIDES] + at))
    strides->integers = operand.strides;
  if (ProgramAttribute* order = findRegionAttribute(attributes, stems[TAIL_ORDER] + at))
    order->integers = {static_cast<LongType>('c')};
  if (ProgramAttribute* storage = findRegionAttribute(attributes, stems[TAIL_STORAGE] + at))
    if (!storage->integers.empty()) storage->integers[0] = static_cast<LongType>(wide);
}

void setRegionTypeAttribute(std::vector<ProgramAttribute>& attributes, const char* name, DataType type) {
  if (ProgramAttribute* value = findRegionAttribute(attributes, name))
    if (value->integers.size() == 1) value->integers[0] = static_cast<LongType>(type);
}

// A CONTRACT_EPILOGUE/1 region whose own epilogue native evaluates at a storage narrower than the
// accumulator: the product is stored before the bias (EPILOGUE_PRODUCT_STORED, storageRound(acc) + bias) or a
// member rounds to storage (EPILOGUE_STORAGE_ROUNDS). A vendor post-op evaluates the chain once in its
// accumulator and rounds once, which is not native; the region then resolves as its bare contraction plus
// the central storage-precision epilogue.
bool epilogueNeedsStoragePrecision(const DispatchProgramMetadata& region) {
  if (region.semantic != "CONTRACT_EPILOGUE/1" || region.contracts.size() != 1) return false;
  const ContractSignature& tuple = region.contracts.front();
  if (tuple.result == tuple.accumulator) return false;  // the storage rounding is the identity
  // epilogue_numerics = {linear+bias numerics, activation numerics}, epilogue_residual = {residual, its numerics}
  // (EpilogueContracts.cpp's epilogueProgramAttributes): any of the three rounding to storage counts.
  constexpr LongType kStorageBits = static_cast<LongType>(EPILOGUE_PRODUCT_STORED | EPILOGUE_STORAGE_ROUNDS);
  const ProgramAttribute* numerics = findRegionAttribute(region.attributes, "epilogue_numerics");
  const ProgramAttribute* residual = findRegionAttribute(region.attributes, "epilogue_residual");
  LongType flags = 0;
  if (numerics != nullptr)
    for (LongType word : numerics->integers) flags |= word;
  if (residual != nullptr && residual->integers.size() >= 2) flags |= residual->integers[1];
  return (flags & kStorageBits) != 0;
}

// The bare-contraction view of such a region: CONTRACT/1 over operands 0/1, returning the ACCUMULATOR. The
// epilogue attributes and every epilogue input (bias, residual: region positions 2..) move onto the adapter,
// whose central applier performs native's whole store from that accumulator: T(alpha*acc + betaTerm-or-+0)
// (MmulHelper.cpp's usualGemm), the bias add, the activation. A vendor's own T(acc) could not reproduce
// alpha != 1 or the +0 add, so the vendor never narrows here.
void splitStorageEpilogue(DispatchProgramMetadata& view, std::vector<SlotOperand>& outputs,
                          ResolvedProgramCall::WideningAdapter& adapter) {
  std::vector<std::string> epilogueFacts;
  for (size_t position = 2; position < view.inputs.size(); ++position)
    for (const char* stem : kTailInputStems) epilogueFacts.push_back(stem + std::to_string(position));
  std::vector<ProgramAttribute> kept;
  kept.reserve(view.attributes.size());
  for (auto& attribute : view.attributes) {
    if (attribute.name.compare(0, 9, "epilogue_") == 0) {
      adapter.storageEpilogue.push_back(attribute);
      continue;
    }
    if (attribute.name.compare(0, 18, "parameter_address_") == 0) continue;
    if (std::find(epilogueFacts.begin(), epilogueFacts.end(), attribute.name) != epilogueFacts.end()) continue;
    kept.push_back(std::move(attribute));
  }
  view.attributes = std::move(kept);
  for (size_t position = 2; position < view.inputs.size(); ++position)
    adapter.epilogueInputs.push_back(view.inputs[position]);
  if (view.inputs.size() > 2) view.inputs.resize(2);
  // The bare contraction carries no epilogue parameter (MatmulContract's numParams / epilogueParams()).
  if (ProgramAttribute* parameters = findRegionAttribute(view.attributes, "parameters"))
    if (parameters->integers.size() >= 3) {
      parameters->integers[0] = 0;
      parameters->integers[2] = 0;
    }
  view.semantic = "CONTRACT/1";
  ContractSignature& tuple = view.contracts.front();
  tuple.result = tuple.accumulator;
  tuple.narrowing = ContractNarrowing::NONE;
  widenRegionOperand(view.attributes, outputs, view.outputs[0], 0, true, tuple.accumulator);
  setRegionTypeAttribute(view.attributes, "storage_type", tuple.accumulator);
}

// The contraction widened into `offered`: operands 0/1 at the offered operand types, the result (and a fused
// bias, which is only fused when its epilogue is not storage-rounded) at the offered accumulator type.
void widenContractView(DispatchProgramMetadata& view, std::vector<SlotOperand>& inputs,
                       std::vector<SlotOperand>& outputs, const ContractSignature& offered) {
  // Only operands whose type actually changes are staged as dense C copies by stageWidening
  // (finishWideningAdapter sets inputTypes/outputTypes to UNKNOWN when the type already matches,
  // except for split outputs which splitStorageEpilogue already retyped to dense C). Leaving
  // un-staged operands' real order/strides intact prevents DelegationArtifactCache key collisions
  // across distinct layouts (e.g. C vs F vs strided) of an un-widened operand.
  const auto widenIfNeeded = [&](std::vector<SlotOperand>& operands, int slot, size_t position, bool output,
                                 DataType target) {
    if (slot >= 0 && operands.at(static_cast<size_t>(slot)).type != target)
      widenRegionOperand(view.attributes, operands, slot, position, output, target);
  };
  widenIfNeeded(inputs, view.inputs[0], 0, false, offered.left);
  widenIfNeeded(inputs, view.inputs[1], 1, false, offered.right);
  if (view.inputs.size() == 3) widenIfNeeded(inputs, view.inputs[2], 2, false, offered.result);
  widenIfNeeded(outputs, view.outputs[0], 0, true, offered.result);
  ContractSignature& tuple = view.contracts.front();
  tuple.left = offered.left;
  tuple.right = offered.right;
  tuple.result = offered.result;
  tuple.narrowing = ContractNarrowing::NONE;
  setRegionTypeAttribute(view.attributes, "storage_type", offered.result);
}

// A non-contraction region widened into `wide`: every operand stored in `storage` converts exactly into it
// (index or mask operands of another type pass as they are); compute follows where it was the storage.
void widenElementwiseView(DispatchProgramMetadata& view, std::vector<SlotOperand>& inputs,
                          std::vector<SlotOperand>& outputs, DataType storage, DataType compute, DataType wide) {
  for (size_t i = 0; i < view.inputs.size(); ++i) {
    const int slot = view.inputs[i];
    if (slot >= 0 && inputs.at(static_cast<size_t>(slot)).type == storage)
      widenRegionOperand(view.attributes, inputs, slot, i, false, wide);
  }
  for (size_t k = 0; k < view.outputs.size(); ++k) {
    const int slot = view.outputs[k];
    if (slot >= 0 && outputs.at(static_cast<size_t>(slot)).type == storage)
      widenRegionOperand(view.attributes, outputs, slot, k, true, wide);
  }
  setRegionTypeAttribute(view.attributes, "storage_type", wide);
  if (compute == storage) setRegionTypeAttribute(view.attributes, "compute_type", wide);
  // Scalar parameters stay as stated: every bound native compares or stores is already a storage value
  // (activation_parameters' clamp values T(b) and T-grid compare thresholds, materialized at row build
  // against the ORIGINAL storage), so comparing an exactly widened element against it is native's answer and
  // a stored T(b) narrows back exactly.
}

// Completes the adapter record once a view resolved: which API operands/results the vendor reads/writes at
// another type than the block's own arrays, the boundary it served, and a fingerprint that never collides
// with a call resolved without the adapter.
void finishWideningAdapter(ResolvedProgramCall::WideningAdapter& adapter, ResolvedProgramCall& call,
                           const std::vector<SlotOperand>& inputs, const std::vector<SlotOperand>& outputs,
                           const std::vector<SlotOperand>& viewInputs, const std::vector<SlotOperand>& viewOutputs,
                           DataType storage, DataType wide, bool stageOutputs) {
  adapter.active = true;
  adapter.inputTypes.assign(call.inputs.size(), DataType::UNKNOWN);
  adapter.outputTypes.assign(call.outputs.size(), DataType::UNKNOWN);
  // A split's result is always staged, even at the block output's own type: the central applier still reads
  // the block output (an eager GEMM's C is that output) after the vendor wrote the accumulator.
  if (stageOutputs)
    for (size_t p = 0; p < call.outputs.size(); ++p)
      if (call.outputs[p] >= 0) adapter.outputTypes[p] = viewOutputs.at(static_cast<size_t>(call.outputs[p])).type;
  for (size_t p = 0; p < call.inputs.size(); ++p) {
    const int slot = call.inputs[p];
    if (slot >= 0 && viewInputs.at(static_cast<size_t>(slot)).type != inputs.at(static_cast<size_t>(slot)).type)
      adapter.inputTypes[p] = viewInputs.at(static_cast<size_t>(slot)).type;
  }
  for (size_t p = 0; p < call.outputs.size(); ++p) {
    const int slot = call.outputs[p];
    if (slot >= 0 && (stageOutputs ||
                      viewOutputs.at(static_cast<size_t>(slot)).type != outputs.at(static_cast<size_t>(slot)).type))
      adapter.outputTypes[p] = viewOutputs.at(static_cast<size_t>(slot)).type;
  }
  // Every staged operand and result, with its conversion: exact, or native's own read cast (an integer
  // operand native reads as static_cast<compute>).
  std::string served;
  const auto note = [&](const std::string& text) { served += (served.empty() ? "" : "; ") + text; };
  for (size_t p = 0; p < adapter.inputTypes.size(); ++p) {
    if (adapter.inputTypes[p] == DataType::UNKNOWN) continue;
    const DataType from = inputs.at(static_cast<size_t>(call.inputs[p])).type;
    note("input " + std::to_string(p) + " " + DataTypeUtils::asString(from) + "->" +
         DataTypeUtils::asString(adapter.inputTypes[p]) +
         (conversionIsExact(from, adapter.inputTypes[p]) ? " exact" : " as native reads it"));
  }
  for (size_t p = 0; p < adapter.outputTypes.size(); ++p) {
    if (adapter.outputTypes[p] == DataType::UNKNOWN) continue;
    note("result " + std::to_string(p) + " " + DataTypeUtils::asString(adapter.outputTypes[p]) + "->" +
         DataTypeUtils::asString(outputs.at(static_cast<size_t>(call.outputs[p])).type) + " narrowed once");
  }
  if (!adapter.storageEpilogue.empty()) note("storage-precision epilogue after the vendor contraction");
  if (wide != storage) {
    note(DataTypeUtils::asString(storage) + " served via " + DataTypeUtils::asString(wide));
    call.attributes.push_back(programInts("original_storage_type", {static_cast<LongType>(storage)}));
  }
  adapter.servedBoundary = served;
  call.fingerprint += ";widening:" + served + ';';
  for (DataType type : adapter.inputTypes) call.fingerprint += std::to_string(static_cast<int>(type)) + ',';
  call.fingerprint += ';';
  for (DataType type : adapter.outputTypes) call.fingerprint += std::to_string(static_cast<int>(type)) + ',';
  call.fingerprint += ';';
  for (int input : adapter.epilogueInputs) call.fingerprint += std::to_string(input) + ',';
  call.fingerprint += ";nan:" + std::to_string(adapter.nanPassthroughInput);
  call.fingerprint += ";compute:" + std::to_string(static_cast<int>(adapter.compute));
}

}  // namespace

bool resolveProgramRegionMapping(const DispatchProgramMetadata& region, DataType compute, DataType storage,
    const DeviceProfile& device, const std::vector<SlotOperand>& inputs, const std::vector<SlotOperand>& outputs,
    const std::vector<ProgramApiMapping>& mappings, ResolvedProgramCall& call, std::string& rejection) {
  // The region as stated. A mapping match never compares epilogue numerics (the executor's
  // regionEpilogueRejection does, later, against the vendor profile), so a region whose epilogue rounds to
  // storage keeps a fused vendor epilogue only when the matched mapping CONSTRAINS epilogue_numerics -- it
  // states it reproduces exactly those roundings. Any other match goes on to the split.
  const bool storagePrecision = epilogueNeedsStoragePrecision(region);
  if (resolveProgramRegionMappingExact(region, compute, storage, device, inputs, outputs, mappings, call, rejection)) {
    const bool statesNumerics =
        std::any_of(call.constraints.begin(), call.constraints.end(),
                    [](const ProgramAttribute& constraint) { return constraint.name == "epilogue_numerics"; });
    if (!storagePrecision || statesNumerics) return true;
    call = {};
    rejection = "the matched fused epilogue does not state native's storage roundings (epilogue_numerics)";
  }
  // The base view: the region itself, or -- for a contraction epilogue no mapping serves as stated -- its bare
  // contraction plus the central applier, which is native ops and so exact for every recognised epilogue
  // (storage roundings, an eager GEMM's beta * C, FLOAT32 alike).
  ResolvedProgramCall::WideningAdapter base;
  DispatchProgramMetadata baseView = region;
  std::vector<SlotOperand> baseOutputs = outputs;
  const bool split = region.semantic == "CONTRACT_EPILOGUE/1" && region.contracts.size() == 1;
  if (split) {
    splitStorageEpilogue(baseView, baseOutputs, base);
    base.compute = compute;
    const DataType accumulator = baseView.contracts.front().accumulator;
    ResolvedProgramCall bare;
    std::string why;
    if (resolveProgramRegionMappingExact(baseView, compute, accumulator, device, inputs, baseOutputs, mappings, bare,
                                         why)) {
      finishWideningAdapter(base, bare, inputs, outputs, inputs, baseOutputs, storage, storage, true);
      bare.widening = std::move(base);
      call = std::move(bare);
      rejection.clear();
      return true;
    }
  }
  // No mapping matches as stated: ONE widened view per wider type a mapping of the same semantic offers.
  // CALIBRATED_CONTRACT/1 is never widened: its contract tuple is the AFFINE_SYMM_I8 quantization, a
  // representation the region states rather than a storage dtype an exact conversion could widen.
  if (baseView.semantic.empty() || baseView.semantic == "CONTRACT_LIST/1" ||
      baseView.semantic == "CALIBRATED_CONTRACT/1" || baseView.variadicInputs || baseView.variadicOutputs)
    return false;
  const bool contraction = baseView.semantic == "CONTRACT/1" || baseView.semantic == "CONTRACT_EPILOGUE/1";
  if (contraction && baseView.contracts.size() != 1) return false;
  std::vector<ContractSignature> triedTuples;
  std::vector<DataType> triedStorages;
  std::string widenRejection;
  const auto attempt = [&](DispatchProgramMetadata& view, std::vector<SlotOperand>& viewInputs,
                           std::vector<SlotOperand>& viewOutputs, DataType viewCompute, DataType viewStorage,
                           DataType wide, int nanPassthroughRegionInput) -> bool {
    ResolvedProgramCall candidate;
    std::string why;
    if (!resolveProgramRegionMappingExact(view, viewCompute, viewStorage, device, viewInputs, viewOutputs, mappings,
                                          candidate, why)) {
      widenRejection = why;
      return false;
    }
    ResolvedProgramCall::WideningAdapter adapter = base;
    adapter.compute = viewCompute;
    if (nanPassthroughRegionInput >= 0) {
      // The API position binding that region input: the vendor reads it, and the commit restores its bits.
      // pairwise::ReplaceNans copies unconverted bits from source to result, so both must share dtype and shape.
      const int slot = view.inputs.at(static_cast<size_t>(nanPassthroughRegionInput));
      if (slot < 0 || static_cast<size_t>(slot) >= inputs.size() || outputs.empty() ||
          inputs.at(static_cast<size_t>(slot)).type != outputs.front().type ||
          inputs.at(static_cast<size_t>(slot)).shape != outputs.front().shape) {
        widenRejection = "the NaN-passthrough input is not of the result's own dtype and shape";
        return false;
      }
      const auto bound = std::find(candidate.inputs.begin(), candidate.inputs.end(), slot);
      if (bound == candidate.inputs.end()) {
        widenRejection = "the mapping binds no API input to the region's NaN-passthrough input " +
                         std::to_string(nanPassthroughRegionInput);
        return false;
      }
      adapter.nanPassthroughInput = static_cast<int>(bound - candidate.inputs.begin());
    }
    finishWideningAdapter(adapter, candidate, inputs, outputs, viewInputs, viewOutputs, storage, wide,
                          !adapter.storageEpilogue.empty());
    candidate.widening = std::move(adapter);
    call = std::move(candidate);
    rejection.clear();
    return true;
  };
  for (const auto& mapping : mappings) {
    if (mapping.semantic != baseView.semantic) continue;
    if (contraction) {
      const DataType requestedResult = baseView.contracts.front().result;
      for (const auto& offered : mapping.contracts) {
        // A vendor-ordered floating contraction cannot guarantee bit-exact integer truncation into an
        // integral/bool result, and FP8 inputs legalized to FLOAT before helper dispatch would otherwise
        // disagree with pre-legalization admission.
        if (elementTypeInfo(offered.accumulator).isFloat() && !elementTypeInfo(requestedResult).isFloat()) continue;
        if (!contractServedByExactWidening(offered, baseView.contracts.front())) continue;
        if (std::find(triedTuples.begin(), triedTuples.end(), offered) != triedTuples.end()) continue;
        triedTuples.push_back(offered);
        DispatchProgramMetadata view = baseView;
        std::vector<SlotOperand> viewInputs = inputs, viewOutputs = baseOutputs;
        widenContractView(view, viewInputs, viewOutputs, offered);
        if (attempt(view, viewInputs, viewOutputs, compute, offered.result, offered.result, -1)) return true;
      }
      continue;
    }
    for (DataType wide : mapping.storageTypes) {
      if (wide == storage || !conversionIsExact(storage, wide)) continue;
      if (std::find(triedStorages.begin(), triedStorages.end(), wide) != triedStorages.end()) continue;
      triedStorages.push_back(wide);
      std::string why;
      int nanPassthroughRegionInput = -1;
      if (!regionExactUnderWidening(baseView, storage, wide, compute, nanPassthroughRegionInput, why)) {
        widenRejection = why;
        continue;
      }
      DispatchProgramMetadata view = baseView;
      std::vector<SlotOperand> viewInputs = inputs, viewOutputs = outputs;
      widenElementwiseView(view, viewInputs, viewOutputs, storage, compute, wide);
      if (attempt(view, viewInputs, viewOutputs, compute == storage ? wide : compute, wide, wide,
                  nanPassthroughRegionInput))
        return true;
    }
  }
  if (!widenRejection.empty()) rejection += "; through exact widening: " + widenRejection;
  return false;
}

// ProgramApiMappingCheck.h: the rules of resolveAgainstMapping above that hold for every region.
// Each one mirrors a check there that fails whatever the region is; keep the two together.
std::string programApiMappingDefect(const ProgramApiMapping& mapping) {
  if (mapping.semantic.empty()) return "names no central region (empty semantic)";
  // "API mapping has no versioned ABI/entry point".
  if (mapping.api.empty() || mapping.entry.empty() || mapping.revision <= 0)
    return "has no versioned ABI/entry point";
  // "API mapping must bind every central operand/result exactly once": a non-variadic order binds
  // each ordinal below the region's operand count exactly once and covers them all, so it is a
  // permutation of 0..n-1 for some n -- no negative ordinal, no repeat, no gap.
  const auto orderDefect = [](const std::vector<int>& order, const char* what) -> std::string {
    std::set<int> used;
    for (int ordinal : order) {
      if (ordinal < 0) return std::string("binds a negative ") + what + " ordinal";
      if (!used.insert(ordinal).second)
        return std::string("binds ") + what + " ordinal " + std::to_string(ordinal) + " twice";
    }
    if (!used.empty() && static_cast<size_t>(*used.rbegin()) + 1 != used.size())
      return std::string("leaves a gap in its ") + what + " ordinals (they must be exactly 0..n-1)";
    return std::string();
  };
  if (!mapping.variadicOperands) {
    const std::string defect = orderDefect(mapping.operands, "operand");
    if (!defect.empty()) return defect;
  }
  if (!mapping.variadicResults) {
    const std::string defect = orderDefect(mapping.results, "result");
    if (!defect.empty()) return defect;
  }
  // "API mapping has an invalid or duplicate attribute projection".
  std::set<std::string> targets;
  for (const ProgramAttributeMap& projection : mapping.attributes) {
    if (projection.target.empty()) return "has an attribute projection with no target name";
    if (!targets.insert(projection.target).second)
      return "projects attribute target '" + projection.target + "' twice";
  }
  // "API mapping semantic constraint does not match": a region projects one value per name, so a
  // name constrained to two different values matches none.
  for (size_t i = 0; i < mapping.constraints.size(); ++i) {
    for (size_t j = i + 1; j < mapping.constraints.size(); ++j) {
      if (mapping.constraints[i].name == mapping.constraints[j].name &&
          !sameAttribute(mapping.constraints[i], mapping.constraints[j]))
        return "constrains attribute '" + mapping.constraints[i].name + "' to two different values";
    }
  }
  return std::string();
}

MatmulCanonical matmulCanonical(const MatmulAddressing& a) {
  const auto batched = [](const std::vector<MatmulDim>& dims) {
    return std::any_of(dims.begin(), dims.end(), [](const MatmulDim& dim) { return dim.component == MatmulDim::BATCH; });
  };
  bool batchFree = a.batch == 1 && !batched(a.left) && !batched(a.output);
  for (const auto& dims : a.rights) batchFree = batchFree && !batched(dims);
  for (const auto& dims : a.params) batchFree = batchFree && !batched(dims);
  MatmulCanonical c;
  if (batchFree) {
    c.left = {a.m, a.k}; c.right = {a.k, a.n}; c.output = {a.m, a.n};
    c.leftComponents = {MatmulDim::M, MatmulDim::K};
    c.rightComponents = {MatmulDim::K, MatmulDim::N};
    c.outputComponents = {MatmulDim::M, MatmulDim::N};
    c.kAxis = 1;
  } else {
    c.left = {a.batch, a.m, a.k}; c.right = {a.batch, a.k, a.n}; c.output = {a.batch, a.m, a.n};
    c.leftComponents = {MatmulDim::BATCH, MatmulDim::M, MatmulDim::K};
    c.rightComponents = {MatmulDim::BATCH, MatmulDim::K, MatmulDim::N};
    c.outputComponents = {MatmulDim::BATCH, MatmulDim::M, MatmulDim::N};
    c.kAxis = 2;
  }
  return c;
}

bool resolveContractRegions(const RowDispatch& d, const std::vector<ProgramApiMapping>& mappings,
                            std::vector<ResolvedProgramCall>& calls, std::string& rejection) {
  calls.clear();
  if (d.kind != RowProgramKind::MATMUL || mappings.empty()) return false;
  const auto& a = d.matmulAddressing;
  const auto& program = d.matmulProgram;
  if (!a.supported() || a.rightInputs.size() != static_cast<size_t>(1 + program.extraAccumulators)) {
    rejection = "contraction regions have no complete central operand presentation"; return false;
  }
  const DeviceProfile* active = activeAdmissionDevice();
  const auto& device = active != nullptr ? *active : d.slot.device;
  const auto tensor = [](std::vector<LongType> shape, DataType type, QuantFormat format) {
    SlotOperand operand;
    operand.shape = std::move(shape); operand.type = type; operand.quantFormat = format;
    operand.order = 'c'; operand.strides.resize(operand.shape.size(), 1);
    for (int axis = static_cast<int>(operand.shape.size()) - 2; axis >= 0; --axis)
      operand.strides[static_cast<size_t>(axis)] = operand.strides[static_cast<size_t>(axis + 1)] *
                                                operand.shape[static_cast<size_t>(axis + 1)];
    return operand;
  };
  bool anyMapped = false;
  for (int input : a.rightInputs) {
    const auto& right = d.slot.inputs.at(static_cast<size_t>(input));
    DispatchProgramMetadata region;
    region.semantic = "CONTRACT/1";
    region.contracts = {dispatchContractSignature(d, calls.size())};
    region.inputs = {0, 1}; region.outputs = {0};
    region.attributes = {ints("axes", {-1, -2}),
        ints("contraction_order", {static_cast<LongType>(d.matmul.kind)}),
        ints("compute_type", {static_cast<LongType>(d.compute)}),
        ints("right_storage", {static_cast<LongType>(right.type), static_cast<LongType>(right.quantFormat)}),
        reals("initial", {0.0})};
    // Only a real left prologue produces compute storage. A bare contraction
    // retains BOTH operands' native storage, independently of accumulator type.
    // The API returns only the compute accumulator, not the epilogued output.
    const auto& left = d.slot.inputs.at(static_cast<size_t>(a.leftInput));
    const DataType leftType = program.hasLeftPrologue() ? d.compute : left.type;
    const QuantFormat leftFormat = program.hasLeftPrologue() ? QuantFormat::NONE : left.quantFormat;
    region.attributes.push_back(ints("left_storage", {static_cast<LongType>(leftType),
                                                      static_cast<LongType>(leftFormat)}));
    const MatmulCanonical canonical = matmulCanonical(a);
    const std::vector<SlotOperand> operands{
        tensor(canonical.left, leftType, leftFormat),
        tensor(canonical.right, right.type, right.quantFormat)};
    const std::vector<SlotOperand> results{tensor(canonical.output, d.compute, QuantFormat::NONE)};
    ResolvedProgramCall call;
    if (!resolveProgramRegionMapping(region, d.compute, d.compute, device, operands, results, mappings, call, rejection)) {
      // This region uses its ordinary tabled CONTRACT translation. Selection
      // happens before admission; emission never retries a failed vendor call.
      calls.push_back({}); continue;
    }
    anyMapped = true;
    std::ostringstream key;
    field(key, call.fingerprint);
    field(key, graphKey(program.leftPrologue)); field(key, passesKey(program.passes));
    field(key, graphKey(program.epilogue));
    for (double scalar : d.scalars) realBits(key, scalar);
    const auto dimsKey = [&](const std::vector<MatmulDim>& dims) {
      key << dims.size() << ';';
      for (const auto& dim : dims) key << static_cast<int>(dim.component) << ',' << dim.divisor << ',' << dim.extent << ';';
    };
    dimsKey(a.left); dimsKey(a.output);
    for (const auto& dims : a.rights) dimsKey(dims);
    for (const auto& dims : a.params) dimsKey(dims);
    key << a.leftInput << ';' << a.epilogueParams << ';';
    for (int operand : a.paramInputs) key << operand << ',';
    key << ';'; for (int operand : a.rightInputs) key << operand << ',';
    call.fingerprint = key.str();
    calls.push_back(std::move(call));
  }
  if (anyMapped) rejection.clear();
  return anyMapped;
}

MatmulWholePresentation matmulWholePresentation(const std::vector<MatmulDim>& dims,
    const std::vector<LongType>& shape, const std::vector<MatmulDim::Component>& components) {
  if (shape.size() != components.size()) THROW_EXCEPTION("matmul whole presentation has inconsistent dimensions");
  MatmulWholePresentation result;
  result.shape = shape;
  // Split the operand into its authored component digits, then reorder those
  // digits into the canonical B/M/K/N axes. This is a pure view program; it
  // neither gathers nor rediscovers a native transpose flag in the lane.
  auto& view = result.presentation;
  std::vector<LongType> current;
  for (const auto& dim : dims) current.push_back(dim.extent);
  const auto addStep = [&](StaticViewKind kind, std::vector<LongType> target, std::vector<int> axes = {},
                           std::vector<LongType> starts = {}, std::vector<LongType> strides = {}) {
    view.steps.push_back(StaticViewStep{kind, current, target, std::move(axes), std::move(starts), std::move(strides)});
    current = std::move(target);
  };
  // A ZERO dim reads its fixed coordinate `at` (MatmulDim): the slice starts
  // there, 0 for an ordinary broadcast dim.
  std::vector<LongType> sliced = current;
  std::vector<LongType> sliceStarts(dims.size(), 0);
  for (size_t i = 0; i < dims.size(); ++i)
    if (dims[i].component == MatmulDim::ZERO) {
      sliced[i] = 1;
      sliceStarts[i] = dims[i].at;
    }
  if (sliced != current || sliceStarts != std::vector<LongType>(dims.size(), 0))
    addStep(StaticViewKind::SLICE, sliced, {}, sliceStarts, std::vector<LongType>(dims.size(), 1));
  std::vector<int> permutation;
  std::vector<LongType> collapsed(shape.size(), 1);
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    std::vector<int> digits;
    for (size_t i = 0; i < dims.size(); ++i) if (dims[i].component == components[axis]) digits.push_back(static_cast<int>(i));
    std::stable_sort(digits.begin(), digits.end(), [&](int a, int b) { return dims[a].divisor > dims[b].divisor; });
    LongType expected = 1;
    for (auto i = digits.rbegin(); i != digits.rend(); ++i) {
      if (dims[*i].extent > 1 && dims[*i].divisor != expected)
        view.reason = "component digits require an indexed presentation rather than pure views";
      expected *= dims[*i].extent;
    }
    collapsed[axis] = expected;
    if (expected != shape[axis] && expected != 1) view.reason = "component extent is not broadcast-compatible with its canonical axis";
    permutation.insert(permutation.end(), digits.begin(), digits.end());
  }
  for (size_t i = 0; i < dims.size(); ++i)
    if (dims[i].component == MatmulDim::ZERO) permutation.push_back(static_cast<int>(i));
  if (permutation.size() != dims.size()) view.reason = "presentation omits an operand component";
  if (view.supported()) {
    std::vector<LongType> transposed;
    bool identity = true;
    for (size_t i = 0; i < permutation.size(); ++i) {
      identity = identity && permutation[i] == static_cast<int>(i);
      transposed.push_back(current[static_cast<size_t>(permutation[i])]);
    }
    if (!identity) addStep(StaticViewKind::PERMUTE, transposed, permutation);
    if (current != collapsed) addStep(StaticViewKind::RESHAPE, collapsed);
    if (current != shape) addStep(StaticViewKind::BROADCAST, shape);
  }
  result.direct = true;
  std::vector<LongType> products(shape.size(), 1);
  int previous = -1;
  for (const auto& dim : dims) {
    if (dim.extent == 1 || dim.component == MatmulDim::ZERO) continue;
    const auto at = std::find(components.begin(), components.end(), dim.component);
    if (at == components.end()) THROW_EXCEPTION("matmul whole presentation drops a nontrivial component");
    const int axis = static_cast<int>(at - components.begin());
    if (axis < previous) result.direct = false;
    previous = axis;
    products[static_cast<size_t>(axis)] *= dim.extent;
  }
  for (size_t axis = 0; axis < shape.size(); ++axis)
    if (products[axis] != shape[axis]) result.direct = false;
  LongType later[4] = {1, 1, 1, 1};
  for (auto it = dims.rbegin(); it != dims.rend(); ++it) {
    if (it->component == MatmulDim::ZERO) continue;
    if (it->divisor != later[it->component]) result.direct = false;
    later[it->component] *= it->extent;
  }
  if (result.direct) return result;
  ExprGraph& g = result.index;
  const Expr flat = g.input(0);
  // Expr literals are doubles; split integral coefficients so even a large
  // logical stride is exact under the index graph's integral binding.
  const auto integer = [&](LongType value) {
    if (value >= std::numeric_limits<int32_t>::min() && value <= std::numeric_limits<int32_t>::max())
      return g.c(static_cast<double>(value));
    const LongType radix = LongType{1} << 32;
    return g.c(static_cast<double>(value / radix)) * static_cast<double>(radix) +
           g.c(static_cast<double>(value % radix));
  };
  std::vector<Expr> digits(4);
  LongType divisor = 1;
  for (int axis = static_cast<int>(shape.size()) - 1; axis >= 0; --axis) {
    const LongType extent = std::max<LongType>(1, shape[static_cast<size_t>(axis)]);
    digits[static_cast<size_t>(components[static_cast<size_t>(axis)])] =
        g.binary(ExprOp::FMOD, flat / integer(divisor), integer(extent));
    divisor *= extent;
  }
  Expr address = g.c(0);
  LongType stride = 1;
  for (auto it = dims.rbegin(); it != dims.rend(); ++it) {
    if (it->component != MatmulDim::ZERO && it->extent > 1) {
      Expr component = digits[static_cast<size_t>(it->component)];
      const Expr digit = g.binary(ExprOp::FMOD, component / integer(it->divisor), integer(it->extent));
      address = address + digit * integer(stride);
    } else if (it->component == MatmulDim::ZERO && it->at != 0) {
      address = address + integer(it->at * stride);
    }
    stride *= it->extent;
  }
  g.setRoot(address);
  return result;
}

StaticTensorPresentation inverseStaticPresentation(const StaticTensorPresentation& view) {
  StaticTensorPresentation result;
  result.reason = view.reason;
  if (!result.supported()) return result;
  for (auto step = view.steps.rbegin(); step != view.steps.rend(); ++step) {
    StaticViewStep inverse = *step;
    std::swap(inverse.inputShape, inverse.outputShape);
    if (step->kind == StaticViewKind::PERMUTE) {
      for (size_t i = 0; i < step->axes.size(); ++i) inverse.axes.at(static_cast<size_t>(step->axes[i])) = static_cast<int>(i);
    } else if (step->kind != StaticViewKind::RESHAPE) {
      result.reason = "non-bijective slice/broadcast presentation has no output-view inverse";
      return result;
    }
    result.steps.push_back(std::move(inverse));
  }
  return result;
}

bool resolveStaticPresentation(const StaticTensorPresentation& view, DataType storage, QuantFormat quant,
    const DeviceProfile& device, const std::vector<ProgramApiMapping>& mappings,
    std::vector<ResolvedProgramCall>& calls, std::string& rejection) {
  calls.clear();
  if (!view.supported()) { rejection = view.reason; return false; }
  for (const auto& step : view.steps) {
    DispatchProgramMetadata region;
    const char* name = step.kind == StaticViewKind::RESHAPE ? "RESHAPE" : step.kind == StaticViewKind::PERMUTE ? "PERMUTE" :
                       step.kind == StaticViewKind::SLICE ? "SLICE" : "BROADCAST";
    region.semantic = std::string("VIEW/") + name + "/1";
    region.inputs = {0}; region.outputs = {0};
    std::vector<LongType> axes(step.axes.begin(), step.axes.end());
    region.attributes = {ints("input_shape", step.inputShape), ints("output_shape", step.outputShape),
        ints("axes", axes), ints("starts", step.starts), ints("strides", step.strides),
        ints("storage", {static_cast<LongType>(storage), static_cast<LongType>(quant)}), ints("logical_order", {'c'})};
    SlotOperand input, output;
    input.shape = step.inputShape; output.shape = step.outputShape;
    input.type = output.type = storage; input.quantFormat = output.quantFormat = quant;
    input.order = output.order = 'c';
    ResolvedProgramCall call;
    if (!resolveProgramRegionMapping(region, storage, storage, device, {input}, {output}, mappings, call, rejection)) {
      calls.clear(); return false;
    }
    // A presentation step moves stored elements and nothing else: regionExactUnderWidening proves no layout region,
    // so the resolver never widens one, and every presentation call site binds the vendor at the operand's own
    // storage (ADR-0159 §3w).
    if (call.widening.active)
      THROW_EXCEPTION("a static presentation step resolved through the exact-widening adapter");
    calls.push_back(std::move(call));
  }
  rejection.clear(); return true;
}

namespace {

// Compile the shared index vocabulary, not a second set of backend equations.
// Split wide literals before they enter the double-valued Expr literal field.
struct PositionGraphLane : ExprGraphLane {
  Expr constant(LongType value) const {
    if (value >= std::numeric_limits<int32_t>::min() && value <= std::numeric_limits<int32_t>::max())
      return graph.c(static_cast<double>(value));
    const LongType radix = LongType{1} << 32;
    return graph.c(static_cast<double>(value / radix)) * static_cast<double>(radix) +
           graph.c(static_cast<double>(value % radix));
  }
  Expr remainder(Expr a, Expr b) const { return graph.binary(ExprOp::FMOD, a, b); }
  Expr signedRemainder(Expr a, Expr b) const { return remainder(a, b); }
  Expr greaterEqual(Expr a, Expr b) const { return a >= b; }
  Expr lessEqual(Expr a, Expr b) const { return a <= b; }
};

void positionOutput(ExprGraph& graph, Expr value) {
  if (graph.outputCount() == 0) graph.setRoot(value);
  else graph.addOutput(value);
}

}  // namespace

bool hasPositionProgram(RowProgramKind kind) {
  switch (kind) {
    case RowProgramKind::LAYOUT:
    case RowProgramKind::EYE:
    case RowProgramKind::SHAPE_METADATA:
    case RowProgramKind::DTYPE_LIMIT:
    case RowProgramKind::LINSPACE:
    case RowProgramKind::ARITHMETIC_SEQUENCE: return true;
    default: return false;
  }
}

PositionProgram positionProgramOf(const RowDispatch& d, size_t output) {
  PositionProgram p;
  if (!hasPositionProgram(d.kind)) { p.reason = "family has no shared position program"; return p; }
  if (output >= d.slot.outputs.size()) { p.reason = "position program names no output"; return p; }
  p.shape = d.slot.outputs[output].shape;
  PositionGraphLane lane{{p.indices}};
  const Expr position = p.indices.input(0);
  if (d.kind == RowProgramKind::LAYOUT) {
    const auto& c = d.layout;
    if (c.storageAction != LayoutStorageAction::LOGICAL) {
      p.reason = "layout requires byte-copy or descriptor-mutation ownership, not logical TAKE"; return p;
    }
    // c.runtimeGuards (matrix_band_part's tensor bounds, ADR-0145): the plan
    // checks a host-actual value on the host before every backend dispatch and
    // replay (NativeDynamicShapePlan.cpp's checkExternalInputRuntimeGuardsForReplay);
    // a device-resident one (guard-A's DEVICE_RESIDENT verdict) is left to the
    // kernel status record built below (PositionRefusal) on a dispatch that
    // claims it. describeSlot declines a bound produced inside the plan
    // (inPlanCheckOperandRejection). The bounds themselves are read below as
    // ordinary index controls.
    p.movement = true;
    p.fill = layoutFill(c);
    if (p.fill.kind == LayoutFill::Kind::OPERAND)
      p.fill.input = dispatchInputOf(d, c.dataSrcs.at(static_cast<size_t>(p.fill.input)));
    // An output with no element (reshape of an empty input, concat of empty inputs) has no position: the source map
    // and the per-position refusals below are evaluated at a coordinate, and it has none. It stores nothing, so it
    // needs no read and no fill (the check below admits it).
    const bool hasPositions = kernel_templates::elementsOf(p.shape) != 0;
    if (hasPositions) {
      const auto coords = layoutDecomposeLinear(p.shape, position, false, lane);
      const auto sources = layoutSourceReads(c, output, coords, lane, [&](int input, LongType element) {
        const int operand = dispatchInputOf(d, c.dataSrcs.at(static_cast<size_t>(input)));
        const auto key = std::make_pair(operand, element);
        auto at = std::find(p.controls.begin(), p.controls.end(), key);
        if (at == p.controls.end()) {
          // A position control is read as numbers, so the op must declare it a non-DATA input (ADR-0166 "Input
          // roles"): a DATA control is a missing declaration, never a lane decision.
          if (d.slot.opHash != 0 &&
              ::sd::ops::isDataRole(opInputRole(d.slot.opHash, operand, static_cast<int>(d.slot.inputs.size()),
                                                static_cast<int>(d.slot.iArgs.size()), d.slot.bArgs)) &&
              opDefinitionFactsByHash(d.slot.opHash).found)
            THROW_EXCEPTION((d.slot.opName + ": the layout position program reads input " + std::to_string(operand) +
                             " as an index control, but the op declares it DATA (ADR-0166 \"Input roles\")")
                                .c_str());
          // The control's guard, when the contract declares one over this operand: its
          // value is then negative or below the guard's limit, which the plan checks
          // on the host before every execution (see above).
          LongType limit = -1;
          for (const auto& guard : c.runtimeGuards)
            if (guard.dataInput == input) limit = guard.limit;
          p.controls.push_back(key);
          p.controlGuardLimits.push_back(limit);
          at = p.controls.end() - 1;
        }
        return p.indices.input(static_cast<int>(1 + (at - p.controls.begin())));
      });
      for (const auto& source : sources) {
        const auto& shape = c.inputShapes.at(static_cast<size_t>(source.input));
        const LongType count = kernel_templates::elementsOf(shape);
        // An empty range owns no output positions (PAD may be all fill).
        if (count == 0) continue;
        const Expr address = layoutComposeLinear(shape, source.coordinates, false, lane);
        // TAKE always receives an in-range address. An unowned region uses a
        // safe address, never its invalid border/other-concat-source address.
        const Expr safe = source.unconditional ? address : lane.select(source.owns, address, lane.constant(0));
        PositionRead read;
        read.input = dispatchInputOf(d, c.dataSrcs.at(static_cast<size_t>(source.input)));
        read.address = p.indices.outputCount(); positionOutput(p.indices, safe);
        if (!source.unconditional) {
          read.owns = p.indices.outputCount(); positionOutput(p.indices, source.owns);
        }
        p.reads.push_back(read);
      }
    }
    // The kernel status record (PositionRefusal) of a dispatch that claims it: each guarded control refuses a value
    // above its largest admitted one. A UINT64 control above the signed range reads as a negative index value; it is
    // above every limit, and the record names it saturated, as the native kernel and the host guard read it.
    if (hasPositions && d.kernelStatusCode != 0) {
      for (const auto& guard : c.runtimeGuards) {
        if (guard.statusCode == 0) continue;
        const int operand = dispatchInputOf(d, c.dataSrcs.at(static_cast<size_t>(guard.dataInput)));
        const auto at = std::find(p.controls.begin(), p.controls.end(), std::make_pair(operand, LongType{0}));
        if (at == p.controls.end()) {
          p.reason = "a guarded layout control is never read, so the kernel status record has no value to name";
          return p;
        }
        const Expr value = p.indices.input(static_cast<int>(1 + (at - p.controls.begin())));
        const LongType admitted = guard.limit - 1;
        Expr refuse = lane.less(lane.constant(admitted), value);
        Expr named = value;
        if (d.slot.inputs.at(static_cast<size_t>(operand)).type == DataType::UINT64) {
          const Expr wrapped = lane.less(value, lane.constant(0));
          refuse = lane.logicalOr(wrapped, refuse);
          named = lane.select(wrapped, lane.constant(std::numeric_limits<LongType>::max()), value);
        }
        PositionRefusal refusal;
        refusal.code = guard.statusCode;
        refusal.refuse = p.indices.outputCount(); positionOutput(p.indices, refuse);
        refusal.position = p.indices.outputCount(); positionOutput(p.indices, named);
        refusal.limit = p.indices.outputCount(); positionOutput(p.indices, lane.constant(admitted));
        p.refusals.push_back(refusal);
      }
    }
    if (p.fill.kind == LayoutFill::Kind::CONSTANT && p.fill.integer) {
      p.fillValue = p.indices.outputCount();
      positionOutput(p.indices, lane.constant(p.fill.integerConstant));
    }
    if (p.reads.empty() && p.fill.kind == LayoutFill::Kind::NONE && kernel_templates::elementsOf(p.shape) != 0)
      p.reason = "logical layout has no source or fill";
    // Even an empty/all-fill program has a real index binding for its literals.
    if (p.indices.outputCount() == 0) p.indices.setRoot(lane.constant(0));
    return p;
  }
  Expr value = position;
  switch (d.kind) {
    case RowProgramKind::EYE: {
      if (kernel_templates::elementsOf(p.shape) == 0) {
        value = lane.constant(0);
        break;
      }
      const auto coords = layoutDecomposeLinear(p.shape, position, false, lane);
      value = lane.select(lane.equal(coords.at(coords.size() - 2), coords.back()), lane.constant(1), lane.constant(0));
      break;
    }
    case RowProgramKind::SHAPE_METADATA:
      value = lane.constant(d.shapeMetadata.scalarValue);
      if (d.shapeMetadata.kind == ConstantGenIotaKind::SHAPE_OF) {
        value = lane.constant(0);
        for (size_t k = 0; k < d.shapeMetadata.shapeValues.size(); ++k)
          value = lane.select(lane.equal(position, lane.constant(static_cast<LongType>(k))),
                              lane.constant(d.shapeMetadata.shapeValues[k]), value);
      }
      break;
    case RowProgramKind::DTYPE_LIMIT: {
      const auto& c = d.dtypeLimit;
      if (c.valueKind == DtypeLimitContract::ValueKind::SIGNED_INTEGER) value = lane.constant(c.integerValue);
      else {
        p.compute = c.valueKind == DtypeLimitContract::ValueKind::UNSIGNED64
            ? c.outputType : floatAccumulatorOf(c.outputType, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32);
        if (c.valueKind == DtypeLimitContract::ValueKind::UNSIGNED64) {
          // The contract's UINT64 limit has all bits set; no signed/double round-trip.
          p.body.setRoot(p.body.unary(ExprOp::BIT_NOT, p.body.c(0)));
        } else p.body.setRoot(p.body.c(c.doubleValue));
        value = lane.constant(0);
      }
      break;
    }
    case RowProgramKind::LINSPACE: {
      const auto& c = d.linspace;
      p.compute = c.computeType;
      if (c.positionBody.rootIndex() >= 0) {
        p.body = c.positionBody;
        break;
      }
      ExprGraph& g = p.body;
      if (c.tensorEndpoints) {
        // lin_space.cpp: start = in0[0], stepOrEnd = in1[0] (both as double); a
        // singleton assigns start; otherwise an end is first turned into the step
        // (end - start) / (n - 1.0), and each element is start + step * e, all in
        // DOUBLE with one store cast. Read live, never baked: see tensorEndpoints.
        const int startInput = dispatchInputOf(d, 0);
        const int stopInput = dispatchInputOf(d, 1);
        if (startInput < 0 || stopInput < 0) {
          p.reason = "lin_space start/stop operands are not bound";
          return p;
        }
        p.bodyControls = {{startInput, 0, DataType::DOUBLE}, {stopInput, 0, DataType::DOUBLE}};
        const Expr start = g.input(1);
        if (c.numElements == 1) {
          g.setRoot(start);
          break;
        }
        Expr step = g.input(2);
        if (c.endSpecified) {
          const Expr span = step - start;
          g.setNodePolicy(span, DataType::DOUBLE, true);
          step = span / g.c(static_cast<double>(c.numElements) - 1.0);
          g.setNodePolicy(step, DataType::DOUBLE, true);
        }
        const Expr product = g.input(0) * step;
        g.setNodePolicy(product, DataType::DOUBLE, true);
        const Expr result = start + product;
        g.setNodePolicy(result, DataType::DOUBLE, true);
        g.setRoot(result);
        break;
      }
      if (c.numElements == 1) g.setRoot(g.c(c.start));
      else {
        const Expr product = g.input(0) * g.c(c.step);
        g.setNodePolicy(product, DataType::DOUBLE, true);
        const Expr result = g.c(c.start) + product;
        g.setNodePolicy(result, DataType::DOUBLE, true);
        g.setRoot(result);
      }
      break;
    }
    case RowProgramKind::ARITHMETIC_SEQUENCE: {
      const auto& c = d.arithmeticSequence;
      // An integer or BOOL output computes in the one type C++ integral
      // promotion gives its storage (integralPromotedComputeType), and its
      // body is prepared by the one rewrite every INTEGRAL body gets before a
      // lane walks it (composeIntegralPromotionGraph, below): the same pair
      // describeMap applies to a MAP row (RowDispatchSelect.cpp). A second
      // rule here handed lanes a STORAGE_ROUND under integer compute whose
      // storage was not the compute type -- a state no lane's STORAGE_ROUND
      // is defined for (composeStorageRound takes a float compute type).
      const bool real = DataTypeUtils::isR(c.outputType);
      p.compute = real ? floatAccumulatorOf(c.outputType, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32)
                       : integralPromotedComputeType(c.outputType);
      ExprGraph& g = p.body;
      PositionGraphLane exact{{g}};
      // A tensor-sourced start (input 0) / delta (input 2) is a body control read
      // as the output type T, exactly range's helper's start.e<T>(0) /
      // delta.e<T>(0): already a T value, so it needs no storage round.
      int nextBodyInput = 1;
      auto liveOperand = [&](int slotInput, Expr& value) -> bool {
        const int operand = dispatchInputOf(d, slotInput);
        if (operand < 0) return false;
        p.bodyControls.push_back({operand, 0, c.outputType});
        value = g.input(nextBodyInput++);
        return true;
      };
      Expr start, delta;
      if (c.startFromTensorInput) {
        if (!liveOperand(0, start)) {
          p.reason = "range start operand is not bound";
          return p;
        }
      } else {
        start = c.integerValued ? exact.constant(c.integerStart) : storageRound(g.c(c.start));
      }
      if (c.deltaFromTensorInput) {
        if (!liveOperand(2, delta)) {
          p.reason = "range delta operand is not bound";
          return p;
        }
      } else {
        delta = c.integerValued ? exact.constant(c.integerDelta) : storageRound(g.c(c.delta));
      }
      // product/result stay UNANNOTATED (no setNodePolicy): admitPosition /
      // emitPosition already bind the lane to p.compute (positionTypes(d,
      // stage, p.compute)) before walking this body, so an unannotated node
      // resumes that ambient width -- integer for an integer-valued range
      // (c.integerValued, matching p.compute's own int branch above) and
      // float for a float one. ExprNode::computeType (KernelExpr.h) does NOT
      // mean "pin this node's type to its own row's compute type"; it means
      // "force this scope's type for this subtree regardless of the ambient
      // row" (see LINSPACE just above, whose start+step*e is always DOUBLE
      // even for an integer-truncated output, and
      // composeIntegralFloatReturn's function-boundary promotions). Setting
      // a float type here unconditionally forced every integer-valued arithmetic
      // sequence (I8/I16/I32/I64/U8/U16/U32/U64/BOOL) into FLOATING scope for
      // product/result while the surrounding ambient context -- and
      // `g.input(0)`'s own already-integer MLIR value -- stayed integral,
      // producing the mixed int/float add every lane's verifier rejected.
      // helpers/range.h's rangeElementValue<T> computes start + i*delta
      // entirely in T (pure integer arithmetic for integer T, no float
      // detour), so the integer branch needs no override at all.
      const Expr product = storageRound(storageRound(g.input(0)) * delta);
      const Expr result = storageRound(start + product);
      g.setRoot(result);
      if (!real) p.body = composeIntegralPromotionGraph(p.body, c.outputType);
      break;
    }
    default: break;
  }
  p.indices.setRoot(value);
  return p;
}

DispatchScanGeometry dispatchScanGeometry(const RowDispatch& d) {
  DispatchScanGeometry geometry;
  geometry.axes = d.scan.dims;
  if (d.scan.wholeArray) {
    geometry.axes.clear();
    for (size_t axis = 0; axis < d.scan.inputShape.size(); ++axis) geometry.axes.push_back(static_cast<int>(axis));
  }
  for (size_t axis = 0; axis < d.scan.inputShape.size(); ++axis) {
    if (std::find(geometry.axes.begin(), geometry.axes.end(), static_cast<int>(axis)) != geometry.axes.end())
      geometry.count *= d.scan.inputShape[axis];
    else geometry.rows *= d.scan.inputShape[axis];
  }
  // The fold accumulates over the dtype native holds its operands in (ScanContract::heldType); HALF/BFLOAT16
  // widen to FLOAT32, every other type folds in itself.
  geometry.accumulator = floatAccumulatorOf(d.scan.heldType, FloatAccumulatorPolicy::WIDEN_HALF_BF16);
  // A BOOL prefix carry is native bool, not wrapping i1 arithmetic. Compute
  // ADD/MUL in i32 and restore the bool value after each combine below.
  if (geometry.accumulator == DataType::BOOL) geometry.accumulator = DataType::INT32;
  return geometry;
}

ConvolutionColumnProgram dispatchColumnProgram(const RowDispatch& d) {
  ConvolutionColumnProgram p;
  if (d.kind != RowProgramKind::CONVOLUTION ||
      (d.convolution.expansion != ConvolutionExpansion::IM2COL &&
       d.convolution.expansion != ConvolutionExpansion::COL2IM)) {
    p.rejection = "a convolution that is not im2col/col2im is scheduled by dispatchConvolutionSchedule, not a "
                  "column-only program";
    return p;
  }
  const bool reverse = d.convolution.expansion == ConvolutionExpansion::COL2IM;
  const auto& input = d.slot.inputs.at(static_cast<size_t>(d.convolution.dataInput));
  const auto& output = d.slot.outputs.at(0);
  return convolutionColumnProgramOf(d.convolution, reverse ? output.shape : input.shape,
      reverse ? input.shape : output.shape, output.type, reverse,
      !reverse && !d.slot.tArgs.empty() ? d.slot.tArgs.front() : 0.0);
}

bool isColumnConvolution(const RowDispatch& d) {
  return d.kind == RowProgramKind::CONVOLUTION &&
         (d.convolution.expansion == ConvolutionExpansion::IM2COL ||
          d.convolution.expansion == ConvolutionExpansion::COL2IM);
}

ConvolutionSchedule dispatchConvolutionSchedule(const RowDispatch& d) {
  ConvolutionSchedule declined;
  if (d.kind != RowProgramKind::CONVOLUTION) {
    declined.rejection = "only a CONVOLUTION dispatch has a convolution schedule";
    return declined;
  }
  const ConvolutionBindings& b = d.convolution.bindings;
  if (!b.supported()) {
    declined.rejection = b.reason;
    return declined;
  }
  if (d.convolution.expansion == ConvolutionExpansion::SEPARABLE_IM2COL_GEMM && b.pointwise >= 0) {
    declined.rejection = "a pointwise-wired separable convolution is dispatchSeparableConvolutionParts' own staged "
                        "schedule, not a single forward schedule";
    return declined;
  }
  const auto inputs = static_cast<int>(d.slot.inputs.size());
  if (b.data < 0 || b.data >= inputs || b.weights < 0 || b.weights >= inputs || b.bias >= inputs ||
      d.slot.outputs.empty()) {
    declined.rejection = "the convolution's data/weights/bias bindings name no slot operand";
    return declined;
  }
  const SlotOperand& data = d.slot.inputs[static_cast<size_t>(b.data)];
  const SlotOperand& weights = d.slot.inputs[static_cast<size_t>(b.weights)];
  const SlotOperand& output = d.slot.outputs.front();
  static const std::vector<LongType> kNoBias;
  const SlotOperand* bias = b.bias >= 0 ? &d.slot.inputs[static_cast<size_t>(b.bias)] : nullptr;
  // A depthwise-only separable row (no pointwise operand wired,
  // isSeparableConvolutionWithPointwise false) is depthwise_conv2d's own
  // forward schedule: the SAME contract geometry, just the row's own
  // expansion relabeled so convolutionScheduleOf's dispatcher takes the
  // DEPTHWISE_IM2COL_GEMM branch instead of declining SEPARABLE_IM2COL_GEMM
  // (which only ever means "chained with a pointwise stage" -- a pointwise-
  // wired row never reaches here, rejected just above).
  ConvolutionContract contract = d.convolution;
  if (contract.expansion == ConvolutionExpansion::SEPARABLE_IM2COL_GEMM)
    contract.expansion = ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM;
  ConvolutionSchedule s = convolutionScheduleOf(contract, data.shape, weights.shape, output.shape,
                                                bias != nullptr ? bias->shape : kNoBias, data.type, weights.type,
                                                bias != nullptr ? bias->type : DataType::UNKNOWN, output.type);
  s.output = 0;
  s.leftOperand = b.data;
  s.rightOperand = b.weights;
  s.biasOperand = b.bias;
  return s;
}

namespace {

bool isTransposedConvolution(const RowDispatch& d) {
  return d.kind == RowProgramKind::CONVOLUTION &&
         (d.convolution.expansion == ConvolutionExpansion::DECONV_GEMM_COL2IM ||
          d.convolution.expansion == ConvolutionExpansion::DECONV_GEMM_COL2IM_BP);
}

}  // namespace

bool isMacOnlyConvolution(const RowDispatch& d) {
  if (d.kind != RowProgramKind::CONVOLUTION) return false;
  // A causal convolution: one carried-input schedule (temporalConvolutionScheduleOf) per written output -- its data,
  // its retained state and, for the prefix row, its per-prefix snapshots -- each a position stage of its own, the
  // MAC-loop-only convention a gradient's parts follow.
  if (d.convolution.temporalHistory) return true;
  if (d.convolution.expansion == ConvolutionExpansion::SEPARABLE_IM2COL_GEMM_BP)
    // A depthwise-only separable gradient (bindings.pointwise < 0) is
    // depthwise_conv2d_bp's own gradient views, one MAC loop per written
    // output, exactly like every other mac-only row; a pointwise-wired one is
    // dispatchSeparableConvolutionParts' own staged schedule instead
    // (isSeparableConvolutionWithPointwise), never a single MAC loop per
    // output.
    return d.convolution.bindings.pointwise < 0;
  return d.convolution.expansion == ConvolutionExpansion::CONV_IM2COL_GEMM_BP ||
         d.convolution.expansion == ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM_BP || isTransposedConvolution(d);
}

std::vector<int> dispatchConvolutionOutputs(const RowDispatch& d) {
  if (!isMacOnlyConvolution(d) || d.convolution.expansion == ConvolutionExpansion::DECONV_GEMM_COL2IM) return {0};
  const ConvolutionBindings& b = d.convolution.bindings;
  if (d.convolution.temporalHistory) {
    // The data output, the prefix snapshots, then the retained state: every stage reads the data and the carried
    // history only, never another stage's result, and the state -- the one output native lets share storage with
    // the history it read (an identical-buffer reuse) -- is written last, after every stage that reads that
    // history. A state with no element (K == 1) is no stage.
    std::vector<int> written;
    for (int output : {0, b.prefixOutput, b.historyOutput}) {
      if (output < 0 || static_cast<size_t>(output) >= d.slot.outputs.size()) continue;
      if (output == b.prefixOutput && slotOutputElided(d.slot, static_cast<size_t>(output))) continue;
      LongType elements = 1;
      for (LongType extent : d.slot.outputs[static_cast<size_t>(output)].shape) elements *= extent;
      if (elements > 0) written.push_back(output);
    }
    return written;
  }
  std::vector<int> outputs;
  for (int output : {b.dataGradientOutput, b.weightGradientOutput, b.biasGradientOutput})
    if (output >= 0 && static_cast<size_t>(output) < d.slot.outputs.size()) outputs.push_back(output);
  return outputs;
}

ConvolutionSchedule dispatchConvolutionSchedule(const RowDispatch& d, int output) {
  if (!isMacOnlyConvolution(d)) {
    if (output == 0) return dispatchConvolutionSchedule(d);
    ConvolutionSchedule declined;
    declined.rejection = "a forward convolution writes only output 0";
    return declined;
  }
  const ConvolutionBindings& b = d.convolution.bindings;
  ConvolutionSchedule declined;
  if (!b.supported()) {
    declined.rejection = b.reason;
    return declined;
  }
  std::vector<std::vector<LongType>> inputShapes, outputShapes;
  std::vector<DataType> inputTypes, outputTypes;
  for (const SlotOperand& operand : d.slot.inputs) {
    inputShapes.push_back(operand.shape);
    inputTypes.push_back(operand.type);
  }
  for (const SlotOperand& operand : d.slot.outputs) {
    outputShapes.push_back(operand.shape);
    outputTypes.push_back(operand.type);
  }
  if (d.convolution.temporalHistory)
    return temporalConvolutionScheduleOf(d.convolution, output, inputShapes, inputTypes, outputShapes, outputTypes);
  if (isTransposedConvolution(d))
    return deconvolutionScheduleOf(d.convolution, output, inputShapes, inputTypes, outputShapes, outputTypes);
  // A depthwise-only separable gradient row (isMacOnlyConvolution only
  // admits it here when bindings.pointwise < 0) reads as
  // depthwise_conv2d_bp's own gradient views -- the same relabel
  // dispatchConvolutionSchedule(d) above uses for its forward counterpart.
  ConvolutionContract contract = d.convolution;
  if (contract.expansion == ConvolutionExpansion::SEPARABLE_IM2COL_GEMM_BP)
    contract.expansion = ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM_BP;
  ConvolutionGradient gradient = ConvolutionGradient::DATA;
  if (output >= 0 && output == b.dataGradientOutput) gradient = ConvolutionGradient::DATA;
  else if (output >= 0 && output == b.weightGradientOutput) gradient = ConvolutionGradient::WEIGHTS;
  else if (output >= 0 && output == b.biasGradientOutput) gradient = ConvolutionGradient::BIAS;
  else {
    declined.rejection = "output " + std::to_string(output) + " is none of the convolution's gradient outputs";
    return declined;
  }
  return convolutionGradientScheduleOf(contract, gradient, inputShapes, inputTypes, outputShapes, outputTypes);
}

bool isSeparableConvolutionWithPointwise(const RowDispatch& d) {
  return d.kind == RowProgramKind::CONVOLUTION &&
         (d.convolution.expansion == ConvolutionExpansion::SEPARABLE_IM2COL_GEMM ||
          d.convolution.expansion == ConvolutionExpansion::SEPARABLE_IM2COL_GEMM_BP) &&
         d.convolution.bindings.pointwise >= 0;
}

namespace {

LongType separableElementsOf(const std::vector<LongType>& shape) {
  LongType n = 1;
  for (LongType d : shape) n *= d;
  return n;
}

// `shape` with its channel axis overridden to `channels` -- used to derive a
// scratch intermediate's shape (z_dw's depthC channels) from a real operand
// that already has the right batch/spatial extents (the forward row's own
// output, or the gradient row's own upstream-gradient input).
std::vector<LongType> withChannels(const std::vector<LongType>& shape, bool channelsFirst, LongType channels) {
  std::vector<LongType> out = shape;
  if (channelsFirst) out[1] = channels;
  else out[out.size() - 1] = channels;
  return out;
}

// The pointwise (1x1, stride 1, no padding, no dilation, groups 1) sub-
// geometry sconv2d's own pointwise stage always runs, from the separable
// row's own contract: same rank/isNCHW/wFormat, kernel/stride/dilation/
// padding reset to the pointwise identity. depthMultiplier is meaningless
// for a non-depthwise expansion (left at 1).
ConvolutionContract separablePointwiseContract(const ConvolutionContract& c, ConvolutionExpansion expansion) {
  ConvolutionContract out = c;
  out.expansion = expansion;
  out.depthMultiplier = 1;
  out.padMode = ConvPadMode::VALID;
  for (int d = 0; d < static_cast<int>(c.rank); ++d) {
    out.kernel[d] = 1;
    out.stride[d] = 1;
    out.dilation[d] = 1;
    out.padBefore[d] = 0;
    out.padAfter[d] = 0;
  }
  return out;
}

// The depthwise sub-geometry sconv2d's own depthwise stage always runs: the
// separable row's own contract, unchanged but for the expansion label (its
// kernel/stride/dilation/padding/depthMultiplier ARE the depthwise stage's
// own geometry already).
ConvolutionContract separableDepthwiseContract(const ConvolutionContract& c, ConvolutionExpansion expansion) {
  ConvolutionContract out = c;
  out.expansion = expansion;
  return out;
}

// One role of a separable convolution part's own operand list, in the part's
// own operand order: a real role copies the parent's SlotOperand at
// `parentInput` and records `partInputRoles` as that same ordinal (ADR-0156
// 4a); a scratch role appends matmulScratchOperand(shape, type) (the shared
// staged intermediate, at the storage native holds it in) and
// records `partInputRoles` as matmulScratchEncode(scratch, realInputs).
struct SeparablePartRole {
  int parentInput = -1;
  int scratch = -1;
  std::vector<LongType> scratchShape;
  DataType scratchType = DataType::UNKNOWN;
};
SeparablePartRole separableRealRole(int parentInput) {
  SeparablePartRole role;
  role.parentInput = parentInput;
  return role;
}
SeparablePartRole separableScratchRole(int scratch, const std::vector<LongType>& shape, DataType type) {
  SeparablePartRole role;
  role.scratch = scratch;
  role.scratchShape = shape;
  role.scratchType = type;
  return role;
}

// One part of a separable convolution's own staged schedule: a plain (never
// SEPARABLE_*) CONVOLUTION-kind RowDispatch dispatchStages/admitStage/
// emitMemberStage already admit and emit unchanged through
// dispatchConvolutionSchedule/isMacOnlyConvolution. `fillsScratch >= 0`
// routes its one declared output through RowDispatch::partOutputScratch
// instead of a real output; otherwise `realOutput` (>= 0) names the parent's
// own real output ordinal through RowDispatch::matmulAddressing.outputIndex
// (that field's own documented, kind-agnostic "this part's sequence index is
// not its real output index" purpose -- never read as "this part is a GEMM"
// here).
// `bindings` is ALWAYS fully specified by the caller, never inherited from
// `contract` (which, copied from the parent's own ConvolutionContract via
// separableDepthwiseContract/separablePointwiseContract, still carries the
// PARENT's own bindings -- bound to the parent's real operand count/order,
// never this part's own 2- or 3-operand local numbering). A default-
// constructed ConvolutionBindings{} already reads data=0/weights=1/every
// other role unbound (-1), exactly a two-real-input part's own convention.
RowDispatch separableConvolutionPart(const RowDispatch& parent, ConvolutionContract contract,
                                     ConvolutionBindings bindings, const std::vector<SeparablePartRole>& roles,
                                     const SlotOperand& outputOperand, int fillsScratch, int realOutput) {
  RowDispatch part;
  part.kind = RowProgramKind::CONVOLUTION;
  part.row = parent.row;
  contract.bindings = std::move(bindings);
  // Whether the part adds a bias is its own binding's, never the parent's: a pointwise-wired sconv2d's bias belongs
  // to its pointwise part (sconv2d.cpp's conv2d of outputDepth), and its depthwise part binds none. The window region
  // projects hasBias beside the bias role (dispatchProgramMetadata's "channels"), so a parent's true over a part
  // with no bias role named a bias the region does not carry.
  contract.hasBias = contract.bindings.bias >= 0;
  part.convolution = std::move(contract);
  part.slot.device = parent.slot.device;
  const size_t realInputs = parent.slot.inputs.size();
  for (const SeparablePartRole& role : roles) {
    if (role.scratch < 0) {
      part.slot.inputs.push_back(parent.slot.inputs.at(static_cast<size_t>(role.parentInput)));
      part.partInputRoles.push_back(role.parentInput);
    } else {
      part.slot.inputs.push_back(matmulScratchOperand(role.scratchShape, role.scratchType));
      part.partInputRoles.push_back(matmulScratchEncode(role.scratch, realInputs));
    }
  }
  part.slot.outputs.push_back(outputOperand);
  part.partOutputScratch = fillsScratch;
  if (fillsScratch < 0) part.matmulAddressing.outputIndex = realOutput;
  // The part's lane types (dispatchLaneTypes reads d.compute / d.storage for a CONVOLUTION part): the parent's compute,
  // the describer's bindTypes over the row's convolution contract that a single-schedule convolution row carries, and
  // the part's own output storage. Unbound, every part handed its lane UNKNOWN.
  part.compute = parent.compute;
  part.storage = outputOperand.type;
  return part;
}

}  // namespace

SeparableConvolutionParts dispatchSeparableConvolutionParts(const RowDispatch& d) {
  SeparableConvolutionParts result;
  if (!isSeparableConvolutionWithPointwise(d)) {
    result.rejection = "dispatchSeparableConvolutionParts needs a pointwise-wired separable convolution row";
    return result;
  }
  const ConvolutionContract& c = d.convolution;
  const ConvolutionBindings& b = c.bindings;
  if (!b.supported()) {
    result.rejection = b.reason;
    return result;
  }
  const auto isInput = [&](int i) { return i >= 0 && static_cast<size_t>(i) < d.slot.inputs.size(); };
  const auto isOutput = [&](int i) { return i >= 0 && static_cast<size_t>(i) < d.slot.outputs.size(); };
  if (!isInput(b.data) || !isInput(b.weights) || !isInput(b.pointwise) || (b.bias >= 0 && !isInput(b.bias))) {
    result.rejection =
        "a pointwise-wired separable convolution's data/weights/pointwise/bias bindings name no slot operand";
    return result;
  }
  const bool backward = c.expansion == ConvolutionExpansion::SEPARABLE_IM2COL_GEMM_BP;
  if (backward && !isInput(b.gradient)) {
    result.rejection = "a pointwise-wired separable convolution gradient wires no upstream gradient";
    return result;
  }
  if (!backward && !isOutput(0)) {
    result.rejection = "a pointwise-wired separable convolution forward row writes no output 0";
    return result;
  }
  if (backward && (!isOutput(b.dataGradientOutput) || !isOutput(b.weightGradientOutput) ||
                   !isOutput(b.pointwiseGradientOutput) || (b.bias >= 0 && !isOutput(b.biasGradientOutput)))) {
    result.rejection = "a pointwise-wired separable convolution gradient's own output bindings name no slot operand";
    return result;
  }

  const SlotOperand& x = d.slot.inputs[static_cast<size_t>(b.data)];
  const int spatial = static_cast<int>(c.rank);
  const bool channelsFirst = c.isNCHW;
  const size_t rank = static_cast<size_t>(2 + spatial);
  if (x.shape.size() != rank) {
    result.rejection = "a pointwise-wired separable convolution's data operand has the wrong rank";
    return result;
  }
  // z_dw's own shape (sconv2d's resultFF / gradIDepth, convolutions_sconv2d.cpp):
  // the same batch/spatial extents the forward output (or, backward, the
  // upstream gradient) already carries, with depthC = iC * mC as its channel
  // extent -- the depthwise stage's own output channel count
  // (ConvolutionContract.h's own depthMultiplier doc).
  const LongType inChannels = channelsFirst ? x.shape[1] : x.shape[rank - 1];
  const LongType depthC = inChannels * static_cast<LongType>(c.depthMultiplier);
  const DataType type = x.type;
  const DataType gradType = backward ? d.slot.inputs[static_cast<size_t>(b.gradient)].type : type;
  // z_dw's type. Forward: native sconv2d's outputDepth -- the depthwise product's type (matmulOutputType), joined, when
  // it is floating, with the pointwise weights and the bias (convolution_output_type.h convolutionComputeType) -- so
  // the pointwise stage reads the depthwise product at that precision and rounds into the output once. The gradient's
  // recompute (sconv2d_bp) runs in the upstream gradient / weight float type so non-floating data inputs widen at the
  // depthwise gather (ConvolutionSchedule.cpp forwardScheduleOf + isGradientDataType).
  const DataType depthType =
      backward ? gradType
               : ops::helpers::convolutionComputeType(
                     ops::helpers::matmulOutputType(type, d.slot.inputs[static_cast<size_t>(b.weights)].type),
                     {d.slot.inputs[static_cast<size_t>(b.pointwise)].type,
                      b.bias >= 0 ? d.slot.inputs[static_cast<size_t>(b.bias)].type : DataType::UNKNOWN});
  const std::vector<LongType>& spatialSource =
      backward ? d.slot.inputs[static_cast<size_t>(b.gradient)].shape : d.slot.outputs[0].shape;
  const std::vector<LongType> depthShape = withChannels(spatialSource, channelsFirst, depthC);

  std::vector<RowDispatch> parts;
  std::vector<LongType> scratchElements;
  std::vector<DataType> scratchTypes;

  // Part 0: z_dw = depthwise(x, wD), no bias -- fills scratch 0. Forward's
  // own depthwise stage when !backward; the bp's own resultFF recompute
  // (sconv2d_bp's own ConvolutionUtils::sconv2d call with weightsPoint =
  // nullptr, bias = nullptr) when backward -- the SAME depthwise forward
  // schedule either way.
  {
    ConvolutionBindings pb;
    pb.data = 0;
    pb.weights = 1;
    pb.bias = -1;
    parts.push_back(separableConvolutionPart(d, separableDepthwiseContract(c, ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM),
                                              pb, {separableRealRole(b.data), separableRealRole(b.weights)},
                                              matmulScratchOperand(depthShape, depthType), /*fillsScratch=*/0,
                                              /*realOutput=*/-1));
  }
  scratchElements.push_back(separableElementsOf(depthShape));
  scratchTypes.push_back(depthType);

  if (!backward) {
    // Part 1: the pointwise 1x1 conv of z_dw (scratch 0) with wP and the real
    // bias, writing the row's own real output 0.
    std::vector<SeparablePartRole> roles{separableScratchRole(0, depthShape, depthType),
                                         separableRealRole(b.pointwise)};
    if (b.bias >= 0) roles.push_back(separableRealRole(b.bias));
    ConvolutionContract pointwise = separablePointwiseContract(c, ConvolutionExpansion::CONV_IM2COL_GEMM);
    ConvolutionBindings pb;
    pb.data = 0;
    pb.weights = 1;
    pb.bias = b.bias >= 0 ? 2 : -1;
    RowDispatch part1 = separableConvolutionPart(d, pointwise, pb, roles, d.slot.outputs[0], /*fillsScratch=*/-1,
                                                 /*realOutput=*/0);
    parts.push_back(std::move(part1));
    result.parts = std::move(parts);
    result.scratchElements = std::move(scratchElements);
    result.scratchTypes = std::move(scratchTypes);
    return result;
  }

  // Backward, with pointwise: 2 scratch slots (z_dw, gradIDepth) and up to 6
  // parts, in the SAME order native's sconv2d_bp runs them (convolutions_
  // sconv2d.cpp doc, generic/nn/convo/sconv2d.cpp's own bp body) -- every
  // scratch filled before it is read.

  // Part 1: gradWP, the pointwise WEIGHTS view (data = scratch 0, upstream =
  // gradO) -- writes the real pointwiseGradientOutput.
  {
    ConvolutionContract pointwise = separablePointwiseContract(c, ConvolutionExpansion::CONV_IM2COL_GEMM_BP);
    ConvolutionBindings pb;
    pb.data = 0;
    pb.weights = 1;
    pb.gradient = 2;
    pb.weightGradientOutput = 0;
    RowDispatch part = separableConvolutionPart(
        d, pointwise, pb,
        {separableScratchRole(0, depthShape, depthType), separableRealRole(b.pointwise), separableRealRole(b.gradient)},
        d.slot.outputs[static_cast<size_t>(b.pointwiseGradientOutput)], /*fillsScratch=*/-1,
        /*realOutput=*/b.pointwiseGradientOutput);
    parts.push_back(std::move(part));
  }

  // Part 2 (only with a bias): gradB, the pointwise UPSTREAM_CHANNEL_SUM view
  // of gradO alone -- data/weights are bound only because
  // convolutionGradientScheduleOf's own validation requires them for a
  // non-WEIGHTS gradient without a self-referencing dataGradientOutput; their
  // values are never read by that view's own fold (ConvolutionSchedule.cpp's
  // viewScheduleOf UPSTREAM_CHANNEL_SUM case reads only the upstream side).
  if (b.bias >= 0) {
    ConvolutionContract pointwise = separablePointwiseContract(c, ConvolutionExpansion::CONV_IM2COL_GEMM_BP);
    ConvolutionBindings pb;
    pb.data = 0;
    pb.weights = 1;
    pb.gradient = 2;
    pb.biasGradientOutput = 0;
    RowDispatch part = separableConvolutionPart(
        d, pointwise, pb,
        {separableScratchRole(0, depthShape, depthType), separableRealRole(b.pointwise), separableRealRole(b.gradient)},
        d.slot.outputs[static_cast<size_t>(b.biasGradientOutput)], /*fillsScratch=*/-1,
        /*realOutput=*/b.biasGradientOutput);
    parts.push_back(std::move(part));
  }

  // Part 3: gradIDepth, the pointwise DATA view (upstream = gradO, weights =
  // wP) -- fills scratch 1, its own dataGradientOutput self-referencing its
  // one declared output (no data operand needed: a DATA view's own fold
  // never reads the data side, ConvolutionSchedule.cpp's viewScheduleOf DATA
  // case).
  {
    ConvolutionContract pointwise = separablePointwiseContract(c, ConvolutionExpansion::CONV_IM2COL_GEMM_BP);
    ConvolutionBindings pb;
    pb.data = -1;
    pb.weights = 0;
    pb.gradient = 1;
    pb.dataGradientOutput = 0;
    RowDispatch part = separableConvolutionPart(d, pointwise, pb,
                                                {separableRealRole(b.pointwise), separableRealRole(b.gradient)},
                                                matmulScratchOperand(depthShape, gradType), /*fillsScratch=*/1,
                                                /*realOutput=*/-1);
    parts.push_back(std::move(part));
  }
  scratchElements.push_back(separableElementsOf(depthShape));
  scratchTypes.push_back(gradType);

  // Part 4: gradI, the depthwise DATA view (upstream = scratch 1, weights =
  // wD) -- writes the real dataGradientOutput, self-referencing its own
  // declared output for the same reason part 3 does.
  {
    ConvolutionContract depthwise = separableDepthwiseContract(c, ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM_BP);
    ConvolutionBindings pb;
    pb.data = -1;
    pb.weights = 0;
    pb.gradient = 1;
    pb.dataGradientOutput = 0;
    RowDispatch part = separableConvolutionPart(
        d, depthwise, pb, {separableRealRole(b.weights), separableScratchRole(1, depthShape, gradType)},
        d.slot.outputs[static_cast<size_t>(b.dataGradientOutput)], /*fillsScratch=*/-1,
        /*realOutput=*/b.dataGradientOutput);
    parts.push_back(std::move(part));
  }

  // Part 5: gradWD, the depthwise WEIGHTS view (data = x, upstream = scratch
  // 1) -- writes the real weightGradientOutput.
  {
    ConvolutionContract depthwise = separableDepthwiseContract(c, ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM_BP);
    ConvolutionBindings pb;
    pb.data = 0;
    pb.weights = 1;
    pb.gradient = 2;
    pb.weightGradientOutput = 0;
    RowDispatch part = separableConvolutionPart(
        d, depthwise, pb,
        {separableRealRole(b.data), separableRealRole(b.weights), separableScratchRole(1, depthShape, gradType)},
        d.slot.outputs[static_cast<size_t>(b.weightGradientOutput)], /*fillsScratch=*/-1,
        /*realOutput=*/b.weightGradientOutput);
    parts.push_back(std::move(part));
  }

  result.parts = std::move(parts);
  result.scratchElements = std::move(scratchElements);
  result.scratchTypes = std::move(scratchTypes);
  return result;
}

KernelStages mappedProgramStages(const RowDispatch& d) {
  KernelStages result;
  LongType elements = d.slot.outputs.empty() ? 0 : d.slot.outputs.front().elements();
  result.stages.push_back(KernelStage{-1, -1, elements, 0, {}});
  return result;
}

// ---------------------------------------------------------------------------
// The one registry of lane tables.
// ---------------------------------------------------------------------------

namespace {

struct LaneTableRegistry {
  std::mutex mutex;
  std::vector<RegisteredLaneTables> entries;
};

LaneTableRegistry& laneTableRegistry() {
  static LaneTableRegistry registry;
  return registry;
}

}  // namespace

bool registerErasedLaneTables(const RegisteredLaneTables& entry) {
  if (entry.engine.empty() || entry.accessor == nullptr || entry.admit == nullptr || entry.admitRange == nullptr ||
      entry.exprPrimitive == nullptr ||
      entry.tensorPrimitive == nullptr || entry.matmulContractEmitted == nullptr ||
      entry.reduceFoldsInLibraryOrder == nullptr || entry.suppliesType == nullptr ||
      entry.suppliedToken == nullptr || entry.nativeSupply == nullptr || entry.traits == nullptr ||
      entry.resolveMapping == nullptr)
    THROW_EXCEPTION("registerErasedLaneTables: incomplete lane table registration");
  LaneTableRegistry& registry = laneTableRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  for (const RegisteredLaneTables& existing : registry.entries) {
    if (existing.engine != entry.engine) continue;
    if (existing.accessor != entry.accessor || existing.admit != entry.admit || existing.admitRange != entry.admitRange ||
        existing.exprPrimitive != entry.exprPrimitive || existing.tensorPrimitive != entry.tensorPrimitive ||
        existing.suppliesType != entry.suppliesType || existing.suppliedToken != entry.suppliedToken ||
        existing.traits != entry.traits || existing.resolveMapping != entry.resolveMapping)
      THROW_EXCEPTION("registerErasedLaneTables: conflicting registrations for the same engine");
    return true;
  }
  registry.entries.push_back(entry);
  return true;
}

std::vector<RegisteredLaneTables> registeredLaneTables() {
  LaneTableRegistry& registry = laneTableRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  return registry.entries;
}

bool findLaneTables(const std::string& engine, RegisteredLaneTables& out) {
  LaneTableRegistry& registry = laneTableRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  for (const RegisteredLaneTables& entry : registry.entries) {
    if (entry.engine != engine) continue;
    out = entry;
    return true;
  }
  return false;
}

namespace {
struct EagerLaneHelperRegistry {
  std::mutex mutex;
  std::map<int, std::string> lanes;  // samediff::Engine -> the lane engine its helpers execute
};
EagerLaneHelperRegistry& eagerLaneHelperRegistry() {
  static EagerLaneHelperRegistry registry;
  return registry;
}
}  // namespace

bool registerEagerLaneHelperEngine(samediff::Engine helperEngine, const char* laneEngine) {
  if (laneEngine == nullptr || laneEngine[0] == '\0')
    THROW_EXCEPTION("registerEagerLaneHelperEngine: a helper engine must name the lane it executes");
  EagerLaneHelperRegistry& registry = eagerLaneHelperRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  const auto existing = registry.lanes.find(static_cast<int>(helperEngine));
  if (existing != registry.lanes.end()) {
    if (existing->second != laneEngine)
      THROW_EXCEPTION(("registerEagerLaneHelperEngine: helper engine " + std::to_string(static_cast<int>(helperEngine)) +
                       " already executes lane '" + existing->second + "', not '" + laneEngine + "'")
                          .c_str());
    return true;
  }
  registry.lanes.emplace(static_cast<int>(helperEngine), laneEngine);
  return true;
}

std::string eagerLaneOfHelperEngine(samediff::Engine helperEngine) {
  EagerLaneHelperRegistry& registry = eagerLaneHelperRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  const auto found = registry.lanes.find(static_cast<int>(helperEngine));
  return found == registry.lanes.end() ? std::string() : found->second;
}

// ---------------------------------------------------------------------------
// The SEPARATE registry of checkable-only lane tables (RowDispatch.h
// section 6b). Never consulted by admitOnRegisteredLane / findLaneTables
// above -- a distinct LaneTableRegistry instance, so an engine name
// registered only here can never answer a planner admission query.
// ---------------------------------------------------------------------------

namespace {

LaneTableRegistry& checkableLaneTableRegistry() {
  static LaneTableRegistry registry;
  return registry;
}

}  // namespace

bool registerCheckableLaneTableEntry(const RegisteredLaneTables& entry) {
  if (entry.engine.empty() || entry.accessor == nullptr || entry.admit == nullptr || entry.admitRange == nullptr ||
      entry.exprPrimitive == nullptr ||
      entry.tensorPrimitive == nullptr || entry.matmulContractEmitted == nullptr ||
      entry.reduceFoldsInLibraryOrder == nullptr || entry.suppliesType == nullptr ||
      entry.suppliedToken == nullptr || entry.nativeSupply == nullptr || entry.traits == nullptr ||
      entry.resolveMapping == nullptr)
    THROW_EXCEPTION("registerCheckableLaneTableEntry: incomplete lane table registration");
  LaneTableRegistry& registry = checkableLaneTableRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  for (const RegisteredLaneTables& existing : registry.entries) {
    if (existing.engine != entry.engine) continue;
    if (existing.accessor != entry.accessor || existing.admit != entry.admit || existing.admitRange != entry.admitRange ||
        existing.exprPrimitive != entry.exprPrimitive || existing.tensorPrimitive != entry.tensorPrimitive ||
        existing.suppliesType != entry.suppliesType || existing.suppliedToken != entry.suppliedToken ||
        existing.traits != entry.traits || existing.resolveMapping != entry.resolveMapping)
      THROW_EXCEPTION("registerCheckableLaneTableEntry: conflicting registrations for the same engine");
    return true;
  }
  registry.entries.push_back(entry);
  return true;
}

std::vector<RegisteredLaneTables> checkableLaneTables() {
  LaneTableRegistry& registry = checkableLaneTableRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  return registry.entries;
}

namespace {
struct RouteVerdictTextFallbacks {
  std::mutex mutex;
  // (lane, supplied primitive, cause) -> the first admission text seen.
  std::map<std::string, std::string> entries;
};
RouteVerdictTextFallbacks& routeVerdictTextFallbackStore() {
  static RouteVerdictTextFallbacks store;
  return store;
}
}  // namespace

void recordRouteVerdictTextFallback(const char* lane, const std::string& decided, const RouteVerdict& admission) {
  const std::string key = std::string(lane == nullptr ? "" : lane) + ": " + decided + " [" +
                          routeCauseName(admission.cause()) + "]";
  RouteVerdictTextFallbacks& store = routeVerdictTextFallbackStore();
  std::lock_guard<std::mutex> lock(store.mutex);
  store.entries.emplace(key, admission.text());
}

std::vector<std::string> routeVerdictTextFallbacks() {
  RouteVerdictTextFallbacks& store = routeVerdictTextFallbackStore();
  std::lock_guard<std::mutex> lock(store.mutex);
  std::vector<std::string> out;
  out.reserve(store.entries.size());
  for (const auto& entry : store.entries) out.push_back(entry.first + " " + entry.second);
  return out;
}

namespace {

constexpr size_t kMaxRegisteredLaneAdmitCacheEntries = 4096;
constexpr size_t kMaxRegisteredLaneAdmitCacheBytes = 8 * 1024 * 1024;
constexpr size_t kMaxInlineRegisteredLaneAdmitKeyBytes = 1024;
constexpr size_t kMaxThreadLocalRangeKeyCapacity = 1024 * 1024;

struct RegisteredLaneAdmitCache {
  std::mutex mutex;
  uint64_t oracleStamp = 0;
  size_t totalKeyBytes = 0;
  std::unordered_map<std::string, RouteVerdict> entries;
};

const std::string& makeBoundedRegisteredLaneCacheKey(const std::string& rawKey, std::string& digestBuf) {
  if (rawKey.size() <= kMaxInlineRegisteredLaneAdmitKeyBytes) {
    return rawKey;
  }
  digestBuf.clear();
  digestBuf.reserve(88);
  digestBuf.push_back('\x01');
  digestBuf.append("S256:", 5);
  digestBuf.append(sd::sha256Hex(rawKey.data(), rawKey.size()));
  digestBuf.push_back(':');
  char lenBuf[24];
  const int lenN = std::snprintf(lenBuf, sizeof(lenBuf), "%zu", rawKey.size());
  if (lenN > 0) digestBuf.append(lenBuf, static_cast<size_t>(lenN));
  return digestBuf;
}

RegisteredLaneAdmitCache& registeredLaneAdmitCache() {
  static auto* cache = new RegisteredLaneAdmitCache();
  return *cache;
}

RegisteredLaneAdmitCache& registeredLaneRangeAdmitCache() {
  static auto* cache = new RegisteredLaneAdmitCache();
  return *cache;
}

RegisteredLaneAdmitCache& admitDispatchTablesCache() {
  static auto* cache = new RegisteredLaneAdmitCache();
  return *cache;
}

struct AdmitKeyWriter {
  std::string& out;
  char buf[4096];
  size_t pos = 0;

  explicit AdmitKeyWriter(std::string& target) : out(target) { out.clear(); }

  void flush() {
    if (pos > 0) {
      out.append(buf, pos);
      pos = 0;
    }
  }

  void appendBytes(const void* ptr, size_t n) {
    if (n == 0) return;
    if (pos + n <= sizeof(buf)) {
      std::memcpy(buf + pos, ptr, n);
      pos += n;
      return;
    }
    flush();
    if (n <= sizeof(buf)) {
      std::memcpy(buf, ptr, n);
      pos = n;
    } else {
      out.append(static_cast<const char*>(ptr), n);
    }
  }

  template <typename T>
  void appendPod(const T& v) {
    appendBytes(&v, sizeof(T));
  }

  void appendDouble(double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    appendPod(bits);
  }

  void appendStr(const std::string& str) {
    const size_t n = str.size();
    appendPod(n);
    if (n > 0) appendBytes(str.data(), n);
  }
};

template <typename InternId>
bool appendRegisteredLaneMemberKey(const RowDispatch& d, InternId&& internId, AdmitKeyWriter& w) {
  const SlotDescriptor& sl = d.slot;
  if (sl.opName == "fused_elementwise_chain" || d.compaction.kind != KernelSpec::CompactionKind::NONE) {
    return false;
  }
  auto appendBytes = [&](const void* ptr, size_t n) { w.appendBytes(ptr, n); };
  auto appendPod = [&](const auto& v) { w.appendPod(v); };
  auto appendDouble = [&](double v) { w.appendDouble(v); };
  auto appendStr = [&](const std::string& str) { w.appendStr(str); };
  auto appendOperand = [&](const SlotOperand& op) -> bool {
    const int cid = internId(op.id);
    if (cid < 0) return false;
    appendPod(cid);
    appendPod(op.role);
    appendPod(op.inputRole);
    appendPod(op.type);
    appendPod(op.liveType);
    appendPod(op.order);
    appendPod(op.quantFormat);
    appendPod(op.flaggedEmpty);
    const size_t nShape = op.shape.size();
    appendPod(nShape);
    if (nShape > 0) appendBytes(op.shape.data(), nShape * sizeof(LongType));
    const size_t nStrides = op.strides.size();
    appendPod(nStrides);
    if (nStrides > 0) appendBytes(op.strides.data(), nStrides * sizeof(LongType));
    appendPod(op.valuesKnown);
    appendPod(op.valuesKeyed);
    appendPod(op.valuesPending);
    const size_t nVals = op.values.size();
    appendPod(nVals);
    for (double v : op.values) appendDouble(v);
    appendPod(op.keyedRangeKnown);
    if (op.keyedRangeKnown) {
      appendDouble(op.keyedMin);
      appendDouble(op.keyedMax);
    }
    return true;
  };
  appendPod(d.row);
  appendPod(d.programSpec);
  appendPod(d.kind);
  appendPod(d.compute);
  appendPod(d.storage);
  appendPod(d.randomDrawCount);
  const size_t nRs = d.runtimeState.size();
  appendPod(nRs);
  for (const SlotOperand& st : d.runtimeState) {
    appendPod(st.role);
    appendPod(st.type);
    const size_t nStShape = st.shape.size();
    appendPod(nStShape);
    if (nStShape > 0) appendBytes(st.shape.data(), nStShape * sizeof(LongType));
    const size_t nStStrides = st.strides.size();
    appendPod(nStStrides);
    if (nStStrides > 0) appendBytes(st.strides.data(), nStStrides * sizeof(LongType));
  }
  const size_t nRsc = d.runtimeStateContents.size();
  appendPod(nRsc);
  for (const auto& rsc : d.runtimeStateContents) {
    const int32_t tag = static_cast<int32_t>(rsc);
    appendPod(tag);
  }
  appendPod(d.mapReadsShapeTableExtents);
  const size_t nStIArgs = d.shapeTableIArgs.size();
  appendPod(nStIArgs);
  if (nStIArgs > 0) appendBytes(d.shapeTableIArgs.data(), nStIArgs * sizeof(int));
  const size_t nIntSrc = d.integralScalarSources.size();
  appendPod(nIntSrc);
  for (const auto& src : d.integralScalarSources) {
    appendPod(src.op);
    appendPod(src.ordinal);
    appendPod(src.selector);
    appendPod(src.hasDefault);
    appendPod(src.defaultValue);
    appendPod(src.valueOnly);
    appendPod(src.part);
  }
  appendPod(sl.opHash);
  appendPod(sl.legacyFamily);
  appendPod(sl.legacyOpNum);
  appendPod(sl.opTraits);
  appendStr(sl.opName);
  appendPod(sl.flags.isCustomOp);
  appendPod(sl.flags.inPlaceFused);
  appendPod(sl.flags.inPlaceFusedInputIdx);
  appendPod(sl.flags.ltEpilogueType);
  appendPod(sl.flags.ltEpilogueMember);
  appendPod(sl.flags.priorOutputInputs);
  appendPod(sl.flags.structuralIArgCount);
  const size_t nOpt = sl.optionalOutputs.size();
  appendPod(nOpt);
  if (nOpt > 0) appendBytes(sl.optionalOutputs.data(), nOpt);
  const size_t nSame = sl.sameInputViews.size();
  appendPod(nSame);
  for (const auto& p : sl.sameInputViews) {
    appendPod(p.first);
    appendPod(p.second);
  }
  const size_t nI = sl.iArgs.size();
  appendPod(nI);
  if (nI > 0) appendBytes(sl.iArgs.data(), nI * sizeof(LongType));
  const size_t nT = sl.tArgs.size();
  appendPod(nT);
  for (double tv : sl.tArgs) appendDouble(tv);
  const size_t nB = sl.bArgs.size();
  appendPod(nB);
  if (nB > 0) appendBytes(sl.bArgs.data(), nB);
  const size_t nD = sl.dArgs.size();
  appendPod(nD);
  if (nD > 0) appendBytes(sl.dArgs.data(), nD * sizeof(DataType));
  const size_t nS = sl.sArgs.size();
  appendPod(nS);
  for (const std::string& sv : sl.sArgs) appendStr(sv);
  const size_t nIn = sl.inputs.size();
  appendPod(nIn);
  for (const SlotOperand& inOp : sl.inputs)
    if (!appendOperand(inOp)) return false;
  appendStr(sl.rejection);
  appendPod(sl.compilation.runtimeCompilationAllowed);
  appendStr(sl.compilation.runtimeArtifactDirectory);
  appendStr(sl.compilation.artifactOutputDirectory);
  const size_t nOut = sl.outputs.size();
  appendPod(nOut);
  for (const SlotOperand& outOp : sl.outputs)
    if (!appendOperand(outOp)) return false;
  return true;
}

bool buildAdmitMemberKey(const void* tablesKey, const RowDispatch& d, std::string& keyOut) {
  AdmitKeyWriter w(keyOut);
  w.appendPod(tablesKey);
  const DeviceProfile* active = activeAdmissionDevice();
  w.appendStr((active != nullptr ? *active : d.slot.device).profileKey());
  LongType seenIds[32];
  int numSeen = 0;
  auto internId = [&](LongType id) -> int {
    for (int i = 0; i < numSeen; ++i)
      if (seenIds[i] == id) return i;
    if (numSeen >= 32) return -1;
    seenIds[numSeen] = id;
    return numSeen++;
  };
  if (!appendRegisteredLaneMemberKey(d, internId, w)) return false;
  w.flush();
  return true;
}

bool buildRegisteredLaneAdmitKey(const RegisteredLaneTables& entry, const RowDispatch& d, std::string& keyOut) {
  return buildAdmitMemberKey(reinterpret_cast<const void*>(entry.accessor), d, keyOut);
}

bool buildRegisteredLaneRangeAdmitKey(const RegisteredLaneTables& entry, const std::vector<RowDispatch>& members,
                                      const std::vector<LongType>& segmentOutputs, std::string& keyOut,
                                      std::unordered_map<LongType, int>& seenOverflow) {
  if (members.empty()) return false;
  for (const RowDispatch& m : members) {
    if (!m.slot.compilation.artifactOutputDirectory.empty()) return false;
  }
  AdmitKeyWriter w(keyOut);
  w.appendPod(entry.accessor);
  const DeviceProfile* active = activeAdmissionDevice();
  if (active != nullptr) {
    const uint8_t hasActive = 1;
    w.appendPod(hasActive);
    w.appendStr(active->profileKey());
  } else {
    const uint8_t hasActive = 0;
    w.appendPod(hasActive);
  }
  const size_t nMembers = members.size();
  w.appendPod(nMembers);
  LongType seenIds[64];
  int numSeen = 0;
  bool overflowActive = false;
  auto internId = [&](LongType id) -> int {
    if (!overflowActive) {
      for (int i = 0; i < numSeen; ++i)
        if (seenIds[i] == id) return i;
      if (numSeen < 64) {
        seenIds[numSeen] = id;
        return numSeen++;
      }
      seenOverflow.clear();
      for (int i = 0; i < numSeen; ++i) seenOverflow.emplace(seenIds[i], i);
      overflowActive = true;
    }
    auto [it, inserted] = seenOverflow.emplace(id, numSeen);
    if (inserted) return numSeen++;
    return it->second;
  };
  for (const RowDispatch& m : members) {
    if (active == nullptr) w.appendStr(m.slot.device.profileKey());
    if (!appendRegisteredLaneMemberKey(m, internId, w)) return false;
  }
  // planDispatchRange() only queries whether a member's own output id appears in
  // segmentOutputs (RowDispatchRange.cpp); unrelated downstream ids do not affect
  // the range plan or admission verdict, so key only on each member output's
  // published bit so identical layer patterns share one range-admit cache entry.
  size_t totalMemberOutputs = 0;
  for (const RowDispatch& m : members) totalMemberOutputs += m.slot.outputs.size();
  w.appendPod(totalMemberOutputs);
  if (segmentOutputs.empty()) {
    const uint8_t zero = 0;
    for (size_t k = 0; k < totalMemberOutputs; ++k) w.appendPod(zero);
  } else if (totalMemberOutputs * segmentOutputs.size() <= 1024) {
    for (const RowDispatch& m : members) {
      for (const SlotOperand& out : m.slot.outputs) {
        const uint8_t pub =
            (std::find(segmentOutputs.begin(), segmentOutputs.end(), out.id) != segmentOutputs.end()) ? 1 : 0;
        w.appendPod(pub);
      }
    }
  } else {
    std::vector<LongType> sortedSegOut(segmentOutputs.begin(), segmentOutputs.end());
    std::sort(sortedSegOut.begin(), sortedSegOut.end());
    for (const RowDispatch& m : members) {
      for (const SlotOperand& out : m.slot.outputs) {
        const uint8_t pub = std::binary_search(sortedSegOut.begin(), sortedSegOut.end(), out.id) ? 1 : 0;
        w.appendPod(pub);
      }
    }
  }
  w.flush();
  return true;
}

RouteVerdict admitRangeCached(const RegisteredLaneTables& entry, const std::vector<RowDispatch>& members,
                              const std::vector<LongType>& segmentOutputs) {
  if (probeDepth() != 0 || kernelSpecCensusAbsorbsDefect() || boundEmissionOracleTape() != nullptr) {
    return entry.admitRange(entry, members, segmentOutputs);
  }
  RowDispatchTls& tls = rowDispatchTls();
  if (!buildRegisteredLaneRangeAdmitKey(entry, members, segmentOutputs, tls.rangeKeyBuf, tls.seenOverflow)) {
    if (tls.rangeKeyBuf.capacity() > kMaxThreadLocalRangeKeyCapacity) std::string().swap(tls.rangeKeyBuf);
    return entry.admitRange(entry, members, segmentOutputs);
  }
  const std::string& cacheKey = makeBoundedRegisteredLaneCacheKey(tls.rangeKeyBuf, tls.boundedRangeKeyBuf);
  if (tls.rangeKeyBuf.capacity() > kMaxThreadLocalRangeKeyCapacity) {
    // Release multi-MB raw serialization scratch after hashing into the compact 80-byte key.
    if (&cacheKey == &tls.boundedRangeKeyBuf) {
      std::string().swap(tls.rangeKeyBuf);
    }
  }
  const uint64_t stamp = emissionOracleStamp();
  auto& cache = registeredLaneRangeAdmitCache();
  {
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.oracleStamp != stamp) {
      cache.entries.clear();
      cache.totalKeyBytes = 0;
      cache.oracleStamp = stamp;
    } else {
      auto it = cache.entries.find(cacheKey);
      if (it != cache.entries.end()) return it->second;
    }
  }
  RouteVerdict verdict = entry.admitRange(entry, members, segmentOutputs);
  if (verdict.cause() != RouteCause::EMISSION_DEFECT) {
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.oracleStamp == stamp) {
      if (cache.entries.size() >= kMaxRegisteredLaneAdmitCacheEntries ||
          cache.totalKeyBytes + cacheKey.size() > kMaxRegisteredLaneAdmitCacheBytes) {
        cache.entries.clear();
        cache.totalKeyBytes = 0;
      }
      if (cacheKey.size() <= kMaxRegisteredLaneAdmitCacheBytes) {
        if (cache.entries.emplace(cacheKey, verdict).second) {
          cache.totalKeyBytes += cacheKey.size();
        }
      }
    }
  }
  return verdict;
}

RouteVerdict admitEntryCached(const RegisteredLaneTables& entry, const RowDispatch& dispatch) {
  if (probeDepth() != 0 || kernelSpecCensusAbsorbsDefect() || boundEmissionOracleTape() != nullptr ||
      !dispatch.slot.compilation.artifactOutputDirectory.empty()) {
    return entry.admit(entry, dispatch);
  }
  RowDispatchTls& tls = rowDispatchTls();
  if (!buildRegisteredLaneAdmitKey(entry, dispatch, tls.keyBuf)) {
    return entry.admit(entry, dispatch);
  }
  const std::string& cacheKey = makeBoundedRegisteredLaneCacheKey(tls.keyBuf, tls.boundedKeyBuf);
  const uint64_t stamp = emissionOracleStamp();
  auto& cache = registeredLaneAdmitCache();
  {
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.oracleStamp != stamp) {
      cache.entries.clear();
      cache.totalKeyBytes = 0;
      cache.oracleStamp = stamp;
    } else {
      auto it = cache.entries.find(cacheKey);
      if (it != cache.entries.end()) return it->second;
    }
  }
  RouteVerdict verdict = entry.admit(entry, dispatch);
  if (verdict.cause() != RouteCause::EMISSION_DEFECT) {
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.oracleStamp == stamp) {
      if (cache.entries.size() >= kMaxRegisteredLaneAdmitCacheEntries ||
          cache.totalKeyBytes + cacheKey.size() > kMaxRegisteredLaneAdmitCacheBytes) {
        cache.entries.clear();
        cache.totalKeyBytes = 0;
      }
      if (cacheKey.size() <= kMaxRegisteredLaneAdmitCacheBytes) {
        if (cache.entries.emplace(cacheKey, verdict).second) {
          cache.totalKeyBytes += cacheKey.size();
        }
      }
    }
  }
  return verdict;
}

}  // namespace

RouteVerdict admitOnRegisteredLane(const std::string& engine, const RowDispatch& dispatch) {
  if (!dispatch.hasProgram())
    return RouteVerdict::decline(RouteCause::NO_PROGRAM, dispatch.nativeReason.empty()
                                                             ? std::string("the row has no primitive program")
                                                             : dispatch.nativeReason);
  RegisteredLaneTables entry;
  if (!findLaneTables(engine, entry)) return "lane " + engine + " registered no KernelLane tables";
  return admitEntryCached(entry, dispatch);
}

bool resolveMappedCallOnRegisteredLane(const std::string& engine, const RowDispatch& dispatch,
                                       ResolvedProgramCall& call, std::string& rejection) {
  call = {};
  RegisteredLaneTables entry;
  if (!findLaneTables(engine, entry)) { rejection = "lane " + engine + " registered no KernelLane tables"; return false; }
  return entry.resolveMapping(entry.accessor, dispatch, call, rejection);
}

RouteVerdict nativeRegionAdmission(const RowDispatch& dispatch, const RouteVerdict& admission, const std::string& supplied,
                                   bool laneHasRegions, const char* laneName, bool* nativeRegion) {
  if (nativeRegion != nullptr) *nativeRegion = false;
  if (admission.empty() || !dispatch.hasProgram() || !laneHasRegions || supplied.empty()) return admission;
  // The supply stands and the device cannot host the region it needs: a
  // device decline that keeps the supplied primitive it was about.
  if (!dispatch.slot.device.hostsNativeRegions())
    return RouteVerdict::decline(RouteCause::DEVICE_LIMIT, admission.primitive(),
                                 admission.text() + "; device " + dispatch.slot.device.deviceId +
                                     " does not compute on host memory, so it cannot run a native slot region");
  // The lane's own decline is replaced by an admitted native region here, so a
  // range of only such members is later refused as "every member is a native
  // region" with the decline that made each one native no longer visible.
  DSP_DIAG(SEGMENT, "native region: lane=%s op=%s compute=%s supplied=%s: %s", laneName == nullptr ? "-" : laneName,
           dispatch.slot.opName.c_str(), DataTypeUtils::asString(dispatch.compute).c_str(), supplied.c_str(),
           admission.text().c_str());
  if (nativeRegion != nullptr) *nativeRegion = true;
  return RouteVerdict::admit();
}

RouteVerdict admitMemberOnLane(const RegisteredLaneTables& entry, const RowDispatch& dispatch, bool* nativeRegion,
                               std::string* supplied) {
  if (nativeRegion != nullptr) *nativeRegion = false;
  if (supplied != nullptr) supplied->clear();
  if (!dispatch.hasProgram())
    return RouteVerdict::decline(RouteCause::NO_PROGRAM, dispatch.nativeReason.empty()
                                                             ? std::string("the row has no primitive program")
                                                             : dispatch.nativeReason);
  const RouteVerdict admission = admitEntryCached(entry, dispatch);
  const std::string supply = admission.empty() ? std::string() : entry.nativeSupply(entry.accessor, dispatch, admission);
  bool region = false;
  const RouteVerdict why = nativeRegionAdmission(dispatch, admission, supply,
                                                 entry.traits(entry.accessor).nativeRegions != nullptr,
                                                 entry.engine.c_str(), &region);
  if (nativeRegion != nullptr) *nativeRegion = region;
  if (region && supplied != nullptr) *supplied = supply;
  return why;
}

RouteVerdict admitMemberOnRegisteredLane(const std::string& engine, const RowDispatch& dispatch,
                                         bool* nativeRegion) {
  if (nativeRegion != nullptr) *nativeRegion = false;
  if (!dispatch.hasProgram()) return admitOnRegisteredLane(engine, dispatch);
  RegisteredLaneTables entry;
  if (!findLaneTables(engine, entry)) return "lane " + engine + " registered no KernelLane tables";
  return admitMemberOnLane(entry, dispatch, nativeRegion);
}

RouteVerdict admitRangeOnRegisteredLane(const std::string& engine, const std::vector<RowDispatch>& members,
                                        const std::vector<LongType>& segmentOutputs) {
  if (members.empty()) return "the range has no member";
  // admitDispatchRange admits a one-member range too, native-region members
  // included.
  RegisteredLaneTables entry;
  if (!findLaneTables(engine, entry)) return "lane " + engine + " registered no KernelLane tables";
  return admitRangeCached(entry, members, segmentOutputs);
}

bool lookupAdmitDispatchCache(const void* tablesKey, const RowDispatch& dispatch, RouteVerdict* out,
                              std::string& keyBuf, uint64_t& stampOut, bool* cacheableOut) {
  if (cacheableOut != nullptr) *cacheableOut = false;
  if (tablesKey == nullptr || out == nullptr || probeDepth() != 0 || kernelSpecCensusAbsorbsDefect() ||
      boundEmissionOracleTape() != nullptr || !dispatch.slot.compilation.artifactOutputDirectory.empty()) {
    return false;
  }
  if (!buildAdmitMemberKey(tablesKey, dispatch, keyBuf)) {
    return false;
  }
  if (keyBuf.size() > kMaxInlineRegisteredLaneAdmitKeyBytes) {
    const std::string& bounded = makeBoundedRegisteredLaneCacheKey(keyBuf, rowDispatchTls().digestBuf);
    keyBuf = bounded;
  }
  stampOut = emissionOracleStamp();
  if (cacheableOut != nullptr) *cacheableOut = true;
  auto& cache = admitDispatchTablesCache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  if (cache.oracleStamp != stampOut) {
    cache.entries.clear();
    cache.totalKeyBytes = 0;
    cache.oracleStamp = stampOut;
    return false;
  }
  auto it = cache.entries.find(keyBuf);
  if (it == cache.entries.end()) return false;
  *out = it->second;
  return true;
}

void storeAdmitDispatchCache(const std::string& keyBuf, uint64_t stamp, const RouteVerdict& verdict) {
  if (verdict.cause() == RouteCause::EMISSION_DEFECT || keyBuf.empty()) return;
  auto& cache = admitDispatchTablesCache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  if (cache.oracleStamp != stamp) return;
  if (cache.entries.size() >= kMaxRegisteredLaneAdmitCacheEntries ||
      cache.totalKeyBytes + keyBuf.size() > kMaxRegisteredLaneAdmitCacheBytes) {
    cache.entries.clear();
    cache.totalKeyBytes = 0;
  }
  if (keyBuf.size() <= kMaxRegisteredLaneAdmitCacheBytes) {
    if (cache.entries.emplace(keyBuf, verdict).second) {
      cache.totalKeyBytes += keyBuf.size();
    }
  }
}

namespace {
bool roundsToStorage(const ExprGraph& graph) {
  for (const ExprNode& node : graph.nodes())
    if (node.op == ExprOp::STORAGE_ROUND) return true;
  return false;
}

// The matmulParts entry (if any) that writes `output` directly, decided the same kind-agnostic way
// RowDispatchSelect.cpp's describeRowGraph pass 2 assigns it (MatmulAddressing::outputScratch /
// outputIndex, RowDispatch.h): outputScratch >= 0 means the part's GEMM result feeds a scratch
// ordinal instead (rebaseStagedGemmPart's own doc comment), never a real output; otherwise
// outputIndex names the real `slot.outputs` index when a staged row's part count differs from its
// real output count, or the part's own position when it does not -- every matmulBackwardPair/
// matmulComposedReducePair/operand-list part today (RowDispatch.h's MatmulAddressing::outputIndex
// doc comment). Restricted to a plain-GEMM part (part.kind == MATMUL): a REDUCE-family or row-call
// staged part names its real output through the same outputIndex (describeRowGraph pass 2), but the
// one-rounding proof the caller asks for is a GEMM's own direct store, so neither is proven here --
// both fall through to the caller's conservative "not proven" answer.
const RowDispatch* matmulPartWritingOutput(const RowDispatch& dispatch, size_t output) {
  for (size_t p = 0; p < dispatch.matmulParts.size(); ++p) {
    const RowDispatch& part = dispatch.matmulParts[p];
    if (part.kind != RowProgramKind::MATMUL) continue;
    const MatmulAddressing& addressing = part.matmulAddressing;
    if (addressing.outputScratch >= 0) continue;
    const int real = addressing.outputIndex >= 0 ? addressing.outputIndex : static_cast<int>(p);
    if (real == static_cast<int>(output)) return &part;
  }
  return nullptr;
}
}  // namespace

std::string roundedOutputRejection(const RowDispatch& dispatch, size_t output, DataType wide) {
  if (output >= dispatch.slot.outputs.size()) return "the dispatch has no output " + std::to_string(output);
  const DataType storage = dispatch.slot.outputs[output].type;
  if (!DataTypeUtils::isR(wide) || DataTypeUtils::sizeOf(wide) <= DataTypeUtils::sizeOf(storage))
    return DataTypeUtils::asString(wide) + " is not a wider floating type than " + DataTypeUtils::asString(storage);

  // A staged contraction program (matmul_bp; lora/loha's GEMM parts) never describes itself through
  // matmul/matmulProgram/dispatch.compute -- those carry why they do not describe the slot, and the
  // parent's own `compute` is only ever bindTypes-copied from matmulParts[0] for bookkeeping
  // (describeMatmulBackward and its describeRowGraph siblings), not necessarily this output's own.
  // Recurse into the part that actually writes `output` and judge ITS fields instead of the
  // parent's.
  if (stagesAsMatmul(dispatch.kind) && !dispatch.matmulParts.empty()) {
    const RowDispatch* part = matmulPartWritingOutput(dispatch, output);
    if (part == nullptr)
      return "output " + std::to_string(output) +
             " is not a single plain-GEMM part's own direct store, so its one rounding is not proven here";
    return roundedOutputRejection(*part, 0, wide);
  }

  // Only a contraction's emission holds the wide value (operandStorageRejection asks this of a
  // MATMUL dispatch alone); every other program kind narrows to its storage inside the island.
  if (dispatch.kind != RowProgramKind::MATMUL) return "only a contraction's output is held wide";

  if (dispatch.compute != wide)
    return "its computation type " + DataTypeUtils::asString(dispatch.compute) + " is not " +
           DataTypeUtils::asString(wide);

  // From here dispatch.compute == wide and matmulParts is empty (handled above): a single
  // contraction's product, passes and epilogue all round in the accumulator, so its one storage
  // rounding is the output store, unless a STORAGE_ROUND node rounds an intermediate to storage
  // first.
  const MatmulProgram& program = dispatch.matmulProgram;
  if (roundsToStorage(program.leftPrologue) || roundsToStorage(program.epilogue))
    return "the contraction rounds an intermediate to storage before its store";
  return "";
}

StridedSpan stridedSpanOf(const SlotOperand& operand) { return stridedSpanOf(operand.shape, operand.strides); }

// ADR-0141 "One strided element address": the zero-stride-output refusal
// dispatchSlot / dispatchRowGraph ask once per slot (RowDispatchSelect.cpp).
std::string broadcastOutputRejection(const RowDispatch& dispatch) {
  for (size_t k = 0; k < dispatch.slot.outputs.size(); ++k) {
    const SlotOperand& output = dispatch.slot.outputs[k];
    // An output with a zero extent holds no element, so nothing is written and nothing races;
    // libnd4j stores every stride of an empty array as zero (ShapeBuilders::emptyShapeInfo).
    if (std::find(output.shape.begin(), output.shape.end(), LongType(0)) != output.shape.end()) continue;
    const size_t rank = std::min(output.shape.size(), output.strides.size());
    for (size_t d = 0; d < rank; ++d) {
      if (output.shape[d] > 1 && output.strides[d] == 0)
        return "output " + std::to_string(k) + " has a zero stride on axis " + std::to_string(d) +
               " of shape " + std::to_string(output.shape[d]) +
               " (a broadcast output view: concurrent writes to the one element it collapses onto race)";
    }
  }
  return "";
}

// ── central region vocabulary (RowDispatch.h) ───────────────────────────────

ProgramApiMapping windowRegionMapping(const char* api, const WindowRegionTuple& tuple) {
  // ADR-0155 Section 1: storage/compute replace the old FLOAT32-only literal.
  // Every call site this file's existing callers used before this change
  // default-constructs both to FLOAT32, so `storageL`/`computeL` reproduce
  // the exact prior constants for them.
  const LongType storageL = static_cast<LongType>(tuple.storage);
  const LongType computeL = static_cast<LongType>(tuple.compute);
  const LongType unknown = static_cast<LongType>(DataType::UNKNOWN);
  const LongType plain = static_cast<LongType>(QuantFormat::NONE);
  ProgramApiMapping mapping;
  mapping.semantic = tuple.pool ? "POOL/1" : "CONVOLUTION/1";
  mapping.route = ProgramRoute::TRANSLATE;
  mapping.api = api;
  mapping.entry = tuple.entry;
  mapping.revision = 1;
  for (int i = 0; i < tuple.inputs; ++i) mapping.operands.push_back(i);
  for (int k = 0; k < tuple.outputs; ++k) mapping.results.push_back(k);
  // A pool tuple does not state its compute type: it follows from `storage` (pooling ADR 0181 rule 2), so no
  // registrant can disagree with the central rule. The dispatch binds the region's compute type with bindTypes (a
  // program never computes in HALF/BFLOAT16, so narrow floats bind FLOAT32), which is the set a pool tuple matches.
  // The region's compute_type attribute is the window's arithmetic type (PoolingProgram::accumulateType): AccT for
  // every backward and every average, the storage type for a max forward (a max fold rounds nothing, and a widening
  // cast would canonicalize a NaN's bits).
  const DataType poolMatched = floatAccumulatorOf(tuple.storage, FloatAccumulatorPolicy::WIDEN_HALF_BF16);
  const DataType poolStated = (tuple.backward || tuple.average) ? DataTypeUtils::accumulatorType(tuple.storage)
                                                                  : tuple.storage;
  const LongType statedComputeL = tuple.pool ? static_cast<LongType>(poolStated) : computeL;
  mapping.computeTypes = {tuple.pool ? poolMatched : tuple.compute};
  // Both the bound type and the storage type itself are matched, so a pool region resolves whichever of the two a
  // dispatch binds (they differ only for HALF/BFLOAT16).
  if (tuple.pool && poolMatched != tuple.storage) mapping.computeTypes.push_back(tuple.storage);
  mapping.storageTypes = {tuple.storage};
  // `types` is the contract's {input, weight, accumulator, output}: a pool has
  // no weights and no accumulator type (UNKNOWN); a convolution accumulates in
  // `tuple.compute`, which is also the region's compute_type (POOL/1 states its
  // own window compute type; every other family gets the dispatch's from the
  // projection's common tail).
  const auto orStorage = [&](DataType type) {
    return static_cast<LongType>(type == DataType::UNKNOWN ? tuple.storage : type);
  };
  const auto slotStorage = [&](const std::vector<DataType>& storages, int slot) {
    return slot < static_cast<int>(storages.size()) ? orStorage(storages[static_cast<size_t>(slot)]) : storageL;
  };
  mapping.constraints = {ints("expansion", {static_cast<LongType>(tuple.expansion)}),
                         ints("types", {orStorage(tuple.inputType), tuple.pool ? unknown : orStorage(tuple.weightType),
                                        tuple.pool ? unknown : computeL, orStorage(tuple.outputType)}),
                         ints("history", {0, unknown}),
                         ints("activation", {0}),
                         ints("compute_type", {statedComputeL}),
                         ints("storage_type", {storageL})};
  // Only the causal temporal convolution authors an epilogue (excluded by
  // history/activation above); pin the empty graph so an authored epilogue can
  // never reach an API that ignores it. Still projected for decodeWindowRegion.
  mapping.constraints.push_back(text("epilogue", graphKey(ExprGraph())));
  // "expansion" is already a hard constraint above (every vendor entry pins
  // the one composition it implements); it is ALSO listed here so
  // decodeWindowRegion can read the matched value back out, the same way
  // `unit_dilation` below is both a constraint and a pass-through.
  std::vector<std::string> projected = {"expansion",      "kernel",        "strides",        "pads_begin", "pads_end",
                                        "padding_mode",  "spatial_input",  "spatial_output",
                                        "data_layout",   "weight_layout",  "roles",
                                        "extended_roles", "channels",      "epilogue",   "scalars"};
  if (tuple.pool) {
    mapping.constraints.push_back(ints("pool", {tuple.average ? 1 : 0, tuple.backward ? 1 : 0, tuple.includePad, 1}));
    mapping.constraints.push_back(text("association", kWindowPoolAssociationPolicy));
    if (tuple.maxPolicy == nullptr) THROW_EXCEPTION("windowRegionMapping: a pool tuple names no max_policy");
    mapping.constraints.push_back(text("max_policy", tuple.maxPolicy));
    mapping.constraints.push_back(text("gradient", kWindowGradientPolicy));
    projected.push_back("max_seed");
  } else {
    mapping.constraints.push_back(text("association", kConvolutionAssociationPolicy));
    mapping.constraints.push_back(text("rounding", kConvolutionRoundingPolicy));
    mapping.constraints.push_back(text("padding_value", kConvolutionPaddingValuePolicy));
  }
  // A fixed-rank tuple also pins the rank and unit dilations (the exact
  // all-1 `dilations` vector, unchanged from before this field existed); the
  // translator reads both either way, so they are always projected too. A
  // rank-0 tuple that is STILL unit-dilation-only (`tuple.dilation ==
  // WindowDilation::UNIT` -- a vendor pooling/deconv/depthwise primitive with
  // no dilation attribute of its own, or one proven correct only for unit
  // dilation) pins the SAME fact through the rank-independent `unit_dilation`
  // attribute instead: a rank-0 tuple projects `spatial_rank` rather than
  // pinning it, so it has no fixed-length `dilations` vector to constrain
  // against the way a fixed-rank tuple does. `unit_dilation` is a derived
  // attribute (dispatchProgramMetadata's window branch: all of the row's real
  // dilation values == 1), never re-derived here, so both branches below
  // constrain against the identical bit a rank-0 UNIT tuple and a rank>0
  // tuple are each, by construction, guaranteed to satisfy.
  const bool unitDilation = tuple.rank > 0 || tuple.dilation == WindowDilation::UNIT;
  if (tuple.rank > 0) {
    mapping.constraints.push_back(ints("spatial_rank", {tuple.rank}));
    mapping.constraints.push_back(ints("dilations", std::vector<LongType>(static_cast<size_t>(tuple.rank), 1)));
  }
  if (unitDilation) mapping.constraints.push_back(ints("unit_dilation", {1}));
  projected.push_back("spatial_rank");
  projected.push_back("dilations");
  projected.push_back("unit_dilation");
  for (int i = 0; i < tuple.inputs; ++i) {
    const std::string ordinal = std::to_string(i);
    mapping.constraints.push_back(ints("input_storage_" + ordinal, {slotStorage(tuple.inputStorages, i), plain}));
    for (const char* field : {"input_shape_", "input_strides_", "input_order_"}) projected.push_back(field + ordinal);
  }
  for (int k = 0; k < tuple.outputs; ++k) {
    const std::string ordinal = std::to_string(k);
    mapping.constraints.push_back(ints("output_storage_" + ordinal, {slotStorage(tuple.outputStorages, k)}));
    for (const char* field : {"output_shape_", "output_strides_", "output_order_"}) projected.push_back(field + ordinal);
  }
  for (const std::string& name : projected) mapping.attributes.push_back({name, name, ProgramAttribute{}});
  if (tuple.average)
    mapping.attributes.push_back({"exclude_pad", "", ints("exclude_pad", {tuple.includePad != 0 ? 0 : 1})});
  return mapping;
}

ProgramApiMapping denseContractMapping(const char* api, const char* entry, int revision, DataType storage,
                                       std::vector<ProgramAttributeMap> abiAttributes) {
  ProgramApiMapping mapping;
  mapping.semantic = "CONTRACT/1";
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.capabilities = deviceCapabilityBit(DeviceCapability::MATRIX_UNIT);
  mapping.operands = {0, 1};
  mapping.results = {0};
  // The accumulator native's GEMM folds `storage` x `storage` in (matmulGemmAccumulator). The API returns only
  // that accumulator, and resolveContractRegions binds it as the region's compute type AND its storage type, so
  // this one value states the compute set, the storage set, the tuple's accumulator and result, and compute_type.
  const DataType accumulator = matmulGemmAccumulator(storage, storage, storage);
  mapping.computeTypes = {accumulator};
  mapping.storageTypes = {accumulator};
  mapping.contracts = {denseContractSignature(storage, storage, accumulator)};
  mapping.attributes = std::move(abiAttributes);
  const LongType stored = static_cast<LongType>(storage);
  const LongType plain = static_cast<LongType>(QuantFormat::NONE);
  mapping.constraints = {ints("axes", {-1, -2}),
                         ints("contraction_order", {static_cast<LongType>(MatmulProgramKind::TILED_DOT)}),
                         ints("compute_type", {static_cast<LongType>(accumulator)}),
                         ints("left_storage", {stored, plain}),
                         ints("right_storage", {stored, plain}),
                         reals("initial", {0.0})};
  return mapping;
}

namespace {

// The type native's reduce families fold `storage` in: op_macros_reduce.h's InterType, which is
// simdOps::AggregateType<X> (op_types.h) -- HALF/BFLOAT16/FP8 fold in FLOAT32, INT8/INT16 in INT32,
// UINT8/UINT16 in UINT32, everything else in itself. It is the policy ReduceContract.cpp's aggregate()
// applies, so a mapping that states no accumulator pins the one the central REDUCE/1 region reports.
DataType reduceFoldAccumulator(DataType storage) {
  return floatAccumulatorOf(storage, FloatAccumulatorPolicy::NATIVE_AGGREGATE);
}

}  // namespace

ProgramApiMapping reduceRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                      ReduceMonoid monoid, ReduceFinalizeShape finalize) {
  return reduceRegionMapping(api, entry, revision, storage, reduceFoldAccumulator(storage), monoid, finalize);
}

ProgramApiMapping reduceRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                      DataType accumulator, ReduceMonoid monoid, ReduceFinalizeShape finalize) {
  ProgramApiMapping mapping;
  mapping.semantic = "REDUCE/1";
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.operands = {0};
  mapping.results = {0};
  // computeTypes states the fold's real compute precision (the accumulator),
  // not the storage dtype: native widens HALF/BFLOAT16 reduce folds to FLOAT32
  // (ReduceContract's aggregate()), so a HALF row's accumulator is FLOAT32,
  // never HALF -- the two are the same value only when storage itself already
  // has no narrower accumulator (FLOAT/DOUBLE rows).
  mapping.computeTypes = {accumulator};
  mapping.storageTypes = {storage};
  const LongType stored = static_cast<LongType>(storage);
  const LongType plain = static_cast<LongType>(QuantFormat::NONE);
  // The monoid + bare-map + finalize-shape triple is the ONE pattern match
  // (admission stack step 3): the declarative fact that tells reduce_sum,
  // reduce_mean, reduce_prod, reduce_max and reduce_min apart from each other
  // (monoid alone distinguishes the last two from each other and from the
  // first three) and from every row this pilot's vendor table does not cover
  // (reduce_norm1/norm2/... decline on reduce_map or reduce_finalize).
  // compute_type/storage_type/accumulator are pinned
  // the same way windowRegionMapping pins its own FLOAT32-only entries: a
  // vendor must never silently accumulate in a type native does not. The
  // accumulator is stated separately from the storage because native widens
  // HALF/BFLOAT16 folds to FLOAT32 (ReduceContract's aggregate()); a vendor
  // that folds HALF data in FLOAT32 (cuDNN's compType FLOAT) names exactly
  // that pair, and still declines a row native folds in DOUBLE. nan_policy
  // is pinned from `monoid` alone (order-independent, so provable regardless
  // of fold order); `association` is deliberately NOT a constraint here (see
  // the header comment) -- it is left in the pass-through list below so a
  // caller inspecting a resolved call still sees native's stated fold-order
  // policy next to the one this builder's vendor actually uses.
  const bool firstNanExact = monoid == ReduceMonoid::MAX || monoid == ReduceMonoid::MIN;
  mapping.constraints = {ints("monoid", {static_cast<LongType>(monoid)}),
                         ints("reduce_map", {1}),
                         ints("reduce_finalize", {static_cast<LongType>(finalize)}),
                         ints("accumulator", {static_cast<LongType>(accumulator)}),
                         ints("compute_type", {static_cast<LongType>(accumulator)}),
                         ints("storage_type", {stored}),
                         ints("input_storage_0", {stored, plain}),
                         ints("output_storage_0", {stored}),
                         text("nan_policy", firstNanExact ? kReduceNanFirstExactPolicy
                                                          : kReduceNanPropagatesPolicy)};
  // reduce_premap (ADR-0159 Section 5 G16): this builder's row is always
  // bare (reduce_map pinned 1 above), which classifyReducePreMap always
  // classifies NONE -- left as a pass-through, never a second redundant
  // constraint, exactly like `association` above. monoid/reduce_finalize/
  // accumulator are read by every vendor REDUCE/1 primitive through the call's
  // matched constraints (ResolvedProgramCall::constraints), not projected.
  for (const char* name : {"axes", "reduce", "scalars", "association", "reduce_premap", "input_shape_0",
                           "input_strides_0", "input_order_0", "output_shape_0", "output_strides_0",
                           "output_order_0"})
    mapping.attributes.push_back({name, name, ProgramAttribute{}});
  return mapping;
}

ProgramApiMapping reducePreMapRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                            ReduceMonoid monoid, ReducePreMap premap, ReduceFinalizeShape finalize) {
  return reducePreMapRegionMapping(api, entry, revision, storage, reduceFoldAccumulator(storage), monoid, premap,
                                   finalize);
}

ProgramApiMapping reducePreMapRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                            DataType accumulator, ReduceMonoid monoid, ReducePreMap premap,
                                            ReduceFinalizeShape finalize) {
  ProgramApiMapping mapping;
  mapping.semantic = "REDUCE/1";
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.operands = {0};
  mapping.results = {0};
  // computeTypes states the fold's real compute precision (the accumulator),
  // not the storage dtype: native widens HALF/BFLOAT16 reduce folds to FLOAT32
  // (ReduceContract's aggregate()), so a HALF row's accumulator is FLOAT32,
  // never HALF -- the two are the same value only when storage itself already
  // has no narrower accumulator (FLOAT/DOUBLE rows).
  mapping.computeTypes = {accumulator};
  mapping.storageTypes = {storage};
  const LongType stored = static_cast<LongType>(storage);
  const LongType plain = static_cast<LongType>(QuantFormat::NONE);
  // Mirrors reduceRegionMapping's own constraint set exactly, except
  // `reduce_map` is pinned 0 (never bare -- a bare-map row belongs to
  // reduceRegionMapping instead, never both) and `reduce_premap` is pinned to
  // the exact pre-map shape this entry's vendor primitive implements
  // in-primitive (classifyReducePreMap, RowDispatch.cpp).
  const bool firstNanExact = monoid == ReduceMonoid::MAX || monoid == ReduceMonoid::MIN;
  mapping.constraints = {ints("monoid", {static_cast<LongType>(monoid)}),
                         ints("reduce_map", {0}),
                         ints("reduce_premap", {static_cast<LongType>(premap)}),
                         ints("reduce_finalize", {static_cast<LongType>(finalize)}),
                         ints("accumulator", {static_cast<LongType>(accumulator)}),
                         ints("compute_type", {static_cast<LongType>(accumulator)}),
                         ints("storage_type", {stored}),
                         ints("input_storage_0", {stored, plain}),
                         ints("output_storage_0", {stored}),
                         text("nan_policy", firstNanExact ? kReduceNanFirstExactPolicy
                                                          : kReduceNanPropagatesPolicy)};
  // reduce_premap is ALSO a pass-through here (dual constraint + projection,
  // the same treatment windowRegionMapping's `expansion`/`unit_dilation` get):
  // two entries registered through this builder for the same `monoid` can
  // still disagree on `reduce_finalize` alone yet both need the resolved
  // value's run() to pick the one vendor op the entry actually implements
  // (cuDNN's reduce_tensor_norm1 is SUM/IDENTITY -- the SAME pair
  // reduce_tensor_add's bare-map row states -- so only reduce_premap tells
  // them apart) without re-deriving it from `call.entry`'s string.
  for (const char* name : {"axes", "reduce", "scalars", "association", "reduce_premap", "input_shape_0",
                           "input_strides_0", "input_order_0", "output_shape_0", "output_strides_0",
                           "output_order_0"})
    mapping.attributes.push_back({name, name, ProgramAttribute{}});
  return mapping;
}

ProgramApiMapping indexReduceRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                           ReduceMonoid monoid, DataType indexType) {
  return indexReduceRegionMapping(api, entry, revision, storage, reduceFoldAccumulator(storage), monoid, indexType);
}

ProgramApiMapping indexReduceRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                           DataType accumulator, ReduceMonoid monoid, DataType indexType) {
  ProgramApiMapping mapping;
  mapping.semantic = "REDUCE/1";
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.operands = {0};
  mapping.results = {0};
  // computeTypes states the fold's real compute precision (the accumulator),
  // not the storage dtype: native widens HALF/BFLOAT16 reduce folds to FLOAT32
  // (ReduceContract's aggregate()), so a HALF row's accumulator is FLOAT32,
  // never HALF -- the two are the same value only when storage itself already
  // has no narrower accumulator (FLOAT/DOUBLE rows).
  mapping.computeTypes = {accumulator};
  // describeReduceFamily binds d.storage = d.reduce.outputType (the index output dtype),
  // while input_storage_0 pins the compared value's storage dtype and output_storage_0 pins indexType.
  mapping.storageTypes = {indexType};
  const LongType stored = static_cast<LongType>(storage);
  const LongType indexed = static_cast<LongType>(indexType);
  const LongType plain = static_cast<LongType>(QuantFormat::NONE);
  // `monoid` is the caller's responsibility to pass as ARGMAX/ARGMIN only
  // (RowDispatch.h's own doc: FIRST_MATCH/LAST_MATCH have no single-primitive
  // form). `nan_policy` is UNCONDITIONALLY the first-NaN-exact text (ADR-0182):
  // native ARGMAX/ARGMIN picks the position of the FIRST NaN element, and that
  // is not a per-vendor choice the way reduceRegionMapping's monoid-derived
  // boolean states it for SUM/MAX/etc; it is the one fixed fact every
  // first-extreme vendor primitive this builder maps must reproduce bit for
  // bit, or it must not call this builder at all. `output_storage_0` is
  // `indexType`, never `stored` -- the position output's dtype is independent
  // of the compared value's storage, the one structural difference from
  // reduceRegionMapping/reducePreMapRegionMapping.
  mapping.constraints = {ints("monoid", {static_cast<LongType>(monoid)}),
                         ints("reduce_map", {1}),
                         ints("reduce_premap", {static_cast<LongType>(ReducePreMap::NONE)}),
                         ints("reduce_finalize", {static_cast<LongType>(ReduceFinalizeShape::IDENTITY)}),
                         ints("accumulator", {static_cast<LongType>(accumulator)}),
                         ints("compute_type", {static_cast<LongType>(accumulator)}),
                         ints("storage_type", {indexed}),
                         ints("input_storage_0", {stored, plain}),
                         ints("output_storage_0", {indexed}),
                         text("nan_policy", kReduceNanFirstExactPolicy)};
  // monoid/accumulator (reduceMonoidLegality's inputs) reach every
  // index-reduce primitive through the call's matched constraints.
  for (const char* name : {"axes", "reduce", "scalars", "association", "input_shape_0", "input_strides_0",
                           "input_order_0", "output_shape_0", "output_strides_0", "output_order_0"})
    mapping.attributes.push_back({name, name, ProgramAttribute{}});
  return mapping;
}

ReduceProgramRegion decodeReduceProgramRegion(const ResolvedProgramCall& call) {
  ReduceProgramRegion region;
  region.streamCount = static_cast<int>(callInts(call, "stream_count").at(0));
  region.biasCorrection = callInts(call, "bias_correction").at(0) != 0;
  const int passCount = static_cast<int>(callInts(call, "pass_count").at(0));
  for (int i = 0; i < passCount; ++i) {
    const std::string prefix = "pass_" + std::to_string(i) + "_";
    ReduceProgramPassRegion pass;
    if (const ProgramAttribute* monoid = callAttribute(call, (prefix + "monoid").c_str()))
      pass.monoid = static_cast<ReduceMonoid>(monoid->integers.at(0));
    if (const ProgramAttribute* map = callAttribute(call, (prefix + "map").c_str())) pass.mapGraphKey = map->text;
    if (const ProgramAttribute* finalize = callAttribute(call, (prefix + "finalize").c_str()))
      pass.finalizeGraphKey = finalize->text;
    if (const ProgramAttribute* premap = callAttribute(call, (prefix + "premap").c_str()))
      pass.premap = static_cast<ReducePreMap>(premap->integers.at(0));
    if (const ProgramAttribute* finalizeShape = callAttribute(call, (prefix + "finalize_shape").c_str()))
      pass.finalizeShape = static_cast<ReduceFinalizeShape>(finalizeShape->integers.at(0));
    if (const ProgramAttribute* start = callAttribute(call, (prefix + "start").c_str()))
      pass.start = start->reals.at(0);
    if (const ProgramAttribute* materialized = callAttribute(call, (prefix + "map_materialized").c_str()))
      pass.mapMaterialized = materialized->integers.at(0) != 0;
    int extraCount = 0;
    if (const ProgramAttribute* count = callAttribute(call, (prefix + "extra_count").c_str()))
      extraCount = static_cast<int>(count->integers.at(0));
    for (int e = 0; e < extraCount; ++e) {
      const std::string extraPrefix = prefix + "extra_" + std::to_string(e) + "_";
      ReduceProgramExtraRegion extra;
      if (const ProgramAttribute* monoid = callAttribute(call, (extraPrefix + "monoid").c_str()))
        extra.monoid = static_cast<ReduceMonoid>(monoid->integers.at(0));
      if (const ProgramAttribute* map = callAttribute(call, (extraPrefix + "map").c_str()))
        extra.mapGraphKey = map->text;
      if (const ProgramAttribute* start = callAttribute(call, (extraPrefix + "start").c_str()))
        extra.start = start->reals.at(0);
      pass.extras.push_back(std::move(extra));
    }
    region.passes.push_back(std::move(pass));
  }
  return region;
}

ProgramApiMapping momentsReduceRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                             bool standardDeviation, bool biasCorrected) {
  // A mapping that states no accumulator pins the one native folds MOMENTS in, which the central
  // REDUCE/1 region reports (ReduceContract.cpp): never the storage type.
  return momentsReduceRegionMapping(api, entry, revision, storage, momentsFoldAccumulator(), standardDeviation,
                                    biasCorrected);
}

ProgramApiMapping momentsReduceRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                             DataType accumulator, bool standardDeviation, bool biasCorrected) {
  ProgramApiMapping mapping;
  mapping.semantic = "REDUCE/1";
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.operands = {0};
  mapping.results = {0};
  mapping.computeTypes = {accumulator};
  mapping.storageTypes = {storage};
  const LongType stored = static_cast<LongType>(storage);
  const LongType plain = static_cast<LongType>(QuantFormat::NONE);
  // The MOMENTS program's own structural shape (ReduceContract.cpp's
  // momentsVarianceProgram, mirrored here with the SAME public primitives it
  // uses -- exprGraphOf, ExprGraph::c/input -- never the private function
  // itself, which is TU-local): pass 0's map is the bare constant 1.0 (the
  // n-counting SUM-of-1s pass), its two extras' maps are each the bare
  // element. momentsFinalize (ReduceContract.h, public) is the ONE piece of
  // real math here, called directly rather than restated, so this builder
  // never duplicates its select-chain.
  const ExprGraph passMap = exprGraphOf([](ExprGraph& g) { return g.c(1.0); });
  const ExprGraph extraMap = exprGraphOf([](ExprGraph& g) { return g.input(0); });
  const ExprGraph finalize = momentsFinalize(standardDeviation);
  // The region ALSO states pass 0's own facts at the top level -- "monoid", "reduce_map",
  // "reduce_premap", "reduce_finalize" -- for a multi-pass / extra-accumulator row exactly as for a
  // simple one (dispatchProgramMetadata's REDUCE case only APPENDS the pass_<i>_* list after them;
  // see its `!simple` branch). A mapping that neither constrains nor projects a name the region
  // states is rejected as "API mapping omits semantic attribute <name>", so a builder that left the
  // four out would resolve NO region on any host. They are pass 0's primary-pass facts and this
  // builder pins pass 0's graphs (pass_0_map / pass_0_finalize below), so they are CONSTRAINED here
  // to the values those very graphs have, computed with the describer's OWN classifiers
  // (reduceGraphIsBareInput / classifyReducePreMap / reduceFinalizeShapeOf: TU-local like graphKey
  // below, defined above this builder in this file). graphKey covers every node field those
  // classifiers read, so the two spellings of pass 0 can never disagree and no value is restated.
  mapping.constraints = {ints("monoid", {static_cast<LongType>(ReduceMonoid::MOMENTS)}),
                         ints("reduce_map", {reduceGraphIsBareInput(passMap, 0) ? 1 : 0}),
                         ints("reduce_premap", {static_cast<LongType>(classifyReducePreMap(passMap))}),
                         ints("reduce_finalize", {static_cast<LongType>(reduceFinalizeShapeOf(finalize))}),
                         ints("pass_count", {1}),
                         ints("stream_count", {1}),
                         ints("pass_0_monoid", {static_cast<LongType>(ReduceMonoid::MOMENTS)}),
                         text("pass_0_map", graphKey(passMap)),
                         text("pass_0_finalize", graphKey(finalize)),
                         ints("pass_0_extra_count", {2}),
                         ints("pass_0_extra_0_monoid", {static_cast<LongType>(ReduceMonoid::MOMENTS)}),
                         text("pass_0_extra_0_map", graphKey(extraMap)),
                         ints("pass_0_extra_1_monoid", {static_cast<LongType>(ReduceMonoid::MOMENTS)}),
                         text("pass_0_extra_1_map", graphKey(extraMap)),
                         ints("bias_correction", {biasCorrected ? 1 : 0}),
                         ints("accumulator", {static_cast<LongType>(accumulator)}),
                         ints("compute_type", {static_cast<LongType>(accumulator)}),
                         ints("storage_type", {stored}),
                         ints("input_storage_0", {stored, plain}),
                         ints("output_storage_0", {stored}),
                         // MOMENTS propagates a NaN element into mean/M2 through the plain
                         // (n, mean, M2) update formula (ReduceContract.h's doc on
                         // ReduceMonoid::MOMENTS: no NaN short circuit exists in update()
                         // beyond the n == 0 empty-partial cases), the same rule SUM/PROD
                         // follow -- never the MAX/MIN skip-to-identity rule.
                         text("nan_policy", kReduceNanPropagatesPolicy)};
  for (const char* name :
       {"axes", "reduce", "scalars", "stream_count", "pass_count", "bias_correction", "pass_0_monoid", "pass_0_map",
        "pass_0_finalize", "pass_0_premap", "pass_0_finalize_shape", "pass_0_start", "pass_0_map_materialized",
        "pass_0_extra_count", "pass_0_extra_0_monoid", "pass_0_extra_0_map", "pass_0_extra_0_start",
        "pass_0_extra_1_monoid", "pass_0_extra_1_map", "pass_0_extra_1_start", "association", "input_shape_0",
        "input_strides_0", "input_order_0", "output_shape_0", "output_strides_0", "output_order_0"})
    mapping.attributes.push_back({name, name, ProgramAttribute{}});
  return mapping;
}

ProgramApiMapping logSumExpReduceRegionMapping(const char* api, const char* entry, int revision, DataType storage) {
  return logSumExpReduceRegionMapping(api, entry, revision, storage, reduceFoldAccumulator(storage));
}

ProgramApiMapping logSumExpReduceRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                               DataType accumulator) {
  ProgramApiMapping mapping;
  mapping.semantic = "REDUCE/1";
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.operands = {0};
  mapping.results = {0};
  mapping.computeTypes = {accumulator};
  mapping.storageTypes = {storage};
  // The program is exp-bearing (pass 1 exponentiates, the finalize is a log) and a delegated vendor exp/log
  // (Accelerate runs vvexpf/vvexp and vvlogf/vvlog) is a few ulp from native's libm. Per ADR-0155
  // (NumericsPermission.h) such a row admits only under the approximate-transcendental permission, as every
  // vforce_* row declares: resolveProgramRegionMapping enforces it for a real call, while the registration-time
  // census probe resolves structurally, so the row's census state does not depend on the permission.
  mapping.approximateTranscendental = true;
  const LongType stored = static_cast<LongType>(storage);
  const LongType plain = static_cast<LongType>(QuantFormat::NONE);
  // reduce_logsumexp is identified structurally, by pass_count == 2 and each
  // pass's own monoid alone (MAX then SUM, neither with extras) -- the one
  // two-pass MAX-then-SUM REDUCE/1 program today. pass_1's own map/finalize
  // graph key is deliberately NOT constrained: that graph is built from
  // KernelSpecBuiltinRegistration.h's expEquation/logEquation, which that
  // header's own doc restricts to the builtin catalog translation units, so
  // this builder neither calls them nor restates their math -- it leaves
  // pass_1_map/pass_1_finalize as plain pass-through attributes instead.
  // The region's top-level "monoid" is pass 0's own (the MAX shift pass), so it is constrained to the
  // monoid pass_0_monoid pins below. "reduce_map" / "reduce_premap" / "reduce_finalize" are ALSO pass
  // 0's own facts, but this builder deliberately leaves pass 0's map/finalize graphs unpinned
  // (pass_0_map / pass_0_finalize are pass-through below), so it states no value for their derived
  // classes either and passes them through with the rest, exactly as it already does for
  // pass_0_premap / pass_0_finalize_shape. Without all four the region's top-level pass-0 facts are
  // never consumed ("API mapping omits semantic attribute monoid") and the mapping resolves no region.
  // "bias_correction" is the one more top-level fact every multi-pass row states (the describer's
  // `!simple` branch) and decodeReduceProgramRegion reads from the call unconditionally; this program
  // has no Bessel scalar, so the region states 0, and it is passed through like the other facts this
  // builder holds no opinion on.
  mapping.constraints = {ints("monoid", {static_cast<LongType>(ReduceMonoid::MAX)}),
                         ints("pass_count", {2}),
                         ints("stream_count", {1}),
                         ints("pass_0_monoid", {static_cast<LongType>(ReduceMonoid::MAX)}),
                         ints("pass_0_extra_count", {0}),
                         ints("pass_1_monoid", {static_cast<LongType>(ReduceMonoid::SUM)}),
                         ints("pass_1_extra_count", {0}),
                         ints("accumulator", {static_cast<LongType>(accumulator)}),
                         ints("compute_type", {static_cast<LongType>(accumulator)}),
                         ints("storage_type", {stored}),
                         ints("input_storage_0", {stored, plain}),
                         ints("output_storage_0", {stored}),
                         // The region's top-level "nan_policy" is pass 0's own rule -- the REDUCE/1
                         // describer derives it from pass 0's monoid alone, like monoid and the
                         // reduce_* facts above -- and pass 0 is a bare MAX, so it is the
                         // first-NaN-exact text (ADR-0182) the describer projects for a MAX. The
                         // shift m itself is a stabilizer max (ADR-0182 D-V3 exclusion: the
                         // NaN -> -inf candidate mapping is chunk-independent and a NaN element
                         // still makes the row NaN through pass 1's SUM). The WHOLE program still
                         // propagates a NaN, which is what the vendor body relies on: pass 1's map
                         // reads the SAME raw element again (exp(x - m)), so a NaN element still
                         // reaches pass 1's SUM and propagates into the finalized value exactly as
                         // a bare SUM's NaN propagation would -- pass 0 skipping NaN for ITS OWN
                         // shift value never stops pass 1 from folding exp(NaN - m) = NaN into the
                         // overall result. Constraining the propagating text here would state a
                         // value no logsumexp region carries (its pass 0 is a MAX), so the mapping
                         // would match none.
                         text("nan_policy", kReduceNanFirstExactPolicy)};
  for (const char* name :
       {"axes", "reduce", "reduce_map", "reduce_premap", "reduce_finalize", "scalars", "stream_count", "pass_count",
        "bias_correction", "pass_0_monoid", "pass_0_map", "pass_0_finalize", "pass_0_premap", "pass_0_finalize_shape",
        "pass_0_start", "pass_0_map_materialized", "pass_0_extra_count",
        "pass_1_monoid", "pass_1_map", "pass_1_finalize", "pass_1_premap", "pass_1_finalize_shape", "pass_1_start",
        "pass_1_map_materialized", "pass_1_extra_count", "association", "input_shape_0", "input_strides_0",
        "input_order_0", "output_shape_0", "output_strides_0", "output_order_0"})
    mapping.attributes.push_back({name, name, ProgramAttribute{}});
  return mapping;
}

ProgramApiMapping elementwiseRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                           EpilogueActivation activation, bool approximateTranscendental) {
  ProgramApiMapping mapping;
  mapping.semantic = "ELEMENTWISE/1";
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.operands = {0};
  mapping.results = {0};
  mapping.computeTypes = mapping.storageTypes = {storage};
  mapping.approximateTranscendental = approximateTranscendental;
  const LongType stored = static_cast<LongType>(storage);
  const LongType plain = static_cast<LongType>(QuantFormat::NONE);
  // The (storage, activation) pair is the ONE pattern match (admission stack
  // step 3): the central classifier (classifyActivationDispatch, called in
  // dispatchProgramMetadata's MAP case above) already proved the row's body
  // IS exactly `activation`, so a vendor entry only needs to pin which
  // activation and which storage type its own primitive implements -- the
  // same declarative shape reduceRegionMapping pins monoid+finalize+storage.
  mapping.constraints = {// ADR-0155 Section 1: every entry this builder makes is the
                         // ACTIVATION body shape, never UNARY_MATH's -- see the enum's
                         // own doc comment (RowDispatch.h) for why this must be pinned.
                         ints("elementwise_body", {static_cast<LongType>(ElementwiseMapBody::ACTIVATION)}),
                         ints("activation", {static_cast<LongType>(activation)}),
                         ints("compute_type", {stored}),
                         ints("storage_type", {stored}),
                         // {type, quant format}: the projection's input storage pair.
                         ints("input_storage_0", {stored, plain}),
                         ints("output_storage_0", {stored})};
  // The activation itself, and every other ELEMENTWISE/1 attribute (the
  // classifier-derived activation parameters/clamp-NaN-rule/numerics, and the
  // one operand's shape/strides/order), pass through for the vendor's own
  // capability check (admission stack step 5) and build -- a vendor executor
  // reads these itself (ADR-0155 Section 9 step 3C) to pick its own algorithm
  // and, for the clamp family, the native fix-up (VendorNativeFixup.h) that
  // completes the elements its pick is not trusted on -- never a pre-call value
  // scan (ADR-0201 Decision 4).
  // A constraint is only matched, never carried into the resolved call, so
  // the pinned activation is projected too.
  for (const char* name : {"activation", "activation_parameters", "clamp_nan", "activation_numerics", "input_shape_0",
                           "input_strides_0", "input_order_0", "output_shape_0", "output_strides_0",
                           "output_order_0"})
    mapping.attributes.push_back({name, name, ProgramAttribute{}});
  return mapping;
}

// CAST/1's own mapping builder, the one-tensor-stream sibling of
// elementwiseRegionMapping above: a vendor entry pins the exact (from, to)
// storage pair its own conversion primitive implements (oneDNN's reorder --
// mkldnn/onednnIdiomPrimitives.cpp's OneDnnCastPrimitive). CAST/1 carries no
// activation/placement attributes at all (projectCastRegion above), only this
// one pair, which both constrains admission and projects through for the
// vendor's own capability()/run() to recover via decodeCastRegion below.
ProgramApiMapping castDelegateMapping(const char* api, const char* entry, int revision, DataType from, DataType to) {
  ProgramApiMapping mapping;
  mapping.semantic = "CAST/1";
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.operands = {0};
  mapping.results = {0};
  // A CAST region's compute and storage types are a function of `to` alone: the type a lane holds
  // an output value in and the output's storage, exactly as describeCast (RowDispatchSelect.cpp)
  // binds them -- keep the two together. `from` is pinned by the cast_from constraint below; stated
  // as the compute type it matched no region of a converting pair (a BOOL -> FLOAT32 region
  // computes in FLOAT32), so only an identity pair ever resolved.
  mapping.computeTypes = {castBoundCompute(to)};
  mapping.storageTypes = {to};
  mapping.constraints = {ints("cast_from", {static_cast<LongType>(from)}), ints("cast_to", {static_cast<LongType>(to)})};
  for (const char* name : {"cast_step", "cast_from", "cast_to", "input_shape_0", "input_strides_0", "input_order_0",
                           "output_shape_0", "output_strides_0", "output_order_0"})
    mapping.attributes.push_back({name, name, ProgramAttribute{}});
  return mapping;
}

CastRegionCall decodeCastRegion(const ResolvedProgramCall& call) {
  using Kind = ProgramAttribute::Kind;
  CastRegionCall region;
  std::map<std::string, const ProgramAttribute*> attributes;
  for (const auto& attribute : call.attributes) {
    if (!attributes.emplace(attribute.name, &attribute).second) {
      region.reason = "the cast region has a duplicate attribute " + attribute.name;
      return region;
    }
  }
  for (const auto& constraint : call.constraints) attributes.emplace(constraint.name, &constraint);
  const auto find = [&](const char* name, Kind kind) -> const ProgramAttribute* {
    const auto found = attributes.find(name);
    if (found == attributes.end() || found->second->kind != kind) {
      if (region.reason.empty())
        region.reason = std::string("the cast region is missing central attribute ") + name;
      return nullptr;
    }
    return found->second;
  };
  const auto integers = [&](const char* name) -> std::vector<LongType> {
    const ProgramAttribute* attribute = find(name, Kind::INTEGERS);
    return attribute != nullptr ? attribute->integers : std::vector<LongType>{};
  };
  const std::vector<LongType> from = integers("cast_from");
  const std::vector<LongType> to = integers("cast_to");
  if (region.reason.empty() && (from.size() != 1 || to.size() != 1))
    region.reason = "the cast region has no single-valued cast_from/cast_to";
  if (!region.reason.empty()) return region;
  region.from = static_cast<DataType>(from.front());
  region.to = static_cast<DataType>(to.front());
  return region;
}

// ADR-0155 Section 1 (FIX C): ELEMENTWISE/1's plain unary-math body shape,
// the sibling of classifyActivationDispatch above for a one-stream MAP whose
// body is NOT an activation at all.
bool classifyUnaryMathDispatch(const RowDispatch& dispatch, ExprOp& op, double& exponent) {
  exponent = 0.0;
  if (dispatch.kind != RowProgramKind::MAP || dispatch.programSpec == nullptr) return false;
  const auto& plan = dispatch.map;
  int streamInput = -1;
  for (size_t i = 0; i < plan.inputs.size(); ++i) {
    if (plan.inputs[i].bound) continue;
    if (streamInput >= 0) return false;  // more than one stream: not this classifier's shape.
    streamInput = static_cast<int>(i);
  }
  if (streamInput < 0) return false;
  const ExprGraph& body = dispatch.programSpec->body;
  const auto& nodes = body.nodes();
  if (body.rootIndex() < 0 || static_cast<size_t>(body.rootIndex()) >= nodes.size()) return false;
  const ExprNode& root = nodes[static_cast<size_t>(body.rootIndex())];
  // A precision-scoped (computeType != UNKNOWN) or non-contraction-boundary root is
  // not the plain primitive this classifier proves -- same guard
  // classifySelectCompareIdiom/the logistic idiom (KernelExpr.cpp) use before
  // trusting a node's op as the whole story.
  if (root.computeType != DataType::UNKNOWN || root.noContraction) return false;
  const auto nodeAt = [&](int32_t index) -> const ExprNode* {
    return index >= 0 && static_cast<size_t>(index) < nodes.size() ? &nodes[static_cast<size_t>(index)] : nullptr;
  };
  const auto isPlain = [&](const ExprNode* n) { return n != nullptr && n->computeType == DataType::UNKNOWN && !n->noContraction; };
  const auto isStreamInput = [&](int32_t index) {
    const ExprNode* n = nodeAt(index);
    return isPlain(n) && n->op == ExprOp::INPUT && n->index == streamInput;
  };
  const auto isConstF = [&](const ExprNode* n, double value) {
    return isPlain(n) && n->op == ExprOp::CONST_F && n->f == value;
  };
  // ADR-0159 Section 5 item G3: ERF joins this set rather than becoming an
  // EpilogueActivation member -- the "erf" row (KernelSpecFusedMembers.cpp's
  // fusedMemberStrictSpec("Erf", ...)) is a bare unary ExprOp::ERF applied
  // directly to the stream input, exactly the shape every other entry here
  // already is, with no activation (squash/gate) semantics of its own.
  // ERFC joins the same way (ADR-0159 Section 3a): "erfc"'s own body is a
  // bare unary ExprOp::ERFC, letting a VML-backed vendor row (onednnOps.cpp) claim it alongside
  // ERF instead of each engine needing its own activation-shaped special case.
  // ADR-0159 Section 5 G18 (ELEMENTWISE idiom extension): ExprOp::NOT
  // joins this set exactly like ERF did -- logical_not's own op (distinct
  // from the integral-only BIT_NOT), a bare unary applied directly to the
  // stream input with no activation semantics, correctly rounded (never
  // approximate), so unaryElementwiseMapping's `approximateTranscendental`
  // must stay false for a vendor entry that claims it.
  static const std::set<ExprOp> kDirectUnary = {
      ExprOp::NEG,  ExprOp::ABS,   ExprOp::SQRT,  ExprOp::ROUND, ExprOp::RINT,  ExprOp::EXP,
      ExprOp::LOG,  ExprOp::EXPM1, ExprOp::LOG1P, ExprOp::SIN,   ExprOp::COS,   ExprOp::TAN,
      ExprOp::ASIN, ExprOp::ACOS,  ExprOp::ATAN,  ExprOp::SINH,  ExprOp::COSH,  ExprOp::ASINH,
      ExprOp::ACOSH, ExprOp::ATANH, ExprOp::ERF, ExprOp::ERFC, ExprOp::NOT};
  if (kDirectUnary.count(root.op) != 0 && isStreamInput(root.a)) {
    op = root.op;
    return true;
  }
  // boolean_not (KernelSpecOpTable.cpp): logicalNot(truthy(INPUT(0))) -> NOT(TRUTH(INPUT(0))).
  if (root.op == ExprOp::NOT) {
    const ExprNode* inner = nodeAt(root.a);
    if (isPlain(inner) && inner->op == ExprOp::TRUTH && isStreamInput(inner->a)) {
      op = ExprOp::NOT;
      return true;
    }
  }
  // transform_strict/Log (KernelSpecFusedMembers.cpp): logEquation(INPUT(0)) =
  // LOG(SELECT(CMP_EQ(INPUT(0), 0.0), [STORAGE_ROUND(]SD_EPSILON[)], INPUT(0))).
  // Every ExprOp::LOG unary-math backend (acl_log, vforce_log) runs native Log edge fixup at x == 0.
  if (root.op == ExprOp::LOG) {
    const ExprNode* sel = nodeAt(root.a);
    if (isPlain(sel) && sel->op == ExprOp::SELECT && isStreamInput(sel->c)) {
      const ExprNode* cond = nodeAt(sel->a);
      const bool eqZero = isPlain(cond) && cond->op == ExprOp::CMP_EQ &&
                          ((isStreamInput(cond->a) && isConstF(nodeAt(cond->b), 0.0)) ||
                           (isStreamInput(cond->b) && isConstF(nodeAt(cond->a), 0.0)));
      const ExprNode* epsNode = nodeAt(sel->b);
      const bool isEps = isConstF(epsNode, static_cast<double>(SD_EPSILON)) ||
                         (isPlain(epsNode) && epsNode->op == ExprOp::STORAGE_ROUND &&
                          isConstF(nodeAt(epsNode->a), static_cast<double>(SD_EPSILON)));
      if (eqZero && isEps) {
        op = ExprOp::LOG;
        return true;
      }
    }
  }
  // Constant-exponent power idioms: square, cube,
  // reciprocal and rsqrt are ALL reported as ExprOp::POW with `exponent` set,
  // never discriminated by which raw ExprOp (MUL/DIV/STORAGE_ROUND) the
  // native body happens to use -- see this function's declaration comment in
  // RowDispatch.h for why overloading bare MUL/DIV collided once rsqrt and
  // cube needed the same two raw ops for a different idiom.
  //
  // A bare POW(x, CONST_F(k)) body for one of the four admitted exponents
  // IS the governing op already: no further structural check needed.
  if (root.op == ExprOp::POW && isStreamInput(root.a)) {
    const ExprNode* rhs = nodeAt(root.b);
    if (isPlain(rhs) && rhs->op == ExprOp::CONST_F &&
        (rhs->f == 2.0 || rhs->f == 3.0 || rhs->f == -1.0 || rhs->f == -0.5)) {
      op = ExprOp::POW;
      exponent = rhs->f;
      return true;
    }
  }
  // square: MUL(x, x) -- both operands the stream input (node-index equal or
  // not: a graph builder may re-emit the same INPUT leaf as two separate
  // nodes, so this checks what each operand IS, never whether they share one
  // node index). transform::Square's own fused-member body
  // (KernelSpecFusedMembers.cpp): bare x * x, no STORAGE_ROUND wrapper.
  if (root.op == ExprOp::MUL && isStreamInput(root.a) && isStreamInput(root.b)) {
    op = ExprOp::POW;
    exponent = 2.0;
    return true;
  }
  // cube: STORAGE_ROUND(MUL(STORAGE_ROUND(MUL(x, x)), x)), operand order
  // either way -- KernelSpecOpTable.cpp's cubeEquation, transform::Cube's
  // exact shape (two chained multiplies, each one rounded to storage, same
  // as native's two sequential * operations).
  if (root.op == ExprOp::STORAGE_ROUND) {
    const ExprNode* outerMul = nodeAt(root.a);
    if (isPlain(outerMul) && outerMul->op == ExprOp::MUL) {
      const auto isRoundedSquare = [&](const ExprNode* n) {
        if (!isPlain(n) || n->op != ExprOp::STORAGE_ROUND) return false;
        const ExprNode* inner = nodeAt(n->a);
        return isPlain(inner) && inner->op == ExprOp::MUL && isStreamInput(inner->a) && isStreamInput(inner->b);
      };
      const ExprNode* a = nodeAt(outerMul->a);
      const ExprNode* b = nodeAt(outerMul->b);
      if ((isRoundedSquare(a) && isStreamInput(outerMul->b)) || (isStreamInput(outerMul->a) && isRoundedSquare(b))) {
        op = ExprOp::POW;
        exponent = 3.0;
        return true;
      }
    }
  }
  // reciprocal: DIV(CONST_F(1.0), x) -- native's single division, never a
  // reciprocal-estimate/Newton-Raphson refinement. transform::Reciprocal's
  // own fused-member body (KernelSpecFusedMembers.cpp): bare 1.0 / x.
  if (root.op == ExprOp::DIV && isStreamInput(root.b) && isConstF(nodeAt(root.a), 1.0)) {
    op = ExprOp::POW;
    exponent = -1.0;
    return true;
  }
  // rsqrt: DIV(CONST_F(1.0), STORAGE_ROUND(SQRT(x))) -- transform::RSqrt's
  // own fused-member body (KernelSpecFusedMembers.cpp: "1.0 /
  // storageRound(sqrt(x))"). Checked directly against this exact declared
  // shape rather than reusing ProgramIdioms.cpp's mapIsReciprocalSqrt (RMS-
  // norm's own lineage classifier for the bare, unwrapped DIV(1,SQRT(x))
  // form): that function does not expect the STORAGE_ROUND this op's own
  // body always has, and widening it risked RMS-norm lineage detection
  // matching bodies it correctly declined before.
  if (root.op == ExprOp::DIV && isConstF(nodeAt(root.a), 1.0)) {
    const ExprNode* denom = nodeAt(root.b);
    if (isPlain(denom) && denom->op == ExprOp::STORAGE_ROUND) {
      const ExprNode* sqrtNode = nodeAt(denom->a);
      if (isPlain(sqrtNode) && sqrtNode->op == ExprOp::SQRT && isStreamInput(sqrtNode->a)) {
        op = ExprOp::POW;
        exponent = -0.5;
        return true;
      }
    }
  }
  return false;
}

int integerPowMultiplySteps(double exponent) {
  if (exponent == 2.0) return 1;  // square: x*x
  if (exponent == 3.0) return 2;  // cube: (x*x)*x
  return 0;
}

ProgramApiMapping unaryElementwiseMapping(const char* api, const char* entry, int revision, ExprOp op,
                                          DataType storage, DataType compute, bool approximateTranscendental,
                                          double exponent) {
  ProgramApiMapping mapping;
  mapping.semantic = "ELEMENTWISE/1";
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.operands = {0};
  mapping.results = {0};
  mapping.computeTypes = {compute};
  mapping.storageTypes = {storage};
  mapping.approximateTranscendental = approximateTranscendental;
  const LongType stored = static_cast<LongType>(storage);
  const LongType plain = static_cast<LongType>(QuantFormat::NONE);
  // The (storage, op) pair is the ONE pattern match: classifyUnaryMathDispatch
  // already proved the one-stream body IS exactly `op`, mirroring
  // elementwiseRegionMapping's (storage, activation) pair above. For
  // op == ExprOp::POW, `exponent` is a SECOND required match: square/cube/
  // reciprocal/rsqrt all report ExprOp::POW, so `unary_op` alone no longer
  // discriminates them -- see classifyUnaryMathDispatch's declaration comment
  // (RowDispatch.h). A caller passing `op` != POW must leave `exponent` at
  // its 0.0 default: the constraint is always attached, but the classifier
  // only ever writes a non-default exponent when it reports POW, so a
  // non-POW row's exponent constraint (0.0) trivially matches the
  // classifier's untouched default for that call.
  mapping.constraints = {ints("elementwise_body", {static_cast<LongType>(ElementwiseMapBody::UNARY_MATH)}),
                         ints("unary_op", {static_cast<LongType>(op)}),
                         reals("unary_exponent", {exponent}),
                         ints("compute_type", {static_cast<LongType>(compute)}),
                         ints("storage_type", {stored}),
                         ints("input_storage_0", {stored, plain}),
                         ints("output_storage_0", {stored})};
  for (const char* name : {"unary_op", "input_shape_0", "input_strides_0", "input_order_0", "output_shape_0",
                           "output_strides_0", "output_order_0"})
    mapping.attributes.push_back({name, name, ProgramAttribute{}});
  return mapping;
}

bool resolvedUnaryMathOpIsErfc(const ResolvedProgramCall& call) {
  return callInts(call, "unary_op").at(0) == static_cast<LongType>(ExprOp::ERFC);
}

WindowRegion decodeWindowRegion(const ResolvedProgramCall& call) {
  using Kind = ProgramAttribute::Kind;
  WindowRegion region;
  std::map<std::string, const ProgramAttribute*> attributes;
  for (const auto& attribute : call.attributes) {
    if (!attributes.emplace(attribute.name, &attribute).second) {
      region.reason = "the window region has a duplicate attribute " + attribute.name;
      return region;
    }
  }
  // Matched constraints read the same as projections (callAttribute's order).
  for (const auto& constraint : call.constraints) attributes.emplace(constraint.name, &constraint);
  const auto find = [&](const char* name, Kind kind) -> const ProgramAttribute* {
    const auto found = attributes.find(name);
    if (found == attributes.end() || found->second->kind != kind) {
      if (region.reason.empty()) region.reason = std::string("the window region is missing central attribute ") + name;
      return nullptr;
    }
    return found->second;
  };
  const auto integers = [&](const char* name) -> std::vector<LongType> {
    const ProgramAttribute* attribute = find(name, Kind::INTEGERS);
    return attribute != nullptr ? attribute->integers : std::vector<LongType>{};
  };
  // activation={0} / history={0, UNKNOWN} (every windowRegionMapping tuple)
  // exclude every region whose contract authors an epilogue, so the projected
  // epilogue key is the empty graph's and its scalars are empty.
  find("epilogue", Kind::TEXT);
  if (const ProgramAttribute* scalars = find("scalars", Kind::REALS))
    if (!scalars->reals.empty()) region.reason = "the window region carries epilogue scalars its activation-free tuple excludes";
  // pads_begin / pads_end already resolve padding_mode (SAME / CAUSAL included).
  find("padding_mode", Kind::INTEGERS);
  const std::vector<LongType> expansion = integers("expansion");
  if (expansion.size() == 1) region.expansion = static_cast<ConvolutionExpansion>(expansion[0]);
  else if (region.reason.empty()) region.reason = "the window region has no single central expansion";
  const std::vector<LongType> rank = integers("spatial_rank");
  region.spatial = rank.size() == 1 ? static_cast<int>(rank[0]) : 0;
  if (region.reason.empty() && (region.spatial < 1 || region.spatial > kConvMaxSpatialDims))
    region.reason = "the window region has no 1D/2D/3D spatial rank";
  const auto spatialValues = [&](const char* name) {
    std::vector<LongType> value = integers(name);
    if (!region.reason.empty()) return value;
    if (value.size() != static_cast<size_t>(region.spatial))
      region.reason = std::string("window attribute ") + name + " differs from the spatial rank";
    for (LongType v : value)
      if (v < 0 && region.reason.empty()) region.reason = std::string("window attribute ") + name + " is negative";
    return value;
  };
  region.kernel = spatialValues("kernel");
  region.strides = spatialValues("strides");
  region.dilations = spatialValues("dilations");
  region.padsBegin = spatialValues("pads_begin");
  region.padsEnd = spatialValues("pads_end");
  region.spatialInput = spatialValues("spatial_input");
  region.spatialOutput = spatialValues("spatial_output");
  if (const ProgramAttribute* layout = find("data_layout", Kind::TEXT)) {
    if (layout->text != "NCX" && layout->text != "NXC" && region.reason.empty())
      region.reason = "the window region names an unknown data layout " + layout->text;
    region.channelsFirst = layout->text == "NCX";
  }
  region.roles = integers("roles");
  region.extended = integers("extended_roles");
  const std::vector<LongType> channels = integers("channels");
  const std::vector<LongType> weightLayout = integers("weight_layout");
  if (region.reason.empty() &&
      (region.roles.size() != 6 || region.extended.size() != 6 || channels.size() != 2 || weightLayout.size() != 1))
    region.reason = "the window region has incomplete operand roles";
  if (!region.reason.empty()) return region;
  region.depthMultiplier = channels[0];
  region.hasBias = channels[1] != 0;
  region.weightLayout = static_cast<int>(weightLayout[0]);
  const auto seed = attributes.find("max_seed");
  if (seed != attributes.end()) {
    if (seed->second->kind != Kind::REALS || seed->second->reals.size() != 1) {
      region.reason = "the max-pooling region has no single seed";
      return region;
    }
    region.hasMaxSeed = true;
    region.maxSeed = seed->second->reals[0];
  }
  const auto maxPolicy = attributes.find("max_policy");
  if (maxPolicy != attributes.end()) {
    if (maxPolicy->second->kind != Kind::TEXT) {
      region.reason = "the max-pooling region's max_policy is not text";
      return region;
    }
    region.maxPolicy = maxPolicy->second->text;
  }
  const auto excludePad = attributes.find("exclude_pad");
  if (excludePad != attributes.end()) {
    const auto& value = excludePad->second->integers;
    if (excludePad->second->kind != Kind::INTEGERS || value.size() != 1 || (value[0] != 0 && value[0] != 1)) {
      region.reason = "the average-pooling mapping has no exclude_pad literal";
      return region;
    }
    region.excludePad = static_cast<int>(value[0]);
  }
  return region;
}

WindowWeights windowWeights(const WindowRegion& region, const std::vector<LongType>& weightShape, bool grouped) {
  WindowWeights weights;
  const std::vector<int> toFormat1 = convolutionWeightsToFormat1(region.spatial, region.weightLayout);
  if (toFormat1.size() != static_cast<size_t>(region.spatial + 2) || weightShape.size() != toFormat1.size()) {
    weights.reason = "the convolution region names an unknown weight layout";
    return weights;
  }
  weights.permutation.assign(toFormat1.begin(), toFormat1.end());
  if (grouped) {
    std::swap(weights.permutation[0], weights.permutation[1]);
    weights.groups = weightShape[static_cast<size_t>(toFormat1[1])];
  }
  bool identity = true;
  for (size_t d = 0; d < weights.permutation.size(); ++d)
    identity = identity && weights.permutation[d] == static_cast<int64_t>(d);
  if (identity) weights.permutation.clear();
  return weights;
}

WindowMaxSeed windowMaxSeed(const WindowRegion& region) {
  if (!region.hasMaxSeed) THROW_EXCEPTION("windowMaxSeed: the region carries no max_seed");
  WindowMaxSeed seed;
  seed.seed = region.maxSeed;
  seed.pick = exprOpOrderedPick(ExprOp::MAX);
  return seed;
}

WindowTapPlan windowTapPlan(const WindowRegion& region) {
  WindowTapPlan plan;
  if (!region.ok()) {
    plan.reason = "windowTapPlan: " + region.reason;
    return plan;
  }
  const size_t rank = static_cast<size_t>(region.spatial);
  for (const std::vector<LongType>* values : {&region.kernel, &region.strides, &region.dilations, &region.padsBegin,
                                              &region.spatialInput, &region.spatialOutput}) {
    if (values->size() != rank) {
      plan.reason = "windowTapPlan: a window attribute differs from the spatial rank";
      return plan;
    }
  }
  plan.axes.resize(rank);
  for (size_t d = 0; d < rank; ++d) {
    const LongType k = region.kernel[d], s = region.strides[d], dil = region.dilations[d];
    const LongType pad = region.padsBegin[d], in = region.spatialInput[d], out = region.spatialOutput[d];
    if (k < 1 || s < 1 || dil < 1 || in < 1 || out < 1) {
      plan.reason = "windowTapPlan: a window extent, stride or dilation is not positive";
      return plan;
    }
    WindowAxisTaps& axis = plan.axes[d];
    axis.hasTap.assign(static_cast<size_t>(out), 0);
    for (LongType t = 0; t < k; ++t) {
      WindowAxisTap tap;
      tap.source.assign(static_cast<size_t>(out), 0);
      tap.valid.assign(static_cast<size_t>(out), 0);
      for (LongType o = 0; o < out; ++o) {
        // The pooling helpers' tap position: o * stride - padBegin + t * dilation (convolutions_pooling2d.cpp).
        const LongType position = o * s - pad + t * dil;
        const bool valid = position >= 0 && position < in;
        tap.source[static_cast<size_t>(o)] = position < 0 ? 0 : (position >= in ? in - 1 : position);
        tap.valid[static_cast<size_t>(o)] = valid ? 1 : 0;
        tap.allValid = tap.allValid && valid;
        if (valid) axis.hasTap[static_cast<size_t>(o)] = 1;
      }
      axis.taps.push_back(std::move(tap));
    }
    for (uint8_t has : axis.hasTap) axis.everyOutputHasTap = axis.everyOutputHasTap && has != 0;
  }
  return plan;
}

}  // namespace kernelspec
}  // namespace sd
