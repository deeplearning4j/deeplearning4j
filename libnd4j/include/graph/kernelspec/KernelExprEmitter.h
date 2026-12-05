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

#ifndef LIBND4J_KERNELSPEC_KERNELEXPREMITTER_H
#define LIBND4J_KERNELSPEC_KERNELEXPREMITTER_H

#include <array/DataType.h>
#include <array/DataTypeUtils.h>
#include <graph/kernelspec/ConversionCompositions.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/FusionHazards.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/NumericsPermission.h>
#include <graph/kernelspec/RouteVerdict.h>
#include <system/common.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// The one KernelExpr meta emitter (ADR-0137 §7 #3 as amended).
//
// A KernelSpec is the op's meta declaration and its ExprGraph the op's one
// emitter. This header owns the only walk over that graph. A backend lane
// contributes a statement table giving every ExprOp one supplier
// (KernelExprMath.h): the backend statement that implements it exactly (map),
// the shared composition over other ExprOps (compose), the native kernel
// (supply), or an explicit rejection. There are no default statements, so a
// new ExprOp fails every lane's seal until each lane decides.
//
// The walk:
//   1. expands every op the lane composes into its shared composition;
//   2. validates the graph and its boolean/numeric typing over the nodes that
//      reach an output (dead nodes are neither checked nor emitted);
//   3. checks legality for the whole reachable graph before emitting anything,
//      so a rejected expression leaves the backend's IR untouched;
//   4. emits the reachable nodes in index (topological) order.
//
// A supplied op is never walked. A slot whose template walk reaches one is a
// native slot region instead (slotSuppliedOp, KernelTemplates.h): one node of
// the backend's graph that runs the slot's own native op on the graph's
// buffers (graph/NativeSlotRegion.h), so the segment stays one fused backend
// graph and the slot keeps native's values.
//
// Admission (which spec, which dtype signature, which compute type, which
// scalar values) is shared too: admitKernelExpr is the only place a backend
// decides whether a slot may be generated from its spec.

namespace sd {
namespace kernelspec {

// Engine names, as passed to admitKernelExpr and used by TensorLaneTable
// instances to name themselves (TensorLaneTable::seal).
inline constexpr const char* kEngineStableHlo = "stablehlo";
inline constexpr const char* kEngineVulkan = "vulkan";
inline constexpr const char* kEngineTriton = "triton";
inline constexpr const char* kEngineMlx = "mlx";
inline constexpr const char* kEngineOpenVino = "openvino";
inline constexpr const char* kEngineOneDnnGraph = "onednn_graph";
inline constexpr const char* kEngineNvrtc = "nvrtc";
inline constexpr const char* kEnginePtx = "ptx";
inline constexpr const char* kEngineCpuMlir = "cpu_mlir";
inline constexpr const char* kEngineNnapi = "nnapi";
inline constexpr const char* kEngineAcl = "acl";
inline constexpr const char* kEngineHexagon = "hexagon";
inline constexpr const char* kEngineLevelZero = "levelzero";
// There is no kEngineMetal: Apple GPU (Metal) execution is produced by the
// MLX KernelSpec lane (kEngineMlx, graph/cpu/MlxGraphBackend.cpp), never a
// standalone "metal" engine. A one-off kEngineMetal lane
// (graph/metal/MetalPipelineLowering.cpp) once re-registered the CPU-MLIR
// lane's own tables under this name with every row declining admission (no
// MSL producer ever existed); it was retired in favor of kEngineMlx. See
// ADR-0141's lane-retirement entry and ADR-0139 §8/§12 Open Question 2.

// ExprOps are appended so published ordinals never renumber. kExprOpCount
// must track the last ExprOp, or every lane's generic
// "for ordinal in [0, kExprOpCount)" libm/composition registration loop stops
// short of the newest ops (and entries_[op] below, sized kExprOpCount,
// indexes out of bounds for them).
inline constexpr int kExprOpCount = static_cast<int>(ExprOp::HIGH_WORD_64) + 1;

// Dense index for the three SelectCompareIdiom kinds a lane may map
// (ExprLaneTable::mapIdiom below); SelectCompareIdiom::NONE never indexes a
// table slot and gets -1. classifySelectCompareIdiom (KernelExpr.h) is the
// only source of a SelectCompareIdiom; this just gives the three real kinds
// a dense array index.
inline int selectCompareIdiomOrdinal(SelectCompareIdiom kind) {
  switch (kind) {
    case SelectCompareIdiom::MAX:
      return 0;
    case SelectCompareIdiom::MIN:
      return 1;
    case SelectCompareIdiom::MAX_SWAPPED:
      return 2;
    default:
      return -1;
  }
}
inline constexpr int kSelectCompareIdiomCount = 3;

// The backend-independent part of the walk: graph validity, the nodes that
// reach an output, each reachable node's booleanness, and whether it holds a
// position -- REDUCE_POSITION's always-INT64 value (ADR-0154), a CONST_F the
// program tagged positionCarrierConst, or arithmetic / a SELECT over them.
// nodeType: each reachable node's own type where the graph decides it -- BOOL
// for a boolean, INT64 for a position, the node's own type for a node whose
// ExprNode::computeType scopes it -- else UNKNOWN, the lane's bound compute.
//
// The held-type plan is the second half of the same plan. planExprWalk is lane-free and leaves it empty
// (`typed` false); typeExprWalk (below) fills it for one lane's compute binding, over the composed body that
// lane walks. All three vectors are indexed by node and hold nothing for an unreachable node:
//  - heldType: the type a node's value is held in once the statement that produces it has run. BOOL for a
//    boolean, INT64 for a position, a scope's own type for a node whose computeType scopes it, a CONVERT's
//    target, the opposite same-width representation of its operand's held type for a BITCAST
//    (kspecBitcastResultType), a carried slot's type for a loop leaf, the arms' type for a SELECT whose arms
//    agree, the walk's compute type for an unscoped STORAGE_ROUND of a float walk whatever its operand holds
//    (the op rounds to its storage dtype and returns to the compute dtype) -- otherwise the walk's compute
//    type.
//  - operandType: the type operand k (a, b, c) of a node holds when its statement reads it, after the
//    promotions the walk performs: a scope converts its numeric operands into the scope type, a position
//    promotes the operands beside it to INT64, an unscoped node of a float walk reads its numeric operands
//    in its own type (a STORAGE_ROUND, its operand in the type the operand holds), a raw predicate stays in
//    its storage type, a CONVERT / BITCAST / TRUTH operand is read as held. A SELECT's condition and a
//    boolean op's operands are BOOL. UNKNOWN for an absent operand and for a child that is no operand value
//    (a BOUNDED_LOOP's initial values, an INPUT_GATHER's coordinates).
//  - heldDecided: 1 when the graph or the caller decides heldType (a boolean, a position, a scope, a CONVERT
//    target, a BITCAST or SELECT over decided values, an unscoped STORAGE_ROUND of a float walk, a loop slot
//    whose initial value is decided, an INPUT or gathered value whose type the caller declared), 0 when it is
//    the walk's compute type assumed for an ordinary value, a literal, or an input the caller states nothing
//    about. The verifier reads decided types only, so a program is never rejected over a type a call site may
//    bind differently.
// `errorNode` is the node typeExprWalk rejected when it set `error`, else -1.
struct ExprWalkPlan {
  std::vector<uint8_t> reachable;
  std::vector<uint8_t> booleanValue;
  std::vector<uint8_t> positionValue;
  std::vector<DataType> nodeType;
  std::string error;
  bool typed = false;
  std::vector<DataType> heldType;
  std::vector<std::array<DataType, 3>> operandType;
  std::vector<uint8_t> heldDecided;
  int32_t errorNode = -1;
  bool ok() const { return error.empty(); }

  // heldType of `node`: UNKNOWN before typeExprWalk has run and for an index outside the graph.
  DataType heldTypeOf(int32_t node) const {
    return node >= 0 && static_cast<size_t>(node) < heldType.size() ? heldType[static_cast<size_t>(node)]
                                                                     : DataType::UNKNOWN;
  }
  // The type operand `k` (0 = a, 1 = b, 2 = c) of `node` holds when its statement reads it.
  DataType operandTypeOf(int32_t node, int k) const {
    return node >= 0 && static_cast<size_t>(node) < operandType.size() && k >= 0 && k < 3
               ? operandType[static_cast<size_t>(node)][static_cast<size_t>(k)]
               : DataType::UNKNOWN;
  }
  // Whether the graph itself decides heldType of `node`.
  bool heldIsDecided(int32_t node) const {
    return node >= 0 && static_cast<size_t>(node) < heldDecided.size() && heldDecided[static_cast<size_t>(node)] != 0;
  }
};

ExprWalkPlan planExprWalk(const ExprGraph& graph);

// The position facts of `plan` (ExprWalkPlan::positionValue) and the node types they decide (nodeType), over the
// plan's reachable nodes and booleans: REDUCE_POSITION's value and a positionCarrierConst literal (always INT64,
// ADR-0154), OUTPUT_COORD / OUTPUT_EXTENT when `integralCoordinates` (an INTEGRAL walk: native coordinate arithmetic
// runs in INT64, never in the narrow storage type), and every numeric node or SELECT (over an arm) over one.
// planExprWalk calls it without integral coordinates; typeExprWalk calls it again under its binding.
void propagateExprPositions(const ExprGraph& graph, ExprWalkPlan& plan, bool integralCoordinates);

// Coarse dtype families a lane declares per-(primitive) capability over
// (ExprLaneTable::dtypeDomain / TensorLaneTable::dtypeDomain below),
// independent of the exact DataType: BOOL; INTEGER (every signed/unsigned
// integral storage); FLOAT (the two native IEEE widths, FLOAT32/DOUBLE);
// NARROW_FLOAT (the storages a lane typically widens before computing,
// HALF/HALF2/BFLOAT16); FP8 (FLOAT8/FLOAT8_E5M2); QUANTIZED (QINT8/QINT16).
// COUNT is also the array size of each table's per-op domains[] and is
// dtypeClassOf's answer for every DataType with no declared class (UNKNOWN,
// the UTF8/16/32 storages, ...), meaning "this domain lookup never applies".
enum class DtypeClass : uint8_t { BOOL = 0, INTEGER, FLOAT, NARROW_FLOAT, FP8, QUANTIZED, COUNT };
inline constexpr int kDtypeClassCount = static_cast<int>(DtypeClass::COUNT);

// The DtypeClass `type` belongs to, or DtypeClass::COUNT when none applies.
DtypeClass dtypeClassOf(DataType type);
const char* dtypeClassName(DtypeClass cls);

// A lane's declared capability for one (primitive, dtype class) cell
// (ExprLaneTable::dtypeDomain / TensorLaneTable::dtypeDomain below).
// UNDECLARED keeps today's behavior (the op/dtype combination is governed
// only by the existing op-keyed and dtype-keyed tables, never this domain);
// NATIVE says the primitive computes this class directly; PROMOTE says it
// computes only after widening to `promoteTo`; STORAGE_ONLY says the
// primitive may move a value of this class without computing on it
// (exprOpMovesBitsOnly below gates which ExprOps qualify); REJECT says the
// primitive never admits this class, for the stated `reason`.
enum class DtypeDomainMode : uint8_t { UNDECLARED = 0, NATIVE, PROMOTE, STORAGE_ONLY, REJECT };

const char* dtypeDomainModeName(DtypeDomainMode mode);

struct DtypeDomainEntry {
  DtypeDomainMode mode = DtypeDomainMode::UNDECLARED;
  DataType promoteTo = DataType::UNKNOWN;
  const char* reason = nullptr;
};

// Marks a central typed-admission decline (checkComposedExprLane's dtype
// domain check, below) so classifyLaneCoverageCause (KernelLaneCoverage.cpp)
// classifies it LaneDeclineKind::DTYPE_NARROWED by this one structural
// prefix, never by re-matching the free-form wording that follows it -- the
// same contract kCentralComputeTypePrefix (RowDispatch.h) already has for
// the central compute-type defect.
inline const char* kDtypeDomainDeclinePrefix = "DTYPE_DOMAIN: ";

// Marks a central program that computes in a type its arithmetic has no
// meaning in: a binding in HALF or BFLOAT16 (bindLaneTypes, RowDispatch.h),
// an integer-only op at a float type (checkComposedExprLane, below). The
// marker is the framework's own, so the coverage census classifies it
// (CENTRAL_COMPUTE_TYPE) without reading any lane's wording, and the catalog
// gate counts it as an issue.
inline const char* kCentralComputeTypePrefix = "CENTRAL_COMPUTE_TYPE: ";

// Marks a lane's own per-row compute-width gate (each lane's bindTypes()
// override deciding which KernelComputeType it can represent exactly --
// distinct from the central RowDispatchSelect.cpp bindTypes that
// kCentralComputeTypePrefix already covers) so classifyLaneCoverageCause
// (KernelLaneCoverage.cpp) classifies it LANE_COMPUTE_TYPE by this one
// structural prefix, never by re-matching each lane's own free-form wording.
// One token shared by every lane with this kind of gate: the mechanism (an
// exact-width admission the lane's own ISA/library cannot widen), never the
// row/category that happened to request the width. Stamped at
// OneDnnGraphKernelExprLane's and OpenVinoKernelExprLane's own bindTypes
// declines.
inline const char* kLaneComputeTypeGatePrefix = "LANE_COMPUTE_TYPE: ";

// True for an ExprOp whose statement moves an already-materialized value
// without computing on it, so a STORAGE_ONLY domain cell may admit it:
// INPUT/SCALAR_PARAM/CONST_F (leaves that materialize a stored or literal
// value, no arithmetic), SELECT (a bit-exact conditional move of one
// already-computed operand), BITCAST (its own doc comment: "no numeric
// conversion"). Deliberately conservative: every other op -- including the
// position/coordinate leaves INPUT_SHIFTED/INPUT_GATHER/OUTPUT_COORD/OUTPUT_EXTENT/
// POSITION_WORD/REDUCE_POSITION, which may convert an index to the compute
// float type -- is excluded; a lane that needs one of those admitted at a
// narrow class should declare NATIVE or PROMOTE for it instead.
bool exprOpMovesBitsOnly(ExprOp op);

// CMP_LT / CMP_LE / CMP_GT / CMP_GE / CMP_EQ / CMP_NE.
bool exprOpIsComparison(ExprOp op);

// A closed interval an INTEGRAL node's value is proven to lie in.
struct ExprBound {
  double lo = 0.0;
  double hi = 0.0;
};

// Per node of `graph`, by node index, the interval its value lies in when the
// graph runs over `width`-bit integers of either signedness. INPUT i lies in
// `inputs[i]` when given, else anywhere in the type's range; a result the
// arithmetic could carry outside that range wraps, so it may be anywhere in it.
// A position leaf (OUTPUT_COORD, OUTPUT_EXTENT, REDUCE_POSITION) lies in
// [0, positionLeafLimit] when the caller states that limit (>= 0: the largest
// element count or extent of the dispatch's operands, activeExprPositionLimit),
// else anywhere in the type's range. A position-carrier infinity (a CONST_F
// tagged positionCarrierConst whose value is +-inf: matchPositionProgram's
// sentinel) is `positionCarrier`'s greatest / least integer when the caller
// states the carrier -- the value emitExpr resolves it to there
// (narrowPositionCarrierSentinel) -- else anywhere in the type's range.
std::vector<ExprBound> exprIntegerBounds(const ExprGraph& graph, int width, const std::vector<ExprBound>* inputs,
                                         LongType positionLeafLimit = -1, const ExprBound* positionCarrier = nullptr);

// A literal leaf (CONST_F, SCALAR_PARAM), resolved once by the walk (ADR-0161
// §4): the type a lane materializes it in and, for an integer, its exact bit
// pattern (ReduceContract.h integralConstantBits: a -inf / +inf reduction
// sentinel is the type's own min / max, a value at or above 2^63 its uint64_t
// bits). A position-carrier CONST_F is INT64 whatever the row computes in;
// every other literal is the bound compute type. A lane materializes `bits`
// (integral) or `value` (float, at its current scoped width) and decides
// nothing else.
struct ExprLiteral {
  bool present = false;
  bool integral = false;
  // The ADR-0154 position carrier (ExprNode::positionCarrierConst): a
  // position-space INT64, never a value of the row's compute space.
  bool positionCarrier = false;
  DataType type = DataType::UNKNOWN;
  uint64_t bits = 0;
  double value = 0.0;
};
ExprLiteral resolveExprLiteral(const ExprNode& node, double value, DataType boundCompute, bool integral);
// The same for a template's FILL constant, which no position carrier tags.
ExprLiteral resolveExprLiteral(double value, DataType boundCompute, bool integral);

// How a CMP_* node orders its operands, resolved once by the walk: a position
// operand (REDUCE_POSITION or its -1 / INT64_MIN carrier) as a signed INT64
// whatever the row computes in -- an unsigned compute would hold the no-match
// carrier as its maximum -- an INTEGRAL row in its compute type with that
// type's own signedness (BOOL unsigned), a float row as IEEE at the lane's
// current (scoped) float width.
enum class ExprCompareDomain : uint8_t { NONE = 0, FLOAT, SIGNED, UNSIGNED };
struct ExprCompareOrder {
  ExprCompareDomain domain = ExprCompareDomain::NONE;
  DataType type = DataType::UNKNOWN;  // the integer type compared in; the bound compute for FLOAT
  bool isFloat() const { return domain == ExprCompareDomain::FLOAT; }
  bool isSigned() const { return domain == ExprCompareDomain::SIGNED; }
};
ExprCompareOrder resolveExprCompareOrder(bool positionOperand, bool integral, DataType boundCompute);

// Whether a node runs on a positionsOnNarrowCarrier() lane's position carrier (ADR-0154): a position the typed plan
// holds, or a comparison that reads one -- typeExprWalk's position rule reads every numeric operand of either as
// INT64. A CONVERT is consumed as its target, never by that rule. The one predicate admission
// (exprNodeRunsOnPositionCarrier, checkComposedExprLane) and emission (ExprStatementArgs::runsOnPositionCarrier) ask.
inline bool exprRunsOnPositionCarrier(ExprOp op, bool position, bool boolean, bool positionOperand) {
  return op != ExprOp::CONVERT && ((position && !boolean) || (exprOpIsComparison(op) && positionOperand));
}

// One node's statement inputs. Child values are null where the node has no
// such child. booleanResult is the node's own booleanness (for SELECT, its
// branches'); numeric operands of numeric nodes are guaranteed by the walk.
// `values` holds every reachable node already emitted, by node index; the walk
// emits children first, so a statement may read its grandchildren (a lane that
// fuses a child's operands into its own statement, as nvcc's fma contraction).
template <typename Value>
struct ExprStatementArgs {
  const ExprNode& node;
  const Value* a;
  const Value* b;
  const Value* c;
  bool booleanResult;
  const Value* values;
  // Populated only when node.op == ExprOp::BOUNDED_LOOP (null otherwise): the
  // iteration cap, the loop's already-emitted initial carried values (one per
  // ExprLoopBody::initialValues entry, same order), a step callback that
  // evaluates the loop body's ExprGraph once against the current carried
  // bindings and returns its K+1 outputs (K next-carried values, then the
  // boolean "still open" flag -- the same "last output is the continue
  // condition" convention RandomGenerationScheduleLane<V>::repeat uses), and
  // an out-parameter the lane's Statement must fill with the loop's final K
  // carried values before returning (the Statement's own return value is
  // unused for this op). The lane supplies only the loop-opening glue (e.g.
  // mlir::scf::WhileOp, or a text while-loop); loopStep is the one place the
  // body's math -- authored once in composeIgamma/composeIgammac
  // (KernelExprMath.cpp) -- runs, so no lane re-expresses it.
  int64_t loopCap = 0;
  const std::vector<Value>* loopInitial = nullptr;
  std::function<std::vector<Value>(const std::vector<Value>&)> loopStep;
  std::vector<Value>* loopOutputs = nullptr;
  // Populated only when node.op == ExprOp::INPUT_GATHER (-1/null otherwise): the input ordinal to read and
  // every axis's already-emitted coordinate value (ExprGather::axisValues order, i.e. that input's own
  // real axis order). The lane's Statement turns these into one dynamic, address-safe load through
  // whatever primitive it already uses for a computed-index read (e.g. CpuExprLane::loadTensor) -- a
  // coordinate the body did not itself resolve into range is the body's bug, never something this leaf or
  // the lane papers over (see ExprOp::INPUT_GATHER's doc comment).
  int32_t gatherInput = -1;
  const std::vector<Value>* gatherCoords = nullptr;
  // Raw truthiness (ADR-0154; KernelExprMapInput::rawTruthiness), decided
  // once by planKernelExprMap and passed by the walk (emitExpr's rawInputs):
  // the storage type a node's value is still held in because it is a
  // selection predicate read unwidened, DataType::UNKNOWN for every value the
  // walk holds in its compute type. `rawTruthiness` is this node's own (set
  // only on such an INPUT); `rawValues` holds every node's, by node index like
  // `values`, so a statement asks rawTruthinessOf(node.a) for a child instead
  // of re-deriving it from value identity or types. A node-policy wrapper
  // that rebuilds args must copy these two fields (scopedComputeNodePolicy,
  // NodePolicyTemplates.h, does), or its statement sees every operand as
  // widened.
  DataType rawTruthiness = DataType::UNKNOWN;
  const DataType* rawValues = nullptr;

  DataType rawTruthinessOf(int32_t nodeIndex) const {
    return rawValues != nullptr && nodeIndex >= 0 ? rawValues[nodeIndex] : DataType::UNKNOWN;
  }
  // True when any operand of this node is a raw predicate.
  bool rawOperand() const {
    return rawTruthinessOf(node.a) != DataType::UNKNOWN || rawTruthinessOf(node.b) != DataType::UNKNOWN ||
           rawTruthinessOf(node.c) != DataType::UNKNOWN;
  }
  // Positions (ExprWalkPlan::positionValue), by node index like `values`,
  // decided once by planExprWalk: a statement asks isPosition(node.a) for a
  // child instead of inspecting the child's node (ADR-0154: no lane re-derives
  // the position pairing from a sibling). A node-policy wrapper that rebuilds
  // args must copy this field, as it copies rawValues.
  const uint8_t* positionValues = nullptr;
  // This node's own position fact (positionValues at its index), set by the walk beside
  // rawTruthiness: a node-policy wrapper keeps a position's INT64 value (REDUCE_POSITION, a
  // positionCarrierConst literal, a node over positions) instead of re-deriving the rule.
  bool position = false;

  bool isPosition(int32_t nodeIndex) const {
    return positionValues != nullptr && nodeIndex >= 0 && positionValues[nodeIndex] != 0;
  }
  // Set by the walk on an integer DIV of a lane that declares a quotient
  // carrier (ExprLaneTable::quotientsThrough) when exprIntegerBounds proves
  // both operands within the integers that carrier holds exactly: the lane's
  // one carrier quotient is exact there. Unset, the lane composes the
  // whole-range quotient (composeIntegerLongQuotient).
  bool quotientInCarrier = false;
  // True when any operand of this node is a position.
  bool positionOperand() const { return isPosition(node.a) || isPosition(node.b) || isPosition(node.c); }
  // Whether this statement runs on the lane's position carrier (exprRunsOnPositionCarrier).
  bool runsOnPositionCarrier() const {
    return exprRunsOnPositionCarrier(node.op, position, booleanResult, positionOperand());
  }
  // Resolved by the walk: a CONST_F / SCALAR_PARAM node's literal, and a
  // CMP_* node's ordering domain. Statements read these; none re-derives them.
  ExprLiteral literal;
  ExprCompareOrder compare;
  // The held-type plan (ExprWalkPlan::heldType / operandType, decided once by typeExprWalk and read here
  // beside the position facts): `held` is the type this node's value is held in once its statement has
  // run, `operandTypes` the type each operand (0 = a, 1 = b, 2 = c) holds when the statement reads it,
  // after the promotions the walk performs; UNKNOWN where the plan states none. `heldValues` holds every
  // node's held type by node index like `values`, so a statement asks heldTypeOf(node.a) for a child
  // instead of re-deriving its type from the value. A node-policy wrapper that rebuilds args must copy
  // these fields (adoptWalkFacts does; a wrapper that copies the whole struct keeps them).
  DataType held = DataType::UNKNOWN;
  const DataType* heldValues = nullptr;
  std::array<DataType, 3> operandTypes{{DataType::UNKNOWN, DataType::UNKNOWN, DataType::UNKNOWN}};

  DataType heldTypeOf(int32_t nodeIndex) const {
    return heldValues != nullptr && nodeIndex >= 0 ? heldValues[nodeIndex] : DataType::UNKNOWN;
  }
  DataType operandTypeOf(int k) const {
    return k >= 0 && k < 3 ? operandTypes[static_cast<size_t>(k)] : DataType::UNKNOWN;
  }
  // The resolved facts, failing closed where the walk resolved none.
  const ExprLiteral& resolvedLiteral() const {
    if (!literal.present) THROW_EXCEPTION("kernelspec: a literal statement ran with no literal the walk resolved");
    return literal;
  }
  const ExprCompareOrder& compareOrder() const {
    if (compare.domain == ExprCompareDomain::NONE)
      THROW_EXCEPTION("kernelspec: a comparison statement ran with no ordering the walk resolved");
    return compare;
  }

  // Copies every walk fact that does not depend on the value type from
  // `from`, for a lift that rebuilds the args over another Value (SimtLane,
  // the SPIR-V SIMT lane). Child values, `values` and gather coordinates are
  // the lift's own.
  template <typename Other>
  void adoptWalkFacts(const ExprStatementArgs<Other>& from) {
    rawTruthiness = from.rawTruthiness;
    rawValues = from.rawValues;
    positionValues = from.positionValues;
    position = from.position;
    quotientInCarrier = from.quotientInCarrier;
    gatherInput = from.gatherInput;
    literal = from.literal;
    compare = from.compare;
    held = from.held;
    heldValues = from.heldValues;
    operandTypes = from.operandTypes;
  }
};

// The type ExprOp::CONVERT converts its operand from (KernelExpr.h, ExprOp::CONVERT): the
// operand's own type where the graph decides it, otherwise the type the lane's walk holds a
// numeric value in. Every lane's CONVERT statement and admission reads it here; none derives it
// from the operand's node.
//
// The part the operand's node alone decides: its computeType scope, another
// CONVERT's target, the exact INT64 of a runtime integral value of the call
// (exprOpIsIntegralCallValue, under every walk). UNKNOWN for every other operand.
inline DataType exprConvertScopedSource(const ExprNode& operand) {
  if (exprOpIsIntegralCallValue(operand.op)) return DataType::INT64;
  if (operand.computeType != DataType::UNKNOWN) return operand.computeType;
  if (operand.op == ExprOp::CONVERT) return exprConvertTarget(operand);
  return DataType::UNKNOWN;
}

// For admission, which holds no statement args: a position (ExprWalkPlan::positionValue) is INT64,
// any other operand is held in `boundCompute` (the lane's boundCompute()).
DataType exprConvertSource(const ExprGraph& graph, const ExprNode& convert, DataType boundCompute);

// For a statement, from the facts the walk handed it: an operand still held in its storage type (a
// declared predicate input, rawTruthinessOf) converts from that type, and a position from INT64.
template <typename Value>
DataType exprConvertSource(const ExprGraph& graph, const ExprStatementArgs<Value>& args, DataType boundCompute) {
  const DataType raw = args.rawTruthinessOf(args.node.a);
  if (raw != DataType::UNKNOWN) return raw;
  // The typed walk (KernelExprTyping.cpp, ADR-0161) records the operand's own held type on CONVERT
  // (operands[0] = heldOf(node.a)) under the outer walk's compute binding, never the CONVERT node's
  // own computeType scope. Reading it here keeps a scoped CONVERT (e.g. grid_sample@alt0's
  // s(g.convert(known, INT64))) from mistaking its own INT64 scope for its unscoped float operand.
  const DataType planned = args.operandTypeOf(0);
  if (planned != DataType::UNKNOWN) return planned;
  const DataType held = args.heldTypeOf(args.node.a);
  if (held != DataType::UNKNOWN) return held;
  const DataType scoped = exprConvertScopedSource(graph.nodes()[static_cast<size_t>(args.node.a)]);
  if (scoped != DataType::UNKNOWN) return scoped;
  return args.isPosition(args.node.a) ? DataType::INT64 : boundCompute;
}

// What a caller states about the values it binds to the walk: one element type per INPUT ordinal,
// DataType::UNKNOWN for an ordinal it states nothing about. A caller makes two kinds of statement and they mean
// different things to the typed walk, so each kind is its own type: `Kind` tags it, and a declaration of one kind
// converts into neither a declaration of the other kind nor a parameter of the other kind. emitExpr, checkExprLane,
// checkComposedExprLane, exprTypeBindingOf, exprOutputDecidedType and Emitter::map take both kinds; admitGraph,
// Emitter::mapAll, TokenDomain::map and admitOne take the held kind alone. A call that gives one kind where the
// other belongs does not compile. In every other respect the declaration is the std::vector<DataType> it derives
// from: a count and a type, or a braced list, construct it, `[]` and `at` read and write an element, `size` and
// `empty` count it.
template <typename Kind>
struct ExprInputDeclaration : std::vector<DataType> {
  using std::vector<DataType>::vector;
  ExprInputDeclaration() = default;
  // A declaration of another kind is refused by name. The copy and move constructors a vector would hand down
  // are not constructors of this type, so no path converts a vector or another kind's declaration into it.
  template <typename OtherKind>
  ExprInputDeclaration(const ExprInputDeclaration<OtherKind>&) = delete;
};

// The kinds of declaration: a raw predicate's storage type, and the type a value is held in.
struct ExprRawInputKind {};
struct ExprHeldInputKind {};

// Per INPUT ordinal: the storage type a raw-truthiness input is bound in
// (KernelExprMapInput::rawTruthiness -> its `storage`), DataType::UNKNOWN for
// an input bound in the compute type. MapTemplates.h's bodyValues builds it
// from the MAP plan (kernelExprRawInputs) and hands it to emitExpr.
using ExprRawInputs = ExprInputDeclaration<ExprRawInputKind>;

// Per INPUT ordinal: the type a caller holds a value in when it binds it to the walk, for every input that is
// not a raw predicate (ExprRawInputs) -- DataType::UNKNOWN for an input the caller states nothing about, which
// the walk then assumes is held in its compute type. A MAP row declares each converted input's compute type
// (kernelExprInputTypes), the token key program declares the FLOAT32 value its unsigned-key INTEGRAL walk
// reads through BITCAST. The typed walk (typeExprWalk) takes a declared type as decided.
using ExprInputTypes = ExprInputDeclaration<ExprHeldInputKind>;

// The two declarations never stand for each other: neither converts into the other, as a value or through a
// pointer, so a swapped argument is an error at the call.
static_assert(!std::is_same<ExprRawInputs, ExprInputTypes>::value &&
                  !std::is_convertible<const ExprRawInputs&, const ExprInputTypes&>::value &&
                  !std::is_convertible<const ExprInputTypes&, const ExprRawInputs&>::value &&
                  !std::is_convertible<const ExprRawInputs*, const ExprInputTypes*>::value &&
                  !std::is_convertible<const ExprInputTypes*, const ExprRawInputs*>::value,
              "ExprRawInputs and ExprInputTypes must be distinct types that do not convert into each other");

// The stored type of every operand an INPUT_GATHER leaf reads, by gather
// ordinal (DispatchKernel::inputs: the operands every lane's gather statement
// loads), and the lane's storage -> compute WIDEN legality. A gathered value
// leaves the lane's statement in its stored type; the walk, never the lane,
// converts it (emitExpr's INPUT_GATHER branch):
//  - a MAP row's body widens every input into its compute type, a gathered
//    one exactly like a positional one: MapTemplates.h's bodyValues hands
//    emitExpr the plan's own per-input conversion;
//  - every other family's gather is converted by gatherWidening: under
//    INTEGRAL compute only an integer or BOOL operand widens (a family that
//    moves float data under an INT64 index compute, vision_embedding_merge,
//    reads it as stored); under FLOAT compute a float operand whose exponent
//    and mantissa both fit the compute type widens exactly, as a MAP input
//    does, so no arithmetic node pairs a narrower stored float with a
//    compute-typed operand (grid_sample's tap x weight).
// Bound by the dispatcher (RowDispatchTemplates.h's admitDispatch,
// emitDispatchStage, emitDispatchRangeStage) for one slot's admission and
// emission; null outside them.
struct ExprGatherSources {
  std::vector<DataType> storage;
  // The kernel input (DispatchKernel::inputs) each gather ordinal loads, by the body's own ordinal; empty is the
  // identity -- a slot's body gathers the kernel's inputs under their own numbering. A staged row-call part
  // (RowDispatch::partInputRoles) numbers its operands its own way: its gather k loads the kernel input
  // partInputRoles[k] (RowDispatchTemplates.h's emitMemberStage binds this), never the kernel's input k. -1: the
  // operand is no kernel input (a scratch or real-output role), which admission declines before any emission.
  std::vector<int32_t> kernelInputs;
  int32_t kernelInputOf(int32_t ordinal) const {
    return ordinal >= 0 && static_cast<size_t>(ordinal) < kernelInputs.size()
               ? kernelInputs[static_cast<size_t>(ordinal)]
               : ordinal;
  }
  // ADMIT when the lane converts `from` into `to` with TensorOp::WIDEN
  // (TensorLaneTable::conversionRejection), otherwise its typed verdict.
  std::function<RouteVerdict(DataType from, DataType to)> widenRejection;

  DataType of(int32_t ordinal) const {
    return ordinal >= 0 && static_cast<size_t>(ordinal) < storage.size() ? storage[static_cast<size_t>(ordinal)]
                                                                       : DataType::UNKNOWN;
  }
  // The stored type the walk widens gather `ordinal` from into `compute` (an
  // integral compute `integerWidth` bits wide, or a float compute when
  // integerWidth is 0), or UNKNOWN when the walk reads the value as stored.
  DataType gatherWidening(int32_t ordinal, int integerWidth, DataType compute) const {
    const DataType source = of(ordinal);
    if (source == DataType::UNKNOWN) return source;
    const ElementTypeInfo& info = elementTypeInfo(source);
    if (integerWidth != 0) return info.isInteger() || info.isBool() ? source : DataType::UNKNOWN;
    if (!info.isFloat() || compute == DataType::UNKNOWN || compute == source) return DataType::UNKNOWN;
    const ElementTypeInfo& into = elementTypeInfo(compute);
    return into.isFloat() && info.exponentBits <= into.exponentBits && info.mantissaBits <= into.mantissaBits
               ? source
               : DataType::UNKNOWN;
  }
};

inline const ExprGatherSources*& activeExprGatherSourcesSlot() {
  static thread_local const ExprGatherSources* slot = nullptr;
  return slot;
}
inline const ExprGatherSources* activeExprGatherSources() { return activeExprGatherSourcesSlot(); }

// Binds `sources` for the scope's lifetime, restoring the previous binding
// after (the AdmissionDeviceScope pattern).
class ExprGatherSourcesScope {
 public:
  explicit ExprGatherSourcesScope(ExprGatherSources sources)
      : sources_(std::move(sources)), previous_(activeExprGatherSourcesSlot()) {
    activeExprGatherSourcesSlot() = &sources_;
  }
  ~ExprGatherSourcesScope() { activeExprGatherSourcesSlot() = previous_; }
  ExprGatherSourcesScope(const ExprGatherSourcesScope&) = delete;
  ExprGatherSourcesScope& operator=(const ExprGatherSourcesScope&) = delete;

 private:
  ExprGatherSources sources_;
  const ExprGatherSources* previous_;
};

// The position-leaf limit of the dispatch under admission (admitDispatch binds it, dispatchPositionLimit): every
// output coordinate, output extent and reduced position its walks form lies in [0, limit]. -1 when no dispatch is
// bound, so a position leaf is unbounded and the derived-position bound (checkComposedExprLane) fails closed. An
// ADR-0194 admission bound: the described shapes of one plan, never part of an artifact's text or identity.
inline LongType& activeExprPositionLimitSlot() {
  static thread_local LongType slot = -1;
  return slot;
}
inline LongType activeExprPositionLimit() { return activeExprPositionLimitSlot(); }

// Binds `limit` for the scope's lifetime, restoring the previous binding after (the AdmissionDeviceScope pattern).
class ExprPositionLimitScope {
 public:
  explicit ExprPositionLimitScope(LongType limit) : previous_(activeExprPositionLimitSlot()) {
    activeExprPositionLimitSlot() = limit;
  }
  ~ExprPositionLimitScope() { activeExprPositionLimitSlot() = previous_; }
  ExprPositionLimitScope(const ExprPositionLimitScope&) = delete;
  ExprPositionLimitScope& operator=(const ExprPositionLimitScope&) = delete;

 private:
  LongType previous_;
};

// exprRunsOnPositionCarrier for node `index` of `graph` under the typed plan `plan` (typeExprWalk): its position and
// boolean facts and whether an operand is a position. False for an index the plan does not cover.
inline bool exprNodeRunsOnPositionCarrier(const ExprWalkPlan& plan, const ExprGraph& graph, size_t index) {
  if (index >= graph.nodes().size() || index >= plan.positionValue.size() || index >= plan.booleanValue.size())
    return false;
  const ExprNode& node = graph.nodes()[index];
  const auto isPosition = [&plan](int32_t child) {
    return child >= 0 && static_cast<size_t>(child) < plan.positionValue.size() &&
           plan.positionValue[static_cast<size_t>(child)] != 0;
  };
  return exprRunsOnPositionCarrier(node.op, plan.positionValue[index] != 0, plan.booleanValue[index] != 0,
                                   isPosition(node.a) || isPosition(node.b) || isPosition(node.c));
}

// The typed walk under admission (checkComposedExprLane binds it beside its ExprGraphScope): the graph whose nodes a
// lane's node policy is asked about and the typed plan over it, so a policy reads the plan's facts for a node instead
// of re-deriving them. Empty outside an admission walk.
struct ExprTypedWalk {
  const ExprGraph* graph = nullptr;
  const ExprWalkPlan* plan = nullptr;
};
inline ExprTypedWalk& activeExprTypedWalkSlot() {
  static thread_local ExprTypedWalk slot;
  return slot;
}

// Binds `graph` and its typed `plan` for the scope's lifetime, restoring the previous binding after (the
// AdmissionDeviceScope pattern).
class ExprTypedWalkScope {
 public:
  ExprTypedWalkScope(const ExprGraph& graph, const ExprWalkPlan& plan) : previous_(activeExprTypedWalkSlot()) {
    activeExprTypedWalkSlot() = ExprTypedWalk{&graph, &plan};
  }
  ~ExprTypedWalkScope() { activeExprTypedWalkSlot() = previous_; }
  ExprTypedWalkScope(const ExprTypedWalkScope&) = delete;
  ExprTypedWalkScope& operator=(const ExprTypedWalkScope&) = delete;

 private:
  ExprTypedWalk previous_;
};

// exprNodeRunsOnPositionCarrier for `node`, a node of the typed walk under admission; false for a node of no bound
// walk (the caller then answers as it would for any node that does not run on the carrier).
inline bool activeExprNodeRunsOnPositionCarrier(const ExprNode& node) {
  const ExprTypedWalk& walk = activeExprTypedWalkSlot();
  if (walk.graph == nullptr || walk.plan == nullptr || walk.graph->nodes().empty()) return false;
  const ExprNode* first = walk.graph->nodes().data();
  const ExprNode* end = first + walk.graph->nodes().size();
  const std::less<const ExprNode*> before;
  if (before(&node, first) || !before(&node, end)) return false;
  return exprNodeRunsOnPositionCarrier(*walk.plan, *walk.graph, static_cast<size_t>(&node - first));
}

// The integers a lane that declared positionsOnNarrowCarrier() holds a position in exactly: its 32-bit integer
// carrier under an integral walk, the float compute type's exact integers (+-2^(mantissa bits + 1)) under a float one.
inline ExprBound narrowPositionCarrierRange(int integerWidth, DataType boundCompute) {
  if (integerWidth != 0) return {-std::ldexp(1.0, 31), std::ldexp(1.0, 31) - 1.0};
  const double exact = std::ldexp(1.0, elementTypeInfo(boundCompute).mantissaBits + 1);
  return {-exact, exact};
}

// The whole-space token programs' INDEX domain on a positionsOnNarrowCarrier() lane (TokenTensorPrograms.h,
// token_stage::tokenIndexCarrierProof; ruling 9d1202aa): whether every value the domain holds lies within
// narrowPositionCarrierRange's integral carrier, so the domain is held on that carrier (INT32) exactly. The domain
// holds token keys only: the columns 0 .. vocab - 1 and the absent-column sentinel vocab (firstOf's
// select(P, column, V)), the row coordinates 0 .. rows - 1, the sequence positions 0 .. sequence - 1, a history's
// per-column counts 0 .. historyLength, and the INT32 runtime offset, stop ids and mask words; the history ids it also
// holds are proven of a type of at most 32 signed bits by the caller. Every non-negative key is then at most one of
// the four extents, so the proof is that each lies strictly below the carrier's greatest integer: the sentinel vocab
// never equals that extreme, as narrowPositionCarrierSentinel requires of a real position. The per-call seed is not
// in the domain: STEP_SEED is staged as its two UINT32 words (RowDispatchRuntimeState.cpp scalarBytes). Without the
// proof the domain is INT64, and no INT64 value is converted onto the carrier.
inline bool tokenKeysOnNarrowPositionCarrier(LongType vocab, LongType rows, LongType sequence, LongType historyLength) {
  const ExprBound carrier = narrowPositionCarrierRange(32, DataType::INT32);
  const auto strictlyInside = [&carrier](LongType key) {
    return key >= 0 && static_cast<double>(key) < carrier.hi;
  };
  return strictlyInside(vocab) && strictlyInside(rows) && strictlyInside(sequence) && strictlyInside(historyLength);
}

// THE sentinel rule of a position-carrier infinity (matchPositionProgram's +inf / -inf beside REDUCE_POSITION, its
// finalize threshold, positionCarrierFoldValue's start and pad) on a lane that declared positionsOnNarrowCarrier():
// the carrier's own greatest (+inf) or least (-inf) exact integer, so the sentinel orders after (before) every
// position exactly as the infinity does, and the carrier holds it:
//   - an integral walk's INT32 carrier: exactly INT32_MAX (2147483647) and INT32_MIN (-2147483648), and the walk is
//     admitted only when the dispatch's position limit is < INT32_MAX;
//   - a float walk's FLOAT32 carrier: exactly +2^24 and -2^24 (16777216, exactly representable), admitted only when
//     the limit is < 2^24.
// A sentinel only orders: every position is proven strictly below the greatest (checkComposedExprLane) and at or
// above 0, so no position equals either, and the finalize maps a surviving sentinel to native's no-match -1. The extreme is a fact of the carrier's type, never of an extent
// (ADR-0194 section 6). Every other lane keeps INT64's extremes (reducePositionCarrierBits).
inline ExprLiteral narrowPositionCarrierSentinel(ExprLiteral literal, bool greatest, const ExprBound& carrier) {
  const double value = greatest ? carrier.hi : carrier.lo;
  literal.value = value;
  literal.bits = static_cast<uint64_t>(static_cast<int64_t>(value));
  return literal;
}

// Gather `ordinal`'s stored value as `target` holds it (UNKNOWN: the walk's compute type as ExprGatherSources /
// the MAP plan states; non-UNKNOWN: a scoped node's own computeType, converted directly from stored storage without
// widening through an ambient float compute type).
template <typename Value>
using ExprGatherConversion = std::function<Value(int32_t ordinal, const Value& stored, DataType target)>;

// What typeExprWalk is told about the walk it types, beyond the graph: everything a held type depends on
// that the graph alone does not say.
//  - compute / integerWidth: the lane's boundCompute() and integerWidth() (0: a float walk). The compute
//    type is the held type of every ordinary value the graph does not otherwise decide.
//  - inputHeld / inputRaw: per INPUT ordinal, the type the caller declares it holds the value in when it binds
//    it to the walk, UNKNOWN for an input the caller states nothing about (held in the compute type by
//    assumption). A declared type is DECIDED: the caller states it, so the verifier reads it. `inputRaw` is 1
//    where the declaration is a raw predicate (ExprRawInputs: a selection condition read in its storage type),
//    which no promotion converts; every other declared input (ExprInputTypes) takes part in the walk's
//    promotions like any value. An INPUT_GATHER of an ordinal the caller declares holds that type too: a MAP row
//    converts a gathered value by its plan's own per-input conversion.
//  - gather: the stored type of every INPUT_GATHER operand (activeExprGatherSources()). A gathered value holds
//    the compute type when the walk widens it (gatherWidening) and its stored type otherwise; both are decided.
//  - loopSlots / loopSlotDecided: for the body of a BOUNDED_LOOP, the held type of each LOOP_CARRIED slot
//    (the held type of its initial value in the enclosing walk) and whether that type is decided. Empty
//    for any other graph. loopBodyTypeBinding builds them.
struct ExprTypeBinding {
  DataType compute = DataType::UNKNOWN;
  int integerWidth = 0;
  ExprInputTypes inputHeld;
  std::vector<uint8_t> inputRaw;
  const ExprGatherSources* gather = nullptr;
  std::vector<DataType> loopSlots;
  std::vector<uint8_t> loopSlotDecided;

  bool integral() const { return integerWidth != 0; }
};

// The typed walk (KernelExprTyping.cpp), the second phase of the walk plan. Over `body` -- the composed
// body a lane walks -- whose planExprWalk plan is `plan` (which must be ok()), one ascending pass fills
// plan.heldType / operandType / heldDecided (ExprWalkPlan) and verifies them. It models the shared promotions
// exactly and invents none: a computeType scope converts its numeric operands into the scope type
// (NodePolicyTemplates.h's ScopedComputeNodePolicy), a position is INT64 whatever it is mixed with, a raw
// predicate stays in its storage type, an unscoped node of an INTEGRAL walk converts nothing, an unscoped
// STORAGE_ROUND of a float walk reads its operand as held and holds the walk's compute type (KernelExpr.h:
// round to the storage dtype, return to the compute dtype), and every other node holds the common type of its
// operands where they agree, else the walk's compute. An explicit CONVERT is consumed as its target; none is
// ever inserted. A program is rejected only where no conversion is defined or no implicit one is allowed, and
// only over decided types (ExprWalkPlan::heldDecided):
//  - a conversion with no defined rule (conversionRuleOf UNDEFINED): a CONVERT, a scope entry, a promotion, a
//    STORAGE_ROUND's return into the walk's compute type;
//  - an unscoped node of an INTEGRAL walk whose decided operands hold different types (a SELECT's arms, a
//    comparison's operands, a shift count and its value, bitwise and arithmetic operands);
//  - an unscoped SELECT or comparison of a FLOAT walk whose decided operands hold different types, an operand a
//    computeType scope produced excepted: a scope or a position records the promotion its consumer realizes,
//    and nothing else differs without an explicit CONVERT;
//  - an integer-only op over a decided operand that is not an integer;
//  - a BITCAST whose operand has no same-width pattern of the opposite kind (not 16, 32 or 64 bits, or BOOL);
//  - a BOUNDED_LOOP body whose carried slot, initial value or returned value disagree on type or booleanness.
// A rejection sets plan.error (naming the node index, its op and the two types) and plan.errorNode.
void typeExprWalk(const ExprGraph& body, ExprWalkPlan& plan, const ExprTypeBinding& binding);

// The binding the body of BOUNDED_LOOP node `loopNode` of `graph` is typed under, from the enclosing walk's
// binding `outer` and typed plan `plan`: the loop node's own computeType as the body's compute (else the
// enclosing compute), and each carried slot typed by the held type of its initial value. Admission
// (checkComposedExprLane) and emission (emitExpr's loopStep) both derive it here.
ExprTypeBinding loopBodyTypeBinding(const ExprTypeBinding& outer, const ExprGraph& graph, const ExprWalkPlan& plan,
                                    int32_t loopNode);

// Whether a lane value that tells its own type as `actual` holds the type the typed plan holds its node in, `held`
// (ADR-0161): the same type, or a pair the lane's register cannot tell apart. The pairs are the integer registers,
// which carry a width and no more:
//  - a signless iN is every integer of N bits, so a lane answers the signed integer of its width, and an integer
//    `held` of that width is held by it;
//  - BOOL is its 1-bit truth value (answered BOOL) or its storage byte, and an FP8 value is its byte code, so an
//    8-bit integer holds `held` BOOL, FLOAT8 and FLOAT8_E5M2.
// Every other pair differs in kind or width -- a float where `held` is an integer, f32 where `held` is f16, an i32
// where `held` is f32 -- and a lane that holds one has returned a type other than the plan's. UNKNOWN on either
// side states nothing, so it holds. The one statement of the rule: the post-emission cross-check
// (requireHeldValueType) and the node policy's result conversion (NodePolicyTemplates.h) both read it.
inline bool exprValueHoldsType(DataType actual, DataType held) {
  if (actual == held || actual == DataType::UNKNOWN || held == DataType::UNKNOWN) return true;
  const ElementTypeInfo& have = elementTypeInfo(actual);
  const ElementTypeInfo& want = elementTypeInfo(held);
  if (!have.isInteger()) return false;
  if (want.isInteger()) return have.storageBits == want.storageBits;
  const bool byteCode = want.isBool() || (want.isFloat() && want.storageBits == 8);
  return byteCode && have.storageBits == 8;
}

// The per-node float-environment admission (DeviceProfile.h's
// FloatEnvironment) of node `node` of `graph`, a FLOAT-compute walk's
// composed body, on `device`: empty, or why `laneName` cannot emit the node
// there. Declines, and only these:
//  - comparisons flush and the lane cannot decide them on bit patterns
//    (`comparesOnBits` false): CMP_*, TRUTH, MIN, MAX;
//  - arithmetic flushes subnormals or signed zero is not preserved: BITCAST of
//    a computed float (anything but a stored value -- an INPUT, SCALAR_PARAM,
//    CONST_F or a SELECT between stored values);
//  - signed zero is not preserved: DIV whose divisor is not a nonzero CONST_F,
//    POW whose exponent is not a CONST_F or is a negative odd integer, ATAN2;
//  - infinities / NaNs are not preserved: every node but data movement,
//    logical ops, comparisons / TRUTH and the loop bookkeeping.
// Every other op is admitted under the device's declared numeric properties
// (floatEnvironmentNumericProperties). checkExprLane asks it for every
// reachable node of a FLOAT walk while a device is active.
std::string floatEnvironmentNodeRejection(const DeviceProfile& device, const ExprGraph& graph, int32_t node,
                                          bool comparesOnBits, const char* laneName);

namespace detail {

// The bit-pattern predicate primitives a lane offers the central walk for a
// device whose comparisons flush (FloatEnvironment::
// comparisonsPreserveSubnormals): a lane provides
//   auto exprConversionLane();                    // its ConversionLane
//                                                 // (ConversionCompositions.h)
//   DataType exprValueType(const Value&) const;   // the type a value holds
//   static <conversion value> exprConversionValue(const Value&);
// and the walk then emits every float CMP_* and TRUTH through
// composeIeeeCompareBits / composeTruth instead of the lane's statement. The
// lane supplies primitives only; the algorithm and the decision are central.
template <typename Lane, typename = void>
struct LaneBitPredicates : std::false_type {};
template <typename Lane>
struct LaneBitPredicates<
    Lane, std::void_t<decltype(std::declval<Lane&>().exprConversionLane()),
                      decltype(std::declval<const Lane&>().exprValueType(std::declval<const typename Lane::Value&>())),
                      decltype(Lane::exprConversionValue(std::declval<const typename Lane::Value&>()))>>
    : std::true_type {};

// A lane whose lowering legalizes a type (DeviceProfile.h's TypeLegalization, ADR-0184) holds a value of that type in
// another representation: a DOUBLE as the uint64 array of its IEEE binary64 bit pattern (FP64_SOFT_EXACT). Its
// exprValueType keeps answering the representation (the bit-pattern predicates above read it for the width of the bits
// they decide on), and it declares
//   bool exprValueCarries(DataType actual, DataType held) const;
// whether a value whose representation tells `actual` stands for the type the typed plan holds the node in, `held`.
// A lane without it holds only what exprValueHoldsType states.
template <typename Lane, typename = void>
struct LaneCarriesValueTypes : std::false_type {};
template <typename Lane>
struct LaneCarriesValueTypes<
    Lane, std::enable_if_t<std::is_same_v<decltype(std::declval<const Lane&>().exprValueCarries(DataType::UNKNOWN,
                                                                                               DataType::UNKNOWN)),
                                          bool>>> : std::true_type {};

// A lifted lane (SimtTokens.h's SimtLane) forwards every node to its inner
// scalar lane's table, which emits the comparison: its admission answers for
// the inner lane.
template <typename Lane, typename = void>
struct LaneInnerBitPredicates : std::false_type {};
template <typename Lane>
struct LaneInnerBitPredicates<Lane, std::void_t<decltype(std::declval<const Lane&>().simtInner())>>
    : LaneBitPredicates<std::decay_t<decltype(std::declval<const Lane&>().simtInner())>> {};

inline bool exprOpIsFloatPredicate(ExprOp op) {
  switch (op) {
    case ExprOp::CMP_LT:
    case ExprOp::CMP_LE:
    case ExprOp::CMP_GT:
    case ExprOp::CMP_GE:
    case ExprOp::CMP_EQ:
    case ExprOp::CMP_NE:
    case ExprOp::TRUTH: return true;
    default: return false;
  }
}

// True when the walk emits `args.node` through the central bit-pattern
// predicate rather than the lane's statement: a float walk's comparison or
// truth test of float operands on a device whose comparisons flush. Only a
// float flushes, and the bit-pattern composition (composeIeeeCompareBits /
// composeTruth over a float type) is defined on floats alone: an integer or
// BOOL operand -- every node of a BOOL-compute walk, whose width reads 0 like a
// float walk's (emitNode's integralStorageRound note), or a float walk's
// comparison of integer coordinates or positions (crelu's halves,
// matrix_set_diag's diagonal) -- is compared exactly by the lane's own
// statement. A float the lane holds in another representation reads as that
// representation here (exprValueType), so it stays with the lane's statement
// too (predicateOperandsCarried).
template <typename Lane>
bool routesPredicateOnBits(const Lane& lane, const ExprStatementArgs<typename Lane::Value>& args) {
  if (lane.integerWidth() != 0 || !exprOpIsFloatPredicate(args.node.op) || !activeDeviceComparisonsFlush())
    return false;
  if (args.node.op == ExprOp::TRUTH) {
    const DataType raw = args.rawTruthinessOf(args.node.a);
    return elementTypeInfo(raw != DataType::UNKNOWN ? raw : lane.exprValueType(*args.a)).isFloat();
  }
  return elementTypeInfo(lane.exprValueType(*args.a)).isFloat() &&
         elementTypeInfo(lane.exprValueType(*args.b)).isFloat();
}

// True when an operand of the float predicate `args.node` is a float the lane holds in another representation
// (LaneCarriesValueTypes: a DOUBLE as its uint64 binary64 pattern). The bit-pattern comparison reads each operand's
// representation as the float it is (exprValueType), which a carried value is not, and the lane's own comparison of one is
// exact already: it runs on integer words, which no device flushes. The walk leaves such a predicate to the lane's
// statement.
template <typename Lane>
bool predicateOperandsCarried(const Lane& lane, const ExprStatementArgs<typename Lane::Value>& args) {
  if constexpr (LaneCarriesValueTypes<Lane>::value) {
    const auto carried = [&](int32_t child, const typename Lane::Value* value) {
      if (value == nullptr) return false;
      // A selection predicate read unwidened is held in its raw storage type, any other operand in the plan's.
      const DataType raw = args.rawTruthinessOf(child);
      const DataType held = raw != DataType::UNKNOWN ? raw : args.heldTypeOf(child);
      return held != DataType::UNKNOWN && elementTypeInfo(held).isFloat() &&
             lane.exprValueCarries(lane.exprValueType(*value), held);
    };
    return carried(args.node.a, args.a) || carried(args.node.b, args.b);
  } else {
    (void)lane;
    (void)args;
    return false;
  }
}

// The central bit-pattern emission of a float CMP_* / TRUTH node.
template <typename Lane>
typename Lane::Value emitPredicateOnBits(Lane& lane, const ExprStatementArgs<typename Lane::Value>& args) {
  using Value = typename Lane::Value;
  auto conversion = lane.exprConversionLane();
  if (args.node.op == ExprOp::TRUTH) {
    const DataType raw = args.rawTruthinessOf(args.node.a);
    const DataType type = raw != DataType::UNKNOWN ? raw : lane.exprValueType(*args.a);
    return Value(composeTruth(conversion, Lane::exprConversionValue(*args.a), type));
  }
  const DataType typeA = lane.exprValueType(*args.a);
  const DataType typeB = lane.exprValueType(*args.b);
  const ElementTypeInfo& infoA = elementTypeInfo(typeA);
  const ElementTypeInfo& infoB = elementTypeInfo(typeB);
  if (!infoA.isFloat() || !infoB.isFloat())
    THROW_EXCEPTION("emitPredicateOnBits: a float walk compares a value that is not a float");
  // Operands of one comparison share the compute type; a fold that presents a
  // just-loaded narrower value widens it exactly first (a 16-bit pair of
  // different formats meets in FLOAT32).
  DataType common = typeA;
  if (typeA != typeB)
    common = infoA.storageBits > infoB.storageBits   ? typeA
             : infoB.storageBits > infoA.storageBits ? typeB
                                                     : DataType::FLOAT32;
  auto a = Lane::exprConversionValue(*args.a);
  auto b = Lane::exprConversionValue(*args.b);
  if (typeA != common) a = conversion.convert(a, typeA, common);
  if (typeB != common) b = conversion.convert(b, typeB, common);
  return Value(composeIeeeCompareBits(conversion, args.node.op, a, b, common));
}

// Whether `lane`'s table can decide its float comparisons on bit patterns: it
// offers the primitives (directly or through its inner scalar lane) and maps
// BITCAST.
template <typename Lane, typename Table>
bool laneComparesOnBits(const Table& table) {
  return (LaneBitPredicates<Lane>::value || LaneInnerBitPredicates<Lane>::value) &&
         table.statement(ExprOp::BITCAST) != nullptr;
}

// classifySelectCompareIdiom's walkComputeType for a walk bound to `bound`:
// the bound compute type for a float compute type of at least 32 bits (the
// element table's FLOAT32 / DOUBLE), UNKNOWN for an INTEGRAL walk or any other
// bound type, where every computeType scope stays a boundary. The one
// statement of the rule: exprWalkComputeType and
// exprWalkComputeTypeCandidates both read it.
inline DataType exprWalkComputeTypeOf(DataType bound, bool integral) {
  if (integral) return DataType::UNKNOWN;
  const ElementTypeInfo& info = elementTypeInfo(bound);
  return info.isFloat() && info.storageBits >= 32 ? bound : DataType::UNKNOWN;
}

// classifySelectCompareIdiom's walkComputeType for `lane`'s walk.
template <typename Lane>
DataType exprWalkComputeType(const Lane& lane) {
  return exprWalkComputeTypeOf(lane.boundCompute(), lane.integerWidth() != 0);
}

// Every walk compute type a lane's walk can bind: UNKNOWN (an INTEGRAL walk, or
// a bound type exprWalkComputeTypeOf leaves unscoped) and each element type
// that rule returns as itself. A composition width does not select among them:
// a lane that exposes no computeWidth() reports integerWidth(), which is 0 for
// every float walk, so one composed body is walked under whichever float type
// the lane is bound to.
inline std::vector<DataType> exprWalkComputeTypeCandidates() {
  std::vector<DataType> candidates{DataType::UNKNOWN};
  for (int kind = 1; kind < kElementKindCount; ++kind) {
    const DataType type = dataTypeOf(static_cast<ElementKind>(kind));
    if (exprWalkComputeTypeOf(type, false) == type) candidates.push_back(type);
  }
  return candidates;
}

// Uses of each node of `graph`: every a/b/c operand reference plus every
// declared output. "No consumer anywhere else in the graph" is a structural
// property of the whole body, independent of which nodes a walk reaches.
inline std::vector<int32_t> exprUseCounts(const ExprGraph& graph) {
  const auto& nodes = graph.nodes();
  std::vector<int32_t> useCount(nodes.size(), 0);
  for (const ExprNode& node : nodes) {
    if (node.a >= 0) useCount[static_cast<size_t>(node.a)]++;
    if (node.b >= 0) useCount[static_cast<size_t>(node.b)]++;
    if (node.c >= 0) useCount[static_cast<size_t>(node.c)]++;
  }
  for (int32_t k = 0; k < graph.outputCount(); ++k) {
    const int32_t outIndex = graph.outputIndex(k);
    if (outIndex >= 0) useCount[static_cast<size_t>(outIndex)]++;
  }
  return useCount;
}

// One SELECT-over-CMP fold decision (ExprLaneTable::selectIdiomFold).
struct SelectIdiomFold {
  SelectCompareIdiom kind = SelectCompareIdiom::NONE;  // NONE: the SELECT does not fold
  int32_t x = -1;     // the idiom call's operands: the SELECT's own onTrue/onFalse children
  int32_t y = -1;
  int32_t cond = -1;  // the CMP child the fold drops
  bool folds() const { return kind != SelectCompareIdiom::NONE; }
};

}  // namespace detail

// A lane that declares ExprLaneTable::supplyUncomputablePrecision() (below)
// uses this, never hand-written text, so a node whose compute DataType the
// lane's native primitives cannot run at makes the WHOLE SLOT a native region
// (RowDispatchTemplates.h's suppliedTokenOf recognizes this exact text)
// instead of an outright rejection -- the same "whole-slot native, not
// mid-graph" contract ExprLaneTable::supply(ExprOp) already has for one
// primitive, just keyed by type instead of by op. A lane that has not
// declared the capability must keep returning a plain rejection string; this
// helper is simply unused there.
// The helper shares a fixed, detail-independent marker so
// RowDispatchTemplates.h's suppliedTokenOf can recognize the sentinel without
// re-deriving which DataType produced it (the parenthesized detail is for
// diagnostics only, never matched on).
inline const char* uncomputablePrecisionMarker() { return " supplies uncomputable precision from the native kernel"; }
inline RouteVerdict admissionSuppliesComputeType(const char* laneName, DataType type) {
  return RouteVerdict::supply(RouteCause::SUPPLY_PRECISION,
                              std::string(laneName) + uncomputablePrecisionMarker() + " (" +
                                  DataTypeUtils::asString(type) + ")");
}

// A lane type provides:
//   using Value = ...;               // default-constructible backend value
//   int inputCount() const;          // INPUT ordinals the invocation binds
//   int scalarCount() const;         // SCALAR_PARAM ordinals it binds
//   int integerWidth() const;        // bit width (8/16/32/64) of the current
//                                     // INTEGRAL compute type, 0 when the
//                                     // lane's compute type is not integral
//                                     // (or the lane never represents one)
//   DataType boundCompute() const;   // the compute type bindTypes bound
//                                     // (LaneTypes::compute), as bound
//   double scalarValue(int) const;   // SCALAR_PARAM ordinal's bound value
// The walk resolves every literal and comparison domain from these
// (ExprStatementArgs::literal / compare); a lane never re-derives either.
template <typename Lane>
class ExprLaneTable {
 public:
  using Value = typename Lane::Value;
  using Statement = Value (*)(Lane&, const ExprStatementArgs<Value>&);
  // Empty when the lane admits the node in its current invocation, otherwise
  // the reason it cannot (e.g. no exact primitive for the compute type).
  using Admission = RouteVerdict (*)(const Lane&, const ExprNode&);
  using NodeStatement = Value (*)(Lane&, const ExprStatementArgs<Value>&, Statement);
  using NodeAdmission = RouteVerdict (*)(const Lane&, const ExprNode&, Admission);

  // Explicit opt-in: annotated graphs fail admission on lanes that have not
  // implemented primitive precision/contraction scopes. A typed lane may
  // additionally normalize every node's incoming edges: an unannotated node
  // inherits the walk's compute type, not an annotated child's compute type.
  ExprLaneTable& nodePolicy(NodeStatement statement, NodeAdmission admission, bool everyNode = false) {
    if (sealed_ || !statement || !admission) THROW_EXCEPTION("invalid KernelExpr node-policy adapter");
    nodeStatement_ = statement;
    nodeAdmission_ = admission;
    policyEveryNode_ = everyNode;
    return *this;
  }
  // True for the one node the walk resolves instead of the lane (emitNode and
  // checkComposedExprLane ask the same question): STORAGE_ROUND under the
  // row's INTEGRAL (or BOOL) compute, not inside a node's own float scope.
  static bool integralStorageRound(const Lane& lane, const ExprNode& node) {
    return node.op == ExprOp::STORAGE_ROUND && node.computeType == DataType::UNKNOWN &&
           (lane.integerWidth() != 0 || lane.boundCompute() == DataType::BOOL);
  }
  Value emitNode(Lane& lane, const ExprStatementArgs<Value>& args) const {
    noteEmittedExprOp(args.node.op, false);
    const EmittingPrimitiveScope emitting("EXPR", exprOpName(args.node.op), lane.boundCompute(), lane.integerWidth());
    // STORAGE_ROUND under INTEGRAL compute is resolved here, never by a lane's
    // statement. KernelExpr.h's INTEGRAL contract makes it a function-boundary
    // narrowing to the value's storage; every producer of an INTEGRAL body
    // states that narrowing itself, before any lane walks the body
    // (composeIntegralPromotionGraph: describeMap for a MAP row,
    // positionProgramOf for an arithmetic sequence), so the node a walk still
    // meets is over a storage C++ does not promote -- the value's compute type
    // -- and is the identity. composeStorageRound takes a float compute type
    // only; a lane has no conversion to make here and none decides this.
    // BOOL compute is integral whatever width the lane reports for it
    // (composedBody). A node annotated with its own precision (computeType)
    // is a float scope inside the row, entered by the lane's node policy
    // below: it is not under the row's integer compute and keeps the lane's
    // float STORAGE_ROUND.
    if (integralStorageRound(lane, args.node)) return *args.a;
    // A device whose comparisons flush subnormals (FloatEnvironment): every
    // float CMP_* / TRUTH is decided on bit patterns by the central
    // composition, never by the lane's own comparison. checkExprLane admitted
    // the node only for a lane that offers the primitives.
    if constexpr (detail::LaneBitPredicates<Lane>::value) {
      if (detail::routesPredicateOnBits(lane, args) && !detail::predicateOperandsCarried(lane, args))
        return detail::emitPredicateOnBits(lane, args);
    }
    const auto original = statement(args.node.op);
    // BOUNDED_LOOP carries loopCap/loopInitial/loopStep/loopOutputs instead
    // of the a/b/c operand triple every other op has (ExprStatementArgs's
    // own doc comment; KernelExprMath.cpp's composeIgammaSeries/
    // composeIgammaContinuedFraction, the only current producers). A lane's
    // node-policy wrapper (e.g. CpuKernelExprLane.cpp's emitNodePolicy,
    // VulkanOpLowerings.cpp's emitVulkanNodePolicy, NvrtcKernelExprLane.h's
    // nvNodePolicy) exists to rescope a/b/c operands and the lane's own
    // compute-precision field into this node's annotated width, then hands
    // the Statement either a *copy* of the lane (precision-scoped, but a
    // different object from the one the walk is iterating with) or a
    // rebuilt args (reconstructed from only {node, a, b, c, booleanResult,
    // values}, silently default-constructing right over the loop fields).
    // BOUNDED_LOOP's own Statement (e.g. kexprBoundedLoop, nvBoundedLoop)
    // calls args.loopStep to evaluate the loop body, which recurses back
    // into this same emitExpr walk closed over the *caller's* original lane
    // reference (KernelExprEmitter.h's own emitExpr, a few hundred lines
    // below) -- not whatever copy a node-policy wrapper constructed. A
    // precision scope the wrapper applied to its copy would therefore never
    // reach the loop body's own nodes, and a reconstructed args would leave
    // the Statement with no loop to open at all. BOUNDED_LOOP has no a/b/c
    // operands to rescope in the first place -- the loop body's own nodes
    // get their own per-node policy individually as loopStep's recursive
    // emitExpr walks them -- so it always calls the lane's Statement
    // directly, with the untouched lane and args, instead of through
    // nodeStatement_. The Statement itself is responsible for forcing (and
    // restoring) whatever precision-scope field the lane type uses around
    // its own args.loopStep calls, exactly the way the bypassed wrapper
    // would have scoped an ordinary node.
    if (args.node.op == ExprOp::BOUNDED_LOOP) return original(lane, args);
    if (policyEveryNode_ || args.node.computeType != DataType::UNKNOWN || args.node.noContraction)
      return nodeStatement_(lane, args, original);
    return original(lane, args);
  }

  // Supplier (a): the backend's own exact primitive. `vendorOp` optionally names the vendor op the statement
  // translates to ("ov::op::v1::Add", "dnnl::graph::op::kind::Add", "ANEURALNETWORKS_ADD",
  // "arm_compute::NEArithmeticAddition"): table data the vendor op list reports (vendorOp(op),
  // formatDelegationVendorOpListReport, DelegationVendorOpList.h). The table keeps its own copy; null or empty
  // names none.
  ExprLaneTable& map(ExprOp op, Statement statement, Admission admission = nullptr, const char* vendorOp = nullptr) {
    Entry& entry = assign(op);
    if (statement == nullptr) THROW_EXCEPTION("KernelExpr lane maps an op to a null statement");
    entry.statement = statement;
    entry.admission = admission;
    if (vendorOp != nullptr) entry.vendorOp = vendorOp;
    return *this;
  }

  // A map()'d op whose admission predicate can decline per-invocation (a
  // NumericsPermission gate, not a structural/device-capability mismatch):
  // when it does, and this lane hostsNativeRegions(), legality() reports the
  // SAME native-supply sentinel a plain supply()'d op reports instead of
  // rejecting the whole row -- the admission outcome for this op is typed
  // (ADMIT when the predicate passes, SUPPLY when it declines and this flag
  // is set, DECLINE otherwise), not inferred from text. suppliedTokenOf
  // (RowDispatchTemplates.h) is the one other place that must recognize the
  // same op: its own gate reads suppliesOnDecline(op) below rather than
  // re-deriving this flag from the admission string. Requires a prior
  // map(op, statement, admission) with a real predicate -- an op with no
  // per-invocation decline path should just supply() outright.
  ExprLaneTable& supplyOnAdmissionDecline(ExprOp op) {
    const int ordinal = static_cast<int>(op);
    if (ordinal < 0 || ordinal >= kExprOpCount)
      THROW_EXCEPTION("KernelExpr lane marks an unknown op supplyOnAdmissionDecline");
    if (sealed_) THROW_EXCEPTION("KernelExpr lane table is already sealed");
    Entry& entry = entries_[ordinal];
    if (!entry.assigned || entry.statement == nullptr || entry.admission == nullptr)
      THROW_EXCEPTION(
          "supplyOnAdmissionDecline requires a prior map(op, statement, admission) with a real predicate");
    entry.supplyOnDecline = true;
    return *this;
  }
  // True when supplyOnAdmissionDecline(op) was declared: a DECLINE verdict
  // from this op's own admission predicate is a native-region SUPPLY
  // outcome, not an outright row rejection.
  bool suppliesOnDecline(ExprOp op) const { return entries_[static_cast<int>(op)].supplyOnDecline; }

  // Supplier (b): the shared composition (exprComposition), expanded before
  // the walk so the lane emits the ops it composes into. May be combined
  // with supply() on the SAME op through assignForDual's layering, but
  // nativeWholeSlotRow() (below) is the one lane-independent, correctly
  // behaved way to do that combination now -- see its own doc comment for
  // why a bare compose()+supply() pair cannot tell a top-level occurrence
  // from a nested one.
  ExprLaneTable& compose(ExprOp op) {
    if (exprComposition(op) == nullptr) {
      const std::string message =
          std::string("KernelExpr lane composes ") + exprOpName(op) + ", which has no shared composition";
      THROW_EXCEPTION(message.c_str());
    }
    assignForDual(op, /*wantCompose=*/true).composed = true;
    return *this;
  }

  // U4 unit 2: the dtype-keyed sibling of compose(). The op keeps its own
  // mapped statement at every compute type EXCEPT the ones declared here,
  // where composedBody() expands the shared composition instead (StableHLO
  // DOUBLE: XLA's elementary functions are not bit-exact with native's libm;
  // the composition is). Requires a prior map(op, statement) -- the
  // narrow-compute path IS that statement. The shared composition body is
  // compute-type-independent, so seal() audits the op's reach (cycle-free,
  // every leaf mapped) exactly as compose()'s.
  ExprLaneTable& composeAtCompute(ExprOp op, DataType compute) {
    if (exprComposition(op) == nullptr) {
      const std::string message = std::string("KernelExpr lane composes ") + exprOpName(op) +
                                  " at a compute type, which has no shared composition";
      THROW_EXCEPTION(message.c_str());
    }
    if (compute == DataType::UNKNOWN)
      THROW_EXCEPTION("KernelExpr lane composes at an UNKNOWN compute type");
    const int ordinal = static_cast<int>(op);
    if (ordinal < 0 || ordinal >= kExprOpCount)
      THROW_EXCEPTION("KernelExpr lane composes an unknown op at a compute type");
    if (sealed_) THROW_EXCEPTION("KernelExpr lane table is already sealed");
    const Entry& entry = entries_[ordinal];
    if (!entry.assigned || entry.statement == nullptr)
      THROW_EXCEPTION(
          "composeAtCompute requires a prior map(op, statement): the narrow-compute path is that statement");
    auto& keyed = composedAt_[ordinal];
    if (std::find(keyed.begin(), keyed.end(), compute) == keyed.end()) keyed.push_back(compute);
    return *this;
  }

  // The per-node decision the composition machinery applies: compose()
  // declared the op, or composeAtCompute() declared `nodeCompute` (the
  // invocation `width` stands in when the node left its compute type unset,
  // mapped 64->DOUBLE / 32->FLOAT32 / 16->HALF; otherwise no compose -- the
  // flat mask alone decides).
  bool composesAtCompute(ExprOp op, DataType nodeCompute, int width) const {
    const auto& keyed = composedAt_[static_cast<size_t>(op)];
    if (keyed.empty()) return false;
    DataType effective = nodeCompute;
    if (effective == DataType::UNKNOWN)
      effective = width == 64   ? DataType::DOUBLE
                  : width == 32 ? DataType::FLOAT32
                  : width == 16 ? DataType::HALF
                                : DataType::UNKNOWN;
    if (effective == DataType::UNKNOWN) return false;
    return std::find(keyed.begin(), keyed.end(), effective) != keyed.end();
  }

  // Whether the table declared ANY dtype-keyed composition: composedBody()
  // threads the per-node thunk only then, so a table without one keeps the
  // flat-mask path byte-for-byte.
  bool composedAtAny() const {
    for (const auto& keyed : composedAt_)
      if (!keyed.empty()) return true;
    return false;
  }

  // The per-node context threaded through composeExprGraph/toFixpoint's
  // defaulted ComposedAtNode parameter (KernelExprMath.h).
  struct ComposedAtContext {
    const ExprLaneTable* table;
    const uint8_t* flat;     // wholeSlotMask(graph).data(), kExprOpCount entries
    const ExprGraph* graph;  // for the whole-slot top-level-output exemption
  };

  // The ComposedAtNode thunk: the flat mask (already carrying wholeSlotMask's
  // output exemption) OR the dtype-keyed set, whose per-graph exemption is
  // applied here -- a wholeSlotNative op that is the CURRENT graph's own
  // sole-occurrence output stays unexpanded at the keyed compute too.
  static bool composedAtThunk(void* composedAtContext, ExprOp op, DataType nodeCompute, int width) {
    const auto* ctx = static_cast<const ComposedAtContext*>(composedAtContext);
    if (ctx == nullptr || ctx->table == nullptr) return false;
    const auto ordinal = static_cast<size_t>(op);
    bool composed = ctx->flat != nullptr && ordinal < kExprOpCount && ctx->flat[ordinal] != 0;
    if (!composed && ctx->table->composesAtCompute(op, nodeCompute, width)) composed = true;
    if (!composed) return false;
    if (!ctx->table->entries_[ordinal].wholeSlotNative || ctx->graph == nullptr) return true;
    const auto& nodes = ctx->graph->nodes();
    for (int32_t k = 0; k < ctx->graph->outputCount(); ++k) {
      if (nodes[static_cast<size_t>(ctx->graph->outputIndex(k))].op != op) continue;
      const auto occurrences = std::count_if(nodes.begin(), nodes.end(),
                                             [op](const ExprNode& node) { return node.op == op; });
      return occurrences != 1;
    }
    return true;
  }

  // Supplier (c): the native kernel. The walk never emits `op` as a plain
  // node unless it is ALSO compose()d (above); a slot whose template walk
  // reaches a supply()-only op is the backend's native slot region instead
  // (slotSuppliedOp, KernelTemplates.h).
  ExprLaneTable& supply(ExprOp op) {
    if (leafBoundByLane(op)) THROW_EXCEPTION("KernelExpr lane supplies a leaf, which the lane itself binds");
    assignForDual(op, /*wantCompose=*/false).supplied = true;
    return *this;
  }

  // Supplier (d): no supplier. The terminal answer of a vendor op list (delegatingVendorOps() below): the vendor
  // implements no primitive for `op`, and `reason` says what it lacks. A slot whose walk reaches `op` declines on
  // this lane (legality(): PRIMITIVE_REJECTED) and runs wherever else it is admitted; nothing is supplied. It is
  // legal on a composite op too, where it states the outcome seal() would otherwise derive from the op's reach
  // (supply() on a composite stays illegal). On any other table seal() refuses it, because a lane that is not a
  // vendor op list implements every ExprOp. `reason` must outlive the table.
  ExprLaneTable& reject(ExprOp op, const char* reason) {
    if (reason == nullptr || reason[0] == '\0') THROW_EXCEPTION("KernelExpr lane rejects an op without a reason");
    if (leafBoundByLane(op)) THROW_EXCEPTION("KernelExpr lane rejects a leaf, which the lane itself binds");
    assign(op).rejection = reason;
    return *this;
  }

  // One declaration, lane-independent, for an op whose native whole-tensor
  // primitive is not guaranteed bit-equal to its own shared composition (e.g.
  // MLX's mx::exp versus composeExpCodyWaite): a TOP-LEVEL occurrence of `op`
  // -- one of `graph`'s own output nodes, the entire slot's authored program,
  // never a node introduced while expanding a DIFFERENT composed op's body --
  // stays on this lane's native kernel exactly the way supply(op) alone
  // always has, while a NESTED occurrence composeExprGraphToFixpoint
  // introduces by expanding that OTHER op (e.g. erfTail's own EXP node,
  // KernelExprMath.cpp, when expanding ERF/ERFC) still expands through op's
  // own shared composition exactly the way compose(op) alone always has.
  // composedBody() (below) is what actually tells top-level from nested --
  // it clears `op` out of the mask it hands composeExprGraphToFixpoint only
  // when `op` is one of the CURRENT graph's own outputs, never globally --
  // and legality() reports the surviving output node through entry.supplied
  // (checked before entry.composed for exactly this reason). A plain
  // compose(op).supply(op) pair does not get either of those: before this
  // declaration existed, composeExprGraphToFixpoint expanded a dual op
  // wherever it appeared, with no top-level/nested distinction at all, so
  // only use compose()+supply() for something else (if anything still needs
  // it) -- never as a substitute for this one. Requires op to have a
  // registered composition; an op with no native whole-tensor primitive at
  // all should just compose(), never declare this.
  ExprLaneTable& nativeWholeSlotRow(ExprOp op) {
    if (exprComposition(op) == nullptr) {
      const std::string message = std::string("KernelExpr lane declares nativeWholeSlotRow for ") +
                                   exprOpName(op) + ", which has no shared composition";
      THROW_EXCEPTION(message.c_str());
    }
    Entry& entry = assign(op);
    entry.composed = true;
    entry.supplied = true;
    entry.wholeSlotNative = true;
    return *this;
  }

  // Declares that a node this lane cannot compute at its required compute
  // DataType -- a per-node NodeAdmission/Admission
  // hook's own decision, e.g. OpenVINO's admitOpenVinoNodePolicy declining a
  // DOUBLE node on an FP32-only plugin -- makes the WHOLE SLOT a native
  // region instead of an outright rejection, the same way supply(ExprOp)
  // already does for one primitive. Declare only on a lane that actually
  // hosts native regions (LaneTableTraits::nativeRegions != nullptr): a lane
  // with no native-region fallback at all has nowhere for such a slot to go,
  // and must keep a plain rejection. A hook on a lane that declares this must
  // build its text with admissionSuppliesComputeType()
  // (above) instead of hand-written wording, so suppliedTokenOf
  // (RowDispatchTemplates.h) recognizes it; a hook that intends a real,
  // unconditional decline (e.g. a node/lane width mismatch that signals an
  // upstream bug, not a hardware limitation) must keep its plain text
  // regardless of this declaration -- the capability only changes what
  // suppliedTokenOf recognizes, never which hooks must use it.
  ExprLaneTable& supplyUncomputablePrecision() {
    if (sealed_) THROW_EXCEPTION("KernelExpr lane table is already sealed");
    suppliesUncomputablePrecision_ = true;
    return *this;
  }
  bool suppliesUncomputablePrecision() const { return suppliesUncomputablePrecision_; }

  // Declares whether this lane hosts a native-region mechanism
  // (LaneTableTraits::nativeRegions != nullptr, KernelTemplates.h;
  // DeviceProfile::hostsNativeRegions names the same fact there) for
  // seal()'s own composite-outcome DERIVATION (see ensureCompositeOutcome
  // below): when a composite op (exprComposition(op) != nullptr) is left
  // entirely unassigned -- no map()/compose()/supply()/reject() call at
  // all -- seal() derives COMPOSE if the op's transitive reach bottoms out
  // in primitives this lane already maps (or itself composes/derives),
  // SUPPLY if some leaf in that reach is unreachable but this declaration
  // is true (the op becomes one more native-region node, by design -- the
  // same ADR-0141 mechanism a hand-declared supply() always ran through),
  // or REJECT (naming the first unreachable leaf) when this declaration
  // is false. A lane that leaves every composite op
  // explicitly map()/compose()/supply()/reject()'d never reaches the
  // derivation path at all, so never needs to call this -- it exists for a
  // lane that stops hand-declaring outcomes a shared composition's own
  // reach already proves. Defaults to false: a lane that never calls this
  // behaves exactly as before, reporting REJECT for any composite op it
  // leaves unassigned with an unreachable leaf.
  ExprLaneTable& hostsNativeRegions(bool hosts = true) {
    if (sealed_) THROW_EXCEPTION("KernelExpr lane table is already sealed");
    hostsNativeRegions_ = hosts;
    return *this;
  }
  bool hostsNativeRegions() const { return hostsNativeRegions_; }

  // Seals this table as the vendor op list of a DELEGATION lane (LaneKind.h): the ops a vendor implements and, for
  // every other ExprOp, a stated rejection. Every op is still assigned exactly once (an unassigned op throws at
  // seal()), but reject(op, reason) -- "the vendor does not implement this" -- is a legal terminal answer, on a
  // composite op too, and seal() no longer takes a rejection, declared or derived from a composition that reaches
  // a rejected op, for an incomplete lane. supply() on a composite op stays illegal. Default off: every other
  // table seals exactly as before. KernelLane (KernelLaneTables.h) refuses the flag on a lane that is not
  // DELEGATION, and on a lane whose two tables disagree about it. Before seal().
  ExprLaneTable& delegatingVendorOps() {
    if (sealed_) THROW_EXCEPTION("KernelExpr lane table is already sealed");
    delegatingVendorOps_ = true;
    return *this;
  }
  // True when delegatingVendorOps() was declared.
  bool isVendorOpList() const { return delegatingVendorOps_; }

  // A lane-wide declaration that `type` is never emitted by any statement
  // this lane maps, composes or supplies per-op -- declared once, for a
  // whole DataType, rather than leaving every individual op to invent its
  // own decline (e.g. TPU hardware has no f64 execution unit at all, for any
  // op: StableHloKernelExprEmitter.cpp declares DataType::DOUBLE here instead
  // of a DOUBLE-specific check buried in matmul's SERIAL_FMA emission).
  // rowSuppliedOp/slotSuppliedOp (KernelTemplates.h) consult this ahead of
  // any op-specific walk: a slot computing in a lane-wide-supplied type is a
  // native slot region regardless of which op it invokes.
  ExprLaneTable& supplyType(DataType type) {
    if (sealed_) THROW_EXCEPTION("KernelExpr lane table is already sealed");
    suppliedTypes_.push_back(type);
    return *this;
  }

  // True when `supplyType(type)` was declared.
  bool suppliesType(DataType type) const {
    for (DataType supplied : suppliedTypes_)
      if (supplied == type) return true;
    return false;
  }

  // Declares, as table data, this op's capability over one DtypeClass
  // (primitive-dtype-domains.md step 1): NATIVE/PROMOTE/STORAGE_ONLY/REJECT,
  // never UNDECLARED (the default -- declare nothing to leave it). A PROMOTE
  // entry must name `promoteTo`; a REJECT or STORAGE_ONLY entry must name a
  // `reason` (the typed central check in checkComposedExprLane below reports
  // it verbatim). Does not require op to already be assigned a statement --
  // the central check looks this up for every reachable node regardless of
  // which supplier (map/compose/supply) emits it. Before seal().
  ExprLaneTable& dtypeDomain(ExprOp op, DtypeClass cls, DtypeDomainEntry entry) {
    const int ordinal = static_cast<int>(op);
    if (ordinal < 0 || ordinal >= kExprOpCount) THROW_EXCEPTION("KernelExpr lane declares a dtype domain for an unknown op");
    if (sealed_) THROW_EXCEPTION("KernelExpr lane table is already sealed");
    const int classOrdinal = static_cast<int>(cls);
    if (classOrdinal < 0 || classOrdinal >= kDtypeClassCount)
      THROW_EXCEPTION("KernelExpr lane declares a dtype domain for an unknown dtype class");
    if (entry.mode == DtypeDomainMode::UNDECLARED)
      THROW_EXCEPTION("KernelExpr lane declares an UNDECLARED dtype domain entry; omit the call instead");
    if (entry.mode == DtypeDomainMode::PROMOTE && entry.promoteTo == DataType::UNKNOWN)
      THROW_EXCEPTION("KernelExpr lane declares a PROMOTE dtype domain with no promoteTo");
    if ((entry.mode == DtypeDomainMode::REJECT || entry.mode == DtypeDomainMode::STORAGE_ONLY) &&
        entry.reason == nullptr)
      THROW_EXCEPTION("KernelExpr lane declares a REJECT/STORAGE_ONLY dtype domain with no reason");
    if (entries_[ordinal].domains[classOrdinal].mode != DtypeDomainMode::UNDECLARED)
      THROW_EXCEPTION("KernelExpr lane declares the same op's dtype domain twice for one class");
    entries_[ordinal].domains[classOrdinal] = entry;
    return *this;
  }

  // `op`'s declared domain for the DtypeClass `type` belongs to, or a
  // default-constructed (UNDECLARED) entry when `type` has no class
  // (dtypeClassOf returns DtypeClass::COUNT) or the lane never declared one.
  DtypeDomainEntry dtypeDomainOf(ExprOp op, DataType type) const {
    const DtypeClass cls = dtypeClassOf(type);
    const int classOrdinal = static_cast<int>(cls);
    if (classOrdinal < 0 || classOrdinal >= kDtypeClassCount) return DtypeDomainEntry{};
    return entries_[static_cast<int>(op)].domains[classOrdinal];
  }

  // A SELECT node whose shape matches classifySelectCompareIdiom(kind)
  // (KernelExpr.h: CMP_GT/MAX or CMP_LT/MIN over exactly the SELECT's own
  // onTrue/onFalse children) folds into one call of `statement(lane, x, y)`
  // instead of being walked as SELECT-over-CMP -- but only when that CMP
  // child has no consumer anywhere else in the body (planExprIdioms in the
  // detail namespace below): a CMP node some other node or output also
  // depends on cannot be dropped just because one of its consumers folds,
  // so it is still walked normally and must still be legal on its own.
  // This is the one way a lane may reach a bit-exact native primitive for
  // an idiom shape without ever branching on op name: the match stays
  // purely structural (classifySelectCompareIdiom), checkExprLane/emitExpr
  // fold nothing for a lane that never calls mapIdiom (idiomStatement(kind)
  // returns null), and the folded call still goes through this table's
  // normal WIDEN/NARROW-aware statement machinery around it -- idioms are
  // optional, so seal() does not require every kind to be assigned.
  using IdiomStatement = Value (*)(Lane&, const Value& x, const Value& y);

  ExprLaneTable& mapIdiom(SelectCompareIdiom kind, IdiomStatement statement) {
    const int ordinal = selectCompareIdiomOrdinal(kind);
    if (ordinal < 0) THROW_EXCEPTION("KernelExpr lane maps an invalid idiom kind");
    if (statement == nullptr) THROW_EXCEPTION("KernelExpr lane maps an idiom to a null statement");
    if (sealed_) THROW_EXCEPTION("KernelExpr lane table is already sealed");
    if (idioms_[static_cast<size_t>(ordinal)] != nullptr)
      THROW_EXCEPTION("KernelExpr lane maps the same idiom twice");
    idioms_[static_cast<size_t>(ordinal)] = statement;
    return *this;
  }

  // Null unless this lane mapped `kind` (mapIdiom above).
  IdiomStatement idiomStatement(SelectCompareIdiom kind) const {
    const int ordinal = selectCompareIdiomOrdinal(kind);
    return ordinal < 0 ? nullptr : idioms_[static_cast<size_t>(ordinal)];
  }

  // The one SELECT-compare fold decision. SELECT `selectIndex` of `graph`
  // folds into this lane's single idiom call exactly when all three hold:
  //   - classifySelectCompareIdiom matches it at `walkComputeType`, which owns
  //     every precision / contraction boundary (a scope naming the walk's own
  //     type is none; any other scope, and a noContraction SELECT or
  //     comparison, is one);
  //   - the lane maps that kind (idiomStatement is non-null);
  //   - its CMP child has exactly one use, counted over every node and every
  //     declared output (`useCount` is exprUseCounts(graph)): a shared CMP is
  //     still walked and checked on its own.
  // planExprIdioms (a walk's own type) and laneReachOf (seal's reach, every
  // type a walk can bind) both decide through this and nothing else.
  detail::SelectIdiomFold selectIdiomFold(const ExprGraph& graph, const std::vector<int32_t>& useCount,
                                          int32_t selectIndex, DataType walkComputeType) const {
    detail::SelectIdiomFold fold;
    int32_t x = -1;
    int32_t y = -1;
    const SelectCompareIdiom kind = classifySelectCompareIdiom(graph, selectIndex, x, y, walkComputeType);
    if (kind == SelectCompareIdiom::NONE || idiomStatement(kind) == nullptr) return fold;
    const int32_t cond = graph.nodes()[static_cast<size_t>(selectIndex)].a;
    if (cond < 0 || static_cast<size_t>(cond) >= useCount.size() || useCount[static_cast<size_t>(cond)] != 1)
      return fold;
    fold.kind = kind;
    fold.x = x;
    fold.y = y;
    fold.cond = cond;
    return fold;
  }

  // Declares the vendor pick primitive every mapped idiom lands on
  // (FusionHazards.h's VendorPickContract) and whether the lane's partitioner
  // may fuse a pick as a post-op of a producer inside its partition, which
  // binds that producer to the vendor's slot 0. Central admission then proves
  // each folded pick's binding (orderedPickRejection below) and supplies the
  // slot natively when one is not exact. Before seal().
  ExprLaneTable& picksThrough(VendorPickContract contract, bool postOpFusion) {
    if (sealed_) THROW_EXCEPTION("KernelExpr lane table is already sealed");
    pickContract_ = contract;
    picksDeclared_ = true;
    postOpPicks_ = postOpFusion;
    return *this;
  }
  // The idiom's statement emits the vendor op as (y, x), not (x, y).
  ExprLaneTable& emitsSwapped(SelectCompareIdiom kind) {
    const int ordinal = selectCompareIdiomOrdinal(kind);
    if (ordinal < 0) THROW_EXCEPTION("KernelExpr lane swaps an invalid idiom kind");
    if (sealed_) THROW_EXCEPTION("KernelExpr lane table is already sealed");
    swappedIdioms_[static_cast<size_t>(ordinal)] = 1;
    return *this;
  }
  // The lane's INTEGRAL DIV is a `carrier` float quotient, truncated (a vendor
  // Divide that converts its integer operands to f32), exact only while both
  // operands are integers the carrier holds exactly. Declared, the walk marks
  // each integer DIV whose operands exprIntegerBounds proves within that range
  // (ExprStatementArgs::quotientInCarrier); the lane's statement divides
  // through the carrier there and composes the whole-range quotient
  // (composeIntegerLongQuotient, ConversionCompositions.h) everywhere else.
  // Before seal().
  ExprLaneTable& quotientsThrough(DataType carrier) {
    if (sealed_) THROW_EXCEPTION("KernelExpr lane table is already sealed");
    if (!elementTypeInfo(carrier).isFloat()) THROW_EXCEPTION("KernelExpr lane divides through a non-float carrier");
    quotientCarrier_ = carrier;
    return *this;
  }
  DataType quotientCarrier() const { return quotientCarrier_; }
  // Declares that this lane rests a position (ExprWalkPlan::positionValue: the plan holds it at INT64) on a narrower
  // carrier -- its 32-bit integer carrier in an integral walk, the float compute in a float walk
  // (narrowPositionCarrierRange) -- instead of a 64-bit value. Central admission (checkComposedExprLane) then admits a
  // walk only where exprIntegerBounds proves every position node within that carrier's exact integers, so a derived
  // position the carrier would wrap or round never reaches a non-ring consumer (a compare, DIV, MIN / MAX, a
  // conversion) on this lane: the slot routes. Before seal().
  ExprLaneTable& positionsOnNarrowCarrier() {
    if (sealed_) THROW_EXCEPTION("KernelExpr lane table is already sealed");
    positionsOnNarrowCarrier_ = true;
    return *this;
  }
  bool holdsPositionsOnNarrowCarrier() const { return positionsOnNarrowCarrier_; }

  const VendorPickContract* pickContract() const { return picksDeclared_ ? &pickContract_ : nullptr; }
  bool fusesPicksAsPostOps() const { return postOpPicks_; }
  bool emitsIdiomSwapped(SelectCompareIdiom kind) const {
    const int ordinal = selectCompareIdiomOrdinal(kind);
    return ordinal >= 0 && swappedIdioms_[static_cast<size_t>(ordinal)] != 0;
  }
  // The admission answer of a pick the lane cannot bind exactly: the
  // sentinel suppliedTokenOf finds.
  RouteVerdict orderedPickSupplyReason(const std::string& why) const {
    return RouteVerdict::supply(RouteCause::SUPPLY_ORDERED_PICK,
                                std::string(laneName()) + " supplies an ordered pick from the native kernel: " + why);
  }

  // Removes `op` from a closure-ablation probe table (PRIMITIVE_CLOSURE,
  // the instrumented policy probe), proving which programs reach it. seal()
  // refuses a removed op in every other table: every lane implements every
  // ExprOp (map, compose or supply).
  ExprLaneTable& ablate(ExprOp op, const char* reason) {
    Entry& entry = assign(op);
    entry.rejection = reason != nullptr ? reason : "ablated";
    ablated_ = true;
    return *this;
  }
  // True for a closure-ablation probe table: a lift of it (SimtTokens.h's
  // liftExprLaneEntries) carries each removed op over as removed.
  bool ablated() const { return ablated_; }

  // Every ExprOp must be assigned exactly one supplier or a rejection, except
  // an integral-only op with an integer composition (ROTL/ROTR):
  // KernelSpec::validate admits it only into an INTEGRAL body, where
  // composedBody expands it before any walk, so a lane that maps the ops it
  // composes into states nothing for it. A lane that supplies those ops
  // supplies it too, keeping the slot a native slot region (suppliedReach).
  // A composition may reach a composed op again (composeExprGraphToFixpoint
  // repeats composeExprGraph until none remain) and may reach a dual
  // composed+supplied op (compose()'s own doc comment), but a real cycle
  // among composed ops, or any reach into a rejected op or a supplied-
  // without-composing leaf, is still a hard error -- see
  // checkComposedExprCycles (KernelExprMath.cpp) for the exact rule.
  ExprLaneTable& seal(const char* laneName) {
    // Composite-outcome derivation (ADR-0141 single-source fix): an op with
    // a shared composition that THIS LANE never called map()/compose()/
    // supply()/reject() for at all gets one computed here instead of
    // falling into the "leaves ops unassigned" throw below. `exprComposition
    // (op) == nullptr` (checked below, before ever touching entries_[op])
    // is what keeps FMOD/ROTL/ROTR out of this derivation entirely: all
    // three have an exprIntegralComposition but no FLOAT-side exprComposition
    // at all, so there is nothing here to derive from or hand-declare over --
    // the same exemption kernelspec_single_source_audit.py's
    // COMPOSITEOUTCOME_EXEMPT_OPS encodes on the Python side, read off the
    // identical fact. `derivedRejectReasons_` is sized once so every
    // Entry::rejection pointer this derivation writes stays valid for the
    // table's whole lifetime (legality() reads it long after seal()
    // returns), the same lifetime guarantee a lane's own string literals
    // get for free.
    //
    // Every OTHER composite op must now reach this derivation un-assigned:
    // a lane that still hand-declares .supply() for one (without also
    // .compose()-ing it -- a dual composed+supplied op, e.g. a
    // nativeWholeSlotRow() declaration, is a different, still-legal
    // feature) is hand-stating an outcome this exact mechanism already
    // computes from the op's own laneReachOf and this lane's
    // map()/compose()/supply() calls on the ops it reaches -- precisely the
    // redundant, driftable declaration ADR-0141 removes. SimtTokens.h's
    // liftExprLaneEntries() leaves composite ops unassigned for the same
    // reason. The check keeps a future
    // lane (or a reverted edit to one) from reintroducing a hand-declared
    // outcome silently.
    for (int op = 0; op < kExprOpCount; ++op) {
      const ExprOp exprOp = static_cast<ExprOp>(op);
      if (exprComposition(exprOp) == nullptr) continue;
      // A vendor op list states a composite op's rejection itself (reject(): the vendor implements no such
      // primitive), which is its terminal answer and not a copy of an outcome seal() derives; a supply stays illegal.
      const bool handDeclared = entries_[op].supplied || (entries_[op].rejection != nullptr && !delegatingVendorOps_);
      if (entries_[op].assigned && !entries_[op].composed && handDeclared) {
        const std::string message = std::string("KernelExpr lane ") + laneName +
            " hand-declares " + exprOpName(exprOp) +
            "'s outcome (supply()/reject()) instead of letting seal() derive it from its own "
            "shared composition (ADR-0141 single-source fix): remove that call and, if this "
            "lane's unreachable composite ops should resolve to SUPPLY rather than REJECT, "
            "declare hostsNativeRegions(true) once for the whole table instead";
        THROW_EXCEPTION(message.c_str());
      }
    }
    laneReach_.assign(static_cast<size_t>(kExprOpCount), std::vector<ExprOp>());
    for (int op = 0; op < kExprOpCount; ++op) laneReach_[static_cast<size_t>(op)] = laneReachOf(static_cast<ExprOp>(op));
    derivedRejectReasons_.assign(static_cast<size_t>(kExprOpCount), std::string());
    derivedReachedRejected_.assign(static_cast<size_t>(kExprOpCount), int16_t{-1});
    for (int op = 0; op < kExprOpCount; ++op) {
      if (entries_[op].assigned || exprComposition(static_cast<ExprOp>(op)) == nullptr) continue;
      std::vector<ExprOp> visiting;
      ensureCompositeOutcome(static_cast<ExprOp>(op), visiting);
    }
    std::string missing;
    for (int op = 0; op < kExprOpCount; ++op) {
      if (entries_[op].assigned || expandedBeforeWalk(static_cast<ExprOp>(op)) ||
          frameworkHandled(static_cast<ExprOp>(op)) || awaitsLaneBinding(static_cast<ExprOp>(op)))
        continue;
      if (!missing.empty()) missing += ", ";
      missing += exprOpName(static_cast<ExprOp>(op));
    }
    if (!missing.empty()) {
      const std::string message = std::string("KernelExpr lane ") + laneName + " leaves ops unassigned: " + missing;
      THROW_EXCEPTION(message.c_str());
    }
    // Every lane implements every ExprOp. A rejection -- declared, or derived
    // for a composite op whose reach meets an op this lane cannot run -- is
    // an incomplete lane, except in a closure-ablation probe table and in a
    // vendor op list (delegatingVendorOps()), whose rejections state the ops
    // the vendor does not implement.
    std::string unimplemented;
    for (int op = 0; op < kExprOpCount; ++op) {
      if (ablated_ || delegatingVendorOps_ || entries_[op].rejection == nullptr || entries_[op].supplied ||
          entries_[op].composed)
        continue;
      if (!unimplemented.empty()) unimplemented += "; ";
      unimplemented += std::string(exprOpName(static_cast<ExprOp>(op))) + " (" + entries_[op].rejection + ")";
    }
    if (!unimplemented.empty()) {
      const std::string message = std::string("KernelExpr lane ") + laneName + " does not implement: " + unimplemented;
      THROW_EXCEPTION(message.c_str());
    }
    composition_.assign(static_cast<size_t>(kExprOpCount), 0);
    // The AUDIT set: compose()'s flat entries plus every dtype-keyed
    // composeAtCompute() declaration -- the shared composition body is
    // compute-type-independent, so its reach joins the cycle/leaf audit
    // exactly as compose()'s does (conservative per-op OR).
    std::vector<uint8_t> auditComposed(static_cast<size_t>(kExprOpCount), 0);
    std::vector<uint8_t> unsafeLeaf(static_cast<size_t>(kExprOpCount), 0);
    for (int op = 0; op < kExprOpCount; ++op) {
      if (entries_[op].composed) composition_[static_cast<size_t>(op)] = 1;
      if (entries_[op].composed || !composedAt_[static_cast<size_t>(op)].empty())
        auditComposed[static_cast<size_t>(op)] = 1;
      // Supplied-without-composing is illegal mid-graph (a whole-slot-only
      // native region, NativeSlotRegion.h); rejected is illegal everywhere.
      // A dual composed+supplied op is neither: nativeWholeSlotRow()'s own
      // doc comment is the one place a composed op is deliberately walked
      // unexpanded (its own graph's top-level output only; composedBody()'s
      // wholeSlotMask never exempts a nested occurrence), so it is always a
      // safe reach regardless of position.
      if (entries_[op].rejection != nullptr || (entries_[op].supplied && !entries_[op].composed))
        unsafeLeaf[static_cast<size_t>(op)] = 1;
    }
    const std::string cycleError = checkComposedExprCycles(auditComposed, unsafeLeaf, laneReach_, laneName);
    if (!cycleError.empty()) THROW_EXCEPTION(cycleError.c_str());
    laneName_ = laneName;
    sealed_ = true;
    return *this;
  }

  bool sealed() const { return sealed_; }
  const char* laneName() const { return laneName_; }

  // Empty when the lane can emit `node`, otherwise why not. A composed op is
  // never walked (the walk expands it first), and neither is a supplied one:
  // the slot reaching it is a native slot region. The one exception is a
  // nativeWholeSlotRow() entry: composedBody() deliberately leaves a
  // top-level occurrence of such an op unexpanded (entry.composed stays
  // true), so `supplied` is checked FIRST here -- a node that still reaches
  // this walk despite entry.composed being set is, by construction, exactly
  // that surviving top-level occurrence, never a bug. A plain composed-only
  // or supplied-only entry is unaffected: only one of the two flags is ever
  // true for it, so the check order between them cannot change its answer.
  RouteVerdict legality(const Lane& lane, const ExprNode& node) const {
    const Entry& entry = entries_[static_cast<int>(node.op)];
    const RoutePrimitive primitive = routeExprPrimitive(node.op);
    if (!entry.assigned) {
      if (node.op == ExprOp::INPUT_SHIFTED)
        return RouteVerdict::decline(
            RouteCause::PRIMITIVE_NOT_WALKED, primitive,
            std::string(laneName_) + " never walks INPUT_SHIFTED: the central dispatcher (RowDispatch.h) "
            "rewrites it to an INPUT bound to a shifted stream before any lane walks the body");
      if (node.op == ExprOp::INPUT_LAST_AXIS_AT)
        return RouteVerdict::decline(
            RouteCause::PRIMITIVE_NOT_WALKED, primitive,
            std::string(laneName_) + " never walks INPUT_LAST_AXIS_AT: the central dispatcher (RowDispatchSelect.cpp's "
            "resolveLastAxisReads) rewrites it to an INPUT_GATHER over the operand's own axes before any lane walks the "
            "body");
      if (node.op == ExprOp::INPUT_EXTENT || node.op == ExprOp::ARG_PARAM)
        return RouteVerdict::decline(
            RouteCause::PRIMITIVE_NOT_WALKED, primitive,
            std::string(laneName_) + " never walks " + exprOpName(node.op) +
                ": the central dispatcher (RowDispatchSelect.cpp's resolveCallScalars) restates it as a "
                "SCALAR_INTEGRAL slot before any lane walks the body");
      if (awaitsLaneBinding(node.op))
        return RouteVerdict::decline(RouteCause::PRIMITIVE_REJECTED, primitive,
                                     std::string(laneName_) + " rejects " + exprOpName(node.op) + ": " +
                                         awaitingLaneBindingReason());
      return RouteVerdict::decline(RouteCause::PRIMITIVE_NOT_WALKED, primitive,
                                   std::string(laneName_) + " never walks " + exprOpName(node.op) +
                                       ": an integral-only op its INTEGRAL composition expands first");
    }
    if (entry.rejection != nullptr) {
      // A rejection derived at seal() because the op composes into a primitive
      // the lane rejects is attributed to that reached primitive (what the
      // text "..., which it rejects" names); every other rejection is the
      // op's own.
      const int reached = derivedReachedRejected_.empty() ? -1 : derivedReachedRejected_[static_cast<size_t>(node.op)];
      const std::string text = std::string(laneName_) + " rejects " + exprOpName(node.op) + ": " + entry.rejection;
      if (reached >= 0)
        return RouteVerdict::decline(RouteCause::PRIMITIVE_UNREACHABLE, routeExprPrimitive(static_cast<ExprOp>(reached)),
                                     text);
      return RouteVerdict::decline(RouteCause::PRIMITIVE_REJECTED, primitive, text);
    }
    if (entry.supplied)
      return RouteVerdict::supply(RouteCause::SUPPLY_PRIMITIVE, primitive,
                                  std::string(laneName_) + " supplies " + exprOpName(node.op) +
                                      " from the native kernel, so the slot reaching it is a native slot region");
    if (entry.composed)
      return RouteVerdict::decline(RouteCause::PRIMITIVE_COMPOSED, primitive,
                                   std::string(laneName_) + " composes " + exprOpName(node.op) +
                                       ", which the walk expands before emitting");
    if (entry.requirements != 0) {
      const std::string lacking = admissionDeviceLacks(entry.requirements);
      if (!lacking.empty()) {
        RouteVerdict verdict = RouteVerdict::decline(
            RouteCause::PRIMITIVE_DEVICE, primitive,
            std::string(laneName_) + " cannot emit " + exprOpName(node.op) + ": " + lacking);
        const int capability = admissionDeviceLacksCapability(entry.requirements);
        if (capability >= 0) verdict.withCapability(capability);
        return verdict;
      }
    }
    // The SUPPLY a supplyOnAdmissionDecline() op reports when its own predicate declines.
    const auto declaredSupply = [&]() {
      return RouteVerdict::supply(RouteCause::SUPPLY_PRIMITIVE, primitive,
                                  std::string(laneName_) + " supplies " + exprOpName(node.op) +
                                      " from the native kernel, so the slot reaching it is a native slot region");
    };
    if (policyEveryNode_ || node.computeType != DataType::UNKNOWN || node.noContraction) {
      if (!nodeStatement_ || !nodeAdmission_)
        return RouteVerdict::decline(RouteCause::PRIMITIVE_ADMISSION, primitive,
                                     std::string(laneName_) + " has no primitive precision/contraction policy adapter");
      const RouteVerdict verdict = nodeAdmission_(lane, node, entry.admission);
      // The policy forwards to the op's own predicate (`original`), so
      // supplyOnAdmissionDecline() governs this path too: a decline the same
      // policy does not give without the predicate is the predicate's, and is
      // the declared SUPPLY. A decline of the policy's own gates stays one.
      if (verdict.declined() && entry.supplyOnDecline && hostsNativeRegions_ && entry.admission != nullptr &&
          nodeAdmission_(lane, node, nullptr).empty())
        return declaredSupply();
      return verdict;
    }
    if (entry.admission == nullptr) return RouteVerdict();
    RouteVerdict reason = entry.admission(lane, node);
    if (reason.empty()) return RouteVerdict();
    // Typed admission outcome for a map()'d op: ADMIT (reason empty, above),
    // SUPPLY (DECLINE + supplyOnAdmissionDecline() + hostsNativeRegions()),
    // or DECLINE (the outright rejection below). The SUPPLY text is
    // identical to a plain supply()'d op's (entry.supplied above) so
    // suppliedTokenOf's existing sentinel recognition applies unchanged; its
    // own gate additionally checks suppliesOnDecline(op) so it never matches
    // this text for an op that was not declared this way.
    if (entry.supplyOnDecline && hostsNativeRegions_) return declaredSupply();
    // The predicate's own verdict, wrapped in this op's context. A typed
    // answer (a precision supply, a dtype decline) keeps its fields; prose
    // the predicate has not typed yet is the op's per-invocation admission.
    const std::string prefix = std::string(laneName_) + " cannot emit " + exprOpName(node.op) + ": ";
    RouteVerdict wrapped = reason.within(prefix);
    if (wrapped.cause() == RouteCause::UNCLASSIFIED)
      wrapped = wrapped.classifiedAs(RouteCause::PRIMITIVE_ADMISSION).withPrimitive(primitive);
    else if (wrapped.declined() && !wrapped.primitive().named())
      wrapped.withPrimitive(primitive);
    return wrapped;
  }

  Statement statement(ExprOp op) const { return entries_[static_cast<int>(op)].statement; }

  // Null when `op` is mapped; otherwise the reason `.reject(op, reason)` gave.
  // Lets a table built over one Lane be lifted to a table over another
  // (SimtTokens.h: ExprLaneTable<Inner> -> ExprLaneTable<SimtLane<Inner>>)
  // without constructing a Lane instance just to ask legality() for the text.
  const char* rejectionReason(ExprOp op) const { return entries_[static_cast<int>(op)].rejection; }

  // The vendor op map(op, ..., vendorOp) named; empty when none was (an op that is not mapped names none).
  // Readable after seal().
  const std::string& vendorOp(ExprOp op) const { return entries_[static_cast<int>(op)].vendorOp; }

  bool composed(ExprOp op) const { return entries_[static_cast<int>(op)].composed; }
  bool supplied(ExprOp op) const { return entries_[static_cast<int>(op)].supplied; }
  DeviceCapabilityMask requirements(ExprOp op) const { return entries_[static_cast<int>(op)].requirements; }

  // Declares, as table data, a device capability `op`'s statement needs
  // (e.g. a DOUBLE statement needing FP64 on Vulkan). Admission declines the
  // op on a device without it ("device <id> lacks <capability>"); no lane
  // reads a device inside admission. Any number of calls, before seal().
  ExprLaneTable& require(ExprOp op, DeviceCapability capability) {
    const int ordinal = static_cast<int>(op);
    if (ordinal < 0 || ordinal >= kExprOpCount) THROW_EXCEPTION("KernelExpr lane requires a capability for an unknown op");
    if (sealed_) THROW_EXCEPTION("KernelExpr lane table is already sealed");
    entries_[ordinal].requirements |= deviceCapabilityBit(capability);
    return *this;
  }

  // `graph` with every op this lane composes expanded, and under INTEGRAL
  // compute (`integral`) every op with an integer composition
  // (exprIntegralComposition); `graph` itself when it holds none. `width` is
  // the invoking lane's integerWidth(): threaded into every composition this
  // body expands (ExprComposition's contract). A structural walk (width 0, no
  // compute type yet) of a body holding an integral-only op (ROTL/ROTR,
  // expandedBeforeWalk) walks that body's INTEGRAL expansion: KernelSpec admits
  // such a body only under INTEGRAL compute, so the expansion is the only form
  // any configured lane walks. The canonical width 32 stands in for the unknown
  // one -- every composition's reached op set is width-invariant (seal()'s
  // per-width probe proves it).
  //
  // On an active device whose comparisons flush subnormals (DeviceProfile.h's
  // FloatEnvironment), a float body's mapped MIN / MAX expand too, into
  // native's own SELECT over CMP_LT / CMP_GT (composeMinTernary /
  // composeMaxTernary): a lane's MINIMUM / MAXIMUM primitive compares in the
  // device's flushing comparison, while the walk decides the expanded CMP on
  // bit patterns (emitNode). A supplied MIN / MAX stays the native slot region.
  // `valueStorage`: the invoking lane's own bound compute type
  // (ExprLaneTable::checkExprLane/orderedPickRejection/emitExpr pass
  // lane.boundCompute()) when `integral` can be true for a live lane;
  // DataType::UNKNOWN from every caller with no concrete storage to report
  // (suppliedReach's structural probe, always `integral=false` there).
  // Threaded into composeExprGraphToFixpoint/composeExprGraph so a wide
  // INTEGRAL storage (INT32/UINT32/INT64/UINT64, `compute == storage` --
  // never pre-rewritten by composeIntegralPromotionGraph the way a narrow
  // storage's body already is before any lane walks it) reaches the
  // storage-aware integral meaning table that clamps the float32-promoted
  // function-boundary family instead of the storage-agnostic one.
  const ExprGraph& composedBody(const ExprGraph& graph, ExprGraph& storage, int width, bool integral,
                                 DataType valueStorage = DataType::UNKNOWN) const {
    if (width == 0) {
      for (const ExprNode& node : graph.nodes()) {
        if (!expandedBeforeWalk(node.op)) continue;
        width = 32;
        integral = true;
        break;
      }
    }
    // BOOL compute is integral whatever width the lane reports for it (some
    // lanes carry BOOL with no integer width at all): its arithmetic always
    // takes native's per-op bool narrowing (exprIntegralCompositionFor).
    if (valueStorage == DataType::BOOL) {
      integral = true;
      if (width == 0) width = 32;
    }
    const ExprGraph* body = &graph;
    bool composes = false;
    // Only a gate for whether composeExprGraphToFixpoint below has any work
    // to do: the rewrite it runs (composeExprGraphWith) is itself where
    // every actually-rewritten node's primitive is witnessed now, so this
    // probe no longer notes anything -- it would otherwise never fire for a
    // caller that composes without going through composedBody at all
    // (KernelExprMlirEmitter.h's preExpandForMlirPolicy, composeIntegralPromotionGraph).
    for (const ExprNode& node : graph.nodes()) {
      if (!entries_[static_cast<int>(node.op)].composed &&
          !composesAtCompute(node.op, node.computeType, width) &&
          !(integral && exprIntegralCompositionFor(node.op, valueStorage) != nullptr))
        continue;
      composes = true;
      break;
    }
    if (composes) {
      // The dtype-keyed route threads the per-node thunk only when the table
      // declared one, so a table without any keeps the flat call exactly.
      std::vector<uint8_t> flatMask = wholeSlotMask(graph);
      ComposedAtContext composedAtContext{this, flatMask.data(), &graph};
      const ComposedAtNode composedAtNode = composedAtAny() ? &ExprLaneTable::composedAtThunk : nullptr;
      storage =
          composeExprGraphToFixpoint(graph, flatMask, width, integral, valueStorage, composedAtNode, &composedAtContext);
      body = &storage;
    }
    if (integral || !activeDeviceComparisonsFlush()) return *body;
    // A second pass over the composed body: a shared composition may itself
    // reach a mapped MIN / MAX. composeExprGraph does not re-compose a body
    // that already holds a BOUNDED_LOOP (its loop table is the composition's
    // own); such a body keeps its MIN / MAX, which floatEnvironmentNodeRejection
    // then declines on this device.
    std::vector<uint8_t> minMax(static_cast<size_t>(kExprOpCount), 0);
    bool reached = false;
    for (const ExprNode& node : body->nodes()) {
      if (node.op == ExprOp::BOUNDED_LOOP || node.op == ExprOp::LOOP_RESULT || node.op == ExprOp::LOOP_CARRIED)
        return *body;
      if ((node.op != ExprOp::MIN && node.op != ExprOp::MAX) ||
          entries_[static_cast<int>(node.op)].statement == nullptr)
        continue;
      minMax[static_cast<size_t>(node.op)] = 1;
      reached = true;
    }
    if (!reached) return *body;
    // integral is always false past the guard above, so no concrete storage
    // is needed here (composeExprGraph's own default is correct).
    ExprGraph expanded = composeExprGraph(*body, minMax, width, integral);
    storage = std::move(expanded);
    return storage;
  }

  // The first op this lane supplies that `graph` reaches once the ops it
  // composes are expanded; null when it reaches none (or is not a valid
  // graph, which the walk itself reports). Idiom-aware (skips a
  // mapIdiom-folded SELECT-over-CMP's CMP child exactly like
  // checkComposedExprLane/emitExpr do) -- defined out-of-line below
  // detail::planExprIdioms, which this class is defined before, so that
  // this reach query and the checkExprLane/emitExpr walk can never
  // disagree about whether a slot is a native slot region. No live Lane is
  // available here (purely structural, over the table alone), so this passes
  // a fixed canonical width of 32 into composedBody: every current
  // composition's reached op set is width-invariant (seal()'s per-width
  // probe above proves it), so which width is used here cannot change the
  // answer.
  const char* suppliedReach(const ExprGraph& graph) const;

  // True for an op the framework resolves before any lane walks it (an
  // INTEGRAL composition expanded first, or LOOP_RESULT / LOOP_CARRIED /
  // INPUT_SHIFTED / INPUT_LAST_AXIS_AT): every lane implements it through that central path.
  static bool resolvedCentrally(ExprOp op) { return expandedBeforeWalk(op) || frameworkHandled(op); }

  // A leaf a lane binds itself that this lane may not have bound yet: SCALAR_INTEGRAL, the call's runtime integral
  // scalar (ruling 9d592b03), which the lanes bind in batches. It is not resolved centrally -- a lane that walks it
  // states its own binding, a RUNTIME kernel argument -- but seal() exempts it from the per-op assignment while it is
  // unassigned, and legality() declines every row reaching it there with awaitingLaneBindingReason(): a typed decline,
  // never a value folded into the lane's IR. The exemption retires once the last lane batch binds it.
  static bool awaitsLaneBinding(ExprOp op) { return op == ExprOp::SCALAR_INTEGRAL; }
  static const char* awaitingLaneBindingReason() {
    return "the lane does not yet bind SCALAR_INTEGRAL, the call's runtime integral scalar, as a kernel argument "
           "(ruling 9d592b03, stage-2 lane batches); folding the call's value into the lane's IR would put an extent or "
           "argument into artifact identity";
  }

 private:
  static bool expandedBeforeWalk(ExprOp op) {
    return exprOpIsIntegralOnly(op) && exprIntegralComposition(op) != nullptr;
  }
  // True for an op emitExpr resolves directly, never through entries_[op]:
  // LOOP_RESULT/LOOP_CARRIED read a BOUNDED_LOOP node's cached per-iteration
  // bindings (KernelExprEmitter.h's emitExpr), bypassing lane dispatch
  // entirely. Unlike INPUT/SCALAR_PARAM/CONST_F (leaves every lane still
  // explicitly .map()s, just never through .supply(), which refuses them),
  // no lane registers LOOP_RESULT/LOOP_CARRIED at all -- there is no useful
  // per-lane statement for "read a cached value out of emitExpr's own loop
  // bookkeeping". seal()'s exhaustiveness check exempts them for that
  // reason, distinct from expandedBeforeWalk's INTEGRAL-composition
  // exemption, hence the separate predicate. INPUT_SHIFTED is exempt for the
  // same reason one level up: the central dispatcher (RowDispatch.cpp's
  // dispatchSlot) rewrites every INPUT_SHIFTED(i, offset) leaf into an INPUT
  // of an extra tensor whose loader it binds through bindStream to the
  // shifted read, so no lane ever walks it and no lane maps it. INPUT_LAST_AXIS_AT is exempt for the same reason:
  // describeMap's resolveLastAxisReads rewrites every such node into an INPUT_GATHER over the operand's own axes
  // before any lane walks the body, so the lane that maps INPUT_GATHER is the lane that reads it. INPUT_EXTENT and
  // ARG_PARAM are exempt for the same reason: describeMap's resolveCallScalars restates each as a SCALAR_INTEGRAL slot
  // bound to the call's exact value, so the lane that binds SCALAR_INTEGRAL is the lane that reads them.
  static bool frameworkHandled(ExprOp op) {
    return op == ExprOp::LOOP_RESULT || op == ExprOp::LOOP_CARRIED || op == ExprOp::INPUT_SHIFTED ||
           op == ExprOp::INPUT_LAST_AXIS_AT || op == ExprOp::INPUT_EXTENT || op == ExprOp::ARG_PARAM;
  }

  // A leaf the lane itself binds (its argument load, scalar parameter, runtime integral scalar or constant): never
  // supplied or rejected.
  static bool leafBoundByLane(ExprOp op) {
    return op == ExprOp::INPUT || op == ExprOp::SCALAR_PARAM || op == ExprOp::CONST_F ||
           op == ExprOp::SCALAR_INTEGRAL;
  }

  // composition_, except with the op of any of `graph`'s own OUTPUT nodes
  // cleared when that op is a nativeWholeSlotRow() declaration. This is the
  // whole top-level/nested distinction nativeWholeSlotRow() promises: the
  // bit is cleared only for an op that IS the output being asked for here,
  // never globally for every graph this table ever walks, so a DIFFERENT
  // graph that reaches the same op as a node introduced mid-expansion (e.g.
  // erfTail's EXP, reached while this same table expands ERF's own graph,
  // whose output is ERF, not EXP) keeps composing normally -- only the exact
  // output node of ITS OWN graph is ever exempted. The mask is per op, so the
  // exemption applies only when that output is the op's sole node in the
  // graph: any other occurrence (exp(exp(x)), a second output) is nested and
  // must compose, so the op then composes everywhere in this graph.
  std::vector<uint8_t> wholeSlotMask(const ExprGraph& graph) const {
    std::vector<uint8_t> mask = composition_;
    const auto& nodes = graph.nodes();
    for (int32_t k = 0; k < graph.outputCount(); ++k) {
      const ExprOp op = nodes[static_cast<size_t>(graph.outputIndex(k))].op;
      if (!entries_[static_cast<int>(op)].wholeSlotNative) continue;
      const auto occurrences =
          std::count_if(nodes.begin(), nodes.end(), [op](const ExprNode& node) { return node.op == op; });
      if (occurrences == 1) mask[static_cast<size_t>(op)] = 0;
    }
    return mask;
  }

  struct Entry {
    bool assigned = false;
    Statement statement = nullptr;
    Admission admission = nullptr;
    const char* rejection = nullptr;
    // The vendor op map() named for `statement`; the table's own copy, so the name lives as long as the table.
    std::string vendorOp;
    bool composed = false;
    bool supplied = false;
    // Set only by nativeWholeSlotRow(): composedBody() clears this op out of
    // the mask it hands composeExprGraphToFixpoint when (and only when) this
    // op is one of the CURRENT graph's own output nodes, so a top-level
    // occurrence survives unexpanded; legality() then reports it through
    // `supplied` (checked before `composed`) instead of the ordinary
    // "composes, which the walk expands" message.
    bool wholeSlotNative = false;
    // Device capabilities the statement needs (require()); checked against
    // the active admission device (DeviceProfile.h).
    DeviceCapabilityMask requirements = 0;
    // Set only by supplyOnAdmissionDecline(): a DECLINE from this entry's own
    // `admission` predicate is a native-region SUPPLY outcome (legality()),
    // not an outright rejection of the whole row.
    bool supplyOnDecline = false;
    // Per-DtypeClass capability (dtypeDomain()/dtypeDomainOf() above);
    // every entry defaults to DtypeDomainMode::UNDECLARED.
    DtypeDomainEntry domains[kDtypeClassCount]{};
  };

  // Derives and assigns an outcome for `op` (a composite op this lane left
  // entirely unassigned), recursing into any dependency that is ALSO an
  // entirely-unassigned composite op first -- the same derivation `op`
  // itself is getting, so a dependency's derived COMPOSE actually marks
  // `entries_[dependency].composed = true` for real before `op`'s own
  // reach is judged against it (composeExprGraphToFixpoint needs that bit
  // set to actually expand the dependency's node at composition time; a
  // feasibility check that never performed the real assignment would let
  // `op` derive COMPOSE while the dependency itself stayed unassigned,
  // crashing emission later with a null statement). `visiting` guards only
  // against this exploratory walk looping forever on a genuine cycle among
  // entirely-undeclared composite ops (expected never to occur in
  // practice, per checkComposedExprCycles' own doc comment that a sealed
  // lane's compose graph is always a DAG): a re-entrant op is treated
  // conservatively as "still unassigned" by the caller's own unassigned
  // check below, which only ever derives REJECT or (if the lane hosts
  // native regions) SUPPLY for it -- never a crash, never silently wrong.
  // checkComposedExprCycles, called from seal() right after every
  // derivation here has run, remains the one authoritative cycle check.
  void ensureCompositeOutcome(ExprOp op, std::vector<ExprOp>& visiting) {
    if (entries_[static_cast<int>(op)].assigned) return;
    if (std::find(visiting.begin(), visiting.end(), op) != visiting.end()) return;
    visiting.push_back(op);
    std::string wallReason;
    int16_t rejectedReached = -1;  // the reached op a ", which it rejects" wall names
    bool emittable = true;
    for (const ExprOp reached : laneReach_[static_cast<size_t>(op)]) {
      const int reachedOrdinal = static_cast<int>(reached);
      if (!entries_[static_cast<size_t>(reachedOrdinal)].assigned &&
          exprComposition(reached) != nullptr)
        ensureCompositeOutcome(reached, visiting);
      const Entry& dep = entries_[static_cast<size_t>(reachedOrdinal)];
      // An op the framework resolves before any lane walks it (resolvedCentrally:
      // LOOP_RESULT / LOOP_CARRIED / INPUT_SHIFTED, or an INTEGRAL composition
      // expanded first) is assigned by no lane, and seal()'s exhaustiveness
      // check exempts it for that reason. It is a safe reach here as well: a
      // lifted table (SimtTokens.h's liftExprLaneEntries) leaves IGAMMA/IGAMMAC
      // to this derivation, and their composition reads its loop through
      // LOOP_RESULT.
      if (!dep.assigned && resolvedCentrally(reached)) continue;
      if (!dep.assigned) {
        wallReason = std::string(exprOpName(op)) + " into " + exprOpName(reached) + ", which it leaves unassigned";
        emittable = false;
        break;
      }
      if (dep.rejection != nullptr) {
        wallReason = std::string(exprOpName(op)) + " into " + exprOpName(reached) + ", which it rejects";
        rejectedReached = static_cast<int16_t>(reachedOrdinal);
        emittable = false;
        break;
      }
      if (dep.supplied && !dep.composed) {
        wallReason = std::string(exprOpName(op)) + " into " + exprOpName(reached) +
                     ", which it supplies without composing";
        emittable = false;
        break;
      }
      // Mapped, or composed (dual composed+supplied counts as composed-safe
      // too -- the same rule seal()'s own unsafeLeaf computation uses): a
      // safe dependency, keep walking the rest of op's reach.
    }
    // A safe reach (every dependency mapped or composed) makes the composition
    // the op's program: it runs. How far it sits from native is its declared
    // tolerance (exprCompositionApproximateUlpBound), never a wall.
    visiting.pop_back();
    const int ordinal = static_cast<int>(op);
    if (emittable) {
      assign(op).composed = true;
    } else if (hostsNativeRegions_) {
      assign(op).supplied = true;
    } else {
      derivedRejectReasons_[static_cast<size_t>(ordinal)] =
          std::string("derived: composes ") + wallReason;
      derivedReachedRejected_[static_cast<size_t>(ordinal)] = rejectedReached;
      entries_[static_cast<size_t>(ordinal)].assigned = true;
      entries_[static_cast<size_t>(ordinal)].rejection = derivedRejectReasons_[static_cast<size_t>(ordinal)].c_str();
    }
  }

  Entry& assign(ExprOp op) {
    const int ordinal = static_cast<int>(op);
    if (ordinal < 0 || ordinal >= kExprOpCount) THROW_EXCEPTION("KernelExpr lane assigns an unknown op");
    if (sealed_) THROW_EXCEPTION("KernelExpr lane table is already sealed");
    Entry& entry = entries_[ordinal];
    if (entry.assigned) {
      const std::string message = std::string("KernelExpr lane assigns ") + exprOpName(op) + " twice";
      THROW_EXCEPTION(message.c_str());
    }
    entry.assigned = true;
    return entry;
  }

  // assign(), except a second call for the SAME op is allowed exactly once:
  // layering compose() onto an existing supply()-only entry, or supply()
  // onto an existing compose()-only entry (never a genuine double-map,
  // double-compose, double-supply, or layering onto a map()'d/rejected
  // entry, all of which still fall through to assign()'s own "twice" throw
  // below -- a lane with a real per-node Statement for `op` has no need for
  // a dual declaration). `wantCompose` says which of the two calls this is.
  Entry& assignForDual(ExprOp op, bool wantCompose) {
    const int ordinal = static_cast<int>(op);
    if (ordinal < 0 || ordinal >= kExprOpCount) THROW_EXCEPTION("KernelExpr lane assigns an unknown op");
    if (sealed_) THROW_EXCEPTION("KernelExpr lane table is already sealed");
    Entry& entry = entries_[ordinal];
    const bool layeringOntoOtherHalf =
        entry.assigned && entry.statement == nullptr && entry.rejection == nullptr &&
        (wantCompose ? (entry.supplied && !entry.composed) : (entry.composed && !entry.supplied));
    if (entry.assigned && !layeringOntoOtherHalf) {
      const std::string message = std::string("KernelExpr lane assigns ") + exprOpName(op) + " twice";
      THROW_EXCEPTION(message.c_str());
    }
    entry.assigned = true;
    return entry;
  }

  // One-level reach of `op`'s shared composition as this lane walks it:
  // every distinct ExprOp in exprComposition(op)'s body at each compute
  // width (8/16/32/64), except a CMP node that this lane's mapped idioms MAY
  // fold into its SELECT. The reach is an over-approximation of every per-call
  // walk: a CMP drops out when selectIdiomFold -- the rule planExprIdioms
  // applies per call -- folds it under ANY walk compute type a walk can bind
  // (detail::exprWalkComputeTypeCandidates), at every probe width. The
  // device-comparison flush gate is not applied: it only removes folds, and the
  // per-call walk applies it. Folding more here is safe, since checkExprLane
  // expands a COMPOSED op and planExprIdioms re-decides every node of the
  // expansion; folding less is not, since a SUPPLIED or REJECTED op is never
  // expanded and no walk could recover it. The probe declares no output, so a
  // CMP counts at most the uses it has in a real walk. No CMP op has a
  // composition, so a dropped CMP cannot hide a composition cycle. Empty when
  // `op` has no composition.
  std::vector<ExprOp> laneReachOf(ExprOp op) const {
    std::vector<ExprOp> reached;
    const ExprComposition fn = exprComposition(op);
    if (fn == nullptr) return reached;
    const std::vector<DataType> walkTypes = detail::exprWalkComputeTypeCandidates();
    for (const int width : {8, 16, 32, 64}) {
      ExprGraph probe;
      fn(probe, probe.input(0), probe.input(1), width);
      const auto& nodes = probe.nodes();
      const std::vector<int32_t> useCount = detail::exprUseCounts(probe);
      std::vector<uint8_t> folded(nodes.size(), 0);
      for (size_t i = 0; i < nodes.size(); ++i) {
        for (const DataType walkType : walkTypes) {
          const detail::SelectIdiomFold fold = selectIdiomFold(probe, useCount, static_cast<int32_t>(i), walkType);
          if (!fold.folds()) continue;
          folded[static_cast<size_t>(fold.cond)] = 1;
          break;
        }
      }
      for (size_t i = 0; i < nodes.size(); ++i) {
        if (folded[i]) continue;
        if (std::find(reached.begin(), reached.end(), nodes[i].op) == reached.end()) reached.push_back(nodes[i].op);
      }
    }
    return reached;
  }

  std::array<Entry, kExprOpCount> entries_{};
  std::vector<std::vector<ExprOp>> laneReach_;  // by ExprOp ordinal: laneReachOf, filled by seal()
  std::vector<uint8_t> composition_;  // by ExprOp ordinal: 1 where composed
  // by ExprOp ordinal: the compute types composeAtCompute() declared (U4
  // unit 2). The runtime flat mask (composition_) NEVER includes these; the
  // per-node decision goes through composesAtCompute()/composedAtThunk().
  std::vector<std::vector<DataType>> composedAt_ = std::vector<std::vector<DataType>>(kExprOpCount);
  std::array<IdiomStatement, kSelectCompareIdiomCount> idioms_{};
  std::array<uint8_t, kSelectCompareIdiomCount> swappedIdioms_{};
  VendorPickContract pickContract_{};
  bool picksDeclared_ = false;
  bool postOpPicks_ = false;
  DataType quotientCarrier_ = DataType::UNKNOWN;
  bool positionsOnNarrowCarrier_ = false;
  NodeStatement nodeStatement_ = nullptr;
  NodeAdmission nodeAdmission_ = nullptr;
  bool policyEveryNode_ = false;
  std::vector<DataType> suppliedTypes_;  // supplyType() declarations
  bool suppliesUncomputablePrecision_ = false;  // supplyUncomputablePrecision() declaration
  bool hostsNativeRegions_ = false;  // hostsNativeRegions() declaration
  bool delegatingVendorOps_ = false;  // delegatingVendorOps() declaration
  bool ablated_ = false;             // a closure-ablation probe table (ablate())
  // Stable storage (sized once, never regrown mid-derivation) for the
  // Entry::rejection c_str() pointers ensureCompositeOutcome's derived-
  // REJECT branch writes: Entry::rejection is a raw const char*, so a
  // temporary std::string's buffer cannot back it past this function.
  std::vector<std::string> derivedRejectReasons_;
  // Per op: the reached primitive its derived rejection names (a composite
  // whose reach meets an op the lane rejects), or -1. The typed twin of the
  // ", which it rejects" wording, read by legality() (ADR-0168).
  std::vector<int16_t> derivedReachedRejected_;
  const char* laneName_ = "";
  bool sealed_ = false;
};

namespace detail {

// Floating composition width is not integerWidth(): zero there denotes a
// floating domain, not FLOAT32. Lanes may expose their actual compute width;
// adapters carrying a scalar lane inherit its policy without another table.
template <typename Lane>
auto exprComputeWidth(const Lane& lane, int) -> decltype(lane.computeWidth()) {
  return lane.computeWidth();
}
template <typename Lane>
auto exprComputeWidth(const Lane& lane, long) -> decltype(lane.scalar.computeWidth()) {
  return lane.scalar.computeWidth();
}
template <typename Lane>
int exprComputeWidth(const Lane& lane, ...) {
  return lane.integerWidth();
}

// FMA pairing and per-node precision inspect sibling ExprNodes. Those indices
// belong to the composed walk's graph, not the row graph the caller bound.
// The optional hook changes only mutable walk metadata, including in const
// admission. Restore the enclosing graph on every return/exception and when a
// BOUNDED_LOOP recursively emits a different body.
template <typename Lane>
auto bindExprGraph(const Lane& lane, const ExprGraph* graph, int)
    -> decltype(lane.bindExprGraph(graph)) {
  return lane.bindExprGraph(graph);
}
template <typename Lane>
auto bindExprGraph(const Lane& lane, const ExprGraph* graph, long)
    -> decltype(lane.scalar.bindExprGraph(graph)) {
  return lane.scalar.bindExprGraph(graph);
}
template <typename Lane>
const ExprGraph* bindExprGraph(const Lane&, const ExprGraph*, ...) {
  return nullptr;
}
template <typename Lane>
class ExprGraphScope {
 public:
  ExprGraphScope(const Lane& lane, const ExprGraph& graph)
      : lane_(lane), previous_(bindExprGraph(lane, &graph, 0)) {}
  ~ExprGraphScope() { bindExprGraph(lane_, previous_, 0); }
  ExprGraphScope(const ExprGraphScope&) = delete;
  ExprGraphScope& operator=(const ExprGraphScope&) = delete;
 private:
  const Lane& lane_;
  const ExprGraph* previous_;
};

// Per-node idiom-folding info for one checkExprLane/emitExpr walk over
// `graph`+`plan`, against one lane's table (ExprLaneTable::mapIdiom above).
// Node i's CMP child folds into node i's single idiom call (`kind(x, y)`)
// only when ExprLaneTable::selectIdiomFold says so at the walk's compute type:
// the SELECT is idiom-shaped, the lane maps the kind, and the CMP child
// (graph.nodes()[i].a) has no consumer anywhere in the graph other than this
// SELECT -- a shared CMP is walked and checked normally, since folding it
// away would silently drop whatever else depends on it. foldedCond[j] is set
// wherever node j is some i's folded
// CMP child, so the walk can skip checking/emitting it as an independent
// node; x[i]/y[i] are the values the fold calls `kind(x, y)` with, i.e. the
// SELECT's own onTrue/onFalse children (already emitted, since every child
// index is strictly smaller than its parent's by construction).
template <typename Lane>
struct ExprIdiomPlan {
  std::vector<SelectCompareIdiom> kind;  // by node index, NONE unless idiom-folded
  std::vector<int32_t> x;                // by node index (a folded SELECT), else -1
  std::vector<int32_t> y;                // by node index (a folded SELECT), else -1
  std::vector<uint8_t> foldedCond;       // by node index (the CMP child), 1 when folded away
};

template <typename Lane>
ExprIdiomPlan<Lane> planExprIdioms(const ExprLaneTable<Lane>& table, const ExprGraph& graph,
                                    const ExprWalkPlan& plan, DataType walkComputeType) {
  const auto& nodes = graph.nodes();
  ExprIdiomPlan<Lane> result;
  result.kind.assign(nodes.size(), SelectCompareIdiom::NONE);
  result.x.assign(nodes.size(), -1);
  result.y.assign(nodes.size(), -1);
  result.foldedCond.assign(nodes.size(), 0);
  // An idiom folds SELECT-over-CMP into the lane's MINIMUM / MAXIMUM
  // primitive, which compares in the device's own comparison: on a device
  // whose comparisons flush, the CMP stays a node the walk decides on bit
  // patterns (emitNode).
  if (activeDeviceComparisonsFlush()) return result;

  // Use count over every node of `graph` -- reachable or not -- plus every
  // declared output, so the fold rule's "no other consumer" holds for the whole
  // body, independent of which nodes this particular walk happens to reach.
  const std::vector<int32_t> useCount = exprUseCounts(graph);

  for (size_t i = 0; i < nodes.size(); ++i) {
    if (!plan.reachable[i]) continue;
    const SelectIdiomFold fold = table.selectIdiomFold(graph, useCount, static_cast<int32_t>(i), walkComputeType);
    if (!fold.folds()) continue;  // not idiom-shaped, unmapped, or the CMP is shared: walk/check it normally
    result.kind[i] = fold.kind;
    result.x[i] = fold.x;
    result.y[i] = fold.y;
    result.foldedCond[static_cast<size_t>(fold.cond)] = 1;
  }
  return result;
}

// The lane concept the post-emission cross-check and the node policy's result conversion read (emitExpr,
// ScopedComputeNodePolicy): a lane that can say what type its own value holds provides
//   DataType exprValueType(const Value& value) const;
// the DataType `value` holds as the lane's representation tells it, and DataType::UNKNOWN for a value the lane
// cannot type. It is the accessor LaneBitPredicates (above) names, so one lane answers one question one way. A
// register that cannot tell two types apart answers one of them (a signless iN the signed integer of its width,
// a 1-bit truth value BOOL, an FP8 byte code an 8-bit integer); exprValueHoldsType states which plan types each
// answer holds. A lane without the accessor is neither cross-checked nor asked.
template <typename Lane, typename = void>
struct LaneHeldValueTypes : std::false_type {};
template <typename Lane>
struct LaneHeldValueTypes<
    Lane, std::enable_if_t<std::is_same_v<decltype(std::declval<const Lane&>().exprValueType(
                                              std::declval<const typename Lane::Value&>())),
                                          DataType>>> : std::true_type {};

// Whether `lane`'s value, which tells its own type as `actual`, holds the type the typed plan holds its node in,
// `held`: exprValueHoldsType's answer, or the lane's own legalization carrying it (exprValueCarries). The one
// statement of the rule: the post-emission cross-check (requireHeldValueType) and the node policy's result conversion
// (NodePolicyTemplates.h) both read it.
template <typename Lane>
bool laneValueHoldsType(const Lane& lane, DataType actual, DataType held) {
  if (exprValueHoldsType(actual, held)) return true;
  if constexpr (LaneCarriesValueTypes<Lane>::value) {
    return lane.exprValueCarries(actual, held);
  } else {
    (void)lane;
    return false;
  }
}

// The one cross-check of the typed plan against a lane (ADR-0161), after each node's statement: the type the
// lane's value for node `index` holds is the type the plan holds that node in. A mismatch is a defect -- in the
// declaration of an input's type or in the lane's statement -- reported with the node, the op and both types,
// and never repaired here: no lane converts a value the plan holds in another type.
//
// It judges the types the plan DECIDES (ExprWalkPlan::heldDecided: the graph's own facts and what the caller
// declares), never the compute type assumed for a value nothing declares. A position is decided INT64 and judged
// like any other node: a lane reports its position values as the INT64 they are (a lane whose index register is
// 64 bits wide reports it so), and a lane that holds one narrower holds a value the plan does not.
template <typename Lane>
void requireHeldValueType(const Lane& lane, const char* laneName, const ExprNode& node, size_t index,
                          const ExprWalkPlan& plan, const typename Lane::Value& value) {
  if constexpr (LaneHeldValueTypes<Lane>::value) {
    if (!plan.heldIsDecided(static_cast<int32_t>(index))) return;
    const DataType held = plan.heldTypeOf(static_cast<int32_t>(index));
    if (held == DataType::UNKNOWN) return;
    const DataType actual = lane.exprValueType(value);
    if (laneValueHoldsType(lane, actual, held)) return;
    const std::string message = std::string("kernelspec: ") + laneName + " emitted node " + std::to_string(index) +
                                " (" + exprOpName(node.op) + ") holding " + DataTypeUtils::asString(actual) +
                                ", but the typed plan holds it as " + DataTypeUtils::asString(held) +
                                "; a lane statement receives its operands in the plan's types and returns the plan's type";
    THROW_EXCEPTION(message.c_str());
  } else {
    (void)lane;
    (void)laneName;
    (void)node;
    (void)index;
    (void)plan;
    (void)value;
  }
}

// The ExprTypeBinding of `lane`'s walk: its bound compute and integer width, what its caller declares of the
// INPUT ordinals (`rawInputs` names the raw predicates and their storage types, `inputTypes` the type of every
// other input whose caller states one; null: every input is held in the compute type by assumption) and the
// gather sources the dispatcher bound for this slot (activeExprGatherSources).
template <typename Lane>
ExprTypeBinding exprTypeBindingOf(const Lane& lane, const ExprRawInputs* rawInputs, const ExprInputTypes* inputTypes) {
  ExprTypeBinding binding;
  binding.compute = lane.boundCompute();
  binding.integerWidth = lane.integerWidth();
  const size_t rawCount = rawInputs != nullptr ? rawInputs->size() : 0;
  const size_t typeCount = inputTypes != nullptr ? inputTypes->size() : 0;
  const size_t count = std::max(rawCount, typeCount);
  binding.inputHeld.assign(count, DataType::UNKNOWN);
  binding.inputRaw.assign(count, static_cast<uint8_t>(0));
  for (size_t i = 0; i < count; ++i) {
    if (i < typeCount) binding.inputHeld[i] = (*inputTypes)[i];
    if (i < rawCount && (*rawInputs)[i] != DataType::UNKNOWN) {
      binding.inputHeld[i] = (*rawInputs)[i];
      binding.inputRaw[i] = 1;
    }
  }
  binding.gather = activeExprGatherSources();
  return binding;
}

// checkExprLane over a body the lane composes nothing of. `loopTyping` is non-null only for the body of a
// BOUNDED_LOOP node (the recursion below): the typing binding derived from the enclosing walk. Otherwise the
// body is typed under `lane`'s own binding and the caller's declared inputs (`rawInputs`, `inputTypes`), the same
// declarations the walk's emission is given.
template <typename Lane>
RouteVerdict checkComposedExprLane(const Lane& lane, const ExprLaneTable<Lane>& table, const ExprGraph& graph,
                                   const ExprWalkPlan& plan, const std::vector<ExprBound>* inputBounds,
                                   const ExprTypeBinding* loopTyping, const ExprRawInputs* rawInputs,
                                   const ExprInputTypes* inputTypes) {
  if (!plan.ok()) return plan.error;
  // The typed plan (typeExprWalk), verified once here for every lane: a program whose held types have no
  // defined conversion declines under the central marker -- one CENTRAL_COMPUTE_TYPE issue for the program,
  // not one EMISSION_DEFECT per lane that happens to build it. Typed over a copy: `plan` is the caller's.
  const ExprTypeBinding typing =
      loopTyping != nullptr ? *loopTyping : exprTypeBindingOf(lane, rawInputs, inputTypes);
  ExprWalkPlan typed = plan;
  typeExprWalk(graph, typed, typing);
  if (!typed.ok()) {
    const ExprOp failed =
        typed.errorNode >= 0 ? graph.nodes()[static_cast<size_t>(typed.errorNode)].op : ExprOp::INPUT;
    return RouteVerdict::decline(RouteCause::CENTRAL_COMPUTE_TYPE, routeExprPrimitive(failed),
                                 std::string(kCentralComputeTypePrefix) + typed.error);
  }
  // The derived-position bound (ExprLaneTable::positionsOnNarrowCarrier): a position node the lane would hold on a
  // carrier that cannot hold every value exprIntegerBounds allows it -- at 64 bits, the plan's INT64, with the
  // dispatch's position-leaf limit (activeExprPositionLimit) -- declines, so the slot routes rather than run a wrapped
  // or rounded position. Within the bound the carrier holds every position exactly, so every consumer reads native's
  // INT64 value. A position-carrier sentinel (matchPositionProgram's +-inf, INT64's extremes) fits no narrow carrier.
  if (table.holdsPositionsOnNarrowCarrier()) {
    const ExprBound carrier = narrowPositionCarrierRange(lane.integerWidth(), lane.boundCompute());
    // A position-carrier infinity resolves to the carrier's extreme (narrowPositionCarrierSentinel): every real
    // position must lie strictly below the greatest one, or a position could equal the sentinel.
    const LongType limit = activeExprPositionLimit();
    for (size_t i = 0; i < graph.nodes().size(); ++i) {
      const ExprNode& node = graph.nodes()[i];
      if (!plan.reachable[i] || node.op != ExprOp::CONST_F || !node.positionCarrierConst || !std::isinf(node.f))
        continue;
      if (limit < 0 || static_cast<double>(limit) >= carrier.hi)
        return RouteVerdict::decline(RouteCause::LANE_COMPUTE_TYPE, routeExprPrimitive(node.op),
                                     std::string("a position may reach the position-carrier sentinel this lane's ") +
                                         (lane.integerWidth() != 0 ? std::string("32-bit integer")
                                                                   : elementTypeInfo(lane.boundCompute()).name) +
                                         " carrier holds (ADR-0154 positions are INT64)");
      break;
    }
    std::vector<ExprBound> positionBounds;
    for (size_t i = 0; i < graph.nodes().size(); ++i) {
      if (!plan.reachable[i] || typed.positionValue[i] == 0 || typed.booleanValue[i] != 0) continue;
      if (positionBounds.empty())
        positionBounds = exprIntegerBounds(graph, 64, inputBounds, limit, &carrier);
      const ExprBound& bound = positionBounds[i];
      if (bound.lo >= carrier.lo && bound.hi <= carrier.hi) continue;
      const ExprOp op = graph.nodes()[i].op;
      return RouteVerdict::decline(
          RouteCause::LANE_COMPUTE_TYPE, routeExprPrimitive(op),
          std::string("a position at ") + exprOpName(op) + " is not proven within the integers this lane's " +
              (lane.integerWidth() != 0 ? std::string("32-bit integer") : elementTypeInfo(lane.boundCompute()).name) +
              " position carrier holds exactly (ADR-0154 positions are INT64)");
    }
    // The operands a position statement reads beside a position (typeExprWalk's position rule: a position node, or a
    // comparison with a position operand, reads every numeric operand as INT64) rest on the same carrier, so the
    // statement runs native's INT64 only where each such operand is one of the carrier's values too. The bound above
    // proves the position nodes; it says nothing of a comparison's operand (a boolean is no position) nor of an
    // operand an order-reading node bounds its result without (MIN / MAX / DIV / FMOD / BIT_AND). A non-position
    // operand rests on the carrier exactly when its held type converts into the carrier whole, when it is an integer
    // a modular node (ADD / SUB / MUL / BIT_AND / BIT_OR / BIT_XOR) of an integral carrier reads -- that node's
    // result is proven above, so its value modulo 2^32 is the result -- or when its own bound lies within the
    // carrier. Otherwise the slot declines rather than read a wrapped or saturated operand.
    const DataType carrierType = lane.integerWidth() != 0 ? DataType::INT32 : lane.boundCompute();
    for (size_t i = 0; i < graph.nodes().size(); ++i) {
      if (!plan.reachable[i]) continue;
      const ExprNode& node = graph.nodes()[i];
      if (!exprNodeRunsOnPositionCarrier(typed, graph, i)) continue;
      const bool position = typed.booleanValue[i] == 0 && typed.positionValue[i] != 0;
      const int32_t children[3] = {node.a, node.b, node.c};
      const bool modular = position && lane.integerWidth() != 0 &&
                           (node.op == ExprOp::ADD || node.op == ExprOp::SUB || node.op == ExprOp::MUL ||
                            node.op == ExprOp::BIT_AND || node.op == ExprOp::BIT_OR || node.op == ExprOp::BIT_XOR);
      for (int slot = 0; slot < 3; ++slot) {
        const int32_t child = children[slot];
        if (child < 0 || typed.operandType[i][static_cast<size_t>(slot)] != DataType::INT64) continue;
        if (typed.positionValue[static_cast<size_t>(child)] != 0) continue;
        const DataType held = typed.heldType[static_cast<size_t>(child)];
        if (held != DataType::UNKNOWN && conversionIsExact(held, carrierType)) continue;
        if (modular && elementTypeInfo(held).isInteger()) continue;
        if (positionBounds.empty()) positionBounds = exprIntegerBounds(graph, 64, inputBounds, limit, &carrier);
        const ExprBound& bound = positionBounds[static_cast<size_t>(child)];
        if (bound.lo >= carrier.lo && bound.hi <= carrier.hi) continue;
        return RouteVerdict::decline(
            RouteCause::LANE_COMPUTE_TYPE, routeExprPrimitive(node.op),
            std::string("a ") + elementTypeInfo(held).name + " operand " + exprOpName(node.op) +
                " reads beside a position is not proven within the integers this lane's " +
                (lane.integerWidth() != 0 ? std::string("32-bit integer") : elementTypeInfo(lane.boundCompute()).name) +
                " position carrier holds exactly (ADR-0154 positions are INT64)");
      }
    }
  }
  const ExprGraphScope<Lane> graphScope(lane, graph);
  // A node policy asked below reads the typed plan's facts for its node (activeExprNodeRunsOnPositionCarrier).
  const ExprTypedWalkScope typedWalk(graph, typed);
  const ExprIdiomPlan<Lane> idioms = planExprIdioms(table, graph, plan, exprWalkComputeType(lane));
  const auto& nodes = graph.nodes();
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (!plan.reachable[i]) continue;
    if (idioms.foldedCond[i]) continue;  // folded into its SELECT's idiom call; not an independent node
    const ExprNode& node = nodes[i];
    if ((node.op == ExprOp::INPUT || node.op == ExprOp::INPUT_SHIFTED) && node.index >= lane.inputCount())
      return std::string(table.laneName()) + " binds " + std::to_string(lane.inputCount()) +
             " inputs but the expression reads input " + std::to_string(node.index);
    // INPUT_GATHER's ordinal names a kernel tensor argument, not a bound value: every lane
    // resolves it through its own kernel input table (loadTensor / kernel.inputs.at /
    // arguments.at), which rejects an ordinal the kernel does not take during the emission
    // ADR-0141's probe runs. lane.inputCount() counts only the graph's bound values, so it is
    // no bound on a gather (dot_product_attention_v2's cache position, slot input 7, beside
    // one or two bound values).
    if (node.op == ExprOp::SCALAR_PARAM && node.index >= lane.scalarCount())
      return std::string(table.laneName()) + " binds " + std::to_string(lane.scalarCount()) +
             " scalars but the expression reads scalar " + std::to_string(node.index);
    // LOOP_RESULT/LOOP_CARRIED never reach a lane's table (no lane assigns
    // them; emitExpr resolves both directly from its own loop bookkeeping),
    // so there is no legality() to ask -- see ExprLaneTable::frameworkHandled.
    // The owning BOUNDED_LOOP node still goes through the normal check below.
    if (node.op == ExprOp::LOOP_RESULT || node.op == ExprOp::LOOP_CARRIED) continue;
    // Nor does STORAGE_ROUND under INTEGRAL compute: emitNode resolves it as
    // the identity (see there), so a lane's own STORAGE_ROUND admission -- a
    // statement about a float narrowing -- is not asked.
    if (ExprLaneTable<Lane>::integralStorageRound(lane, node)) continue;
    // An integer-only op (exprOpIsIntegralOnly: the bitwise ops, shifts,
    // rotations, MUL_HI, POSITION_WORD) has no meaning at a float type, and no
    // lane's statement for one is written for float operands. KernelSpec::
    // validate refuses a registered row whose described signature computes in
    // float and reaches one. A body that never went through that check (a
    // transient row, a signature that does not describe the body) is refused
    // here, once, for every lane, instead of by whichever lane statement it
    // reaches. The node's own type decides, as for the dtype domain below: a
    // node the walk proved a position is INT64 under a float row.
    if (exprOpIsIntegralOnly(node.op)) {
      const DataType computed = typed.nodeType[i] != DataType::UNKNOWN ? typed.nodeType[i] : lane.boundCompute();
      if (computed != DataType::UNKNOWN && DataTypeUtils::isR(computed))
        return RouteVerdict::decline(
            RouteCause::CENTRAL_COMPUTE_TYPE, routeExprPrimitive(node.op),
            std::string(kCentralComputeTypePrefix) + "the central program computes integer-only " +
                exprOpName(node.op) + " in " + DataTypeUtils::asString(computed) +
                "; a body that reaches it states INTEGRAL compute for its integer storage types");
    }
    // The SELECT node itself still goes through its own (generic, non-idiom)
    // legality below even when idioms.kind[i] != NONE: mapIdiom only waives
    // the CMP child above, never the SELECT's own entry in the table.
    RouteVerdict reason = table.legality(lane, node);
    if (!reason.empty()) return reason;
    // Typed central admission (primitive-dtype-domains.md steps 1 and 3): the
    // node's own type (ExprWalkPlan::nodeType: BOOL/INT64 when the walk proved
    // it boolean/a position (ADR-0154), the node's own type when its computeType
    // scopes it), else the lane's own bound compute type -- against this
    // op's declared DtypeDomainEntry. UNDECLARED (the default; no
    // dtypeDomain() call for this op/class, or boundCompute() is UNKNOWN for
    // an unscoped node) leaves today's behavior alone.
    {
      // The typed copy's node type: under an INTEGRAL binding a coordinate is a position (INT64) there, never in the
      // binding-free plan.
      const DataType domainType = typed.nodeType[i] != DataType::UNKNOWN ? typed.nodeType[i] : lane.boundCompute();
      if (domainType != DataType::UNKNOWN) {
        const DtypeDomainEntry domain = table.dtypeDomainOf(node.op, domainType);
        if (domain.mode == DtypeDomainMode::REJECT) {
          return RouteVerdict::decline(
              RouteCause::DTYPE_DOMAIN, routeExprPrimitive(node.op),
              std::string(kDtypeDomainDeclinePrefix) + table.laneName() + " rejects " + exprOpName(node.op) + " at " +
                  dtypeClassName(dtypeClassOf(domainType)) + " (" + DataTypeUtils::asString(domainType) + "): " +
                  (domain.reason != nullptr ? domain.reason : "declared dtype domain rejects this class"))
              .withToken("REJECT");
        }
        if (domain.mode == DtypeDomainMode::STORAGE_ONLY && !exprOpMovesBitsOnly(node.op)) {
          return RouteVerdict::decline(
              RouteCause::DTYPE_DOMAIN, routeExprPrimitive(node.op),
              std::string(kDtypeDomainDeclinePrefix) + table.laneName() + " moves " + exprOpName(node.op) + " at " +
                  dtypeClassName(dtypeClassOf(domainType)) + " (" + DataTypeUtils::asString(domainType) +
                  ") without computing on it, but this op is not a declared storage-only move: " +
                  (domain.reason != nullptr ? domain.reason : "declared dtype domain is storage-only for this class"))
              .withToken("STORAGE_ONLY");
        }
        // NATIVE/PROMOTE/UNDECLARED: unchanged behavior.
      }
    }
    // The walk's widening of a gathered stored value (ExprGatherSources),
    // admitted as the WIDEN it emits. A MAP row's own per-input conversions
    // are admitted by admitBody (MapTemplates.h).
    if (node.op == ExprOp::INPUT_GATHER &&
        (node.computeType == DataType::UNKNOWN || node.computeType == lane.boundCompute())) {
      const ExprGatherSources* sources = activeExprGatherSources();
      const DataType source =
          sources == nullptr ? DataType::UNKNOWN
                             : sources->gatherWidening(graph.gatherInfo(static_cast<int32_t>(i)).inputOrdinal,
                                                       lane.integerWidth(), lane.boundCompute());
      if (source != DataType::UNKNOWN && sources->widenRejection) {
        reason = sources->widenRejection(source, lane.boundCompute());
        if (!reason.empty()) return reason;
      }
    }
    // The device's float environment (DeviceProfile.h's FloatEnvironment),
    // per node of a FLOAT walk: integer arithmetic never observes it.
    if (lane.integerWidth() == 0) {
      const DeviceProfile* device = activeAdmissionDevice();
      // A node computed in DOUBLE on a device whose lowering legalizes it (TypeLegalization::FP64_SOFT_EXACT) runs on
      // integer words only -- the shared soft binary64 -- so no float instruction of the device touches it: its result is
      // native's whatever the device flushes, folds or contracts, and the float environment has nothing to decline. A
      // node of another precision inside the same row (a FLOAT32 scope) keeps the device's environment.
      const DataType nodeCompute = node.computeType != DataType::UNKNOWN ? node.computeType : lane.boundCompute();
      const bool exactSoftDouble = nodeCompute == DataType::DOUBLE && device != nullptr &&
                                   device->legalizes(TypeLegalization::FP64_SOFT_EXACT);
      if (device != nullptr && !device->floatEnvironment.native() && !exactSoftDouble) {
        reason = floatEnvironmentNodeRejection(*device, graph, static_cast<int32_t>(i),
                                               laneComparesOnBits<Lane>(table), table.laneName());
        if (!reason.empty()) return reason;
      }
    }
    // A BOUNDED_LOOP's body is a separate ExprGraph (KernelExpr.h's loops_),
    // never one of `graph`'s own nodes, so the loop above never looks inside
    // it -- legality(lane, node) above only admits the BOUNDED_LOOP op
    // itself, saying nothing about what runs inside it. Recurse into the
    // body with the same lane/table, mirroring emitExpr's own recursive step
    // (KernelExprEmitter.h's emitExpr, BOUNDED_LOOP branch: `emitExpr(lane,
    // table, loopDef.body, &carried)`) exactly: same composedBody()/width
    // resolution (so a node's own computeType inside the body, e.g. a wider
    // internal reflection, is honored exactly as it will be at emission
    // time), same ExprGraphScope save/restore (its doc comment already
    // anticipates this: "Restore the enclosing graph ... when a BOUNDED_LOOP
    // recursively emits a different body"). checkExprLane recurses back into
    // this function, so a nested BOUNDED_LOOP inside the body is checked too.
    // Without this, admission only ever validated the outer graph's nodes
    // and a loop body's own two-product sums (e.g. igamma/igammac's
    // continued-fraction recurrence) never saw FmaSumContraction's
    // admitFmaSum, so Triton/NVRTC/PTX/Vulkan admitted a body they then
    // failed to build (ADR-0141 admission/build mismatch).
    if (node.op == ExprOp::BOUNDED_LOOP) {
      const ExprLoopBody& loopDef = graph.loopBody(static_cast<int32_t>(i));
      // The body is typed under the loop's own scope and its carried slots' held types
      // (loopBodyTypeBinding), exactly as emitExpr's loopStep types it at emission.
      const ExprTypeBinding bodyTyping = loopBodyTypeBinding(typing, graph, typed, static_cast<int32_t>(i));
      const RouteVerdict loopReason =
          checkExprLane(lane, table, loopDef.body, planExprWalk(loopDef.body), nullptr, &bodyTyping);
      if (!loopReason.empty()) return loopReason;
    }
  }
  return RouteVerdict();
}

}  // namespace detail

// Out-of-line (declared inside the ExprLaneTable<Lane> class above): needs
// detail::planExprIdioms, defined just above in the detail namespace, which
// itself needs ExprLaneTable to be a complete type (idiomStatement). Mirrors
// checkComposedExprLane's fold exactly -- a mapIdiom-matched SELECT's CMP
// child (idioms.foldedCond[i]) is skipped here too -- so this reach query
// can never disagree with the checkExprLane/emitExpr walk about whether a
// slot is a native slot region (a lane that never calls mapIdiom gets
// foldedCond all zero, i.e. this is a no-op for it). Integer compositions are
// not expanded: an op the lane supplies stays a native slot region at every
// compute type, and native computes its integer meaning.
template <typename Lane>
const char* ExprLaneTable<Lane>::suppliedReach(const ExprGraph& graph) const {
  ExprGraph storage;
  const ExprGraph& body = composedBody(graph, storage, 32, false);
  const ExprWalkPlan plan = planExprWalk(body);
  if (!plan.ok()) return nullptr;
  // No lane instance here: the walk width is the same canonical FLOAT32 the
  // body above was composed at. A walk bound to another type folds no scoped
  // idiom and reports the comparison through its own legality instead.
  const detail::ExprIdiomPlan<Lane> idioms = detail::planExprIdioms(*this, body, plan, DataType::FLOAT32);
  const auto& nodes = body.nodes();
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (!plan.reachable[i] || idioms.foldedCond[i]) continue;
    if (entries_[static_cast<int>(nodes[i].op)].supplied) return exprOpName(nodes[i].op);
    // A BOUNDED_LOOP's body is its own ExprGraph (KernelExpr.h's loops_), not
    // one of `body`'s own nodes, so without this the reach query above could
    // never see a supplied op hiding inside a loop (e.g. igamma/igammac's
    // continued-fraction recurrence) -- disagreeing with a hypothetical
    // future lane that supplies one of those ops natively. Recurse the same
    // way checkComposedExprLane now does.
    if (nodes[i].op == ExprOp::BOUNDED_LOOP) {
      if (const char* inner = suppliedReach(body.loopBody(static_cast<int32_t>(i)).body)) return inner;
    }
  }
  return nullptr;
}

// Empty when `lane` can emit every reachable node of `graph` (`plan` is
// graph's own walk plan), after the ops it composes are expanded. `loopTyping`
// is non-null only for the body of a BOUNDED_LOOP node (checkComposedExprLane's
// recursion): the typing binding the enclosing walk derived for it. Null: the
// body is typed under `lane`'s own binding and the declared inputs of the
// call that will emit it (`rawInputs`, `inputTypes`: emitExpr's own), so an
// admission that states its inputs reaches the verdict the emission reaches.
template <typename Lane>
RouteVerdict checkExprLane(const Lane& lane, const ExprLaneTable<Lane>& table, const ExprGraph& graph,
                           const ExprWalkPlan& plan, const std::vector<ExprBound>* inputBounds = nullptr,
                           const ExprTypeBinding* loopTyping = nullptr, const ExprRawInputs* rawInputs = nullptr,
                           const ExprInputTypes* inputTypes = nullptr) {
  if (!plan.ok()) return plan.error;
  if (!table.sealed()) return "KernelExpr lane table is not sealed";
  ExprGraph storage;
  const ExprGraph& body = table.composedBody(graph, storage, detail::exprComputeWidth(lane, 0),
                                              lane.integerWidth() != 0, lane.boundCompute());
  if (&body == &graph)
    return detail::checkComposedExprLane(lane, table, graph, plan, inputBounds, loopTyping, rawInputs, inputTypes);
  return detail::checkComposedExprLane(lane, table, body, planExprWalk(body), inputBounds, loopTyping, rawInputs,
                                       inputTypes);
}

template <typename Lane>
RouteVerdict checkExprLane(const Lane& lane, const ExprLaneTable<Lane>& table, const ExprGraph& graph) {
  return checkExprLane(lane, table, graph, planExprWalk(graph));
}

// Why an ordered pick `graph` folds onto the lane's vendor primitive
// (ExprLaneTable::picksThrough) would not return native's operand on a NaN or
// a tie, or "". Each mapped SELECT-compare idiom binds its emitted operands
// (x, y; (y, x) under emitsSwapped) to the vendor's slots 0 and 1; under
// post-op fusion an operand the body computes may instead become the vendor's
// slot-0 accumulator. A CONST_F or a bound SCALAR_PARAM is a literal: never
// produced inside a partition, and NaN-free / nonzero by its value. An
// UNbound SCALAR_PARAM (out of `scalars`' range, or `scalars` empty) is still
// a boundary value by the same fusion semantics -- a row-uniform scalar the
// backend places from outside the partition -- just with unknown NaN-ness,
// so it is never rejected as "computed inside the slot" either, only bound
// conservatively (neither provably NaN-free nor provably nonzero).
// `convertedInputs[i]` marks an INPUT the lane converts before the pick, a
// value computed inside the slot. Any other INPUT is a slot input, whose
// producer the backend places: `fusedInputs` lists each one whose
// in-partition production would be inexact.
template <typename Lane>
std::string orderedPickRejection(const Lane& lane, const ExprLaneTable<Lane>& table, const ExprGraph& graph,
                                 const std::vector<double>& scalars, const std::vector<uint8_t>& convertedInputs,
                                 std::vector<int>* fusedInputs = nullptr) {
  const VendorPickContract* vendor = table.pickContract();
  if (vendor == nullptr) return "";
  ExprGraph storage;
  const ExprGraph& body = table.composedBody(graph, storage, detail::exprComputeWidth(lane, 0),
                                              lane.integerWidth() != 0, lane.boundCompute());
  const ExprWalkPlan plan = planExprWalk(body);
  if (!plan.ok()) return plan.error;
  const detail::ExprIdiomPlan<Lane> idioms =
      detail::planExprIdioms(table, body, plan, detail::exprWalkComputeType(lane));
  const auto& nodes = body.nodes();
  const auto literal = [&](int32_t n, double& value) {
    const ExprNode& node = nodes[static_cast<size_t>(n)];
    if (node.op == ExprOp::CONST_F) {
      value = node.f;
      return true;
    }
    if (node.op == ExprOp::SCALAR_PARAM && node.index >= 0 && static_cast<size_t>(node.index) < scalars.size()) {
      value = scalars[static_cast<size_t>(node.index)];
      return true;
    }
    return false;
  };
  const auto bind = [&](int32_t n, int slot) {
    PickOperandBinding binding;
    binding.vendorSlot = slot;
    double value = 0.0;
    if (literal(n, value)) {
      binding.neverNaN = !std::isnan(value);
      binding.neverSignedZero = value != 0.0;
    }
    return binding;
  };
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (idioms.kind[i] == SelectCompareIdiom::NONE) continue;
    OrderedPick native = selectIdiomOrderedPick(idioms.kind[i]);
    int32_t first = idioms.x[i];
    int32_t second = idioms.y[i];
    if (table.emitsIdiomSwapped(idioms.kind[i])) {
      std::swap(first, second);
      if (native.nanWinner >= 0) native.nanWinner = 1 - native.nanWinner;
      if (native.tieWinner >= 0) native.tieWinner = 1 - native.tieWinner;
    }
    const PickOperandBinding anchored[2] = {bind(first, 0), bind(second, 1)};
    std::string why = orderedPickBindingRejection(native, *vendor, anchored);
    if (!why.empty()) return why;
    double value = 0.0;
    if (!table.fusesPicksAsPostOps() || literal(second, value)) continue;
    const PickOperandBinding fused[2] = {bind(first, 1), bind(second, 0)};
    why = orderedPickBindingRejection(native, *vendor, fused);
    if (why.empty()) continue;
    const ExprNode& operand = nodes[static_cast<size_t>(second)];
    // A row-uniform SCALAR_PARAM is a boundary value exactly like a slot
    // INPUT, never an in-partition producer, whether or not `scalars` above
    // happened to resolve it to a known literal: the `literal(second, value)`
    // check just above already `continue`s for a RESOLVED scalar (a known
    // value, bound()'d NaN-free/nonzero like a CONST_F); this branch is only
    // reached for an UNRESOLVED one (out of `scalars`' range, or `scalars`
    // itself empty -- an admitGraph caller that has not threaded its bound
    // scalars through). Its runtime NaN-ness is unknown (bind() already
    // leaves it at the conservative neverNaN=false/neverSignedZero=false
    // default, so the anchored/fused hazard checks above still see it as a
    // value that could be NaN or a signed zero), but "unknown value" is not
    // "produced inside this slot": the backend places it as a scalar operand
    // from outside the compiled partition the same way it places a slot
    // INPUT, so it cannot become a fused post-op's in-partition accumulator
    // either. Treating it as "computed inside the slot" (the pre-fix
    // behavior) rejected rows a bound scalars vector would have admitted
    // fine, for no reason the fusion semantics support.
    const bool boundaryValue =
        operand.op == ExprOp::SCALAR_PARAM ||
        (operand.op == ExprOp::INPUT && operand.index >= 0 &&
         !(static_cast<size_t>(operand.index) < convertedInputs.size() &&
           convertedInputs[static_cast<size_t>(operand.index)] != 0));
    if (!boundaryValue)
      return "an ordered pick's second operand is computed inside the slot and can become a fused post-op's "
             "accumulator: " + why;
    if (fusedInputs != nullptr && operand.op == ExprOp::INPUT &&
        std::find(fusedInputs->begin(), fusedInputs->end(), operand.index) == fusedInputs->end())
      fusedInputs->push_back(operand.index);
  }
  return "";
}

template <typename Value>
struct ExprEmission {
  bool success = false;
  Value value{};  // output 0, the root
  bool booleanValue = false;
  // Every output, output 0 first, and each one's booleanness.
  std::vector<Value> outputs;
  std::vector<uint8_t> outputBoolean;
  std::string error;
};

// The type output `k` of `graph` holds as `lane` walks it -- the body
// emitExpr actually emits (composedBody, the same width and integral
// arguments): the node's own type when that output's node carries a computeType
// scope (a composed op's own nodes included, e.g. LGAMMA's DOUBLE
// composeLgammaCore, which rounds once at its consumer like native's
// sd_lgamma return), the target of an ExprOp::CONVERT that is the output itself
// (the value is already of that type, under an INTEGRAL walk as well), the
// typed plan's held type for an ExprOp::BITCAST that is the output itself
// (kspecBitcastResultType of its operand's held type: a FLOAT32 operand's INT32
// pattern, an INT16 operand's HALF -- never the compute type the operand was
// held in), UNKNOWN when it holds the lane's bound compute
// type. A consumer that narrows the value narrows FROM this type. An INTEGRAL
// walk's scoped output leaves its scope there through an explicit
// ExprOp::CONVERT pair (ADR-0165 Decision 1, composeIntegralFloatReturn) whose
// second target is the integral compute.
template <typename Lane>
DataType exprOutputValueType(const Lane& lane, const ExprLaneTable<Lane>& table, const ExprGraph& graph, int k) {
  ExprGraph storage;
  const ExprGraph& body = table.composedBody(graph, storage, detail::exprComputeWidth(lane, 0),
                                              lane.integerWidth() != 0);
  if (k < 0 || k >= body.outputCount()) return DataType::UNKNOWN;
  const ExprNode& root = body.nodes()[static_cast<size_t>(body.outputIndex(k))];
  if (root.op == ExprOp::CONVERT) return exprConvertTarget(root);
  // A runtime integral value of the call is held as its exact INT64 under every walk (KernelExpr.h), so its store
  // narrows from INT64 straight to storage, as native's (T) of an extent or an iArg rounds once.
  if (exprOpIsIntegralCallValue(root.op)) return DataType::INT64;
  // A BITCAST root holds the typed plan's held type (typeExprWalk): the opposite same-width
  // representation of its operand's held type, whether the operand is an INPUT leaf (the compute it
  // was loaded into), a CONVERT, a position or another BITCAST's pattern. This query has no call
  // site, so the body is typed under the lane's own compute alone.
  if (root.op == ExprOp::BITCAST) {
    ExprWalkPlan typed = planExprWalk(body);
    if (!typed.ok()) return DataType::UNKNOWN;
    ExprTypeBinding binding;
    binding.compute = lane.boundCompute();
    binding.integerWidth = lane.integerWidth();
    typeExprWalk(body, typed, binding);
    return typed.ok() ? typed.heldTypeOf(body.outputIndex(k)) : DataType::UNKNOWN;
  }
  ExprWalkPlan plan = planExprWalk(body);
  if (!plan.ok()) return DataType::UNKNOWN;
  if (lane.integerWidth() != 0) {
    // An INTEGRAL walk's positions include its coordinates and extents, which only its binding decides.
    ExprTypeBinding binding;
    binding.compute = lane.boundCompute();
    binding.integerWidth = lane.integerWidth();
    typeExprWalk(body, plan, binding);
    if (!plan.ok()) return DataType::UNKNOWN;
  }
  const auto at = static_cast<size_t>(body.outputIndex(k));
  // A position root -- REDUCE_POSITION's value, a carrier literal, an INTEGRAL walk's coordinate or extent, or a
  // value computed from one -- is held INT64 whatever the walk computes in, so its store narrows from INT64.
  if (plan.positionValue[at] != 0 && plan.booleanValue[at] == 0) return DataType::INT64;
  if (lane.integerWidth() != 0) return DataType::UNKNOWN;
  // A scope's own type, not the boolean type the walk plan gives a node of that kind.
  const DataType type = plan.nodeType[at];
  return type != DataType::UNKNOWN && type == root.computeType ? type : DataType::UNKNOWN;
}

// The type the typed plan decides output `k` of `graph` holds as `lane` walks it under its caller's declared
// inputs (`rawInputs`, `inputTypes`): DataType::UNKNOWN where the plan only assumes the lane's compute type, or
// the body does not type. `root` receives the op of the output's node. A caller checks it against the path the
// output takes to storage (MapTemplates.h's admitBody: the type its NARROW converts from), so an output whose
// held type is not the type its path reads is declined centrally, before any lane emits it.
template <typename Lane>
DataType exprOutputDecidedType(const Lane& lane, const ExprLaneTable<Lane>& table, const ExprGraph& graph, int k,
                               const ExprRawInputs* rawInputs, const ExprInputTypes* inputTypes, ExprOp& root) {
  ExprGraph storage;
  const ExprGraph& body = table.composedBody(graph, storage, detail::exprComputeWidth(lane, 0),
                                              lane.integerWidth() != 0, lane.boundCompute());
  if (k < 0 || k >= body.outputCount()) return DataType::UNKNOWN;
  ExprWalkPlan typed = planExprWalk(body);
  if (!typed.ok()) return DataType::UNKNOWN;
  typeExprWalk(body, typed, detail::exprTypeBindingOf(lane, rawInputs, inputTypes));
  if (!typed.ok()) return DataType::UNKNOWN;
  const int32_t index = body.outputIndex(k);
  root = body.nodes()[static_cast<size_t>(index)].op;
  // A position is decided INT64 and judged like any output: its path narrows from INT64 (exprOutputValueType).
  return typed.heldIsDecided(index) ? typed.heldTypeOf(index) : DataType::UNKNOWN;
}

// `loopCarriedBindings` is non-null exactly when this call evaluates a
// BOUNDED_LOOP body for one iteration (the recursive call a lane's
// BOUNDED_LOOP Statement makes through ExprStatementArgs::loopStep): LOOP_
// CARRIED leaves then read straight out of it instead of lane dispatch, and
// the upfront checkExprLane admission pass is skipped: the enclosing graph's
// own admission already checked this body (checkComposedExprLane recurses
// into every BOUNDED_LOOP body with the same lane and table).
//
// `rawInputs` (ExprRawInputs) names the INPUT ordinals bound as raw
// predicates; the walk passes each node's raw truthiness in its
// ExprStatementArgs. `inputTypes` (ExprInputTypes) declares the type every
// other input is bound in. Null: every input is bound in the compute type, by
// assumption. A declared type is decided in the typed plan, and the lane's
// value for every node is cross-checked against the plan's held type after its
// statement (LaneHeldValueTypes), so a declaration that does not describe the
// bound value is a defect reported at the first node that reads it.
// `inputBounds`: the intervals admission proved each INPUT within, the same
// ones it checked against (checkExprLane).
// `gatherConversion`: how each INPUT_GATHER's stored value becomes what the
// walk computes on (ExprGatherSources); a graph that gathers fails closed
// without one.
// `loopTyping`: non-null exactly for a BOUNDED_LOOP body's iteration (the
// recursive call below): the typing binding derived from the enclosing walk's
// typed plan (loopBodyTypeBinding: the loop's own scope as the body's compute,
// its carried slots typed by their initial values), the binding admission typed
// the body under. Null: the body is typed under `lane`'s own binding and
// `rawInputs`. Every statement reads the resulting held types through
// ExprStatementArgs::held / operandTypes.
template <typename Lane>
ExprEmission<typename Lane::Value> emitExpr(Lane& lane, const ExprLaneTable<Lane>& table, const ExprGraph& graph,
                                             const std::vector<typename Lane::Value>* loopCarriedBindings = nullptr,
                                             const ExprRawInputs* rawInputs = nullptr,
                                             const std::vector<ExprBound>* inputBounds = nullptr,
                                             const ExprGatherConversion<typename Lane::Value>* gatherConversion =
                                                 nullptr,
                                             const ExprTypeBinding* loopTyping = nullptr,
                                             const ExprInputTypes* inputTypes = nullptr) {
  using Value = typename Lane::Value;
  ExprEmission<Value> result;
  const ExprWalkPlan graphPlan = planExprWalk(graph);
  if (!loopCarriedBindings) {
    result.error = checkExprLane(lane, table, graph, graphPlan, inputBounds, nullptr, rawInputs, inputTypes).text();
    if (!result.error.empty()) return result;
  }
  ExprGraph storage;
  const ExprGraph& body = table.composedBody(graph, storage, detail::exprComputeWidth(lane, 0),
                                              lane.integerWidth() != 0, lane.boundCompute());
  const detail::ExprGraphScope<Lane> graphScope(lane, body);
  ExprWalkPlan plan = &body == &graph ? graphPlan : planExprWalk(body);
  // The typed plan, computed once: every statement reads its node's held type and operand types from it
  // (ExprStatementArgs::held / operandTypes). Admission typed this same body under the same binding
  // (checkComposedExprLane), so a body that reaches here types without error; the check keeps a loop body,
  // whose admission ran with its enclosing graph, from emitting an untyped node.
  const ExprTypeBinding typing =
      loopTyping != nullptr ? *loopTyping : detail::exprTypeBindingOf(lane, rawInputs, inputTypes);
  typeExprWalk(body, plan, typing);
  if (!plan.ok()) {
    result.error = plan.error;
    return result;
  }

  const auto idioms = detail::planExprIdioms(table, body, plan, detail::exprWalkComputeType(lane));
  const auto& nodes = body.nodes();
  std::vector<Value> values(nodes.size());
  // Raw truthiness by node index: only an INPUT bound as a raw predicate holds
  // its storage type (composition never rewrites INPUT ordinals).
  std::vector<DataType> raw(nodes.size(), DataType::UNKNOWN);
  if (rawInputs != nullptr) {
    for (size_t i = 0; i < nodes.size(); ++i) {
      const ExprNode& node = nodes[i];
      if (node.op == ExprOp::INPUT && node.index >= 0 && static_cast<size_t>(node.index) < rawInputs->size())
        raw[i] = (*rawInputs)[static_cast<size_t>(node.index)];
    }
  }
  // ExprStatementArgs::quotientInCarrier by node index: an integer DIV
  // (ExprWalkPlan::nodeType not a float type -- a computeType-scoped float DIV is
  // its own floating division) whose operands exprIntegerBounds proves within
  // the lane's declared quotient carrier (ExprLaneTable::quotientsThrough).
  std::vector<uint8_t> quotientInCarrier(nodes.size(), 0);
  if (lane.integerWidth() != 0 && table.quotientCarrier() != DataType::UNKNOWN) {
    const double exact = std::ldexp(1.0, elementTypeInfo(table.quotientCarrier()).mantissaBits + 1);
    std::vector<ExprBound> bounds;
    for (size_t i = 0; i < nodes.size(); ++i) {
      if (!plan.reachable[i] || nodes[i].op != ExprOp::DIV) continue;
      if (elementTypeInfo(plan.nodeType[i]).isFloat()) continue;
      if (bounds.empty()) bounds = exprIntegerBounds(body, lane.integerWidth(), inputBounds);
      bool within = true;
      for (const int32_t child : {nodes[i].a, nodes[i].b}) {
        const ExprBound& bound = bounds[static_cast<size_t>(child)];
        within = within && std::max(std::fabs(bound.lo), std::fabs(bound.hi)) <= exact;
      }
      quotientInCarrier[i] = within ? 1 : 0;
    }
  }
  // Indexed like `values`; populated only at a BOUNDED_LOOP node's own index,
  // holding that loop's final K carried values for any LOOP_RESULT reading it.
  std::vector<std::vector<Value>> loopResults(nodes.size());
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (!plan.reachable[i]) continue;
    if (idioms.foldedCond[i]) continue;  // folded into its SELECT's idiom call below; never emitted on its own
    const ExprNode& node = nodes[i];
    if (node.op == ExprOp::LOOP_CARRIED) {
      values[i] = (*loopCarriedBindings)[static_cast<size_t>(node.index)];
      continue;
    }
    if (node.op == ExprOp::BOUNDED_LOOP) {
      const ExprLoopBody& loopDef = body.loopBody(static_cast<int32_t>(i));
      std::vector<Value> initial;
      initial.reserve(loopDef.initialValues.size());
      for (int32_t srcIndex : loopDef.initialValues) initial.push_back(values[static_cast<size_t>(srcIndex)]);
      std::vector<Value>& outputs = loopResults[i];
      outputs.assign(loopDef.initialValues.size(), Value{});
      // The body is typed under the loop's own scope and carried slots (loopBodyTypeBinding): the binding
      // admission handed the same body (checkComposedExprLane).
      const ExprTypeBinding bodyTyping = loopBodyTypeBinding(typing, body, plan, static_cast<int32_t>(i));
      std::function<std::vector<Value>(const std::vector<Value>&)> step =
          [&lane, &table, &loopDef, gatherConversion, bodyTyping](const std::vector<Value>& carried) -> std::vector<Value> {
            ExprEmission<Value> inner =
                emitExpr(lane, table, loopDef.body, &carried, nullptr, nullptr, gatherConversion, &bodyTyping);
            if (!inner.success) THROW_EXCEPTION(("kernelspec: bounded_loop body: " + inner.error).c_str());
            return inner.outputs;
          };
      ExprStatementArgs<Value> args{node,          nullptr, nullptr,  nullptr,  false,
                                    values.data(), loopDef.cap, &initial, step,     &outputs};
      args.held = plan.heldType[i];
      args.heldValues = plan.heldType.data();
      args.operandTypes = plan.operandType[i];
      // The lane's Statement opens a real bounded loop (e.g. scf::WhileOp)
      // and writes the final carried values into *args.loopOutputs; its own
      // return value is unused for this op.
      table.emitNode(lane, args);
      continue;
    }
    if (node.op == ExprOp::LOOP_RESULT) {
      values[i] = loopResults[static_cast<size_t>(node.a)].at(static_cast<size_t>(node.index));
      continue;
    }
    if (node.op == ExprOp::INPUT_GATHER) {
      const ExprGather& gatherDef = body.gatherInfo(static_cast<int32_t>(i));
      std::vector<Value> coords;
      coords.reserve(gatherDef.axisValues.size());
      for (int32_t srcIndex : gatherDef.axisValues) coords.push_back(values[static_cast<size_t>(srcIndex)]);
      ExprStatementArgs<Value> args{node, nullptr, nullptr, nullptr, false, values.data()};
      // The lane loads a KERNEL input: the body's ordinal through the bound sources' kernelInputs (a staged
      // row-call part's own operand numbering, ExprGatherSources), the conversion below keeps the body's ordinal.
      const ExprGatherSources* gatherSources = activeExprGatherSources();
      args.gatherInput =
          gatherSources != nullptr ? gatherSources->kernelInputOf(gatherDef.inputOrdinal) : gatherDef.inputOrdinal;
      if (args.gatherInput < 0)
        THROW_EXCEPTION("kernelspec: an INPUT_GATHER names an operand that is no kernel input (ExprGatherSources)");
      args.gatherCoords = &coords;
      args.held = plan.heldType[i];
      args.heldValues = plan.heldType.data();
      args.operandTypes = plan.operandType[i];
      const Value stored = table.emitNode(lane, args);
      if (gatherConversion == nullptr || !*gatherConversion)
        THROW_EXCEPTION("kernelspec: an INPUT_GATHER was emitted with no conversion of its stored value "
                        "(ExprGatherSources)");
      values[i] = (*gatherConversion)(gatherDef.inputOrdinal, stored, node.computeType);
      detail::requireHeldValueType(lane, table.laneName(), node, i, plan, values[i]);
      continue;
    }
    if (node.op == ExprOp::SELECT && idioms.kind[i] != SelectCompareIdiom::NONE) {
      // Mirrors checkComposedExprLane: the SELECT's own legality was already
      // checked generically there, but its emission is the idiom's single
      // call instead of a SELECT-over-CMP walk, so the (now-folded) CMP
      // child's statement is never invoked.
      const auto idiomCall = table.idiomStatement(idioms.kind[i]);
      values[i] = idiomCall(lane, values[static_cast<size_t>(idioms.x[i])],
                            values[static_cast<size_t>(idioms.y[i])]);
      continue;
    }
    ExprStatementArgs<Value> args{node,
                                  node.a >= 0 ? &values[static_cast<size_t>(node.a)] : nullptr,
                                  node.b >= 0 ? &values[static_cast<size_t>(node.b)] : nullptr,
                                  node.c >= 0 ? &values[static_cast<size_t>(node.c)] : nullptr,
                                  plan.booleanValue[i] != 0,
                                  values.data()};
    args.rawTruthiness = raw[i];
    args.rawValues = raw.data();
    args.positionValues = plan.positionValue.data();
    args.position = plan.positionValue[i] != 0;
    args.held = plan.heldType[i];
    args.heldValues = plan.heldType.data();
    args.operandTypes = plan.operandType[i];
    args.quotientInCarrier = quotientInCarrier[i] != 0;
    if (node.op == ExprOp::CONST_F || node.op == ExprOp::SCALAR_PARAM) {
      args.literal = resolveExprLiteral(node, node.op == ExprOp::SCALAR_PARAM ? lane.scalarValue(node.index) : node.f,
                                        lane.boundCompute(), lane.integerWidth() != 0);
      // A position-carrier infinity on a narrow position carrier is that carrier's extreme (the sentinel rule).
      if (node.op == ExprOp::CONST_F && args.literal.positionCarrier && std::isinf(node.f) &&
          table.holdsPositionsOnNarrowCarrier())
        args.literal = narrowPositionCarrierSentinel(
            args.literal, node.f > 0.0, narrowPositionCarrierRange(lane.integerWidth(), lane.boundCompute()));
    }
    else if (exprOpIsComparison(node.op)) {
      // A scoped comparison orders in its own declared type, exactly as a scoped literal resolves
      // (resolveExprLiteral): integral when the scope is an integer type (crelu's INT64 index
      // arithmetic inside a float row), a float of the scope's width otherwise. Reading the walk's
      // ambient ordering instead sent an INT64-scoped CMP_* down a lane's float compare, which on
      // Vulkan read the null float type of the INT64 scope.
      // An unscoped comparison whose operands the typed plan reads as integers (typeExprWalk: the common held
      // type of its operands, e.g. INT64-scoped index arithmetic compared inside a float row -- the slice-window
      // scatter's q * stride == c - begin and 0 <= q < count) orders as that integer type, in its own signedness:
      // the values the lane compares are held in it (requireHeldValueType), so the walk's ambient float order
      // would hand a float compare integer operands (CPU-MLIR's arith.cmpf on i64), and an INTEGRAL walk's
      // ambient type would order them in another type's signedness. A float operand keeps the ambient order.
      const DataType read =
          args.operandTypeOf(0) != DataType::UNKNOWN ? args.operandTypeOf(0) : args.operandTypeOf(1);
      if (node.computeType != DataType::UNKNOWN)
        args.compare = resolveExprCompareOrder(args.positionOperand(),
                                               elementTypeInfo(node.computeType).isInteger(), node.computeType);
      else if (read != DataType::UNKNOWN && elementTypeInfo(read).isInteger())
        args.compare = resolveExprCompareOrder(args.positionOperand(), true, read);
      else
        args.compare =
            resolveExprCompareOrder(args.positionOperand(), lane.integerWidth() != 0, lane.boundCompute());
    }
    values[i] = table.emitNode(lane, args);
    // The one cross-check of the plan against the lane (ADR-0161): the statement returned the type the plan
    // holds this node in. It never converts: a mismatch is a defect named with the node, the op and both types.
    detail::requireHeldValueType(lane, table.laneName(), node, i, plan, values[i]);
  }
  for (int32_t k = 0; k < body.outputCount(); ++k) {
    const auto index = static_cast<size_t>(body.outputIndex(k));
    result.outputs.push_back(values[index]);
    result.outputBoolean.push_back(plan.booleanValue[index]);
  }
  result.success = true;
  result.value = result.outputs[0];
  result.booleanValue = result.outputBoolean[0] != 0;
  return result;
}

// ── shared admission ────────────────────────────────────────────────────────

// The KernelDTypeMask bit of a storage type; 0 for a type no mask names.
uint32_t kernelDTypeBit(DataType type);

// The spec for a slot: the explicit legacy identity when the slot carries a
// legacy family, otherwise the canonical descriptor hash (or its registered
// descriptor alias). Registers the builtin specs on first use.
const KernelSpec* resolveKernelSpec(LongType descriptorHash, int legacyFamily, int legacyOpNum);

// A variadicFold template row's own numInputs/signatures/body stay at their
// permanently-empty fixed-arity defaults (KernelSpec.h's variadicFold doc
// comment) -- only admitKernelExpr, given real call-site dtypes, resolves the
// concrete per-arity row. A dtype-free structural consumer (a lane's own
// body-only admission gate, KernelLaneCoverage's coverage probe) has no
// dtypes to resolve with yet, but still needs the row's real body/signatures
// at a known `arity` to decide whether it is lowerable at all. This picks one
// representative dtype per input/output position from the first
// variadicSignature family that both covers `arity` and describes a body
// (bodyDescribes), then defers to the same resolution and process-lifetime
// cache admitKernelExpr uses for a real call, so a structural gate and the
// typed emission path at the same (row, arity) always agree on one concrete
// KernelSpec -- never a second, independently-derived body. Returns `row`
// unchanged when it is not a variadicFold row (nothing to resolve), or
// nullptr when no family covers `arity` (e.g. below minVariadicInputs) -- an
// ordinary decline, not a special case callers must guard against.
//
// The returned row is STRUCTURAL ONLY: a representative dtype, not the
// invocation's real one, built it, so it is good for arity/body-shape
// questions (does this many inputs resolve to a body at all, does the body
// only reach legal nodes) and nothing that depends on the actual dtype. It
// must never reach typed admission (admitKernelExpr/planKernelExprMap):
// those take the original variadicFold template row and resolve it again
// themselves at the invocation's real (inputTypes, outputType), because
// variadicBody(g, arity, computeType) is allowed to depend on computeType --
// a lane that instead forwarded this structural row would hand admission a
// body frozen at the wrong dtype's computeType.
const KernelSpec* kernelExprEffectiveRow(const KernelSpec* row, int32_t arity);

// One admitted invocation of a spec's body. INPUT values reach the body in
// `compute`: each input is loaded in its own storage type, first converted to
// `storage` when convertInputsToOutput, then widened to `compute`. The root is
// rounded to `storage` once. Scalars are rounded into `storage`, as the
// native kernels' static_cast<T>(tArg) does -- except a ScalarParamSpec
// marked exactCompare, which is rounded through floorToStorage/
// ceilToStorage onto the storage type of the tensor operand it is compared
// against in the body, directed so that comparison's boolean result agrees
// with native's own un-rounded compare for every value of that operand
// (thresholdedrelu_bp's theta; see resolveExactCompareDirection and
// ScalarParamSpec::exactCompare's doc comment). Under an INTEGRAL signature
// `compute` is native C++'s own integral promotion of `valueStorage`
// (KernelExprEmitter.cpp's integralPromotedCompute): `valueStorage` itself
// for INT32/UINT32/INT64/UINT64 (C++ does not promote them), else INT32 --
// RowDispatchSelect.cpp's describeMap rewrites the body for that promotion
// (composeIntegralPromotionGraph, KernelExprMath.h) before any lane renders
// it.
struct KernelExprInvocation {
  const KernelSpec* spec = nullptr;
  const KernelTypeSignature* signature = nullptr;  // null under the v1 dtype mask
  DataType storage = INHERIT;
  DataType compute = INHERIT;  // FLOAT32 or DOUBLE; valueStorage's own C++ integral promotion under INTEGRAL
  // The body's own shared value type (admitKernelExpr's valueStorage):
  // `storage` (the output's), except when the matched signature pins
  // `output` independently of the value type (a predicate, a selection's
  // BOOL-value row, or an index-producing fold), where it is the inputs'
  // shared type instead. Under INTEGRAL this is what `compute` promoted
  // from (KernelExprEmitter.cpp's integralPromotedCompute) -- the type
  // RowDispatchSelect.cpp's describeMap rewrites the body for
  // (composeIntegralPromotionGraph), never `storage` itself, since the two
  // diverge for exactly the rows this field exists to disambiguate.
  DataType valueStorage = INHERIT;
  bool convertInputsToOutput = false;
  std::vector<DataType> inputs;
  // Each output's storage type, output 0 (`storage`) first; output k of a
  // multi-output body stores its likeInput's type.
  std::vector<DataType> outputs;
  // Nonempty only when a carried signature was selected. Each entry is the
  // dtype of the corresponding output seen by the native body, not the buffer.
  std::vector<DataType> fp8BodyInputs;
  std::vector<DataType> fp8BodyOutputs;
  std::vector<double> scalars;
  // The SCALAR_INTEGRAL values (KernelExpr.h), in ordinal order: the call's exact INT64 extents and arguments the
  // describeMap restatement binds (planKernelExprMap's integralScalars). Never rounded into `storage`, never bounded
  // at 2^53, and never part of the program's identity; empty for every other plan.
  std::vector<LongType> integralScalars;
  std::string rejection;

  bool admitted() const { return spec != nullptr && rejection.empty(); }
};

// Rejects an absent or reduction spec, one without a body, an arity
// mismatch, and every dtype tuple that
// no body-describing signature (or, without signatures, the v1 uniform float
// mask) covers. Operand placement is not an admission question: every lane
// places operands through planKernelExprMap. `tArgs` are the op's extra
// params: the slot's tArgs after the ones it binds as spec inputs
// (bindKernelExprTArgInputs), which is where the legacy wrappers read
// extraParams from, so a scalar's tArgIndex indexes them. `fp8CallMode` is the FP8
// legalization mode native takes for the slot's call (Fp8LegalizedCall.h
// slotFp8CallMode; 0 for a call holding no FP8 array).
KernelExprInvocation admitKernelExpr(const KernelSpec* spec, const std::vector<DataType>& inputTypes,
                                     DataType outputType, const double* tArgs, int numTArgs, uint8_t fp8CallMode);

// planKernelExprMap's binding and admission with each of the slot's
// `tensorInputs` tensor inputs and its output held in `storage`, before any
// shape exists: what a lane checks of a slot it has no arrays for yet. `tArgs`
// are the slot's, and so is `fp8CallMode` (admitKernelExpr).
KernelExprInvocation admitKernelExprUniform(const KernelSpec* spec, int tensorInputs, DataType storage,
                                            const double* tArgs, int numTArgs, uint8_t fp8CallMode);

// planKernelExprMap's binding and admission with the slot's actual tensor
// input dtypes and output dtype: the tArg calling-convention check, the
// tArg-bound spec inputs (a legacy scalar op's scalar operand) appended after
// `tensorTypes`, then admitKernelExpr over the tArgs left after them. The one
// admission sequence every build path and every partition-time check uses.
// `fp8CallMode` is the slot's (admitKernelExpr).
KernelExprInvocation admitKernelExprForTensors(const KernelSpec* spec, const std::vector<DataType>& tensorTypes,
                                               DataType outputType, const double* tArgs, int numTArgs,
                                               uint8_t fp8CallMode);

// The shape one input is read in over the index space, and the order a
// reshape to it reads the input's elements in. A firstElement input (a
// scalarBoundInputs ordinal) is read as its element 0 everywhere, whatever its
// own shape; its `shape` is {}. A gathered input (KernelOperandAlignment::
// GATHERED) is read only through the body's INPUT_GATHER leaves; its `shape`
// is its own, and no READ token ever addresses it positionally. A flat-gathered
// input (GATHERED_FLAT) is gathered too, but its `shape` is the one-axis stream
// {length} its leaves name a position in, whatever its own rank.
struct KernelExprAlignedOperand {
  std::vector<LongType> shape;
  char reshapeOrder = 'c';
  bool firstElement = false;
  bool gathered = false;
};

// Places every spec input over the index space `space` (output 0's shape) by
// its KernelOperandAlignment: aligned[i].shape is the shape input i is read in,
// which then broadcasts TRAILING into the space; it is the input's own shape
// unless the rule reshapes it. A GATHERED input is never placed over the space:
// its own shape is kept and the broadcast placement check is skipped, because
// the body reads it through INPUT_GATHER leaves at body-computed coordinates.
// `inputOrders` are the inputs' own orderings
// ('c' or 'f'); a SHARED_AXES or REDUCED_AXES reshape reads the input in its
// own ordering, a LEADING one in C order. iArgs, bArgs and tArgs are the op's
// (prelu's shared axes, biasadd's NCHW flag, a reduction gradient's axes and
// keepDims). Empty on success, otherwise why an input does not align, exactly
// where the native op rejects it.
// `inputStrides`, when given, holds each input's element strides in the order
// of `inputShapes` (one per axis): what a GATHERED_FLAT operand's layout is
// held to. How native reads it the row declares (KernelSpec::operandReads):
// its own buffer, whose strides must then be dense in C order (the only layout
// whose buffer is the C-order stream the body names positions in), or its
// logical C-order stream, which every layout is. A call that gives no strides
// cannot show the first, so such an operand then declines; every other rule
// ignores them.
std::string alignKernelExprOperands(const KernelSpec& spec, const std::vector<std::vector<LongType>>& inputShapes,
                                    const std::vector<char>& inputOrders, const std::vector<LongType>& space,
                                    const LongType* iArgs, int numIArgs, const bool* bArgs, int numBArgs,
                                    const double* tArgs, int numTArgs,
                                    std::vector<KernelExprAlignedOperand>& aligned,
                                    const std::vector<std::vector<LongType>>* inputStrides = nullptr);

// How a tensor input is read over an index space: the READ token's scales and
// order (KernelTemplates.h). The element at space coordinate c is the input's
// element at position sum_d c[d] * scales[d] of its elements taken in `order`.
struct KernelExprRead {
  std::vector<LongType> scales;
  char order = 'c';
};

// The read of an input of shape `own` placed as `aligned` over `space`.
KernelExprRead kernelExprRead(const std::vector<LongType>& own, const KernelExprAlignedOperand& aligned,
                              const std::vector<LongType>& space);

// The per-axis form of kernelExprRead's placement (ADR-0194 section 7 amendment, ruling 80608be6): `axes[d]` is the
// axis of an input of shape `own` whose coordinate `read` takes at axis d of `space`, or -1 where it broadcasts
// (scale 0); every unit axis of `own` is read at coordinate 0. False when no such map states `read`: a regrouping
// reshape read in its own order, a first-element or gathered read of a non-unit operand, or scales that are not
// `own`'s dense C-order strides placed in axis order.
bool kernelExprReadAxes(const std::vector<LongType>& own, const KernelExprRead& read,
                        const std::vector<LongType>& space, std::vector<int>& axes);

// The read of a forwarding row's operand (identity, assign, cast: rows with no
// body): one of the output's length is read at the output's own position, in
// C order on both sides; one element is read everywhere. Empty on success,
// otherwise why the operand is neither.
std::string kernelExprCopyRead(const std::vector<LongType>& own, const std::vector<LongType>& space,
                               KernelExprRead& read);

// Whether `read` of an input of shape `own` takes, at every C-order index of
// `space`, the input's element at that same C-order index: a lane holding one
// position at a time may then pass a value an earlier op computed at that
// index instead of reading it.
bool kernelExprReadIsIndex(const std::vector<LongType>& own, const KernelExprRead& read,
                           const std::vector<LongType>& space);

// The position a READ at `scales` takes for the C-order index i of `space`,
// as the terms a lane folds with its own integer statements: the index itself
// when `atIndex`, otherwise sum_t ((i / terms[t].divisor) % terms[t].extent) *
// terms[t].scale (zero with no terms). Every coordinate wraps at its extent,
// so an index past the space still reads in bounds.
struct KernelExprPositionTerm {
  LongType divisor = 1;
  LongType extent = 1;
  LongType scale = 0;
};
struct KernelExprPosition {
  bool atIndex = false;
  std::vector<KernelExprPositionTerm> terms;
};
KernelExprPosition kernelExprPosition(const std::vector<LongType>& space, const std::vector<LongType>& scales);

// The index-space axes (in the space's rank) a value aligned as `aligned`
// broadcasts along: those where the right-aligned shape is 1 or absent and the
// space's dimension is not 1. A sumsBroadcastAxes output sums over them.
std::vector<int> kernelExprBroadcastAxes(const std::vector<LongType>& aligned, const std::vector<LongType>& space);

// The value static_cast<T>(value) holds for storage type T, as a double.
double roundToStorage(double value, DataType storage);

// True when `signature` describes inputs of `inputTypes` producing `outputType`:
// each input's dtype is in its mask (one shared dtype under sameInputTypes),
// and the output is input 0's dtype under SAME_AS_INPUT0, else in the output
// mask. The one signature match admitKernelExpr and the reduction contract's
// accumulator choice (ReduceContract.cpp) both key on.
bool signatureCovers(const KernelTypeSignature& signature, const std::vector<DataType>& inputTypes,
                     DataType outputType);

// Spec inputs an invocation binds from tArgs rather than as tensors, after its
// tensor inputs. A legacy SCALAR or SCALAR_BOOL op given one tensor reads its
// scalar operand, spec input 1, from tArg 0 (LegacyScalarOp,
// LegacyScalarBoolOp). types[i] is the dtype of the scalar NDArray native
// builds and values[i] the value it holds.
struct KernelExprTArgInputs {
  std::vector<DataType> types;
  std::vector<double> values;
  // A scalarBoundCompareInputs row's compare words, parallel to `values`
  // (scalarBoundWordValue: c_lo, c_hi), held in the same types.
  std::vector<double> compares;
};

// RuntimeStateContent::BOUND_WORDS (ADR-0194): a scalarBoundCompareInputs
// row's (clipbyvalue's) tArg bounds as the words its body reads, in input-0
// storage `storage`: word k < bounds is bound k's value, word bounds + k its
// compare -- v_lo, v_hi, c_lo, c_hi, exactly as clip_bound_words.h's
// clipBoundWordsFromDoubles defines them for native. 0 words for any other row.
int scalarBoundWordCount(const KernelSpec* spec);
// The word's storage bits (the low sizeOf(storage) bytes, value-encoded).
uint64_t scalarBoundWordBits(const KernelSpec* spec, DataType storage, const double* tArgs, int numTArgs, int word);
// The word as a double (exact for every float storage and every integer word within 2^53).
double scalarBoundWordValue(const KernelSpec* spec, DataType storage, const double* tArgs, int numTArgs, int word);

// How many spec inputs the invocation binds from tArgs.
int kernelExprTArgInputCount(const KernelSpec* spec, int tensorInputs, int numTArgs);
// Why the spec does not describe the invocation's tArg calling convention, or
// empty: a scalarBoundInputs row given tArgs and some but not all of its bound
// tensors (the native op reads the bounds from tArgs and ignores the tensors),
// or tArg bounds that break the row's tArgBoundsAscending precondition. Every
// lane's admission consults it, so such a slot runs the native op.
std::string kernelExprTArgInputRejection(const KernelSpec* spec, int tensorInputs, const double* tArgs,
                                         int numTArgs);
KernelExprTArgInputs bindKernelExprTArgInputs(const KernelSpec* spec, const std::vector<DataType>& tensorInputTypes,
                                              DataType outputType, const double* tArgs, int numTArgs);

// ── the MAP plan ────────────────────────────────────────────────────────────

// One spec input of a MAP. A tensor input is the slot's tensor `stream`, held
// in `storage` and read over the index space as `read`; under the OUTPUT
// compute rule (viaOutput) it first takes the value the output storage holds.
// A bound input is the tArg value `constant`, as the body reads it.
struct KernelExprMapInput {
  bool bound = false;
  // A tensor stream (shapeKnown/stream set below) whose VALUE, not its
  // per-element content, the vendor bakes into its artifact -- the row's own
  // KernelSpec::scalarBoundInputs ordinals (clipbyvalue's dynamic min/max
  // tensors). Unlike `bound` (a tArg-literal, value known now), the value
  // here is only known at call time, so planKernelExprMap below never reads
  // it -- it only marks the ordinal. The central ELEMENTWISE/1 projection
  // (RowDispatch.cpp) excludes a valueBaked input from its tensor-stream
  // count and from the single-stream pick, exactly as it already excludes
  // `bound` inputs, then re-attaches it to the resolved call separately so a
  // vendor primitive can still read its real value.
  bool valueBaked = false;
  int stream = 0;
  DataType storage = UNKNOWN;
  KernelExprRead read;
  // The tensor input's own logical shape (`shapeKnown`): an expanded READ
  // (KernelTemplates.h expandRead) presents a whole read as the input itself,
  // and admission compares the read's prefix with the input's element count.
  std::vector<LongType> shape;
  bool shapeKnown = false;
  bool viaOutput = false;
  double constant = 0.0;
  // Set for a GATHERED operand (KernelOperandAlignment::GATHERED): the body
  // reads it only through INPUT_GATHER leaves, so the value bound for its
  // INPUT ordinal is the operand's own whole self (bodyValues reads it at its
  // own C-order position, never positionally over the index space), and the
  // gather statements address the operand through it or through the kernel's
  // own argument, whichever their lane keeps.
  bool gathered = false;
  // Set only for a selection's condition (a signature with a predicateInputs
  // bit for this input -- KernelSpec.h): the body's truthy() (ExprOp::TRUTH) tests it
  // in `storage` directly. planKernelExprMap sets this; MapTemplates.h's
  // emitKernelExprMap skips WIDEN for it, matching native Where/select's one
  // compare against a typed zero in the condition's own dtype.
  bool rawTruthiness = false;
  // ADR-0194 BOUND_WORDS: a tArg-bound input of a scalarBoundCompareInputs
  // row (clipbyvalue's v_lo, v_hi, c_lo, c_hi = words 0..3). It stays `bound`
  // with its `constant`, for every consumer that bakes the value (vendor
  // projections, EpilogueContracts), but the emission templates read it from
  // the dispatch's BOUND_WORDS runtime operand for word `boundWord` -- a
  // one-element stream (shape {1}, every position element 0) -- never FILL it,
  // so no bound enters a compiled program's text. describeRuntimeState
  // assigns `stream`. -1: an ordinary input.
  int boundWord = -1;
};

// Whether the emission FILLs `input` with its constant: a bound tArg input
// that is not a BOUND_WORDS word. The one predicate every template asks.
inline bool kernelExprMapFills(const KernelExprMapInput& input) { return input.bound && input.boundWord < 0; }

// One output of a MAP: stored in `storage`, of `shape`. A summed output
// (sumsBroadcastAxes) adds its values up over the index-space axes `sumAxes`
// and takes its likeInput's shape; every other output spans the index space.
struct KernelExprMapOutput {
  DataType storage = UNKNOWN;
  std::vector<LongType> shape;
  bool summed = false;
  std::vector<int> sumAxes;
  bool boolean = false;
};

// An index read (ADR-0128): a row whose source coordinates are INDIRECT and
// whose IndexMovement gathers (gather, gather_nd, embedding_lookup,
// legacy_pull_rows) has no body; its program over the index space (the
// output's shape) is this one, the same for every lane (MapTemplates.h):
//   id_j   = WIDEN(TAKE(idStream, OFFSET(idScales[j], idBounds[j])))  per
//            component j (one in the axis form, the tuple depth otherwise);
//            with literal ids, one OFFSET(idScales[0], 0) instead: the id
//            position from which `address` selects the literal
//   base   = OFFSET(baseScales, 0)
//   address(id..., base) -> output 0: the position read in a table stream;
//            outputs 1 .. N-1: table stream k-1 holds it (N stacked tables);
//            last, unless clamp: every id is in range
//   value  = TAKE of output 0 in the stream the selectors pick
//   result = clamp ? value : SELECT(inRange, value, 0 in tableStorage)
//   statusCode != 0 (a gather asked to check its indices): `address` also
//            gives refuse = !inRange, the first refusing component's id and
//            that component's extent, and the lane claims the kernel status
//            record with them (recordKernelStatus); the zero slice is still
//            written, as native writes it
// Every position is computed and compared in the invocation's integral
// compute type, which holds every id and every position. `address` clamps
// each id into its table axis before it addresses anything, so a TAKE never
// reads out of range; `inRange` is the unclamped test. allZero: an addressed
// axis has no extent (every id is out of range) or the output is empty, and
// the result is the zero FILL.
struct KernelExprIndexRead {
  bool present = false;
  bool allZero = false;
  bool clamp = false;
  DataType tableStorage = UNKNOWN;
  std::vector<int> tableStreams;
  int idStream = -1;  // -1: literal ids
  DataType idStorage = UNKNOWN;
  std::vector<std::vector<LongType>> idScales;
  std::vector<LongType> idBounds;
  std::vector<LongType> baseScales;
  ExprGraph address;
  // The kernel status record producer code (KERNEL_STATUS_GATHER_INDEX /
  // _GATHER_ND_INDEX) when the read checks its ids, 0 otherwise. The
  // dispatcher keeps it only on a lane binding device memory
  // (dispatchRecordsKernelStatus); on a host lane it clears it, because the
  // host guard refuses the call before the segment runs.
  int32_t statusCode = 0;
};

// Whether `spec` is an index read: planKernelExprMap plans it as one, and a
// lane's MAP driver takes it the way it takes a body-carrying row.
bool kernelExprReadsByIndex(const KernelSpec* spec);

// Everything a lane needs to run a spec's body as a MAP (MapTemplates.h),
// decided once for every lane: the admitted invocation, the index space
// (output 0's shape), each spec input's read and each output's store. An
// index read's `inputs` hold each tensor input's storage and stream only;
// its program is `indexRead`.
struct KernelExprMapPlan {
  KernelExprInvocation invocation;
  std::vector<LongType> space;
  std::vector<KernelExprMapInput> inputs;
  std::vector<KernelExprMapOutput> outputs;
  KernelExprIndexRead indexRead;
  std::string rejection;

  bool admitted() const { return rejection.empty() && invocation.admitted(); }
};

// The plan's raw-truthiness inputs as the walk takes them (emitExpr's
// rawInputs): input i's storage type where KernelExprMapInput::rawTruthiness
// is set, DataType::UNKNOWN for every input widened to the compute type.
inline ExprRawInputs kernelExprRawInputs(const KernelExprMapPlan& plan) {
  ExprRawInputs raw(plan.inputs.size(), DataType::UNKNOWN);
  for (size_t i = 0; i < plan.inputs.size(); ++i)
    if (plan.inputs[i].rawTruthiness && !plan.inputs[i].bound) raw[i] = plan.inputs[i].storage;
  return raw;
}

// The plan's per-input conversions as the walk takes them (emitExpr's inputTypes): every input a MAP converts
// into the compute type (WIDEN, or NARROW then WIDEN under the OUTPUT compute rule) is held in `compute`, the
// lane's boundCompute(), and so is a bound tArg input (filled in the compute type); a raw-truthiness input is
// declared through kernelExprRawInputs and is UNKNOWN here. A gathered input's INPUT_GATHER leaves hold the
// same type: the body converts a gathered value exactly like a positional one.
inline ExprInputTypes kernelExprInputTypes(const KernelExprMapPlan& plan, DataType compute) {
  ExprInputTypes held(plan.inputs.size(), DataType::UNKNOWN);
  for (size_t i = 0; i < plan.inputs.size(); ++i)
    if (!plan.inputs[i].rawTruthiness || plan.inputs[i].bound) held[i] = compute;
  return held;
}

// Binds the trailing spec inputs the slot gives as tArgs, admits the dtype
// tuple, places every tensor input over the index space by its alignment rule
// and checks every output's type, shape and booleanness against the body.
// `tensor*` describe the slot's tensor inputs in order (orders 'c' or 'f');
// `output*` its outputs. tArgs/iArgs/bArgs are the slot's. `shapeAxis` is the
// value of an index read's axis tensor (gather's input 2), when the slot has
// one (indexReadShapeAxis, IndexReadSlot.h). `tensorStrides`, when given, are the
// tensor inputs' element strides in the order of `tensorShapes`
// (alignKernelExprOperands' inputStrides): a row with a GATHERED_FLAT operand
// plans only from a call that supplies them, unless the row reads it as its
// logical stream (KernelSpec::operandReads). `integralScalars`, when given, are the
// SCALAR_INTEGRAL values the body reads (KernelExprInvocation::integralScalars);
// a body that reads a slot they do not hold, or still holds an INPUT_EXTENT or
// ARG_PARAM (which only describeMap's restatement binds), declines.
// `fp8CallMode` is the FP8 legalization mode native takes for the slot's own
// call (Fp8LegalizedCall.h slotFp8CallMode), never one read off the restated
// operand list `tensor*` describes.
KernelExprMapPlan planKernelExprMap(const KernelSpec* spec, const std::vector<DataType>& tensorTypes,
                                    const std::vector<std::vector<LongType>>& tensorShapes,
                                    const std::vector<char>& tensorOrders, const std::vector<DataType>& outputTypes,
                                    const std::vector<std::vector<LongType>>& outputShapes, const double* tArgs,
                                    int numTArgs, const LongType* iArgs, int numIArgs, const bool* bArgs,
                                    int numBArgs, uint8_t fp8CallMode, std::optional<LongType> shapeAxis = std::nullopt,
                                    const std::vector<std::vector<LongType>>* tensorStrides = nullptr,
                                    const std::vector<LongType>* integralScalars = nullptr);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_KERNELEXPREMITTER_H
