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

#ifndef LIBND4J_NVRTC_KERNEL_EXPR_LANE_H
#define LIBND4J_NVRTC_KERNEL_EXPR_LANE_H

// ADR-0141 M1: the NVRTC lane. One ExprLaneTable maps every ExprOp to the
// exact CUDA C text nvcc/NVRTC's own libm resolves to, so a KernelSpec body
// (the op's one emitter, shared with every other lane) generates eager-exact
// CUDA C here with no op-name string anywhere in this file. The lane decides
// nothing about what a slot runs: kernelspec::dispatchSlot (RowDispatch.h)
// picks the row's program and drives its templates through this lane's
// tables and its section-5 interface (bindTypes, beginKernel / endKernel,
// bindSlot, loadTensor / storeTensor, bindStream, the Index arithmetic,
// positions / leader, loadScratch / storeScratch). This file supplies only
// statements: the ExprOps, the tensor tokens, and the CUDA C text of a
// kernel's I/O and schedule.
//
// Value = a CUDA C expression (already fully parenthesized text). Tensor
// loads and READ values are materialized once into named variables at the
// point the template reads them, so a value never re-reads memory a later
// store changed and an internal edge's text is never copied into its
// consumers.
//
// Let-binding: because Value is text rather than a register, a node with
// more than one *textual* consumer would otherwise have its full expression
// copied into every one of them, and when its own children are themselves
// multiply-consumed the copies nest, growing the generated source
// exponentially in DAG depth instead of linearly in node count (this is what
// used to happen on igamma/polygamma/lgamma's composed bodies, OOM-killing
// the JIT). nvNodePolicy (below) closes this: a non-leaf node whose use
// count (lane.useCount, kept current by bindExprGraph) exceeds one is
// assigned once in the lane's current statement buffer, and every consumer
// after the first substitutes that cheap name instead of the text itself.
// Ordinary graph nodes use nvLetBind's kernel declaration, typed by the
// value's registered type, else the type the typed plan holds the node in; a
// reused INPUT carrying a non-atomic value from an earlier graph uses a
// lexical `const auto` in that buffer, preserving the incoming C++ type and
// any enclosing loop scope. The buffer is flushed into the kernel body
// before every statement the lane emits, so an assignment lands, in order,
// inside whichever loop or region is open when its node is emitted: a
// BOUNDED_LOOP is emitted as statements (nvBoundedLoop), never as an
// expression, and its body's assignments and loads sit inside its braces.
// Generated source size is therefore linear in (reachable nodes) +
// (let-bound names), never exponential in sharing depth.
//
// Types: a value's C type is recorded (NvrtcKernelModule::valueTypes) where
// the value is produced -- a load, a materialized temp, a select over
// recorded arms, a let-bound name, a loop's carried register, and every
// node's result (nvHeld records the type the typed plan holds the node in).
// A value no producer recorded has no type: NvrtcExprLane::valueType THROWs
// naming it, and the lane never derives a type from the compute type bound
// when the question is asked.

#include <array/DataType.h>
#include <array/DataTypeUtils.h>
#include <execution/KernelStatusRecord.h>
#include <graph/DspDiagnostics.h>
#include <graph/kernelspec/ConversionCompositions.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/gpu/CudaLeafSource.h>
#include <graph/gpu/JitGraphBackendCommon.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <graph/kernelspec/LaneDtypeDomain.h>
#include <graph/kernelspec/PositionWordComposition.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/gpu/JitSimtLane.h>
#include <system/common.h>
#include <types/bfloat16.h>
#include <types/float16.h>

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace graph {

namespace nvrtc_lane {

using sd::kernelspec::DispatchKernel;
using sd::kernelspec::ExprGraph;
using sd::kernelspec::ExprLaneTable;
using sd::kernelspec::ExprLoopBody;
using sd::kernelspec::ExprNode;
using sd::kernelspec::ExprOp;
using sd::kernelspec::exprConvertTarget;
using sd::kernelspec::ExprStatementArgs;
using sd::kernelspec::KernelLane;
using sd::kernelspec::KernelScratch;
using sd::kernelspec::KernelSpec;
using sd::kernelspec::KernelStage;
using sd::kernelspec::KernelStageLoop;
using sd::kernelspec::LaneTableTraits;
using sd::kernelspec::LaneTypes;
using sd::kernelspec::SlotOperand;
using sd::kernelspec::TensorLaneTable;
using sd::kernelspec::TensorOp;
using sd::kernelspec::TensorTokenArgs;

// Bit-exact FLOAT32 literal for generated CUDA C, ported from the deleted
// NvrtcEagerMath::floatLiteral: the value is narrowed to float exactly as the
// eager kernels narrow a double tArg for FLOAT32 data, and the resulting bit
// pattern is reinterpreted on device, so no decimal round trip (a %f/scientific
// text form nvcc's literal parser could round differently than the host's
// narrowing, or that loses precision outright) can change the operand.
inline std::string floatLiteral(double value) {
  const float narrowed = static_cast<float>(value);
  uint32_t bits = 0;
  std::memcpy(&bits, &narrowed, sizeof(bits));
  char buf[64];
  std::snprintf(buf, sizeof(buf), "__int_as_float((int)0x%08xu)", bits);
  return std::string(buf);
}

// Same bit-exact contract as floatLiteral, for bodies admitKernelExpr
// resolves to DOUBLE compute (e.g. floordiv's (Z)floor((double)x/(double)y)):
// the value is reinterpreted on device from its exact IEEE-754 bit pattern,
// never parsed back out of decimal text.
inline std::string doubleLiteral(double value) {
  uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  char buf[64];
  std::snprintf(buf, sizeof(buf), "__longlong_as_double((long long)0x%016llxULL)",
                static_cast<unsigned long long>(bits));
  return std::string(buf);
}

// Per-node consumer counts of `graph` -- how many other nodes' a/b/c
// children, BOUNDED_LOOP initialValues entries (ExprLoopBody::initialValues,
// outer-graph node indices a loop's carried slots start from), or graph
// outputs reference node i. Mirrors KernelExprEmitter.h's
// detail::planExprIdioms useCount scan (same node.a/b/c + output-index loop)
// plus the loop-initial edges that scan does not need (idiom folding never
// looks inside a BOUNDED_LOOP). NvrtcExprLane::bindExprGraph (below) calls
// this fresh every time it rescopes `graph`, so the result always matches
// whichever graph is currently being walked -- the top-level composed body,
// or (recursively) one BOUNDED_LOOP node's own standalone loop-body graph.
inline void nvAccumulateUseCount(const ExprGraph* graph, std::vector<int32_t>& useCount) {
  if (graph == nullptr) {
    useCount.clear();
    return;
  }
  const std::vector<ExprNode>& nodes = graph->nodes();
  useCount.assign(nodes.size(), 0);
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ExprNode& node = nodes[i];
    if (node.a >= 0) useCount[static_cast<size_t>(node.a)]++;
    if (node.b >= 0) useCount[static_cast<size_t>(node.b)]++;
    if (node.c >= 0) useCount[static_cast<size_t>(node.c)]++;
    if (node.op == ExprOp::BOUNDED_LOOP) {
      const ExprLoopBody& loopDef = graph->loopBody(static_cast<int32_t>(i));
      for (int32_t srcIndex : loopDef.initialValues)
        if (srcIndex >= 0) useCount[static_cast<size_t>(srcIndex)]++;
    }
  }
  for (int32_t k = 0; k < graph->outputCount(); ++k) {
    const int32_t outIndex = graph->outputIndex(k);
    if (outIndex >= 0) useCount[static_cast<size_t>(outIndex)]++;
  }
}

// One emitted stage: its entry point and the stage it launches as.
struct NvrtcStageKernel {
  std::string entry;
  KernelStage stage;
};

// The CUDA C module one dispatch (or one chained range) emits: one
// `extern "C" __global__` kernel per stage, in launch order, all over the same
// arguments (the first stage's beginKernel records them; every later stage
// must open the identical set).
struct NvrtcKernelModule {
  std::string source;  // every closed kernel's text, in launch order
  std::vector<NvrtcStageKernel> kernels;
  // The KernelStages::loops ranges emission bracketed (JitSimtLane::beginStageLoop), each over `kernels`
  // (first, count) with its trips; `kernels` holds every stage once and the compile path expands these into
  // the launch list (jitStageLaunchList). openLoops: indices into loops still open, innermost last.
  std::vector<KernelStageLoop> loops;
  std::vector<size_t> openLoops;
  std::vector<SlotOperand> inputs;
  // The (member, state) behind each RUNTIME_STATE input, in input order
  // (DispatchKernel::runtimeStateSources), for the module's runtime binder.
  std::vector<DispatchKernel::RuntimeStateSource> runtimeStateSources;
  std::vector<SlotOperand> outputs;
  std::vector<KernelScratch> scratch;
  // The DispatchKernel opened by the first stage (carries shapeTableInput and
  // memberArguments for ADR-0194 R1 range SHAPE_TABLE binding).
  DispatchKernel dispatchKernel;
  bool argumentsBound = false;
  // The input that is the device's kernel status record
  // (DispatchKernel::statusRecordInput; -1: none).
  int statusRecordInput = -1;

  // The open kernel.
  bool open = false;
  KernelStage stage;
  std::string rowBound;  // the row loop's bound: the plan-time rows, or stageRowCount's value (ADR-0194)
  std::string decls;  // kernel-scope declarations of every named value
  std::string body;   // the row loop's body
  int depth = 2;      // indentation of the next body line
  std::vector<std::string> positions;  // enclosing positions bodies' positions
  int leaderDepth = 0;  // open leader() regions; > 0 means the code runs on lane 0 only
  std::map<int, std::function<std::string(const std::string&, char)>> streams;
  // The type of every value, keyed by its CUDA C text and recorded where the
  // value is produced: READ / TAKE / tensor loads (their storage type),
  // materialized temps, let-bound names and loop-carried registers, and every
  // node result nvNodePolicy hands back (the type the typed plan holds the
  // node in). A value's text names it: an expression's text is recorded like a
  // register's name, so a value that reaches a consumer has one recorded type
  // and no consumer derives it from the compute type bound at query time.
  std::map<std::string, DataType> valueTypes;
  int counter = 0;  // unique-name counter, module-wide
};

struct NvrtcExprLane {
  using Value = std::string;

  // mutable: rebound through emitExpr's own ExprGraphScope RAII
  // (KernelExprEmitter.h) on a `const Lane&`, via the bindExprGraph hook
  // below -- exactly like TritonKernelExprLane.cpp's/VulkanOpLowerings.cpp's
  // identically named field/method. The walk temporarily rescopes `graph`
  // (and useCount, just below) to whichever ExprGraph it is actually
  // emitting right now: the top-level composed body, or (recursively, once
  // per BOUNDED_LOOP node, via ExprStatementArgs::loopStep) that node's own
  // standalone loop-body graph -- then restores the enclosing one on return.
  // Without this, `graph` would stay bound to the pre-composition row body
  // (bind()'s argument below), so a composed op (LGAMMA/IGAMMA/POLYGAMMA/
  // DIGAMMA -- KernelExprMath.cpp's composeLgamma/composeIgamma/...) would
  // index this field with the *composed* body's node indices against the
  // *uncomposed* body's much smaller node array.
  mutable const ExprGraph* graph = nullptr;
  // Per-node consumer counts of `graph`, recomputed every time
  // bindExprGraph rescopes it so this always matches whatever `graph` itself
  // currently points to: how many other nodes' a/b/c children, BOUNDED_LOOP
  // initialValues entries, or graph outputs reference node i. nvNodePolicy's
  // let-binding (below) reads this to decide whether a node's text is worth
  // naming once (ADR-0141: generated source must otherwise copy a shared
  // node's full text at every one of its consumers, which nests into an
  // exponential blowup for a deeply shared DAG such as igamma/polygamma/
  // lgamma's composed bodies -- this header's own top doc comment).
  mutable std::vector<int32_t> useCount;
  const ExprGraph* bindExprGraph(const ExprGraph* next) const {
    const ExprGraph* previous = graph;
    graph = next;
    nvAccumulateUseCount(next, useCount);
    return previous;
  }
  // The pending-assignment buffer of the open kernel: beginKernel opens one
  // and endKernel closes it, so the vector is empty (no let-binding scope)
  // outside a kernel. A let-bound node (nvLetBind) appends its
  // `__kN = <text>;` assignment to letBuffers.back() (the name is declared
  // at kernel scope in NvrtcKernelModule::decls) instead of letting its full
  // text be substituted at every use site; statement() flushes the buffer
  // into the kernel body before every statement the lane emits, so each
  // assignment is emitted inside the loop or region that is open when its
  // node is emitted. A BOUNDED_LOOP opens no buffer of its own: its body's
  // assignments flush, in order, inside the loop's braces (nvBoundedLoop).
  std::vector<std::string> letBuffers;
  std::vector<std::string> inputs;  // operand text, in spec-input order
  std::vector<double> scalars;      // SCALAR_PARAM values (LaneTypes::scalars)
  // The float type the body computes in (bindTypes: FLOAT32 or DOUBLE). A
  // body's own math may need DOUBLE precision to be bit-exact with native
  // (e.g. floordiv). Every statement below then emits the double-precision
  // CUDA C intrinsic/literal instead of the float one when this is DOUBLE;
  // WIDEN and NARROW are the explicit conversions at the body's edges. A
  // node's own computeType scope rebinds it for that node.
  DataType floatCompute = DataType::FLOAT32;
  // The float type the enclosing walk computes in while an individual
  // primitive has its own scope (UNKNOWN outside a node scope).
  DataType walkFloatCompute = DataType::UNKNOWN;
  bool computesDouble() const { return floatCompute == DataType::DOUBLE; }
  // The program's storage type (bindTypes, LaneTypes::storage: HALF,
  // BFLOAT16, FLOAT32 or DOUBLE). floatCompute alone cannot answer
  // "what does STORAGE_ROUND round to" -- compute is FLOAT32 for HALF,
  // BFLOAT16 and FLOAT32 storage alike (KernelComputeType::NATIVE_FLOAT), so
  // nvStorageRound and the fma-contraction transparency check below both
  // need this separate field to know which storage width a STORAGE_ROUND
  // node actually rounds to.
  DataType storage = DataType::FLOAT32;
  // Set by bindTypes when the compute type is an integer: the body computes
  // in the shared integer storage type itself (storage == compute always
  // under INTEGRAL), not float or double -- floatCompute is meaningless
  // while this is set. integerBits/computeSigned describe that integer type.
  bool integral = false;
  bool computeSigned = true;
  int integerBits = 32;
  // A raw predicate operand (one MapTemplates.h read unwidened, in its own
  // storage type) is decided centrally by the walk -- ExprStatementArgs::
  // rawTruthiness / rawTruthinessOf (ADR-0154) -- never re-derived here.
  // The module being emitted; null on an admission lane, whose hooks check
  // and spell text but record nothing. Every builder field lives behind this
  // pointer, so the per-node lane copies nvNodePolicy makes share it.
  NvrtcKernelModule* module = nullptr;
  // ExprOp::REDUCE_POSITION (KernelExpr.h): bound by KernelTemplates.h's foldStep for the duration of one
  // REDUCE pass's step .map() call, to the SAME position Value e.positions() already builds for the
  // index-pair fold's own position slot (this lane's own loop index text, in KernelExpr.h's wording).
  std::optional<Value> reduceFoldPosition;

  void bind(const ExprGraph&, std::vector<std::string> values) { inputs = std::move(values); }
  int inputCount() const { return static_cast<int>(inputs.size()); }
  int scalarCount() const { return static_cast<int>(scalars.size()); }
  // 0 outside INTEGRAL compute (the lane computes in float or double, per
  // floatCompute); the storage/compute bit width (8/16/32/64) once
  // bindTypes has set integral -- composeMulHi (KernelExprMath.cpp) and
  // the shared ExprLaneTable walk need the real width, not a placeholder.
  int integerWidth() const { return integral ? integerBits : 0; }
  // The walk's lane contract (KernelExprEmitter.h): the compute type
  // bindTypes bound, and a SCALAR_PARAM's bound value.
  DataType boundType = DataType::UNKNOWN;
  DataType boundCompute() const { return boundType; }
  // True while a storage-only binding carries a narrow float (bindTypes): boundType then names that
  // storage type (HALF, BFLOAT16, FLOAT8, FLOAT8_E5M2), which no arithmetic binding ever bounds.
  bool isStorageCarried() const { return sd::kernelspec::elementTypeInfo(boundType).isNarrowFloat(); }
  double scalarValue(int ordinal) const { return scalars.at(static_cast<size_t>(ordinal)); }
  // TensorLaneTable::coversMonoid / LaneAccumulator (KernelTemplates.h,
  // ADR-0154): the bound compute type, reconstructed from the same
  // integral/computeSigned/integerBits/floatCompute fields bindTypes
  // below sets unconditionally (NVRTC holds no IR object, so there is no
  // admission-vs-emission split to worry about the way an mlir::Type-based
  // lane has). BOOL binds here as plain uint8_t arithmetic (nvIntegerComputeType's
  // own oneBitTruth=false), so it is UINT8, not a separate case.
  DataType accumulatorType() const {
    if (!integral) return floatCompute;
    // ADR-0154: integerDataType(bits, isSigned) is the one (bits, sign) ->
    // DataType table; this used to re-derive it as a local switch.
    return sd::kernelspec::integerDataType(integerBits, computeSigned);
  }

  // ── RowDispatch.h section 5: the one per-lane interface (defined below) ──
  using Index = std::string;
  std::string bindTypes(const LaneTypes& types);
  std::string beginKernel(const DispatchKernel& kernel, const KernelStage& stage,
                          const std::vector<KernelScratch>& scratch);
  void endKernel();
  void bindSlot(const DispatchKernel& kernel);
  Value loadTensor(int input, const std::vector<Index>& coords);
  Value loadOutputTensor(int output, const std::vector<Index>& coords);
  void storeTensor(int output, const std::vector<Index>& coords, const Value& value);
  void storeTensorSlice(int output, const std::vector<Index>& coords, int axis, const Index& sliceIndex,
                        const Value& value);
  void storeInputTensor(int input, const std::vector<Index>& coords, const Value& value);
  // (l) LaneKernelStatus: a thread whose `refuse` holds claims the kernel
  // status record input (execution/KernelStatusRecord.h first-claim protocol).
  void recordKernelStatus(const Value& refuse, int32_t code, const Value& position, const Value& limit);
  void bindStream(int stream, std::function<Value(Index position, char order)> load);
  Index row();
  Index constant(LongType v);
  Index add(Index a, Index b);
  Index subtract(Index a, Index b);
  Index multiply(Index a, Index b);
  Index divide(Index a, Index b);
  Index remainder(Index a, Index b);
  Index less(Index a, Index b);
  Index select(Index condition, Index a, Index b);
  // The argumentStride hook stridedElementOffset detects (HasArgumentStride,
  // RowDispatch.h section 5a): this lane's run-time JitDims stride text
  // ("sti<i>.v[d]" / "sto<k>.v[d]", JitGraphBackendCommon.cu's argument ABI)
  // instead of a baked SlotOperand::strides literal -- strides are filled
  // per launch (JitGraphBackendCommon.cu), so they are not compile-time here
  // the way they are for Vulkan/Triton. `argument` is the flat kernel-
  // argument ordinal (kernel.inputs then kernel.outputs).
  Index argumentStride(int argument, int axis);
  // ADR-0194 (RowDispatch.h section 5a, HasArgumentExtent): the open kernel's
  // SHAPE_TABLE records, read at the top of its row body (beginKernel,
  // kernelspec::readKernelShapeTable). An argument the table holds is bounded
  // by its run-time extents instead of baked operand.shape literals.
  Index argumentExtent(int argument, int axis);
  bool runtimeExtents(int argument) const;
  kernelspec::KernelShapeTable<Index> shapeTable;
  void positions(LongType extent, const std::function<void(Index)>& body);
  void leader(const std::function<void()>& body);
  Value loadScratch(int scratch, Index element);
  void storeScratch(int scratch, Index element, const Value& value);
  // ADR-0141 storage views across scratch (JitSimtLane::retypeScratch): `value` reinterpreted at `to`, a type of its
  // storage width, as a fresh register of `to`'s C type.
  Value retypeScratch(const Value& value, DataType to);

  // The position the lane's READ / OFFSET / POSITION_WORD statements address
  // from: the innermost enclosing positions body's, else row().
  Index mapPosition() const;
  // Stream `stream`'s element at flat index `position` of its `order`
  // linearization, through the loader the dispatcher bound, as a named
  // variable of storage `type`'s C type.
  Value loadStream(int stream, const Index& position, char order, DataType type);
  // Flushes the outermost let buffer into the open kernel's body, then
  // appends `text` as one statement line.
  void statement(const std::string& text);
  // A kernel-scope variable of C type `ctype` assigned `value` here; `value`
  // itself when it already names a variable. An admission lane returns
  // `value`.
  std::string materialize(const char* ctype, const std::string& value, const char* prefix);
  // The type the module's valueTypes recorded for the value `text`; UNKNOWN
  // for text no statement, load or node policy recorded and on an admission
  // lane (no module).
  DataType registeredType(const std::string& text) const;
  // The type `text` holds: the type recorded for it. A value no producer
  // recorded a type for THROWs naming the value -- the lane never derives a
  // type from the compute type bound when the question is asked.
  DataType valueType(const std::string& text) const;
  // The lane concept the emitter's post-emission cross-check reads
  // (KernelExprEmitter.h's LaneHeldValueTypes): the type `value` holds, which is
  // the type recorded for it (valueType: a value no producer recorded THROWs
  // naming it). An admission lane (no module) records no type and answers
  // UNKNOWN, which states nothing.
  DataType exprValueType(const std::string& value) const {
    return module == nullptr ? DataType::UNKNOWN : valueType(value);
  }
  // A fresh kernel-scope variable of `type`'s C type, named `<prefix><N>_`
  // with N from the module-wide counter, and recorded in the module's
  // valueTypes. Always a new name. THROWs for a type this lane holds no C
  // type for, and on a lane with no module.
  std::string declareRegister(DataType type, const char* prefix);
  // A fresh variable of `type` assigned `value` here: never `value` itself,
  // even when it names a variable (a snapshot of a loop-carried register
  // must not alias it; materialize is the form that does). Needs an open
  // kernel.
  std::string bindValue(DataType type, const std::string& value, const char* prefix);
  // An Index expression as the lane holds it: inline text, named once it is
  // long enough that copying it into every consumer would grow the source.
  Index indexValue(const std::string& text);
};

using Args = ExprStatementArgs<std::string>;
using TensorArgs = TensorTokenArgs<std::string>;

// ── integer compute helpers (INTEGRAL signatures: BIT_*/SHL/SHR map here,
// MUL_HI composes from them via composeMulHi -- KernelExprMath.cpp, seal()'s
// own per-width probe; ADD/SUB/MUL/NEG/ABS gain a wrap-safe branch below.
// storage == compute always under INTEGRAL, the same invariant
// CpuKernelExprLane.cpp's cpuTypeRejection enforces -- never float/double.) ──

// ADR-0154: the one sd::DataType -> element-kind table (ElementTypeTable.h)
// replaces this lane's own integer predicate -- isInteger() excludes BOOL the
// same way the switch below used to (BOOL's elementClass is BOOLEAN, not
// SIGNED_INTEGER/UNSIGNED_INTEGER).
inline bool nvInteger(DataType dt) { return sd::kernelspec::elementTypeInfo(dt).isInteger(); }

// bits/isSigned for one of the 8 integer storage types, plus BOOL; false for
// anything else. ADR-0154: sd::kernelspec::integralHoldingOf(dt, /*oneBitTruth=*/false)
// is the one definition of this pair -- BOOL resolves to the same (8,
// unsigned) holding this lane always used (its storage byte, since this is
// not a one-bit-truth lane), matching CpuKernelExprLane.cpp's
// mlirIntegerComputeType one level down: a bit width + signedness pair
// instead of an mlir::IntegerType, since generated CUDA C names its own
// fixed-width type. select/Where's BOOL-value signature (KernelSpecOpTable.cpp)
// is the only INTEGRAL-compute row that currently binds BOOL here, and its
// body never applies BIT_NOT/SHIFT to the selected value (those would not
// preserve BOOL's {0,1} invariant the way they're fine to do for UINT8's
// full range), so plain uint8_t arithmetic is safe.
inline bool nvIntegerComputeType(DataType dt, int& bits, bool& isSigned) {
  const sd::kernelspec::IntegralHolding holding = sd::kernelspec::integralHoldingOf(dt, /*oneBitTruth=*/false);
  if (!holding.valid()) return false;
  bits = holding.bits;
  isSigned = holding.isSigned;
  return true;
}

// The fixed-width CUDA C type name for (bits, isSigned) -- the <cstdint>
// names, which prelude() typedefs because NVRTC does not define them.
// ADR-0154: integerDataType(bits, isSigned) names the integer DataType of
// that pair, and cudaCElementSpelling is the one shared spelling table for
// it (and every other element kind) -- entry-for-entry identical to the
// former hand-written per-width switch here.
inline const char* nvIntTypeName(int bits, bool isSigned) {
  const char* name = sd::kernelspec::cudaCElementSpelling(sd::kernelspec::integerDataType(bits, isSigned));
  if (*name == '\0') {
    THROW_EXCEPTION("NvrtcExprLane: integer compute width must be 8, 16, 32 or 64");
    return "int32_t";
  }
  return name;
}
// The unsigned counterpart's name at the same width: every wrap-sensitive
// arithmetic primitive below (ADD/SUB/MUL/NEG) computes in this type and
// casts back, since plain signed +/-/* is undefined on overflow in C/C++
// (C++20 mandated two's-complement *representation* only, never defined
// *arithmetic*), while the unsigned counterpart's wraparound is well-defined.
inline const char* nvUnsignedTypeName(int bits) { return nvIntTypeName(bits, false); }

// A bit-exact integer literal, built from its raw bit pattern the same way
// floatLiteral/doubleLiteral above build a float/double literal -- never
// decimal text, which cannot spell a signed type's minimum value as a
// positive literal to negate. rawBits is the value's two's-complement
// pattern; the unsigned-typed hex literal is reinterpreted into the target.
inline std::string nvIntLiteral(int bits, bool isSigned, uint64_t rawBits) {
  const uint64_t mask = bits >= 64 ? ~0ULL : ((1ULL << bits) - 1ULL);
  char buf[96];
  std::snprintf(buf, sizeof(buf), "((%s)(%s)0x%llxULL)", nvIntTypeName(bits, isSigned), nvUnsignedTypeName(bits),
                static_cast<unsigned long long>(rawBits & mask));
  return std::string(buf);
}

// A small, exactly-representable-in-double constant (a loop/shift/mask
// constant the shared ExprGraph composes, e.g. composeMulHi's half-word
// mask, or a CONST_F/SCALAR_PARAM node's own payload).
inline std::string nvIntConst(int bits, bool isSigned, int64_t value) {
  return nvIntLiteral(bits, isSigned, static_cast<uint64_t>(value));
}

// Builds "((T)((U)lhs OP (U)rhs))": every ADD/SUB/MUL primitive below's
// wrap-safe pattern. Operating in the unsigned counterpart U makes the
// arithmetic (including overflow) well-defined, and reinterpreting the
// final bit pattern back into T is a no-op in machine terms (two's
// complement) -- exactly what native CUDA's own T-typed arithmetic computes.
inline std::string nvWrapBinaryOp(int bits, bool isSigned, const std::string& lhs, const char* op,
                                   const std::string& rhs) {
  const char* u = nvUnsignedTypeName(bits);
  const char* t = nvIntTypeName(bits, isSigned);
  return "((" + std::string(t) + ")((" + u + ")(" + lhs + ") " + op + " (" + u + ")(" + rhs + ")))";
}
// Builds "((T)(-(U)a))": NEG's wrap-safe pattern. Negating T::MIN is the
// one case plain `-a` is UB for a signed T; negating through U is
// well-defined for every bit pattern, including U's own zero, and produces
// the same wraparound bit pattern (T::MIN again) native T-typed negation
// of T::MIN does.
inline std::string nvWrapNegOp(int bits, bool isSigned, const std::string& a) {
  const char* u = nvUnsignedTypeName(bits);
  const char* t = nvIntTypeName(bits, isSigned);
  return "((" + std::string(t) + ")(-(" + u + ")(" + a + ")))";
}

// Same-width float<->integer bit reinterpretation, shared by ExprOp::BITCAST
// (nvBitcast, below), this lane's own prelude() device functions that need
// the identical reinterpretation, and NvrtcConvLane::bitcast() (ADR-0154's
// ConversionCompositions.h adapter, below) -- one spelling of each CUDA
// builtin instead of every call site hand-writing its name.
inline std::string nvFloatAsUint(const std::string& x) { return "__float_as_uint(" + x + ")"; }
inline std::string nvUintAsFloat(const std::string& x) { return "__uint_as_float(" + x + ")"; }
inline std::string nvFloatAsInt(const std::string& x) { return "__float_as_int(" + x + ")"; }
inline std::string nvIntAsFloat(const std::string& x) { return "__int_as_float(" + x + ")"; }
inline std::string nvDoubleAsLonglong(const std::string& x) { return "__double_as_longlong(" + x + ")"; }
inline std::string nvLonglongAsDouble(const std::string& x) { return "__longlong_as_double(" + x + ")"; }

// ── leaves ──────────────────────────────────────────────────────────────────

inline std::string nvInput(NvrtcExprLane& lane, const Args& args) {
  return lane.inputs[static_cast<size_t>(args.node.index)];
}

// A literal the walk resolved (ExprLiteral): an integer's exact bits in the C
// type NVRTC holds its type in (BOOL as uint8_t, IntegralHolding
// oneBitTruth=false), a float in the compute type.
inline std::string nvLiteralValue(const NvrtcExprLane& lane, const kernelspec::ExprLiteral& literal) {
  if (literal.integral) {
    const kernelspec::IntegralHolding holding = kernelspec::integralHoldingOf(literal.type, false);
    return nvIntLiteral(holding.bits, holding.isSigned, literal.bits);
  }
  return lane.computesDouble() ? doubleLiteral(literal.value) : floatLiteral(literal.value);
}

inline std::string nvConstant(NvrtcExprLane& lane, const Args& args) {
  return nvLiteralValue(lane, args.resolvedLiteral());
}

// ── boolean operands ─────────────────────────────────────────────────────────

// A predicate variable of storage `type` as the C value it compares as:
// float16.h and bfloat16.h compare through float; every other type is its
// own C arithmetic type.
inline std::string nvPredicateValue(const std::string& x, DataType type) {
  switch (type) {
    case DataType::HALF: return "sd_half2float(" + x + ")";
    case DataType::BFLOAT16: return "sd_bf162float(" + x + ")";
    default: return x;
  }
}

// `value` as native's C(value) for predicate storage `type`, in the C type
// nvPredicateValue compares that storage as.
inline std::string nvLiteralAs(double value, DataType type) {
  int bits = 0;
  bool isSigned = true;
  if (nvIntegerComputeType(type, bits, isSigned))
    return nvIntLiteral(bits, isSigned, kernelspec::integralConstantBits(value, type));
  switch (type) {
    case DataType::DOUBLE: return doubleLiteral(value);
    case DataType::HALF: return floatLiteral(static_cast<float>(float16(value)));
    case DataType::BFLOAT16: return floatLiteral(static_cast<float>(bfloat16(value)));
    default: return floatLiteral(value);
  }
}

// The numeric 0/1 a comparison or logical statement yields, in the compute
// type: arithmetic consumes it like any other value, and a BOOL output's
// variable takes it by C's truthy conversion.
inline std::string nvBooleanValue(const NvrtcExprLane& lane, bool value) {
  if (lane.integral) return nvIntConst(lane.integerBits, lane.computeSigned, value ? 1 : 0);
  if (lane.computesDouble()) return value ? "1.0" : "0.0";
  return value ? "1.0f" : "0.0f";
}

// `x != 0` in the compute type (C's truthiness: NaN is true, both zeros false).
inline std::string nvTruth(const NvrtcExprLane& lane, const std::string& x) {
  if (lane.integral) return "(" + x + " != " + nvIntConst(lane.integerBits, lane.computeSigned, 0) + ")";
  return "(" + x + (lane.computesDouble() ? " != 0.0)" : " != 0.0f)");
}

// ExprOp::CONVERT (ADR-0165 step 2): defined below, after nvCastStorage, since
// it dispatches to it; forward-declared here so buildExprTable's `.map(...)`
// call (further down this file) can reference it before that point.
inline std::string nvConvertStatement(NvrtcExprLane& lane, const Args& args);

// ExprOp::TRUTH (ADR-0154 central update): validateSignature now enforces
// that a raw (declared predicate) operand is consumed only here, never by a
// comparison -- this is the one statement allowed to read
// rawTruthinessOf(node.a) and test it in its own storage type (nvPredicateValue
// widens HALF/BFLOAT16 through their struct accessors first, same as the
// former raw path inside nvCompare used to); every other operand already is
// this node's compute value, tested by the same nvTruth() nvLogical/nvSelect
// already use.
inline std::string nvTruthStatement(NvrtcExprLane& lane, const Args& args) {
  const DataType raw = args.rawTruthinessOf(args.node.a);
  if (raw != DataType::UNKNOWN) return "((" + nvPredicateValue(*args.a, raw) + ") != 0)";
  return nvTruth(lane, *args.a);
}

// ── ConversionCompositions.h adapter (ADR-0154) ─────────────────────────────
// This lane's Value is already side-effect-free CUDA C expression text, so
// every ConversionLane primitive compose* needs is a pure text builder keyed
// on the DataType the composition passes it -- no lane state required.
// Scoped to exactly the primitives nvStorageRound/nvCastStorage/nvNarrow/
// nvDiv/nvShift/nvNarrowToInt's compositions below call
// (ConversionCompositions.h's own doc comment on each primitive documents the
// wider contract; this adapter implements only the slice those call sites
// reach, which checkSyntax/seal() cannot verify on its own since this struct
// is not part of any ExprLaneTable). Defined this early (ahead of
// nvStorageRound, its first caller) because every dependency it needs
// (nvLiteralAs, nvIntegerComputeType, nvIntTypeName, nvUnsignedTypeName,
// nvIntLiteral, nvWrapBinaryOp, nvFloatAsUint, nvUintAsFloat, nvInteger) is
// already declared above, and C++ has no forward declaration shortcut for a
// struct used by value this way.
struct NvrtcConvLane {
  using Value = std::string;

  Value constant(double value, DataType type) const { return nvLiteralAs(value, type); }

  // Only ever reached for an integer `to` (composeSaturatingFloatToInt's
  // patchMax branch, 32/64-bit destinations only).
  Value bitsConstant(uint64_t bits, DataType type) const {
    int w = 0;
    bool s = true;
    if (!nvIntegerComputeType(type, w, s))
      THROW_EXCEPTION("NvrtcConvLane: bitsConstant() needs an integer carrier type");
    return nvIntLiteral(w, s, bits);
  }

  // Reached only for FLOAT32/DOUBLE -> integer (composeSaturatingFloatToInt's
  // final narrowing of an already NaN-free, clamped value): round-toward-zero
  // is exact for a clamped, in-range value, matching nvNarrowToInt's own
  // former per-width intrinsic dispatch -- a 64-bit truncating intrinsic plus
  // a narrowing C cast agrees bit-for-bit with a narrower intrinsic once the
  // plan has already clamped the value into the destination's own range.
  //
  // Also reached for the plain conversions composeIntegerToFloat /
  // composeNarrowFloat / composeFloatToBfloat16Bits / composeRoundToOdd*
  // need and this lane previously ran through the prelude's own
  // sd_double2float_ro / sd_ll2float_ro / sd_ull2float_ro / sd_odd_if_inexact
  // / sd_float2bfloat16_rn device functions instead of sharing one
  // definition: integer -> integer (a plain C two's-complement cast --
  // composeFloatToBfloat16Bits' UINT32 -> UINT16 bit-field narrow,
  // composeRoundToOddIntegerToFloat's INT32 -> UINT64 widen of a
  // nonnegative shift count), integer -> FLOAT32/DOUBLE (a plain C cast --
  // CUDA's int -> float/double conversion already rounds to nearest even),
  // and FLOAT32 -> HALF/BFLOAT16 (sd_float2half_rn's hardware cvt.rn.f16.f32
  // wrapper, or composeFloatToBfloat16Bits' bit sequence for BFLOAT16 --
  // never the hardware cvt.rn.bf16.f32: its NaN output bit pattern is not
  // verified to match bfloat16.h's forced canonical 0x7FC0 for every NaN
  // input regardless of sign/payload, the same reason the deleted
  // sd_float2bfloat16_rn prelude function never used it).
  Value convert(const Value& x, DataType from, DataType to) const {
    if (from == to) return x;
    // A plain C cast already handles integer -> float/double correctly by
    // the expression's own static signedness, so (unlike PtxConvLane's
    // register-typed convert()) this lane never needs from's bit width or
    // signedness by name -- only whether it is an integer at all.
    const bool fromInt = nvInteger(from);
    int toBits = 0;
    bool toSigned = true;
    const bool toInt = nvIntegerComputeType(to, toBits, toSigned);
    if (fromInt && toInt) return "((" + std::string(nvIntTypeName(toBits, toSigned)) + ")(" + x + "))";
    if (fromInt) {
      // Integer -> float family (composeIntegerToFloat's plain-conversion
      // branch). FLOAT32/DOUBLE destinations are a single C cast. HALF/
      // BFLOAT16 pivot through that same FLOAT32 cast -- ADR-0154's own
      // reasoning ("an integer beyond FLOAT32's exact range overflows HALF
      // anyway"): any integer within HALF/BFLOAT16(<32-bit source)'s finite
      // range is already exact in FLOAT32, so the real (and only) rounding
      // still happens once, at the FLOAT32 -> HALF/BFLOAT16 step this
      // recurses into below.
      if (to == DataType::DOUBLE)
        return "((" + std::string(sd::kernelspec::cudaCElementSpelling(DataType::DOUBLE)) + ")(" + x + "))";
      const std::string f32 =
          "((" + std::string(sd::kernelspec::cudaCElementSpelling(DataType::FLOAT32)) + ")(" + x + "))";
      if (to == DataType::FLOAT32) return f32;
      return convert(f32, DataType::FLOAT32, to);
    }
    if (from == DataType::HALF || from == DataType::BFLOAT16) {
      // FLOAT_WIDEN of a 16-bit float, exact: the prelude's widen to FLOAT32,
      // then on to the destination from there.
      const std::string f32 = std::string(from == DataType::HALF ? "sd_half2float(" : "sd_bf162float(") + x + ")";
      return to == DataType::FLOAT32 ? f32 : convert(f32, DataType::FLOAT32, to);
    }
    if (toInt) {
      const char* t = nvIntTypeName(toBits, toSigned);
      const bool fromDouble = from == DataType::DOUBLE;
      const char* truncFn = fromDouble ? (toSigned ? "__double2ll_rz" : "__double2ull_rz")
                                        : (toSigned ? "__float2ll_rz" : "__float2ull_rz");
      return "((" + std::string(t) + ")(" + truncFn + "(" + x + ")))";
    }
    if (to == DataType::DOUBLE || to == DataType::FLOAT32)
      return "((" + std::string(sd::kernelspec::cudaCElementSpelling(to)) + ")(" + x + "))";
    if (to == DataType::HALF) return "sd_float2half_rn(" + x + ")";
    if (to == DataType::BFLOAT16) {
      const std::string bits = sd::kernelspec::composeFloatToBfloat16Bits(*this, x);
      return std::string(sd::kernelspec::cudaCElementSpelling(DataType::BFLOAT16)) + "{(" +
             sd::kernelspec::cudaCElementSpelling(DataType::UINT16) + ")(" + bits + ")}";
    }
    THROW_EXCEPTION("NvrtcConvLane: convert() reached an unsupported pair");
    return {};
  }

  // Same-width integer reinterpretation (composeIntegerShift's signed
  // shift-count-as-unsigned probe): a plain C cast between two's-complement
  // types of equal width changes no bits. FLOAT32 <-> UINT32
  // (composeFloatToBfloat16Bits, composeRoundToOddDoubleToFloat /
  // composeRoundToOddIntegerToFloat's bit manipulation) is the same
  // reinterpretation this lane's own prelude already names
  // (nvFloatAsUint/nvUintAsFloat).
  Value bitcast(const Value& x, DataType from, DataType to) const {
    if (from == DataType::FLOAT32 && to == DataType::UINT32) return nvFloatAsUint(x);
    if (from == DataType::UINT32 && to == DataType::FLOAT32) return nvUintAsFloat(x);
    // composeIeeeCompareBits' same-width SIGNED carrier (ConversionCompositions.h:666,
    // integerDataType(storageBits, true)) names INT32/INT64, not UINT32/UINT64 --
    // the same reinterpretation, through the lane's own unsigned primitive plus a
    // sign-preserving two's-complement cast (never a value conversion).
    // Every C type name below is the shared cudaCElementSpelling of the DataType it stands for
    // (prelude() typedefs the fixed-width names).
    const auto spelling = [](DataType dt) { return std::string(sd::kernelspec::cudaCElementSpelling(dt)); };
    if (from == DataType::FLOAT32 && to == DataType::INT32)
      return "((" + spelling(DataType::INT32) + ")(" + nvFloatAsUint(x) + "))";
    if (from == DataType::INT32 && to == DataType::FLOAT32)
      return nvUintAsFloat("((" + spelling(DataType::UINT32) + ")(" + x + "))");
    if (from == DataType::DOUBLE && to == DataType::UINT64)
      return "((" + spelling(DataType::UINT64) + ")(" + nvDoubleAsLonglong(x) + "))";
    if (from == DataType::DOUBLE && to == DataType::INT64) return nvDoubleAsLonglong(x);
    if (from == DataType::UINT64 && to == DataType::DOUBLE)
      return nvLonglongAsDouble("((" + spelling(DataType::INT64) + ")(" + x + "))");
    if (from == DataType::INT64 && to == DataType::DOUBLE) return nvLonglongAsDouble(x);
    // A 16-bit float is the prelude's sd_half / sd_bf16 struct over its raw
    // bits, so crossing to or from a 16-bit integer (composePinCanonicalNan's
    // canonical-NaN constant) wraps or reads that field; crossing between the
    // two 16-bit float structs themselves is the same raw field, carried
    // through unchanged (both sides already share the raw .b16 pool this
    // lane's own prelude gives sd_half/sd_bf16).
    const bool from16Float = from == DataType::HALF || from == DataType::BFLOAT16;
    const bool to16Float = to == DataType::HALF || to == DataType::BFLOAT16;
    if (from16Float && to16Float) return spelling(to) + "{(" + x + ").x}";
    if (to16Float && (from == DataType::UINT16 || from == DataType::INT16))
      return spelling(to) + "{(" + spelling(DataType::UINT16) + ")(" + x + ")}";
    if (from16Float && (to == DataType::UINT16 || to == DataType::INT16))
      return "((" + spelling(to) + ")((" + x + ").x))";
    int fromBits = 0, toBits = 0;
    bool fromSigned = true, toSigned = true;
    if (!nvIntegerComputeType(from, fromBits, fromSigned) || !nvIntegerComputeType(to, toBits, toSigned) ||
        fromBits != toBits)
      THROW_EXCEPTION(
          "NvrtcConvLane: bitcast() needs a same-width integer pair, or FLOAT32<->UINT32/INT32, DOUBLE<->UINT64/INT64");
    return "((" + std::string(nvIntTypeName(toBits, toSigned)) + ")(" + x + "))";
  }

  Value binary(ExprOp op, const Value& a, const Value& b, DataType type) const {
    if (type == DataType::FLOAT32 || type == DataType::DOUBLE) {
      // composeRoundToOddIntegerToFloat's final scale-by-power-of-two MUL
      // (ADR-0154): a plain C multiply, not an integer op.
      if (op != ExprOp::MUL) THROW_EXCEPTION("NvrtcConvLane: binary() float op not supported");
      return "((" + a + ") * (" + b + "))";
    }
    int bits = 0;
    bool isSigned = true;
    if (!nvIntegerComputeType(type, bits, isSigned))
      THROW_EXCEPTION("NvrtcConvLane: binary() needs an integer or float type");
    const char* t = nvIntTypeName(bits, isSigned);
    switch (op) {
      case ExprOp::BIT_AND:
        // composeFloatToBfloat16Bits' exponent/round-bit field extraction,
        // composeRoundToOddIntegerToFloat's dropped-bits test (ADR-0154).
        return "((" + std::string(t) + ")((" + a + ") & (" + b + ")))";
      case ExprOp::BIT_OR:
        // composeFloatToBfloat16Bits' NaN-free rounded-bits operand,
        // composeRoundToOddIntegerToFloat's odd-bit set (ADR-0154).
        return "((" + std::string(t) + ")((" + a + ") | (" + b + ")))";
      case ExprOp::ADD:
        // composeFloatToBfloat16Bits' RNE rounding bias, composeRoundToOdd
        // IntegerToFloat's exponent rebias (ADR-0154): wrap-safe like SUB
        // below.
        return nvWrapBinaryOp(bits, isSigned, a, "+", b);
      case ExprOp::SUB:
        // Wrap-safe (composeIntegerQuotient's MIN/-1 branch negates MIN):
        // 0 - MIN overflows signed arithmetic, well-defined through the
        // unsigned detour every other wrap-sensitive op here already uses.
        return nvWrapBinaryOp(bits, isSigned, a, "-", b);
      case ExprOp::DIV:
        return "((" + std::string(t) + ")((" + a + ") / (" + b + ")))";
      case ExprOp::SHL: {
        // Left-shifting a negative signed value is UB pre-C++20; shift the
        // unsigned reinterpretation instead, like nvWrapBinaryOp's siblings.
        const char* u = nvUnsignedTypeName(bits);
        return "((" + std::string(t) + ")((" + u + ")(" + a + ") << (" + b + ")))";
      }
      case ExprOp::SHR:
        // Unsigned SHR is logical, signed SHR is CUDA's documented
        // sign-extending arithmetic shift -- both exactly what plain `>>`
        // on a T-typed operand gives. The operand is T-typed on arrival: a
        // node's operand held in the other signedness of T's width (a
        // BITCAST's signed bit pattern under unsigned compute) was converted
        // by nvNodePolicy to the type the typed plan reads it in, and a
        // composition builds its own operands in T.
        return "((" + std::string(t) + ")((" + a + ") >> (" + b + ")))";
      default:
        THROW_EXCEPTION("NvrtcConvLane: binary() op not supported");
        return {};
    }
  }

  // composeRoundToOddIntegerToFloat's sign restoration (ADR-0154): the
  // ConversionLane contract's NEG, float only -- its only caller here always
  // negates a FLOAT32 magnitude.
  Value unary(ExprOp op, const Value& x, DataType type) const {
    if (op != ExprOp::NEG || (type != DataType::FLOAT32 && type != DataType::DOUBLE))
      THROW_EXCEPTION("NvrtcConvLane: unary() op not supported");
    return "(-(" + x + "))";
  }

  Value compare(ExprOp op, const Value& a, const Value& b, DataType /*type*/) const {
    const char* opText = nullptr;
    switch (op) {
      case ExprOp::CMP_LT: opText = "<"; break;
      case ExprOp::CMP_LE: opText = "<="; break;
      case ExprOp::CMP_GT: opText = ">"; break;
      case ExprOp::CMP_GE: opText = ">="; break;
      case ExprOp::CMP_EQ: opText = "=="; break;
      case ExprOp::CMP_NE: opText = "!="; break;
      default:
        THROW_EXCEPTION("NvrtcConvLane: compare() op not supported");
        return {};
    }
    // Plain C relational/equality operators already yield an int 0/1,
    // directly consumable by select()'s ternary and logical()'s &&/||.
    return "((" + a + ") " + std::string(opText) + " (" + b + "))";
  }

  Value select(const Value& p, const Value& a, const Value& b, DataType /*type*/) const {
    return "((" + p + ") ? (" + a + ") : (" + b + "))";
  }

  Value logical(ExprOp op, const Value& a, const Value& b) const {
    return "((" + a + ") " + (op == ExprOp::OR ? "||" : "&&") + " (" + b + "))";
  }
};

// ── exact unary primitives ───────────────────────────────────────────────────

inline std::string nvNeg(NvrtcExprLane& lane, const Args& args) {
  if (lane.integral) return nvWrapNegOp(lane.integerBits, lane.computeSigned, *args.a);
  return "(-" + *args.a + ")";
}
inline std::string nvAbs(NvrtcExprLane& lane, const Args& args) {
  if (lane.integral) {
    if (!lane.computeSigned) return *args.a;
    const std::string negated = nvWrapNegOp(lane.integerBits, lane.computeSigned, *args.a);
    return "((" + *args.a + ") < 0 ? " + negated + " : (" + *args.a + "))";
  }
  return std::string(lane.computesDouble() ? "fabs(" : "fabsf(") + *args.a + ")";
}
// Rounds a compute-precision (float/double text) intermediate to the op's
// actual storage width and back, the same way native's own per-element
// functor rounds an intermediate to T before continuing (e.g. GELU,
// hardSigmoid, log1p's pole, softsign, rsqrt, mod, squared_difference all
// wrap the exact spot native rounds in a KernelSpec-shared storageRound()
// node). KernelComputeType::NATIVE_FLOAT means compute is FLOAT32 for HALF,
// BFLOAT16 *and* FLOAT32 storage alike, so lane.computesDouble() alone cannot
// tell a true no-op (FLOAT32 storage) from a real narrowing (HALF/BFLOAT16
// storage) -- only lane.storage (bindTypes, from LaneTypes::storage) can.
// The round trip is the shared composeStorageRoundFrom (ConversionCompositions.h):
// one composeNarrowFloat rounding, so DOUBLE compute into a 16-bit storage
// rounds to odd in FLOAT32 first instead of rounding twice, then the exact
// widen back. The operand is rounded from the type the typed plan reads it in
// (ExprStatementArgs::operandTypeOf) -- wider than lane.floatCompute where a
// 64-bit scope's value leaves through the barrier -- and the result is text of
// lane.floatCompute, the type the plan holds the node in.
inline std::string nvMaterializeNonAtomicInput(NvrtcExprLane& lane, const std::string& text);

inline std::string nvStorageRound(NvrtcExprLane& lane, const Args& args) {
  // Pure passthrough under INTEGRAL compute: storage == compute always (the
  // same invariant CpuKernelExprLane.cpp's cpuTypeRejection enforces), so
  // there is no narrower storage width to round an intermediate to.
  if (lane.integral) return *args.a;
  const DataType held = args.operandTypeOf(0) != DataType::UNKNOWN ? args.operandTypeOf(0) : lane.floatCompute;
  // An integer / BOOL T intermediate under float compute (a random program
  // over an integer or BOOL output): the shared composeStorageRound's
  // conversion into T and back, the reference lane's round trip. The
  // composition reads its operand more than once, so it is materialized.
  const sd::kernelspec::ElementTypeInfo& storage = sd::kernelspec::elementTypeInfo(lane.storage);
  if (storage.isInteger() || storage.isBool()) {
    const NvrtcConvLane conv;
    return sd::kernelspec::composeStorageRoundFrom(conv, nvMaterializeNonAtomicInput(lane, *args.a), held,
                                                   lane.storage, lane.floatCompute);
  }
  switch (lane.storage) {
    case DataType::HALF:
    case DataType::BFLOAT16:
    case DataType::FLOAT32:
    case DataType::DOUBLE: {
      const NvrtcConvLane conv;
      const DataType compute = lane.floatCompute;
      const std::string input = sd::kernelspec::elementTypeInfo(lane.storage).storageBits <
                                    sd::kernelspec::elementTypeInfo(compute).storageBits
                                    ? nvMaterializeNonAtomicInput(lane, *args.a)
                                    : *args.a;
      return sd::kernelspec::composeStorageRoundFrom(conv, input, held, lane.storage, compute);
    }
    default:
      THROW_EXCEPTION("NvrtcExprLane: STORAGE_ROUND of an unsupported storage dtype");
      return {};
  }
}
inline std::string nvNot(NvrtcExprLane& lane, const Args& args) {
  return "(" + nvTruth(lane, *args.a) + " ? " + nvBooleanValue(lane, false) + " : " + nvBooleanValue(lane, true) + ")";
}

// ExprOp::BITCAST (ADR-0154): flips the operand's representation to the
// same-width opposite kind, typed by kernelspec::kspecBitcastResultType -- the
// one result-type rule every lane's BITCAST follows (PtxKernelExprLane.h's
// ptxBitcast, CpuKernelExprLane.cpp's kexprBitcast, the reference lane): a
// float operand becomes the SIGNED integer of its width, an integer operand
// the float of its width. The mapping reads the operand's type from the typed
// plan (ExprStatementArgs::operandTypeOf: the type the operand is read in, its
// own held type unless a scope converts it first) and returns the reinterpreted
// bits as text; nvNodePolicy holds that text in args.held, which is
// kspecBitcastResultType of the same type, so no consumer reads the result as
// its operand's domain.
inline std::string nvBitcast(NvrtcExprLane&, const Args& args) {
  const DataType operand = args.operandTypeOf(0);
  switch (operand) {
    case DataType::HALF:
    case DataType::BFLOAT16:
      return "((" + std::string(sd::kernelspec::cudaCElementSpelling(DataType::INT16)) + ")((" + *args.a + ").x))";
    case DataType::INT16:
    case DataType::UINT16:
      return "(sd_half{(" + std::string(sd::kernelspec::cudaCElementSpelling(DataType::UINT16)) + ")(" + *args.a +
             ")})";
    case DataType::FLOAT32: return nvFloatAsInt(*args.a);
    case DataType::DOUBLE: return nvDoubleAsLonglong(*args.a);
    case DataType::INT32:
    case DataType::UINT32:
      return nvIntAsFloat("(" + std::string(sd::kernelspec::cudaCElementSpelling(DataType::INT32)) + ")(" + *args.a +
                          ")");
    case DataType::INT64:
    case DataType::UINT64:
      return nvLonglongAsDouble("(" + std::string(sd::kernelspec::cudaCElementSpelling(DataType::INT64)) + ")(" +
                                *args.a + ")");
    default:
      THROW_EXCEPTION(("NvrtcExprLane: BITCAST needs a 16-, 32- or 64-bit float or integer operand, not " +
                       DataTypeUtils::asString(operand))
                          .c_str());
      return {};
  }
}

// The correctly rounded sqrt native compiles to (NVRTC keeps -prec-sqrt=true).
inline std::string nvSqrt(NvrtcExprLane& lane, const Args& args) {
  if (lane.integral) {
    THROW_EXCEPTION("NvrtcExprLane: SQRT has no INTEGRAL-compute mapping (no current KernelSpec row needs it)");
    return {};
  }
  return std::string(lane.computesDouble() ? "sqrt(" : "sqrtf(") + *args.a + ")";
}

// The C math function the shared table names for the op
// (kernelspec::exprMathFunction), called in CUDA C: the libm call nvcc links
// for native's own p_* wrapper. atan2(a, b) keeps a as the ordinate.
//
// Under INTEGRAL compute (KernelExpr.h's integral contract and
// exprOpHasIntegralMeaning()): FLOOR/CEIL/ROUND/RINT/TRUNC are the identity
// on an already-integer value -- mirrors TritonKernelExprLane.cpp's
// kexprExact (FLOOR/CEIL) and kexprRoundIdentity (ROUND/RINT/TRUNC), and
// native's generic p_floor<T>/p_ceil<T>/p_round<T>/p_rint<T> template
// (math/platformmath.h), which every integer T falls through to unspecialized
// (returns its argument unchanged) because only the float/double/half/
// bfloat16 specializations round anything. Every other libm-routed op (SIN,
// COS, TANH, ERF, POW, ATAN2, ...) is outside exprOpHasIntegralMeaning(), so
// KernelSpec::validate already rejects any INTEGRAL signature whose body
// reaches one of them at spec-registration time -- this lane can never be
// asked to emit one, and the THROW_EXCEPTION below is unreachable defense,
// not a live decline path.
inline std::string nvLibm(NvrtcExprLane& lane, const Args& args) {
  if (lane.integral) {
    switch (args.node.op) {
      case ExprOp::FLOOR:
      case ExprOp::CEIL:
      case ExprOp::ROUND:
      case ExprOp::RINT:
      case ExprOp::TRUNC:
        return *args.a;
      default:
        THROW_EXCEPTION("NvrtcExprLane: libm functions have no INTEGRAL-compute mapping");
        return {};
    }
  }
  const sd::kernelspec::ExprMathFunction& fn = sd::kernelspec::exprMathFunction(args.node.op);
  if (!fn) {
    THROW_EXCEPTION("NvrtcExprLane: op has no C math function");
    return {};
  }
  std::string call = std::string(lane.computesDouble() ? fn.f64 : fn.f32) + "(" + *args.a;
  if (fn.arity == 2) call += ", " + *args.b;
  return call + ")";
}

// FAST_EXP_APPROX (KernelExpr.h): the __expf intrinsic itself; at 64-bit
// compute the exact exp.
inline std::string nvFastExpApprox(NvrtcExprLane& lane, const Args& args) {
  if (lane.integral) {
    THROW_EXCEPTION("NvrtcExprLane: FAST_EXP_APPROX has no INTEGRAL-compute mapping");
    return {};
  }
  return std::string(lane.computesDouble() ? "exp(" : "__expf(") + *args.a + ")";
}

// ── binary primitives ────────────────────────────────────────────────────────

inline std::string nvMul(NvrtcExprLane& lane, const Args& args) {
  if (lane.integral) return nvWrapBinaryOp(lane.integerBits, lane.computeSigned, *args.a, "*", *args.b);
  return std::string(lane.computesDouble() ? "__dmul_rn(" : "__fmul_rn(") + *args.a + ", " + *args.b + ")";
}
// Divide-by-zero -> 0; signed MIN/-1 -> MIN (the one UB combination signed
// division has): ConversionCompositions.h's composeIntegerQuotient, the one
// definition this lane shares with every other lane's INTEGRAL DIV instead
// of its own hand-rolled copy of the same guard.
inline std::string nvDiv(NvrtcExprLane& lane, const Args& args) {
  if (lane.integral) {
    const NvrtcConvLane conv;
    const DataType type = sd::kernelspec::integerDataType(lane.integerBits, lane.computeSigned);
    return sd::kernelspec::composeIntegerQuotient(conv, *args.a, *args.b, type);
  }
  return "(" + *args.a + " / " + *args.b + ")";
}
// ADR-0154 central update: validateSignature (KernelSpec.cpp) now enforces
// that a raw (declared predicate) operand is consumed only by ExprOp::TRUTH
// -- never by a comparison -- so both operands here are always already read in
// the type the typed plan states for them (nvNodePolicy converted an operand
// that holds another; INTEGRAL compute has exactly one integer type
// throughout).
// An integer comparison runs in the C type of the walk's ordering
// (ExprStatementArgs::compare: INT64 for a position operand, else the compute
// type), so C's usual conversions never promote the position carrier's -1 /
// INT64_MIN against an unsigned operand to that type's maximum.
inline std::string nvCompare(NvrtcExprLane& lane, const Args& args) {
  const kernelspec::ExprCompareOrder& order = args.compareOrder();
  std::string a = *args.a, b = *args.b;
  if (!order.isFloat()) {
    const kernelspec::IntegralHolding holding = kernelspec::integralHoldingOf(order.type, false);
    const std::string type = nvIntTypeName(holding.bits, holding.isSigned);
    a = "((" + type + ")" + a + ")";
    b = "((" + type + ")" + b + ")";
  }
  const char* op = nullptr;
  switch (args.node.op) {
    case ExprOp::CMP_LT: op = "<"; break;
    case ExprOp::CMP_LE: op = "<="; break;
    case ExprOp::CMP_GT: op = ">"; break;
    case ExprOp::CMP_GE: op = ">="; break;
    case ExprOp::CMP_EQ: op = "=="; break;
    // C's != on floats is already the unordered-not-equal native CUDA
    // executes (NaN != x is true), exactly what CMP_NE must mean.
    case ExprOp::CMP_NE: op = "!="; break;
    default: THROW_EXCEPTION("NvrtcExprLane: op is not a comparison"); return {};
  }
  return "(" + a + " " + std::string(op) + " " + b + " ? " + nvBooleanValue(lane, true) + " : " +
         nvBooleanValue(lane, false) + ")";
}

inline std::string nvLogical(NvrtcExprLane& lane, const Args& args) {
  const char* op = nullptr;
  switch (args.node.op) {
    case ExprOp::AND: op = " && "; break;
    case ExprOp::OR: op = " || "; break;
    default: THROW_EXCEPTION("NvrtcExprLane: op is not a binary logical op"); return {};
  }
  return "((" + nvTruth(lane, *args.a) + op + nvTruth(lane, *args.b) + ") ? " + nvBooleanValue(lane, true) + " : " +
         nvBooleanValue(lane, false) + ")";
}

// ── ternary ──────────────────────────────────────────────────────────────────

// cond ? x : y. The arms reach this statement in the one type the typed plan reads them in
// (ExprStatementArgs::operandTypeOf: nvNodePolicy converts an arm that holds another), so the
// conditional evaluates as that type and C converts neither arm; nvNodePolicy records the result in
// args.held, which is that type. A raw-truthiness operand never reaches an arm: a predicate input's
// only consumer is TRUTH. ADR-0154: matchPositionProgram's map select(cond, sentinel,
// REDUCE_POSITION) (or the reverse arm order) pairs the position carrier's own always-INT64 value
// beside its sentinel; both arms are INT64 text (nvConstant renders the sentinel's
// positionCarrierConst-tagged node directly at INT64).
inline std::string nvSelect(NvrtcExprLane& lane, const Args& args) {
  return "(" + nvTruth(lane, *args.a) + " ? " + *args.b + " : " + *args.c + ")";
}

// ── integer-only binary primitives (INTEGRAL compute) ──────────────────────

inline std::string nvBitNot(NvrtcExprLane& lane, const Args& args) {
  if (!lane.integral) {
    THROW_EXCEPTION("NvrtcExprLane: BIT_NOT is INTEGRAL-only");
    return {};
  }
  // Promotion-safe: C integer-promotes any operand narrower than int before
  // applying ~, then this cast truncates back to T's own width -- the same
  // bit pattern ~x has at T's width regardless of the promoted intermediate.
  return "((" + std::string(nvIntTypeName(lane.integerBits, lane.computeSigned)) + ")(~(" + *args.a + ")))";
}

inline std::string nvBitwise(NvrtcExprLane& lane, const Args& args) {
  if (!lane.integral) {
    THROW_EXCEPTION("NvrtcExprLane: BIT_AND/OR/XOR are INTEGRAL-only");
    return {};
  }
  const char* op = nullptr;
  switch (args.node.op) {
    case ExprOp::BIT_AND: op = "&"; break;
    case ExprOp::BIT_OR: op = "|"; break;
    case ExprOp::BIT_XOR: op = "^"; break;
    default: THROW_EXCEPTION("NvrtcExprLane: op is not a bitwise binary op"); return {};
  }
  // &, | and ^ never overflow (the result is always in T's own range), so
  // no unsigned-wrap routing is needed here unlike arithmetic.
  return "((" + std::string(nvIntTypeName(lane.integerBits, lane.computeSigned)) + ")((" + *args.a + ") " +
         std::string(op) + " (" + *args.b + ")))";
}

// SHL/SHR: count b is itself a T-typed value (the ExprGraph has no separate
// shift-count type). ConversionCompositions.h's composeIntegerShift is the
// one definition of kernelspec::kspecIntegerShift's sibling rule
// (KernelExprMlirEmitter.h) this lane now shares instead of its own
// hand-rolled copy: a count >= bits is poison in C/CUDA (real UB, not merely
// implementation-defined), so the composition always shifts by a pre-clamped
// in-range count and only then selects 0 for SHL/unsigned SHR, or relies on
// a signed SHR's clamp-to-(bits-1) already being the correct all-0s/all-1s
// fill for any out-of-range count (CUDA's documented arithmetic right shift).
inline std::string nvShift(NvrtcExprLane& lane, const Args& args) {
  if (!lane.integral) {
    THROW_EXCEPTION("NvrtcExprLane: SHL/SHR are INTEGRAL-only");
    return {};
  }
  // The value and its count are read in the one integer type the typed plan states for the shift
  // (ExprStatementArgs::operandTypeOf; nvNodePolicy converted an operand that holds another), so the
  // shift runs in that type: its width bounds the count and its signedness picks the arithmetic or
  // the logical right shift.
  const sd::kernelspec::IntegralHolding holding = sd::kernelspec::integralHoldingOf(args.operandTypeOf(0), false);
  if (!holding.valid())
    THROW_EXCEPTION(("NvrtcExprLane: " + std::string(kernelspec::exprOpName(args.node.op)) + " reads its operand as " +
                     DataTypeUtils::asString(args.operandTypeOf(0)) + ", which is not an integer")
                        .c_str());
  const NvrtcConvLane conv;
  return sd::kernelspec::composeIntegerShift(conv, *args.a, *args.b, holding.type, args.node.op == ExprOp::SHL);
}

// ── ADD/SUB with fma contraction ────────────────────────────────────────────
//
// NVRTC compiles with --fmad=false, so a sum whose addend is itself a product
// is NOT contracted into a __fmaf_rn: native rounds the product, then the sum.
// Explicit *_rn arithmetic preserves each ExprOp boundary, and libdevice
// follows the same SEPARATE native policy.
// Only the shared pairing decision below may contract authored nodes, and it
// contracts only an explicit ExprOp::FMA under SEPARATE.
// The walk itself is lane-neutral
// (kernelspec::walkFmaSumProduct, FmaSumContraction.h, shared with
// TritonKernelExprLane.cpp's sumProduct, PtxKernelExprLane.h's ptxSumProduct
// and VulkanOpLowerings.cpp's kexprSum); this lane supplies only its own
// in-scope/transparency checks and PTX-text/CUDA-C-text value emission.

// The policy is the shared contractionWalkPolicy. A STORAGE_ROUND astride the
// walk is seen through exactly where nvStorageRound returns its operand
// unchanged (storageRoundIsIdentity). Elsewhere it is a real narrowing
// boundary: native rounds the product to T before the add/sub (modEquation's
// "a 16-bit T rounds the product first"), so the walk stops there.
inline kernelspec::FmaSumWalkPolicy nvFmaPolicy(const NvrtcExprLane& lane) {
  // Erased admission may borrow these tables with different registered traits.
  const kernelspec::LaneTableTraits* registered = kernelspec::activeAdmissionLaneTraits();
  return kernelspec::contractionWalkPolicy(
      registered != nullptr ? registered->fmaPolicy : sd::graph::kJitSimtNativeFmaPolicy, lane.floatCompute,
      [&lane]() { return lane.walkFloatCompute != DataType::UNKNOWN ? lane.walkFloatCompute : lane.floatCompute; },
      [&lane]() {
        return kernelspec::storageRoundIsIdentity(
            static_cast<int>(kernelspec::elementTypeInfo(lane.floatCompute).valueBits),
            kernelspec::elementTypeInfo(lane.storage).storageBits);
      },
      lane.graph);
}

// The compute scopes the generated CUDA C runs a node in: FLOAT32 and DOUBLE, and every integer type -- an
// INTEGRAL scope inside a float walk, e.g. composeFloatBitwiseOperands' INT32 BIT_AND / OR / XOR over float
// storage (KernelExprMath.cpp; native's bitwiseOperand), which TritonKernelExprLane.cpp's tritonScopeSupported
// and MlxKernelExprLane.cpp's MlxComputeScope admit the same way. BOOL is no scope: a truth value has no
// integer arithmetic to run in.
inline bool nvIntegralScope(DataType type) {
  int bits = 0;
  bool isSigned = true;
  return nvInteger(type) && nvIntegerComputeType(type, bits, isSigned);
}
inline bool nvScopeSupported(DataType type) {
  return type == DataType::FLOAT32 || type == DataType::DOUBLE || nvIntegralScope(type);
}

// A supported float scope's float type.
inline DataType nvScopeFloat(DataType type) { return type == DataType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32; }

// `lane` rescoped to the integer node scope `type`: the node runs integral at that type's width and
// signedness (every integral statement reads integral / integerBits / computeSigned / boundType), whatever
// the walk computes in. The float fields stay the walk's: no integral statement reads them.
inline void nvScopeIntegral(NvrtcExprLane& lane, DataType type) {
  int bits = 0;
  bool isSigned = true;
  if (!nvIntegerComputeType(type, bits, isSigned))
    THROW_EXCEPTION(("NvrtcExprLane: " + DataTypeUtils::asString(type) + " is no integer node scope").c_str());
  lane.integral = true;
  lane.integerBits = bits;
  lane.computeSigned = isSigned;
  lane.boundType = type;
}

inline kernelspec::RouteVerdict admitNvrtcSum(const NvrtcExprLane& lane, const ExprNode& node) {
  if (lane.integral || node.noContraction) return kernelspec::RouteVerdict();  // No contraction across a materialized boundary.
  return kernelspec::admitFmaSum(*lane.graph, node, nvFmaPolicy(lane));
}

inline std::string nvSum(NvrtcExprLane& lane, const Args& args) {
  if (lane.integral)
    return nvWrapBinaryOp(lane.integerBits, lane.computeSigned, *args.a, args.node.op == ExprOp::SUB ? "-" : "+",
                           *args.b);
  const bool difference = args.node.op == ExprOp::SUB;
  if (args.node.noContraction) {
    const char* function = lane.computesDouble() ? (difference ? "__dsub_rn(" : "__dadd_rn(")
                                             : (difference ? "__fsub_rn(" : "__fadd_rn(");
    return std::string(function) + *args.a + ", " + *args.b + ")";
  }
  const kernelspec::FmaSumWalkPolicy policy = nvFmaPolicy(lane);
  const kernelspec::FmaPairing pairing = kernelspec::decideFmaPairing(*lane.graph, args.node, policy);
  if (!pairing.fma) {
    const char* function = lane.computesDouble() ? (difference ? "__dsub_rn(" : "__dadd_rn(")
                                             : (difference ? "__fsub_rn(" : "__fadd_rn(");
    return std::string(function) + *args.a + ", " + *args.b + ")";
  }

  std::string x = args.values[static_cast<size_t>(pairing.multiplicand)];
  const std::string& y = args.values[static_cast<size_t>(pairing.multiplier)];
  // Sign-adjust the product: SUB negates the right-hand operand only.
  if (pairing.negateMultiplicand) x = "(-" + x + ")";
  std::string addend = pairing.productIsLeft ? *args.b : *args.a;
  if (pairing.negateAddend) addend = "(-" + addend + ")";
  return std::string(lane.computesDouble() ? "__fma_rn(" : "__fmaf_rn(") + x + ", " + y + ", " + addend + ")";
}

// ExprOp::FMA: an explicit single-rounding a*b+c node (contractFmaSumGraph's
// SERIAL_FMA K-step), text-emitted directly by width -- never routed through
// nvFmaPolicy/admitNvrtcSum's ADD(MUL)-pattern walk above, which stays
// reserved for the separate, policy-gated sum/product sites this always-
// fused primitive bypasses (never gated by NativeFmaPolicy).
inline std::string nvFma(NvrtcExprLane& lane, const Args& args) {
  return std::string(lane.computesDouble() ? "__fma_rn(" : "__fmaf_rn(") + *args.a + ", " + *args.b + ", " + *args.c +
         ")";
}

// ExprOp::POSITION_WORD: the destination element's own flat linear output
// index -- the lane's MAP position (NvrtcExprLane::mapPosition: the innermost
// positions body's position, else the kernel's row, a non-negative long long),
// so this leaf needs no new per-element computation. The word itself is the
// shared Philox counter split (PositionWordComposition.h's composePositionWord
// over NvrtcConvLane, the one definition CPU-MLIR, Triton, Vulkan and MLX also
// call; ADR-0141 RNG contract, ADR-0126): the position reinterpreted as UINT64,
// word node.index (0 low, 1 high; ExprGraph::validate() rejects any other)
// zero-extended into the INTEGRAL compute type. INTEGRAL-only, like MUL_HI: it
// has no meaning as a float, so it is never reached when lane.integral is false.
inline std::string nvPositionWord(NvrtcExprLane& lane, const Args& args) {
  if (!lane.integral) {
    THROW_EXCEPTION(
        "NvrtcExprLane: POSITION_WORD has no FLOAT-compute mapping (INTEGRAL-only leaf, ADR-0141 RNG contract)");
    return {};
  }
  const NvrtcConvLane conv;
  const std::string position = conv.bitcast(lane.mapPosition(), DataType::INT64, DataType::UINT64);
  const DataType wordType = sd::kernelspec::integerDataType(lane.integerBits, lane.computeSigned);
  return sd::kernelspec::composePositionWord(conv, position, DataType::UINT64, args.node.index, wordType);
}

// ExprOp::OUTPUT_COORD: the destination element's own coordinate along output axis `args.node.index`,
// derived from the logical C-order flat position (NvrtcExprLane::mapPosition) and the output's own logical
// shape extents (static shape baked into module->outputs[0].shape, or runtime shapeTable extents when held),
// matching TritonKernelExprLane/CpuKernelExprLane/SpirvExprLane and independent of output memory order (C, F, or strided).
// A negative `index` counts from the end (exprOutputCoordAxis resolves it against output 0's own rank,
// which the module binds with its arguments), so outputCoord(-1) reads the last axis at any rank.
inline std::string nvOutputCoord(NvrtcExprLane& lane, const Args& args) {
  const auto& stage = lane.module->stage;
  const bool stated = stage.spaceIsStated();
  if (!stated && lane.module->outputs.empty()) THROW_EXCEPTION("NvrtcExprLane: OUTPUT_COORD in a kernel that writes no output");
  const bool namedOutput = !stated && stage.part >= 0 && static_cast<size_t>(stage.part) < lane.module->outputs.size();
  const size_t outIdx = namedOutput ? static_cast<size_t>(stage.part) : 0;
  const std::vector<LongType>& shape = stated ? stage.space : lane.module->outputs[outIdx].shape;
  const int axis = sd::kernelspec::exprOutputCoordAxis(args.node.index, shape.size());
  if (axis < 0) THROW_EXCEPTION("NvrtcExprLane: OUTPUT_COORD axis is outside the output's own rank");
  const int outputArgument = static_cast<int>(lane.module->inputs.size() + outIdx);
  const bool dynamic = !stated && lane.runtimeExtents(outputArgument);
  auto axisExtent = [&](size_t d) -> std::string {
    return dynamic ? lane.argumentExtent(outputArgument, static_cast<int>(d)) : lane.constant(shape[d]);
  };
  std::string divisor = lane.constant(1);
  for (size_t d = static_cast<size_t>(axis) + 1; d < shape.size(); ++d) {
    divisor = lane.multiply(divisor, axisExtent(d));
  }
  const std::string quotient = lane.divide(lane.mapPosition(), divisor);
  const std::string coordIndex =
      (axis == 0) ? quotient : lane.remainder(quotient, axisExtent(static_cast<size_t>(axis)));
  if (!lane.integral) {
    return (lane.computesDouble() ? std::string("((double)(") : std::string("((float)(")) + coordIndex + "))";
  }
  return coordIndex;
}

// ExprOp::OUTPUT_EXTENT: the extent of output axis `args.node.index` of output 0 -- the bound the
// coordinate nvOutputCoord reads stays below. A negative `index` counts from the end, resolved by the same
// exprOutputCoordAxis against output 0's own rank (the module binds it with its arguments). Unlike the
// coordinate, which is derived from the RUNTIME stride arrays so one module serves every view layout of
// its shapes, the extent is a literal: JitGraphBackendCommon.h bakes the operand shapes into the kernel
// text ("Shapes and the stage's row count are baked into the kernel text by the central templates;
// strides are read at run time") and keys the module cache on the shape key, so a module is only ever
// launched for the output shape it was emitted for -- exactly the literal coordinatesInside already
// bounds every computed-coordinate access with. Typed like OUTPUT_COORD: the integral lanes read it as
// the Index value, the float lanes as that value converted to the float compute type.
inline std::string nvOutputExtent(NvrtcExprLane& lane, const Args& args) {
  const auto& stage = lane.module->stage;
  const bool stated = stage.spaceIsStated();
  if (!stated && lane.module->outputs.empty()) THROW_EXCEPTION("NvrtcExprLane: OUTPUT_EXTENT in a kernel that writes no output");
  const bool namedOutput = !stated && stage.part >= 0 && static_cast<size_t>(stage.part) < lane.module->outputs.size();
  const size_t outIdx = namedOutput ? static_cast<size_t>(stage.part) : 0;
  const std::vector<LongType>& shape = stated ? stage.space : lane.module->outputs[outIdx].shape;
  const int axis = sd::kernelspec::exprOutputCoordAxis(args.node.index, shape.size());
  if (axis < 0) THROW_EXCEPTION("NvrtcExprLane: OUTPUT_EXTENT axis is outside the output's own rank");
  const std::string extent = lane.constant(shape[static_cast<size_t>(axis)]);
  if (!lane.integral) {
    return (lane.computesDouble() ? std::string("((double)(") : std::string("((float)(")) + extent + "))";
  }
  return extent;
}

// ExprOp::SCALAR_INTEGRAL: runtime integral scalar `args.node.index` of the call (KernelExpr.h), read from the open
// kernel's SHAPE_TABLE argument words (ADR-0194, ruling 4551550c: read once in beginKernel via readKernelShapeTable
// into shapeTable.arguments). A NARROW SHAPE_TABLE loads an INT32 (`int`) variable while the typed plan holds
// SCALAR_INTEGRAL as INT64 (args.held): sign-extend into the target C type so both value semantics and
// module->valueTypes match the plan.
inline std::string nvScalarIntegral(NvrtcExprLane& lane, const Args& args) {
  if (lane.module == nullptr || !lane.module->open)
    THROW_EXCEPTION("NvrtcExprLane: SCALAR_INTEGRAL reached outside an open kernel");
  const int member = sd::kernelspec::activeRangeMember();
  const auto& spans = lane.shapeTable.memberArguments;
  if (member < 0 || static_cast<size_t>(member) >= spans.size() || args.node.index < 0)
    THROW_EXCEPTION("NvrtcExprLane: SCALAR_INTEGRAL names a slot the open kernel's SHAPE_TABLE does not carry");
  const auto& span = spans[static_cast<size_t>(member)];
  const size_t word = sd::kernelspec::integralScalarArgumentWord(span, args.node.index);
  if (word >= span.end || word >= lane.shapeTable.arguments.size())
    THROW_EXCEPTION("NvrtcExprLane: SCALAR_INTEGRAL names a slot the open kernel's SHAPE_TABLE does not carry");
  const std::string& raw = lane.shapeTable.arguments[word];
  const DataType target = (args.held != DataType::UNKNOWN && nvInteger(args.held)) ? args.held : DataType::INT64;
  if (lane.registeredType(raw) == target) return raw;
  const char* ctype = sd::kernelspec::cudaCElementSpelling(target);
  if (ctype == nullptr || !*ctype)
    THROW_EXCEPTION(("NvrtcExprLane: SCALAR_INTEGRAL has no C type for " + DataTypeUtils::asString(target)).c_str());
  return std::string("((") + ctype + ")(" + raw + "))";
}

// ExprOp::REDUCE_POSITION (ReduceContract.h's matchPositionProgram): KernelTemplates.h's foldStep binds
// lane.reduceFoldPosition for the duration of this pass's step .map() call, to the same e.positions()
// Value indexKeep's own index-pair fold already consumes for ARGMAX/ARGMIN on this lane -- already a
// ready-to-use CUDA C expression string, needing no further conversion here.
inline std::string nvReduceOrdinal(NvrtcExprLane& lane, const Args&) {
  if (!lane.reduceFoldPosition.has_value())
    THROW_EXCEPTION("NvrtcKernelExprLane: REDUCE_POSITION reached outside a REDUCE pass's own step");
  return *lane.reduceFoldPosition;
}

// ExprOp::INPUT_GATHER: reads input `args.gatherInput` at the coordinates `args.gatherCoords` already
// gives (one already-emitted text expression per axis of that input, in that input's own real axis
// order -- ExprGraph::gatherInfo's contract), through this lane's own loadTensor (section (g)'s
// computed-coordinate load). A coordinate is computed in the row's compute type (OUTPUT_COORD is a
// float under float compute, an int under INT32 compute), while loadTensor's Index arithmetic and the
// in<N>[...] subscript take a signed 64-bit position. Each coordinate (a compute-typed Value, never an
// Index literal) therefore becomes a long long register first: the truncation toward zero Triton's
// FPToSI (kexprInputGather) and the CPU lane's asIndex apply. Without it a float coordinate reached
// the subscript whenever its index text stayed under indexValue's materialization length ("expression
// must have integral or unscoped enum type").
inline std::string nvInputGather(NvrtcExprLane& lane, const Args& args) {
  if (args.gatherCoords == nullptr)
    THROW_EXCEPTION("NvrtcKernelExprLane: INPUT_GATHER reached with no gather coordinates bound");
  std::vector<std::string> coords;
  coords.reserve(args.gatherCoords->size());
  for (const std::string& coord : *args.gatherCoords) {
    const char* indexType = sd::kernelspec::cudaCElementSpelling(DataType::INT64);
    const std::string position =
        lane.materialize(indexType, "((" + std::string(indexType) + ")(" + coord + "))", "__g");
    lane.module->valueTypes[position] = DataType::INT64;
    coords.push_back(position);
  }
  return lane.loadTensor(args.gatherInput, coords);
}

// Node `node`'s own index within `lane.graph`'s node array, or -1 when
// `lane.graph` is unbound or `node` is not one of its elements (defensive;
// every node nvNodePolicy sees belongs to whichever graph bindExprGraph most
// recently scoped `lane.graph` to, so this should always resolve).
inline int32_t nvNodeIndex(const NvrtcExprLane& lane, const ExprNode& node) {
  if (lane.graph == nullptr) return -1;
  const std::vector<ExprNode>& nodes = lane.graph->nodes();
  if (nodes.empty()) return -1;
  const ExprNode* base = nodes.data();
  const ExprNode* ptr = &node;
  if (ptr < base || ptr >= base + nodes.size()) return -1;
  return static_cast<int32_t>(ptr - base);
}

// ── let-binding (ADR-0141: generated source linear in graph size) ─────────
//
// This lane's Value is CUDA C expression text, not a register/SSA handle
// (this header's own top doc comment), so a node read by two or more parents
// would otherwise have its full text substituted at every one of them; when
// the shared node's own children are themselves shared, the duplication
// nests and the generated source grows exponentially in DAG depth instead of
// linearly in node count (observed on igamma/polygamma/lgamma's composed
// bodies -- deep BOUNDED_LOOP/SELECT/libm compositions over shared
// subexpressions). nvLetBind names a multi-consumer node's text once, in the
// lane's current statement buffer (letBuffers.back()), and returns that cheap
// `__kN` reference instead, so every consumer after the first substitutes an
// O(1) name rather than copying the whole subexpression.

// A leaf op's text is already O(1) (no child's text is embedded in it), so
// repeating it at every use site cannot nest into a blowup; skipping these
// avoids pointless declarations for the common case (e.g. an INPUT that is
// already an identifier or literal).
inline bool nvIsTrivialLeaf(ExprOp op) {
  switch (op) {
    case ExprOp::INPUT:
    case ExprOp::SCALAR_PARAM:
    case ExprOp::CONST_F:
    case ExprOp::POSITION_WORD:
      return true;
    default:
      return false;
  }
}

// NARROW from FLOAT/DOUBLE compute into an INT8..UINT64 storage dtype
// (ADR-0141 integer-admission narrowing): ConversionCompositions.h's
// composeSaturatingFloatToInt is the one definition of
// types/saturating_cast.h's native sd_cast<float/double, IntZ> rule this
// lane shares -- NaN -> 0; otherwise clamp in the float domain to the
// destination's exact (8/16-bit) or nearest-representable (32/64-bit)
// bound and truncate toward zero; a 32/64-bit destination additionally
// patches the exact max(Z) bit pattern back in where the clamped float
// still rounds up past it. Round-toward-zero truncation never moves a value
// across a bound it was already clamped to, so clamping first agrees
// bit-for-bit with truncating first at every boundary value.
//
// nvNarrowToInt and nvCastStorage are defined ahead of nvNodePolicy, which
// converts a node's operands through nvCastStorage.
inline std::string nvNarrowToInt(bool fromDouble, DataType target, const std::string& x) {
  const NvrtcConvLane conv;
  const DataType from = fromDouble ? DataType::DOUBLE : DataType::FLOAT32;
  return sd::kernelspec::composeSaturatingFloatToInt(conv, x, from, target);
}

// kernelspec::castProgram's NARROW step (ADR-0141) for a CAST row, and the
// conversion of a node's operand into the type the typed plan reads it in
// (nvPlannedOperand): the expression `x` of storage dtype `from` converted to
// storage dtype `to`, exactly as native's sd_cast, float16 and bfloat16
// convert that pair -- the same rules as PtxKernelExprLane.h's
// ptxCastStorage. An integer target extends/truncates an integer source (C's
// own conversion) and saturates a float source (nvNarrowToInt); a BOOL target
// is x != 0 with NaN true (C's unordered !=); a BOOL source is 0/1;
// HALF/BFLOAT16 targets narrow from floatForNarrowing's f32 (rounded to odd
// from a double, and from a 32/64-bit integer bound for BFLOAT16; float16.h
// converts integers through static_cast<float>). Plain C conversion of the
// operand variable is wrong for several of these pairs (an 8/16-bit target
// wraps instead of saturating, and sd_half/sd_bf16 have no implicit
// conversion at all). Returns "" with `reason` set for a dtype this lane has
// no C type for.
inline std::string nvCastStorage(const std::string& x, DataType from, DataType to, std::string& reason) {
  // ADR-0154: "does this lane hold a C type for dt" is exactly
  // elementTypeInfo(dt).known() -- the 15 ElementKind rows, every one with a
  // cudaCElementSpelling entry (nvCudaTypeName's own `== nullptr` contract).
  const auto typed = [](DataType dt) { return sd::kernelspec::elementTypeInfo(dt).known(); };
  if (!typed(from) || !typed(to)) {
    reason = "cast source or target dtype has no NVRTC C type";
    return "";
  }
  if (from == to) return x;
  // FLOAT8 / FLOAT8_E5M2, on either side, is a UINT8 code, never a real C
  // float or a plain integer whose value the rest of this function's
  // branches apply unmodified -- routed through the central byte-held FP8
  // compositions (ConversionCompositions.h, ADR-0154) over this lane's
  // NvrtcConvLane, the same arith-primitive lane this function shares with
  // the other composed casts below. A BOOL operand is relabeled UINT8 first
  // (its own 0/1 storage byte, exactly TritonKernelExprLane.cpp's tokenNarrow
  // FP8 branch): composeToFp8Bits only accepts an FP8_NARROW pair
  // (ConversionRule), and BOOL -> FP8 is FROM_BOOL -- but a BOOL value is
  // always exactly 0 or 1, identical either way.
  if (from == DataType::FLOAT8 || from == DataType::FLOAT8_E5M2 || to == DataType::FLOAT8 ||
      to == DataType::FLOAT8_E5M2) {
    const NvrtcConvLane conv;
    if (to == DataType::BOOL) return sd::kernelspec::composeFp8Truth(conv, x);
    const DataType effectiveFrom = from == DataType::BOOL ? DataType::UINT8 : from;
    if (to == DataType::FLOAT8 || to == DataType::FLOAT8_E5M2)
      return sd::kernelspec::composeToFp8Bits(conv, x, effectiveFrom, to);
    return sd::kernelspec::composeFromFp8Bits(conv, x, from, to);
  }
  int srcBits = 0, toBits = 0;
  bool srcSigned = true, toSigned = true;
  const bool srcInt = nvInteger(from) && nvIntegerComputeType(from, srcBits, srcSigned);
  // A non-integer, non-DOUBLE source as a float expression (exact for every
  // such source).
  const auto asFloat = [&]() -> std::string {
    switch (from) {
      case DataType::HALF: return "sd_half2float(" + x + ")";
      case DataType::BFLOAT16: return "sd_bf162float(" + x + ")";
      case DataType::BOOL: return "(" + x + " ? 1.0f : 0.0f)";
      default: return "(" + x + ")";
    }
  };
  if (to == DataType::BOOL) {
    if (srcInt) return "((" + x + ") != 0)";
    if (from == DataType::DOUBLE) return "((" + x + ") != 0.0)";
    return "(" + asFloat() + " != 0.0f)";
  }
  if (nvInteger(to)) {
    nvIntegerComputeType(to, toBits, toSigned);
    if (srcInt) return "((" + std::string(nvIntTypeName(toBits, toSigned)) + ")(" + x + "))";
    if (from == DataType::DOUBLE) return nvNarrowToInt(true, to, x);
    return nvNarrowToInt(false, to, asFloat());
  }
  if (to == DataType::FLOAT32) return srcInt || from == DataType::DOUBLE ? "((float)(" + x + "))" : asFloat();
  if (to == DataType::DOUBLE) {
    if (from == DataType::BOOL) return "(" + x + " ? 1.0 : 0.0)";
    return srcInt ? "((double)(" + x + "))" : "((double)" + asFloat() + ")";
  }
  // HALF or BFLOAT16 target: the shared INTEGER_TO_FLOAT (an integer
  // source) or FLOAT_NARROW (a DOUBLE source, or any other source exactly
  // widened to FLOAT32 first) composition (ConversionCompositions.h,
  // ADR-0154) performs the DOUBLE -> FLOAT32 round-to-odd pivot, the
  // 32/64-bit-integer -> BFLOAT16 round-to-odd pivot, and the final
  // FLOAT32 -> HALF/BFLOAT16 single rounding (BFLOAT16 via
  // composeFloatToBfloat16Bits' bit sequence, never the hardware
  // cvt.rn.bf16.f32).
  const NvrtcConvLane conv;
  if (srcInt) return sd::kernelspec::composeIntegerToFloat(conv, x, from, to);
  if (from == DataType::DOUBLE) return sd::kernelspec::composeNarrowFloat(conv, x, from, to);
  return sd::kernelspec::composeNarrowFloat(conv, asFloat(), DataType::FLOAT32, to);
}

// A fresh kernel-scope register holding a value of type `held`: declared in
// held's C type and recorded as `held`. An FP8 type has no C type of its own
// (the prelude declares none): its value is the UINT8 code the FP8
// compositions build and read, so the register is that byte and the record
// still names the FP8 type.
inline std::string nvDeclareHeld(NvrtcExprLane& lane, DataType held, const char* prefix) {
  const bool byteCode = held == DataType::FLOAT8 || held == DataType::FLOAT8_E5M2;
  const std::string name = lane.declareRegister(byteCode ? DataType::UINT8 : held, prefix);
  lane.module->valueTypes[name] = held;
  return name;
}

// `text` is `node`'s already-fully-computed value (ADR-0141: the exact same
// operations, order and rounding native/every other lane already computes --
// this only changes how a shared subexpression is *spelled*). When `node`
// has more than one consumer in the graph currently being walked
// (lane.useCount, kept in sync with lane.graph by bindExprGraph) and is not a
// cheap leaf, assign it once in the current scope's statement buffer and
// return the name instead: `__kN = text;` read back as `__kN` evaluates to
// the identical bits `text` itself would have, so every consumer sees the
// exact same value, just spelled as a name instead of a copy of the
// expression. The name is declared at kernel scope (NvrtcKernelModule::decls)
// so it stays usable wherever the region it was assigned in closes, and is
// recorded in the module's valueTypes. `held` is the type the typed plan
// holds `text` in: the register is declared in that type, so the assignment
// converts nothing inlining `text` would not. A value already recorded under
// a type (a loop's carried register) is bound as that type. An admission lane
// (no module) binds nothing.
inline std::string nvLetBind(NvrtcExprLane& lane, const ExprNode& node, const std::string& text, DataType held) {
  if (lane.module == nullptr || lane.letBuffers.empty() || nvIsTrivialLeaf(node.op)) return text;
  const int32_t index = nvNodeIndex(lane, node);
  if (index < 0 || static_cast<size_t>(index) >= lane.useCount.size() ||
      lane.useCount[static_cast<size_t>(index)] <= 1)
    return text;
  const DataType produced = lane.registeredType(text);
  const std::string name = nvDeclareHeld(lane, produced != DataType::UNKNOWN ? produced : held, "__k");
  lane.letBuffers.back() += name + " = " + text + "; ";
  return name;
}

// INPUT normally names a cheap leaf. In composed templates it can instead
// carry a complete expression produced by an earlier ExprGraph. Bind only
// those non-atomic incoming values when this graph reuses the INPUT; retain
// simple identifiers and literals as inline leaves. The test is lexical only:
// it does not parse or rewrite the expression being emitted.
inline bool nvIsSimpleInputValue(const std::string& text) {
  if (text.empty()) return true;
  const auto* first = reinterpret_cast<const unsigned char*>(text.data());
  const bool identifierStart = std::isalpha(first[0]) || first[0] == '_';
  if (identifierStart) {
    for (size_t i = 1; i < text.size(); ++i) {
      const unsigned char c = static_cast<unsigned char>(text[i]);
      if (!std::isalnum(c) && c != '_') return false;
    }
    return true;
  }

  const auto onlyLiteralSuffix = [](const char* suffix) {
    for (; *suffix != '\0'; ++suffix)
      if (*suffix != 'u' && *suffix != 'U' && *suffix != 'l' && *suffix != 'L' && *suffix != 'f' && *suffix != 'F')
        return false;
    return true;
  };
  char* end = nullptr;
  (void)std::strtod(text.c_str(), &end);
  if (end != text.c_str() && onlyLiteralSuffix(end)) return true;
  (void)std::strtoull(text.c_str(), &end, 0);
  return end != text.c_str() && onlyLiteralSuffix(end);
}

// Storage-round conversions can reference their input several times in the
// shared conversion composition (for example, conversion plus canonical-NaN
// checks). Those references are introduced outside the ExprGraph and thus are
// invisible to its per-node use counts. Bind a non-atomic input once in the
// current emission scope. const auto preserves the expression's exact C++
// type and value; admission, inactive-scope, and simple-leaf paths stay inline.
inline std::string nvMaterializeNonAtomicInput(NvrtcExprLane& lane, const std::string& text) {
  if (lane.module == nullptr || !lane.module->open || lane.letBuffers.empty() || nvIsSimpleInputValue(text))
    return text;
  const std::string name = "__k" + std::to_string(lane.module->counter++) + "_";
  lane.letBuffers.back() += "const auto " + name + " = " + text + "; ";
  return name;
}

// Incoming expression values can have different C types depending on their
// source graph and raw-predicate status. A lexical-scope `auto` binding keeps
// that exact type (unlike a compute-type declaration) and therefore preserves
// bool, integer/index width, and floating precision. Keeping the declaration
// in the current let buffer also places loop-carried expressions inside the
// loop scope where their names are valid.
inline std::string nvLetBindInput(NvrtcExprLane& lane, const ExprNode& node, const std::string& text) {
  if (lane.module == nullptr || lane.letBuffers.empty()) return text;
  const int32_t index = nvNodeIndex(lane, node);
  if (index < 0 || static_cast<size_t>(index) >= lane.useCount.size() ||
      lane.useCount[static_cast<size_t>(index)] <= 1)
    return text;
  return nvMaterializeNonAtomicInput(lane, text);
}

// ExprOp::BOUNDED_LOOP: the shared bounded/data-dependent loop construct
// IGAMMA/IGAMMAC compose into (KernelExpr.h's ExprOp::BOUNDED_LOOP doc
// comment; KernelExprMath.cpp's composeIgammaSeries/
// composeIgammaContinuedFraction) and the vision-embedding merge's prefix
// count (VisionEmbeddingMergeStageHooks.h). CUDA C has no loop expression
// (NVRTC rejects GNU statement-expressions), so the loop is emitted as
// statements into the open kernel, the way CpuKernelExprLane.cpp's/
// VulkanOpLowerings.cpp's kexprBoundedLoop opens a real mlir::scf::WhileOp:
//
//   <carried_i> = <initial_i>;                kernel-scope register per slot
//   for (long long <round> = 0; <round> < cap; ++<round>) {
//     <the body's statements: loads, typed temps, let-bound assignments>
//     <next_i> = <step value i>;              every next value, from the
//     <more> = (<continue flag>) != 0;        pre-commit carried registers
//     <carried_i> = <next_i>;                 commit
//     if (!<more>) break;
//   }
//
// args.loopStep is called exactly once (ExprStatementArgs's own doc comment),
// after the `for` line is emitted, so every statement the body's walk emits
// -- an INPUT_GATHER's coordinate and load, a select's typed temp, a shared
// node's let-bound assignment -- lands inside the braces, where the carried
// registers it reads are current, and runs once per iteration. It returns
// K+1 values: the K next-carried values, then the trailing continue flag, all
// written in terms of the carried registers' names. Every next value is
// snapshotted before the first commit, so a step that returns another carried
// slot (a swap) stays correct, and the continue flag is read from the same
// pre-commit state. The loop's outputs are the carried register names
// themselves: a consumer reads them after the loop's closing brace, and the
// loop is emitted once however many consumers read it.
//
// A carried register has the C type its initial value holds: the type recorded
// for it (NvrtcExprLane::registeredType), else the type the typed plan holds
// the initial value in (ExprStatementArgs::heldTypeOf: the plan types every
// carried slot by its initial value), so an integral row carries integers at
// their own width. An initial value with neither THROWs naming it. A
// float-scoped loop (igamma computes in DOUBLE under any storage) holds its
// state in its scope's type, because narrowing state on every back-edge
// changes convergence: its initial value is converted into the scope
// (nvCastStorage, defined above), and one that is wider than the scope
// THROWs. A step value recorded in a type other than its slot's THROWs, except
// a float no wider than a float slot, which the register holds exactly.
// Register names come from the module-wide counter, so nested loops never
// shadow one another.
//
// The `for` condition gates whether an iteration's body runs at all, matching
// native's `for (i = 0; i < cap; i++) { ...; if (!stillOpen) break; }`: within
// cap an iteration computes and commits one more update from the pre-update
// carried values before the continue flag is checked; once the cap is reached
// the next iteration's body never runs, leaving the carried registers at
// their last committed values.
//
// KernelExprEmitter.h's emitNode() calls this Statement directly for
// BOUNDED_LOOP (bypassing nvNodePolicy, which would rescope a *copy* of
// `lane` -- invisible to args.loopStep's recursive emitExpr walk, which closes
// over this same `lane` reference). The node's own annotated precision is
// forced directly on `lane` itself for the loopStep call and restored after:
// every leaf/arithmetic node the walk reaches carries no computeType of its
// own, so it inherits whatever lane.floatCompute holds, as nvNodePolicy would
// have scoped an ordinary node.
inline std::string nvBoundedLoop(NvrtcExprLane& lane, const Args& args) {
  if (lane.module == nullptr || !lane.module->open)
    THROW_EXCEPTION("NvrtcExprLane: BOUNDED_LOOP outside an open kernel; the loop is emitted as statements");
  const std::vector<std::string>& initial = *args.loopInitial;
  const size_t k = initial.size();
  const int32_t loopIndex = nvNodeIndex(lane, args.node);
  if (loopIndex < 0)
    THROW_EXCEPTION("NvrtcExprLane: BOUNDED_LOOP is not a node of the graph bound to the lane");
  const ExprLoopBody& loopDef = lane.graph->loopBody(loopIndex);
  if (loopDef.initialValues.size() != k)
    THROW_EXCEPTION(("NvrtcExprLane: BOUNDED_LOOP carries " + std::to_string(loopDef.initialValues.size()) +
                     " slots but was handed " + std::to_string(k) + " initial values")
                        .c_str());

  // admitNvrtcNodePolicy declines a loop node scoped to an integer type: the carried registers below are
  // typed by a float scope or by the walk's own compute type, never by a node's integer scope.
  if (nvIntegralScope(args.node.computeType))
    THROW_EXCEPTION(("NvrtcExprLane: a BOUNDED_LOOP scoped to " + DataTypeUtils::asString(args.node.computeType) +
                     " reached emission, but the loop's carried registers are typed by a float scope or the walk's "
                     "own compute type")
                        .c_str());
  const DataType savedFloatCompute = lane.floatCompute;
  const bool floatScope = args.node.computeType != DataType::UNKNOWN;
  if (floatScope) lane.floatCompute = nvScopeFloat(args.node.computeType);
  const DataType scopeType = lane.floatCompute;

  std::vector<DataType> types(k);
  std::vector<std::string> start(initial);
  std::vector<std::string> carried(k);
  for (size_t i = 0; i < k; ++i) {
    const DataType recorded = lane.registeredType(initial[i]);
    const DataType held = recorded != DataType::UNKNOWN ? recorded : args.heldTypeOf(loopDef.initialValues[i]);
    if (held == DataType::UNKNOWN)
      THROW_EXCEPTION(("NvrtcExprLane: BOUNDED_LOOP slot " + std::to_string(i) + " starts from " + initial[i] +
                       ", a value with no recorded type and no type in the typed plan")
                          .c_str());
    // A truth-valued slot (the typed plan types a slot by its initial value, KernelExprTyping.cpp
    // loopBodyTypeBinding; the body declares it loopCarried(slot, /*isBoolean=*/true)) stays BOOL under a
    // float scope: the scope fixes the precision of the numeric state, and a truth value has none to lose.
    const bool truthSlot = held == DataType::BOOL;
    if (floatScope && !truthSlot && held != scopeType) {
      if (sd::kernelspec::elementTypeInfo(held).valueBits > sd::kernelspec::elementTypeInfo(scopeType).valueBits)
        THROW_EXCEPTION(("NvrtcExprLane: BOUNDED_LOOP slot " + std::to_string(i) + " starts from " + initial[i] +
                         ", a " + DataTypeUtils::asString(held) + ", but the loop's scope computes in " +
                         DataTypeUtils::asString(scopeType))
                            .c_str());
      std::string reason;
      start[i] = nvCastStorage(initial[i], held, scopeType, reason);
      if (!reason.empty())
        THROW_EXCEPTION(("NvrtcExprLane: BOUNDED_LOOP slot " + std::to_string(i) + " starts from " + initial[i] +
                         ", a " + DataTypeUtils::asString(held) + ", which has no conversion into the loop's scope " +
                         DataTypeUtils::asString(scopeType) + ": " + reason)
                            .c_str());
    }
    types[i] = floatScope && !truthSlot ? scopeType : held;
    carried[i] = lane.declareRegister(types[i], "__bl");
  }
  for (size_t i = 0; i < k; ++i) lane.statement(carried[i] + " = " + start[i] + ";");

  const std::string round = "__bi" + std::to_string(lane.module->counter++) + "_";
  lane.statement("for (long long " + round + " = 0; " + round + " < " + std::to_string(args.loopCap) + "LL; ++" +
                 round + ") {");
  ++lane.module->depth;
  // K next-carried values, then the trailing continue flag.
  const std::vector<std::string> next = args.loopStep(carried);
  if (next.size() != k + 1)
    THROW_EXCEPTION(("NvrtcExprLane: BOUNDED_LOOP body yields " + std::to_string(next.size()) + " values for " +
                     std::to_string(k) + " carried slots; it must yield the next value of each, then the continue "
                     "flag")
                        .c_str());
  std::vector<std::string> committed(k);
  for (size_t i = 0; i < k; ++i) {
    const DataType produced = lane.registeredType(next[i]);
    // A float step value no wider than its float carried register is assigned exactly: the
    // register keeps the loop's precision, so only a narrowing assignment changes the state.
    const sd::kernelspec::ElementTypeInfo& from = sd::kernelspec::elementTypeInfo(produced);
    const sd::kernelspec::ElementTypeInfo& to = sd::kernelspec::elementTypeInfo(types[i]);
    const bool exact = from.isFloat() && to.isFloat() && from.valueBits <= to.valueBits;
    if (produced != DataType::UNKNOWN && produced != types[i] && !exact)
      THROW_EXCEPTION(("NvrtcExprLane: BOUNDED_LOOP step value " + std::to_string(i) + " is " + next[i] + ", a " +
                       DataTypeUtils::asString(produced) + ", but its carried register is a " +
                       DataTypeUtils::asString(types[i]))
                          .c_str());
    committed[i] = lane.bindValue(types[i], next[i], "__bn");
  }
  const std::string more = lane.bindValue(DataType::BOOL, "((" + next[k] + ") != 0)", "__bm");
  for (size_t i = 0; i < k; ++i) lane.statement(carried[i] + " = " + committed[i] + ";");
  lane.statement("if (!" + more + ") break;");
  // Closes the body's region: any assignment still pending is emitted inside
  // the braces, as positions() does.
  lane.statement("");
  --lane.module->depth;
  lane.statement("}");

  args.loopOutputs->assign(k, std::string());
  for (size_t slot = 0; slot < k; ++slot) (*args.loopOutputs)[slot] = carried[slot];
  lane.floatCompute = savedFloatCompute;
  return std::string();
}

// ── table ────────────────────────────────────────────────────────────────

using NvrtcExprTable = ExprLaneTable<NvrtcExprLane>;

inline kernelspec::RouteVerdict admitNvrtcNodePolicy(const NvrtcExprLane& lane, const ExprNode& node,
                                                     NvrtcExprTable::Admission original) {
  NvrtcExprLane scoped = lane;
  // A node's computeType is a floating precision scope, and it is meaningful
  // inside an INTEGRAL walk too (MlxKernelExprLane.cpp's MlxComputeScope,
  // TritonKernelExprLane.cpp's/PtxKernelExprLane.h's own admit*NodePolicy):
  // native's generic platformmath.h p_pow<T>/p_atan2<T>/p_exp<T>/... computes
  // POW/ATAN2/EXP/LOG/... in float32/64 regardless of T
  // (exprIntegralComposition, KernelExprMath.cpp), so a scoped node under an
  // integral lane admits as a floating one here -- never rejected -- and
  // nvNodePolicy below rescopes identically (ADR-0141 "admission ==
  // build"). The generated CUDA C scopes a node in float, double or an integer type
  // (an INTEGRAL scope inside any walk, nvIntegralScope); any other scope type is declined.
  if (node.computeType != DataType::UNKNOWN && !nvScopeSupported(node.computeType))
    return "the generated CUDA C scopes a node in float, double or an integer type, not " +
           DataTypeUtils::asString(node.computeType);
  if (nvIntegralScope(node.computeType)) {
    // nvBoundedLoop types its carried registers by a float scope or the walk's own compute type; an
    // integer node scope has no loop emission, so it is declined here rather than thrown at emission.
    if (node.op == ExprOp::BOUNDED_LOOP)
      return "the generated CUDA C opens a bounded loop in a float scope or the walk's own compute type, not in a "
             "node scoped to " +
             DataTypeUtils::asString(node.computeType);
    nvScopeIntegral(scoped, node.computeType);
    return original ? original(scoped, node) : kernelspec::RouteVerdict();
  }
  if (lane.integral && node.computeType != DataType::UNKNOWN) scoped.integral = false;
  scoped.walkFloatCompute = lane.floatCompute;
  if (node.computeType != DataType::UNKNOWN) scoped.floatCompute = nvScopeFloat(node.computeType);
  return original ? original(scoped, node) : kernelspec::RouteVerdict();
}

// Operand `slot` of `args.node`, the child node `child`, in the type the typed plan reads it in
// (ExprStatementArgs::heldTypeOf and operandTypeOf): converted through nvCastStorage exactly where
// the type the child holds differs from it. No node is exempted by its op: a raw predicate (read in
// its storage type), a position (INT64), a BITCAST operand (read in its own type), an unscoped
// node of an INTEGRAL walk, a SELECT's arms, a comparison's operands and a shift's count and value
// are read in the one type the plan states, so they convert only when they hold another. A type the
// plan states none for is left as it is.
inline std::string nvPlannedOperand(const Args& args, const std::string* value, int32_t child, int slot) {
  if (value == nullptr) return std::string();
  const DataType from = args.heldTypeOf(child);
  const DataType to = args.operandTypeOf(slot);
  if (from == DataType::UNKNOWN || to == DataType::UNKNOWN || from == to) return *value;
  std::string reason;
  const std::string converted = nvCastStorage(*value, from, to, reason);
  if (!reason.empty())
    THROW_EXCEPTION(("NvrtcExprLane: " + std::string(kernelspec::exprOpName(args.node.op)) + " operand " +
                     std::to_string(slot) + " is " + DataTypeUtils::asString(from) + " but is read as " +
                     DataTypeUtils::asString(to) + ": " + reason)
                        .c_str());
  return converted;
}

// `text`, the value `args.node`'s statement returned, as the typed plan holds it: recorded in the
// module's valueTypes as args.held under the text a consumer reads it by (a register's name or the
// expression itself) and let-bound in held's C type when more than one consumer reads it. The
// record is made only where no statement or load recorded one: a value a producer typed itself
// (a load of HALF storage, a loop's carried register) keeps that type, and the emitter's
// cross-check (exprValueType) reports it when the plan holds the node in another. An INPUT that
// carries a complete expression produced by an earlier ExprGraph binds through nvLetBindInput. An
// admission lane (no module) records nothing.
inline std::string nvHeld(NvrtcExprLane& lane, const Args& args, const std::string& text) {
  if (lane.module == nullptr) return text;
  if (args.held == DataType::UNKNOWN)
    THROW_EXCEPTION(("NvrtcExprLane: " + std::string(kernelspec::exprOpName(args.node.op)) +
                     " reached emission with no type in the typed plan")
                        .c_str());
  const bool sharedInput = args.node.op == ExprOp::INPUT && !nvIsSimpleInputValue(text);
  const std::string value =
      sharedInput ? nvLetBindInput(lane, args.node, text) : nvLetBind(lane, args.node, text, args.held);
  lane.module->valueTypes.emplace(value, args.held);
  return value;
}

inline std::string nvNodePolicy(NvrtcExprLane& lane, const Args& args, NvrtcExprTable::Statement original) {
  // A gather leaves its statement in its operand's stored C type and the walk
  // converts it (KernelExprEmitter.h's ExprGatherSources): a conversion or a
  // typed binding here would convert it a second time (and sd_half /
  // sd_bf16 have no float conversion at all). A shared load binds once, in
  // that stored type.
  if (args.node.op == ExprOp::INPUT_GATHER) return nvLetBindInput(lane, args.node, original(lane, args));
  // A scoped node under an INTEGRAL lane promotes into this scope's
  // float type below instead of running unscoped (admitNvrtcNodePolicy
  // above, same contract): native's generic primitive runs the whole
  // statement in float32/64, so this one node reads its operands in the
  // scope's type, as the typed plan states, and every other INTEGRAL node
  // (no scope) runs on this lane. An integer scope runs its node integral at
  // that type's width inside any walk (a float walk's INT32 BIT_AND / OR / XOR
  // over float storage, composeFloatBitwiseOperands): the operands the plan
  // reads in that type were converted into it above, and the node's result
  // is held in it (nvHeld) for the CONVERT the walk built out of the scope.
  if (args.node.computeType != DataType::UNKNOWN && !nvScopeSupported(args.node.computeType))
    THROW_EXCEPTION(("NvrtcKernelExprLane: a node scoped to " + DataTypeUtils::asString(args.node.computeType) +
                     " reached emission, but the generated CUDA C scopes a node in float, double or an integer type")
                        .c_str());
  const bool integralScope = nvIntegralScope(args.node.computeType);
  const bool promoteToFloatScope = lane.integral && args.node.computeType != DataType::UNKNOWN && !integralScope;
  // Copy the args whole and replace only a/b/c: a brace rebuild would drop
  // the raw-truthiness and loop fields the wrapped statement reads.
  const std::string a = nvPlannedOperand(args, args.a, args.node.a, 0);
  const std::string b = nvPlannedOperand(args, args.b, args.node.b, 1);
  const std::string c = nvPlannedOperand(args, args.c, args.node.c, 2);
  Args typed = args;
  typed.a = args.a ? &a : nullptr;
  typed.b = args.b ? &b : nullptr;
  typed.c = args.c ? &c : nullptr;
  // Shared integer DAG nodes need the same let-binding as floating nodes.
  // Without it, random-generation graphs duplicate each reused intermediate's
  // full expression text. The register keeps the node's own integer width and
  // signedness (args.held), not f32.
  if (lane.integral && !promoteToFloatScope && !integralScope) return nvHeld(lane, args, original(lane, typed));
  NvrtcExprLane scoped = lane;
  if (integralScope) {
    nvScopeIntegral(scoped, args.node.computeType);
  } else {
    if (promoteToFloatScope) scoped.integral = false;
    scoped.walkFloatCompute = lane.floatCompute;
    if (args.node.computeType != DataType::UNKNOWN) scoped.floatCompute = nvScopeFloat(args.node.computeType);
  }
  // STORAGE_ROUND's shared conversion composition may reference its input
  // multiple times outside this ExprGraph's use counts. Materialize that input
  // on the original lane, not `scoped`: only the original lane's let buffer is
  // spliced into emitted source. `a` has already been converted to the type the
  // plan reads it in; const auto in the helper preserves it.
  std::string storageRoundInput;
  if (args.node.op == ExprOp::STORAGE_ROUND && !lane.integral && !integralScope &&
      sd::kernelspec::elementTypeInfo(lane.storage).storageBits <
          sd::kernelspec::elementTypeInfo(scoped.floatCompute).storageBits &&
      args.a != nullptr) {
    storageRoundInput = nvMaterializeNonAtomicInput(lane, a);
    typed.a = &storageRoundInput;
  }
  // The function-boundary family's own float-scoped node (this statement's
  // `result`) feeds an explicit CONVERT(storage) node the walk built in-graph
  // (composeIntegralFloatReturn, KernelExprMath.cpp), which this lane's
  // nvConvertStatement narrows through nvCastStorage's SATURATING_FLOAT_TO_INT
  // rule: narrowing here too would narrow the same value twice, and with the
  // wrong (non-saturating) rule.
  std::string result = original(scoped, typed);
  // An INPUT the caller bound in its own type, covered by a computeType scope: the plan holds it in
  // the scope's type, and a leaf has no operand the plan converts, so it converts here from the
  // type recorded for the bound value (the walk's compute type, which the plan assumes of an INPUT
  // the caller declared no type for, when no producer recorded one). A raw predicate carries no
  // scope: it stays in its storage type.
  if (args.node.op == ExprOp::INPUT && args.node.computeType != DataType::UNKNOWN && args.held != DataType::UNKNOWN &&
      lane.module != nullptr) {
    const DataType recorded = lane.registeredType(result);
    const DataType bound = recorded != DataType::UNKNOWN ? recorded : lane.boundCompute();
    std::string reason;
    result = nvCastStorage(result, bound, args.held, reason);
    if (!reason.empty())
      THROW_EXCEPTION(("NvrtcExprLane: INPUT " + std::to_string(args.node.index) + " is " +
                       DataTypeUtils::asString(bound) + " but its scope holds it as " +
                       DataTypeUtils::asString(args.held) + ": " + reason)
                          .c_str());
  }
  return nvHeld(lane, args, result);
}

inline const ExprLaneTable<NvrtcExprLane>& nvrtcExprTable() {
  static const ExprLaneTable<NvrtcExprLane> table = [] {
    ExprLaneTable<NvrtcExprLane> lane;
    lane.nodePolicy(nvNodePolicy, admitNvrtcNodePolicy, true);
    lane.map(ExprOp::INPUT, nvInput)
        .map(ExprOp::SCALAR_PARAM, nvConstant)
        .map(ExprOp::CONST_F, nvConstant)
        .map(ExprOp::NEG, nvNeg)
        .map(ExprOp::ABS, nvAbs)
        .map(ExprOp::STORAGE_ROUND, nvStorageRound)
        .map(ExprOp::NOT, nvNot)
        .map(ExprOp::MUL, nvMul)
        .map(ExprOp::DIV, nvDiv)
        .map(ExprOp::SQRT, nvSqrt)
        // MIN/MAX are native's sd_min/sd_max ternaries (composeMinTernary/
        // composeMaxTernary) over nvCompare and nvSelect.
        .compose(ExprOp::MIN)
        .compose(ExprOp::MAX)
        .map(ExprOp::AND, nvLogical)
        .map(ExprOp::OR, nvLogical)
        .map(ExprOp::SELECT, nvSelect)
        .map(ExprOp::FMA, nvFma)
        .map(ExprOp::ADD, nvSum, admitNvrtcSum)
        .map(ExprOp::SUB, nvSum, admitNvrtcSum)
        .map(ExprOp::BIT_AND, nvBitwise)
        .map(ExprOp::BIT_OR, nvBitwise)
        .map(ExprOp::BIT_XOR, nvBitwise)
        .map(ExprOp::BIT_NOT, nvBitNot)
        .map(ExprOp::SHL, nvShift)
        .map(ExprOp::SHR, nvShift)
        // MUL_HI is never hand-emitted: it composes from BIT_AND/SHR/MUL/ADD
        // (all mapped above) via the shared width-generic composeMulHi
        // (KernelExprMath.cpp), the same composition CPU/Vulkan's lanes use
        // for the identical op, guaranteeing cross-lane bit-exactness by
        // construction instead of two independently hand-written
        // intrinsic sequences.
        .compose(ExprOp::MUL_HI)
        .map(ExprOp::POSITION_WORD, nvPositionWord)
        .map(ExprOp::OUTPUT_COORD, nvOutputCoord)
        .map(ExprOp::OUTPUT_EXTENT, nvOutputExtent)
        .map(ExprOp::SCALAR_INTEGRAL, nvScalarIntegral)
        .map(ExprOp::REDUCE_POSITION, nvReduceOrdinal)
        .map(ExprOp::INPUT_GATHER, nvInputGather);
    for (int ordinal = 0; ordinal < sd::kernelspec::kExprOpCount; ++ordinal) {
      const auto op = static_cast<ExprOp>(ordinal);
      if (sd::kernelspec::exprMathFunction(op)) lane.map(op, nvLibm);
    }
    for (ExprOp op : {ExprOp::CMP_LT, ExprOp::CMP_LE, ExprOp::CMP_GT, ExprOp::CMP_GE, ExprOp::CMP_EQ, ExprOp::CMP_NE})
      lane.map(op, nvCompare);
    // LGAMMA/DIGAMMA/POLYGAMMA: no native NVRTC device intrinsic exists for
    // any of the three (unlike tgamma/lgamma, digamma and polygamma are not
    // CUDA math-API primitives, and native deliberately does not call
    // CUDA's own lgamma anyway -- see KernelExprMath.cpp's composeLgamma
    // doc), so they expand via the shared composeLgamma/composeDigamma/
    // composePolygamma (KernelExprMath.cpp), the same port of
    // templatemath.h/gammaMathFunc.h every other composing lane uses.
    lane.compose(ExprOp::LGAMMA).compose(ExprOp::DIGAMMA).compose(ExprOp::POLYGAMMA);
    // EXP_SCALED: not covered by the generic exprMathFunction/nvLibm loop
    // above (no device intrinsic computes exp(x)*2^scale in one call), so
    // this composes explicitly. composeExpScaled (KernelExprMath.cpp)
    // expands through expCore, which reaches RINT (mapped via nvLibm above),
    // FLOOR (also nvLibm), SELECT, CMP_LT and ADD/SUB/MUL/DIV/NEG -- every
    // one mapped directly, never supplied, so this composes cleanly the
    // same way MIN/MAX/MUL_HI/LGAMMA/DIGAMMA/POLYGAMMA/IGAMMA/IGAMMAC already
    // do.
    lane.compose(ExprOp::EXP_SCALED);
    // FAST_EXP composes its width split centrally; only the __expf primitive
    // (no libm name, so outside the nvLibm loop above) is mapped.
    lane.compose(ExprOp::FAST_EXP);
    lane.map(ExprOp::FAST_EXP_APPROX, nvFastExpApprox);
    // BOUNDED_LOOP/IGAMMA/IGAMMAC: sd_igamma/sd_igammac
    // are genuinely data-dependent convergence loops (igamma_detail::series/
    // continuedFraction, templatemath.h) with no fixed iteration count, so
    // composeIgamma/composeIgammac build them from the shared
    // ExprOp::BOUNDED_LOOP construct (KernelExpr.h) instead of a fixed
    // unroll. BOUNDED_LOOP opens generically through nvBoundedLoop above (a
    // real `for` loop emitted as statements over typed kernel-scope carried
    // registers) rather than needing one equation's own hand-written loop --
    // the same generic-construct approach VulkanOpLowerings.cpp's
    // kexprBoundedLoop and CpuKernelExprLane.cpp's kexprBoundedLoop take.
    lane.map(ExprOp::BOUNDED_LOOP, nvBoundedLoop);
    lane.compose(ExprOp::IGAMMA).compose(ExprOp::IGAMMAC);
    // TRUTH (ADR-0154 central update): mapped, not composed -- composing to
    // the shared ne(x, 0) would hand a raw predicate operand to CMP_NE,
    // which validateSignature now forbids (a raw operand may reach only
    // TRUTH). nvTruthStatement reads rawTruthinessOf itself instead.
    lane.map(ExprOp::TRUTH, nvTruthStatement);
    lane.map(ExprOp::CONVERT, nvConvertStatement);
    lane.map(ExprOp::BITCAST, nvBitcast);
    // FMA (primitive-dtype-domains.md step 1): nvFma above always
    // text-emits __fma_rn/__fmaf_rn, CUDA's float/double-only fused
    // multiply-add device intrinsics. No INTEGER/BOOL dtype-domain reject is
    // declared for it: ExprOp::FMA's own integral composition
    // (exprIntegralComposition, KernelExprMath.cpp) expands an
    // integral-context FMA into its mul+add primitives before any walk
    // reaches a statement call, independent of this lane's float-only nvFma
    // mapping, so this lane keeps its native map and still composes
    // correctly for integer/bool.
    // The dtype domain this table admits (LaneDtypeDomain.h): float and integer arithmetic NATIVE, an integer-only
    // op no float node, and HALF / BFLOAT16 and the FP8 byte codes carried as storage only (bindTypes).
    sd::kernelspec::LaneDtypeDomainReasons domain;
    domain.integerOnlyAtFloat =
        "an integer-only op has no float form: a float walk reads its operands in an integer scope "
        "(composeFloatBitwiseOperands) and runs the node there as CUDA C integer arithmetic";
    domain.narrowFloatCarried =
        "the generated CUDA C loads, selects and stores HALF / BFLOAT16 as the sd_half / sd_bf16 storage struct and "
        "never computes in it: arithmetic over it is widened to float centrally";
    domain.fp8Carried =
        "the generated CUDA C loads, selects and stores FLOAT8 / FLOAT8_E5M2 as the sd_fp8e4m3 / sd_fp8e5m2 byte-code "
        "struct and never computes in it: arithmetic over it is widened to float centrally";
    sd::kernelspec::declareCarriedStorageDtypeDomain(lane, domain);
    lane.seal(sd::kernelspec::kEngineNvrtc);
    return lane;
  }();
  return table;
}

// The storage-type declarations this lane's primitives need, plus the project's
// log10 / log2 leaf definitions (ADR-0196), emitted once per generated module
// (mirroring the deleted NvrtcEagerMath prelude's call site).
// No op math lives here: every value comes from the shared KernelSpec body
// and this table, not from a hand-written per-op prelude.
inline const char* prelude() {
  static const std::string text = [] {
    return
      // Fixed-width integer names for nvIntTypeName/nvCudaTypeName. NVRTC has
      // no default include path, so <cstdint> is not reachable and nothing
      // predefines these; the widths below are the CUDA device data model's.
      "typedef signed char int8_t;\n"
      "typedef unsigned char uint8_t;\n"
      "typedef short int16_t;\n"
      "typedef unsigned short uint16_t;\n"
      "typedef int int32_t;\n"
      "typedef unsigned int uint32_t;\n"
      "typedef long long int64_t;\n"
      "typedef unsigned long long uint64_t;\n"
      // Self-contained HALF/BFLOAT16 storage types and conversions. NVRTC
      // 12.9 has no built-in cuda_fp16.h/cuda_bf16.h (nvrtcCreateProgram has
      // no default include path), and pointing NVRTC at the toolkit's copies
      // via --include-path is a deployment landmine: the JavaCPP CUDA
      // redistribution does not reliably ship them on a deployed machine. A
      // plain FLOAT32 kernel must not depend on either header, so this lane
      // supplies its own. sd_half/sd_bf16 are bit-identical in layout to
      // __half/__nv_bfloat16 (both a single 16-bit field, 2-byte aligned),
      // so a kernel parameter or load/store typed this way reads and writes
      // exactly the same bits a real __half/__nv_bfloat16 buffer would.
      // sd_half2float/sd_float2half_rn are the same raw instructions
      // cuda_fp16.hpp's own __half2float/__float2half_rn compile to
      // (asm cvt.f32.f16 / cvt.rn.f16.f32), so the conversion is bit-exact
      // with the hardware CUDA C would use natively. sd_bf162float's
      // zero-extend-and-shift widen is kept byte-for-byte identical to
      // PtxKernelExprLane.h's ptxWiden BFLOAT16 case. The narrowing
      // FLOAT32 -> BFLOAT16 direction (round to nearest even, every NaN
      // forced to the canonical 0x7FC0 pattern, never the hardware
      // cvt.rn.bf16.f32 instruction -- its NaN output bit pattern is not
      // verified to match that canonical pattern for every NaN input
      // regardless of sign/payload) is no longer a device function here:
      // NvrtcConvLane::convert() (ADR-0154's ConversionCompositions.h
      // adapter, above) generates the identical bit sequence as inline
      // expression text at each call site instead, so the algorithm has
      // one definition shared with every other lane rather than a second
      // copy baked into this prelude.
      "struct __align__(2) sd_half { unsigned short x; };\n"
      "struct __align__(2) sd_bf16 { unsigned short x; };\n"
      "__device__ __forceinline__ float sd_half2float(sd_half h) {\n"
      "  float f;\n"
      "  asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f) : \"h\"(h.x));\n"
      "  return f;\n"
      "}\n"
      "__device__ __forceinline__ sd_half sd_float2half_rn(float f) {\n"
      "  sd_half h;\n"
      "  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h.x) : \"f\"(f));\n"
      "  return h;\n"
      "}\n"
      "__device__ __forceinline__ float sd_bf162float(sd_bf16 b) {\n"
      "  const unsigned bits = ((unsigned)b.x) << 16;\n"
      "  return " + nvUintAsFloat("bits") + ";\n"
      "}\n"
      // Self-contained FP8 storage types. The FP8 arithmetic itself is never
      // spelled here: ADR-0154's ConversionCompositions adapter generates the
      // encode/decode bit sequences as inline expression text (composeToFp8Bits
      // / composeFromFp8Bits over the raw byte, the same bytes native's
      // float8_e4m3/float8_e5m2 storage holds). These structs only give a
      // kernel argument pointer and load/store a well-aligned one-byte type so
      // the C text compiles; __align__(1) matches the one-byte layout exactly.
      // Tensor temporaries use the storage type; conversion compositions pass
      // raw codes. Assignment and conversion transfer the code without rounding.
      "struct __align__(1) sd_fp8e4m3 {\n"
      "  unsigned char x;\n"
      "  __device__ __forceinline__ sd_fp8e4m3& operator=(unsigned char c) { x = c; return *this; }\n"
      "  __device__ __forceinline__ operator unsigned char() const { return x; }\n"
      "};\n"
      "struct __align__(1) sd_fp8e5m2 {\n"
      "  unsigned char x;\n"
      "  __device__ __forceinline__ sd_fp8e5m2& operator=(unsigned char c) { x = c; return *this; }\n"
      "  __device__ __forceinline__ operator unsigned char() const { return x; }\n"
      "};\n"
      // ADR-0196: the project's log10 / log2 leaves (sd_log10f / sd_log10 / sd_log2f / sd_log2, the symbols
      // ExprMathFunction names), generated from composeLogarithmInBase<W> -- the op sequence native's device leaf
      // runs, every float op an explicit _rn intrinsic. Not op math written here: CudaLeafSource.cpp prints the
      // shared composition. The PTX libm module compiles this prelude too, so its wrappers reach the same text.
      + cudaLogarithmLeafDefinitions();
  }();
  return text.c_str();
}

// ── tensor tokens ───────────────────────────────────────────────────────────
//
// The kernel presents positions: each invocation holds one element of the
// program's index space (the lane's MAP position). READ / TAKE load that
// element through the stream loader the dispatcher bound (bindStream), which
// reaches the lane's one loadTensor. These scalar conversion/addressing
// leaves are lifted by JitSimtLane into the block tensor vocabulary below.

// The CUDA C type every storage dtype loads, stores and declares values as;
// nullptr for a dtype this lane holds no C type for. HALF/BFLOAT16 use this
// lane's own self-contained sd_half/sd_bf16 storage structs (prelude()), not
// CUDA's __half/__nv_bfloat16: NVRTC 12.9 has no built-in cuda_fp16.h /
// cuda_bf16.h (nvrtcCreateProgram has no default include path), and pointing
// NVRTC at the toolkit's copies via --include-path is a deployment landmine.
// sd_half/sd_bf16 are bit-identical in layout to __half/__nv_bfloat16 (a
// single 16-bit field, 2-byte aligned). The fixed-width integer names are
// the prelude's typedefs.
// ADR-0154: this value spelling is now the one shared
// kernelspec::cudaCElementSpelling (ElementTypeTable.h), entry-for-entry
// identical to the former hand-written switch here (FLOAT32 "float", DOUBLE
// "double", HALF "sd_half", BFLOAT16 "sd_bf16", BOOL "bool", the eight
// fixed-width integer names). That function returns "" for an unmapped
// type where this lane's callers test for nullptr (nvCudaTypeName's own
// `== nullptr` checks below), so this wrapper keeps the nullptr contract.
inline const char* nvCudaTypeName(DataType dt) {
  const char* spelling = kernelspec::cudaCElementSpelling(dt);
  return *spelling ? spelling : nullptr;
}

// A storage type this lane carries as a stored value without computing in it (bindTypes' storage-only
// binding): the narrow floats it loads, selects and stores as the sd_half / sd_bf16 storage struct or the
// sd_fp8e4m3 / sd_fp8e5m2 byte-code struct (elementTypeInfo(type).isNarrowFloat(): HALF, BFLOAT16, FLOAT8,
// FLOAT8_E5M2).
inline bool nvCarriedStorage(DataType dt) {
  return sd::kernelspec::elementTypeInfo(dt).isNarrowFloat() && nvCudaTypeName(dt) != nullptr;
}

// The C type a kernel argument's pointer addresses: a BOOL buffer is read and
// written as its bytes (native stores 0 / 1; any nonzero byte is true).
// ADR-0154: the BOOL-as-uint8_t override this function hand-rolled is
// exactly kernelspec::cudaCStorageSpelling's own BOOL rule, so this wrapper
// reads that shared function instead of re-deriving it over nvCudaTypeName.
inline const char* nvArgumentTypeName(DataType dt) {
  const char* spelling = kernelspec::cudaCStorageSpelling(dt);
  return *spelling ? spelling : nullptr;
}

// bound + Σ_d ((position / divisor_d) % extent_d) · scale_d: the position
// kernelspec::kernelExprPosition decomposes `position` (a flat C-order index
// of `shape`) into for `scales`, as int64 CUDA C text. atIndex (scales
// already equal the space's own dense C-order strides) skips the
// decomposition: the position itself, plus bound, is the answer.
inline std::string nvFoldGatherOffset(const std::string& position, const std::vector<LongType>& shape,
                                       const std::vector<LongType>& scales, LongType bound) {
  const sd::kernelspec::KernelExprPosition decomposed = sd::kernelspec::kernelExprPosition(shape, scales);
  if (decomposed.atIndex) {
    if (bound == 0) return position;
    return "(" + position + " + " + std::to_string(bound) + "LL)";
  }
  std::string text = std::to_string(bound) + "LL";
  for (const sd::kernelspec::KernelExprPositionTerm& term : decomposed.terms) {
    text += " + (((" + position + " / " + std::to_string(term.divisor) + "LL) % " + std::to_string(term.extent) +
            "LL) * " + std::to_string(term.scale) + "LL)";
  }
  return "(" + text + ")";
}

// READ: the element at the MAP position's coordinate c over `shape`, which is
// the stream's element at flat index Σ_d c_d · scales[d] of its `order`
// linearization (TensorOp::READ), loaded through the bound stream loader.
inline std::vector<std::string> nvRead(NvrtcExprLane& lane, const TensorArgs& args) {
  const std::string flat = nvFoldGatherOffset(lane.mapPosition(), args.shape, args.scales, 0);
  return {lane.loadStream(args.stream, flat, args.order, args.type)};
}

// Any JIT-supported storage (FLOAT32, DOUBLE, HALF, BFLOAT16, BOOL) into the
// compute type (float, or double for the rare DOUBLE-compute signatures such
// as floordiv): sd_half2float/sd_bf162float (nvrtc_lane::prelude(), this
// lane's own self-contained replacement for cuda_fp16.h/cuda_bf16.h, which
// NVRTC has no built-in copy of) do the exact widening CUDA C's own
// __half2float/__bfloat162float use natively; a BOOL operand widens through the
// same 0.0/1.0 truthy convention this lane's own compare/logical statements
// already use, so a BOOL-typed intermediate or input composes correctly with
// float-compute math.
inline std::vector<std::string> nvWiden(NvrtcExprLane& lane, const TensorArgs& args) {
  const std::string& x = args.operands[0];
  if (lane.integral) {
    const std::string t = nvIntTypeName(lane.integerBits, lane.computeSigned);
    if (args.type == DataType::BOOL) return {"((" + x + ") != 0 ? (" + t + ")1 : (" + t + ")0)"};
    // A float storage under INTEGRAL compute (reduce_long/CountNonZero
    // counting nonzero elements of any numeric dtype): the same nonzero
    // test the BOOL widen above uses, over the storage's own zero -- HALF/
    // BFLOAT16 widen to FLOAT32 first (this lane's own convert() widening),
    // FLOAT32/DOUBLE compare directly.
    if (args.type == DataType::HALF || args.type == DataType::BFLOAT16) {
      const std::string f32 =
          std::string(args.type == DataType::HALF ? "sd_half2float(" : "sd_bf162float(") + x + ")";
      return {"((" + f32 + ") != 0.0f ? (" + t + ")1 : (" + t + ")0)"};
    }
    if (args.type == DataType::FLOAT32 || args.type == DataType::DOUBLE) {
      const char* zero = args.type == DataType::DOUBLE ? "0.0" : "0.0f";
      return {"((" + x + ") != " + zero + " ? (" + t + ")1 : (" + t + ")0)"};
    }
    int bits = 0;
    bool isSigned = true;
    if (!nvIntegerComputeType(args.type, bits, isSigned)) {
      THROW_EXCEPTION("NvrtcExprLane: WIDEN of a non-integer storage under INTEGRAL compute");
      return {};
    }
    if (bits == lane.integerBits && isSigned == lane.computeSigned) return {x};
    // An index read's ids are TAKEn in their own storage (ADR-0128), as the
    // Triton lane's WIDEN does: a BOOL id is its truthiness, any other integer
    // id the storage value converted (extended by its own signedness).
    return {"((" + t + ")(" + x + "))"};
  }
  if (args.type == DataType::BOOL) {
    // Already at compute width; nothing further to widen.
    return {"(" + x + " ? " + (lane.computesDouble() ? "1.0" : "1.0f") + " : " +
            (lane.computesDouble() ? "0.0" : "0.0f") + ")"};
  }
  // INT8..UINT64 storage under FLOAT/DOUBLE compute (ADR-0141 integer-
  // admission widening): round-to-nearest-even,
  // exactly as native static_cast<float/double>(intStorageValue) -- a plain
  // C cast is RN for every width nvcc actually generates code for (the
  // same guarantee NvrtcKernelExprLane.h's own HALF/BFLOAT16 widen already
  // relies on via sd_half2float/sd_bf162float producing an exact result).
  // Cast directly to the final compute width here (bypassing the
  // DOUBLE-promotion step below, which only ever sees an already-FLOAT32
  // `widened` value) so a DOUBLE-compute signature rounds int64/uint64
  // straight to double in one step instead of double-rounding through an
  // intermediate float32.
  if (nvInteger(args.type)) {
    return {lane.computesDouble() ? ("(double)(" + x + ")") : ("(float)(" + x + ")")};
  }
  // FLOAT8 / FLOAT8_E5M2: a UINT8 code decoded through the central FP8
  // composition (ConversionCompositions.h's composeFromFp8Bits, ADR-0154),
  // never a real C float -- the widen target here is always FLOAT32 or
  // DOUBLE (this function's only two callers from a non-integer storage).
  if (args.type == DataType::FLOAT8 || args.type == DataType::FLOAT8_E5M2) {
    const NvrtcConvLane conv;
    const std::string decoded =
        sd::kernelspec::composeFromFp8Bits(conv, x, args.type, lane.floatCompute);
    return {decoded};
  }
  std::string widened;
  switch (args.type) {
    case DataType::FLOAT32:
    case DataType::DOUBLE:
      widened = x;
      break;
    case DataType::HALF:
      widened = "sd_half2float(" + x + ")";
      break;
    case DataType::BFLOAT16:
      widened = "sd_bf162float(" + x + ")";
      break;
    default:
      THROW_EXCEPTION("NvrtcExprLane: WIDEN from an unsupported storage dtype");
      return {};
  }
  if (lane.computesDouble() && args.type != DataType::DOUBLE) return {"(double)(" + widened + ")"};
  // DOUBLE storage with float compute cannot arise from KernelComputeType's
  // NATIVE_FLOAT rule (nativeFloatCompute maps DOUBLE storage to DOUBLE
  // compute only), but narrow defensively rather than emit mismatched types
  // if a future signature ever reaches this combination.
  if (!lane.computesDouble() && args.type == DataType::DOUBLE) return {"(float)(" + widened + ")"};
  return {widened};
}

// The integer storage dtype an INTEGRAL lane's compute values are held in
// (bindTypes' integerBits/computeSigned pair, read back). ADR-0154:
// integerDataType(bits, isSigned) is the one (bits, sign) -> DataType table;
// integerBits is always 8/16/32/64 (bindTypes/nvIntegerComputeType's own
// contract), so its former bits==64-or-anything-else default bucket agrees
// with integerDataType's explicit case 64 exactly.
inline DataType nvIntegralComputeType(const NvrtcExprLane& lane) {
  return sd::kernelspec::integerDataType(lane.integerBits, lane.computeSigned);
}

// ExprOp::CONVERT. The source type is the walk's (exprConvertSource,
// KernelExprEmitter.h): the one rule admission reads too, so the conversion
// admitted is the conversion emitted.
inline std::string nvConvertStatement(NvrtcExprLane& lane, const Args& args) {
  const DataType from = exprConvertSource(*lane.graph, args, lane.boundCompute());
  const DataType to = exprConvertTarget(args.node);
  std::string reason;
  const std::string converted = nvCastStorage(*args.a, from, to, reason);
  if (!reason.empty()) {
    THROW_EXCEPTION(("NvrtcExprLane: CONVERT: " + reason).c_str());
    return {};
  }
  return converted;
}

// From the compute type (or a same-dtype storage passthrough) into any
// JIT-supported float-family storage. BOOL never reaches NARROW: a boolean
// output skips this step (MapTemplates.h stores the lane's raw truthy
// compute value directly), so args.type here is always FLOAT32, DOUBLE,
// HALF or BFLOAT16. sd_float2half_rn rounds to nearest even, the same
// rounding CUDA C's own __float2half_rn (and eager's cast op) uses.
// sd_float2bfloat16_rn's round-to-nearest-even-with-canonical-NaN sequence
// is kept byte-for-byte identical to PtxKernelExprLane.h's ptxNarrow
// BFLOAT16 case and to the bfloat16.h C++ class's own operator=(float),
// which native CUDA kernels use -- not the hardware cvt.rn.bf16.f32
// instruction, whose NaN output bit pattern is not verified to match
// bfloat16.h's forced canonical 0x7FC0 for every NaN input.
inline std::vector<std::string> nvNarrow(NvrtcExprLane& lane, const TensorArgs& args) {
  const std::string& x = args.operands[0];
  // Direct storage-to-storage passthrough: the value is already the target
  // dtype (e.g. a reused intermediate), nothing to round.
  if (args.from != DataType::UNKNOWN && args.from == args.type) return {x};
  // A READ value in storage `from` converted as static_cast<type> converts
  // that pair: rounded once (a DOUBLE source reaches HALF/BFLOAT16 through
  // floatForNarrowing's f32 rounded to odd, never through a plain float).
  if (args.from != DataType::UNKNOWN) {
    std::string reason;
    std::string converted = nvCastStorage(x, args.from, args.type, reason);
    if (!reason.empty()) {
      THROW_EXCEPTION(("NvrtcExprLane: NARROW of a READ value: " + reason).c_str());
      return {};
    }
    return {converted};
  }
  if (args.type == DataType::BOOL) return {"((" + x + ") != 0)"};
  if (lane.integral) {
    int bits = 0;
    bool isSigned = true;
    if (nvIntegerComputeType(args.type, bits, isSigned) && bits == lane.integerBits &&
        isSigned == lane.computeSigned)
      return {x};
    // An integer compute value stored into a different storage dtype: a
    // GATHER row's zero fill (MapTemplates.h's emitIndexRead FILLs in the
    // index compute type and NARROWs into the table's storage, which may be
    // any width or a float). Converted as native's sd_cast converts that pair,
    // the same rule TritonKernelExprLane.cpp's tokenNarrow applies.
    std::string reason;
    std::string converted = nvCastStorage(x, nvIntegralComputeType(lane), args.type, reason);
    if (!reason.empty()) {
      THROW_EXCEPTION(("NvrtcExprLane: NARROW of an INTEGRAL compute value: " + reason).c_str());
      return {};
    }
    return {converted};
  }
  if (nvInteger(args.type)) return {nvNarrowToInt(lane.computesDouble(), args.type, x)};
  switch (args.type) {
    case DataType::FLOAT32:
      if (!lane.computesDouble()) return {x};
      return {"(float)(" + x + ")"};
    case DataType::DOUBLE:
      if (lane.computesDouble()) return {x};
      return {"(double)(" + x + ")"};
    // A DOUBLE compute value reaches HALF/BFLOAT16 through floatForNarrowing's
    // f32 rounded to odd, as float16.h/bfloat16.h narrow a double -- the
    // shared FLOAT_NARROW composition (ConversionCompositions.h's
    // composeNarrowFloat, ADR-0154) now performs that pivot and the
    // BFLOAT16 canonical-NaN pin this lane used to re-derive by hand.
    case DataType::HALF:
    case DataType::BFLOAT16: {
      const NvrtcConvLane conv;
      const DataType from = lane.floatCompute;
      return {sd::kernelspec::composeNarrowFloat(conv, x, from, args.type)};
    }
    // FLOAT8 / FLOAT8_E5M2: the compute-precision value encoded through the
    // central FP8 composition (composeToFp8Bits, ADR-0154), never a plain C
    // narrowing cast.
    case DataType::FLOAT8:
    case DataType::FLOAT8_E5M2: {
      const NvrtcConvLane conv;
      const DataType from = lane.floatCompute;
      return {sd::kernelspec::composeToFp8Bits(conv, x, from, args.type)};
    }
    default:
      THROW_EXCEPTION("NvrtcExprLane: NARROW into an unsupported storage dtype");
      return {};
  }
}

// FILL. A literal FILL bound as a storage-only carry of a narrow float (positionFillCarried: a pad's
// constant at an FP8 output, whose compute is its own storage; a recurrence's carried output
// initializer) is a typed constant of that storage, never a float text typed as one: the literal is
// materialized in FLOAT32 and narrowed into the carried storage by the conversion the arithmetic route's
// NARROW applies (nvCastStorage), so the bits it stores are the bits that route stores.
inline std::vector<std::string> nvFill(NvrtcExprLane& lane, const TensorArgs& args) {
  const kernelspec::ExprLiteral& literal = args.resolvedLiteral();
  if (lane.isStorageCarried() && !literal.integral) {
    std::string reason;
    const std::string typed = nvCastStorage(floatLiteral(literal.value), DataType::FLOAT32, lane.boundType, reason);
    if (!reason.empty()) {
      THROW_EXCEPTION(("NvrtcExprLane: FILL of a carried " + DataTypeUtils::asString(lane.boundType) +
                       " constant: " + reason)
                          .c_str());
      return {};
    }
    return {typed};
  }
  return {nvLiteralValue(lane, literal)};
}

inline std::vector<std::string> nvBroadcast(NvrtcExprLane&, const TensorArgs& args) { return {args.operands[0]}; }

// OFFSET / TAKE / SELECT: an index read's (ADR-0128) address, load and
// select arithmetic, rendered as CUDA C text. The addressing, clamp /
// zero-fill policy and index decode are the shared program's
// (MapTemplates.h's emitIndexRead); these statements only spell its tokens.

// OFFSET: bound + Σ_d c_d · scales[d] at the MAP position's coordinate c over
// `shape`, in the integral compute type.
inline std::vector<std::string> nvOffset(NvrtcExprLane& lane, const TensorArgs& args) {
  const std::string position = nvFoldGatherOffset(lane.mapPosition(), args.shape, args.scales, args.bound);
  if (!lane.integral) return {position};
  return {"((" + std::string(nvIntTypeName(lane.integerBits, lane.computeSigned)) + ")(" + position + "))"};
}

// TAKE: stream `args.stream`'s element at the C-order position operands[0]
// (an OFFSET result, already clamped in range), in its storage `type`.
inline std::vector<std::string> nvTake(NvrtcExprLane& lane, const TensorArgs& args) {
  return {lane.loadStream(args.stream, "((" + std::string(nvCudaTypeName(DataType::INT64)) + ")(" + args.operands[0] + "))",
                          'c', args.type)};
}

// operands[0] (boolean) ? operands[1] : operands[2]; the result keeps the
// branches' one type.
inline std::vector<std::string> nvSelectTensor(NvrtcExprLane&, const TensorArgs& args) {
  return {"((" + args.operands[0] + ") ? (" + args.operands[1] + ") : (" + args.operands[2] + "))"};
}

// ── the section-5 interface (RowDispatch.h) ─────────────────────────────────
//
// One kernel per stage, all over the module's arguments:
//   extern "C" __global__ void nvrtc_stage<N>(const T* in<i>..., T* out<k>...,
//       S* scr<j>..., const JitDims sti<i>..., const JitDims sto<k>...)
// (JitGraphBackendCommon.h's argument ABI: pointers in kernel.inputs then
// kernel.outputs order, the stage's scratch, then each tensor's element
// strides). stage.lanes == 0 grid-strides __row over stage.rows positions;
// stage.lanes > 0 runs one row per block of stage.lanes threads (__lane),
// block-striding __row, with a block barrier closing each row.

namespace nvrtc_text {

inline bool isIdentifier(const std::string& text) {
  if (text.empty() || !(std::isalpha(static_cast<unsigned char>(text[0])) || text[0] == '_')) return false;
  for (char c : text)
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_')) return false;
  return true;
}

// The value of an Index literal "(<v>LL)" (NvrtcExprLane::constant's form).
inline bool indexLiteral(const std::string& text, LongType& value) {
  if (text.size() < 5 || text.front() != '(' || text.compare(text.size() - 3, 3, "LL)") != 0) return false;
  const std::string digits = text.substr(1, text.size() - 4);
  const size_t first = !digits.empty() && digits[0] == '-' ? 1 : 0;
  if (first >= digits.size() || digits.size() - first > 18) return false;
  for (size_t i = first; i < digits.size(); ++i)
    if (!std::isdigit(static_cast<unsigned char>(digits[i]))) return false;
  value = static_cast<LongType>(std::stoll(digits));
  return true;
}

inline bool sameOperand(const SlotOperand& a, const SlotOperand& b) {
  return a.role == b.role && a.type == b.type && a.shape == b.shape && a.id == b.id;
}

inline bool sameOperands(const std::vector<SlotOperand>& a, const std::vector<SlotOperand>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (!sameOperand(a[i], b[i])) return false;
  return true;
}

// A value of storage `type` as the byte a BOOL buffer stores (native's 0 / 1).
// FP8 storage is the same story: sd_fp8e4m3 / sd_fp8e5m2 are one-byte structs
// with no operator=(uint8_t), so the store must construct the struct from its
// raw byte (sd_fp8e4m3{code}) instead of assigning — the generated code that
// assigned a bare uint8_t to the struct failed nvrtc ("no operator \"=\"
// matches these operands: sd_fp8e4m3 = uint8_t"). The byte itself comes from
// the value expression, which the NARROW/WIDEN emitters already produce as the
// FP8 code (composeToFp8Bits's uint8_t result).
inline std::string storedAs(DataType type, const std::string& value) {
  if (type == DataType::BOOL)
    return "(" + std::string(sd::kernelspec::cudaCStorageSpelling(DataType::BOOL)) + ")((" + value + ") ? 1 : 0)";
  if (type == DataType::FLOAT8 || type == DataType::FLOAT8_E5M2)
    return std::string(sd::kernelspec::cudaCElementSpelling(type)) + "{(" +
           sd::kernelspec::cudaCElementSpelling(DataType::UINT8) + ")(" + value + ")}";
  return value;
}

// The struct storage types: sd_half and sd_bf16 convert from no other C type,
// and an FP8 struct (sd_fp8e4m3, sd_fp8e5m2) is stored from its raw code byte
// (storedAs), never from a float. A value stored into one must therefore be
// recorded as that same type (a load of that storage, a select over such
// loads, a NARROW result) or, for FP8, as the integer code itself -- never a
// compute-typed temp. A value nothing recorded names no variable whose type
// could be compared. `destination` names the store for the THROW.
inline void checkStoredType(const NvrtcExprLane& lane, const std::string& destination, DataType storage,
                            const std::string& value) {
  const bool fp8 = storage == DataType::FLOAT8 || storage == DataType::FLOAT8_E5M2;
  if (!fp8 && storage != DataType::HALF && storage != DataType::BFLOAT16) return;
  const DataType held = lane.registeredType(value);
  if (held == DataType::UNKNOWN || held == storage) return;
  if (fp8 && nvInteger(held)) return;
  THROW_EXCEPTION(("NvrtcExprLane: " + destination + " is " + DataTypeUtils::asString(storage) +
                   ", a struct storage type stored only from a value of that type" +
                   std::string(fp8 ? " or its integer code" : "") + ", but the value stored into it, " + value +
                   ", is a " + DataTypeUtils::asString(held))
                      .c_str());
}

}  // namespace nvrtc_text

inline std::string NvrtcExprLane::bindTypes(const LaneTypes& types) {
  int bits = 0;
  bool isSigned = true;
  // A storage-only binding (LaneTypes::storageOnly) carries typed values
  // unchanged: no arithmetic and no conversion runs in the region, so `compute`
  // only names the carried value type. The central dispatch binds a body-less
  // movement's rest state this way (dispatchLaneTypes: concat, pad, reshape,
  // permute, a compaction's SELECT, sequence_mask ...) and exempts it from the
  // narrow-compute rule (bindLaneTypes), which is about arithmetic. HALF /
  // BFLOAT16 are held here as the sd_half / sd_bf16 storage struct and FLOAT8 /
  // FLOAT8_E5M2 as the sd_fp8e4m3 / sd_fp8e5m2 byte-code struct this lane already
  // loads, selects and stores (loadTensor, nvSelectTensor, storeTensor: the
  // struct-type tracking of valueTypes / checkStoredType), so the binding is
  // taken instead of refused by the arithmetic rule below. The carried type is
  // never computed in: any arithmetic over it was widened to FLOAT32 by the
  // central binding before it reached this lane.
  const bool carried = types.storageOnly && nvCarriedStorage(types.compute);
  if (nvIntegerComputeType(types.compute, bits, isSigned)) {
    integral = true;
    integerBits = bits;
    computeSigned = isSigned;
    floatCompute = DataType::FLOAT32;
  } else if (types.compute == DataType::FLOAT32 || types.compute == DataType::DOUBLE) {
    integral = false;
    floatCompute = types.compute;
  } else if (carried) {
    integral = false;
    floatCompute = DataType::FLOAT32;
  } else {
    return "the program computes in " + DataTypeUtils::asString(types.compute) +
           "; the generated CUDA C computes in float, double or a fixed-width integer";
  }
  boundType = types.compute;
  storage = types.storage;
  scalars = types.scalars;
  walkFloatCompute = DataType::UNKNOWN;
  return "";
}

inline std::string NvrtcExprLane::beginKernel(const DispatchKernel& kernel, const KernelStage& stage,
                                              const std::vector<KernelScratch>& scratch) {
  const auto operandReason = [](const SlotOperand& operand, const char* role, size_t ordinal) -> std::string {
    const std::string which = std::string("kernel ") + role + " " + std::to_string(ordinal);
    if (nvCudaTypeName(operand.type) == nullptr)
      return which + " is " + DataTypeUtils::asString(operand.type) + ", which the NVRTC lane holds no C type for";
    if (operand.shape.size() > static_cast<size_t>(JIT_MAX_RANK))
      return which + " has rank " + std::to_string(operand.shape.size()) + "; the JIT argument ABI holds " +
             std::to_string(JIT_MAX_RANK) + " strides";
    return "";
  };
  for (size_t i = 0; i < kernel.inputs.size(); ++i) {
    const std::string reason = operandReason(kernel.inputs[i], "input", i);
    if (!reason.empty()) return reason;
  }
  for (size_t k = 0; k < kernel.outputs.size(); ++k) {
    const std::string reason = operandReason(kernel.outputs[k], "output", k);
    if (!reason.empty()) return reason;
  }
  if (stage.lanes < 0 || stage.lanes > JIT_MAX_STAGE_LANES)
    return "stage folds each row over " + std::to_string(stage.lanes) + " lanes; a CUDA block holds at most " +
           std::to_string(JIT_MAX_STAGE_LANES);
  for (int index : stage.scratch) {
    if (index < 0 || static_cast<size_t>(index) >= scratch.size())
      return "stage binds scratch " + std::to_string(index) + ", which the program does not declare";
    if (nvCudaTypeName(scratch[static_cast<size_t>(index)].type) == nullptr)
      return "scratch " + std::to_string(index) + " is " +
             DataTypeUtils::asString(scratch[static_cast<size_t>(index)].type) +
             ", which the NVRTC lane holds no C type for";
  }
  const size_t paramBytes = jitKernelParamBytes(kernel.inputs.size() + kernel.outputs.size(), stage.scratch.size());
  if (paramBytes > JIT_MAX_KERNEL_PARAM_BYTES)
    return "kernel needs " + std::to_string(paramBytes) + " parameter bytes for " +
           std::to_string(kernel.inputs.size() + kernel.outputs.size()) + " tensors and " +
           std::to_string(stage.scratch.size()) + " scratch buffers; the limit is " +
           std::to_string(JIT_MAX_KERNEL_PARAM_BYTES);
  letBuffers.assign(1, std::string());
  if (module == nullptr) return "";
  if (module->open) return "a kernel is already open in this module";
  if (!module->argumentsBound) {
    module->inputs = kernel.inputs;
    module->runtimeStateSources = kernel.runtimeStateSources;
    module->outputs = kernel.outputs;
    module->scratch = scratch;
    module->dispatchKernel = kernel;
    module->statusRecordInput = kernel.statusRecordInput;
    module->argumentsBound = true;
  } else if (!nvrtc_text::sameOperands(module->inputs, kernel.inputs) ||
             !nvrtc_text::sameOperands(module->outputs, kernel.outputs) ||
             module->scratch.size() != scratch.size()) {
    return "stage " + std::to_string(module->kernels.size()) +
           " opens different arguments than the module's first stage";
  }
  module->open = true;
  module->stage = stage;
  module->decls.clear();
  module->body.clear();
  module->depth = 2;
  module->positions.clear();
  // ADR-0194: the SHAPE_TABLE's records, read with none held (so the table's own read is bounded by its static
  // length), then the stage's row count (section 5), which may be their product.
  shapeTable = kernelspec::KernelShapeTable<Index>{};
  kernelspec::KernelShapeTable<Index> table = kernelspec::readKernelShapeTable(*this, kernel);
  shapeTable = std::move(table);
  module->rowBound =
      stage.rowExtents.empty() ? std::to_string(stage.rows) + "LL" : kernelspec::stageRowCount(*this, stage);
  // Everything emitted so far is uniform across rows and is read by the row loop's own bound, which endKernel
  // writes ahead of the body: it runs once, at kernel scope after its declarations, not inside the loop.
  if (!letBuffers.empty() && !letBuffers.front().empty()) statement("");
  module->decls += module->body;
  module->body.clear();
  return "";
}

inline void NvrtcExprLane::endKernel() {
  if (module == nullptr) {
    letBuffers.clear();
    return;
  }
  if (!module->open) THROW_EXCEPTION("NvrtcExprLane: endKernel without an open kernel");
  if (!letBuffers.empty() && !letBuffers.front().empty()) {
    module->body += std::string(static_cast<size_t>(module->depth) * 2, ' ') + letBuffers.front() + "\n";
    letBuffers.front().clear();
  }
  const KernelStage& stage = module->stage;
  const std::string entry = "nvrtc_stage" + std::to_string(module->kernels.size());
  std::string params;
  const auto param = [&](const std::string& text) {
    params += (params.empty() ? "\n    " : ",\n    ") + text;
  };
  // Input pointers are writable only through the dispatcher's explicit
  // in-place-input sink. DspSegmentOutputUtils publishes those writes from
  // the op descriptor after execution, identically for direct runs and replay.
  for (size_t i = 0; i < module->inputs.size(); ++i)
    param(std::string(nvArgumentTypeName(module->inputs[i].type)) + "* in" + std::to_string(i));
  for (size_t k = 0; k < module->outputs.size(); ++k)
    param(std::string(nvArgumentTypeName(module->outputs[k].type)) + "* out" + std::to_string(k));
  for (size_t j = 0; j < stage.scratch.size(); ++j)
    param(std::string(nvArgumentTypeName(module->scratch[static_cast<size_t>(stage.scratch[j])].type)) + "* scr" +
          std::to_string(j));
  for (size_t i = 0; i < module->inputs.size(); ++i) param("const JitDims sti" + std::to_string(i));
  for (size_t k = 0; k < module->outputs.size(); ++k) param("const JitDims sto" + std::to_string(k));

  const std::string rows = module->rowBound;
  std::string text = "extern \"C\" __global__ void " + entry + "(" + params + ") {\n" + module->decls;
  if (stage.lanes == 0) {
    text += "  const long long __step = (long long)blockDim.x * (long long)gridDim.x;\n";
    text += "  for (long long __row = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x; __row < " +
            rows + "; __row += __step) {\n";
    text += module->body;
    text += "  }\n";
  } else {
    text += "  const long long __lane = (long long)threadIdx.x;\n";
    text += "  for (long long __row = (long long)blockIdx.x; __row < " + rows + "; __row += (long long)gridDim.x) {\n";
    text += module->body;
    text += "    __syncthreads();\n";
    text += "  }\n";
  }
  text += "}\n";
  module->source += text;
  module->kernels.push_back(NvrtcStageKernel{entry, stage});
  module->open = false;
  letBuffers.clear();
}

inline void NvrtcExprLane::bindSlot(const DispatchKernel& kernel) {
  if (module == nullptr) return;
  if (!module->open) THROW_EXCEPTION("NvrtcExprLane: bindSlot without an open kernel");
  if (kernel.inputs.size() != module->inputs.size() || kernel.outputs.size() != module->outputs.size())
    THROW_EXCEPTION("NvrtcExprLane: bindSlot names different arguments than the open kernel");
}

inline NvrtcExprLane::Value NvrtcExprLane::loadTensor(int input, const std::vector<Index>& coords) {
  if (module == nullptr || !module->open) THROW_EXCEPTION("NvrtcExprLane: loadTensor outside an open kernel");
  if (input < 0 || static_cast<size_t>(input) >= module->inputs.size())
    THROW_EXCEPTION(("NvrtcExprLane: loadTensor of kernel input " + std::to_string(input) + ", which the kernel "
                     "does not take").c_str());
  const SlotOperand& operand = module->inputs[static_cast<size_t>(input)];
  if (coords.size() != operand.shape.size())
    THROW_EXCEPTION(("NvrtcExprLane: loadTensor of input " + std::to_string(input) + " with " +
                     std::to_string(coords.size()) + " coordinates for rank " +
                     std::to_string(operand.shape.size())).c_str());
  const std::string i = std::to_string(input);
  // kernelspec::coordinatesInside (RowDispatch.h section 5a) is the central
  // contract's per-axis in-range Index; the central contract already
  // guarantees coords are in [0, shape[d)), so this guard is defense for a
  // masked-off cooperative-row lane whose coordinate can still land out of
  // range. A load cannot be skipped the way a store can -- it must still
  // produce a value -- so an out-of-range coordinate clamps, through
  // select(), to the origin element instead of branching around the read.
  // The value read through a clamped coordinate is always discarded
  // downstream: the same out-of-range coordinate fails the output's own
  // per-axis guard in storeTensor, so the lane never writes using it.
  const Index inside = kernelspec::coordinatesInside(*this, operand, input, coords);
  std::vector<Index> safe(coords.size());
  for (size_t d = 0; d < coords.size(); ++d) safe[d] = select(inside, coords[d], constant(0));
  std::string value = "in" + i + "[" + kernelspec::stridedElementOffset(*this, operand, input, safe) + "]";
  if (operand.type == DataType::BOOL) value = "(" + value + " != 0)";
  const std::string name = materialize(nvCudaTypeName(operand.type), value, "__l");
  module->valueTypes[name] = operand.type;
  return name;
}

inline void NvrtcExprLane::storeTensor(int output, const std::vector<Index>& coords, const Value& value) {
  if (module == nullptr || !module->open) THROW_EXCEPTION("NvrtcExprLane: storeTensor outside an open kernel");
  if (output < 0 || static_cast<size_t>(output) >= module->outputs.size())
    THROW_EXCEPTION(("NvrtcExprLane: storeTensor to kernel output " + std::to_string(output) + ", which the kernel "
                     "does not take").c_str());
  const SlotOperand& operand = module->outputs[static_cast<size_t>(output)];
  if (coords.size() != operand.shape.size())
    THROW_EXCEPTION(("NvrtcExprLane: storeTensor to output " + std::to_string(output) + " with " +
                     std::to_string(coords.size()) + " coordinates for rank " +
                     std::to_string(operand.shape.size())).c_str());
  nvrtc_text::checkStoredType(*this, "storeTensor to output " + std::to_string(output), operand.type, value);
  // The store writes only inside the output's own shape: every coordinate
  // must be bounded on its OWN axis, not merely a C-order flat index. A
  // decomposition drawn from a different domain than this output (a
  // broadcast/reduction source, a fused range's shared row, a padded launch)
  // can pass a flat `< elements` test while still landing outside the
  // output's own per-axis extent: e.g. on a [2,4] view, coordinate (0,5) has
  // flat index 5 < 8, but axis 1 is only 4 wide, so a flat guard would let it
  // write 5 * stride1 past the view. kernelspec::coordinatesInside
  // (RowDispatch.h section 5a) is the central per-axis guard every lane's
  // storeTensor shares; its literal-folding chain (NvrtcExprLane::less/
  // multiply's own index-literal peepholes) still statically elides the
  // store entirely when a coordinate is provably out of range.
  const std::string k = std::to_string(output);
  const int argument = static_cast<int>(module->inputs.size()) + output;
  const std::string store = "out" + k + "[" + kernelspec::stridedElementOffset(*this, operand, argument, coords) +
                            "] = " + nvrtc_text::storedAs(operand.type, value) + ";";
  const Index inside = kernelspec::coordinatesInside(*this, operand, argument, coords);
  LongType staticInside = 0;
  if (nvrtc_text::indexLiteral(inside, staticInside)) {
    if (staticInside == 0) return;  // statically out of bounds: never store
    statement(store);
    return;
  }
  statement("if (" + inside + ") " + store);
}

inline void NvrtcExprLane::storeTensorSlice(int output, const std::vector<Index>& coords, int axis,
                                            const Index& sliceIndex, const Value& value) {
  if (module == nullptr || !module->open) THROW_EXCEPTION("NvrtcExprLane: storeTensorSlice outside an open kernel");
  if (output < 0 || static_cast<size_t>(output) >= module->outputs.size())
    THROW_EXCEPTION(("NvrtcExprLane: storeTensorSlice to kernel output " + std::to_string(output) + ", which the "
                     "kernel does not take").c_str());
  const std::vector<Index> fullCoords = kernelspec::spliceSliceCoordinate(
      coords, module->outputs[static_cast<size_t>(output)].shape.size(), axis, sliceIndex, "NvrtcExprLane");
  storeTensor(output, fullCoords, value);
}

inline NvrtcExprLane::Value NvrtcExprLane::loadOutputTensor(int output, const std::vector<Index>& coords) {
  if (module == nullptr || !module->open) THROW_EXCEPTION("NvrtcExprLane: loadOutputTensor outside an open kernel");
  if (output < 0 || static_cast<size_t>(output) >= module->outputs.size())
    THROW_EXCEPTION(("NvrtcExprLane: loadOutputTensor of output " + std::to_string(output) +
                     ", which the kernel does not have").c_str());
  const SlotOperand& operand = module->outputs[static_cast<size_t>(output)];
  if (coords.size() != operand.shape.size())
    THROW_EXCEPTION(("NvrtcExprLane: loadOutputTensor of output " + std::to_string(output) + " with " +
                     std::to_string(coords.size()) + " coordinates for rank " +
                     std::to_string(operand.shape.size())).c_str());
  const std::string out = std::to_string(output);
  const int argument = static_cast<int>(module->inputs.size()) + output;
  const Index inside = kernelspec::coordinatesInside(*this, operand, argument, coords);
  std::vector<Index> safe(coords.size());
  for (size_t d = 0; d < coords.size(); ++d) safe[d] = select(inside, coords[d], constant(0));
  std::string value = "out" + out + "[" + kernelspec::stridedElementOffset(*this, operand, argument, safe) + "]";
  if (operand.type == DataType::BOOL) value = "(" + value + " != 0)";
  const std::string name = materialize(nvCudaTypeName(operand.type), value, "__l");
  module->valueTypes[name] = operand.type;
  return name;
}

inline void NvrtcExprLane::storeInputTensor(int input, const std::vector<Index>& coords, const Value& value) {
  if (module == nullptr || !module->open) THROW_EXCEPTION("NvrtcExprLane: storeInputTensor outside an open kernel");
  if (input < 0 || static_cast<size_t>(input) >= module->inputs.size())
    THROW_EXCEPTION(("NvrtcExprLane: storeInputTensor to input " + std::to_string(input) +
                     ", which the kernel does not take").c_str());
  const SlotOperand& operand = module->inputs[static_cast<size_t>(input)];
  if (coords.size() != operand.shape.size())
    THROW_EXCEPTION(("NvrtcExprLane: storeInputTensor to input " + std::to_string(input) + " with " +
                     std::to_string(coords.size()) + " coordinates for rank " +
                     std::to_string(operand.shape.size())).c_str());
  nvrtc_text::checkStoredType(*this, "storeInputTensor to input " + std::to_string(input), operand.type, value);
  const std::string in = std::to_string(input);
  const std::string store = "in" + in + "[" + kernelspec::stridedElementOffset(*this, operand, input, coords) +
                            "] = " + nvrtc_text::storedAs(operand.type, value) + ";";
  const Index inside = kernelspec::coordinatesInside(*this, operand, input, coords);
  LongType staticInside = 0;
  if (nvrtc_text::indexLiteral(inside, staticInside)) {
    if (staticInside == 0) return;
    statement(store);
    return;
  }
  statement("if (" + inside + ") " + store);
}

// RowDispatch.h's lane ABI (l), LaneKernelStatus: execution/KernelStatusRecord.h's
// device recordKernelStatus spelled in CUDA C (an NVRTC source takes no
// headers). A thread whose refusal holds claims word 0 of the record from OK to
// CLAIMED; only the winner fills words 1-4 with the lo/hi halves of the
// sign-extended position and limit, fences and publishes the code. The text is
// emitted where the read is, so the enclosing row loop, positions sweep and any
// PER_LANE WHEN already bound which threads reach it.
inline void NvrtcExprLane::recordKernelStatus(const Value& refuse, int32_t code, const Value& position,
                                              const Value& limit) {
  if (module == nullptr || !module->open) THROW_EXCEPTION("NvrtcExprLane: recordKernelStatus outside an open kernel");
  if (code <= 0) THROW_EXCEPTION("NvrtcExprLane: recordKernelStatus records a positive status code only");
  const int input = module->statusRecordInput;
  if (input < 0 || static_cast<size_t>(input) >= module->inputs.size())
    THROW_EXCEPTION("NvrtcExprLane: recordKernelStatus in a kernel that binds no status record");
  const SlotOperand& record = module->inputs[static_cast<size_t>(input)];
  if (record.role != sd::kernelspec::OperandRole::STATUS_RECORD || record.type != DataType::INT32 ||
      record.shape != std::vector<LongType>{static_cast<LongType>(KERNEL_STATUS_WORDS)})
    THROW_EXCEPTION("NvrtcExprLane: the status record input is not an INT32 [KERNEL_STATUS_WORDS] STATUS_RECORD");
  for (const Value* value : {&position, &limit}) {
    const DataType held = registeredType(*value);
    if (held != DataType::UNKNOWN && !DataTypeUtils::isZ(held))
      THROW_EXCEPTION(("NvrtcExprLane: a recorded position or limit holds " + DataTypeUtils::asString(held) +
                       ", which is not an integer").c_str());
  }
  const std::string words = "((int*)in" + std::to_string(input) + ")";
  const std::string id = std::to_string(module->counter++);
  const std::string at = "__ksp" + id + "_";
  const std::string bound = "__ksl" + id + "_";
  statement("if ((" + refuse + ") != 0) {");
  ++module->depth;
  statement("if (atomicCAS(" + words + ", " + std::to_string(KERNEL_STATUS_OK) + ", " +
            std::to_string(KERNEL_STATUS_CLAIMED) + ") == " + std::to_string(KERNEL_STATUS_OK) + ") {");
  ++module->depth;
  statement("const unsigned long long " + at + " = (unsigned long long)(long long)(" + position + ");");
  statement("const unsigned long long " + bound + " = (unsigned long long)(long long)(" + limit + ");");
  statement(words + "[1] = (int)(unsigned int)(" + at + " & 0xffffffffull);");
  statement(words + "[2] = (int)(unsigned int)(" + at + " >> 32);");
  statement(words + "[3] = (int)(unsigned int)(" + bound + " & 0xffffffffull);");
  statement(words + "[4] = (int)(unsigned int)(" + bound + " >> 32);");
  statement("__threadfence();");
  statement("atomicExch(" + words + ", " + std::to_string(code) + ");");
  statement("");
  --module->depth;
  statement("}");
  --module->depth;
  statement("}");
}

inline void NvrtcExprLane::bindStream(int stream, std::function<Value(Index position, char order)> load) {
  if (module == nullptr) return;
  module->streams[stream] = std::move(load);
}

inline NvrtcExprLane::Value NvrtcExprLane::loadStream(int stream, const Index& position, char order, DataType type) {
  if (module == nullptr) THROW_EXCEPTION("NvrtcExprLane: stream load on a lane with no module");
  const auto found = module->streams.find(stream);
  if (found == module->streams.end())
    THROW_EXCEPTION(("NvrtcExprLane: stream " + std::to_string(stream) + " has no bound loader").c_str());
  const char* ctype = nvCudaTypeName(type);
  if (ctype == nullptr)
    THROW_EXCEPTION(("NvrtcExprLane: stream " + std::to_string(stream) + " is " + DataTypeUtils::asString(type) +
                     ", which the NVRTC lane holds no C type for").c_str());
  const std::string name = materialize(ctype, found->second(position, order), "__r");
  module->valueTypes[name] = type;
  return name;
}

inline NvrtcExprLane::Index NvrtcExprLane::row() { return "__row"; }

inline NvrtcExprLane::Index NvrtcExprLane::constant(LongType v) {
  if (v == std::numeric_limits<LongType>::min()) return "(-9223372036854775807LL - 1LL)";
  return "(" + std::to_string(v) + "LL)";
}

inline NvrtcExprLane::Index NvrtcExprLane::add(Index a, Index b) {
  LongType x = 0, y = 0;
  const bool lx = nvrtc_text::indexLiteral(a, x), ly = nvrtc_text::indexLiteral(b, y);
  if (lx && ly) return constant(static_cast<LongType>(static_cast<uint64_t>(x) + static_cast<uint64_t>(y)));
  if (lx && x == 0) return b;
  if (ly && y == 0) return a;
  return indexValue("(" + a + " + " + b + ")");
}

inline NvrtcExprLane::Index NvrtcExprLane::subtract(Index a, Index b) {
  LongType x = 0, y = 0;
  const bool lx = nvrtc_text::indexLiteral(a, x), ly = nvrtc_text::indexLiteral(b, y);
  if (lx && ly) return constant(static_cast<LongType>(static_cast<uint64_t>(x) - static_cast<uint64_t>(y)));
  if (ly && y == 0) return a;
  return indexValue("(" + a + " - " + b + ")");
}

inline NvrtcExprLane::Index NvrtcExprLane::multiply(Index a, Index b) {
  LongType x = 0, y = 0;
  const bool lx = nvrtc_text::indexLiteral(a, x), ly = nvrtc_text::indexLiteral(b, y);
  if (lx && ly) return constant(static_cast<LongType>(static_cast<uint64_t>(x) * static_cast<uint64_t>(y)));
  if ((lx && x == 0) || (ly && y == 0)) return constant(0);
  if (lx && x == 1) return b;
  if (ly && y == 1) return a;
  return indexValue("(" + a + " * " + b + ")");
}

inline NvrtcExprLane::Index NvrtcExprLane::divide(Index a, Index b) {
  LongType x = 0, y = 0;
  const bool lx = nvrtc_text::indexLiteral(a, x), ly = nvrtc_text::indexLiteral(b, y);
  if (lx && ly && y != 0 && !(y == -1 && x == std::numeric_limits<LongType>::min())) return constant(x / y);
  if (ly && y == 1) return a;
  return indexValue("(" + a + " / " + b + ")");
}

inline NvrtcExprLane::Index NvrtcExprLane::remainder(Index a, Index b) {
  LongType x = 0, y = 0;
  const bool lx = nvrtc_text::indexLiteral(a, x), ly = nvrtc_text::indexLiteral(b, y);
  if (ly && (y == 1 || y == -1)) return constant(0);
  if (lx && ly && y != 0) return constant(x % y);
  return indexValue("(" + a + " % " + b + ")");
}

inline NvrtcExprLane::Index NvrtcExprLane::less(Index a, Index b) {
  LongType x = 0, y = 0;
  if (nvrtc_text::indexLiteral(a, x) && nvrtc_text::indexLiteral(b, y)) return constant(x < y ? 1 : 0);
  return indexValue("((" + std::string(nvCudaTypeName(DataType::INT64)) + ")(" + a + " < " + b + "))");
}

inline NvrtcExprLane::Index NvrtcExprLane::argumentStride(int argument, int axis) {
  if (module == nullptr) THROW_EXCEPTION("NvrtcExprLane: argumentStride on a lane with no module");
  const size_t inputs = module->inputs.size();
  if (argument < 0 || static_cast<size_t>(argument) >= inputs + module->outputs.size())
    THROW_EXCEPTION("NvrtcExprLane: argumentStride of an argument the kernel does not have");
  if (static_cast<size_t>(argument) < inputs)
    return "sti" + std::to_string(argument) + ".v[" + std::to_string(axis) + "]";
  return "sto" + std::to_string(static_cast<size_t>(argument) - inputs) + ".v[" + std::to_string(axis) + "]";
}

inline bool NvrtcExprLane::runtimeExtents(int argument) const { return shapeTable.holds(argument); }

inline NvrtcExprLane::Index NvrtcExprLane::argumentExtent(int argument, int axis) {
  if (!shapeTable.holds(argument))
    THROW_EXCEPTION("NvrtcExprLane: argumentExtent of an argument the kernel's shape table does not hold");
  const auto& extents = shapeTable.extents.at(static_cast<size_t>(argument));
  if (axis < 0 || static_cast<size_t>(axis) >= extents.size())
    THROW_EXCEPTION("NvrtcExprLane: argumentExtent axis out of range");
  return extents[static_cast<size_t>(axis)];
}

inline NvrtcExprLane::Index NvrtcExprLane::select(Index condition, Index a, Index b) {
  LongType c = 0;
  if (nvrtc_text::indexLiteral(condition, c)) return c != 0 ? a : b;
  if (a == b) return a;
  return indexValue("((" + condition + ") ? " + a + " : " + b + ")");
}

inline NvrtcExprLane::Index NvrtcExprLane::indexValue(const std::string& text) {
  return text.size() > 160 ? materialize(nvCudaTypeName(DataType::INT64), text, "__i") : text;
}

inline void NvrtcExprLane::positions(LongType extent, const std::function<void(Index)>& body) {
  if (module == nullptr || module->stage.lanes == 0) {
    body(row());
    return;
  }
  if (!module->open) THROW_EXCEPTION("NvrtcExprLane: positions outside an open kernel");
  const std::string p = "__p" + std::to_string(module->counter++) + "_";
  statement("for (long long " + p + " = __lane; " + p + " < " + std::to_string(extent) + "LL; " + p + " += " +
            std::to_string(module->stage.lanes) + "LL) {");
  module->depth++;
  module->positions.push_back(p);
  body(p);
  if (!letBuffers.empty() && !letBuffers.front().empty()) statement("");
  module->positions.pop_back();
  module->depth--;
  statement("}");
}

inline void NvrtcExprLane::leader(const std::function<void()>& body) {
  // Re-entrant: a region nested in an open leader region (a range epilogue
  // member stored inside its producer's region) already runs on lane 0 only,
  // and the outer region's barrier publishes it. A second guard would put a
  // __syncthreads() behind threadIdx.x == 0 that the other lanes never reach.
  if (module == nullptr || module->stage.lanes <= 1 || module->leaderDepth > 0) {
    body();
    return;
  }
  if (!module->open) THROW_EXCEPTION("NvrtcExprLane: leader outside an open kernel");
  statement("if (threadIdx.x == 0) {");
  module->depth++;
  struct LeaderScope {
    int& depth;
    explicit LeaderScope(int& d) : depth(d) { ++depth; }
    ~LeaderScope() { --depth; }
  } scope(module->leaderDepth);
  body();
  if (!letBuffers.empty() && !letBuffers.front().empty()) statement("");
  module->depth--;
  statement("}");
  // Row-scope barrier: the leader's stores and scratch writes are visible to
  // every lane of the row after the region.
  statement("__syncthreads();");
}

inline NvrtcExprLane::Value NvrtcExprLane::loadScratch(int scratch, Index element) {
  if (module == nullptr || !module->open) THROW_EXCEPTION("NvrtcExprLane: loadScratch outside an open kernel");
  if (scratch < 0 || static_cast<size_t>(scratch) >= module->stage.scratch.size())
    THROW_EXCEPTION(("NvrtcExprLane: loadScratch of stage scratch " + std::to_string(scratch) +
                     ", which the stage does not bind").c_str());
  const DataType type = module->scratch[static_cast<size_t>(module->stage.scratch[static_cast<size_t>(scratch)])].type;
  std::string value = "scr" + std::to_string(scratch) + "[" + element + "]";
  if (type == DataType::BOOL) value = "(" + value + " != 0)";
  const std::string name = materialize(nvCudaTypeName(type), value, "__s");
  module->valueTypes[name] = type;
  return name;
}

inline void NvrtcExprLane::storeScratch(int scratch, Index element, const Value& value) {
  if (module == nullptr || !module->open) THROW_EXCEPTION("NvrtcExprLane: storeScratch outside an open kernel");
  if (scratch < 0 || static_cast<size_t>(scratch) >= module->stage.scratch.size())
    THROW_EXCEPTION(("NvrtcExprLane: storeScratch to stage scratch " + std::to_string(scratch) +
                     ", which the stage does not bind").c_str());
  const DataType type = module->scratch[static_cast<size_t>(module->stage.scratch[static_cast<size_t>(scratch)])].type;
  nvrtc_text::checkStoredType(*this, "storeScratch to stage scratch " + std::to_string(scratch), type, value);
  statement("scr" + std::to_string(scratch) + "[" + element + "] = " + nvrtc_text::storedAs(type, value) + ";");
}

// ADR-0141 storage views across scratch (DispatchIO::retypeScratchEdge, through JitSimtLane): `value` is held at the
// type its producer recorded (loadScratch records the scratch ordinal's), as that type's C spelling. An 8-bit pair
// crosses through the storage byte: a BOOL's C bool is 0 / 1, an FP8 sd_fp8e4m3 / sd_fp8e5m2 struct converts to its
// code byte, INT8 / UINT8 are two's-complement; the byte leaves as a truth (`!= 0`), an FP8 struct over it, or an
// integer cast. Every wider pair is this lane's own same-width reinterpretation (NvrtcConvLane::bitcast: the
// prelude's __float_as_uint family, the 16-bit float structs' raw field, a two's-complement cast). A width change is
// never a retype (stagedScratchRetypeRejection refuses it).
inline NvrtcExprLane::Value NvrtcExprLane::retypeScratch(const Value& value, DataType to) {
  if (module == nullptr || !module->open) THROW_EXCEPTION("NvrtcExprLane: retypeScratch outside an open kernel");
  const DataType held = valueType(value);
  if (held == to) return value;
  const int bits = kernelspec::elementTypeInfo(held).storageBits;
  if (bits != kernelspec::elementTypeInfo(to).storageBits)
    THROW_EXCEPTION("NvrtcExprLane: a scratch storage retype changes the element width");
  const auto spelling = [](DataType dt) { return std::string(kernelspec::cudaCElementSpelling(dt)); };
  std::string text;
  if (bits == 8) {
    const std::string byte = "((" + spelling(DataType::UINT8) + ")(" + value + "))";
    if (to == DataType::BOOL)
      text = "(" + byte + " != 0)";
    else if (to == DataType::FLOAT8 || to == DataType::FLOAT8_E5M2)
      text = spelling(to) + "{" + byte + "}";
    else
      text = "((" + spelling(to) + ")(" + byte + "))";
  } else {
    const NvrtcConvLane conv;
    text = conv.bitcast(value, held, to);
  }
  return bindValue(to, text, "__rt");
}

inline NvrtcExprLane::Index NvrtcExprLane::mapPosition() const {
  if (module != nullptr && !module->positions.empty()) return module->positions.back();
  return "__row";
}

inline void NvrtcExprLane::statement(const std::string& text) {
  if (module == nullptr || !module->open) THROW_EXCEPTION("NvrtcExprLane: statement outside an open kernel");
  const std::string indent(static_cast<size_t>(module->depth) * 2, ' ');
  if (!letBuffers.empty() && !letBuffers.front().empty()) {
    module->body += indent + letBuffers.front() + "\n";
    letBuffers.front().clear();
  }
  if (!text.empty()) module->body += indent + text + "\n";
}

inline std::string NvrtcExprLane::materialize(const char* ctype, const std::string& value, const char* prefix) {
  if (module == nullptr || !module->open || nvrtc_text::isIdentifier(value)) return value;
  const std::string name = std::string(prefix) + std::to_string(module->counter++) + "_";
  module->decls += std::string("  ") + ctype + " " + name + ";\n";
  statement(name + " = " + value + ";");
  return name;
}

inline DataType NvrtcExprLane::registeredType(const std::string& text) const {
  if (module == nullptr) return DataType::UNKNOWN;
  const auto found = module->valueTypes.find(text);
  return found == module->valueTypes.end() ? DataType::UNKNOWN : found->second;
}

inline DataType NvrtcExprLane::valueType(const std::string& text) const {
  const DataType registered = registeredType(text);
  if (registered == DataType::UNKNOWN)
    THROW_EXCEPTION(("NvrtcExprLane: the type of the value `" + text +
                     "` was never recorded; every producer (a load, a register declaration, a node's statement) "
                     "records the type it hands back")
                        .c_str());
  return registered;
}

inline std::string NvrtcExprLane::declareRegister(DataType type, const char* prefix) {
  if (module == nullptr) THROW_EXCEPTION("NvrtcExprLane: declareRegister on a lane with no module");
  const char* ctype = nvCudaTypeName(type);
  if (ctype == nullptr)
    THROW_EXCEPTION(("NvrtcExprLane: a " + DataTypeUtils::asString(type) +
                     " value, which the NVRTC lane holds no C type for")
                        .c_str());
  const std::string name = std::string(prefix) + std::to_string(module->counter++) + "_";
  module->decls += std::string("  ") + ctype + " " + name + ";\n";
  module->valueTypes[name] = type;
  return name;
}

inline std::string NvrtcExprLane::bindValue(DataType type, const std::string& value, const char* prefix) {
  const std::string name = declareRegister(type, prefix);
  statement(name + " = " + value + ";");
  return name;
}

// The complete CUDA C translation unit of `module`: the lane's storage-type
// prelude, the JIT stride ABI type, then every stage's kernel.
inline std::string nvrtcModuleSource(const NvrtcKernelModule& module) {
  return std::string(prelude()) + "struct JitDims { long long v[" + std::to_string(JIT_MAX_RANK) + "]; };\n" +
         module.source;
}

// CUDA C spelling of the block primitives used by JitSimtLane. Shared
// exchange slots retain the value's actual accumulator/index type.
struct NvrtcSimtText : NvrtcExprLane {
  using Scalar = NvrtcExprLane;
  using RawArgs = TensorTokenArgs<std::string>;
  static const ExprLaneTable<Scalar>& exprs() { return nvrtcExprTable(); }
  static const char* engine() { return sd::kernelspec::kEngineNvrtc; }
  std::map<DataType, std::string> exchange;
  void resetExchange() { exchange.clear(); }
  // A fresh variable of v's recorded type (NvrtcExprLane::valueType) assigned v.
  std::string local(const std::string& v) { return bindValue(valueType(v), v, "__simt"); }
  // ADR-0141 carry-type rule (KernelTemplates.h's carryTypedBody) reads a carried
  // slot's declared/produced type purely through valueType(reg), the type recorded
  // for the value, so every value that reaches it must have been recorded where it
  // was produced. A node's result is recorded by the node policy (nvHeld) under its
  // text. The text Emitter<Lane>::map() composes outside a node -- a fold's merge, a
  // position's min/max, arithmetic composed as raw CUDA C text without a named
  // temporary -- is recorded here instead: map()'s one universal exit is broadcast()
  // (TensorOp::BROADCAST, JitSimtLane.h), which is called while the lane is still
  // bound to the typed region that produced the text, so the type recorded for text
  // no node recorded is that region's compute type, fixed at its source. A later
  // region rebind (TypedRegionEmitter<Lane>::loop's restore, RowDispatchTemplates.h)
  // never changes it. Already-recorded text keeps its recorded type, and
  // materialize()'s own isIdentifier() check returns a register name unchanged.
  std::string recordValueType(const std::string& reg) {
    const DataType recorded = registeredType(reg);
    const DataType type = recorded != DataType::UNKNOWN ? recorded : accumulatorType();
    const std::string result = materialize(nvCudaTypeName(type), reg, "__bcast");
    module->valueTypes[result] = type;
    return result;
  }
  std::vector<std::string> scalarToken(const RawArgs& args) {
    std::vector<std::string> values;
    switch (args.op) {
      case TensorOp::WIDEN: values = nvWiden(*this, args); break;
      case TensorOp::NARROW: values = nvNarrow(*this, args); break;
      case TensorOp::FILL: values = nvFill(*this, args); break;
      case TensorOp::OFFSET: values = nvOffset(*this, args); break;
      default: THROW_EXCEPTION("NVRTC: unexpected scalar token");
    }
    // A literal FILL bound as a narrow-float storage carry (nvFill) is a value of that storage type --
    // the carried type bindTypes recorded -- not of the float compute type the carry leaves behind.
    const bool carriedFill =
        args.op == TensorOp::FILL && isStorageCarried() && !args.resolvedLiteral().integral;
    const DataType type = args.op == TensorOp::NARROW ? args.type :
        (args.op == TensorOp::OFFSET && !integral ? DataType::INT64 :
         (carriedFill ? boundType : (integral ? nvIntegralComputeType(*this) : floatCompute)));
    for (auto& value : values) {
      value = materialize(nvCudaTypeName(type), value, "__simt");
      module->valueTypes[value] = type;
    }
    return values;
  }
  std::string laneIndex() { return module->stage.lanes > 0 ? "__lane" : constant(0); }
  std::string indexPredicate(const std::string& a, const std::string& b) {
    const std::string v = materialize(nvCudaTypeName(DataType::BOOL), "(" + a + " < " + b + ")", "__mask");
    module->valueTypes[v] = DataType::BOOL;
    return v;
  }
  // Tensor indices may be produced in an INT32 typed region. Addressing
  // always consumes a signed 64-bit index, independently of compute dtype.
  std::string indexValue(const std::string& at) {
    return positionRegister("((" + std::string(nvCudaTypeName(DataType::INT64)) + ")(" + at + "))");
  }
  std::string positionRegister(const std::string& at) {
    const std::string v = materialize(nvCudaTypeName(DataType::INT64), at, "__pos");
    module->valueTypes[v] = DataType::INT64;
    return v;
  }
  std::string selectRegister(const std::string& c, const std::string& a, const std::string& b) {
    const DataType type = valueType(a);
    const std::string v = materialize(nvCudaTypeName(type), "(" + c + " ? " + a + " : " + b + ")", "__sel");
    module->valueTypes[v] = type;
    return v;
  }
  void exchangeBarrier() { statement("__syncthreads();"); }
  std::string exchangeScratch(int64_t lanes, const std::string& hint) {
    const DataType type = valueType(hint);
    auto held = exchange.find(type);
    if (held != exchange.end()) return held->second;
    const std::string name = "__exchange" + std::to_string(module->counter++) + "_";
    module->decls += std::string("  __shared__ ") + nvCudaTypeName(type) + " " + name + "[" +
                     std::to_string(lanes) + "];\n";
    exchange[type] = name;
    return name;
  }
  void exchangeStore(const std::string& scratch, const std::string& at, const std::string& v, const std::string& guard) {
    statement("if (" + guard + ") " + scratch + "[" + at + "] = " + v + ";");
  }
  std::string exchangeLoad(const std::string& scratch, const std::string& at, const std::string& guard,
                            const std::string& otherwise) {
    // CUDA C's conditional operator evaluates only the selected load.
    const DataType type = valueType(otherwise);
    const std::string value = materialize(nvCudaTypeName(type),
        "(" + guard + " ? " + scratch + "[" + at + "] : " + otherwise + ")", "__exchange_load");
    module->valueTypes[value] = type;
    return value;
  }
  std::vector<std::string> locals(const std::vector<std::string>& initial) {
    std::vector<std::string> result;
    for (const auto& v : initial) result.push_back(local(v));
    return result;
  }
  // The carried variable's type was committed at loop/when entry (locals
  // (initial), above). The ADR-0141 carry-type rule (KernelTemplates.h's
  // TensorLaneTable::apply/carryTypedBody) already converts a round/branch
  // result up to its slot's declared type -- through this same lane's WIDEN
  // statement -- before this lane's own LOOP/WHEN realization (repeat()/
  // conditional(), below) ever calls assign(); a mismatch reaching here is
  // therefore always a template bug (the carry type was declared too
  // narrow), never a legitimate widen to authorize.
  void assign(const std::vector<std::string>& carried, const std::vector<std::string>& next) {
    if (next.size() != carried.size()) THROW_EXCEPTION("NVRTC: control-flow carried arity changed");
    // Snapshot all results before overwriting any carried variable.
    const auto ready = locals(next);
    for (size_t i = 0; i < carried.size(); ++i) {
      if (valueType(ready[i]) != valueType(carried[i]))
        THROW_EXCEPTION("NVRTC: control-flow changed a carried register type");
      statement(carried[i] + " = " + ready[i] + ";");
    }
  }
  std::vector<std::string> repeat(LongType count, const std::vector<std::string>& initial,
      const std::function<std::vector<std::string>(const std::vector<std::string>&, const std::string&)>& body) {
    auto carried = locals(initial);
    const std::string round = "__round" + std::to_string(module->counter++) + "_";
    module->valueTypes[round] = DataType::INT64;
    statement("for (long long " + round + " = 0; " + round + " < " + std::to_string(count) + "LL; ++" + round + ") {");
    ++module->depth;
    assign(carried, body(carried, round));
    --module->depth;
    statement("}");
    return carried;
  }
  // ADR-0194: `count` rounds, the count an INT64 register read at run time.
  std::vector<std::string> repeat(const std::string& count, const std::vector<std::string>& initial,
      const std::function<std::vector<std::string>(const std::vector<std::string>&, const std::string&)>& body) {
    if (valueType(count) != DataType::INT64) THROW_EXCEPTION("NVRTC: a run-time LOOP trip count must be an INT64 register");
    auto carried = locals(initial);
    const std::string round = "__round" + std::to_string(module->counter++) + "_";
    module->valueTypes[round] = DataType::INT64;
    statement("for (long long " + round + " = 0; " + round + " < " + count + "; ++" + round + ") {");
    ++module->depth;
    assign(carried, body(carried, round));
    --module->depth;
    statement("}");
    return carried;
  }
  std::vector<std::string> conditional(const std::string& condition, const std::vector<std::string>& initial,
      const std::function<std::vector<std::string>(const std::vector<std::string>&)>& body) {
    auto carried = locals(initial);
    statement("if (" + condition + ") {");
    ++module->depth;
    assign(carried, body(carried));
    --module->depth;
    statement("}");
    return carried;
  }
};

using NvrtcSimtLane = sd::graph::JitSimtLane<NvrtcSimtText>;
inline const KernelLane<NvrtcSimtLane>& nvrtcKernelLane() { return NvrtcSimtLane::tables(); }

}  // namespace nvrtc_lane
}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_NVRTC_KERNEL_EXPR_LANE_H
