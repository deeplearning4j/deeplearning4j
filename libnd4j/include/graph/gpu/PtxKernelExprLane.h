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

#ifndef LIBND4J_PTX_KERNEL_EXPR_LANE_H
#define LIBND4J_PTX_KERNEL_EXPR_LANE_H

// ADR-0141 M1: the PTX lane. One ExprLaneTable maps every ExprOp either to
// the exact PTX instructions native CUDA executes for it, to a libm call
// spliced in from PtxLibmModule (PTX text has no libdevice-linking story of
// its own -- no .func a caller can reach without a definition in the same
// module -- so every correctly-rounded transcendental used to run native or
// NVRTC instead; PtxLibmModule closes that gap by compiling the wrapper
// with NVRTC and splicing its body into this module as a sibling top-level
// definition, so ptxas still sees caller and callee in one compile), or an
// explicit rejection for the handful of ops that are genuinely out of this
// lane's category under either compute mode this lane supports: FLOAT32/
// DOUBLE (float-only ops have no INTEGRAL mapping, e.g. SQRT/transcendentals)
// or INTEGRAL (BIT_AND/OR/XOR/NOT, SHL/SHR, and MUL_HI -- composed from them
// via composeMulHi, KernelExprMath.cpp -- widen integer KernelSpec rows such
// as Philox's RNG body; see the integer compute helpers below PtxExprLane;
// the boolean statements are typed for both classes, below ptxCastStorage).
// No op-name string anywhere in this file: the
// libm call site is driven by PtxLibmModule's ExprOp-keyed table
// (ptxLibmFunctionFor), never by a name. The lane decides nothing about what
// a slot runs: kernelspec::dispatchSlot (RowDispatch.h) picks the row's
// program and drives its templates through this lane's tables and its
// section-5 interface (bindTypes, beginKernel / endKernel, bindSlot,
// loadTensor / storeTensor, bindStream, the Index arithmetic, positions /
// leader, loadScratch / storeScratch). This file supplies only statements:
// the ExprOps, the tensor tokens, and the PTX of a kernel's I/O and schedule.
//
// Value = a PTX register name (or, for a leaf, an f32 immediate operand
// text such as kZero) — unlike the NVRTC lane, PTX has no nested-expression
// syntax, so every statement that needs one allocates a fresh register and
// writes real instructions into the open kernel's body immediately. A
// node another statement re-derives via grandchild access (the fma
// contraction) still gets its own instructions emitted for any other use.
// Index = a .b64 register name, or a decimal integer immediate.

#include <array/DataType.h>
#include <array/DataTypeUtils.h>
#include <execution/KernelStatusRecord.h>
#include <graph/DspDiagnostics.h>
#include <graph/gpu/PtxLibmModule.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/ConversionCompositions.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/KernelExpr.h>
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

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <iterator>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {

namespace ptx_lane {

using sd::kernelspec::DispatchKernel;
using sd::kernelspec::ExprGraph;
using sd::kernelspec::ExprLaneTable;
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

// Whether a value of `type` lives in one of PTX's own .f32 / .f64 register classes: the types
// the DOUBLE_OR_FLOAT32 accumulator policy returns (AccumulatorPolicyTypes.h), i.e. the types that
// are their own accumulator. HALF / BFLOAT16 share the raw .b16 pool with the 16-bit integers.
inline bool ptxFloatRegisterType(DataType type) { return sd::kernelspec::doubleOrFloat32Accumulator(type) == type; }

struct PtxRegAlloc {
  int nextFloat = 0;
  int nextPred = 0;
  int nextDouble = 0;
  int nextRaw16 = 0;
  int nextRaw32 = 0;
  // Call-site counter for ptxLibmCall: every call to a PtxLibmModule
  // wrapper is its own `{ .param ...; call.uni ...; }` block, and each
  // block's locally-scoped .param/retval names must be unique within the
  // kernel (PTX's param-space names are not block-scoped the way C
  // identifiers are) even though two blocks never execute concurrently.
  int nextCallSite = 0;

  // Numeric width is metadata, never inferred from a register's spelling.
  // This also records literal/aliased Expr results at primitive boundaries.
  std::unordered_map<std::string, int> floatWidths;
  int floatWidth(const std::string& value) const {
    const auto found = floatWidths.find(value);
    return found == floatWidths.end() ? 0 : found->second;
  }
  // The storage type a READ bound to a register (ptxRead), or the type a
  // statement computed it in when that statement records it (selects,
  // predicate values, scalar tokens); UNKNOWN otherwise. A declared predicate's READ stays in this
  // type until a comparison tests it there (ptxCompare); every other READ is
  // already the compute class or is widened into a fresh register.
  std::unordered_map<std::string, DataType> storageTypes;
  DataType storageType(const std::string& value) const {
    const auto found = storageTypes.find(value);
    return found == storageTypes.end() ? DataType::UNKNOWN : found->second;
  }
  // The .pred register a numeric 0/1 was selected from (ptxPredicateValue),
  // so a select or logical op consuming it tests that predicate directly --
  // one setp per comparison, as native's `a OP b ? x : y` compiles.
  std::unordered_map<std::string, std::string> truthOf;
  // The registers holding a BOOL (a truth value): ptxHeld records the register of every node the typed plan
  // holds as BOOL. A truth value is the numeric 0/1 of a compute-class register (ptxPredicateValue, a BOOL
  // arm of a select), which the class does not tell from the number it holds; PtxExprLane::exprValueType
  // answers BOOL for these and the recorded type for every other register.
  std::unordered_set<std::string> truthValues;
  std::string allocFloat() {
    const std::string value = "f" + std::to_string(nextFloat++);
    floatWidths[value] = 32;
    return value;
  }
  std::string allocPred() { return "p" + std::to_string(nextPred++); }
  int allocCallSite() { return nextCallSite++; }
  // Separate .f64 register class (PTX, unlike CUDA C, has no implicit
  // widening/narrowing conversion — a value crossing width needs its own
  // explicit cvt into a freshly allocated register of the target class).
  std::string allocDouble() {
    const std::string value = "d" + std::to_string(nextDouble++);
    floatWidths[value] = 64;
    return value;
  }
  // .b16 register class: HALF/BFLOAT16 raw 16-bit storage bits (loaded with
  // ld.global.b16 / stored with st.global.b16, cvt.*.f16'd to/from f32), FP8's
  // UINT8 code (loaded/stored with .u8), and a BOOL input's zero-extended raw
  // byte before its truthy conversion to a compute-width f32 register.
  std::string allocRaw16() { return "rs" + std::to_string(nextRaw16++); }
  // .b32 scratch register class: BFLOAT16's manual widen/narrow bit
  // manipulation (zero-extend/shift/bitcast on widen; shift/mask/add/bitcast
  // on narrow) — there is no hardware cvt this lane trusts for NaN bit
  // pattern exactness here (see ptxNarrow).
  std::string allocRaw32() { return "rb" + std::to_string(nextRaw32++); }
  // .b64 scratch register class: INT64/UINT64 INTEGRAL compute and every
  // Index value. Separate from the fixed-purpose registers each stage
  // kernel's own prologue declares (krow/kstep/klane, adr0, the argument
  // bases and strides).
  int nextRaw64 = 0;
  std::string allocRaw64() { return "rq" + std::to_string(nextRaw64++); }
  // Loop label counter: PTX labels share one flat
  // symbol namespace per compiled kernel body, so every control-flow
  // emission -- ptxBoundedLoop below, and any future PTX loop this lane
  // opens (e.g. a triangular_solve row loop) -- needs a collision-free
  // name even across more than one emission building the same kernel.
  // Deliberately lane-wide, not igamma-private.
  int nextLabel = 0;
  std::string allocLabel(const char* tag) { return std::string(tag) + std::to_string(nextLabel++); }
};

// Bit-exact PTX f32 immediate: the value is narrowed to float exactly as the
// eager kernels narrow a double tArg for FLOAT32 data.
inline std::string ptxF32(double value) {
  const float narrowed = static_cast<float>(value);
  uint32_t bits = 0;
  std::memcpy(&bits, &narrowed, sizeof(bits));
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0f%08X", bits);
  return std::string(buf);
}

// Same bit-exact contract as ptxF32, for a body admitKernelExpr resolves to
// DOUBLE compute (floordiv). PTX's f64 immediate syntax is "0d" + 16 hex
// digits of the IEEE-754 bit pattern.
inline std::string ptxF64(double value) {
  uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  char buf[24];
  std::snprintf(buf, sizeof(buf), "0d%016llX", static_cast<unsigned long long>(bits));
  return std::string(buf);
}

inline const char* const kZero = "0f00000000";
inline const char* const kOne = "0f3F800000";
inline const char* const kMinusOne = "0fBF800000";

inline const char* const kZero64 = "0d0000000000000000";
inline const char* const kOne64 = "0d3FF0000000000000";
inline const char* const kHalf64 = "0d3FE0000000000000";

// Same-width register reinterpretation with no numeric conversion -- PTX's
// own native bitcast, since mov.b<bits> moves raw bits regardless of the
// source/destination register's declared class (f32/f64 vs the raw b32/b64
// pool). Shared by ExprOp::BITCAST (ptxBitcast, below) and this lane's own
// bf16 widen/narrow and round-to-odd code that already reinterpret the same
// way without a dedicated helper.
inline void ptxEmitBitcast(std::ostringstream& out, const std::string& result, int bits, const std::string& value) {
  out << "    mov.b" << bits << " " << result << ", " << value << ";\n";
}

// result = cond ? a : b (f32 operands/result)
inline void emitSelect(std::ostringstream& out, PtxRegAlloc& ra, const std::string& result, const char* cmp,
                       const std::string& lhs, const std::string& rhs, const std::string& ifTrue,
                       const std::string& ifFalse) {
  const std::string p = ra.allocPred();
  out << "    setp." << cmp << ".f32 " << p << ", " << lhs << ", " << rhs << ";\n";
  out << "    selp.f32 " << result << ", " << ifTrue << ", " << ifFalse << ", " << p << ";\n";
}

// Same as emitSelect, f64 width (double-compute statements only).
inline void emitSelectF64(std::ostringstream& out, PtxRegAlloc& ra, const std::string& result, const char* cmp,
                          const std::string& lhs, const std::string& rhs, const std::string& ifTrue,
                          const std::string& ifFalse) {
  const std::string p = ra.allocPred();
  out << "    setp." << cmp << ".f64 " << p << ", " << lhs << ", " << rhs << ";\n";
  out << "    selp.f64 " << result << ", " << ifTrue << ", " << ifFalse << ", " << p << ";\n";
}

// One emitted stage: its entry point and the stage it launches as.
struct PtxStageKernel {
  std::string entry;
  KernelStage stage;
};

// The PTX module one dispatch (or one chained range) emits: one `.visible
// .entry` per stage, in launch order, all over the same arguments (the first
// stage's beginKernel records them; every later stage must open the identical
// set), plus every libm wrapper a statement called. Registers and labels are
// allocated module-wide (ra), so no two kernels' names collide.
struct PtxKernelModule {
  int smVersion = 0;
  std::string isa;  // the .version the module declares (jitPtxIsaForSm)
  std::string entries;  // every closed kernel's text, in launch order
  std::vector<PtxStageKernel> kernels;
  // The KernelStages::loops ranges emission bracketed (JitSimtLane::beginStageLoop), each over `kernels`
  // (first, count) with its trips; `kernels` holds every stage once and the compile path expands these into
  // the launch list (jitStageLaunchList). openLoops: indices into loops still open, innermost last.
  std::vector<KernelStageLoop> loops;
  std::vector<size_t> openLoops;
  std::vector<std::pair<sd::kernelspec::ExprOp, bool>> libmUsed;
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
  PtxRegAlloc ra;

  // The open kernel.
  bool open = false;
  KernelStage stage;
  std::string rowBound;         // the row loop's bound: the plan-time rows, or stageRowCount's register (ADR-0194)
  std::ostringstream body;      // the row loop's body
  std::ostringstream prologue;  // stride loads, before the row loop
  std::string sharedDecls;      // typed workgroup exchange storage
  int strideRegisters = 0;
  std::map<std::pair<int, int>, std::string> strides;  // (argument, axis) -> sv register
  std::vector<std::string> positions;  // enclosing positions bodies' position registers
  int leaderDepth = 0;  // open leader() regions; > 0 means the code runs on lane 0 only
  std::map<int, std::function<std::string(const std::string&, char)>> streams;
};

struct PtxExprLane {
  using Value = std::string;
  using Index = std::string;

  std::ostringstream* out = nullptr;
  PtxRegAlloc* ra = nullptr;
  // mutable: the walk rebinds the graph it is emitting right now (the
  // top-level composed body, or one BOUNDED_LOOP node's own loop-body graph)
  // through detail::ExprGraphScope -> bindExprGraph, on a `const Lane&`. The
  // FMA contraction (ptxSum / admitPtxSum) and every sibling-node inspection
  // read the graph ONLY from this binding, so a composed op's node indices
  // always index the graph actually being walked.
  mutable const ExprGraph* graph = nullptr;
  const ExprGraph* bindExprGraph(const ExprGraph* next) const {
    const ExprGraph* previous = graph;
    graph = next;
    return previous;
  }
  std::vector<std::string> inputs;  // operand register/immediate text
  std::vector<double> scalars;      // SCALAR_PARAM values (LaneTypes::scalars)
  // The program's compute type is DOUBLE (bindTypes): floordiv's body
  // needs DOUBLE precision to be bit-exact with native. Every statement
  // below then emits .f64 instructions into freshly allocated "dN" registers
  // instead of .f32 instructions into "fN" registers. PTX (unlike CUDA C)
  // converts nothing implicitly, so WIDEN and NARROW are explicit cvt
  // instructions.
  // The float type the body computes in (bindTypes: FLOAT32 or DOUBLE); a node's own computeType scope
  // rebinds it for that node.
  DataType floatCompute = DataType::FLOAT32;
  // The float type the enclosing walk computes in while one primitive has a different scope
  // (UNKNOWN outside a node scope).
  DataType walkFloatCompute = DataType::UNKNOWN;
  bool computesDouble() const { return floatCompute == DataType::DOUBLE; }
  // The program's storage type (bindTypes, LaneTypes::storage: HALF,
  // BFLOAT16, FLOAT32 or DOUBLE). floatCompute alone cannot answer
  // "what does STORAGE_ROUND round to" -- compute is FLOAT32 for HALF,
  // BFLOAT16 and FLOAT32 storage alike (KernelComputeType::NATIVE_FLOAT), so
  // ptxStorageRound and the fma-contraction transparency check below both
  // need this separate field to know which storage width a STORAGE_ROUND
  // node actually rounds to.
  DataType storage = DataType::FLOAT32;
  // Every (ExprOp, isDouble) pair a statement emitted a PtxLibmModule call
  // for, appended by ptxLibmCall: the module's own list (PtxKernelModule::
  // libmUsed), read back when the module text is assembled.
  std::vector<std::pair<sd::kernelspec::ExprOp, bool>>* libmUsed = nullptr;
  // The module being emitted; null on an admission lane. beginKernel points
  // out / ra / libmUsed into it.
  PtxKernelModule* module = nullptr;
  // ExprOp::REDUCE_POSITION (KernelExpr.h): bound by KernelTemplates.h's foldStep for the duration of one
  // REDUCE pass's step .map() call, to the SAME position Value e.positions() already builds for the
  // index-pair fold's own position slot (this lane's own loop index text, in KernelExpr.h's wording).
  std::optional<Value> reduceFoldPosition;

  void bind(const ExprGraph&, std::vector<std::string> values) { inputs = std::move(values); }
  int inputCount() const { return static_cast<int>(inputs.size()); }
  int scalarCount() const { return static_cast<int>(scalars.size()); }
  // Set by bindTypes when the compute type is an integer: the lane's
  // registers hold wrapping two's-complement integers at
  // integerBits/computeSigned instead of IEEE float/double.
  bool integral = false;
  bool computeSigned = true;
  int integerBits = 32;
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
  // below sets unconditionally (PTX holds no IR object, so there is no
  // admission-vs-emission split to worry about the way an mlir::Type-based
  // lane has). BOOL binds here as plain byte arithmetic (ptxIntegerComputeType's
  // own oneBitTruth=false), so it is UINT8, not a separate case.
  DataType accumulatorType() const {
    if (!integral) return floatCompute;
    // ADR-0154: sd::kernelspec::integerDataType(bits, isSigned) is the one
    // definition of "the integer type of this width/signedness", including
    // the UNKNOWN fallback for an integerBits value outside {8,16,32,64}.
    return sd::kernelspec::integerDataType(integerBits, computeSigned);
  }

  // The type the register `value` holds, as its producer recorded it: the type a load, a statement or
  // the node policy recorded (PtxRegAlloc::storageTypes), else the float class the register was
  // allocated in (PtxRegAlloc::floatWidths). UNKNOWN for a value no producer recorded -- an immediate
  // included, which has no register -- and on a lane with no allocator.
  DataType recordedType(const std::string& value) const {
    if (ra == nullptr) return DataType::UNKNOWN;
    const DataType held = ra->storageType(value);
    if (held != DataType::UNKNOWN) return held;
    switch (ra->floatWidth(value)) {
      case 64: return DataType::DOUBLE;
      case 32: return DataType::FLOAT32;
      default: return DataType::UNKNOWN;
    }
  }
  // The lane concept the emitter's post-emission cross-check reads (KernelExprEmitter.h's
  // LaneHeldValueTypes): the type `value` holds. A truth value is a numeric 0/1 register of the compute
  // class that produced it (PtxRegAlloc::truthValues) and answers BOOL; every other register answers the
  // type its producer recorded (ptxValueType: a register no producer recorded THROWs naming it), an FP8
  // value its UINT8 code. An admission lane (no allocator) records nothing and answers UNKNOWN, which
  // states nothing. Defined after ptxValueType.
  DataType exprValueType(const std::string& value) const;

  // ── RowDispatch.h section 5: the one per-lane interface (defined below) ──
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
  // RowDispatch.h section 5a): the ld.param.s64 stride register
  // ptxStrideRegister loads once per kernel from this argument's stride
  // block, instead of a baked SlotOperand::strides literal. `argument` is
  // the flat kernel-argument ordinal (kernel.inputs then kernel.outputs);
  // ptxStrideRegister's own `argument` is per-group (input ordinal, or
  // output ordinal when isOutput), so this hook splits the flat ordinal
  // back into that pair.
  Index argumentStride(int argument, int axis);
  // ADR-0194 (RowDispatch.h section 5a, HasArgumentExtent): the open kernel's
  // SHAPE_TABLE records, loaded into the stage body at beginKernel
  // (kernelspec::readKernelShapeTable). An argument the table holds is
  // bounded by its run-time extents instead of baked operand.shape immediates.
  Index argumentExtent(int argument, int axis);
  bool runtimeExtents(int argument) const;
  kernelspec::KernelShapeTable<Index> shapeTable;
  void positions(LongType extent, const std::function<void(Index)>& body);
  void leader(const std::function<void()>& body);
  Value loadScratch(int scratch, Index element);
  void storeScratch(int scratch, Index element, const Value& value);
  // ADR-0141 storage views across scratch (JitSimtLane::retypeScratch): `value` reinterpreted at `to`, a type of its
  // storage width, in a fresh register of `to`'s class.
  Value retypeScratch(const Value& value, DataType to);

  // The position the lane's READ / OFFSET / POSITION_WORD statements address
  // from: the innermost enclosing positions body's register, else row().
  Index mapPosition() const;
  // Stream `stream`'s element at flat index `position` of its `order`
  // linearization, through the loader the dispatcher bound, recorded as held
  // in storage `type`.
  Value loadStream(int stream, const Index& position, char order, DataType type);
};

using Args = ExprStatementArgs<std::string>;
using TensorArgs = TensorTokenArgs<std::string>;

// ── integer compute helpers (INTEGRAL signatures: BIT_*/SHL/SHR map here,
// MUL_HI composes from them via composeMulHi -- KernelExprMath.cpp, seal()'s
// own per-width probe; ADD/SUB/MUL/DIV/NEG/ABS gain an INTEGRAL branch below.
// storage == compute always under INTEGRAL, the same invariant
// NvrtcKernelExprLane.h's nvInteger/nvIntegerComputeType enforce.
//
// PTX has no arithmetic opcodes for 8-bit operands (add/sub/mul.lo/div/shr/
// abs/neg are only defined for .u16/.s16/.u32/.s32/.u64/.s64 -- .u8/.s8
// exist only as ld/st/cvt data-movement types), so an 8-bit compute value is
// held in a 16-bit container register and computed with 16-bit opcodes
// (ptxContainerBits). Unlike NVRTC's generated C text, a PTX register's
// value is exactly, physically, what is stored in it -- there is no C-style
// implicit-promotion "free lunch" that keeps a narrower value's upper bits
// meaningless until an explicit cast or store. So every 8-bit op's raw
// 16-bit result is re-sign/zero-extended with ptxFinishInt before being
// handed to the next op, keeping every Value this lane produces already in
// canonical container form. 16/32/64-bit compute never promotes container
// width (ptxContainerBits is the identity there), so ptxFinishInt is a
// no-op for them: the op's own instruction already is the real-width
// register.
// ──────────────────────────────────────────────────────────────────────────

// ADR-0154: the one sd::DataType -> element-kind table (ElementTypeTable.h)
// replaces this lane's own integer predicate -- isInteger() excludes BOOL the
// same way the switch below used to (BOOL's elementClass is BOOLEAN, not
// SIGNED_INTEGER/UNSIGNED_INTEGER).
inline bool ptxInteger(DataType dt) { return sd::kernelspec::elementTypeInfo(dt).isInteger(); }

// bits/isSigned for one of the 8 integer storage types, plus BOOL; false for
// anything else. ADR-0154: sd::kernelspec::integralHoldingOf(dt,
// /*oneBitTruth=*/false) is the one definition of this pair -- same table as
// NvrtcKernelExprLane.h's nvIntegerComputeType, including the same BOOL ->
// (8, unsigned) resolution (this is not a one-bit-truth lane, so BOOL holds
// its storage byte) and the same rationale: select/Where's BOOL-value
// signature (KernelSpecOpTable.cpp) is the only INTEGRAL-compute row that
// currently binds BOOL here, and its body never applies BIT_NOT/SHIFT to the
// selected value.
inline bool ptxIntegerComputeType(DataType dt, int& bits, bool& isSigned) {
  const sd::kernelspec::IntegralHolding holding = sd::kernelspec::integralHoldingOf(dt, /*oneBitTruth=*/false);
  if (!holding.valid()) return false;
  bits = holding.bits;
  isSigned = holding.isSigned;
  return true;
}

// The PTX register class an 8/16/32/64-bit compute value is actually held
// in: PTX has no 8-bit arithmetic register class, so an 8-bit value is
// promoted into the 16-bit container (reusing the same "rs" pool
// HALF/BFLOAT16 storage already allocates from); 16/32/64 are their own
// container (no promotion).
inline int ptxContainerBits(int bits) { return bits <= 16 ? 16 : bits; }

inline const char* ptxBClass(int containerBits) {
  switch (containerBits) {
    case 16: return "b16";
    case 32: return "b32";
    case 64: return "b64";
    default:
      THROW_EXCEPTION("PtxExprLane: integer container width must be 16, 32 or 64");
      return "b32";
  }
}
inline const char* ptxSVariant(int containerBits) {
  switch (containerBits) {
    case 16: return "s16";
    case 32: return "s32";
    case 64: return "s64";
    default:
      THROW_EXCEPTION("PtxExprLane: integer container width must be 16, 32 or 64");
      return "s32";
  }
}
inline const char* ptxUVariant(int containerBits) {
  switch (containerBits) {
    case 16: return "u16";
    case 32: return "u32";
    case 64: return "u64";
    default:
      THROW_EXCEPTION("PtxExprLane: integer container width must be 16, 32 or 64");
      return "u32";
  }
}
inline std::string ptxAllocContainer(PtxRegAlloc& ra, int containerBits) {
  switch (containerBits) {
    case 16: return ra.allocRaw16();
    case 32: return ra.allocRaw32();
    case 64: return ra.allocRaw64();
    default:
      THROW_EXCEPTION("PtxExprLane: integer container width must be 16, 32 or 64");
      return ra.allocRaw32();
  }
}

// A bit-exact integer immediate at (bits, isSigned)'s real width, already
// sign/zero-extended out to the container width it will actually be used
// at -- so the text this emits is already in the same canonical form
// ptxFinishInt leaves every computed Value in, and never needs its own
// separate extension step.
inline std::string ptxIntLiteral(int bits, bool isSigned, uint64_t rawBits) {
  const int containerBits = ptxContainerBits(bits);
  const uint64_t mask = bits >= 64 ? ~0ULL : ((1ULL << bits) - 1ULL);
  uint64_t v = rawBits & mask;
  if (isSigned && bits < containerBits && (v & (1ULL << (bits - 1))) != 0) {
    const uint64_t containerMaskForExtend = containerBits >= 64 ? ~0ULL : ((1ULL << containerBits) - 1ULL);
    v |= (containerMaskForExtend & ~mask);
  }
  const uint64_t containerMask = containerBits >= 64 ? ~0ULL : ((1ULL << containerBits) - 1ULL);
  v &= containerMask;
  char buf[24];
  std::snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(v));
  return std::string(buf);
}
inline std::string ptxIntConst(int bits, bool isSigned, int64_t value) {
  return ptxIntLiteral(bits, isSigned, static_cast<uint64_t>(value));
}

// Moved up from this file's later ptx_text namespace / ptxRelation /
// ptxAllocTyped definitions so PtxConvLane (below), used by ptxFinishInt a
// few lines down, can call them -- each depends only on the allocators and
// small helpers already declared above this point.
namespace ptx_text {
// A PTX immediate operand (an integer or float immediate), not a register.
inline bool isImmediate(const std::string& text) {
  return !text.empty() && (std::isdigit(static_cast<unsigned char>(text[0])) || text[0] == '-');
}
}  // namespace ptx_text

// C relations: != on floats is the unordered neu (NaN != x is true); every
// other float relation is ordered.
inline const char* ptxRelation(ExprOp op, bool isFloat) {
  switch (op) {
    case ExprOp::CMP_LT: return "lt";
    case ExprOp::CMP_LE: return "le";
    case ExprOp::CMP_GT: return "gt";
    case ExprOp::CMP_GE: return "ge";
    case ExprOp::CMP_EQ: return "eq";
    default: return isFloat ? "neu" : "ne";
  }
}

// A fresh register of `type`'s compute class, and that class's move/select
// type suffix.
inline std::string ptxAllocTyped(PtxRegAlloc& ra, DataType type, const char*& suffix) {
  const sd::kernelspec::ElementTypeInfo& info = sd::kernelspec::elementTypeInfo(type);
  // HALF / BFLOAT16 are narrow floats with no PTX fp16 arithmetic register;
  // FP8 storage values are UINT8 bit codes, never PTX float registers. Both
  // keep the same .b16 carrier (ADR-0154: elementTypeInfo(type).isNarrowFloat()
  // is HALF/BFLOAT16/FLOAT8/FLOAT8_E5M2, the one definition of "narrow float")
  // so typed selects/copies preserve the code the central FP8 conversion
  // compositions produce.
  if (info.isNarrowFloat()) {
    suffix = "b16";
    return ra.allocRaw16();
  }
  // BOOL storage is an f32-truthy register, not its u8 memory representation.
  if (info.isBool()) {
    suffix = "f32";
    return ra.allocFloat();
  }
  int bits = 0;
  bool isSigned = true;
  if (ptxIntegerComputeType(type, bits, isSigned)) {
    suffix = ptxBClass(ptxContainerBits(bits));
    return ptxAllocContainer(ra, ptxContainerBits(bits));
  }
  if (info.isFloat() && info.storageBits == 64) {
    suffix = "f64";
    return ra.allocDouble();
  }
  suffix = "f32";
  return ra.allocFloat();
}

// ── ConversionCompositions.h adapter (ADR-0154) ─────────────────────────────
// Bridges composeIntegerWrap / composeIntegerQuotient / composeIntegerShift /
// composeSaturatingFloatToInt onto this lane's own ostream + PtxRegAlloc, so
// DIV/SHL/SHR/the narrow-integer carrier/float->int saturation each have one
// definition shared with every other lane instead of this lane's own
// hand-rolled copies (ptxDiv, ptxShift, ptxFinishInt, and the saturating
// narrow case inside ptxNarrowTyped -- all deleted below in favor of these).
// Every integer register this lane allocates (allocRaw16/32/64) is an
// untyped PTX "b" container reused across signed/unsigned interpretation by
// instruction suffix alone (ptxSVariant/ptxUVariant/ptxBClass pick the view
// -- the bf16 narrow/widen code elsewhere in this file already reinterprets
// the same raw32/raw16 registers as b32/u32/u16 without ever re-converting
// them), so a same-width signed<->unsigned bitcast is this lane's identity.
struct PtxConvLane {
  using Value = std::string;
  std::ostringstream* out;
  PtxRegAlloc* ra;

  Value constant(double value, DataType type) const {
    int bits = 0;
    bool isSigned = true;
    if (ptxIntegerComputeType(type, bits, isSigned))
      return ptxIntLiteral(bits, isSigned, sd::kernelspec::integralConstantBits(value, type));
    return type == DataType::DOUBLE ? ptxF64(value) : ptxF32(value);
  }

  // Only ever reached for an integer `to` (composeSaturatingFloatToInt's
  // patchMax branch, 32/64-bit destinations only).
  Value bitsConstant(uint64_t bits, DataType type) const {
    int w = 0;
    bool s = true;
    if (!ptxIntegerComputeType(type, w, s))
      THROW_EXCEPTION("PtxConvLane: bitsConstant() needs an integer carrier type");
    return ptxIntLiteral(w, s, bits);
  }

  // Reached for FLOAT32/DOUBLE -> integer (composeSaturatingFloatToInt's
  // final narrowing of an already NaN-free, clamped value): a plain
  // cvt.rzi.{s,u}{8,16,32,64}.f{32,64} is exact once the value is proven
  // in range and non-NaN -- this lane's own documented saturating-narrow
  // contract (see the deleted ptxNarrowTyped comment this replaces), minus
  // the hardware-default NaN-handling special case the composition already
  // short-circuits before ever calling convert().
  //
  // Also reached for the plain conversions composeIntegerToFloat /
  // composeNarrowFloat / composeFloatToBfloat16Bits / composeRoundToOdd*
  // need and this lane previously re-derived per call site instead of
  // sharing one definition: integer -> integer (the same mov/cvt pair
  // ptxWiden's own int->int branch already uses -- composeFloatToBfloat16Bits'
  // UINT32 -> UINT16 bit-field narrow, composeRoundToOddIntegerToFloat's
  // INT32 -> UINT64 widen of a nonnegative shift count), integer -> FLOAT32/
  // DOUBLE (one hardware cvt.rn, the same instruction form ptxWiden's BOOL
  // case already trusts at u16 -> f32), and FLOAT32 -> HALF/BFLOAT16
  // (cvt.rn.f16.f32, or composeFloatToBfloat16Bits' bit sequence for
  // BFLOAT16 -- never the hardware cvt.rn.bf16.f32: its NaN output bit
  // pattern is not verified to match bfloat16.h's forced canonical 0x7FC0
  // for every NaN input regardless of sign/payload, the same reason the
  // deleted hand-rolled BFLOAT16 narrows never used it).
  Value convert(const Value& x, DataType from, DataType to) const {
    if (from == to) return x;
    int fromBits = 0;
    bool fromSigned = true;
    const bool fromInt = ptxIntegerComputeType(from, fromBits, fromSigned);
    int toBits = 0;
    bool toSigned = true;
    const bool toInt = ptxIntegerComputeType(to, toBits, toSigned);
    if (fromInt && toInt) {
      const int toContainer = ptxContainerBits(toBits);
      const int fromContainer = ptxContainerBits(fromBits);
      const std::string r = ptxAllocContainer(*ra, toContainer);
      if (fromContainer == toContainer) {
        *out << "    mov." << ptxBClass(toContainer) << " " << r << ", " << x << ";\n";
      } else {
        *out << "    cvt." << (toSigned ? ptxSVariant(toContainer) : ptxUVariant(toContainer)) << "."
             << (fromSigned ? ptxSVariant(fromContainer) : ptxUVariant(fromContainer)) << " " << r << ", " << x
             << ";\n";
      }
      return r;
    }
    if (fromInt) {
      // Integer -> float family (composeIntegerToFloat's plain-conversion
      // branch). FLOAT32/DOUBLE destinations are one hardware cvt.rn at
      // that width. HALF/BFLOAT16 pivot through that same FLOAT32 value --
      // ADR-0154's own reasoning ("an integer beyond FLOAT32's exact range
      // overflows HALF anyway"): any integer within HALF/BFLOAT16(<32-bit
      // source)'s finite range is already exact in FLOAT32, so the real
      // (and only) rounding still happens once, at the FLOAT32 -> HALF/
      // BFLOAT16 step this recurses into below.
      const char* variant =
          fromSigned ? ptxSVariant(ptxContainerBits(fromBits)) : ptxUVariant(ptxContainerBits(fromBits));
      if (to == DataType::DOUBLE) {
        const std::string r = ra->allocDouble();
        *out << "    cvt.rn.f64." << variant << " " << r << ", " << x << ";\n";
        return r;
      }
      const std::string f32 = ra->allocFloat();
      *out << "    cvt.rn.f32." << variant << " " << f32 << ", " << x << ";\n";
      if (to == DataType::FLOAT32) return f32;
      return convert(f32, DataType::FLOAT32, to);
    }
    if (from == DataType::HALF || from == DataType::BFLOAT16) {
      // FLOAT_WIDEN of a 16-bit float, exact: HALF through cvt.f32.f16,
      // BFLOAT16 by placing its bits above 16 zero bits (ptxWiden's own
      // BFLOAT16 case), then on to the destination from FLOAT32.
      const std::string f32 = ra->allocFloat();
      if (from == DataType::HALF) {
        *out << "    cvt.f32.f16 " << f32 << ", " << x << ";\n";
      } else {
        const std::string ext = ra->allocRaw32();
        *out << "    cvt.u32.u16 " << ext << ", " << x << ";\n";
        *out << "    shl.b32 " << ext << ", " << ext << ", 16;\n";
        ptxEmitBitcast(*out, f32, 32, ext);
      }
      return to == DataType::FLOAT32 ? f32 : convert(f32, DataType::FLOAT32, to);
    }
    if (toInt) {
      const int containerBits = ptxContainerBits(toBits);
      const std::string r = ptxAllocContainer(*ra, containerBits);
      const char* narrowSuffix;
      switch (toBits) {
        case 8:  narrowSuffix = toSigned ? "s8"  : "u8";  break;
        case 16: narrowSuffix = toSigned ? "s16" : "u16"; break;
        case 32: narrowSuffix = toSigned ? "s32" : "u32"; break;
        default: narrowSuffix = toSigned ? "s64" : "u64"; break;
      }
      const char* srcType = from == DataType::DOUBLE ? "f64" : "f32";
      *out << "    cvt.rzi." << narrowSuffix << "." << srcType << " " << r << ", " << x << ";\n";
      return r;
    }
    if (to == DataType::DOUBLE) {
      const std::string r = ra->allocDouble();
      *out << "    cvt.f64.f32 " << r << ", " << x << ";\n";
      return r;
    }
    if (to == DataType::FLOAT32) {
      const std::string r = ra->allocFloat();
      *out << "    cvt.rn.f32.f64 " << r << ", " << x << ";\n";
      return r;
    }
    if (to == DataType::HALF) {
      const std::string r = ra->allocRaw16();
      *out << "    cvt.rn.f16.f32 " << r << ", " << x << ";\n";
      return r;
    }
    if (to == DataType::BFLOAT16) {
      // bfloat16.h's operator=(float): round to nearest even on the FLOAT32
      // bits, every NaN forced to the canonical 0x7FC0 pattern -- never the
      // hardware cvt.rn.bf16.f32 (see the comment above convert()). The
      // returned UINT16 bits register is already a valid BFLOAT16 value in
      // this lane (bitcast's identity below), the same raw .b16 pool every
      // HALF/BFLOAT16 register already shares with UINT16/INT16.
      return sd::kernelspec::composeFloatToBfloat16Bits(*this, x);
    }
    THROW_EXCEPTION("PtxConvLane: convert() reached an unsupported pair");
    return {};
  }

  // Same-width reinterpretation. Every integer register here is an untyped
  // "b" container already shared across signed/unsigned views
  // (composeIntegerShift's signed shift-count-as-unsigned probe), and
  // HALF/BFLOAT16 share that same raw .b16 pool with UINT16/INT16 (above),
  // so an integer<->integer or 16-bit-storage<->integer pair is the
  // identity. A FLOAT32/DOUBLE register is PTX's own separate .f32/.f64
  // class, so crossing into or out of it (composeFloatToBfloat16Bits,
  // composeRoundToOddDoubleToFloat / composeRoundToOddIntegerToFloat's bit
  // manipulation) needs the real cross-class mov.b32/mov.b64 ptxEmitBitcast
  // already uses for this lane's own bf16 widen/narrow code.
  Value bitcast(const Value& x, DataType from, DataType to) const {
    const bool fromFloat = ptxFloatRegisterType(from);
    const bool toFloat = ptxFloatRegisterType(to);
    if (fromFloat == toFloat) return x;
    if (toFloat) {
      const std::string r = to == DataType::DOUBLE ? ra->allocDouble() : ra->allocFloat();
      ptxEmitBitcast(*out, r, to == DataType::DOUBLE ? 64 : 32, x);
      return r;
    }
    int bits = 0;
    bool isSigned = true;
    if (!ptxIntegerComputeType(to, bits, isSigned))
      THROW_EXCEPTION("PtxConvLane: bitcast() needs an integer destination carrier");
    const std::string r = ptxAllocContainer(*ra, ptxContainerBits(bits));
    ptxEmitBitcast(*out, r, ptxContainerBits(bits), x);
    return r;
  }

  Value binary(ExprOp op, const Value& a, const Value& b, DataType type) const {
    if (ptxFloatRegisterType(type)) {
      // composeRoundToOddIntegerToFloat's final scale-by-power-of-two MUL
      // (ADR-0154): the lane's own plain float multiply, not an integer op.
      if (op != ExprOp::MUL) THROW_EXCEPTION("PtxConvLane: binary() float op not supported");
      const bool isDouble = type == DataType::DOUBLE;
      const std::string r = isDouble ? ra->allocDouble() : ra->allocFloat();
      *out << "    mul." << (isDouble ? "f64" : "f32") << " " << r << ", " << a << ", " << b << ";\n";
      return r;
    }
    int bits = 0;
    bool isSigned = true;
    if (!ptxIntegerComputeType(type, bits, isSigned))
      THROW_EXCEPTION("PtxConvLane: binary() needs an integer or float type");
    const int containerBits = ptxContainerBits(bits);
    switch (op) {
      case ExprOp::BIT_AND: {
        const std::string r = ptxAllocContainer(*ra, containerBits);
        *out << "    and." << ptxBClass(containerBits) << " " << r << ", " << a << ", " << b << ";\n";
        return r;
      }
      case ExprOp::BIT_OR: {
        // composeFloatToBfloat16Bits' NaN-selected-bits operand,
        // composeRoundToOddIntegerToFloat's odd-bit set (ADR-0154).
        const std::string r = ptxAllocContainer(*ra, containerBits);
        *out << "    or." << ptxBClass(containerBits) << " " << r << ", " << a << ", " << b << ";\n";
        return r;
      }
      case ExprOp::ADD: {
        // composeFloatToBfloat16Bits' RNE rounding bias, composeRoundToOdd
        // IntegerToFloat's exponent rebias (ADR-0154): PTX add wraps mod
        // 2^bits natively, the same two's-complement contract SUB already
        // relies on below.
        const std::string r = ptxAllocContainer(*ra, containerBits);
        const char* variant = isSigned ? ptxSVariant(containerBits) : ptxUVariant(containerBits);
        *out << "    add." << variant << " " << r << ", " << a << ", " << b << ";\n";
        return r;
      }
      case ExprOp::SUB: {
        // composeIntegerQuotient's MIN/-1 branch negates MIN (0 - MIN):
        // PTX sub wraps mod 2^bits natively, well-defined for every bit
        // pattern, exactly the wraparound native's MIN/-1 rule needs.
        const std::string r = ptxAllocContainer(*ra, containerBits);
        const char* variant = isSigned ? ptxSVariant(containerBits) : ptxUVariant(containerBits);
        *out << "    sub." << variant << " " << r << ", " << a << ", " << b << ";\n";
        return r;
      }
      case ExprOp::DIV: {
        // The composition pre-replaces a zero or (signed MIN)/-1 divisor
        // before this ever runs, so div never sees either guarded case --
        // same precondition ptxDiv's deleted hand-rolled guard relied on.
        const std::string r = ptxAllocContainer(*ra, containerBits);
        const char* variant = isSigned ? ptxSVariant(containerBits) : ptxUVariant(containerBits);
        *out << "    div." << variant << " " << r << ", " << a << ", " << b << ";\n";
        return r;
      }
      case ExprOp::SHL:
      case ExprOp::SHR: {
        // PTX's shl/shr always take their shift-amount as .u32 regardless
        // of the shifted operand's width (PTX ISA 9.7.2): convert a
        // narrower/wider register count first; an immediate count (the
        // fixed carrier-wrap shift amount composeIntegerWrap builds via
        // constant()) needs no conversion -- ptxas accepts it as-is.
        std::string count = b;
        if (containerBits != 32 && !ptx_text::isImmediate(b)) {
          count = ra->allocRaw32();
          *out << "    cvt.u32." << ptxUVariant(containerBits) << " " << count << ", " << b << ";\n";
        }
        const std::string r = ptxAllocContainer(*ra, containerBits);
        if (op == ExprOp::SHL) {
          *out << "    shl." << ptxBClass(containerBits) << " " << r << ", " << a << ", " << count << ";\n";
        } else {
          const char* variant = isSigned ? ptxSVariant(containerBits) : ptxUVariant(containerBits);
          *out << "    shr." << variant << " " << r << ", " << a << ", " << count << ";\n";
        }
        return r;
      }
      default:
        THROW_EXCEPTION("PtxConvLane: binary() op not supported");
        return {};
    }
  }

  Value compare(ExprOp op, const Value& a, const Value& b, DataType type) const {
    int bits = 0;
    bool isSigned = true;
    const bool isInt = ptxIntegerComputeType(type, bits, isSigned);
    const std::string typeSuffix = isInt
        ? std::string(isSigned ? ptxSVariant(ptxContainerBits(bits)) : ptxUVariant(ptxContainerBits(bits)))
        : std::string(type == DataType::DOUBLE ? "f64" : "f32");
    const std::string p = ra->allocPred();
    *out << "    setp." << ptxRelation(op, !isInt) << "." << typeSuffix << " " << p << ", " << a << ", " << b
         << ";\n";
    return p;
  }

  Value select(const Value& p, const Value& a, const Value& b, DataType type) const {
    if (type == DataType::BOOL) {
      // composeRoundToOddDoubleToFloat's "overshot" (ADR-0154): `a`/`b` are
      // themselves truth values here -- this lane's own .pred registers,
      // the same representation compare()/logical() return -- and PTX's
      // selp has no predicate-typed variant, so p ? a : b is built from
      // predicate boolean algebra instead of a selp instruction.
      const std::string notP = ra->allocPred();
      const std::string pa = ra->allocPred();
      const std::string nb = ra->allocPred();
      const std::string r = ra->allocPred();
      *out << "    not.pred " << notP << ", " << p << ";\n";
      *out << "    and.pred " << pa << ", " << p << ", " << a << ";\n";
      *out << "    and.pred " << nb << ", " << notP << ", " << b << ";\n";
      *out << "    or.pred " << r << ", " << pa << ", " << nb << ";\n";
      return r;
    }
    const char* suffix = nullptr;
    const std::string r = ptxAllocTyped(*ra, type, suffix);
    *out << "    selp." << suffix << " " << r << ", " << a << ", " << b << ", " << p << ";\n";
    return r;
  }

  // composeRoundToOddIntegerToFloat's sign restoration (ADR-0154): the
  // ConversionLane contract's NEG, float only -- its only caller here always
  // negates a FLOAT32 magnitude.
  Value unary(ExprOp op, const Value& x, DataType type) const {
    if (op != ExprOp::NEG || (type != DataType::FLOAT32 && type != DataType::DOUBLE))
      THROW_EXCEPTION("PtxConvLane: unary() op not supported");
    const bool isDouble = type == DataType::DOUBLE;
    const std::string r = isDouble ? ra->allocDouble() : ra->allocFloat();
    *out << "    neg." << (isDouble ? "f64" : "f32") << " " << r << ", " << x << ";\n";
    return r;
  }

  Value logical(ExprOp op, const Value& a, const Value& b) const {
    const std::string p = ra->allocPred();
    *out << "    " << (op == ExprOp::OR ? "or" : "and") << ".pred " << p << ", " << a << ", " << b << ";\n";
    return p;
  }
};

// Re-sign/zero-extends an 8-bit compute value's raw 16-bit container result
// back to canonical form after every op (cheap and unconditional, rather
// than relying on a delicate per-op self-maintenance proof -- see the doc
// above); a no-op for 16/32/64-bit compute, whose container IS the real
// width (composeIntegerWrap's own identity case).
inline std::string ptxFinishInt(std::ostringstream& out, PtxRegAlloc& ra, int bits, bool isSigned,
                                 const std::string& v) {
  PtxConvLane conv{&out, &ra};
  const DataType type = sd::kernelspec::integerDataType(bits, isSigned);
  const DataType carrier = sd::kernelspec::integerDataType(ptxContainerBits(bits), isSigned);
  const std::string result = sd::kernelspec::composeIntegerWrap(conv, v, type, carrier);
  // Record the integer type at its source, while the region that computed it is still bound:
  // ptxValueType answers only a register whose producer recorded its type (any other THROWs),
  // so a reduce_long count's INT64 partial (summed in the position region) reaches the block
  // exchange as the INT64 it is, never as whichever ambient type the region bound when the
  // exchange asks.
  if (!ptx_text::isImmediate(result) && ra.storageType(result) == DataType::UNKNOWN) ra.storageTypes[result] = type;
  return result;
}

// ── raw tensor / scratch access ─────────────────────────────────────────────
//
// The element at `elementOffset` (a .b64 register, in elements) of the global
// buffer whose cvta'd base register is `base`, in the register class its
// storage `dtype` is held in: f32 / f64, raw .b16 for HALF / BFLOAT16 and FP8
// byte codes, the INTEGRAL container for the integers, and a BOOL's byte
// converted at once to the f32-truthy 0.0 / 1.0 every BOOL value of this lane
// holds. The caller owns widening it to compute width (WIDEN).
inline std::string ptxLoadRawAtOffset(std::ostringstream& out, PtxRegAlloc& ra, const std::string& base,
                                      const std::string& elementOffset, DataType dtype, std::string& reason) {
  switch (dtype) {
    case DataType::FLOAT32: {
      const std::string reg = ra.allocFloat();
      out << "    shl.b64 adr0, " << elementOffset << ", 2;\n";
      out << "    add.s64 adr0, " << base << ", adr0;\n";
      out << "    ld.global." << sd::kernelspec::ptxMemorySuffix(dtype) << " " << reg << ", [adr0];\n";
      return reg;
    }
    case DataType::DOUBLE: {
      const std::string reg = ra.allocDouble();
      out << "    shl.b64 adr0, " << elementOffset << ", 3;\n";
      out << "    add.s64 adr0, " << base << ", adr0;\n";
      out << "    ld.global." << sd::kernelspec::ptxMemorySuffix(dtype) << " " << reg << ", [adr0];\n";
      return reg;
    }
    case DataType::BOOL: {
      const std::string byte = ra.allocRaw16();
      const std::string pr = ra.allocPred();
      const std::string f = ra.allocFloat();
      out << "    add.s64 adr0, " << base << ", " << elementOffset << ";\n";
      out << "    ld.global." << sd::kernelspec::ptxMemorySuffix(dtype) << " " << byte << ", [adr0];\n";
      out << "    setp.ne.u16 " << pr << ", " << byte << ", 0;\n";
      out << "    selp.f32 " << f << ", " << kOne << ", " << kZero << ", " << pr << ";\n";
      return f;
    }
    default: break;
  }
  // Every remaining stored kind (INT8, the UINT8 / FP8 byte codes, and every
  // 16/32/64-bit integer) loads a raw register sized by storageBits -- the
  // one ElementTypeTable width (ADR-0154), not a per-DataType enumeration.
  // The ld suffix (s8 for INT8, u8 for UINT8/FP8, b16/b32/b64 otherwise) is
  // ptxMemorySuffix, the same one source ptxStoreRawAtOffset's suffix reads.
  const sd::kernelspec::ElementTypeInfo& info = sd::kernelspec::elementTypeInfo(dtype);
  switch (info.storageBits) {
    case 8: {
      const std::string rs = ra.allocRaw16();
      out << "    add.s64 adr0, " << base << ", " << elementOffset << ";\n";
      out << "    ld.global." << sd::kernelspec::ptxMemorySuffix(dtype) << " " << rs << ", [adr0];\n";
      return rs;
    }
    case 16: {
      const std::string rs = ra.allocRaw16();
      out << "    shl.b64 adr0, " << elementOffset << ", 1;\n";
      out << "    add.s64 adr0, " << base << ", adr0;\n";
      out << "    ld.global." << sd::kernelspec::ptxMemorySuffix(dtype) << " " << rs << ", [adr0];\n";
      return rs;
    }
    case 32: {
      const std::string rb = ra.allocRaw32();
      out << "    shl.b64 adr0, " << elementOffset << ", 2;\n";
      out << "    add.s64 adr0, " << base << ", adr0;\n";
      out << "    ld.global." << sd::kernelspec::ptxMemorySuffix(dtype) << " " << rb << ", [adr0];\n";
      return rb;
    }
    case 64: {
      const std::string rq = ra.allocRaw64();
      out << "    shl.b64 adr0, " << elementOffset << ", 3;\n";
      out << "    add.s64 adr0, " << base << ", adr0;\n";
      out << "    ld.global." << sd::kernelspec::ptxMemorySuffix(dtype) << " " << rq << ", [adr0];\n";
      return rq;
    }
    default:
      reason = "PtxExprLane: a load of " + DataTypeUtils::asString(dtype) + ", which PTX generation does not type";
      return "";
  }
}

// The inverse of ptxLoadRawAtOffset: `value` is a register of the class
// ptxLoadRawAtOffset returns for `dtype` (BOOL: the f32-truthy register,
// re-tested and narrowed to a raw byte; FP8: the unchanged UINT8 code).
inline void ptxStoreRawAtOffset(std::ostringstream& out, PtxRegAlloc& ra, const std::string& base,
                                const std::string& elementOffset, const std::string& value, DataType dtype,
                                std::string& reason) {
  switch (dtype) {
    case DataType::FLOAT32:
      out << "    shl.b64 adr0, " << elementOffset << ", 2;\n";
      out << "    add.s64 adr0, " << base << ", adr0;\n";
      out << "    st.global." << sd::kernelspec::ptxMemorySuffix(dtype) << " [adr0], " << value << ";\n";
      return;
    case DataType::DOUBLE:
      out << "    shl.b64 adr0, " << elementOffset << ", 3;\n";
      out << "    add.s64 adr0, " << base << ", adr0;\n";
      out << "    st.global." << sd::kernelspec::ptxMemorySuffix(dtype) << " [adr0], " << value << ";\n";
      return;
    case DataType::BOOL: {
      const std::string p = ra.allocPred();
      const std::string byte = ra.allocRaw16();
      out << "    setp.neu.f32 " << p << ", " << value << ", " << kZero << ";\n";
      out << "    selp.u16 " << byte << ", 1, 0, " << p << ";\n";
      out << "    add.s64 adr0, " << base << ", " << elementOffset << ";\n";
      out << "    st.global." << sd::kernelspec::ptxMemorySuffix(dtype) << " [adr0], " << byte << ";\n";
      return;
    }
    default: break;
  }
  // Every remaining stored kind (INT8, the UINT8 / FP8 byte codes, and every
  // 16/32/64-bit integer) stores through an address sized by storageBits --
  // the one ElementTypeTable width (ADR-0154) -- with its st suffix from
  // ptxMemorySuffix (s8 for INT8, u8 for UINT8/FP8, b16/b32/b64 otherwise),
  // never a per-DataType enumeration or a hand-rolled INT8 ternary.
  const sd::kernelspec::ElementTypeInfo& info = sd::kernelspec::elementTypeInfo(dtype);
  switch (info.storageBits) {
    case 8:
      out << "    add.s64 adr0, " << base << ", " << elementOffset << ";\n";
      out << "    st.global." << sd::kernelspec::ptxMemorySuffix(dtype) << " [adr0], " << value << ";\n";
      return;
    case 16:
      out << "    shl.b64 adr0, " << elementOffset << ", 1;\n";
      out << "    add.s64 adr0, " << base << ", adr0;\n";
      out << "    st.global." << sd::kernelspec::ptxMemorySuffix(dtype) << " [adr0], " << value << ";\n";
      return;
    case 32:
      out << "    shl.b64 adr0, " << elementOffset << ", 2;\n";
      out << "    add.s64 adr0, " << base << ", adr0;\n";
      out << "    st.global." << sd::kernelspec::ptxMemorySuffix(dtype) << " [adr0], " << value << ";\n";
      return;
    case 64:
      out << "    shl.b64 adr0, " << elementOffset << ", 3;\n";
      out << "    add.s64 adr0, " << base << ", adr0;\n";
      out << "    st.global." << sd::kernelspec::ptxMemorySuffix(dtype) << " [adr0], " << value << ";\n";
      return;
    default:
      reason = "PtxExprLane: a store of " + DataTypeUtils::asString(dtype) + ", which PTX generation does not type";
      return;
  }
}

// ── leaves ──────────────────────────────────────────────────────────────────

inline std::string ptxInput(PtxExprLane& lane, const Args& args) {
  return lane.inputs[static_cast<size_t>(args.node.index)];
}
// A literal the walk resolved (ExprLiteral), materialized into a typed
// register: an integer's exact bits in the container PTX holds its type in
// (BOOL as a byte, IntegralHolding oneBitTruth=false), a float in the current
// compute width. A register, never an immediate: an immediate carries no
// width, so every consumer would have to re-derive one (a comparison, a
// truthiness test, a scoped node's conversion). A literal in a type other than
// the bound compute (the INT64 position carrier) records it, so a consumer in
// another region converts its bits as that type.
inline std::string ptxLiteralValue(PtxExprLane& lane, const kernelspec::ExprLiteral& literal) {
  const char* suffix = nullptr;
  if (literal.integral) {
    const kernelspec::IntegralHolding holding = kernelspec::integralHoldingOf(literal.type, false);
    const DataType heldType = sd::kernelspec::integerDataType(holding.bits, holding.isSigned);
    const std::string r = ptxAllocTyped(*lane.ra, heldType, suffix);
    *lane.out << "    mov." << suffix << " " << r << ", " << ptxIntLiteral(holding.bits, holding.isSigned, literal.bits)
              << ";\n";
    // Record the actual integer register class (UINT8/.b16 for BOOL, never DataType::BOOL which
    // ptxCastStorage treats as an .f32 register), and mark BOOL literals in truthValues so
    // exprValueType still reports BOOL.
    lane.ra->storageTypes[r] = heldType;
    if (literal.type == DataType::BOOL) lane.ra->truthValues.insert(r);
    return r;
  }
  const std::string r = ptxAllocTyped(*lane.ra, lane.floatCompute, suffix);
  *lane.out << "    mov." << suffix << " " << r << ", " << (lane.computesDouble() ? ptxF64(literal.value) : ptxF32(literal.value))
            << ";\n";
  return r;
}

inline std::string ptxConstant(PtxExprLane& lane, const Args& args) {
  return ptxLiteralValue(lane, args.resolvedLiteral());
}

// ── exact unary primitives ───────────────────────────────────────────────────

inline std::string ptxNeg(PtxExprLane& lane, const Args& args) {
  if (lane.integral) {
    std::ostringstream& out = *lane.out;
    PtxRegAlloc& ra = *lane.ra;
    const int containerBits = ptxContainerBits(lane.integerBits);
    const std::string r = ptxAllocContainer(ra, containerBits);
    out << "    neg." << ptxSVariant(containerBits) << " " << r << ", " << *args.a << ";\n";
    return ptxFinishInt(out, ra, lane.integerBits, lane.computeSigned, r);
  }
  if (lane.computesDouble()) {
    const std::string r = lane.ra->allocDouble();
    *lane.out << "    neg.f64 " << r << ", " << *args.a << ";\n";
    return r;
  }
  const std::string r = lane.ra->allocFloat();
  *lane.out << "    neg.f32 " << r << ", " << *args.a << ";\n";
  return r;
}
inline std::string ptxAbs(PtxExprLane& lane, const Args& args) {
  if (lane.integral) {
    if (!lane.computeSigned) return *args.a;
    std::ostringstream& out = *lane.out;
    PtxRegAlloc& ra = *lane.ra;
    // |MIN| is MIN (sd_abs<T, T>), but ptxas optimizes compares of an abs.sN
    // result as if it were never negative (it dropped `abs(x) < 0` and a whole
    // -|x| < -c select). max.sN(x, -x) is the same two's-complement value and
    // ptxas keeps its compares; the managed LLVM's NVPTX ABS expansion emits
    // the same form (SD_NVPTX_ABS_EXPAND_V1).
    const int containerBits = ptxContainerBits(lane.integerBits);
    const std::string negated = ptxAllocContainer(ra, containerBits);
    out << "    neg." << ptxSVariant(containerBits) << " " << negated << ", " << *args.a << ";\n";
    const std::string r = ptxAllocContainer(ra, containerBits);
    out << "    max." << ptxSVariant(containerBits) << " " << r << ", " << *args.a << ", " << negated << ";\n";
    return ptxFinishInt(out, ra, lane.integerBits, lane.computeSigned, r);
  }
  if (lane.computesDouble()) {
    const std::string r = lane.ra->allocDouble();
    *lane.out << "    abs.f64 " << r << ", " << *args.a << ";\n";
    return r;
  }
  const std::string r = lane.ra->allocFloat();
  *lane.out << "    abs.f32 " << r << ", " << *args.a << ";\n";
  return r;
}
inline std::string ptxSqrt(PtxExprLane& lane, const Args& args) {
  if (lane.integral) {
    THROW_EXCEPTION("PtxExprLane: SQRT has no INTEGRAL-compute mapping (no current KernelSpec row needs it)");
    return {};
  }
  if (lane.computesDouble()) {
    const std::string r = lane.ra->allocDouble();
    *lane.out << "    sqrt.rn.f64 " << r << ", " << *args.a << ";\n";
    return r;
  }
  const std::string r = lane.ra->allocFloat();
  *lane.out << "    sqrt.rn.f32 " << r << ", " << *args.a << ";\n";
  return r;
}
// Under INTEGRAL compute (KernelExpr.h's integral contract and
// exprOpHasIntegralMeaning()): FLOOR is the identity on an already-integer
// value -- mirrors TritonKernelExprLane.cpp's kexprExact FLOOR/CEIL case and
// native's generic p_floor<T> template (math/platformmath.h), which every
// integer T falls through to unspecialized (returns its argument unchanged).
inline std::string ptxFloor(PtxExprLane& lane, const Args& args) {
  if (lane.integral) return *args.a;
  if (lane.computesDouble()) {
    const std::string r = lane.ra->allocDouble();
    *lane.out << "    cvt.rmi.f64.f64 " << r << ", " << *args.a << ";\n";
    return r;
  }
  const std::string r = lane.ra->allocFloat();
  *lane.out << "    cvt.rmi.f32.f32 " << r << ", " << *args.a << ";\n";
  return r;
}
// Identity under INTEGRAL compute -- see ptxFloor's comment above; same
// contract, same native p_ceil<T> template fallback.
inline std::string ptxCeil(PtxExprLane& lane, const Args& args) {
  if (lane.integral) return *args.a;
  if (lane.computesDouble()) {
    const std::string r = lane.ra->allocDouble();
    *lane.out << "    cvt.rpi.f64.f64 " << r << ", " << *args.a << ";\n";
    return r;
  }
  const std::string r = lane.ra->allocFloat();
  *lane.out << "    cvt.rpi.f32.f32 " << r << ", " << *args.a << ";\n";
  return r;
}
// Identity under INTEGRAL compute -- see ptxFloor's comment above; same
// contract, same native p_rint<T> (sd_rint delegates to p_rint<X>, whose
// generic template is the unspecialized identity for every integer X).
inline std::string ptxRint(PtxExprLane& lane, const Args& args) {
  if (lane.integral) return *args.a;
  // Round to nearest, ties to even — PTX's cvt.rni is exactly RINT.
  if (lane.computesDouble()) {
    const std::string r = lane.ra->allocDouble();
    *lane.out << "    cvt.rni.f64.f64 " << r << ", " << *args.a << ";\n";
    return r;
  }
  const std::string r = lane.ra->allocFloat();
  *lane.out << "    cvt.rni.f32.f32 " << r << ", " << *args.a << ";\n";
  return r;
}
// Identity under INTEGRAL compute -- see ptxFloor's comment above. TRUNC is
// what truncateDivEquation/truncateModEquation (KernelSpecOpTable.cpp) wrap
// their already-integer DIV/MUL/SUB operands in for truncatediv/reversemod's
// INTEGRAL signatures, so this is a live, exercised path, not only a
// theoretical one like ptxSqrt/ptxLibmCall's INTEGRAL throws below.
inline std::string ptxTrunc(PtxExprLane& lane, const Args& args) {
  if (lane.integral) return *args.a;
  if (lane.computesDouble()) {
    const std::string r = lane.ra->allocDouble();
    *lane.out << "    cvt.rzi.f64.f64 " << r << ", " << *args.a << ";\n";
    return r;
  }
  const std::string r = lane.ra->allocFloat();
  *lane.out << "    cvt.rzi.f32.f32 " << r << ", " << *args.a << ";\n";
  return r;
}
// Rounds a compute-precision (.f32/.f64 register) intermediate to the op's
// actual storage width and back, the same way native's own per-element
// functor rounds an intermediate to T before continuing (e.g. GELU,
// hardSigmoid, log1p's pole, softsign, rsqrt, mod, squared_difference all
// wrap the exact spot native rounds in a KernelSpec-shared storageRound()
// node). KernelComputeType::NATIVE_FLOAT means compute is FLOAT32 for HALF,
// BFLOAT16 *and* FLOAT32 storage alike, so lane.computesDouble() alone cannot
// tell a true no-op (FLOAT32 storage) from a real narrowing (HALF/BFLOAT16
// storage) -- only lane.storage (bindTypes, from LaneTypes::storage) can.
// DOUBLE storage is always a no-op (compute is DOUBLE too under
// NATIVE_FLOAT). FLOAT32 storage is a no-op under FLOAT32 compute, and the
// float-narrow-then-widen round-trip via an explicit cvt pair (PTX has no
// implicit narrowing) covers the FLOAT32-storage/DOUBLE-compute case -- a
// fused-chain member computed in DOUBLE (e.g. floordiv, memberBits == 64)
// whose shared chain storage is FLOAT32. A plain cvt.rn.f32.f64 (not
// round-to-odd) is correct there because nothing narrows the float further
// afterward -- the same single-rounding contract static_cast<float>(double)
// has.
// HALF/BFLOAT16 storage is the same fused-chain scenario one narrowing step
// further: KernelSpecFusedMembers.cpp's `chain = storageRound(...)` wraps
// EVERY member's result, including a DOUBLE-scope member's, and
// ptxNodePolicy converts args.a to the type the typed plan reads it in, that
// member's own scope width (lane.computesDouble()), before this statement ever
// runs -- so args.a is a .f64 register whenever lane.computesDouble() is set,
// never implicitly a .f32 one. composeNarrowFloat narrows such an operand through the round-to-odd
// float intermediate float16.h/bfloat16.h's own operator=(double) uses, so
// the 16-bit result is one correctly rounded conversion, and the widen back
// returns a register of this node's own scope width.
// An unscoped node reads its operand in the type the typed plan holds it in
// (ExprStatementArgs::operandTypeOf): wider than lane.floatCompute where a
// 64-bit scope's value leaves through the barrier (affine_grid's coordinate,
// SpatialTransformStageHooks.h). composeStorageRoundFrom rounds from that
// type and returns a register of lane.floatCompute, the type the plan holds
// the node in.
inline std::string ptxStorageRound(PtxExprLane& lane, const Args& args) {
  // Pure passthrough under INTEGRAL compute (storage == compute).
  if (lane.integral) return *args.a;
  const DataType held = args.operandTypeOf(0) != DataType::UNKNOWN ? args.operandTypeOf(0) : lane.floatCompute;
  // An integer / BOOL T intermediate under float compute (a random program
  // over an integer or BOOL output): the shared composeStorageRound's
  // conversion into T and back, the reference lane's round trip.
  const sd::kernelspec::ElementTypeInfo& storage = sd::kernelspec::elementTypeInfo(lane.storage);
  if (storage.isInteger() || storage.isBool()) {
    PtxConvLane conv{lane.out, lane.ra};
    return sd::kernelspec::composeStorageRoundFrom(conv, *args.a, held, lane.storage, lane.floatCompute);
  }
  // The shared composeStorageRoundFrom (ConversionCompositions.h): one
  // composeNarrowFloat rounding, then PtxConvLane::convert's exact widen back
  // to this node's own compute width.
  switch (lane.storage) {
    case DataType::HALF:
    case DataType::BFLOAT16:
    case DataType::FLOAT32:
    case DataType::DOUBLE: {
      PtxConvLane conv{lane.out, lane.ra};
      return sd::kernelspec::composeStorageRoundFrom(conv, *args.a, held, lane.storage, lane.floatCompute);
    }
    default:
      THROW_EXCEPTION("PtxExprLane: STORAGE_ROUND of an unsupported storage dtype");
      return {};
  }
}
// Identity under INTEGRAL compute -- see ptxFloor's comment above; same
// contract, same native p_round<T> generic-template fallback.
inline std::string ptxRound(PtxExprLane& lane, const Args& args) {
  if (lane.integral) return *args.a;
  // roundf: half away from zero. t = trunc(x); x - t is exact; step away
  // from zero by one when |x - t| >= 0.5. Ported verbatim from the deleted
  // emitPtxUnaryOp "round" case.
  std::ostringstream& out = *lane.out;
  PtxRegAlloc& ra = *lane.ra;
  const std::string& x = *args.a;
  if (lane.computesDouble()) {
    const std::string t = ra.allocDouble();
    const std::string fr = ra.allocDouble();
    const std::string afr = ra.allocDouble();
    const std::string unit = ra.allocDouble();
    const std::string one = ra.allocDouble();
    const std::string up = ra.allocDouble();
    const std::string r = ra.allocDouble();
    out << "    cvt.rzi.f64.f64 " << t << ", " << x << ";\n";
    out << "    sub.rn.f64 " << fr << ", " << x << ", " << t << ";\n";
    out << "    abs.f64 " << afr << ", " << fr << ";\n";
    out << "    mov.f64 " << unit << ", " << kOne64 << ";\n";
    out << "    copysign.f64 " << one << ", " << x << ", " << unit << ";\n";
    out << "    add.rn.f64 " << up << ", " << t << ", " << one << ";\n";
    emitSelectF64(out, ra, r, "ge", afr, kHalf64, up, t);
    return r;
  }
  const std::string t = ra.allocFloat();
  const std::string fr = ra.allocFloat();
  const std::string afr = ra.allocFloat();
  const std::string unit = ra.allocFloat();
  const std::string one = ra.allocFloat();
  const std::string up = ra.allocFloat();
  const std::string r = ra.allocFloat();
  out << "    cvt.rzi.f32.f32 " << t << ", " << x << ";\n";
  out << "    sub.rn.f32 " << fr << ", " << x << ", " << t << ";\n";
  out << "    abs.f32 " << afr << ", " << fr << ";\n";
  out << "    mov.f32 " << unit << ", " << kOne << ";\n";
  out << "    copysign.f32 " << one << ", " << x << ", " << unit << ";\n";
  out << "    add.rn.f32 " << up << ", " << t << ", " << one << ";\n";
  emitSelect(out, ra, r, "ge", afr, "0f3F000000", up, t);
  return r;
}

// Splices a call to PtxLibmModule's wrapper for args.node.op into the
// kernel's own PTX text. Every call site is its own `{ }` block (PTX's
// standard ABI pattern for calling a separately-defined .func with scalar
// parameters): declare fresh .param space, store the operand(s) into it,
// call.uni, load the return value out. Register names are block-scoped by
// PtxRegAlloc::allocCallSite, so distinct call sites to the same symbol
// (or different symbols) never collide even inside one kernel.
//
// The symbol called is ptxLibmFunctionFor(args.node.op,
// lane.computesDouble())'s own `symbol` field -- the single source of truth
// ptxModuleSource's splice also reads, so the call site and the spliced
// definition can never name different things. ptxLibmCallOf names the libm
// op explicitly, for a primitive whose wide case is another op's libm call.
inline std::string ptxLibmCallOf(PtxExprLane& lane, ExprOp op, const Args& args) {
  if (lane.integral) {
    THROW_EXCEPTION("PtxExprLane: this op has no INTEGRAL-compute mapping (no current KernelSpec row needs it)");
    return {};
  }
  if (lane.libmUsed == nullptr) {
    THROW_EXCEPTION("PtxExprLane: ptxLibmCall invoked without a libmUsed accumulator bound");
    return {};
  }
  const PtxLibmFunction& fn = ptxLibmFunctionFor(op, lane.computesDouble());
  lane.libmUsed->emplace_back(op, lane.computesDouble());
  std::ostringstream& out = *lane.out;
  PtxRegAlloc& ra = *lane.ra;
  const char* W = lane.computesDouble() ? "f64" : "f32";
  const std::string r = lane.computesDouble() ? ra.allocDouble() : ra.allocFloat();
  const int call = ra.allocCallSite();
  out << "    {\n";
  out << "    .param ." << W << " retval" << call << ";\n";
  out << "    .param ." << W << " param" << call << "_0;\n";
  out << "    st.param." << W << " [param" << call << "_0], " << *args.a << ";\n";
  if (fn.arity == 2) {
    out << "    .param ." << W << " param" << call << "_1;\n";
    out << "    st.param." << W << " [param" << call << "_1], " << *args.b << ";\n";
    out << "    call.uni (retval" << call << "), " << fn.symbol << ", (param" << call << "_0, param" << call
        << "_1);\n";
  } else {
    out << "    call.uni (retval" << call << "), " << fn.symbol << ", (param" << call << "_0);\n";
  }
  out << "    ld.param." << W << " " << r << ", [retval" << call << "];\n";
  out << "    }\n";
  return r;
}

inline std::string ptxLibmCall(PtxExprLane& lane, const Args& args) {
  return ptxLibmCallOf(lane, args.node.op, args);
}

// FAST_EXP_APPROX (KernelExpr.h): __expf's own lowering, a log2(e) multiply
// then ex2.approx.f32 (no .ftz: the native build and NVRTC run --ftz=false);
// at 64-bit compute the exact EXP libm call.
inline std::string ptxFastExpApprox(PtxExprLane& lane, const Args& args) {
  if (lane.integral) {
    THROW_EXCEPTION("PtxExprLane: FAST_EXP_APPROX has no INTEGRAL-compute mapping");
    return {};
  }
  if (lane.computesDouble()) return ptxLibmCallOf(lane, ExprOp::EXP, args);
  const std::string scaled = lane.ra->allocFloat();
  // kLog2EF64 (KernelExprMath.h) is the single-source log2(e), the same
  // value SpirvExprLane.h's emitFastExpApprox narrows to f32 -- no lane
  // re-derives its own digits.
  *lane.out << "    mul.f32 " << scaled << ", " << *args.a << ", " << ptxF32(sd::kernelspec::kLog2EF64) << ";\n";
  const std::string r = lane.ra->allocFloat();
  *lane.out << "    ex2.approx.f32 " << r << ", " << scaled << ";\n";
  return r;
}

// ── binary primitives ────────────────────────────────────────────────────────

inline std::string ptxMul(PtxExprLane& lane, const Args& args) {
  if (lane.integral) {
    std::ostringstream& out = *lane.out;
    PtxRegAlloc& ra = *lane.ra;
    const int containerBits = ptxContainerBits(lane.integerBits);
    const std::string r = ptxAllocContainer(ra, containerBits);
    out << "    mul.lo." << ptxSVariant(containerBits) << " " << r << ", " << *args.a << ", " << *args.b << ";\n";
    return ptxFinishInt(out, ra, lane.integerBits, lane.computeSigned, r);
  }
  if (lane.computesDouble()) {
    const std::string r = lane.ra->allocDouble();
    *lane.out << "    mul.rn.f64 " << r << ", " << *args.a << ", " << *args.b << ";\n";
    return r;
  }
  const std::string r = lane.ra->allocFloat();
  *lane.out << "    mul.rn.f32 " << r << ", " << *args.a << ", " << *args.b << ";\n";
  return r;
}
// Divide-by-zero -> 0; signed MIN/-1 -> MIN: ConversionCompositions.h's
// composeIntegerQuotient, the one definition this lane now shares with
// every other lane's INTEGRAL DIV instead of its own hand-rolled copy of
// the same guard (divide-by-zero and signed MIN/-1 are both
// unspecified-but-no-fault on NVIDIA hardware, unlike an x86 trap, but the
// composition pre-replaces the divisor before the real div anyway, so
// div.{s,u} here never actually sees either bad case).
inline std::string ptxDiv(PtxExprLane& lane, const Args& args) {
  if (lane.integral) {
    PtxConvLane conv{lane.out, lane.ra};
    const DataType type = sd::kernelspec::integerDataType(lane.integerBits, lane.computeSigned);
    const std::string r = sd::kernelspec::composeIntegerQuotient(conv, *args.a, *args.b, type);
    return ptxFinishInt(*lane.out, *lane.ra, lane.integerBits, lane.computeSigned, r);
  }
  if (lane.computesDouble()) {
    const std::string r = lane.ra->allocDouble();
    *lane.out << "    div.rn.f64 " << r << ", " << *args.a << ", " << *args.b << ";\n";
    return r;
  }
  const std::string r = lane.ra->allocFloat();
  *lane.out << "    div.rn.f32 " << r << ", " << *args.a << ", " << *args.b << ";\n";
  return r;
}

// ── integer-only binary primitives (INTEGRAL compute) ───────────────────

inline std::string ptxBitNot(PtxExprLane& lane, const Args& args) {
  if (!lane.integral) {
    THROW_EXCEPTION("PtxExprLane: BIT_NOT is INTEGRAL-only");
    return {};
  }
  std::ostringstream& out = *lane.out;
  PtxRegAlloc& ra = *lane.ra;
  const int containerBits = ptxContainerBits(lane.integerBits);
  const std::string r = ptxAllocContainer(ra, containerBits);
  out << "    not." << ptxBClass(containerBits) << " " << r << ", " << *args.a << ";\n";
  return ptxFinishInt(out, ra, lane.integerBits, lane.computeSigned, r);
}

inline std::string ptxBitwise(PtxExprLane& lane, const Args& args) {
  if (!lane.integral) {
    THROW_EXCEPTION("PtxExprLane: BIT_AND/OR/XOR are INTEGRAL-only");
    return {};
  }
  const char* op = nullptr;
  switch (args.node.op) {
    case ExprOp::BIT_AND: op = "and"; break;
    case ExprOp::BIT_OR: op = "or"; break;
    case ExprOp::BIT_XOR: op = "xor"; break;
    default:
      THROW_EXCEPTION("PtxExprLane: op is not a bitwise binary op");
      return {};
  }
  std::ostringstream& out = *lane.out;
  PtxRegAlloc& ra = *lane.ra;
  const int containerBits = ptxContainerBits(lane.integerBits);
  const std::string r = ptxAllocContainer(ra, containerBits);
  out << "    " << op << "." << ptxBClass(containerBits) << " " << r << ", " << *args.a << ", " << *args.b
      << ";\n";
  return ptxFinishInt(out, ra, lane.integerBits, lane.computeSigned, r);
}

// SHL/SHR: count b is itself a T-typed value (the ExprGraph has no separate
// shift-count type). ConversionCompositions.h's composeIntegerShift is the
// one definition of kernelspec::kspecIntegerShift's sibling rule
// (KernelExprMlirEmitter.h) this lane now shares instead of its own
// hand-rolled copy: a count >= bits is poison in C/CUDA, so the composition
// always shifts by a pre-clamped in-range count and only then selects 0 for
// SHL/unsigned SHR, or relies on a signed SHR's clamp-to-(bits-1) already
// being the correct all-0s/all-1s fill for any out-of-range count. PTX's
// shl/shr themselves still need their shift-amount forced to .u32
// (PTX ISA 9.7.2, independent of the shifted operand's own width) --
// PtxConvLane::binary does that conversion right at the instruction.
inline std::string ptxShift(PtxExprLane& lane, const Args& args) {
  if (!lane.integral) {
    THROW_EXCEPTION("PtxExprLane: SHL/SHR are INTEGRAL-only");
    return {};
  }
  // The value and its count are read in the one integer type the typed plan states for the shift
  // (ExprStatementArgs::operandTypeOf; ptxNodePolicy converted an operand that holds another): the shift
  // runs, and its result wraps, in that type's width and signedness.
  const sd::kernelspec::IntegralHolding holding = sd::kernelspec::integralHoldingOf(args.operandTypeOf(0), false);
  if (!holding.valid())
    THROW_EXCEPTION(("PtxExprLane: " + std::string(kernelspec::exprOpName(args.node.op)) + " reads its operand as " +
                     DataTypeUtils::asString(args.operandTypeOf(0)) + ", which is not an integer")
                        .c_str());
  PtxConvLane conv{lane.out, lane.ra};
  const std::string r =
      sd::kernelspec::composeIntegerShift(conv, *args.a, *args.b, holding.type, args.node.op == ExprOp::SHL);
  return ptxFinishInt(*lane.out, *lane.ra, holding.bits, holding.isSigned, r);
}

// ── ADD/SUB with fma contraction ────────────────────────────────────────────
//
// The walk/pairing itself is lane-neutral (kernelspec::walkFmaSumProduct /
// decideFmaPairing, FmaSumContraction.h, shared with TritonKernelExprLane's
// sumProduct, NvrtcKernelExprLane's nvSumProduct, and VulkanOpLowerings'
// kexprSum) so this lane reproduces the one explicit fma.rn site the
// deleted hand-written dispatch hard-coded per composite op (hard_sigmoid,
// mod), generically, from any KernelSpec body shaped like a product plus (or
// minus) a term. This lane supplies only its own in-scope/transparency
// checks and PTX instruction emission.

// The compute scopes the generated PTX runs a node in: FLOAT32 and DOUBLE, and every integer type -- an
// INTEGRAL scope inside a float walk, e.g. composeFloatBitwiseOperands' INT32 BIT_AND / OR / XOR over float
// storage (KernelExprMath.cpp; native's bitwiseOperand), which TritonKernelExprLane.cpp's tritonScopeSupported
// and MlxKernelExprLane.cpp's MlxComputeScope admit the same way. BOOL is no scope: a truth value has no
// integer arithmetic to run in.
inline bool ptxIntegralScope(DataType type) {
  int bits = 0;
  bool isSigned = true;
  return ptxInteger(type) && ptxIntegerComputeType(type, bits, isSigned);
}
inline bool ptxScopeSupported(DataType type) {
  return type == DataType::FLOAT32 || type == DataType::DOUBLE || ptxIntegralScope(type);
}

// A supported float scope's float type.
inline DataType ptxScopeFloat(DataType type) { return type == DataType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32; }

// `lane` rescoped to the integer node scope `type`: the node runs integral at that type's width and
// signedness (every integral statement reads integral / integerBits / computeSigned / boundType), whatever
// the walk computes in. The float fields stay the walk's: no integral statement reads them.
inline void ptxScopeIntegral(PtxExprLane& lane, DataType type) {
  int bits = 0;
  bool isSigned = true;
  if (!ptxIntegerComputeType(type, bits, isSigned))
    THROW_EXCEPTION(("PtxExprLane: " + DataTypeUtils::asString(type) + " is no integer node scope").c_str());
  lane.integral = true;
  lane.integerBits = bits;
  lane.computeSigned = isSigned;
  lane.boundType = type;
}

// The policy is the shared contractionWalkPolicy. A STORAGE_ROUND astride the
// walk is seen through exactly where ptxStorageRound returns its operand
// unchanged (storageRoundIsIdentity). Elsewhere it is a real narrowing
// boundary: native rounds the product to T before the add/sub (modEquation's
// "a 16-bit T rounds the product first"), so the walk stops there.
inline kernelspec::FmaSumWalkPolicy ptxFmaPolicy(const PtxExprLane& lane) {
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

inline kernelspec::RouteVerdict admitPtxSum(const PtxExprLane& lane, const ExprNode& node) {
  if (lane.integral || node.noContraction) return kernelspec::RouteVerdict();  // No contraction across a materialized boundary.
  return kernelspec::admitFmaSum(*lane.graph, node, ptxFmaPolicy(lane));
}

inline std::string ptxSum(PtxExprLane& lane, const Args& args) {
  std::ostringstream& out = *lane.out;
  PtxRegAlloc& ra = *lane.ra;
  if (lane.integral) {
    const int containerBits = ptxContainerBits(lane.integerBits);
    const std::string r = ptxAllocContainer(ra, containerBits);
    out << "    " << (args.node.op == ExprOp::SUB ? "sub" : "add") << "." << ptxSVariant(containerBits) << " "
        << r << ", " << *args.a << ", " << *args.b << ";\n";
    return ptxFinishInt(out, ra, lane.integerBits, lane.computeSigned, r);
  }
  const bool difference = args.node.op == ExprOp::SUB;
  const kernelspec::FmaSumWalkPolicy policy = ptxFmaPolicy(lane);
  const char* W = lane.computesDouble() ? "f64" : "f32";
  auto allocReg = [&]() { return lane.computesDouble() ? ra.allocDouble() : ra.allocFloat(); };
  const kernelspec::FmaPairing pairing = kernelspec::decideFmaPairing(*lane.graph, args.node, policy);
  if (!pairing.fma) {
    const std::string r = allocReg();
    out << "    " << (difference ? "sub" : "add") << ".rn." << W << " " << r << ", " << *args.a << ", " << *args.b
        << ";\n";
    return r;
  }

  std::string x = args.values[static_cast<size_t>(pairing.multiplicand)];
  const std::string& y = args.values[static_cast<size_t>(pairing.multiplier)];
  if (pairing.negateMultiplicand) {
    const std::string negR = allocReg();
    out << "    neg." << W << " " << negR << ", " << x << ";\n";
    x = negR;
  }
  std::string addend = pairing.productIsLeft ? *args.b : *args.a;
  if (pairing.negateAddend) {
    const std::string negAddend = allocReg();
    out << "    neg." << W << " " << negAddend << ", " << addend << ";\n";
    addend = negAddend;
  }
  const std::string r = allocReg();
  out << "    fma.rn." << W << " " << r << ", " << x << ", " << y << ", " << addend << ";\n";
  return r;
}

// ExprOp::FMA: an explicit single-rounding a*b+c node (contractFmaSumGraph's
// SERIAL_FMA K-step), emitted directly as one fma.rn.<W> instruction -- never
// routed through ptxFmaPolicy/admitPtxSum's ADD(MUL)-pattern walk above,
// which stays reserved for the separate, policy-gated sum/product sites this
// always-fused primitive bypasses (never gated by NativeFmaPolicy).
inline std::string ptxFma(PtxExprLane& lane, const Args& args) {
  std::ostringstream& out = *lane.out;
  PtxRegAlloc& ra = *lane.ra;
  const char* W = lane.computesDouble() ? "f64" : "f32";
  const std::string r = lane.computesDouble() ? ra.allocDouble() : ra.allocFloat();
  out << "    fma.rn." << W << " " << r << ", " << *args.a << ", " << *args.b << ", " << *args.c << ";\n";
  return r;
}

// ExprOp::POSITION_WORD: the destination element's own flat linear output
// index -- the lane's MAP position (PtxExprLane::mapPosition: the innermost
// positions body's .b64 register, else the kernel's row register), so this
// leaf needs no new per-element computation. The word itself is the shared
// Philox counter split (PositionWordComposition.h's composePositionWord over
// PtxConvLane, the one definition CPU-MLIR, Triton, Vulkan, MLX and NVRTC also
// call; ADR-0141 RNG contract, ADR-0126): the untyped .b64 position register
// read as UINT64, word node.index (0 low, 1 high; ExprGraph::validate()
// rejects any other) zero-extended into the INTEGRAL compute type, then this
// lane's narrow-integer carrier wrap (ptxFinishInt), as after every other
// integer composition here. INTEGRAL-only, like MUL_HI: it has no meaning as a
// float, so it is never reached when lane.integral is false.
inline std::string ptxPositionWord(PtxExprLane& lane, const Args& args) {
  if (!lane.integral) {
    THROW_EXCEPTION(
        "PtxExprLane: POSITION_WORD has no FLOAT-compute mapping (INTEGRAL-only leaf, ADR-0141 RNG contract)");
    return {};
  }
  const PtxConvLane conv{lane.out, lane.ra};
  const DataType wordType = sd::kernelspec::integerDataType(lane.integerBits, lane.computeSigned);
  const std::string word =
      sd::kernelspec::composePositionWord(conv, lane.mapPosition(), DataType::UINT64, args.node.index, wordType);
  return ptxFinishInt(*lane.out, *lane.ra, lane.integerBits, lane.computeSigned, word);
}

// ExprOp::OUTPUT_COORD: the destination element's own coordinate along output axis `args.node.index`,
// from the flat position (PtxExprLane::mapPosition) and the output's own RUNTIME stride registers
// (argumentStride -- the same path every stride-dependent op already reads through this lane's own
// HasArgumentStride hook; PTX threads shapes/strides as kernel-runtime register values, never compile-
// time literals, ADR-0134). The output row is FULLY_WRITING (a fresh dense allocation), so stride[axis]
// already IS the divisor term kernelExprPosition derives for a READ, and extent[axis] =
// stride[axis-1] / stride[axis] for axis > 0; axis 0 needs no modulus (mapPosition() is already bounded
// by extent[0] * stride[0]). Converted to the compute type through PtxConvLane::convert, the same shared
// integer<->float conversion every other numeric cast in this lane uses -- never a hand-rolled cvt.
//
// The coordinate itself is a 64-bit register (PtxExprLane::divide / remainder emit div.s64 / rem.s64 over the .b64
// position register into allocRaw64), so under INTEGRAL compute it is converted from UINT64 to the lane's integer
// compute type (integerDataType(integerBits, computeSigned)) BEFORE ptxFinishInt, exactly as the FLOAT branch converts
// it to the float compute type. ptxFinishInt alone cannot do it: composeIntegerWrap is the identity whenever the
// carrier is not narrower than the value, so a 64-bit coordinate would reach a 32-bit consumer (add.s32 rb3, rq2, rb2
// of the INT32 / UINT32 block-rearrange rows) as an rq* operand and ptxas rejects the module. At INT64 / UINT64
// compute the conversion is the same-width mov / identity, so the 64-bit rows are unchanged.
//
// A negative `index` counts from the end (exprOutputCoordAxis resolves it against output 0's own rank,
// which the module binds with its arguments), so outputCoord(-1) reads the last axis at any rank.
// The integer a count leaf (OUTPUT_COORD, OUTPUT_EXTENT) leaves in under INTEGRAL compute: the type the typed plan
// holds the node in (args.held; INT64 for a position, typeExprWalk's position pass) when it is an integer, so the
// count is never wrapped into a narrower compute first (an INT8 row's coordinate 300 is 300, as native's INT64 is),
// else the lane's integer compute. ptxNodePolicy reads each consumer's operand from it in the plan's operand type.
inline DataType ptxCountLeafType(const PtxExprLane& lane, const Args& args) {
  if (args.held != DataType::UNKNOWN && sd::kernelspec::elementTypeInfo(args.held).isInteger()) return args.held;
  return sd::kernelspec::integerDataType(lane.integerBits, lane.computeSigned);
}

inline std::string ptxIndexRegister(PtxExprLane& lane, const std::string& index);

inline std::string ptxOutputCoord(PtxExprLane& lane, const Args& args) {
  const auto& stage = lane.module->stage;
  const bool stated = stage.spaceIsStated();
  if (!stated && lane.module->outputs.empty()) THROW_EXCEPTION("PtxExprLane: OUTPUT_COORD in a kernel that writes no output");
  const bool namedOutput = !stated && stage.part >= 0 && static_cast<size_t>(stage.part) < lane.module->outputs.size();
  const size_t outIdx = namedOutput ? static_cast<size_t>(stage.part) : 0;
  const std::vector<LongType>& shape = stated ? stage.space : lane.module->outputs[outIdx].shape;
  const int axis = sd::kernelspec::exprOutputCoordAxis(args.node.index, shape.size());
  if (axis < 0) THROW_EXCEPTION("PtxExprLane: OUTPUT_COORD axis is outside the output's own rank");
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
  const std::string coordReg = ptxIndexRegister(lane, coordIndex);
  const PtxConvLane conv{lane.out, lane.ra};
  if (lane.integral) {
    const DataType held = ptxCountLeafType(lane, args);
    const sd::kernelspec::ElementTypeInfo& info = sd::kernelspec::elementTypeInfo(held);
    const std::string coord = conv.convert(coordReg, DataType::UINT64, held);
    return ptxFinishInt(*lane.out, *lane.ra, info.valueBits,
                        info.elementClass == sd::kernelspec::ElementClass::SIGNED_INTEGER, coord);
  }
  return conv.convert(coordReg, DataType::UINT64, lane.floatCompute);
}

// ExprOp::OUTPUT_EXTENT: the extent of output axis `args.node.index` of output 0 -- the bound the coordinate
// ptxOutputCoord reads stays below. A negative `index` counts from the end, resolved by the same
// exprOutputCoordAxis against output 0's own rank (the module binds it with its arguments). Unlike the
// coordinate, which is derived from the RUNTIME stride registers so one module serves every view layout of
// its shapes, the extent is a literal: JitGraphBackendCommon.h bakes the operand shapes into the module text
// ("Shapes and the stage's row count are baked into the kernel text by the central templates; strides are
// read at run time") and keys the module cache on the shape key, so a module is only ever launched for the
// output shape it was emitted for -- the same literal coordinatesInside bounds every computed-coordinate
// access with.
//
// Typed like OUTPUT_COORD, through this lane's one typed-literal path (ptxLiteralValue over
// resolveExprLiteral, the route CONST_F takes): an integer in the container its compute type is held in
// (ptxIntLiteral's canonical form, the one ptxFinishInt leaves every computed value in), a float in the
// current compute width -- a typed register, never an immediate.
inline std::string ptxOutputExtent(PtxExprLane& lane, const Args& args) {
  const auto& stage = lane.module->stage;
  const bool stated = stage.spaceIsStated();
  if (!stated && lane.module->outputs.empty()) THROW_EXCEPTION("PtxExprLane: OUTPUT_EXTENT in a kernel that writes no output");
  const bool namedOutput = !stated && stage.part >= 0 && static_cast<size_t>(stage.part) < lane.module->outputs.size();
  const size_t outIdx = namedOutput ? static_cast<size_t>(stage.part) : 0;
  const std::vector<LongType>& shape = stated ? stage.space : lane.module->outputs[outIdx].shape;
  const int axis = sd::kernelspec::exprOutputCoordAxis(args.node.index, shape.size());
  if (axis < 0) THROW_EXCEPTION("PtxExprLane: OUTPUT_EXTENT axis is outside the output's own rank");
  const DataType compute = lane.integral ? ptxCountLeafType(lane, args) : lane.floatCompute;
  return ptxLiteralValue(lane, sd::kernelspec::resolveExprLiteral(static_cast<double>(shape[static_cast<size_t>(axis)]),
                                                                  compute, lane.integral));
}

// ExprOp::SCALAR_INTEGRAL: runtime integral scalar `args.node.index` of the call (KernelExpr.h), read from the open
// kernel's SHAPE_TABLE argument words (ADR-0194, ruling 4551550c: read once in beginKernel via readKernelShapeTable
// into shapeTable.arguments). A NARROW SHAPE_TABLE loads an INT32 (.b32) register while the typed plan holds
// SCALAR_INTEGRAL as INT64 (args.held): sign-extend via PtxConvLane::convert (`cvt.s64.s32`) into a fresh register
// of the target type and record its storageType so both value semantics and exprValueType match the plan.
inline std::string ptxScalarIntegral(PtxExprLane& lane, const Args& args) {
  if (lane.module == nullptr || !lane.module->open)
    THROW_EXCEPTION("PtxExprLane: SCALAR_INTEGRAL reached outside an open kernel");
  const int member = sd::kernelspec::activeRangeMember();
  const auto& spans = lane.shapeTable.memberArguments;
  if (member < 0 || static_cast<size_t>(member) >= spans.size() || args.node.index < 0)
    THROW_EXCEPTION("PtxExprLane: SCALAR_INTEGRAL names a slot the open kernel's SHAPE_TABLE does not carry");
  const auto& span = spans[static_cast<size_t>(member)];
  const size_t word = sd::kernelspec::integralScalarArgumentWord(span, args.node.index);
  if (word >= span.end || word >= lane.shapeTable.arguments.size())
    THROW_EXCEPTION("PtxExprLane: SCALAR_INTEGRAL names a slot the open kernel's SHAPE_TABLE does not carry");
  const std::string& raw = lane.shapeTable.arguments[word];
  const DataType target = (args.held != DataType::UNKNOWN && ptxInteger(args.held)) ? args.held : DataType::INT64;
  const DataType recorded = lane.recordedType(raw);
  const DataType source = recorded != DataType::UNKNOWN ? recorded : DataType::INT64;
  if (source == target) return raw;
  const PtxConvLane conv{lane.out, lane.ra};
  const std::string converted = conv.convert(raw, source, target);
  const sd::kernelspec::ElementTypeInfo& info = sd::kernelspec::elementTypeInfo(target);
  const std::string finished = ptxFinishInt(*lane.out, *lane.ra, info.valueBits,
                                            info.elementClass == sd::kernelspec::ElementClass::SIGNED_INTEGER,
                                            converted);
  lane.ra->storageTypes[finished] = target;
  return finished;
}

// ExprOp::REDUCE_POSITION (ReduceContract.h's matchPositionProgram): KernelTemplates.h's foldStep binds
// lane.reduceFoldPosition for the duration of this pass's step .map() call, to the same e.positions()
// Value indexKeep's own index-pair fold already consumes for ARGMAX/ARGMIN on this lane -- already a
// ready-to-use PTX register, needing no further conversion here.
inline std::string ptxReduceOrdinal(PtxExprLane& lane, const Args&) {
  if (!lane.reduceFoldPosition.has_value())
    THROW_EXCEPTION("PtxKernelExprLane: REDUCE_POSITION reached outside a REDUCE pass's own step");
  return *lane.reduceFoldPosition;
}

// ── node policy ──────────────────────────────────────────────────────────

using PtxExprTable = ExprLaneTable<PtxExprLane>;

// Compute-width scoping only ever crosses FLOAT32 <-> DOUBLE (never a
// storage width -- HALF/BFLOAT16 go through ptxStorageRound/ptxWiden/
// ptxNarrow instead). PtxConvLane::convert already emits exactly this pair
// of instructions (ADR-0154: FLOAT_WIDEN / the direct FLOAT32<-DOUBLE case
// of FLOAT_NARROW, neither of which needs round-to-odd or NaN pinning), so
// this now shares that one definition instead of re-deriving the same two
// cvt forms locally.
inline std::string ptxConvertFloat(PtxExprLane& lane, const std::string& value, int fromBits, int toBits) {
  if (fromBits == toBits) return value;
  const DataType from = fromBits == 64 ? DataType::DOUBLE : DataType::FLOAT32;
  const DataType to = toBits == 64 ? DataType::DOUBLE : DataType::FLOAT32;
  PtxConvLane conv{lane.out, lane.ra};
  return conv.convert(value, from, to);
}

inline kernelspec::RouteVerdict admitPtxNodePolicy(const PtxExprLane& lane, const ExprNode& node,
                                                   PtxExprTable::Admission original) {
  PtxExprLane scoped = lane;
  // A node's computeType is a floating precision scope, and it is meaningful
  // inside an INTEGRAL walk too (MlxKernelExprLane.cpp's MlxComputeScope,
  // TritonKernelExprLane.cpp's admitNodePolicy): native's generic
  // platformmath.h p_pow<T>/p_atan2<T>/p_exp<T>/... computes
  // POW/ATAN2/EXP/LOG/... in float32/64 regardless of T
  // (exprIntegralComposition, KernelExprMath.cpp), so a scoped node under an
  // integral lane admits as a floating one here -- never rejected -- and
  // ptxNodePolicy below rescopes identically (ADR-0141 "admission ==
  // build"). The generated PTX scopes a node in .f32, .f64 or an integer container
  // (an INTEGRAL scope inside any walk, ptxIntegralScope); any other scope type is declined.
  if (node.computeType != DataType::UNKNOWN && !ptxScopeSupported(node.computeType))
    return "the generated PTX scopes a node in .f32, .f64 or an integer type, not " +
           DataTypeUtils::asString(node.computeType);
  if (ptxIntegralScope(node.computeType)) {
    // ptxBoundedLoop types its carried registers by a float scope or the walk's own compute type; an
    // integer node scope has no loop emission, so it is declined here rather than thrown at emission.
    if (node.op == ExprOp::BOUNDED_LOOP)
      return "the generated PTX opens a bounded loop in a float scope or the walk's own compute type, not in a node "
             "scoped to " +
             DataTypeUtils::asString(node.computeType);
    ptxScopeIntegral(scoped, node.computeType);
    return original ? original(scoped, node) : kernelspec::RouteVerdict();
  }
  if (lane.integral && node.computeType != DataType::UNKNOWN) scoped.integral = false;
  scoped.walkFloatCompute = lane.floatCompute;
  if (node.computeType != DataType::UNKNOWN) scoped.floatCompute = ptxScopeFloat(node.computeType);
  return original ? original(scoped, node) : kernelspec::RouteVerdict();
}

// ── tensor tokens ───────────────────────────────────────────────────────────
//
// The kernel presents positions: each invocation holds one element of the
// program's index space (the lane's MAP position). READ / TAKE load that
// element through the stream loader the dispatcher bound (bindStream), which
// reaches the lane's one loadTensor; BROADCAST leaves a value as it is; every
// token that spans more than one position has no statement here.

// bound + Sum_d ((position / divisor_d) % extent_d) * scale_d, in freshly
// allocated container registers -- the decomposition
// kernelspec::kernelExprPosition derives for `position` (a .b64 flat C-order
// index of `shape`) and `scales`. divisor/extent are always positive and
// `position` non-negative, so unsigned div/rem need no guards. atIndex
// (scales already equal the space's dense C-order strides) skips the
// decomposition. `bits` is the width the result is held at: 64 for an
// address, the INTEGRAL compute width for an OFFSET the index read's own
// arithmetic consumes (planKernelExprIndexRead narrows that to 32 bits
// whenever the index space fits one, ADR-0128); a narrower width truncates
// `position` once, up front, which is exact because the space fits.
inline std::string ptxFoldGatherOffset(std::ostringstream& out, PtxRegAlloc& ra, const std::string& position,
                                        const std::vector<LongType>& shape, const std::vector<LongType>& scales,
                                        LongType bound, int bits = 64) {
  const sd::kernelspec::KernelExprPosition decomposed = sd::kernelspec::kernelExprPosition(shape, scales);
  const int container = ptxContainerBits(bits);
  const char* sv = ptxSVariant(container);
  const char* uv = ptxUVariant(container);
  std::string pos = position;
  if (container != 64) {
    pos = ptxAllocContainer(ra, container);
    out << "    cvt." << uv << ".u64 " << pos << ", " << position << ";\n";
  }
  const std::string accum = ptxAllocContainer(ra, container);
  out << "    mov." << sv << " " << accum << ", " << ptxIntConst(bits, true, bound) << ";\n";
  if (decomposed.atIndex) {
    out << "    add." << sv << " " << accum << ", " << accum << ", " << pos << ";\n";
    return accum;
  }
  for (const sd::kernelspec::KernelExprPositionTerm& term : decomposed.terms) {
    const std::string q = ptxAllocContainer(ra, container);
    const std::string r = ptxAllocContainer(ra, container);
    const std::string t = ptxAllocContainer(ra, container);
    out << "    div." << uv << " " << q << ", " << pos << ", " << ptxIntConst(bits, false, term.divisor) << ";\n";
    out << "    rem." << uv << " " << r << ", " << q << ", " << ptxIntConst(bits, false, term.extent) << ";\n";
    out << "    mul.lo." << uv << " " << t << ", " << r << ", " << ptxIntConst(bits, true, term.scale) << ";\n";
    out << "    add." << sv << " " << accum << ", " << accum << ", " << t << ";\n";
  }
  return accum;
}

// READ: the element at the MAP position's coordinate c over `shape`, which is
// the stream's element at flat index Σ_d c_d · scales[d] of its `order`
// linearization (TensorOp::READ), loaded through the bound stream loader.
inline std::vector<std::string> ptxRead(PtxExprLane& lane, const TensorArgs& args) {
  if (lane.module == nullptr) THROW_EXCEPTION("PtxExprLane: READ on a lane with no module");
  const std::string flat =
      ptxFoldGatherOffset(*lane.out, *lane.ra, lane.mapPosition(), args.shape, args.scales, 0, 64);
  return {lane.loadStream(args.stream, flat, args.order, args.type)};
}

// Any JIT-supported storage (FLOAT32, DOUBLE, HALF, BFLOAT16, BOOL) into the
// compute type (float, or double when lane.computesDouble() is set -- always
// true for DOUBLE storage, and also true for the rare DOUBLE-compute
// signatures such as floordiv). DOUBLE is a plain pass-through (see the
// early return above): it is already a .f64 register at compute width.
// cvt.f32.f16 is the exact hardware HALF->f32 widen — the same
// raw instruction float16.h's own operator float() compiles to on device
// (cuda_fp16.hpp's __half2float is asm("cvt.f32.f16 ...")). BFLOAT16 has no
// rounding on widen (16 significant bits zero-extended into the top of a
// 32-bit float is exact), so it is done as the same zero-extend-and-shift
// bfloat16.h's own operator float() performs, not a hardware cvt. A BOOL
// operand is already at compute width by the time WIDEN ever sees it:
// loadTensor (ptxLoadRawAtOffset) converts a BOOL element to its f32-truthy
// value as it loads it, and a BOOL-typed intermediate
// is always the f32-truthy value a prior slot's compare/logical/select
// statement produced (NARROW is skipped for BOOL outputs — see ptxNarrow
// and MapTemplates.h's MAP contract) — so this case is a plain pass-through.
// Forward declaration: the storage-truthiness branch below (a float storage
// widened under INTEGRAL compute) reuses this lane's own `value != 0`
// predicate builder, defined later in this file next to its other TRUTH
// callers.
inline std::string ptxTruth(PtxExprLane& lane, const std::string& value);
inline std::vector<std::string> ptxWiden(PtxExprLane& lane, const TensorArgs& args) {
  if (lane.integral) {
    const int container = ptxContainerBits(lane.integerBits);
    const char* target = lane.computeSigned ? ptxSVariant(container) : ptxUVariant(container);
    if (args.type == DataType::BOOL) {
      // A BOOL value computes as 0 or 1 at the compute width; loadTensor holds
      // it as the f32-truthy 0.0/1.0, which converts exactly.
      const std::string r = ptxAllocContainer(*lane.ra, container);
      *lane.out << "    cvt.rzi." << target << ".f32 " << r << ", " << args.operands[0] << ";\n";
      return {r};
    }
    // A float storage under INTEGRAL compute (reduce_long/CountNonZero
    // counting nonzero elements of any numeric dtype): the storage's own
    // nonzero test (ptxTruth, which already widens HALF/BFLOAT16 to FLOAT32
    // first), selected into the compute width.
    if (args.type == DataType::FLOAT32 || args.type == DataType::DOUBLE || args.type == DataType::HALF ||
        args.type == DataType::BFLOAT16) {
      const std::string p = ptxTruth(lane, args.operands[0]);
      const std::string r = ptxAllocContainer(*lane.ra, container);
      *lane.out << "    selp." << target << " " << r << ", 1, 0, " << p << ";\n";
      return {r};
    }
    int bits = 0;
    bool isSigned = true;
    if (!ptxIntegerComputeType(args.type, bits, isSigned)) {
      THROW_EXCEPTION("PtxExprLane: WIDEN of a non-integer storage under INTEGRAL compute");
      return {};
    }
    // An index read's ids are TAKEn in their own storage (ADR-0128), as the
    // Triton lane's WIDEN does: a narrower or wider id converts to the compute
    // width, extended by its own signedness; the same container is the value.
    const int held = ptxContainerBits(bits);
    if (held == container) return {args.operands[0]};
    const std::string r = ptxAllocContainer(*lane.ra, container);
    *lane.out << "    cvt." << target << "." << (isSigned ? ptxSVariant(held) : ptxUVariant(held)) << " " << r << ", "
              << args.operands[0] << ";\n";
    return {r};
  }
  // DOUBLE storage passes through when the lane computes in DOUBLE; when a
  // mixed-dtype signature computes in FLOAT32 (e.g. quantize_q4_0 DOUBLE -> UINT8),
  // convert to .f32 with round-to-nearest-even so downstream .f32 ops never see a .f64 reg.
  if (args.type == DataType::DOUBLE) {
    if (lane.computesDouble()) return {args.operands[0]};
    const std::string f = lane.ra->allocFloat();
    *lane.out << "    cvt.rn.f32.f64 " << f << ", " << args.operands[0] << ";\n";
    lane.ra->storageTypes[f] = DataType::FLOAT32;
    return {f};
  }
  // INT8..UINT64 storage under FLOAT/DOUBLE compute (ADR-0141
  // integer-admission widening): round-to-nearest-
  // even, via cvt.rn.f32/f64.{s,u}{16,32,64} -- PTX's documented rounding
  // for integer-to-float cvt (default round mode for an int source is
  // .rn), matching native static_cast<float/double>(intStorageValue)
  // exactly. The source register is already sign/zero-extended to
  // CONTAINER width by the ld.global.{s,u}8/{s,u}16 prologue (an 8-bit
  // value is never physically held in an 8-bit register -- PTX has no
  // 8-bit register class), so the cvt source-type suffix must name the
  // CONTAINER width (ptxContainerBits), not the true 8/16-bit storage
  // width -- using the narrow suffix here would re-read only the low
  // bits of a register already holding the correctly extended value.
  // Converts directly to the final compute width (f32 or f64) in one
  // instruction, bypassing the f32-then-promote path below, so a
  // DOUBLE-compute signature never double-rounds an int64/uint64 value
  // through an intermediate f32.
  if (ptxInteger(args.type)) {
    int bits = 0;
    bool isSigned = true;
    ptxIntegerComputeType(args.type, bits, isSigned);
    const int containerBits = ptxContainerBits(bits);
    const char* srcVariant = isSigned ? ptxSVariant(containerBits) : ptxUVariant(containerBits);
    if (lane.computesDouble()) {
      const std::string d = lane.ra->allocDouble();
      *lane.out << "    cvt.rn.f64." << srcVariant << " " << d << ", " << args.operands[0] << ";\n";
      return {d};
    }
    const std::string f = lane.ra->allocFloat();
    *lane.out << "    cvt.rn.f32." << srcVariant << " " << f << ", " << args.operands[0] << ";\n";
    return {f};
  }
  // FLOAT8 / FLOAT8_E5M2: a UINT8 code decoded through the central FP8
  // composition (composeFromFp8Bits, ADR-0154), never a real PTX float
  // register -- this already produces the correct final compute width
  // (FLOAT32 or DOUBLE), so it returns directly instead of joining the
  // f32-then-promote path below.
  if (args.type == DataType::FLOAT8 || args.type == DataType::FLOAT8_E5M2) {
    PtxConvLane conv{lane.out, lane.ra};
    return {sd::kernelspec::composeFromFp8Bits(conv, args.operands[0], args.type,
                                               lane.floatCompute)};
  }
  std::string widened;
  switch (args.type) {
    case DataType::FLOAT32:
      widened = args.operands[0];
      break;
    case DataType::BOOL:
      if (lane.ra->truthValues.count(args.operands[0]) != 0) {
        // Detach from truthValues so downstream exprValueType() reads this widened
        // value as FLOAT32 rather than BOOL (CastFeatureChecklistAcrossLanesTest).
        const std::string f = lane.ra->allocFloat();
        *lane.out << "    mov.f32 " << f << ", " << args.operands[0] << ";\n";
        widened = f;
      } else {
        widened = args.operands[0];
      }
      break;
    case DataType::HALF: {
      const std::string f = lane.ra->allocFloat();
      *lane.out << "    cvt.f32.f16 " << f << ", " << args.operands[0] << ";\n";
      widened = f;
      break;
    }
    case DataType::BFLOAT16: {
      const std::string f = lane.ra->allocFloat();
      const std::string b = lane.ra->allocRaw32();
      *lane.out << "    cvt.u32.u16 " << b << ", " << args.operands[0] << ";\n";
      *lane.out << "    shl.b32 " << b << ", " << b << ", 16;\n";
      ptxEmitBitcast(*lane.out, f, 32, b);
      widened = f;
      break;
    }
    default:
      THROW_EXCEPTION("PtxExprLane: WIDEN from an unsupported storage dtype");
      return {};
  }
  if (!lane.computesDouble()) return {widened};
  const std::string d = lane.ra->allocDouble();
  *lane.out << "    cvt.f64.f32 " << d << ", " << widened << ";\n";
  return {d};
}

// From the compute type (or a same-dtype storage passthrough) into any
// JIT-supported float-family storage. BOOL never reaches NARROW: a boolean
// output skips this step (MapTemplates.h stores the lane's raw truthy
// compute value directly; storeTensor converts it to a storage byte as it
// stores it), so args.type here is always FLOAT32, DOUBLE, HALF or
// BFLOAT16. DOUBLE is a plain pass-through (see the early return above): the
// compute value is already a .f64 register at the correct storage width.
// cvt.rn.f16.f32 is the exact hardware FLOAT32->HALF narrow — the
// same raw instruction float16.h's own operator=(float) compiles to on
// device (cuda_fp16.hpp's __float2half_rn is asm("cvt.rn.f16.f32 ...")),
// round to nearest even. BFLOAT16 narrows via the manual
// round-to-nearest-even-with-NaN-canonicalization sequence bfloat16.h's own
// operator=(float) performs (NaN -> the canonical 0x7FC0 bit pattern; else
// add the RNE rounding bias and truncate) — this lane deliberately does NOT
// use the hardware cvt.rn.bf16.f32 instruction here, because that
// instruction's NaN output bit pattern is not verified to match bfloat16.h's
// forced canonical 0x7FC0 for every NaN input regardless of sign/payload.
inline std::vector<std::string> ptxNarrowTyped(PtxExprLane& lane, const TensorArgs& args) {
  const std::string& x = args.operands[0];
  // Direct storage-to-storage passthrough: the value is already the target
  // dtype (e.g. a reused intermediate), nothing to round.
  if (args.from != DataType::UNKNOWN && args.from == args.type) return {x};
  if (lane.integral) {
    int bits = 0;
    bool isSigned = true;
    if (!ptxIntegerComputeType(args.type, bits, isSigned) || bits != lane.integerBits ||
        isSigned != lane.computeSigned) {
      THROW_EXCEPTION("PtxExprLane: NARROW into a storage dtype that does not match the INTEGRAL compute type");
      return {};
    }
    if (args.type != DataType::BOOL) return {x};
    // Back from BOOL's 0/1 container to the f32-truthy register class every
    // BOOL in this kernel is stored from (storeTensor).
    const std::string f = lane.ra->allocFloat();
    *lane.out << "    cvt.rn.f32.u16 " << f << ", " << x << ";\n";
    return {f};
  }
  // INT8..UINT64 storage under FLOAT/DOUBLE compute (ADR-0141
  // integer-admission narrowing): cvt.rzi.{s,u}
  // {8,16,32,64}.f{32,64} is PTX's documented saturating round-toward-zero
  // integer convert, matching types/saturating_cast.h's native
  // truncate-toward-zero, clamp-to-[minInt,maxInt], +-inf-saturates
  // contract in a single hardware instruction, unlike the NVRTC lane's
  // 8/16-bit intrinsic-plus-clamp composition (cvt.rzi natively supports
  // every integer destination width; this codebase's own ptxFinishInt
  // already emits cvt.s16.s8/cvt.u16.u8 in production, confirming
  // .s8/.u8/.s16/.u16 are legal cvt type suffixes despite having no
  // arithmetic-opcode support).
  //
  // NaN -> 0 is only a hardware default for an f32 (or f16-widened-to-f32)
  // source narrowing into a <=32-bit destination (s8/u8/s16/u16/s32/u32).
  // A DOUBLE (.f64) source into ANY destination width, or ANY source
  // narrowing into a 64-bit destination (s64/u64), instead converts a NaN
  // input into PTX's "integer indefinite" pattern -- the destination's raw
  // sign bit with every other bit clear, the same convention x86's
  // cvttsd2si uses for an invalid conversion -- never 0 (confirmed by the
  // NVRTC lane's 32/64-bit path, whose __float2*_rz/__double2*_rz
  // intrinsics lower to this same cvt.rzi instruction and still need the
  // explicit `isNan ? 0 : raw` override in types/saturating_cast.h; a
  // DOUBLE source or a 64-bit destination here needs that identical
  // override). Force the operand itself to +0.0 ahead of the convert in
  // exactly those two cases -- 0.0 converts to integer 0 at every width, so
  // this adds no extra clamp logic for the ordinary overflow/infinity
  // case, which the bare cvt.rzi already saturates correctly -- the same
  // "clamp happens before the cast" ordering saturating_cast.h's own host
  // path uses, applied only where the hardware's default actually needs
  // it so every f32-source/<=32-bit-destination narrow keeps the original
  // single-instruction form.
  //
  // The destination suffix must name the TRUE narrow width (not the
  // CONTAINER width WIDEN's source suffix uses above) so the hardware
  // saturates to the real destination's range; the result register's
  // physical class is still the 16-bit container for 8/16-bit targets
  // (ptxAllocContainer), since PTX has no 8-bit register class. Routed
  // here before the f32-forcing logic below so a DOUBLE compute value
  // narrows to an int directly from .f64, never pre-narrowed to f32 first.
  if (ptxInteger(args.type)) {
    // ConversionCompositions.h's composeSaturatingFloatToInt is the one
    // definition of types/saturating_cast.h's native sd_cast<float/double,
    // IntZ> rule this lane now shares, replacing the hand-rolled sequence
    // above this comment used to be: NaN -> 0 (uniformly, in the float
    // domain, before any convert -- so PtxConvLane::convert's cvt.rzi
    // below never actually sees a NaN input and the former
    // DOUBLE-source/64-bit-destination-only "force +0.0" special case is
    // no longer needed); otherwise clamp to the destination's exact
    // (8/16-bit) or nearest-representable (32/64-bit) bound and truncate
    // toward zero; a 32/64-bit destination additionally patches the exact
    // max(Z) bit pattern back in where the clamped float still rounds up
    // past it -- the same final values cvt.rzi's own hardware saturation
    // produced, now reached the same way every other lane's saturating
    // narrow is.
    PtxConvLane conv{lane.out, lane.ra};
    const DataType from = lane.floatCompute;
    return {sd::kernelspec::composeSaturatingFloatToInt(conv, x, from, args.type)};
  }
  // FLOAT8 / FLOAT8_E5M2: the compute-precision value encoded through the
  // central FP8 composition (composeToFp8Bits, ADR-0154), never a plain PTX
  // narrowing cvt.
  if (args.type == DataType::FLOAT8 || args.type == DataType::FLOAT8_E5M2) {
    PtxConvLane conv{lane.out, lane.ra};
    const DataType from = lane.floatCompute;
    return {sd::kernelspec::composeToFp8Bits(conv, x, from, args.type)};
  }
  // DOUBLE output storage only ever pairs with DOUBLE compute
  // (nativeFloatCompute's "DOUBLE storage maps to DOUBLE compute only"
  // rule), and the args.from == args.type passthrough above already caught
  // narrowing from an existing DOUBLE-storage buffer, so by construction x
  // here is the compute value itself: already a .f64 register at the
  // correct storage width. Never route it through the f32 intermediate
  // below.
  if (args.type == DataType::DOUBLE) return {ptxConvertFloat(lane, x, lane.computesDouble() ? 64 : 32, 64)};
  // A DOUBLE compute value narrows to FLOAT32 to nearest (static_cast<float>)
  // and to HALF/BFLOAT16 through floatForNarrowing's f32 rounded to odd; a
  // FLOAT32 compute value narrows directly. The one shared FLOAT_NARROW
  // composition (ConversionCompositions.h's composeNarrowFloat, ADR-0154)
  // now performs both steps and the HALF/BFLOAT16 canonical-NaN pin this
  // lane used to re-derive by hand (args.type == DataType::FLOAT32 is this
  // composition's own identity passthrough, matching the deleted `case
  // DataType::FLOAT32: return {f32};` above).
  const DataType from = (args.from == DataType::FLOAT32 || !lane.computesDouble()) ? DataType::FLOAT32 : DataType::DOUBLE;
  // composeNarrowFloat requires an actual FLOAT_NARROW pair (ConversionRule::
  // IDENTITY -- a FLOAT32 compute value storing to FLOAT32 -- is not one);
  // this is the identity case the deleted `case DataType::FLOAT32: return
  // {f32};` used to return directly, f32 == x with no instructions emitted.
  if (args.type == from) return {x};
  PtxConvLane conv{lane.out, lane.ra};
  return {sd::kernelspec::composeNarrowFloat(conv, x, from, args.type)};
}

// Whether this lane holds a value of `dt` in a register class: f32 for
// FLOAT32 and BOOL (the f32-truthy 0.0/1.0 every compare/logical/select
// statement and a BOOL load produce), .f64 for DOUBLE, raw
// .b16 for HALF/BFLOAT16 and FP8 byte codes, the INTEGRAL container for the
// eight integers. ADR-0154: this set is exactly the one ElementTypeTable's
// known element kinds, not a locally re-enumerated list.
inline bool ptxStorageTyped(DataType dt) { return sd::kernelspec::elementTypeInfo(dt).known(); }

// A storage type this lane carries as a stored value without computing in it (bindTypes' storage-only
// binding): the narrow floats it loads, selects and stores raw in a .b16 register -- HALF, BFLOAT16 and the
// FLOAT8 / FLOAT8_E5M2 byte codes (elementTypeInfo(type).isNarrowFloat()).
inline bool ptxCarriedStorage(DataType dt) {
  return sd::kernelspec::elementTypeInfo(dt).isNarrowFloat() && ptxStorageTyped(dt);
}

// kernelspec::castProgram's IDENTITY step (ADR-0141): a copy of `x` into a
// fresh register of the same class (the output store addresses a register by
// name).
inline std::string ptxCopyStorage(std::ostringstream& out, PtxRegAlloc& ra, const std::string& x, DataType dt,
                                  std::string& reason) {
  if (!ptxStorageTyped(dt)) {
    reason = "forwarded dtype has no PTX register class";
    return "";
  }
  int bits = 0;
  bool isSigned = true;
  if (ptxInteger(dt)) {
    ptxIntegerComputeType(dt, bits, isSigned);
    const int container = ptxContainerBits(bits);
    const std::string r = ptxAllocContainer(ra, container);
    out << "    mov." << ptxBClass(container) << " " << r << ", " << x << ";\n";
    return r;
  }
  // HALF / BFLOAT16 and the FLOAT8 / FLOAT8_E5M2 byte codes are every narrow
  // float this lane holds raw, in the same .b16 carrier (ADR-0154:
  // elementTypeInfo(dt).isNarrowFloat() is the one definition of "narrow
  // float").
  if (sd::kernelspec::elementTypeInfo(dt).isNarrowFloat()) {
    const std::string r = ra.allocRaw16();
    out << "    mov.b16 " << r << ", " << x << ";\n";
    return r;
  }
  if (dt == DataType::DOUBLE) {
    const std::string r = ra.allocDouble();
    out << "    mov.f64 " << r << ", " << x << ";\n";
    return r;
  }
  const std::string r = ra.allocFloat();
  out << "    mov.f32 " << r << ", " << x << ";\n";
  return r;
}

// kernelspec::castProgram's NARROW step (ADR-0141), from any storage
// dtype `from` into any storage dtype `to`, converting exactly as native's
// sd_cast, float16 and bfloat16 do for that pair (types/saturating_cast.h,
// types/round_to_odd.h):
// - integer target: an integer source extends by its own signedness and
//   truncates; a float source saturates toward zero with NaN -> 0 (cvt.rzi,
//   see ptxNarrowTyped).
// - BOOL target: x != 0 with NaN true, the unordered compare C's float->bool
//   and float16/bfloat16's operator bool perform, held as the f32-truthy value.
// - BOOL source: its f32-truthy 0.0/1.0 converts onward as the FLOAT32 it is.
// - HALF/BFLOAT16 target: from floatForNarrowing's f32, rounded to odd from a
//   double, and from a 32/64-bit integer bound for BFLOAT16. float16.h
//   converts every integer through static_cast<float>, which is exact below
//   2^24, and above 2^24 every HALF result is infinite either way.
// `x` and the result are in the register class ptxStorageTyped names for
// `from` and `to`.
inline std::string ptxCastStorage(std::ostringstream& out, PtxRegAlloc& ra, const std::string& x, DataType from,
                                  DataType to, std::string& reason) {
  if (!ptxStorageTyped(from) || !ptxStorageTyped(to)) {
    reason = "cast source or target dtype has no PTX register class";
    return "";
  }
  if (from == to) return ptxCopyStorage(out, ra, x, to, reason);
  // FLOAT8 / FLOAT8_E5M2, on either side, is a UINT8 code held in an integer
  // register, never the f32/f64/.b16 class the rest of this function assumes
  // -- routed through the central byte-held FP8 compositions
  // (ConversionCompositions.h, ADR-0154) over this lane's PtxConvLane
  // instead, the same lane the HALF/BFLOAT16 branch below already shares. A
  // BOOL operand is this lane's own f32-truthy 0.0/1.0 register (ptxWiden's
  // documented convention), so it is relabeled FLOAT32, not a byte, matching
  // this function's existing `source` BOOL->FLOAT32 relabel below.
  if (from == DataType::FLOAT8 || from == DataType::FLOAT8_E5M2 || to == DataType::FLOAT8 ||
      to == DataType::FLOAT8_E5M2) {
    PtxConvLane conv{&out, &ra};
    if (to == DataType::BOOL) {
      const std::string p = sd::kernelspec::composeFp8Truth(conv, x);
      const std::string f = ra.allocFloat();
      out << "    selp.f32 " << f << ", " << kOne << ", " << kZero << ", " << p << ";\n";
      return f;
    }
    const DataType effectiveFrom = from == DataType::BOOL ? DataType::FLOAT32 : from;
    if (to == DataType::FLOAT8 || to == DataType::FLOAT8_E5M2)
      return sd::kernelspec::composeToFp8Bits(conv, x, effectiveFrom, to);
    return sd::kernelspec::composeFromFp8Bits(conv, x, from, to);
  }
  PtxExprLane lane;
  lane.out = &out;
  lane.ra = &ra;
  const DataType source = from == DataType::BOOL ? DataType::FLOAT32 : from;
  int srcBits = 0;
  bool srcSigned = true;
  const bool srcInt = ptxInteger(source) && ptxIntegerComputeType(source, srcBits, srcSigned);
  // A non-DOUBLE source at f32 (or f64) compute width: ptxWiden's exact
  // HALF/BFLOAT16 widen, its round-to-nearest integer cvt, or x itself.
  const auto widen = [&](bool toDouble) {
    lane.floatCompute = toDouble ? DataType::DOUBLE : DataType::FLOAT32;
    TensorArgs args;
    args.op = TensorOp::WIDEN;
    args.type = source;
    args.operands = {x};
    return ptxWiden(lane, args)[0];
  };
  const auto narrowFrom = [&](const std::string& value, bool isDouble) {
    lane.floatCompute = isDouble ? DataType::DOUBLE : DataType::FLOAT32;
    TensorArgs args;
    args.op = TensorOp::NARROW;
    args.type = to;
    args.from = isDouble ? DataType::DOUBLE : DataType::FLOAT32;
    args.operands = {value};
    return ptxNarrowTyped(lane, args)[0];
  };

  if (to == DataType::BOOL) {
    const std::string p = ra.allocPred();
    if (srcInt) {
      out << "    setp.ne." << ptxUVariant(ptxContainerBits(srcBits)) << " " << p << ", " << x << ", 0;\n";
    } else if (source == DataType::DOUBLE) {
      out << "    setp.neu.f64 " << p << ", " << x << ", " << kZero64 << ";\n";
    } else {
      const std::string value = widen(false);
      out << "    setp.neu.f32 " << p << ", " << value << ", " << kZero << ";\n";
    }
    const std::string f = ra.allocFloat();
    out << "    selp.f32 " << f << ", " << kOne << ", " << kZero << ", " << p << ";\n";
    return f;
  }

  if (ptxInteger(to)) {
    if (!srcInt) {
      const bool isDouble = source == DataType::DOUBLE;
      return narrowFrom(isDouble ? x : widen(false), isDouble);
    }
    int toBits = 0;
    bool toSigned = true;
    ptxIntegerComputeType(to, toBits, toSigned);
    const int toContainer = ptxContainerBits(toBits);
    const int srcContainer = ptxContainerBits(srcBits);
    const std::string r = ptxAllocContainer(ra, toContainer);
    if (srcContainer == toContainer) {
      out << "    mov." << ptxBClass(toContainer) << " " << r << ", " << x << ";\n";
    } else {
      out << "    cvt." << (toSigned ? ptxSVariant(toContainer) : ptxUVariant(toContainer)) << "."
          << (srcSigned ? ptxSVariant(srcContainer) : ptxUVariant(srcContainer)) << " " << r << ", " << x << ";\n";
    }
    return ptxFinishInt(out, ra, toBits, toSigned, r);
  }

  if (ptxFloatRegisterType(to)) {
    if (source == DataType::DOUBLE) {
      const std::string f = ra.allocFloat();
      out << "    cvt.rn.f32.f64 " << f << ", " << x << ";\n";
      return f;
    }
    const std::string value = widen(to == DataType::DOUBLE);
    // A BOOL source into FLOAT32: the truthy value is already that float.
    return value == x ? ptxCopyStorage(out, ra, x, DataType::FLOAT32, reason) : value;
  }

  // HALF or BFLOAT16 target: the shared INTEGER_TO_FLOAT (an integer
  // source) or FLOAT_NARROW (a DOUBLE source, or any other source exactly
  // widened to FLOAT32 first) composition (ConversionCompositions.h,
  // ADR-0154) now performs the DOUBLE -> FLOAT32 round-to-odd pivot, the
  // 32/64-bit-integer -> BFLOAT16 round-to-odd pivot, and the final
  // FLOAT32 -> HALF/BFLOAT16 single rounding (BFLOAT16 via
  // composeFloatToBfloat16Bits' bit sequence, never the hardware
  // cvt.rn.bf16.f32) this lane used to re-derive by hand.
  PtxConvLane conv{&out, &ra};
  if (srcInt) return sd::kernelspec::composeIntegerToFloat(conv, x, source, to);
  if (source == DataType::DOUBLE) return sd::kernelspec::composeNarrowFloat(conv, x, source, to);
  return sd::kernelspec::composeNarrowFloat(conv, widen(false), DataType::FLOAT32, to);
}

// ExprOp::CONVERT. The source type is the walk's (exprConvertSource,
// KernelExprEmitter.h), read from the graph and the walk's facts rather than
// from ptxValueType's recorded-type table: ptxCastStorage (and composeIntegerWrap
// through it) does not stamp ra->storageTypes for its own result, so that table
// answers only for a register whose producer recorded it.
inline std::string ptxConvertStatement(PtxExprLane& lane, const Args& args) {
  const DataType from = exprConvertSource(*lane.graph, args, lane.boundCompute());
  const DataType to = exprConvertTarget(args.node);
  if (from == to) return *args.a;
  std::string reason;
  const std::string converted = ptxCastStorage(*lane.out, *lane.ra, *args.a, from, to, reason);
  if (converted.empty()) {
    THROW_EXCEPTION(("PtxExprLane: CONVERT: " + reason).c_str());
    return {};
  }
  return converted;
}

// ── operand register classes ─────────────────────────────────────────────────
//
// ptxas types an operand by the class its register was DECLARED in (endKernel's .reg lines), not by what this lane's
// own metadata (floatWidths / storageTypes) says the register holds. Those declarations are the only registers a
// kernel body names: .f32 f<N>, .f64 d<N>, .b16 rs<N>, .b32 rb<N> and kr<N>, and .b64 rq<N> with the prologue's fixed
// krow, kstep, klane, adr<N>, bi<N>, bo<N>, bs<N> and sv<N>; ptxDeclaredClass is their one inverse (a register's class,
// never its numeric width, which stays metadata). A typed instruction takes an operand of its own width only, and an
// integer-typed one (.s / .u) never a typed float register (PTX ISA, "Operand type information": a bit-size .bN
// register agrees with any type of its width, a typed .f32 / .f64 register only with the float or bit-size type of its
// width). A violation otherwise reaches ptxas as "Arguments mismatch for instruction" for the whole module, with no
// node to blame: ptxRequireOperandClass names the instruction and the operand where the statement is emitted.
struct PtxDeclaredClass {
  int bits = 0;             // 0: not a register this module declares (an immediate)
  bool typedFloat = false;  // declared .f32 / .f64 rather than as a bit-size register
};

inline PtxDeclaredClass ptxDeclaredClass(const std::string& reg) {
  const auto numbered = [&reg](const std::string& prefix) {
    return reg.size() > prefix.size() && reg.compare(0, prefix.size(), prefix) == 0 &&
           std::isdigit(static_cast<unsigned char>(reg[prefix.size()])) != 0;
  };
  PtxDeclaredClass declared;
  if (numbered("f")) {
    declared.bits = 32;
    declared.typedFloat = true;
  } else if (numbered("d")) {
    declared.bits = 64;
    declared.typedFloat = true;
  } else if (numbered("rs")) {
    declared.bits = 16;
  } else if (numbered("rb") || numbered("kr")) {
    declared.bits = 32;
  } else if (numbered("rq") || numbered("adr") || numbered("bi") || numbered("bo") || numbered("bs") ||
             numbered("sv") || reg == "krow" || reg == "kstep" || reg == "klane") {
    declared.bits = 64;
  }
  return declared;
}

// `operand` of an instruction whose type suffix is `type` ("s32", "u64", "f32", "b16", ...). Throws, naming
// `instruction` and `operand`, when the operand's declared class is one ptxas rejects for that type. An immediate, or a
// register of no declared class, is not judged.
inline void ptxRequireOperandClass(const std::string& operand, const std::string& type, const char* instruction) {
  const PtxDeclaredClass declared = ptxDeclaredClass(operand);
  if (declared.bits == 0 || type.size() < 2) return;
  const int width = std::stoi(type.substr(1));
  const bool integerType = type[0] == 's' || type[0] == 'u';
  if (declared.bits == width && !(declared.typedFloat && integerType)) return;
  const std::string spelled =
      declared.typedFloat ? (declared.bits == 64 ? ".f64" : ".f32") : ".b" + std::to_string(declared.bits);
  THROW_EXCEPTION(("PtxExprLane: " + std::string(instruction) + "." + type + " cannot take operand " + operand +
                   ", a " + spelled +
                   " register: the value reached the statement in a type other than the one it is emitted in")
                      .c_str());
}

// ── boolean statements ───────────────────────────────────────────────────────
//
// A comparison, NOT, AND/OR and SELECT are typed statements. Each operand is
// tested in the type it is held in (ptxValueType, the type recorded for its
// register): a declared predicate's READ in its own storage type, every other
// value in the type the typed plan holds it in. A
// literal operand is re-emitted in that type from its node, as native's
// C(literal) rounds it, never taken from the compute-typed immediate
// ptxConstant produced. The numeric 0/1 result (ptxPredicateValue) is a
// compute value -- .f32 or .f64 under float compute, the compute integer
// under INTEGRAL compute -- so arithmetic consumes it like any other value,
// and storeTensor stores a boolean output as its truthiness byte.

inline DataType ptxComputeType(const PtxExprLane& lane) {
  if (!lane.integral) return lane.floatCompute;
  // ADR-0154: sd::kernelspec::integerDataType(bits, isSigned) is the one
  // definition of "the integer type of this width/signedness" -- integerBits
  // is always 8/16/32/64 by construction (bindTypes), the same invariant
  // accumulatorType() above relies on.
  return sd::kernelspec::integerDataType(lane.integerBits, lane.computeSigned);
}

// The type the register `value` holds, as its producer recorded it (PtxExprLane::recordedType): a READ's
// storage type (BOOL's f32-truthy register is the FLOAT32 it holds), a statement's recorded result, a
// node's type in the typed plan, else the float class the register was allocated in. A value no
// producer recorded -- an immediate included, which has no register -- THROWs naming it: the lane
// never derives a type from the compute type bound when the question is asked.
inline DataType ptxValueType(const PtxExprLane& lane, const std::string& value) {
  const DataType recorded = lane.recordedType(value);
  if (recorded == DataType::UNKNOWN)
    THROW_EXCEPTION(("PtxExprLane: the type of the value `" + value +
                     "` was never recorded; every producer (a load, a register allocation, a node's statement) "
                     "records the type it hands back")
                        .c_str());
  return recorded;
}

inline DataType PtxExprLane::exprValueType(const std::string& value) const {
  if (ra == nullptr) return DataType::UNKNOWN;
  if (ra->truthValues.count(value) != 0) return DataType::BOOL;
  return ptxValueType(*this, value);
}

inline std::vector<std::string> ptxNarrow(PtxExprLane& lane, const TensorArgs& args) {
  // A READ value in storage `from` converted as static_cast<type> converts
  // that pair: rounded once (a DOUBLE source reaches HALF/BFLOAT16 through
  // floatForNarrowing's f32 rounded to odd, never through a plain f32 cvt).
  if (args.from != DataType::UNKNOWN) {
    if (args.from == args.type) {
      if (args.type == DataType::BOOL && lane.recordedType(args.operands[0]) != DataType::FLOAT32) {
        std::string reason;
        const DataType source = lane.recordedType(args.operands[0]);
        std::string converted = ptxCastStorage(*lane.out, *lane.ra, args.operands[0],
                                               source != DataType::UNKNOWN ? source : DataType::UINT8,
                                               DataType::BOOL, reason);
        if (!reason.empty()) {
          THROW_EXCEPTION(("PtxExprLane: NARROW of a BOOL value: " + reason).c_str());
          return {};
        }
        return {converted};
      }
      return {args.operands[0]};
    }
    std::string reason;
    std::string converted = ptxCastStorage(*lane.out, *lane.ra, args.operands[0], args.from, args.type, reason);
    if (!reason.empty()) {
      THROW_EXCEPTION(("PtxExprLane: NARROW of a READ value: " + reason).c_str());
      return {};
    }
    return {converted};
  }
  if (args.type == DataType::BOOL) {
    std::string reason;
    std::string held = args.operands[0];
    // A float region's value is held in the float class its register was allocated in (a scoped
    // node's DOUBLE result reaches a FLOAT32 region's NARROW); an immediate names no register and
    // was built in the compute type.
    const DataType source = lane.integral || ptx_text::isImmediate(held) ? ptxComputeType(lane)
                                                                          : ptxValueType(lane, held);
    if (!held.empty() && (held.front() == '-' || std::isdigit(static_cast<unsigned char>(held.front())))) {
      // A compare's first source needs a register, not an immediate.
      held = ptxCopyStorage(*lane.out, *lane.ra, held, source, reason);
    }
    const std::string result = ptxCastStorage(*lane.out, *lane.ra, held, source, args.type, reason);
    if (!reason.empty()) THROW_EXCEPTION(reason.c_str());
    return {result};
  }
  if (lane.integral) {
    int bits = 0;
    bool isSigned = true;
    const bool computeStorage = ptxIntegerComputeType(args.type, bits, isSigned) && bits == lane.integerBits &&
                                isSigned == lane.computeSigned;
    if (computeStorage) return ptxNarrowTyped(lane, args);
    // An integer compute value stored into a different storage dtype: a
    // GATHER row's zero fill (MapTemplates.h's emitIndexRead FILLs in the
    // index compute type and NARROWs into the table's storage, which may be
    // any width or a float). Converted as native's sd_cast converts that pair,
    // the same rule TritonKernelExprLane.cpp's tokenNarrow applies.
    const DataType source = ptxComputeType(lane);
    // The value may be an immediate (a FILL's ptxIntConst); ptxCastStorage's
    // setp/cvt forms take it from a register of its container class.
    std::string held = args.operands[0];
    int sourceBits = 0;
    bool sourceSigned = true;
    if (ptxInteger(source) && ptxIntegerComputeType(source, sourceBits, sourceSigned)) {
      const int container = ptxContainerBits(sourceBits);
      held = ptxAllocContainer(*lane.ra, container);
      *lane.out << "    mov." << ptxBClass(container) << " " << held << ", " << args.operands[0] << ";\n";
    }
    std::string reason;
    std::string converted = ptxCastStorage(*lane.out, *lane.ra, held, source, args.type, reason);
    if (!reason.empty()) {
      THROW_EXCEPTION(("PtxExprLane: NARROW of an INTEGRAL compute value: " + reason).c_str());
      return {};
    }
    return {converted};
  }
  const int bits = lane.ra->floatWidth(args.operands[0]);
  if (bits == 0) {
    // Not a float-class register: an immediate names no register and was built in the compute type; any
    // other register has the type its producer recorded, or THROWs naming it.
    if (!ptx_text::isImmediate(args.operands[0])) (void)ptxValueType(lane, args.operands[0]);
    return ptxNarrowTyped(lane, args);
  }
  PtxExprLane scoped = lane;
  scoped.floatCompute = bits == 64 ? DataType::DOUBLE : DataType::FLOAT32;
  TensorArgs typed = args;
  typed.from = bits == 64 ? DataType::DOUBLE : DataType::FLOAT32;
  return ptxNarrowTyped(scoped, typed);
}


// An immediate moved into a register of `type`, for an instruction whose
// first source must be one.
inline std::string ptxMaterialize(PtxExprLane& lane, const std::string& immediate, DataType type) {
  const char* suffix = nullptr;
  const std::string r = ptxAllocTyped(*lane.ra, type, suffix);
  *lane.out << "    mov." << suffix << " " << r << ", " << immediate << ";\n";
  return r;
}

// `value` converted from the type it is held in to `type`, exactly as native
// converts it (ptxCastStorage).
inline std::string ptxOperandAs(PtxExprLane& lane, const std::string& value, DataType type) {
  const DataType held = ptxValueType(lane, value);
  if (held == type) return value;
  std::string reason;
  const std::string converted = ptxCastStorage(*lane.out, *lane.ra, value, held, type, reason);
  if (converted.empty()) {
    const std::string message = "PtxExprLane: a " + DataTypeUtils::asString(held) + " operand has no conversion to " +
                                DataTypeUtils::asString(type) + ": " + reason;
    THROW_EXCEPTION(message.c_str());
  }
  return converted;
}

// ExprOp::INPUT_GATHER: reads input `args.gatherInput` at the coordinates `args.gatherCoords` already
// gives (one already-emitted register per axis of that input, in that input's own real axis order --
// ExprGraph::gatherInfo's contract), through this lane's own loadTensor (section (g)'s computed-
// coordinate load). A coordinate is held in the row's compute type (OUTPUT_COORD is an f32/f64
// register under float compute, a 32-bit register under INT32 compute), while loadTensor's Index
// arithmetic (coordinatesInside's setp.lt.s64, select, stridedElementOffset) takes 64-bit position
// registers. Each coordinate not already 64-bit integer converts to INT64 through ptxCastStorage --
// the cvt.rzi truncation toward zero Triton's FPToSI (kexprInputGather) and the CPU lane's asIndex
// apply, and the sign extension of a narrower integer. Without it ptxas rejected the module's s64
// setp/selp over f32 or 32-bit operands. An immediate is moved into a register of its type first,
// since cvt takes a register source.
inline std::string ptxInputGather(PtxExprLane& lane, const Args& args) {
  if (args.gatherCoords == nullptr)
    THROW_EXCEPTION("PtxKernelExprLane: INPUT_GATHER reached with no gather coordinates bound");
  std::vector<std::string> coords;
  coords.reserve(args.gatherCoords->size());
  for (const std::string& coord : *args.gatherCoords) {
    // An immediate names no register and was built in the compute type; every other coordinate is held in
    // the type its producer recorded.
    const DataType held = ptx_text::isImmediate(coord) ? ptxComputeType(lane) : ptxValueType(lane, coord);
    if (held == DataType::INT64 || held == DataType::UINT64) {
      coords.push_back(coord);
      continue;
    }
    const std::string source = ptx_text::isImmediate(coord) ? ptxMaterialize(lane, coord, held) : coord;
    std::string reason;
    const std::string position = ptxCastStorage(*lane.out, *lane.ra, source, held, DataType::INT64, reason);
    if (position.empty()) {
      const std::string message = "PtxKernelExprLane: an INPUT_GATHER coordinate held as " +
                                  DataTypeUtils::asString(held) + " has no conversion to INT64: " + reason;
      THROW_EXCEPTION(message.c_str());
    }
    lane.ra->storageTypes[position] = DataType::INT64;
    coords.push_back(position);
  }
  return lane.loadTensor(args.gatherInput, coords);
}

// The numeric 0/1 (or 1/0 when `negated`) of predicate `p`, always held in this
// lane's single BOOL register class (.f32 / FLOAT32) and recorded against the
// predicate it was selected from (truthOf) and in truthValues. Holding every
// boolean in .f32 regardless of whether the producing region is integral or
// float keeps cross-domain boolean carries (e.g. speculative_verify's INT64
// yes/no combined with FLOAT32 accept in one LOOP slot) on one register class.
inline std::string ptxPredicateValue(PtxExprLane& lane, const std::string& p, bool negated = false) {
  std::string truth = p;
  if (negated) {
    truth = lane.ra->allocPred();
    *lane.out << "    not.pred " << truth << ", " << p << ";\n";
  }
  const std::string r = lane.ra->allocFloat();
  *lane.out << "    selp.f32 " << r << ", " << kOne << ", " << kZero << ", " << truth << ";\n";
  lane.ra->truthOf[r] = truth;
  lane.ra->truthValues.insert(r);
  lane.ra->storageTypes[r] = DataType::FLOAT32;
  return r;
}

// The predicate `value != 0` in the type it is held in (C's truthiness: NaN
// is true, both zeros are false). A composition's immediate is tested in the
// compute type; a 0/1 a predicate selected is that predicate.
inline std::string ptxTruth(PtxExprLane& lane, const std::string& value) {
  const auto known = lane.ra->truthOf.find(value);
  if (known != lane.ra->truthOf.end()) return known->second;
  const bool immediate = ptx_text::isImmediate(value);
  DataType held = immediate ? ptxComputeType(lane) : ptxValueType(lane, value);
  std::string tested = value;
  if (immediate) {
    tested = ptxMaterialize(lane, value, held);
  } else if (held == DataType::HALF || held == DataType::BFLOAT16) {
    tested = ptxOperandAs(lane, value, DataType::FLOAT32);
    held = DataType::FLOAT32;
  }
  const std::string p = lane.ra->allocPred();
  int bits = 0;
  bool isSigned = true;
  if (ptxIntegerComputeType(held, bits, isSigned))
    *lane.out << "    setp.ne." << ptxUVariant(ptxContainerBits(bits)) << " " << p << ", " << tested << ", 0;\n";
  else if (held == DataType::DOUBLE)
    *lane.out << "    setp.neu.f64 " << p << ", " << tested << ", " << kZero64 << ";\n";
  else
    *lane.out << "    setp.neu.f32 " << p << ", " << tested << ", " << kZero << ";\n";
  return p;
}

// The relation with its operands swapped: a < b is b > a, NaN included.
inline ExprOp ptxMirrored(ExprOp op) {
  switch (op) {
    case ExprOp::CMP_LT: return ExprOp::CMP_GT;
    case ExprOp::CMP_LE: return ExprOp::CMP_GE;
    case ExprOp::CMP_GT: return ExprOp::CMP_LT;
    case ExprOp::CMP_GE: return ExprOp::CMP_LE;
    default: return op;
  }
}

// ADR-0154 central update: validateSignature (KernelSpec.cpp) now enforces
// that a raw (declared predicate) operand is consumed only by ExprOp::TRUTH
// (ptxTruthStatement below, via ptxTruth) -- never by a comparison -- so
// both operands here are always already read in the type the typed plan
// states for them (ptxNodePolicy converted an operand that holds another;
// INTEGRAL compute has exactly one integer type throughout). The ordering is
// the walk's (ExprStatementArgs::compare): an integer comparison in its type's
// container (INT64 for a position operand), a float one in the float type the
// plan reads its operands in.
// Literals arrive as typed registers (ptxLiteralValue); only a composition's
// immediate needs setp's register-first operand order. Each register operand is
// checked against the instruction's type (ptxRequireOperandClass) before the
// setp is written, so an operand that reached this statement in another type
// than the one it compares in (a .f32 register under an .s32 ordering, a
// 64-bit register under a 32-bit one) is a named emission error here, not a
// ptxas rejection of the whole module.
inline std::string ptxCompare(PtxExprLane& lane, const Args& args) {
  const kernelspec::ExprCompareOrder& order = args.compareOrder();
  std::string a = *args.a, b = *args.b;
  ExprOp op = args.node.op;
  const DataType compared = order.isFloat() ? args.operandTypeOf(0) : order.type;
  if (order.isFloat() && !ptxFloatRegisterType(compared))
    THROW_EXCEPTION(("PtxExprLane: a float comparison reads its operands as " + DataTypeUtils::asString(compared) +
                     ", which has no .f32 or .f64 register class")
                        .c_str());
  if (ptx_text::isImmediate(a) && ptx_text::isImmediate(b)) {
    a = ptxMaterialize(lane, a, compared);
  } else if (ptx_text::isImmediate(a)) {
    std::swap(a, b);
    op = ptxMirrored(op);
  }
  std::string type;
  if (order.isFloat()) {
    type = compared == DataType::DOUBLE ? "f64" : "f32";
  } else {
    const int containerBits = ptxContainerBits(kernelspec::integralHoldingOf(order.type, false).bits);
    type = order.isSigned() ? ptxSVariant(containerBits) : ptxUVariant(containerBits);
  }
  const bool isInteger = !order.isFloat();
  ptxRequireOperandClass(a, type, "setp");
  ptxRequireOperandClass(b, type, "setp");
  const std::string p = lane.ra->allocPred();
  *lane.out << "    setp." << ptxRelation(op, !isInteger) << "." << type << " " << p << ", " << a << ", " << b
            << ";\n";
  return ptxPredicateValue(lane, p);
}

inline std::string ptxNot(PtxExprLane& lane, const Args& args) {
  return ptxPredicateValue(lane, ptxTruth(lane, *args.a), true);
}

// ExprOp::TRUTH (ADR-0154 central update): mapped, not composed -- composing
// to the shared ne(x, 0) would hand a raw predicate operand to CMP_NE, which
// validateSignature now forbids (a raw operand may reach only TRUTH). Reuses
// ptxTruth, the same raw-aware (ptxValueType) truthiness ptxNot/ptxLogical
// already call.
inline std::string ptxTruthStatement(PtxExprLane& lane, const Args& args) {
  return ptxPredicateValue(lane, ptxTruth(lane, *args.a));
}

// ExprOp::BITCAST (ADR-0154): flips the operand's representation to the
// same-width opposite kind -- a float operand becomes the signed integer
// pattern of its width, an integer operand becomes the float of its width
// (kernelspec::kspecBitcastResultType, the one result-type rule every lane's
// BITCAST follows). The direction is read from the type the typed plan reads
// the operand in (ExprStatementArgs::operandTypeOf: the operand's own held
// type, converted into the node's scope first only when the node has one), as
// the MLIR lanes read the operand's own MLIR type: a graph whose operand is
// held in another domain than the one it computes in (TokenPrograms.h's key
// graph bit-casts a FLOAT accumulator inside an INTEGRAL walk) reinterprets
// that operand, never converts it. A plain mov.b32/mov.b64 between the float
// and raw-integer register classes, via the same ptxEmitBitcast this lane's
// own bf16 widen/narrow and round-to-odd code already reinterpret through.
//
// The result records the type it holds, which is the type the plan holds the
// node in (kspecBitcastResultType of the same operand type), so no consumer
// reads the integer pattern of a float operand as a float or the reverse.
inline std::string ptxBitcast(PtxExprLane& lane, const Args& args) {
  const DataType held = args.operandTypeOf(0);
  const DataType result = sd::kernelspec::kspecBitcastResultType(held);
  const sd::kernelspec::ElementTypeInfo& source = sd::kernelspec::elementTypeInfo(held);
  if (result == DataType::UNKNOWN || !sd::kernelspec::kspecBitcastWidthOk(source.storageBits)) {
    THROW_EXCEPTION(("PtxExprLane: BITCAST needs a 16-, 32- or 64-bit float or integer operand, not " +
                     DataTypeUtils::asString(held))
                        .c_str());
    return {};
  }
  const int bits = source.storageBits;
  ptxRequireOperandClass(*args.a, "b" + std::to_string(bits), "mov");
  const bool toFloat = source.isInteger();
  const std::string r = bits == 16
                            ? lane.ra->allocRaw16()
                            : (toFloat ? (bits == 64 ? lane.ra->allocDouble() : lane.ra->allocFloat())
                                       : (bits == 64 ? lane.ra->allocRaw64() : lane.ra->allocRaw32()));
  ptxEmitBitcast(*lane.out, r, bits, *args.a);
  lane.ra->storageTypes[r] = result;
  return r;
}

inline std::string ptxLogical(PtxExprLane& lane, const Args& args) {
  const std::string a = ptxTruth(lane, *args.a);
  const std::string b = ptxTruth(lane, *args.b);
  const std::string p = lane.ra->allocPred();
  *lane.out << "    " << (args.node.op == ExprOp::AND ? "and" : "or") << ".pred " << p << ", " << a << ", " << b
            << ";\n";
  return ptxPredicateValue(lane, p);
}

// cond ? x : y. The arms reach this statement in the one type the typed plan
// reads them in (ExprStatementArgs::operandTypeOf(1): ptxNodePolicy converted
// an arm that holds another), so the selp moves both in that type's own
// register class; the condition is tested in its own type (ptxTruth).
// ADR-0154: matchPositionProgram's map select(cond, sentinel, REDUCE_POSITION)
// (or the reverse arm order) pairs the position carrier's own always-INT64
// value beside its sentinel -- `*args.b`/`*args.c` already carry that value
// (ptxConstant renders the sentinel's positionCarrierConst-tagged node
// directly at INT64, since this lane's dispatch eagerly materializes every
// child through the op table); a position arm (the walk plan's positionValue)
// makes the plan read both arms as INT64, not this row's ambient type (which
// would otherwise narrow REDUCE_POSITION's own already-INT64 register and
// truncate a real position beyond the ambient type's range).
//
// Under INTEGRAL compute a floating value is read as stored, not widened
// (ExprGatherSources::gatherWidening widens only integer and BOOL operands --
// the kv stage graphs select between two gathered payload elements of the
// cache's own float type). Two arms held in one floating type are therefore
// moved in that type's own register class (selp.f32 / .f64 / .b16), never
// converted to the integer compute type: a conversion would replace every
// payload with its truncated integer and store those low bits as the float.
// A BOOL arm is a numeric 0/1 register in the compute type of the region that
// produced it, so the select moves it in that register's class. Each arm is
// checked against the select's type (ptxRequireOperandClass) before the selp
// is written.
inline std::string ptxSelect(PtxExprLane& lane, const Args& args) {
  const std::string p = ptxTruth(lane, *args.a);
  DataType type = args.operandTypeOf(1);
  if (type == DataType::BOOL) {
    // Truth-valued arms are held in the class of the region that produced them: a READ of BOOL storage is the
    // f32-truthy register, a comparison under INTEGRAL compute the compute integer's container (ptxPredicateValue).
    // Select their truths, as ptxLogical combines them, and hand back the compute-type 0/1 every boolean statement
    // produces: cond ? bool(b) : bool(c).
    const std::string tb = ptxTruth(lane, *args.b);
    const std::string tc = ptxTruth(lane, *args.c);
    const std::string pb = lane.ra->allocPred();
    const std::string np = lane.ra->allocPred();
    const std::string pc = lane.ra->allocPred();
    const std::string chosen = lane.ra->allocPred();
    *lane.out << "    and.pred " << pb << ", " << p << ", " << tb << ";\n";
    *lane.out << "    not.pred " << np << ", " << p << ";\n";
    *lane.out << "    and.pred " << pc << ", " << np << ", " << tc << ";\n";
    *lane.out << "    or.pred " << chosen << ", " << pb << ", " << pc << ";\n";
    return ptxPredicateValue(lane, chosen);
  }
  const char* suffix = nullptr;
  const std::string r = ptxAllocTyped(*lane.ra, type, suffix);
  ptxRequireOperandClass(*args.b, suffix, "selp");
  ptxRequireOperandClass(*args.c, suffix, "selp");
  *lane.out << "    selp." << suffix << " " << r << ", " << *args.b << ", " << *args.c << ", " << p << ";\n";
  lane.ra->storageTypes[r] = type == DataType::BOOL ? DataType::FLOAT32 : type;
  return r;
}

// Node `node`'s own index within `lane.graph`'s node array, or -1 when `lane.graph` is unbound or `node` is not
// one of its elements: ptxBoundedLoop reads its loop body's initial values by that index.
inline int32_t ptxNodeIndex(const PtxExprLane& lane, const ExprNode& node) {
  if (lane.graph == nullptr) return -1;
  const std::vector<ExprNode>& nodes = lane.graph->nodes();
  if (nodes.empty()) return -1;
  const ExprNode* base = nodes.data();
  const ExprNode* ptr = &node;
  if (ptr < base || ptr >= base + nodes.size()) return -1;
  return static_cast<int32_t>(ptr - base);
}

// BOUNDED_LOOP: this lane's own top doc comment says
// PTX text is flat, not nested expressions -- but that is a statement
// about *expression composition*, not about control flow. PTX virtual
// registers are plain mutable registers, not real SSA: a register written
// in one basic block and read again after a branch back into that same
// block keeps whatever the last write committed, so a loop-carried value
// needs no phi. PTX also has real labels and predicated branches
// (setp + @p bra / @!p bra). So, like nvBoundedLoop (NvrtcKernelExprLane.h,
// which emits a C `for` into the open kernel's statement stream), this
// lane opens the loop directly in the shared instruction stream
// (*lane.out) every other statement here already writes into immediately.
//
// K carried registers hold the loop-carried state, each in its initial value's
// own type: the type recorded for it (PtxExprLane::recordedType), else the type
// the typed plan holds the initial value in (ExprStatementArgs::heldTypeOf: the
// plan types every carried slot by its initial value). A float-scoped loop
// (igamma computes in DOUBLE under any storage) holds its state in its scope's
// type, because narrowing state on every back-edge changes convergence: its
// initial values convert into the scope, and one wider than the scope THROWs.
// A separate .b64-scratch induction counter -- not one of the K carried slots, the
// same split nvBoundedLoop's own __bi<N>_ counter makes -- bounds the iteration count
// against the compile-time loopCap immediate. The entry test is at the
// head (a pre-test loop, matching native's `for (i = 0; i < cap; i++)`):
// within cap, a committed iteration always runs its body and commits its
// update before the continue flag is even tested, so once the cap is
// reached the next iteration's body never runs at all, leaving the
// carried registers at their last committed values -- never an off-by-one
// (the same bound nvBoundedLoop's own doc comment states for its C `for`).
//
// KernelExprEmitter.h's emitNode() calls this Statement directly for
// BOUNDED_LOOP (bypassing any node-policy copy -- see its own doc
// comment), so this function is itself responsible for forcing (and
// restoring) the node's own annotated precision around exactly the
// args.loopStep call below -- the same save/force/restore pattern every
// other composing lane's BOUNDED_LOOP Statement uses
// (CpuKernelExprLane.cpp / VulkanOpLowerings.cpp's kexprBoundedLoop,
// NvrtcKernelExprLane.h's nvBoundedLoop, TritonKernelExprLane.cpp's
// kexprBoundedLoop). args.loopStep is called exactly once
// (ExprStatementArgs's own doc comment): its side effect -- the loop
// body's own instructions -- is emitted directly into `out` right here,
// between the head label/entry test above and the commit/back-edge below.
inline std::string ptxBoundedLoop(PtxExprLane& lane, const Args& args) {
  std::ostringstream& out = *lane.out;
  PtxRegAlloc& ra = *lane.ra;
  const std::vector<std::string>& initial = *args.loopInitial;
  const size_t k = initial.size();
  const int32_t loopIndex = ptxNodeIndex(lane, args.node);
  if (loopIndex < 0) THROW_EXCEPTION("PtxExprLane: BOUNDED_LOOP is not a node of the graph bound to the lane");
  const sd::kernelspec::ExprLoopBody& loopDef = lane.graph->loopBody(loopIndex);
  if (loopDef.initialValues.size() != k)
    THROW_EXCEPTION(("PtxExprLane: BOUNDED_LOOP carries " + std::to_string(loopDef.initialValues.size()) +
                     " slots but was handed " + std::to_string(k) + " initial values")
                        .c_str());

  const DataType savedFloatCompute = lane.floatCompute;
  const bool floatScope = args.node.computeType != DataType::UNKNOWN;
  if (floatScope) {
    // admitPtxNodePolicy declines a loop node scoped to an integer type: the carried registers below are
    // typed by a float scope or by the walk's own compute type, never by a node's integer scope.
    if (!ptxScopeSupported(args.node.computeType) || ptxIntegralScope(args.node.computeType))
      THROW_EXCEPTION(("PtxExprLane: a BOUNDED_LOOP scoped to " + DataTypeUtils::asString(args.node.computeType) +
                       " reached emission, but the generated PTX opens a loop in a .f32 or .f64 scope or the walk's "
                       "own compute type")
                          .c_str());
    lane.floatCompute = ptxScopeFloat(args.node.computeType);
  }
  const DataType scopeType = lane.floatCompute;

  // A carried register of `type`'s register class, recorded as that type; `suffix` is the class's move type.
  const auto declareCarried = [&](DataType type, const char*& suffix) -> std::string {
    const std::string reg = ptxAllocTyped(ra, type, suffix);
    ra.storageTypes[reg] = type;
    return reg;
  };

  std::vector<DataType> types(k);
  std::vector<const char*> suffixes(k, nullptr);
  std::vector<std::string> carried(k);
  for (size_t i = 0; i < k; ++i) {
    const DataType recorded = lane.recordedType(initial[i]);
    const DataType held = recorded != DataType::UNKNOWN ? recorded : args.heldTypeOf(loopDef.initialValues[i]);
    if (held == DataType::UNKNOWN)
      THROW_EXCEPTION(("PtxExprLane: BOUNDED_LOOP slot " + std::to_string(i) + " starts from " + initial[i] +
                       ", a value with no recorded type and no type in the typed plan")
                          .c_str());
    if (floatScope && held != scopeType &&
        sd::kernelspec::elementTypeInfo(held).valueBits > sd::kernelspec::elementTypeInfo(scopeType).valueBits)
      THROW_EXCEPTION(("PtxExprLane: BOUNDED_LOOP slot " + std::to_string(i) + " starts from " + initial[i] +
                       ", a " + DataTypeUtils::asString(held) + ", but the loop's scope computes in " +
                       DataTypeUtils::asString(scopeType))
                          .c_str());
    // A BOOL value is a numeric 0/1 register of the compute class that produced it.
    types[i] = floatScope ? scopeType : (held == DataType::BOOL ? ptxComputeType(lane) : held);
    carried[i] = declareCarried(types[i], suffixes[i]);
    // The conversion writes its own instructions: resolve it before the mov line is begun.
    const std::string start = ptxOperandAs(lane, initial[i], types[i]);
    out << "    mov." << suffixes[i] << " " << carried[i] << ", " << start << ";\n";
  }

  // Separate .b64 scratch induction counter (ptxAllocContainer's own
  // 64-bit class -- generic bit-pattern storage, freely reusable by any
  // 64-bit-wide instruction regardless of signedness).
  const std::string counter = ptxAllocContainer(ra, 64);
  out << "    mov.s64 " << counter << ", 0;\n";

  const std::string head = ra.allocLabel("BL_HEAD_");
  const std::string done = ra.allocLabel("BL_DONE_");
  const std::string pCap = ra.allocPred();
  out << head << ":\n";
  out << "    setp.ge.s64 " << pCap << ", " << counter << ", " << args.loopCap << ";\n";
  out << "    @" << pCap << " bra " << done << ";\n";

  const std::vector<std::string> next = args.loopStep(carried);
  if (next.size() != k + 1)
    THROW_EXCEPTION(("PtxExprLane: BOUNDED_LOOP body yields " + std::to_string(next.size()) + " values for " +
                     std::to_string(k) + " carried slots; it must yield the next value of each, then the continue "
                     "flag")
                        .c_str());

  // Snapshot the whole tuple before writing any carried register: a step
  // may return another carried slot directly (including swaps).
  std::vector<std::string> committed(k);
  for (size_t i = 0; i < k; ++i) {
    committed[i] = declareCarried(types[i], suffixes[i]);
    const std::string value = ptxOperandAs(lane, next[i], types[i]);
    out << "    mov." << suffixes[i] << " " << committed[i] << ", " << value << ";\n";
  }
  const std::string more = ptxTruth(lane, next[k]);
  for (size_t i = 0; i < k; ++i)
    out << "    mov." << suffixes[i] << " " << carried[i] << ", " << committed[i] << ";\n";
  out << "    add.s64 " << counter << ", " << counter << ", 1;\n";
  // next[k]: the trailing "still open" flag (ExprStatementArgs's own doc
  // comment). ptxTruth's truthOf fast path reuses the backing predicate
  // directly when this value came straight out of a comparison -- one
  // setp per comparison, never a redundant re-test -- exactly as it does
  // for any other boolean consumer in this file. Index -1 is always safe
  // (ptxLiteral's own bounds check): the trailing flag is a loop-body
  // intermediate, never a literal/scalar-param leaf of the outer graph.
  out << "    @!" << more << " bra " << done << ";\n";
  out << "    bra " << head << ";\n";
  out << done << ":\n";

  args.loopOutputs->assign(k, std::string());
  for (size_t slot = 0; slot < k; ++slot) (*args.loopOutputs)[slot] = carried[slot];
  lane.floatCompute = savedFloatCompute;
  return std::string();
}

// ── node policy ──────────────────────────────────────────────────────────────
//
// The typed plan (ADR-0161; ExprStatementArgs::held, heldTypeOf, operandTypeOf)
// states the type every node's value is held in and the type every operand is
// read in. admitPtxNodePolicy (above, with the other admissions) decides what
// the generated PTX can scope; ptxNodePolicy realizes the plan at emission.

// Operand `slot` of `args.node`, the child node `child`, in the type the typed
// plan reads it in (ExprStatementArgs::heldTypeOf and operandTypeOf): converted
// through ptxCastStorage exactly where the type the child holds differs from
// it. No node is exempted by its op: a raw predicate (read in its storage
// type), a position (INT64), a BITCAST operand (read in its own type), an
// unscoped node of an INTEGRAL walk, a SELECT's arms, a comparison's operands
// and a shift's count and value are read in the one type the plan states, so
// they convert only when they hold another. A BOOL-held child is a numeric 0/1
// register in the compute type of the region that produced it, so it converts
// from the type that register recorded. An operand read as BOOL is a truth
// value, tested in the type it holds (ptxTruth): it never converts. An
// operand the plan states no type for is left as it is.
inline std::string ptxPlannedOperand(PtxExprLane& lane, const Args& args, const std::string* value, int32_t child,
                                     int slot) {
  if (value == nullptr) return std::string();
  const DataType held = args.heldTypeOf(child);
  const DataType to = args.operandTypeOf(slot);
  if (held == DataType::UNKNOWN || to == DataType::UNKNOWN || held == to || to == DataType::BOOL) return *value;
  const DataType from = held == DataType::BOOL ? ptxValueType(lane, *value) : held;
  if (from == to) return *value;
  const std::string source = ptx_text::isImmediate(*value) ? ptxMaterialize(lane, *value, from) : *value;
  std::string reason;
  const std::string converted = ptxCastStorage(*lane.out, *lane.ra, source, from, to, reason);
  if (converted.empty())
    THROW_EXCEPTION(("PtxExprLane: " + std::string(kernelspec::exprOpName(args.node.op)) + " operand " +
                     std::to_string(slot) + " is " + DataTypeUtils::asString(from) + " but is read as " +
                     DataTypeUtils::asString(to) + ": " + reason)
                        .c_str());
  lane.ra->storageTypes[converted] = to;
  return converted;
}

// `result`, the value `args.node`'s statement returned, as the typed plan
// holds it: recorded as args.held in the allocator, under the register that
// holds it, where no load or statement recorded a type (an integer container,
// a BITCAST's result, a loop's carried register). A recorded type is kept: the
// emitter's cross-check (PtxExprLane::exprValueType) reports it when the plan
// holds the node in another. A BOOL value is held as this lane's f32-truthy
// register, so the type recorded for its register is the compute class and its
// truth is recorded beside it (PtxRegAlloc::truthValues). An immediate has no
// register, so nothing is recorded for it.
inline std::string ptxHeld(PtxExprLane& lane, const Args& args, const std::string& result) {
  if (args.held == DataType::UNKNOWN)
    THROW_EXCEPTION(("PtxExprLane: " + std::string(kernelspec::exprOpName(args.node.op)) +
                     " reached emission with no type in the typed plan")
                        .c_str());
  if (ptx_text::isImmediate(result)) return result;
  if (args.held == DataType::BOOL) lane.ra->truthValues.insert(result);
  if (lane.recordedType(result) != DataType::UNKNOWN) return result;
  lane.ra->storageTypes[result] = args.held == DataType::BOOL ? DataType::FLOAT32 : args.held;
  return result;
}

inline std::string ptxNodePolicy(PtxExprLane& lane, const Args& args, PtxExprTable::Statement original) {
  // A scoped node under an INTEGRAL lane promotes into this scope's
  // float type instead of running unscoped (admitPtxNodePolicy above,
  // same contract): native's generic primitive runs the whole statement in
  // float32/64, reading the integer operands in that type, as the plan states.
  // An integer scope runs its node integral at that type's width inside any
  // walk (a float walk's INT32 BIT_AND / OR / XOR over float storage,
  // composeFloatBitwiseOperands): the operands the plan reads in that type
  // were converted into it above (ptxPlannedOperand), and the node's result
  // is held in it (ptxHeld) for the CONVERT the walk built out of the scope.
  if (args.node.computeType != DataType::UNKNOWN && !ptxScopeSupported(args.node.computeType))
    THROW_EXCEPTION(("PtxExprLane: a node scoped to " + DataTypeUtils::asString(args.node.computeType) +
                     " reached emission, but the generated PTX scopes a node in .f32, .f64 or an integer type")
                        .c_str());
  const DataType integralTarget =
      ptxIntegralScope(args.node.computeType)
          ? args.node.computeType
          : (lane.integral && args.node.computeType == DataType::UNKNOWN &&
                     ptxIntegralScope(args.held) && args.held != ptxComputeType(lane)
                 ? args.held
                 : DataType::UNKNOWN);
  const bool integralScope = integralTarget != DataType::UNKNOWN;
  const bool promoteToFloatScope = lane.integral && args.node.computeType != DataType::UNKNOWN && !integralScope;
  // Copy the args whole and replace only a/b/c: a brace rebuild would drop
  // the raw-truthiness and loop fields the wrapped statement reads.
  const std::string a = ptxPlannedOperand(lane, args, args.a, args.node.a, 0),
                    b = ptxPlannedOperand(lane, args, args.b, args.node.b, 1),
                    c = ptxPlannedOperand(lane, args, args.c, args.node.c, 2);
  Args typed = args;
  typed.a = args.a ? &a : nullptr;
  typed.b = args.b ? &b : nullptr;
  typed.c = args.c ? &c : nullptr;
  // The function-boundary family's own float-scoped node (this statement's
  // `result`) feeds an explicit CONVERT(storage) node the walk built in-graph
  // (composeIntegralFloatReturn, KernelExprMath.cpp), which this lane's
  // ptxConvertStatement narrows through ptxCastStorage's
  // SATURATING_FLOAT_TO_INT rule: narrowing here too would narrow the same
  // value twice, with the wrong rule the second time.
  if (lane.integral && !promoteToFloatScope && !integralScope) return ptxHeld(lane, args, original(lane, typed));
  PtxExprLane scoped = lane;
  if (integralScope) {
    ptxScopeIntegral(scoped, integralTarget);
    return ptxHeld(lane, args, original(scoped, typed));
  }
  if (promoteToFloatScope) scoped.integral = false;
  scoped.walkFloatCompute = lane.floatCompute;
  if (args.node.computeType != DataType::UNKNOWN) scoped.floatCompute = ptxScopeFloat(args.node.computeType);
  return ptxHeld(lane, args, original(scoped, typed));
}

// ── table ────────────────────────────────────────────────────────────────

inline const ExprLaneTable<PtxExprLane>& ptxExprTable() {
  static const ExprLaneTable<PtxExprLane> table = [] {
    ExprLaneTable<PtxExprLane> lane;
    lane.nodePolicy(ptxNodePolicy, admitPtxNodePolicy, true);
    lane.map(ExprOp::INPUT, ptxInput)
        .map(ExprOp::SCALAR_PARAM, ptxConstant)
        .map(ExprOp::CONST_F, ptxConstant)
        .map(ExprOp::NEG, ptxNeg)
        .map(ExprOp::ABS, ptxAbs)
        .map(ExprOp::SQRT, ptxSqrt)
        .map(ExprOp::FLOOR, ptxFloor)
        .map(ExprOp::CEIL, ptxCeil)
        .map(ExprOp::RINT, ptxRint)
        .map(ExprOp::TRUNC, ptxTrunc)
        .map(ExprOp::ROUND, ptxRound)
        .map(ExprOp::STORAGE_ROUND, ptxStorageRound)
        .map(ExprOp::NOT, ptxNot)
        .map(ExprOp::MUL, ptxMul)
        .map(ExprOp::DIV, ptxDiv)
        // MIN/MAX are native's sd_min/sd_max ternaries (composeMinTernary/
        // composeMaxTernary) over ptxCompare and ptxSelect.
        .compose(ExprOp::MIN)
        .compose(ExprOp::MAX)
        .map(ExprOp::AND, ptxLogical)
        .map(ExprOp::OR, ptxLogical)
        .map(ExprOp::SELECT, ptxSelect)
        .map(ExprOp::FMA, ptxFma)
        .map(ExprOp::ADD, ptxSum, admitPtxSum)
        .map(ExprOp::SUB, ptxSum, admitPtxSum);
    for (ExprOp op : {ExprOp::CMP_LT, ExprOp::CMP_LE, ExprOp::CMP_GT, ExprOp::CMP_GE, ExprOp::CMP_EQ, ExprOp::CMP_NE})
      lane.map(op, ptxCompare);
    // The libm rounding functions are the exact cvt statements mapped above.
    // Every other libm-backed op (kernelspec::exprMathFunction) calls
    // PtxLibmModule's spliced wrapper (ptxLibmCall): PTX's own .approx
    // instructions (ex2/lg2/sin/cos/tanh.approx) are not correctly rounded,
    // so they are never used for these ops even when one exists -- the
    // splice reaches the identical libdevice expansion NvrtcKernelExprLane
    // already proves bit-exact with eager native CUDA.
    constexpr ExprOp cvtRounding[] = {ExprOp::FLOOR, ExprOp::CEIL, ExprOp::RINT, ExprOp::TRUNC, ExprOp::ROUND};
    for (int ordinal = 0; ordinal < sd::kernelspec::kExprOpCount; ++ordinal) {
      const auto op = static_cast<ExprOp>(ordinal);
      if (!sd::kernelspec::exprMathFunction(op) ||
          std::find(std::begin(cvtRounding), std::end(cvtRounding), op) != std::end(cvtRounding))
        continue;
      lane.map(op, ptxLibmCall);
    }
    // INTEGRAL compute (bindTypes): BIT_AND/OR/XOR/NOT and SHL/SHR are
    // mapped directly (ptxBitwise/ptxBitNot/ptxShift); MUL_HI composes from
    // SHR/BIT_AND/MUL/ADD via the shared composeMulHi expansion
    // (KernelExprMath.cpp) rather than a hand-written wide-multiply sequence
    // -- the same choice NvrtcKernelExprLane.h makes. Comparisons, NOT,
    // AND/OR and SELECT are typed above for either compute class.
    lane.map(ExprOp::BIT_AND, ptxBitwise)
        .map(ExprOp::BIT_OR, ptxBitwise)
        .map(ExprOp::BIT_XOR, ptxBitwise)
        .map(ExprOp::BIT_NOT, ptxBitNot)
        .map(ExprOp::SHL, ptxShift)
        .map(ExprOp::SHR, ptxShift)
        .compose(ExprOp::MUL_HI)
        .map(ExprOp::POSITION_WORD, ptxPositionWord)
        .map(ExprOp::OUTPUT_COORD, ptxOutputCoord)
        .map(ExprOp::OUTPUT_EXTENT, ptxOutputExtent)
        .map(ExprOp::SCALAR_INTEGRAL, ptxScalarIntegral)
        .map(ExprOp::REDUCE_POSITION, ptxReduceOrdinal)
        .map(ExprOp::INPUT_GATHER, ptxInputGather);
    // LGAMMA/DIGAMMA/POLYGAMMA: same composition every other lane without a
    // native primitive for these three uses -- see NvrtcKernelExprLane.h's
    // identical wiring and composeLgamma/composeDigamma/composePolygamma
    // (KernelExprMath.cpp) for the native templatemath.h/gammaMathFunc.h
    // port these expand into.
    lane.compose(ExprOp::LGAMMA).compose(ExprOp::DIGAMMA).compose(ExprOp::POLYGAMMA);
    // EXP_SCALED: not covered by the generic exprMathFunction loop above (no
    // libdevice wrapper computes exp(x)*2^scale in one call), so this
    // composes explicitly. composeExpScaled (KernelExprMath.cpp) expands
    // through expCore, which reaches RINT (mapped above), FLOOR, SELECT,
    // CMP_LT and ADD/SUB/MUL/DIV/NEG -- every one mapped directly, never
    // supplied, so this composes cleanly the same way MIN/MAX/MUL_HI/
    // LGAMMA/DIGAMMA/POLYGAMMA/IGAMMA/IGAMMAC already do.
    lane.compose(ExprOp::EXP_SCALED);
    // FAST_EXP composes its width split centrally; only the __expf primitive
    // (no libm name, so outside the loop above) is mapped.
    lane.compose(ExprOp::FAST_EXP);
    lane.map(ExprOp::FAST_EXP_APPROX, ptxFastExpApprox);
    // BOUNDED_LOOP: this lane's flat, register-allocated instruction list does
    // have a label/branch primitive (PTX setp + @p bra / @!p bra) and its
    // virtual registers are mutable, not real SSA, so a loop-carried value
    // needs no phi -- see ptxBoundedLoop above for the real loop this lane
    // now opens. IGAMMA/IGAMMAC (the only composition that reaches
    // BOUNDED_LOOP) compose through it the same way Cpu/Vulkan/Nvrtc/
    // Triton do -- see KernelExpr.h's ExprOp::BOUNDED_LOOP doc comment.
    // TensorOp::LOOP (this lane's TensorLaneTable below) is a different,
    // tensor-level MAP-program construct and is unaffected by this.
    lane.map(ExprOp::BOUNDED_LOOP, ptxBoundedLoop)
        .compose(ExprOp::IGAMMA)
        .compose(ExprOp::IGAMMAC);
    // TRUTH (ADR-0154 central update): mapped, not composed -- composing to
    // the shared ne(x, 0) would hand a raw predicate operand to CMP_NE,
    // which validateSignature now forbids.
    lane.map(ExprOp::TRUTH, ptxTruthStatement);
    lane.map(ExprOp::CONVERT, ptxConvertStatement);
    lane.map(ExprOp::BITCAST, ptxBitcast);
    // FMA (primitive-dtype-domains.md step 1): ptxFma above always emits
    // one fma.rn.f32/f64 instruction, PTX's float/double-only fused
    // multiply-add. No INTEGER/BOOL dtype-domain reject is declared for it:
    // ExprOp::FMA's own integral composition (exprIntegralComposition,
    // KernelExprMath.cpp) expands an integral-context FMA into its mul+add
    // primitives before any walk reaches a statement call, independent of
    // this lane's float-only ptxFma mapping, so this lane keeps its native
    // map and still composes correctly for integer/bool.
    // The dtype domain this table admits (LaneDtypeDomain.h): float and integer arithmetic NATIVE, an integer-only
    // op no float node, and HALF / BFLOAT16 and the FP8 byte codes carried as storage only (bindTypes).
    sd::kernelspec::LaneDtypeDomainReasons domain;
    domain.integerOnlyAtFloat =
        "an integer-only op has no float form: a float walk reads its operands in an integer scope "
        "(composeFloatBitwiseOperands) and runs the node there as PTX integer arithmetic";
    domain.narrowFloatCarried =
        "the generated PTX loads, selects (selp.b16) and stores HALF / BFLOAT16 raw in a .b16 register and never "
        "computes in it: arithmetic over it is widened to .f32 centrally";
    domain.fp8Carried =
        "the generated PTX loads, selects (selp.b16) and stores the FLOAT8 / FLOAT8_E5M2 byte code in a .b16 register "
        "and never computes in it: arithmetic over it is widened to .f32 centrally";
    sd::kernelspec::declareCarriedStorageDtypeDomain(lane, domain);
    lane.seal(sd::kernelspec::kEnginePtx);
    return lane;
  }();
  return table;
}

// FILL. A literal FILL bound as a storage-only carry of a narrow float (positionFillCarried: a pad's
// constant at an FP8 output, whose compute is its own storage; a recurrence's carried output
// initializer) is a typed constant of that storage, never an .f32 register labelled as one: the literal is
// materialized in .f32 and narrowed into the carried storage by the conversion the arithmetic route's
// NARROW applies (ptxCastStorage), so the bits it stores are the bits that route stores.
inline std::vector<std::string> ptxFill(PtxExprLane& lane, const TensorArgs& args) {
  const kernelspec::ExprLiteral& literal = args.resolvedLiteral();
  if (lane.isStorageCarried() && !literal.integral) {
    std::string reason;
    const std::string held = ptxLiteralValue(lane, literal);
    const std::string typed =
        ptxCastStorage(*lane.out, *lane.ra, held, DataType::FLOAT32, lane.boundType, reason);
    if (!reason.empty()) {
      THROW_EXCEPTION(("PtxExprLane: FILL of a carried " + DataTypeUtils::asString(lane.boundType) +
                       " constant: " + reason)
                          .c_str());
      return {};
    }
    return {typed};
  }
  return {ptxLiteralValue(lane, literal)};
}

inline std::vector<std::string> ptxBroadcast(PtxExprLane&, const TensorArgs& args) { return {args.operands[0]}; }

// OFFSET / TAKE / SELECT: an index read's (ADR-0128) address, load and
// select arithmetic, rendered as PTX instructions. The addressing, clamp /
// zero-fill policy and index decode are the shared program's
// (MapTemplates.h's emitIndexRead); these statements only spell its tokens.

// OFFSET: bound + Σ_d c_d · scales[d] at the MAP position's coordinate c over
// `shape`, at the INTEGRAL compute width the index read's arithmetic runs in.
inline std::vector<std::string> ptxOffset(PtxExprLane& lane, const TensorArgs& args) {
  if (lane.module == nullptr) THROW_EXCEPTION("PtxExprLane: OFFSET on a lane with no module");
  return {ptxFoldGatherOffset(*lane.out, *lane.ra, lane.mapPosition(), args.shape, args.scales, args.bound,
                              lane.integral ? lane.integerBits : 64)};
}

// TAKE: stream `args.stream`'s element at the C-order position operands[0]
// (an OFFSET result, already clamped in range), in its storage `type`; the
// loaded register's storage class is recorded so a later SELECT reads it back
// in that class rather than the INTEGRAL compute type.
inline std::vector<std::string> ptxTake(PtxExprLane& lane, const TensorArgs& args) {
  if (lane.module == nullptr) THROW_EXCEPTION("PtxExprLane: TAKE on a lane with no module");
  std::string position = args.operands[0];
  // The position's width is its register's own class: the OFFSET that made it
  // may have run under the index read's narrower integral types (ADR-0128)
  // even when TAKE runs after the dispatch rebound its own types. An OFFSET
  // result is clamped in range, hence non-negative: zero extension is exact.
  const int container = position.rfind("rs", 0) == 0 ? 16 : position.rfind("rb", 0) == 0 ? 32 : 64;
  if (container != 64) {
    const std::string wide = lane.ra->allocRaw64();
    *lane.out << "    cvt.u64." << ptxUVariant(container) << " " << wide << ", " << position << ";\n";
    position = wide;
  }
  return {lane.loadStream(args.stream, position, 'c', args.type)};
}

// mask ? a : b, through the mask's own predicate (ptxTruth / ra.truthOf: the
// mask is a comparison / logical result, so the fast path hits; the
// placeholder node index -1 is never consulted). The branch type comes from
// the operand itself (ptxValueType, correct for a TAKE result thanks to its
// storageTypes record), not the INTEGRAL compute type.
inline std::vector<std::string> ptxSelectTensor(PtxExprLane& lane, const TensorArgs& args) {
  const std::string p = ptxTruth(lane, args.operands[0]);
  const DataType type = ptxValueType(lane, args.operands[1]);
  const std::string x = ptxOperandAs(lane, args.operands[1], type);
  const std::string y = ptxOperandAs(lane, args.operands[2], type);
  const char* suffix = nullptr;
  const std::string r = ptxAllocTyped(*lane.ra, type, suffix);
  *lane.out << "    selp." << suffix << " " << r << ", " << x << ", " << y << ", " << p << ";\n";
  lane.ra->storageTypes[r] = type;
  if (lane.ra->truthValues.count(args.operands[1]) != 0 && lane.ra->truthValues.count(args.operands[2]) != 0)
    lane.ra->truthValues.insert(r);
  return {r};
}

// ── the section-5 interface (RowDispatch.h) ─────────────────────────────────
//
// One `.visible .entry ptx_stage<N>` per stage, all over the module's
// arguments (JitGraphBackendCommon.h's argument ABI): one .u64 pointer per
// kernel.inputs then kernel.outputs entry (pin<i>, pout<k>), one per bound
// scratch (pscr<j>), then each tensor's element strides as a 64-byte
// .param block (sti<i>, sto<k>). stage.lanes == 0 grid-strides krow over
// stage.rows positions; stage.lanes > 0 runs one row per block of
// stage.lanes threads (klane), block-striding krow, with bar.sync closing
// each row.

namespace ptx_text {

// isImmediate is declared earlier in this file (right before PtxConvLane),
// which needs it before this namespace's own usual position; reopening the
// namespace here keeps indexLiteral/sameOperands where callers expect them.

// The value of a decimal Index immediate (PtxExprLane::constant's form).
inline bool indexLiteral(const std::string& text, LongType& value) {
  const size_t first = !text.empty() && text[0] == '-' ? 1 : 0;
  if (first >= text.size() || text.size() - first > 18) return false;
  for (size_t i = first; i < text.size(); ++i)
    if (!std::isdigit(static_cast<unsigned char>(text[i]))) return false;
  value = static_cast<LongType>(std::stoll(text));
  return true;
}

inline bool sameOperands(const std::vector<SlotOperand>& a, const std::vector<SlotOperand>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (a[i].role != b[i].role || a[i].type != b[i].type || a[i].shape != b[i].shape || a[i].id != b[i].id)
      return false;
  return true;
}

}  // namespace ptx_text

inline void ptxRequireOpenKernel(const PtxExprLane& lane, const char* what) {
  if (lane.module == nullptr || !lane.module->open)
    THROW_EXCEPTION((std::string("PtxExprLane: ") + what + " outside an open kernel").c_str());
}

// `index` in a .b64 register: an immediate is moved into a fresh one, and a
// .b16/.b32 integer extended into one. A position program or OFFSET under
// INTEGRAL compute narrowed to its index type (ADR-0128) leaves its result in
// that container, and every Index instruction here is .s64. The extension
// follows the register's recorded integer type; a .b16 / .b32 register no
// producer recorded has no signedness to extend by and THROWs naming it.
inline std::string ptxIndexRegister(PtxExprLane& lane, const std::string& index) {
  if (ptx_text::isImmediate(index)) {
    const std::string r = lane.ra->allocRaw64();
    *lane.out << "    mov.s64 " << r << ", " << index << ";\n";
    return r;
  }
  const int container = index.rfind("rs", 0) == 0 ? 16 : index.rfind("rb", 0) == 0 ? 32 : 64;
  if (container == 64) return index;
  int heldBits = 0;
  bool heldSigned = true;
  if (!ptxIntegerComputeType(ptxValueType(lane, index), heldBits, heldSigned))
    THROW_EXCEPTION(("PtxExprLane: the Index value `" + index + "` is a .b" + std::to_string(container) +
                     " register holding " + DataTypeUtils::asString(ptxValueType(lane, index)) +
                     ", which is not an integer the address arithmetic extends")
                        .c_str());
  const bool isSigned = heldSigned;
  const std::string r = lane.ra->allocRaw64();
  *lane.out << "    cvt." << (isSigned ? "s64." : "u64.") << (isSigned ? ptxSVariant(container) : ptxUVariant(container))
            << " " << r << ", " << index << ";\n";
  lane.ra->storageTypes[r] = DataType::INT64;
  return r;
}

// An Index instruction's operand: an immediate as written, a register as a
// .b64 one (ptxIndexRegister). Resolve operands before writing the
// instruction: the extension is an instruction of its own.
inline std::string ptxIndexOperand(PtxExprLane& lane, const std::string& index) {
  return ptx_text::isImmediate(index) ? index : ptxIndexRegister(lane, index);
}

// The register holding axis `axis`'s element stride of kernel argument
// `argument` (an input, or an output when `isOutput`), loaded once per kernel
// from its stride block in the kernel prologue.
inline std::string ptxStrideRegister(PtxExprLane& lane, bool isOutput, int argument, int axis) {
  PtxKernelModule& module = *lane.module;
  const int key = isOutput ? -(argument + 1) : argument;
  const auto found = module.strides.find({key, axis});
  if (found != module.strides.end()) return found->second;
  const std::string reg = "sv" + std::to_string(module.strideRegisters++);
  module.prologue << "    ld.param.s64 " << reg << ", [" << (isOutput ? "sto" : "sti") << argument << "+"
                  << 8 * axis << "];\n";
  module.strides.emplace(std::make_pair(key, axis), reg);
  return reg;
}

// Stores `value` (held in `type`'s register class; BOOL: any value, stored as
// C's truthiness) at element `offset` of the buffer whose base is `base`.
inline void ptxStoreValue(PtxExprLane& lane, const std::string& base, const std::string& offset, const std::string& value,
                          DataType type) {
  std::ostringstream& out = *lane.out;
  PtxRegAlloc& ra = *lane.ra;
  if (type == DataType::BOOL) {
    std::string held = value;
    // An immediate names no register: a composition built it in the compute type.
    if (ptx_text::isImmediate(held)) held = ptxMaterialize(lane, held, ptxComputeType(lane));
    const std::string truth = ptxTruth(lane, held);
    const std::string byte = ra.allocRaw16();
    out << "    selp.u16 " << byte << ", 1, 0, " << truth << ";\n";
    out << "    add.s64 adr0, " << base << ", " << offset << ";\n";
    out << "    st.global.u8 [adr0], " << byte << ";\n";
    return;
  }
  const std::string held = ptx_text::isImmediate(value) ? ptxMaterialize(lane, value, type) : value;
  // A store never converts: KernelSpec NARROWs every value into its storage
  // type first. A .f32/.f64 register reaching storage of another class would
  // be stored as its raw low bits, so it is a missing central NARROW.
  const int heldWidth = ra.floatWidth(held);
  const int storageWidth = type == DataType::FLOAT32 ? 32 : type == DataType::DOUBLE ? 64 : 0;
  if (heldWidth != 0 && heldWidth != storageWidth)
    THROW_EXCEPTION(("PtxExprLane: a stored ." + std::string(heldWidth == 64 ? "f64" : "f32") + " value is not in " +
                     DataTypeUtils::asString(type) + " storage; the KernelSpec program must NARROW it before the store")
                        .c_str());
  std::string reason;
  ptxStoreRawAtOffset(out, ra, base, offset, held, type, reason);
  if (!reason.empty()) THROW_EXCEPTION(reason.c_str());
}

inline std::string PtxExprLane::bindTypes(const LaneTypes& types) {
  int bits = 0;
  bool isSigned = true;
  // A storage-only binding (LaneTypes::storageOnly) carries typed values
  // unchanged: no arithmetic and no conversion runs in the region, so `compute`
  // only names the carried value type. The central dispatch binds a body-less
  // movement's rest state this way (dispatchLaneTypes: concat, pad, reshape,
  // permute, a compaction's SELECT, sequence_mask ...) and exempts it from the
  // narrow-compute rule (bindLaneTypes), which is about arithmetic. HALF /
  // BFLOAT16 are held here raw in a .b16 register and FLOAT8 / FLOAT8_E5M2 as
  // their byte code in the same carrier -- the registers this lane already
  // loads, selects (selp.b16) and stores (ptxLoadRawAtOffset, ptxSelectTensor,
  // ptxStoreRawAtOffset: the storageTypes record of each register's type), so
  // the binding is taken instead of refused by the arithmetic rule below. The
  // carried type is never computed in: any arithmetic over it was widened to
  // FLOAT32 by the central binding before it reached this lane.
  const bool carried = types.storageOnly && ptxCarriedStorage(types.compute);
  if (ptxIntegerComputeType(types.compute, bits, isSigned)) {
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
           "; PTX holds values in .f32 / .f64 registers or a fixed-width integer container";
  }
  boundType = types.compute;
  storage = types.storage;
  scalars = types.scalars;
  walkFloatCompute = DataType::UNKNOWN;
  return "";
}

inline std::string PtxExprLane::beginKernel(const DispatchKernel& kernel, const KernelStage& stage,
                                            const std::vector<KernelScratch>& scratch) {
  const auto operandReason = [](const SlotOperand& operand, const char* role, size_t ordinal) -> std::string {
    const std::string which = std::string("kernel ") + role + " " + std::to_string(ordinal);
    if (!ptxStorageTyped(operand.type))
      return which + " is " + DataTypeUtils::asString(operand.type) + ", which the PTX lane holds no register class for";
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
    if (!ptxStorageTyped(scratch[static_cast<size_t>(index)].type))
      return "scratch " + std::to_string(index) + " is " +
             DataTypeUtils::asString(scratch[static_cast<size_t>(index)].type) +
             ", which the PTX lane holds no register class for";
  }
  const size_t paramBytes = jitKernelParamBytes(kernel.inputs.size() + kernel.outputs.size(), stage.scratch.size());
  if (paramBytes > JIT_MAX_KERNEL_PARAM_BYTES)
    return "kernel needs " + std::to_string(paramBytes) + " parameter bytes for " +
           std::to_string(kernel.inputs.size() + kernel.outputs.size()) + " tensors and " +
           std::to_string(stage.scratch.size()) + " scratch buffers; the limit is " +
           std::to_string(JIT_MAX_KERNEL_PARAM_BYTES);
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
  } else if (!ptx_text::sameOperands(module->inputs, kernel.inputs) ||
             !ptx_text::sameOperands(module->outputs, kernel.outputs) || module->scratch.size() != scratch.size()) {
    return "stage " + std::to_string(module->kernels.size()) +
           " opens different arguments than the module's first stage";
  }
  module->open = true;
  module->stage = stage;
  module->body.str("");
  module->body.clear();
  module->prologue.str("");
  module->prologue.clear();
  module->sharedDecls.clear();
  module->strideRegisters = 0;
  module->strides.clear();
  module->positions.clear();
  out = &module->body;
  ra = &module->ra;
  libmUsed = &module->libmUsed;
  // ADR-0194: the SHAPE_TABLE's records, loaded with none held (so the table's own load is bounded by its static
  // length), then the stage's row count (section 5), which may be their product.
  shapeTable = kernelspec::KernelShapeTable<Index>{};
  kernelspec::KernelShapeTable<Index> table = kernelspec::readKernelShapeTable(*this, kernel);
  shapeTable = std::move(table);
  module->rowBound = stage.rowExtents.empty()
                         ? std::to_string(stage.rows)
                         : ptxIndexOperand(*this, kernelspec::stageRowCount(*this, stage));
  // Everything emitted so far is uniform across rows and is read by the row loop's own bound check, which endKernel
  // writes ahead of the body: it runs once, in the prologue, not inside the loop.
  module->prologue << module->body.str();
  module->body.str("");
  module->body.clear();
  return "";
}

inline void PtxExprLane::endKernel() {
  if (module == nullptr) return;
  ptxRequireOpenKernel(*this, "endKernel");
  PtxKernelModule& m = *module;
  const KernelStage& stage = m.stage;
  const std::string entry = "ptx_stage" + std::to_string(m.kernels.size());
  const size_t numIn = m.inputs.size(), numOut = m.outputs.size(), numScratch = stage.scratch.size();

  std::ostringstream text;
  text << ".visible .entry " << entry << "(";
  bool firstParam = true;
  const auto param = [&](const std::string& declaration) {
    text << (firstParam ? "\n    " : ",\n    ") << declaration;
    firstParam = false;
  };
  for (size_t i = 0; i < numIn; ++i) param(".param .u64 pin" + std::to_string(i));
  for (size_t k = 0; k < numOut; ++k) param(".param .u64 pout" + std::to_string(k));
  for (size_t j = 0; j < numScratch; ++j) param(".param .u64 pscr" + std::to_string(j));
  for (size_t i = 0; i < numIn; ++i)
    param(".param .align 8 .b8 sti" + std::to_string(i) + "[" + std::to_string(8 * JIT_MAX_RANK) + "]");
  for (size_t k = 0; k < numOut; ++k)
    param(".param .align 8 .b8 sto" + std::to_string(k) + "[" + std::to_string(8 * JIT_MAX_RANK) + "]");
  text << "\n)\n{\n";
  text << m.sharedDecls;

  text << "    .reg .pred kp<1>;\n";
  text << "    .reg .b32 kr<4>;\n";
  text << "    .reg .b64 krow;\n";
  text << "    .reg .b64 kstep;\n";
  text << "    .reg .b64 klane;\n";
  text << "    .reg .b64 adr<1>;\n";
  if (numIn > 0) text << "    .reg .b64 bi<" << numIn << ">;\n";
  if (numOut > 0) text << "    .reg .b64 bo<" << numOut << ">;\n";
  if (numScratch > 0) text << "    .reg .b64 bs<" << numScratch << ">;\n";
  text << "    .reg .b64 sv<" << std::max(1, m.strideRegisters) << ">;\n";
  text << "    .reg .f32 f<" << std::max(1, m.ra.nextFloat) << ">;\n";
  text << "    .reg .f64 d<" << std::max(1, m.ra.nextDouble) << ">;\n";
  text << "    .reg .b16 rs<" << std::max(1, m.ra.nextRaw16) << ">;\n";
  text << "    .reg .b32 rb<" << std::max(1, m.ra.nextRaw32) << ">;\n";
  text << "    .reg .b64 rq<" << std::max(1, m.ra.nextRaw64) << ">;\n";
  text << "    .reg .pred p<" << std::max(1, m.ra.nextPred) << ">;\n\n";

  const auto loadBase = [&](const char* reg, const char* paramName, size_t n) {
    for (size_t a = 0; a < n; ++a) {
      text << "    ld.param.u64 " << reg << a << ", [" << paramName << a << "];\n";
      text << "    cvta.to.global.u64 " << reg << a << ", " << reg << a << ";\n";
    }
  };
  loadBase("bi", "pin", numIn);
  loadBase("bo", "pout", numOut);
  loadBase("bs", "pscr", numScratch);
  text << m.prologue.str();

  if (stage.lanes == 0) {
    text << "    mov.u32 kr0, %ctaid.x;\n";
    text << "    mov.u32 kr1, %ntid.x;\n";
    text << "    mul.wide.u32 krow, kr0, kr1;\n";
    text << "    mov.u32 kr2, %tid.x;\n";
    text << "    cvt.u64.u32 kstep, kr2;\n";
    text << "    add.s64 krow, krow, kstep;\n";
    text << "    mov.u32 kr3, %nctaid.x;\n";
    text << "    mul.wide.u32 kstep, kr1, kr3;\n";
    text << "    mov.u64 klane, 0;\n";
  } else {
    text << "    mov.u32 kr0, %ctaid.x;\n";
    text << "    cvt.u64.u32 krow, kr0;\n";
    text << "    mov.u32 kr3, %nctaid.x;\n";
    text << "    cvt.u64.u32 kstep, kr3;\n";
    text << "    mov.u32 kr2, %tid.x;\n";
    text << "    cvt.u64.u32 klane, kr2;\n";
  }
  const std::string rowLoop = m.ra.allocLabel("K_ROW_");
  const std::string rowExit = m.ra.allocLabel("K_EXIT_");
  text << rowLoop << ":\n";
  text << "    setp.ge.s64 kp0, krow, " << m.rowBound << ";\n";
  text << "    @kp0 bra " << rowExit << ";\n";
  text << m.body.str();
  if (stage.lanes > 0) text << "    bar.sync 0;\n";
  text << "    add.s64 krow, krow, kstep;\n";
  text << "    bra " << rowLoop << ";\n";
  text << rowExit << ":\n";
  text << "    ret;\n";
  text << "}\n";

  m.entries += text.str();
  m.kernels.push_back(PtxStageKernel{entry, stage});
  m.open = false;
}

inline void PtxExprLane::bindSlot(const DispatchKernel& kernel) {
  if (module == nullptr) return;
  ptxRequireOpenKernel(*this, "bindSlot");
  if (kernel.inputs.size() != module->inputs.size() || kernel.outputs.size() != module->outputs.size())
    THROW_EXCEPTION("PtxExprLane: bindSlot names different arguments than the open kernel");
}

inline PtxExprLane::Value PtxExprLane::loadTensor(int input, const std::vector<Index>& coords) {
  ptxRequireOpenKernel(*this, "loadTensor");
  if (input < 0 || static_cast<size_t>(input) >= module->inputs.size())
    THROW_EXCEPTION(("PtxExprLane: loadTensor of kernel input " + std::to_string(input) +
                     ", which the kernel does not take").c_str());
  const SlotOperand& operand = module->inputs[static_cast<size_t>(input)];
  if (coords.size() != operand.shape.size())
    THROW_EXCEPTION(("PtxExprLane: loadTensor of input " + std::to_string(input) + " with " +
                     std::to_string(coords.size()) + " coordinates for rank " +
                     std::to_string(operand.shape.size())).c_str());
  // kernelspec::coordinatesInside (RowDispatch.h section 5a) is the central
  // contract's per-axis in-range Index; the central contract already
  // guarantees coords are in [0, shape[d)), so this guard is defense for a
  // masked-off cooperative-row lane whose coordinate can still land out of
  // range. A load cannot be skipped the way a store can, so an out-of-range
  // coordinate clamps, through select(), to the origin element instead of
  // branching around the read: the value it reads is always discarded
  // downstream, because the same out-of-range coordinate fails the output's
  // own per-axis guard in storeTensor, so the lane never writes using it.
  const Index inside = kernelspec::coordinatesInside(*this, operand, input, coords);
  std::vector<Index> safe(coords.size());
  for (size_t d = 0; d < coords.size(); ++d) safe[d] = select(inside, coords[d], constant(0));
  const std::string offset = kernelspec::stridedElementOffset(*this, operand, input, safe);
  std::string reason;
  const std::string reg =
      ptxLoadRawAtOffset(*out, *ra, "bi" + std::to_string(input), offset, operand.type, reason);
  if (!reason.empty()) THROW_EXCEPTION(reason.c_str());
  ra->storageTypes[reg] = operand.type == DataType::BOOL ? DataType::FLOAT32 : operand.type;
  return reg;
}

inline PtxExprLane::Value PtxExprLane::loadOutputTensor(int output, const std::vector<Index>& coords) {
  ptxRequireOpenKernel(*this, "loadOutputTensor");
  if (output < 0 || static_cast<size_t>(output) >= module->outputs.size())
    THROW_EXCEPTION(("PtxExprLane: loadOutputTensor of kernel output " + std::to_string(output) +
                     ", which the kernel does not take").c_str());
  const SlotOperand& operand = module->outputs[static_cast<size_t>(output)];
  if (coords.size() != operand.shape.size())
    THROW_EXCEPTION(("PtxExprLane: loadOutputTensor of output " + std::to_string(output) + " with " +
                     std::to_string(coords.size()) + " coordinates for rank " +
                     std::to_string(operand.shape.size())).c_str());
  const int argument = static_cast<int>(module->inputs.size()) + output;
  const Index inside = kernelspec::coordinatesInside(*this, operand, argument, coords);
  std::vector<Index> safe(coords.size());
  for (size_t d = 0; d < coords.size(); ++d) safe[d] = select(inside, coords[d], constant(0));
  const std::string offset = kernelspec::stridedElementOffset(*this, operand, argument, safe);
  std::string reason;
  const std::string reg = ptxLoadRawAtOffset(*out, *ra, "bo" + std::to_string(output), offset, operand.type, reason);
  if (!reason.empty()) THROW_EXCEPTION(reason.c_str());
  ra->storageTypes[reg] = operand.type == DataType::BOOL ? DataType::FLOAT32 : operand.type;
  return reg;
}

inline void PtxExprLane::storeTensor(int output, const std::vector<Index>& coords, const Value& value) {
  ptxRequireOpenKernel(*this, "storeTensor");
  if (output < 0 || static_cast<size_t>(output) >= module->outputs.size())
    THROW_EXCEPTION(("PtxExprLane: storeTensor to kernel output " + std::to_string(output) +
                     ", which the kernel does not take").c_str());
  const SlotOperand& operand = module->outputs[static_cast<size_t>(output)];
  if (coords.size() != operand.shape.size())
    THROW_EXCEPTION(("PtxExprLane: storeTensor to output " + std::to_string(output) + " with " +
                     std::to_string(coords.size()) + " coordinates for rank " +
                     std::to_string(operand.shape.size())).c_str());
  // The store writes only inside the output's own shape: every coordinate
  // must be bounded on its OWN axis, not merely a C-order flat index. See
  // NvrtcExprLane::storeTensor for why the flat test alone is unsound (a
  // decomposition drawn from a different domain than this output can pass a
  // flat `< elements` test while still landing outside the output's own
  // per-axis extent). kernelspec::coordinatesInside (RowDispatch.h section
  // 5a) is the central per-axis guard every lane's storeTensor shares; its
  // literal-folding chain (less/multiply's own ptx_text::indexLiteral
  // peepholes) still statically elides the store entirely when a coordinate
  // is provably out of range, the same as the hand-rolled predicate chain
  // this replaced.
  const int argument = static_cast<int>(module->inputs.size()) + output;
  const Index inside = kernelspec::coordinatesInside(*this, operand, argument, coords);
  LongType staticInside = 0;
  if (ptx_text::indexLiteral(inside, staticInside)) {
    if (staticInside == 0) return;  // statically out of bounds: never store
    const std::string offset = kernelspec::stridedElementOffset(*this, operand, argument, coords);
    ptxStoreValue(*this, "bo" + std::to_string(output), offset, value, operand.type);
    return;
  }
  const std::string insideReg = ptxIndexRegister(*this, inside);
  const std::string skip = ra->allocLabel("K_SKIP_");
  const std::string outside = ra->allocPred();
  *out << "    setp.eq.s64 " << outside << ", " << insideReg << ", 0;\n";
  *out << "    @" << outside << " bra " << skip << ";\n";
  const std::string offset = kernelspec::stridedElementOffset(*this, operand, argument, coords);
  ptxStoreValue(*this, "bo" + std::to_string(output), offset, value, operand.type);
  *out << skip << ":\n";
}

inline void PtxExprLane::storeTensorSlice(int output, const std::vector<Index>& coords, int axis,
                                          const Index& sliceIndex, const Value& value) {
  ptxRequireOpenKernel(*this, "storeTensorSlice");
  if (output < 0 || static_cast<size_t>(output) >= module->outputs.size())
    THROW_EXCEPTION(("PtxExprLane: storeTensorSlice to kernel output " + std::to_string(output) + ", which the "
                     "kernel does not take").c_str());
  const std::vector<Index> fullCoords = kernelspec::spliceSliceCoordinate(
      coords, module->outputs[static_cast<size_t>(output)].shape.size(), axis, sliceIndex, "PtxExprLane");
  storeTensor(output, fullCoords, value);
}

inline void PtxExprLane::storeInputTensor(int input, const std::vector<Index>& coords, const Value& value) {
  ptxRequireOpenKernel(*this, "storeInputTensor");
  if (input < 0 || static_cast<size_t>(input) >= module->inputs.size())
    THROW_EXCEPTION(("PtxExprLane: storeInputTensor to kernel input " + std::to_string(input) +
                     ", which the kernel does not take").c_str());
  const SlotOperand& operand = module->inputs[static_cast<size_t>(input)];
  if (coords.size() != operand.shape.size())
    THROW_EXCEPTION(("PtxExprLane: storeInputTensor to input " + std::to_string(input) + " with " +
                     std::to_string(coords.size()) + " coordinates for rank " +
                     std::to_string(operand.shape.size())).c_str());
  const Index inside = kernelspec::coordinatesInside(*this, operand, input, coords);
  LongType staticInside = 0;
  if (ptx_text::indexLiteral(inside, staticInside)) {
    if (staticInside == 0) return;
    const std::string offset = kernelspec::stridedElementOffset(*this, operand, input, coords);
    ptxStoreValue(*this, "bi" + std::to_string(input), offset, value, operand.type);
    return;
  }
  const std::string insideReg = ptxIndexRegister(*this, inside);
  const std::string skip = ra->allocLabel("K_SKIP_INPUT_");
  const std::string outside = ra->allocPred();
  *out << "    setp.eq.s64 " << outside << ", " << insideReg << ", 0;\n";
  *out << "    @" << outside << " bra " << skip << ";\n";
  const std::string offset = kernelspec::stridedElementOffset(*this, operand, input, coords);
  ptxStoreValue(*this, "bi" + std::to_string(input), offset, value, operand.type);
  *out << skip << ":\n";
}

// RowDispatch.h's lane ABI (l), LaneKernelStatus: execution/KernelStatusRecord.h's
// device recordKernelStatus in PTX. A thread whose refusal holds CASes word 0
// of the record (bi<k>, already a global address) from OK to CLAIMED; only the
// winner stores the lo/hi words of the sign-extended position and limit, fences
// (membar.gl, __threadfence's PTX) and exchanges the code in. Every operand is
// resolved before the first branch: a conversion is an instruction of its own.
// The text is emitted where the read is, inside the row loop and any positions
// sweep or PER_LANE WHEN, so they bound which threads reach it.
inline void PtxExprLane::recordKernelStatus(const Value& refuse, int32_t code, const Value& position,
                                            const Value& limit) {
  ptxRequireOpenKernel(*this, "recordKernelStatus");
  if (code <= 0) THROW_EXCEPTION("PtxExprLane: recordKernelStatus records a positive status code only");
  const int input = module->statusRecordInput;
  if (input < 0 || static_cast<size_t>(input) >= module->inputs.size())
    THROW_EXCEPTION("PtxExprLane: recordKernelStatus in a kernel that binds no status record");
  const SlotOperand& record = module->inputs[static_cast<size_t>(input)];
  if (record.role != sd::kernelspec::OperandRole::STATUS_RECORD || record.type != DataType::INT32 ||
      record.shape != std::vector<LongType>{static_cast<LongType>(KERNEL_STATUS_WORDS)})
    THROW_EXCEPTION("PtxExprLane: the status record input is not an INT32 [KERNEL_STATUS_WORDS] STATUS_RECORD");
  // A position or limit as a .b64 register holding its sign-extended value. A
  // register must hold an integer: ptxIndexRegister passes any 64-bit container
  // through, a double included.
  auto wide = [&](const Value& value) -> std::string {
    if (!ptx_text::isImmediate(value)) {
      int bits = 0;
      bool isSigned = true;
      if (!ptxIntegerComputeType(ptxValueType(*this, value), bits, isSigned))
        THROW_EXCEPTION(("PtxExprLane: a recorded position or limit `" + value + "` holds " +
                         DataTypeUtils::asString(ptxValueType(*this, value)) + ", which is not an integer").c_str());
    }
    return ptxIndexRegister(*this, value);
  };
  const std::string claims = ptxTruth(*this, refuse);
  const std::string at = wide(position);
  const std::string bound = wide(limit);
  const std::string base = "bi" + std::to_string(input);
  const std::string skip = ra->allocLabel("K_STATUS_SKIP_");
  const std::string previous = ra->allocRaw32();
  const std::string lost = ra->allocPred();
  const std::string atLow = ra->allocRaw32(), atHigh = ra->allocRaw32();
  const std::string boundLow = ra->allocRaw32(), boundHigh = ra->allocRaw32();
  const std::string replaced = ra->allocRaw32();
  *out << "    @!" << claims << " bra " << skip << ";\n";
  *out << "    atom.global.cas.b32 " << previous << ", [" << base << "], " << KERNEL_STATUS_OK << ", "
       << KERNEL_STATUS_CLAIMED << ";\n";
  *out << "    setp.ne.s32 " << lost << ", " << previous << ", " << KERNEL_STATUS_OK << ";\n";
  *out << "    @" << lost << " bra " << skip << ";\n";
  *out << "    mov.b64 {" << atLow << ", " << atHigh << "}, " << at << ";\n";
  *out << "    mov.b64 {" << boundLow << ", " << boundHigh << "}, " << bound << ";\n";
  *out << "    st.global.b32 [" << base << "+4], " << atLow << ";\n";
  *out << "    st.global.b32 [" << base << "+8], " << atHigh << ";\n";
  *out << "    st.global.b32 [" << base << "+12], " << boundLow << ";\n";
  *out << "    st.global.b32 [" << base << "+16], " << boundHigh << ";\n";
  *out << "    membar.gl;\n";
  *out << "    atom.global.exch.b32 " << replaced << ", [" << base << "], " << code << ";\n";
  *out << skip << ":\n";
}

inline void PtxExprLane::bindStream(int stream, std::function<Value(Index position, char order)> load) {
  if (module == nullptr) return;
  module->streams[stream] = std::move(load);
}

inline PtxExprLane::Value PtxExprLane::loadStream(int stream, const Index& position, char order, DataType type) {
  ptxRequireOpenKernel(*this, "a stream load");
  const auto found = module->streams.find(stream);
  if (found == module->streams.end())
    THROW_EXCEPTION(("PtxExprLane: stream " + std::to_string(stream) + " has no bound loader").c_str());
  const DataType held = type == DataType::BOOL ? DataType::FLOAT32 : type;
  std::string value = found->second(position, order);
  // A register records the storage class it holds; an immediate is moved into
  // one first, so no shared immediate spelling is ever tagged with a type.
  if (ptx_text::isImmediate(value)) value = ptxMaterialize(*this, value, held);
  if (type != DataType::UNKNOWN) ra->storageTypes[value] = held;
  return value;
}

inline PtxExprLane::Index PtxExprLane::row() { return "krow"; }

inline PtxExprLane::Index PtxExprLane::constant(LongType v) {
  if (v == std::numeric_limits<LongType>::min()) return "0x8000000000000000";
  return std::to_string(v);
}

inline PtxExprLane::Index PtxExprLane::add(Index a, Index b) {
  LongType x = 0, y = 0;
  const bool lx = ptx_text::indexLiteral(a, x), ly = ptx_text::indexLiteral(b, y);
  if (lx && ly) return constant(static_cast<LongType>(static_cast<uint64_t>(x) + static_cast<uint64_t>(y)));
  if (lx && x == 0) return b;
  if (ly && y == 0) return a;
  ptxRequireOpenKernel(*this, "index arithmetic");
  if (ptx_text::isImmediate(a)) std::swap(a, b);
  const std::string lhs = ptxIndexRegister(*this, a), rhs = ptxIndexOperand(*this, b);
  const std::string r = ra->allocRaw64();
  *out << "    add.s64 " << r << ", " << lhs << ", " << rhs << ";\n";
  return r;
}

inline PtxExprLane::Index PtxExprLane::subtract(Index a, Index b) {
  LongType x = 0, y = 0;
  const bool lx = ptx_text::indexLiteral(a, x), ly = ptx_text::indexLiteral(b, y);
  if (lx && ly) return constant(static_cast<LongType>(static_cast<uint64_t>(x) - static_cast<uint64_t>(y)));
  if (ly && y == 0) return a;
  ptxRequireOpenKernel(*this, "index arithmetic");
  const std::string lhs = ptxIndexRegister(*this, a), rhs = ptxIndexOperand(*this, b);
  const std::string r = ra->allocRaw64();
  *out << "    sub.s64 " << r << ", " << lhs << ", " << rhs << ";\n";
  return r;
}

inline PtxExprLane::Index PtxExprLane::multiply(Index a, Index b) {
  LongType x = 0, y = 0;
  const bool lx = ptx_text::indexLiteral(a, x), ly = ptx_text::indexLiteral(b, y);
  if (lx && ly) return constant(static_cast<LongType>(static_cast<uint64_t>(x) * static_cast<uint64_t>(y)));
  if ((lx && x == 0) || (ly && y == 0)) return constant(0);
  if (lx && x == 1) return b;
  if (ly && y == 1) return a;
  ptxRequireOpenKernel(*this, "index arithmetic");
  if (ptx_text::isImmediate(a)) std::swap(a, b);
  const std::string lhs = ptxIndexRegister(*this, a), rhs = ptxIndexOperand(*this, b);
  const std::string r = ra->allocRaw64();
  *out << "    mul.lo.s64 " << r << ", " << lhs << ", " << rhs << ";\n";
  return r;
}

inline PtxExprLane::Index PtxExprLane::divide(Index a, Index b) {
  LongType x = 0, y = 0;
  const bool lx = ptx_text::indexLiteral(a, x), ly = ptx_text::indexLiteral(b, y);
  if (lx && ly && y != 0 && !(y == -1 && x == std::numeric_limits<LongType>::min())) return constant(x / y);
  if (ly && y == 1) return a;
  ptxRequireOpenKernel(*this, "index arithmetic");
  const std::string lhs = ptxIndexRegister(*this, a), rhs = ptxIndexOperand(*this, b);
  const std::string r = ra->allocRaw64();
  *out << "    div.s64 " << r << ", " << lhs << ", " << rhs << ";\n";
  return r;
}

inline PtxExprLane::Index PtxExprLane::remainder(Index a, Index b) {
  LongType x = 0, y = 0;
  const bool lx = ptx_text::indexLiteral(a, x), ly = ptx_text::indexLiteral(b, y);
  if (ly && (y == 1 || y == -1)) return constant(0);
  if (lx && ly && y != 0) return constant(x % y);
  ptxRequireOpenKernel(*this, "index arithmetic");
  const std::string lhs = ptxIndexRegister(*this, a), rhs = ptxIndexOperand(*this, b);
  const std::string r = ra->allocRaw64();
  *out << "    rem.s64 " << r << ", " << lhs << ", " << rhs << ";\n";
  return r;
}

inline PtxExprLane::Index PtxExprLane::less(Index a, Index b) {
  LongType x = 0, y = 0;
  if (ptx_text::indexLiteral(a, x) && ptx_text::indexLiteral(b, y)) return constant(x < y ? 1 : 0);
  ptxRequireOpenKernel(*this, "index arithmetic");
  const std::string lhs = ptxIndexRegister(*this, a), rhs = ptxIndexOperand(*this, b);
  const std::string p = ra->allocPred();
  *out << "    setp.lt.s64 " << p << ", " << lhs << ", " << rhs << ";\n";
  const std::string r = ra->allocRaw64();
  *out << "    selp.s64 " << r << ", 1, 0, " << p << ";\n";
  return r;
}

inline PtxExprLane::Index PtxExprLane::select(Index condition, Index a, Index b) {
  LongType c = 0;
  if (ptx_text::indexLiteral(condition, c)) return c != 0 ? a : b;
  if (a == b) return a;
  ptxRequireOpenKernel(*this, "index arithmetic");
  const std::string test = ptxIndexRegister(*this, condition);
  const std::string whenTrue = ptxIndexOperand(*this, a), whenFalse = ptxIndexOperand(*this, b);
  const std::string p = ra->allocPred();
  *out << "    setp.ne.s64 " << p << ", " << test << ", 0;\n";
  const std::string r = ra->allocRaw64();
  *out << "    selp.s64 " << r << ", " << whenTrue << ", " << whenFalse << ", " << p << ";\n";
  return r;
}

inline PtxExprLane::Index PtxExprLane::argumentStride(int argument, int axis) {
  if (module == nullptr) THROW_EXCEPTION("PtxExprLane: argumentStride on a lane with no module");
  const size_t inputs = module->inputs.size();
  if (argument < 0 || static_cast<size_t>(argument) >= inputs + module->outputs.size())
    THROW_EXCEPTION("PtxExprLane: argumentStride of an argument the kernel does not have");
  if (static_cast<size_t>(argument) < inputs) return ptxStrideRegister(*this, false, argument, axis);
  return ptxStrideRegister(*this, true, static_cast<int>(static_cast<size_t>(argument) - inputs), axis);
}

inline bool PtxExprLane::runtimeExtents(int argument) const { return shapeTable.holds(argument); }

inline PtxExprLane::Index PtxExprLane::argumentExtent(int argument, int axis) {
  if (!shapeTable.holds(argument))
    THROW_EXCEPTION("PtxExprLane: argumentExtent of an argument the kernel's shape table does not hold");
  const auto& extents = shapeTable.extents.at(static_cast<size_t>(argument));
  if (axis < 0 || static_cast<size_t>(axis) >= extents.size())
    THROW_EXCEPTION("PtxExprLane: argumentExtent axis out of range");
  return extents[static_cast<size_t>(axis)];
}

inline void PtxExprLane::positions(LongType extent, const std::function<void(Index)>& body) {
  if (module == nullptr || module->stage.lanes == 0) {
    body(row());
    return;
  }
  ptxRequireOpenKernel(*this, "positions");
  const std::string p = ra->allocRaw64();
  const std::string head = ra->allocLabel("K_POS_");
  const std::string done = ra->allocLabel("K_POS_END_");
  const std::string past = ra->allocPred();
  *out << "    mov.s64 " << p << ", klane;\n";
  *out << head << ":\n";
  *out << "    setp.ge.s64 " << past << ", " << p << ", " << extent << ";\n";
  *out << "    @" << past << " bra " << done << ";\n";
  module->positions.push_back(p);
  body(p);
  module->positions.pop_back();
  *out << "    add.s64 " << p << ", " << p << ", " << module->stage.lanes << ";\n";
  *out << "    bra " << head << ";\n";
  *out << done << ":\n";
}

inline void PtxExprLane::leader(const std::function<void()>& body) {
  // Re-entrant: a region nested in an open leader region already runs on
  // klane 0 only, and the outer region's bar.sync publishes it. A second
  // guard would put a bar.sync behind the skip branch the other lanes take.
  if (module == nullptr || module->stage.lanes <= 1 || module->leaderDepth > 0) {
    body();
    return;
  }
  ptxRequireOpenKernel(*this, "leader");
  const std::string skip = ra->allocLabel("K_LEAD_");
  const std::string other = ra->allocPred();
  *out << "    setp.ne.s64 " << other << ", klane, 0;\n";
  *out << "    @" << other << " bra " << skip << ";\n";
  {
    struct LeaderScope {
      int& depth;
      explicit LeaderScope(int& d) : depth(d) { ++depth; }
      ~LeaderScope() { --depth; }
    } scope(module->leaderDepth);
    body();
  }
  *out << skip << ":\n";
  // Row-scope barrier: the leader's stores and scratch writes are visible to
  // every lane of the row after the region.
  *out << "    bar.sync 0;\n";
}

inline PtxExprLane::Value PtxExprLane::loadScratch(int scratch, Index element) {
  ptxRequireOpenKernel(*this, "loadScratch");
  if (scratch < 0 || static_cast<size_t>(scratch) >= module->stage.scratch.size())
    THROW_EXCEPTION(("PtxExprLane: loadScratch of stage scratch " + std::to_string(scratch) +
                     ", which the stage does not bind").c_str());
  const DataType type = module->scratch[static_cast<size_t>(module->stage.scratch[static_cast<size_t>(scratch)])].type;
  std::string reason;
  const std::string reg = ptxLoadRawAtOffset(*out, *ra, "bs" + std::to_string(scratch),
                                             ptxIndexRegister(*this, element), type, reason);
  if (!reason.empty()) THROW_EXCEPTION(reason.c_str());
  ra->storageTypes[reg] = type == DataType::BOOL ? DataType::FLOAT32 : type;
  return reg;
}

inline void PtxExprLane::storeScratch(int scratch, Index element, const Value& value) {
  ptxRequireOpenKernel(*this, "storeScratch");
  if (scratch < 0 || static_cast<size_t>(scratch) >= module->stage.scratch.size())
    THROW_EXCEPTION(("PtxExprLane: storeScratch to stage scratch " + std::to_string(scratch) +
                     ", which the stage does not bind").c_str());
  const DataType type = module->scratch[static_cast<size_t>(module->stage.scratch[static_cast<size_t>(scratch)])].type;
  ptxStoreValue(*this, "bs" + std::to_string(scratch), ptxIndexRegister(*this, element), value, type);
}

// ADR-0141 storage views across scratch (DispatchIO::retypeScratchEdge, through JitSimtLane): `value` is held in the
// register class of its recorded type (ptxLoadRawAtOffset): f32 / f64; raw .b16 for HALF / BFLOAT16 / INT16 / UINT16;
// an 8-bit code in a .b16 container, INT8 sign-extended (ld.s8) and UINT8 / FP8 zero-extended (ld.u8); the integer
// container for 32 / 64 bits; a BOOL as its f32 0.0 / 1.0 truth, recorded FLOAT32. An f32 register meets an 8-bit
// `to` only as that truth: a width change is never a retype (stagedScratchRetypeRejection refuses it). The result is
// a fresh register of `to`'s class holding the same bits in `to`'s canonical form.
inline PtxExprLane::Value PtxExprLane::retypeScratch(const Value& value, DataType to) {
  ptxRequireOpenKernel(*this, "retypeScratch");
  const DataType recorded = ra->storageType(value);
  if (recorded == DataType::UNKNOWN) THROW_EXCEPTION("PtxExprLane: retypeScratch of a register with no recorded type");
  const int bits = sd::kernelspec::elementTypeInfo(to).storageBits;
  const DataType held = recorded == DataType::FLOAT32 && bits == 8 ? DataType::BOOL : recorded;
  if (held == to) return value;
  if (sd::kernelspec::elementTypeInfo(held).storageBits != bits)
    THROW_EXCEPTION("PtxExprLane: a scratch storage retype changes the element width");
  std::string result;
  if (bits == 8) {
    std::string byte = value;
    if (held == DataType::BOOL) {
      const std::string truth = ra->allocPred();
      byte = ra->allocRaw16();
      *out << "    setp.ne.f32 " << truth << ", " << value << ", " << kZero << ";\n";
      *out << "    selp.b16 " << byte << ", 1, 0, " << truth << ";\n";
    }
    if (to == DataType::BOOL) {
      const std::string truth = ra->allocPred();
      result = ra->allocFloat();
      *out << "    setp.ne.u16 " << truth << ", " << byte << ", 0;\n";
      *out << "    selp.f32 " << result << ", " << kOne << ", " << kZero << ", " << truth << ";\n";
      ra->storageTypes[result] = DataType::FLOAT32;
      return result;
    }
    result = ra->allocRaw16();
    if (to == DataType::INT8)
      *out << "    cvt.s16.s8 " << result << ", " << byte << ";\n";
    else
      *out << "    and.b16 " << result << ", " << byte << ", 255;\n";
  } else {
    if (bits == 16)
      result = ra->allocRaw16();
    else if (to == DataType::FLOAT32)
      result = ra->allocFloat();
    else if (to == DataType::DOUBLE)
      result = ra->allocDouble();
    else
      result = ptxAllocContainer(*ra, bits);
    ptxEmitBitcast(*out, result, bits, value);
  }
  ra->storageTypes[result] = to;
  return result;
}

inline PtxExprLane::Index PtxExprLane::mapPosition() const {
  if (module != nullptr && !module->positions.empty()) return module->positions.back();
  return "krow";
}

// The complete PTX translation unit of `module`: its header, every libm
// wrapper a statement called, then every stage's entry. The wrappers are
// spliced as ONE PtxLibmModule bundle (one NVRTC compile over all of them, so
// ptxas sees caller and callee in one compile): libdevice functions share
// internals (sinf and cosf both reference __cudart_i2opi_f; double sin and cos
// both call __internal_trig_reduction_slowpathd), so splicing per-wrapper
// bodies defines each shared internal more than once.
inline std::string ptxModuleSource(const PtxKernelModule& module) {
  std::ostringstream ptx;
  ptx << ".version " << module.isa << "\n";
  ptx << ".target sm_" << module.smVersion << "\n";
  ptx << ".address_size 64\n\n";
  std::vector<const PtxLibmFunction*> wrappers;
  for (const auto& used : module.libmUsed) wrappers.push_back(&ptxLibmFunctionFor(used.first, used.second));
  if (!wrappers.empty()) ptx << ptxLibmBundleOrThrow(module.smVersion, module.isa.c_str(), wrappers) << "\n";
  ptx << module.entries;
  return ptx.str();
}

// PTX spelling of the same block primitives as the CUDA C lane. The
// accumulator/index register's type determines every shared-memory slot.
struct PtxSimtText : PtxExprLane {
  using Scalar = PtxExprLane;
  using RawArgs = TensorTokenArgs<std::string>;
  static const ExprLaneTable<Scalar>& exprs() { return ptxExprTable(); }
  static const char* engine() { return sd::kernelspec::kEnginePtx; }
  std::map<DataType, std::string> exchange;
  std::map<std::string, DataType> exchangeTypes;
  void resetExchange() { exchange.clear(); exchangeTypes.clear(); }
  DataType valueType(const std::string& v) const { return ptxValueType(*this, v); }
  std::string local(const std::string& value) {
    const DataType type = valueType(value);
    std::string reason;
    const std::string result = ptxCopyStorage(*out, *ra, value, type, reason);
    if (!reason.empty()) THROW_EXCEPTION(reason.c_str());
    ra->storageTypes[result] = type;
    return result;
  }
  // ADR-0141 carry-type rule counterpart to NvrtcSimtText::recordValueType (same
  // name, called identically from JitSimtLane.h's shared TensorOp::BROADCAST case).
  // ptxMul/ptxSum/ptxFma (above) already allocate a real named register per
  // arithmetic node (ra->allocFloat()/allocDouble()/ptxAllocContainer()) -- PTX has
  // no NVRTC-style raw nested-expression text -- and ptxNodePolicy records the type
  // the typed plan holds each node's register in, but a register map()'s
  // broadcast() exit sees that no statement recorded a type for (an integer
  // register a composition allocated) is typed here: broadcast() is called while
  // the lane is still bound to the typed region that produced `reg`, so the type
  // recorded for it is that region's compute type, fixed at its source. A later
  // region rebind (TypedRegionEmitter<Lane>::loop's restore) never changes it.
  // A register's float class (ptxValueType's floatWidths) is stamped into
  // ra->storageTypes too, where indexValue reads it. A no-op if `reg` is already
  // recorded in ra->storageTypes.
  std::string recordValueType(const std::string& reg) {
    if (ra->storageTypes.find(reg) == ra->storageTypes.end()) {
      const DataType recorded = recordedType(reg);
      ra->storageTypes[reg] = recorded != DataType::UNKNOWN ? recorded : ptxComputeType(*this);
    }
    return reg;
  }
  std::vector<std::string> scalarToken(const RawArgs& args) {
    std::vector<std::string> values;
    switch (args.op) {
      case TensorOp::WIDEN: values = ptxWiden(*this, args); break;
      case TensorOp::NARROW: values = ptxNarrow(*this, args); break;
      case TensorOp::FILL: values = ptxFill(*this, args); break;
      case TensorOp::OFFSET: values = ptxOffset(*this, args); break;
      default: THROW_EXCEPTION("PTX: unexpected scalar token");
    }
    // A literal FILL bound as a narrow-float storage carry (ptxFill) is a value of that storage type --
    // the carried type bindTypes recorded -- not of the float compute type the carry leaves behind.
    const bool carriedFill =
        args.op == TensorOp::FILL && isStorageCarried() && !args.resolvedLiteral().integral;
    DataType type = args.op == TensorOp::NARROW ? args.type :
        (args.op == TensorOp::OFFSET && !integral ? DataType::INT64 :
         (carriedFill ? boundType : ptxComputeType(*this)));
    // BOOL is held as a numeric f32 predicate in this lane, not a byte.
    if (type == DataType::BOOL) type = DataType::FLOAT32;
    for (auto& v : values) {
      if (ptx_text::isImmediate(v)) v = ptxMaterialize(*this, v, type);
      if (args.op != TensorOp::FILL || ra->storageTypes.find(v) == ra->storageTypes.end()) {
        ra->storageTypes[v] = type;
      }
    }
    return values;
  }
  std::string laneIndex() { return module->stage.lanes > 0 ? "klane" : constant(0); }
  std::string indexPredicate(const std::string& a, const std::string& b) {
    const std::string p = ra->allocPred();
    const std::string lhs = ptx_text::isImmediate(a) ? positionRegister(a) : a;
    *out << "    setp.lt.s64 " << p << ", " << lhs << ", " << b << ";\n";
    return ptxPredicateValue(*this, p);
  }
  // A typed-region result (notably INT32 OFFSET) is not automatically a
  // .b64 address register. Convert its actual held type before Index math.
  std::string indexValue(const std::string& value) {
    if (ptx_text::isImmediate(value)) return positionRegister(value);
    const auto found = ra->storageTypes.find(value);
    if (found == ra->storageTypes.end() || found->second == DataType::INT64 ||
        found->second == DataType::UINT64) return value;
    std::string reason;
    const std::string result = ptxCastStorage(*out, *ra, value, found->second, DataType::INT64, reason);
    if (!reason.empty()) THROW_EXCEPTION(reason.c_str());
    ra->storageTypes[result] = DataType::INT64;
    return result;
  }
  std::string positionRegister(const std::string& value) {
    const std::string result = ra->allocRaw64();
    *out << "    mov.s64 " << result << ", " << value << ";\n";
    ra->storageTypes[result] = DataType::INT64;
    return result;
  }
  std::string selectRegister(const std::string& condition, const std::string& a, const std::string& b) {
    RawArgs args{}; args.operands = {condition, a, b};
    const std::string result = ptxSelectTensor(*this, args).at(0);
    ra->storageTypes[result] = valueType(a);
    return result;
  }
  void exchangeBarrier() { *out << "    bar.sync 0;\n"; }
  std::string exchangeScratch(int64_t lanes, const std::string& hint) {
    // PTX predicates and BOOL storage values are numeric 0/1 f32 registers,
    // not byte registers. Exchange the register representation, not storage.
    const DataType type = valueType(hint) == DataType::BOOL ? DataType::FLOAT32 : valueType(hint);
    const auto held = exchange.find(type);
    if (held != exchange.end()) return held->second;
    const std::string name = ra->allocLabel("exchange_");
    // ADR-0154: storageBits is the one ElementTypeTable width; bytes = bits/8.
    module->sharedDecls += "    .shared .align 8 .b8 " + name + "[" +
        std::to_string(lanes * (sd::kernelspec::elementTypeInfo(type).storageBits / 8)) + "];\n";
    exchange[type] = name;
    exchangeTypes[name] = type;
    return name;
  }
  std::string sharedAddress(const std::string& scratch, const std::string& at) {
    const std::string address = ra->allocRaw64(), offset = ra->allocRaw64();
    *out << "    mov.u64 " << address << ", " << scratch << ";\n"
         << "    mul.lo.s64 " << offset << ", " << at << ", "
         << (sd::kernelspec::elementTypeInfo(exchangeTypes.at(scratch)).storageBits / 8) << ";\n"
         << "    add.s64 " << address << ", " << address << ", " << offset << ";\n";
    return address;
  }
  // Shared memory is always addressed untyped (bNN, or u8 for one byte) so
  // the same physical exchange slot is valid for any register class that
  // wrote it -- a deliberate lane fact, unlike ptxMemorySuffix's typed f32/
  // f64 for FLOAT32/DOUBLE. Only the width comes from the central table.
  const char* sharedSuffix(DataType type) const {
    const size_t bytes = static_cast<size_t>(sd::kernelspec::elementTypeInfo(type).storageBits / 8);
    return bytes == 8 ? "b64" : bytes == 4 ? "b32" : bytes == 2 ? "b16" : "u8";
  }
  void exchangeStore(const std::string& scratch, const std::string& at, const std::string& value,
                      const std::string& guard) {
    const std::string predicate = ptxTruth(*this, guard);
    const std::string done = ra->allocLabel("exchange_store_done_");
    *out << "    @!" << predicate << " bra " << done << ";\n";
    const std::string address = sharedAddress(scratch, at);
    *out << "    st.shared." << sharedSuffix(exchangeTypes.at(scratch)) << " [" << address << "], " << value
         << ";\n" << done << ":\n";
  }
  std::string exchangeLoad(const std::string& scratch, const std::string& at, const std::string& guard,
                            const std::string& otherwise) {
    const auto type = exchangeTypes.at(scratch);
    const std::string result = local(otherwise);
    const std::string predicate = ptxTruth(*this, guard);
    const std::string done = ra->allocLabel("exchange_load_done_");
    *out << "    @!" << predicate << " bra " << done << ";\n";
    const std::string address = sharedAddress(scratch, at);
    *out << "    ld.shared." << sharedSuffix(type) << " " << result << ", [" << address << "];\n" << done << ":\n";
    return result;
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
    if (next.size() != carried.size()) THROW_EXCEPTION("PTX: control-flow carried arity changed");
    const auto ready = locals(next);
    for (size_t i = 0; i < carried.size(); ++i) {
      const DataType type = valueType(carried[i]);
      if (valueType(ready[i]) != type) THROW_EXCEPTION("PTX: control-flow changed a carried register type");
      const char* suffix = nullptr;
      int bits = 0; bool sign = true;
      suffix = ptxIntegerComputeType(type, bits, sign) ? ptxBClass(ptxContainerBits(bits)) :
               (type == DataType::DOUBLE ? "f64" :
                (type == DataType::HALF || type == DataType::BFLOAT16 ? "b16" : "f32"));
      *out << "    mov." << suffix << " " << carried[i] << ", " << ready[i] << ";\n";
    }
  }
  std::vector<std::string> repeat(LongType count, const std::vector<std::string>& initial,
      const std::function<std::vector<std::string>(const std::vector<std::string>&, const std::string&)>& body) {
    const auto carried = locals(initial);
    const std::string round = positionRegister("0");
    const std::string begin = ra->allocLabel("tensor_loop_"), end = ra->allocLabel("tensor_loop_done_");
    const std::string predicate = ra->allocPred();
    *out << begin << ":\n    setp.ge.s64 " << predicate << ", " << round << ", " << count << ";\n"
         << "    @" << predicate << " bra " << end << ";\n";
    assign(carried, body(carried, round));
    *out << "    add.s64 " << round << ", " << round << ", 1;\n    bra " << begin << ";\n" << end << ":\n";
    return carried;
  }
  // ADR-0194: `count` rounds, the count an INT64 register read at run time.
  std::vector<std::string> repeat(const std::string& count, const std::vector<std::string>& initial,
      const std::function<std::vector<std::string>(const std::vector<std::string>&, const std::string&)>& body) {
    if (ptx_text::isImmediate(count)) THROW_EXCEPTION("PTX: a run-time LOOP trip count must be a register");
    const auto carried = locals(initial);
    const std::string round = positionRegister("0");
    const std::string begin = ra->allocLabel("tensor_loop_"), end = ra->allocLabel("tensor_loop_done_");
    const std::string predicate = ra->allocPred();
    *out << begin << ":\n    setp.ge.s64 " << predicate << ", " << round << ", " << count << ";\n"
         << "    @" << predicate << " bra " << end << ";\n";
    assign(carried, body(carried, round));
    *out << "    add.s64 " << round << ", " << round << ", 1;\n    bra " << begin << ";\n" << end << ":\n";
    return carried;
  }
  std::vector<std::string> conditional(const std::string& condition, const std::vector<std::string>& initial,
      const std::function<std::vector<std::string>(const std::vector<std::string>&)>& body) {
    const auto carried = locals(initial);
    const std::string predicate = ptxTruth(*this, condition);
    const std::string end = ra->allocLabel("tensor_if_done_");
    *out << "    @!" << predicate << " bra " << end << ";\n";
    assign(carried, body(carried));
    *out << end << ":\n";
    return carried;
  }
};

using PtxSimtLane = sd::graph::JitSimtLane<PtxSimtText>;
inline const KernelLane<PtxSimtLane>& ptxKernelLane() { return PtxSimtLane::tables(); }

}  // namespace ptx_lane
}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_PTX_KERNEL_EXPR_LANE_H
