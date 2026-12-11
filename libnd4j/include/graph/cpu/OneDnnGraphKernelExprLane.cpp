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

//
// oneDNN Graph lane of the KernelSpec layer (ADR-0141, ADR-0184): a DELEGATION lane. It is the list of ops the
// installed oneDNN Graph library implements (dnnl::graph::op::kind: dnnl_graph_types.h, oneDNN 3.8.1 op_def.hpp) plus
// the central automatic translation of a row's primitive program onto them. The shared MAP / CONTRACT / REDUCE /
// region templates walk the program and call this file's statements; each statement appends the ONE dnnl::graph op
// that implements the primitive. The lane composes nothing, supplies no native region, carries no native callback and
// expands no op. A primitive the library lacks is rejected in oneDnnExprTable / oneDnnTensorTable and the central
// dispatcher runs the slot on another lane or as the native op, outside this lane. Admission == build (ADR-0141): the
// emission probe (OneDnnExprLane::probeEmission) builds the very graph the backend later compiles, so a slot that
// passes admission compiles.
//
// What the library implements, and what it does not (each primitive's table entry names the vendor op):
//   Exact:
//     ADD, SUB, MUL, DIV      Add, Subtract, Multiply, Divide
//     NEG                     Multiply by -1 (one op; exact for finite values, infinity and signed zero)
//     ABS, SQRT, SQRT_SEED    Abs, Sqrt (IEEE correctly rounded root)
//     RINT                    Round (ties to even; f32 input only, so bf16 / f16 compute casts through f32, kexprRint)
//     MAX, MIN                Maximum, Minimum, proven bit-exact to native's sd_max / sd_min (NaN in either
//                             operand, +-0, +-Inf, denormals, both orders); the select-over-compare idioms fold to
//                             the same two ops (ExprLaneTable::mapIdiom)
//     SELECT                  Select
//     CMP_LT .. CMP_NE        GreaterEqual over the operands' FLOAT32 words read from their bytes (oneDnnExactCompare):
//                             every GreaterEqual it emits compares two ordered integers, so each comparison is IEEE's
//                             on every operand pair (NaN, +-0, +-Inf, denormals) whatever the library answers on a NaN,
//                             and no measurement decides it (ADR-0201 Decision 7). A BOOL operand is compared as its
//                             0 / 1. Its boolean is read by a Select condition, a declared output, an expanded BELOW's
//                             mask, or another comparison or logical op (admitOneDnnCompare)
//     AND, OR, NOT            over {0, 1} keys (a boolean's Select(b, 1, 0), a number's x != 0): a b, a + b - a b and
//                             1 - a, then GreaterEqual(truth, 0.5), exact (kexprLogical, ADR-0201 Decision 7 item 10)
//     STORAGE_ROUND, CONVERT  TypeCast into a narrow float, only where this process measured TypeCast bit-exact
//     tensor tokens           TypeCast (WIDEN, NARROW), StaticReshape (RESHAPE, PREFIX), StaticTranspose (PERMUTE),
//                             Concat (FILL, BROADCAST, IOTA: exact f32 positions, oneDnnPositionLine), Select,
//                             Reduce* (REDUCE), MatMul (CONTRACT); OFFSET expands over IOTA, Add and Multiply
//     regions                 Convolution / ConvTranspose / pooling windows, static views, dense contraction
//   Vendor-accuracy (EXP, LOG, TANH -> Exp, Log, Tanh): the library evaluates each with its own vectorized
//     polynomial, never a libm call. Measured against this build's libdnnl.a: Exp differs from native on 5088 of
//     8038 sweep values (two NaN -> Inf and one underflow flushed to zero), Tanh on 1026 of 8038 (<= 4 ULP), Log on
//     5036 of 12038 (seven flushed underflows, e.g. x = 1.4e-45 gives -88.03 where native gives -103.28). The
//     vendor implements the op, so it runs; the deviation is the vendor's accuracy, a parity-test tolerance. LOG at
//     f32 compute is the exception: the vendor's Log carries an absolute error of ~1.4e-6 near 1, which no ulp
//     tolerance covers, so the lane composes native's value from exact range reduction (kexprLogLeaf).
//   Rejected, with the reason each carries: POW (op::kind::Pow is declared, but this build's CPU backend registers no
//     pattern or kernel for it, so a Pow partition is never is_supported()), SIN and every trigonometric /
//     hyperbolic / special function (no op::kind),
//     FMOD (no Mod or Fmod op), every integer / bitwise op (the library computes f32/bf16/f16 only), and the position /
//     gather / loop leaves. GreaterEqual is the library's only comparison; there is no Less, Greater, LessEqual, Equal,
//     NotEqual, LogicalAnd, LogicalOr or LogicalNot, so every comparison and logical op is composed exactly from
//     GreaterEqual over ordered integers and {0, 1} keys (above). A composite
//     ExprOp (ERF, COS, TAN, EXPM1, LGAMMA, ...) is left unassigned; ExprLaneTable::seal() derives its outcome from
//     the primitives its shared composition reaches. FLOOR is one: op::kind has no Floor, and the central
//     composeFloorFromRint (KernelExprMath.cpp) is exact over Round, CMP_GT and Subtract, so
//     seal() derives it, and CEIL / TRUNC / ROUND from it where their own compositions reach only listed ops.
//
// Mapping rows (oneDnnApiMappings): the dense contraction (onednn.graph MatMul), the two static views (onednn.static_view
// StaticReshape / StaticTranspose) and the window regions (onednn.window Convolution, GroupedConvolution,
// ConvTranspose and their backward passes, AvgPool, MaxPool and their backward passes). No other region has a row:
//   * ATTENTION: the library has no attention op. Its scaled-dot-product pattern is a fusion of MatMul / Select /
//     SoftMax / MatMul ops (the SDPA lowering rule above), never a primitive or a row, so the central attention
//     composition (attention_whole) runs on another lane or natively.
//   * Recurrence (LSTM, GRU, any DENSE_RECURRENCE/1 op), TopK and sort (ORDER/1), CumSum and every other scan
//     (PREFIX_SCAN/1): op::kind has no such op, so there is nothing to list.
//   * SoftMax, LogSoftmax, LayerNorm, GroupNorm and BatchNormInference are ops the library has, but none is a NORM/1 row:
//     each folds its row, or computes its reciprocal root, in the library's own order (BatchNormInference scales by
//     gamma / sqrtf(variance + eps), ref_batch_normalization.cpp, where the region pins reciprocal-then-sqrt), and the
//     softmax ops evaluate exp with the library's polynomial. None reproduces native's fold order bit for bit (the
//     lane's floating ReduceSum declares nativeFoldOrder = false for the same reason; NumericsPermission.h: that
//     declaration is a report a parity test reads for its tolerance, never a decline), and ADR-0184 decision 5
//     admits a bound only for a transcendental leaf and a contraction the target cannot keep unfused. The graph
//     fusions the library applies to these ops are lowering rules over listed ops (SOFTMAX above), nothing more.
//
// Dtypes (ADR-0184 decision 2: a dtype the vendor op lacks is cast by the translation where the cast is exact):
//   * The lane computes in FLOAT32, or in BFLOAT16 / HALF when kernelspec::oneDnnIsaComputes admits the type on this
//     host's effective CPU ISA (OneDnnElements.h) and the row's compute equals its storage (bindTypes).
//   * A FLOAT32-compute row with BFLOAT16 / HALF storage (the NATIVE_FLOAT shape, KernelSpec.h) narrows into the
//     storage, and a bf16 / f16 input a program WIDENs into f32, through the exact conversion forms
//     (oneDnnExactNarrow / oneDnnExactWiden): bit-for-bit native's conversions (bfloat16.h, float16.h), the sign of
//     a zero, subnormals and the canonical NaNs included. Their ops come from facts measured once per process
//     (oneDnnConvertFacts: the TypeCast checked class by class against the native reference over every bf16/f16
//     word and an exponent-by-mantissa sweep of f32): the bare TypeCast where it is exact, and a byte-level patch
//     (u8 views, scale-1 Dequantize/Quantize) for exactly the classes it is not. A class no patch covers on this
//     build is the library limit the conversion is declined with (oneDnnExactConvertLimit).
//   * s8 / u8 values copy exactly through Dequantize -> f32 -> Quantize at scale 1 and zero point 0
//     (oneDnnQuantizedCopyExact measures it); a forwarded INT32 is held as f32 bits and a forwarded boolean as u8
//     bytes where the copy forms measured bit-exact (oneDnnOperandHolding).
//   * DOUBLE, the 16/32/64-bit integers and BOOL arithmetic have no vendor type or op at all, so a slot computing in
//     one is not on this lane's list (bindTypes declines it with a LANE_COMPUTE_TYPE verdict).
//
// Ordered picks: the library's Maximum / Minimum return their second operand on a NaN in either slot and on a tie
// (kOneDnnOrderedPick), and the lane emits each in the operand order whose anchored answer is native's. A post-op
// fusion binds the in-partition producer to slot 0 instead; where that binding would return another operand
// (oneDnnOrderedPickRejection), emitOrderedSelect reads the operand through a view so the fusion cannot form.
//
// Vendor fusion is a lowering rule over consecutive listed ops (ADR-0184 decision 2), not a primitive:
// oneDnnApplyFusionRules recognizes SOFTMAX (ReduceMax, Subtract, Exp, ReduceSum, Divide over one axis -> the one
// SoftMax op the library implements for exactly that program), SDPA (the MatMul / scale / mask / SoftMax / MatMul chain
// the library's scaled-dot-product pattern fuses into one partition), MATMUL_POST_OPS and CONV_POST_OPS. A rule adds
// no op semantics and never reads a row, a slot or an op identity -- only the kinds, ports and attributes of the
// ops the translation emitted, which the lane records as it appends them (OneDnnOpRecord).
//
// Shape reconciliation: this lane never emits a reshape/broadcast op for TensorOp::BROADCAST of a binary operand.
// Every emitted binary op instead sets `attr::auto_broadcast = "numpy"`, the same attribute every Select-kind op this
// lane emits already sets and the same broadcast rule native elementwise ops already rely on.
//
// Side channels: the library's op handle has no accessor for its kind or ports, and one framework slot compiles to
// more than one dg::op. This lane's statements append every dg::op they construct, in dependency order, to a side
// channel (`OneDnnExprLane::emittedOps`, with its index-aligned `records`) that `emitOneDnnDispatch` copies out to its
// own `emittedOps&` parameter; the caller (OneDnnGraphBackend.cpp) must `add_op` each of them, in order, before
// compiling the partition. Every fresh `dg::logical_tensor` / `dg::op` id this lane mints comes from `nextTensorId`,
// the SAME counter OneDnnGraphBackend.cpp's `buildGraph` already uses for every id in the partition, passed by
// reference so ids can never collide with the rest of the partition or a later island.
//
// Bit-exactness is tested, not asserted: OneDnnGraphKernelExprLaneParityTest (platform-tests) runs every mapped primitive
// through this lane against nd4j-native over the EDGES-seeded, iteration-rotating structured sweep the parity
// class documents (never the literal 2^32 float32 domain), asserting the segment compiled on oneDNN Graph rather
// than ran natively.
//

#include <config.h>

#if HAVE_ONEDNN

#include <graph/cpu/OneDnnGraphKernelExprLane.h>
#include <graph/cpu/OneDnnGraphBackend.h>

// namespace dg = dnnl::graph; is already visible transitively through
// OneDnnGraphBackend.h, included just above.
#include <array/DataTypeUtils.h>
#include <graph/DspDiagnostics.h>
#include <graph/kernelspec/AttentionVendorProfile.h>
#include <graph/kernelspec/ConversionCompositions.h>
#include <graph/kernelspec/ConvolutionContract.h>
#include <graph/kernelspec/ConvolutionWeightAxes.h>
#include <graph/kernelspec/DelegationBackendMappings.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/EmissionProbe.h>
#include <graph/kernelspec/ElidedOutputs.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/MapTemplates.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/NumericsPermission.h>
#include <graph/kernelspec/OneDnnElements.h>
#include <graph/kernelspec/OneDnnNumerics.h>
#include <graph/kernelspec/RouteVerdict.h>
#include <graph/kernelspec/StaticViewRegion.h>
#include <exceptions/ErrorContextProbeGuard.h>
#include <execution/LaunchContext.h>
#include <ops/declarable/platform/mkldnn/mkldnnUtils.h>
#include <system/common.h>
#include <types/bfloat16.h>
#include <types/float16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {

namespace {

using OdValue = dg::logical_tensor;

// ADR-0141 M1 lane state. `streams` holds the slot's raw tensor inputs
// (READ indexes into this by TensorTokenArgs::stream); `inputs` holds the
// per-ExprOp-INPUT-node values the MAP template binds after WIDEN
// (ExprLaneTable::bind, called from kernelspec::Emitter::mapAll). `scalars`
// holds the invocation's resolved tArg scalars (SCALAR_PARAM(i) reads
// `scalars[i]` through requestConstant). `emittedOps`/`constants`/
// `nextTensorId` are set once by emitOneDnnDispatch before the MAP
// template runs; every statement below that needs more than the trivial
// identity reads them through the lane, never through file-scope state.
// A lane-internal constant request record (NEG/CONST_F/SCALAR_PARAM's
// materialized literals): the minted logical_tensor (a true 0-d scalar) plus
// the literal value OneDnnGraphBackend.cpp must bind to it at execute time,
// mirroring OneDnnKernelExprConstant exactly. Mirrors the
// emittedOps/dg::op side channel below in miniature; emitOneDnnDispatch
// converts each one to the public, oneDNN-opaque OneDnnKernelExprConstant
// (OneDnnGraphKernelExprLane.h) the same way it converts rawEmittedOps to
// emittedOps.
struct OneDnnExprConstant {
  OdValue lt;
  float data = 0.0f;
};

// FLOAT32 and BOOL are the only exact computed output storage dtypes this lane admits;
// the rationale essay preceding tokenNarrow further down this file has
// the full probe-backed, form-by-form breakdown of why BFLOAT16/HALF
// output storage is rejected. Defined here, ahead of OneDnnExprLane,
// because the struct's inline bindTypes/beginKernel bodies below call it
// and this codebase bans forward declarations (OpCoverageLedger.h:27) --
// a real definition is the only way to make it visible at that point.
// FLOAT32/BOOL always; BFLOAT16/HALF only when kernelspec::oneDnnIsaComputes
// admits the type on this host's effective CPU ISA (OneDnnElements.h) under
// DATA_TYPE -- every op this lane builds over a 16-bit logical tensor is an
// inference op (dir FWD_I in oneDNN Graph's data_type_check_pass.hpp:37-120:
// eltwise, Binary, Reduction, MatMul, TypeCast/Reorder); its window partitions
// are FLOAT32-only -- the same single-sourced predicate the eager
// platform/mkldnn helpers already gate 16-bit compute with. This
// function states representability only (can this lane's logical_tensor hold
// the type at all); bindTypes below additionally requires compute == storage
// for a non-FLOAT32/BOOL result, since a mixed pair still has no exact
// STORAGE_ROUND composition (see the file header essay and
// admitOneDnnStorageRound).
bool oneDnnDtype(DataType type, dg::logical_tensor::data_type& dtype) {
  if (type != DataType::FLOAT32 && type != DataType::BOOL &&
      !((type == DataType::BFLOAT16 || type == DataType::HALF) &&
        kernelspec::oneDnnIsaComputes(type, kernelspec::OneDnnTypeCheck::DATA_TYPE)))
    return false;
  dtype = oneDnnGraphDataType(type);
  return true;
}

// Whether a value of `dtype` has an exact copy op on this lane. oneDNN Graph
// binds a partition output only to a tensor an op produces at the output's
// shape, so an output that is a bound input (a forwarding CAST pair:
// identity, assign, stop_gradient, identity_n, an equal-width bitcast view)
// needs a copy op (materializeOutput). Reorder, StaticReshape,
// StaticTranspose and Concat are type-constrained to f32/bf16/f16 (oneDNN
// 3.8.1 src/graph/interface/op_def.hpp). s8/u8 copy exactly through
// Dequantize -> f32 -> Quantize at scale 1 and zero point 0: every s8/u8
// value is an f32 integer and round(x / 1) + 0 returns it
// (oneDnnQuantizedCopyExact measures it). s32 has no numeric route
// (Dequantize/Quantize take s8/u8/f8 only, and f32 holds integers exactly
// only to 2^24); a forwarded INT32 is instead HELD as f32 bits where the f32
// copy forms are measured bit-exact, and a forwarded boolean as u8 bytes where
// the u8 copy is (oneDnnOperandHolding), so each reaches this predicate as its
// carrier. A boolean an op reads is held only as Select's condition; an f8
// round trip through f32 has no measured proof that it keeps the NaN
// encodings and the sign of zero bit for bit. f32/bf16/f16 copies are
// additionally gated by oneDnnCopyFacts at emission (a named library limit).
bool oneDnnExactCopyDtype(dg::logical_tensor::data_type dtype) {
  switch (dtype) {
    case dg::logical_tensor::data_type::f32:
    case dg::logical_tensor::data_type::bf16:
    case dg::logical_tensor::data_type::f16:
    case dg::logical_tensor::data_type::s8:
    case dg::logical_tensor::data_type::u8:
      return true;
    default:
      return false;
  }
}

bool oneDnnQuantizedCopyDtype(dg::logical_tensor::data_type dtype) {
  return dtype == dg::logical_tensor::data_type::s8 || dtype == dg::logical_tensor::data_type::u8;
}

// Whether `dtype` holds an FP8 code (FLOAT8 = e4m3fn, FLOAT8_E5M2). No oneDNN Graph op moves an f8 value exactly (its
// round trip through f32 is not measured to keep the NaN codes and the sign of zero), so the lane moves one only as
// its u8 byte (oneDnnByteCodeMove, through oneDnnStorageView).
bool oneDnnFp8Dtype(dg::logical_tensor::data_type dtype) {
  return dtype != dg::logical_tensor::data_type::undef &&
         (dtype == oneDnnGraphDataType(DataType::FLOAT8) || dtype == oneDnnGraphDataType(DataType::FLOAT8_E5M2));
}

// Whether `dtype` holds a one-byte code no layout op holds: an FP8 code, or a boolean. StaticReshape and
// StaticTranspose type their tensor f32 / bf16 / f16 only (oneDNN 3.8.1 op_def.hpp), so graph::add_op refuses either
// over such a tensor; the lane moves the code as its u8 byte instead (oneDnnByteCodeMove), every byte unchanged.
bool oneDnnByteCodeDtype(dg::logical_tensor::data_type dtype) {
  return oneDnnFp8Dtype(dtype) || dtype == dg::logical_tensor::data_type::boolean;
}

// Whether a value held at `dtype` moves exactly through a whole-space scratch ordinal, whose write and read each
// reshape it (DispatchIO::writeScratchOperand / readScratchOperand): f32/bf16/f16 by the measured copy forms or their
// carriers, s8/u8 between two scale-1 quant steps, an FP8 code or a boolean as its u8 byte (oneDnnByteCodeMove). s32
// has no such move (StaticReshape holds f32/bf16/f16; Dequantize/Quantize move s8/u8/f8).
bool oneDnnWholeSpaceMovable(dg::logical_tensor::data_type dtype) {
  switch (dtype) {
    case dg::logical_tensor::data_type::f32:
    case dg::logical_tensor::data_type::bf16:
    case dg::logical_tensor::data_type::f16:
    case dg::logical_tensor::data_type::s8:
    case dg::logical_tensor::data_type::u8:
      return true;
    default:
      return oneDnnByteCodeDtype(dtype);
  }
}

// The width in bytes of one element held at `dtype`; 0 for undef.
size_t oneDnnElementBytes(dg::logical_tensor::data_type dtype) {
  if (dtype == dg::logical_tensor::data_type::undef) return 0;
  return dg::logical_tensor(0, dtype, dg::logical_tensor::dims{1}, dg::logical_tensor::layout_type::strided)
      .get_mem_size();
}

// The lane's own compute-width decline: a type no vendor op computes in or holds. Typed
// (RouteCause::LANE_COMPUTE_TYPE) and stamped with the structural prefix KernelLaneCoverage.cpp classifies the
// coverage report by, so no consumer matches this lane's wording. Defined here, ahead of OneDnnExprLane, because the
// struct's inline bindTypes body calls it and this codebase bans forward declarations.
kernelspec::RouteVerdict computeTypeDecline(const std::string& detail) {
  return kernelspec::RouteVerdict::decline(kernelspec::RouteCause::LANE_COMPUTE_TYPE,
                                           std::string(kernelspec::kLaneComputeTypeGatePrefix) + detail);
}

// One vendor op the translation appended: its id, kind, tensor ports and (for a reduce) axes. dnnl::graph::op has no
// accessor for its own kind or ports, and the vendor fusion rules (oneDnnApplyFusionRules, below) are written over
// consecutive listed ops, so the lane keeps this record beside the op it appends. A record is a view of the emission,
// never a second source of truth: the op list handed to the library is `emittedOps`, and the rules rewrite both in
// step.
struct OneDnnOpRecord {
  size_t opId = 0;
  dg::op::kind kind = dg::op::kind::Add;
  std::vector<dg::logical_tensor> inputs;
  std::vector<dg::logical_tensor> outputs;
  std::vector<int64_t> axes;
};

struct OneDnnExprLane;
OdValue oneDnnExactWiden(OneDnnExprLane& lane, const OdValue& x, const char* label);
OdValue oneDnnExactGrid(OneDnnExprLane& lane, const OdValue& v, dg::logical_tensor::data_type dtype);

struct OneDnnExprLane {
  using Value = OdValue;
  static constexpr bool wholeSpace = true;

  int inputTotal = 0;
  std::vector<double> scalars;
  std::vector<Value> inputs;
  std::vector<Value> streams;
  mutable const kernelspec::ExprGraph* exprGraph = nullptr;

  const kernelspec::ExprGraph* bindExprGraph(const kernelspec::ExprGraph* graph) const {
    const auto* previous = exprGraph;
    exprGraph = graph;
    return previous;
  }
  // The invocation's own output shape (stageOutputShape(kernel, stage), bound in beginKernel below
  // the same way AclExprLane/NnapiExprLane already bind their own `shape` field) -- OUTPUT_COORD
  // (ADR-0134) is this lane's first MAP statement with no bound operand of its own shape to borrow
  // instead, so it needs the stage's real extent directly rather than through a live input.
  std::vector<LongType> shape;
  dg::logical_tensor::data_type storage = dg::logical_tensor::data_type::f32;
  dg::logical_tensor::data_type compute = dg::logical_tensor::data_type::f32;
  // Values held as the bytes of a wider element (oneDnnHeldTrailingExtent): tensor id -> the trailing byte axis's
  // extent. A forwarded value's emission (read, the CAST template's reshape, the output copy) keeps that axis.
  std::unordered_map<size_t, int64_t> byteViews;
  // oneDnnStorageView's boundary bookkeeping (oneDnnCheckBoundaryUnits): values minted only to be read through views,
  // which no op reads directly; and op-produced values viewed with no exact copy to view instead, which
  // emitOneDnnDispatch declines by name when an op also reads one directly.
  std::unordered_set<size_t> privateViewRoots;
  std::unordered_set<size_t> uncopiedViewRoots;
  // Every bf16/f16 value an exact narrowing produced (oneDnnExactNarrow): its tensor id -> the f32 value it narrowed.
  // The narrowing is elementwise, so a copy, reshape or repeat of the narrow value equals the narrowing of that move
  // of its f32 source bit for bit; materializeOutput moves the f32 source with the measured f32 forms where this build
  // has no measured bit-exact form for the narrow type itself.
  std::unordered_map<size_t, Value> exactNarrowSources;
  std::vector<dg::op>* emittedOps = nullptr;
  // One OneDnnOpRecord per entry of `emittedOps`, index-aligned, for the vendor fusion rules. Null only for a lane
  // that emits no graph (the admission-only lane oneDnnDispatchRejection builds), which never reaches appendOp.
  std::vector<OneDnnOpRecord>* records = nullptr;
  std::vector<OneDnnExprConstant>* constants = nullptr;
  size_t* nextTensorId = nullptr;
  // Every value freshLike mints
  // for this slot is recorded unconditionally -- including the value(s)
  // returned as this slot's own final output. emitOneDnnDispatch
  // copies this out to its own `intermediates&` parameter the same way it
  // copies emittedOps/constants; OneDnnGraphBackend.cpp registers each one
  // into `logicalTensors` and owns real scratch memory for it
  // (CompiledSegment::intermediateBuffers), skipping any id that turns out
  // to already be the slot's registered output. Null is never dereferenced:
  // every call site below that touches `lane.intermediates` is reached only
  // after emitOneDnnDispatch sets it, mirroring emittedOps/constants.
  std::vector<Value>* intermediates = nullptr;
  // Every Maximum/Minimum this slot emitted, with the operand native returns
  // on a NaN or a tie (OneDnnKernelExprOrderedOp in the header). Set and
  // copied out alongside emittedOps.
  std::vector<OneDnnKernelExprOrderedOp>* orderedOps = nullptr;
  // The emission's tensor views and host passes (OneDnnBoundaryUnits.h), set by emitOneDnnDispatch like emittedOps.
  // Null only on the admission-only lane, which emits nothing.
  OneDnnBoundaryUnits* boundary = nullptr;
  // KernelTemplates.h's emitDispatch/emitReduce/runPasses instantiate emittedPass<OneDnnExprLane>
  // for this lane's plain REDUCE dispatch the same way every other lane's plain REDUCE row does.
  // The vendor reduces a whole axis set in one op (tokenReduce emits the Reduce* op that implements
  // the monoid), so no pass binds per-position fold state here: these fields exist only so
  // emittedPass<OneDnnExprLane> type-checks.
  std::vector<LongType> reduceFoldShape;
  std::vector<int> reduceFoldAxes;
  bool reduceFoldBound = false;
  // KernelTemplates.h's foldStep also instantiates over this lane (ConvolutionGemmTemplates.h's
  // GEMM-scheduled CONVOLUTION rows reduce their accumulation through emitStreamedContract, which
  // reaches foldStep the same way a per-element EXPAND lane does). This lane's REDUCE_POSITION leaf
  // is rejected (a whole-tensor vendor has no per-position fold), so the field exists only so
  // foldStep<OneDnnExprLane> type-checks and is never populated.
  std::optional<Value> reduceFoldPosition;

  int inputCount() const { return inputTotal; }
  int scalarCount() const { return static_cast<int>(scalars.size()); }
  // 0: every binding computes in f32 (or bf16 / f16 on an ISA that computes them), never in an integer.
  int integerWidth() const { return 0; }
  // The type the lane's Reduce* ops accumulate in (TensorLaneTable::coversMonoid / monoidSemantics read it): the
  // bound compute type, FLOAT32 for every reduction this lane admits (the vendor has no integer or f64 Reduce).
  DataType accumulatorType() const { return boundType; }
  // The walk's lane contract (KernelExprEmitter.h). `compute` above is a
  // dg::logical_tensor::data_type, not a DataType, so bindTypes below binds
  // this field to types.compute verbatim instead. integerWidth() is 0, so the
  // walk resolves no integral literal.
  DataType boundType = DataType::UNKNOWN;
  DataType boundCompute() const { return boundType; }
  double scalarValue(int ordinal) const { return scalars.at(static_cast<size_t>(ordinal)); }
  void bind(const kernelspec::ExprGraph&, std::vector<Value> values) {
    inputTotal = static_cast<int>(values.size());
    inputs = std::move(values);
  }

  // ADR-0141 (EmissionProbe.h): runs kernelspec::emitDispatch via
  // emitOneDnnDispatch -- the SAME generic entry oneDnnOrderedOperandRejection
  // already calls standalone for its own analysis, never a parallel
  // hand-written imitation of it -- for one already-admitted row, then
  // assembles the accumulated dg::op list into a disposable dg::graph the
  // same way OneDnnGraphBackend::buildGraph does for a real island
  // (add_op/finalize/get_partitions), and discards it. Defined out of line,
  // right after emitOneDnnDispatch; this declaration is the only
  // probe-specific code in this struct.
  kernelspec::ProbeResult probeEmission(const kernelspec::KernelLane<OneDnnExprLane>& tables,
                                        const kernelspec::RowDispatch& dispatch);

  // ─── Section 5 (RowDispatch.h): the ONE per-lane interface ───────────────
  // Typed registration and production emitDispatch share these hooks.
  // wholeSpace (declared on
  // oneDnnKernelLane() below) means each stage addresses whole tensors (a
  // multi-output program runs one stage per output, KernelStage::part), so
  // `kernelOutputs_` holds the dispatch's outputs across its stages, never
  // per position, and loadTensor/
  // storeTensor/bindStream address them whole, never per-coordinate.
  std::vector<Value> kernelInputs_;
  std::vector<Value> kernelOutputs_;
  std::vector<kernelspec::SlotOperand> kernelOutputOperands_;
  std::vector<Value> emitMappedCall(const kernelspec::ResolvedProgramCall& call,
                                    const std::vector<Value>& operands);
  std::vector<Value> kernelScratch_;
  // Scalar/0-D broadcast values deferred for auto_broadcast="numpy" consumers, materialized on demand by
  // structural/fold/contraction consumers that need explicit dims.
  std::unordered_map<size_t, dg::logical_tensor::dims> deferredBroadcastShape;
  // Every scratch of the dispatch (KernelStages::scratch), minted once: a
  // later stage reads the same tensor an earlier one stored into.
  std::vector<Value> dispatchScratch_;
  // Per scratch: the bf16/f16 grid a HALF/BFLOAT16 scratch's f32 tensor holds
  // its values on (undef for a FLOAT32/BOOL scratch, held at its own type).
  std::vector<dg::logical_tensor::data_type> dispatchScratchGrid_;
  std::vector<dg::logical_tensor::data_type> kernelScratchGrid_;

  // (d) ONE type binding: row/compute/storage/scalars -> this lane's own
  // types. FLOAT32 compute always admits FLOAT32/BOOL storage. A BFLOAT16/
  // HALF compute request admits only the IDENTICAL BFLOAT16/HALF storage,
  // ISA-gated (kernelspec::oneDnnIsaComputes, OneDnnElements.h -- the same
  // single-sourced predicate the eager platform/mkldnn helpers already gate
  // 16-bit compute with).
  // The two branches are resolved separately, never through one shared
  // oneDnnDtype(storage) call: oneDnnDtype alone cannot tell a legitimate
  // same-type BFLOAT16/HALF pair from a mixed FLOAT32-compute/BFLOAT16-
  // storage pair, and the mixed pair has no exact STORAGE_ROUND composition
  // this lane can build (no NotEqual op::kind for composePinCanonicalNan --
  // file header essay), so it must stay restricted to FLOAT32/BOOL storage.
  // No stage binding the catalog emits today requests compute == storage ==
  // BFLOAT16/HALF: MAP NATIVE_FLOAT widens to FLOAT32/DOUBLE
  // (KernelExprEmitter.cpp's nativeFloatCompute); the KernelComputeType::
  // STORAGE predicates bind BOOL storage; WINDOW holds HALF/BFLOAT16 as
  // FLOAT32 (AttentionStageHooks.h representationOf); SEQUENCE_MASK is
  // storage-only; casts (WIDEN_HALF_BF16), updaters (DOUBLE_OR_FLOAT32),
  // scatter and the loss/scan/reduce accumulators widen. The native-half
  // branch, and with it the 16-bit constant encoding (oneDnnConstantSlot), is
  // reached only by a future row that asks for it (ADR-0102, "oneDNN Graph
  // lane constants at 16-bit compute").
  kernelspec::RouteVerdict bindTypes(const kernelspec::LaneTypes& types) {
    if (types.storageOnly) {
      // A storage-only binding (identity / assign / stop_gradient, a bitcast's
      // same-width storage view, a body-less movement's rest state) moves bits
      // and computes nothing, so it binds wherever oneDNN Graph has a
      // logical_tensor type for the storage. A storage type with none (DOUBLE,
      // INT16, INT64, UINT16, UINT32, UINT64) is a type no vendor op holds: the
      // lane declines the slot (a delegation lane runs no native op in its
      // place, ADR-0184 decision 1) and the central dispatcher runs it on
      // another lane or as the native op.
      const auto raw = oneDnnGraphDataType(types.storage);
      if (raw == dg::logical_tensor::data_type::undef)
        return computeTypeDecline("oneDNN Graph has no logical_tensor type for storage " +
                                  DataTypeUtils::asString(types.storage));
      compute = storage = raw;
      boundType = types.compute;
      scalars.clear();
      return "";
    }
    dg::logical_tensor::data_type resolvedCompute = dg::logical_tensor::data_type::f32;
    dg::logical_tensor::data_type resolvedStorage = dg::logical_tensor::data_type::f32;
    if (types.compute == DataType::FLOAT32) {
      if (types.storage == DataType::FLOAT32 || types.storage == DataType::BOOL) {
        if (!oneDnnDtype(types.storage, resolvedStorage))
          return "oneDNN Graph has no logical_tensor dtype for storage " + DataTypeUtils::asString(types.storage);
      } else if ((types.storage == DataType::BFLOAT16 || types.storage == DataType::HALF) &&
                 (resolvedStorage = oneDnnGraphDataType(types.storage)) != dg::logical_tensor::data_type::undef) {
        // Representability only. This pair computes in f32, so the host ISA's
        // 16-bit compute (oneDnnDtype's oneDnnIsaComputes gate) does not apply.
        // admitOneDnnStorageRound declines only a TypeCast into the narrow type
        // this build cannot run.
        // MIXED pair: FLOAT32 compute, narrower BFLOAT16/HALF storage -- the shape every ordinary
        // KernelComputeType::NATIVE_FLOAT row sends for a narrow-storage output (KernelSpec.h's
        // documented contract). The vendor has no narrow-float arithmetic worth the name on every host, so
        // the row computes in f32 and the lane AUTO-CASTs the result into the narrow storage through the
        // exact conversion forms (ADR-0184 decision 2: a dtype the vendor op lacks is cast in the translation
        // where the cast is exact). Admitted at this lane-wide type-binding step so the per-node walk can reach
        // the STORAGE_ROUND statement this body's tail composes to; admitOneDnnStorageRound (this file, below)
        // declines it only where this build has no exact form (oneDnnExactConvertLimit). resolvedStorage was
        // already set to the narrow dtype by this branch's own condition above; resolvedCompute keeps its f32
        // default.
      } else {
        return computeTypeDecline("oneDNN Graph has no logical_tensor type for storage " +
                                  DataTypeUtils::asString(types.storage));
      }
    } else if ((types.compute == DataType::BFLOAT16 || types.compute == DataType::HALF) &&
               types.compute == types.storage &&
               kernelspec::oneDnnIsaComputes(types.compute, kernelspec::OneDnnTypeCheck::DATA_TYPE)) {
      if (!oneDnnDtype(types.compute, resolvedCompute))
        THROW_EXCEPTION("OneDnnGraphKernelExprLane: oneDnnIsaComputes admitted a type oneDnnDtype does not map");
      resolvedStorage = resolvedCompute;
    } else {
      // Every other compute type (BOOL, INTEGRAL promotions landing on
      // INT8/.../UINT64, DOUBLE, ...) is arithmetic the vendor has no op
      // for: oneDNN Graph computes in f32 (and bf16/f16 where the ISA
      // computes them) only, so a node at one of these types is not on this
      // lane's op list. The lane declines the slot and the central
      // dispatcher runs it on another lane or as the native op; the lane
      // never carries a native region for it (ADR-0184 decision 1).
      return computeTypeDecline("oneDNN Graph computes f32 (and bf16/f16 on an ISA that computes them) only, not " +
                                DataTypeUtils::asString(types.compute));
    }
    compute = resolvedCompute;
    storage = resolvedStorage;
    boundType = types.compute;
    scalars = types.scalars;
    return "";
  }

  // (e) signature/module begin and end: this lane opens no separate compiled
  // module per stage (its dg::op nodes join whatever partition
  // OneDnnGraphBackend::buildGraph later compiles the whole island into), so
  // beginKernel's only real work is minting the stage's scratch buffers (the
  // kernel's own input/output tensors are bound by bindSlot below, once the
  // dispatcher hands this lane the open kernel's actual operands).
  std::string beginKernel(const kernelspec::DispatchKernel& kernel, const kernelspec::KernelStage& stage,
                          const std::vector<kernelspec::KernelScratch>& scratch) {
    shape = kernelspec::stageOutputShape(kernel, stage);
    if (dispatchScratch_.size() != scratch.size()) {
      dispatchScratch_.clear();
      dispatchScratchGrid_.clear();
      for (const kernelspec::KernelScratch& s : scratch) {
        dg::logical_tensor::data_type dtype = dg::logical_tensor::data_type::f32;
        dg::logical_tensor::data_type grid = dg::logical_tensor::data_type::undef;
        if (s.type == DataType::HALF || s.type == DataType::BFLOAT16) {
          // A 16-bit scratch is held as FLOAT32 on its own grid: storeScratch rounds the stored value exactly as
          // native stores the stage result as T, and every bf16/f16 value is an f32, so a load reads native's value.
          grid = oneDnnGraphDataType(s.type);
        } else if (!oneDnnDtype(s.type, dtype)) {
          // A whole-space ordinal carries the value its part writes (DispatchIO's whole-space scratch): an INT8,
          // UINT8 or FP8 ordinal (a staged bitcast's) is declared at its own element, which the lane moves exactly
          // (oneDnnWholeSpaceMovable).
          dtype = oneDnnGraphDataType(s.type);
          if (!oneDnnWholeSpaceMovable(dtype))
            return "oneDNN Graph has no logical_tensor dtype for scratch of type " + DataTypeUtils::asString(s.type);
        }
        const dg::logical_tensor::dims dims{static_cast<int64_t>(s.elements)};
        const dg::logical_tensor buffer((*nextTensorId)++, dtype, dims, dg::logical_tensor::layout_type::strided);
        dispatchScratch_.push_back(buffer);
        dispatchScratchGrid_.push_back(grid);
        if (intermediates) intermediates->push_back(buffer);
      }
    }
    kernelScratch_.clear();
    kernelScratchGrid_.clear();
    for (int index : stage.scratch) {
      kernelScratch_.push_back(dispatchScratch_.at(static_cast<size_t>(index)));
      kernelScratchGrid_.push_back(dispatchScratchGrid_.at(static_cast<size_t>(index)));
    }
    return "";
  }
  // A stage's stream bindings end with the stage. A staged row-call part
  // numbers its streams from 0 (the MAP stream binding of
  // RowDispatchTemplates.h), so bindStream rebinds the island operands' own
  // entries, and bindSlot reads `streams` as the island operands again for the
  // next stage. loha_matmul's later part then read a [5,3] product where its
  // [4,3] input belongs, and the partition failed to compile on the reshape.
  void endKernel() {
    streams = kernelInputs_;
    kernelInputs_.clear();
    kernelScratch_.clear();
    kernelScratchGrid_.clear();
  }

  // (f) bindSlot: the open kernel's arguments -> this lane's values. After
  // it, loadTensor(i, .) addresses kernel.inputs[i] and storeTensor(k, ., .)
  // kernel.outputs[k]. Admission (bindTypes above, run first) already
  // proved every operand's type representable, so oneDnnDtype's result is
  // read, never re-checked, here.
  void bindSlot(const kernelspec::DispatchKernel& kernel) {
    if (streams.size() != kernel.inputs.size())
      THROW_EXCEPTION("OneDnnGraphKernelExprLane: kernel inputs do not match bound island operands");
    // The partition owns these IDs and exact strides. Minting replacement
    // arguments here disconnects the emitted graph from its runtime buffers.
    kernelInputs_ = streams;
    // One stage per output: earlier stages' outputs stay (stageOutputShape).
    kernelOutputs_.resize(kernel.outputs.size());
    kernelOutputOperands_ = kernel.outputs;
  }

  using Index = LongType;

  // (g) ONE load and ONE store. This lane is wholeSpace (LaneTableTraits
  // below): `coords` is always empty (the whole tensor); a non-empty
  // `coords` would mean the central dispatcher tried to drive a streamed,
  // per-position template on a graph-builder lane, which has no primitive
  // for it (the same reason the TensorLaneTable below rejects OFFSET/TAKE --
  // no address arithmetic, no Gather).
  Value loadTensor(int input, const std::vector<Index>& coords) {
    if (!coords.empty())
      THROW_EXCEPTION("OneDnnGraphKernelExprLane: loadTensor received per-position coords on a wholeSpace lane");
    return kernelInputs_.at(static_cast<size_t>(input));
  }
  void storeTensor(int output, const std::vector<Index>& coords, const Value& value) {
    if (!coords.empty())
      THROW_EXCEPTION("OneDnnGraphKernelExprLane: storeTensor received per-position coords on a wholeSpace lane");
    kernelOutputs_.at(static_cast<size_t>(output)) = value;
  }

  // (h) the stream every READ/TAKE/CHUNK statement loads through. This
  // lane's existing `streams` field (ADR-0141 M1) already is that binding.
  // RowDispatch.h section 5(h) makes this a proven contract, not an
  // assumption this lane makes on its own: "On a wholeSpace lane the
  // loader ignores `position` and returns the whole operand." The `load`
  // functor itself is handed in already position-invariant for a wholeSpace
  // lane, so the literal passed below never selects anything.
  void bindStream(int stream, std::function<Value(Index, char)> load) {
    if (static_cast<size_t>(stream) >= streams.size()) streams.resize(static_cast<size_t>(stream) + 1);
    streams[static_cast<size_t>(stream)] = load(0, 'c');
  }

  // (i) the index arithmetic central coordinate programs address through.
  // On a wholeSpace lane, Index must represent per-element offsets over the
  // WHOLE tensor (MLX's lane models this by making Index = Value, a real
  // mx::array); a LongType that just returns a scalar would silently
  // produce wrong gather/layout/scatter results the moment some program
  // actually reached it. oneDNN Graph has no iota/arange op and no
  // per-element address arithmetic (dg::op has no Gather-like primitive),
  // so there is no real whole-tensor implementation to give these. Every
  // TensorOp whose program would need them is either rejected by the tensor
  // table (OFFSET, TAKE: no Gather op) or outside this whole-tensor lane's
  // presentation (POSITIONS, CHUNK, LOOP: presentsWholeTensors), so no
  // program reaches them here; these throw so a bug that reaches them anyway
  // cannot return a made-up value instead of failing.
  // Every one of these ends with an unreachable `return 0` only to satisfy
  // the return-type rule -- THROW_EXCEPTION expands to a plain function
  // call (system/common.h), not a `[[noreturn]]`-annotated one, so the
  // compiler cannot otherwise prove control never falls off the end.
  Index row() const {
    THROW_EXCEPTION("oneDNN Graph lane has no per-element index arithmetic: row");
    return 0;
  }
  Index constant(LongType) const {
    THROW_EXCEPTION("oneDNN Graph lane has no per-element index arithmetic: constant");
    return 0;
  }
  Index add(Index, Index) const {
    THROW_EXCEPTION("oneDNN Graph lane has no per-element index arithmetic: add");
    return 0;
  }
  Index subtract(Index, Index) const {
    THROW_EXCEPTION("oneDNN Graph lane has no per-element index arithmetic: subtract");
    return 0;
  }
  Index multiply(Index, Index) const {
    THROW_EXCEPTION("oneDNN Graph lane has no per-element index arithmetic: multiply");
    return 0;
  }
  Index divide(Index, Index) const {
    THROW_EXCEPTION("oneDNN Graph lane has no per-element index arithmetic: divide");
    return 0;
  }
  Index remainder(Index, Index) const {
    THROW_EXCEPTION("oneDNN Graph lane has no per-element index arithmetic: remainder");
    return 0;
  }
  Index less(Index, Index) const {
    THROW_EXCEPTION("oneDNN Graph lane has no per-element index arithmetic: less");
    return 0;
  }
  Index select(Index, Index, Index) const {
    THROW_EXCEPTION("oneDNN Graph lane has no per-element index arithmetic: select");
    return 0;
  }

  // (j) the schedule regions. A wholeSpace lane's admitted templates
  // (emitContract / emitKernelExprMap -- see LaneTableTraits::wholeSpace
  // below) build one dg::op over the whole operand and never call these;
  // they exist only for the streamed per-position templates this lane does
  // not use. Throw rather than silently run `body` once under a fabricated
  // row/lane index, for the same reason as (i) above.
  void positions(LongType, const std::function<void(Index)>&) {
    THROW_EXCEPTION("oneDNN Graph lane has no per-element index arithmetic: positions");
  }
  void leader(const std::function<void()>&) {
    THROW_EXCEPTION("oneDNN Graph lane has no per-element index arithmetic: leader");
  }

  // (k) scratch, passed as kernel arguments after the outputs. beginKernel
  // above mints exactly one whole-buffer Value per scratch slot (never a
  // per-element layout), so `element` is only ever valid at 0; anything
  // else would mean a real per-element scratch access this lane's
  // whole-tensor representation cannot serve, which must fail rather than
  // silently alias element 0's value.
  Value loadScratch(int scratch, Index element) {
    if (element != 0)
      THROW_EXCEPTION("oneDNN Graph lane has no per-element index arithmetic: loadScratch");
    return kernelScratch_.at(static_cast<size_t>(scratch));
  }
  void storeScratch(int scratch, Index element, const Value& stored) {
    if (element != 0)
      THROW_EXCEPTION("oneDNN Graph lane has no per-element index arithmetic: storeScratch");
    const Value& target = kernelScratch_.at(static_cast<size_t>(scratch));
    if (stored.get_id() == target.get_id()) return;
    // A HALF/BFLOAT16 scratch (held as FLOAT32): the value native stores as T and reads back widened. A 16-bit value
    // widens exactly first; a FLOAT32 value is rounded onto the grid (native's FLOAT_NARROW, held in f32).
    Value value = stored;
    const dg::logical_tensor::data_type grid = kernelScratchGrid_.at(static_cast<size_t>(scratch));
    if (grid != dg::logical_tensor::data_type::undef) {
      if (value.get_data_type() == dg::logical_tensor::data_type::bf16 ||
          value.get_data_type() == dg::logical_tensor::data_type::f16)
        value = oneDnnExactWiden(*this, value, "kexpr_scratch_widen");
      value = oneDnnExactGrid(*this, value, grid);
    }
    if (emittedOps) {
      const size_t copyId = (*nextTensorId)++;
      dg::op copy(copyId, dg::op::kind::StaticReshape, {value}, {target}, "KernelSpec dispatch scratch store");
      copy.set_attr(dg::op::attr::shape, target.get_dims());
      copy.set_attr(dg::op::attr::special_zero, false);
      emittedOps->push_back(std::move(copy));
      if (records != nullptr) {
        OneDnnOpRecord record;
        record.opId = copyId;
        record.kind = dg::op::kind::StaticReshape;
        record.inputs = {value};
        record.outputs = {target};
        records->push_back(std::move(record));
      }
    }
  }

  // ADR-0141 storage views across scratch (HasScratchRetype; DispatchIO::retypeScratchEdge): `value` reinterpreted at
  // `to`, a type of its width, as a storage view of its root storage (oneDnnStorageView). Defined after the view
  // helpers it names.
  Value retypeScratch(const Value& value, DataType to);
};

using OdArgs = kernelspec::ExprStatementArgs<OdValue>;
using OdTokenArgs = kernelspec::TensorTokenArgs<OdValue>;

// FLOAT32 and BOOL are the storage dtypes this lane's admission
// (emitOneDnnDispatch, via the `oneDnnDtype()` output-storage check
// defined above OneDnnExprLane) accepts as a target besides the ISA-computed
// BFLOAT16/HALF: FLOAT32 is this lane's own dense compute dtype; BOOL is a
// Select's condition and a held boolean carrier (every comparison this lane
// maps is the static builder's boolean, oneDnnExactCompare), which the lane
// never narrows -- emitKernelExprMap skips NARROW for boolean outputs.
//
// A FLOAT32-compute row whose declared output storage is BFLOAT16/HALF is
// admitted at bindTypes (the type-binding step, above OneDnnExprLane) so the
// per-node walk can reach the STORAGE_ROUND statement its body's tail
// composes to; kexprStorageRound emits the exact grid form (oneDnnExactGrid)
// and admitOneDnnStorageRound declines it only where this build has no exact
// conversion form (oneDnnExactConvertLimit). The forms measured for the
// NARROW (f32->bf16/f16) direction on this build:
//   1. Standalone TypeCast, measured class by class against native's
//      conversion (oneDnnConvertFacts, a std::call_once probe compiled below:
//      zeros, subnormal results, NaNs, normal rounding, overflow): oneDNN
//      3.8.1's TypeCast loses the sign of a zero in BOTH directions for BOTH
//      bf16 and f16 (narrow(-0.0f32) stores 0x0000; widen(0x8000) is +0.0).
//      The exact forms (oneDnnExactNarrow / oneDnnExactWiden) keep the
//      TypeCast for the classes it gets right and patch the others from the
//      value's bytes. This is a property of TypeCast's own op form, not a
//      device-wide fact -- DeviceProfile::floatEnvironment's
//      preservesSignedZero / bfloat16ConversionsPreserveSubnormals
//      (DeviceProfile.h) are for a fact that holds across every conversion a
//      lane emits; this lane's own ordinary arithmetic is not shown to lose
//      signed zero, so the fact stays local to this op.
//   2. Mixed-dtype dst declared DIRECTLY on the compute op, no separate
//      TypeCast node at all (FUSED FORM 1, checked once by hand against
//      this build's libdnnl.a, not by a cached runtime probe -- fusion
//      admission is graph-structural, not data-dependent, so there is
//      nothing for a std::call_once probe to re-measure per process): a
//      native bf16/f16-dst Multiply is schema-admitted but its partition is
//      reported NOT SUPPORTED on this build (consistent with
//      probeBf16AddFusedCompute's bf16-io Add, which is also unsupported
//      standalone); a native bf16/f16-dst Sqrt or Abs is rejected outright
//      at `graph::add_op` (status=invalid_graph_op) -- the op schema does
//      not even admit a mixed dst for those kinds. No code path exists to
//      probe for exactness here; it simply is not there.
//   3. compute(f32,f32) -> TypeCast(f32->bf16/f16) as a 2-op graph (FUSED
//      FORM 2): the partitioner never fuses it -- it reports 2 separate
//      1-op partitions, each individually supported, meaning this is
//      exactly the already-measured standalone TypeCast glued after an
//      exact compute op. No different JIT/store path exists to inherit a
//      better rounding convention from.
//   4. TypeCast(bf16/f16->f32) -> compute(f32,f32) as a 2-op graph, i.e.
//      widen-on-load fused into the consumer (FUSED FORM 3): also never
//      fuses (2 separate partitions), so it is the standalone WIDEN of (1),
//      sign loss included; fusion changes nothing because there is no
//      fusion.
//   5. MatMul with FLOAT32 operands and a bf16/f16 dst declared directly,
//      no separate TypeCast (FUSED FORM 4): the reported probe rejected it
//      at graph::add_op (status=invalid_graph_op). Installed 3.8.1's
//      check_matmul_dtype confirms that exact signature is invalid; this
//      says nothing against its supported bf16/bf16 -> bf16/f32 and
//      f16/f16 -> f16/f32 signatures. A central FLOAT32 accumulator still
//      requires the separately checked NARROW to reach bf16/f16 storage.
// All five were checked directly against this build's real libdnnl.a --
// FUSED FORMS 1-4 by hand, once, at authoring time (graph-structural fusion
// admission, not a per-process fact a cached probe would re-measure); form
// 0 (standalone TypeCast) by the real, compiled, cached
// oneDnnConvertFacts probe below. FUSED FORMS 1-4 either don't
// exist (schema rejection), aren't supported (partition rejection), or don't
// actually fuse (decompose to the standalone TypeCast), so the standalone
// TypeCast (patched where form 1's facts say so) is the one NARROW form
// mapped, with no idiom registered for it via
// ExprLaneTable::mapIdiom; the Maximum/Minimum idiom
// registration below is unrelated to this question and unaffected by it.
//
// The WIDEN direction (bf16/f16 INPUT, FLOAT32 output) is oneDnnExactWiden:
// the bf16 word assembled into the f32 word's high half from its bytes, or
// the f16 TypeCast patched for the classes probe (1) marks inexact, so
// covers(WIDEN) (oneDnnKernelLane) names bf16/f16 wherever this build has the
// exact form (oneDnnExactConvertLimit). S32/S8/U8 (and every other integer DataType) remain
// categorically out of scope for a separate, independent reason that
// applies regardless of the bf16/f16 findings above: the cross-backend
// float->integer conversion rule requires, for HALF/BF16/FLOAT/DOUBLE into
// any INT8/UINT8/INT16/UINT16/INT32/UINT32/INT64/UINT64 -- NaN -> 0,
// otherwise truncate toward zero then saturate to the DESTINATION range
// (+/-inf saturate; -0 -> 0). oneDNN Graph's own TypeCast rounds to
// nearest (not toward zero) with implementation-defined NaN handling, so
// it is not a candidate for mapping this rule at all, and no fused/
// composed oneDNN form has been probed or shown to implement
// truncate+saturate+NaN->0 either. `oneDnnDtype` (below) therefore never
// resolves any integer DataType -- it returns false for everything except
// FLOAT32/BOOL -- so a slot with an integer output can never reach
// tokenNarrow, and covers(WIDEN) names no integer storage, so a slot
// with an integer input can never reach tokenWiden. Both directions are
// declined: the cast op's own CPU/CUDA kernel implements that conversion rule
// directly, and this lane defers to it entirely rather than attempting any
// partial or approximate mapping of it. float->bool is no candidate either:
// no op converts a number to a boolean (TypeCast takes f32/bf16/f16 only).
//
// Perf/dtype/feature parity: declining a bf16/f16-storage-output slot whose
// probe fails is not a partial admission -- no fused or direct-dst form of any
// kind survives the probe above, so there is no faster mapped alternative
// being left on the table. Every such slot still executes, correctly, on the
// lane the central dispatcher chooses; only the
// compiled-into-one-dg::graph-island path is withdrawn, and only for the
// direction (NARROW) proven unsafe.
//
// oneDnnDtype itself -- the admission check this whole essay justifies --
// is defined above OneDnnExprLane, not here: its inline bindTypes/
// beginKernel bodies call it, and this codebase bans forward declarations,
// so the real definition has to precede the struct.

dg::logical_tensor::data_type resultDtype(const OneDnnExprLane& lane, bool booleanResult) {
  return booleanResult ? dg::logical_tensor::data_type::boolean : lane.compute;
}

dg::logical_tensor freshLike(OneDnnExprLane& lane, const dg::logical_tensor& like,
                              dg::logical_tensor::data_type dtype) {
  const size_t id = (*lane.nextTensorId)++;
  dg::logical_tensor result(id, dtype, like.get_dims(), dg::logical_tensor::layout_type::strided);
  // Record every minted intermediate so the backend can
  // register it (and back it with real memory) regardless of whether
  // oneDNN later fuses the ops around it into one partition or splits it
  // across a partition boundary -- that is only known after
  // buildGraph's get_partitions() call, long after this lane has returned.
  if (lane.intermediates) lane.intermediates->push_back(result);
  return result;
}

// Sibling of freshLike for a value whose shape is NOT its operand's (CONTRACT's
// own output, and a static-view region's reshaped/transposed value): mints a
// fresh logical tensor at the given dims directly rather than copying an
// existing tensor's dims. Same id source, same unconditional `intermediates`
// recording (root cause 1a) as freshLike.
dg::logical_tensor freshShaped(OneDnnExprLane& lane, dg::logical_tensor::data_type dtype,
                                const dg::logical_tensor::dims& dims) {
  const size_t id = (*lane.nextTensorId)++;
  dg::logical_tensor result(id, dtype, dims, dg::logical_tensor::layout_type::strided);
  if (lane.intermediates) lane.intermediates->push_back(result);
  return result;
}

// The numpy broadcast of two declared shapes: the shape oneDNN Graph infers
// for an auto_broadcast="numpy" op and validates the op's declared output
// against (shape_infer.cpp's infer_elemwise_arithmetic_output_shape /
// infer_select_output_shape). A binary op's output is this shape, not its
// first operand's: 1 + |x| has a 0-d first operand.
dg::logical_tensor::dims broadcastDims(const dg::logical_tensor::dims& a, const dg::logical_tensor::dims& b) {
  const size_t rank = std::max(a.size(), b.size());
  dg::logical_tensor::dims out(rank, 1);
  for (size_t i = 0; i < rank; ++i) {
    const int64_t da = i < rank - a.size() ? 1 : a[i - (rank - a.size())];
    const int64_t db = i < rank - b.size() ? 1 : b[i - (rank - b.size())];
    out[i] = da == 1 ? db : da;
  }
  return out;
}

// Appends a fresh `dg::op` to the lane's emittedOps side channel, minting
// its id from the same counter freshLike draws tensor ids from (see the
// file header comment on nextTensorId). `broadcast` sets
// `attr::auto_broadcast = "numpy"` on ops whose two tensor operands may
// legitimately differ in shape (every binary arithmetic/comparison op and
// Select), matching lowerSelect's existing precedent; it is false for
// TypeCast, which takes one operand and no such attribute.
size_t appendOp(OneDnnExprLane& lane, dg::op::kind kind, std::vector<dg::logical_tensor> ins,
                std::vector<dg::logical_tensor> outs, const char* name, bool broadcast) {
  const size_t opId = (*lane.nextTensorId)++;
  if (lane.records != nullptr) {
    OneDnnOpRecord record;
    record.opId = opId;
    record.kind = kind;
    record.inputs = ins;
    record.outputs = outs;
    lane.records->push_back(std::move(record));
  }
  dg::op built(opId, kind, std::move(ins), std::move(outs), name);
  if (broadcast) built.set_attr(dg::op::attr::auto_broadcast, std::string("numpy"));
  lane.emittedOps->push_back(std::move(built));
  return opId;
}

// One Dequantize (s8/u8 -> f32) or Quantize (f32 -> s8/u8) at scale 1 and zero
// point 0: the identity on every s8/u8 value (oneDnnQuantizedCopyExact
// measures the round trip). It is how an s8/u8 value reaches the f32-only
// bit-copy ops (Reorder, StaticReshape, StaticTranspose, Concat) and returns.
void appendScaleOneQuantStep(OneDnnExprLane& lane, dg::op::kind kind, const OdValue& in, const OdValue& out,
                             const char* name) {
  appendOp(lane, kind, {in}, {out}, name, /*broadcast=*/false);
  dg::op& built = lane.emittedOps->back();
  built.set_attr(dg::op::attr::qtype, std::string("per_tensor"));
  built.set_attr(dg::op::attr::scales, std::vector<float>{1.0f});
  built.set_attr(dg::op::attr::zps, std::vector<int64_t>{0});
}

// ---- Partition boundaries: tensor views and host passes (OneDnnBoundaryUnits.h) ----
// A view is a second logical tensor over another tensor's storage, so an op can read or write a value's bytes, or a
// value already written, without a copy op. A reader of a view starts a partition (a view is a graph input with no
// producer), which is how a value is MATERIALIZED: a lane value read only through views is never fused away. A host
// pass is a native step the backend schedules between partitions and runs on every execution; every lane value it
// reads or writes must be read by the graph only through views, and emitOneDnnDispatch checks that.

// The strides `value` occupies its storage with: its own when it carries them (a slot input bound by buildGraph),
// else the dense row-major strides every lane-minted value has.
dg::logical_tensor::dims oneDnnStridesOf(const OdValue& value) {
  const dg::logical_tensor::dims dims = value.get_dims();
  dg::logical_tensor::dims strides = value.get_strides();
  if (strides.size() == dims.size()) return strides;
  strides.assign(dims.size(), 1);
  for (size_t i = dims.size(); i > 1; --i) strides[i - 2] = strides[i - 1] * dims[i - 1];
  return strides;
}

OdValue oneDnnRegisterView(OneDnnExprLane& lane, const OdValue& source, dg::logical_tensor::data_type dtype,
                           const dg::logical_tensor::dims& dims, const dg::logical_tensor::dims& strides) {
  if (lane.boundary == nullptr) THROW_EXCEPTION("OneDnnGraphKernelExprLane: a tensor view outside an emission");
  const size_t id = (*lane.nextTensorId)++;
  OdValue view(id, dtype, dims, strides);
  lane.boundary->views.push_back({view, source.get_id()});
  return view;
}

// The condition a Select reads, at the Select's output rank. oneDNN 3.8.1 lowers Select to the binary primitive with
// the condition as its THIRD source (lower.cpp select_handler), which binary_canonicalization never unsqueezes
// (transform.cpp: "broadcast for the third input is unsupported"), while binary_md_check requires every source at the
// destination's rank (binary.cpp:121) and lets each of its axes be 1 or the destination's extent (binary.cpp:138).
// The op schema accepts a condition of lower rank (infer_select_output_shape), so a comparison of two scalars, or the
// NaN completion's test of a scalar operand, reached primitive creation as a 0-d condition and failed it ("could not
// create a primitive descriptor for the binary v2 operation"). Such a condition is read through a view of its own
// storage with leading axes of extent 1: no copy, the same bytes, which the primitive broadcasts per axis.
OdValue oneDnnSelectCondition(OneDnnExprLane& lane, const OdValue& condition, size_t rank) {
  const dg::logical_tensor::dims dims = condition.get_dims();
  if (dims.size() >= rank) return condition;
  dg::logical_tensor::dims padded(rank - dims.size(), 1);
  padded.insert(padded.end(), dims.begin(), dims.end());
  dg::logical_tensor::dims strides = oneDnnStridesOf(condition);
  const int64_t outer = dims.empty() ? 1 : strides.front() * dims.front();
  strides.insert(strides.begin(), rank - dims.size(), outer);
  return oneDnnRegisterView(lane, condition, condition.get_data_type(), padded, strides);
}

// The u8 [..., w] view of a w-byte-element `source`: each element's bytes in memory order along the new last axis.
OdValue oneDnnByteView(OneDnnExprLane& lane, const OdValue& source) {
  int64_t width = 0;
  switch (source.get_data_type()) {
    case dg::logical_tensor::data_type::bf16:
    case dg::logical_tensor::data_type::f16: width = 2; break;
    case dg::logical_tensor::data_type::f32: width = 4; break;
    default: THROW_EXCEPTION("OneDnnGraphKernelExprLane: a byte view of a type that is not f32/bf16/f16");
  }
  if (lane.byteViews.count(source.get_id()) != 0)
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: a byte view of a value already held as the bytes of a wider element");
  dg::logical_tensor::dims dims = source.get_dims();
  dg::logical_tensor::dims strides = oneDnnStridesOf(source);
  for (auto& stride : strides) stride *= width;
  dims.push_back(width);
  strides.push_back(1);
  return oneDnnRegisterView(lane, source, dg::logical_tensor::data_type::u8, dims, strides);
}

// A view of `source` at its own type and layout. An op that reads it reads a partition input, so the op producing
// `source` writes it as its partition's output and is never fused with that reader: an ordered pick whose fused
// binding would be inexact (emitOrderedSelect) reads through one.
OdValue oneDnnMaterialized(OneDnnExprLane& lane, const OdValue& source) {
  return oneDnnRegisterView(lane, source, source.get_data_type(), source.get_dims(), oneDnnStridesOf(source));
}

// The central pick rule with its two operand positions exchanged, for an op
// the lane emits in the reverse of the rule's own operand order.
kernelspec::OrderedPick swappedPick(kernelspec::OrderedPick pick) {
  if (pick.nanWinner >= 0) pick.nanWinner = 1 - pick.nanWinner;
  if (pick.tieWinner >= 0) pick.tieWinner = 1 - pick.tieWinner;
  return pick;
}

// The limit's stable name: the LIBRARY_LIMIT:<name> token a declined slot carries
// (oneDnnCopyLimitVerdict).
static const char* const kOneDnnNarrowFloatCopyLimit = "onednn_graph_narrow_float_copy";

// Thrown by materializeOutput when a bf16/f16 value must be copied, reshaped or
// repeated and oneDnnBf16F16CopyFacts measured no bit-exact form for that
// step on this build. A vendor-library fact, not an emission defect: whether a
// row's emission needs such a copy (a forwarded input, a value narrower than
// its output) is known only once the emission binds its outputs, so admission
// learns it from probeEmission, which answers it with oneDnnCopyLimitVerdict
// (the slot is declined and runs on another lane) instead of a defect.
struct OneDnnNarrowFloatCopyLimit : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// The exact copy of a value no op of the slot produces at `shape` (defined with the output binding below).
OdValue materializeOutput(OneDnnExprLane& lane, const OdValue& value, const dg::logical_tensor::dims& shape,
                          bool borrowed, std::string& reason);

// The else branch a Select reads when its condition is larger than both branches. oneDNN 3.8.1 infers a Select's
// destination from its two data operands alone: lower.cpp select_handler makes the condition the binary primitive's
// third source, infer_binary_select_output_shape (dnnl_shape_infer.cpp) broadcasts only src0 with src1, and validate
// then rejects the declared output ("inferred out shape and output shape are not compatible", invalid_shape at
// partition compile); binary_md_check also needs one data operand at the destination's extent on every axis
// (binary.cpp:133). A choice between two scalars over a full-shape test is such a Select, so its else branch is
// repeated into the joint shape by the copy forms oneDnnCopyFacts measured bit-exact (materializeOutput), a move of
// its own values, and the then branch broadcasts into it. Branches that already cover the condition are returned as
// they are. `site` names the Select for the error.
static OdValue oneDnnSelectElseAtCondition(OneDnnExprLane& lane, const OdValue& condition, const OdValue& ifTrue,
                                           const OdValue& ifFalse, const char* site) {
  const dg::logical_tensor::dims branches = broadcastDims(ifTrue.get_dims(), ifFalse.get_dims());
  const dg::logical_tensor::dims joint = broadcastDims(condition.get_dims(), branches);
  if (joint == branches) return ifFalse;
  std::string reason;
  OdValue widened = materializeOutput(lane, ifFalse, joint, /*borrowed=*/false, reason);
  if (!reason.empty())
    THROW_EXCEPTION((std::string("OneDnnGraphKernelExprLane: ") + site +
                     " widens its else branch to its condition's shape: " + reason)
                        .c_str());
  return widened;
}

// Whether `value` is produced inside the slot being emitted (a lane intermediate) or is a view: such a value may also
// be read directly by another statement of the slot, which the boundary rules forbid for a value a host pass reads
// or a view reads (oneDnnCheckBoundaryUnits). A slot input or constant is neither.
bool oneDnnProducedInSlot(const OneDnnExprLane& lane, const OdValue& value) {
  const size_t id = value.get_id();
  if (lane.intermediates != nullptr) {
    for (const dg::logical_tensor& minted : *lane.intermediates)
      if (minted.get_id() == id) return true;
  }
  if (lane.boundary != nullptr) {
    for (const OneDnnTensorView& view : lane.boundary->views)
      if (view.view.get_id() == id) return true;
  }
  return false;
}

// The logical tensor `id` names in this emission (a slot input, a lane intermediate, a constant or a tensor view), or
// false.
bool oneDnnTensorOf(const OneDnnExprLane& lane, size_t id, OdValue* out) {
  if (lane.boundary != nullptr)
    for (const OneDnnTensorView& view : lane.boundary->views)
      if (view.view.get_id() == id) return *out = view.view, true;
  for (const OdValue& input : lane.streams)
    if (input.get_id() == id) return *out = input, true;
  for (const OdValue& input : lane.inputs)
    if (input.get_id() == id) return *out = input, true;
  if (lane.intermediates != nullptr)
    for (const dg::logical_tensor& minted : *lane.intermediates)
      if (minted.get_id() == id) return *out = minted, true;
  if (lane.constants != nullptr)
    for (const OneDnnExprConstant& constant : *lane.constants)
      if (constant.lt.get_id() == id) return *out = constant.lt, true;
  return false;
}

// The storage a view of `value` is taken over. One boundary rule (oneDnnCheckBoundaryUnits: a value an op produces is
// read either directly or through views, never both) decides it:
//   * a view of storage at `value`'s own dims is taken over that storage (its root), never over the view, since a
//     view of a view binds no storage (OneDnnGraphBackend's tensorAliases resolve one level). A view at other dims (a
//     rank-raised condition, a byte view, a prefix box) has no element-for-element root: a named limit;
//   * a slot input, a constant or a value the lane minted only to be viewed (privateViewRoots) is viewed directly;
//   * any other value an op of the slot produces may also be read directly by another statement, now or later, so it
//     is viewed through its exact copy (materializeOutput), which nothing else reads. A dtype with no exact copy (f8,
//     boolean) is viewed directly and recorded in uncopiedViewRoots: emitOneDnnDispatch declines the slot by name if
//     an op also reads that value directly.
OdValue oneDnnViewRoot(OneDnnExprLane& lane, const OdValue& value) {
  const dg::logical_tensor::dims dims = value.get_dims();
  OdValue root = value;
  if (lane.boundary != nullptr) {
    // A chain of views resolves to the storage at its end, hop by hop to a fixpoint (OneDnnGraphBackend's
    // oneDnnAliasRoot binds the same chain), each hop its source element for element. A view's id is minted after its
    // source's, so a chain longer than the view list is a cycle: a lane defect, thrown.
    for (size_t hops = 0;; ++hops) {
      const OneDnnTensorView* hop = nullptr;
      for (const OneDnnTensorView& view : lane.boundary->views)
        if (view.view.get_id() == root.get_id()) {
          hop = &view;
          break;
        }
      if (hop == nullptr) break;
      if (hops >= lane.boundary->views.size())
        THROW_EXCEPTION("OneDnnGraphKernelExprLane: a tensor-view chain that never reaches its storage (a cycle)");
      OdValue source;
      if (!oneDnnTensorOf(lane, hop->sourceId, &source) || source.get_dims() != dims ||
          oneDnnElementBytes(source.get_data_type()) != oneDnnElementBytes(value.get_data_type()))
        throw OneDnnNarrowFloatCopyLimit(
            "oneDNN Graph: a storage view of a view that is not its source element for element (a rank-raised or "
            "byte view) binds no storage of its own, and the lane has no exact copy to view instead");
      root = source;
    }
  }
  if (oneDnnProducedInSlot(lane, root) && lane.privateViewRoots.count(root.get_id()) == 0) {
    if (oneDnnExactCopyDtype(root.get_data_type())) {
      std::string reason;
      root = materializeOutput(lane, root, dims, /*borrowed=*/true, reason);
      if (!reason.empty()) throw OneDnnNarrowFloatCopyLimit(reason);
      lane.privateViewRoots.insert(root.get_id());
    } else {
      lane.uncopiedViewRoots.insert(root.get_id());
    }
  }
  return root;
}

// Whether a byte or word read of `value` (oneDnnByteView over it, a materialized read) must be taken of its exact copy,
// by oneDnnViewRoot's rule for the storage at the end of `value`'s view chain: storage an op of this slot produces
// (not a private view root) may also be read directly, which the boundary rule (oneDnnCheckBoundaryUnits) forbids
// beside a view read, so it is copied. A chain ending at a slot input, a constant or a private view root is read
// through the chain itself, with no copy. Unlike oneDnnViewRoot this walks every hop, a prefix box or a byte view
// included: it only finds where the storage is, and the reader views `value` itself, a chain OneDnnGraphBackend binds
// hop by hop (oneDnnAliasRoot, oneDnnExactView's prefix box). That is the only read a 16-bit value with no measured
// bit-exact copy op has, e.g. a tokenPrefix box of a HALF input (a one-value operand's first element) moved through
// the word carrier.
static bool oneDnnViewReadNeedsCopy(const OneDnnExprLane& lane, const OdValue& value) {
  OdValue storage = value;
  if (lane.boundary != nullptr) {
    for (size_t hops = 0;; ++hops) {
      const OneDnnTensorView* hop = nullptr;
      for (const OneDnnTensorView& view : lane.boundary->views)
        if (view.view.get_id() == storage.get_id()) {
          hop = &view;
          break;
        }
      if (hop == nullptr) break;
      if (hops >= lane.boundary->views.size())
        THROW_EXCEPTION("OneDnnGraphKernelExprLane: a tensor-view chain that never reaches its storage (a cycle)");
      const size_t sourceId = hop->sourceId;
      if (!oneDnnTensorOf(lane, sourceId, &storage))
        THROW_EXCEPTION("OneDnnGraphKernelExprLane: a tensor view over a tensor this emission does not hold");
    }
  }
  return oneDnnProducedInSlot(lane, storage) && lane.privateViewRoots.count(storage.get_id()) == 0;
}

// Whether `view` dims are a prefix box of `source` dims (tokenPrefix, kernelspec::prefixBoxAxis): [c, source[j + 1 ..]]
// with 1 <= c <= source[j], j = rank(source) - rank(view), and not the source's own dims. The pairing
// OneDnnGraphBackend's oneDnnExactView binds as a prefix box, same-type or a same-width retype.
static bool oneDnnPrefixBoxOf(const dg::logical_tensor::dims& view, const dg::logical_tensor::dims& source) {
  if (view.empty() || view.size() > source.size() || view == source) return false;
  const size_t axis = source.size() - view.size();
  return view.front() >= 1 && view.front() <= source[axis] &&
         std::equal(view.begin() + 1, view.end(), source.begin() + static_cast<std::ptrdiff_t>(axis) + 1);
}

// `value`'s storage read at `dtype`, a type of the same element width, element for element: the view a scratch retype
// (OneDnnExprLane::retypeScratch) and a one-byte code's byte-carried move (oneDnnByteCodeMove) read, taken over
// oneDnnViewRoot's storage. A slot input or constant already held at `dtype` is returned itself. A prefix box
// (tokenPrefix) is a view at other dims than its source, so it has no element-for-element root: it is retyped as the
// same box of the same source at `dtype` -- the same bytes, element for element -- which is the storage tokenPrefix
// already took it over (oneDnnViewRoot).
OdValue oneDnnStorageView(OneDnnExprLane& lane, const OdValue& value, dg::logical_tensor::data_type dtype) {
  if (lane.byteViews.count(value.get_id()) != 0)
    throw OneDnnNarrowFloatCopyLimit(
        "oneDNN Graph: a value held as the bytes of a wider element (oneDnnHeldTrailingExtent) has no same-width "
        "storage view at another type");
  // oneDnnViewRoot keeps the element width: a root is `value` itself, a same-width source, or an exact copy.
  if (oneDnnElementBytes(value.get_data_type()) == 0 ||
      oneDnnElementBytes(value.get_data_type()) != oneDnnElementBytes(dtype))
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: a storage view at a type of another element width");
  if (lane.boundary != nullptr) {
    for (const OneDnnTensorView& view : lane.boundary->views) {
      if (view.view.get_id() != value.get_id()) continue;
      OdValue source;
      if (oneDnnTensorOf(lane, view.sourceId, &source) && oneDnnPrefixBoxOf(value.get_dims(), source.get_dims()) &&
          oneDnnElementBytes(source.get_data_type()) == oneDnnElementBytes(dtype))
        return oneDnnRegisterView(lane, source, dtype, value.get_dims(), oneDnnStridesOf(value));
      break;
    }
  }
  const OdValue root = oneDnnViewRoot(lane, value);
  if (!oneDnnProducedInSlot(lane, root) && root.get_data_type() == dtype) return root;
  return oneDnnRegisterView(lane, root, dtype, root.get_dims(), oneDnnStridesOf(root));
}

// ADR-0141 storage views across scratch: a whole-space scratch value is the OdValue a part wrote, reinterpreted at the
// oneDNN element `to` is held at -- the same bytes, element for element, as a storage view (oneDnnStorageView), never
// a numeric conversion (Dequantize/Quantize and TypeCast would map codes, not move them). A type with no oneDNN
// element (INT16, INT64, the wide unsigned integers), or one no op moves exactly through the ordinal's reshapes (s32,
// boolean: oneDnnWholeSpaceMovable), is a named limit: the slot is declined and runs elsewhere. A width change is never
// a retype (stagedScratchRetypeRejection refuses it before emission).
OdValue OneDnnExprLane::retypeScratch(const OdValue& value, DataType to) {
  const dg::logical_tensor::data_type target = oneDnnGraphDataType(to);
  if (target == value.get_data_type()) return value;
  if (target == dg::logical_tensor::data_type::undef)
    throw OneDnnNarrowFloatCopyLimit("oneDNN Graph has no logical_tensor element for " + DataTypeUtils::asString(to) +
                                     ", so a scratch value has no storage view at it");
  if (!oneDnnWholeSpaceMovable(target) || !oneDnnWholeSpaceMovable(value.get_data_type()))
    throw OneDnnNarrowFloatCopyLimit(
        "oneDNN Graph moves no " + DataTypeUtils::asString(to) +
        " scratch value, or the value it retypes, exactly through a whole-space ordinal's reshapes (StaticReshape and "
        "Reorder hold f32/bf16/f16, Dequantize/Quantize move s8/u8, an FP8 code or a boolean moves as its u8 byte)");
  if (oneDnnElementBytes(target) != oneDnnElementBytes(value.get_data_type()))
    throw OneDnnNarrowFloatCopyLimit("oneDNN Graph holds this scratch value at an element of another width than " +
                                     DataTypeUtils::asString(to) + ", so a storage view cannot retype it");
  return oneDnnStorageView(*this, value, target);
}

// Emits Maximum/Minimum(first, second) for the central ordered pick `native`
// stated in this emitted operand order, and records the op so admission and
// the backend can prove the binding through FusionHazards.h
// (OneDnnKernelExprOrderedOp).
//
// The anchored form (operands in their emitted slots) returns native's operand by construction of every caller. The
// fused form is the library's post-op: an op producing `second` inside the Maximum's partition becomes the
// accumulator and binds slot 0. Where oneDnnOrderedPickRejection says that binding returns a different operand than
// native on a NaN or a tie, `second` is read through a view (oneDnnMaterialized): a partition input, which no producer
// fuses into, so only the anchored form can be built. A constant `second` is never an accumulator.
// A `second` produced inside the slot (or a view) may also be read directly by another statement: sdExp's clamp
// emits Maximum(-88, x) beside the compare x > 88, which reads x itself. The boundary rules forbid a direct reader of
// a value read through a view (oneDnnCheckBoundaryUnits), and a view of a view binds no storage, so the pick reads a
// view of its own exact copy, which nothing else reads (as oneDnnWordHalves does). A slot input needs none.
OdValue emitOrderedSelect(OneDnnExprLane& lane, dg::op::kind kind, const OdValue& first, const OdValue& second,
                          const kernelspec::OrderedPick& native, const char* name) {
  std::unordered_map<size_t, float> constantValues;
  for (const auto& constant : *lane.constants) constantValues[constant.lt.get_id()] = constant.data;
  OdValue secondRead = second;
  if (constantValues.count(second.get_id()) == 0) {
    const OneDnnKernelExprOrderedOp fused{0, first.get_id(), second.get_id(), native};
    if (!oneDnnOrderedPickRejection(fused, /*secondIsAccumulator=*/true, constantValues).empty()) {
      OdValue source = second;
      if (oneDnnViewReadNeedsCopy(lane, second)) {
        std::string reason;
        source = materializeOutput(lane, second, second.get_dims(), /*borrowed=*/true, reason);
        if (!reason.empty()) throw OneDnnNarrowFloatCopyLimit(reason);
      }
      secondRead = oneDnnMaterialized(lane, source);
    }
  }
  OdValue out = freshShaped(lane, lane.compute, broadcastDims(first.get_dims(), secondRead.get_dims()));
  const size_t opId = appendOp(lane, kind, {first, secondRead}, {out}, name, /*broadcast=*/true);
  lane.orderedOps->push_back({opId, first.get_id(), secondRead.get_id(), native});
  return out;
}

// Mints a fresh scalar dg::logical_tensor carrying `property_type::constant`
// for a literal value this lane's KernelExpr body needs but does not get
// from its own tensor inputs. No id is reused across requests within one
// slot (even for a repeated value like TRUNC/FLOOR/CEIL's shared 1.0): a
// fresh id per request is the simplest correct scheme, drawn from the same
// counter freshLike/appendOp use, and a single generated slot never needs
// more than a handful. `dims` is empty (a true 0-d scalar, matching
// OneDnnGraphBackend.cpp's own `makeLT` rank-0 precedent), which broadcasts
// against any shape under numpy auto_broadcast the same way every EMITted
// binary/comparison/Select op already relies on. The caller
// (emitOneDnnDispatch) copies every entry this lane records here out
// to its own `constants&` parameter; OneDnnGraphBackend.cpp registers the
// logical tensor into the partition's `logicalTensors` map exactly like any
// other boundary tensor and owns a host buffer for `data`, freed with the
// compiled segment (see CompiledSegment::constantBuffers in
// OneDnnGraphBackend.h) - oneDNN Graph has no Constant/Fill op::kind, so the
// data is bound through the partition's input tensor list, not through
// graph structure.
// The DataType a lane constant's logical tensor holds. The lane mints constants only at its floating compute types
// (f32, and bf16 / f16 where oneDnnIsaComputes admits them); any other dtype has no literal binding.
DataType oneDnnConstantType(dg::logical_tensor::data_type dtype) {
  switch (dtype) {
    case dg::logical_tensor::data_type::f32:
      return DataType::FLOAT32;
    case dg::logical_tensor::data_type::bf16:
      return DataType::BFLOAT16;
    case dg::logical_tensor::data_type::f16:
      return DataType::HALF;
    default:
      break;
  }
  THROW_EXCEPTION("OneDnnGraphKernelExprLane: a constant at a non-floating logical tensor dtype has no literal binding");
  return DataType::UNKNOWN;
}

// The bytes OneDnnGraphBackend binds for one constant: OneDnnKernelExprConstant::data is bound as raw storage at the
// logical tensor's dtype (CompiledSegment::constantBuffers, boundStorage), so it carries the held value's own
// encoding at that dtype. An f32 constant is the float itself. A bf16 / f16 constant is its 2-byte word in the slot's
// first two bytes with the rest zero; that slot is a zero or a subnormal float, never a NaN, so every copy of it keeps
// its bits. `constant.data` is already on the dtype's grid (requestConstant), so the narrowing here is exact; a value
// that does not survive it is a lane bug and throws.
float oneDnnConstantSlot(const OneDnnExprConstant& constant) {
  static_assert(sizeof(bfloat16) == 2 && sizeof(float16) == 2, "a 16-bit constant word is two bytes");
  float slot = 0.0f;
  switch (oneDnnConstantType(constant.lt.get_data_type())) {
    case DataType::FLOAT32:
      return constant.data;
    case DataType::BFLOAT16: {
      const bfloat16 word(constant.data);
      if (!std::isnan(constant.data) && static_cast<float>(word) != constant.data)
        THROW_EXCEPTION("OneDnnGraphKernelExprLane: a bf16 constant was not rounded to bf16 before binding");
      std::memcpy(&slot, &word, sizeof(word));
      return slot;
    }
    case DataType::HALF: {
      const float16 word(constant.data);
      if (!std::isnan(constant.data) && static_cast<float>(word) != constant.data)
        THROW_EXCEPTION("OneDnnGraphKernelExprLane: an f16 constant was not rounded to f16 before binding");
      std::memcpy(&slot, &word, sizeof(word));
      return slot;
    }
    default:
      break;
  }
  THROW_EXCEPTION("OneDnnGraphKernelExprLane: a constant at a non-floating logical tensor dtype has no literal binding");
  return slot;
}

OdValue requestConstant(OneDnnExprLane& lane, double value) {
  const size_t id = (*lane.nextTensorId)++;
  OdValue lt(id, lane.compute, std::vector<int64_t>{}, dg::logical_tensor::layout_type::strided,
             dg::logical_tensor::property_type::constant);
  // The value the literal holds at the tensor's dtype, rounded once from the double the way native rounds its T
  // scalar, static_cast<T>(double) (bfloat16.h / float16.h's double constructors, through the float rounded to odd):
  // kernelspec::roundToStorage, the authority the central binder rounds every scalar with. At f32 it is
  // static_cast<float>(value), unchanged. Every reader of `data` (emitOrderedSelect's constant facts) sees the value
  // the vendor reads; oneDnnConstantSlot encodes it for binding.
  const double held = kernelspec::roundToStorage(value, oneDnnConstantType(lt.get_data_type()));
  lane.constants->push_back({lt, static_cast<float>(held)});
  return lt;
}

// A literal the walk resolved (ExprLiteral): this lane's integerWidth() is
// 0 (compute is a floating dg::logical_tensor::data_type), so a
// CONST_F/SCALAR_PARAM literal that reaches here has literal.integral == false.
// The one way literal.integral could still be true -- a position carrier
// (ADR-0154, always INT64 regardless of the row's own compute) -- never
// reaches this lane's CONST_F/SCALAR_PARAM statements: REDUCE_POSITION is
// rejected by this lane's vendor op list (oneDnnExprTable below) and every
// comparison it lists reads FLOAT32 / BFLOAT16 / HALF words or a boolean's
// 0 / 1 alone (admitOneDnnCompare), so no graph this lane emits
// contains the position-carrier pairing that would produce one.
// `literal.value` is therefore always the literal's real host-double value,
// fed to requestConstant.
OdValue literalValue(OneDnnExprLane& lane, const kernelspec::ExprLiteral& literal) {
  if (literal.integral)
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: an integral literal reached this FLOAT32-only lane");
  return requestConstant(lane, literal.value);
}

OdValue emitUnary(OneDnnExprLane& lane, const OdArgs& args, dg::op::kind kind, const char* name) {
  const OdValue& x = *args.a;
  OdValue out = freshLike(lane, x, resultDtype(lane, args.booleanResult));
  appendOp(lane, kind, {x}, {out}, name, /*broadcast=*/false);
  return out;
}

static bool oneDnnIsPerOcBroadcast(const dg::logical_tensor::dims& operand, const dg::logical_tensor::dims& out) {
  if (out.size() < 2 || operand.size() > out.size()) return false;
  const size_t pad = out.size() - operand.size();
  bool hasAxis1 = false;
  for (size_t d = 0; d < out.size(); ++d) {
    const int64_t ext = d < pad ? 1 : operand[d - pad];
    if (d == 1) {
      if (ext <= 1 || ext != out[1]) return false;
      hasAxis1 = true;
    } else if (ext != 1) {
      return false;
    }
  }
  return hasAxis1;
}

static bool oneDnnIsNonScalarBroadcast(const dg::logical_tensor::dims& operand, const dg::logical_tensor::dims& out) {
  if (operand == out) return false;
  int64_t elements = 1;
  for (int64_t d : operand) elements *= d;
  if (elements <= 1) return false;
  // oneDNN 3.8.1 jit_uni_binary_kernel.cpp:71-76 already disables flat SIMD collapse whenever
  // postops_per_oc_broadcast_exists is true, and MatMul fuses 1D/per-OC [N] bias natively.
  return !oneDnnIsPerOcBroadcast(operand, out);
}

OdValue emitBinary(OneDnnExprLane& lane, const OdArgs& args, dg::op::kind kind, const char* name) {
  OdValue a = *args.a;
  OdValue b = *args.b;
  const dg::logical_tensor::dims outDims = broadcastDims(a.get_dims(), b.get_dims());
  // oneDNN 3.8.1 jit_uni_binary_kernel collapses a bcast_type::none anchor into a flat SIMD loop
  // (simd_w_ = 8/16, jit_uni_binary_kernel.cpp:71-76 checks only postops_per_oc_broadcast_exists) even when
  // a fused binary post-op carries a non-scalar per-axis broadcast (e.g. per_w [1, 1, 4] on [1, 3, 4]). The
  // post-op's vector load then reads past the end of the broadcast operand whenever the inner width is not a
  // multiple of simd_w_. Reading the full-shape operand through a partition-boundary view (oneDnnMaterialized)
  // prevents an upstream anchor from absorbing this broadcasting binary op as a post-op while keeping scalar
  // broadcasts fused.
  const auto isolateFullOperand = [&](OdValue& operand) {
    OdValue source = operand;
    if (oneDnnViewReadNeedsCopy(lane, operand)) {
      std::string reason;
      source = materializeOutput(lane, operand, operand.get_dims(), /*borrowed=*/true, reason);
      if (!reason.empty()) throw OneDnnNarrowFloatCopyLimit(reason);
    }
    operand = oneDnnMaterialized(lane, source);
  };
  if (oneDnnIsNonScalarBroadcast(b.get_dims(), outDims) && a.get_dims() == outDims) {
    isolateFullOperand(a);
  } else if (oneDnnIsNonScalarBroadcast(a.get_dims(), outDims) && b.get_dims() == outDims) {
    isolateFullOperand(b);
  }
  OdValue out = freshShaped(lane, resultDtype(lane, args.booleanResult), outDims);
  appendOp(lane, kind, {a, b}, {out}, name, /*broadcast=*/true);
  return out;
}

OdValue kexprInput(OneDnnExprLane& lane, const OdArgs& args) {
  return lane.inputs[static_cast<size_t>(args.node.index)];
}

OdValue kexprAdd(OneDnnExprLane& lane, const OdArgs& args) { return emitBinary(lane, args, dg::op::kind::Add, "kexpr_add"); }
OdValue kexprSub(OneDnnExprLane& lane, const OdArgs& args) {
  return emitBinary(lane, args, dg::op::kind::Subtract, "kexpr_sub");
}
OdValue kexprMul(OneDnnExprLane& lane, const OdArgs& args) {
  return emitBinary(lane, args, dg::op::kind::Multiply, "kexpr_mul");
}
OdValue kexprDiv(OneDnnExprLane& lane, const OdArgs& args) {
  return emitBinary(lane, args, dg::op::kind::Divide, "kexpr_div");
}
// ExprLaneTable::mapIdiom statements (IdiomStatement = Value(Lane&, const
// Value&, const Value&), KernelExprEmitter.h) for the Maximum/Minimum idiom,
// which is also every ExprOp::MIN/MAX node once composeMinTernary/
// composeMaxTernary expand it: they take the idiom's x/y operands
// directly rather than unpacking an OdArgs, since checkComposedExprLane/
// emitExpr fold the idiom's CMP child before any statement runs and call
// this with just the two surviving operands. Same native op::kind, same
// FLOAT32 compute dtype as every other statement in this table -- see the
// oneDnnExprTable() comment above the
// .mapIdiom(SelectCompareIdiom::MAX, kexprMaxIdiom)/
// .mapIdiom(SelectCompareIdiom::MIN, kexprMinIdiom) registrations for the
// probe evidence that makes this exact.
OdValue kexprMaxIdiom(OneDnnExprLane& lane, const OdValue& x, const OdValue& y) {
  return emitOrderedSelect(lane, dg::op::kind::Maximum, x, y,
                           kernelspec::selectIdiomOrderedPick(kernelspec::SelectCompareIdiom::MAX), "kexpr_max_idiom");
}
OdValue kexprMinIdiom(OneDnnExprLane& lane, const OdValue& x, const OdValue& y) {
  return emitOrderedSelect(lane, dg::op::kind::Minimum, x, y,
                           kernelspec::selectIdiomOrderedPick(kernelspec::SelectCompareIdiom::MIN), "kexpr_min_idiom");
}
// ExprOp::MAX / ExprOp::MIN are native's sd_max / sd_min ternaries (`a > b ? a : b`, `a < b ? a : b`) -- the very
// select-over-compare shape the idioms above fold to the vendor Maximum / Minimum. The node form takes its two
// operands in that same (a, b) order, so it is the idiom call itself, with the same ordered-pick bookkeeping.
OdValue kexprMaxOp(OneDnnExprLane& lane, const OdArgs& args) { return kexprMaxIdiom(lane, *args.a, *args.b); }
OdValue kexprMinOp(OneDnnExprLane& lane, const OdArgs& args) { return kexprMinIdiom(lane, *args.a, *args.b); }

// ExprLaneTable::mapIdiom statement for SelectCompareIdiom::MAX_SWAPPED
// (reluEquation's select(x<threshold,threshold,x), see
// classifySelectCompareIdiom in KernelExpr.cpp): classifySelectCompareIdiom
// binds xIndex to the data operand (cond.a) and yIndex to the threshold
// operand (cond.b), so `x` here is the data value and `y` the threshold,
// the same parameter convention kexprMaxIdiom/kexprMinIdiom above use. The
// operand order this emits -- threshold (`y`) first, data (`x`) second --
// is the one kOneDnnOrderedPick makes exact: native's select(x<t, t, x)
// returns x on a NaN in either operand and on a tie, and the vendor returns
// its second slot there. It is intentionally swapped relative to the (x, y)
// parameter order, unlike kexprMaxIdiom/kexprMinIdiom, whose a>b/a<b shape
// already puts the operand native returns there second. Registered in
// oneDnnExprTable() below wherever that contract is a slot rule
// (kOneDnnPickOrdered); never call this directly otherwise. oneDNN Graph's own ReLU and Clamp(min=0) ops are not
// substitutes: standalone and fused they turn NaN and -0 into +0
// (measured against libdnnl.a), where native RELU keeps both.
// Select(GreaterEqual(x, t), x, t) is exact (oneDNN's GreaterEqual is
// NOT(Less), native's own `!(x < t)`), but GreaterEqual and Select never fuse
// onto a MatMul or Add anchor -- three partitions where Maximum takes one
// (measured against libdnnl.a). So the backend keeps a Maximum's data
// operand a partition input of its graph (the island split on
// oneDnnOrderedOperandRejection's inputs) instead of letting it fuse as the
// post-op accumulator.
// The central MAX_SWAPPED rule is stated in (x, y) order; the op is emitted
// as (y, x), so the recorded rule is that rule with its positions exchanged.
OdValue kexprReluIdiom(OneDnnExprLane& lane, const OdValue& x, const OdValue& y) {
  return emitOrderedSelect(
      lane, dg::op::kind::Maximum, y, x,
      swappedPick(kernelspec::selectIdiomOrderedPick(kernelspec::SelectCompareIdiom::MAX_SWAPPED)),
      "kexpr_relu_idiom");
}

// The vendor's element-wise ops over one tensor (ADR-0184 decision 1): each primitive translates to the ONE
// dnnl::graph op that implements it, named beside the primitive in oneDnnExprTable(). One template over the op
// kind, so no statement restates what its primitive computes.
//   Abs, Sqrt, Round  exact: the library clears the sign bit / takes the IEEE correctly rounded root / rounds to
//                     nearest with ties to even, as native does.
//   Exp, Log, Tanh    the library evaluates each with its own vectorized polynomial, never a libm call
//                     (the file header states the measured gap; it is a tolerance, not a decline).
const char* oneDnnUnaryLabel(dg::op::kind kind) {
  switch (kind) {
    case dg::op::kind::Abs: return "ks_vendor_abs";
    case dg::op::kind::Sqrt: return "ks_vendor_sqrt";
    case dg::op::kind::Exp: return "ks_vendor_exp";
    case dg::op::kind::Log: return "ks_vendor_log";
    case dg::op::kind::Tanh: return "ks_vendor_tanh";
    case dg::op::kind::Round: return "ks_vendor_round";
    default: break;
  }
  THROW_EXCEPTION("OneDnnGraphKernelExprLane: no label for this unary vendor op");
  return "";
}

template <dg::op::kind Kind>
OdValue kexprVendorUnary(OneDnnExprLane& lane, const OdArgs& args) {
  return emitUnary(lane, args, Kind, oneDnnUnaryLabel(Kind));
}

// The condition an expression Select reads at its output rank. One comparison node may condition several Selects of
// different ranks: guardedDivideEquation's zero test (KernelSpecOpTable.cpp) conditions both the divisor guard
// select(zero, 1, y), at y's rank, and the result select over x / y, at x's. A Select at the condition's own rank reads
// it directly, and a view of a value an op also reads directly breaks the boundary rule (oneDnnCheckBoundaryUnits:
// the direct reader may fuse with the producer and leave the viewed bytes unwritten). So a condition produced in the
// slot is raised to a higher rank by ops, never by a view: Select(cond, 1, 0), a StaticReshape to the padded dims, and
// GreaterEqual(., 0.5). Every step is exact: the reshape moves only 0.0 and 1.0 (no signed zero, denormal or NaN for a
// copy form to change) and the comparison reads no NaN. A condition no op
// of the slot produces (a BOOL slot input) has no direct-reader hazard and keeps its view (oneDnnSelectCondition).
static OdValue oneDnnExprSelectCondition(OneDnnExprLane& lane, const OdValue& condition, size_t rank) {
  const dg::logical_tensor::dims dims = condition.get_dims();
  if (dims.size() >= rank || !oneDnnProducedInSlot(lane, condition))
    return oneDnnSelectCondition(lane, condition, rank);
  dg::logical_tensor::dims padded(rank - dims.size(), 1);
  padded.insert(padded.end(), dims.begin(), dims.end());
  OdValue truth = freshShaped(lane, lane.compute, dims);
  const OdValue one = requestConstant(lane, 1.0);
  const OdValue zero =
      oneDnnSelectElseAtCondition(lane, condition, one, requestConstant(lane, 0.0), "a condition's rank-raising Select");
  appendOp(lane, dg::op::kind::Select, {condition, one, zero}, {truth}, "kexpr_select", /*broadcast=*/true);
  OdValue raisedTruth = freshShaped(lane, lane.compute, padded);
  appendOp(lane, dg::op::kind::StaticReshape, {truth}, {raisedTruth}, "kexpr_select_condition_rank",
           /*broadcast=*/false);
  lane.emittedOps->back().set_attr(dg::op::attr::shape, std::vector<int64_t>(padded.begin(), padded.end()));
  lane.emittedOps->back().set_attr(dg::op::attr::special_zero, false);
  OdValue raised = freshShaped(lane, dg::logical_tensor::data_type::boolean, padded);
  appendOp(lane, dg::op::kind::GreaterEqual, {raisedTruth, requestConstant(lane, 0.5)}, {raised},
           "kexpr_select_condition_rank", /*broadcast=*/true);
  return raised;
}

// select(cond, then, else): oneDNN Graph's Select takes (cond, then, else)
// in that order, matching the KernelSpec body convention
// select(truthy(cond), left, right) directly (frameworkInputOrder
// {0,1,2}, no reordering needed). The condition is a genuine BOOL-storage leaf
// or a comparison's boolean (oneDnnExactCompare, select's own truthy() among
// them: CMP_NE against 0), IEEE's on every operand pair, so the Select needs no
// branch exchange and no NaN completion. AND / OR / NOT are rejected on this
// lane (see the reasons above oneDnnExprTable).
OdValue kexprSelect(OneDnnExprLane& lane, const OdArgs& args) {
  const OdValue& cond = *args.a;
  OdValue thenValue = *args.b;
  OdValue elseValue = *args.c;
  // The condition broadcasts one way into then/else's shape
  // (infer_select_output_shape), so it never widens the output. A condition
  // larger than both branches (sign's inner select over two scalar constants,
  // a derivative's 0/1 branches) widens the branches instead: each is repeated
  // into the joint shape by the copy forms oneDnnCopyFacts measured bit-exact
  // on this build (materializeOutput), a move of its own values.
  {
    const dg::logical_tensor::dims branches = broadcastDims(thenValue.get_dims(), elseValue.get_dims());
    const dg::logical_tensor::dims joint = broadcastDims(cond.get_dims(), branches);
    if (joint != branches) {
      std::string reason;
      thenValue = materializeOutput(lane, thenValue, joint, /*borrowed=*/false, reason);
      if (reason.empty()) elseValue = materializeOutput(lane, elseValue, joint, /*borrowed=*/false, reason);
      if (!reason.empty())
        THROW_EXCEPTION(("OneDnnGraphKernelExprLane: Select widens its branches to its condition's shape: " + reason)
                            .c_str());
    }
  }
  const dg::logical_tensor::dims outDims = broadcastDims(thenValue.get_dims(), elseValue.get_dims());
  const dg::logical_tensor::dims& condDims = cond.get_dims();
  bool conditionFits = condDims.size() <= outDims.size();
  for (size_t i = 0; conditionFits && i < condDims.size(); ++i) {
    const int64_t have = condDims[condDims.size() - 1 - i];
    const int64_t room = outDims[outDims.size() - 1 - i];
    conditionFits = have == 1 || have == room;
  }
  // The branches were widened to the condition's shape above, so this holds; it guards the library's own shape check.
  if (!conditionFits)
    THROW_EXCEPTION(
        "OneDnnGraphKernelExprLane: oneDNN Graph's Select broadcasts its condition one way into the shape of its two "
        "branches (infer_select_output_shape), so a condition larger than both branches has no Select");
  OdValue out = freshShaped(lane, lane.compute, outDims);
  appendOp(lane, dg::op::kind::Select, {oneDnnExprSelectCondition(lane, cond, outDims.size()), thenValue, elseValue},
           {out}, "kexpr_select", /*broadcast=*/true);
  return out;
}

OdValue kexprConstF(OneDnnExprLane& lane, const OdArgs& args) {
  return literalValue(lane, args.resolvedLiteral());
}

OdValue kexprScalarParam(OneDnnExprLane& lane, const OdArgs& args) {
  return literalValue(lane, args.resolvedLiteral());
}

// The measured conversion facts of oneDNN Graph's TypeCast between FLOAT32 and a 16-bit float (bf16 or f16) on this
// build, both directions, per bit class: compiled and executed once per process against the libdnnl.a this process
// links, never assumed. A class is exact only when every probed word converts to native's answer:
//   * NARROW is IEEE 754 round to nearest even (bfloat16's operator=, cpu_float2ihalf). It runs over a grid of every
//     f32 exponent times the mantissas that sit on, beside and between the bf16/f16 rounding boundaries, both signs
//     (oneDnnNarrowProbeWords).
//   * WIDEN is bfloat16's operator float (the word shifted into the high half) and cpu_ihalf2float (exact). It runs
//     over all 65536 words.
//   * The NaN class asks only that every NaN converts to a NaN (NaN propagation): a NaN result's payload and sign are
//     no lane's contract (ADR-0154, 2026-11-28 Rule 1), so its bits are never compared. Every other class, the sign of
//     a zero included, is compared bit for bit.
// Every inexact class is recorded (one DSP_DIAG BACKEND line names each, with its first failing word), never only
// the first. The exact forms (oneDnnConvertPlan, below the copy facts) patch exactly the classes measured inexact,
// so a build whose TypeCast is exact emits the bare TypeCast and pays nothing. Fail-closed: a cast that cannot be
// compiled, or throws, is not run (runs == false).
enum class OneDnnConvertClass : int { ZERO = 0, SUBNORMAL, NAN_VALUE, ROUNDING, OVERFLOW_INF, ORDINARY, COUNT };
constexpr int kOneDnnConvertClasses = static_cast<int>(OneDnnConvertClass::COUNT);

const char* oneDnnConvertClassName(int convertClass) {
  switch (static_cast<OneDnnConvertClass>(convertClass)) {
    case OneDnnConvertClass::ZERO: return "signed zero";
    case OneDnnConvertClass::SUBNORMAL: return "below the smallest normal";
    case OneDnnConvertClass::NAN_VALUE: return "NaN";
    case OneDnnConvertClass::ROUNDING: return "normal result (ties, halfway, max finite)";
    case OneDnnConvertClass::OVERFLOW_INF: return "overflow and infinity";
    case OneDnnConvertClass::ORDINARY: return "normal value";
    default: return "?";
  }
}

struct OneDnnConvertFacts {
  bool runs = false;  // both TypeCasts compile and execute on this build
  bool narrowExact[kOneDnnConvertClasses] = {};
  bool widenExact[kOneDnnConvertClasses] = {};
  // f32 Multiply reads a subnormal operand and produces a subnormal product exactly (no flush-to-zero or
  // denormals-are-zero in the library's binary kernels); the exact forms scale subnormals by powers of two.
  bool multiplyKeepsSubnormals = false;
  std::string detail;  // every class's verdict, with the first failing word of each inexact class

  bool narrowExactly(OneDnnConvertClass c) const { return narrowExact[static_cast<int>(c)]; }
  bool widenExactly(OneDnnConvertClass c) const { return widenExact[static_cast<int>(c)]; }
};

// value >> shift, rounded to nearest with ties to even (value < 2^24).
uint32_t oneDnnRneShift(uint32_t value, int shift) {
  if (shift <= 0) return value;
  if (shift >= 32) return 0;  // value < 2^24 <= 2^(shift - 1): below half of one unit
  const uint32_t kept = value >> shift;
  const uint32_t rest = value & ((1u << shift) - 1u);
  const uint32_t half = 1u << (shift - 1);
  return kept + ((rest > half || (rest == half && (kept & 1u) != 0u)) ? 1u : 0u);
}

// Whether a bf16 / f16 word is a NaN: an all-ones exponent field and a nonzero mantissa.
bool oneDnnSixteenBitIsNan(uint16_t word, bool bf16) {
  return (word & 0x7FFFu) > (bf16 ? 0x7F80u : 0x7C00u);
}

// Whether a FLOAT32 word is a NaN.
bool oneDnnF32WordIsNan(uint32_t bits) { return (bits & 0x7FFFFFFFu) > 0x7F800000u; }

// Native's FLOAT32 -> bf16/f16 of a word that is not a NaN: IEEE 754 round to nearest even (a carry runs into the
// exponent, up to infinity). A NaN is checked by NaN-ness alone (oneDnnConvertFacts).
uint16_t oneDnnReferenceNarrow(uint32_t bits, bool bf16) {
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const uint32_t magnitude = bits & 0x7FFFFFFFu;
  if (bf16) {
    if (magnitude == 0x7F800000u) return static_cast<uint16_t>(sign | 0x7F80u);
    return static_cast<uint16_t>(sign | oneDnnRneShift(magnitude, 16));
  }
  if (magnitude == 0x7F800000u) return static_cast<uint16_t>(sign | 0x7C00u);
  if (magnitude == 0u) return sign;
  const uint32_t exponent = magnitude >> 23;
  const uint32_t significand = (magnitude & 0x7FFFFFu) | (exponent != 0u ? 0x800000u : 0u);
  // The value is significand * 2^(unbiased - 23).
  const int32_t unbiased = (exponent != 0u ? static_cast<int32_t>(exponent) : 1) - 127;
  if (unbiased < -14) {
    // Below the f16 normal range: a count of 2^-24 units, significand * 2^(unbiased + 1); 0x400 is the smallest normal.
    return static_cast<uint16_t>(sign | oneDnnRneShift(significand, -(unbiased + 1)));
  }
  uint32_t mantissa = oneDnnRneShift(significand, 13);  // 11 significant bits, or 0x800 after a carry
  int32_t biased = unbiased + 15;
  if (mantissa == 0x800u) {
    mantissa = 0x400u;
    ++biased;
  }
  if (biased >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(biased) << 10) | (mantissa & 0x3FFu));
}

// Native's bf16/f16 -> FLOAT32 of a word that is not a NaN: bfloat16's operator float shifts the word into the high
// half (every bit kept); cpu_ihalf2float is exact. A NaN is checked by NaN-ness alone (oneDnnConvertFacts).
uint32_t oneDnnReferenceWiden(uint16_t word, bool bf16) {
  if (bf16) return static_cast<uint32_t>(word) << 16;
  const uint32_t sign = static_cast<uint32_t>(word & 0x8000u) << 16;
  const uint32_t exponent = (word >> 10) & 0x1Fu;
  uint32_t mantissa = word & 0x3FFu;
  if (exponent == 0x1Fu) return sign | 0x7F800000u;  // the signed infinity (never asked for a NaN word)
  if (exponent != 0u) return sign | ((exponent + 112u) << 23) | (mantissa << 13);
  if (mantissa == 0u) return sign;
  // A subnormal half, mantissa * 2^-24: a normal f32 once the leading bit moves into the implicit position.
  uint32_t biased = 113u;  // the f32 biased exponent of 2^-14
  while ((mantissa & 0x400u) == 0u) {
    mantissa <<= 1;
    --biased;
  }
  return sign | (biased << 23) | ((mantissa & 0x3FFu) << 13);
}

// The class of a NARROW input (its f32 bits) by the result it must give.
int oneDnnNarrowClass(uint32_t bits, bool bf16) {
  const uint32_t magnitude = bits & 0x7FFFFFFFu;
  if (magnitude > 0x7F800000u) return static_cast<int>(OneDnnConvertClass::NAN_VALUE);
  if (magnitude == 0x7F800000u) return static_cast<int>(OneDnnConvertClass::OVERFLOW_INF);
  if (magnitude == 0u) return static_cast<int>(OneDnnConvertClass::ZERO);
  // Below the target's smallest normal (2^-126 for bf16, 2^-14 for f16): a subnormal or zero result.
  if (magnitude < (bf16 ? 0x00800000u : 0x38800000u)) return static_cast<int>(OneDnnConvertClass::SUBNORMAL);
  // At or past the halfway point above the target's largest finite value: rounds into infinity.
  if (magnitude >= (bf16 ? 0x7F7F8000u : 0x477FF000u)) return static_cast<int>(OneDnnConvertClass::OVERFLOW_INF);
  return static_cast<int>(OneDnnConvertClass::ROUNDING);
}

// The class of a WIDEN input word.
int oneDnnWidenClass(uint16_t word, bool bf16) {
  const uint32_t magnitude = word & 0x7FFFu;
  const uint32_t infinity = bf16 ? 0x7F80u : 0x7C00u;
  if (magnitude > infinity) return static_cast<int>(OneDnnConvertClass::NAN_VALUE);
  if (magnitude == infinity) return static_cast<int>(OneDnnConvertClass::OVERFLOW_INF);
  if (magnitude == 0u) return static_cast<int>(OneDnnConvertClass::ZERO);
  if (magnitude < (bf16 ? 0x0080u : 0x0400u)) return static_cast<int>(OneDnnConvertClass::SUBNORMAL);
  return static_cast<int>(OneDnnConvertClass::ORDINARY);
}

// Every f32 exponent field, both signs, times the mantissas that sit on, beside and between the rounding boundaries
// of both narrow widths: bf16 drops the low 16 mantissa bits (tie 0x8000), f16 the low 13 (tie 0x1000), and the
// subnormal ranges drop more. Exponent 0xFF gives infinity and NaNs of several payloads.
std::vector<uint32_t> oneDnnNarrowProbeWords() {
  static const uint32_t kMantissas[] = {0x000000u, 0x000001u, 0x000FFFu, 0x001000u, 0x001001u, 0x002000u, 0x003000u,
                                        0x007FFFu, 0x008000u, 0x008001u, 0x010000u, 0x018000u, 0x012345u, 0x3FFFFFu,
                                        0x400000u, 0x7F8000u, 0x7FC000u, 0x7FE000u, 0x7FF000u, 0x7FFFFFu};
  std::vector<uint32_t> words;
  words.reserve(2u * 256u * (sizeof(kMantissas) / sizeof(kMantissas[0])));
  for (uint32_t sign = 0; sign < 2u; ++sign)
    for (uint32_t exponent = 0; exponent < 256u; ++exponent)
      for (uint32_t mantissa : kMantissas) words.push_back((sign << 31) | (exponent << 23) | mantissa);
  return words;
}

// Runs one TypeCast `from` -> `to` over `count` contiguous elements; false, with the reason in `error`, when this
// build has no supported partition for it or the vendor throws compiling or executing it.
bool oneDnnRunTypeCast(dg::logical_tensor::data_type from, dg::logical_tensor::data_type to, void* in, void* out,
                       int64_t count, size_t idBase, std::string& error) {
  try {
    const ErrorContextProbeGuard errorContextGuard;
    dg::graph probeGraph = kernelspec::oneDnnStrictGraph(dnnl::engine::kind::cpu);
    auto ltIn = dg::logical_tensor(idBase, from, std::vector<int64_t>{count}, dg::logical_tensor::layout_type::strided);
    auto ltOut = dg::logical_tensor(idBase + 1, to, std::vector<int64_t>{count}, dg::logical_tensor::layout_type::strided);
    dg::op cast(idBase + 2, dg::op::kind::TypeCast, "convert_facts_probe");
    cast.add_inputs({ltIn});
    cast.add_outputs({ltOut});
    probeGraph.add_op(cast);
    probeGraph.finalize();
    auto partitions = probeGraph.get_partitions();
    if (partitions.size() != 1 || !partitions[0].is_supported()) {
      error = "no supported partition";
      return false;
    }
    // The shared LaunchContext engine OneDnnGraphBackend executes on.
    dnnl::engine& engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
    auto compiled = partitions[0].compile({ltIn}, {ltOut}, engine);
    dnnl::stream& strm = onednnUtils::threadStream();
    dg::tensor inTensor(ltIn, engine, in);
    dg::tensor outTensor(ltOut, engine, out);
    compiled.execute(strm, {inTensor}, {outTensor});
    strm.wait();
    return true;
  } catch (const std::exception& e) {
    error = e.what();
    return false;
  }
}

// Whether f32 Multiply reads subnormal operands and produces subnormal products exactly on this build: each product
// below is a power-of-two scaling, so its exact bits are known without a host floating-point operation.
bool oneDnnMultiplyKeepsSubnormals(std::string& detail) {
  static std::once_flag flag;
  static bool exact = false;
  static std::string measured;
  std::call_once(flag, [&]() {
    struct Case {
      uint32_t a, b, product;
      const char* label;
    };
    static const Case kCases[] = {
        {0x00000200u, 0x60800000u, 0x1A800000u, "2^-140 * 2^66 (subnormal operand)"},
        {0x80000200u, 0x60800000u, 0x9A800000u, "-2^-140 * 2^66 (negative subnormal operand)"},
        {0x00000001u, 0x60800000u, 0x16000000u, "2^-149 * 2^66 (smallest subnormal operand)"},
        {0x1EC00000u, 0x1E800000u, 0x00030000u, "3*2^-67 * 2^-66 (subnormal product)"},
        {0x00800000u, 0x3A800000u, 0x00002000u, "2^-126 * 2^-10 (subnormal product)"},
    };
    const int64_t count = static_cast<int64_t>(sizeof(kCases) / sizeof(kCases[0]));
    try {
      const ErrorContextProbeGuard errorContextGuard;
      const std::vector<int64_t> dims{count};
      auto ltA = dg::logical_tensor(81040, dg::logical_tensor::data_type::f32, dims, dg::logical_tensor::layout_type::strided);
      auto ltB = dg::logical_tensor(81041, dg::logical_tensor::data_type::f32, dims, dg::logical_tensor::layout_type::strided);
      auto ltOut =
          dg::logical_tensor(81042, dg::logical_tensor::data_type::f32, dims, dg::logical_tensor::layout_type::strided);
      dg::op multiply(81043, dg::op::kind::Multiply, "multiply_subnormal_probe");
      multiply.add_inputs({ltA, ltB});
      multiply.add_outputs({ltOut});
      dg::graph probeGraph = kernelspec::oneDnnStrictGraph(dnnl::engine::kind::cpu);
      probeGraph.add_op(multiply);
      probeGraph.finalize();
      auto partitions = probeGraph.get_partitions();
      if (partitions.size() != 1 || !partitions[0].is_supported()) {
        measured = "Multiply has no supported partition";
        return;
      }
      dnnl::engine& engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
      auto compiled = partitions[0].compile({ltA, ltB}, {ltOut}, engine);
      dnnl::stream& strm = onednnUtils::threadStream();
      std::vector<uint32_t> a(static_cast<size_t>(count)), b(static_cast<size_t>(count)), out(static_cast<size_t>(count), 0u);
      for (int64_t i = 0; i < count; ++i) {
        a[static_cast<size_t>(i)] = kCases[i].a;
        b[static_cast<size_t>(i)] = kCases[i].b;
      }
      dg::tensor tensorA(ltA, engine, a.data());
      dg::tensor tensorB(ltB, engine, b.data());
      dg::tensor tensorOut(ltOut, engine, out.data());
      compiled.execute(strm, {tensorA, tensorB}, {tensorOut});
      strm.wait();
      exact = true;
      for (int64_t i = 0; i < count; ++i) {
        if (out[static_cast<size_t>(i)] == kCases[i].product) continue;
        char buf[192];
        snprintf(buf, sizeof(buf), "%s gave 0x%08x, exact is 0x%08x", kCases[i].label,
                 static_cast<unsigned>(out[static_cast<size_t>(i)]), static_cast<unsigned>(kCases[i].product));
        measured = buf;
        exact = false;
        break;
      }
      if (exact) measured = "Multiply keeps subnormal operands and products exactly";
    } catch (const std::exception& e) {
      measured = std::string("Multiply subnormal probe threw: ") + e.what();
      exact = false;
    }
    DSP_DIAG(BACKEND, "OneDnnGraphKernelExprLane: %s", measured.c_str());
  });
  detail = measured;
  return exact;
}

// The facts for `dtype` (bf16 or f16), measured once per process and never destroyed.
const OneDnnConvertFacts& oneDnnConvertFacts(dg::logical_tensor::data_type dtype) {
  static std::once_flag bf16Flag, f16Flag;
  static OneDnnConvertFacts* const bf16Facts = new OneDnnConvertFacts();
  static OneDnnConvertFacts* const f16Facts = new OneDnnConvertFacts();
  const bool isBf16 = dtype == dg::logical_tensor::data_type::bf16;
  if (!isBf16 && dtype != dg::logical_tensor::data_type::f16)
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: TypeCast conversion facts exist for bf16 and f16 only");
  OneDnnConvertFacts& facts = isBf16 ? *bf16Facts : *f16Facts;
  std::call_once(isBf16 ? bf16Flag : f16Flag, [&]() {
    const char* name = isBf16 ? "BFLOAT16" : "HALF";
    std::vector<uint32_t> narrowIn = oneDnnNarrowProbeWords();
    std::vector<uint16_t> narrowOut(narrowIn.size(), 0u);
    std::vector<uint16_t> widenIn(65536u);
    for (size_t i = 0; i < widenIn.size(); ++i) widenIn[i] = static_cast<uint16_t>(i);
    std::vector<uint32_t> widenOut(widenIn.size(), 0u);
    std::string narrowError, widenError;
    const bool narrowRan =
        oneDnnRunTypeCast(dg::logical_tensor::data_type::f32, dtype, narrowIn.data(), narrowOut.data(),
                          static_cast<int64_t>(narrowIn.size()), isBf16 ? 81000 : 81020, narrowError);
    const bool widenRan =
        oneDnnRunTypeCast(dtype, dg::logical_tensor::data_type::f32, widenIn.data(), widenOut.data(),
                          static_cast<int64_t>(widenIn.size()), isBf16 ? 81010 : 81030, widenError);
    facts.runs = narrowRan && widenRan;
    if (!facts.runs) {
      facts.detail = std::string("this build cannot run the TypeCast between FLOAT32 and ") + name + " (" +
                     (narrowRan ? "" : "narrow: " + narrowError) + (narrowRan || widenRan ? "" : "; ") +
                     (widenRan ? "" : "widen: " + widenError) + ")";
      DSP_DIAG(BACKEND, "OneDnnGraphKernelExprLane: %s", facts.detail.c_str());
      return;
    }
    std::string narrowFirst[kOneDnnConvertClasses], widenFirst[kOneDnnConvertClasses];
    for (int c = 0; c < kOneDnnConvertClasses; ++c) facts.narrowExact[c] = facts.widenExact[c] = true;
    const int nanClass = static_cast<int>(OneDnnConvertClass::NAN_VALUE);
    for (size_t i = 0; i < narrowIn.size(); ++i) {
      const int c = oneDnnNarrowClass(narrowIn[i], isBf16);
      // A NaN must stay a NaN; any other word must give native's bits.
      const bool nan = c == nanClass;
      const uint16_t expected = nan ? 0u : oneDnnReferenceNarrow(narrowIn[i], isBf16);
      if (nan ? oneDnnSixteenBitIsNan(narrowOut[i], isBf16) : narrowOut[i] == expected) continue;
      if (!facts.narrowExact[c]) continue;
      facts.narrowExact[c] = false;
      char buf[128];
      if (nan)
        snprintf(buf, sizeof(buf), "f32 NaN 0x%08x -> 0x%04x, not a NaN", static_cast<unsigned>(narrowIn[i]),
                 static_cast<unsigned>(narrowOut[i]));
      else
        snprintf(buf, sizeof(buf), "f32 0x%08x -> 0x%04x, native 0x%04x", static_cast<unsigned>(narrowIn[i]),
                 static_cast<unsigned>(narrowOut[i]), static_cast<unsigned>(expected));
      narrowFirst[c] = buf;
    }
    for (size_t i = 0; i < widenIn.size(); ++i) {
      const int c = oneDnnWidenClass(widenIn[i], isBf16);
      const bool nan = c == nanClass;
      const uint32_t expected = nan ? 0u : oneDnnReferenceWiden(widenIn[i], isBf16);
      if (nan ? oneDnnF32WordIsNan(widenOut[i]) : widenOut[i] == expected) continue;
      if (!facts.widenExact[c]) continue;
      facts.widenExact[c] = false;
      char buf[128];
      if (nan)
        snprintf(buf, sizeof(buf), "NaN 0x%04x -> f32 0x%08x, not a NaN", static_cast<unsigned>(widenIn[i]),
                 static_cast<unsigned>(widenOut[i]));
      else
        snprintf(buf, sizeof(buf), "0x%04x -> f32 0x%08x, native 0x%08x", static_cast<unsigned>(widenIn[i]),
                 static_cast<unsigned>(widenOut[i]), static_cast<unsigned>(expected));
      widenFirst[c] = buf;
    }
    std::string multiplyDetail;
    facts.multiplyKeepsSubnormals = oneDnnMultiplyKeepsSubnormals(multiplyDetail);
    std::string detail = std::string("TypeCast FLOAT32<->") + name + ":";
    for (int direction = 0; direction < 2; ++direction) {
      const bool* exact = direction == 0 ? facts.narrowExact : facts.widenExact;
      const std::string* first = direction == 0 ? narrowFirst : widenFirst;
      for (int c = 0; c < kOneDnnConvertClasses; ++c) {
        if (exact[c]) continue;
        const std::string line = std::string(direction == 0 ? " narrow " : " widen ") + oneDnnConvertClassName(c) +
                                 " inexact (" + first[c] + ");";
        detail += line;
        DSP_DIAG(BACKEND, "OneDnnGraphKernelExprLane: TypeCast %s%s", name, line.c_str());
      }
    }
    if (detail.back() == ':') detail += " exact in every class";
    facts.detail = detail + " " + multiplyDetail;
    DSP_DIAG(BACKEND, "OneDnnGraphKernelExprLane: %s", facts.detail.c_str());
  });
  return facts;
}

// True only when this build cannot run the TypeCast between FLOAT32 and `narrowDtype` (bf16 or f16) in either
// direction. Whether a conversion has an EXACT form is oneDnnConvertPlan's answer (below the copy facts).
bool oneDnnTypeCastNarrowUnavailable(dg::logical_tensor::data_type narrowDtype) {
  return !oneDnnConvertFacts(narrowDtype).runs;
}

// The measured facts behind both answers for `narrowDtype` (bf16 or f16).
std::string oneDnnTypeCastNarrowFailureReason(dg::logical_tensor::data_type narrowDtype) {
  return oneDnnConvertFacts(narrowDtype).detail;
}

// Which of oneDNN Graph's copy ops move a bf16/f16 tensor bit-for-bit on this
// build -- measured, never assumed. materializeOutput (below) copies a value
// into an output the partition must produce (a forwarded input: identity,
// identity_n, assign) and builds broadcast/rank-aligned outputs from
// StaticReshape and Concat repeats; each is only a copy if the op leaves every
// bit of every element alone. On oneDNN 3.8.1
// (OneDnnGraphNarrowFloatCopyParityTest) a same-dtype bf16/f16 Reorder returns
// -0.0 as +0.0 and flushes bf16 denormals (0x0001 -> 0x0000, 0x8001 -> 0x8000)
// while keeping NaN and +/-Inf, the signature of a pass through an f32
// x*1+0 with flush-to-zero rather than a byte copy. Each candidate form is
// compiled and executed once per dtype as a one-op partition over the
// width's own boundary bit patterns; a form is exact only when every output
// word equals its input word. Fail-closed: a form that cannot be compiled,
// throws, or changes one bit is not exact.
struct OneDnnCopyFormFacts {
  bool reorder = false;        // Reorder at the same shape
  bool staticReshape = false;  // StaticReshape to the same dims
  // StaticReshape over this dtype has a supported partition at all, exact or not: the vendor's dtype check holds
  // the type for a non-reorder op on this build (oneDnnNonReorderOpsHold).
  bool staticReshapeKernel = false;
  bool staticTranspose = false;  // StaticTranspose with the identity order
  bool concat = false;         // Concat of one operand (a repeat is a Concat of copies)
  std::string detail;          // what each form measured, for decline reasons
};

// One copy form measured over `bits`, words of the dtype's own width (uint16_t
// for bf16/f16, uint32_t for f32).
template <typename Word>
static void measureOneDnnCopyForm(dg::logical_tensor::data_type dtype, const char* name, dg::op::kind kind,
                                        size_t idBase, const std::vector<Word>& bits, bool& exact,
                                        std::string& detail, bool* supported = nullptr) {
  exact = false;
  if (supported != nullptr) *supported = false;
  try {
    const ErrorContextProbeGuard errorContextGuard;
    const int64_t count = static_cast<int64_t>(bits.size());
    dg::graph probeGraph = kernelspec::oneDnnStrictGraph(dnnl::engine::kind::cpu);
    auto ltIn = dg::logical_tensor(idBase, dtype, std::vector<int64_t>{count}, dg::logical_tensor::layout_type::strided);
    auto ltOut =
        dg::logical_tensor(idBase + 1, dtype, std::vector<int64_t>{count}, dg::logical_tensor::layout_type::strided);
    dg::op copy(idBase + 2, kind, std::string("narrow_copy_probe_") + name);
    copy.add_inputs({ltIn});
    copy.add_outputs({ltOut});
    if (kind == dg::op::kind::StaticReshape) {
      copy.set_attr(dg::op::attr::shape, std::vector<int64_t>{count});
      copy.set_attr(dg::op::attr::special_zero, false);
    } else if (kind == dg::op::kind::StaticTranspose) {
      copy.set_attr(dg::op::attr::order, std::vector<int64_t>{0});
    } else if (kind == dg::op::kind::Concat) {
      copy.set_attr(dg::op::attr::axis, static_cast<int64_t>(0));
    }
    probeGraph.add_op(copy);
    probeGraph.finalize();
    auto partitions = probeGraph.get_partitions();
    if (partitions.size() != 1 || !partitions[0].is_supported()) {
      detail += std::string(name) + ": no supported partition; ";
      return;
    }
    if (supported != nullptr) *supported = true;
    dnnl::engine& engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
    auto compiled = partitions[0].compile({ltIn}, {ltOut}, engine);
    dnnl::stream& strm = onednnUtils::threadStream();
    std::vector<Word> in(bits);
    std::vector<Word> out(bits.size(), static_cast<Word>(0x5A5A5A5Au));
    dg::tensor inTensor(ltIn, engine, in.data());
    dg::tensor outTensor(ltOut, engine, out.data());
    compiled.execute(strm, {inTensor}, {outTensor});
    strm.wait();
    for (size_t i = 0; i < bits.size(); ++i) {
      if (out[i] != bits[i]) {
        char buf[128];
        snprintf(buf, sizeof(buf), "%s: 0x%llx -> 0x%llx; ", name, static_cast<unsigned long long>(bits[i]),
                 static_cast<unsigned long long>(out[i]));
        detail += buf;
        return;
      }
    }
    exact = true;
    detail += std::string(name) + ": exact; ";
  } catch (const std::exception& e) {
    detail += std::string(name) + ": threw " + e.what() + "; ";
  }
}

// The bit patterns every bf16/f16 move probe runs over: +0, -0, the smallest
// denormal of each sign, the largest denormal, a quiet NaN, a signalling NaN
// with a payload, a negative payload NaN, +Inf, -Inf, the largest finite value
// and 1.0 -- in this width's own encoding.
static std::vector<uint16_t> oneDnnNarrowCopyProbeBits(bool isBf16) {
  return isBf16 ? std::vector<uint16_t>{0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x007Fu, 0x7FC0u, 0x7FA5u, 0xFFC1u,
                                        0x7F80u, 0xFF80u, 0x7F7Fu, 0x3F80u}
                : std::vector<uint16_t>{0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x03FFu, 0x7E00u, 0x7D55u, 0xFE01u,
                                        0x7C00u, 0xFC00u, 0x7BFFu, 0x3C00u};
}

const OneDnnCopyFormFacts& oneDnnBf16F16CopyFacts(dg::logical_tensor::data_type dtype) {
  static std::once_flag bf16Flag, f16Flag;
  static OneDnnCopyFormFacts bf16Facts, f16Facts;  // default: nothing exact (fail-closed)
  const bool isBf16 = dtype == dg::logical_tensor::data_type::bf16;
  if (!isBf16 && dtype != dg::logical_tensor::data_type::f16)
    THROW_EXCEPTION("oneDnnBf16F16CopyFacts: asked about a dtype that is neither bf16 nor f16");
  std::once_flag& flag = isBf16 ? bf16Flag : f16Flag;
  OneDnnCopyFormFacts& facts = isBf16 ? bf16Facts : f16Facts;
  std::call_once(flag, [&]() {
    const std::vector<uint16_t> bits = oneDnnNarrowCopyProbeBits(isBf16);
    const size_t base = isBf16 ? 82000 : 82100;
    measureOneDnnCopyForm(dtype, "Reorder", dg::op::kind::Reorder, base, bits, facts.reorder, facts.detail);
    measureOneDnnCopyForm(dtype, "StaticReshape", dg::op::kind::StaticReshape, base + 10, bits,
                                facts.staticReshape, facts.detail, &facts.staticReshapeKernel);
    measureOneDnnCopyForm(dtype, "StaticTranspose", dg::op::kind::StaticTranspose, base + 20, bits,
                                facts.staticTranspose, facts.detail);
    measureOneDnnCopyForm(dtype, "Concat", dg::op::kind::Concat, base + 30, bits, facts.concat, facts.detail);
    DSP_DIAG(BACKEND, "OneDnnGraphKernelExprLane: %s copy probe: %s", isBf16 ? "bf16" : "f16", facts.detail.c_str());
  });
  return facts;
}

// The same measurement for f32. A same-dtype bf16/f16 Reorder on this build
// is a pass through f32 x*1+0 with flush-to-zero, so an f32 copy is a byte
// move only if measured: a forwarded FLOAT32 value (identity, assign) must
// keep -0, denormals and NaN payloads, and an INT32 value carried as f32 bits
// (oneDnnForwardedHolding) reads every bit pattern -- most small integers
// are f32 denormals. Patterns: +/-0, the smallest denormal of each sign, the
// largest denormal, a quiet NaN, a signalling NaN with a payload, a negative
// payload NaN, +/-Inf, the largest finite value, 1.0, and the integers 5, -1
// (all ones) and INT32_MAX as f32 words.
static std::vector<uint32_t> oneDnnF32CopyProbeBits() {
  return std::vector<uint32_t>{0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007FFFFFu,
                               0x7FC00000u, 0x7FA00001u, 0xFFC00001u, 0x7F800000u, 0xFF800000u,
                               0x7F7FFFFFu, 0x3F800000u, 0x00000005u, 0xFFFFFFFFu, 0x7FFFFFFFu};
}

const OneDnnCopyFormFacts& oneDnnF32CopyFacts() {
  static std::once_flag flag;
  static OneDnnCopyFormFacts facts;  // default: nothing exact (fail-closed)
  std::call_once(flag, [&]() {
    const std::vector<uint32_t> bits = oneDnnF32CopyProbeBits();
    const auto f32 = dg::logical_tensor::data_type::f32;
    const size_t base = 82200;
    measureOneDnnCopyForm(f32, "Reorder", dg::op::kind::Reorder, base, bits, facts.reorder, facts.detail);
    measureOneDnnCopyForm(f32, "StaticReshape", dg::op::kind::StaticReshape, base + 10, bits,
                                facts.staticReshape, facts.detail);
    measureOneDnnCopyForm(f32, "StaticTranspose", dg::op::kind::StaticTranspose, base + 20, bits,
                                facts.staticTranspose, facts.detail);
    measureOneDnnCopyForm(f32, "Concat", dg::op::kind::Concat, base + 30, bits, facts.concat, facts.detail);
    DSP_DIAG(BACKEND, "OneDnnGraphKernelExprLane: f32 copy probe: %s", facts.detail.c_str());
  });
  return facts;
}

// The copy facts materializeOutput reads for a value of `dtype`; nullptr for a
// dtype whose copy is not one of these measured forms (s8/u8 go through
// oneDnnQuantizedCopyExact).
const OneDnnCopyFormFacts* oneDnnCopyFacts(dg::logical_tensor::data_type dtype) {
  if (dtype == dg::logical_tensor::data_type::f32) return &oneDnnF32CopyFacts();
  if (dtype == dg::logical_tensor::data_type::bf16 || dtype == dg::logical_tensor::data_type::f16)
    return &oneDnnBf16F16CopyFacts(dtype);
  return nullptr;
}

// Whether Dequantize -> f32 -> Quantize at scale 1 and zero point 0 returns
// every s8/u8 value unchanged on this build: compiled and executed once per
// dtype over all 256 values, fail-closed. The f32 step between them is only
// the value itself (no copy op), so this is the whole s8/u8 same-shape copy.
bool oneDnnQuantizedCopyExact(dg::logical_tensor::data_type dtype, std::string& detail) {
  static std::once_flag s8Flag, u8Flag;
  static bool s8Exact = false, u8Exact = false;
  static std::string s8Detail, u8Detail;
  const bool isS8 = dtype == dg::logical_tensor::data_type::s8;
  if (!isS8 && dtype != dg::logical_tensor::data_type::u8) {
    detail = "not an s8/u8 dtype";
    return false;
  }
  std::once_flag& flag = isS8 ? s8Flag : u8Flag;
  bool& exact = isS8 ? s8Exact : u8Exact;
  std::string& measured = isS8 ? s8Detail : u8Detail;
  std::call_once(flag, [&]() {
    // Every outcome, including the early exits below, reaches the DSP_DIAG line.
    const auto measure = [&]() {
    try {
      const ErrorContextProbeGuard errorContextGuard;
      const size_t base = isS8 ? 82300 : 82310;
      const std::vector<int64_t> dims{256};
      auto ltIn = dg::logical_tensor(base, dtype, dims, dg::logical_tensor::layout_type::strided);
      auto ltWide = dg::logical_tensor(base + 1, dg::logical_tensor::data_type::f32, dims,
                                       dg::logical_tensor::layout_type::strided);
      auto ltOut = dg::logical_tensor(base + 2, dtype, dims, dg::logical_tensor::layout_type::strided);
      const auto quantAttrs = [](dg::op& op) {
        op.set_attr(dg::op::attr::qtype, std::string("per_tensor"));
        op.set_attr(dg::op::attr::scales, std::vector<float>{1.0f});
        op.set_attr(dg::op::attr::zps, std::vector<int64_t>{0});
      };
      dg::op widen(base + 3, dg::op::kind::Dequantize, "quantized_copy_probe_widen");
      widen.add_inputs({ltIn});
      widen.add_outputs({ltWide});
      quantAttrs(widen);
      dg::op narrow(base + 4, dg::op::kind::Quantize, "quantized_copy_probe_narrow");
      narrow.add_inputs({ltWide});
      narrow.add_outputs({ltOut});
      quantAttrs(narrow);
      dg::graph probeGraph = kernelspec::oneDnnStrictGraph(dnnl::engine::kind::cpu);
      probeGraph.add_op(widen);
      probeGraph.add_op(narrow);
      probeGraph.finalize();
      const auto partitions = probeGraph.get_partitions();
      dnnl::engine& engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
      dnnl::stream& strm = onednnUtils::threadStream();
      std::vector<uint8_t> in(256), wide(256 * sizeof(float)), out(256, 0x5Au);
      for (size_t i = 0; i < in.size(); ++i) in[i] = static_cast<uint8_t>(i);
      // One fused partition, or Dequantize and Quantize as two partitions joined
      // through `wide`; any other split is not this copy.
      if (partitions.size() == 1 && partitions[0].is_supported()) {
        auto compiled = partitions[0].compile({ltIn}, {ltOut}, engine);
        dg::tensor inTensor(ltIn, engine, in.data());
        dg::tensor outTensor(ltOut, engine, out.data());
        compiled.execute(strm, {inTensor}, {outTensor});
      } else if (partitions.size() == 2 && partitions[0].is_supported() && partitions[1].is_supported()) {
        // The partition reading ltIn is the Dequantize; the order get_partitions
        // returns them in is not part of its contract.
        const auto readsIn = [&](const dg::partition& p) {
          const auto ports = p.get_input_ports();
          return ports.size() == 1 && ports[0].get_id() == ltIn.get_id();
        };
        const size_t widenAt = readsIn(partitions[0]) ? 0 : 1;
        if (!readsIn(partitions[widenAt])) {
          measured = "Dequantize/Quantize: neither partition reads the probe input";
          return;
        }
        auto first = partitions[widenAt].compile({ltIn}, {ltWide}, engine);
        auto second = partitions[1 - widenAt].compile({ltWide}, {ltOut}, engine);
        dg::tensor inTensor(ltIn, engine, in.data());
        dg::tensor wideTensor(ltWide, engine, wide.data());
        dg::tensor outTensor(ltOut, engine, out.data());
        first.execute(strm, {inTensor}, {wideTensor});
        second.execute(strm, {wideTensor}, {outTensor});
      } else {
        measured = "Dequantize/Quantize: no supported partition";
        return;
      }
      strm.wait();
      for (size_t i = 0; i < in.size(); ++i) {
        if (out[i] != in[i]) {
          char buf[96];
          snprintf(buf, sizeof(buf), "Dequantize/Quantize: 0x%02x -> 0x%02x", static_cast<unsigned>(in[i]),
                   static_cast<unsigned>(out[i]));
          measured = buf;
          return;
        }
      }
      exact = true;
      measured = "Dequantize/Quantize: exact";
    } catch (const std::exception& e) {
      measured = std::string("Dequantize/Quantize: threw ") + e.what();
    }
    };
    measure();
    DSP_DIAG(BACKEND, "OneDnnGraphKernelExprLane: %s quantized copy probe: %s", isS8 ? "s8" : "u8",
             measured.c_str());
  });
  detail = measured;
  return exact;
}

// Runs every partition of a finalized probe graph over host buffers (one per
// entry of `tensors`, same index) in dependency order: the order
// get_partitions returns is not part of its contract, so a partition runs once
// every tensor it reads is ready (`ready` starts as the graph's inputs).
// Fail-closed: an unsupported partition, a port naming no probe tensor, or
// partitions with no executable order leave the probe not exact.
static bool runOneDnnProbePartitions(dg::graph& probeGraph, const std::vector<dg::logical_tensor>& tensors,
                                     std::vector<std::vector<uint8_t>>& buffers, std::vector<size_t> ready,
                                     const char* name, std::string& detail) {
  const auto partitions = probeGraph.get_partitions();
  if (partitions.empty()) {
    detail += std::string(name) + ": no partition; ";
    return false;
  }
  for (const auto& partition : partitions)
    if (!partition.is_supported()) {
      detail += std::string(name) + ": an unsupported partition; ";
      return false;
    }
  const auto indexOf = [&](size_t id) {
    for (size_t t = 0; t < tensors.size(); ++t)
      if (tensors[t].get_id() == id) return t;
    return tensors.size();
  };
  dnnl::engine& engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  dnnl::stream& strm = onednnUtils::threadStream();
  std::vector<bool> ran(partitions.size(), false);
  for (size_t done = 0; done < partitions.size();) {
    bool progressed = false;
    for (size_t i = 0; i < partitions.size(); ++i) {
      if (ran[i]) continue;
      const auto inPorts = partitions[i].get_input_ports();
      const auto outPorts = partitions[i].get_output_ports();
      bool readable = true;
      for (const auto& port : inPorts)
        readable = readable && std::find(ready.begin(), ready.end(), port.get_id()) != ready.end();
      if (!readable) continue;
      std::vector<dg::logical_tensor> ins, outs;
      std::vector<dg::tensor> inTensors, outTensors;
      for (const auto& port : inPorts) {
        const size_t at = indexOf(port.get_id());
        if (at == tensors.size()) {
          detail += std::string(name) + ": a partition reads no probe tensor; ";
          return false;
        }
        ins.push_back(tensors[at]);
        inTensors.emplace_back(tensors[at], engine, buffers[at].data());
      }
      for (const auto& port : outPorts) {
        const size_t at = indexOf(port.get_id());
        if (at == tensors.size()) {
          detail += std::string(name) + ": a partition writes no probe tensor; ";
          return false;
        }
        outs.push_back(tensors[at]);
        outTensors.emplace_back(tensors[at], engine, buffers[at].data());
      }
      auto compiled = partitions[i].compile(ins, outs, engine);
      compiled.execute(strm, inTensors, outTensors);
      for (const auto& port : outPorts) ready.push_back(port.get_id());
      ran[i] = true;
      ++done;
      progressed = true;
    }
    if (!progressed) {
      detail += std::string(name) + ": partitions with no executable order; ";
      return false;
    }
  }
  strm.wait();
  return true;
}

// One layout move measured over `bits` (words of the dtype's own width): the op
// `kind` over the type itself, or -- `carried` -- the whole f32 carrier the
// layout tokens emit (TypeCast to f32 per moved operand, the op over f32,
// TypeCast back). A Select moves both of its value operands (each holding
// `bits`) under an alternating condition, so both branches are measured. Exact
// only when every output word equals its input word; fail-closed otherwise.
template <typename Word>
static bool measureOneDnnMoveForm(dg::logical_tensor::data_type dtype, const char* name, dg::op::kind kind,
                                  bool carried, size_t idBase, const std::vector<Word>& bits, std::string& detail) {
  try {
    const ErrorContextProbeGuard errorContextGuard;
    const std::vector<int64_t> dims{static_cast<int64_t>(bits.size())};
    const auto f32 = dg::logical_tensor::data_type::f32;
    const bool select = kind == dg::op::kind::Select;
    size_t nextId = idBase;
    std::vector<dg::logical_tensor> tensors;
    const auto tensor = [&](dg::logical_tensor::data_type type) {
      tensors.emplace_back(nextId++, type, dims, dg::logical_tensor::layout_type::strided);
      return tensors.back();
    };
    dg::graph probeGraph = kernelspec::oneDnnStrictGraph(dnnl::engine::kind::cpu);
    const auto addOp = [&](dg::op::kind opKind, const std::string& label, const std::vector<dg::logical_tensor>& in,
                           const dg::logical_tensor& out) {
      dg::op op(nextId++, opKind, label);
      op.add_inputs(in);
      op.add_outputs({out});
      if (opKind == dg::op::kind::StaticReshape) {
        op.set_attr(dg::op::attr::shape, dims);
        op.set_attr(dg::op::attr::special_zero, false);
      } else if (opKind == dg::op::kind::StaticTranspose) {
        op.set_attr(dg::op::attr::order, std::vector<int64_t>{0});
      }
      probeGraph.add_op(op);
    };
    const std::string label = std::string("layout_move_probe_") + name;
    std::vector<dg::logical_tensor> opInputs;
    std::vector<size_t> ready;
    if (select) {
      opInputs.push_back(tensor(dg::logical_tensor::data_type::boolean));
      ready.push_back(opInputs.back().get_id());
    }
    std::vector<size_t> movedAt;
    for (size_t operand = 0; operand < (select ? 2u : 1u); ++operand) {
      movedAt.push_back(tensors.size());
      const dg::logical_tensor in = tensor(dtype);
      ready.push_back(in.get_id());
      if (carried) {
        const dg::logical_tensor wide = tensor(f32);
        addOp(dg::op::kind::TypeCast, label + "_widen", {in}, wide);
        opInputs.push_back(wide);
      } else {
        opInputs.push_back(in);
      }
    }
    const dg::logical_tensor moved = tensor(carried ? f32 : dtype);
    addOp(kind, label, opInputs, moved);
    if (carried) addOp(dg::op::kind::TypeCast, label + "_narrow", {moved}, tensor(dtype));
    probeGraph.finalize();
    std::vector<std::vector<uint8_t>> buffers(tensors.size());
    for (size_t t = 0; t < tensors.size(); ++t) buffers[t].assign(tensors[t].get_mem_size(), 0x5Au);
    if (select)
      for (size_t i = 0; i < buffers[0].size(); ++i) buffers[0][i] = static_cast<uint8_t>(i % 2 == 0 ? 1 : 0);
    for (const size_t at : movedAt) std::memcpy(buffers[at].data(), bits.data(), bits.size() * sizeof(Word));
    if (!runOneDnnProbePartitions(probeGraph, tensors, buffers, ready, name, detail)) return false;
    // The last tensor made is the probe's output.
    std::vector<Word> got(bits.size());
    std::memcpy(got.data(), buffers.back().data(), got.size() * sizeof(Word));
    for (size_t i = 0; i < bits.size(); ++i) {
      if (got[i] != bits[i]) {
        char buf[160];
        snprintf(buf, sizeof(buf), "%s: 0x%llx -> 0x%llx; ", name, static_cast<unsigned long long>(bits[i]),
                 static_cast<unsigned long long>(got[i]));
        detail += buf;
        return false;
      }
    }
    detail += std::string(name) + ": exact; ";
    return true;
  } catch (const std::exception& e) {
    detail += std::string(name) + ": threw " + e.what() + "; ";
    return false;
  }
}

// The layout-move forms oneDnnCopyFormFacts does not already measure: Select
// over the type itself, and (bf16/f16) each layout op through the f32 carrier.
struct OneDnnLayoutMoveFacts {
  bool nativeSelect = false;      // Select over the dtype itself
  bool carriedTranspose = false;  // TypeCast -> StaticTranspose over f32 -> TypeCast
  bool carriedReshape = false;    // TypeCast -> StaticReshape over f32 -> TypeCast
  bool carriedSelect = false;     // TypeCast (each value operand) -> Select over f32 -> TypeCast
  std::string detail;
};

const OneDnnLayoutMoveFacts& oneDnnLayoutMoveFacts(dg::logical_tensor::data_type dtype) {
  static std::once_flag f32Flag, bf16Flag, f16Flag;
  static OneDnnLayoutMoveFacts f32Facts, bf16Facts, f16Facts;  // default: nothing exact (fail-closed)
  const bool isBf16 = dtype == dg::logical_tensor::data_type::bf16;
  const bool isF16 = dtype == dg::logical_tensor::data_type::f16;
  if (!isBf16 && !isF16 && dtype != dg::logical_tensor::data_type::f32)
    THROW_EXCEPTION("oneDnnLayoutMoveFacts: asked about a dtype that is not f32, bf16 or f16");
  std::once_flag& flag = isBf16 ? bf16Flag : isF16 ? f16Flag : f32Flag;
  OneDnnLayoutMoveFacts& facts = isBf16 ? bf16Facts : isF16 ? f16Facts : f32Facts;
  std::call_once(flag, [&]() {
    if (!isBf16 && !isF16) {
      facts.nativeSelect = measureOneDnnMoveForm(dtype, "Select", dg::op::kind::Select, /*carried=*/false, 82600,
                                                 oneDnnF32CopyProbeBits(), facts.detail);
      DSP_DIAG(BACKEND, "OneDnnGraphKernelExprLane: f32 layout move probe: %s", facts.detail.c_str());
      return;
    }
    const std::vector<uint16_t> bits = oneDnnNarrowCopyProbeBits(isBf16);
    const size_t base = isBf16 ? 82400 : 82500;
    facts.nativeSelect =
        measureOneDnnMoveForm(dtype, "Select", dg::op::kind::Select, /*carried=*/false, base, bits, facts.detail);
    facts.carriedTranspose = measureOneDnnMoveForm(dtype, "carried StaticTranspose", dg::op::kind::StaticTranspose,
                                                   /*carried=*/true, base + 20, bits, facts.detail);
    facts.carriedReshape = measureOneDnnMoveForm(dtype, "carried StaticReshape", dg::op::kind::StaticReshape,
                                                 /*carried=*/true, base + 40, bits, facts.detail);
    facts.carriedSelect = measureOneDnnMoveForm(dtype, "carried Select", dg::op::kind::Select, /*carried=*/true,
                                                base + 60, bits, facts.detail);
    DSP_DIAG(BACKEND, "OneDnnGraphKernelExprLane: %s layout move probe: %s", isBf16 ? "bf16" : "f16",
             facts.detail.c_str());
  });
  return facts;
}

// StaticReshape's target shape, a rank-0 target (a whole-array reduction's
// scalar) included. dnnl::graph::op::set_attr passes the vector's data(),
// which is nullptr for an empty vector, and dnnl_graph_op_set_attr_s64 rejects
// a null value (oneDNN src/graph/interface/op.cpp: any_null) although
// StaticReshape's own shape inference takes an empty target
// (infer_static_reshape_output_shape: one element in, one element out). The
// C call with a non-null pointer and length 0 states the same empty attribute.
void setStaticReshapeShape(dg::op& op, const std::vector<int64_t>& shape) {
  static const int64_t kNoExtent = 0;
  dnnl::error::wrap_c_api(
      dnnl_graph_op_set_attr_s64(op.get(), static_cast<dnnl_graph_op_attr_t>(dg::op::attr::shape),
                                 shape.empty() ? &kNoExtent : shape.data(), shape.size()),
      "could not set attribute to the op");
  op.set_attr(dg::op::attr::special_zero, false);
}

// The highest rank oneDNN 3.8.1 Graph compiles a Concat at: concat_executable_t::create_desc (op_executable.cpp:1086-1118)
// gives every source and the destination the plain tag get_ncx_format names, which is format_tag::undef above rank 6
// (common.cpp:131-140), so primitive creation fails ("could not create a primitive descriptor for the concat
// primitive"); simple_concat refuses a destination above rank 6 as well (simple_concat.hpp:48).
constexpr size_t kOneDnnConcatMaxRank = 6;

// Concat of `parts` along `axis`, a bit copy, the parts' extents summed on it. Above kOneDnnConcatMaxRank it is the
// same Concat over the row-major collapse [outer, extent, inner] of each part around `axis` -- the axes before it merged
// into one and the axes after it into another, which every part shares as Concat requires -- between StaticReshapes,
// each read in the row-major order Concat writes, so the result holds the same elements at the same positions. The
// reshape is used only where oneDnnCopyFacts measured StaticReshape bit-exact for the parts' type.
OdValue oneDnnConcat(OneDnnExprLane& lane, const std::vector<OdValue>& parts, size_t axis, const char* name) {
  if (parts.empty()) THROW_EXCEPTION("OneDnnGraphKernelExprLane: a Concat of no parts");
  const dg::logical_tensor::data_type dtype = parts.front().get_data_type();
  dg::logical_tensor::dims dims = parts.front().get_dims();
  if (axis >= dims.size()) THROW_EXCEPTION("OneDnnGraphKernelExprLane: a Concat axis beyond its parts' rank");
  dims[axis] = 0;
  for (const OdValue& part : parts) dims[axis] += part.get_dims()[axis];
  if (dims.size() <= kOneDnnConcatMaxRank) {
    OdValue out = freshShaped(lane, dtype, dims);
    appendOp(lane, dg::op::kind::Concat, std::vector<dg::logical_tensor>(parts.begin(), parts.end()), {out}, name,
             /*broadcast=*/false);
    lane.emittedOps->back().set_attr(dg::op::attr::axis, static_cast<int64_t>(axis));
    return out;
  }
  const OneDnnCopyFormFacts* facts = oneDnnCopyFacts(dtype);
  if (facts == nullptr || !facts->staticReshape)
    throw OneDnnNarrowFloatCopyLimit(
        std::string("oneDNN Graph compiles a Concat at rank ") + std::to_string(kOneDnnConcatMaxRank) +
        " or below only (get_ncx_format), and a rank-" + std::to_string(dims.size()) +
        " Concat's collapse needs a StaticReshape this build has no measured bit-exact form of for its type" +
        (facts == nullptr ? std::string() : " (oneDnnCopyFacts: " + facts->detail + ")"));
  int64_t outer = 1;
  int64_t inner = 1;
  for (size_t d = 0; d < axis; ++d) outer *= dims[d];
  for (size_t d = axis + 1; d < dims.size(); ++d) inner *= dims[d];
  // The collapse reads each part through a StaticReshape, which oneDNN Graph lowers with no copy only where the part's
  // own strides already merge the axes before `axis` into one and the axes after it into another: memory_desc_reshape
  // (memory_desc.cpp) drops extent-1 axes and merges a group only where each axis's stride is the next one's times its
  // extent. Any other part gets a reorder to the plain get_ncx_format tag first (layout_propagator.cpp:1151-1161),
  // which is format_tag::undef above rank 6 -- the very limit the collapse avoids. Such a part fails here, named. A
  // slot input carries the strides buildGraph bound (oneDnnStridesOf); a lane-minted value is dense row-major.
  const auto groupMerges = [](const dg::logical_tensor::dims& extents, const dg::logical_tensor::dims& strides,
                              size_t begin, size_t end) {
    bool innermost = true;
    int64_t expected = 0;
    for (size_t d = end; d-- > begin;) {
      if (extents[d] == 1) continue;
      if (!innermost && strides[d] != expected) return false;
      innermost = false;
      expected = strides[d] * extents[d];
    }
    return true;
  };
  for (const OdValue& part : parts) {
    const dg::logical_tensor::dims& partDims = part.get_dims();
    const dg::logical_tensor::dims strides = oneDnnStridesOf(part);
    if (!groupMerges(partDims, strides, 0, axis) || !groupMerges(partDims, strides, axis + 1, partDims.size()))
      THROW_EXCEPTION(("oneDnnConcat: a non-dense rank-" + std::to_string(partDims.size()) + " part (tensor " +
                       std::to_string(part.get_id()) + ") cannot collapse to [outer, extent, inner] around axis " +
                       std::to_string(axis) +
                       ": its strides do not merge the axes on each side, so oneDNN Graph would reorder it to the "
                       "get_ncx_format tag, which is undefined above rank " +
                       std::to_string(kOneDnnConcatMaxRank))
                          .c_str());
  }
  const auto reshape = [&](const OdValue& value, const dg::logical_tensor::dims& to) {
    OdValue reshaped = freshShaped(lane, dtype, to);
    appendOp(lane, dg::op::kind::StaticReshape, {value}, {reshaped}, name, /*broadcast=*/false);
    setStaticReshapeShape(lane.emittedOps->back(), std::vector<int64_t>(to.begin(), to.end()));
    return reshaped;
  };
  // A part repeated (a repeat's copies of one unit) is collapsed once and read as often as it appears.
  std::vector<dg::logical_tensor> collapsed;
  std::vector<std::pair<size_t, OdValue>> seen;
  for (const OdValue& part : parts) {
    const auto known = std::find_if(seen.begin(), seen.end(),
                                    [&](const std::pair<size_t, OdValue>& s) { return s.first == part.get_id(); });
    if (known != seen.end()) {
      collapsed.push_back(known->second);
      continue;
    }
    const OdValue flat = reshape(part, dg::logical_tensor::dims{outer, part.get_dims()[axis], inner});
    seen.emplace_back(part.get_id(), flat);
    collapsed.push_back(flat);
  }
  OdValue joined = freshShaped(lane, dtype, dg::logical_tensor::dims{outer, dims[axis], inner});
  appendOp(lane, dg::op::kind::Concat, collapsed, {joined}, name, /*broadcast=*/false);
  lane.emittedOps->back().set_attr(dg::op::attr::axis, static_cast<int64_t>(1));
  return reshape(joined, dims);
}

// An f32 literal with these exact bits (a canonical NaN included), whatever the row's compute type.
OdValue requestF32Bits(OneDnnExprLane& lane, uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  const size_t id = (*lane.nextTensorId)++;
  OdValue lt(id, dg::logical_tensor::data_type::f32, std::vector<int64_t>{}, dg::logical_tensor::layout_type::strided,
             dg::logical_tensor::property_type::constant);
  lane.constants->push_back({lt, value});
  return lt;
}

OdValue requestF32(OneDnnExprLane& lane, float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return requestF32Bits(lane, bits);
}

// The f32 ops the exact conversion forms are built from. Each is one listed vendor op; the forms only ever combine
// exact steps (an integer below 2^24 in f32, a power-of-two scaling, a Round of an exact value, a selection).
OdValue oneDnnConvertBinary(OneDnnExprLane& lane, dg::op::kind kind, const OdValue& a, const OdValue& b,
                            const char* name) {
  OdValue out = freshShaped(lane, dg::logical_tensor::data_type::f32, broadcastDims(a.get_dims(), b.get_dims()));
  appendOp(lane, kind, {a, b}, {out}, name, /*broadcast=*/true);
  return out;
}

OdValue oneDnnConvertUnary(OneDnnExprLane& lane, dg::op::kind kind, const OdValue& x, const char* name) {
  OdValue out = freshLike(lane, x, dg::logical_tensor::data_type::f32);
  appendOp(lane, kind, {x}, {out}, name, /*broadcast=*/false);
  return out;
}

// GreaterEqual(a, b) as a Select condition.
OdValue oneDnnConvertAtLeast(OneDnnExprLane& lane, const OdValue& a, const OdValue& b) {
  OdValue out =
      freshShaped(lane, dg::logical_tensor::data_type::boolean, broadcastDims(a.get_dims(), b.get_dims()));
  appendOp(lane, dg::op::kind::GreaterEqual, {a, b}, {out}, "kexpr_exact_convert_at_least", /*broadcast=*/true);
  return out;
}

// The exact forms choose between scalar constants over a full-shape test (the narrowing's sign byte, carry and sign-bit
// strip), so the else branch is read at the condition's shape (oneDnnSelectElseAtCondition).
OdValue oneDnnConvertSelect(OneDnnExprLane& lane, const OdValue& condition, const OdValue& ifTrue,
                            const OdValue& ifFalse) {
  const OdValue elseValue =
      oneDnnSelectElseAtCondition(lane, condition, ifTrue, ifFalse, "an exact-conversion Select");
  OdValue out = freshShaped(lane, dg::logical_tensor::data_type::f32,
                            broadcastDims(condition.get_dims(), broadcastDims(ifTrue.get_dims(), elseValue.get_dims())));
  appendOp(lane, dg::op::kind::Select,
           {oneDnnSelectCondition(lane, condition, out.get_dims().size()), ifTrue, elseValue}, {out},
           "kexpr_exact_convert_select", /*broadcast=*/true);
  return out;
}

OdValue oneDnnConvertReshape(OneDnnExprLane& lane, const OdValue& x, const dg::logical_tensor::dims& dims) {
  OdValue out = freshShaped(lane, x.get_data_type(), dims);
  appendOp(lane, dg::op::kind::StaticReshape, {x}, {out}, "kexpr_exact_convert_reshape", /*broadcast=*/false);
  setStaticReshapeShape(lane.emittedOps->back(), std::vector<int64_t>(dims.begin(), dims.end()));
  return out;
}

// Concat of `a` and `b` along their (equal-rank) last axis.
OdValue oneDnnConvertConcatLast(OneDnnExprLane& lane, const OdValue& a, const OdValue& b) {
  const dg::logical_tensor::dims& dims = a.get_dims();
  if (dims.empty() || dims.size() != b.get_dims().size())
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: an exact-conversion Concat of operands of different rank");
  if (a.get_data_type() != dg::logical_tensor::data_type::f32 || b.get_data_type() != dg::logical_tensor::data_type::f32)
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: an exact-conversion Concat of a value that is not FLOAT32");
  return oneDnnConcat(lane, {a, b}, dims.size() - 1, "kexpr_exact_convert_concat");
}

// The two bytes {first, second} as an f32 [2] tensor (exact integers 0..255). A constant is a 0-d scalar
// (requestConstant: the backend binds one FLOAT32 word per constant), so the pair is the first two bytes of one f32
// constant whose word is first | second << 8, read through a u8 [2] view of it (little-endian storage, as every
// byte form in this file) and Dequantized at scale 1, the same exact u8 read every byte form uses.
OdValue oneDnnConvertPair(OneDnnExprLane& lane, uint8_t first, uint8_t second) {
  const OdValue word = requestF32Bits(lane, static_cast<uint32_t>(first) | static_cast<uint32_t>(second) << 8);
  const OdValue bytes = oneDnnRegisterView(lane, word, dg::logical_tensor::data_type::u8, dg::logical_tensor::dims{2},
                                           dg::logical_tensor::dims{1});
  OdValue pair = freshShaped(lane, dg::logical_tensor::data_type::f32, dg::logical_tensor::dims{2});
  appendScaleOneQuantStep(lane, dg::op::kind::Dequantize, bytes, pair, "kexpr_exact_convert_pair");
  return pair;
}

// One byte of a [..., 2] byte tensor (exact integers 0..255 in f32), as [..., 1]: the byte pair weighted by {1, 0}
// or {0, 1} and summed over the last axis (one nonzero term).
OdValue oneDnnConvertByte(OneDnnExprLane& lane, const OdValue& bytes, int which) {
  OdValue weighted = oneDnnConvertBinary(lane, dg::op::kind::Multiply, bytes,
                                         oneDnnConvertPair(lane, which == 0 ? 1 : 0, which == 0 ? 0 : 1),
                                         "kexpr_exact_convert_byte_weight");
  dg::logical_tensor::dims dims = bytes.get_dims();
  dims.back() = 1;
  OdValue out = freshShaped(lane, dg::logical_tensor::data_type::f32, dims);
  appendOp(lane, dg::op::kind::ReduceSum, {weighted}, {out}, "kexpr_exact_convert_byte", /*broadcast=*/false);
  const std::vector<int64_t> axes{static_cast<int64_t>(dims.size() - 1)};
  lane.emittedOps->back().set_attr(dg::op::attr::axes, axes);
  lane.emittedOps->back().set_attr(dg::op::attr::keep_dims, true);
  if (lane.records != nullptr) lane.records->back().axes = axes;
  return out;
}

// A 16-bit float as the byte forms read and write it (oneDnnAssembledWiden / oneDnnAssembledNarrow): one sign bit, an
// exponent field and `mantissaBits` mantissa bits, little-endian in two bytes. The forms are written once over this
// data, as ConversionCompositions.h writes the FP8 / HALF encode and decode once over SmallFloatFormat (ADR-0154):
// HALF's numbers are that SmallFloatFormat's, and BFLOAT16 is FLOAT32's upper half (types/bfloat16.h), FLOAT32's own
// exponent field and bias with 7 mantissa bits.
struct OneDnnSixteenBitFormat {
  dg::logical_tensor::data_type dtype = dg::logical_tensor::data_type::undef;
  int mantissaBits = 0;
  int bias = 0;
  uint32_t overflowMagnitude = 0;  // the FLOAT32 magnitude bits from which the narrowing stores +-infinity
  uint16_t infinityCode = 0;       // infinity's code, sign clear
  uint16_t nanCode = 0;            // the code every narrowed NaN is stored as (ElementTypeInfo::canonicalNanBits)
  // FLOAT32's exponent bias less this type's: 0 when the type keeps FLOAT32's exponent field.
  int exponentShift() const { return 127 - bias; }
  // The exponent field's largest value (infinity and NaN).
  int topExponent() const { return (1 << (15 - mantissaBits)) - 1; }
  // The FLOAT32 word is this type's word moved up two bytes: FLOAT32's exponent field, the mantissa cut at a byte.
  bool byteAligned() const { return exponentShift() == 0 && 23 - mantissaBits == 16; }
};

static const OneDnnSixteenBitFormat& oneDnnSixteenBitFormat(dg::logical_tensor::data_type dtype) {
  static const OneDnnSixteenBitFormat half = [] {
    const kernelspec::conversion_detail::SmallFloatFormat central =
        kernelspec::conversion_detail::smallFloatFormatOfHalf();
    OneDnnSixteenBitFormat format;
    format.dtype = dg::logical_tensor::data_type::f16;
    format.mantissaBits = central.mantissaBits;
    format.bias = central.bias;
    format.overflowMagnitude = static_cast<uint32_t>(central.overflowMagnitude);
    format.infinityCode = static_cast<uint16_t>(central.infinityCode);
    format.nanCode = static_cast<uint16_t>(central.nanCode);
    return format;
  }();
  static const OneDnnSixteenBitFormat bfloat = [] {
    OneDnnSixteenBitFormat format;
    format.dtype = dg::logical_tensor::data_type::bf16;
    format.mantissaBits = 7;
    format.bias = 127;
    // The midpoint above the largest finite 0x7F7F, which rounds to even (up, 0x7F7F being odd) into infinity.
    format.overflowMagnitude = 0x7F7F8000u;
    format.infinityCode = 0x7F80;
    format.nanCode = kernelspec::elementTypeInfo(DataType::BFLOAT16).canonicalNanBits;
    return format;
  }();
  if (dtype == dg::logical_tensor::data_type::bf16) return bfloat;
  if (dtype != dg::logical_tensor::data_type::f16)
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: a 16-bit float format exists for bf16 and f16 only");
  return half;
}

// What the exact bf16/f16 <-> f32 forms emit on this build. HALF takes the byte forms over its format for every class
// in both directions (no f16 TypeCast). BFLOAT16 takes the bare TypeCast where OneDnnConvertFacts measured it exact, a
// patch for exactly the classes it is not, or the byte forms where no patch suffices. `limit` names a fact a
// direction's form needs that this build lacks; it is the library limit admission declines the conversion with.
struct OneDnnConvertPlan {
  bool narrowBare = false;   // FLOAT32 -> type: the TypeCast alone
  bool narrowSmall = false;  // bf16 TypeCast patch: results below the smallest normal (the sign of a zero, subnormals)
  bool narrowNan = false;    // bf16 TypeCast patch: every NaN to the canonical NaN
  bool widenBare = false;    // type -> FLOAT32: the TypeCast alone
  bool narrowAssemble = false;  // the type's word rounded from the f32 bytes (native's RNE, every class exact)
  bool widenAssemble = false;   // the f32 word assembled from the type's bytes (every class exact)
  // The library limit each direction is declined with, "" where that direction has an exact form on this build. A
  // direction's limit names only the facts its own form needs (the narrow patches' NaN classification and byte
  // store are not the widen's), so a missing narrow fact never declines a widen, nor the reverse.
  std::string widenLimit;
  std::string narrowLimit;
};

const OneDnnConvertPlan& oneDnnConvertPlan(dg::logical_tensor::data_type dtype) {
  static std::once_flag bf16Flag, f16Flag;
  static OneDnnConvertPlan* const bf16Plan = new OneDnnConvertPlan();
  static OneDnnConvertPlan* const f16Plan = new OneDnnConvertPlan();
  const bool isBf16 = dtype == dg::logical_tensor::data_type::bf16;
  if (!isBf16 && dtype != dg::logical_tensor::data_type::f16)
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: an exact-conversion plan exists for bf16 and f16 only");
  OneDnnConvertPlan& plan = isBf16 ? *bf16Plan : *f16Plan;
  std::call_once(isBf16 ? bf16Flag : f16Flag, [&]() {
    using C = OneDnnConvertClass;
    const char* name = isBf16 ? "BFLOAT16" : "HALF";
    const OneDnnSixteenBitFormat& format = oneDnnSixteenBitFormat(dtype);
    std::string quantDetail;
    const bool bytesExact = oneDnnQuantizedCopyExact(dg::logical_tensor::data_type::u8, quantDetail);
    // The byte forms compare only ordered integers held in f32: GreaterEqual over two ordered values is IEEE's by
    // construction, so no comparison fact gates them (ADR-0201 Decision 7).
    std::vector<std::string> narrowMissing, widenMissing;
    // The TypeCast facts' detail, read only for the type whose plan may take the TypeCast (BFLOAT16).
    std::string factsDetail;
    // The byte forms over the type's format (oneDnnAssembledWiden / oneDnnAssembledNarrow): exact on every class with
    // no TypeCast. Each needs the u8 read/store.
    const auto assembleWiden = [&]() {
      plan.widenAssemble = true;
      widenMissing.clear();
      if (!bytesExact) widenMissing.push_back("the widen byte read (u8 Dequantize/Quantize: " + quantDetail + ")");
    };
    const auto assembleNarrow = [&]() {
      plan.narrowAssemble = true;
      plan.narrowSmall = false;
      plan.narrowNan = false;
      narrowMissing.clear();
      if (!bytesExact)
        narrowMissing.push_back("the narrow byte store (u8 Dequantize/Quantize: " + quantDetail + ")");
    };
    if (!isBf16) {
      // HALF takes the byte forms for every class in both directions: one form per direction, needing no f16
      // TypeCast (which this build may not run, and whose subnormal and NaN classes would each need a patch).
      assembleWiden();
      assembleNarrow();
    } else {
      const OneDnnConvertFacts& facts = oneDnnConvertFacts(dtype);
      factsDetail = facts.detail;
      if (!facts.runs) {
        // No TypeCast: BFLOAT16 has both directions from bytes alone.
        assembleWiden();
        assembleNarrow();
      } else {
        plan.narrowBare = true;
        plan.widenBare = true;
        for (int c = 0; c < kOneDnnConvertClasses; ++c) {
          plan.narrowBare = plan.narrowBare && facts.narrowExact[c];
          plan.widenBare = plan.widenBare && facts.widenExact[c];
        }
        if (!plan.narrowBare) {
          if (!facts.narrowExactly(C::ROUNDING)) narrowMissing.push_back("a narrow normal result");
          if (!facts.narrowExactly(C::OVERFLOW_INF)) narrowMissing.push_back("a narrow overflow or infinity");
          plan.narrowSmall = !facts.narrowExactly(C::ZERO) || !facts.narrowExactly(C::SUBNORMAL);
          plan.narrowNan = !facts.narrowExactly(C::NAN_VALUE);
          if (!bytesExact)
            narrowMissing.push_back("the narrow byte store (u8 Dequantize/Quantize: " + quantDetail + ")");
          // A value below 2^-126 scales by 2^66 and 2^67, and an f32 subnormal operand must survive the first step.
          if (plan.narrowSmall && !facts.multiplyKeepsSubnormals)
            narrowMissing.push_back("the narrow subnormal scaling (Multiply flushes subnormals)");
          // A patch tells a NaN from v's own FLOAT32 word (oneDnnNanMark, read through the u8 bytes checked above),
          // never from a comparison of v. Where the TypeCast and its patches leave a class inexact, the bf16 word is
          // rounded from the f32 bytes instead, which needs no TypeCast rounding.
          if (!narrowMissing.empty() && bytesExact) assembleNarrow();
        }
        if (!plan.widenBare) assembleWiden();
      }
    }
    const auto limitOf = [&](const std::vector<std::string>& missing, const std::string& direction) {
      std::string joined;
      for (const std::string& what : missing) joined += std::string(joined.empty() ? "" : "; ") + what;
      if (joined.empty()) return joined;
      return std::string("oneDNN Graph has no exact ") + direction + " conversion on this build: no form for " +
             joined + (factsDetail.empty() ? std::string() : " (" + factsDetail + ")");
    };
    plan.narrowLimit = limitOf(narrowMissing, std::string("FLOAT32->") + name);
    plan.widenLimit = limitOf(widenMissing, std::string(name) + "->FLOAT32");
    std::string limits;
    if (!plan.widenLimit.empty()) limits += "; WIDEN LIMIT: " + plan.widenLimit;
    if (!plan.narrowLimit.empty()) limits += "; NARROW LIMIT: " + plan.narrowLimit;
    DSP_DIAG(BACKEND, "OneDnnGraphKernelExprLane: exact FLOAT32<->%s plan: narrow %s%s%s, widen %s%s", name,
             plan.narrowBare       ? "TypeCast"
             : plan.narrowAssemble ? "byte rounding"
                                   : "TypeCast + byte store",
             plan.narrowSmall ? " + small-value patch" : "", plan.narrowNan ? " + NaN patch" : "",
             plan.widenBare ? "TypeCast" : "byte assembly", limits.c_str());
  });
  return plan;
}

// Empty when `dtype` (bf16 or f16) widens exactly into FLOAT32 on this build; otherwise the library limit.
const std::string& oneDnnExactWidenLimit(dg::logical_tensor::data_type dtype) {
  return oneDnnConvertPlan(dtype).widenLimit;
}

// Empty when FLOAT32 narrows exactly into `dtype` (bf16 or f16) on this build; otherwise the library limit.
const std::string& oneDnnExactNarrowLimit(dg::logical_tensor::data_type dtype) {
  return oneDnnConvertPlan(dtype).narrowLimit;
}

// Empty when BOTH directions between FLOAT32 and `dtype` have an exact form on this build, as a round trip (a
// narrow then a widen, or the reverse) needs; otherwise the first missing direction's limit.
const std::string& oneDnnExactConvertLimit(dg::logical_tensor::data_type dtype) {
  const OneDnnConvertPlan& plan = oneDnnConvertPlan(dtype);
  return !plan.widenLimit.empty() ? plan.widenLimit : plan.narrowLimit;
}

// The plan, for an emission of one direction (`widen`: `dtype` into FLOAT32; else FLOAT32 into `dtype`) that
// admission admitted. A limit of that direction reaching here is an admission defect.
const OneDnnConvertPlan& oneDnnRequireExactConvert(dg::logical_tensor::data_type dtype, bool widen) {
  const OneDnnConvertPlan& plan = oneDnnConvertPlan(dtype);
  const std::string& limit = widen ? plan.widenLimit : plan.narrowLimit;
  if (!limit.empty())
    THROW_EXCEPTION(("OneDnnGraphKernelExprLane: a conversion admission declines reached emission: " + limit).c_str());
  return plan;
}

// floor(n / 2^shift) of an integer 0 <= n < 2^23 held in f32, as Round(n / 2^shift - (2^shift - 1) / 2^(shift + 1)):
// the scaling is exact, the difference needs at most 24 significant bits, and its fraction (2k - 2^shift + 1) /
// 2^(shift + 1) has an odd numerator, so Round never meets a tie.
static OdValue oneDnnConvertFloor(OneDnnExprLane& lane, const OdValue& n, int shift, const char* label) {
  if (shift == 0) return n;
  const OdValue scaled =
      oneDnnConvertBinary(lane, dg::op::kind::Multiply, n, requestF32(lane, std::ldexp(1.0f, -shift)), label);
  const OdValue offset = requestF32(lane, std::ldexp(static_cast<float>((1 << shift) - 1), -(shift + 1)));
  return oneDnnConvertUnary(lane, dg::op::kind::Round,
                            oneDnnConvertBinary(lane, dg::op::kind::Subtract, scaled, offset, label), label);
}

// The four bytes of the FLOAT32 word `bits` as an f32 [4] tensor (exact integers 0..255): two oneDnnConvertPair
// constants, concatenated.
static OdValue oneDnnConvertQuad(OneDnnExprLane& lane, uint32_t bits) {
  return oneDnnConvertConcatLast(
      lane, oneDnnConvertPair(lane, static_cast<uint8_t>(bits & 0xFFu), static_cast<uint8_t>((bits >> 8) & 0xFFu)),
      oneDnnConvertPair(lane, static_cast<uint8_t>((bits >> 16) & 0xFFu), static_cast<uint8_t>((bits >> 24) & 0xFFu)));
}

// The FLOAT32 value of the bf16/f16 `x` from x's own bytes, with no TypeCast: native's widening (types/bfloat16.h;
// types/float16.h cpu_ihalf2float) on every non-NaN class, and a NaN for a NaN (Rule 1: its bits are no contract), written once
// over the type's format `fmt`. x is read through views only (so a lane-produced x is materialized); its bytes
// [lo, hi] (a u8 [..., 2] view, Dequantize at scale 1) are exact integers, and every step is an integer below 2^24
// held in f32, a power-of-two scaling, or a comparison of two:
//   * A byte-aligned format (BFLOAT16) is the FLOAT32 word moved up two bytes, [0, 0, lo, hi]: every class (the sign
//     of a zero, subnormals, NaN payloads) moves exactly.
//   * Otherwise (HALF) hi >= 128 is the sign, w = (hi mod 128) 256 + lo the magnitude code, E = floor(w / 2^t) and
//     M = w - 2^t E its fields (t mantissa bits). The FLOAT32 fields are E' = E + 127 - bias (255 for the top
//     exponent) and M' = M 2^(23 - t), so the word's bytes are b3 = 128 sign + floor(E' / 2), b2 = 128 (E' mod 2) +
//     floor(M' / 2^16), b1 = floor(M' / 2^8) mod 256 and b0 = M' mod 256: a normal rebiased, the top exponent with
//     M = 0 the signed infinity, and with M > 0 a NaN, its sign and payload moved. The bytes are stored
//     with Quantize through a u8 [..., 4] view of the result, which no op writes otherwise.
//   * E = 0 (a zero or a subnormal) is w 2^(1 - bias - t), exact and itself a NORMAL FLOAT32 (no flush can touch it),
//     negated for a set sign (-1 * +0 = -0), selected over the assembled word.
static OdValue oneDnnAssembledWiden(OneDnnExprLane& lane, const OdValue& x, const OneDnnSixteenBitFormat& fmt) {
  using K = dg::op::kind;
  const auto f32 = dg::logical_tensor::data_type::f32;
  const char* label = "kexpr_exact_widen";
  const auto c = [&](float value) { return requestF32(lane, value); };
  const auto binary = [&](K kind, const OdValue& a, const OdValue& b) {
    return oneDnnConvertBinary(lane, kind, a, b, label);
  };
  const auto floorOf = [&](const OdValue& n, int shift) { return oneDnnConvertFloor(lane, n, shift, label); };
  const dg::logical_tensor::dims dims = x.get_dims();
  dg::logical_tensor::dims byteDims = dims;
  byteDims.push_back(2);
  OdValue bytes = freshShaped(lane, f32, byteDims);
  appendScaleOneQuantStep(lane, K::Dequantize, oneDnnByteView(lane, x), bytes, "kexpr_exact_widen_bytes");
  OdValue wide = freshLike(lane, x, f32);
  if (fmt.byteAligned()) {
    const OdValue zeros = binary(K::Multiply, bytes, c(0.0f));
    appendScaleOneQuantStep(lane, K::Quantize, oneDnnConvertConcatLast(lane, zeros, bytes), oneDnnByteView(lane, wide),
                            "kexpr_exact_widen_assemble");
    return wide;
  }
  const int t = fmt.mantissaBits;
  const float mantissaUnit = std::ldexp(1.0f, t);
  const float topCode = static_cast<float>(fmt.topExponent()) * mantissaUnit;
  const OdValue lo = oneDnnConvertByte(lane, bytes, 0);
  const OdValue hi = oneDnnConvertByte(lane, bytes, 1);
  const OdValue negative = oneDnnConvertAtLeast(lane, hi, c(128.0f));
  const OdValue magnitudeHigh = oneDnnConvertSelect(lane, negative, binary(K::Subtract, hi, c(128.0f)), hi);
  const OdValue w = binary(K::Add, binary(K::Multiply, magnitudeHigh, c(256.0f)), lo);
  const OdValue exponent = floorOf(w, t);
  const OdValue mantissa = binary(K::Subtract, w, binary(K::Multiply, exponent, c(mantissaUnit)));
  const OdValue fieldExponent =
      oneDnnConvertSelect(lane, oneDnnConvertAtLeast(lane, w, c(topCode)), c(255.0f),
                          binary(K::Add, exponent, c(static_cast<float>(fmt.exponentShift()))));
  const OdValue fieldMantissa = binary(K::Multiply, mantissa, c(std::ldexp(1.0f, 23 - t)));
  const OdValue mantissaHigh = floorOf(fieldMantissa, 16);
  const OdValue mantissaMiddle = floorOf(fieldMantissa, 8);
  const OdValue exponentHigh = floorOf(fieldExponent, 1);
  const OdValue b0 = binary(K::Subtract, fieldMantissa, binary(K::Multiply, mantissaMiddle, c(256.0f)));
  const OdValue b1 = binary(K::Subtract, mantissaMiddle, binary(K::Multiply, mantissaHigh, c(256.0f)));
  const OdValue b2 = binary(
      K::Add, binary(K::Multiply, binary(K::Subtract, fieldExponent, binary(K::Multiply, exponentHigh, c(2.0f))), c(128.0f)),
      mantissaHigh);
  const OdValue b3 = binary(K::Add, oneDnnConvertSelect(lane, negative, c(128.0f), c(0.0f)), exponentHigh);
  const OdValue word =
      oneDnnConvertConcatLast(lane, oneDnnConvertConcatLast(lane, b0, b1), oneDnnConvertConcatLast(lane, b2, b3));
  appendScaleOneQuantStep(lane, K::Quantize, word, oneDnnByteView(lane, wide), "kexpr_exact_widen_assemble");
  const OdValue small = binary(K::Multiply, w, c(std::ldexp(1.0f, 1 - fmt.bias - t)));
  const OdValue signedSmall = oneDnnConvertSelect(lane, negative, binary(K::Multiply, small, c(-1.0f)), small);
  dg::logical_tensor::dims columnDims = dims;
  columnDims.push_back(1);
  const OdValue patched = oneDnnConvertSelect(lane, oneDnnConvertAtLeast(lane, w, c(mantissaUnit)),
                                              oneDnnConvertReshape(lane, wide, columnDims), signedSmall);
  return oneDnnConvertReshape(lane, patched, dims);
}

// FLOAT32 value of the bf16/f16 `x` (a slot tensor or a lane value), exactly native's widening: the bare TypeCast where
// the facts say it is exact (BFLOAT16 only), otherwise the byte form over the type's format (oneDnnAssembledWiden).
OdValue oneDnnExactWiden(OneDnnExprLane& lane, const OdValue& x, const char* label) {
  const OneDnnConvertPlan& plan = oneDnnRequireExactConvert(x.get_data_type(), /*widen=*/true);
  if (plan.widenBare) {
    OdValue wide = freshLike(lane, x, dg::logical_tensor::data_type::f32);
    appendOp(lane, dg::op::kind::TypeCast, {x}, {wide}, label, /*broadcast=*/false);
    return wide;
  }
  return oneDnnAssembledWiden(lane, x, oneDnnSixteenBitFormat(x.get_data_type()));
}

// ── The FLOAT32 word of a value, and the one comparison built over it (ADR-0201 Decision 7) ───────────────────

// The two 16-bit halves of each FLOAT32 word of `x` -- low = bits mod 2^16, high = floor(bits / 2^16) -- as exact f32
// integers 0..65535 at x's own dims, read from x's bytes (a u8 [..., 4] view, Dequantize at scale 1, the same exact
// read oneDnnAssembledNarrow uses) with no TypeCast and no comparison of x itself. A NaN's payload and sign, a zero's
// sign and a subnormal therefore arrive as ordered integers, whatever the library's NaN rule or a
// denormals-are-zero mode would do to x. A value produced in the slot is read through its own exact copy, so no op
// reads it both directly and through a view (oneDnnCheckBoundaryUnits); a slot input needs none.
struct OneDnnWordHalves {
  OdValue low;
  OdValue high;
};

OneDnnWordHalves oneDnnWordHalves(OneDnnExprLane& lane, const OdValue& x, const char* label) {
  using K = dg::op::kind;
  const auto f32 = dg::logical_tensor::data_type::f32;
  if (x.get_data_type() != f32)
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: the word halves of a value that is not FLOAT32");
  const dg::logical_tensor::dims dims = x.get_dims();
  if (dims.empty()) THROW_EXCEPTION("OneDnnGraphKernelExprLane: the word halves of a 0-d value");
  OdValue source = x;
  if (oneDnnViewReadNeedsCopy(lane, x)) {
    std::string reason;
    source = materializeOutput(lane, x, dims, /*borrowed=*/true, reason);
    if (!reason.empty()) throw OneDnnNarrowFloatCopyLimit(reason);
  }
  dg::logical_tensor::dims wordDims = dims;
  wordDims.push_back(4);
  OdValue bytes = freshShaped(lane, f32, wordDims);
  appendScaleOneQuantStep(lane, K::Dequantize, oneDnnByteView(lane, source), bytes, label);
  dg::logical_tensor::dims pairDims = dims;
  pairDims.push_back(2);
  pairDims.push_back(2);
  const OdValue pairs = oneDnnConvertReshape(lane, bytes, pairDims);
  // Each half: its low byte plus 256 times its high byte.
  const OdValue halfWords = oneDnnConvertBinary(
      lane, K::Add, oneDnnConvertByte(lane, pairs, 0),
      oneDnnConvertBinary(lane, K::Multiply, oneDnnConvertByte(lane, pairs, 1), requestF32(lane, 256.0f), label),
      label);
  dg::logical_tensor::dims halfDims = dims;
  halfDims.push_back(2);
  const OdValue halves = oneDnnConvertReshape(lane, halfWords, halfDims);
  return {oneDnnConvertReshape(lane, oneDnnConvertByte(lane, halves, 0), dims),
          oneDnnConvertReshape(lane, oneDnnConvertByte(lane, halves, 1), dims)};
}

// 1 where the FLOAT32 word is a NaN (exponent all ones, mantissa nonzero: |bits| > 0x7F800000), else 0, as f32 at the
// halves' dims. Every GreaterEqual it emits compares two ordered integers (a half against a constant), so the test is
// IEEE's by construction and reads no measured comparison fact (ADR-0201 Decision 7: no measurement decides a value).
OdValue oneDnnNanMarkOfHalves(OneDnnExprLane& lane, const OneDnnWordHalves& halves) {
  const auto c = [&](float value) { return requestF32(lane, value); };
  const OdValue magnitudeHigh = oneDnnConvertBinary(
      lane, dg::op::kind::Subtract, halves.high,
      oneDnnConvertSelect(lane, oneDnnConvertAtLeast(lane, halves.high, c(32768.0f)), c(32768.0f), c(0.0f)),
      "kexpr_nan_mark");
  const OdValue mantissaLow =
      oneDnnConvertSelect(lane, oneDnnConvertAtLeast(lane, halves.low, c(1.0f)), c(1.0f), c(0.0f));
  // high magnitude 0x7F81.. is a NaN whatever the low half; 0x7F80 is a NaN when the low half is not 0.
  return oneDnnConvertSelect(lane, oneDnnConvertAtLeast(lane, magnitudeHigh, c(32641.0f)), c(1.0f),
                             oneDnnConvertSelect(lane, oneDnnConvertAtLeast(lane, magnitudeHigh, c(32640.0f)),
                                                 mantissaLow, c(0.0f)));
}

// A FLOAT32 / BFLOAT16 / HALF value as the FLOAT32 value whose word the comparison and NaN forms read: a 16-bit value
// widens exactly (oneDnnExactWiden, a NaN stays a NaN, both zeros keep their sign), and a 0-d value is read at [1] (the
// word's bytes are a trailing axis of the value's own). Any other type has no FLOAT32 word here; admission declines it
// first (oneDnnWordReadRejection).
OdValue oneDnnWordOperand(OneDnnExprLane& lane, const OdValue& v, const char* label) {
  const auto dtype = v.get_data_type();
  OdValue word = v;
  if (dtype == dg::logical_tensor::data_type::bf16 || dtype == dg::logical_tensor::data_type::f16)
    word = oneDnnExactWiden(lane, v, label);
  else if (dtype != dg::logical_tensor::data_type::f32)
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: a FLOAT32 word was asked of a value that is not FLOAT32, BFLOAT16 or "
                    "HALF, which admission declines (oneDnnWordReadRejection)");
  if (word.get_dims().empty()) word = oneDnnConvertReshape(lane, word, dg::logical_tensor::dims{1});
  return word;
}

// 1 where `v` holds a NaN, else 0, as f32 at v's own dims: the NaN mark of its FLOAT32 word (oneDnnWordOperand,
// oneDnnNanMarkOfHalves). No comparison of v is read, so it holds whatever GreaterEqual answers on a NaN.
OdValue oneDnnNanMark(OneDnnExprLane& lane, const OdValue& v, const char* label) {
  const OdValue mark = oneDnnNanMarkOfHalves(lane, oneDnnWordHalves(lane, oneDnnWordOperand(lane, v, label), label));
  return v.get_dims().empty() ? oneDnnConvertReshape(lane, mark, dg::logical_tensor::dims{}) : mark;
}

// Why this lane cannot read the FLOAT32 word of a value it holds at `type` (oneDnnWordOperand), or "": the word is read
// from the value's bytes through a u8 view and a scale-1 Dequantize, and a BFLOAT16 / HALF value widens exactly first.
// Admission asks it of every value the comparison and NaN forms read, so it declines exactly where emission would
// throw.
std::string oneDnnWordReadRejection(DataType type) {
  std::string bytes;
  if (!oneDnnQuantizedCopyExact(dg::logical_tensor::data_type::u8, bytes))
    return "oneDNN Graph reads a value's FLOAT32 word from its bytes through a u8 Dequantize, which is not exact on "
           "this build: " +
           bytes;
  if (type == DataType::FLOAT32) return "";
  if (type == DataType::BFLOAT16 || type == DataType::HALF) {
    const std::string& limit = oneDnnExactWidenLimit(oneDnnGraphDataType(type));
    if (limit.empty()) return "";
    return limit + ", so the FLOAT32 word of a " + DataTypeUtils::asString(type) + " value cannot be read";
  }
  return "oneDNN Graph compares and tests FLOAT32 words (a BFLOAT16 / HALF value widened exactly), and a " +
         DataTypeUtils::asString(type) + " value has none";
}

// `bytes`: the f32 [..., w] tensor of w-byte values' bytes (w = 2 or 4, little-endian storage, each byte an exact
// integer 0..255, as a scale-1 Dequantize of their u8 view reads them). Returns them with each value's sign byte (its
// top byte) b rewritten as b - 128 when b >= 128 and b + 128 otherwise, every other byte unchanged: the sign bit
// flipped and nothing else. Every step is an integer below 2^9, so the flip is exact.
OdValue oneDnnFlipSignByte(OneDnnExprLane& lane, const OdValue& bytes, const char* label) {
  using K = dg::op::kind;
  dg::logical_tensor::dims dims = bytes.get_dims();
  if (dims.empty() || (dims.back() != 2 && dims.back() != 4))
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: a sign byte is flipped in 2- or 4-byte values only");
  const bool word = dims.back() == 4;
  dims.pop_back();
  // The sign byte as [..., 1]: byte 1 of a 2-byte value; of a 4-byte one, byte 1 of its high half (the pairs
  // [b0, b1], [b2, b3] give [b1, b3], and b3 is its byte 1).
  OdValue signByte;
  if (word) {
    dg::logical_tensor::dims pairDims = dims;
    pairDims.push_back(2);
    pairDims.push_back(2);
    dg::logical_tensor::dims highDims = dims;
    highDims.push_back(2);
    const OdValue highBytes = oneDnnConvertReshape(
        lane, oneDnnConvertByte(lane, oneDnnConvertReshape(lane, bytes, pairDims), 1), highDims);
    signByte = oneDnnConvertByte(lane, highBytes, 1);
  } else {
    signByte = oneDnnConvertByte(lane, bytes, 1);
  }
  const OdValue direction = oneDnnConvertSelect(lane, oneDnnConvertAtLeast(lane, signByte, requestF32(lane, 128.0f)),
                                                requestF32(lane, -1.0f), requestF32(lane, 1.0f));
  const OdValue signWeight = word ? oneDnnConvertQuad(lane, 0x80000000u) : oneDnnConvertPair(lane, 0, 128);
  return oneDnnConvertBinary(lane, K::Add, bytes, oneDnnConvertBinary(lane, K::Multiply, direction, signWeight, label),
                             label);
}

// NEG(x): native's negation is IEEE 754's sign-bit operation. A float's operator- (and float16 / bfloat16's operator-,
// ^0x8000) flips the sign bit alone, of every value: +-0, +-inf, and a NaN, whose payload it keeps. The library has no
// negation op, and Multiply(x, -1) is not that operation on a NaN: the product of a NaN operand is the NaN itself
// (quieted), sign unchanged, so native's -NaN came back as +NaN. The statement instead rewrites the value's sign byte
// b (its top byte, little-endian storage as every byte form here) as b - 128 when b >= 128 and b + 128 otherwise, and
// copies every other byte: the value's bytes are read through a u8 view and a scale-1 Dequantize (exact integers
// 0..255 in f32), +-128 is added to the sign byte through one byte-weight constant, and the result is stored with a
// scale-1 Quantize through a u8 view of the output, which no other op writes. Every step is an integer below 2^9 and
// no comparison of x is read, so the flip is exact on every word at each width the lane holds (FLOAT32's 4 bytes,
// BFLOAT16 / HALF's 2). admitOneDnnNeg admits it where the u8 round trip is exact.
OdValue kexprNeg(OneDnnExprLane& lane, const OdArgs& args) {
  using K = dg::op::kind;
  const auto f32 = dg::logical_tensor::data_type::f32;
  const char* label = "kexpr_neg";
  const OdValue& x = *args.a;
  const auto dtype = x.get_data_type();
  const bool word = dtype == f32;
  if (!word && dtype != dg::logical_tensor::data_type::bf16 && dtype != dg::logical_tensor::data_type::f16)
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: NEG flips the sign byte of an f32 / bf16 / f16 value, not this type");
  const dg::logical_tensor::dims dims = x.get_dims();
  OdValue source = x;
  if (oneDnnViewReadNeedsCopy(lane, x)) {
    std::string reason;
    source = materializeOutput(lane, x, dims, /*borrowed=*/true, reason);
    if (!reason.empty()) throw OneDnnNarrowFloatCopyLimit(reason);
  }
  dg::logical_tensor::dims byteDims = dims;
  byteDims.push_back(word ? 4 : 2);
  OdValue bytes = freshShaped(lane, f32, byteDims);
  appendScaleOneQuantStep(lane, K::Dequantize, oneDnnByteView(lane, source), bytes, "kexpr_neg_bytes");
  const OdValue flipped = oneDnnFlipSignByte(lane, bytes, label);
  OdValue out = freshLike(lane, x, dtype);
  appendScaleOneQuantStep(lane, K::Quantize, flipped, oneDnnByteView(lane, out), "kexpr_neg_store");
  return out;
}

// kexprNeg reads and stores the value's bytes through a u8 view at scale 1, so it is admitted where that round trip
// was measured exact. Elsewhere the node declines: Multiply(x, -1) keeps a NaN's sign, which native's negation flips,
// so it never stands in.
kernelspec::RouteVerdict admitOneDnnNeg(const OneDnnExprLane&, const kernelspec::ExprNode&) {
  std::string bytes;
  if (!oneDnnQuantizedCopyExact(dg::logical_tensor::data_type::u8, bytes))
    return kernelspec::RouteVerdict::decline(
        kernelspec::RouteCause::PRIMITIVE_ADMISSION,
        "oneDNN Graph negates by flipping a value's sign byte through a u8 view, and the u8 Quantize / Dequantize "
        "round trip is not exact on this build: " + bytes);
  return kernelspec::RouteVerdict();
}

// isNaN(v) ? nanValue : other, in the lane's compute type. The test is v's NaN mark (oneDnnNanMark), never a
// comparison of v, so it is IEEE's whatever GreaterEqual answers on a NaN.
OdValue oneDnnSelectOnNan(OneDnnExprLane& lane, const OdValue& v, const OdValue& nanValue, const OdValue& other) {
  const OdValue isNan = oneDnnConvertAtLeast(lane, oneDnnNanMark(lane, v, "kexpr_nan_test"), requestF32(lane, 1.0f));
  const OdValue elseValue = oneDnnSelectElseAtCondition(lane, isNan, nanValue, other, "a NaN restoration's Select");
  const dg::logical_tensor::dims outDims = broadcastDims(nanValue.get_dims(), elseValue.get_dims());
  OdValue out = freshShaped(lane, lane.compute, outDims);
  appendOp(lane, dg::op::kind::Select, {oneDnnSelectCondition(lane, isNan, outDims.size()), nanValue, elseValue},
           {out}, "kexpr_nan_select", /*broadcast=*/true);
  return out;
}

// Every comparison, built once (unit (ii), ruling 76cf1182). oneDNN Graph's only comparison op is GreaterEqual, and
// what it answers on a NaN operand is the library's own choice (IEEE says false; this library has answered true). No
// measurement decides a comparison here: each is built over its operands' FLOAT32 words (oneDnnWordHalves), where
// every GreaterEqual compares two ordered integers and is IEEE's by construction. A word with sign s, high half h
// and low half l has the key
//     keyHigh = (h - 32768 s)(1 - 2s),   keyLow = l (1 - 2s),
// whose lexicographic order is the numeric order of the non-NaN words, the two zeros equal (their keys are +-0, which
// GreaterEqual holds equal). A NaN in either operand is its NaN mark (oneDnnNanMarkOfHalves). With t(c) the f32 0 / 1
// of a GreaterEqual c (Select(c, 1, 0)):
//     geH = t(kaH >= kbH),  leH = t(kbH >= kaH),  eqH = geH leH,
//     geAB = (geH - eqH) + eqH t(kaL >= kbL),  geBA = (leH - eqH) + eqH t(kbL >= kaL),
//     ordered = (1 - nanA)(1 - nanB),
//     GE = geAB ordered, LE = geBA ordered, GT = (1 - geBA) ordered, LT = (1 - geAB) ordered,
//     EQ = geAB geBA ordered, NE = 1 - EQ,
// every value an exact 0 or 1, and the comparison is the boolean GreaterEqual(truth, 0.5): an ordinary boolean any
// reader of one takes (a Select condition, a declared output, an expanded BELOW's mask). A BFLOAT16 / HALF operand
// is its exact FLOAT32 value (oneDnnWordOperand), so a comparison of narrow floats compares the values native
// compares. A lane constant's key and mark are its held value's, computed on the host. The ops above stand in for
// one GreaterEqual; ADR-0201 Decision 7 states that cost.
struct OneDnnCompareKey {
  OdValue high;
  OdValue low;
  OdValue nan;
};

// The value the lane constant `v` holds (OneDnnExprConstant::data, the dtype-rounded value the vendor reads), when `v`
// is one.
bool oneDnnConstantValue(const OneDnnExprLane& lane, const OdValue& v, float& value) {
  if (lane.constants == nullptr) return false;
  for (const OneDnnExprConstant& constant : *lane.constants) {
    if (constant.lt.get_id() != v.get_id()) continue;
    value = constant.data;
    return true;
  }
  return false;
}

// The comparison of two FLOAT32 words by their bits, the reference the key above computes: a NaN has |bits| above
// 0x7F800000, and every other word orders by its sign-magnitude integer, the two zeros equal.
bool oneDnnHostCompare(kernelspec::ExprOp op, float a, float b) {
  uint32_t x = 0;
  uint32_t y = 0;
  std::memcpy(&x, &a, sizeof(x));
  std::memcpy(&y, &b, sizeof(y));
  const auto isNan = [](uint32_t bits) { return (bits & 0x7FFFFFFFu) > 0x7F800000u; };
  const auto order = [](uint32_t bits) {
    const int64_t magnitude = static_cast<int64_t>(bits & 0x7FFFFFFFu);
    return (bits & 0x80000000u) != 0u ? -magnitude : magnitude;
  };
  const bool ordered = !isNan(x) && !isNan(y);
  switch (op) {
    case kernelspec::ExprOp::CMP_LT: return ordered && order(x) < order(y);
    case kernelspec::ExprOp::CMP_LE: return ordered && order(x) <= order(y);
    case kernelspec::ExprOp::CMP_GT: return ordered && order(x) > order(y);
    case kernelspec::ExprOp::CMP_GE: return ordered && order(x) >= order(y);
    case kernelspec::ExprOp::CMP_EQ: return ordered && order(x) == order(y);
    case kernelspec::ExprOp::CMP_NE: return !(ordered && order(x) == order(y));
    default: break;
  }
  THROW_EXCEPTION("OneDnnGraphKernelExprLane: a host comparison was asked for an op that is not a comparison");
  return false;
}

// The number a boolean `b` is (a comparison's or a logical op's result, or a BOOL slot input, which the lane holds as a
// Graph boolean): native's bool-to-number conversion, 1 or 0, as Select(b, 1, 0) at b's own dims. Any other value is
// returned unchanged.
OdValue oneDnnBooleanAsNumber(OneDnnExprLane& lane, const OdValue& b) {
  if (b.get_data_type() != dg::logical_tensor::data_type::boolean) return b;
  return oneDnnConvertSelect(lane, b, requestF32(lane, 1.0f), requestF32(lane, 0.0f));
}

OneDnnCompareKey oneDnnCompareKeyOf(OneDnnExprLane& lane, const OdValue& operand, const char* label) {
  using K = dg::op::kind;
  const auto c = [&](float value) { return requestF32(lane, value); };
  float held = 0.0f;
  if (oneDnnConstantValue(lane, operand, held)) {
    uint32_t bits = 0;
    std::memcpy(&bits, &held, sizeof(bits));
    const float factor = (bits & 0x80000000u) != 0u ? -1.0f : 1.0f;
    return {c(factor * static_cast<float>((bits >> 16) & 0x7FFFu)), c(factor * static_cast<float>(bits & 0xFFFFu)),
            c((bits & 0x7FFFFFFFu) > 0x7F800000u ? 1.0f : 0.0f)};
  }
  const OneDnnWordHalves halves = oneDnnWordHalves(lane, oneDnnWordOperand(lane, operand, label), label);
  const auto binary = [&](K kind, const OdValue& a, const OdValue& b) {
    return oneDnnConvertBinary(lane, kind, a, b, label);
  };
  const OdValue sign =
      oneDnnConvertSelect(lane, oneDnnConvertAtLeast(lane, halves.high, c(32768.0f)), c(1.0f), c(0.0f));
  const OdValue factor = binary(K::Subtract, c(1.0f), binary(K::Multiply, sign, c(2.0f)));
  const OdValue magnitudeHigh = binary(K::Subtract, halves.high, binary(K::Multiply, sign, c(32768.0f)));
  return {binary(K::Multiply, magnitudeHigh, factor), binary(K::Multiply, halves.low, factor),
          oneDnnNanMarkOfHalves(lane, halves)};
}

// The boolean `a op b` for a comparison `op`, at broadcastDims(a, b).
OdValue oneDnnExactCompare(OneDnnExprLane& lane, kernelspec::ExprOp op, const OdValue& a, const OdValue& b) {
  using K = dg::op::kind;
  const char* label = "kexpr_compare";
  const auto c = [&](float value) { return requestF32(lane, value); };
  const dg::logical_tensor::dims outDims = broadcastDims(a.get_dims(), b.get_dims());
  // A boolean operand is compared as native compares a bool: as its number, 1 or 0 (oneDnnBooleanAsNumber), whose
  // FLOAT32 word the keys below read like any other.
  const OdValue an = oneDnnBooleanAsNumber(lane, a);
  const OdValue bn = oneDnnBooleanAsNumber(lane, b);
  OdValue truth;
  float heldA = 0.0f;
  float heldB = 0.0f;
  if (oneDnnConstantValue(lane, an, heldA) && oneDnnConstantValue(lane, bn, heldB)) {
    // Two lane constants: the answer is the host's comparison of their held words.
    truth = c(oneDnnHostCompare(op, heldA, heldB) ? 1.0f : 0.0f);
  } else {
    const OneDnnCompareKey ka = oneDnnCompareKeyOf(lane, an, label);
    const OneDnnCompareKey kb = oneDnnCompareKeyOf(lane, bn, label);
    const auto binary = [&](K kind, const OdValue& x, const OdValue& y) {
      return oneDnnConvertBinary(lane, kind, x, y, label);
    };
    const auto t = [&](const OdValue& x, const OdValue& y) {
      return oneDnnConvertSelect(lane, oneDnnConvertAtLeast(lane, x, y), c(1.0f), c(0.0f));
    };
    const OdValue geH = t(ka.high, kb.high);
    const OdValue leH = t(kb.high, ka.high);
    const OdValue eqH = binary(K::Multiply, geH, leH);
    const OdValue geAB = binary(K::Add, binary(K::Subtract, geH, eqH), binary(K::Multiply, eqH, t(ka.low, kb.low)));
    const OdValue geBA = binary(K::Add, binary(K::Subtract, leH, eqH), binary(K::Multiply, eqH, t(kb.low, ka.low)));
    const OdValue ordered =
        binary(K::Multiply, binary(K::Subtract, c(1.0f), ka.nan), binary(K::Subtract, c(1.0f), kb.nan));
    switch (op) {
      case kernelspec::ExprOp::CMP_GE: truth = binary(K::Multiply, geAB, ordered); break;
      case kernelspec::ExprOp::CMP_LE: truth = binary(K::Multiply, geBA, ordered); break;
      case kernelspec::ExprOp::CMP_GT: truth = binary(K::Multiply, binary(K::Subtract, c(1.0f), geBA), ordered); break;
      case kernelspec::ExprOp::CMP_LT: truth = binary(K::Multiply, binary(K::Subtract, c(1.0f), geAB), ordered); break;
      case kernelspec::ExprOp::CMP_EQ: truth = binary(K::Multiply, binary(K::Multiply, geAB, geBA), ordered); break;
      case kernelspec::ExprOp::CMP_NE:
        truth = binary(K::Subtract, c(1.0f), binary(K::Multiply, binary(K::Multiply, geAB, geBA), ordered));
        break;
      default:
        THROW_EXCEPTION("OneDnnGraphKernelExprLane: oneDnnExactCompare was asked for an op that is not a comparison");
    }
    // A 0-d operand was read at [1] (oneDnnWordOperand); the comparison keeps its operands' own broadcast shape.
    if (truth.get_dims() != outDims) truth = oneDnnConvertReshape(lane, truth, outDims);
  }
  OdValue out = freshShaped(lane, dg::logical_tensor::data_type::boolean, outDims);
  appendOp(lane, K::GreaterEqual, {truth, c(0.5f)}, {out}, label, /*broadcast=*/true);
  return out;
}

// The ops that read a boolean operand as its 0 / 1: every comparison (oneDnnExactCompare), AND / OR / NOT
// (kexprLogical), and TRUTH, whose composition is CMP_NE(x, 0).
bool oneDnnReadsBooleanOperands(kernelspec::ExprOp op) {
  using kernelspec::ExprOp;
  switch (op) {
    case ExprOp::CMP_LT:
    case ExprOp::CMP_LE:
    case ExprOp::CMP_GT:
    case ExprOp::CMP_GE:
    case ExprOp::CMP_EQ:
    case ExprOp::CMP_NE:
    case ExprOp::AND:
    case ExprOp::OR:
    case ExprOp::NOT:
    case ExprOp::TRUTH:
      return true;
    default:
      return false;
  }
}

// A boolean op (a comparison, AND, OR or NOT) is admitted wherever emission can read its operands and a reader takes
// its boolean.
//   * Operands: the type the typed walk holds each in (ADR-0161; requireHeldValueType holds every emitted value to
//     it, so it is the type emission finds on the value): a position, which this lane carries as an exact f32
//     integer, reads as FLOAT32, and a node the plan types nothing for reads as the lane's compute. A BOOL operand
//     is read as its 0 / 1 (oneDnnBooleanAsNumber, Select(b, 1, 0)), which needs no measured form; every other
//     operand through its FLOAT32 word, which oneDnnWordReadRejection answers as oneDnnWordOperand would. A select's
//     raw predicate (a BOOL, HALF or BFLOAT16 condition read unwidened) is one such operand.
//   * Readers: a Select's condition, a declared output (a BOOL slot output, an expanded BELOW's mask), and an operand
//     of another boolean op (oneDnnReadsBooleanOperands), which reads it as its 0 / 1. TypeCast takes f32 / bf16 /
//     f16 only, so no other op reads a boolean.
kernelspec::RouteVerdict admitOneDnnCompare(const OneDnnExprLane& lane, const kernelspec::ExprNode& node) {
  using kernelspec::ExprOp;
  if (lane.exprGraph == nullptr)
    return kernelspec::RouteVerdict::decline(kernelspec::RouteCause::PRIMITIVE_ADMISSION,
                                             "a comparison is admitted by its readers, and no expression graph is bound");
  const std::vector<kernelspec::ExprNode>& nodes = lane.exprGraph->nodes();
  // The node's index in the bound graph (the lowering hands the admission the graph's own node, as MlxExprLane's
  // nodeIndexOf relies on), or -1 for a node that is not one of them.
  int32_t self = -1;
  if (!nodes.empty() && &node >= nodes.data() && &node < nodes.data() + nodes.size())
    self = static_cast<int32_t>(&node - nodes.data());
  if (self < 0)
    return kernelspec::RouteVerdict::decline(kernelspec::RouteCause::PRIMITIVE_ADMISSION,
                                             "a comparison is admitted by its readers, and this node is not in the bound graph");
  for (const kernelspec::ExprNode& consumer : nodes) {
    if (consumer.a != self && consumer.b != self && consumer.c != self) continue;
    if (consumer.op == ExprOp::SELECT && consumer.a == self && consumer.b != self && consumer.c != self) continue;
    if (oneDnnReadsBooleanOperands(consumer.op)) continue;
    return kernelspec::RouteVerdict::decline(
        kernelspec::RouteCause::PRIMITIVE_ADMISSION,
        std::string("oneDNN Graph reads a boolean only as a Select condition, a stored output or an operand of a "
                    "comparison or logical op (its 0 / 1; TypeCast takes f32 / bf16 / f16), and this boolean is "
                    "read by ") +
            kernelspec::exprOpName(consumer.op));
  }
  const kernelspec::ExprTypedWalk& walk = kernelspec::activeExprTypedWalkSlot();
  if (walk.graph != lane.exprGraph || walk.plan == nullptr)
    return kernelspec::RouteVerdict::decline(
        kernelspec::RouteCause::PRIMITIVE_ADMISSION,
        "a comparison is admitted over the types the typed walk holds its operands in, and no typed walk of this "
        "graph is bound");
  // NOT reads one operand; every other boolean op reads two.
  const int32_t operands[2] = {node.a, node.op == ExprOp::NOT ? -1 : node.b};
  for (const int32_t child : operands) {
    if (child < 0) continue;
    const bool position = static_cast<size_t>(child) < walk.plan->positionValue.size() &&
                          walk.plan->positionValue[static_cast<size_t>(child)] != 0;
    DataType held = position ? DataType::FLOAT32 : walk.plan->heldTypeOf(child);
    if (held == DataType::UNKNOWN) held = lane.boundCompute();
    // A BOOL operand is read as its 0 / 1 (oneDnnBooleanAsNumber), a Select of two constants on any build.
    if (held == DataType::BOOL) continue;
    const std::string why = oneDnnWordReadRejection(held);
    if (!why.empty())
      return kernelspec::RouteVerdict::decline(kernelspec::RouteCause::PRIMITIVE_DTYPE,
                                               why + ", so the " + kernelspec::exprOpName(node.op) +
                                                   " is not on this lane's op list");
  }
  return kernelspec::RouteVerdict();
}

template <kernelspec::ExprOp Op>
OdValue kexprCompare(OneDnnExprLane& lane, const OdArgs& args) {
  return oneDnnExactCompare(lane, Op, *args.a, *args.b);
}

using OdStatement = OdValue (*)(OneDnnExprLane&, const OdArgs&);

OdStatement compareStatement(kernelspec::ExprOp op) {
  switch (op) {
    case kernelspec::ExprOp::CMP_LT: return kexprCompare<kernelspec::ExprOp::CMP_LT>;
    case kernelspec::ExprOp::CMP_LE: return kexprCompare<kernelspec::ExprOp::CMP_LE>;
    case kernelspec::ExprOp::CMP_GT: return kexprCompare<kernelspec::ExprOp::CMP_GT>;
    case kernelspec::ExprOp::CMP_GE: return kexprCompare<kernelspec::ExprOp::CMP_GE>;
    case kernelspec::ExprOp::CMP_EQ: return kexprCompare<kernelspec::ExprOp::CMP_EQ>;
    case kernelspec::ExprOp::CMP_NE: return kexprCompare<kernelspec::ExprOp::CMP_NE>;
    default: break;
  }
  THROW_EXCEPTION("OneDnnGraphKernelExprLane: compareStatement was asked for an op that is not a comparison");
  return nullptr;
}

// The f32 0 / 1 truth of a logical op's operand, native's (a value is true where it is not 0: exprLogical, exprNot): a
// boolean's own number (oneDnnBooleanAsNumber); a number's is the comparison x != 0 over its FLOAT32 word
// (oneDnnExactCompare: a NaN is true, both zeros false), never the number itself, so every key is exactly 0 or 1.
OdValue oneDnnLogicalKey(OneDnnExprLane& lane, const OdValue& x) {
  const OdValue truth = x.get_data_type() == dg::logical_tensor::data_type::boolean
                            ? x
                            : oneDnnExactCompare(lane, kernelspec::ExprOp::CMP_NE, x, requestF32(lane, 0.0f));
  return oneDnnBooleanAsNumber(lane, truth);
}

// AND, OR and NOT (unit (iii), ADR-0201 Decision 7 item 10). oneDNN Graph has no LogicalAnd, LogicalOr or LogicalNot;
// over {0, 1} keys (oneDnnLogicalKey) each is exact f32 arithmetic on 0 and 1: AND = a b, OR = a + b - a b,
// NOT = 1 - a. The boolean is GreaterEqual(truth, 0.5), as every comparison's is.
template <kernelspec::ExprOp Op>
OdValue kexprLogical(OneDnnExprLane& lane, const OdArgs& args) {
  using K = dg::op::kind;
  const char* label = "kexpr_logical";
  const auto c = [&](float value) { return requestF32(lane, value); };
  const auto binary = [&](K kind, const OdValue& x, const OdValue& y) {
    return oneDnnConvertBinary(lane, kind, x, y, label);
  };
  const OdValue ka = oneDnnLogicalKey(lane, *args.a);
  dg::logical_tensor::dims outDims = args.a->get_dims();
  OdValue truth;
  if (Op == kernelspec::ExprOp::NOT) {
    truth = binary(K::Subtract, c(1.0f), ka);
  } else {
    const OdValue kb = oneDnnLogicalKey(lane, *args.b);
    outDims = broadcastDims(args.a->get_dims(), args.b->get_dims());
    const OdValue both = binary(K::Multiply, ka, kb);
    truth = Op == kernelspec::ExprOp::AND ? both : binary(K::Subtract, binary(K::Add, ka, kb), both);
  }
  // A constant's 0-d key broadcasts against a key at the operand's dims; the boolean keeps the operands' own shape.
  if (truth.get_dims() != outDims) truth = oneDnnConvertReshape(lane, truth, outDims);
  OdValue out = freshShaped(lane, dg::logical_tensor::data_type::boolean, outDims);
  appendOp(lane, K::GreaterEqual, {truth, c(0.5f)}, {out}, label, /*broadcast=*/true);
  return out;
}

OdStatement logicalStatement(kernelspec::ExprOp op) {
  switch (op) {
    case kernelspec::ExprOp::AND: return kexprLogical<kernelspec::ExprOp::AND>;
    case kernelspec::ExprOp::OR: return kexprLogical<kernelspec::ExprOp::OR>;
    case kernelspec::ExprOp::NOT: return kexprLogical<kernelspec::ExprOp::NOT>;
    default: break;
  }
  THROW_EXCEPTION("OneDnnGraphKernelExprLane: logicalStatement was asked for an op that is not AND, OR or NOT");
  return nullptr;
}

// The bf16/f16 value of FLOAT32 `v` from v's own bytes, with no TypeCast: native's narrowing (types/bfloat16.h
// operator=(float); types/float16.h cpu_float2ihalf_rn; the canonical NaN per ADR-0154) on every class, written once
// over the type's format `fmt`. Every value is an integer below 2^24 held in f32, a power-of-two scaling, or a
// comparison of two, so every step is exact:
//   * v's bytes [b0, b1, b2, b3] (a u8 [..., 4] view, Dequantize at scale 1) give the word's halves L = b0 + 256 b1
//     and U = b2 + 256 b3; U >= 0x8000 is the sign, Umag = U less it, E = floor(Umag / 128) is FLOAT32's exponent
//     field and M = (Umag - 128 E) 2^16 + L its mantissa (below 2^23).
//   * |v| >= T, for a FLOAT32 magnitude pattern T with fields (Te, Tm), reads (E - Te) 2^23 + (M - Tm) >= 0: the
//     product is a power-of-two scaling of an integer below 2^8, and the sum is exact when E = Te and otherwise an
//     integer at least 1 (or at most -1) before rounding, which rounding keeps on its side of 0.
//   * A normal result rounds to nearest, ties to even, at d = 23 - t (t mantissa bits): K = floor(M / 2^d),
//     R = M - 2^d K, lsb = K - 2 floor(K / 2), carry = [R + lsb >= 2^(d - 1) + 1], and the magnitude code is
//     (E - (127 - bias)) 2^t + K + carry; a carry out of the mantissa lands on the next exponent, the largest finite
//     value's on infinity. A format with FLOAT32's exponent field (BFLOAT16) needs nothing more: its subnormals are
//     FLOAT32's, and its overflow is that carry.
//   * Otherwise (HALF): below the smallest normal 2^(1 - bias) the code is Round(|v| 2^(bias - 1 + t)), |v|
//     assembled from v's bytes with the sign bit cleared (stored with Quantize through a u8 [..., 4] view of a fresh
//     f32): the scaling is exact and Round is round-half-even, exactly the narrowing's rounding at that scale (2^-25
//     and below round to 0; a code carried to 2^t is the smallest normal's). From fmt.overflowMagnitude up the code
//     is infinity's.
//   * The sign adds 0x8000; every NaN (|v| > 0x7F800000) is fmt.nanCode, sign and payload dropped.
//   * The code's bytes [code - 256 hi, hi], hi = floor(code / 256), stored with Quantize through a u8 [..., 2] view
//     of the result. Every floor is oneDnnConvertFloor's, which never ties.
// A value produced in the slot is read through its own exact copy, so no op reads it both directly and through a
// view (oneDnnCheckBoundaryUnits); without an exact copy the slot declines (OneDnnNarrowFloatCopyLimit).
static OdValue oneDnnAssembledNarrow(OneDnnExprLane& lane, const OdValue& v, const OneDnnSixteenBitFormat& fmt,
                                     const char* label) {
  using K = dg::op::kind;
  const auto f32 = dg::logical_tensor::data_type::f32;
  const auto c = [&](float value) { return requestF32(lane, value); };
  const auto binary = [&](K kind, const OdValue& a, const OdValue& b) {
    return oneDnnConvertBinary(lane, kind, a, b, label);
  };
  const auto floorOf = [&](const OdValue& n, int shift) { return oneDnnConvertFloor(lane, n, shift, label); };
  OdValue source = v;
  if (oneDnnViewReadNeedsCopy(lane, v)) {
    std::string reason;
    source = materializeOutput(lane, v, v.get_dims(), /*borrowed=*/true, reason);
    if (!reason.empty()) throw OneDnnNarrowFloatCopyLimit(reason);
  }
  const dg::logical_tensor::dims dims = v.get_dims();
  dg::logical_tensor::dims wordDims = dims;
  wordDims.push_back(4);
  OdValue bytes = freshShaped(lane, f32, wordDims);
  appendScaleOneQuantStep(lane, K::Dequantize, oneDnnByteView(lane, source), bytes, "kexpr_exact_narrow_word_bytes");
  dg::logical_tensor::dims pairDims = dims;
  pairDims.push_back(2);
  pairDims.push_back(2);
  const OdValue pairs = oneDnnConvertReshape(lane, bytes, pairDims);
  // [L, U]: each half's low byte plus 256 times its high byte.
  const OdValue halfWords = binary(K::Add, oneDnnConvertByte(lane, pairs, 0),
                                   binary(K::Multiply, oneDnnConvertByte(lane, pairs, 1), c(256.0f)));
  dg::logical_tensor::dims halfDims = dims;
  halfDims.push_back(2);
  const OdValue halves = oneDnnConvertReshape(lane, halfWords, halfDims);
  const OdValue low = oneDnnConvertByte(lane, halves, 0);
  const OdValue high = oneDnnConvertByte(lane, halves, 1);
  const OdValue negative = oneDnnConvertAtLeast(lane, high, c(32768.0f));
  const OdValue magnitudeHigh = binary(K::Subtract, high, oneDnnConvertSelect(lane, negative, c(32768.0f), c(0.0f)));
  const OdValue exponent = floorOf(magnitudeHigh, 7);
  const OdValue mantissa = binary(
      K::Add,
      binary(K::Multiply, binary(K::Subtract, magnitudeHigh, binary(K::Multiply, exponent, c(128.0f))), c(65536.0f)),
      low);
  const auto atLeastMagnitude = [&](uint32_t pattern) {
    const OdValue exponentGap =
        binary(K::Multiply, binary(K::Subtract, exponent, c(static_cast<float>(pattern >> 23))), c(8388608.0f));
    const OdValue mantissaGap = binary(K::Subtract, mantissa, c(static_cast<float>(pattern & 0x7FFFFFu)));
    return oneDnnConvertAtLeast(lane, binary(K::Add, exponentGap, mantissaGap), c(0.0f));
  };
  const int t = fmt.mantissaBits;
  const int drop = 23 - t;
  const OdValue kept = floorOf(mantissa, drop);
  const OdValue rest = binary(K::Subtract, mantissa, binary(K::Multiply, kept, c(std::ldexp(1.0f, drop))));
  const OdValue lsb = binary(K::Subtract, kept, binary(K::Multiply, floorOf(kept, 1), c(2.0f)));
  const OdValue carry = oneDnnConvertSelect(
      lane, oneDnnConvertAtLeast(lane, binary(K::Add, rest, lsb), c(std::ldexp(1.0f, drop - 1) + 1.0f)), c(1.0f),
      c(0.0f));
  OdValue code = binary(
      K::Add,
      binary(K::Add,
             binary(K::Multiply, binary(K::Subtract, exponent, c(static_cast<float>(fmt.exponentShift()))),
                    c(std::ldexp(1.0f, t))),
             kept),
      carry);
  if (fmt.exponentShift() != 0) {
    const OdValue signClear =
        binary(K::Multiply, oneDnnConvertSelect(lane, negative, c(1.0f), c(0.0f)), oneDnnConvertQuad(lane, 0x80000000u));
    OdValue magnitude = freshLike(lane, v, f32);
    appendScaleOneQuantStep(lane, K::Quantize, binary(K::Subtract, bytes, signClear), oneDnnByteView(lane, magnitude),
                            "kexpr_exact_narrow_magnitude");
    dg::logical_tensor::dims columnDims = dims;
    columnDims.push_back(1);
    const OdValue subnormal = oneDnnConvertReshape(
        lane,
        oneDnnConvertUnary(lane, K::Round, binary(K::Multiply, magnitude, c(std::ldexp(1.0f, fmt.bias - 1 + t))),
                           label),
        columnDims);
    code = oneDnnConvertSelect(lane, atLeastMagnitude(static_cast<uint32_t>(128 - fmt.bias) << 23), code, subnormal);
    code = oneDnnConvertSelect(lane, atLeastMagnitude(fmt.overflowMagnitude),
                               c(static_cast<float>(fmt.infinityCode)), code);
  }
  code = binary(K::Add, code, oneDnnConvertSelect(lane, negative, c(32768.0f), c(0.0f)));
  code = oneDnnConvertSelect(lane, atLeastMagnitude(0x7F800001u), c(static_cast<float>(fmt.nanCode)), code);
  const OdValue hi = floorOf(code, 8);
  const OdValue lo = binary(K::Subtract, code, binary(K::Multiply, hi, c(256.0f)));
  OdValue out = freshLike(lane, v, fmt.dtype);
  appendScaleOneQuantStep(lane, K::Quantize, oneDnnConvertConcatLast(lane, lo, hi), oneDnnByteView(lane, out),
                          "kexpr_exact_narrow_store");
  return out;
}

// The bf16/f16 `dtype` value of FLOAT32 `v`, every bit exactly native's narrowing. HALF, and BFLOAT16 where no TypeCast
// form suffices, narrow through the byte form over the type's format (oneDnnAssembledNarrow). BFLOAT16 otherwise takes
// the bare TypeCast where the facts say it is exact, or the TypeCast's bytes (read through a u8 view, Dequantize at
// scale 1) patched for the classes it gets wrong and stored with Quantize through a u8 view of the result, which no op
// writes otherwise:
//   * below the smallest normal 2^-126: the magnitude word is m = Round(|v| * 2^133) (two exact power-of-two scalings,
//     2^66 then 2^67; m <= 0x80, the smallest normal): Round is round-half-even, exactly the narrowing's rounding at
//     that scale. The high byte is 0x80 when v is negative or -0, read from 1 / v < 0 (1 / -0 = -Inf).
//   * NaN: the canonical NaN bytes.
OdValue oneDnnExactNarrow(OneDnnExprLane& lane, const OdValue& v, dg::logical_tensor::data_type dtype,
                          const char* label) {
  using K = dg::op::kind;
  const auto f32 = dg::logical_tensor::data_type::f32;
  const OneDnnConvertPlan& plan = oneDnnRequireExactConvert(dtype, /*widen=*/false);
  // Each narrow value this function returns names its f32 source (OneDnnExprLane::exactNarrowSources).
  const auto narrowed = [&](const OdValue& result) -> OdValue {
    lane.exactNarrowSources[result.get_id()] = v;
    return result;
  };
  if (plan.narrowAssemble) return narrowed(oneDnnAssembledNarrow(lane, v, oneDnnSixteenBitFormat(dtype), label));
  // Only BFLOAT16 reaches the TypeCast: HALF narrows through its byte form alone (oneDnnConvertPlan).
  if (dtype != dg::logical_tensor::data_type::bf16)
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: a HALF narrowing reached the TypeCast form");
  OdValue cast = freshLike(lane, v, dtype);
  appendOp(lane, K::TypeCast, {v}, {cast}, label, /*broadcast=*/false);
  if (plan.narrowBare) return narrowed(cast);
  const dg::logical_tensor::dims dims = v.get_dims();
  dg::logical_tensor::dims columnDims = dims;
  columnDims.push_back(1);
  dg::logical_tensor::dims byteDims = dims;
  byteDims.push_back(2);
  OdValue bytes = freshShaped(lane, f32, byteDims);
  appendScaleOneQuantStep(lane, K::Dequantize, oneDnnByteView(lane, cast), bytes, "kexpr_exact_narrow_bytes");
  const OdValue column = oneDnnConvertReshape(lane, v, columnDims);
  OdValue result = bytes;
  if (plan.narrowSmall) {
    const OdValue magnitude = oneDnnConvertUnary(lane, K::Abs, column, "kexpr_exact_narrow_abs");
    const OdValue scaled = oneDnnConvertBinary(
        lane, K::Multiply,
        oneDnnConvertBinary(lane, K::Multiply, magnitude, requestF32Bits(lane, 0x60800000u), "kexpr_exact_narrow_scale"),
        requestF32Bits(lane, 0x61000000u), "kexpr_exact_narrow_scale");
    const OdValue word = oneDnnConvertUnary(lane, K::Round, scaled, "kexpr_exact_narrow_round");
    const OdValue reciprocal =
        oneDnnConvertBinary(lane, K::Divide, requestF32(lane, 1.0f), column, "kexpr_exact_narrow_sign");
    const OdValue signByte = oneDnnConvertSelect(lane, oneDnnConvertAtLeast(lane, reciprocal, requestF32(lane, 0.0f)),
                                                 requestF32(lane, 0.0f), requestF32(lane, 128.0f));
    const OdValue smallBytes = oneDnnConvertConcatLast(lane, word, signByte);
    const OdValue normal = oneDnnConvertAtLeast(lane, magnitude, requestF32Bits(lane, 0x00800000u));
    result = oneDnnConvertSelect(lane, normal, result, smallBytes);
  }
  if (plan.narrowSmall || plan.narrowNan) {
    // A NaN takes the canonical NaN's bytes (the NaN patch, where the TypeCast loses a NaN) or the TypeCast's own (a
    // NaN for a NaN where only the small-value patch applies), whatever the small-value patch's comparisons answered
    // for it: the test is v's NaN
    // mark (oneDnnNanMark), read from v's word, never a comparison of v.
    OdValue nanBytes = bytes;
    if (plan.narrowNan) {
      const uint16_t canonical = kernelspec::elementTypeInfo(DataType::BFLOAT16).canonicalNanBits;
      nanBytes = oneDnnConvertPair(lane, static_cast<uint8_t>(canonical & 0xFFu),
                                   static_cast<uint8_t>((canonical >> 8) & 0xFFu));
    }
    const OdValue nanColumn = oneDnnConvertReshape(lane, oneDnnNanMark(lane, v, "kexpr_exact_narrow_nan"), columnDims);
    result = oneDnnConvertSelect(lane, oneDnnConvertAtLeast(lane, nanColumn, requestF32(lane, 1.0f)), nanBytes, result);
  }
  OdValue out = freshLike(lane, v, dtype);
  appendScaleOneQuantStep(lane, K::Quantize, result, oneDnnByteView(lane, out), "kexpr_exact_narrow_store");
  return narrowed(out);
}

// The FLOAT32 value native's STORAGE_ROUND gives `v`: widen(narrow(v)), `v` rounded onto `dtype`'s grid and held as
// FLOAT32 (CpuKernelExprLane::kexprStorageRound). The two exact forms composed, so each adds ops only for the classes
// the facts mark inexact in its own direction, and the TypeCast pair alone where both are exact.
OdValue oneDnnExactGrid(OneDnnExprLane& lane, const OdValue& v, dg::logical_tensor::data_type dtype) {
  return oneDnnExactWiden(lane, oneDnnExactNarrow(lane, v, dtype, "kexpr_storage_round_narrow"),
                          "kexpr_storage_round_widen");
}

// RINT -> Round. The vendor's single-op Round pattern (oneDNN 3.8.1 src/graph/backend/dnnl/patterns/
// single_op_pattern.cpp, eltwise_fwd_pass) accepts Round only for an f32 input, so a bf16 / f16 compute row widens
// into f32, rounds, and narrows back through the exact conversion forms (oneDnnExactWiden / oneDnnExactNarrow): the
// rounded value of a bf16 / f16 operand is an integer its own type holds, so the narrowing rounds nothing and keeps
// the sign of a zero. Declined only where this build has no exact form for the conversion (oneDnnExactConvertLimit).
kernelspec::RouteVerdict admitOneDnnRound(const OneDnnExprLane& lane, const kernelspec::ExprNode&) {
  if (lane.compute == dg::logical_tensor::data_type::f32) return kernelspec::RouteVerdict();
  const std::string& limit = oneDnnExactConvertLimit(lane.compute);
  if (limit.empty()) return kernelspec::RouteVerdict();
  return kernelspec::RouteVerdict::decline(kernelspec::RouteCause::PRIMITIVE_DTYPE,
                                           "oneDNN Graph's Round accepts only an f32 input, and " + limit);
}

OdValue kexprRint(OneDnnExprLane& lane, const OdArgs& args) {
  if (lane.compute == dg::logical_tensor::data_type::f32)
    return emitUnary(lane, args, dg::op::kind::Round, oneDnnUnaryLabel(dg::op::kind::Round));
  const OdValue wide = oneDnnExactWiden(lane, *args.a, "kexpr_rint_widen");
  const OdValue rounded = oneDnnConvertUnary(lane, dg::op::kind::Round, wide, oneDnnUnaryLabel(dg::op::kind::Round));
  return oneDnnExactNarrow(lane, rounded, lane.compute, "kexpr_rint_narrow");
}

static const char* oneDnnMovedTypeName(dg::logical_tensor::data_type dtype) {
  return dtype == dg::logical_tensor::data_type::bf16  ? "BFLOAT16"
         : dtype == dg::logical_tensor::data_type::f16 ? "HALF"
                                                        : "FLOAT32";
}

// Whether oneDNN Graph runs a non-reorder op (StaticReshape, StaticTranspose, Select, ...) over `dtype` on this
// build. Its dtype_check_pass (oneDNN 3.8.1 src/graph/backend/dnnl/patterns/data_type_check_pass.hpp) puts every op
// whose input or output holds a type the CPU has no native support for (platform.cpp get_dtype_support_status: f16
// needs avx512_core_fp16 or avx2_vnni_2, bf16 avx512_core or avx2_vnni_2) into an unsupported partition whatever
// the op's kind, the reorder types (Reorder, TypeCast, Quantize, Dequantize) excepted. The answer is per dtype, so
// the one non-reorder op oneDnnBf16F16CopyFacts measures (StaticReshape: a supported partition at all) answers it
// for every kind. f32 and every other type this lane holds are not checked by that pass.
static bool oneDnnNonReorderOpsHold(dg::logical_tensor::data_type dtype) {
  if (dtype != dg::logical_tensor::data_type::bf16 && dtype != dg::logical_tensor::data_type::f16) return true;
  return oneDnnBf16F16CopyFacts(dtype).staticReshapeKernel;
}

// The layout ops (PERMUTE, PREFIX, RESHAPE, SELECT) move values and compute nothing, so each emission must return
// every bit pattern of the value unchanged: the sign of a zero, a denormal and a NaN payload included.
enum class OneDnnLayoutMove { TRANSPOSE, RESHAPE, SELECT };

// Whether layout op `move` over a `dtype` value is emitted through the f32 carrier: TypeCast to f32 (a reorder
// type, exempt from the vendor's dtype check, oneDnnNonReorderOpsHold), the op over f32, and TypeCast back (ADR-0184
// decision 2: a dtype the vendor op lacks is cast in the translation). Because the op is a move, either form is
// emitted only where it is measured to return every bit pattern unchanged on this build: the op over the type itself
// (oneDnnCopyFacts' staticTranspose/staticReshape, oneDnnLayoutMoveFacts' nativeSelect) or the whole carrier
// (oneDnnLayoutMoveFacts' carried*). A round trip through f32 is not assumed to be a move: the narrowing TypeCast
// pins every NaN to the canonical NaN and has its own signed-zero and denormal conventions
// (oneDnnTypeCastNarrowUnavailable), all of which a move must keep. With no exact form the vendor moves no such value
// here: a typed library limit (OneDnnNarrowFloatCopyLimit, answered by probeEmission's oneDnnCopyLimitVerdict, so the
// slot runs on another lane or as its native op), never an emission defect and never a changed bit. Other types keep
// their own routes (s8/u8 reshape through the scale-1 quant steps in tokenReshape).
//
// Which carrier a move takes (oneDnnLayoutCarrierFor): NONE (the op over the type itself, measured exact), TYPECAST
// (the f32 carrier above, measured exact as a whole), or WORD: the value's two bytes as one f32 integer word
// w = lo + 256 hi (oneDnnWordCarrierWiden), the op over f32, and the bytes of w stored back (oneDnnWordCarrierNarrow).
// Every 16-bit pattern is a distinct integer below 2^16, so WORD reads no TypeCast and no conversion fact: only the
// scale-1 u8 Dequantize/Quantize (oneDnnQuantizedCopyExact) and the f32 move (oneDnnF32CopyFacts' staticTranspose /
// staticReshape, the f32 oneDnnLayoutMoveFacts' nativeSelect), each measured. The exact conversion forms
// (oneDnnExactWiden / oneDnnExactNarrow) are not a carrier: they are native's numeric conversion, which pins every NaN
// to the canonical NaN, while a move keeps its payload.
enum class OneDnnLayoutCarrier { NONE, TYPECAST, WORD };

static OneDnnLayoutCarrier oneDnnLayoutCarrierFor(dg::logical_tensor::data_type dtype, OneDnnLayoutMove move) {
  const bool narrow = dtype == dg::logical_tensor::data_type::bf16 || dtype == dg::logical_tensor::data_type::f16;
  if (!narrow && dtype != dg::logical_tensor::data_type::f32) return OneDnnLayoutCarrier::NONE;
  const char* moveName = move == OneDnnLayoutMove::TRANSPOSE ? "StaticTranspose"
                         : move == OneDnnLayoutMove::RESHAPE ? "StaticReshape"
                                                             : "Select";
  const OneDnnCopyFormFacts& copy = narrow ? oneDnnBf16F16CopyFacts(dtype) : oneDnnF32CopyFacts();
  const OneDnnLayoutMoveFacts& moves = oneDnnLayoutMoveFacts(dtype);
  const std::string measured = "oneDnnCopyFacts: " + copy.detail + "; oneDnnLayoutMoveFacts: " + moves.detail;
  std::string reasons;
  if (!narrow || oneDnnNonReorderOpsHold(dtype)) {
    const bool exact = move == OneDnnLayoutMove::TRANSPOSE ? copy.staticTranspose
                       : move == OneDnnLayoutMove::RESHAPE ? copy.staticReshape
                                                           : moves.nativeSelect;
    if (exact) return OneDnnLayoutCarrier::NONE;
    if (!narrow)
      throw OneDnnNarrowFloatCopyLimit(std::string("oneDNN Graph has no measured bit-exact ") + moveName + " of a " +
                                       oneDnnMovedTypeName(dtype) + " value on this build (" + measured + ")");
    reasons = std::string("no measured bit-exact ") + moveName + " of it (" + measured + ")";
  } else {
    reasons = std::string("no non-reorder op holds it (oneDnnBf16F16CopyFacts: ") +
              oneDnnBf16F16CopyFacts(dtype).detail + ")";
  }
  if (oneDnnTypeCastNarrowUnavailable(dtype)) {
    reasons += std::string("; no TypeCast runs for it (") + oneDnnTypeCastNarrowFailureReason(dtype) + ")";
  } else {
    const bool carriedExact = move == OneDnnLayoutMove::TRANSPOSE ? moves.carriedTranspose
                              : move == OneDnnLayoutMove::RESHAPE ? moves.carriedReshape
                                                                  : moves.carriedSelect;
    if (carriedExact) return OneDnnLayoutCarrier::TYPECAST;
    reasons += std::string("; its f32 carrier (TypeCast, ") + moveName + " over f32, TypeCast) is not measured bit-exact";
  }
  std::string bytes;
  const bool bytesExact = oneDnnQuantizedCopyExact(dg::logical_tensor::data_type::u8, bytes);
  const OneDnnCopyFormFacts& f32Copy = oneDnnF32CopyFacts();
  const OneDnnLayoutMoveFacts& f32Moves = oneDnnLayoutMoveFacts(dg::logical_tensor::data_type::f32);
  const bool f32MoveExact = move == OneDnnLayoutMove::TRANSPOSE ? f32Copy.staticTranspose
                            : move == OneDnnLayoutMove::RESHAPE ? f32Copy.staticReshape
                                                                : f32Moves.nativeSelect;
  if (bytesExact && f32MoveExact) return OneDnnLayoutCarrier::WORD;
  throw OneDnnNarrowFloatCopyLimit(std::string("oneDNN Graph moves no ") + oneDnnMovedTypeName(dtype) +
                                   " value bit-exact on this build: " + reasons +
                                   "; and its word carrier (the bytes as an f32 integer word, " + moveName +
                                   " over f32) is not measured exact (oneDnnQuantizedCopyExact(u8): " + bytes +
                                   "; oneDnnF32CopyFacts: " + f32Copy.detail +
                                   "; f32 oneDnnLayoutMoveFacts: " + f32Moves.detail + ")");
}

// The f32 integer word w = lo + 256 hi of each element of the bf16/f16 `value`: its two bytes, read through a u8
// [..., 2] view and Dequantized at scale 1 (exact on every byte). w is an integer below 2^16, so every measured f32
// move keeps it, and every bit pattern (the sign of a zero, a denormal, a NaN payload) is its own word. A value whose
// storage an op of the slot produces is read through its own exact copy, so no op reads it both directly and through a
// view (oneDnnCheckBoundaryUnits, oneDnnViewReadNeedsCopy); without an exact copy the slot declines
// (OneDnnNarrowFloatCopyLimit). A view of a slot input (a one-value operand's first-element box) is read through itself.
static OdValue oneDnnWordCarrierWiden(OneDnnExprLane& lane, const OdValue& value, const char* label) {
  using K = dg::op::kind;
  OdValue source = value;
  if (oneDnnViewReadNeedsCopy(lane, value)) {
    std::string reason;
    source = materializeOutput(lane, value, value.get_dims(), /*borrowed=*/true, reason);
    if (!reason.empty()) throw OneDnnNarrowFloatCopyLimit(reason);
  }
  const dg::logical_tensor::dims dims = value.get_dims();
  dg::logical_tensor::dims byteDims = dims;
  byteDims.push_back(2);
  OdValue bytes = freshShaped(lane, dg::logical_tensor::data_type::f32, byteDims);
  appendScaleOneQuantStep(lane, K::Dequantize, oneDnnByteView(lane, source), bytes, label);
  const OdValue word = oneDnnConvertBinary(
      lane, K::Add, oneDnnConvertByte(lane, bytes, 0),
      oneDnnConvertBinary(lane, K::Multiply, oneDnnConvertByte(lane, bytes, 1), requestF32(lane, 256.0f), label),
      label);
  return oneDnnConvertReshape(lane, word, dims);
}

// The `dtype` (bf16/f16) value whose word is the f32 integer `word` (0..65535: a word oneDnnWordCarrierWiden made and
// a measured move kept): hi = floor(w / 256), taken as Round(w / 256 - 255/512) (never a tie: 2w - 255 is odd, and
// every step is a power-of-two scaling or a sum below 2^17 in units of 2^-9), lo = w - 256 hi, stored with Quantize
// through a u8 [..., 2] view of the result, which no op writes otherwise.
static OdValue oneDnnWordCarrierNarrow(OneDnnExprLane& lane, const OdValue& word, dg::logical_tensor::data_type dtype,
                                       const char* label) {
  using K = dg::op::kind;
  const auto c = [&](float value) { return requestF32(lane, value); };
  dg::logical_tensor::dims columnDims = word.get_dims();
  columnDims.push_back(1);
  const OdValue column = oneDnnConvertReshape(lane, word, columnDims);
  const OdValue hi = oneDnnConvertUnary(
      lane, K::Round,
      oneDnnConvertBinary(lane, K::Subtract,
                          oneDnnConvertBinary(lane, K::Multiply, column, c(1.0f / 256.0f), label),
                          c(255.0f / 512.0f), label),
      label);
  const OdValue lo =
      oneDnnConvertBinary(lane, K::Subtract, column, oneDnnConvertBinary(lane, K::Multiply, hi, c(256.0f), label), label);
  OdValue out = freshLike(lane, word, dtype);
  appendScaleOneQuantStep(lane, K::Quantize, oneDnnConvertConcatLast(lane, lo, hi), oneDnnByteView(lane, out), label);
  return out;
}

static OdValue oneDnnCarrierWiden(OneDnnExprLane& lane, OneDnnLayoutCarrier carrier, const OdValue& value,
                                  const char* label) {
  if (carrier == OneDnnLayoutCarrier::WORD) return oneDnnWordCarrierWiden(lane, value, label);
  OdValue wide = freshLike(lane, value, dg::logical_tensor::data_type::f32);
  appendOp(lane, dg::op::kind::TypeCast, {value}, {wide}, label, /*broadcast=*/false);
  return wide;
}

static OdValue oneDnnCarrierNarrow(OneDnnExprLane& lane, OneDnnLayoutCarrier carrier, const OdValue& wide,
                                   dg::logical_tensor::data_type dtype, const char* label) {
  if (carrier == OneDnnLayoutCarrier::WORD) return oneDnnWordCarrierNarrow(lane, wide, dtype, label);
  OdValue out = freshLike(lane, wide, dtype);
  appendOp(lane, dg::op::kind::TypeCast, {wide}, {out}, label, /*broadcast=*/false);
  return out;
}

// A conversion barrier at the op's own declared storage precision
// mid-expression (STORAGE_ROUND): identity when storage already equals
// compute. Otherwise (the FLOAT32-compute / BFLOAT16-or-HALF-storage pair
// admitOneDnnStorageRound admits) the value rounded onto the storage grid and
// held in the compute type, exactly CpuKernelExprLane::kexprStorageRound's
// widen(narrow(x)): oneDnnExactGrid. The output NARROW of that value rounds
// nothing.
OdValue kexprStorageRound(OneDnnExprLane& lane, const OdArgs& args) {
  const OdValue& x = *args.a;
  if (lane.storage == lane.compute) return x;
  return oneDnnExactGrid(lane, x, lane.storage);
}

// Admission for STORAGE_ROUND (see kexprStorageRound above): empty when
// storage already equals compute (the only case this lane can prove
// exact). For the two dtypes bindTypes' BFLOAT16/HALF compute branch can
// ever land here with (storage == compute, so already returned above) OR
// the FLOAT32-compute/BFLOAT16-or-HALF-storage narrowing pair bindTypes
// admits for exactly this per-node decision -- the only pair
// ConversionCompositions.h's FLOAT_NARROW rule actually
// narrows -- the pair is admitted wherever this build has the exact
// conversion forms (oneDnnExactConvertLimit above). Every other
// storage/compute mismatch (e.g. the BOOL comparison-output pair, which
// has no narrowing semantics at all) keeps the original NotEqual
// rationale unchanged -- that decline was never about TypeCast, so the
// TypeCast probe has nothing to measure for it.
kernelspec::RouteVerdict admitOneDnnStorageRound(const OneDnnExprLane& lane, const kernelspec::ExprNode&) {
  if (lane.storage == lane.compute) return kernelspec::RouteVerdict();
  if (lane.storage != dg::logical_tensor::data_type::bf16 && lane.storage != dg::logical_tensor::data_type::f16) {
    return "composeNarrowFloat's FLOAT_NARROW rule narrows a FLOAT32 compute into BFLOAT16 / HALF storage only, and "
           "this STORAGE_ROUND's storage (the BOOL comparison-output pair) has no narrowing semantics, so it is not on "
           "this lane's op list";
  }
  const std::string& limit = oneDnnExactConvertLimit(lane.storage);
  if (limit.empty()) return kernelspec::RouteVerdict();
  return kernelspec::RouteVerdict::decline(kernelspec::RouteCause::PRIMITIVE_DTYPE,
                                           limit + ", so a STORAGE_ROUND narrowing is not on this lane's op list");
}

// Admission for CONVERT (ADR-0165 step 3, S7b): oneDNN Graph's TypeCast op
// realizes a dtype transition only among FLOAT32/BFLOAT16/HALF (op_def.hpp's
// T1/T2 lists -- see OUTPUT_COORD's own comment below), the identical domain
// STORAGE_ROUND is admitted into above, admitted in both directions wherever
// this build has the exact conversion forms (oneDnnExactConvertLimit):
// oneDnnExactNarrow / oneDnnExactWiden keep the sign of a zero and native's
// canonical NaNs (ADR-0154). Every other (from, to) pair -- BOOL on either side, any
// integer, FP8, or a direct BFLOAT16<->HALF pair this lane never actually
// binds -- is declined, not on this lane's op list: the vendor has no exact
// integer/BOOL/FP8 TypeCast, and no NotEqual op::kind for a canonical-NaN-
// pinning TO_BOOL/FROM_BOOL. In practice this lane's own bindTypes (above)
// never binds an INTEGRAL compute type, so CONVERT -- built only by
// composeIntegralFloatReturn for the function-boundary family's integer
// return -- is never actually walked by this lane; this admission exists
// because CONVERT has no exprComposition of its own (unlike EXP/POW/...), so
// ExprLaneTable::seal() cannot derive its outcome and requires every lane,
// including this one, to assign it directly (ADR-0141 "admission == build").
kernelspec::RouteVerdict admitOneDnnConvert(const OneDnnExprLane& lane, const kernelspec::ExprNode& node) {
  // The source type is the walk's (kernelspec::exprConvertSource, KernelExprEmitter.h), here and
  // in kexprConvert below.
  const DataType from = kernelspec::exprConvertSource(*lane.exprGraph, node, lane.boundCompute());
  const DataType to = kernelspec::exprConvertTarget(node);
  if (from == to) return kernelspec::RouteVerdict();
  const bool narrow16 = to == DataType::BFLOAT16 || to == DataType::HALF;
  const bool wide16 = from == DataType::BFLOAT16 || from == DataType::HALF;
  // FLOAT32 -> HALF/BFLOAT16 (FLOAT_NARROW) and back (FLOAT_WIDEN): the exact conversion forms (kexprConvert).
  if ((from == DataType::FLOAT32 && narrow16) || (wide16 && to == DataType::FLOAT32)) {
    const DataType narrowType = narrow16 ? to : from;
    const auto vendorType =
        narrowType == DataType::BFLOAT16 ? dg::logical_tensor::data_type::bf16 : dg::logical_tensor::data_type::f16;
    // The one direction this CONVERT emits (kexprConvert: oneDnnExactNarrow into a 16-bit target, oneDnnExactWiden
    // out of a 16-bit source).
    const std::string& limit = narrow16 ? oneDnnExactNarrowLimit(vendorType) : oneDnnExactWidenLimit(vendorType);
    if (limit.empty()) return kernelspec::RouteVerdict();
    return kernelspec::RouteVerdict::decline(kernelspec::RouteCause::PRIMITIVE_DTYPE,
                                             limit + ", so the CONVERT is not on this lane's op list");
  }
  return kernelspec::RouteVerdict::decline(
      kernelspec::RouteCause::PRIMITIVE_DTYPE,
      std::string("oneDNN Graph's TypeCast converts only among FLOAT32/BFLOAT16/HALF (op_def.hpp's T1/T2 "
                  "lists), so a CONVERT between ") +
          DataTypeUtils::asString(from) + " and " + DataTypeUtils::asString(to) +
          " is not on this lane's op list");
}

// CONVERT itself (admission above admits FLOAT32 <-> BFLOAT16/HALF wherever
// this build has the exact forms): oneDnnExactNarrow / oneDnnExactWiden.
OdValue kexprConvert(OneDnnExprLane& lane, const OdArgs& args) {
  const DataType from = kernelspec::exprConvertSource(*lane.exprGraph, args, lane.boundCompute());
  const DataType to = kernelspec::exprConvertTarget(args.node);
  const OdValue& x = *args.a;
  if (from == to) return x;
  if (to == DataType::BFLOAT16 || to == DataType::HALF)
    return oneDnnExactNarrow(lane, x,
                             to == DataType::BFLOAT16 ? dg::logical_tensor::data_type::bf16
                                                      : dg::logical_tensor::data_type::f16,
                             "kexpr_convert");
  if (to == DataType::FLOAT32 && (from == DataType::BFLOAT16 || from == DataType::HALF))
    return oneDnnExactWiden(lane, x, "kexpr_convert");
  THROW_EXCEPTION("OneDnnGraphKernelExprLane: CONVERT reached a pair admitOneDnnConvert declines");
  return x;
}

// RINT(x) = Round(x) directly: oneDNN's Round op::kind is confirmed ties-to-even (op_def.hpp's Round, the library's
// eltwise_round), exactly RINT's contract -- one vendor op, the same label template as Abs / Sqrt above.
//
// What the vendor does NOT implement is stated in the table's rejections, each with its measured or schema reason;
// none is composed from other ops here. Two measurements carry most of them:
//   * GreaterEqual is the library's only comparison op, and what it answers on a NaN operand is the library's own
//     choice (this library has answered true; IEEE says false); there is no Less, Greater, LessEqual, Equal, NotEqual
//     or logical op. Every comparison is therefore built once, statically, over its operands' FLOAT32 words
//     (oneDnnExactCompare, ADR-0201 Decision 7): each GreaterEqual it emits compares two ordered integers, so the
//     answer is IEEE's on every operand pair, NaN, +-0, subnormals and +-inf included, and no measurement of the
//     library decides it. The result is an ordinary boolean, read as a Select condition, stored as a declared output,
//     or read as its 0 / 1 by another comparison or logical op (admitOneDnnCompare). AND, OR and NOT are composed
//     the same way, over {0, 1} keys (kexprLogical). FMOD has no Mod / Fmod op.
//   * The one exception is the select-over-compare shape native's sd_max / sd_min and the relu equation are: the
//     vendor has dedicated Maximum / Minimum ops, proven bit-exact to them (NaN in either operand, +-0, +-Inf and
//     denormals, both operand orders). The shared ExprLaneTable::mapIdiom mechanism (KernelExprEmitter.h) recognizes
//     the shape structurally (kernelspec::classifySelectCompareIdiom, never by op name, ADR-0141), folds the compare
//     child away and calls the registered statement with the idiom's operands: `.mapIdiom(SelectCompareIdiom::MAX,
//     kexprMaxIdiom)` / `.mapIdiom(SelectCompareIdiom::MIN, kexprMinIdiom)` in oneDnnExprTable(). The MAX / MIN
//     primitives themselves (kexprMaxOp / kexprMinOp) are the same two calls.

// The graph lane's numeric values already have FLOAT32 storage at every
// primitive boundary. Its Multiply/Add nodes lower to binary_mul/binary_add
// post-ops, whose x86 injector emits separate vmulps/vaddps (oneDNN 3.8.1
// jit_uni_binary_injector.cpp), not eltwise_linear's fused multiply-add.
// This is the same policy even inside one fused partition; an annotation
// never authorizes substituting the different eltwise_linear contract.
kernelspec::RouteVerdict admitOneDnnNodePolicy(
    const OneDnnExprLane& lane, const kernelspec::ExprNode& node,
    kernelspec::ExprLaneTable<OneDnnExprLane>::Admission original) {
  // An UNKNOWN computeType inherits whatever this lane is bound to (FLOAT32 or
  // the ISA-gated BFLOAT16/HALF case); an explicit computeType pins that type,
  // which this lane realizes only as its own bound compute type. oneDNN Graph
  // has no f64 logical_tensor and no integer arithmetic to emulate one, so a
  // DOUBLE scope is declined exactly as DOUBLE storage is (bindTypes above):
  // the node is not on this lane's op list and the central dispatcher runs the
  // row elsewhere.
  if (node.computeType == DataType::DOUBLE)
    return computeTypeDecline("oneDNN Graph has no f64 logical_tensor type and no integer arithmetic to emulate one");
  if (node.computeType != DataType::UNKNOWN && node.computeType != lane.boundType)
    return "oneDNN Graph scalar node scope requires " + DataTypeUtils::asString(node.computeType) +
           " computation, which this bound lane is not";
  if (node.op == kernelspec::ExprOp::ADD || node.op == kernelspec::ExprOp::SUB) {
    const auto* registered = kernelspec::activeAdmissionLaneTraits();
    const auto policy = registered != nullptr ? registered->fmaPolicy : kernelspec::NativeFmaPolicy::SEPARATE;
    const bool storageRoundTransparent = lane.storage == lane.compute;
    const DataType computeType = lane.boundType;
    const std::string reason = kernelspec::admitFmaSum(
        lane.exprGraph, node,
        kernelspec::contractionWalkPolicy(policy, computeType, [computeType] { return computeType; },
                                         [storageRoundTransparent] { return storageRoundTransparent; }, nullptr));
    if (!reason.empty()) return reason;
  }
  return original == nullptr ? kernelspec::RouteVerdict() : original(lane, node);
}

OdValue emitOneDnnNodePolicy(
    OneDnnExprLane& lane, const OdArgs& args,
    kernelspec::ExprLaneTable<OneDnnExprLane>::Statement original) {
  // Admission above proves the scope equals this lane's compute type.
  // No cast of boolean operands, state mutation or numerical identity op
  // is needed: every statement returns a separately typed graph value.
  return original(lane, args);
}

// LOG: native's logf, composed. dnnl Log (log_compute_vector_fwd, oneDNN 3.8.1 jit_uni_eltwise_injector.cpp:979-1160)
// cannot give the value: it splits x into its BIASED exponent E_b (:1016) and a 32-entry table bin, and folds
// -127 ln 2 into every table entry (:2738-2831; entry 1 = -88.029693603515625), so its partial result
// fma(E_b, ln2f, T_i) (:1111) cancels two values near 88 whose f32 roundings survive as an ABSOLUTE error of about
// 1.4e-6 in every bin: log(1 + 2^-23) answers -1.311e-6 (0xb5b00000) where native answers 1.19e-7 (0x33ffffff), and
// no ulp bound holds near 1. (It also reads a subnormal's zero exponent field as 2^-127.) The leaf takes only the
// exponent estimate from it and computes the value with every step exact or relatively rounded:
//   1. xs = x, or x * 2^24 below FLT_MIN: exact, since Multiply keeps subnormal operands
//      (oneDnnMultiplyKeepsSubnormals); the subnormal's exponent then counts 24 lower.
//   2. k = Round(Log(xs) / ln 2), an integer. The vendor's bias moves it by one only at a half-integer of log2(xs);
//      either neighbour leaves m (below) in [2^-1/2, 2^1/2] widened by O(1e-6).
//   3. m = (xs * 2^-ceil(k/2)) * 2^-floor(k/2): two exact power-of-two factors. k reaches 128 in the top binade, whose
//      2^-128 has no normal word; each half's exponent field e = 127 - j stays in [63, 202], so every intermediate is
//      normal. A factor is its f32 word assembled from bytes [0, 0, 128 * (e mod 2), floor(e / 2)], Quantized at
//      scale 1 through a u8 view of it (exact on 0..255, oneDnnQuantizedCopyExact). floor(n / 2) is
//      Round(n / 2 - 1/4), never a tie for an integer n, so it holds under any tie rule. oneDNN's Round
//      (eltwise_round) rounds half to even; nothing here depends on that, and k's own rounding only picks a neighbour.
//   4. s = (m - 1) / (m + 1): m - 1 is exact (Sterbenz, m in [0.5, 2]). Either k neighbour gives
//      |s| <= (sqrt 2 - 1) / (sqrt 2 + 1) * (1 + O(1e-6)) = 0.1716..., so z = s^2 <= 0.02944.
//   5. log m = 2s * (1 + z/3 + z^2/5 + z^3/7 + z^4/9 + z^5/11): the first dropped term, z^6/13, is below 5e-11
//      relative at that edge.
//   6. log x = K * ln2_hi + (2s + (K * ln2_lo + 2s * z * R(z))), K = k (- 24 for a subnormal), split Cody-Waite:
//      ln2_hi = 0x3f317200 has 15 significant bits and |K| <= 149, so K * ln2_hi is exact.
// The error is s's two roundings (relative, carried by 2s), R's (scaled by z <= 0.03) and the final two adds: about
// 1 ulp everywhere, with no absolute floor near 1. +-0, the negatives, +inf and NaN take the plain Log's own answer:
// x >= the smallest subnormal (the static comparison over x's word, oneDnnExactCompare: a denormals-are-zero
// GreaterEqual would read a subnormal x, or the subnormal bound, as 0) and x <= FLT_MAX select the composed value, k is
// zeroed elsewhere so the factor bytes stay in range, and oneDnnSelectOnNan restores the plain Log's NaN bits whatever
// GreaterEqual answers on a NaN. The two plain gates compare x with a normal bound, where a flushed subnormal x lands
// on the same side as x itself, and a NaN's branch is overwritten by that restoration.

constexpr double kOneDnnLogSubnormalScale = 16777216.0;      // 2^24
constexpr double kOneDnnLogLn2Hi = 0.693145751953125;         // 0x3f317200, 15 significant bits
constexpr double kOneDnnLogLn2Lo = 1.42860682030941723212e-6;  // ln 2 - kOneDnnLogLn2Hi
constexpr double kOneDnnLogInvLn2 = 1.44269504088896340735992468100189214;  // 1 / ln 2

// The composed form exists for an f32 compute type, the lane's compute for every computing binding (bindTypes; the
// lane binds every constant as an f32 host buffer, OneDnnGraphBackend.cpp constantBuffer). Any other compute type
// takes the plain Log.
OdValue kexprLogLeaf(OneDnnExprLane& lane, const OdArgs& args) {
  using Kind = dg::op::kind;
  const OdValue plain = emitUnary(lane, args, Kind::Log, oneDnnUnaryLabel(Kind::Log));
  const auto f32 = dg::logical_tensor::data_type::f32;
  if (lane.compute != f32) return plain;
  const auto boolean = dg::logical_tensor::data_type::boolean;
  const OdValue& x = *args.a;
  const dg::logical_tensor::dims dims = x.get_dims();
  const auto constant = [&](double value) { return requestConstant(lane, value); };
  const auto binary = [&](Kind kind, const OdValue& a, const OdValue& b, const char* name) {
    OdValue out = freshShaped(lane, f32, broadcastDims(a.get_dims(), b.get_dims()));
    appendOp(lane, kind, {a, b}, {out}, name, /*broadcast=*/true);
    return out;
  };
  const auto unary = [&](Kind kind, const OdValue& a, const char* name) {
    OdValue out = freshShaped(lane, f32, a.get_dims());
    appendOp(lane, kind, {a}, {out}, name, /*broadcast=*/false);
    return out;
  };
  const auto atLeast = [&](const OdValue& a, const OdValue& b, const char* name) {
    OdValue out = freshShaped(lane, boolean, broadcastDims(a.get_dims(), b.get_dims()));
    appendOp(lane, Kind::GreaterEqual, {a, b}, {out}, name, /*broadcast=*/true);
    return out;
  };
  const auto select = [&](const OdValue& condition, const OdValue& ifTrue, const OdValue& ifFalse, const char* name) {
    OdValue out = freshShaped(lane, f32, dims);
    appendOp(lane, Kind::Select, {condition, ifTrue, ifFalse}, {out}, name, /*broadcast=*/true);
    return out;
  };
  // floor(n / 2) of an integer n: Round(n / 2 - 1/4), never a tie.
  const auto halfFloor = [&](const OdValue& n, const char* name) {
    return unary(Kind::Round, binary(Kind::Subtract, binary(Kind::Multiply, n, constant(0.5), name), constant(0.25), name),
                 name);
  };
  // 2^-j for an integer j with 127 - j in [1, 254]: its f32 word, bytes [0, 0, 128 * (e mod 2), floor(e / 2)] with
  // e = 127 - j (little-endian, as every byte form in this file), Quantized at scale 1 through a u8 view of it.
  const auto powerOfTwo = [&](const OdValue& j) {
    const OdValue e = binary(Kind::Subtract, constant(127.0), j, "kexpr_log_factor_exponent");
    const OdValue high = halfFloor(e, "kexpr_log_factor_high");
    const OdValue low =
        binary(Kind::Multiply,
               binary(Kind::Subtract, e, binary(Kind::Multiply, high, constant(2.0), "kexpr_log_factor_low"),
                      "kexpr_log_factor_low"),
               constant(128.0), "kexpr_log_factor_low");
    dg::logical_tensor::dims column = dims;
    column.push_back(1);
    const OdValue highColumn = oneDnnConvertReshape(lane, high, column);
    const OdValue lowColumn = oneDnnConvertReshape(lane, low, column);
    const OdValue zero = binary(Kind::Multiply, lowColumn, constant(0.0), "kexpr_log_factor_zero");
    const OdValue word = oneDnnConvertConcatLast(lane, oneDnnConvertConcatLast(lane, zero, zero),
                                                 oneDnnConvertConcatLast(lane, lowColumn, highColumn));
    OdValue factor = freshShaped(lane, f32, dims);
    appendScaleOneQuantStep(lane, Kind::Quantize, word, oneDnnByteView(lane, factor), "kexpr_log_factor_word");
    return factor;
  };

  const OdValue normal =
      atLeast(x, constant(static_cast<double>(std::numeric_limits<float>::min())), "kexpr_log_normal");
  const OdValue positive = oneDnnExactCompare(lane, kernelspec::ExprOp::CMP_GE, x,
                                              constant(static_cast<double>(std::numeric_limits<float>::denorm_min())));
  const OdValue finite =
      atLeast(constant(static_cast<double>(std::numeric_limits<float>::max())), x, "kexpr_log_finite");
  const OdValue xs =
      select(normal, x, binary(Kind::Multiply, x, constant(kOneDnnLogSubnormalScale), "kexpr_log_subnormal_scale"),
             "kexpr_log_scaled_operand");
  // k, zeroed wherever the composed value is not selected, so the factor bytes stay in range.
  const OdValue estimate =
      unary(Kind::Round,
            binary(Kind::Multiply, unary(Kind::Log, xs, "kexpr_log_estimate"), constant(kOneDnnLogInvLn2),
                   "kexpr_log_exponent_scale"),
            "kexpr_log_exponent");
  const OdValue k = select(positive, select(finite, estimate, constant(0.0), "kexpr_log_exponent_finite"),
                           constant(0.0), "kexpr_log_exponent_positive");
  const OdValue lowerHalf = halfFloor(k, "kexpr_log_half_exponent");
  const OdValue upperHalf = binary(Kind::Subtract, k, lowerHalf, "kexpr_log_half_exponent");
  const OdValue m = binary(Kind::Multiply, binary(Kind::Multiply, xs, powerOfTwo(upperHalf), "kexpr_log_reduce"),
                           powerOfTwo(lowerHalf), "kexpr_log_reduce");
  const OdValue s = binary(Kind::Divide, binary(Kind::Subtract, m, constant(1.0), "kexpr_log_ratio"),
                           binary(Kind::Add, m, constant(1.0), "kexpr_log_ratio"), "kexpr_log_ratio");
  const OdValue z = binary(Kind::Multiply, s, s, "kexpr_log_square");
  // R(z) = 1/3 + z/5 + z^2/7 + z^3/9 + z^4/11, Horner from the highest term.
  OdValue series = constant(1.0 / 11.0);
  for (const double coefficient : {1.0 / 9.0, 1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0})
    series = binary(Kind::Add, binary(Kind::Multiply, series, z, "kexpr_log_series"), constant(coefficient),
                    "kexpr_log_series");
  const OdValue lead = binary(Kind::Multiply, s, constant(2.0), "kexpr_log_series_lead");
  const OdValue tail =
      binary(Kind::Multiply, binary(Kind::Multiply, lead, z, "kexpr_log_series_tail"), series, "kexpr_log_series_tail");
  const OdValue exponent =
      select(normal, k, binary(Kind::Subtract, k, constant(24.0), "kexpr_log_subnormal_exponent"),
             "kexpr_log_exponent_total");
  const OdValue ln2High = binary(Kind::Multiply, exponent, constant(kOneDnnLogLn2Hi), "kexpr_log_ln2_high");
  const OdValue ln2Low =
      binary(Kind::Add, binary(Kind::Multiply, exponent, constant(kOneDnnLogLn2Lo), "kexpr_log_ln2_low"), tail,
             "kexpr_log_ln2_low");
  const OdValue composed =
      binary(Kind::Add, ln2High, binary(Kind::Add, lead, ln2Low, "kexpr_log_sum"), "kexpr_log_sum");
  const OdValue covered = select(positive, select(finite, composed, plain, "kexpr_log_finite_select"), plain,
                                 "kexpr_log_positive_select");
  return oneDnnSelectOnNan(lane, x, plain, covered);
}

// kexprLogLeaf's composed form is admitted where each fact it rests on was measured: the exact subnormal scaling, the
// read of x's FLOAT32 word its positive gate and NaN test are built over (oneDnnWordReadRejection), and the exact u8
// byte store its power-of-two factors are assembled with. Elsewhere the vendor's value cannot be replaced, and the
// node declines.
kernelspec::RouteVerdict admitOneDnnLogLeaf(const OneDnnExprLane& lane, const kernelspec::ExprNode&) {
  if (lane.compute != dg::logical_tensor::data_type::f32) return kernelspec::RouteVerdict();
  std::string multiply;
  if (!oneDnnMultiplyKeepsSubnormals(multiply))
    return kernelspec::RouteVerdict::decline(
        kernelspec::RouteCause::PRIMITIVE_ADMISSION,
        "oneDNN Graph's Log carries an absolute bias, and the composed log scales a subnormal operand by 2^24, which "
        "Multiply is not measured to keep exactly on this build: " + multiply);
  const std::string word = oneDnnWordReadRejection(DataType::FLOAT32);
  if (!word.empty())
    return kernelspec::RouteVerdict::decline(
        kernelspec::RouteCause::PRIMITIVE_ADMISSION,
        "oneDNN Graph's Log carries an absolute bias, and the composed log's gate and NaN test read x's word: " + word);
  std::string bytes;
  if (!oneDnnQuantizedCopyExact(dg::logical_tensor::data_type::u8, bytes))
    return kernelspec::RouteVerdict::decline(
        kernelspec::RouteCause::PRIMITIVE_ADMISSION,
        "oneDNN Graph's Log carries an absolute bias, and the composed log assembles its power-of-two factors "
        "through a u8 Quantize that is not exact on this build: " + bytes);
  return kernelspec::RouteVerdict();
}

// EXP: the vendor's Exp with native's NaN and native's subnormal results.
//   * NaN. dnnl Exp (the injector's exp_compute_vector_fwd) clamps its own argument with a vminps / vmaxps pair, and
//     those answer a NaN with the clamp's bound, so the vendor returns a finite value for a NaN (65504, measured on
//     EXPR/exp and EDGE/exp F32). Native's sd_exp clamps with ordered compares, which a NaN fails, and returns the
//     NaN. So the leaf is isNaN(x) ? x : exp(x), the NaN test read from x's FLOAT32 word (oneDnnSelectOnNan), never
//     from a comparison of x. The graph's own clamp (MAX / MIN, kexprMaxOp / kexprMinOp) is already NaN-exact, so
//     this is the one place the NaN is lost.
//   * Below ln FLT_MIN native's expf is a subnormal (down to exp(-88) = 6.05e-39 behind sd_exp's clamp, to 2^-149 for
//     an unclamped EXP), where dnnl Exp flushes to zero. It also flushes NORMAL results just above ln FLT_MIN: the
//     injector forms n = floor(x log2e + 1/2) and builds 2^(n-1) from exponent bits (oneDNN 3.8.1
//     jit_uni_eltwise_injector.cpp exp_compute_vector_fwd), so n = -126 (x up to about -125.5 ln 2 = -86.989) sets a
//     zero exponent field and returns +0 where native's expf is between FLT_MIN and 1.8e-38. The tail therefore
//     starts at -125 ln 2 (kOneDnnExpTailThreshold), where n >= -125 holds with room for fx's own rounding. Below it
//     the leaf takes Exp(x + c) * fl(exp(-c)), with c = 64 ln 2
//     rounded to a multiple of 2^-17 (kOneDnnExpTailShift). x + c is EXACT for every |x| in [64, 172): both operands
//     sit on the 2^-17 lattice and |x + c| < 128 stays on it. Exp's argument is then about -43, a normal result, and
//     the one Multiply rounds the product straight into the subnormal lattice (oneDnnMultiplyKeepsSubnormals measures
//     that it keeps subnormal products). The error added over the plain Exp is the constant's rounding and that
//     multiply's. A shift of fl(24 ln 2) would instead round x + shift by up to 2^-18 (half an ulp of |x| in [64, 128))
//     into a relative result error of 2^-18, far wider than Exp's own.
//   The tail's gate is GreaterEqual(x, -125 ln 2): a normal bound, so a denormals-are-zero read of a subnormal x lands
//   on x's own side of it, and a NaN x's branch is overwritten by the NaN restoration. Between -125 ln 2 and ln FLT_MIN
//   the tail's result is normal and carries Exp's own error plus the constant's and the one Multiply's roundings.
//   (This band is what erfc reached: its exp(-z*z - 0.5625) near exp(-87.06) took the flushed 0.)
//   Every other input, +-inf included, takes the plain vendor value, under the ONEDNN_ELTWISE bound the lane declares.
constexpr double kOneDnnExpTailShift = 5814540.0 / 131072.0;  // 64 ln 2 = 44.3614195558... on the 2^-17 lattice
// -125 ln 2: the injector's n = floor(x log2e + 1/2) is >= -125 from here up, so its 2^(n-1) has a nonzero exponent.
constexpr double kOneDnnExpTailThreshold = -86.643397569993163677154015401327;

// The tail form exists for an f32 compute type (the lane binds every constant as an f32 host buffer,
// OneDnnGraphBackend.cpp constantBuffer); any other compute type takes the plain Exp.
OdValue kexprExpLeaf(OneDnnExprLane& lane, const OdArgs& args) {
  const OdValue& x = *args.a;
  OdValue value = emitUnary(lane, args, dg::op::kind::Exp, oneDnnUnaryLabel(dg::op::kind::Exp));
  const auto f32 = dg::logical_tensor::data_type::f32;
  if (lane.compute == f32) {
    const auto boolean = dg::logical_tensor::data_type::boolean;
    const dg::logical_tensor::dims dims = x.get_dims();
    OdValue shifted = freshShaped(lane, f32, dims);
    appendOp(lane, dg::op::kind::Add, {x, requestConstant(lane, kOneDnnExpTailShift)}, {shifted},
             "kexpr_exp_tail_shift", /*broadcast=*/true);
    OdValue shiftedExp = freshShaped(lane, f32, dims);
    appendOp(lane, dg::op::kind::Exp, {shifted}, {shiftedExp}, "kexpr_exp_tail_exp", /*broadcast=*/false);
    OdValue tail = freshShaped(lane, f32, dims);
    appendOp(lane, dg::op::kind::Multiply, {shiftedExp, requestConstant(lane, std::exp(-kOneDnnExpTailShift))},
             {tail}, "kexpr_exp_tail_rescale", /*broadcast=*/true);
    OdValue normal = freshShaped(lane, boolean, dims);
    appendOp(lane, dg::op::kind::GreaterEqual, {x, requestConstant(lane, kOneDnnExpTailThreshold)}, {normal},
             "kexpr_exp_normal", /*broadcast=*/true);
    OdValue selected = freshShaped(lane, f32, dims);
    appendOp(lane, dg::op::kind::Select, {normal, value, tail}, {selected}, "kexpr_exp_normal_select",
             /*broadcast=*/true);
    value = selected;
  }
  return oneDnnSelectOnNan(lane, x, x, value);
}

// kexprExpLeaf's NaN test reads x's FLOAT32 word (oneDnnSelectOnNan), in the lane's compute type, and its f32 tail form
// rests on Multiply keeping subnormal products. Where either cannot be read or was not measured, the vendor's answer
// cannot be replaced, and the node declines.
kernelspec::RouteVerdict admitOneDnnExpLeaf(const OneDnnExprLane& lane, const kernelspec::ExprNode&) {
  const std::string word = oneDnnWordReadRejection(lane.boundCompute());
  if (!word.empty())
    return kernelspec::RouteVerdict::decline(
        kernelspec::RouteCause::PRIMITIVE_ADMISSION,
        "oneDNN Graph's Exp answers a NaN with its clamp bound, and the NaN test that restores it reads x's word: " +
            word);
  if (lane.compute != dg::logical_tensor::data_type::f32) return kernelspec::RouteVerdict();
  std::string multiply;
  if (!oneDnnMultiplyKeepsSubnormals(multiply))
    return kernelspec::RouteVerdict::decline(
        kernelspec::RouteCause::PRIMITIVE_ADMISSION,
        "oneDNN Graph's Exp flushes a subnormal result to zero, and the exact rescaling that restores it is not "
        "measured on this build: " + multiply);
  return kernelspec::RouteVerdict();
}

// oneDNN Graph Maximum/Minimum's ordered pick, a compile-time fact of the target ISA, never a runtime measurement
// (ADR-0201 Decision 7: no measurement decides a value). On x86-64 the library's binary max / min is vmaxps / vminps,
// which return the SECOND source when either operand is a NaN and when both are zeros of either sign (Intel SDM,
// MAXPS / MINPS): `acc > rhs ? acc : rhs` (`<`), its second slot on a NaN in either slot and on a tie. On any other
// target the instruction's NaN and signed-zero behavior is not a slot rule (aarch64 FMAX / FMAXNM propagate or drop
// the NaN and order the zeros), so the contract is UNSPECIFIED there, and the lane maps no pick onto Maximum /
// Minimum: MAX / MIN are left to their shared composition (composeMaxTernary / composeMinTernary, a select over a
// comparison the static builder carries exactly) and no select-compare idiom folds onto the vendor op.
#if defined(__x86_64__) || defined(_M_X64)
constexpr kernelspec::VendorPickRule kOneDnnPickRule = kernelspec::VendorPickRule::RETURNS_SECOND_SLOT;
#else
constexpr kernelspec::VendorPickRule kOneDnnPickRule = kernelspec::VendorPickRule::UNSPECIFIED;
#endif
constexpr bool kOneDnnPickOrdered = kOneDnnPickRule != kernelspec::VendorPickRule::UNSPECIFIED;
const kernelspec::VendorPickContract kOneDnnOrderedPick{"oneDNN Graph Maximum/Minimum", kOneDnnPickRule,
                                                         kOneDnnPickRule};

// The Expr half of the lane's vendor op list (ADR-0184 decision 1; LaneKind.h): every ExprOp is either mapped to the
// dnnl::graph op that implements it -- the op the vendor op list reports beside the primitive
// (DelegationVendorOpList.h) -- or rejected with what the vendor lacks. A rejected primitive is not supplied,
// composed or run natively: a slot whose program reaches it declines on this lane and the central dispatcher runs it
// on another lane or as the native op.
//
// A composite ExprOp (one with a shared composition in KernelExprMath.cpp: ERF, COS, TAN, TRUNC, EXPM1, LGAMMA, ...)
// is left unassigned and never hand-declared: ExprLaneTable::seal() derives its outcome from the primitives its
// composition reaches -- a derived reject naming the first primitive this list rejects, the single derivation every
// lane gets (ADR-0141 "compositeoutcome"). The lane writes no composition of its own.
//
// The vendor ops are the dnnl::graph::op::kind enumerators of the installed library (dnnl_graph_types.h
// dnnl_graph_op_*; the C++ names in dnnl_graph.hpp; the schemas in oneDNN 3.8.1 src/graph/interface/op_def.hpp).
const kernelspec::ExprLaneTable<OneDnnExprLane>& oneDnnExprTable() {
  static const kernelspec::ExprLaneTable<OneDnnExprLane> table = [] {
    using kernelspec::ExprOp;
    kernelspec::ExprLaneTable<OneDnnExprLane> lane;
    lane.delegatingVendorOps();
    // Registered FMA traits govern unannotated product-fed sums as well.
    lane.nodePolicy(emitOneDnnNodePolicy, admitOneDnnNodePolicy, /*everyNode=*/true);
    // Reasons for the primitives the vendor does not implement; each states what op::kind lacks or what was measured.
    const char* noInteger =
        "oneDNN Graph has no integer arithmetic: every compute op takes f32/bf16/f16 only (s8/u8 appear only in "
        "Quantize/Dequantize, s32 only in GenIndex/GreaterEqual)";
    const char* noPositionPrimitive =
        "oneDNN Graph has no per-element index primitive: GenIndex yields an s32 tensor and no op converts s32 to a "
        "compute type (TypeCast takes f32/bf16/f16)";
    // OUTPUT_EXTENT is the bound of the position OUTPUT_COORD reads, an index-typed value in the same family: the
    // lane declines both, as it builds no index-typed operand.
    const char* noExtentLeaf =
        "oneDNN Graph declines OUTPUT_EXTENT with OUTPUT_COORD, the position it bounds: the lane builds no index-typed "
        "operand (GenIndex yields an s32 tensor and no op converts s32 to a compute type, TypeCast takes f32/bf16/f16)";
    // Leaves: the lane's own binding of a partition input and of a constant-property logical tensor.
    lane.map(ExprOp::INPUT, kexprInput, nullptr, "dnnl::graph::logical_tensor")
        .map(ExprOp::SCALAR_PARAM, kexprScalarParam, nullptr, "dnnl::graph::logical_tensor::property_type::constant")
        .map(ExprOp::CONST_F, kexprConstF, nullptr, "dnnl::graph::logical_tensor::property_type::constant")
        // NEG flips the sign byte through the exact u8 byte forms (kexprNeg): the vendor has no negation op, and
        // Multiply(x, -1) keeps a NaN's sign.
        .map(ExprOp::NEG, kexprNeg, admitOneDnnNeg, "dnnl::graph::op::kind::Quantize")
        .map(ExprOp::ABS, kexprVendorUnary<dg::op::kind::Abs>, nullptr, "dnnl::graph::op::kind::Abs")
        .map(ExprOp::SQRT, kexprVendorUnary<dg::op::kind::Sqrt>, nullptr, "dnnl::graph::op::kind::Sqrt")
        // SQRT_SEED is the lane's own square root with no rounding promise; the vendor Sqrt is the one it maps.
        .map(ExprOp::SQRT_SEED, kexprVendorUnary<dg::op::kind::Sqrt>, nullptr, "dnnl::graph::op::kind::Sqrt")
        // RINT rounds to nearest, ties to even: the vendor's Round (op_def.hpp, eltwise_round), which the library
        // implements for an f32 input only, so bf16 / f16 compute casts through f32 (kexprRint, admitOneDnnRound).
        .map(ExprOp::RINT, kexprRint, admitOneDnnRound, "dnnl::graph::op::kind::Round")
        // EXP and TANH run at the vendor's accuracy (file header); LOG at f32 compute is composed to native's value
        // from exact range reduction (kexprLogLeaf).
        .map(ExprOp::EXP, kexprExpLeaf, admitOneDnnExpLeaf, "dnnl::graph::op::kind::Exp")
        .map(ExprOp::LOG, kexprLogLeaf, admitOneDnnLogLeaf, "dnnl::graph::op::kind::Log")
        .map(ExprOp::TANH, kexprVendorUnary<dg::op::kind::Tanh>, nullptr, "dnnl::graph::op::kind::Tanh")
        .map(ExprOp::ADD, kexprAdd, nullptr, "dnnl::graph::op::kind::Add")
        .map(ExprOp::SUB, kexprSub, nullptr, "dnnl::graph::op::kind::Subtract")
        .map(ExprOp::MUL, kexprMul, nullptr, "dnnl::graph::op::kind::Multiply")
        .map(ExprOp::DIV, kexprDiv, nullptr, "dnnl::graph::op::kind::Divide");
    // MAX / MIN are native's sd_max / sd_min ternaries, which return their second operand on a NaN in either operand
    // and on a tie: the vendor Maximum / Minimum in the same (a, b) order where kOneDnnOrderedPick is that slot rule.
    // Elsewhere they stay unassigned, and seal() derives them from their shared composition (a select over a
    // comparison, both listed below).
    if (kOneDnnPickOrdered) {
      lane.map(ExprOp::MAX, kexprMaxOp, nullptr, "dnnl::graph::op::kind::Maximum")
          .map(ExprOp::MIN, kexprMinOp, nullptr, "dnnl::graph::op::kind::Minimum");
    }
    lane.map(ExprOp::SELECT, kexprSelect, nullptr, "dnnl::graph::op::kind::Select")
        // FLOAT32 <-> BFLOAT16/HALF through the exact conversion forms, admitted wherever this build has them
        // (oneDnnExactConvertLimit).
        .map(ExprOp::STORAGE_ROUND, kexprStorageRound, admitOneDnnStorageRound, "dnnl::graph::op::kind::TypeCast")
        .map(ExprOp::CONVERT, kexprConvert, admitOneDnnConvert, "dnnl::graph::op::kind::TypeCast");
    // The select-over-compare shapes native's sd_max / sd_min are: the shared ExprLaneTable::mapIdiom mechanism
    // (KernelExprEmitter.h) recognizes them structurally (kernelspec::classifySelectCompareIdiom, never by op name,
    // ADR-0141), folds the compare child away and calls the statement with the idiom's operands. MAX / MIN fold to
    // the vendor Maximum / Minimum in their direct (x, y) order; MAX_SWAPPED (reluEquation's
    // select(x<threshold,threshold,x)) folds to kexprReluIdiom, which emits Maximum(threshold, x) so native's returned
    // operand x sits in the slot the vendor returns. All three are registered exactly where kOneDnnOrderedPick is a
    // slot rule; elsewhere none is, and each select reaches the lane over its comparison, which the static builder
    // carries exactly (oneDnnExactCompare).
    if (kOneDnnPickOrdered) {
      lane.mapIdiom(kernelspec::SelectCompareIdiom::MAX, kexprMaxIdiom)
          .mapIdiom(kernelspec::SelectCompareIdiom::MIN, kexprMinIdiom)
          .mapIdiom(kernelspec::SelectCompareIdiom::MAX_SWAPPED, kexprReluIdiom)
          .emitsSwapped(kernelspec::SelectCompareIdiom::MAX_SWAPPED);
    }
    // Every comparison is the one static builder over its operands' FLOAT32 words (oneDnnExactCompare, ADR-0201
    // Decision 7): GreaterEqual over ordered integers, IEEE's on every operand pair, so no measurement of the library
    // lists or declines one. admitOneDnnCompare admits it where its operands' words can be read and a reader takes
    // its boolean.
    for (const ExprOp comparison : {ExprOp::CMP_LT, ExprOp::CMP_LE, ExprOp::CMP_GT, ExprOp::CMP_GE, ExprOp::CMP_EQ,
                                    ExprOp::CMP_NE})
      lane.map(comparison, compareStatement(comparison), admitOneDnnCompare, "dnnl::graph::op::kind::GreaterEqual");
    // AND, OR and NOT: the library has no logical op, and over {0, 1} keys each is exact arithmetic ending in the same
    // GreaterEqual(truth, 0.5) (kexprLogical). ADR-0201 supersedes ADR-0184's "no vendor logical op" decline wherever
    // an exact composition exists (Decision 7 item 10); the same reader and operand rules admit them.
    for (const ExprOp logical : {ExprOp::AND, ExprOp::OR, ExprOp::NOT})
      lane.map(logical, logicalStatement(logical), admitOneDnnCompare, "dnnl::graph::op::kind::GreaterEqual");
    // What the vendor does not implement. Each rejection is the list's terminal answer for the primitive.
    lane.reject(ExprOp::SIN, "oneDNN Graph's op::kind has no Sin op (no trigonometric op at all)")
        .reject(ExprOp::POW,
                "oneDNN Graph declares a Pow op::kind (one data input, the exponent as the float attribute beta) but "
                "this build's CPU backend registers no pattern or kernel for it (oneDNN 3.8.1 src/graph/backend/dnnl: "
                "no Pow in patterns/single_op_pattern.cpp or any fusion pattern; eltwise_pow is reached only by the "
                "Reciprocal and DynamicQuantize lowerings), so a Pow partition is never is_supported()")
        .reject(ExprOp::LOG10,
                "oneDNN Graph's op::kind has Log (natural logarithm) and no base-10 logarithm: log(x) / ln(10) is two "
                "roundings where native's log10 is ADR-0196's composition, rounded once, so it is not the function "
                "the row states")
        .reject(ExprOp::LOG2,
                "oneDNN Graph's op::kind has Log (natural logarithm) and no base-2 logarithm: log(x) / ln(2) is two "
                "roundings where native's log2 is ADR-0196's composition, rounded once, so it is not the function "
                "the row states")
        .reject(ExprOp::FMOD, "oneDNN Graph's op::kind has no Mod or Fmod op")
        .reject(ExprOp::BIT_AND, noInteger)
        .reject(ExprOp::BIT_OR, noInteger)
        .reject(ExprOp::BIT_XOR, noInteger)
        .reject(ExprOp::BIT_NOT, noInteger)
        .reject(ExprOp::SHL, noInteger)
        .reject(ExprOp::SHR, noInteger)
        .reject(ExprOp::POSITION_WORD, noPositionPrimitive)
        .reject(ExprOp::OUTPUT_COORD, noPositionPrimitive)
        .reject(ExprOp::OUTPUT_EXTENT, noExtentLeaf)
        .reject(ExprOp::INPUT_GATHER, "oneDNN Graph's op::kind has no Gather op: no op reads a tensor at computed positions")
        .reject(ExprOp::REDUCE_POSITION,
                "oneDNN Graph's Reduce* ops fold values and return no position")
        .reject(ExprOp::BOUNDED_LOOP, "oneDNN Graph is a static dataflow graph: its op::kind has no loop op")
        .reject(ExprOp::BITCAST,
                "oneDNN Graph's op::kind has no bit-reinterpretation op: TypeCast converts values");
    lane.seal(kernelspec::kEngineOneDnnGraph);
    return lane;
  }();
  return table;
}

std::vector<OdValue> tokenValue(OdValue value) {
  std::vector<OdValue> result;
  result.push_back(std::move(value));
  return result;
}

// WIDEN/NARROW are the identity whenever the operand already holds the
// target dtype. A bf16 / f16 operand into a FLOAT32 compute, and a FLOAT32
// value into bf16 / f16 storage, go through the exact conversion forms
// (oneDnnExactWiden / oneDnnExactNarrow), which covers(WIDEN/NARROW) lists
// wherever this build has them (oneDnnExactConvertLimit).
std::vector<OdValue> tokenWiden(OneDnnExprLane& lane, const OdTokenArgs& args) {
  const OdValue& x = args.operands[0];
  if (x.get_data_type() == lane.compute) return tokenValue(x);
  if (x.get_data_type() == dg::logical_tensor::data_type::boolean) {
    // A boolean into a numeric compute is native's cast, 1 or 0 (oneDnnBooleanAsNumber: a Select of two f32
    // constants), then the exact narrowing into a 16-bit compute (both values are exact in either format).
    const OdValue numeric = oneDnnBooleanAsNumber(lane, x);
    if (lane.compute == dg::logical_tensor::data_type::f32) return tokenValue(numeric);
    if (lane.compute == dg::logical_tensor::data_type::bf16 || lane.compute == dg::logical_tensor::data_type::f16)
      return tokenValue(oneDnnExactNarrow(lane, numeric, lane.compute, "kexpr_widen_boolean"));
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: WIDEN from a boolean into a compute type with no exact composition");
  }
  const bool narrowSource = x.get_data_type() == dg::logical_tensor::data_type::bf16 ||
                            x.get_data_type() == dg::logical_tensor::data_type::f16;
  if (narrowSource && lane.compute == dg::logical_tensor::data_type::f32)
    return tokenValue(oneDnnExactWiden(lane, x, "kexpr_widen"));
  // Into a bf16/f16 compute (a lane computing at its own bf16/f16 storage, bindTypes) from another float storage:
  // native converts through float (float16.h, bfloat16.h), so the value is the FLOAT32 operand, or a 16-bit operand's
  // exact widen, narrowed once with native's rounding (oneDnnExactNarrow). A bare TypeCast keeps the vendor's own NaN,
  // signed-zero and denormal conventions instead. oneDnnUncomputableConversion declines the pair where this build has
  // no exact narrowing into the compute.
  if (lane.compute == dg::logical_tensor::data_type::bf16 || lane.compute == dg::logical_tensor::data_type::f16) {
    const OdValue wide = narrowSource ? oneDnnExactWiden(lane, x, "kexpr_widen_wide") : x;
    if (wide.get_data_type() != dg::logical_tensor::data_type::f32)
      THROW_EXCEPTION("OneDnnGraphKernelExprLane: WIDEN into a 16-bit compute from a value that is neither FLOAT32 nor "
                      "a 16-bit float");
    return tokenValue(oneDnnExactNarrow(lane, wide, lane.compute, "kexpr_widen"));
  }
  OdValue out = freshLike(lane, x, lane.compute);
  appendOp(lane, dg::op::kind::TypeCast, {x}, {out}, "kexpr_widen", /*broadcast=*/false);
  return tokenValue(out);
}

std::vector<OdValue> tokenNarrow(OneDnnExprLane& lane, const OdTokenArgs& args) {
  const OdValue& x = args.operands[0];
  dg::logical_tensor::data_type target = dg::logical_tensor::data_type::f32;
  if (args.type == DataType::BFLOAT16 || args.type == DataType::HALF) {
    // A narrow-float storage target: representability only, the cast computes nothing (bindTypes' MIXED pair).
    target = oneDnnGraphDataType(args.type);
    if (target == dg::logical_tensor::data_type::undef)
      THROW_EXCEPTION("OneDnnGraphKernelExprLane: NARROW target is not a dtype this lane holds");
  } else if (!oneDnnDtype(args.type, target)) {
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: NARROW target is not a dtype this lane holds");
  }
  if (x.get_data_type() == target) return tokenValue(x);
  if (target == dg::logical_tensor::data_type::boolean) {
    // A numeric value into BOOL storage is native's cast, x != 0 (NaN -> true, -0 -> false): the static comparison
    // over x's FLOAT32 word (oneDnnExactCompare), since op_def.hpp's TypeCast restricts T1/T2 to {f32, bf16, f16}.
    const auto from = x.get_data_type();
    if (from != dg::logical_tensor::data_type::f32 && from != dg::logical_tensor::data_type::bf16 &&
        from != dg::logical_tensor::data_type::f16)
      THROW_EXCEPTION("OneDnnGraphKernelExprLane: NARROW to BOOL from a value with no FLOAT32 word");
    return tokenValue(oneDnnExactCompare(lane, kernelspec::ExprOp::CMP_NE, x, requestF32(lane, 0.0f)));
  }
  if (x.get_data_type() == dg::logical_tensor::data_type::boolean) {
    // A boolean into numeric storage is native's cast, 1 or 0: a Select between the two f32 constants, then the exact
    // narrowing into a BFLOAT16 / HALF target (both values are exact in either format).
    // oneDnnConvertSelect reads the constants at the condition's shape, so the value has x's dims.
    const OdValue numeric = oneDnnConvertSelect(lane, x, requestF32(lane, 1.0f), requestF32(lane, 0.0f));
    if (target == dg::logical_tensor::data_type::f32) return tokenValue(numeric);
    if (target == dg::logical_tensor::data_type::bf16 || target == dg::logical_tensor::data_type::f16)
      return tokenValue(oneDnnExactNarrow(lane, numeric, target, "kexpr_narrow_boolean"));
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: NARROW from a boolean into a type with no exact composition");
    return {};
  }
  // A FLOAT32 value into BFLOAT16 / HALF storage: the exact narrowing (oneDnnExactNarrow), every bit native's
  // FLOAT_NARROW (ConversionCompositions.h's composeNarrowFloat: round-half-even, the sign of a zero, the canonical
  // NaN), which covers(NARROW) lists wherever this build has it (oneDnnExactConvertLimit).
  const bool narrowSource = x.get_data_type() == dg::logical_tensor::data_type::bf16 ||
                            x.get_data_type() == dg::logical_tensor::data_type::f16;
  if (target == dg::logical_tensor::data_type::bf16 || target == dg::logical_tensor::data_type::f16) {
    // A 16-bit value of the other format widens exactly to FLOAT32 first (every bf16/f16 value is an f32), so the
    // narrowing rounds once from the exact value: native's conversion through float (float16.h, bfloat16.h).
    const OdValue wide = narrowSource ? oneDnnExactWiden(lane, x, "kexpr_narrow_widen") : x;
    if (wide.get_data_type() != dg::logical_tensor::data_type::f32)
      THROW_EXCEPTION("OneDnnGraphKernelExprLane: NARROW into BFLOAT16/HALF from a value that is neither FLOAT32 nor a "
                      "16-bit float");
    return tokenValue(oneDnnExactNarrow(lane, wide, target, "kexpr_narrow"));
  }
  // A bf16/f16 value into a FLOAT32 target: every such value is an f32, so the NARROW is the exact widen.
  if (target == dg::logical_tensor::data_type::f32 && narrowSource)
    return tokenValue(oneDnnExactWiden(lane, x, "kexpr_narrow_widen"));
  THROW_EXCEPTION("OneDnnGraphKernelExprLane: NARROW reached a non-identity target outside covers(TensorOp::NARROW)");
  return {};
}

OdValue materializeOutput(OneDnnExprLane& lane, const OdValue& value, const dg::logical_tensor::dims& shape,
                          bool borrowed, std::string& reason);

OdValue materializeDeferred(OneDnnExprLane& lane, const OdValue& value) {
  const auto it = lane.deferredBroadcastShape.find(value.get_id());
  if (it == lane.deferredBroadcastShape.end()) return value;
  if (value.get_dims() == it->second) return value;
  std::string reason;
  const OdValue materialized = materializeOutput(lane, value, it->second, false, reason);
  if (!reason.empty()) THROW_EXCEPTION(("oneDNN BROADCAST: " + reason).c_str());
  return materialized;
}

// Broadcast is a tensor primitive, not just a promise that a later binary
// operation will broadcast. Central folds and contractions can consume it
// directly, so non-scalar broadcasts materialize their exact shape immediately,
// while scalar (0-D / 1-element) broadcasts stay deferred for binary/Select/Maximum
// ops' attr::auto_broadcast = "numpy" and materialize on demand in structural/fold/
// contraction consumers (materializeDeferred).
std::vector<OdValue> tokenBroadcast(OneDnnExprLane& lane, const OdTokenArgs& args) {
  const OdValue& src = args.operands.at(0);
  const dg::logical_tensor::dims target(args.shape.begin(), args.shape.end());
  if (src.get_dims() == target) return tokenValue(src);
  int64_t srcElements = 1;
  for (int64_t d : src.get_dims()) srcElements *= d;
  if (srcElements == 1 && !target.empty()) {
    lane.deferredBroadcastShape[src.get_id()] = target;
    return tokenValue(src);
  }
  std::string reason;
  const auto value = materializeOutput(lane, src, target, false, reason);
  if (!reason.empty()) THROW_EXCEPTION(("oneDNN BROADCAST: " + reason).c_str());
  return tokenValue(value);
}

// A bound input's constant is the same materialized property_type::constant
// logical tensor CONST_F/SCALAR_PARAM use (see literalValue/requestConstant
// above); `args.resolvedLiteral()` is the literal value, and `args.shape`
// (plan.space) is not consumed because the 0-d constant relies on the
// consuming op's own attr::auto_broadcast = "numpy" to reconcile shapes, the
// same way tokenBroadcast above does.
std::vector<OdValue> tokenFill(OneDnnExprLane& lane, const OdTokenArgs& args) {
  OdTokenArgs broadcast = args;
  broadcast.operands = {literalValue(lane, args.resolvedLiteral())};
  return tokenBroadcast(lane, broadcast);
}

// A layout move (`move`: StaticReshape or StaticTranspose over f32) of a one-byte code (oneDnnByteCodeDtype: an FP8
// code or a boolean), which neither op holds: the code's u8 storage view (oneDnnStorageView), a scale-1 Dequantize to
// f32 (every byte 0..255 is an exact f32 integer), the move, a scale-1 Quantize back to u8, and a view of that private
// result at the code's own type. No op reads the code as a number, so every byte is returned unchanged (a BOOL byte
// other than 0 / 1 included). Without a measured bit-exact u8 round trip it is a typed library limit
// (OneDnnNarrowFloatCopyLimit: the slot is declined and runs on another lane), never an emission defect.
template <typename Move>
static OdValue oneDnnByteCodeMove(OneDnnExprLane& lane, const OdValue& input, const char* widenLabel,
                                  const char* narrowLabel, Move move) {
  const dg::logical_tensor::data_type held = input.get_data_type();
  if (!oneDnnByteCodeDtype(held))
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: a byte-carried move of a value that is no one-byte code");
  std::string measured;
  if (!oneDnnQuantizedCopyExact(dg::logical_tensor::data_type::u8, measured))
    throw OneDnnNarrowFloatCopyLimit(std::string("oneDNN Graph has no measured bit-exact move of ") +
                                     (oneDnnFp8Dtype(held) ? "an FP8 code" : "a boolean") +
                                     "'s byte on this build (oneDnnQuantizedCopyExact(u8): " + measured + ")");
  const OdValue bytes = oneDnnStorageView(lane, input, dg::logical_tensor::data_type::u8);
  OdValue wide = freshShaped(lane, dg::logical_tensor::data_type::f32, input.get_dims());
  appendScaleOneQuantStep(lane, dg::op::kind::Dequantize, bytes, wide, widenLabel);
  const OdValue moved = move(wide);
  OdValue narrowed = freshShaped(lane, dg::logical_tensor::data_type::u8, moved.get_dims());
  appendScaleOneQuantStep(lane, dg::op::kind::Quantize, moved, narrowed, narrowLabel);
  lane.privateViewRoots.insert(narrowed.get_id());
  return oneDnnRegisterView(lane, narrowed, held, narrowed.get_dims(), oneDnnStridesOf(narrowed));
}

// The structural primitives the template expands READ from (KernelTemplates.h
// expandRead): StaticTranspose for an axis permutation or an F-order
// traversal, StaticReshape for the flatten. oneDNN Graph has no slice
// primitive, so PREFIX reads a strict prefix as a storage view of its box
// (tokenPrefix, after tokenReshape below; boxPrefixOnly): admission declines
// one that is no box instead of that statement failing.
std::vector<OdValue> tokenPermute(OneDnnExprLane& lane, const OdTokenArgs& args) {
  const OdValue input = materializeDeferred(
      lane, args.operands.empty() ? lane.streams.at(static_cast<size_t>(args.stream)) : args.operands[0]);
  const dg::logical_tensor::dims dims = input.get_dims();
  std::vector<int64_t> order(args.axes.begin(), args.axes.end());
  if (order.empty() && args.order == 'f' && dims.size() > 1)
    for (size_t i = 0; i < dims.size(); ++i) order.push_back(static_cast<int64_t>(dims.size() - 1 - i));
  if (order.empty()) return tokenValue(input);
  dg::logical_tensor::dims permuted;
  for (int64_t axis : order) permuted.push_back(dims.at(static_cast<size_t>(axis)));
  const dg::logical_tensor::data_type held = input.get_data_type();
  if (oneDnnByteCodeDtype(held))
    return tokenValue(oneDnnByteCodeMove(lane, input, "ks_permute_widen", "ks_permute_narrow", [&](const OdValue& wide) {
      OdValue out = freshShaped(lane, wide.get_data_type(), permuted);
      appendOp(lane, dg::op::kind::StaticTranspose, {wide}, {out}, "ks_permute", false);
      lane.emittedOps->back().set_attr(dg::op::attr::order, order);
      return out;
    }));
  const OneDnnLayoutCarrier carrier = oneDnnLayoutCarrierFor(held, OneDnnLayoutMove::TRANSPOSE);
  const bool carried = carrier != OneDnnLayoutCarrier::NONE;
  const OdValue source = carried ? oneDnnCarrierWiden(lane, carrier, input, "ks_permute_widen") : input;
  OdValue out = freshShaped(lane, source.get_data_type(), permuted);
  appendOp(lane, dg::op::kind::StaticTranspose, {source}, {out}, "ks_permute", false);
  lane.emittedOps->back().set_attr(dg::op::attr::order, order);
  return tokenValue(carried ? oneDnnCarrierNarrow(lane, carrier, out, held, "ks_permute_narrow") : out);
}

std::vector<OdValue> tokenReshape(OneDnnExprLane& lane, const OdTokenArgs& args) {
  const OdValue raw = args.operands.at(0);
  dg::logical_tensor::dims shape(args.shape.begin(), args.shape.end());
  const auto rawByteView = lane.byteViews.find(raw.get_id());
  const int64_t rawByteExtent = rawByteView == lane.byteViews.end() ? 1 : rawByteView->second;
  int64_t rawElements = 1;
  for (int64_t d : raw.get_dims()) rawElements *= d;
  int64_t targetElements = rawByteExtent;
  for (int64_t d : shape) targetElements *= d;
  // A tensor carrying a deferred broadcast for a different consumer (e.g. a pass-0 [1,1,1]
  // reduction broadcast to [2,2,3] for pass 1 and then reshaped to [1] by a later stage) must
  // not materialize that foreign broadcast when its un-broadcast element count already matches
  // the reshape target.
  const OdValue input = (rawElements == targetElements) ? raw : materializeDeferred(lane, raw);
  // A value held as its bytes reshapes its elements: the trailing byte axis stays innermost.
  const auto byteView = lane.byteViews.find(input.get_id());
  const int64_t byteExtent = byteView == lane.byteViews.end() ? 1 : byteView->second;
  if (byteExtent > 1) shape.push_back(byteExtent);
  if (input.get_dims() == shape) return tokenValue(input);
  // StaticReshape holds f32/bf16/f16 only: an s8/u8 value is reshaped in f32
  // between two scale-1 quant steps (exact on every s8/u8 value), and a
  // bf16/f16 value whose own reshape is not measured exact through a carrier:
  // two TypeCasts, or its bytes as an f32 integer word (oneDnnLayoutCarrierFor).
  const dg::logical_tensor::data_type held = input.get_data_type();
  // A one-byte code (an FP8 code, a boolean) reshapes as its u8 byte, which no op reads as a number
  // (oneDnnByteCodeMove). A boolean reaches here from every element-0 read of a whole BOOL operand (expandRead's
  // PREFIX then RESHAPE to the read's kept shape): StaticReshape over the boolean itself is refused by graph::add_op.
  if (oneDnnByteCodeDtype(held)) {
    if (byteExtent > 1) THROW_EXCEPTION("OneDnnGraphKernelExprLane: RESHAPE reached a byte-held one-byte code");
    return tokenValue(oneDnnByteCodeMove(lane, input, "ks_reshape_widen", "ks_reshape_narrow", [&](const OdValue& wide) {
      OdValue moved = freshShaped(lane, dg::logical_tensor::data_type::f32, shape);
      appendOp(lane, dg::op::kind::StaticReshape, {wide}, {moved}, "ks_reshape", false);
      setStaticReshapeShape(lane.emittedOps->back(), std::vector<int64_t>(shape.begin(), shape.end()));
      return moved;
    }));
  }
  const bool quantized = oneDnnQuantizedCopyDtype(held);
  const OneDnnLayoutCarrier carrier =
      quantized ? OneDnnLayoutCarrier::NONE : oneDnnLayoutCarrierFor(held, OneDnnLayoutMove::RESHAPE);
  const bool carried = carrier != OneDnnLayoutCarrier::NONE;
  OdValue source = input;
  if (quantized) {
    source = freshShaped(lane, dg::logical_tensor::data_type::f32, input.get_dims());
    appendScaleOneQuantStep(lane, dg::op::kind::Dequantize, input, source, "ks_reshape_widen");
  } else if (carried) {
    source = oneDnnCarrierWiden(lane, carrier, input, "ks_reshape_widen");
  }
  OdValue out = freshShaped(lane, source.get_data_type(), shape);
  appendOp(lane, dg::op::kind::StaticReshape, {source}, {out}, "ks_reshape", false);
  setStaticReshapeShape(lane.emittedOps->back(), std::vector<int64_t>(shape.begin(), shape.end()));
  if (quantized) {
    OdValue narrowed = freshShaped(lane, held, shape);
    appendScaleOneQuantStep(lane, dg::op::kind::Quantize, out, narrowed, "ks_reshape_narrow");
    if (byteExtent > 1) lane.byteViews[narrowed.get_id()] = byteExtent;
    return tokenValue(narrowed);
  }
  if (byteExtent > 1)
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: RESHAPE reached a byte-held value that is not u8");
  return tokenValue(carried ? oneDnnCarrierNarrow(lane, carrier, out, held, "ks_reshape_narrow") : out);
}

// PREFIX: operands[0]'s first `bound` elements in C order, of shape [bound] (every element when `bound` < 0). A flatten
// is tokenReshape's move to [bound], which keeps a byte-held value's trailing byte axis and moves s8/u8 and FP8 codes
// exactly. oneDNN Graph has no Slice-family op (op_def.hpp), so a strict prefix is read without one: boxPrefixOnly
// admission (TensorLaneTable::prefixRejection) admits only a prefix that is a box of the operand (prefixBoxAxis: the
// first c slabs of one axis, every later axis whole, every earlier axis at index 0), the elements of one strided box
// anchored at the operand's first element. That box is a view of the operand's own storage (oneDnnRegisterView over
// oneDnnViewRoot; OneDnnGraphBackend's oneDnnExactView describes it over the source's exact strides), flattened by
// tokenReshape when it has more than one axis. A view moves no value: every bit pattern -- a signed zero, a denormal,
// a NaN payload, a signalling NaN -- is read unchanged. A byte-held value's box keeps its trailing byte axis whole.
std::vector<OdValue> tokenPrefix(OneDnnExprLane& lane, const OdTokenArgs& args) {
  const OdValue input = materializeDeferred(lane, args.operands.at(0));
  const auto byteView = lane.byteViews.find(input.get_id());
  const int64_t byteExtent = byteView == lane.byteViews.end() ? 1 : byteView->second;
  const dg::logical_tensor::dims held = input.get_dims();
  const size_t rank = byteExtent > 1 ? held.size() - 1 : held.size();
  int64_t elements = 1;
  for (size_t a = 0; a < rank; ++a) elements *= held[a];
  const auto flatten = [&](const OdValue& value, int64_t count) {
    OdTokenArgs reshape;
    reshape.op = kernelspec::TensorOp::RESHAPE;
    reshape.operands = {value};
    reshape.shape = {count};
    return tokenReshape(lane, reshape);
  };
  if (args.bound < 0 || args.bound == elements) return flatten(input, elements);
  const int axis =
      kernelspec::prefixBoxAxis(std::vector<LongType>(held.begin(), held.begin() + static_cast<std::ptrdiff_t>(rank)),
                                args.bound);
  if (axis < 0 || args.bound > elements)
    THROW_EXCEPTION(("oneDNN Graph PREFIX reached a prefix of " + std::to_string(args.bound) + " of " +
                     std::to_string(elements) + " elements that is no box of its operand, which its boxPrefixOnly "
                     "admission declines")
                        .c_str());
  const OdValue root = oneDnnViewRoot(lane, input);
  const dg::logical_tensor::dims strides = oneDnnStridesOf(root);
  int64_t inner = 1;
  for (size_t a = static_cast<size_t>(axis) + 1; a < rank; ++a) inner *= held[a];
  // [c, held[axis + 1 ..]] at the root's strides from `axis` on: the byte axis, when there is one, is the last of them.
  dg::logical_tensor::dims box{args.bound / inner};
  box.insert(box.end(), held.begin() + axis + 1, held.end());
  const dg::logical_tensor::dims boxStrides(strides.begin() + axis, strides.end());
  OdValue view = oneDnnRegisterView(lane, root, input.get_data_type(), box, boxStrides);
  if (byteExtent > 1) lane.byteViews[view.get_id()] = byteExtent;
  if (static_cast<size_t>(axis) + 1 == rank) return tokenValue(view);
  return flatten(view, args.bound);
}

std::vector<OdValue> tokenSelect(OneDnnExprLane& lane, const OdTokenArgs& args) {
  const auto& yes = args.operands.at(1);
  const auto& no = args.operands.at(2);
  // Select is a non-reorder op: a bf16/f16 then/else whose own Select is not
  // measured exact is selected in f32 through a carrier (TypeCast, or its bytes
  // as an f32 integer word), each only where measured bit-exact
  // (oneDnnLayoutCarrierFor).
  const dg::logical_tensor::data_type held = yes.get_data_type();
  const OneDnnLayoutCarrier carrier = oneDnnLayoutCarrierFor(held, OneDnnLayoutMove::SELECT);
  const bool carried = carrier != OneDnnLayoutCarrier::NONE;
  std::vector<OdValue> operands = args.operands;
  if (carried) {
    operands[1] = oneDnnCarrierWiden(lane, carrier, yes, "ks_select_widen");
    // The selected value is stored at `held`, so an else branch of another type is first narrowed into it as native
    // narrows a FLOAT32 (oneDnnExactNarrow), then rides the same carrier as the then branch. The carrier's narrowing
    // is measured exact only on values `held` already represents.
    OdValue other = no;
    if (other.get_data_type() != held) {
      if (other.get_data_type() != dg::logical_tensor::data_type::f32)
        throw OneDnnNarrowFloatCopyLimit(std::string("oneDNN Graph selects a ") + oneDnnMovedTypeName(held) +
                                         " value through a carrier here, and its else branch is neither " +
                                         oneDnnMovedTypeName(held) + " nor FLOAT32");
      const std::string& limit = oneDnnExactNarrowLimit(held);
      if (!limit.empty()) throw OneDnnNarrowFloatCopyLimit(limit);
      other = oneDnnExactNarrow(lane, other, held, "ks_select_else_narrow");
    }
    operands[2] = oneDnnCarrierWiden(lane, carrier, other, "ks_select_widen");
  }
  operands[2] = oneDnnSelectElseAtCondition(lane, operands[0], operands[1], operands[2], "a SELECT token");
  OdValue out =
      freshShaped(lane, operands[1].get_data_type(), broadcastDims(operands[1].get_dims(), operands[2].get_dims()));
  // A condition is a value of the token graph, which another token may also read (two SELECTs of different ranks, or
  // a SELECT and a CAST of one mask): a condition produced in the slot is raised by ops, a slot input or constant by
  // a view (oneDnnExprSelectCondition), so no produced value is read both directly and through a view.
  operands[0] = oneDnnExprSelectCondition(lane, operands[0], out.get_dims().size());
  appendOp(lane, dg::op::kind::Select, operands, {out}, "ks_select", true);
  return tokenValue(carried ? oneDnnCarrierNarrow(lane, carrier, out, held, "ks_select_narrow") : out);
}

// dnnl_graph's entry/attribute identifiers ARE enum values in its public C
// ABI. Metadata spells those values canonically, so no second named op or
// attribute registry is needed here. The SDK's attribute ranges define their
// serialization types; this routine knows no KernelSpec names or semantics.
int oneDnnApiCode(const std::string& value) {
  size_t end = 0;
  int code = 0;
  try {
    code = std::stoi(value, &end);
  } catch (const std::exception&) {
    // std::stoi throws invalid_argument/out_of_range for anything that isn't
    // a parseable leading integer (e.g. a central attribute name that was
    // never re-namespaced to this vendor's numeric enum). Fall through to the
    // canonical-form check below so every non-canonical value takes the same
    // admission-decline path instead of an uncaught exception during emission.
    end = 0;
  }
  if (end != value.size() || value != std::to_string(code))
    THROW_EXCEPTION("oneDNN Graph API identifier is not a canonical enum value");
  return code;
}

// Shape-only API translation. These entries are reusable VIEW primitives,
// never a row, op identity, contraction recipe or mathematical program.
std::vector<OdValue> oneDnnStaticView(OneDnnExprLane& lane, const kernelspec::ResolvedProgramCall& call,
                                    const std::vector<OdValue>& values) {
  // ADR-0159 B7: decodeStaticViewCall (StaticViewRegion.h) runs the shared
  // central-side ladder this used to duplicate (OpenVINO's
  // openVinoStaticView ran the byte-identical ladder). The one vendor-SDK
  // check this lane still makes itself -- comparing dg::logical_tensor's own
  // dims/data_type against the central descriptor -- is passed in as two
  // booleans instead of being re-derived centrally.
  if (values.size() != 1) THROW_EXCEPTION("oneDNN static-view ABI has an incomplete boundary");
  const bool haveOperand = call.operands.size() == 1;
  const bool shapeOk = haveOperand && values[0].get_dims() ==
                                          dg::logical_tensor::dims(call.operands[0].shape.begin(), call.operands[0].shape.end());
  const bool typeOk = haveOperand && values[0].get_data_type() == oneDnnGraphDataType(call.operands[0].type);
  const kernelspec::DecodedStaticView view = kernelspec::decodeStaticViewCall(call, shapeOk, typeOk);
  // A view moves the value and computes nothing, so it is the PERMUTE / RESHAPE token's own move
  // (tokenPermute / tokenReshape). StaticTranspose and StaticReshape are non-reorder ops, which oneDNN's
  // dtype_check_pass isolates into an unsupported partition when they hold a bf16/f16 port the CPU has no native
  // support for (a matmul part's transposed 16-bit operand, presented here by wholeMatmulInput). The tokens take the
  // value's measured exact form (oneDnnLayoutCarrierFor: the op over the type itself, the TypeCast f32 carrier, or
  // the f32 word carrier) and otherwise throw OneDnnNarrowFloatCopyLimit, which probeEmission declines at admission
  // (oneDnnCopyLimitVerdict), never an emission defect.
  OdTokenArgs move;
  move.operands = values;
  if (call.entry == "StaticTranspose") {
    if (view.axes.size() != view.inputShape.size())
      THROW_EXCEPTION("oneDNN transpose has an incomplete central permutation");
    move.op = kernelspec::TensorOp::PERMUTE;
    move.axes.assign(view.axes.begin(), view.axes.end());
  } else if (call.entry == "StaticReshape") {
    if (!view.axes.empty()) THROW_EXCEPTION("oneDNN reshape received an unconsumed central permutation");
    move.op = kernelspec::TensorOp::RESHAPE;
    move.shape = view.outputShape;
  } else {
    THROW_EXCEPTION("oneDNN static-view ABI entry is not registered");
  }
  const std::vector<OdValue> moved =
      move.op == kernelspec::TensorOp::PERMUTE ? tokenPermute(lane, move) : tokenReshape(lane, move);
  if (moved.size() != 1 || moved[0].get_data_type() != values[0].get_data_type() ||
      moved[0].get_dims() != dg::logical_tensor::dims(view.outputShape.begin(), view.outputShape.end()))
    THROW_EXCEPTION("oneDNN static view did not move its value to the central descriptor's shape and type");
  return moved;
}

// Translates one central CONVOLUTION/1 or POOL/1 region (RowDispatch.cpp's
// dispatchProgramMetadata) onto oneDNN Graph's convolution and pooling
// primitives. The mapping that matched (appendOneDnnWindowMappings, below)
// already pinned every semantic these primitives implement exactly as the
// region states it -- the expansion, the boundary/accumulation tuple (FLOAT32
// for a convolution; FLOAT32, HALF or BFLOAT16 storage for an average pool and
// a max-pool backward, INT8 or UINT8 for a max-pool forward, every pool run on
// f32 between exact conversions), the association/rounding/tie policy, the max
// rule (native's, composed below), no fused activation and no temporal history
// -- so this reads only the projected geometry, layout and operand roles. It never sees a row, a slot or an op identity: `call.entry` names the
// vendor primitive family the mapping selected, and weight layouts the SDK
// has no weights_format for are presented through StaticTranspose/
// StaticReshape.
std::vector<OdValue> oneDnnWindowRegion(OneDnnExprLane& lane, const kernelspec::ResolvedProgramCall& call,
                                        const std::vector<OdValue>& values) {
  using Kind = kernelspec::ProgramAttribute::Kind;
  using K = dg::op::kind;
  using A = dg::op::attr;
  using Dims = dg::logical_tensor::dims;
  const auto f32 = dg::logical_tensor::data_type::f32;
  if (call.revision != 1 || values.size() != call.operands.size() || values.size() != call.inputs.size() ||
      call.results.empty() || call.results.size() != call.outputs.size())
    THROW_EXCEPTION("oneDNN window ABI has an incomplete boundary");
  std::unordered_map<std::string, const kernelspec::ProgramAttribute*> attributes;
  for (const auto& attribute : call.attributes)
    if (!attributes.emplace(attribute.name, &attribute).second)
      THROW_EXCEPTION("oneDNN window ABI has a duplicate attribute");
  const auto attributeOf = [&](const std::string& name, Kind kind) -> const kernelspec::ProgramAttribute& {
    const auto found = attributes.find(name);
    if (found == attributes.end() || found->second->kind != kind)
      THROW_EXCEPTION(("oneDNN window ABI is missing central attribute " + name).c_str());
    return *found->second;
  };
  const auto integers = [&](const std::string& name) -> const std::vector<LongType>& {
    return attributeOf(name, Kind::INTEGERS).integers;
  };
  for (size_t i = 0; i < values.size(); ++i) {
    const auto& descriptor = call.operands[i];
    if (descriptor.quantFormat != kernelspec::QuantFormat::NONE ||
        values[i].get_data_type() != oneDnnGraphDataType(descriptor.type) ||
        values[i].get_dims() != Dims(descriptor.shape.begin(), descriptor.shape.end()) ||
        integers("input_shape_" + std::to_string(i)) != descriptor.shape)
      THROW_EXCEPTION("oneDNN window operand differs from its central region descriptor");
  }
  // Every result's element type and extents. A pool region holds FLOAT32, HALF, BFLOAT16, INT8 or UINT8 (it runs on
  // f32 and converts back once, below); a convolution region holds FLOAT32 alone (its mappings state no other
  // storage), and its f32 results are minted where the convolution is built.
  std::vector<dg::logical_tensor::data_type> resultTypes;
  std::vector<Dims> resultDims;
  for (size_t k = 0; k < call.results.size(); ++k) {
    const auto& descriptor = call.results[k];
    const auto resultType = oneDnnGraphDataType(descriptor.type);
    if (descriptor.quantFormat != kernelspec::QuantFormat::NONE ||
        (resultType != f32 && resultType != dg::logical_tensor::data_type::bf16 &&
         resultType != dg::logical_tensor::data_type::f16 && !oneDnnQuantizedCopyDtype(resultType)) ||
        integers("output_shape_" + std::to_string(k)) != descriptor.shape)
      THROW_EXCEPTION("oneDNN window result differs from its central region descriptor");
    resultTypes.push_back(resultType);
    resultDims.emplace_back(descriptor.shape.begin(), descriptor.shape.end());
  }
  std::vector<OdValue> results;
  // The region's geometry, layout, roles and pooling literals are decoded
  // centrally (kernelspec::decodeWindowRegion), once for every translating
  // lane -- including the activation-free check: the epilogue arrives only as
  // an opaque central key and its scalars must be empty.
  const kernelspec::WindowRegion region = kernelspec::decodeWindowRegion(call);
  if (!region.ok()) THROW_EXCEPTION(("oneDNN window ABI: " + region.reason).c_str());

  const std::string& entry = call.entry;
  static const std::string kBackward = "Backward";
  const bool backward = entry.size() > kBackward.size() &&
                        entry.compare(entry.size() - kBackward.size(), kBackward.size(), kBackward) == 0;
  const std::string primitive = backward ? entry.substr(0, entry.size() - kBackward.size()) : entry;
  const bool maxPool = primitive == "MaxPool";
  const bool avgPool = primitive == "AvgPool";
  const bool pool = maxPool || avgPool;
  const bool grouped = primitive == "GroupedConvolution";
  const bool transposed = primitive == "ConvTranspose";
  if (!pool && !grouped && !transposed && primitive != "Convolution")
    THROW_EXCEPTION("oneDNN window ABI entry is not registered");
  K dataKind = K::Convolution;
  K weightKind = K::ConvolutionBackwardWeights;
  if (maxPool) {
    dataKind = backward ? K::MaxPoolBackward : K::MaxPool;
  } else if (avgPool) {
    dataKind = backward ? K::AvgPoolBackward : K::AvgPool;
  } else if (transposed) {
    dataKind = backward ? K::ConvTransposeBackwardData : K::ConvTranspose;
    weightKind = K::ConvTransposeBackwardWeights;
  } else {
    dataKind = backward ? K::ConvolutionBackwardData : K::Convolution;
  }

  const int spatial = region.spatial;
  const auto asDims = [](const std::vector<LongType>& value) { return std::vector<int64_t>(value.begin(), value.end()); };
  const std::vector<int64_t> kernel = asDims(region.kernel);
  const std::vector<int64_t> strides = asDims(region.strides);
  const std::vector<int64_t> dilations = asDims(region.dilations);
  const std::vector<int64_t> padsBegin = asDims(region.padsBegin);
  const std::vector<int64_t> padsEnd = asDims(region.padsEnd);
  const bool channelsFirst = region.channelsFirst;
  const int channelAxis = channelsFirst ? 1 : spatial + 1;
  const auto& roles = region.roles;
  const auto& extended = region.extended;
  const auto operandAt = [&](LongType index) -> OdValue {
    if (index < 0 || static_cast<size_t>(index) >= values.size())
      THROW_EXCEPTION("oneDNN window role names no region operand");
    return values[static_cast<size_t>(index)];
  };
  const auto resultAt = [&](LongType index) -> OdValue {
    if (index < 0 || static_cast<size_t>(index) >= results.size())
      THROW_EXCEPTION("oneDNN window role names no region result");
    return results[static_cast<size_t>(index)];
  };
  const auto setGeometry = [&](dg::op& op) {
    op.set_attr(A::strides, strides);
    op.set_attr(A::pads_begin, padsBegin);
    op.set_attr(A::pads_end, padsEnd);
    op.set_attr(A::data_format, std::string(channelsFirst ? "NCX" : "NXC"));
  };
  const auto reshapeInto = [&](const OdValue& value, const OdValue& result) {
    appendOp(lane, K::StaticReshape, {value}, {result}, "central_window_reshape", /*broadcast=*/false);
    lane.emittedOps->back().set_attr(A::shape, std::vector<int64_t>(result.get_dims()));
    lane.emittedOps->back().set_attr(A::special_zero, false);
  };

  if (pool) {
    // Region operand 0 is the image; operand 1 the pooled-space gradient.
    if (values.size() != (backward ? 2u : 1u) || resultTypes.size() != 1)
      THROW_EXCEPTION("oneDNN pooling region arity differs from its primitive");
    // Every pool runs on f32. A HALF / BFLOAT16 operand widens exactly (oneDnnExactWiden) and the f32 result narrows
    // once with native's own rounding (oneDnnExactNarrow, subnormals kept): the window's arithmetic type is FLOAT32
    // for every average and every backward (pooling ADR 0181 rule 2). An INT8 / UINT8 operand is Dequantized at
    // scale 1 (every code is an f32 integer) and its max, one of those integers, Quantized back at scale 1.
    const auto widened = [&](const OdValue& value) -> OdValue {
      if (value.get_data_type() == f32) return value;
      if (oneDnnQuantizedCopyDtype(value.get_data_type())) {
        OdValue wide = freshLike(lane, value, f32);
        appendScaleOneQuantStep(lane, K::Dequantize, value, wide, "central_window_widen_integer");
        return wide;
      }
      return oneDnnExactWiden(lane, value, "central_window_widen");
    };
    const auto narrowed = [&](const OdValue& value) -> OdValue {
      if (resultTypes[0] == f32) return value;
      if (oneDnnQuantizedCopyDtype(resultTypes[0])) {
        OdValue code = freshLike(lane, value, resultTypes[0]);
        appendScaleOneQuantStep(lane, K::Quantize, value, code, "central_window_narrow_integer");
        return code;
      }
      return oneDnnExactNarrow(lane, value, resultTypes[0], "central_window_narrow");
    };
    const Dims pooledDims = backward ? values[1].get_dims() : resultDims[0];
    const auto windowOp = [&](K kind, const std::vector<OdValue>& ins, const Dims& outDims,
                              const char* name) -> OdValue {
      OdValue out = freshShaped(lane, f32, outDims);
      appendOp(lane, kind, ins, {out}, name, /*broadcast=*/false);
      dg::op& op = lane.emittedOps->back();
      setGeometry(op);
      op.set_attr(A::kernel, kernel);
      if (kind == K::AvgPool || kind == K::AvgPoolBackward) {
        if (region.excludePad < 0) THROW_EXCEPTION("oneDNN average-pooling mapping has no exclude_pad literal");
        op.set_attr(A::exclude_pad, region.excludePad != 0);
        if (kind == K::AvgPoolBackward) op.set_attr(A::src_shape, std::vector<int64_t>(outDims));
      } else {
        op.set_attr(A::dilations, dilations);
      }
      return out;
    };
    if (avgPool) {
      if (backward)
        return {narrowed(windowOp(K::AvgPoolBackward, {widened(values[1])}, resultDims[0], "central_window_pool"))};
      return {narrowed(windowOp(K::AvgPool, {widened(values[0])}, resultDims[0], "central_window_pool"))};
    }
    // Native's max fold (kWindowMaxNanFirstPolicy, ADR-0182): the first in-range tap seeds it, the first NaN wins with
    // its own bits, a strictly greater tap replaces (a tie, +0 / -0 included, keeps the earlier tap) and a window with
    // no in-range tap writes +0. kWindowMaxPolicy, which an integer region whose every window holds a tap states, is
    // the same fold there.
    //   * Forward, INT8 / UINT8 (the only forward rows, appendOneDnnWindowMappings): every tap is an ordered integer
    //     with no NaN and no signed zero, so the library's MaxPool over the widened codes is the fold; under
    //     kWindowMaxNanFirstPolicy a window with no in-range tap writes 0, which MaxPool over a ones image marks (the
    //     library's seed, below 0, exactly there).
    //   * Backward, FLOAT32 / HALF / BFLOAT16: native routes a window's gradient to its first NaN, to its first tap
    //     when every tap is -inf, and otherwise to its first strictly largest tap. Every element is classed
    //       level(x) = 2 at a NaN (oneDnnNanMarkOfHalves: the word's exact halves, no measured comparison),
    //                   0 at -inf (GreaterEqual(-inf, x) on an ordered x), 1 at every other value;
    //     and every window by MaxPool(level). MaxPoolBackward over `level` carries the NaN and all -inf windows (the
    //     first tap of the window's largest class is exactly native's tap, whatever the NaN payloads);
    //     MaxPoolBackward over x carries every other window, whose argmax the library computes as native does: its
    //     taps are ordered, the library compares +0 and -0 equal as native does, and the mapping's first-tie rule
    //     keeps the earlier tap. The routes land on disjoint elements -- a NaN or -inf element is never the argmax of
    //     a window holding a larger class, and a class-1 element is never the first tap of a NaN or all -inf window
    //     -- so each element takes its own route's sum by its level; a window reaches the other route as +0.
    // A floating forward has no row: over overlapping windows the library's MaxPool cannot return the first NaN's
    // own bits nor the earlier tap's zero sign, and no position-in-window exists without a gather.
    if (region.maxPolicy != kernelspec::kWindowMaxNanFirstPolicy && region.maxPolicy != kernelspec::kWindowMaxPolicy)
      THROW_EXCEPTION("oneDNN max-pooling region states a max_policy this lane does not fold");
    const float infinity = std::numeric_limits<float>::infinity();
    const auto c = [&](float value) { return requestF32(lane, value); };
    const auto atLeast = [&](const OdValue& a, const OdValue& b) { return oneDnnConvertAtLeast(lane, a, b); };
    const auto pick = [&](const OdValue& condition, const OdValue& ifTrue, const OdValue& ifFalse) {
      return oneDnnConvertSelect(lane, condition, ifTrue, ifFalse);
    };
    const OdValue x = widened(values[0]);
    if (!backward) {
      if (!oneDnnQuantizedCopyDtype(resultTypes[0]))
        THROW_EXCEPTION("oneDNN max-pooling forward reached a floating region, which no mapping of this lane states");
      OdValue out = windowOp(K::MaxPool, {x}, pooledDims, "central_window_pool");
      if (region.maxPolicy == kernelspec::kWindowMaxNanFirstPolicy) {
        const OdValue ones = pick(atLeast(x, x), c(1.0f), c(1.0f));
        const OdValue tapWindow = atLeast(windowOp(K::MaxPool, {ones}, pooledDims, "central_window_max_taps"), c(0.0f));
        out = pick(tapWindow, out, c(0.0f));
      }
      return {narrowed(out)};
    }
    if (region.maxPolicy != kernelspec::kWindowMaxNanFirstPolicy)
      THROW_EXCEPTION("oneDNN max-pooling backward region states a max_policy other than native's NaN-first fold");
    const OdValue nanMark = oneDnnNanMarkOfHalves(lane, oneDnnWordHalves(lane, x, "central_window_max_word"));
    const OdValue level = pick(atLeast(nanMark, c(1.0f)), c(2.0f), pick(atLeast(c(-infinity), x), c(0.0f), c(1.0f)));
    const OdValue windowClass = windowOp(K::MaxPool, {level}, pooledDims, "central_window_max_class");
    const OdValue nanWindow = atLeast(windowClass, c(2.0f));
    const OdValue valueWindow = atLeast(windowClass, c(1.0f));
    const OdValue gradient = widened(values[1]);
    const OdValue zero = c(0.0f);
    const OdValue classRouted = pick(nanWindow, gradient, pick(valueWindow, zero, gradient));
    const OdValue valueRouted = pick(valueWindow, pick(nanWindow, zero, gradient), zero);
    const OdValue toClass =
        windowOp(K::MaxPoolBackward, {level, classRouted}, resultDims[0], "central_window_pool_class");
    const OdValue toValue = windowOp(K::MaxPoolBackward, {x, valueRouted}, resultDims[0], "central_window_pool");
    const OdValue dx = pick(atLeast(level, c(2.0f)), toClass, pick(atLeast(level, c(1.0f)), toValue, toClass));
    return {narrowed(dx)};
  }
  for (size_t k = 0; k < resultTypes.size(); ++k) {
    if (resultTypes[k] != f32) THROW_EXCEPTION("oneDNN convolution region holds a result that is not FLOAT32");
    results.push_back(freshShaped(lane, f32, resultDims[k]));
  }

  // Convolution families. The central reading of weight_layout
  // (kernelspec::convolutionWeightsToFormat1) gives the permutation to the
  // [leading channel slot, trailing channel slot, kernel...] order, which
  // oneDNN Graph reads as OIX (IOX when transposed). wFormat 0 is already
  // oneDNN's XIO (XOI when transposed) and is read without a transpose. A
  // grouped (depthwise) row's slots are [mC, iC]; oneDNN's grouped weights
  // are group-major [iC * mC, 1, k...], so the two slots swap before the
  // reshape and the group count is the weights' own iC extent.
  // kernelspec::windowWeights states the format-1 permutation (grouped slots
  // swapped) and the group count; this lane keeps wFormat 0 untransposed
  // because oneDNN Graph reads it directly as XIO / XOI.
  const LongType wFormat = region.weightLayout;
  const OdValue data = operandAt(roles[0]);
  OdValue weight = operandAt(roles[1]);
  const Dims rawWeightDims = weight.get_dims();
  const kernelspec::WindowWeights weights =
      kernelspec::windowWeights(region, std::vector<LongType>(rawWeightDims.begin(), rawWeightDims.end()), grouped);
  if (!weights.reason.empty()) THROW_EXCEPTION(("oneDNN " + weights.reason).c_str());
  const int64_t groups = static_cast<int64_t>(weights.groups);
  std::vector<int64_t> permutation;
  if (grouped || wFormat != 0) permutation = weights.permutation;
  Dims permutedShape;
  if (!permutation.empty()) {
    const Dims original = weight.get_dims();
    for (int64_t axis : permutation) permutedShape.push_back(original.at(static_cast<size_t>(axis)));
    const OdValue permuted = freshShaped(lane, weight.get_data_type(), permutedShape);
    appendOp(lane, K::StaticTranspose, {weight}, {permuted}, "central_window_weights", /*broadcast=*/false);
    lane.emittedOps->back().set_attr(A::order, permutation);
    weight = permuted;
  } else {
    permutedShape = weight.get_dims();
  }
  Dims weightShape = weight.get_dims();
  if (grouped) {
    weightShape = {groups * static_cast<int64_t>(region.depthMultiplier), 1};
    weightShape.insert(weightShape.end(), kernel.begin(), kernel.end());
    const OdValue groupedWeight = freshShaped(lane, weight.get_data_type(), weightShape);
    reshapeInto(weight, groupedWeight);
    weight = groupedWeight;
  }
  const std::string weightsFormat = grouped || wFormat != 0 ? (transposed ? "IOX" : "OIX")
                                                            : (transposed ? "XOI" : "XIO");
  const auto setConvolution = [&](dg::op& op) {
    setGeometry(op);
    op.set_attr(A::dilations, dilations);
    op.set_attr(A::groups, groups);
    op.set_attr(A::weights_format, weightsFormat);
  };
  if (!backward) {
    if (results.size() != 1) THROW_EXCEPTION("oneDNN convolution region writes exactly one output");
    std::vector<OdValue> ins{data, weight};
    if (region.hasBias) {
      OdValue bias = operandAt(roles[2]);
      if (bias.get_dims().size() != 1) {
        const OdValue vector = freshShaped(lane, bias.get_data_type(),
                                           Dims{results[0].get_dims().at(static_cast<size_t>(channelAxis))});
        reshapeInto(bias, vector);
        bias = vector;
      }
      ins.push_back(bias);
    }
    appendOp(lane, dataKind, ins, {results[0]}, "central_window_convolution", /*broadcast=*/false);
    setConvolution(lane.emittedOps->back());
    return results;
  }

  const OdValue gradient = operandAt(extended[1]);
  const OdValue dataGradient = resultAt(extended[2]);
  const OdValue weightGradient = resultAt(extended[3]);
  if (grouped) {
    // oneDNN Graph's ConvolutionBackwardData cannot compile groups > 1: its
    // dnnl backend (oneDNN 3.8.1 passes/transform.cpp
    // conv_bwd_data_canonicalization) inserts to_group and resets the op's
    // groups to 1 without marking it canonicalized, so
    // infer_dnnl_conv_bwd_data_output_shape (dnnl_shape_infer.cpp) never folds
    // the 5-D grouped weights back and the frontend shape inference rejects
    // them (invalid_shape). The grouped data gradient is therefore stated as
    // the primitive that is, by definition, convolution backward-data: the
    // grouped transposed convolution of the upstream gradient over the same
    // weights. The group-major OIX tensor [G * mC, 1, k...] read as
    // ConvTranspose IOX is [I = G * mC, O / G = 1, k...] -- the identical
    // memory and the identical channel grouping -- and the transposed window
    // places tap k of gradient position o at image position
    // o * stride - padBegin + k * dilation, exactly the convolution's
    // forward window. The image extent the strided window cannot reach is
    // the output_padding, read from the central spatial_input/spatial_output
    // extents of this region.
    const std::vector<int64_t> imageExtent = asDims(region.spatialInput);
    const std::vector<int64_t> gradientExtent = asDims(region.spatialOutput);
    std::vector<int64_t> outputPadding(static_cast<size_t>(spatial));
    for (size_t d = 0; d < outputPadding.size(); ++d) {
      const int64_t reached = strides[d] * (gradientExtent[d] - 1) + dilations[d] * (kernel[d] - 1) + 1 -
                              padsBegin[d] - padsEnd[d];
      outputPadding[d] = imageExtent[d] - reached;
      if (strides[d] < 1 || outputPadding[d] < 0 || outputPadding[d] >= strides[d])
        THROW_EXCEPTION("oneDNN grouped convolution region's extents disagree with its central window geometry");
    }
    appendOp(lane, K::ConvTranspose, {gradient, weight}, {dataGradient}, "central_window_data_gradient",
             /*broadcast=*/false);
    dg::op& op = lane.emittedOps->back();
    setGeometry(op);
    op.set_attr(A::dilations, dilations);
    op.set_attr(A::groups, groups);
    op.set_attr(A::weights_format, std::string("IOX"));
    op.set_attr(A::output_padding, outputPadding);
  } else {
    appendOp(lane, dataKind, {gradient, weight}, {dataGradient}, "central_window_data_gradient", /*broadcast=*/false);
    dg::op& op = lane.emittedOps->back();
    setConvolution(op);
    if (!transposed) op.set_attr(A::dst_shape, std::vector<int64_t>(dataGradient.get_dims()));
  }
  const bool presented = !permutation.empty() || grouped;
  OdValue weightResult = presented ? freshShaped(lane, f32, weightShape) : weightGradient;
  appendOp(lane, weightKind, {data, gradient}, {weightResult}, "central_window_weight_gradient", /*broadcast=*/false);
  {
    dg::op& op = lane.emittedOps->back();
    setConvolution(op);
    op.set_attr(A::weights_shape, std::vector<int64_t>(weightShape));
  }
  if (grouped) {
    const OdValue ungrouped = freshShaped(lane, f32, permutedShape);
    reshapeInto(weightResult, ungrouped);
    weightResult = ungrouped;
  }
  if (!permutation.empty()) {
    std::vector<int64_t> inverse(permutation.size());
    for (size_t d = 0; d < permutation.size(); ++d) inverse[static_cast<size_t>(permutation[d])] = static_cast<int64_t>(d);
    appendOp(lane, K::StaticTranspose, {weightResult}, {weightGradient}, "central_window_weight_gradient_layout",
             /*broadcast=*/false);
    lane.emittedOps->back().set_attr(A::order, inverse);
  }
  if (extended[5] >= 0) {
    // The bias gradient is the upstream gradient summed over every axis but
    // the channel axis.
    const OdValue biasGradient = resultAt(extended[5]);
    std::vector<int64_t> axes;
    for (int d = 0; d < spatial + 2; ++d)
      if (d != channelAxis) axes.push_back(d);
    const OdValue summed = freshShaped(lane, f32, Dims{gradient.get_dims().at(static_cast<size_t>(channelAxis))});
    appendOp(lane, K::ReduceSum, {gradient}, {summed}, "central_window_bias_gradient", /*broadcast=*/false);
    lane.emittedOps->back().set_attr(A::axes, axes);
    lane.emittedOps->back().set_attr(A::keep_dims, false);
    reshapeInto(summed, biasGradient);
  }
  return results;
}

std::vector<OneDnnExprLane::Value> OneDnnExprLane::emitMappedCall(
    const kernelspec::ResolvedProgramCall& call, const std::vector<Value>& operands) {
  if (call.route == kernelspec::ProgramRoute::TRANSLATE && call.api == "onednn.static_view")
    return oneDnnStaticView(*this, call, operands);
  if (call.route == kernelspec::ProgramRoute::TRANSLATE && call.api == "onednn.window")
    return oneDnnWindowRegion(*this, call, operands);
  if (call.route != kernelspec::ProgramRoute::DELEGATE || call.api != "onednn.graph" || call.revision != 1)
    THROW_EXCEPTION("oneDNN mapped call does not name the installed delegated graph schema ABI");
  if (call.operands.size() != operands.size())
    THROW_EXCEPTION("oneDNN mapped operands do not match the resolved primitive signature");
  for (size_t i = 0; i < operands.size(); ++i) {
    const auto& descriptor = call.operands[i];
    if (descriptor.quantFormat != kernelspec::QuantFormat::NONE ||
        operands[i].get_data_type() != oneDnnGraphDataType(descriptor.type) ||
        operands[i].get_dims() != dg::logical_tensor::dims(descriptor.shape.begin(), descriptor.shape.end()))
      THROW_EXCEPTION("oneDNN mapped operand differs from its central primitive descriptor");
  }
  const int kind = oneDnnApiCode(call.entry);
  if (kind < dnnl_graph_op_abs || kind >= dnnl_graph_op_last_symbol ||
      kind == dnnl_graph_op_end || kind == dnnl_graph_op_wildcard)
    THROW_EXCEPTION("oneDNN mapped call does not name an executable API entry");
  // Primitive results may be temporaries, not framework outputs. Their exact
  // dtype/shape/strides come from central region resolution in API result order;
  // indexing the enclosing kernel's outputs would truncate a composed program.
  if (call.results.size() != call.outputs.size())
    THROW_EXCEPTION("oneDNN mapped results have no complete central descriptors");
  std::vector<Value> results;
  for (const auto& descriptor : call.results) {
    const auto dtype = oneDnnGraphDataType(descriptor.type);
    if (descriptor.quantFormat != kernelspec::QuantFormat::NONE || dtype == dg::logical_tensor::data_type::undef)
      THROW_EXCEPTION("oneDNN mapped result storage has no vendor representation");
    const dg::logical_tensor::dims dims(descriptor.shape.begin(), descriptor.shape.end());
    const dg::logical_tensor::dims strides(descriptor.strides.begin(), descriptor.strides.end());
    if (dims.size() != strides.size())
      THROW_EXCEPTION("oneDNN mapped result descriptor is missing exact strides");
    results.emplace_back((*nextTensorId)++, dtype, dims, strides);
    if (intermediates) intermediates->push_back(results.back());
  }
  const size_t mappedOpId = (*nextTensorId)++;
  dg::op op(mappedOpId, static_cast<dg::op::kind>(kind), operands, results, call.fingerprint);
  std::unordered_set<int> consumed;
  for (const auto& attribute : call.attributes) {
    const int code = oneDnnApiCode(attribute.name);
    if (!consumed.insert(code).second) THROW_EXCEPTION("oneDNN mapped API attribute is duplicated");
    const auto target = static_cast<dg::op::attr>(code);
    const auto integer = [&]() {
      if (attribute.kind != kernelspec::ProgramAttribute::Kind::INTEGERS || attribute.integers.size() != 1)
        THROW_EXCEPTION("oneDNN API scalar integer attribute has the wrong metadata type");
      return static_cast<int64_t>(attribute.integers.at(0));
    };
    if (code >= dnnl_graph_op_attr_alpha && code <= dnnl_graph_op_attr_momentum) {
      if (attribute.kind != kernelspec::ProgramAttribute::Kind::REALS || attribute.reals.size() != 1)
        THROW_EXCEPTION("oneDNN API scalar real attribute has the wrong metadata type");
      op.set_attr(target, static_cast<float>(attribute.reals.at(0)));
    } else if (code == dnnl_graph_op_attr_scales) {
      if (attribute.kind != kernelspec::ProgramAttribute::Kind::REALS)
        THROW_EXCEPTION("oneDNN API vector real attribute has the wrong metadata type");
      op.set_attr(target, std::vector<float>(attribute.reals.begin(), attribute.reals.end()));
    } else if (code >= dnnl_graph_op_attr_axis && code <= dnnl_graph_op_attr_groups) {
      op.set_attr(target, integer());
    } else if (code >= dnnl_graph_op_attr_axes && code <= dnnl_graph_op_attr_group_shape) {
      if (attribute.kind != kernelspec::ProgramAttribute::Kind::INTEGERS)
        THROW_EXCEPTION("oneDNN API vector integer attribute has the wrong metadata type");
      op.set_attr(target, std::vector<int64_t>(attribute.integers.begin(), attribute.integers.end()));
    } else if (code >= dnnl_graph_op_attr_exclude_pad && code <= dnnl_graph_op_attr_use_dst) {
      const int64_t value = integer();
      if (value != 0 && value != 1) THROW_EXCEPTION("oneDNN API boolean attribute requires 0 or 1");
      op.set_attr(target, value != 0);
    } else if (code >= dnnl_graph_op_attr_auto_broadcast && code <= dnnl_graph_op_attr_weights_format) {
      if (attribute.kind != kernelspec::ProgramAttribute::Kind::TEXT)
        THROW_EXCEPTION("oneDNN API string attribute has the wrong metadata type");
      op.set_attr(target, attribute.text);
    } else {
      THROW_EXCEPTION("oneDNN mapped API names an unknown attribute enum value");
    }
  }
  emittedOps->push_back(std::move(op));
  if (records != nullptr) {
    OneDnnOpRecord record;
    record.opId = mappedOpId;
    record.kind = static_cast<dg::op::kind>(kind);
    record.inputs = operands;
    record.outputs = results;
    records->push_back(std::move(record));
  }
  return results;
}

// CONTRACT's own statement (ADR-0141 M4): oneDNN Graph's native
// K-contraction primitive is dg::op::kind::MatMul over the two operands
// CONTRACT presents, already through the program's leftPrologue when it has
// one (emitContract widens/prologues the left operand before calling
// Emitter::contract, which is this token). The left operand's K is always
// its last axis (args.axes[0] == -1, the Emitter::contract() convention
// every lane shares); the right operand's is its second-to-last (axes
// {-1,-2}, transpose_b=false) or, for a K-last right operand, its last
// (axes {-1,-1}, transpose_b=true), which MatMul's own transpose_b attribute
// reads -- mirrors OpenVinoKernelExprLane.cpp's tokenContract exactly.
// transpose_a is always false here: the central dispatcher presents a
// transposed left operand through its own static presentation regions
// (RowDispatch.h's MatmulWholePresentation, resolved against this lane's
// VIEW/PERMUTE mapping) before CONTRACT ever runs -- CONTRACT's own EMIT
// statement has no transpose on the left operand (axes[0] is pinned to -1 by
// Emitter::contract(), never parameterized). The tuples it implements are
// registered through kernelspec::denseContractSignature (oneDnnTensorTable).

std::vector<OdValue> tokenContract(OneDnnExprLane& lane, const OdTokenArgs& args) {
  if (args.operands.size() != 2 ||
      args.operands[0].get_data_type() != oneDnnGraphDataType(args.contract.left) ||
      args.operands[1].get_data_type() != oneDnnGraphDataType(args.contract.right))
    THROW_EXCEPTION("oneDNN CONTRACT bindings differ from the centrally admitted tuple");
  if (args.axes.size() != 2 || args.axes[0] != -1 || (args.axes[1] != -1 && args.axes[1] != -2))
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: CONTRACT over axes other than the left's last and the right's last two");
  const bool transposeB = args.axes[1] == -1;
  const OdValue left = materializeDeferred(lane, args.operands[0]);
  const OdValue right = materializeDeferred(lane, args.operands[1]);
  const dg::logical_tensor::dims outDims(args.shape.begin(), args.shape.end());
  OdValue out = freshShaped(lane, oneDnnGraphDataType(args.contract.result), outDims);
  appendOp(lane, dg::op::kind::MatMul, {left, right}, {out}, "kexpr_contract",
           /*broadcast=*/false);
  dg::op& built = lane.emittedOps->back();
  built.set_attr(dg::op::attr::transpose_a, false);
  built.set_attr(dg::op::attr::transpose_b, transposeB);
  return tokenValue(out);
}

// ── ReduceMax / ReduceMin: native's first-NaN rule, composed exactly in the lane (ADR-0182, INC-513, ADR-0201) ──
//
// Native's floating MAX / MIN keep the FIRST NaN element in C order with its exact bits and otherwise the strictly
// greater (smaller) element, a tie keeping the earlier one (+0 / -0 included), whatever the chunking:
// LibraryNanRule::FIRST_NAN_EXACT (ReduceContract.h). The library's ReduceMax / ReduceMin over float values are not
// that rule: the JIT kernel folds with vmaxps / vminps (jit_uni_reduction_kernel.cpp), which return their second
// operand on a NaN and on a zero tie, and the scalar fallback folds with `a > b ? a : b` (ref_reduction.cpp), which
// does the same, so a later element displaces an earlier NaN or zero. The lane therefore never asks the library for
// the extreme of the values. It reduces exact integers only -- the two 16-bit halves of each element's word
// (oneDnnWordHalves) and positions along the reduced axes -- on which every fold order gives the one answer, narrows a
// mask to the ONE element native keeps, and rebuilds that element's word from its halves (a ReduceSum with one nonzero
// term per row) into the result's bytes. A NaN's payload and sign and a zero's sign are copied, never computed:
//   * the order key of a non-NaN element is its sign-magnitude integer, compared lexicographically as
//     (s * magnitudeHigh, s * low) with s = -1 where the sign bit is set: IEEE's order on every non-NaN pair, +0 and
//     -0 equal, a subnormal ordered by its bits whatever a denormals-are-zero mode would compare;
//   * positions are each reduced axis's index as exact f32 digits (oneDnnPositionDigits: 0-d constants and Concat,
//     since the library's GenIndex yields s32 and no op converts s32 to f32): one digit up to 2^24, base-4096 digits
//     beyond it. The first element of a mask is the lexicographic minimum of its digits, outermost reduced axis and
//     most significant digit first: C order;
//   * the kept element is the first NaN where the row holds one (oneDnnNanMarkOfHalves, the word's own bits), and
//     otherwise the first element whose key is the row's extreme.
// Every comparison is a GreaterEqual between two exact integers, so no measured comparison fact decides a value and
// nothing runs on the host or at startup (ADR-0201 Decision 7): the rule is declared statically (oneDnnTensorTable),
// and a compiled plan computes it on every replay.

// The largest count of positions one f32 digit holds exactly (every integer up to 2^24 is an f32), and the base of the
// lower digits of a longer axis.
constexpr int64_t kOneDnnExactPositions = int64_t{1} << 24;
constexpr int64_t kOneDnnPositionBase = 4096;

// The f32 [n] tensor 0, 1, ..., n - 1 for 2 <= n <= 2^24, every value exact: [0, 1] is one constant's bytes
// (oneDnnConvertPair), iota(2m) is Concat(iota(m), iota(m) + m), and iota(n) the Concat of n's binary-digit blocks from
// the top, each offset by the elements before it. A longer axis is held as digits (oneDnnPositionDigits).
OdValue oneDnnIota(OneDnnExprLane& lane, int64_t n) {
  if (n < 2 || n > kOneDnnExactPositions)
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: a composed iota outside 2 .. 2^24 elements");
  const auto offsetBy = [&lane](const OdValue& block, int64_t offset) -> OdValue {
    if (offset == 0) return block;
    return oneDnnConvertBinary(lane, dg::op::kind::Add, block, requestF32(lane, static_cast<float>(offset)),
                               "kexpr_iota_offset");
  };
  std::vector<OdValue> blocks{oneDnnConvertPair(lane, 0, 1)};  // blocks[k] = iota(2^(k + 1))
  while ((int64_t{2} << blocks.size()) <= n) {
    const int64_t half = int64_t{1} << blocks.size();
    const OdValue doubled = oneDnnConcat(lane, {blocks.back(), offsetBy(blocks.back(), half)}, 0, "kexpr_iota_double");
    blocks.push_back(doubled);
  }
  std::vector<OdValue> parts;
  int64_t offset = 0;
  for (size_t k = blocks.size(); k-- > 0;) {
    const int64_t size = int64_t{2} << k;
    if (n - offset < size) continue;
    parts.push_back(offsetBy(blocks[k], offset));
    offset += size;
  }
  // An odd n leaves one element: [0] (the pair's first byte) at the last offset.
  if (offset < n) parts.push_back(offsetBy(oneDnnConvertByte(lane, oneDnnConvertPair(lane, 0, 1), 0), offset));
  return parts.size() == 1 ? parts.front() : oneDnnConcat(lane, parts, 0, "kexpr_iota");
}

// The f32 [n] positions 0 .. n - 1 for 1 <= n <= 2^24: oneDnnIota, or [0] (the pair's first byte) for one position.
OdValue oneDnnPositionLine(OneDnnExprLane& lane, int64_t n) {
  if (n == 1) return oneDnnConvertByte(lane, oneDnnConvertPair(lane, 0, 1), 0);
  return oneDnnIota(lane, n);
}

// Position p of an axis of `extent` positions as its digits, most significant first: {p} where the extent is at most
// 2^24, else the digits of floor(p / 4096) for an axis of ceil(extent / 4096) positions, then p mod 4096. Every digit
// is an exact f32 integer below 2^24, and the digits order positions lexicographically as the positions order.
std::vector<int64_t> oneDnnPositionWord(int64_t p, int64_t extent) {
  if (extent <= kOneDnnExactPositions) return {p};
  std::vector<int64_t> word =
      oneDnnPositionWord(p / kOneDnnPositionBase, (extent + kOneDnnPositionBase - 1) / kOneDnnPositionBase);
  word.push_back(p % kOneDnnPositionBase);
  return word;
}

// The digits (oneDnnPositionWord) of the positions 0 .. n - 1 of an axis of `extent` >= n positions, one f32 [n]
// tensor per digit, most significant first. Past 2^24 the n positions are `whole` full blocks of 4096 and a tail of
// `rest`: an upper digit is the digit of the block's own position (floor(p / 4096), the blocks' digits repeated 4096
// times by a broadcast Add of a zero row, then the tail's one block position as a constant), and the lowest digit is
// p mod 4096 (0 .. 4095 broadcast over the blocks, then 0 .. rest - 1). Every value is an exact integer, so the
// digits cost Concats, Adds and reshapes and no rounding at any length.
std::vector<OdValue> oneDnnPositionDigits(OneDnnExprLane& lane, int64_t n, int64_t extent) {
  if (n < 1 || extent < n) THROW_EXCEPTION("OneDnnGraphKernelExprLane: position digits of an empty or overlong axis");
  if (extent <= kOneDnnExactPositions) return {oneDnnPositionLine(lane, n)};
  using K = dg::op::kind;
  const char* label = "kexpr_position_digit";
  const auto c = [&lane](float value) { return requestF32(lane, value); };
  const int64_t base = kOneDnnPositionBase;
  const int64_t whole = n / base;
  const int64_t rest = n % base;
  const int64_t upper = (extent + base - 1) / base;
  const OdValue baseLine = oneDnnIota(lane, base);
  const std::vector<OdValue> blockDigits =
      whole > 0 ? oneDnnPositionDigits(lane, whole, upper) : std::vector<OdValue>();
  const std::vector<int64_t> tailWord = oneDnnPositionWord(whole, upper);
  const OdValue tailLine = rest > 0 ? oneDnnPositionLine(lane, rest) : OdValue();
  const OdValue zeroRow = oneDnnConvertBinary(
      lane, K::Multiply, oneDnnConvertReshape(lane, baseLine, dg::logical_tensor::dims{1, base}), c(0.0f), label);
  const auto concat = [&](const std::vector<OdValue>& parts) {
    return parts.size() == 1 ? parts.front() : oneDnnConcat(lane, parts, 0, label);
  };
  std::vector<OdValue> digits;
  for (size_t k = 0; k < tailWord.size(); ++k) {
    std::vector<OdValue> parts;
    if (whole > 0) {
      const OdValue repeated = oneDnnConvertBinary(
          lane, K::Add, oneDnnConvertReshape(lane, blockDigits[k], dg::logical_tensor::dims{whole, 1}), zeroRow, label);
      parts.push_back(oneDnnConvertReshape(lane, repeated, dg::logical_tensor::dims{whole * base}));
    }
    if (rest > 0)
      parts.push_back(oneDnnConvertBinary(lane, K::Add, oneDnnConvertBinary(lane, K::Multiply, tailLine, c(0.0f), label),
                                          c(static_cast<float>(tailWord[k])), label));
    digits.push_back(concat(parts));
  }
  std::vector<OdValue> low;
  if (whole > 0) {
    const OdValue zeroColumn = oneDnnConvertBinary(
        lane, K::Multiply, oneDnnConvertReshape(lane, blockDigits.front(), dg::logical_tensor::dims{whole, 1}), c(0.0f),
        label);
    const OdValue spread = oneDnnConvertBinary(
        lane, K::Add, zeroColumn, oneDnnConvertReshape(lane, baseLine, dg::logical_tensor::dims{1, base}), label);
    low.push_back(oneDnnConvertReshape(lane, spread, dg::logical_tensor::dims{whole * base}));
  }
  if (rest > 0) low.push_back(tailLine);
  digits.push_back(concat(low));
  return digits;
}

// A floating MAX / MIN of FLOAT32 `x` over `axes` (normalized; kept at extent 1 in `keptDims`), every bit native's
// (the composition above). REDUCE covers FLOAT32 alone: a BFLOAT16 / HALF row reaches it through the exact widen and
// narrows the kept element once (kexprStorageRound), whose canonical NaN the 16-bit storages permit.
OdValue oneDnnExactExtreme(OneDnnExprLane& lane, const OdValue& x, const dg::logical_tensor::dims& keptDims,
                           const std::vector<int64_t>& axes, bool isMax) {
  using K = dg::op::kind;
  const auto f32 = dg::logical_tensor::data_type::f32;
  if (x.get_data_type() != f32)
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: a floating MAX / MIN over a value that is not FLOAT32");
  const dg::logical_tensor::dims dims = x.get_dims();
  const char* label = isMax ? "kexpr_reduce_max_exact" : "kexpr_reduce_min_exact";
  const auto c = [&lane](float value) { return requestF32(lane, value); };
  const auto binary = [&lane, label](K kind, const OdValue& a, const OdValue& b) {
    return oneDnnConvertBinary(lane, kind, a, b, label);
  };
  const auto on = [&](const OdValue& mask) { return oneDnnConvertAtLeast(lane, mask, c(1.0f)); };
  // 1 where a == b, else 0, over exact integers (+0 and -0 are equal).
  const auto equal = [&](const OdValue& a, const OdValue& b) {
    return oneDnnConvertSelect(lane, oneDnnConvertAtLeast(lane, a, b),
                               oneDnnConvertSelect(lane, oneDnnConvertAtLeast(lane, b, a), c(1.0f), c(0.0f)), c(0.0f));
  };
  const auto reduce = [&](K kind, const OdValue& in, const char* name) {
    OdValue out = freshShaped(lane, f32, keptDims);
    appendOp(lane, kind, {in}, {out}, name, /*broadcast=*/false);
    lane.emittedOps->back().set_attr(dg::op::attr::axes, axes);
    lane.emittedOps->back().set_attr(dg::op::attr::keep_dims, true);
    if (lane.records != nullptr) lane.records->back().axes = axes;
    return out;
  };
  // `mask` (0 / 1 at x's dims; none = every element) narrowed to the elements whose `key` is the `kind` extreme of the
  // masked keys in their row. A masked-out element carries `sentinel`, which no key reaches, so a row whose mask is
  // empty stays empty.
  const auto narrow = [&](const OdValue* mask, const OdValue& key, K kind, float sentinel) {
    const OdValue candidates = mask == nullptr ? key : oneDnnConvertSelect(lane, on(*mask), key, c(sentinel));
    const OdValue hit = equal(key, reduce(kind, candidates, "kexpr_reduce_exact_key"));
    return mask == nullptr ? hit : binary(K::Multiply, *mask, hit);
  };
  // Each reduced axis's position digits, at x's rank with only that axis at its extent, outermost axis and most
  // significant digit first. An extent-1 axis has the one position and orders nothing; an empty axis never reaches
  // here (tokenReduce writes the monoid's identity).
  std::vector<int64_t> order = axes;
  std::sort(order.begin(), order.end());
  std::vector<OdValue> positions;
  for (const int64_t axis : order) {
    const int64_t extent = dims[static_cast<size_t>(axis)];
    if (extent == 1) continue;
    if (extent < 1) THROW_EXCEPTION("OneDnnGraphKernelExprLane: an empty axis reached the exact MAX / MIN");
    dg::logical_tensor::dims along(dims.size(), 1);
    along[static_cast<size_t>(axis)] = extent;
    for (const OdValue& digit : oneDnnPositionDigits(lane, extent, extent))
      positions.push_back(oneDnnConvertReshape(lane, digit, along));
  }
  // The first element of `mask` in C order: the lexicographic minimum of its position digits. Every digit is below
  // 2^24, the sentinel a masked-out element carries.
  const auto firstOf = [&](OdValue mask) {
    for (const OdValue& position : positions)
      mask = narrow(&mask, position, K::ReduceMin, static_cast<float>(kOneDnnExactPositions));
    return mask;
  };
  const OneDnnWordHalves halves = oneDnnWordHalves(lane, x, label);
  const OdValue nanMark = oneDnnNanMarkOfHalves(lane, halves);
  const OdValue negative = oneDnnConvertAtLeast(lane, halves.high, c(32768.0f));
  const OdValue sign = oneDnnConvertSelect(lane, negative, c(-1.0f), c(1.0f));
  const OdValue keyHigh = binary(
      K::Multiply, binary(K::Subtract, halves.high, oneDnnConvertSelect(lane, negative, c(32768.0f), c(0.0f))), sign);
  const OdValue keyLow = binary(K::Multiply, halves.low, sign);
  // Keys lie in [-65535, 65535], so +-65536 is below (above) every one of them.
  const K extremeKind = isMax ? K::ReduceMax : K::ReduceMin;
  const float keySentinel = isMax ? -65536.0f : 65536.0f;
  const OdValue highTies = narrow(nullptr, keyHigh, extremeKind, keySentinel);
  const OdValue firstExtreme = firstOf(narrow(&highTies, keyLow, extremeKind, keySentinel));
  const OdValue firstNan = firstOf(nanMark);
  // 1 at the row's kept element, 0 elsewhere: the first NaN where the row holds one, else the first extreme. Every
  // operand is 0 or 1, so the blend is exact.
  const OdValue rowHoldsNan = reduce(K::ReduceMax, nanMark, "kexpr_reduce_exact_nan_row");
  const OdValue chosen =
      binary(K::Add, firstExtreme, binary(K::Multiply, rowHoldsNan, binary(K::Subtract, firstNan, firstExtreme)));
  // The kept element's halves: one nonzero term per row, so ReduceSum is exact in every fold order.
  const auto pick = [&](const OdValue& half) {
    return reduce(K::ReduceSum, binary(K::Multiply, chosen, half), "kexpr_reduce_exact_word");
  };
  dg::logical_tensor::dims columnDims = keptDims;
  columnDims.push_back(1);
  // A half's two bytes as [..., 2]: half mod 256, then floor(half / 256).
  const auto bytesOf = [&](const OdValue& half) {
    const OdValue upper = oneDnnConvertFloor(lane, half, 8, label);
    const OdValue lower = binary(K::Subtract, half, binary(K::Multiply, upper, c(256.0f)));
    return oneDnnConvertConcatLast(lane, oneDnnConvertReshape(lane, lower, columnDims),
                                   oneDnnConvertReshape(lane, upper, columnDims));
  };
  OdValue out = freshShaped(lane, f32, keptDims);
  appendScaleOneQuantStep(lane, K::Quantize,
                          oneDnnConvertConcatLast(lane, bytesOf(pick(halves.low)), bytesOf(pick(halves.high))),
                          oneDnnByteView(lane, out), "kexpr_reduce_exact_store");
  return out;
}

// IOTA: the positions 0 .. extent - 1 along the token's one axis, every other axis of `args.shape` 1. The positions are
// oneDnnPositionLine's exact f32 integers (Concat / Add over one constant's bytes, no rounding), StaticReshaped onto the
// token's shape. The lane holds positions in its FLOAT32 compute (floatOnlyIndexArithmetic: the central span rule,
// positionSpanRejection, admits a FLOAT32 position only within +-2^24), and covers(IOTA) lists FLOAT32 alone, so a
// 16-bit compute or a longer axis is declined at admission and the throws below are invariants.
std::vector<OdValue> tokenIota(OneDnnExprLane& lane, const OdTokenArgs& args) {
  if (lane.compute != dg::logical_tensor::data_type::f32)
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: IOTA reached a compute type that is not FLOAT32");
  if (args.axes.size() != 1 || args.axes[0] < 0 || static_cast<size_t>(args.axes[0]) >= args.shape.size())
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: IOTA reached without one axis of its shape");
  const int64_t extent = args.shape[static_cast<size_t>(args.axes[0])];
  if (extent < 1 || extent > kOneDnnExactPositions)
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: IOTA reached an extent outside 1 .. 2^24, which FLOAT32 positions do not hold");
  const dg::logical_tensor::dims dims(args.shape.begin(), args.shape.end());
  return tokenValue(oneDnnConvertReshape(lane, oneDnnPositionLine(lane, extent), dims));
}

// REDUCE: oneDNN Graph's Reduce* op of the pass's monoid over the reduced axes, the axes kept at extent 1 (every
// TensorOp::REDUCE statement keeps them; the central template squeezes). SUM and PROD are the library's ReduceSum /
// ReduceProd (dnnl_graph_types.h dnnl_graph_op_reduce_*), whose fold order is declared on the table
// (oneDnnTensorTable) for the central legality (monoidTypeRejection). A floating MAX / MIN is native's first-NaN rule
// composed exactly over integer keys and positions (oneDnnExactExtreme above), which is what makes the statically
// declared FIRST_NAN_EXACT true.
std::vector<OdValue> tokenReduce(OneDnnExprLane& lane, const OdTokenArgs& args) {
  dg::op::kind kind = dg::op::kind::ReduceSum;
  switch (args.monoid) {
    case kernelspec::ReduceMonoid::SUM:
      kind = dg::op::kind::ReduceSum;
      break;
    case kernelspec::ReduceMonoid::PROD:
      kind = dg::op::kind::ReduceProd;
      break;
    case kernelspec::ReduceMonoid::MAX:
      kind = dg::op::kind::ReduceMax;
      break;
    case kernelspec::ReduceMonoid::MIN:
      kind = dg::op::kind::ReduceMin;
      break;
    default:
      THROW_EXCEPTION("OneDnnGraphKernelExprLane: REDUCE reached a monoid oneDNN Graph has no Reduce* op for");
  }
  const OdValue x = materializeDeferred(lane, args.operands.at(0));
  dg::logical_tensor::dims keptDims = x.get_dims();
  std::vector<int64_t> axes;
  for (int axis : args.axes) {
    const int64_t rank = static_cast<int64_t>(keptDims.size());
    const int64_t normalized = axis < 0 ? axis + rank : axis;
    if (normalized < 0 || normalized >= rank) THROW_EXCEPTION("OneDnnGraphKernelExprLane: REDUCE axis out of range");
    axes.push_back(normalized);
    keptDims[static_cast<size_t>(normalized)] = 1;
  }
  // Every reduced axis already has extent 1 (or no axis is reduced): the fold of one element is that element, and
  // oneDNN's reduction primitive refuses an identity reduction (src dims == dst dims, src/common/reduction.cpp), so
  // the partition would pass is_supported and then fail to compile. The value passes through; materializeOutput
  // copies it when it is the slot's output.
  if (keptDims == x.get_dims()) return tokenValue(x);
  // A reduced axis with no element: the fold of no element is the monoid's identity (reduceMonoidIdentity: 0, 1, -inf,
  // +inf), the value native's empty reduction starts from; a row's own start and finish are joined by the central pass
  // (emittedPass), never here. The library refuses a zero-extent reduction, so the identity is written directly.
  for (const int64_t axis : axes) {
    if (x.get_dims()[static_cast<size_t>(axis)] != 0) continue;
    std::string reason;
    const OdValue identity =
        materializeOutput(lane, requestConstant(lane, kernelspec::reduceMonoidIdentity(args.monoid)), keptDims,
                          /*borrowed=*/false, reason);
    if (!reason.empty()) throw OneDnnNarrowFloatCopyLimit(reason);
    return tokenValue(identity);
  }
  const bool extreme = args.monoid == kernelspec::ReduceMonoid::MAX || args.monoid == kernelspec::ReduceMonoid::MIN;
  if (extreme)
    return tokenValue(oneDnnExactExtreme(lane, x, keptDims, axes, args.monoid == kernelspec::ReduceMonoid::MAX));
  OdValue out = freshShaped(lane, x.get_data_type(), keptDims);
  appendOp(lane, kind, {x}, {out}, "ks_reduce", /*broadcast=*/false);
  lane.emittedOps->back().set_attr(dg::op::attr::axes, axes);
  lane.emittedOps->back().set_attr(dg::op::attr::keep_dims, true);
  if (lane.records != nullptr) lane.records->back().axes = axes;
  return tokenValue(out);
}

// The tensor tokens oneDNN Graph implements, sealed as the vendor op list of a DELEGATION lane (ADR-0184
// decision 1; LaneKind.h): every token is either EMITted through the dnnl::graph op that implements it (named in the
// report, DelegationVendorOpList.h), EXPANDed by the central template onto tokens the lane emits, or REJECTed with
// the primitive the vendor lacks. A rejected token is not supplied, composed or run natively: a slot reaching it
// declines on this lane and the central dispatcher runs it on another lane or as the native op. The vendor ops are
// the dnnl::graph::op::kind enumerators of the installed library (dnnl_graph_types.h dnnl_graph_op_*; the C++ names
// in dnnl_graph.hpp).
//
// The WIDEN pairs the per-type covers admit but tokenWiden has no exact form for (TensorLaneTable::conversionPairs): a
// value WIDENed into a bf16/f16 compute from another float storage is native's conversion through float, the exact
// widen narrowed once (oneDnnExactNarrow), so it needs that narrowing's exact form on this build.
static std::string oneDnnUncomputableConversion(kernelspec::TensorOp op, DataType from, DataType to) {
  if (from == to) return "";
  if (op != kernelspec::TensorOp::WIDEN) return "";
  if (to != DataType::BFLOAT16 && to != DataType::HALF) return "";
  const std::string& limit = oneDnnExactNarrowLimit(to == DataType::BFLOAT16 ? dg::logical_tensor::data_type::bf16
                                                                             : dg::logical_tensor::data_type::f16);
  if (limit.empty()) return "";
  return std::string("a WIDEN into a ") + kernelspec::elementTypeInfo(to).name +
         " compute narrows through FLOAT32, and " + limit;
}

const kernelspec::TensorLaneTable<OneDnnExprLane>& oneDnnTensorTable() {
  static const kernelspec::TensorLaneTable<OneDnnExprLane> table = [] {
    using kernelspec::TensorOp;
    kernelspec::TensorLaneTable<OneDnnExprLane> lane;
    lane.delegatingVendorOps();
    // op_def.hpp (oneDNN 3.8.1) has no Split-family op at all: the only
    // structural ops are StaticReshape/StaticTranspose (RESHAPE/PERMUTE
    // below), one-input-one-output relabelings of a single tensor's own
    // layout. Neither, nor anything else in the schema, produces two
    // independent output tensors from one input.
    const char* halvesNoSplit =
        "oneDNN Graph's op schema (op_def.hpp) has no Split-family op; StaticReshape/StaticTranspose only relabel one "
        "tensor's own layout and cannot produce HALVES' two independent output tensors";
    // The streamed-fold tokens: CHUNK / POSITIONS / LOOP / PRECEDES walk a
    // reduction or contraction round by round over a position range. oneDNN
    // Graph is a static dataflow graph over whole tensors -- its op schema has
    // no loop, no chunked stream and no position-ordered traversal.
    const char* noStreamedFold =
        "oneDNN Graph is a static dataflow graph over whole tensors: its op schema (op_def.hpp) has no loop, no "
        "chunked stream and no position-ordered traversal, so a streamed fold has no vendor op";
    // An index read reads its table at computed positions. oneDNN Graph (3.8) has no op::kind that reads a tensor at
    // positions another tensor holds -- no Gather. The positions themselves (OFFSET) expand over IOTA, Add and Multiply
    // in exact f32 integers.
    const char* noIndexRead =
        "oneDNN Graph has no op::kind that reads a tensor at computed positions (no Gather), so an index read's TAKE "
        "has no oneDNN Graph op";
    // Select always evaluates both data operands and only multiplexes the
    // result; the static dataflow builder has no run-time branch.
    const char* whenNoRuntimeBranch =
        "oneDNN Graph's static dataflow builder has no run-time branch op: Select evaluates both operands and only "
        "multiplexes the result";
    lane.emit(TensorOp::WIDEN, tokenWiden, "dnnl::graph::op::kind::TypeCast")
        .emit(TensorOp::NARROW, tokenNarrow, "dnnl::graph::op::kind::TypeCast")
        // FILL materializes the resolved literal as a constant-property logical tensor and BROADCAST its shape:
        // both end in the bit-copy forms (Reorder, StaticReshape, StaticTranspose, Concat) the library's measured
        // copy facts admit, Concat being the form that repeats along an axis.
        .emit(TensorOp::FILL, tokenFill, "dnnl::graph::op::kind::Concat")
        .emit(TensorOp::BROADCAST, tokenBroadcast, "dnnl::graph::op::kind::Concat")
        .emit(TensorOp::RESHAPE, tokenReshape, "dnnl::graph::op::kind::StaticReshape")
        .reject(TensorOp::HALVES, halvesNoSplit)
        // BELOW is IOTA < bound mapped to a boolean mask (belowLessGraph's declared output, Emitter::below), which the
        // SELECT token reads: the IOTA in exact f32 integers (tokenIota, floatOnlyIndexArithmetic) and the comparison
        // the static builder's (oneDnnExactCompare), admitted through the central admitBelow.
        .expand(TensorOp::BELOW)
        .emit(TensorOp::SELECT, tokenSelect, "dnnl::graph::op::kind::Select")
        .emit(TensorOp::REDUCE, tokenReduce,
              "dnnl::graph::op::kind::{ReduceSum,ReduceProd,ReduceMax,ReduceMin}")
        .reject(TensorOp::CHUNK, noStreamedFold)
        .reject(TensorOp::POSITIONS, noStreamedFold)
        .reject(TensorOp::LOOP, noStreamedFold)
        .reject(TensorOp::PRECEDES, noStreamedFold)
        // OFFSET is bound + sum IOTA * scale over the lane's own Add / Multiply (Emitter::offset), every value an exact
        // f32 integer within the central span rule's +-2^24 (choosePositionType holds the positions in place at
        // FLOAT32: floatOnlyIndexArithmetic).
        .expand(TensorOp::OFFSET)
        .reject(TensorOp::TAKE, noIndexRead)
        .reject(TensorOp::WHEN, whenNoRuntimeBranch)
        .emit(TensorOp::CONTRACT, tokenContract, "dnnl::graph::op::kind::MatMul")
        // READ is the template's expansion (KernelTemplates.h expandRead) over
        // StaticTranspose / StaticReshape, F-order inputs included; a strict
        // prefix is a storage view of its box (tokenPrefix), and one that is
        // no box is declined at admission.
        .expand(TensorOp::READ)
        .emit(TensorOp::PERMUTE, tokenPermute, "dnnl::graph::op::kind::StaticTranspose")
        .emit(TensorOp::PREFIX, tokenPrefix, "dnnl::graph::op::kind::StaticReshape")
        .boxPrefixOnly("oneDNN Graph (op_def.hpp) has no Slice-family op, and a logical tensor view binds its source's "
                       "storage at its first element, so only a prefix that is one strided box from that element "
                       "can be read")
        .emit(TensorOp::IOTA, tokenIota, "dnnl::graph::op::kind::Concat")
        .reject(TensorOp::PAD,
                "oneDNN Graph's op::kind (dnnl_graph_types.h dnnl_graph_op_*) has no Pad op, and PAD is asked only by "
                "an expanded REDUCE, which this lane never expands: REDUCE is emitted as Reduce*, and the halving the "
                "expansion folds with has no vendor op");
    // CONTRACT returns the accumulator in lane.compute; args.type describes
    // the RIGHT operand's storage, never the accumulator or final output.
    // The central program owns the epilogue and final NARROW independently.
    // Installed oneDNN 3.8.1's op_def.hpp MatMul schema and
    // op_def_constraint.cpp::check_matmul_dtype allow bf16/bf16 -> bf16/f32
    // and f16/f16 -> f16/f32. They reject f32/f32 -> bf16/f16. This lane's
    // FLOAT32 accumulator therefore cannot acquire a low-precision output
    // merely by changing the MatMul destination; that requires the central
    // program's separate storage conversion, with its own exactness contract.
    // The eager oneDNN matmul rows (onednnOps.cpp matmulRows) also register
    // bf16/f16 only where kernelspec::oneDnnIsaComputes(type, DATA_TYPE) holds
    // (oneDNN 3.8.1 platform.cpp: bf16 on avx512_core or avx2_vnni_2, f16 on
    // avx512_core_fp16 or avx2_vnni_2); elsewhere no oneDNN row is selected.
    // SDK schema support alone proves neither helper selection nor bit parity.
    // covers(CONTRACT) describes this token's FLOAT32 accumulator only;
    // WIDEN/READ retain HALF/BFLOAT16 input storage coverage below, and
    // NARROW separately describes the supported destination conversions.
    // MATRIX_UNIT names the JIT GEMM capability in this device's profile.
    // Vendor dtype signatures are primitive metadata, never an op-name list.
    // covers(WIDEN) / covers(NARROW) name the storages this lane converts from
    // and into (TensorLaneTable::conversionRejection): FLOAT32, and BFLOAT16/HALF
    // through the exact conversion forms (tokenWiden / tokenNarrow) wherever
    // this build has them (oneDnnExactConvertLimit). BROADCAST/PERMUTE/
    // PREFIX/RESHAPE/SELECT below are pure bit-copy/layout moves -- no
    // TypeCast, no arithmetic; dnnl::graph's StaticTranspose/StaticReshape/
    // Select/broadcast schemas read and write the operand's own storage
    // byte-for-byte -- so they need no ISA compute gate: a host whose oneDNN
    // does not compute bf16/f16 (kernelspec::oneDnnIsaComputes) can still
    // copy/permute/reshape/select bf16/f16 bytes, it just cannot run bf16/f16
    // arithmetic on them. CONTRACT
    // immediately below is the one token here that actually computes (the
    // MatMul accumulation), so it alone reads the ISA gate.
    // Each direction from its own limit (OneDnnConvertPlan): a 16-bit source WIDENs where its widen form is exact, a
    // 16-bit target is NARROWed into where its narrow form is.
    // A BOOL source WIDENs as Select(b, 1, 0) (tokenWiden), a NARROW into BOOL is CMP_NE(x, 0) (tokenNarrow): neither
    // reads a measured form, so both are listed on every build.
    lane.covers(TensorOp::WIDEN, {DataType::FLOAT32, DataType::BOOL})
        .covers(TensorOp::NARROW, {DataType::FLOAT32, DataType::BOOL});
    // A direction this build has no exact form for stays uncovered, with its measured limit as the reason every
    // uncovered-type verdict reports (TensorLaneTable::uncovered): the census names the missing form, not a bare
    // "converts no HALF value".
    const auto declareConvert = [&lane](TensorOp op, DataType type, const std::string& limit) {
      if (limit.empty())
        lane.covers(op, {type});
      else
        lane.uncovered(op, type, limit);
    };
    declareConvert(TensorOp::WIDEN, DataType::BFLOAT16, oneDnnExactWidenLimit(dg::logical_tensor::data_type::bf16));
    declareConvert(TensorOp::WIDEN, DataType::HALF, oneDnnExactWidenLimit(dg::logical_tensor::data_type::f16));
    declareConvert(TensorOp::NARROW, DataType::BFLOAT16, oneDnnExactNarrowLimit(dg::logical_tensor::data_type::bf16));
    declareConvert(TensorOp::NARROW, DataType::HALF, oneDnnExactNarrowLimit(dg::logical_tensor::data_type::f16));
    // A WIDEN into a bf16/f16 compute narrows through FLOAT32 (tokenWiden): a pair, not a per-type fact.
    lane.conversionPairs(oneDnnUncomputableConversion);
    lane.covers(TensorOp::FILL, {DataType::FLOAT32})
        .covers(TensorOp::BROADCAST, {DataType::FLOAT32, DataType::BFLOAT16, DataType::HALF})
        .covers(TensorOp::PERMUTE, {DataType::FLOAT32, DataType::BFLOAT16, DataType::HALF})
        .covers(TensorOp::PREFIX, {DataType::FLOAT32, DataType::BFLOAT16, DataType::HALF})
        .covers(TensorOp::RESHAPE, {DataType::FLOAT32, DataType::BFLOAT16, DataType::HALF})
        .covers(TensorOp::SELECT, {DataType::FLOAT32, DataType::BFLOAT16, DataType::HALF})
        .covers(TensorOp::REDUCE, {DataType::FLOAT32})
        .covers(TensorOp::IOTA, {DataType::FLOAT32});
    // CONTRACT's storage set reads the same ISA gate onednnOps.cpp's
    // matmulRows() already reads (kernelspec::oneDnnIsaHalfTypes) instead of
    // hardcoding {FLOAT32, BFLOAT16, HALF} unconditionally: on a host whose
    // oneDNN does not compute bf16/f16, the unconditional list admitted
    // BF16/HALF matmul rows the eager table -- and appendOneDnnContractMappings's
    // own ProgramApiMapping rows, below, over the same gate -- had already declined.
    // oneDnnContractCoverageConsistencyIssues() (below) checks the two call
    // sites stay equal.
    const std::vector<DataType> contractStorages = kernelspec::oneDnnIsaHalfTypes({DataType::FLOAT32}, kernelspec::OneDnnTypeCheck::DATA_TYPE);
    for (DataType storage : contractStorages) lane.covers(TensorOp::CONTRACT, {storage});
    std::vector<kernelspec::ContractSignature> contracts;
    contracts.reserve(contractStorages.size());
    for (DataType storage : contractStorages)
      contracts.push_back(kernelspec::denseContractSignature(storage, storage, DataType::FLOAT32));
    lane.contracts(contracts).require(TensorOp::CONTRACT, kernelspec::DeviceCapability::MATRIX_UNIT);
    // The library's reduce semantics, declared as table data (ADR-0154), read by the central legality
    // (TensorLaneTable::monoidTypeRejection / reduceMonoidLegality) and by parity tests.
    //   fold order: ReduceSum/ReduceProd (op_def.hpp, oneDNN 3.8.1) carry no accumulation-order attribute -- the
    //     library folds in whatever SIMD/thread-block order is fastest -- so a floating SUM/PROD does not fold in
    //     native's order (nativeFoldOrder = false). That is a numerics fact, and a numerics fact is a REPORT, never a
    //     decline (NumericsPermission.h): the route runs, and a parity test holds its value to the fold's declared
    //     ceiling (FoldUlpBounds.h) instead of native's bits.
    //   NaN rule: FIRST_NAN_EXACT, declared, never measured (ADR-0201 Decision 7). oneDNN's ReduceMax / ReduceMin fold
    //     with vmaxps / vminps (jit_uni_reduction_kernel.cpp) or `a > b ? a : b` (ref_reduction.cpp), which let a
    //     later element displace an earlier NaN or zero, so tokenReduce never runs them over float values: a floating
    //     MAX / MIN is composed in the lane (oneDnnExactExtreme: the library reduces integer keys and positions only,
    //     and the kept element's word is rebuilt from its halves), native's first-NaN-wins rule bit for bit, NaN
    //     payloads and zero signs included.
    //   tie rule: the library has no index-returning reduce at all (no ArgMax/ArgMin op in op_def.hpp), so
    //     ARGMAX/ARGMIN have no vendor op and the tie rule is UNPROVEN.
    //   integer SUM/PROD wrap: no Reduce* op takes an integer type, so integerWraps is moot (this lane computes only
    //     in FLOAT32).
    // MOMENTS (a 3-slot online FoldState) and ONLINE_SOFTMAX declare no coverage: no dnnl::graph Reduce* op takes
    // more than one data operand or yields more than one tensor, so the central legality declines them.
    lane.coversMonoid(kernelspec::ReduceMonoid::SUM, {DataType::FLOAT32})
        .coversMonoid(kernelspec::ReduceMonoid::PROD, {DataType::FLOAT32})
        .coversMonoid(kernelspec::ReduceMonoid::MAX, {DataType::FLOAT32})
        .coversMonoid(kernelspec::ReduceMonoid::MIN, {DataType::FLOAT32});
    // BFLOAT16 / HALF MAX / MIN run on every host through this FLOAT32 coverage, exactly: their rows declare
    // compute=NATIVE_FLOAT (native accumulates them in float and narrows once), so the lane binds f32 compute over
    // the narrow storage (bindTypes), WIDENs the input through the exact form (oneDnnExactWiden), reduces in f32
    // through the exact composition -- which keeps one of the widened inputs -- and narrows the result through the exact
    // form (kexprStorageRound). Both conversions are bit for bit native's, canonical NaNs included, so the row is
    // native's wherever this build has the exact forms (oneDnnExactConvertLimit), with no ISA condition.
    kernelspec::LibraryReduceSemantics librarySemantics;
    librarySemantics.nan = kernelspec::LibraryNanRule::FIRST_NAN_EXACT;
    librarySemantics.tie = kernelspec::LibraryTieRule::UNPROVEN;
    librarySemantics.nativeFoldOrder = false;
    librarySemantics.integerWraps = true;
    lane.monoidSemantics(librarySemantics);
    lane.seal(kernelspec::kEngineOneDnnGraph);
    return lane;
  }();
  return table;
}

// The central CONVOLUTION/1 and POOL/1 regions (RowDispatch.cpp's
// dispatchProgramMetadata) oneDnnWindowRegion translates. Each mapping is one
// complete legal tuple: its constraints pin every semantic the translation
// implements exactly as the region states it -- the expansion, the
// boundary/accumulation tuple, the association/rounding/tie policy, the max
// rule, no fused activation and no temporal history -- and every other region
// attribute is projected for the translator to read. Average pooling has no
// dilation attribute in oneDNN Graph, so its tuples pin unit dilation per
// rank, and its divisor rule becomes the exclude_pad literal. The translator
// runs every pool on f32 between exact conversions (oneDnnExactWiden /
// oneDnnExactNarrow for HALF / BFLOAT16, scale-1 Dequantize / Quantize for
// INT8 / UINT8), which hold on every ISA:
//   * AvgPool / AvgPoolBackward and MaxPoolBackward at FLOAT32, HALF and
//     BFLOAT16; the backward states native's NaN-first fold
//     (kWindowMaxNanFirstPolicy, which dispatchProgramMetadata projects for
//     every floating max pool), composed statically in the translator.
//   * MaxPool forward at INT8 and UINT8, under both policies an integer region
//     states (windowMaxPolicyOf).
//   * No floating MaxPool forward (INC-513fe7ccf87b): a FLOAT32 window keeps
//     its first NaN's own bits and every floating window its earlier tap's
//     zero sign, which the library's MaxPool cannot return over overlapping
//     windows -- the table leaves the tuple out (NOT_ADMITTED).
// A region outside every tuple (separable, temporal/causal, column
// transforms, a non-dividing average, a storage with no tuple) resolves no
// mapping and runs natively.
// ADR-0159: every row here is built locally and marked
// kernelspec::kGraphPartitionRowDivergesBit. The CONV families target the
// oneDNN *Graph* op-kind ABI (entries like "Convolution"), a different
// vendor surface than eager's oneDNN *primitive* ABI (entries like
// "Conv2DForward", onednnConvolution.cpp) -- same op, no literal row to
// share. The pools genuinely diverge in capability: the oneDNN Graph AvgPool
// op has no dilation attribute, so this lane pins rank + unit dilation that
// the eager primitive leaves open (onednnOps.cpp's poolMappings comment), and
// the max rows state the NaN-first rule this lane's composition folds where
// eager's primitive rows state the seed composition (kWindowMaxPolicy).
// oneDnnGraphPartitionRowDivergenceIssues() (below) asserts every row here
// resolves from eager or carries the bit, never neither.
void appendOneDnnWindowMappings(std::vector<kernelspec::ProgramApiMapping>& mappings) {
  using C = kernelspec::ConvolutionExpansion;
  using Region = kernelspec::WindowRegionTuple;
  std::vector<Region> regions;
  for (const auto& family : {std::pair<C, const char*>{C::CONV_IM2COL_GEMM, "Convolution"},
                             std::pair<C, const char*>{C::DEPTHWISE_IM2COL_GEMM, "GroupedConvolution"},
                             std::pair<C, const char*>{C::DECONV_GEMM_COL2IM, "ConvTranspose"}}) {
    regions.push_back({family.first, family.second, 2, 1, false, false, false, 0, 0});
    regions.push_back({family.first, family.second, 3, 1, false, false, false, 0, 0});
  }
  for (const auto& family : {std::pair<C, const char*>{C::CONV_IM2COL_GEMM_BP, "ConvolutionBackward"},
                             std::pair<C, const char*>{C::DEPTHWISE_IM2COL_GEMM_BP, "GroupedConvolutionBackward"},
                             std::pair<C, const char*>{C::DECONV_GEMM_COL2IM_BP, "ConvTransposeBackward"}}) {
    regions.push_back({family.first, family.second, 3, 2, false, false, true, 0, 0});
    regions.push_back({family.first, family.second, 4, 3, false, false, true, 0, 0});
  }
  for (DataType storage : {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16}) {
    Region maxPoolBackward{C::MAX_POOL_BP, "MaxPoolBackward", 2, 1, true, false, true, 0, 0, storage, storage};
    maxPoolBackward.maxPolicy = kernelspec::kWindowMaxNanFirstPolicy;
    regions.push_back(maxPoolBackward);
    for (int rank : {2, 3}) {
      for (int includePad : {0, 1}) {
        regions.push_back({C::AVG_POOL, "AvgPool", 1, 1, true, true, false, rank, includePad, storage, storage});
        regions.push_back(
            {C::AVG_POOL_BP, "AvgPoolBackward", 2, 1, true, true, true, rank, includePad, storage, storage});
      }
    }
  }
  for (DataType storage : {DataType::INT8, DataType::UINT8}) {
    for (const char* policy : {kernelspec::kWindowMaxPolicy, kernelspec::kWindowMaxNanFirstPolicy}) {
      Region maxPool{C::MAX_POOL, "MaxPool", 1, 1, true, false, false, 0, 0, storage, storage};
      maxPool.maxPolicy = policy;
      regions.push_back(maxPool);
    }
  }
  for (const Region& region : regions) {
    kernelspec::ProgramApiMapping row = kernelspec::windowRegionMapping("onednn.window", region);
    row.capabilities |= kernelspec::kGraphPartitionRowDivergesBit;
    mappings.push_back(std::move(row));
  }
}

// SDK type signatures for the reusable central CONTRACT/1 region and the
// CONVOLUTION/1 / POOL/1 regions above. These metadata records contain no op
// identity, program callback or arithmetic.
// oneDNN Graph's MatMul op states transpose_a/transpose_b as its own two
// numeric attribute IDs (dnnl_graph_op_attr_transpose_a/_b). The central
// CONTRACT/1 region states no transpose under those names -- its own transposes
// are presented through static view regions before CONTRACT runs -- and
// kernelspec::denseContractMapping carries only the API's own literal ABI
// attributes, so this lane states its pair once here, at every CONTRACT/1 row.
// The oneDNN Graph translator reads attributes it recognizes by exact name and
// otherwise ignores the row's other (central, generic) attributes, the same way
// the window regions above already carry attributes this lane never consumes.
void appendOneDnnGraphTransposeAttributes(kernelspec::ProgramApiMapping& row) {
  using Kind = kernelspec::ProgramAttribute::Kind;
  row.attributes.push_back({std::to_string(dnnl_graph_op_attr_transpose_a), "", {"", Kind::INTEGERS, {0}, {}, ""}});
  row.attributes.push_back({std::to_string(dnnl_graph_op_attr_transpose_b), "", {"", Kind::INTEGERS, {0}, {}, ""}});
}

// ADR-0159: oneDNN Graph's matmul rows are the dense CONTRACT/1 mapping every
// vendor GEMM registers (kernelspec::denseContractMapping: OpenVINO's MatMul,
// ACL's NEGEMM, NNAPI's BATCH_MATMUL), one dnnl_graph_op_matmul row per storage
// this host's ISA admits (kernelspec::oneDnnIsaHalfTypes, the one gate
// onednnOps.cpp's matmulRows() reads for the eager table and oneDnnTensorTable()
// reads for this lane's own CONTRACT token): `storage` x `storage` operands,
// FLOAT32 accumulation and result.
//
// The builder is the dense one, never the eager one, because the two target
// different central regions. This lane resolves CONTRACT through the per-token
// region (resolveContractRegions), which states only axes, contraction_order,
// compute_type, left_storage, right_storage and initial. eagerContractMapping's
// rows (onednnOps.cpp's matmulRows()) instead consume the whole-matmul region
// dispatchProgramMetadata's MATMUL case states (transpose, parameters, rounding,
// extent, contract_presentation, the addresses, ...), so a row relabeled from
// one of them would omit every attribute the per-token region states ("API
// mapping omits semantic attribute axes") and could never resolve, leaving
// CONTRACT on tokenContract. The dense builder constrains exactly the
// attributes the per-token region states, so these rows resolve it.
//
// Mixed-storage pairs (HALF/BFLOAT16/INT8/UINT8 operands into FLOAT32) and a
// rounded or narrowed result have no row here; a region that asks for one
// resolves nothing and takes tokenContract or native, as before.
void appendOneDnnContractMappings(std::vector<kernelspec::ProgramApiMapping>& mappings) {
  const std::string matmulEntry = std::to_string(dnnl_graph_op_matmul);
  for (DataType storage : kernelspec::oneDnnIsaHalfTypes({DataType::FLOAT32}, kernelspec::OneDnnTypeCheck::DATA_TYPE)) {
    // Revision 1 is the one "onednn.graph" revision oneDnnGraphDeviceApis()
    // (VendorDeviceApis.h) lists on this lane's registered and sample devices
    // and the one emitMappedCall accepts. A matched constraint rides on
    // ResolvedProgramCall::constraints, never on its attributes (the lane-exact
    // ABI list), so emitMappedCall sees only the API's own two literal transpose
    // flags appendOneDnnGraphTransposeAttributes adds below.
    kernelspec::ProgramApiMapping row =
        kernelspec::denseContractMapping("onednn.graph", matmulEntry.c_str(), 1, storage, {});
    appendOneDnnGraphTransposeAttributes(row);
    mappings.push_back(std::move(row));
  }
}

std::vector<kernelspec::ProgramApiMapping> oneDnnApiMappings() {
  std::vector<kernelspec::ProgramApiMapping> mappings;
  // graph/kernelspec/StaticViewRegion.h's shared row builder (OpenVINO's
  // openVinoApiMappings builds the identical shape). route=TRANSLATE: eager
  // oneDNN never delegates reshape/transpose to a vendor primitive at all --
  // onednnOps.cpp/onednnPrimitives.cpp register no "VIEW/RESHAPE/1" or
  // "VIEW/PERMUTE/1" row because eager performs both as pure metadata/view
  // operations, never a dnnl primitive call. With no eager row to resolve
  // from, these two genuinely diverge: marked below, same as the CONV
  // families further down.
  // The row's element types are the ones oneDnnGraphStorage maps: the table
  // OneDnnGraphBackend turns every logical_tensor element type through, so a
  // view row never claims a type the backend cannot spell.
  for (const auto& entry : {std::pair<const char*, const char*>{"RESHAPE", "StaticReshape"},
                            {"PERMUTE", "StaticTranspose"}}) {
    kernelspec::ProgramApiMapping view = kernelspec::staticViewRegionMapping(
        "onednn.static_view", entry.first, entry.second, &kernelspec::oneDnnGraphStorageMapped);
    view.capabilities |= kernelspec::kGraphPartitionRowDivergesBit;
    mappings.push_back(std::move(view));
  }
  appendOneDnnContractMappings(mappings);
  appendOneDnnWindowMappings(mappings);
  return mappings;
}

const kernelspec::KernelLane<OneDnnExprLane>& oneDnnKernelLane() {
  // wholeSpace=true: this lane's Value (dg::logical_tensor) holds a whole
  // tensor, never one position/row per invocation (a graph-builder lane,
  // not a streamed one) -- selects the presented templates (emitReduce/
  // emitNorm/emitContract/emitKernelExprMap) over the streamed ones, and
  // is also what tells the central dispatcher this lane's section-5 hooks
  // above run as ONE unstaged stage. DELEGATION (LaneKind.h, ADR-0184): oneDNN
  // Graph is the list of ops it implements (oneDnnExprTable / oneDnnTensorTable,
  // both sealed with delegatingVendorOps()) plus the centrally translated
  // regions of oneDnnApiMappings(). The lane runs no native region, supplies no
  // op and carries no native callback: an op it does not list is declined, and
  // the central dispatcher runs it on another lane or as the native op, outside
  // this lane. It sizes no data-dependent extent either (a compiled partition
  // binds fixed extents), so central admission declines such a slot here.
  static const kernelspec::KernelLane<OneDnnExprLane> lane{
      oneDnnExprTable(), oneDnnTensorTable(),
      kernelspec::LaneTableTraits{/*wholeSpace=*/true, kernelspec::LaneFoldOrder::DEVICE_BLOCK}
          .declared(kernelspec::LaneKind::DELEGATION)
          // SEPARATE: Multiply/Add lower to binary_mul/binary_add post-ops,
          // whose x86 injector emits separate vmulps/vaddps (oneDNN 3.8.1
          // jit_uni_binary_injector.cpp, admitOneDnnNodePolicy's doc), never
          // eltwise_linear's fused multiply-add.
          .withFmaPolicy(kernelspec::NativeFmaPolicy::SEPARATE)
          // bindTypes above rejects any types.compute other than FLOAT32
          // outright -- this lane's KernelExpr/position index arithmetic
          // cannot bind INT32/INT64 at all. Declaring it lets
          // positionIndexType (RowDispatchTemplates.h) admit a position
          // program's index phase as FLOAT32 instead of unconditionally
          // declining every position-program kind on this lane.
          .withFloatOnlyIndexArithmetic()
          // EXP / LOG / TANH map to dnnl Exp / Log / Tanh (oneDnnExprTable), which run the eltwise injector's own
          // polynomials (exp_compute_vector_fwd, log_compute_vector_fwd, tanh_compute_vector_fwd): the kernels
          // ONEDNN_ELTWISE describes (TranscendentalUlpBounds.h), so their declared bounds are this lane's report
          // (ENGINE_TRANSCENDENTAL_EVALUATOR, CONTRACT_ROW_VENDOR_ULP). LOG1P has no mapping here: sdLog1p composes
          // over the LOG leaf, whose share this declaration carries.
          .withTranscendentalEvaluator(kernelspec::TranscendentalEvaluator::ONEDNN_ELTWISE,
                                       {kernelspec::ExprOp::EXP, kernelspec::ExprOp::LOG, kernelspec::ExprOp::TANH}),
      oneDnnApiMappings()};
  return lane;
}

// One typed registration for central admission and production dispatch;
// vendor API mappings belong to this same KernelLane, never a second catalog.
namespace {
const bool kOneDnnGraphLaneTablesRegistered =
    kernelspec::registerLaneTables<OneDnnExprLane>(kernelspec::kEngineOneDnnGraph, &oneDnnKernelLane);
}  // namespace

// Concat of `parts` along `axis`: a bit copy, the parts' sizes summed on it.
OdValue concatAlong(OneDnnExprLane& lane, const std::vector<OdValue>& parts, size_t axis) {
  return oneDnnConcat(lane, parts, axis, "kexpr_output_repeat");
}

// The most inputs one oneDNN Graph Concat takes (op_def.hpp's Concat schema).
constexpr int64_t kConcatFanIn = 64;

// `unit` (extent 1 on `axis`) repeated `count` times along it. The last
// Concat is the only one at the output's size: it joins 63 copies of a piece
// of count/64 units and one piece holding the rest, each built the same way,
// so the repeat writes about 1.03 times the output's elements -- native
// broadcast assign writes it once.
OdValue repeatAlong(OneDnnExprLane& lane, const OdValue& unit, size_t axis, int64_t count) {
  if (count == 1) return unit;
  if (count <= kConcatFanIn) return concatAlong(lane, std::vector<OdValue>(static_cast<size_t>(count), unit), axis);
  const int64_t pieceUnits = count / kConcatFanIn;
  const int64_t rest = count % kConcatFanIn;
  const OdValue piece = repeatAlong(lane, unit, axis, pieceUnits);
  if (rest == 0) return concatAlong(lane, std::vector<OdValue>(static_cast<size_t>(kConcatFanIn), piece), axis);
  std::vector<OdValue> tailParts(static_cast<size_t>(rest), unit);
  tailParts.insert(tailParts.begin(), piece);
  std::vector<OdValue> parts(static_cast<size_t>(kConcatFanIn - 1), piece);
  parts.push_back(concatAlong(lane, tailParts, axis));
  return concatAlong(lane, parts, axis);
}

// oneDNN Graph binds a partition output only to a tensor an op of the
// partition produces, at the output's own shape (OneDnnGraphBackend.cpp
// rebuilds the output under the produced id from the real array). A body
// output can be neither: a bound input (assign's input(1)), a literal
// (requestConstant), the value an earlier output already returns, or a value
// at a smaller shape than the output's (a body reading only an input that
// broadcasts into it). The backend would then register an input's id as the
// output slot: the partition never writes the output and the input's binding
// is lost. Such an output gets its own ops, each a bit copy -- NaN payloads
// and -0 kept, as native assign keeps them: a Reorder at the same shape;
// otherwise a StaticReshape to the output's rank and a Concat repeat along
// each axis the value broadcasts on. oneDNN Graph's Select cannot broadcast
// its condition (binary_canonicalization), and no arithmetic identity is
// exact over every value, so neither serves. `borrowed` marks a value some
// other id owns; `reason` is set when no exact copy exists. A bf16/f16 step
// with no measured-exact form throws OneDnnNarrowFloatCopyLimit instead, which
// probeEmission answers with oneDnnCopyLimitVerdict: the slot is declined on
// this lane and the central dispatcher runs it elsewhere.
OdValue materializeOutput(OneDnnExprLane& lane, const OdValue& value, const dg::logical_tensor::dims& shape,
                          bool borrowed, std::string& reason) {
  const dg::logical_tensor::dims held = value.get_dims();
  if (!borrowed && held == shape) return value;
  if (oneDnnQuantizedCopyDtype(value.get_data_type())) {
    // s8/u8 (oneDnnExactCopyDtype): widen exactly to f32, copy/broadcast there
    // with the measured f32 copies below, and narrow back exactly. Scale 1 and
    // zero point 0 make both steps the identity on every s8/u8 value, which
    // oneDnnQuantizedCopyExact measured on this build.
    std::string measured;
    if (!oneDnnQuantizedCopyExact(value.get_data_type(), measured))
      throw OneDnnNarrowFloatCopyLimit(std::string("oneDNN Graph has no measured bit-exact copy of an ") +
                                       (value.get_data_type() == dg::logical_tensor::data_type::s8 ? "INT8" : "UINT8") +
                                       " value on this build (oneDnnQuantizedCopyExact: " + measured + ")");
    OdValue wide = freshShaped(lane, dg::logical_tensor::data_type::f32, held);
    appendScaleOneQuantStep(lane, dg::op::kind::Dequantize, value, wide, "kexpr_output_widen");
    OdValue copied = materializeOutput(lane, wide, shape, /*borrowed=*/false, reason);
    if (!reason.empty()) return value;
    OdValue out = freshShaped(lane, value.get_data_type(), shape);
    appendScaleOneQuantStep(lane, dg::op::kind::Quantize, copied, out, "kexpr_output_narrow");
    return out;
  }
  if (!oneDnnExactCopyDtype(value.get_data_type())) {
    reason = std::string("a ") +
             (value.get_data_type() == dg::logical_tensor::data_type::boolean ? "boolean" : "non-f32/bf16/f16/s8/u8") +
             " output no op of the slot produces at the output's shape has no exact copy here "
             "(Reorder, StaticReshape, StaticTranspose and Concat hold f32/bf16/f16 only; "
             "Dequantize/Quantize move s8/u8)";
    return value;
  }
  // f32/bf16/f16: only a form oneDnnCopyFacts measured bit-exact on this build
  // copies the value (a same-dtype bf16/f16 Reorder there drops the sign of
  // zero and flushes bf16 denormals; the f32 forms are measured the same way,
  // never assumed to be byte moves). A bf16/f16 value an exact narrowing
  // produced is moved as its f32 source instead (`inexact` below).
  const dg::logical_tensor::data_type dtype = value.get_data_type();
  const OneDnnCopyFormFacts* facts = oneDnnCopyFacts(dtype);
  if (facts == nullptr)
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: materializeOutput reached a copy dtype with no measured copy facts");
  const auto inexact = [&](const char* step) -> OdValue {
    // A narrow value an exact narrowing produced is moved as its f32 source and narrowed once at the output's shape:
    // the narrowing is elementwise, so this equals the move of the narrow value bit for bit (the sign of a zero, a
    // denormal and the narrowing's own NaN bits included), through the measured f32 forms only.
    const auto source = lane.exactNarrowSources.find(value.get_id());
    if (dtype != dg::logical_tensor::data_type::f32 && source != lane.exactNarrowSources.end()) {
      const OdValue wide = source->second;
      const OdValue moved = materializeOutput(lane, wide, shape, /*borrowed=*/false, reason);
      if (!reason.empty()) return value;
      return oneDnnExactNarrow(lane, moved, dtype, "kexpr_output_narrow_copy");
    }
    throw OneDnnNarrowFloatCopyLimit(std::string("oneDNN Graph has no measured bit-exact ") + step + " of a " +
                                     (dtype == dg::logical_tensor::data_type::bf16  ? "BFLOAT16"
                                      : dtype == dg::logical_tensor::data_type::f16 ? "HALF"
                                                                                     : "FLOAT32") +
                                     " value on this build (oneDnnCopyFacts: " + facts->detail + ")");
  };
  if (held == shape) {
    // The Concat copy form goes through oneDnnConcat, which emits a Concat above kOneDnnConcatMaxRank collapsed.
    if (!facts->reorder && !facts->staticReshape && !facts->staticTranspose && facts->concat && !shape.empty())
      return oneDnnConcat(lane, {value}, 0, "kexpr_output_copy");
    OdValue out = freshShaped(lane, dtype, shape);
    if (facts->reorder) {
      appendOp(lane, dg::op::kind::Reorder, {value}, {out}, "kexpr_output_copy", /*broadcast=*/false);
    } else if (facts->staticReshape) {
      appendOp(lane, dg::op::kind::StaticReshape, {value}, {out}, "kexpr_output_copy", /*broadcast=*/false);
      setStaticReshapeShape(lane.emittedOps->back(), std::vector<int64_t>(shape.begin(), shape.end()));
    } else if (facts->staticTranspose) {
      std::vector<int64_t> order(shape.size());
      for (size_t d = 0; d < order.size(); ++d) order[d] = static_cast<int64_t>(d);
      appendOp(lane, dg::op::kind::StaticTranspose, {value}, {out}, "kexpr_output_copy", /*broadcast=*/false);
      lane.emittedOps->back().set_attr(dg::op::attr::order, order);
    } else {
      return inexact("copy");
    }
    return out;
  }
  dg::logical_tensor::dims aligned(shape.size() >= held.size() ? shape.size() - held.size() : 0, 1);
  aligned.insert(aligned.end(), held.begin(), held.end());
  if (aligned.size() != shape.size()) {
    reason = "the body's value has a higher rank than the output";
    return value;
  }
  bool repeats = false;
  for (size_t d = 0; d < shape.size(); ++d) {
    if (aligned[d] != shape[d] && (aligned[d] != 1 || shape[d] < 1)) {
      reason = "the body's value does not broadcast into the output's shape";
      return value;
    }
    repeats = repeats || aligned[d] != shape[d];
  }
  if (aligned != held && !facts->staticReshape) return inexact("reshape");
  if (repeats && !facts->concat) return inexact("repeat (Concat)");
  OdValue current = value;
  if (aligned != held) {
    current = freshShaped(lane, value.get_data_type(), aligned);
    appendOp(lane, dg::op::kind::StaticReshape, {value}, {current}, "kexpr_output_rank", /*broadcast=*/false);
    dg::op& built = lane.emittedOps->back();
    built.set_attr(dg::op::attr::shape, std::vector<int64_t>(aligned.begin(), aligned.end()));
    built.set_attr(dg::op::attr::special_zero, false);
  }
  // Innermost axis first: each outer repeat then copies whole contiguous
  // rows, never single elements.
  for (size_t d = shape.size(); d-- > 0;)
    if (aligned[d] != shape[d]) current = repeatAlong(lane, current, d, shape[d]);
  return current;
}

// ATTENTION has no emission of its own on this lane (ADR-0184 decision 3: a row is a composition over primitives,
// and a delegation lane is the list of ops the vendor implements). The central attention composition
// (AttentionStageHooks.h, attention_whole) asks this lane op by op -- MatMul (CONTRACT), Multiply/Divide (the
// scale), Add/Select (the bias and the key exclusion), the softmax reduction and exponential, MatMul -- and the lane
// answers each from its list. The mass pass is a floating ReduceSum, which the library folds in an order of its own
// (librarySemantics.nativeFoldOrder = false), and the softmax weight is an Exp, which the library evaluates with a
// polynomial of its own (ONEDNN_ELTWISE, declared on the lane's traits). Both are numerics facts, reports a parity test
// reads for its tolerance and never declines (NumericsPermission.h). Nothing here builds a graph for an attention row
// beyond what the central composition asks op by op. The SDPA vendor
// fusion rule (oneDnnApplyFusionRules, above emitOneDnnDispatch) recognizes the run the library fuses into one
// partition when a program names those ops; it never introduces them.

}  // namespace

std::vector<std::string> oneDnnGraphPartitionRowDivergenceIssues() {
  std::vector<std::string> issues;
  const std::vector<kernelspec::ProgramApiMapping> eagerRows =
      kernelspec::delegationBackendMappings(samediff::Engine::ENGINE_ONEDNN);
  for (const kernelspec::ProgramApiMapping& row : oneDnnApiMappings()) {
    if (row.capabilities & kernelspec::kGraphPartitionRowDivergesBit) continue;
    bool resolvesFromEager = false;
    for (const kernelspec::ProgramApiMapping& eager : eagerRows) {
      if (eager.semantic != row.semantic) continue;
      if (eager.entry == row.entry) {
        resolvesFromEager = true;
        break;
      }
      // appendOneDnnContractMappings names CONTRACT/1's entry the dnnl_graph
      // op-kind enum, not eager's primitive ABI name "MatMul", unlike POOL/1
      // above, which keeps entry unchanged -- entry equality does not apply here
      // (KernelTemplates.h:1803: entry is a declarative API entry point, not an
      // op identity). Match by the row's own contraction signature instead. The
      // dense tuple (storage x storage, FLOAT32 compute/accumulator/result) is
      // the one onednnOps.cpp's matmulRows() registers for FLOAT32 and, for a
      // 16-bit storage, as its mixed-into-FLOAT32 pair; equal tuples are the
      // same contraction on both ABIs.
      if (row.semantic == "CONTRACT/1" && row.contracts.size() == 1 && eager.contracts.size() == 1 &&
          row.contracts.front() == eager.contracts.front()) {
        resolvesFromEager = true;
        break;
      }
    }
    if (!resolvesFromEager)
      issues.push_back("oneDNN Graph row '" + row.semantic + "'/'" + row.entry +
                       "' neither resolves from the eager oneDNN table nor carries "
                       "kGraphPartitionRowDivergesBit");
  }
  return issues;
}

// ADR-0159: oneDnnTensorTable()'s CONTRACT declaration (.covers(TensorOp::
// CONTRACT, ...)/.contracts(...), above) and appendOneDnnContractMappings's
// ProgramApiMapping CONTRACT/1 rows both derive their storage set from
// kernelspec::oneDnnIsaHalfTypes({DataType::FLOAT32}, kernelspec::OneDnnTypeCheck::DATA_TYPE) -- the same ISA gate
// onednnOps.cpp's matmulRows() reads -- but at two separate call sites.
// Deterministic within one process, so the two already agree; this walks
// both anyway and reports any storage one states that the other does not, so
// a future edit to either site that drops the shared call (or diverges its
// arguments) is caught here instead of silently admitting or declining a
// dtype the other side disagrees about.
std::vector<std::string> oneDnnContractCoverageConsistencyIssues() {
  using kernelspec::TensorOp;
  std::vector<std::string> issues;
  const std::vector<DataType>& tableStorages = oneDnnTensorTable().coveredTypes(TensorOp::CONTRACT);
  std::vector<DataType> rowStorages;
  for (const kernelspec::ProgramApiMapping& row : oneDnnApiMappings()) {
    if (row.semantic != "CONTRACT/1" || row.contracts.size() != 1) continue;
    const kernelspec::ContractSignature& signature = row.contracts.front();
    if (signature.left == signature.right) rowStorages.push_back(signature.left);
  }
  for (DataType type : tableStorages)
    if (std::find(rowStorages.begin(), rowStorages.end(), type) == rowStorages.end())
      issues.push_back("oneDNN Graph TensorLaneTable CONTRACT covers " + DataTypeUtils::asString(type) +
                       " but no appendOneDnnContractMappings ProgramApiMapping CONTRACT/1 row states it");
  for (DataType type : rowStorages)
    if (std::find(tableStorages.begin(), tableStorages.end(), type) == tableStorages.end())
      issues.push_back("oneDNN Graph ProgramApiMapping CONTRACT/1 states " + DataTypeUtils::asString(type) +
                       " but oneDnnTensorTable()'s CONTRACT declaration does not cover it");
  return issues;
}

// A slot output with a zero extent holds no element. This lane hands every
// value to oneDNN Graph at an explicit shape through bit copies (Reorder,
// StaticReshape, Concat: materializeOutput, tokenBroadcast), and none of them
// builds a value of zero elements -- a Concat of zero pieces is no op -- so
// emission throws "does not broadcast into the output's shape" (measured: add
// over two [0] operands, tokenFill -> tokenBroadcast). Why the lane does not
// take such a slot, or "". Native runs it and writes nothing.
static std::string zeroExtentOutputRejection(const kernelspec::RowDispatch& dispatch) {
  for (size_t k = 0; k < dispatch.slot.outputs.size(); ++k) {
    const auto& shape = dispatch.slot.outputs[k].shape;
    if (std::find(shape.begin(), shape.end(), LongType(0)) != shape.end())
      return "oneDNN Graph: output " + std::to_string(k) +
             " has a zero extent, and this lane's shaped copies build no value of zero elements";
  }
  return "";
}

// The type a forwarded value of `storage` is held at. A forwarded value is
// only moved, never read as a number, so a storage this lane has no exact copy
// op for (s32, boolean, a 16-bit integer) may travel as the copyable type of
// its own element width -- exactly when that type's copy moves every bit
// pattern unchanged on this build:
//   4 bytes: an f32 word, where the f32 output copy (Reorder,
//            materializeOutput) and the CAST template's reshape between
//            differing input/output shapes (StaticReshape) are measured
//            bit-exact (oneDnnF32CopyFacts);
//   2 bytes: a bf16 or f16 half-word under the same two measured forms
//            (oneDnnBf16F16CopyFacts);
//   1 byte:  a u8 byte, where Dequantize -> f32 -> Quantize at scale 1 is
//            measured exact over all 256 values (oneDnnQuantizedCopyExact) --
//            the copy a forwarded UINT8 already takes.
// A broadcast repeat (Concat) is checked against the same facts at emission.
// An f32/bf16/f16 value keeps its own type only where its own copy forms are
// measured bit-exact. Where neither its own type nor an equal-width carrier
// moves every pattern (a bf16/f16 Reorder on a build whose same-type reorder is
// x*1+0 with flush-to-zero), any element wider than a byte travels as its own
// bytes: a u8 tensor with a trailing axis of the element width
// (oneDnnHeldTrailingExtent), moved by the measured scale-1
// Dequantize/Quantize copy -- every byte is an f32 integer, so no sign of zero,
// denormal or NaN payload exists to lose.
// `measured`, when given, receives the measurement that decided a carrier.
static dg::logical_tensor::data_type oneDnnForwardedHolding(DataType storage, std::string* measured = nullptr) {
  const dg::logical_tensor::data_type own = oneDnnGraphDataType(storage);
  if (DataTypeUtils::isS(storage)) return own;
  const auto movesEveryPattern = [](const OneDnnCopyFormFacts& facts) {
    return facts.reorder && facts.staticReshape;
  };
  if (const OneDnnCopyFormFacts* ownFacts = oneDnnCopyFacts(own)) {
    if (movesEveryPattern(*ownFacts)) return own;
    if (measured != nullptr) *measured = "own copy facts: " + ownFacts->detail;
  } else if (oneDnnExactCopyDtype(own)) {
    return own;
  }
  switch (DataTypeUtils::sizeOfElement(storage)) {
    case 4: {
      const OneDnnCopyFormFacts& f32Facts = oneDnnF32CopyFacts();
      if (measured != nullptr)
        *measured += std::string(measured->empty() ? "" : "; ") + "oneDnnF32CopyFacts: " + f32Facts.detail;
      if (movesEveryPattern(f32Facts)) return dg::logical_tensor::data_type::f32;
      break;
    }
    case 2: {
      for (const auto carrier : {dg::logical_tensor::data_type::bf16, dg::logical_tensor::data_type::f16}) {
        const OneDnnCopyFormFacts& facts = oneDnnBf16F16CopyFacts(carrier);
        if (measured != nullptr)
          *measured += std::string(measured->empty() ? "" : "; ") + "oneDnnBf16F16CopyFacts(" +
                       (carrier == dg::logical_tensor::data_type::bf16 ? "bf16" : "f16") + "): " + facts.detail;
        if (movesEveryPattern(facts)) return carrier;
      }
      break;
    }
    case 1: {
      std::string detail;
      const bool exact = oneDnnQuantizedCopyExact(dg::logical_tensor::data_type::u8, detail);
      if (measured != nullptr) *measured = "oneDnnQuantizedCopyExact(u8): " + detail;
      if (exact) return dg::logical_tensor::data_type::u8;
      return own;
    }
    default:
      break;
  }
  // The byte carrier: any element wider than a byte, as its u8 bytes.
  if (DataTypeUtils::sizeOfElement(storage) > 1) {
    std::string detail;
    const bool exact = oneDnnQuantizedCopyExact(dg::logical_tensor::data_type::u8, detail);
    if (measured != nullptr)
      *measured += std::string(measured->empty() ? "" : "; ") + "byte carrier oneDnnQuantizedCopyExact(u8): " + detail;
    if (exact) return dg::logical_tensor::data_type::u8;
  }
  return own;
}

int64_t oneDnnHeldTrailingExtent(DataType readType, dg::logical_tensor::data_type held) {
  if (held != dg::logical_tensor::data_type::u8) return 1;
  const int64_t width = static_cast<int64_t>(DataTypeUtils::sizeOfElement(readType));
  return width > 1 ? width : 1;
}

// Whether operand `index` is only moved by the row: an output an IDENTITY pair
// writes, or an input that every pair reading it forwards. An input a NARROW
// pair also reads is read as a number, so it is never held as a carrier type
// (its carrier's bits are not its value).
static bool oneDnnForwardsOperand(const kernelspec::RowDispatch& dispatch, bool output, size_t index) {
  if (dispatch.kind != kernelspec::RowProgramKind::CAST) return false;
  bool forwarded = false;
  for (size_t pair = 0; pair < dispatch.castPairs.size(); ++pair) {
    const bool identity = dispatch.castPairs[pair].program.step == kernelspec::CastStep::IDENTITY;
    if (output) {
      if (pair == index) return identity;
      continue;
    }
    if (dispatch.castPairs[pair].source != static_cast<int>(index)) continue;
    if (!identity) return false;
    forwarded = true;
  }
  return forwarded;
}

dg::logical_tensor::data_type oneDnnOperandHolding(const kernelspec::RowDispatch& dispatch, bool output, size_t index,
                                                   DataType readType) {
  return oneDnnForwardsOperand(dispatch, output, index) ? oneDnnForwardedHolding(readType)
                                                        : oneDnnGraphDataType(readType);
}

// A forwarding CAST pair (CastStep::IDENTITY: identity, assign, stop_gradient,
// identity_n, an equal-width bitcast's storage view) hands its input through
// unchanged, so its output is always a bound input and emitOneDnnDispatch must
// give it a copy op (materializeOutput). Whether that copy exists is a fact of
// the output's storage type alone (oneDnnExactCopyDtype), known before
// emission; the storage-only type binding cannot ask it, because a storage-only
// output an op produces itself (a comparison's boolean, a compaction's
// selected values) needs no copy. Why the lane cannot emit the dispatch's copy,
// or "". probeEmission answers it with oneDnnCopyLimitVerdict: the slot is not on
// this lane's op list, so it runs on another lane or as its own native op.
static std::string forwardedOutputCopyRejection(const kernelspec::RowDispatch& dispatch) {
  if (dispatch.kind != kernelspec::RowProgramKind::CAST) return "";
  for (size_t pair = 0; pair < dispatch.castPairs.size(); ++pair) {
    if (dispatch.castPairs[pair].program.step != kernelspec::CastStep::IDENTITY) continue;
    if (pair >= dispatch.slot.outputs.size()) continue;
    const DataType storage = dispatch.slot.outputs[pair].type;
    const DataType liveOut = kernelspec::operandLiveType(dispatch.slot.outputs[pair]);
    if (oneDnnGraphDataType(storage) == dg::logical_tensor::data_type::undef ||
        oneDnnGraphDataType(liveOut) == dg::logical_tensor::data_type::undef) {
      return "oneDNN Graph: output " + std::to_string(pair) + " storage type " + DataTypeUtils::asString(liveOut) +
             " has no oneDNN Graph logical_tensor dtype";
    }
    const int srcIndex = dispatch.castPairs[pair].source;
    if (srcIndex >= 0 && static_cast<size_t>(srcIndex) < dispatch.slot.inputs.size()) {
      const DataType srcStorage = dispatch.slot.inputs[static_cast<size_t>(srcIndex)].type;
      const DataType liveSrc = kernelspec::operandLiveType(dispatch.slot.inputs[static_cast<size_t>(srcIndex)]);
      if (oneDnnGraphDataType(srcStorage) == dg::logical_tensor::data_type::undef ||
          oneDnnGraphDataType(liveSrc) == dg::logical_tensor::data_type::undef) {
        return "oneDNN Graph: input " + std::to_string(srcIndex) + " storage type " +
               DataTypeUtils::asString(liveSrc) + " has no oneDNN Graph logical_tensor dtype";
      }
    }
    std::string measured;
    if (!oneDnnExactCopyDtype(oneDnnForwardedHolding(storage, &measured))) {
      std::string why = "oneDNN Graph: output " + std::to_string(pair) +
                        " forwards its input unchanged, and this lane has no exact copy op for " +
                        DataTypeUtils::asString(storage) +
                        " (Reorder/StaticReshape/StaticTranspose/Concat hold f32/bf16/f16; Dequantize/Quantize move "
                        "s8/u8)";
      if (!measured.empty())
        why += "; a value of its width is carried as the equal-width copyable type only where that copy is "
               "measured bit-exact (" + measured + ")";
      return why;
    }
  }
  return "";
}

// A LAYOUT row (e.g. bitcast with layoutRawBytes) may normalize its static view onto a signed integer of the same
// width (e.g. UINT32 -> INT32), hiding an operand type oneDNN Graph cannot hold as a logical_tensor. Decline any
// LAYOUT dispatch whose slot input or output type has no oneDNN Graph logical_tensor dtype.
static std::string unheldLayoutOperandRejection(const kernelspec::RowDispatch& dispatch) {
  if (dispatch.kind != kernelspec::RowProgramKind::LAYOUT) return "";
  for (size_t i = 0; i < dispatch.slot.inputs.size(); ++i) {
    const DataType storage = dispatch.slot.inputs[i].type;
    if (oneDnnGraphDataType(storage) == dg::logical_tensor::data_type::undef) {
      return "oneDNN Graph: layout input " + std::to_string(i) + " storage type " + DataTypeUtils::asString(storage) +
             " has no oneDNN Graph logical_tensor dtype";
    }
  }
  for (size_t i = 0; i < dispatch.slot.outputs.size(); ++i) {
    const DataType storage = dispatch.slot.outputs[i].type;
    if (oneDnnGraphDataType(storage) == dg::logical_tensor::data_type::undef) {
      return "oneDNN Graph: layout output " + std::to_string(i) + " storage type " + DataTypeUtils::asString(storage) +
             " has no oneDNN Graph logical_tensor dtype";
    }
  }
  return "";
}

std::string oneDnnDispatchRejection(const kernelspec::RowDispatch& dispatch) {
  // Asked here as well as in probeEmission: the emission probe's cache keys
  // each operand by rank, not by extent (EmissionProbe.h), so a probe that
  // passed at a non-empty shape answers for the empty slot of the same row,
  // dtype and rank, and buildGraph's own emission would then throw.
  const std::string zeroExtent = zeroExtentOutputRejection(dispatch);
  if (!zeroExtent.empty()) return zeroExtent;
  const std::string forwardedCopy = forwardedOutputCopyRejection(dispatch);
  if (!forwardedCopy.empty()) return forwardedCopy;
  const std::string unheldLayout = unheldLayoutOperandRejection(dispatch);
  if (!unheldLayout.empty()) return unheldLayout;
  OneDnnExprLane lane;
  return kernelspec::admitDispatch(lane, oneDnnKernelLane(), dispatch).text();
}

// ── Vendor fusion rules (ADR-0184 decision 2: lowering owns vendor fusion) ─────────────────────────────────────
//
// A vendor fusion is a rule over CONSECUTIVE listed ops. The translation above emits exactly the ops the central
// program names, one vendor op per primitive; a rule here recognizes a run the library fuses into one partition, or
// states the run as the one vendor op the library implements whole. A rule adds no op semantics: it never
// introduces a primitive the program did not name, never changes an operand's dtype or the fold an op carries, and
// never reads a row, a slot or an op identity -- only the kinds, ports and attributes of the ops emitted, which the
// lane records as it appends them (OneDnnOpRecord) because the vendor op handle exposes no accessor for its own
// kind or ports.
//
//   SOFTMAX          ReduceMax(x) -> Subtract(x, max) -> Exp -> ReduceSum -> Divide(exp, sum) over one axis, every
//                    intermediate consumed only inside the run   ==>   SoftMax(x), the one vendor op the library
//                    implements for exactly that program, and the op its SDPA pattern is written over.
//   SDPA             MatMul -> {Multiply|Divide} -> [Add] -> [Select] -> SoftMax -> MatMul: the scaled-dot-product
//                    chain the library's SDPA pattern fuses into ONE partition. Recognized, not rewritten: the ops
//                    already are the library's pattern, in its operand order.
//   MATMUL_POST_OPS  MatMul followed by element-wise consumers of its result (Add, Subtract, Multiply, Divide,
//                    Maximum, Minimum, Select): the library's post-op chain on a matrix product.
//   CONV_POST_OPS    Convolution / ConvTranspose followed by the same consumers.
//
// Whether a post-op chain keeps an ordered pick's operand binding (Maximum/Minimum, FusionHazards.h) is not a fusion
// rule's to decide: orderedPickAdmission declines it before any island exists.

bool oneDnnIsElementwiseConsumer(dg::op::kind kind) {
  switch (kind) {
    case dg::op::kind::Add:
    case dg::op::kind::Subtract:
    case dg::op::kind::Multiply:
    case dg::op::kind::Divide:
    case dg::op::kind::Maximum:
    case dg::op::kind::Minimum:
    case dg::op::kind::Select:
      return true;
    default:
      return false;
  }
}

// The indices of the records that read tensor `id`.
std::vector<size_t> oneDnnConsumersOf(const std::vector<OneDnnOpRecord>& records, size_t id) {
  std::vector<size_t> consumers;
  for (size_t i = 0; i < records.size(); ++i)
    for (const dg::logical_tensor& input : records[i].inputs)
      if (input.get_id() == id) {
        consumers.push_back(i);
        break;
      }
  return consumers;
}

// SOFTMAX: rewrites each run in place (ops and records stay index-aligned) and drops the run's intermediate
// tensors from `intermediates`. `liveOutputs` holds the ids of the slot's own outputs, which no run may swallow.
// Returns how many runs fired.
// Dormant: the adjacency matcher never matches the sdExp-composed softmax, so no run fires today. A dataflow rewrite
// gated on a MEASURED SoftMax declaration is its own later unit; until then this rule stays as it is.
size_t oneDnnFuseSoftmax(std::vector<dg::op>& ops, std::vector<OneDnnOpRecord>& records,
                         std::vector<dg::logical_tensor>& intermediates, size_t& nextTensorId,
                         const std::unordered_set<size_t>& liveOutputs) {
  size_t fired = 0;
  for (size_t i = 0; i + 4 < records.size(); ++i) {
    const OneDnnOpRecord& maxRecord = records[i];
    const OneDnnOpRecord& subRecord = records[i + 1];
    const OneDnnOpRecord& expRecord = records[i + 2];
    const OneDnnOpRecord& sumRecord = records[i + 3];
    const OneDnnOpRecord& divRecord = records[i + 4];
    if (maxRecord.kind != dg::op::kind::ReduceMax || subRecord.kind != dg::op::kind::Subtract ||
        expRecord.kind != dg::op::kind::Exp || sumRecord.kind != dg::op::kind::ReduceSum ||
        divRecord.kind != dg::op::kind::Divide)
      continue;
    if (maxRecord.axes.size() != 1 || sumRecord.axes != maxRecord.axes) continue;
    if (maxRecord.inputs.size() != 1 || maxRecord.outputs.size() != 1 || subRecord.inputs.size() != 2 ||
        subRecord.outputs.size() != 1 || expRecord.inputs.size() != 1 || expRecord.outputs.size() != 1 ||
        sumRecord.inputs.size() != 1 || sumRecord.outputs.size() != 1 || divRecord.inputs.size() != 2 ||
        divRecord.outputs.size() != 1)
      continue;
    const dg::logical_tensor x = maxRecord.inputs[0];
    const size_t maxId = maxRecord.outputs[0].get_id();
    const size_t shiftedId = subRecord.outputs[0].get_id();
    const size_t expId = expRecord.outputs[0].get_id();
    const size_t sumId = sumRecord.outputs[0].get_id();
    const dg::logical_tensor y = divRecord.outputs[0];
    if (subRecord.inputs[0].get_id() != x.get_id() || subRecord.inputs[1].get_id() != maxId ||
        expRecord.inputs[0].get_id() != shiftedId || sumRecord.inputs[0].get_id() != expId ||
        divRecord.inputs[0].get_id() != expId || divRecord.inputs[1].get_id() != sumId)
      continue;
    // Every intermediate is read only inside the run, and none is a slot output.
    const auto only = [&](size_t id, std::vector<size_t> readers) {
      return oneDnnConsumersOf(records, id) == readers && liveOutputs.count(id) == 0;
    };
    if (!only(maxId, {i + 1}) || !only(shiftedId, {i + 2}) || !only(expId, {i + 3, i + 4}) ||
        !only(sumId, {i + 4}))
      continue;
    if (x.get_dims() != y.get_dims()) continue;
    const int64_t axis = maxRecord.axes[0];
    const size_t opId = nextTensorId++;
    dg::op softmax(opId, dg::op::kind::SoftMax, {x}, {y}, "vendor_fusion_softmax");
    softmax.set_attr(dg::op::attr::axis, axis);
    OneDnnOpRecord fused;
    fused.opId = opId;
    fused.kind = dg::op::kind::SoftMax;
    fused.inputs = {x};
    fused.outputs = {y};
    ops.erase(ops.begin() + static_cast<std::ptrdiff_t>(i), ops.begin() + static_cast<std::ptrdiff_t>(i + 5));
    records.erase(records.begin() + static_cast<std::ptrdiff_t>(i),
                  records.begin() + static_cast<std::ptrdiff_t>(i + 5));
    ops.insert(ops.begin() + static_cast<std::ptrdiff_t>(i), std::move(softmax));
    records.insert(records.begin() + static_cast<std::ptrdiff_t>(i), std::move(fused));
    for (const size_t dropped : {maxId, shiftedId, expId, sumId})
      intermediates.erase(std::remove_if(intermediates.begin(), intermediates.end(),
                                         [dropped](const dg::logical_tensor& t) { return t.get_id() == dropped; }),
                          intermediates.end());
    ++fired;
  }
  return fired;
}

// SDPA: a SoftMax whose input traces back, through at most four scale / mask ops, to a MatMul, and whose output a
// MatMul reads. Returns how many such chains the records hold.
size_t oneDnnCountSdpaChains(const std::vector<OneDnnOpRecord>& records) {
  std::unordered_map<size_t, size_t> producerOf;
  for (size_t i = 0; i < records.size(); ++i)
    for (const dg::logical_tensor& output : records[i].outputs) producerOf[output.get_id()] = i;
  size_t chains = 0;
  for (size_t k = 0; k < records.size(); ++k) {
    if (records[k].kind != dg::op::kind::SoftMax || records[k].inputs.empty() || records[k].outputs.empty()) continue;
    bool consumedByMatMul = false;
    for (const size_t reader : oneDnnConsumersOf(records, records[k].outputs[0].get_id()))
      if (records[reader].kind == dg::op::kind::MatMul && !records[reader].inputs.empty() &&
          records[reader].inputs[0].get_id() == records[k].outputs[0].get_id())
        consumedByMatMul = true;
    if (!consumedByMatMul) continue;
    size_t tensor = records[k].inputs[0].get_id();
    bool reachesMatMul = false;
    for (int step = 0; step < 4; ++step) {
      const auto producer = producerOf.find(tensor);
      if (producer == producerOf.end()) break;
      const OneDnnOpRecord& record = records[producer->second];
      if (record.kind == dg::op::kind::MatMul) {
        reachesMatMul = true;
        break;
      }
      const bool scaleOrMask = record.kind == dg::op::kind::Select || record.kind == dg::op::kind::Add ||
                               record.kind == dg::op::kind::Multiply || record.kind == dg::op::kind::Divide;
      const size_t dataOperand = record.kind == dg::op::kind::Select ? 1 : 0;
      if (!scaleOrMask || record.inputs.size() <= dataOperand) break;
      tensor = record.inputs[dataOperand].get_id();
    }
    if (reachesMatMul) ++chains;
  }
  return chains;
}

// MATMUL_POST_OPS / CONV_POST_OPS: producers of `anchorKinds` whose result an element-wise consumer reads.
size_t oneDnnCountPostOpChains(const std::vector<OneDnnOpRecord>& records,
                               std::initializer_list<dg::op::kind> anchorKinds) {
  size_t chains = 0;
  for (const OneDnnOpRecord& record : records) {
    if (std::find(anchorKinds.begin(), anchorKinds.end(), record.kind) == anchorKinds.end() ||
        record.outputs.empty())
      continue;
    for (const size_t reader : oneDnnConsumersOf(records, record.outputs[0].get_id()))
      if (oneDnnIsElementwiseConsumer(records[reader].kind)) {
        ++chains;
        break;
      }
  }
  return chains;
}

// Applies every rule to one emission and appends one "RULE:count" entry per rule that fired to `fired`.
void oneDnnApplyFusionRules(std::vector<dg::op>& ops, std::vector<OneDnnOpRecord>& records,
                            std::vector<dg::logical_tensor>& intermediates, size_t& nextTensorId,
                            const std::unordered_set<size_t>& liveOutputs, std::vector<std::string>* fired) {
  if (ops.size() != records.size())
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: emitted ops and their fusion-rule records diverged");
  const size_t softmax = oneDnnFuseSoftmax(ops, records, intermediates, nextTensorId, liveOutputs);
  const size_t sdpa = oneDnnCountSdpaChains(records);
  const size_t matmulPostOps =
      oneDnnCountPostOpChains(records, {dg::op::kind::MatMul});
  const size_t convPostOps = oneDnnCountPostOpChains(
      records, {dg::op::kind::Convolution, dg::op::kind::ConvTranspose});
  if (fired == nullptr) return;
  if (softmax != 0) fired->push_back("SOFTMAX:" + std::to_string(softmax));
  if (sdpa != 0) fired->push_back("SDPA:" + std::to_string(sdpa));
  if (matmulPostOps != 0) fired->push_back("MATMUL_POST_OPS:" + std::to_string(matmulPostOps));
  if (convPostOps != 0) fired->push_back("CONV_POST_OPS:" + std::to_string(convPostOps));
}

// The boundary contract of one emission (OneDnnBoundaryUnits.h), checked over its final op list:
//   * a value written through a view has no producer op, and no two ops write it;
//   * an op-produced value read through a view or by a host pass, and every value a host pass writes, has no direct
//     op reader: a direct reader could fuse with the producer (leaving the bytes unwritten) or run before the pass;
//   * a pass's results are views.
void oneDnnCheckBoundaryUnits(const std::vector<OneDnnOpRecord>& records, const OneDnnBoundaryUnits& units) {
  if (units.views.empty() && units.passes.empty()) return;
  std::unordered_map<size_t, size_t> sourceOf;
  for (const auto& view : units.views) sourceOf[view.view.get_id()] = view.sourceId;
  const auto resolve = [&](size_t id) {
    const auto source = sourceOf.find(id);
    return source == sourceOf.end() ? id : source->second;
  };
  std::unordered_set<size_t> produced, readDirect, viewRead, viewWritten;
  for (const auto& record : records) {
    for (const auto& in : record.inputs) {
      if (sourceOf.count(in.get_id()) != 0)
        viewRead.insert(resolve(in.get_id()));
      else
        readDirect.insert(in.get_id());
    }
    for (const auto& out : record.outputs) {
      if (sourceOf.count(out.get_id()) == 0) {
        produced.insert(out.get_id());
      } else if (!viewWritten.insert(resolve(out.get_id())).second) {
        THROW_EXCEPTION("OneDnnGraphKernelExprLane: two ops write one value through views");
      }
    }
  }
  for (const size_t id : viewWritten)
    if (produced.count(id) != 0)
      THROW_EXCEPTION("OneDnnGraphKernelExprLane: a value written through a view also has a producer op");
  const auto refuseDirect = [&](size_t id, const char* what) {
    if (readDirect.count(id) == 0) return;
    THROW_EXCEPTION((std::string("OneDnnGraphKernelExprLane: an op reads directly a value ") + what +
                     "; it must read it through a view (oneDnnMaterialized / oneDnnPassResult)")
                        .c_str());
  };
  for (const size_t id : viewRead)
    if (produced.count(id) != 0) refuseDirect(id, "another reader reads through a view");
  for (const auto& pass : units.passes) {
    for (const size_t id : pass.reads)
      if (produced.count(resolve(id)) != 0) refuseDirect(resolve(id), "a host pass reads");
    for (const size_t id : pass.writes) refuseDirect(resolve(id), "a host pass writes");
    for (const size_t id : pass.results)
      if (sourceOf.count(id) == 0) THROW_EXCEPTION("OneDnnGraphKernelExprLane: a host-pass result is not a view");
  }
}

std::vector<ScheduledUnit> oneDnnBoundaryUnitSchedule(std::vector<ScheduledUnit> partitions,
                                                      const OneDnnBoundaryUnits& boundary,
                                                      const std::vector<int>& passSlots) {
  if (passSlots.size() != boundary.passes.size())
    THROW_EXCEPTION("OneDnnGraphKernelExprLane: a host-pass schedule without one slot per pass");
  std::unordered_set<size_t> results;
  for (const auto& pass : boundary.passes) results.insert(pass.results.begin(), pass.results.end());
  std::unordered_map<size_t, size_t> sourceOf;
  for (const auto& view : boundary.views)
    if (results.count(view.view.get_id()) == 0) sourceOf[view.view.get_id()] = view.sourceId;
  const auto unitId = [&](size_t id) {
    const auto source = sourceOf.find(id);
    return source == sourceOf.end() ? id : source->second;
  };
  for (auto& unit : partitions) {
    for (auto& id : unit.consumes) id = unitId(id);
    for (auto& id : unit.produces) id = unitId(id);
  }
  for (size_t i = 0; i < boundary.passes.size(); ++i) {
    const OneDnnHostPass& pass = boundary.passes[i];
    ScheduledUnit unit;
    unit.minSlot = passSlots[i];
    unit.maxSlot = passSlots[i];
    for (const size_t id : pass.reads) unit.consumes.push_back(unitId(id));
    for (const size_t id : pass.writes) unit.consumes.push_back(unitId(id));
    unit.produces = pass.results;
    partitions.push_back(std::move(unit));
  }
  return partitions;
}

// Diagnostic names for the emitted-op line below (DSP_DIAG COMPILE only).
static std::string oneDnnOpKindName(dg::op::kind kind) {
  switch (kind) {
    case dg::op::kind::Abs: return "Abs";
    case dg::op::kind::Add: return "Add";
    case dg::op::kind::Subtract: return "Subtract";
    case dg::op::kind::Multiply: return "Multiply";
    case dg::op::kind::Divide: return "Divide";
    case dg::op::kind::Maximum: return "Maximum";
    case dg::op::kind::Minimum: return "Minimum";
    case dg::op::kind::Select: return "Select";
    case dg::op::kind::GreaterEqual: return "GreaterEqual";
    case dg::op::kind::Exp: return "Exp";
    case dg::op::kind::Log: return "Log";
    case dg::op::kind::Tanh: return "Tanh";
    case dg::op::kind::Sqrt: return "Sqrt";
    case dg::op::kind::Round: return "Round";
    case dg::op::kind::TypeCast: return "TypeCast";
    case dg::op::kind::Reorder: return "Reorder";
    case dg::op::kind::Quantize: return "Quantize";
    case dg::op::kind::Dequantize: return "Dequantize";
    case dg::op::kind::StaticReshape: return "StaticReshape";
    case dg::op::kind::StaticTranspose: return "StaticTranspose";
    case dg::op::kind::ReduceSum: return "ReduceSum";
    case dg::op::kind::ReduceMax: return "ReduceMax";
    case dg::op::kind::ReduceMin: return "ReduceMin";
    case dg::op::kind::ReduceProd: return "ReduceProd";
    case dg::op::kind::MatMul: return "MatMul";
    case dg::op::kind::SoftMax: return "SoftMax";
    case dg::op::kind::GenIndex: return "GenIndex";
    case dg::op::kind::Convolution: return "Convolution";
    case dg::op::kind::ConvTranspose: return "ConvTranspose";
    default: return "kind#" + std::to_string(static_cast<int>(kind));
  }
}

static std::string oneDnnPortList(const std::vector<dg::logical_tensor>& ports) {
  std::string list;
  for (const dg::logical_tensor& port : ports) {
    if (!list.empty()) list += ",";
    list += std::to_string(port.get_id()) + ":";
    switch (port.get_data_type()) {
      case dg::logical_tensor::data_type::f32: list += "f32"; break;
      case dg::logical_tensor::data_type::bf16: list += "bf16"; break;
      case dg::logical_tensor::data_type::f16: list += "f16"; break;
      case dg::logical_tensor::data_type::s32: list += "s32"; break;
      case dg::logical_tensor::data_type::s8: list += "s8"; break;
      case dg::logical_tensor::data_type::u8: list += "u8"; break;
      case dg::logical_tensor::data_type::boolean: list += "boolean"; break;
      default: list += "dtype#" + std::to_string(static_cast<int>(port.get_data_type())); break;
    }
  }
  return list;
}

std::vector<dg::logical_tensor> emitOneDnnDispatch(
    const kernelspec::RowDispatch& dispatch, const std::vector<dg::logical_tensor>& inputs,
    size_t& nextTensorId, std::vector<dg::op>& emittedOps,
    std::vector<OneDnnKernelExprConstant>& constants, std::vector<dg::logical_tensor>& intermediates,
    std::vector<OneDnnKernelExprOrderedOp>& orderedOps, std::vector<std::string>* fusionRules,
    OneDnnBoundaryUnits& boundary) {
  OneDnnExprLane lane;
  lane.streams.assign(inputs.begin(), inputs.end());
  // Inputs held as the bytes of a wider element carry a trailing byte axis (oneDnnHeldTrailingExtent).
  for (size_t i = 0; i < inputs.size() && i < dispatch.slot.inputs.size(); ++i) {
    if (inputs[i].get_data_type() == dg::logical_tensor::data_type::undef) continue;
    const auto& operand = dispatch.slot.inputs[i];
    const int64_t extent = oneDnnHeldTrailingExtent(operand.type, inputs[i].get_data_type());
    if (extent <= 1) continue;
    if (inputs[i].get_dims().size() != operand.shape.size() + 1 || inputs[i].get_dims().back() != extent)
      THROW_EXCEPTION("OneDnnGraphKernelExprLane: a byte-held input is not shaped as its elements plus a byte axis");
    lane.byteViews[inputs[i].get_id()] = extent;
  }
  std::vector<dg::op> rawOps;
  std::vector<OneDnnOpRecord> rawRecords;
  std::vector<OneDnnExprConstant> rawConstants;
  std::vector<OdValue> rawIntermediates;
  std::vector<OneDnnKernelExprOrderedOp> rawOrdered;
  OneDnnBoundaryUnits units;
  lane.emittedOps = &rawOps;
  lane.records = &rawRecords;
  lane.constants = &rawConstants;
  lane.intermediates = &rawIntermediates;
  lane.orderedOps = &rawOrdered;
  lane.nextTensorId = &nextTensorId;
  lane.boundary = &units;
  kernelspec::emitDispatch(lane, oneDnnKernelLane(), dispatch);
  std::vector<dg::logical_tensor> outputs;
  std::vector<size_t> borrowed;
  for (const auto& input : lane.streams) {
    if (input.get_data_type() != dg::logical_tensor::data_type::undef) borrowed.push_back(input.get_id());
  }
  for (const auto& constant : rawConstants) borrowed.push_back(constant.lt.get_id());
  // A view owns no storage: a slot output that is one is copied into a tensor of its own.
  for (const auto& view : units.views) borrowed.push_back(view.view.get_id());
  for (size_t i = 0; i < lane.kernelOutputs_.size(); ++i) {
    // An output the plan elided (ADR-0141) needs no value and is never materialized: no boundary exposes it, the
    // backend binds no tensor for it, and a value the emission did produce for it stays a lane intermediate the
    // backend backs with scratch. An unset logical tensor therefore never reaches materializeOutput.
    if (kernelspec::slotOutputElided(dispatch.slot, i)) {
      outputs.push_back(dg::logical_tensor());
      continue;
    }
    const auto& value = lane.kernelOutputs_[i];
    const auto& outOperand = dispatch.slot.outputs.at(i);
    dg::logical_tensor::dims shape(outOperand.shape.begin(), outOperand.shape.end());
    // An output held as its bytes is produced with the same trailing byte axis its forwarded value carries.
    const int64_t heldExtent = oneDnnHeldTrailingExtent(
        outOperand.type, oneDnnOperandHolding(dispatch, /*output=*/true, i, outOperand.type));
    const auto byteView = lane.byteViews.find(value.get_id());
    const int64_t valueExtent = byteView == lane.byteViews.end() ? 1 : byteView->second;
    if (heldExtent != valueExtent)
      THROW_EXCEPTION("oneDNN dispatch output: the output's held byte axis does not match its value's");
    if (heldExtent > 1) shape.push_back(heldExtent);
    std::string reason;
    OdValue produced = materializeOutput(lane, value, shape,
        std::find(borrowed.begin(), borrowed.end(), value.get_id()) != borrowed.end(), reason);
    if (!reason.empty()) throw OneDnnNarrowFloatCopyLimit("oneDNN dispatch output: " + reason);
    borrowed.push_back(produced.get_id());
    outputs.push_back(std::move(produced));
  }
  // The vendor fusion rules run over the complete emission. A tensor the slot hands back, or the value a slot
  // output was copied from, is live: no rule may swallow it.
  std::unordered_set<size_t> liveOutputs;
  for (size_t i = 0; i < outputs.size(); ++i) {
    if (kernelspec::slotOutputElided(dispatch.slot, i)) continue;
    liveOutputs.insert(outputs[i].get_id());
    liveOutputs.insert(lane.kernelOutputs_[i].get_id());
  }
  // A view, the value under it and every tensor a host pass touches are boundary values: no rule may swallow one.
  for (const auto& view : units.views) {
    liveOutputs.insert(view.view.get_id());
    liveOutputs.insert(view.sourceId);
  }
  for (const auto& pass : units.passes) {
    liveOutputs.insert(pass.reads.begin(), pass.reads.end());
    liveOutputs.insert(pass.writes.begin(), pass.writes.end());
    liveOutputs.insert(pass.results.begin(), pass.results.end());
  }
  oneDnnApplyFusionRules(rawOps, rawRecords, rawIntermediates, nextTensorId, liveOutputs, fusionRules);
  // oneDnnStorageView's named limit: an op-produced value with no exact copy (f8, boolean) was read through a storage
  // view, and an op of this slot also reads it directly -- the pairing oneDnnCheckBoundaryUnits forbids, which only
  // an exact copy would separate.
  for (const OneDnnOpRecord& record : rawRecords)
    for (const auto& in : record.inputs)
      if (lane.uncopiedViewRoots.count(in.get_id()) != 0)
        throw OneDnnNarrowFloatCopyLimit(
            "oneDNN Graph has no measured bit-exact copy of an FP8 or boolean value (Reorder, StaticReshape, "
            "StaticTranspose and Concat hold f32/bf16/f16; Dequantize/Quantize move s8/u8; an f8 round trip through "
            "f32 is not measured to keep the NaN codes and the sign of zero), and an op reads one directly that a "
            "storage view also reads");
  oneDnnCheckBoundaryUnits(rawRecords, units);
  // The emission as the library receives it, after the fusion rules: one line per op (id, kind, port ids and
  // dtypes). The ids are the build's single op/tensor counter, the ones partition::get_ops() and the partition ports
  // report, so OneDnnGraphBackend's per-partition line names which of these ops a partition fused. Diagnostics only.
  if (DSP_DIAG_ENABLED(COMPILE)) {
    for (const OneDnnOpRecord& record : rawRecords)
      DSP_DIAG(COMPILE, "OneDnnGraphKernelExprLane: emitted op %zu %s in=[%s] out=[%s]", record.opId,
               oneDnnOpKindName(record.kind).c_str(), oneDnnPortList(record.inputs).c_str(),
               oneDnnPortList(record.outputs).c_str());
  }
  for (auto& op : rawOps) emittedOps.push_back(std::move(op));
  for (auto& constant : rawConstants) {
    const float slot = oneDnnConstantSlot(constant);
    constants.push_back({std::move(constant.lt), slot});
  }
  for (auto& value : rawIntermediates) intermediates.push_back(std::move(value));
  orderedOps.insert(orderedOps.end(), rawOrdered.begin(), rawOrdered.end());
  for (auto& view : units.views) boundary.views.push_back(std::move(view));
  for (auto& pass : units.passes) boundary.passes.push_back(std::move(pass));
  return outputs;
}

// The lane's answer for an output copy it has no measured bit-exact form for:
// OneDnnNarrowFloatCopyLimit from materializeOutput (a bf16/f16 value to copy, reshape or repeat) or
// forwardedOutputCopyRejection (a forwarded storage no copy op holds). The copy is a measured vendor fact, so the
// lane never emits a lossy one, and a delegation lane runs no native op in its place (ADR-0184 decision 1): the slot
// is declined here and the central dispatcher runs it on another lane or as the native op. The limit's name stays on
// the decline as its token.
static kernelspec::RouteVerdict oneDnnCopyLimitVerdict(const std::string& limit) {
  return kernelspec::RouteVerdict::libraryLimit(kOneDnnNarrowFloatCopyLimit, limit);
}

// Whether the ordered picks one emission produced (Maximum/Minimum, OneDnnKernelExprOrderedOp) bind to oneDNN's
// operand order exactly: each emitted pick must return native's operand on every NaN and tie in its anchored form
// (operands in their emitted slots) and, when its second operand is produced inside the slot's partition, in the
// fused post-op form that binds that operand to slot 0. Returns a non-empty reason when a second operand computed
// inside the slot would, as a fused post-op's accumulator, return a different operand than native. Otherwise returns
// "" and lists, in `orderedInputOperands`, every slot input ordinal consumed as such a second operand whose
// in-partition production would be inexact: that input is exact only while its producer stays outside the slot's
// partition, which the backend checks against the island's mapped producers.
static std::string orderedPickAdmission(const std::vector<OneDnnKernelExprOrderedOp>& ordered,
                                        const std::vector<OneDnnKernelExprConstant>& constants, size_t inputCount,
                                        std::vector<int>& orderedInputOperands) {
  // Every emitted pick is exact by construction: emitOrderedSelect reads a second operand whose fused post-op
  // binding would be inexact through a view, so no fusion can bind it, and the backend needs no island split.
  (void)ordered;
  (void)constants;
  (void)inputCount;
  orderedInputOperands.clear();
  return {};
}

// A placeholder partition input shaped exactly like buildGraph binds slot operand `operand` held at `held`: its own
// dims and strides, plus the trailing byte axis (strides scaled to bytes) of a value held as its bytes.
static dg::logical_tensor oneDnnHeldPlaceholder(size_t id, dg::logical_tensor::data_type held,
                                                const kernelspec::SlotOperand& operand) {
  dg::logical_tensor::dims dims(operand.shape.begin(), operand.shape.end());
  dg::logical_tensor::dims strides(operand.strides.begin(), operand.strides.end());
  const int64_t extent = oneDnnHeldTrailingExtent(operand.type, held);
  if (extent > 1) {
    for (auto& stride : strides) stride *= extent;
    dims.push_back(extent);
    strides.push_back(1);
  }
  return dg::logical_tensor(id, held, dims, strides);
}

static bool oneDnnIsUnreadControlInput(const kernelspec::RowDispatch& d, size_t idx) {
  if (!kernelspec::stagesAsMatmul(d.kind) || (d.matmulParts.empty() && d.matmulCombines.empty())) return false;
  if (idx >= d.slot.inputs.size() || !d.slot.inputs[idx].valuesKnown) return false;
  const auto partReads = [](const kernelspec::RowDispatch& part, size_t input, auto&& self) -> bool {
    if (!part.matmulParts.empty() || !part.matmulCombines.empty()) {
      for (const auto& nested : part.matmulParts)
        if (self(nested, input, self)) return true;
      for (const auto& combine : part.matmulCombines)
        if (combine.leftIsRealInput && combine.left == static_cast<int>(input)) return true;
      return false;
    }
    if (!part.partInputRoles.empty() || part.kind == kernelspec::RowProgramKind::MATMUL ||
        !part.reduceOutputs.empty())
      return kernelspec::row_dispatch::stagedPartReadsInput(part, input);
    return true;
  };
  for (const auto& part : d.matmulParts)
    if (partReads(part, idx, partReads)) return false;
  for (const auto& combine : d.matmulCombines)
    if (combine.leftIsRealInput && combine.left == static_cast<int>(idx)) return false;
  return true;
}

kernelspec::ProbeResult OneDnnExprLane::probeEmission(const kernelspec::KernelLane<OneDnnExprLane>& /*tables*/,
                                                       const kernelspec::RowDispatch& dispatch) {
  kernelspec::ProbeResult result;
  result.available = true;
  // Central segment admission reaches this probe without passing through
  // oneDnnDispatchRejection (admitOnRegisteredLane -> admitDispatch), so the
  // zero-extent answer is given here, before emission: an emission that throws
  // also leaves its text in the thread's error context, where it replaces the
  // plan's own "no backend admitted segment" message.
  const std::string zeroExtent = zeroExtentOutputRejection(dispatch);
  if (!zeroExtent.empty()) {
    result.verdict = oneDnnCopyLimitVerdict(zeroExtent);
    return result;
  }
  const std::string forwardedCopy = forwardedOutputCopyRejection(dispatch);
  if (!forwardedCopy.empty()) {
    result.verdict = oneDnnCopyLimitVerdict(forwardedCopy);
    return result;
  }
  const std::string unheldLayout = unheldLayoutOperandRejection(dispatch);
  if (!unheldLayout.empty()) {
    result.verdict = oneDnnCopyLimitVerdict(unheldLayout);
    return result;
  }
  try {
    kernelspec::RowDispatch probe = dispatch;
    // Placeholder partition inputs shaped exactly like the bound slot
    // inputs: the same construction oneDnnOrderedOperandRejection already uses
    // standalone, below, for the same reason -- a probe of one row never
    // runs as part of a fused multi-member range, so ids 0..n-1 only need to
    // agree with what emitOneDnnDispatch itself reads back out.
    std::vector<dg::logical_tensor> inputs;
    const size_t inputCount = probe.slot.inputs.size();
    for (size_t i = 0; i < inputCount; ++i) {
      if (oneDnnIsUnreadControlInput(probe, i)) {
        inputs.push_back(dg::logical_tensor());
        continue;
      }
      const auto& operand = probe.slot.inputs[i];
      // The type OneDnnGraphBackend::buildGraph holds this input at: its read
      // (view) type, carried as its equal-width copyable type when it is a
      // forwarded value this lane has no copy op for (oneDnnForwardedHolding).
      const dg::logical_tensor::data_type held = oneDnnOperandHolding(probe, /*output=*/false, i, operand.type);
      inputs.push_back(oneDnnHeldPlaceholder(i, held, operand));
    }
    // RUNTIME_STATE operands follow the slot inputs (dispatchKernelOf), each a partition input at its own type, as
    // OneDnnGraphBackend::buildGraph binds them; a type the Graph API stores in no data type declines here.
    for (size_t state = 0; state < probe.runtimeState.size(); ++state) {
      const auto& operand = probe.runtimeState[state];
      const dg::logical_tensor::data_type held = oneDnnGraphDataType(operand.type);
      if (held == dg::logical_tensor::data_type::undef) {
        result.rejection = "runtime-state operand " + std::to_string(state) + " holds " +
                           DataTypeUtils::asString(operand.type) + ", which the oneDNN Graph API stores in no data type";
        return result;
      }
      inputs.push_back(oneDnnHeldPlaceholder(inputCount + state, held, operand));
    }
    size_t nextTensorId = inputs.size();
    std::vector<dg::op> ops;
    std::vector<OneDnnKernelExprConstant> constants;
    std::vector<dg::logical_tensor> intermediates;
    std::vector<OneDnnKernelExprOrderedOp> ordered;
    // Views and host passes take part in partitioning only through the graph inputs a view makes; the passes
    // themselves never reach the library, so the probe partitions exactly what the backend will.
    OneDnnBoundaryUnits boundary;
    // The SAME generic entry emitOneDnnDispatch calls above -- every
    // statement this row's admitted graph reaches runs exactly as it would
    // for a real compiled island, up to (never including) a real engine's
    // compile().
    emitOneDnnDispatch(probe, inputs, nextTensorId, ops, constants, intermediates, ordered, /*fusionRules=*/nullptr,
                       boundary);

    // The vendor operand-order contract of the ordered picks this emission produced: admission == build
    // (ADR-0141), so a pick that would return a different operand than native on a NaN or a tie is declined here,
    // before any island is built.
    std::vector<int> orderedInputs;
    result.rejection = orderedPickAdmission(ordered, constants, inputCount, orderedInputs);
    if (!result.rejection.empty()) return result;

    // The disposable dg::graph this probe builds and discards, assembled the
    // same way OneDnnGraphBackend::buildGraph does for a real island
    // (add_op/finalize/get_partitions) -- a cheap, engine-kind-only
    // construction, the same pattern this file's own OneDNN self-test uses
    // (OneDnnGraphBackend.cpp's dg::graph selfTest). Never compiled: a
    // partition's own compile() is the expensive, device/plugin-dependent
    // call this probe must not make.
    dg::graph g = kernelspec::oneDnnStrictGraph(dnnl::engine::kind::cpu);
    for (dg::op& builtOp : ops) g.add_op(builtOp);
    g.finalize();
    const auto partitions = g.get_partitions();
    if (partitions.empty()) {
      result.rejection = "oneDNN Graph returned no partitions for this row's scratch graph";
    } else {
      // Admission == build (ADR-0141): OneDnnGraphBackend::buildGraph fails an island whose partition the library has
      // no kernel for (a declared op::kind with no registered pattern, a dtype its pattern's decision function
      // refuses), so the probe asks the same question of the same partitioning before the row is admitted.
      for (const auto& partition : partitions) {
        if (partition.is_supported()) continue;
        // The refused partition's port dtypes: a bf16/f16 port on a non-reorder op is the library's dtype_check_pass
        // (the CPU has no native support for the type), any other is a pattern with no kernel.
        const auto portTypes = [](const std::vector<dg::logical_tensor>& ports) {
          std::string names;
          for (const dg::logical_tensor& port : ports) {
            if (!names.empty()) names += ",";
            switch (port.get_data_type()) {
              case dg::logical_tensor::data_type::f32: names += "f32"; break;
              case dg::logical_tensor::data_type::bf16: names += "bf16"; break;
              case dg::logical_tensor::data_type::f16: names += "f16"; break;
              case dg::logical_tensor::data_type::s32: names += "s32"; break;
              case dg::logical_tensor::data_type::s8: names += "s8"; break;
              case dg::logical_tensor::data_type::u8: names += "u8"; break;
              case dg::logical_tensor::data_type::boolean: names += "boolean"; break;
              default: names += "dtype#" + std::to_string(static_cast<int>(port.get_data_type())); break;
            }
          }
          return names;
        };
        result.rejection = "oneDNN Graph has no kernel for a partition of this row's graph (" +
                           std::to_string(partition.get_ops_num()) + " op(s), inputs [" +
                           portTypes(partition.get_input_ports()) + "], outputs [" +
                           portTypes(partition.get_output_ports()) + "])";
        break;
      }
      // Admission == build: buildGraph orders these partitions and the emission's host passes with the same rule
      // (oneDnnBoundaryUnitSchedule + scheduleUnits) and fails an island that has no order.
      if (result.rejection.empty() && (!boundary.views.empty() || !boundary.passes.empty())) {
        std::vector<ScheduledUnit> units(partitions.size());
        for (size_t p = 0; p < partitions.size(); ++p) {
          for (const auto& lt : partitions[p].get_input_ports()) units[p].consumes.push_back(lt.get_id());
          for (const auto& lt : partitions[p].get_output_ports()) units[p].produces.push_back(lt.get_id());
        }
        std::vector<int> order;
        const std::string unordered = scheduleUnits(
            oneDnnBoundaryUnitSchedule(std::move(units), boundary, std::vector<int>(boundary.passes.size(), 0)),
            order);
        if (!unordered.empty())
          result.rejection = "oneDNN Graph partitions of this row's graph have no run order with its host passes: " +
                             unordered;
      }
    }
  } catch (const OneDnnNarrowFloatCopyLimit& e) {
    // A measured vendor limit this row's emission reached, not a defect.
    result.verdict = oneDnnCopyLimitVerdict(e.what());
  } catch (const dnnl::error& e) {
    result.rejection = std::string("real emission threw: ") + e.message;
  } catch (const std::exception& e) {
    result.rejection = std::string("real emission threw: ") + e.what();
  } catch (...) {
    result.rejection = "real emission threw an unknown exception";
  }
  return result;
}

std::string oneDnnOrderedPickRejection(const OneDnnKernelExprOrderedOp& op, bool secondIsAccumulator,
                                       const std::unordered_map<size_t, float>& constantValues) {
  const auto bind = [&](size_t id, int slot) {
    kernelspec::PickOperandBinding binding;
    binding.vendorSlot = slot;
    const auto constant = constantValues.find(id);
    if (constant != constantValues.end()) {
      binding.neverNaN = !std::isnan(constant->second);
      binding.neverSignedZero = constant->second != 0.0f;
    }
    return binding;
  };
  const kernelspec::PickOperandBinding operands[2] = {bind(op.firstOperandId, secondIsAccumulator ? 1 : 0),
                                                      bind(op.secondOperandId, secondIsAccumulator ? 0 : 1)};
  return kernelspec::orderedPickBindingRejection(op.native, kOneDnnOrderedPick, operands);
}

std::string oneDnnOrderedOperandRejection(const kernelspec::RowDispatch& dispatch,
                                          std::vector<int>& orderedInputOperands) {
  orderedInputOperands.clear();
  // Placeholder partition inputs shaped exactly like the bound slot inputs:
  // ids 0..n-1, so a second operand id below n names the input ordinal.
  std::vector<dg::logical_tensor> inputs;
  const size_t inputCount = dispatch.slot.inputs.size();
  for (size_t i = 0; i < inputCount; ++i) {
    if (oneDnnIsUnreadControlInput(dispatch, i)) {
      inputs.push_back(dg::logical_tensor());
      continue;
    }
    const auto& operand = dispatch.slot.inputs[i];
    const dg::logical_tensor::data_type held = oneDnnOperandHolding(dispatch, /*output=*/false, i, operand.type);
    inputs.push_back(oneDnnHeldPlaceholder(i, held, operand));
  }
  // RUNTIME_STATE operands follow, as buildGraph binds them (the probe declines a type with no Graph data type).
  for (size_t state = 0; state < dispatch.runtimeState.size(); ++state) {
    const auto& operand = dispatch.runtimeState[state];
    inputs.push_back(oneDnnHeldPlaceholder(inputCount + state, oneDnnGraphDataType(operand.type), operand));
  }
  size_t nextTensorId = inputs.size();
  std::vector<dg::op> ops;
  std::vector<OneDnnKernelExprConstant> constants;
  std::vector<dg::logical_tensor> intermediates;
  std::vector<OneDnnKernelExprOrderedOp> ordered;
  OneDnnBoundaryUnits boundary;
  emitOneDnnDispatch(dispatch, inputs, nextTensorId, ops, constants, intermediates, ordered,
                     /*fusionRules=*/nullptr, boundary);
  return orderedPickAdmission(ordered, constants, inputCount, orderedInputOperands);
}

// ADR-0197 witness. oneDNN's cache_t::get_or_create publishes the creator's promise before create() runs, so what a
// compile that throws leaves under its partition key is whatever that promise delivers. The failing partition is a
// Select whose boolean condition is rank 0 against a [2, 3] output: binary_select takes the condition as src2, and
// binary_md_check requires src2's rank to be the destination's, so 3.8.1's compile throws (the P1 cells' error). It is
// compiled twice under one key (the same partition, inputs and outputs), then a full-rank Select under another key.
std::string oneDnnGraphCompileFailureDelivery() {
  const auto f32 = dg::logical_tensor::data_type::f32;
  const auto boolean = dg::logical_tensor::data_type::boolean;
  const auto strided = dg::logical_tensor::layout_type::strided;
  const dg::logical_tensor::dims dims{2, 3};
  const auto oneLine = [](std::string message) {
    for (char& c : message)
      if (c == '\n' || c == '\r') c = ' ';
    return message.empty() ? std::string("(an empty message)") : message;
  };
  try {
    const ErrorContextProbeGuard errorContextGuard;
    dnnl::engine& engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
    const auto compileOnce = [&](dg::partition& partition, const std::vector<dg::logical_tensor>& ins,
                                 const std::vector<dg::logical_tensor>& outs) -> std::string {
      try {
        partition.compile(ins, outs, engine);
        return "OK";
      } catch (const std::exception& e) {
        return oneLine(e.what());
      } catch (...) {
        return "an exception that is not a std::exception";
      }
    };
    const auto selectInputs = [&](size_t idBase, const dg::logical_tensor::dims& conditionDims) {
      return std::vector<dg::logical_tensor>{dg::logical_tensor(idBase, boolean, conditionDims, strided),
                                             dg::logical_tensor(idBase + 1, f32, dims, strided),
                                             dg::logical_tensor(idBase + 2, f32, dims, strided)};
    };
    const auto addSelect = [&](dg::graph& graph, size_t idBase, const std::vector<dg::logical_tensor>& ins,
                               const std::vector<dg::logical_tensor>& outs) {
      dg::op select(idBase + 4, dg::op::kind::Select, "compile_failure_delivery_select");
      select.add_inputs(ins);
      select.add_outputs(outs);
      graph.add_op(select);
      graph.finalize();
    };

    const size_t failingBase = 81500;
    const std::vector<dg::logical_tensor> failingIns = selectInputs(failingBase, dg::logical_tensor::dims{});
    const std::vector<dg::logical_tensor> failingOuts{dg::logical_tensor(failingBase + 3, f32, dims, strided)};
    dg::graph failingGraph = kernelspec::oneDnnStrictGraph(dnnl::engine::kind::cpu);
    addSelect(failingGraph, failingBase, failingIns, failingOuts);
    std::vector<dg::partition> failing = failingGraph.get_partitions();
    const bool supported = failing.size() == 1 && failing[0].is_supported();
    std::string report = "ONEDNN_GRAPH_COMPILE_FAILURE_PROBE " + std::to_string(failing.size()) + " " +
                         (supported ? "1" : "0") + "\n";
    if (!supported) return report;
    report += "ONEDNN_GRAPH_COMPILE_FAILURE FIRST " + compileOnce(failing[0], failingIns, failingOuts) + "\n";
    report += "ONEDNN_GRAPH_COMPILE_FAILURE SAME_KEY " + compileOnce(failing[0], failingIns, failingOuts) + "\n";

    const size_t validBase = 81510;
    const std::vector<dg::logical_tensor> validIns = selectInputs(validBase, dims);
    const std::vector<dg::logical_tensor> validOuts{dg::logical_tensor(validBase + 3, f32, dims, strided)};
    dg::graph validGraph = kernelspec::oneDnnStrictGraph(dnnl::engine::kind::cpu);
    addSelect(validGraph, validBase, validIns, validOuts);
    std::vector<dg::partition> valid = validGraph.get_partitions();
    report += "ONEDNN_GRAPH_COMPILE_FAILURE OTHER_KEY " +
              (valid.size() == 1 && valid[0].is_supported()
                   ? compileOnce(valid[0], validIns, validOuts)
                   : std::string("the valid Select formed no single supported partition")) +
              "\n";
    return report;
  } catch (const std::exception& e) {
    return "ONEDNN_GRAPH_COMPILE_FAILURE_PROBE 0 0\nONEDNN_GRAPH_COMPILE_FAILURE FIRST the probe threw before compiling: " +
           oneLine(e.what()) + "\n";
  }
}

// This lane no longer carries a standalone op-coverage/census registry:
// per-op coverage bookkeeping is exactly the kind of per-category driver the
// KernelSpec registry now owns centrally. The surviving coverage/admission
// authority is this lane's own sealed statement tables plus the engine/
// device-profile accessors declared on the backend, read only by the
// central dispatcher.

}  // namespace graph
}  // namespace sd

#endif  // HAVE_ONEDNN
