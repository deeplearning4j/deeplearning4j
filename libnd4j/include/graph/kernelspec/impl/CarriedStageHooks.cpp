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

// familyStages / familyLaneTypes for the carried-region families:
// RECURRENT_SCAN, TRIANGULAR_SOLVE, LINALG, DENSE_RECURRENCE, EINSUM (see
// CarriedStageHooks.h for the CarriedRegion carrier and the
// admitFamilyStage / emitFamilyStage templates that read these).
//
// One invocation per independent output unit (a (batch, head) state tile, a
// (batch, column) solve, a matrix of a factorization batch, a batch row, an
// einsum output element); the stage's
// `rows` is the invocation count and `lanes` stays 0 (a carried region is
// sequential inside an invocation, parallel between them). The run-time
// scratch a later streamed step reads (the dense-recurrence h ring / c slot,
// the triangular solve's column staging, an einsum chain intermediate) is the
// stage's own plan scratch, in launch order. The tensorized whole-space SRU
// carries its complete recurrent state and outputs in its while tuple instead.

#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/ArtifactKind.h>
#include <graph/kernelspec/Fp8LegalizedCall.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/DenseRecurrenceTemplates.h>
#include <graph/kernelspec/EinsumTemplates.h>
#include <graph/kernelspec/LinalgTemplates.h>
#include <graph/kernelspec/LinearSolveTemplates.h>
#include <graph/kernelspec/ScanTemplates.h>
#include <graph/kernelspec/RuntimeOracles.h>
#include <execution/Threads.h>
#include <system/env_functions.h>

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

std::string carried::carriedReason(RowProgramKind kind, const std::string& detail) {
  return std::string(kLaneCarriedRegionPrefix) + rowProgramKindName(kind) + ": " + rowProgramKindName(kind) +
         " requires carried region and indexed scratch scheduling: " + detail;
}

namespace {

KernelStages rejectedStages(std::string reason) {
  KernelStages plan;
  plan.rejection = std::move(reason);
  return plan;
}

// The per-invocation count every carried family stages over: one independent
// output unit per position of the stage's leading index space.
KernelStages singleInvocationStage(const RowDispatch& d, LongType rows, const std::vector<KernelScratch>& scratch) {
  KernelStages plan;
  if (d.slot.outputs.empty()) {
    plan.rejection = "the dispatch has no output";
    return plan;
  }
  plan.scratch = scratch;
  std::vector<int> bindings;
  for (size_t i = 0; i < scratch.size(); ++i) bindings.push_back(static_cast<int>(i));
  plan.stages.push_back(KernelStage{-1, -1, rows, 0, bindings});
  return plan;
}

// Validate geometry before multiplying it or converting it to allocation
// bytes. A wrapped extent is never a smaller, admissible scratch allocation.
bool checkedProduct(const std::vector<LongType>& extents, LongType& result) {
  result = 1;
  for (LongType extent : extents) {
    if (extent < 0 || (extent != 0 && result > std::numeric_limits<LongType>::max() / extent)) return false;
    result *= extent;
  }
  return true;
}

bool scratchFits(LongType elements, DataType type) {
  if (elements < 0 || type == DataType::UNKNOWN || type == DataType::INHERIT) return false;
  const auto bytes = DataTypeUtils::sizeOfElement(type);
  return bytes > 0 && static_cast<uint64_t>(elements) <=
                          static_cast<uint64_t>(std::numeric_limits<LongType>::max()) / bytes;
}

}  // namespace

// ── RECURRENT_SCAN ─────────────────────────────────────────────────────────
namespace carried {
namespace {

// The rank of plan source `src` as the slot presents it (the operand shapes
// the shared contract decode deliberately keeps out of RecurrentScanContract),
// or 0 when absent/outside.
int operandRank(const RowDispatch& d, int input) {
  if (input < 0 || static_cast<size_t>(input) >= d.slot.inputs.size()) return 0;
  return static_cast<int>(d.slot.inputs.at(static_cast<size_t>(input)).shape.size());
}

}  // namespace

RecurrentScanProgram recurrentScanProgram(const RowDispatch& d) {
  if (d.row == nullptr) return RecurrentScanProgram{};
  // The row's own program, in its compute type's accumulator (the same
  // decode the native helper and every lane run). HALF/BFLOAT16 storage
  // computes in FLOAT32: recurrentScanComputeType widens under every policy,
  // and every row's native helper carries its state in that accumulator.
  return recurrentScanProgramOf(*d.row, recurrentScanComputeType(recurrentScanProgramOf(*d.row),
                                                                 d.recurrentScan.outputType));
}

RecurrentScanOperands recurrentScanOperands(const RowDispatch& d) {
  RecurrentScanOperands o;
  const RecurrentScanContract& c = d.recurrentScan;
  o.decay = dispatchInputOf(d, c.decaySrc);
  o.decayScale = dispatchInputOf(d, c.decayScaleSrc);
  o.row = dispatchInputOf(d, c.rowSrc);
  o.col = dispatchInputOf(d, c.colSrc);
  o.outWeight = dispatchInputOf(d, c.outWeightSrc);
  o.beta = dispatchInputOf(d, c.betaSrc);
  o.skip = c.hasSkip ? dispatchInputOf(d, c.skipSrc) : -1;
  o.stateIn = c.hasStateIn ? dispatchInputOf(d, c.stateInSrc) : -1;
  o.actualLen = c.hasActualLen ? dispatchInputOf(d, c.actualLenSrc) : -1;
  o.commitFlag = c.hasCommitFlag ? dispatchInputOf(d, c.commitFlagSrc) : -1;
  o.stateFeed = dispatchInputOf(d, c.stateFeedSrc);
  o.secondRow = dispatchInputOf(d, c.secondRowSrc);
  o.outputBonus = dispatchInputOf(d, c.outputBonusSrc);
  o.decayRank = operandRank(d, o.decay);
  o.rowRank = operandRank(d, o.row);
  o.colRank = operandRank(d, o.col);
  o.outWeightRank = operandRank(d, o.outWeight);
  o.output = dispatchOutputOf(d, c.outSlot);
  o.stateOut = dispatchOutputOf(d, c.stateOutSlot);
  o.prefix = c.hasPrefix ? dispatchOutputOf(d, c.prefixSlot) : -1;
  o.outputRank = operandRank(d, o.output);
  o.prefixCapacity = c.hasPrefix ? c.seqLen : 0;
  return o;
}

std::string recurrentScanReason(const RowDispatch& d) {
  if (d.row == nullptr) return "no KernelSpec row describes the invocation";
  const RecurrentScanProgram p = recurrentScanProgram(d);
  if (!p.ok()) return p.error;
  if (!d.recurrentScan.supported()) return d.recurrentScan.reason;
  const RecurrentScanOperands o = recurrentScanOperands(d);
  return recurrentScanOperandReason(p, d.recurrentScan, o);
}

// ── TRIANGULAR_SOLVE ───────────────────────────────────────────────────────

TriangularSolveGeometry triangularSolveGeometryOf(const RowDispatch& d) {
  if (d.slot.inputs.size() < 2 || d.slot.outputs.empty() || d.slot.inputs[0].shape.size() < 2 ||
      d.slot.inputs[1].shape.size() < 2) return TriangularSolveGeometry{};
  return triangularSolveGeometry(d.slot.inputs.at(0).shape, d.slot.inputs.at(1).shape);
}

std::string triangularSolveReason(const RowDispatch& d) {
  if (!d.triangularSolve.supported()) return d.triangularSolve.reason;
  if (d.slot.inputs.size() < 2 || d.slot.outputs.empty())
    return std::string(d.slot.inputs.size() < 2 ? "the solve has no A/b operand pair" : "the solve has no output");
  const auto& a = d.slot.inputs.at(0).shape;
  const auto& b = d.slot.inputs.at(1).shape;
  const std::string shapeReason = triangularSolveShapeReason(d.triangularSolve, a, b, d.slot.outputs[0].shape);
  if (!shapeReason.empty()) return shapeReason;
  const TriangularSolveGeometry s = triangularSolveGeometryOf(d);
  if (s.n <= 0 || s.columns <= 0) return "the solve's n / columns extent is empty";
  LongType count;
  if (!checkedProduct(a, count) || !checkedProduct(b, count)) return "triangular solve geometry exceeds INT64";
  return "";
}

// ── LINALG ─────────────────────────────────────────────────────────────────

LinalgGeometry linalgGeometryOf(const RowDispatch& d) {
  LinalgGeometry s;
  if (d.slot.inputs.empty() || d.slot.inputs[0].shape.size() < 2) return s;
  const std::vector<LongType>& a = d.slot.inputs[0].shape;
  s.op = d.linalg.op;
  s.storage = d.linalg.storage;
  s.batchShape.assign(a.begin(), a.end() - 2);
  s.m = d.linalg.m;
  s.n = d.linalg.n;
  s.k = d.linalg.k;
  s.nrhs = d.linalg.nrhs;
  s.adjoint = d.linalg.flags.adjoint;
  s.fast = d.linalg.flags.fast;
  s.l2 = d.linalg.flags.l2;
  s.computeUV = d.linalg.flags.computeUV;
  s.fullMatrices = d.linalg.flags.fullMatrices;
  s.uCols = d.linalg.uCols;
  s.vCols = d.linalg.vCols;
  return s;
}

std::string linalgReason(const RowDispatch& d) {
  if (d.row == nullptr) return "no KernelSpec row describes the invocation";
  if (!d.linalg.supported()) return d.linalg.reason;
  const LinalgContract& c = d.linalg;
  // The ops whose native arithmetic no central program states. Each reason names the native code that fixes
  // the arithmetic, so the decline stays a fact about that code.
  // matrix_inverse's and lstsq's products are native's GEMM wherever a native kernel exists; a descriptor artifact
  // links none (ArtifactKind.h), every eager op runs on its own lane there, and the central program is the op.
  if (c.op == LinalgOpKind::INVERSE && !kDescriptorArtifact)
    return "matrix_inverse multiplies its triangular inverses through MmulHelper::mmul (helpers/cpu/lup.cpp:698-699), "
           "which calls the linked BLAS sgemm / dgemm for FLOAT32 and DOUBLE (helpers/cpu/MmulHelper.cpp:486-496, "
           "563-571) and usualGemm for every other type; no central contraction order states that association: the "
           "linked BLAS's GEMM is a VENDOR-ordered contraction (ContractionUlpBounds.h ContractionOrder, ADR-0184 "
           "decision 5), which no lane reproduces bit for bit";
  if (c.op == LinalgOpKind::SVD && !kDescriptorArtifact)
    return "svd runs SVD<T>::evalData (helpers/cpu/svd.cpp:1029-1100): JacobiSVD sweeps up to the switch size "
           "(helpers/impl/jacobiSVD.cpp) and BiDiagonalUp with DivideAndConquer above it (svd.cpp:739), whose "
           "secular-equation root search (svd.cpp:514) and deflation are data-dependent iterations with data-dependent "
           "output order; no central program states that sequence";
  if (c.op == LinalgOpKind::EIG && !kDescriptorArtifact)
    return "eig runs EigenValsAndVecs / HessenbergAndSchur on host primary buffers (helpers/impl/EigenValsAndVecs.cpp); "
           "on non-descriptor artifacts native runs the op";
  if (c.op == LinalgOpKind::SQRTM && !kDescriptorArtifact)
    return "sqrtm runs Sqrtm / HessenbergAndSchur on host primary buffers (helpers/impl/Sqrtm.cpp); "
           "on non-descriptor artifacts native runs the op";
  if (c.op == LinalgOpKind::LSTSQ && !kDescriptorArtifact)
    return "lstsq multiplies through MmulHelper::matmul (helpers/cpu/lstsq.cpp:80 and :84 for the normal equations, "
           ":127 for Q^T b), which calls the linked BLAS sgemm / dgemm for FLOAT32 and DOUBLE and usualGemm for every "
           "other type; no central contraction order states that association: the linked BLAS's GEMM is a "
           "VENDOR-ordered contraction (ContractionUlpBounds.h ContractionOrder, ADR-0184 decision 5), which no lane "
           "reproduces bit for bit";
  if (c.op == LinalgOpKind::NONE) return "no LINALG op";
  const bool binary = c.op == LinalgOpKind::SOLVE || c.op == LinalgOpKind::LSTSQ;
  if (d.slot.inputs.size() < (binary ? 2u : 1u))
    return std::string(linalgOpKindName(c.op)) + " has no " + (binary ? "A/b operand pair" : "matrix operand");
  const size_t outputs = (c.op == LinalgOpKind::LU || c.op == LinalgOpKind::QR || c.op == LinalgOpKind::EIG)
                             ? 2u
                             : (c.op == LinalgOpKind::SVD ? (c.flags.computeUV ? 3u : 1u) : 1u);
  if (d.slot.outputs.size() < outputs)
    return std::string(linalgOpKindName(c.op)) + " has " + std::to_string(d.slot.outputs.size()) + " outputs, needs " +
           std::to_string(outputs);
  if (binary && c.nrhs <= 0) return "the solve's right-hand side has no columns";
  // A row index travels through the program's loops as a compute-type number (LinalgTemplates.h): exact below the
  // type's integer limit.
  const LongType exact = c.work == DataType::DOUBLE ? (static_cast<LongType>(1) << 53) : (static_cast<LongType>(1) << 24);
  if (c.m >= exact || c.n >= exact) return "the matrix order exceeds the work type's exact integer range";
  // The programs' outer loop (one pivot or column per ordinal) is unrolled when the program is emitted
  // (LinalgTemplates.h), so the emitted size and the lane compile time grow with the order. One central cap keeps
  // every streamed lane's emission bounded until a loop whose trip count is the outer ordinal exists (the RowGraph LOOP
  // building block, ADR-0184): a larger matrix runs native. The figure is a compile-size limit, not a numerics one;
  // tune it from measured NVRTC / PTX / Triton compile times at orders 32, 128 and 512.
  constexpr LongType kLinalgMaxEmittedOrder = 128;
  // SVD, EIG, and SQRTM emit O(1)-size ExprGraph loops (g.loop) independent of matrix order, so the unrolled-emission
  // cap does not apply to them.
  const bool loopedProgram =
      c.op == LinalgOpKind::SVD || c.op == LinalgOpKind::EIG || c.op == LinalgOpKind::SQRTM;
  const LongType order =
      c.op == LinalgOpKind::QR ? std::min(c.m, c.n) : (c.op == LinalgOpKind::SVD ? std::max(c.m, c.n) : c.n);
  if (!loopedProgram && order > kLinalgMaxEmittedOrder)
    return std::string(linalgOpKindName(c.op)) + " of order " + std::to_string(order) +
           " exceeds the emitted-order cap " + std::to_string(kLinalgMaxEmittedOrder) +
           ": the programs' outer loop is unrolled at emission (one copy per ordinal)";
  // Every term of the per-invocation scratch slice, bounded so that their sum cannot wrap.
  const LongType bound = std::numeric_limits<LongType>::max() / 8;
  LongType mm, nn, mn, mk;
  if (!checkedProduct({c.m, c.m}, mm) || !checkedProduct({c.n, c.n}, nn) || !checkedProduct({c.m, c.n}, mn) ||
      !checkedProduct({c.m, c.k}, mk) || mm > bound || nn > bound || mn > bound || mk > bound)
    return "linalg matrix geometry exceeds INT64";
  const LinalgGeometry s = linalgGeometryOf(d);
  LongType matrices, elements;
  if (!checkedProduct(s.batchShape, matrices) || matrices <= 0 || !checkedProduct({matrices, s.sliceElements()}, elements) ||
      !scratchFits(elements, c.work))
    return "linalg scratch geometry or byte size exceeds INT64";
  return "";
}

// ── DENSE_RECURRENCE ───────────────────────────────────────────────────────

DenseRecurrenceGeometry denseRecurrenceGeometryOf(const RowDispatch& d) {
  DenseRecurrenceGeometry s;
  const DenseRecurrenceContract& c = d.denseRecurrence;
  // The sizes the contract deliberately keeps out (see its own banner): the
  // slot's operands resolve them, x [.., input, time] / [time, .., input]
  // and Wx's hidden extent, the same way the native op reads them.
  const int x = dispatchInputOf(d, c.xSrc);
  const int wx = dispatchInputOf(d, c.wxSrc);
  if (x < 0 || wx < 0 || static_cast<size_t>(x) >= d.slot.inputs.size() ||
      static_cast<size_t>(wx) >= d.slot.inputs.size())
    return s;
  const auto& xShape = d.slot.inputs.at(static_cast<size_t>(x)).shape;
  const auto& wxShape = d.slot.inputs.at(static_cast<size_t>(wx)).shape;
  if (xShape.size() < 2 || wxShape.size() < 2 || c.program.numGates <= 0) return s;
  const bool sru = c.program.kind == DenseRecurrenceOpKind::SRU;
  // x's axes, in the order DenseRecurrenceTemplates.h's seq() addresses them: sru and NST are
  // [bS, inSize, time], NTS is [bS, time, inSize], TNS / T2NS are [time, bS, inSize].
  const size_t rank = xShape.size();
  size_t timeAxis = 0, batchAxis = rank - 2, inputAxis = rank - 1;
  if (sru || c.dataFormat == DenseRecurrenceDataFormat::NST) {
    batchAxis = 0;
    inputAxis = rank - 2;
    timeAxis = rank - 1;
  } else if (c.dataFormat == DenseRecurrenceDataFormat::NTS) {
    batchAxis = 0;
    timeAxis = rank - 2;
  }
  s.seqLen = xShape[timeAxis];
  s.batch = xShape[batchAxis];
  s.input = xShape[inputAxis];
  // Wx's gate axis folds numGates hidden blocks: lstmLayer / gru Wx is
  // [nIn, numGates*nOut], sru's is [numGates*inSize, inSize].
  s.hidden = (sru ? wxShape.front() : wxShape.back()) / c.program.numGates;
  s.x = x;
  s.mask = dispatchInputOf(d, c.maskSrc);
  s.wx = wx;
  s.wh = dispatchInputOf(d, c.whSrc);
  s.bias = dispatchInputOf(d, c.bSrc);
  s.bRc = dispatchInputOf(d, c.bRcSrc);
  s.wp = dispatchInputOf(d, c.wpSrc);
  s.hInit = dispatchInputOf(d, c.hISrc);
  s.cInit = dispatchInputOf(d, c.cISrc);
  s.seqLenMask = dispatchInputOf(d, c.seqLenMaskSrc);
  s.dataFormat = c.dataFormat;
  s.direction = c.direction;
  s.hSeq = dispatchOutputOf(d, c.outSlot);
  s.hLast = c.hasLastH ? dispatchOutputOf(d, c.lastHSlot) : -1;
  s.cLast = c.hasLastC ? dispatchOutputOf(d, c.lastCSlot) : -1;
  s.cSeq = c.hasCellOutput ? dispatchOutputOf(d, c.cellOutputSlot) : -1;
  return s;
}

std::string denseRecurrenceReason(const RowDispatch& d) {
  if (!d.denseRecurrence.supported()) return d.denseRecurrence.reason;
  // ADR-0159 item E: seqLen/maxTimeStep masking (LSTM_LAYER/GRU/ELMAN_RNN),
  // every lstmLayer dataFormat, and every lstmLayer directionMode are all
  // handled by emitDenseRecurrenceScalarProgram's own masking/dataFormat/
  // direction arms below (DenseRecurrenceTemplates.h) -- there is no
  // remaining combination this contract can produce that the translated
  // step loop declines.
  const DenseRecurrenceOpKind kind = d.denseRecurrence.program.kind;
  const DenseRecurrenceGeometry s = denseRecurrenceGeometryOf(d);
  const std::string shapeReason = denseRecurrenceShapeReason(d.denseRecurrence, s);
  if (!shapeReason.empty()) return shapeReason;
  if (kind == DenseRecurrenceOpKind::SRU) {
    const auto inputPresent = [&](int index) {
      return index >= 0 && static_cast<size_t>(index) < d.slot.inputs.size();
    };
    if (!inputPresent(s.x) || !inputPresent(s.wx) || !inputPresent(s.bias) || !inputPresent(s.cInit))
      return "sru requires x, weights, bias, and c0 inputs";
    const SlotOperand& xOperand = d.slot.inputs.at(static_cast<size_t>(s.x));
    const auto& xShape = xOperand.shape;
    const auto& weightsShape = d.slot.inputs.at(static_cast<size_t>(s.wx)).shape;
    const auto& biasShape = d.slot.inputs.at(static_cast<size_t>(s.bias)).shape;
    const auto& c0Shape = d.slot.inputs.at(static_cast<size_t>(s.cInit)).shape;
    if (xShape.size() != 3) return "sru x must have shape [batch, input, time]";
    if (s.input > std::numeric_limits<LongType>::max() / 3 || weightsShape.size() != 2 ||
        weightsShape[0] != 3 * s.input || weightsShape[1] != s.input)
      return "sru weights must have shape [3*input, input]";
    if (s.input > std::numeric_limits<LongType>::max() / 2 || biasShape.size() != 1 ||
        biasShape[0] != 2 * s.input)
      return "sru bias must have shape [2*input]";
    if (c0Shape.size() != 2 || c0Shape[0] != s.batch || c0Shape[1] != s.input)
      return "sru c0 must match [batch, input]";
    if (s.hSeq < 0 || s.cSeq < 0 || static_cast<size_t>(s.hSeq) >= d.slot.outputs.size() ||
        static_cast<size_t>(s.cSeq) >= d.slot.outputs.size())
      return "sru requires h and c sequence outputs";
    const SlotOperand& hOutput = d.slot.outputs.at(static_cast<size_t>(s.hSeq));
    const SlotOperand& cOutput = d.slot.outputs.at(static_cast<size_t>(s.cSeq));
    if (hOutput.shape != xShape || cOutput.shape != xShape) return "sru h and c outputs must match x shape";
    if (d.denseRecurrence.maskSrc >= 0 && !inputPresent(s.mask)) return "sru dropout mask is not a kernel input";
    // x, w, b, c0 and the mask are value inputs of any type; native computes in, and types both outputs as, the floating
    // join of their types (FLOAT32 when none is floating): sru.cpp's ValueInputStage and DECLARE_SHAPE_FN, one rule in
    // helpers::valueInputJoinType. The carried region widens each load from that operand's own storage, so any input
    // types are admitted; only outputs of another type than native's would disagree with it.
    std::vector<DataType> valueTypes = {xOperand.type, d.slot.inputs.at(static_cast<size_t>(s.wx)).type,
                                        d.slot.inputs.at(static_cast<size_t>(s.bias)).type,
                                        d.slot.inputs.at(static_cast<size_t>(s.cInit)).type};
    if (d.denseRecurrence.maskSrc >= 0) valueTypes.push_back(d.slot.inputs.at(static_cast<size_t>(s.mask)).type);
    const DataType joined = valueInputFloatingJoinType(valueTypes);
    if (hOutput.type != joined || cOutput.type != joined)
      return std::string("sru h and c outputs must be the value inputs' floating join ") + DataTypeUtils::asString(joined) +
             " (native's output type), got " + DataTypeUtils::asString(hOutput.type) + " and " +
             DataTypeUtils::asString(cOutput.type);
    if (d.denseRecurrence.maskSrc >= 0) {
      const auto& maskShape = d.slot.inputs.at(static_cast<size_t>(s.mask)).shape;
      if (maskShape.size() != 2 || maskShape[0] != s.batch || maskShape[1] != s.input)
        return "sru dropout mask must match [batch, input]";
    }
  }
  return "";
}

// ── EINSUM ─────────────────────────────────────────────────────────────────

EinsumPlan einsumPlan(const RowDispatch& d) {
  std::vector<std::vector<LongType>> shapes;
  for (const SlotOperand& operand : d.slot.inputs) shapes.push_back(operand.shape);
  std::vector<DataType> types;
  for (const SlotOperand& operand : d.slot.inputs) types.push_back(operand.type);
  return einsumPlanOf(d.einsum, shapes, types,
                      d.slot.outputs.empty() ? std::vector<LongType>{} : d.slot.outputs.front().shape,
                      d.slot.outputs.empty() ? DataType::UNKNOWN : d.slot.outputs.front().type);
}

std::string einsumFoldChunks(const EinsumStagePlan& part, const LaneTableTraits& traits, LongType& chunks) {
  chunks = 0;
  if (part.operands.size() != 1 || part.contracted.empty()) return "";
  if (traits.foldOrder == LaneFoldOrder::HOST_CHUNKS) {
    // helpers/impl/einsum.cpp's einsumSingleInput sums through
    // NDArray::reduceAlongDimension, which takes the whole-array scalar
    // reduction (execReduceSameScalar) exactly when every axis of the
    // diagonal-reduced operand is summed -- the stage keeps no output label.
    // That folds ThreadsHelper::numberOfThreads(min(64, env_maxThreads()),
    // length) contiguous partials merged left to right, the partition
    // nativeCpuReduceOrder resolves for a REDUCE. A partial-axis sum folds
    // each output's slice with one sequential accumulator: one serial fold.
    if (!part.outSub.empty()) return "";
    const int resolved =
        samediff::ThreadsHelper::numberOfThreads(nativeCpuReduceThreadCap(), static_cast<uint64_t>(part.contraction));
    if (resolved > 1) chunks = resolved;
    return "";
  }
  if (part.contraction > 1 && part.outElements() == 1)
    return "a whole-operand einsum sum folds in native's device reduce tree, not one serial fold";
  return "";
}

}  // namespace carried

// ── stage plans ────────────────────────────────────────────────────────────

KernelStages familyStages(FamilyTag<RowProgramKind::RECURRENT_SCAN>, const RowDispatch& d, const LaneTableTraits&) {
  const std::string why = carried::recurrentScanReason(d);
  if (!why.empty()) return rejectedStages(why);
  // One invocation per (batch, head, state COLUMN) -- matching this file's
  // own top-level doc ("Each runs one invocation per independent output
  // unit (a state column, ...)") and emitRecurrentScanProgram's own
  // decomposition of `invocation` into (b, h, col) via g.rem/g.div(.., c.c)
  // (ScanTemplates.h). Omitting `c` here undercounts the invocation space
  // by a factor of c.c: every column past col 0 of every (batch, head)
  // never gets an io.row() invocation at all, leaving its output at the
  // plan's pre-allocated default for every t. The T loop is the region's
  // own carried LOOP, never a stage.
  LongType rows;
  if (!checkedProduct({d.recurrentScan.batch, d.recurrentScan.heads, d.recurrentScan.c}, rows))
    return rejectedStages("recurrent scan invocation geometry exceeds INT64");
  return singleInvocationStage(d, rows, {});
}

KernelStages familyStages(FamilyTag<RowProgramKind::TRIANGULAR_SOLVE>, const RowDispatch& d, const LaneTableTraits&) {
  const std::string why = carried::triangularSolveReason(d);
  if (!why.empty()) return rejectedStages(why);
  // One invocation per (batch, column); the substitution loop stages the
  // column's solved rows in one scratch slot (LinearSolveTemplates.h).
  const TriangularSolveGeometry s = carried::triangularSolveGeometryOf(d);
  LongType rows, elements;
  std::vector<LongType> extents = s.batchShape;
  extents.push_back(s.columns);
  if (!checkedProduct(extents, rows) || !checkedProduct({rows, s.n}, elements) ||
      !scratchFits(elements, d.slot.outputs[0].type))
    return rejectedStages("triangular solve scratch geometry or byte size exceeds INT64");
  return singleInvocationStage(d, rows, {KernelScratch{elements, d.slot.outputs[0].type}});
}

KernelStages familyStages(FamilyTag<RowProgramKind::LINALG>, const RowDispatch& d, const LaneTableTraits&) {
  const std::string why = carried::linalgReason(d);
  if (!why.empty()) return rejectedStages(why);
  // One invocation per matrix of the batch (plus a column-parallel Stage 1 for rectangular SVD Q_R application).
  const LinalgGeometry s = carried::linalgGeometryOf(d);
  LongType rows, elements;
  if (!checkedProduct(s.batchShape, rows) || !checkedProduct({rows, s.sliceElements()}, elements) ||
      !scratchFits(elements, d.linalg.work))
    return rejectedStages("linalg scratch geometry or byte size exceeds INT64");
  if (s.svdParallelQApply()) {
    const LongType longCols = s.svdLongCols();
    LongType colInvocations;
    if (!checkedProduct({rows, longCols}, colInvocations))
      return rejectedStages("linalg svd column stage geometry exceeds INT64");
    KernelStages result;
    result.staged = true;
    result.scratch.push_back(KernelScratch{elements, d.linalg.work});
    result.stages.push_back(KernelStage{0, -1, rows, 0, {0}});
    result.stages.push_back(KernelStage{1, -1, colInvocations, 0, {0}});
    return result;
  }
  return singleInvocationStage(d, rows, {KernelScratch{elements, d.linalg.work}});
}

KernelStages familyStages(FamilyTag<RowProgramKind::DENSE_RECURRENCE>, const RowDispatch& d,
                           const LaneTableTraits& traits) {
  const std::string why = carried::denseRecurrenceReason(d);
  if (!why.empty()) return rejectedStages(why);
  const DenseRecurrenceGeometry s = carried::denseRecurrenceGeometryOf(d);
  // One invocation per batch row. The runtime-loop state rings and LSTM c
  // slot are stage-owned plan scratch (DenseRecurrenceTemplates.h); the
  // bounded schedule carries state as values and needs none.
  std::vector<KernelScratch> scratch;
  // A whole-space tensorized region carries its recurrent state and output
  // tensors in the functional LOOP tuple, never through emitter-host scratch.
  // Streamed regions retain the contract's physical scratch ring unchanged.
  if (s.runtimeLoop(d.denseRecurrence.program) && !traits.wholeSpace) {
    const ContractScratchRequest& request = d.denseRecurrence.program.scratchRequest;
    LongType elements;
    if (request.slotCount <= 0 || !checkedProduct({request.slotCount, s.batch, s.hidden}, elements) ||
        !scratchFits(elements, request.dtype))
      return rejectedStages("dense recurrence scratch geometry or byte size exceeds INT64");
    scratch.push_back(KernelScratch{elements, request.dtype});
  }
  return singleInvocationStage(d, s.batch, scratch);
}

KernelStages familyStages(FamilyTag<RowProgramKind::EINSUM>, const RowDispatch& d, const LaneTableTraits& traits) {
  const EinsumPlan plan = carried::einsumPlan(d);
  if (!plan.ok()) return rejectedStages(plan.reason);
  for (const EinsumStagePlan& part : plan.stages) {
    LongType chunks = 0;
    const std::string order = carried::einsumFoldChunks(part, traits, chunks);
    if (!order.empty()) return rejectedStages(order);
  }
  KernelStages result;
  result.staged = plan.stages.size() > 1;
  // Bind every intermediate this stage reads OR writes. Kernel arguments
  // are stage-local; the shared plan's scratch ordinals are not arguments.
  for (LongType elements : plan.scratchElements) {
    const DataType type = d.slot.outputs.front().type;
    if (!scratchFits(elements, type)) return rejectedStages("einsum scratch byte size exceeds INT64");
    result.scratch.push_back(KernelScratch{elements, type});
  }
  for (const EinsumStagePlan& part : plan.stages) {
    std::vector<int> scratch;
    for (const EinsumOperandView& operand : part.operands)
      if (operand.input < 0 && std::find(scratch.begin(), scratch.end(), operand.scratch) == scratch.end())
        scratch.push_back(operand.scratch);
    if (part.output < 0) scratch.push_back(part.scratch);
    if (part.outElements() < 0) return rejectedStages("einsum output geometry exceeds INT64");
    for (int ordinal : scratch)
      if (ordinal < 0 || static_cast<size_t>(ordinal) >= result.scratch.size())
        return rejectedStages("einsum stage names an undeclared intermediate");
    result.stages.push_back(
        KernelStage{static_cast<int>(result.stages.size()), -1, part.outElements(), 0, scratch});
  }
  return result;
}

// ── type bindings ──────────────────────────────────────────────────────────

void familyLaneTypes(FamilyTag<RowProgramKind::RECURRENT_SCAN>, const RowDispatch& d, const KernelStage& stage,
                     LaneTypes& types) {
  // The state tile computes in the program's compute type (HALF/BFLOAT16
  // promote to FLOAT32 under every RecurrentScanComputePolicy), stores in the
  // output type; the position arithmetic is the integral gate domain.
  if (stage.part <= 0 && d.row != nullptr) {
    types.compute = recurrentScanComputeType(recurrentScanProgramOf(*d.row), d.recurrentScan.outputType);
    types.storage = d.recurrentScan.outputType;
    types.scalars.clear();
  }
}

void familyLaneTypes(FamilyTag<RowProgramKind::TRIANGULAR_SOLVE>, const RowDispatch& d, const KernelStage& stage,
                     LaneTypes& types) {
  // The substitution computes in floatAccumulatorOf(storage) (HALF/BFLOAT16
  // widen to FLOAT32, matching helpers/cpu/triangular_solve.cpp's
  // AggregateType<T> accumulation; FLOAT32/DOUBLE are their own
  // accumulator). triangularSolveStepGraph carries the running sum and each
  // product at that compute type with no intermediate narrowing; only
  // triangularSolveDivideGraph's storageRound stores the final, divided
  // result back to the storage type. The row index arithmetic is INT64
  // position arithmetic.
  if (stage.part <= 0) {
    const DataType storage = d.slot.outputs.empty() ? types.compute : d.slot.outputs.front().type;
    types.compute = floatAccumulatorOf(storage, FloatAccumulatorPolicy::WIDEN_HALF_BF16);
    types.storage = storage;
    types.scalars.clear();
  }
}

void familyLaneTypes(FamilyTag<RowProgramKind::LINALG>, const RowDispatch& d, const KernelStage& stage,
                     LaneTypes& types) {
  // Every factorization computes in the contract's work type (FLOAT32 and DOUBLE as stored, HALF and BFLOAT16 widened
  // to FLOAT32) and rounds each operation's result to the storage type, the way native computes in T
  // (LinalgTemplates.h's arithmetic). The row index arithmetic is INT64 position arithmetic.
  (void)stage;
  if (d.linalg.work != DataType::UNKNOWN) {
    types.compute = d.linalg.work;
    types.storage = d.linalg.storage;
    types.scalars.clear();
  }
}

void familyLaneTypes(FamilyTag<RowProgramKind::DENSE_RECURRENCE>, const RowDispatch& d, const KernelStage& stage,
                     LaneTypes& types) {
  // The gate sums compute in the program's accumulator type (native's
  // AggregateType under ACCUMULATOR policy), state stores materialize the
  // output storage — except under native FP8 WIDEN_COMPUTE legalization, where
  // the entire recurrence runs in FLOAT32 storage and narrows to FP8 once at
  // the final output store (scatterOutput / fullOutput read operand.type).
  if (stage.part <= 0 && d.denseRecurrence.program.ok()) {
    const DataType outType = d.denseRecurrence.program.outputType;
    const bool fp8Widen = isFp8StorageType(outType) && slotFp8CallMode(d.slot) == kFp8ModeWidenCompute;
    types.compute = d.denseRecurrence.program.accumulatorType;
    types.storage = fp8Widen ? d.denseRecurrence.program.accumulatorType : outType;
    types.scalars.clear();
  }
}

void familyLaneTypes(FamilyTag<RowProgramKind::EINSUM>, const RowDispatch& d, const KernelStage& stage,
                     LaneTypes& types) {
  // A reduction stage folds in the output's own accumulator; a contraction
  // stage computes in the stage's GEMM compute type and stores the output.
  const EinsumPlan plan = carried::einsumPlan(d);
  if (!plan.ok() || stage.part < 0 || static_cast<size_t>(stage.part) >= plan.stages.size()) return;
  const EinsumStagePlan& part = plan.stages[static_cast<size_t>(stage.part)];
  types.compute = einsumAccumulatorType(part.outType);
  types.storage = part.outType;
  types.scalars.clear();
}

}  // namespace kernelspec
}  // namespace sd
