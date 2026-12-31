/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 * This program is made available under the Apache License, Version 2.0.
 ******************************************************************************/
#ifndef LIBND4J_KERNELSPEC_ROTATIONCONTRACT_H
#define LIBND4J_KERNELSPEC_ROTATIONCONTRACT_H
#include <array/DataTypeUtils.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/NativeFloatStorage.h>

#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {
// One equation for every rotary row. The layout supplies x, its paired x,
// cos, sin and a first/second-pair flag. Frequencies and native pair arithmetic
// run in the data's aggregate type (simdOps::AggregateType: DOUBLE for DOUBLE
// data, FLOAT32 for HALF / BFLOAT16 / FLOAT32) in fusedRoPE, fusedRoPEBackward
// and fusedRoPECached, CPU and CUDA alike; the sectioned M-RoPE kernels
// (fused_mrope) run in EXACT_DOUBLE_OR_FLOAT32 over the data and the position
// storage (DOUBLE for DOUBLE data or 32/64-bit integer positions, which float
// would round past 2^24). The programs below are stated
// once in FLOAT32; a dispatch restates them at its contract's computation
// type (rotationProgramIn, RotationContract::computationType).
// A rotation row with its own angle program: angle(position, pair) over
// SCALAR_PARAMs (base, scale[, rotaryDims]) -- the layout
// RotationContract::scalars binds. Every node is a contraction boundary.
inline KernelSpecBuilder makeRotationSpec(const char* name, RotaryArgSpec args, ExprGraph angle) {
  ExprGraph element;
  auto x = element.input(0), mate = element.input(1);
  auto c = element.input(2), s = element.input(3);
  if (args.backward) s = -s;
  element.setRoot(select(truthy(element.input(4)), x * c + mate * s, x * c - mate * s));
  for (size_t i = 0; i < element.nodes().size(); ++i)
    element.setNodePolicy(Expr(&element, static_cast<int32_t>(i)), DataType::FLOAT32, true);
  for (size_t i = 0; i < angle.nodes().size(); ++i)
    angle.setNodePolicy(Expr(&angle, static_cast<int32_t>(i)), DataType::FLOAT32, true);
  KernelSpecBuilder row(name);
  row.category(KernelCategory::ROPE).dtypes(KDT_FLOAT_TYPES)
      .inputs(args.sectioned ? args.positionInput + 3 : args.dataInput + 1)
      .rotaryArgs(args).rotationPrograms(std::move(element), std::move(angle));
  return row;
}

// fusedRoPE / fusedMRoPE's angle: position * (scale / base^(2 * pair / width)),
// helpers/rotary_embedding_math.h ropeInverseFrequency. A sectioned row differs
// only in the position it takes (sectionedRotationAssignmentProgram).
inline ExprGraph inverseFrequencyRotationAngle() {
  ExprGraph angle;
  auto exponent = angle.c(2.0) * angle.input(1) / angle.scalarParam(2);
  auto inverseFrequency = angle.scalarParam(1) / pow(angle.scalarParam(0), exponent);
  angle.setRoot(angle.input(0) * inverseFrequency);
  return angle;
}

// dual_rope's angle (helpers/{cpu,cuda}/dual_rope.*): position *
// (base^(-2 * pair / width) * scale), grouped as native groups it.
inline ExprGraph selectedFrequencyRotationAngle() {
  ExprGraph angle;
  auto exponent = angle.c(-2.0) * angle.input(1) / angle.scalarParam(2);
  auto theta = pow(angle.scalarParam(0), exponent) * angle.scalarParam(1);
  angle.setRoot(angle.input(0) * theta);
  return angle;
}

inline KernelSpecBuilder makeRotationSpec(const char* name, RotaryArgSpec args) {
  return makeRotationSpec(name, args, inverseFrequencyRotationAngle());
}

// `program` evaluated in `compute`: every node's primitive scope restated at
// that type's DOUBLE_OR_FLOAT32 accumulator, its contraction boundary kept.
// FLOAT32 is the type the rotation programs are stated at, so it returns them
// unchanged.
inline ExprGraph rotationProgramIn(ExprGraph program, DataType compute) {
  const DataType scope = doubleOrFloat32Accumulator(compute);
  for (size_t i = 0; i < program.nodes().size(); ++i)
    program.setNodePolicy(Expr(&program, static_cast<int32_t>(i)), scope, program.nodes()[i].noContraction);
  return program;
}

// cos (sine = false) or sin of one rotationAngle result through the sealed
// COS/SIN primitives (native sd_cos/sd_sin<Acc, Acc>), stated in FLOAT32.
inline ExprGraph rotationTrigProgram(bool sine) {
  ExprGraph trig;
  auto theta = trig.input(0);
  trig.setRoot(sine ? sin(theta) : cos(theta));
  for (size_t i = 0; i < trig.nodes().size(); ++i)
    trig.setNodePolicy(Expr(&trig, static_cast<int32_t>(i)), DataType::FLOAT32, true);
  return trig;
}

// Sectioned layout (fused_mrope, helpers/{cpu,cuda}/fused_mrope.*, HF
// transformers' M-RoPE): pair p of halfDims reads the position stream
// mropeStreamOfPair (helpers/rotary_embedding_math.h) assigns it, at the flat
// (batch, seq) index, and rotates by angle(position, p, D). The sections count
// pairs and sum to halfDims. Contiguous: p < T temporal, p < T + H height, else
// width. Interleaved: height when p % 3 == 1 and p < 3H, width when p % 3 == 2
// and p < 3W, else temporal.
struct RotationContract {
  std::string reason;
  const KernelSpec* row = nullptr;
  int dataInput = -1, positionInput = -1, cosineInput = -1, sineInput = -1;
  bool cached = false, interleaved = false;
  bool sectioned = false, sectionsInterleaved = false;
  LongType rotaryDims = 0, halfDims = 0, positionOffset = 0;
  LongType sectionT = 0, sectionH = 0, sectionW = 0;
  // The base and scale as the native kernel receives them: fusedRoPE takes float
  // ones, fusedMRoPE and dualRoPE the op's double tArgs; each kernel converts them
  // into its compute type.
  double frequencyBase = 10000.0;
  double frequencyScale = 1.0;
  // The type the angle, cos / sin and the pair rotation run in: the data's
  // aggregate type; for a sectioned row, EXACT_DOUBLE_OR_FLOAT32 over the data
  // and the positions (helpers/{cpu,cuda}/fused_mrope's MRopeAccT); for a
  // selected-frequency row, EXACT_DOUBLE_OR_FLOAT32 over the data and the
  // position storage, INT64 for the iArg offset (helpers/{cpu,cuda}/dual_rope).
  DataType computationType = DataType::FLOAT32;
  std::vector<double> scalars;  // base, scale[, rotaryDims] for rotationAngle
  bool supported() const { return reason.empty(); }
};

inline RotationContract describeRotationContract(
    const KernelSpec* row, const std::vector<std::vector<LongType>>& shapes,
    const std::vector<DataType>& types, const LongType* iArgs, int numIArgs,
    const double* tArgs, int numTArgs, const std::vector<LongType>& outputShape, DataType outputType) {
  RotationContract c;
  auto reject = [&](const std::string& why) { c.reason = why; return c; };
  if (!row || row->rotaryArgs.dataInput < 0 || row->rotationElement.empty() || row->rotationAngle.empty())
    return reject("row has no rotation program");
  c.row = row;
  c.dataInput = row->rotaryArgs.dataInput;
  if (shapes.size() != types.size() || c.dataInput >= static_cast<int>(shapes.size()))
    return reject("rotation data metadata is unavailable");
  const auto& dataShape = shapes[static_cast<size_t>(c.dataInput)];
  const auto type = types[static_cast<size_t>(c.dataInput)];
  if ((dataShape.size() != 3 && dataShape.size() != 4) || outputShape != dataShape)
    return reject("rotation requires a shape-preserving rank-3/rank-4 data tensor");
  if (!isNativeFloatStorage(type)) return reject("rotation data must have native floating storage");
  // Every rotation helper rotates in its computation type, rounds to the
  // data's type T and stages T densely before assigning it into the caller's
  // output (helpers/{cpu,cuda}/fused_llm_ops, fused_mrope, dual_rope), so an
  // output of another float type Z receives Z(T(rotated)): emitRotation states
  // that conversion after the T round (StagedFloatOutputSignature.h's contract).
  if (!isNativeFloatStorage(outputType)) return reject("rotation output must have native floating storage");
  if (row->rotaryArgs.sectioned) {
    const int position = row->rotaryArgs.positionInput;
    if (dataShape.size() != 4) return reject("sectioned rotation requires [batch, seq, heads, head] data");
    if (position < 0 || position + 3 > static_cast<int>(shapes.size()))
      return reject("sectioned rotation needs temporal, height and width position tensors");
    const auto& temporal = shapes[static_cast<size_t>(position)];
    if (temporal.size() != 2 || temporal[0] != dataShape[0] || temporal[1] != dataShape[1])
      return reject("sectioned rotation temporal positions must be [batch, seq] of the data");
    const auto positionType = types[static_cast<size_t>(position)];
    for (int k = 0; k < 3; ++k) {
      LongType length = 1;
      for (LongType dim : shapes[static_cast<size_t>(position + k)]) length *= dim;
      if (length != dataShape[0] * dataShape[1])
        return reject("sectioned rotation position tensors must each hold batch * seq elements");
      if (types[static_cast<size_t>(position + k)] != positionType)
        return reject("sectioned rotation position tensors must share one dtype");
    }
    if (!DataTypeUtils::isR(positionType) && !DataTypeUtils::isZ(positionType))
      return reject("sectioned rotation positions must have floating or integer storage");
    c.sectioned = true;
    c.positionInput = position;
    // MRopeAccT<T, P> = ExactDoubleOrFloat32AccT<T, P>: every storage the kernel reads.
    c.computationType = exactDoubleOrFloat32Accumulator({type, positionType});
    c.sectionT = iArgs && numIArgs > 0 ? iArgs[0] : 24;
    c.sectionH = iArgs && numIArgs > 1 ? iArgs[1] : 20;
    c.sectionW = iArgs && numIArgs > 2 ? iArgs[2] : 20;
    c.sectionsInterleaved = iArgs && numIArgs > 3 && iArgs[3] != 0;
    // The op's double tArg base (HF rope_theta), in both layouts.
    c.frequencyBase = tArgs && numTArgs > 0 ? tArgs[0] : 10000.0;
    c.frequencyScale = 1.0f;
    const LongType head = dataShape.back();
    if (head % 2 != 0) return reject("rotation width must be nonnegative and even");
    if (c.sectionT < 0 || c.sectionH < 0 || c.sectionW < 0)
      return reject("sectioned rotation sections must be nonnegative");
    c.halfDims = c.sectionT + c.sectionH + c.sectionW;
    c.rotaryDims = c.halfDims * 2;
    if (c.halfDims <= 0 || c.rotaryDims > head)
      return reject("sectioned rotation sections must sum to a positive value <= half the head width");
    c.scalars = {c.frequencyBase, c.frequencyScale, static_cast<double>(c.rotaryDims)};
    return c;
  }
  if (row->rotaryArgs.selectedFrequencies) {
    // dual_rope (generic/nn/dual_rope.cpp): iArg0 attentionType picks the
    // local (tArg0 base, tArg2 scale) or global (tArg1, tArg3) frequencies,
    // defaults 10000 / 1e6 / 1 / 1; iArg1 the static position offset.
    if (dataShape.size() != 4) return reject("selected-frequency rotation requires [batch, seq, heads, head] data");
    auto iarg = [&](int i) { return iArgs && numIArgs > i ? iArgs[i] : LongType{0}; };
    auto targ = [&](int i, double fallback) { return tArgs && numTArgs > i ? tArgs[i] : fallback; };
    const LongType selector = iarg(0);
    if (selector != 0 && selector != 1) return reject("the rotation frequency selector must be 0 or 1");
    c.interleaved = true;
    c.positionOffset = iarg(1);
    c.frequencyBase = selector == 0 ? targ(0, 10000.0) : targ(1, 1000000.0);
    c.frequencyScale = selector == 0 ? targ(2, 1.0) : targ(3, 1.0);
    c.rotaryDims = dataShape.back();
    // The position storage the native helper's accumulator reads: the iArg
    // offset is the op's 64-bit iArg (INT64); a position tensor is its own type.
    DataType positionType = DataType::INT64;
    const int position = row->rotaryArgs.positionInput;
    if (position >= 0 && position < static_cast<int>(shapes.size())) {
      // Native reads any one-element position in its own type and truncates it
      // to the 64-bit integer before adding s; a lane TAKEs a rank-0 position
      // and widens it into the computation type, which equals that only for
      // integer storage.
      if (!shapes[static_cast<size_t>(position)].empty())
        return reject("selected-frequency rotation reads a rank-0 position on a lane");
      positionType = types[static_cast<size_t>(position)];
      if (!DataTypeUtils::isZ(positionType))
        return reject("native truncates a floating position to an integer before the angle");
      c.positionInput = position;
    }
    // helpers/{cpu,cuda}/dual_rope run ExactDoubleOrFloat32AccT<T, P> over the
    // data and that position storage.
    c.computationType = exactDoubleOrFloat32Accumulator({type, positionType});
    if (c.rotaryDims % 2 != 0) return reject("rotation width must be nonnegative and even");
    c.halfDims = c.rotaryDims / 2;
    c.scalars = {c.frequencyBase, c.frequencyScale, static_cast<double>(c.rotaryDims)};
    return c;
  }
  // Native's Acc (simdOps::AggregateType<T>): double only for T = double.
  c.computationType = doubleOrFloat32Accumulator(type);
  auto iarg = [&](int i) { return iArgs && numIArgs > i ? iArgs[i] : LongType{0}; };
  c.interleaved = iarg(0) == 1;
  c.positionOffset = iarg(1);
  const LongType head = dataShape.back();
  c.rotaryDims = iarg(2) > 0 && iarg(2) < head ? iarg(2) : head;
  // fusedRoPE and fusedRoPEBackward take double base/scale and convert to AccT (double for DOUBLE, float otherwise).
  c.frequencyBase = tArgs && numTArgs > 0 ? tArgs[0] : 10000.0;
  c.frequencyScale = tArgs && numTArgs > 1 ? tArgs[1] : 1.0;
  const int tables = row->rotaryArgs.cachedInputsStart;
  c.cached = tables >= 0 && static_cast<int>(shapes.size()) >= tables + 2;
  if (c.cached) {
    c.cosineInput = tables; c.sineInput = tables + 1;
    const auto& table = shapes[static_cast<size_t>(tables)];
    const int r = static_cast<int>(table.size());
    if (r < 2 || r > 4 || shapes[static_cast<size_t>(tables + 1)] != table ||
        table[static_cast<size_t>(r == 2 ? 0 : 1)] < dataShape[1] || table.back() < head / 2 ||
        (r > 2 && table[0] < dataShape[0]) || (r == 4 && table[2] != 1))
      return reject("rotation cosine/sine table geometry is invalid");
    c.rotaryDims = head;
  } else {
    // Only a rank-0 position is read by the compiled rotation template; a rank-1 [B] (B > 1)
    // per-batch position vector declines to native kernels instead of silently falling back to iArg.
    const int position = row->rotaryArgs.positionInput;
    if (position >= 0 && position < static_cast<int>(shapes.size())) {
      const auto& posShape = shapes[static_cast<size_t>(position)];
      if (posShape.empty()) {
        c.positionInput = position;
      } else if (posShape.size() == 1 && posShape[0] > 1 && posShape[0] == dataShape[0]) {
        return reject("per-batch [B] position input is handled natively");
      }
    }
  }
  if (c.rotaryDims < 0 || c.rotaryDims % 2 != 0)
    return reject("rotation width must be nonnegative and even");
  c.halfDims = c.rotaryDims / 2;
  c.scalars = {c.frequencyBase, c.frequencyScale, static_cast<double>(c.rotaryDims)};
  return c;
}

// ALiBi (apply_alibi; helpers/relative_position_bias.h alibiSlopes and
// alibiBiasedValue): base = powf(2.0f, -8.0f / numHeads), the float slope
// (float)std::pow((double)base, h + 1), then double(score) + double(-slope) *
// |sq - sk|, evaluated in double, stored to T. The NEG node narrows the double power
// to that float slope once. INPUT(0) score, INPUT(1) head h, INPUT(2) |sq - sk|,
// SCALAR(0) numHeads.
inline ExprGraph positionBiasProgram() {
  ExprGraph g;
  size_t first = 0;
  auto scope = [&g, &first](DataType computeType) {
    for (size_t i = first; i < g.nodes().size(); ++i)
      g.setNodePolicy(Expr(&g, static_cast<int32_t>(i)), computeType, true);
    first = g.nodes().size();
  };
  auto base = pow(g.c(2.0), g.c(-8.0) / g.scalarParam(0));
  scope(DataType::FLOAT32);
  auto slope = pow(base, g.input(1) + g.c(1.0));
  scope(DataType::DOUBLE);
  auto negativeSlope = -slope;
  scope(DataType::FLOAT32);
  g.setRoot(g.input(0) + negativeSlope * g.input(2));
  scope(DataType::DOUBLE);
  return g;
}

// Native walks rows r = b * numHeads + h of the flat logical index, so row
// r = flat / (seq * kv) of the [batch, heads, seq, kv] scores takes head
// r % numHeads while r < batch * numHeads and is copied unchanged after it.
struct PositionBiasContract {
  std::string reason;
  const KernelSpec* row = nullptr;
  LongType heads = 0;           // numHeads: iArg0, else the heads extent
  std::vector<double> scalars;  // {numHeads} for positionBias
  bool supported() const { return reason.empty(); }
};

inline PositionBiasContract describePositionBiasContract(
    const KernelSpec* row, const std::vector<LongType>& shape, DataType type, const LongType* iArgs,
    int numIArgs, const std::vector<LongType>& outputShape, DataType outputType) {
  PositionBiasContract c;
  auto reject = [&](const std::string& why) { c.reason = why; return c; };
  if (!row || row->positionBias.empty()) return reject("row has no position-bias program");
  c.row = row;
  if (shape.size() != 4 || outputShape != shape)
    return reject("ALiBi requires shape-preserving [batch, heads, seq, kv] scores");
  if (type != HALF && type != BFLOAT16 && type != FLOAT32 && type != DOUBLE)
    return reject("ALiBi scores must have native floating storage");
  if (outputType != type) return reject("ALiBi output dtype differs from its scores");
  c.heads = iArgs && numIArgs > 0 ? iArgs[0] : shape[1];
  // A larger head count addresses rows past the scores' last element.
  if (c.heads < 0 || c.heads > shape[1]) return reject("the ALiBi head count must lie in [0, heads extent]");
  c.scalars = {static_cast<double>(c.heads)};
  return c;
}

// Sectioned M-RoPE's position stream for pair index p (0 .. halfDims - 1),
// shared by every lane instead of being re-derived per backend: the program form
// of helpers/rotary_embedding_math.h mropeStreamOfPair (HF transformers'
// mrope_section recomposition), which the two change together. The sections
// count pairs. Contiguous: p < T temporal, p < T + H height, else width.
// Interleaved: height when p % 3 == 1 and p < 3H, width when p % 3 == 2 and
// p < 3W, else temporal. INPUT(0) pair index p, INPUT(1) temporal position,
// INPUT(2) height position, INPUT(3) width position; the root is the selected
// position. The pair's angle is then the unsectioned one over the head width.
inline ExprGraph sectionedRotationAssignmentProgram(bool interleaved, LongType sectionT, LongType sectionH,
                                                     LongType sectionW) {
  ExprGraph g;
  const Expr p = g.input(0), posT = g.input(1), posH = g.input(2), posW = g.input(3);
  Expr position;
  if (interleaved) {
    const Expr lane = g.binary(ExprOp::FMOD, p, g.c(3.0));
    const Expr height = select(p < static_cast<double>(3 * sectionH), posH, posT);
    const Expr width = select(p < static_cast<double>(3 * sectionW), posW, posT);
    position = select(eq(lane, g.c(1.0)), height, select(eq(lane, g.c(2.0)), width, posT));
  } else {
    position = select(p < static_cast<double>(sectionT), posT,
                      select(p < static_cast<double>(sectionT + sectionH), posH, posW));
  }
  g.setRoot(position);
  for (size_t i = 0; i < g.nodes().size(); ++i)
    g.setNodePolicy(Expr(&g, static_cast<int32_t>(i)), DataType::FLOAT32, true);
  return g;
}
}  // namespace kernelspec
}  // namespace sd
#endif
