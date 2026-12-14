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

#include <graph/reference/KernelPrimitiveLaneProbe.h>

#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <config.h>
#include <execution/ErrorReference.h>
#include <execution/LaunchContext.h>
#include <graph/Context.h>
#include <graph/GraphBackend.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/dispatch/KernelLaneCoverageSlot.h>
#include <graph/dispatch/LaneSegmentAdmission.h>
#include <graph/NativeSlotRegion.h>
#include <graph/kernelspec/ArtifactIdentity.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/LaneEngineNames.h>
#include <graph/kernelspec/NativeTypePolicy.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/RuntimeScalar.h>
#include <graph/kernelspec/TransientElementwiseRow.h>
#include <graph/reference/ConversionEdgeValues.h>
#include <graph/reference/KernelPrimitiveConformance.h>
#include <graph/reference/ReferenceKernelLane.h>
#include <graph/reference/ReferenceLaneHarness.h>
#include <graph/reference/ReferenceSampleInstance.h>
#include <graph/reference/ReferenceValue.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

// Per-engine GraphBackend singletons. Every one of these headers is itself
// guarded (`#if HAVE_MLIR` / `#if HAVE_MLX` / ... / `#ifdef SD_TPU`), so
// including it unconditionally is always safe; calling the getInstance() it
// declares is NOT -- this TU is compiled by graph/reference/*.cpp's
// unconditional glob (MainBuildFlow.cmake) on every artifact, including
// Vulkan/CUDA-only builds that never compile graph/cpu|gpu|tpu/*.cpp at all,
// so every call site below is wrapped in the SAME guard
// NativeDynamicShapePlan_segments.cpp's own getGraphBackendCandidates() uses
// for that exact singleton, never a weaker or re-guessed one.
#include <graph/DspDeviceDispatch.h>
#if !defined(SD_VULKAN) && !defined(SD_CUDA)
#if HAVE_MLX
#include <graph/cpu/MlxGraphBackend.h>
#endif
#if HAVE_OPENVINO
#include <graph/cpu/OpenVinoGraphBackend.h>
#endif
#if HAVE_ONEDNN
#include <graph/cpu/OneDnnGraphBackend.h>
#endif
#if HAVE_ARMCOMPUTE
#include <graph/cpu/AclGraphBackend.h>
#endif
#if HAVE_NNAPI
#include <graph/cpu/NnapiGraphBackend.h>
#endif
#if HAVE_MLIR
#include <graph/cpu/MlirCpuGraphBackend.h>
#endif
#endif  // !SD_VULKAN && !SD_CUDA
#ifdef SD_TPU
#include <graph/tpu/TpuGraphBackend.h>
#endif
#ifdef HAVE_HEXAGON_MLIR
#include <graph/hexagon/HexagonGraphBackend.h>
#endif
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
#include <graph/vulkan/VulkanEagerExecutor.h>
#include <graph/vulkan/VulkanGraphBackend.h>
#endif

namespace sd {
namespace kernelspec {
namespace reference {

namespace {

// Every ordinary (non-leaf, non-control, non-CONVERT/BITCAST) ExprOp's own
// "cond input is boolean" exception is handled inside
// TransientElementwiseRow.cpp's own planPrimitiveShape; nothing here needs
// to know arity or category again -- this file only ever drives a row by
// pointer plus the row's own declared numInputs/signature.

// Resolves `engine`'s real GraphBackend singleton, or nullptr when this
// artifact never compiles that backend (the exact same per-macro guard
// NativeDynamicShapePlan_segments.cpp's getGraphBackendCandidates() uses).
// Never a second backend-selection table: engine names come from
// KernelExprEmitter.h's kEngineXxx constants, the same ones every backend's
// own kernelLaneEngine() returns.
GraphBackend* backendForEngine(const std::string& engine) {
  if (engine == kEngineTriton) return dspGetTritonBackend();
  if (engine == kEngineNvrtc) return dspGetNvrtcBackend();
  if (engine == kEnginePtx) return dspGetPtxBackend();
#if !defined(SD_VULKAN) && !defined(SD_CUDA)
#if HAVE_MLX
  if (engine == kEngineMlx) return &MlxGraphBackend::getInstance();
#endif
#if HAVE_OPENVINO
  if (engine == kEngineOpenVino) return &OpenVinoGraphBackend::getInstance();
#endif
#if HAVE_ONEDNN
  if (engine == kEngineOneDnnGraph) return &OneDnnGraphBackend::getInstance();
#endif
#if HAVE_ARMCOMPUTE
  if (engine == kEngineAcl) return &AclGraphBackend::getInstance();
#endif
#if HAVE_NNAPI
  if (engine == kEngineNnapi) return &NnapiGraphBackend::getInstance();
#endif
#if HAVE_MLIR
  if (engine == kEngineCpuMlir) return &MlirCpuGraphBackend::getInstance();
#endif
#endif  // !SD_VULKAN && !SD_CUDA
#ifdef SD_TPU
  if (engine == kEngineStableHlo) return &TpuGraphBackend::getInstance();
#endif
#ifdef HAVE_HEXAGON_MLIR
  if (engine == kEngineHexagon) return &HexagonGraphBackend::getInstance();
#endif
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
  if (engine == kEngineVulkan) return &VulkanGraphBackend::getInstance();
#endif
  return nullptr;
}

// The failure text a backend left on the default context's error reference
// beside a non-OK status (TritonCpuGraphBackend's failSegment names which
// step failed there; the status alone is "KERNEL_FAILURE (50)" for every
// one of them), taken off it: the failure is this cell's verdict, not an
// error a later native call should report.
std::string takeBackendError() {
  ErrorReference* error = LaunchContext::defaultContext()->errorReference();
  const char* text = error->errorMessage();
  const std::string message = text != nullptr ? text : "";
  error->setErrorCode(0);
  error->setErrorMessage("");
  return message.empty() ? std::string() : ":" + message;
}

// One element as a conversion cell's mismatch names it: an unsigned 64-bit
// value at its true magnitude, a float through its own double.
std::string elementText(NDArray& array, LongType index) {
  const DataType type = array.dataType();
  if (!refIsIntegralType(type)) {
    std::ostringstream text;
    text << array.e<double>(index);
    return text.str();
  }
  const LongType value = array.e<LongType>(index);
  return refIsUnsignedType(type) ? std::to_string(static_cast<uint64_t>(value)) : std::to_string(value);
}

// Runs `row` at `dtype` through `engine`'s REAL production path and diffs
// its raw output bits against evaluateOnReferenceLane on the identical
// sample. Never a simplified second path: the Vulkan branch calls the exact
// production entry ReferenceLibmAuthorityVulkan.cpp already uses; every
// other branch drives the engine's own GraphBackend singleton's real
// canResolveSegment/compileSegment/executeSegment over a one-slot
// graph::NativeSlot (buildReferenceSampleInstance), the same generalized
// shape ops/declarable/platform/mlir/mlirUtils.cpp's CPU-MLIR eager helper
// already uses in production.
//
// `conversionTarget` names a conversion cell's destination type (UNKNOWN for
// every other cell). Such a cell's sample opens with Tier 2c's curated edge
// values for the (dtype, conversionTarget) pair (ConversionEdgeValues.h) and
// keeps the ordinary structured fill behind them: a lane's conversion rests
// on what the lane assumes of its own convert and constant primitives, which
// holds or fails at the type edges. Its outputs compare element by element,
// two NaNs of the output type equal (a NaN's payload is not part of the
// conversion rule, and Tier 2c reads none either); a mismatch names the
// element, its input and both results.
// Per-input operand columns a primitive's cell opens with (element i of input
// k is columns[k][i]), ahead of the ordinary structured fill; empty for a
// primitive whose ordinary sample already decides it. FMA is the one so far:
// the correctly rounded divide and square root (KernelExprIeeeMlir.h,
// composeRoundedSqrt) decide their result from fma residuals, and a lane whose
// FMA rounds the product first returns the plain multiply-add, which the
// ordinary [-2, 2) sample cannot tell apart. Each triple's product needs more
// bits than the type holds and its exact residual is a normal power of two,
// while the separately rounded product cancels to 0:
//   (1+2^-h)^2 - (1+2^-(h-1))      =  2^-2h  (h = 13 / 27: the dropped bit is
//                                              below half an ulp, no tie)
//   (1+2^-h) * -(1+2^-h) + (1+2^-(h-1)) = -2^-2h (the same, sign-flipped)
//   FLOAT32 (1+2^-12)^2 - (1+2^-11) =  2^-24  (product a tie, to even)
//   DOUBLE  (1+2^-27)(1-2^-27) - 1  = -2^-54  (product a midpoint below 1)
std::vector<std::vector<double>> exprOperandEdges(ExprOp op, DataType dtype) {
  // SQRT_SEED: the values whose seed must be exact (+-0, +Inf, a negative's and NaN's NaN), 5 (GLSL.std.450 Sqrt
  // observed one ulp low on Vulkan, KernelExpr.h), and the two magnitudes composeRoundedSqrt scales into range.
  if (op == ExprOp::SQRT_SEED)
    return {{0.0, -0.0, std::numeric_limits<double>::infinity(), -1.0, std::numeric_limits<double>::quiet_NaN(), 5.0,
             2.0, std::ldexp(1.0, 100), std::ldexp(1.0, -100)}};
  if (op != ExprOp::FMA) return {};
  if (dtype != DataType::FLOAT32 && dtype != DataType::DOUBLE) return {};
  const int h = dtype == DataType::DOUBLE ? 27 : 13;
  const double a = 1.0 + std::ldexp(1.0, -h);
  const double c = 1.0 + std::ldexp(1.0, 1 - h);
  if (dtype == DataType::FLOAT32) {
    const double t = 1.0 + std::ldexp(1.0, -12);
    const double tc = 1.0 + std::ldexp(1.0, -11);
    return {{a, a, t}, {a, -a, t}, {-c, c, -tc}};
  }
  return {{a, a, a}, {a, -a, 1.0 - std::ldexp(1.0, -h)}, {-c, c, -1.0}};
}

// The contract ExprOp::SQRT_SEED owes (KernelExpr.h: the lane's own square root, no rounding promise), stated by the
// one composition that consumes it, composeRoundedSqrt (KernelExprMath.cpp): one Newton step
// s1 = s0 + (m - s0^2) / (2 s0) lands within one ulp of the rounded root when the seed's relative error e has
// e^2 / 2 <= 2^-p (the step's quadratic error at most half an ulp, its own rounding the other half), so
// |e| <= 2^-ceil(p/2): 2^-12 in binary32 -- where every narrower float computes -- and 2^-27 in binary64. The root
// of +-0 and +Inf is that value and of a negative or NaN a NaN; the composition keeps the seed's own result there,
// so the seed owes those exactly. `oracle` is the reference lanes' correctly rounded root, held to the bound in the
// output's own type: a result narrowed to a 16-bit float may also differ by that type's one rounding.
std::string sqrtSeedContractVerdict(NDArray& input, NDArray& lane, NDArray& oracle) {
  const DataType type = lane.dataType();
  int precision = 0;
  switch (type) {
    case DataType::DOUBLE: precision = 53; break;
    case DataType::FLOAT32: precision = 24; break;
    case DataType::HALF: precision = 11; break;
    case DataType::BFLOAT16: precision = 8; break;
    default:
      THROW_EXCEPTION(("KernelPrimitiveLaneProbe: the SQRT_SEED contract has no precision for " +
                       DataTypeUtils::asString(type)).c_str());
  }
  const int seedBits = type == DataType::DOUBLE ? 27 : 12;
  bool exact = true;
  for (LongType i = 0; i < lane.lengthOf(); ++i) {
    const double want = oracle.e<double>(i);
    const double got = lane.e<double>(i);
    bool holds = false;
    if (std::isnan(want)) {
      holds = std::isnan(got);
    } else if (want == 0.0 || std::isinf(want)) {
      holds = got == want && std::signbit(got) == std::signbit(want);
    } else {
      int exponent = 0;
      std::frexp(want, &exponent);
      const double bound =
          std::max(std::fabs(want) * std::ldexp(1.0, -seedBits), std::ldexp(1.0, exponent - precision));
      holds = std::fabs(got - want) <= bound;
    }
    if (!holds)
      return "MISMATCH:seed-contract:element" + std::to_string(i) + ":in=" + elementText(input, i) +
             ":got=" + elementText(lane, i) + ":want=" + elementText(oracle, i);
    if (std::memcmp(&got, &want, sizeof(double)) != 0) exact = false;
  }
  return exact ? "MATCH" : "MATCH:within-seed-contract";
}

// A coordinate-width cell's closed form (TransientElementwiseRow.h's CoordinateWidthCase), element `i` of the
// rank-1 sample: the coordinate is `i` and the extent the output's length, both in INT64 as native coordinate
// arithmetic holds them, and the input element is read at its true value. Never derived from either path under test.
int64_t coordinateWidthExpected(CoordinateWidthCase c, LongType i, LongType extent, int64_t threshold, int64_t x) {
  switch (c) {
    case CoordinateWidthCase::SELECT_LT_COORD: return i < threshold ? x : 0;
    case CoordinateWidthCase::ADD_COORD_LT: return i + x < threshold ? 1 : 0;
    case CoordinateWidthCase::EXTENT_GT: return extent > threshold ? x : 0;
  }
  THROW_EXCEPTION("coordinateWidthExpected: unknown case");
}

// The first element of `output` that differs from the closed form, as "<side>:element<i>:in=<x>:got=<v>:want=<w>";
// empty when every element holds it.
std::string coordinateWidthMismatch(const char* side, CoordinateWidthCase c, DataType storage, NDArray& input,
                                    NDArray& output) {
  const LongType extent = output.lengthOf();
  const int64_t threshold = coordinateWidthThreshold(storage);
  for (LongType i = 0; i < extent; ++i) {
    const int64_t x = input.e<LongType>(i);
    const int64_t want = coordinateWidthExpected(c, i, extent, threshold, x);
    const int64_t got = output.e<LongType>(i);
    if (got != want)
      return std::string(side) + ":element" + std::to_string(i) + ":in=" + std::to_string(x) +
             ":got=" + std::to_string(got) + ":want=" + std::to_string(want);
  }
  return std::string();
}

// The first element of `output` that differs from the derived-position closed form (TransientElementwiseRow.h's
// DerivedPositionCase): x where coordinate + kDerivedPositionOffset >= kDerivedPositionThreshold, computed in int64 as
// native holds the sum, else 0. Empty when every element holds it.
std::string derivedPositionMismatch(const char* side, NDArray& input, NDArray& output) {
  for (LongType i = 0; i < output.lengthOf(); ++i) {
    const int64_t x = input.e<LongType>(i);
    const int64_t want = static_cast<int64_t>(i) + kDerivedPositionOffset >= kDerivedPositionThreshold ? x : 0;
    const int64_t got = output.e<LongType>(i);
    if (got != want)
      return std::string(side) + ":element" + std::to_string(i) + ":in=" + std::to_string(x) +
             ":got=" + std::to_string(got) + ":want=" + std::to_string(want);
  }
  return std::string();
}

// The WIDTH_PLAN verdict for (case, storage): the typed plan the walk builds for the row's body under an INTEGRAL
// binding at `storage` -- planExprWalk then typeExprWalk, the sequence every lane's emission runs
// (KernelExprEmitter.h) -- holds every coordinate and extent at INT64, as native coordinate arithmetic does. Required:
// INT64, decided, at each OUTPUT_COORD / OUTPUT_EXTENT node and each non-boolean node over one (a SELECT over one of
// its arms, planExprWalk's position rule); INT64 for both operands of each comparison over one. No lane and no data:
// this is what states the 32-bit storages, whose coordinate wraps only past 2^31 / 2^32 elements.
std::string coordinateWidthPlanVerdict(CoordinateWidthCase c, DataType storage) {
  const KernelSpec* row = transientCoordinateWidthRow(c, storage);
  if (!row->hasBody) return "THREW:plan:the coordinate-width row has no body";
  const ExprGraph& body = row->body;
  ExprWalkPlan plan = planExprWalk(body);
  if (!plan.ok()) return "THREW:plan:" + plan.error;
  ExprTypeBinding binding;
  binding.compute = storage;
  binding.integerWidth = static_cast<int>(elementTypeInfo(storage).storageBits);
  typeExprWalk(body, plan, binding);
  if (!plan.ok()) return "THREW:typing:" + plan.error;

  const auto& nodes = body.nodes();
  std::vector<uint8_t> coordinate(nodes.size(), 0);
  const auto over = [&coordinate](int32_t child) { return child >= 0 && coordinate[static_cast<size_t>(child)] != 0; };
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (!plan.reachable[i]) continue;
    const ExprNode& node = nodes[i];
    const auto at = static_cast<int32_t>(i);
    const std::string where = "node" + std::to_string(i) + "(" + exprOpName(node.op) + ")";
    if (plan.booleanValue[i] != 0) {
      if (!exprOpIsComparison(node.op) || !(over(node.a) || over(node.b))) continue;
      for (int k = 0; k < 2; ++k) {
        const DataType read = plan.operandTypeOf(at, k);
        if (read != DataType::INT64)
          return "MISMATCH:plan:" + where + ":operand" + std::to_string(k) + " read as " +
                 DataTypeUtils::asString(read) + ", want INT64";
      }
      continue;
    }
    const bool leaf = node.op == ExprOp::OUTPUT_COORD || node.op == ExprOp::OUTPUT_EXTENT;
    const bool derived = node.op == ExprOp::SELECT ? over(node.b) || over(node.c)
                                                   : over(node.a) || over(node.b) || over(node.c);
    if (!leaf && !derived) continue;
    coordinate[i] = 1;
    const DataType held = plan.heldTypeOf(at);
    if (held != DataType::INT64 || !plan.heldIsDecided(at))
      return "MISMATCH:plan:" + where + ":held " + DataTypeUtils::asString(held) +
             (plan.heldIsDecided(at) ? "" : " (undecided)") + ", want INT64 decided";
  }
  return "MATCH";
}

// `widthCase` names a coordinate-width cell (nullptr for every other cell): the oracle and the lane are each held to
// the case's closed form (coordinateWidthMismatch), the oracle first, so a narrow oracle answers MISMATCH:oracle on
// every lane instead of agreeing with a lane that narrows the same way.
std::string probeOnEngine(const std::string& engine, const KernelSpec& row, DataType dtype,
                          DataType conversionTarget = DataType::UNKNOWN, ExprOp edgeOp = ExprOp::INPUT,
                          const CoordinateWidthCase* widthCase = nullptr, bool derivedPosition = false) {
  // Resolved before the profile lookup: a graph backend registers its device
  // profile when its singleton is first built (OpenVinoGraphBackend's
  // constructor), so a lane nothing has used yet in this process has no
  // profile until then, and every one of its cells read "no DeviceProfile
  // registered". The Vulkan artifact has no singleton here (nullptr); its
  // device context registers the profile.
  GraphBackend* backend = backendForEngine(engine);

  DeviceProfile device;
  const std::string profileReason = findDeviceProfile(engine, 0, device);
  if (!profileReason.empty()) {
    // No backend singleton in this artifact and no device registered for the
    // engine: an artifact export lane (hexagon on a host build registers its
    // tables for the census, registerArtifactExportLane, and compiles no
    // HexagonGraphBackend). Nothing can execute it here, which is the
    // availability answer, not a per-cell device defect.
    if (backend == nullptr) return "DECLINED:lane-not-available-on-this-host";
    return "DECLINED:no-device-profile:" + profileReason;
  }

  const bool conversionCell = conversionTarget != DataType::UNKNOWN;
  const bool integralSource = refIsIntegralType(dtype);
  std::vector<int64_t> integerEdges;
  std::vector<double> floatEdges;
  if (conversionCell) {
    if (integralSource) integerEdges = conversionCellIntegerEdges(dtype);
    else floatEdges = conversionCellFloatEdges(dtype, conversionTarget);
  }
  const LongType edgeCount = static_cast<LongType>(integerEdges.size() + floatEdges.size());
  const std::vector<std::vector<double>> operandEdges = exprOperandEdges(edgeOp, dtype);
  const LongType operandEdgeCount = operandEdges.empty() ? 0 : static_cast<LongType>(operandEdges[0].size());
  ProbeExtents extents = referenceProbeExtents();
  extents.uniformCols = std::max<LongType>(extents.uniformCols, std::max(edgeCount, operandEdgeCount));

  RowSampleInstance instance;
  buildReferenceSampleInstance(row, dtype, device, extents, instance);
  if (!instance.rejection.empty()) return "DECLINED:sample:" + instance.rejection;
  if (instance.outputs.empty() || instance.outputs[0] == nullptr) return "DECLINED:sample:no-output";
  if (edgeCount > 0) {
    NDArray* source = instance.inputs.empty() ? nullptr : instance.inputs[0];
    if (source == nullptr || source->lengthOf() < edgeCount) return "DECLINED:sample:edge-values-do-not-fit";
    for (LongType i = 0; i < edgeCount; ++i) {
      if (integralSource) source->p<int64_t>(i, integerEdges[static_cast<size_t>(i)]);
      else writeDoubleElement(source, i, floatEdges[static_cast<size_t>(i)]);
    }
  }
  if (operandEdgeCount > 0) {
    if (instance.inputs.size() < operandEdges.size()) return "DECLINED:sample:operand-edges-need-more-inputs";
    for (size_t k = 0; k < operandEdges.size(); ++k) {
      NDArray* operand = instance.inputs[k];
      if (operand == nullptr || operand->lengthOf() < operandEdgeCount)
        return "DECLINED:sample:operand-edges-do-not-fit";
      for (LongType i = 0; i < operandEdgeCount; ++i) writeDoubleElement(operand, i, operandEdges[k][static_cast<size_t>(i)]);
    }
  }

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
  if (engine == kEngineVulkan) {
    graph::Context ctx(1);
    for (size_t i = 0; i < instance.inputs.size(); ++i) ctx.setInputArray(static_cast<int>(i), instance.inputs[i]);
    for (size_t k = 0; k < instance.outputs.size(); ++k) ctx.setOutputArray(static_cast<int>(k), instance.outputs[k]);
    std::string error;
    // SOURCE_CONSTANT: a sample's value operands (axes, fill values) parameterize
    // the probed program the way an eager op's do, so they stay describable.
    const Status status = graph::VulkanEagerExecutor::executeResolvedRow(
        &row, ctx, &ctx.randomGenerator(), graph::GraphCompilationPolicy::standaloneEagerOp(),
        graph::SOURCE_CONSTANT, &error);
    if (status != Status::OK) return "THREW:" + (error.empty() ? std::string("vulkan execution failed") : error);
  } else
#endif
  {
    if (backend == nullptr) return "NOT_RUN:no-graphbackend-singleton-for-engine:" + engine;
    if (!backend->isAvailable()) return "DECLINED:lane-not-available-on-this-host";

    // The one-slot plan as a real plan presents it to admission. Admission
    // never reads the arrays: an external operand's shape comes from the
    // request's recorded shape infos (NativeDynamicShapePlan::
    // makeGraphBackendRequest) and an output's from the slot's cached output
    // shapes, which the shape pre-pass fills before any slot is admitted. A
    // bare request over a bare slot declined every cell that reads an input
    // ("input 0 (source -1) has no recorded shape"). No values are recorded: a
    // keyed operand is then pending at admission and the compile-time
    // description, built from the arrays below, decides (describeSlot).
    std::vector<const LongType*> inputShapeInfos;
    inputShapeInfos.reserve(instance.inputs.size());
    for (NDArray* input : instance.inputs) inputShapeInfos.push_back(input != nullptr ? input->shapeInfo() : nullptr);
    instance.slot.shapeCache.cachedOutputShapes.clear();
    for (NDArray* output : instance.outputs)
      instance.slot.shapeCache.cachedOutputShapes.push_back(output != nullptr ? output->shapeInfo() : nullptr);
    graph::GraphBackendRequest request{graph::GraphExecutionMode::GEM_AUTO};
    request.externalInputShapeInfos = inputShapeInfos.empty() ? nullptr : inputShapeInfos.data();
    request.numExternalInputShapeInfos = static_cast<int>(inputShapeInfos.size());
    request.totalSlots = 1;
    // The probe names the one backend that runs this slot: a pinned segment,
    // stated the way every production pin states it (NativeDynamicShapePlan's
    // pinnedSlotRequest, RoutingPolicySegmentHelpers' pinnedRequest). Without
    // capabilityOnly the profitability floor answers instead of the lane: a
    // host lane declined every one-member probe with "ADR-0142: a host lane
    // needs at least two members unless explicitly selected", so cpu_mlir, mlx
    // and the host Triton lane verified no plain cell at all.
    request.capabilityOnly = true;
    request.explicitSegmentOverride = true;
    request.requestedOutputSlotIndices = instance.slot.wiring.outputSlotIndices;
    request.numRequestedOutputs = instance.slot.wiring.numOutputs;
    if (!backend->canResolveSegment(request, &instance.slot, 0, 0)) {
      const std::string why = backend->segmentRejection(request, &instance.slot, 0, 0);
      return "DECLINED:" + (why.empty() ? std::string("lane declines this row/dtype") : why);
    }

    graph::GraphSegment seg;
    seg.def.startSlot = 0;
    seg.def.endSlot = 0;
    bool compiled = false;
    try {
      // Compiled on the SAME request that admitted the slot, as production lowering compiles
      // (GraphBackendResolver's compileSegment(request, ...)): the pin it states is what lifts a
      // lane's own default compile scope (Triton's TritonCompileScope floor and shape-control
      // demotion, TritonSegmentPlanner.cpp dispatchAndAdmitSlots) for admission and compile alike.
      // The request-free overload builds an unpinned request, so the cell admitted above came back
      // native-handled and was reported declined.
      compiled = backend->compileSegment(request, seg, &instance.slot, instance.inputs.data(),
                                         static_cast<int>(instance.inputs.size()), instance.outputs.data(),
                                         static_cast<int>(instance.outputs.size()), 0, 1,
                                         instance.slot.wiring.outputSlotIndices, instance.slot.wiring.numOutputs);
    } catch (std::exception& e) {
      return "THREW:compile:" + std::string(e.what());
    }
    if (!compiled) {
      const std::string why = backend->segmentRejection(request, &instance.slot, 0, 0);
      return "DECLINED:" + (why.empty() ? std::string("compileSegment declined after admission") : why);
    }
    // A lane that leaves the slot to native execution still compiles the segment, with that slot as
    // a native step (CompilationAuditEntry: isNativeHandled, not compiled). The probe's one transient
    // slot has no native op behind it, so the lane has nothing of its own to execute: it did not
    // take the cell. Measured: host Triton's REDUCE_POSITION cells, where executeSegment then failed
    // closed for want of a native slot executor.
    for (const graph::CompilationAuditEntry& entry : backend->getLastCompilationAudit())
      if (entry.slotIndex == 0 && entry.isNativeHandled && !entry.wasCompiled)
        return "DECLINED:" +
               (entry.reason.empty() ? std::string("the lane leaves this slot to native execution") : entry.reason);

    try {
      const Status status = backend->executeSegment(seg, &instance.slot, instance.inputs.data(),
                                                     static_cast<int>(instance.inputs.size()), instance.outputs.data(),
                                                     static_cast<int>(instance.outputs.size()), nullptr);
      if (status != Status::OK)
        return "THREW:execute:status=" + std::to_string(static_cast<int>(status)) + takeBackendError();
    } catch (std::exception& e) {
      return "THREW:execute:" + std::string(e.what());
    }
  }

  // Reference oracle, on the SAME inputs, into FRESH outputs (the real lane
  // above already wrote instance.outputs with its own answer): one per real
  // output, so a multi-output row (a ROWGRAPH composition) compares every one.
  struct OracleOutputs {
    std::vector<NDArray*> arrays;
    ~OracleOutputs() {
      for (NDArray* array : arrays) delete array;
    }
  } oracle;
  for (NDArray* output : instance.outputs) {
    if (output == nullptr) return "DECLINED:sample:no-output";
    oracle.arrays.push_back(new NDArray(*output));
  }
  NDArray& oracleOutput = *oracle.arrays[0];
  RowDispatch dispatch = dispatchSlot(instance.descriptor);
  const std::string oracleError = evaluateOnReferenceLane(dispatch, instance.inputs, oracle.arrays);
  // The oracle having no program to run (NO_PROGRAM) or no statement for it (REFERENCE_DECLINES)
  // is a skip. Any other oracle error -- a typed contract violation (the central program handed
  // the reference lane a value of a type its token does not take), its two modes disagreeing -- is
  // a defect of the program under test or of the oracle, never a reason to skip the cell.
  if (!oracleError.empty()) {
    const bool declines = oracleError.compare(0, 18, "REFERENCE_DECLINES") == 0 || oracleError == "NO_PROGRAM";
    return (declines ? "DECLINED:reference-oracle:" : "THREW:reference-oracle:") + oracleError;
  }

  for (NDArray* output : instance.outputs) output->syncToHost();
  for (NDArray* output : oracle.arrays) output->syncToHost();
  if (widthCase != nullptr) {
    if (instance.inputs.empty() || instance.inputs[0] == nullptr) return "DECLINED:sample:no-input";
    instance.inputs[0]->syncToHost();
    const std::string oracleWrong = coordinateWidthMismatch("oracle", *widthCase, dtype, *instance.inputs[0], oracleOutput);
    if (!oracleWrong.empty()) return "MISMATCH:" + oracleWrong;
    const std::string laneWrong =
        coordinateWidthMismatch("lane", *widthCase, dtype, *instance.inputs[0], *instance.outputs[0]);
    if (!laneWrong.empty()) return "MISMATCH:" + laneWrong;
  }
  // A derived-position cell: the oracle, then the lane, held to the closed form (derivedPositionMismatch).
  if (derivedPosition) {
    if (instance.inputs.empty() || instance.inputs[0] == nullptr) return "DECLINED:sample:no-input";
    instance.inputs[0]->syncToHost();
    const std::string oracleWrong = derivedPositionMismatch("oracle", *instance.inputs[0], oracleOutput);
    if (!oracleWrong.empty()) return "MISMATCH:" + oracleWrong;
    const std::string laneWrong = derivedPositionMismatch("lane", *instance.inputs[0], *instance.outputs[0]);
    if (!laneWrong.empty()) return "MISMATCH:" + laneWrong;
  }
  const LongType length = instance.outputs[0]->lengthOf();
  const size_t elementSize = DataTypeUtils::sizeOfElement(instance.outputs[0]->dataType());
  const size_t totalBytes = static_cast<size_t>(length) * elementSize;
  const void* actual = instance.outputs[0]->bufferAsT<int8_t>();
  const void* expected = oracleOutput.bufferAsT<int8_t>();
  if (conversionCell) {
    const bool floatOutput = !refIsIntegralType(instance.outputs[0]->dataType());
    for (LongType i = 0; i < length; ++i) {
      const size_t at = static_cast<size_t>(i) * elementSize;
      if (std::memcmp(static_cast<const int8_t*>(actual) + at, static_cast<const int8_t*>(expected) + at,
                      elementSize) == 0)
        continue;
      if (floatOutput && std::isnan(instance.outputs[0]->e<double>(i)) && std::isnan(oracleOutput.e<double>(i)))
        continue;
      return "MISMATCH:element" + std::to_string(i) + ":in=" + elementText(*instance.inputs[0], i) +
             ":got=" + elementText(*instance.outputs[0], i) + ":want=" + elementText(oracleOutput, i);
    }
    return "MATCH";
  }
  if (edgeOp == ExprOp::SQRT_SEED) return sqrtSeedContractVerdict(*instance.inputs[0], *instance.outputs[0], oracleOutput);
  if (totalBytes > 0 && std::memcmp(actual, expected, totalBytes) != 0) {
    for (size_t i = 0; i < totalBytes; ++i) {
      if (static_cast<const int8_t*>(actual)[i] != static_cast<const int8_t*>(expected)[i])
        return "MISMATCH:byte" + std::to_string(i);
    }
  }
  // Every further real output, bit for bit (a ROWGRAPH composition with several outputs).
  for (size_t k = 1; k < instance.outputs.size(); ++k) {
    NDArray* lane = instance.outputs[k];
    NDArray* want = oracle.arrays[k];
    const size_t bytes = static_cast<size_t>(lane->lengthOf()) * DataTypeUtils::sizeOfElement(lane->dataType());
    const int8_t* got = lane->bufferAsT<int8_t>();
    const int8_t* ref = want->bufferAsT<int8_t>();
    if (bytes == 0 || std::memcmp(got, ref, bytes) == 0) continue;
    for (size_t i = 0; i < bytes; ++i) {
      if (got[i] != ref[i]) return "MISMATCH:output" + std::to_string(k) + ":byte" + std::to_string(i);
    }
  }
  return "MATCH";
}

// ── TensorOp closure ablation ───────────────────────────────────────────────
// Proves, at the point a TransientElementwiseRow.cpp TensorOp row is minted
// (buildProbeResultsLocked's TENSOR loop below), that the row's own REAL
// admission path requests the exact token it was built to isolate. Ports
// /tmp/primitive-closure-tensor.md's single-token-ablation-against-a-
// recording-table mechanism (KernelPrimitiveConformance.cpp's Tier 6
// computeRowTensorClosure, read in full before writing this) into this file
// instead of calling it there: that file's helpers are anonymous-namespace
// (not reusable from here), and this file is the one actually constructing
// TensorOp rows, so the assertion belongs beside the construction it guards.
//
// Mechanism recap (see primitive-closure-tensor.md for the full derivation):
// build a TensorLaneTable<Lane> that EMITs every TensorOp (so admitDispatch's
// walk of the row's real program never fails for lack of a token it does not
// use), run admission once as a baseline, then once more per TensorOp with
// ONLY that op REJECTed; a token is in the row's closure iff ablating it
// alone flips a baseline PASS to a FAIL. A second sweep forces REDUCE/CONTRACT
// to EXPAND (every other token still EMIT) to reach the streamed/EXPANDed
// admission path those two tokens alone may take via an invocation order
// (TensorLaneTable::expand's own contract). A third sweep forces every
// seal()-structural EXPAND instead -- READ/OFFSET/BELOW, derived from
// tensorOpExpandsStructurally()/structuralPrimitives(), never a hand-written
// list -- so ablating one of their own structural prerequisites (PERMUTE,
// PREFIX, RESHAPE, BROADCAST, IOTA, FILL) cascades to rejecting the token
// that structurally needs it, the same way a lane actually missing that
// primitive could not seal() the EXPAND either. All three sweeps run against
// EVERY reference lane presentation this harness knows (RefWholeLane AND
// RefStreamedLane, ReferenceKernelLane.h) rather than one fixed lane, because
// some admission paths (e.g. ScanStageHooks.h's RowProgramKind::SCAN) decline
// outright on a whole-space lane before ever naming the token they need, and
// are only reachable through the OTHER presentation; a token is witnessed
// when ANY one (lane, sweep) combination's ablation proves it. The union of
// every (lane, sweep) combination's ablation results is the row's full
// closure.
template <typename Lane>
std::vector<typename Lane::Value> unreachableTensorProbeStatement(Lane&, const TensorTokenArgs<typename Lane::Value>&) {
  THROW_EXCEPTION("KernelPrimitiveLaneProbe: a TensorOp statement ran during admission-only recording");
}

// Whether `op` can still EXPAND in this sweep once `ablated` is removed:
// false for `ablated` itself (ordinary per-op ablation, handled by the plain
// ablate() branch below), and false for any token whose own
// TensorLaneTable::structuralPrimitives() includes `ablated` -- a lane
// missing that primitive genuinely cannot seal() this EXPAND either (the
// same fact TensorLaneTable::seal()'s own structural check enforces for
// every real lane table), so the dependent token must cascade to REJECT
// instead of claiming an EXPAND it could not actually have. Derived from
// structuralPrimitives() alone, never a hand-written per-op list.
template <typename Lane>
bool structuralExpandSurvivesAblation(TensorOp op, bool hasAblated, TensorOp ablated) {
  if (!hasAblated) return true;
  if (op == ablated) return false;
  for (TensorOp primitive : TensorLaneTable<Lane>::structuralPrimitives(op))
    if (primitive == ablated) return false;
  return true;
}

// The synthetic closure-ablation probe table for one (lane, sweep,
// ablation) combination. `expandReduceContract` mirrors REDUCE/CONTRACT's
// own EXPAND route (ContractOrder/ReduceOrder folding, never seal()-
// structural). `expandStructural` mirrors every token
// tensorOpExpandsStructurally() reports (READ/OFFSET/BELOW) EXPANDing from
// its own structural primitives instead -- the route a whole-tensor lane's
// REAL table uses for them (ReferenceKernelLane.cpp's RefWholeLane::table()
// itself calls .expand(READ/OFFSET/BELOW)), never exercised by a probe table
// that always EMITs them. Whenever BELOW ends up EXPANDed here, CHUNK is
// forced to REJECT alongside it, mirroring seal()'s own "BELOW expands from
// a constant IOTA, so it must reject CHUNK (a streamed fold)" rule.
template <typename Lane>
TensorLaneTable<Lane> buildTensorClosureProbeTable(bool expandReduceContract, bool expandStructural,
                                                    bool hasAblated, TensorOp ablated) {
  const bool belowExpands =
      expandStructural && structuralExpandSurvivesAblation<Lane>(TensorOp::BELOW, hasAblated, ablated);
  TensorLaneTable<Lane> table;
  for (int i = 0; i < kTensorOpCount; ++i) {
    const TensorOp op = static_cast<TensorOp>(i);
    if (hasAblated && op == ablated) {
      table.ablate(op, "PRIMITIVE_TRANSIENT_PROBE tensor-closure ablation probe");
      continue;
    }
    if (op == TensorOp::CHUNK && belowExpands) {
      table.ablate(op, "PRIMITIVE_TRANSIENT_PROBE: an expanded BELOW rejects the streamed CHUNK fold");
      continue;
    }
    if (expandReduceContract && (op == TensorOp::REDUCE || op == TensorOp::CONTRACT)) {
      table.expand(op);
      continue;
    }
    if (expandStructural && tensorOpExpandsStructurally(op)) {
      if (structuralExpandSurvivesAblation<Lane>(op, hasAblated, ablated)) {
        table.expand(op);
      } else {
        table.ablate(op, "PRIMITIVE_TRANSIENT_PROBE: a structural prerequisite of this EXPAND was ablated");
      }
      continue;
    }
    table.emit(op, unreachableTensorProbeStatement<Lane>);
  }
  // Registration data on the lane's own table that admission reads (KernelLane::derivedTraits): a lane whose
  // whole-space NORM lowerings are implemented admits the windowed and row-statistics families through WINDOW /
  // TREE_FOLD / GATHER_ROW / CLASS_POSITION, so a probe table without the declaration declines every such row before
  // it names one of them.
  if (Lane::table().tensors.isWholeSpaceNormReady()) table.wholeSpaceNormReady();
  // The probe mirrors its lane's run-time LOOP rounds as well (ADR-0194, LANE_RUNTIME_LOOP_ROUNDS): a lane that lowers
  // them admits a row whose LOOPs run a count read at run time.
  if (Lane::table().tensors.lowersRuntimeLoopRounds()) table.runtimeLoopRounds();
  // ... and its bits TAKE (admitTakeBits): a lane that takes storage bits itself admits a TAKE of them.
  if (Lane::table().tensors.takesStorageBits()) table.storageBitsTake();
  table.seal("PRIMITIVE_TRANSIENT_PROBE_TENSOR_CLOSURE_PROBE");
  return table;
}

// `dispatch`'s admission answer against the probe table above, on a fresh
// default-constructed `Lane` -- the same "default-constructed Lane"
// admission runs on in production (RowDispatchTemplates.h's erasedAdmit),
// reusing `Lane`'s own real, already-registered ExprLaneTable/traits (this
// probe only ever varies the TensorLaneTable half). `Lane` is RefWholeLane
// or RefStreamedLane (ReferenceKernelLane.h): the two reference lane
// presentations every real production lane answers one or the other way,
// per ADR-0141.
template <typename Lane>
std::string admitAgainstTensorClosureProbe(const RowDispatch& dispatch, bool expandReduceContract,
                                           bool expandStructural, bool hasAblated, TensorOp ablated) {
  const TensorLaneTable<Lane> tensors =
      buildTensorClosureProbeTable<Lane>(expandReduceContract, expandStructural, hasAblated, ablated);
  const KernelLane<Lane> tables(Lane::table().exprs, tensors, Lane::table().traits);
  const AdmissionLaneTraitsScope traitsScope(tables.traits);
  Lane lane{};
  return admitDispatch(lane, tables, dispatch).text();
}

// One (lane, sweep) ablation pass into `closure`: a baseline PASS that flips
// to FAIL when `op` alone is ablated marks `op` as real closure. Leaves
// `closure` untouched (and reports why, in `declinedReason`) when even this
// sweep's own baseline (no ablation) declines.
template <typename Lane>
void sweepTensorClosure(const RowDispatch& dispatch, bool expandReduceContract, bool expandStructural,
                        std::set<TensorOp>& closure, std::string& declinedReason) {
  declinedReason =
      admitAgainstTensorClosureProbe<Lane>(dispatch, expandReduceContract, expandStructural, false, TensorOp::WIDEN);
  if (!declinedReason.empty()) return;
  for (int i = 0; i < kTensorOpCount; ++i) {
    const TensorOp op = static_cast<TensorOp>(i);
    if (!admitAgainstTensorClosureProbe<Lane>(dispatch, expandReduceContract, expandStructural, true, op).empty())
      closure.insert(op);
  }
}

// Every sweep this harness knows, run against one lane presentation: the
// plain EMIT baseline, REDUCE/CONTRACT EXPANDed, and READ/OFFSET/BELOW
// structurally EXPANDed. Appends one entry to `declinedBaselines` per sweep
// whose own baseline declined (never silently dropped), so
// computeTensorClosure below can tell "every sweep declined" from "nothing
// needed ablating".
template <typename Lane>
void collectLaneClosure(const RowDispatch& dispatch, std::set<TensorOp>& closure,
                        std::vector<std::string>& declinedBaselines) {
  static const std::pair<bool, bool> kSweeps[] = {
      {false, false},  // plain EMIT baseline
      {true, false},   // REDUCE/CONTRACT EXPANDed
      {false, true},   // READ/OFFSET/BELOW structurally EXPANDed
  };
  for (const auto& sweep : kSweeps) {
    std::string declinedReason;
    sweepTensorClosure<Lane>(dispatch, sweep.first, sweep.second, closure, declinedReason);
    if (!declinedReason.empty())
      declinedBaselines.push_back(std::string(Lane::table().tensors.laneName()) + ": " + declinedReason);
  }
}

// The union of every reference lane presentation's (RefWholeLane AND
// RefStreamedLane, ReferenceKernelLane.h) own ablation closure, each run
// through every sweep collectLaneClosure knows: a token is in the
// dispatch's closure iff ANY one lane presentation's ANY one sweep proves
// it -- "a token is witnessed when any real presentation's admission
// requires it". `underivedReason` is set (and the returned set should not
// be trusted) only when EVERY (lane, sweep) combination's own baseline
// declines -- a dispatch admitted by at least one of them always has a
// derivable (possibly empty) closure.
std::set<TensorOp> computeTensorClosure(const RowDispatch& dispatch, std::string& underivedReason) {
  std::set<TensorOp> closure;
  std::vector<std::string> declinedBaselines;
  size_t attempted = 0;
  collectLaneClosure<RefWholeLane>(dispatch, closure, declinedBaselines);
  attempted += 3;
  collectLaneClosure<RefStreamedLane>(dispatch, closure, declinedBaselines);
  attempted += 3;
  if (declinedBaselines.size() == attempted) {
    underivedReason = "admission declined on every reference lane presentation and sweep: ";
    for (size_t i = 0; i < declinedBaselines.size(); ++i) {
      if (i > 0) underivedReason += "; ";
      underivedReason += declinedBaselines[i];
    }
  }
  return closure;
}

// The row's own first admitted DataType (kernelDTypeBitNames()'s fixed
// order) -- TensorOp admission legality never depends on which admitted
// dtype describeRowSample happens to pick (requireTokens/legality read table
// data and the row's own static program shape, never the sample's element
// type), so one representative dtype is the complete answer.
DataType representativeTensorProbeDtype(const KernelSpec& row) {
  const uint32_t admitted = effectiveKernelSpecDtypes(&row);
  for (const auto& bit : kernelDTypeBitNames()) {
    if ((admitted & bit.first) == 0) continue;
    const DataType type = kernelDTypeBitToDataType(bit.first);
    if (type != DataType::UNKNOWN) return type;
  }
  return DataType::UNKNOWN;
}

// Whether emittedPrimitivesText()'s "expr=[...] tensor=[A,B~expanded,...]" names the TensorOp `name` (emitted by the
// lane's own statement, through an expansion, or both).
bool emittedTensorOpNamed(const std::string& emitted, const std::string& name) {
  const size_t open = emitted.find("tensor=[");
  if (open == std::string::npos) return false;
  const size_t begin = open + 8;
  const size_t close = emitted.find(']', begin);
  const std::string list = emitted.substr(begin, close == std::string::npos ? std::string::npos : close - begin);
  size_t at = 0;
  while (at <= list.size()) {
    const size_t comma = list.find(',', at);
    std::string entry = list.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
    const size_t mark = entry.find('~');
    if (mark != std::string::npos) entry.resize(mark);
    if (entry == name) return true;
    if (comma == std::string::npos) break;
    at = comma + 1;
  }
  return false;
}

// THROWs, naming `expected`, unless `row`'s own real admission path requests
// it -- the construction-time proof TransientElementwiseRow.cpp's
// transientPrimitiveTensorRow asks this file to run (see that header's own
// doc comment: the factory lives in graph/kernelspec, which has no
// reference-lane knowledge to run this check itself, so the check runs here,
// at the one call site -- buildProbeResultsLocked's TENSOR loop below --
// that mints each such row for the first time).
void assertRowRequestsTensorToken(const KernelSpec& row, TensorOp expected) {
  DeviceProfile device;
  device.engine = "reference";
  device.hostMemory = true;
  device.ordinal = -1;
  device.storage8 = true;
  const DataType dtype = representativeTensorProbeDtype(row);
  if (dtype == DataType::UNKNOWN)
    THROW_EXCEPTION(("KernelPrimitiveLaneProbe: transient TensorOp row " + row.name +
                      " declares no admitted dtype to probe " + tensorOpName(expected) + " with")
                         .c_str());
  const SlotDescriptor sample = describeRowSample(row, dtype, device);
  if (!sample.rejection.empty())
    THROW_EXCEPTION(("KernelPrimitiveLaneProbe: transient TensorOp row " + row.name +
                      " rejected its own sample: " + sample.rejection)
                         .c_str());
  const RowDispatch dispatch = dispatchSlot(sample);
  if (!dispatch.hasProgram())
    THROW_EXCEPTION(
        ("KernelPrimitiveLaneProbe: transient TensorOp row " + row.name + " resolved no program").c_str());
  std::string underivedReason;
  const std::set<TensorOp> closure = computeTensorClosure(dispatch, underivedReason);
  if (!underivedReason.empty())
    THROW_EXCEPTION(("KernelPrimitiveLaneProbe: transient TensorOp row " + row.name +
                      " could not derive a tensor closure: " + underivedReason)
                         .c_str());
  if (closure.find(expected) != closure.end()) return;
  // An optional token no admission asks for -- a lane EMITs HALVING_LOOP to fold its trees in one loop and otherwise
  // unrolls them through HALVES, so ablating it never flips an admission -- is proven by emission instead:
  // RefStreamedLane, which EMITs it, reaches it emitting the row's real program over the row's own sample.
  RowSampleInstance instance;
  buildReferenceSampleInstance(row, dtype, device, referenceProbeExtents(), instance);
  std::string emitted;
  const std::string emissionFailure =
      instance.rejection.empty()
          ? primitivesEmittedOnReferenceStreamedLane(dispatchSlot(instance.descriptor), instance.inputs, emitted)
          : "sample: " + instance.rejection;
  if (emissionFailure.empty() && emittedTensorOpNamed(emitted, tensorOpName(expected))) return;
  THROW_EXCEPTION(("KernelPrimitiveLaneProbe: transient TensorOp row " + row.name + " does not request " +
                    tensorOpName(expected) + " (ablation closure proved " + std::to_string(closure.size()) +
                    " other token(s) instead; reference_streamed emission " +
                    (emissionFailure.empty() ? "reached " + emitted : "failed: " + emissionFailure) + ")")
                       .c_str());
}

// One lane-INDEPENDENT declaration line per supported primitive: "this
// primitive has an isolating transient row" (KernelPrimitiveAllLaneConformanceTest's
// declaredPrimitiveGapsAreExplicit matches on family+primitive alone, exactly
// like a PRIMITIVE_WITNESS line -- see TRANSIENT_PROBE_LINE there). Kept
// separate from the per-lane cell verdicts below, which carry an engine and
// a verdict a plain declaration line never does.
struct ProbeDeclaration {
  std::string family;
  std::string primitive;
  std::string dtypeLabel;
  std::string rowName;
};

// Declarations and engines are built once; a cell's verdict is computed the
// first time it is asked for (primitiveTransientProbeCell) and memoized, so a
// caller pays one real lane compile+execute per cell it actually queries --
// never the whole (lane x primitive x dtype) matrix behind a declaration
// report.
struct ProbeResults {
  std::mutex mutex;
  bool built = false;
  std::vector<std::string> engines;
  std::vector<ProbeDeclaration> declarations;
  std::map<std::string, std::string> cellVerdicts;  // "engine\x1f family\x1f primitive\x1f label" -> verdict
};

ProbeResults& probeResults() {
  static ProbeResults results;
  return results;
}

// The storage width BITCAST's own same-width reinterpretation requires
// (bitcast.cpp's shape function keeps the element count and total byte
// width unchanged; a width-changing bitcast packs/unpacks elements into a
// different-rank output, a materially different shape-transform this round
// does not attempt -- see this file's own doc comment at the CONVERT/
// BITCAST matrix build site). BOOL is excluded (returns 0, never matches
// another type's width): a bitcast into/out of BOOL storage is not a
// same-width reinterpretation of any other listed type.
int dtypeBitWidth(DataType type) {
  switch (type) {
    case DataType::INT8:
    case DataType::UINT8:
    case DataType::FLOAT8:
    case DataType::FLOAT8_E5M2:
      return 8;
    case DataType::INT16:
    case DataType::UINT16:
    case DataType::HALF:
    case DataType::BFLOAT16:
      return 16;
    case DataType::INT32:
    case DataType::UINT32:
    case DataType::FLOAT32:
      return 32;
    case DataType::INT64:
    case DataType::UINT64:
    case DataType::DOUBLE:
      return 64;
    default:
      return 0;
  }
}

// The reverse of kernelDTypeBitToDataType: `type`'s own short code in
// kernelDTypeBitNames()'s fixed vocabulary, or "?" (never reached for any
// member of that table's own domain -- every caller here sources `type`
// from kernelDTypeBitToDataType(bit.first) in the first place).
std::string shortDtypeLabel(DataType type) {
  for (const auto& bit : kernelDTypeBitNames())
    if (kernelDTypeBitToDataType(bit.first) == type) return bit.second;
  return "?";
}

// One additional (lane-independent) PRIMITIVE_TRANSIENT_PROBE declaration
// line for the (op, from, to) cross-dtype cell, dtypeLabel "<from>to<to>" --
// additive beside the identity-only declaration the ordinary EXPR loop above
// already emits for `op` at dtypeLabel == storage's own short code.
void addConversionMatrixDeclaration(ProbeResults& results, ExprOp op, DataType from, DataType to) {
  // A pair the op has no row for is no cell (a BITCAST between two integer
  // types is the input itself, never the op): computeProbeCell answers it the
  // same way.
  if (!transientPrimitiveRowSupported(op, from, to)) return;
  try {
    const KernelSpec* row = transientPrimitiveRow(op, from, to);
    ProbeDeclaration decl;
    decl.family = "EXPR";
    decl.primitive = exprOpName(op);
    decl.rowName = row->name;
    decl.dtypeLabel = shortDtypeLabel(from) + "to" + shortDtypeLabel(to);
    results.declarations.push_back(decl);
  } catch (std::exception&) {
    // Unreachable: transientPrimitiveRowSupported(op, from, to) above already
    // proved planPrimitiveShape builds this pair.
  }
}

// ── ROWGRAPH: RowGraph composition probes on every lane (ADR-0184 D2 follow-up) ──
// KernelPrimitiveConformance.cpp's composition probes ground each graph's truth on the reference lane against its
// native replay (runRowGraphNatively; the report's PRIMITIVE_CELL lines). This family runs the SAME graphs through
// every registered lane's real production path: each probe becomes one transient composite row (adoptTransientRow,
// never registered) carrying the probe's graph, its sample input shapes, its fixed-dtype index operands (literal
// integer inputs in [0, fixedDtypeRange)) and its sample output shapes, and probeOnEngine compares every real output
// bit for bit against the reference lane on the same sample. The reference lane being proven against native replay,
// a lane MATCH is a match against native. A probe whose graph the dispatch declines (the building-block probes)
// is a DECLINED cell on every lane, named by the dispatch's own reason.
std::string rowGraphProbeRowName(const std::string& probeName) { return "__transient_rowgraph_" + probeName; }

const KernelSpec* rowGraphProbeRow(const RowGraphCompositionProbe& probe) {
  KernelSpecBuilder builder(rowGraphProbeRowName(probe.probeName));
  // The category is row metadata here: a row with a composite takes the COMPOSITE program first
  // (rowProgramSelectors), whatever its category. MATMUL is the registered composite rows' category.
  builder.category(KernelCategory::MATMUL)
      .traits(kernelCategoryTrait(KernelCategory::MATMUL))
      .dtypes(KDT_FLOAT_TYPES)
      .inputs(static_cast<int>(probe.inputShapes.size()))
      .sampleInputShapes(probe.inputShapes);
  // A probe's stated values (RowGraphCompositionProbe::inputValues): a fixed-dtype operand's literal values, every
  // other operand's sample values at the probed dtype.
  const auto statedValues = [&](size_t i) -> const std::vector<double>* {
    return i < probe.inputValues.size() && !probe.inputValues[i].empty() ? &probe.inputValues[i] : nullptr;
  };
  std::vector<std::vector<double>> sampleValues(probe.inputShapes.size());
  bool anySampleValues = false;
  for (size_t i = 0; i < probe.inputShapes.size(); ++i) {
    const bool fixed = i < probe.fixedDtypeInputs.size() && probe.fixedDtypeInputs[i] != DataType::UNKNOWN;
    const std::vector<double>* stated = statedValues(i);
    if (!fixed) {
      if (stated != nullptr) {
        sampleValues[i] = *stated;
        anySampleValues = true;
      }
      continue;
    }
    const std::vector<int64_t>& shape = probe.inputShapes[i];
    int64_t length = 1;
    for (const int64_t extent : shape) length *= extent;
    std::vector<int64_t> values(static_cast<size_t>(length));
    for (int64_t e = 0; e < length; ++e)
      values[static_cast<size_t>(e)] =
          stated != nullptr && static_cast<size_t>(e) < stated->size()
              ? static_cast<int64_t>((*stated)[static_cast<size_t>(e)])
              : (probe.fixedDtypeRange > 0 ? (3 * e + 1) % probe.fixedDtypeRange : 0);
    builder.literalIntInput(static_cast<int>(i), values, probe.fixedDtypeInputs[i], shape);
  }
  if (anySampleValues) builder.sampleInputValues(sampleValues);
  // The graph's own sample iArgs (an operandExtent rule reads them), in ordinal order.
  for (const auto& arg : probe.iArgs) builder.iArgDefault("rowGraphSample", arg.first, arg.second);
  builder.composite(probe.graph);
  KernelSpec row = builder.build();
  row.sampleOutputShapes = probe.outputShapes;
  row.sampleOutputTypes = probe.outputTypes;
  return adoptTransientRow(std::move(row));
}

const RowGraphCompositionProbe* findRowGraphProbe(const std::string& probeName) {
  for (const RowGraphCompositionProbe& probe : rowGraphCompositionProbes())
    if (probe.probeName == probeName) return &probe;
  return nullptr;
}

void buildProbeResultsLocked(ProbeResults& results) {
  if (results.built) return;

  for (int ordinal = 0; ordinal < kExprOpCount; ++ordinal) {
    const ExprOp op = static_cast<ExprOp>(ordinal);
    if (!transientPrimitiveRowSupported(op)) continue;
    try {
      // Any storage dtype builds a syntactically valid row (storage only
      // matters to a leaf's own shape-carrier identity, or to CONVERT/
      // BITCAST's target); the row's own declared `dtypes` mask is what
      // actually says which dtype family it carries (BOOL for a predicate,
      // the integer mask for an integral-only op, ...), so the declaration
      // line's dtypeLabel is read back from that mask instead of assuming
      // the trial storage was itself a legal member of it.
      const KernelSpec* row = transientPrimitiveRow(op, DataType::FLOAT32, DataType::UNKNOWN);
      ProbeDeclaration decl;
      decl.family = "EXPR";
      decl.primitive = exprOpName(op);
      decl.rowName = row->name;
      decl.dtypeLabel = "F32";
      for (const auto& bit : kernelDTypeBitNames()) {
        if ((row->dtypes & bit.first) != 0) {
          decl.dtypeLabel = bit.second;
          break;
        }
      }
      results.declarations.push_back(decl);
    } catch (std::exception&) {
      // Unreachable: transientPrimitiveRowSupported(op) already proved
      // planPrimitiveShape succeeds for this op.
    }
  }

  // CONVERT/BITCAST cross-dtype matrix (ADDITIVE to the identity-only
  // declaration/cells the loop above already emits at dtypeLabel ==
  // storage's own short code): one extra declaration + per-lane cell set per
  // (from, to) pair, dtypeLabel "<from>to<to>" (kernelDTypeBitNames()'s own
  // short codes), never replacing the existing identity line so no existing
  // parser regresses. CONVERT sweeps the full kernelDTypeBitNames() cross
  // product, the two FP8 storages included (KDT_F8, KDT_F8_E5M2; a pair the
  // transient CONVERT row does not build -- an FP8 source today -- is no
  // cell), each cell
  // sampled at Tier 2c's edge values for its pair (ConversionEdgeValues.h,
  // probeOnEngine's conversionTarget). BITCAST only sweeps same-bit-width pairs
  // (bitcast's own shape function reinterprets storage in place; a width-
  // changing bitcast packs/unpacks elements, a materially different, wider
  // shape-transform this round does not attempt -- see the deliverable).
  for (const auto& fromBit : kernelDTypeBitNames()) {
    const DataType from = kernelDTypeBitToDataType(fromBit.first);
    for (const auto& toBit : kernelDTypeBitNames()) {
      const DataType to = kernelDTypeBitToDataType(toBit.first);
      if (to == from) continue;
      addConversionMatrixDeclaration(results, ExprOp::CONVERT, from, to);
      if (dtypeBitWidth(from) == dtypeBitWidth(to)) addConversionMatrixDeclaration(results, ExprOp::BITCAST, from, to);
    }
  }

  for (int ordinal = 0; ordinal < kTensorOpCount; ++ordinal) {
    const TensorOp op = static_cast<TensorOp>(ordinal);
    if (!transientPrimitiveTensorRowSupported(op)) continue;
    const KernelSpec* row = transientPrimitiveTensorRow(op, DataType::FLOAT32);
    // Construction-time proof (this file's own doc comment above): THROWs,
    // naming `op`, if the row's real admission path does not actually
    // request it -- never a silent, unverified declaration.
    assertRowRequestsTensorToken(*row, op);
    ProbeDeclaration decl;
    decl.family = "TENSOR";
    decl.primitive = tensorOpName(op);
    decl.rowName = row->name;
    decl.dtypeLabel = "F32";
    for (const auto& bit : kernelDTypeBitNames()) {
      if ((row->dtypes & bit.first) != 0) {
        decl.dtypeLabel = bit.second;
        break;
      }
    }
    results.declarations.push_back(decl);
  }

  // ROWGRAPH: one lane-independent line per composition probe; its row is built when a cell asks for it.
  for (const RowGraphCompositionProbe& probe : rowGraphCompositionProbes()) {
    ProbeDeclaration decl;
    decl.family = "ROWGRAPH";
    decl.primitive = probe.probeName;
    decl.rowName = rowGraphProbeRowName(probe.probeName);
    decl.dtypeLabel = "F32";
    results.declarations.push_back(decl);
  }

  // registeredLaneEngineNames runs the census's own lane-registration preparation (export lanes,
  // StableHLO) before reading registeredLaneTables(), so the probe never snapshots a registry that
  // a later census call would extend.
  results.engines = registeredLaneEngineNames();
  results.built = true;
}

// The DataType a plain kernelDTypeBitNames() short code names, UNKNOWN for any other text.
DataType probeLabelDtype(const std::string& label, uint32_t* bitOut) {
  for (const auto& bit : kernelDTypeBitNames()) {
    if (bit.second == label) {
      if (bitOut != nullptr) *bitOut = bit.first;
      return kernelDTypeBitToDataType(bit.first);
    }
  }
  return DataType::UNKNOWN;
}

// ── ADR-0194 R1: one SHAPE_TABLE per range kernel, the range-fusion witness ─────────────────────────────────────
// The RANGE_SCALAR cell tri_add_range, one per (engine, dtype): a two-slot plan, tri (rows 4, cols 5, diagonal k)
// feeding add(tri, x). tri's diagonal is the one production runtime integral scalar (RowDispatch::
// integralScalarSources), so its dispatch carries a SHAPE_TABLE; add reads tri's output at its own position, an
// internal edge. The smallest range whose producer reads its own table words and whose MAP epilogue reads the
// producer's value.
//   A lane that binds a range table (LaneTableTraits::bindsRangeShapeTable): central admission admits [0, 1]; its
//     plan holds one table with both members' argument spans, the edge stays internal, and the compilation
//     descriptor holds the canonical diagonal. The lane compiles the segment once at k = 3 (both slots compiled into
//     the artifact, neither native-handled) and serves k = 7 and k = 3 again from it: the plan's re-verify
//     (compileSegment on the same segment) and every executeSegment leave the segment's compile record
//     (ShapeKeyState::markCompiled, which every fresh compile writes) at the cleared sentinel. Each run's published
//     output byte-matches native tri then native add at that k, and k = 7's output differs from k = 3's (k reaches
//     the kernel).
//   Every other lane: each member admits alone, and the range is declined with the typed bindsRangeShapeTable
//     reason.
// Either way activeRangeMemberSlot() holds kNoRangeMember after every admission, compile and run (RangeMemberScope).
constexpr LongType kRangeWitnessShapeKey = 0x52414e4745;  // nonzero, so ShapeKeyState::markCompiled is observable

struct RangeWitnessPlan {
  graph::NativeSlot slots[2];
  std::vector<NDArray*> owned;
  NDArray* x = nullptr;
  NDArray* outputs[2] = {nullptr, nullptr};
  std::vector<const LongType*> inputShapes;
  int requested[1] = {1};

  RangeWitnessPlan() = default;
  RangeWitnessPlan(const RangeWitnessPlan&) = delete;
  RangeWitnessPlan& operator=(const RangeWitnessPlan&) = delete;
  ~RangeWitnessPlan() {
    for (NDArray* array : owned) delete array;
  }
  NDArray* make(DataType type) {
    std::vector<LongType> shape{4, 5};
    NDArray* array = new NDArray('c', shape, type, LaunchContext::defaultContext());
    owned.push_back(array);
    return array;
  }
};

// The tri -> add plan at `dtype` with tri's diagonal `k`: slot 0 tri writes flat output slot 0, slot 1 add(output
// slot 0, external input 0) writes flat output slot 1. Empty, or the cell's verdict.
std::string buildRangeWitnessPlan(DataType dtype, LongType k, RangeWitnessPlan& plan) {
  const KernelSpec* tri = KernelSpecRegistry::getInstance().find("tri");
  const KernelSpec* add = KernelSpecRegistry::getInstance().find("add");
  if (tri == nullptr || add == nullptr) return "NOT_RUN:no-such-cell";
  buildKernelCoverageProbeSlot(tri, plan.slots[0]);
  buildKernelCoverageProbeSlot(add, plan.slots[1]);
  graph::NativeSlot& producer = plan.slots[0];
  graph::NativeSlot& epilogue = plan.slots[1];
  if (producer.ident.op == nullptr || epilogue.ident.op == nullptr)
    return "THREW:sample:tri or add has no registered declarable op";
  if (producer.wiring.numInputs != 0 || producer.wiring.numOutputs != 1 || producer.args.iArgs == nullptr ||
      producer.args.numIArgs < 3)
    return "THREW:sample:the tri probe slot is not a 0-input call carrying rows, cols and diagonal";
  if (epilogue.wiring.numInputs != 2 || epilogue.wiring.numOutputs != 1 || epilogue.wiring.inputSourceIndices == nullptr ||
      epilogue.wiring.outputSlotIndices == nullptr)
    return "THREW:sample:the add probe slot is not a 2-input call";
  producer.args.iArgs[0] = 4;
  producer.args.iArgs[1] = 5;
  producer.args.iArgs[2] = k;
  // D_ARG(0) is tri's output type (KernelSpec::sampleDTypeArgumentCount), bound to the cell's dtype.
  delete[] producer.args.dArgs;
  producer.args.dArgs = new DataType[1];
  producer.args.dArgs[0] = dtype;
  producer.args.numDArgs = 1;
  epilogue.wiring.inputSourceIndices[0] = 0;   // tri's output: flat output slot 0
  epilogue.wiring.inputSourceIndices[1] = -1;  // x: external input 0
  epilogue.wiring.outputSlotIndices[0] = 1;
  plan.x = plan.make(dtype);
  uint64_t state = 0;
  fillRowGraphProbeInputDeterministic("tri_add_range", dtype, plan.x, state);
  plan.outputs[0] = plan.make(dtype);
  plan.outputs[1] = plan.make(dtype);
  producer.shapeCache.cachedOutputShapes.clear();
  producer.shapeCache.cachedOutputShapes.push_back(plan.outputs[0]->shapeInfo());
  epilogue.shapeCache.cachedOutputShapes.clear();
  epilogue.shapeCache.cachedOutputShapes.push_back(plan.outputs[1]->shapeInfo());
  plan.inputShapes.assign(1, plan.x->shapeInfo());
  return "";
}

// The pinned two-slot request a plan presents for the range (compileProbeSlot's pin, over two slots).
void fillRangeWitnessRequest(RangeWitnessPlan& plan, graph::GraphBackendRequest& request) {
  request.externalInputShapeInfos = plan.inputShapes.data();
  request.numExternalInputShapeInfos = static_cast<int>(plan.inputShapes.size());
  request.totalSlots = 2;
  request.capabilityOnly = true;
  request.explicitSegmentOverride = true;
  request.requestedOutputSlotIndices = plan.requested;
  request.numRequestedOutputs = 1;
}

// Native tri into `producerOut`, then native add(producerOut, x) into `epilogueOut`: each op's own execute on the
// slot's own arguments. Empty on success.
std::string runNativeRangeWitness(RangeWitnessPlan& plan, NDArray* producerOut, NDArray* epilogueOut) {
  const auto run = [](graph::NativeSlot& slot, const std::vector<NDArray*>& inputs, NDArray* output) -> std::string {
    graph::Context ctx(1);
    const int n = static_cast<int>(inputs.size());
    for (int i = 0; i < n; ++i) ctx.setInputArray(i, inputs[static_cast<size_t>(i)]);
    if (ctx.fastpath_in().size() < static_cast<size_t>(n)) ctx.fastpath_in().resize(static_cast<size_t>(n), nullptr);
    ctx.setOutputArray(0, output);
    graph::setSlotArguments(ctx, slot.args, slot.legacy.legacyOpType);
    const Status status = slot.ident.op->execute(&ctx);
    if (status == Status::OK) return "";
    return slot.ident.opName + " returned native status " + std::to_string(static_cast<int>(status));
  };
  std::string why = run(plan.slots[0], {}, producerOut);
  if (why.empty()) why = run(plan.slots[1], {producerOut, plan.x}, epilogueOut);
  return why;
}

std::vector<int8_t> hostBytes(NDArray* array) {
  array->syncToHost();
  const size_t bytes = static_cast<size_t>(array->lengthOf()) * DataTypeUtils::sizeOfElement(array->dataType());
  const int8_t* data = array->bufferAsT<int8_t>();
  return std::vector<int8_t>(data, data + bytes);
}

std::string rangeMemberScopeLeak(const char* after) {
  if (activeRangeMemberSlot() == kNoRangeMember) return "";
  return "MISMATCH:range-member-scope:the slot holds member " + std::to_string(activeRangeMemberSlot()) + " after " +
         after;
}

std::string rangeScalarIdentityVerdict(const std::string& engine, DataType dtype) {
  if (activeRangeMemberSlot() != kNoRangeMember)
    return "THREW:range-member-scope:a range member scope is open before the witness runs";
  RegisteredLaneTables tables;
  if (!findLaneTables(engine, tables) || tables.traits == nullptr) return "NOT_RUN:no-such-cell";
  const bool bindsRangeTable = tables.traits(tables.accessor).bindsRangeShapeTable;
  // Resolved before the profile lookup, as probeOnEngine does: a backend registers its profile when its singleton
  // is first built.
  GraphBackend* backend = bindsRangeTable ? backendForEngine(engine) : nullptr;
  DeviceProfile device;
  std::string profileReason = findDeviceProfile(engine, 0, device);
  // A lane that only declines needs no device of its own here: an export lane (hexagon on a host) admits on its
  // canonical export profile exactly as its device will (LaneSegmentAdmission.h).
  if (!profileReason.empty() && !bindsRangeTable) {
    const std::vector<DeviceProfile> exported = artifactExportProfiles(engine);
    if (!exported.empty()) {
      device = exported.front();
      profileReason.clear();
    }
  }
  if (!profileReason.empty()) return "DECLINED:no-device-profile:" + profileReason;

  RangeWitnessPlan plan;
  std::string why = buildRangeWitnessPlan(dtype, 3, plan);
  if (!why.empty()) return why;
  graph::GraphBackendRequest request{graph::GraphExecutionMode::GEM_AUTO};
  fillRangeWitnessRequest(plan, request);

  // Each member alone first: a lane that refuses tri or add itself answers nothing about the range.
  for (int s = 0; s < 2; ++s) {
    const RowDispatch member = graph::dispatchLaneSlot(device, request, plan.slots, s, 2);
    if (!member.hasProgram()) return "DECLINED:member" + std::to_string(s) + ":" + member.nativeReason;
    const std::string alone = admitMemberOnRegisteredLane(engine, member).text();
    if (!alone.empty()) return "DECLINED:member" + std::to_string(s) + ":" + alone;
    if (s == 0) {
      bool table = false;
      for (size_t state = 0; state < member.runtimeState.size(); ++state)
        table = table || runtimeStateContent(member, state) == RuntimeStateContent::SHAPE_TABLE;
      if (!table) return "THREW:describe:tri carries no SHAPE_TABLE: its diagonal is no runtime integral scalar";
    }
  }
  const graph::LaneSegmentAdmission admission =
      graph::laneSegmentAdmission(engine.c_str(), device, request, plan.slots, 0, 1, 2);
  why = rangeMemberScopeLeak("range admission");
  if (!why.empty()) return why;
  if (!bindsRangeTable) {
    if (admission.admitted())
      return "MISMATCH:range-admitted:the lane declares no range SHAPE_TABLE binding and admitted the range";
    if (admission.rejection.find("bindsRangeShapeTable") == std::string::npos)
      return "MISMATCH:decline-cause:" + admission.rejection;
    return "MATCH";
  }
  if (!admission.admitted()) return "MISMATCH:range-declined:" + admission.rejection;
  if (admission.members.size() != 2) return "THREW:admission:the admitted range holds no two members";

  // The central plan: one table, both members' words, the edge internal, the diagonal canonical.
  const DispatchRangePlan rangePlan = planDispatchRange(admission.members, admission.published);
  if (!rangePlan.ok()) return "MISMATCH:range-plan:" + rangePlan.rejection;
  const DispatchKernel& kernel = rangePlan.kernel;
  if (kernel.shapeTableInput < 0 || kernel.memberArguments.size() != 2)
    return "MISMATCH:range-table:the range kernel carries no SHAPE_TABLE with both members' argument spans";
  if (kernel.memberArguments[0].end <= kernel.memberArguments[0].integralScalars)
    return "MISMATCH:range-table:the producer owns no SCALAR_INTEGRAL word of the range table";
  if (rangePlan.inputs.at(1).empty() || !rangePlan.inputs[1][0].internal())
    return "MISMATCH:range-edge:add reads tri's output from memory, not as an internal edge";
  const std::vector<LongType> canonical = compilationSlotDescriptor(admission.members[0]).iArgs;
  if (canonical.size() < 3 || canonical[2] != 0)
    return "MISMATCH:descriptor:the compilation descriptor keeps tri's diagonal " +
           (canonical.size() < 3 ? std::string("<absent>") : std::to_string(canonical[2]));

  if (backend == nullptr) return "NOT_RUN:no-graphbackend-singleton-for-engine:" + engine;
  if (!backend->isAvailable()) return "DECLINED:lane-not-available-on-this-host";
  if (!backend->canResolveSegment(request, plan.slots, 0, 1))
    return "MISMATCH:range-declined:" + backend->segmentRejection(request, plan.slots, 0, 1);
  graph::GraphSegment seg;
  seg.def.startSlot = 0;
  seg.def.endSlot = 1;
  NDArray* externals[1] = {plan.x};
  const auto compile = [&]() -> std::string {
    try {
      if (!backend->compileSegment(request, seg, plan.slots, externals, 1, plan.outputs, 2, kRangeWitnessShapeKey, 2,
                                   plan.requested, 1))
        return "MISMATCH:range-compile:" + backend->segmentRejection(request, plan.slots, 0, 1);
    } catch (std::exception& e) {
      return "THREW:compile:" + std::string(e.what());
    }
    return rangeMemberScopeLeak("compileSegment");
  };
  const auto execute = [&]() -> std::string {
    try {
      const Status status = backend->executeSegment(seg, plan.slots, externals, 1, plan.outputs, 2, nullptr);
      if (status != Status::OK)
        return "THREW:execute:status=" + std::to_string(static_cast<int>(status)) + takeBackendError();
    } catch (std::exception& e) {
      return "THREW:execute:" + std::string(e.what());
    }
    return rangeMemberScopeLeak("executeSegment");
  };

  why = compile();
  if (!why.empty()) return why + ":k=3";
  // The positive control: a fresh compile writes the record, so a second one cannot pass unseen.
  if (seg.def.shapeKeyState.compiledShapeKey != kRangeWitnessShapeKey)
    return "THREW:compile-record:the first compile wrote no ShapeKeyState record, so a recompile would be invisible";
  bool producerCompiled = false;
  bool epilogueCompiled = false;
  for (const graph::CompilationAuditEntry& entry : backend->getLastCompilationAudit()) {
    if (entry.isNativeHandled || !entry.wasCompiled)
      return "MISMATCH:range-audit:slot " + std::to_string(entry.slotIndex) + " is not compiled into the artifact";
    producerCompiled = producerCompiled || entry.slotIndex == 0;
    epilogueCompiled = epilogueCompiled || entry.slotIndex == 1;
  }
  if (!producerCompiled || !epilogueCompiled)
    return "MISMATCH:range-audit:the compiled artifact does not hold both slots";

  NDArray* producerWant = plan.make(dtype);
  NDArray* want = plan.make(dtype);
  std::vector<int8_t> atThree;
  bool first = true;
  for (const LongType k : {LongType(3), LongType(7), LongType(3)}) {
    const std::string at = ":k=" + std::to_string(k);
    plan.slots[0].args.iArgs[2] = k;
    if (!first) {
      // From here on a fresh compile is a second artifact: the record is cleared and only a compile writes it
      // (ShapeKeyState::markCompiled; a cache hit returns before it).
      seg.def.shapeKeyState.compiledShapeKey = 0;
      why = compile();
      if (!why.empty()) return why + at;
      if (seg.def.shapeKeyState.compiledShapeKey != 0)
        return "MISMATCH:recompiled" + at + ": the lane compiled a second artifact for another diagonal";
      // The hit matched a variant for this very live binding (matchesLiveBinding), so executeSegment selects that
      // variant. The plan's record is the artifact's key again, as the plan holds it between replays: execute refuses
      // an artifact whose key differs from the record.
      seg.def.shapeKeyState.compiledShapeKey = kRangeWitnessShapeKey;
    }
    why = execute();
    if (!why.empty()) return why + at;
    why = runNativeRangeWitness(plan, producerWant, want);
    if (!why.empty()) return "THREW:native" + at + ":" + why;
    const std::vector<int8_t> got = hostBytes(plan.outputs[1]);
    const std::vector<int8_t> native = hostBytes(want);
    if (got.size() != native.size()) return "MISMATCH:output1:size" + at;
    for (size_t i = 0; i < got.size(); ++i)
      if (got[i] != native[i]) return "MISMATCH:output1:byte" + std::to_string(i) + at;
    if (first) atThree = native;
    if (k == 7 && native == atThree)
      return "THREW:witness:diagonals 3 and 7 give one output, so the cell cannot see k";
    first = false;
  }
  return "MATCH";
}

// One cell's verdict. A dtype is probed unless the lane's own dtype domain
// REJECTs it (KernelExprEmitter.h: UNDECLARED leaves admission to the lane's
// typed tables), and only where the primitive's transient row can carry it
// (the row's declared `dtypes` mask, TransientElementwiseRow.h). The lane's
// real admission answers every other question: a decline comes back as
// DECLINED:<reason> from probeOnEngine, never as a missing cell.
std::string computeProbeCell(const std::string& engine, const std::string& family, const std::string& primitive,
                             const std::string& dtypeLabel) {
  const std::vector<RegisteredLaneTables> lanes = registeredLaneTables();
  const RegisteredLaneTables* lane = nullptr;
  for (const RegisteredLaneTables& candidate : lanes) {
    if (engine == candidate.engine) {
      lane = &candidate;
      break;
    }
  }
  // WIDTH_PLAN is lane-independent (coordinateWidthPlanVerdict): answered before the lane lookup, whatever `engine`.
  if (family == "WIDTH_PLAN") {
    CoordinateWidthCase widthCase;
    if (!coordinateWidthCaseOf(primitive, widthCase)) return "NOT_RUN:no-such-cell";
    const DataType type = probeLabelDtype(dtypeLabel, nullptr);
    if (!coordinateWidthStorage(type)) return "NOT_RUN:no-such-cell";
    try {
      return coordinateWidthPlanVerdict(widthCase, type);
    } catch (std::exception& e) {
      return "THREW:plan:" + std::string(e.what());
    }
  }
  if (lane == nullptr) return "NOT_RUN:no-such-cell";

  try {
    if (family == "EXPR") {
      int ordinal = 0;
      while (ordinal < kExprOpCount && primitive != exprOpName(static_cast<ExprOp>(ordinal))) ++ordinal;
      if (ordinal == kExprOpCount) return "NOT_RUN:no-such-cell";
      const ExprOp op = static_cast<ExprOp>(ordinal);
      if (!transientPrimitiveRowSupported(op)) return "NOT_RUN:no-such-cell";
      if (lane->exprDtypeDomain == nullptr) return "NOT_RUN:no-exprDtypeDomain-hook";

      // CONVERT/BITCAST cross-dtype matrix label "<from>to<to>" (no short code contains "to").
      const size_t to = dtypeLabel.find("to");
      if ((op == ExprOp::CONVERT || op == ExprOp::BITCAST) && to != std::string::npos) {
        const DataType from = probeLabelDtype(dtypeLabel.substr(0, to), nullptr);
        const DataType target = probeLabelDtype(dtypeLabel.substr(to + 2), nullptr);
        if (from == DataType::UNKNOWN || target == DataType::UNKNOWN || from == target) return "NOT_RUN:no-such-cell";
        if (op == ExprOp::BITCAST && dtypeBitWidth(from) != dtypeBitWidth(target)) return "NOT_RUN:no-such-cell";
        if (!transientPrimitiveRowSupported(op, from, target)) return "NOT_RUN:no-such-cell";
        if (lane->exprDtypeDomain(lane->accessor, op, from).mode == DtypeDomainMode::REJECT)
          return "NOT_RUN:no-such-cell";
        const KernelSpec* row = transientPrimitiveRow(op, from, target);
        // CONVERT is sampled at the pair's edge values; BITCAST moves bits unchanged and keeps the
        // ordinary sample (Tier 2d states its patterns).
        return probeOnEngine(engine, *row, from, op == ExprOp::CONVERT ? target : DataType::UNKNOWN);
      }

      uint32_t bit = 0;
      const DataType type = probeLabelDtype(dtypeLabel, &bit);
      if (type == DataType::UNKNOWN) return "NOT_RUN:no-such-cell";
      if ((transientPrimitiveRow(op, DataType::FLOAT32, DataType::UNKNOWN)->dtypes & bit) == 0)
        return "NOT_RUN:no-such-cell";
      if (lane->exprDtypeDomain(lane->accessor, op, type).mode == DtypeDomainMode::REJECT)
        return "NOT_RUN:no-such-cell";
      const KernelSpec* row = transientPrimitiveRow(op, type, DataType::UNKNOWN);
      return probeOnEngine(engine, *row, type, DataType::UNKNOWN, op);
    }

    if (family == "TENSOR") {
      int ordinal = 0;
      while (ordinal < kTensorOpCount && primitive != tensorOpName(static_cast<TensorOp>(ordinal))) ++ordinal;
      if (ordinal == kTensorOpCount) return "NOT_RUN:no-such-cell";
      const TensorOp op = static_cast<TensorOp>(ordinal);
      if (!transientPrimitiveTensorRowSupported(op)) return "NOT_RUN:no-such-cell";
      if (lane->tensorDtypeDomain == nullptr) return "NOT_RUN:no-tensorDtypeDomain-hook";
      uint32_t bit = 0;
      const DataType type = probeLabelDtype(dtypeLabel, &bit);
      if (type == DataType::UNKNOWN) return "NOT_RUN:no-such-cell";
      if ((transientPrimitiveTensorRow(op, DataType::FLOAT32)->dtypes & bit) == 0) return "NOT_RUN:no-such-cell";
      if (lane->tensorDtypeDomain(lane->accessor, op, type).mode == DtypeDomainMode::REJECT)
        return "NOT_RUN:no-such-cell";
      const KernelSpec* row = transientPrimitiveTensorRow(op, type);
      return probeOnEngine(engine, *row, type);
    }

    if (family == "ROWGRAPH") {
      const RowGraphCompositionProbe* probe = findRowGraphProbe(primitive);
      if (probe == nullptr) return "NOT_RUN:no-such-cell";
      const DataType type = probeLabelDtype(dtypeLabel, nullptr);
      // The dtypes every composition probe runs at on the reference lane.
      if (type != DataType::HALF && type != DataType::BFLOAT16 && type != DataType::FLOAT32 &&
          type != DataType::DOUBLE)
        return "NOT_RUN:no-such-cell";
      const KernelSpec* row = rowGraphProbeRow(*probe);
      return probeOnEngine(engine, *row, type);
    }

    // ADR-0194 R1, the range SHAPE_TABLE witness (rangeScalarIdentityVerdict): no declaration line;
    // RangeShapeTableWitnessTest asks every (engine, dtype) cell directly. tri's declared dtypes bound the cells.
    if (family == "RANGE_SCALAR") {
      if (primitive != "tri_add_range") return "NOT_RUN:no-such-cell";
      uint32_t bit = 0;
      const DataType type = probeLabelDtype(dtypeLabel, &bit);
      if (type == DataType::UNKNOWN) return "NOT_RUN:no-such-cell";
      const KernelSpec* tri = KernelSpecRegistry::getInstance().find("tri");
      if (tri == nullptr || (tri->dtypes & bit) == 0) return "NOT_RUN:no-such-cell";
      return rangeScalarIdentityVerdict(engine, type);
    }

    // Narrow-integral coordinate widths (TransientElementwiseRow.h's CoordinateWidthCase): no declaration line
    // (the PRIMITIVE_TRANSIENT_PROBE parsers name EXPR/TENSOR primitives only); NarrowIntegralCoordinateWidthTest
    // asks every (engine, case, 8/16-bit dtype) cell directly. The lane's dtype domain is not consulted: these rows
    // exist to find a narrow lane, so a lane that declines the row answers DECLINED from its real admission.
    if (family == "WIDTH") {
      CoordinateWidthCase widthCase;
      if (!coordinateWidthCaseOf(primitive, widthCase)) return "NOT_RUN:no-such-cell";
      const DataType type = probeLabelDtype(dtypeLabel, nullptr);
      if (!coordinateWidthStorage(type)) return "NOT_RUN:no-such-cell";
      const KernelSpec* row = transientCoordinateWidthRow(widthCase, type);
      return probeOnEngine(engine, *row, type, DataType::UNKNOWN, ExprOp::INPUT, &widthCase);
    }

    // Derived positions (TransientElementwiseRow.h's DerivedPositionCase): the central derived-position bound's
    // witnesses, INT32 only. A narrow-position-carrier lane's EXCEEDS decline is its real admission answer.
    if (family == "DERIVED") {
      DerivedPositionCase derivedCase;
      if (!derivedPositionCaseOf(primitive, derivedCase)) return "NOT_RUN:no-such-cell";
      if (probeLabelDtype(dtypeLabel, nullptr) != DataType::INT32) return "NOT_RUN:no-such-cell";
      const KernelSpec* row = transientDerivedPositionRow(derivedCase);
      return probeOnEngine(engine, *row, DataType::INT32, DataType::UNKNOWN, ExprOp::INPUT, nullptr, true);
    }
  } catch (std::exception& e) {
    return "THREW:build:" + std::string(e.what());
  }
  return "NOT_RUN:no-such-cell";
}

}  // namespace

std::string formatPrimitiveTransientProbeReport() {
  ProbeResults& results = probeResults();
  std::lock_guard<std::mutex> lock(results.mutex);
  buildProbeResultsLocked(results);

  // Lane-independent declaration lines only (KernelPrimitiveAllLaneConformanceTest's
  // TRANSIENT_PROBE_LINE: "^PRIMITIVE_TRANSIENT_PROBE (EXPR|TENSOR|ROWGRAPH) (\\S+) (\\S+) (\\S+)$",
  // exactly 4 fields, no engine/verdict suffix). Per-lane execution verdicts
  // are a separate concern, read back through primitiveTransientProbeCell /
  // kernelSpecPrimitiveLaneProbe instead.
  std::ostringstream out;
  for (const ProbeDeclaration& decl : results.declarations) {
    out << "PRIMITIVE_TRANSIENT_PROBE " << decl.family << " " << decl.primitive << " " << decl.dtypeLabel << " "
        << decl.rowName << "\n";
  }
  return out.str();
}

std::string primitiveTransientProbeEngines() {
  ProbeResults& results = probeResults();
  std::lock_guard<std::mutex> lock(results.mutex);
  buildProbeResultsLocked(results);

  std::ostringstream out;
  for (size_t i = 0; i < results.engines.size(); ++i) {
    if (i != 0) out << "\n";
    out << results.engines[i];
  }
  return out.str();
}

std::string primitiveTransientProbeCell(const std::string& engine, const std::string& family,
                                        const std::string& primitive, const std::string& dtypeLabel) {
  ProbeResults& results = probeResults();
  std::lock_guard<std::mutex> lock(results.mutex);
  buildProbeResultsLocked(results);

  const std::string key = engine + '\x1f' + family + '\x1f' + primitive + '\x1f' + dtypeLabel;
  const auto found = results.cellVerdicts.find(key);
  if (found != results.cellVerdicts.end()) return found->second;
  const std::string verdict = computeProbeCell(engine, family, primitive, dtypeLabel);
  results.cellVerdicts.emplace(key, verdict);
  return verdict;
}

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd
