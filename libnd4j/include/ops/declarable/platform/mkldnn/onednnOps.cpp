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
// ADR-0159 Section 3a: the oneDNN DelegatedOp table. Every row below is a
// ProgramApiMapping (the central region builder) + a VendorPrimitive (one of
// the six kinds in onednnPrimitives.h, each written once) + OperandBinding
// chains built from the shared adapter library (DelegationBackend.h). No
// PLATFORM_IMPL, no PLATFORM_CHECK, no op name and no iArg/tArg decode lives
// in this file.
//

#include "onednnPrimitives.h"
#include "onednnConvolution.h"
#include "onednnDenseRecurrencePrimitives.h"
#include "onednnIdiomPrimitives.h"
#include "onednnLayoutPrimitives.h"
#include "onednnIndexReadPrimitives.h"
#include "onednnResamplePrimitives.h"
#include "mkldnnUtils.h"

#include <graph/kernelspec/ContractRegion.h>
#include <graph/kernelspec/DenseRecurrenceRegionMapping.h>
#include <graph/kernelspec/ElementwiseBinaryRegion.h>
#include <graph/kernelspec/LayoutRegionMapping.h>
#include <graph/kernelspec/IndexReadRegionMapping.h>
#include <graph/kernelspec/NormRegion.h>
#include <graph/kernelspec/OneDnnElements.h>
#include <graph/kernelspec/ResampleRegionMapping.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/TernarySelectRegion.h>
#include <ops/declarable/platform/VendorNativeFixup.h>

#include <cctype>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace ops {
namespace platforms {

namespace {

using kernelspec::DelegatedOp;
using kernelspec::DeviceProfile;
using kernelspec::EpilogueActivation;
using kernelspec::ProgramApiMapping;
using kernelspec::programReals;
using kernelspec::programText;
using kernelspec::vendorEdge;
using kernelspec::vendorEdgeBetween;
using kernelspec::VendorEdgeFact;
using kernelspec::vendorEdgeFigureFrom;
using kernelspec::vendorEdgeFor;
using kernelspec::VendorEdgeKind;
using kernelspec::vendorEdgeOn;
using kernelspec::VendorEdgeOperand;
using kernelspec::VendorEdgeParam;
using kernelspec::withLiteral;

constexpr const char* kElementwiseApi = "onednn.elementwise";
// ADR-0159: LAYOUT/1 (PERMUTE/TRANSPOSE/SQUEEZE/FLATTEN/FLATTEN_2D/CONCAT/
// SPLIT/SPLIT_V/UNSTACK -- onednnLayoutPrimitives.h's single VendorPrimitive
// kind). The hand-written PLATFORM_IMPL(transpose|permute|squeeze|flatten|
// flatten_2d|concat|split|split_v, ENGINE_ONEDNN) bodies that used to occupy
// these (op, engine) pairs (transpose.cpp/reshape.cpp/concat.cpp/split.cpp)
// are deleted, so OpRegistrator::hasHelper no longer sees them claimed and
// registerDerivedDelegationHelpers (DerivedDelegationHelper.cpp) records
// every one of these rows DERIVED in the census -- confirmed by
// DerivedDelegationHelperParityTest.java's census + bit-exact + non-
// contiguous-view assertions for all nine ops.
constexpr const char* kLayoutApi = "onednn.layout";
// RESAMPLE/1: NEAREST only -- onednnResamplePrimitives.h's own doc comment
// explains why there is no oneDNN BILINEAR row (a DOUBLE-vs-f32
// interpolation precision mismatch, not a missing feature). The hand-written
// PLATFORM_IMPL(resize_nearest_neighbor, ENGINE_ONEDNN) that used to occupy
// this (op, engine) pair (resize.cpp) is deleted, so this row is DERIVED in
// the census, same as kLayoutApi above.
constexpr const char* kResampleApi = "onednn.resample";
constexpr const char* kReduceApi = "onednn.reduce";
constexpr const char* kPoolApi = "onednn.pool";
constexpr const char* kNormApi = "onednn.norm";
constexpr const char* kMatmulApi = "onednn.matmul";
// DENSE_RECURRENCE/1 (ADR-0159 item E): lstmLayer, gru
// (onednnDenseRecurrencePrimitives.h). Unlike kLayoutApi/kResampleApi above, this is a direct
// conversion, not an alongside-coexistence: lstmLayer.cpp/gru.cpp's old PLATFORM_IMPL/
// PLATFORM_CHECK bodies are deleted outright (their vendor-call bodies, lstmLayerMKLDNN/
// gruMKLDNN, are unchanged and still live in those files). Part C's parity tests are the sole
// safety net; no hand-written helper remains to receive a declined call.
constexpr const char* kDenseRecurrenceApi = "onednn.dense_recurrence";
// There is no attention api here (ADR-0184): oneDNN's primitive API has no attention op, and its Graph API
// implements scaled-dot-product attention only as a fusion pattern over MatMul / Multiply / Select / Add /
// SoftMax / MatMul. Attention is a central composition over primitives, so flash_attention and every other
// attention op run natively; the Graph lane recognizes the library's SDPA pattern as a lowering rule over
// consecutive listed ops (OneDnnGraphKernelExprLane.cpp, oneDnnCountSdpaChains).

// ── Row-family storage ───────────────────────────────────────────────────────
// Every family registers one row per storage type oneDNN computes for it on this host, and its
// primitive holds a call to the type of the row the call resolved (ResolvedProgramCall::operands /
// results) instead of restating a literal, so no registered row can name a type its primitive
// declines. A storage type's distance from native is the vendor's accuracy, a parity-test
// tolerance, never a narrower set. The sets come from kernelspec::oneDnnIsaHalfTypes (pool, norm,
// matmul, select, layout, batched gemm), from wideEltwiseStorage below (the activation, unary-math,
// binary-arithmetic, prelu, reduce and LRN rows; the activation rows further restricted by
// kOnednnActivationTable) or from oneDnnResampleRows (the resample rows: each image type oneDNN's
// resampling loads, paired with the op's own output type for it).

// The storage types a WIDE eltwise row is registered over on this host: FLOAT32, plus BFLOAT16 / HALF
// where oneDNN's has_data_type_support admits them (kernelspec::oneDnnIsaHalfTypes, DATA_TYPE: the
// check eltwise, binary, prelu, reduction and LRN run forward and backward) and this build compiled their
// native fix-up (vendorfixup::floatStorageCompiled). Those are the two checks
// OneDnnEltwisePrimitive::capability's activation and POW checks hold every call to
// (onednnUtils::isSupportedEltwiseType is kernelspec::oneDnnIsaComputes), so a host without the ISA
// or the scan registers no row capability() would decline on every call.
std::vector<DataType> wideEltwiseStorage() {
  std::vector<DataType> storage;
  for (DataType type : kernelspec::oneDnnIsaHalfTypes({DataType::FLOAT32}, kernelspec::OneDnnTypeCheck::DATA_TYPE))
    if (vendorfixup::floatStorageCompiled(type)) storage.push_back(type);
  return storage;
}

// The storage types an activation's forward (or, with `gradient`, backward) rows are registered
// over: wideEltwiseStorage() restricted to the mask kOnednnActivationTable holds for the activation,
// the mask capability() reads (onednnActivationForwardAllowed / onednnActivationBackwardAllowed). A
// FLOAT32-only activation therefore gets one row and a WIDE one a row per type this host computes.
std::vector<DataType> activationStorage(EpilogueActivation activation, bool gradient) {
  std::vector<DataType> storage;
  for (DataType type : wideEltwiseStorage())
    if (gradient ? onednnUtils::onednnActivationBackwardAllowed(activation, type)
                 : onednnUtils::onednnActivationForwardAllowed(activation, type))
      storage.push_back(type);
  return storage;
}

// The CAST/1 entry of a (from, to) pair: "reorder_<from>_to_<to>" from the two element names of the
// central table, lower-cased.
std::string castEntryName(DataType from, DataType to) {
  const auto lowered = [](DataType type) {
    std::string name = kernelspec::elementTypeInfo(type).name;
    for (char& c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return name;
  };
  return "reorder_" + lowered(from) + "_to_" + lowered(to);
}

// ── Declared vendor edges (VendorEdgeFacts.h; the vendor-op ruling of 2026-11-28) ────────────────
// What oneDNN 3.8.1's x64 eltwise kernels compute differently from native, read off
// src/cpu/x64/injectors/jit_uni_eltwise_injector.cpp and src/cpu/x64/jit_uni_eltwise.cpp (the backward kernel is
// diff_src = derivative(src) * diff_dst). A row runs the vendor op and declares these instead of overwriting them
// afterwards. Every list is the same for every storage a family registers: a fact that one storage's path alone
// shows names that storage (vendorEdgeFor). Both directions run with FTZ/DAZ clear (runEltwiseForward /
// runEltwiseBackward, mkldnnUtils.cpp's runShare), so an f32 subnormal is native's gradual underflow.
constexpr double kEdgeUnbounded = std::numeric_limits<double>::infinity();

// The bf16 store: AVX512_BF16's vcvtneps2bf16 reads a subnormal f32 as zero and flushes a subnormal result whatever
// MXCSR holds (Intel SDM, VCVTNEPS2BF16), so a BFLOAT16 result native keeps below FLT_MIN can be a zero.
VendorEdgeFact oneDnnBf16StoreFlush(VendorEdgeOperand operand) {
  return vendorEdgeOn(operand, vendorEdgeFor(DataType::BFLOAT16,
                                             vendorEdge(VendorEdgeKind::FLUSH_TO_ZERO, -kEdgeUnbounded, true,
                                                        kEdgeUnbounded, true,
                                                        static_cast<double>(std::numeric_limits<float>::min()),
                                                        false, "onednn-bf16-store-vcvtneps2bf16-denormals-as-zero")));
}

// The s32 -> bf16 reorder (CAST/1; onednnIdiomPrimitives.cpp's castPairRejection states the pair rule). The JIT
// kernel converts the integer to f32 with vcvtdq2ps (nearest even at 24 bits) and that f32 to bf16 with
// vcvtneps2bf16 (nearest even at 8 bits), where native rounds the integer once: to odd into f32, then to nearest
// even (types/round_to_odd.h:75-89, types/bfloat16.h:117-132). Only an integer f32 does not hold takes the first
// rounding, so the band is a source magnitude of at least 2^24 (the band holds float(x), and float(2^24 + 1) is
// 2^24). That rounding moves the value by at most half an f32 ULP, the figure, and the result is then native's
// bfloat16 value or its neighbour: 2^25 + 2^17 + 1 is 0x4c01 natively and 0x4c00 through the reorder.
std::vector<VendorEdgeFact> oneDnnInt32ToBf16CastEdges() {
  const double f32HoldsBelow = 16777216.0;  // 2^24
  return {vendorEdgeFor(DataType::BFLOAT16,
                        vendorEdge(VendorEdgeKind::ABSOLUTE, f32HoldsBelow, true, kEdgeUnbounded, true, 0.5, false,
                                   "onednn-reorder-s32-to-bf16-rounds-into-f32-then-into-bf16")),
          vendorEdgeFor(DataType::BFLOAT16,
                        vendorEdge(VendorEdgeKind::ABSOLUTE, -kEdgeUnbounded, true, -f32HoldsBelow, true, 0.5, false,
                                   "onednn-reorder-s32-to-bf16-rounds-into-f32-then-into-bf16"))};
}

// RELU (alpha = 0): relu_zero_ns_compute_vector_fwd is maxps(x, +0), which returns its second operand when either is
// NaN or both are zero: relu(NaN) is +0 where native keeps the NaN, relu(-0) is +0 where native keeps -0 (simdOps::RELU
// at cutoff 0: x < 0 ? 0 : x). `operand`: INPUT0 on the standalone row; NATIVE_OUTPUT on a matmul region, whose
// activation reads the matmul's own result and no operand of the call (native's relu output is a NaN or -0 exactly
// where its input was one).
std::vector<VendorEdgeFact> oneDnnReluEdges(VendorEdgeOperand operand) {
  return {vendorEdgeOn(operand, vendorEdge(VendorEdgeKind::NAN_NOT_PROPAGATED,
                                           "onednn-relu_zero_ns-maxps-nan-gives-plus-zero")),
          vendorEdgeOn(operand, vendorEdge(VendorEdgeKind::SIGNED_ZERO, 0.0, true, 0.0, true, 0.0, false,
                                           "onednn-relu_zero_ns-maxps-minus-zero-gives-plus-zero")),
          oneDnnBf16StoreFlush(operand)};
}

// CLAMP (relu6, hardtanh, clipbyvalue, and relu at a threshold other than +0): clip_compute_vector_fwd is
// minps(maxps(x, lo), hi), and maxps / minps each return their second operand when either is NaN or both are zero.
// Native compares x against each bound (clip_bound_words.h), returns x unless it is past one, and maps NaN by the
// descriptor's clampNan. They part in two places:
//   - a NaN x is lo on the vendor (maxps(NaN, lo) is lo, and minps(lo, hi) keeps it), where native returns lo
//     (LOW_BOUND), hi (relu6's HIGH_BOUND) or the NaN (ELEMENT): CLAMP_NAN_PICK at the call's CLAMP_LOW;
//   - a zero x at a zero bound comes back as the bound on the vendor, where native keeps x's sign: SIGNED_ZERO.
// Everywhere else both return x or the same bound. `operand` as for oneDnnReluEdges. A matmul region also states the
// NaN on PRE_ACTIVATION: under HIGH_BOUND native's output is hi, which no NATIVE_OUTPUT band tells apart from a finite
// element clamped to it.
std::vector<VendorEdgeFact> oneDnnClampEdges(VendorEdgeOperand operand) {
  std::vector<VendorEdgeFact> facts = {
      vendorEdgeOn(operand, vendorEdgeFigureFrom(VendorEdgeParam::CLAMP_LOW,
                                                 vendorEdge(VendorEdgeKind::CLAMP_NAN_PICK,
                                                            "onednn-clip-maxps-nan-gives-the-low-bound"))),
      vendorEdgeOn(VendorEdgeOperand::NATIVE_OUTPUT,
                   vendorEdge(VendorEdgeKind::SIGNED_ZERO, 0.0, true, 0.0, true, 0.0, false,
                              "onednn-clip-maxps-minps-zero-tie-gives-the-bound")),
      oneDnnBf16StoreFlush(operand)};
  if (operand == VendorEdgeOperand::NATIVE_OUTPUT)
    facts.push_back(vendorEdgeOn(VendorEdgeOperand::PRE_ACTIVATION,
                                 vendorEdgeFigureFrom(VendorEdgeParam::CLAMP_LOW,
                                                      vendorEdge(VendorEdgeKind::CLAMP_NAN_PICK,
                                                                 "onednn-clip-maxps-nan-pre-activation-gives-the-low-bound"))));
  return facts;
}

// LEAKY_RELU (lrelu): relu_compute_vector_fwd is x > 0 ? x : alpha * x with the float alpha onednnActivationAlgorithm
// passes; native is x < 0 ? alphaT * x : x (simdOps::LeakyRELU) with alphaT = T(alpha). They part at a zero of either
// sign, which the vendor multiplies by alpha (a negative alpha flips its sign), and on BFLOAT16 / HALF wherever the
// product is taken: alphaT is alpha rounded to the storage, the vendor's alpha is not. `operand` as for
// oneDnnReluEdges. Over a matmul region native's output has alpha's sign where the product was taken, so that form
// states the rounding over the whole line.
std::vector<VendorEdgeFact> oneDnnLeakyReluEdges(VendorEdgeOperand operand) {
  const bool region = operand == VendorEdgeOperand::NATIVE_OUTPUT;
  const double productHi = region ? kEdgeUnbounded : 0.0;
  return {vendorEdgeOn(operand, vendorEdge(VendorEdgeKind::SIGNED_ZERO, 0.0, true, 0.0, true, 0.0, false,
                                           "onednn-relu-alpha-times-zero-takes-alphas-sign")),
          vendorEdgeOn(operand, vendorEdgeFor(DataType::BFLOAT16,
                                              vendorEdge(VendorEdgeKind::PARAMETER_ROUNDING, -kEdgeUnbounded, true,
                                                         productHi, region, 1.0, false,
                                                         "onednn-relu-float-alpha-vs-bf16-alpha"))),
          vendorEdgeOn(operand, vendorEdgeFor(DataType::HALF,
                                              vendorEdge(VendorEdgeKind::PARAMETER_ROUNDING, -kEdgeUnbounded, true,
                                                         productHi, region, 1.0, false,
                                                         "onednn-relu-float-alpha-vs-half-alpha"))),
          oneDnnBf16StoreFlush(operand)};
}

// HARD_SIGMOID (hardsigmoid): hardsigmoid_compute_vector_fwd is maxps(minps(0.2f * x + 0.5f, 1), 0) -- a mulps and
// an addps, each rounded in FLOAT32, then the clamp, then one store to the storage. Native is
// sd_min(1, sd_max(0, T(0.2f) * x + T(0.5f))) (simdOps::HardSigmoid), whose sd_max / sd_min return a NaN operand.
//   - A NaN x: minps(NaN, 1) is 1 on the vendor, where native keeps the NaN: NAN_NOT_PROPAGATED.
//   - FLOAT32: the same two roundings in the same order, and both clamps agree on every number (0.2f * x + 0.5f is
//     never -0): native's value.
//   - BFLOAT16 / HALF: native's T(0.2f) is 0.2f rounded to the storage (|T(0.2f) - 0.2f| <= u / 16, u the storage's
//     unit), and with 16-bit arithmetic its product and its sum each round to the storage (<= 0.1 u |x| and <= u / 2);
//     the vendor's one store rounds by <= u / 2. Clamping is 1-Lipschitz, so |vendor - native| <=
//     (u / 16 + 0.1 u) |x| + u <= 1.25 u max(1, |x|): ABSOLUTE with the figure 1.25 u / 2^-23 (HALF 1.25 * 2^13,
//     BFLOAT16 1.25 * 2^16). The result lies in [0, 1] and is never a FLOAT32 subnormal (a nonzero
//     0.2f * x + 0.5f is at least 2^-25), so the bf16 store flushes nothing.
std::vector<VendorEdgeFact> oneDnnHardSigmoidEdges() {
  return {vendorEdge(VendorEdgeKind::NAN_NOT_PROPAGATED, "onednn-hardsigmoid-minps-nan-gives-one"),
          vendorEdgeFor(DataType::HALF, vendorEdge(VendorEdgeKind::ABSOLUTE, -kEdgeUnbounded, true, kEdgeUnbounded,
                                                   true, 1.25 * 8192.0, false,
                                                   "onednn-hardsigmoid-f32-affine-vs-half-rounded-affine")),
          vendorEdgeFor(DataType::BFLOAT16, vendorEdge(VendorEdgeKind::ABSOLUTE, -kEdgeUnbounded, true,
                                                       kEdgeUnbounded, true, 1.25 * 65536.0, false,
                                                       "onednn-hardsigmoid-f32-affine-vs-bf16-rounded-affine"))};
}

// The exp flush. exp_compute_vector_fwd evaluates 2 * 2^(n-1) * p(r), n = floor(x * log2(e) + 0.5), building 2^(n-1)
// in the exponent field: once n - 1 <= -127 (x < -125.5 / log2(e) = -86.989) the field is 0 and the lane is exactly 0
// (x < ln FLT_MIN = -87.337 is masked to 0 as well), where native's sd_exp keeps e^max(x, -88) (e^-87 = 1.6458e-38,
// e^-88 = 6.0546e-39). Every exp-built vendor factor shares it: eltwise_exp itself, eltwise_logistic's exp(-|x|),
// eltwise_swish's logistic(alpha * x), eltwise_elu_bp's alpha * exp(s) and eltwise_soft_relu_bp's logistic. The flush
// facts cover x <= -86, a unit above the flush, where native's factor is at most e^-86. At the other end minps clamps
// x at ln FLT_MAX, where 2 * 2^127 * p(0) overflows to +inf. minps also returns ln FLT_MAX for a NaN x, so exp(NaN) is
// +inf, and logistic's e / (e + 1) is then inf / inf, NaN again: sigmoid, swish and softplus_bp carry a NaN through.
constexpr double kOneDnnExpFlushTop = -86.0;

// The largest magnitude native's exp-built factor reaches on the flush band, e^-86, with room for two 16-bit storage
// roundings of native's own steps (BFLOAT16, 2^-8 relative each: the factor and the product it enters).
double oneDnnExpFlushFactor() { return std::exp(kOneDnnExpFlushTop) * (1.0 + std::ldexp(1.0, -6)); }

// SIGMOID (eltwise_logistic): logistic_compute_vector_fwd returns d = e / (e + 1) on x < 0 and 1 - d on x >= 0, e the
// flushed exp(-|x|) above. Below the flush the vendor returns +0 where native's sd_sigmoid (1 / (1 + sd_exp(-x)) in
// float, rounded to T once) keeps a value <= e^-86. Above it nothing cancels (1 - d lies in [1/2, 1] on x >= 0), and
// past 86.989 both sides are exactly 1. `operand` as for oneDnnReluEdges: over a matmul region native's output is that
// small value itself, so the form reads the whole line of it.
std::vector<VendorEdgeFact> oneDnnSigmoidEdges(VendorEdgeOperand operand) {
  const double top = operand == VendorEdgeOperand::INPUT0 ? kOneDnnExpFlushTop : kEdgeUnbounded;
  return {vendorEdgeOn(operand, vendorEdge(VendorEdgeKind::FLUSH_TO_ZERO, -kEdgeUnbounded, true, top, true,
                                           oneDnnExpFlushFactor(), false,
                                           "onednn-logistic-exp-exponent-field-zero-below-minus-86.989")),
          oneDnnBf16StoreFlush(operand)};
}

// EXP (eltwise_exp, exp_compute_vector_fwd itself): the flush (+0 where native keeps e^max(x, -88)); the cap, where
// native's sd_exp clamps its argument at 88 and returns e^88 = 1.6516363e38 for every x >= 88, +inf included, and the
// vendor clamps at ln FLT_MAX = 88.72284 (e^x up to it, +inf from it); and the NaN (+inf on the vendor). HALF: the
// vendor computes in FLOAT32 and its store rounds e^x >= 65520 (x >= 11.0901) to +inf, where sd_exp<float16> caps at
// 65504. BFLOAT16 holds e^88; the cap's figure leaves room for its store rounding (2^-8 relative).
std::vector<VendorEdgeFact> oneDnnExpEdges() {
  const double cap = static_cast<double>(static_cast<float>(std::exp(88.0))) * (1.0 - std::ldexp(1.0, -8));
  return {vendorEdge(VendorEdgeKind::NAN_NOT_PROPAGATED, "onednn-exp-minps-nan-gives-ln-flt-max-then-plus-inf"),
          vendorEdge(VendorEdgeKind::FLUSH_TO_ZERO, -kEdgeUnbounded, true, kOneDnnExpFlushTop, true,
                     oneDnnExpFlushFactor(), false, "onednn-exp-exponent-field-zero-below-minus-86.989"),
          vendorEdge(VendorEdgeKind::OVERFLOW_CAP, 88.0, true, kEdgeUnbounded, true, cap, false,
                     "onednn-exp-clamps-at-ln-flt-max-where-sd_exp-caps-at-88"),
          vendorEdgeFor(DataType::HALF, vendorEdge(VendorEdgeKind::OVERFLOW_CAP, 11.0, true, kEdgeUnbounded, true,
                                                   65504.0, false,
                                                   "onednn-exp-f32-result-overflows-the-half-store-at-11.09")),
          oneDnnBf16StoreFlush(VendorEdgeOperand::INPUT0)};
}

// SILU, GELU_SIGMOID and SWISH (eltwise_swish): swish_compute_vector_fwd is x * logistic(R), R = x * k in FLOAT32, k
// the vendor's float alpha (1, 1.702f, or SWISH's beta). Below the flush the logistic is +0 and the vendor returns
// x * 0, a signed zero for a finite x and NaN for an infinite one, where native's factor sigmoid(T(k) * x) is
// positive (k = 1, x = -87: -1.4318560e-36; x = -1e30: about -6.05e-9 off sd_exp's clamp). Native's argument is
// within 2^-7 of the vendor's (k and the product each rounded to a 16-bit storage at most), so its factor is <= e^-86
// wherever the vendor's is flushed: FLUSHED_FACTOR, stated over the whole line because the band in x depends on k.
// Elsewhere the logistic is direct and the product one rounding. `region`: the matmul region form, whose activation
// reads the pre-activation, and whose bf16 store is native's output's.
std::vector<VendorEdgeFact> oneDnnSwishEdges(bool region) {
  return {vendorEdgeOn(region ? VendorEdgeOperand::PRE_ACTIVATION : VendorEdgeOperand::INPUT0,
                       vendorEdge(VendorEdgeKind::FLUSHED_FACTOR, -kEdgeUnbounded, true, kEdgeUnbounded, true,
                                  oneDnnExpFlushFactor(), false, "onednn-swish-logistic-flushed-below-r-minus-86.989")),
          oneDnnBf16StoreFlush(region ? VendorEdgeOperand::NATIVE_OUTPUT : VendorEdgeOperand::INPUT0)};
}

// The forward rows' declared edges (activationRow): RELU's, CLAMP's, LEAKY_RELU's, HARD_SIGMOID's and the exp flush
// family's (SIGMOID, EXP, SILU / GELU_SIGMOID / SWISH); every other activation's are still its fix-up's.
std::vector<VendorEdgeFact> oneDnnActivationEdges(EpilogueActivation activation) {
  if (activation == EpilogueActivation::RELU) return oneDnnReluEdges(VendorEdgeOperand::INPUT0);
  if (activation == EpilogueActivation::HARD_SIGMOID) return oneDnnHardSigmoidEdges();
  if (activation == EpilogueActivation::CLAMP) return oneDnnClampEdges(VendorEdgeOperand::INPUT0);
  if (activation == EpilogueActivation::LEAKY_RELU) return oneDnnLeakyReluEdges(VendorEdgeOperand::INPUT0);
  if (activation == EpilogueActivation::SIGMOID) return oneDnnSigmoidEdges(VendorEdgeOperand::INPUT0);
  if (activation == EpilogueActivation::EXP) return oneDnnExpEdges();
  if (activation == EpilogueActivation::SILU || activation == EpilogueActivation::GELU_SIGMOID ||
      activation == EpilogueActivation::SWISH)
    return oneDnnSwishEdges(false);
  return {};
}

// The gradient rows' declared edges (activationGradientRow).
//   - relu_bp (RELU, alpha = 0): relu_compute_vector_bwd's factor is s > 0 ? 1 : 0, then times dLdz; native is
//     x > 0 ? dLdz : +0. For x <= 0 the vendor's 0 * dLdz is -0 at a negative dLdz and NaN at a non-finite one; a
//     NaN x fails s > 0 on both sides, and the vendor's product is again its own.
//   - hardsigmoid_bp: hardsigmoid_compute_vector_bwd forms v = 0.2f * x + 0.5f (a multiply and an add, each rounded)
//     and takes the factor 0.2f where 0 < v < 1, else 0, then times dLdz; native's factor is T(0.2f) on the CLOSED
//     interval -2.5 <= x <= 2.5 (ops.h HardSigmoidDerivative) and dLdz * T(0) outside, which the vendor matches.
//     Within 2^-19 inside either end (v rounds to 0 or 1 there: 2^-22 / 0.2f < 2^-19 covers both roundings) the
//     vendor may count x outside: 0, or 0.2f * dLdz, and 0 times a non-finite dLdz is NaN. A NaN x fails both of the
//     vendor's compares and takes 0.2f. BFLOAT16 / HALF: native multiplies by T(0.2f), the vendor by the float
//     0.2f (one storage unit apart, relatively).
//   - CLAMP (relu6_bp: native's OPEN interval, clampNan HIGH_BOUND; hardtanh_bp: its CLOSED one, ELEMENT):
//     clip_compute_vector_bwd takes the factor 1, then 0 where s > hi and 0 where s <= lo -- the interval (lo, hi] --
//     and multiplies dLdz by it; native passes dLdz inside its interval and writes +0 outside it
//     (legacy_helper.cpp relu6Derivative_ / hardTanhDerivative_). At x == lo the vendor's factor is 0 (relu6_bp
//     agrees up to the zero's sign, hardtanh_bp passes dLdz) and at x == hi it is 1 (hardtanh_bp agrees, relu6_bp
//     writes +0): a pick at each bound with interior derivative 1. At and outside the bounds the vendor's
//     0 * dLdz is -0 at a negative dLdz and NaN at a non-finite one, where native writes +0. A NaN x fails every
//     compare and takes the factor 1, where native writes +0.
//   - LEAKY_RELU (lrelu_bp): relu_compute_vector_bwd's factor is s > 0 ? 1 : alpha with the float alpha, then times
//     dLdz; native is x < 0 ? alphaT * dLdz : dLdz (legacy_helper.cpp leakyReluDerivative_, alphaT = T(alpha)). At
//     x == +-0 the vendor gives alpha * dLdz where native passes dLdz (a pick whose interior derivative is the call's
//     alpha; alpha times a non-finite dLdz is the vendor's own), a NaN x takes alpha on the vendor and 1 on native, and
//     on BFLOAT16 / HALF a negative x's product is taken with the float alpha where native rounds it to the storage.
//   - ELU (elu_bp): elu_compute_vector_bwd's factor is s > 0 ? 1 : alpha * exp(s) with the float alpha, then times
//     dLdz; native is x >= 0 ? dLdz : (dLdz * alphaT) / sd_exp(-x) (activation_gradients.h elu). At x == +-0 the
//     vendor gives alpha * dLdz where native passes dLdz (a pick at the call's alpha; alpha times a non-finite dLdz is
//     the vendor's own). Below the exp flush the vendor's factor is 0 where native's quotient, its float product
//     finite, is at most FLT_MAX * e^-86, and that zero times a non-finite dLdz is the vendor's own. A NaN x takes
//     exp(NaN) = +inf on the vendor. On BFLOAT16 / HALF a negative x's product is taken with the float alpha. Native
//     forms dLdz * alphaT first and overflows where |dLdz * alpha| > FLT_MAX while the vendor's dLdz * (alpha * e^x)
//     stays finite: that is native's rounding, not the vendor's, and no fact excuses it.
//   - SOFTPLUS (softplus_bp): soft_relu_compute_vector_bwd is logistic(x) at alpha = 1, times dLdz; native is
//     dLdz / (1 + sd_exp(-x)) (activation_gradients.h softPlus). Below the exp flush the vendor's logistic is 0, so it
//     returns dLdz * 0 where native's |dLdz| / (1 + e^-x) is at most |dLdz| e^-86 (FLUSHED_FACTOR), and the zero times a
//     non-finite dLdz is the vendor's own. Past 86.989 both factors are exactly 1, and a NaN x is NaN on both.
std::vector<VendorEdgeFact> oneDnnActivationGradientEdges(EpilogueActivation activation) {
  if (activation == EpilogueActivation::CLAMP)
    return {vendorEdgeBetween(VendorEdgeParam::CLAMP_LOW, VendorEdgeParam::CLAMP_LOW,
                              vendorEdge(VendorEdgeKind::BOUNDARY_PICK, -kEdgeUnbounded, true, kEdgeUnbounded, true,
                                         1.0, true, "onednn-clip-bwd-s-le-alpha-takes-factor-zero-at-the-low-bound")),
            vendorEdgeBetween(VendorEdgeParam::CLAMP_HIGH, VendorEdgeParam::CLAMP_HIGH,
                              vendorEdge(VendorEdgeKind::BOUNDARY_PICK, -kEdgeUnbounded, true, kEdgeUnbounded, true,
                                         1.0, true, "onednn-clip-bwd-s-gt-beta-keeps-factor-one-at-the-high-bound")),
            vendorEdgeBetween(VendorEdgeParam::VALUE, VendorEdgeParam::CLAMP_LOW,
                              vendorEdge(VendorEdgeKind::SIGNED_ZERO, -kEdgeUnbounded, true, kEdgeUnbounded, true,
                                         0.0, false, "onednn-clip-bwd-zero-factor-times-negative-dldz-at-or-below-low")),
            vendorEdgeBetween(VendorEdgeParam::CLAMP_HIGH, VendorEdgeParam::VALUE,
                              vendorEdge(VendorEdgeKind::SIGNED_ZERO, -kEdgeUnbounded, true, kEdgeUnbounded, true,
                                         0.0, false, "onednn-clip-bwd-zero-factor-times-negative-dldz-at-or-above-high")),
            vendorEdgeBetween(VendorEdgeParam::VALUE, VendorEdgeParam::CLAMP_LOW,
                              vendorEdge(VendorEdgeKind::NONFINITE_GRADIENT, -kEdgeUnbounded, true, kEdgeUnbounded,
                                         true, 0.0, true,
                                         "onednn-clip-bwd-zero-factor-times-nonfinite-dldz-at-or-below-low")),
            vendorEdgeBetween(VendorEdgeParam::CLAMP_HIGH, VendorEdgeParam::VALUE,
                              vendorEdge(VendorEdgeKind::NONFINITE_GRADIENT, -kEdgeUnbounded, true, kEdgeUnbounded,
                                         true, 0.0, true,
                                         "onednn-clip-bwd-factor-times-nonfinite-dldz-at-or-above-high")),
            vendorEdge(VendorEdgeKind::NAN_NOT_PROPAGATED, "onednn-clip-bwd-nan-src-takes-factor-one"),
            oneDnnBf16StoreFlush(VendorEdgeOperand::INPUT0)};
  if (activation == EpilogueActivation::LEAKY_RELU)
    return {vendorEdgeFigureFrom(VendorEdgeParam::ACTIVATION_ALPHA,
                                 vendorEdge(VendorEdgeKind::BOUNDARY_PICK, 0.0, true, 0.0, true, 0.0, true,
                                            "onednn-relu-bwd-s-gt-0-fails-at-zero-takes-factor-alpha")),
            vendorEdge(VendorEdgeKind::NONFINITE_GRADIENT, 0.0, true, 0.0, true, 0.0, true,
                       "onednn-relu-bwd-alpha-times-nonfinite-dldz-at-zero"),
            vendorEdge(VendorEdgeKind::NAN_NOT_PROPAGATED, "onednn-relu-bwd-nan-src-takes-factor-alpha"),
            vendorEdgeFor(DataType::BFLOAT16, vendorEdge(VendorEdgeKind::PARAMETER_ROUNDING, -kEdgeUnbounded, true,
                                                         0.0, false, 1.0, false,
                                                         "onednn-relu-bwd-float-alpha-vs-bf16-alpha")),
            vendorEdgeFor(DataType::HALF, vendorEdge(VendorEdgeKind::PARAMETER_ROUNDING, -kEdgeUnbounded, true, 0.0,
                                                     false, 1.0, false, "onednn-relu-bwd-float-alpha-vs-half-alpha")),
            oneDnnBf16StoreFlush(VendorEdgeOperand::INPUT0)};
  if (activation == EpilogueActivation::RELU)
    return {vendorEdge(VendorEdgeKind::NAN_NOT_PROPAGATED, "onednn-relu-bwd-nan-src-takes-factor-zero"),
            vendorEdge(VendorEdgeKind::SIGNED_ZERO, -kEdgeUnbounded, true, 0.0, true, 0.0, false,
                       "onednn-relu-bwd-zero-factor-times-negative-dldz"),
            vendorEdge(VendorEdgeKind::NONFINITE_GRADIENT, -kEdgeUnbounded, true, 0.0, true, 0.0, true,
                       "onednn-relu-bwd-zero-factor-times-nonfinite-dldz"),
            oneDnnBf16StoreFlush(VendorEdgeOperand::INPUT0)};
  if (activation == EpilogueActivation::HARD_SIGMOID) {
    const double edge = std::ldexp(1.0, -19);
    const double factor = static_cast<double>(0.2f);
    return {vendorEdge(VendorEdgeKind::BOUNDARY_PICK, -2.5, true, -2.5 + edge, true, factor, true,
                       "onednn-hardsigmoid-bwd-v-rounds-to-zero-inside-minus-2.5"),
            vendorEdge(VendorEdgeKind::BOUNDARY_PICK, 2.5 - edge, true, 2.5, true, factor, true,
                       "onednn-hardsigmoid-bwd-v-rounds-to-one-inside-2.5"),
            vendorEdge(VendorEdgeKind::NONFINITE_GRADIENT, -2.5, true, -2.5 + edge, true, 0.0, true,
                       "onednn-hardsigmoid-bwd-zero-factor-times-nonfinite-dldz-at-minus-2.5"),
            vendorEdge(VendorEdgeKind::NONFINITE_GRADIENT, 2.5 - edge, true, 2.5, true, 0.0, true,
                       "onednn-hardsigmoid-bwd-zero-factor-times-nonfinite-dldz-at-2.5"),
            vendorEdge(VendorEdgeKind::NAN_NOT_PROPAGATED, "onednn-hardsigmoid-bwd-nan-src-takes-factor-0.2f"),
            vendorEdgeFor(DataType::BFLOAT16, vendorEdge(VendorEdgeKind::PARAMETER_ROUNDING, -2.5, true, 2.5, true,
                                                         1.0, false, "onednn-hardsigmoid-bwd-float-0.2f-vs-bf16-0.2f")),
            vendorEdgeFor(DataType::HALF, vendorEdge(VendorEdgeKind::PARAMETER_ROUNDING, -2.5, true, 2.5, true, 1.0,
                                                     false, "onednn-hardsigmoid-bwd-float-0.2f-vs-half-0.2f")),
            oneDnnBf16StoreFlush(VendorEdgeOperand::INPUT0)};
  }
  if (activation == EpilogueActivation::ELU) {
    const double flushed = static_cast<double>(std::numeric_limits<float>::max()) * oneDnnExpFlushFactor();
    return {vendorEdgeFigureFrom(VendorEdgeParam::ACTIVATION_ALPHA,
                                 vendorEdge(VendorEdgeKind::BOUNDARY_PICK, 0.0, true, 0.0, true, 0.0, true,
                                            "onednn-elu-bwd-s-gt-0-fails-at-zero-takes-alpha-exp-0")),
            vendorEdge(VendorEdgeKind::NONFINITE_GRADIENT, 0.0, true, 0.0, true, 0.0, true,
                       "onednn-elu-bwd-alpha-times-nonfinite-dldz-at-zero"),
            vendorEdge(VendorEdgeKind::FLUSH_TO_ZERO, -kEdgeUnbounded, true, kOneDnnExpFlushTop, true, flushed, false,
                       "onednn-elu-bwd-alpha-exp-flushed-below-minus-86.989"),
            vendorEdge(VendorEdgeKind::NONFINITE_GRADIENT, -kEdgeUnbounded, true, kOneDnnExpFlushTop, true, 0.0, true,
                       "onednn-elu-bwd-flushed-factor-times-nonfinite-dldz"),
            vendorEdge(VendorEdgeKind::NAN_NOT_PROPAGATED, "onednn-elu-bwd-nan-src-exp-gives-plus-inf"),
            vendorEdgeFor(DataType::BFLOAT16, vendorEdge(VendorEdgeKind::PARAMETER_ROUNDING, -kEdgeUnbounded, true,
                                                         0.0, false, 1.0, false,
                                                         "onednn-elu-bwd-float-alpha-vs-bf16-alpha")),
            vendorEdgeFor(DataType::HALF, vendorEdge(VendorEdgeKind::PARAMETER_ROUNDING, -kEdgeUnbounded, true, 0.0,
                                                     false, 1.0, false, "onednn-elu-bwd-float-alpha-vs-half-alpha")),
            oneDnnBf16StoreFlush(VendorEdgeOperand::INPUT0)};
  }
  if (activation == EpilogueActivation::SOFTPLUS)
    return {vendorEdge(VendorEdgeKind::FLUSHED_FACTOR, -kEdgeUnbounded, true, kOneDnnExpFlushTop, true,
                       oneDnnExpFlushFactor(), true, "onednn-soft-relu-bwd-logistic-flushed-below-minus-86.989"),
            vendorEdge(VendorEdgeKind::NONFINITE_GRADIENT, -kEdgeUnbounded, true, kOneDnnExpFlushTop, true, 0.0, true,
                       "onednn-soft-relu-bwd-flushed-logistic-times-nonfinite-dldz"),
            oneDnnBf16StoreFlush(VendorEdgeOperand::INPUT0)};
  return {};
}

// ── ELEMENTWISE/1 (activation) rows ─────────────────────────────────────────
// RELU,
// CLAMP, LEAKY_RELU, HARD_SIGMOID (pure affine + clamp) are exact; EXP/MISH/
// LOG_SIGMOID/GELU_TANH/SILU/GELU_SIGMOID/SOFTPLUS/ELU/TANH/SIGMOID declare
// approximateTranscendental, a report fact that parity tests compare under the
// vendor's tolerance. Every entry gets the "onednn_shape"="activation" literal
// so the shared eltwise primitive routes to the activation decode path. A row
// registers once per storage type activationStorage() names for its activation
// (the types kOnednnActivationTable allows that this host computes): FLOAT32,
// plus BFLOAT16 / HALF where this host computes them, for every activation.
ProgramApiMapping activationRow(const char* entry, EpilogueActivation activation, bool approximate,
                                DataType storage) {
  ProgramApiMapping mapping =
      kernelspec::elementwiseRegionMapping(kElementwiseApi, entry, 1, storage, activation, approximate);
  // An approximate row's transcendental leaves are oneDNN's own JIT kernels, whose declared bounds
  // TranscendentalUlpBounds.h states under ONEDNN_ELTWISE (exp's single-constant ln2 reduction is the one
  // figure above the policy default: a tracked vendor gap, ADR-0157 "Numerics").
  if (approximate) mapping.transcendentalEvaluator = kernelspec::TranscendentalEvaluator::ONEDNN_ELTWISE;
  mapping.vendorEdges = oneDnnActivationEdges(activation);
  return withLiteral(mapping, "onednn_shape", programText("onednn_shape", "activation"));
}

// ── UNARY_MATH rows ──────────────────────────────────────────────────────────
// SQUARE/CUBE/RECIPROCAL (constant-exponent POW idioms), SQRT, ABS, NEG,
// RINT (dnnl eltwise_round, half to even): each proved exact over its whole
// FLOAT32 domain (no domain scan). Each row
// attaches its own dnnl algorithm/alpha/beta as literals the shared primitive
// reads back (onednnPrimitives.cpp's unaryAlgorithmByName) -- no central
// decode of the classifier's own unary attribute is needed. `exponent`
// defaults to 0.0 (ignored) for every op except ExprOp::POW, where it is the
// SECOND required match alongside `op` itself (classifyUnaryMathDispatch,
// RowDispatch.h): square=2.0, cube=3.0, reciprocal=-1.0, rsqrt=-0.5. Only
// reciprocal is a row of this shape (dnnl's eltwise_pow, alpha=1.0, beta=-1.0,
// which is alpha / x); square and cube are integerPowRow below. rsqrt has no
// row: dnnl has no single primitive that computes native's 1 / sd_sqrt(x)
// (eltwise_pow at beta=-0.5 is a general power -- pow(-0, -0.5) is +inf where
// 1 / sqrt(-0) is -inf, and it rounds once where native rounds twice), and
// chaining eltwise_sqrt into eltwise_pow(beta=-1) is two vendor calls for one
// op, so every rsqrt call runs the native op.
ProgramApiMapping unaryRow(DataType storage, const char* entry, kernelspec::ExprOp op, const char* alg, double alpha,
                           double beta, double exponent = 0.0) {
  ProgramApiMapping mapping =
      kernelspec::unaryElementwiseMapping(kElementwiseApi, entry, 1, op, storage, storage, false, exponent);
  mapping = withLiteral(mapping, "onednn_shape", programText("onednn_shape", "unary_math"));
  mapping = withLiteral(mapping, "onednn_alg", programText("onednn_alg", alg));
  mapping = withLiteral(mapping, "onednn_alpha", programReals("onednn_alpha", {alpha}));
  mapping = withLiteral(mapping, "onednn_beta", programReals("onednn_beta", {beta}));
  // NEG (eltwise_linear(-1, -0): one fma) and ABS (eltwise_abs: andps) are native's sign flip and sign clear at every
  // value under gradual underflow; a NaN's sign or payload is no part of their VALUE_COMPUTE contract (ADR-0154).
  // Only the bf16 store differs.
  if (op == kernelspec::ExprOp::NEG || op == kernelspec::ExprOp::ABS)
    mapping.vendorEdges = {oneDnnBf16StoreFlush(VendorEdgeOperand::INPUT0)};
  return mapping;
}

// UNARY_MATH, integer-exponent POW via repeated multiplication (ADR-0159 Section 3a):
// square (exponent=2.0, 1 step) and cube (exponent=3.0, 2 steps) share ONE vendor
// primitive -- dnnl::binary(binary_mul), with (steps - 1) binary_mul post-ops chained on -- never
// dnnl's own eltwise_square or eltwise_pow algorithm. kernelspec::integerPowMultiplySteps
// (RowDispatch.h) is the one SHARED place that knows repeated multiplication, not a general power
// algorithm, is what native's simdOps::Square/Cube compute; binding an integer-exponent POW row
// to a vendor's general pow primitive risks exactly the 36/256 1-ulp divergence measured for
// oneDNN's eltwise_pow at beta=3 (see classifyUnaryMathDispatch's RowDispatch.h doc comment).
// Every other delegation backend with a binary multiply primitive can register the identical row
// shape through the same shared helper instead of re-deriving (or worse, assuming) its own
// pow-vs-multiply exactness. "onednn_shape"="unary_math_multiply" routes OneDnnEltwisePrimitive to
// buildIntegerPowMultiply/runIntegerPowMultiply (onednnPrimitives.cpp) instead of the
// single-algorithm eltwise path above; "pow_multiply_steps" carries the step count.
ProgramApiMapping integerPowRow(DataType storage, const char* entry, double exponent) {
  const int steps = kernelspec::integerPowMultiplySteps(exponent);
  ProgramApiMapping mapping = kernelspec::unaryElementwiseMapping(kElementwiseApi, entry, 1, kernelspec::ExprOp::POW,
                                                                  storage, storage, false, exponent);
  mapping = withLiteral(mapping, "onednn_shape", programText("onednn_shape", "unary_math_multiply"));
  mapping = withLiteral(mapping, "pow_multiply_steps",
                        kernelspec::programInts("pow_multiply_steps", {static_cast<LongType>(steps)}));
  return mapping;
}

// ── ELEMENTWISE_BINARY/1 ACTIVATION_GRADIENT rows ───────────────────────────
// RELU (relu_bp), CLAMP (relu6_bp HIGH_BOUND, hardtanh_bp ELEMENT),
// LEAKY_RELU (lrelu_bp), SOFTPLUS (softplus_bp), HARD_SIGMOID
// (hardsigmoid_bp), ELU (elu_bp), SIGMOID (sigmoid_bp), TANH (tanh_bp), SILU
// (silu_bp) and GELU_SIGMOID (fused_gelu_bp), each on every storage type this
// host computes: the oneDNN activation-gradient kernels. Their pick edges
// (x == 0 of either sign, a NaN x, the clamp bounds -- ADR-0159 G2/G3) are
// declared on the row (oneDnnActivationGradientEdges: relu_bp, relu6_bp /
// hardtanh_bp at the call's own bounds, lrelu_bp at the call's own alpha,
// hardsigmoid_bp); never a decline.
// SOFTPLUS/ELU's own dnnl eltwise_backward kernel re-evaluates exp() with
// its own JIT polynomial on every OTHER (interior) element too -- the same
// approximateTranscendental gap the forward eltwise_soft_relu/eltwise_elu
// rows below already declare -- so these two gradient rows need the SAME
// permission their forward counterparts require; HARD_SIGMOID's derivative
// is pure affine/clamp (no transcendental), matching forward HARD_SIGMOID's
// own `false`. SELU is not a row here: dnnl has no matching eltwise
// algorithm for its own piecewise lambda/alpha*expm1 shape, and selu_bp is
// eltwise_backward plus a trailing scale (two vendor calls for one op), so
// selu and selu_bp run natively. ELU/HARD_SIGMOID's own rows
// cover every dtype+direction elu.cpp/hardsigmoid.cpp served, so both files
// are deleted; SOFTPLUS's rows cover softplus.cpp's full BFLOAT16/HALF/FLOAT32
// range in both directions (softplus.cpp deleted).
ProgramApiMapping activationGradientRow(const char* entry, EpilogueActivation activation, bool approximate,
                                        DataType storage) {
  ProgramApiMapping mapping =
      kernelspec::activationGradientMapping(kElementwiseApi, entry, 1, storage, activation, approximate);
  // The backward kernels re-evaluate the forward transcendental with the same JIT polynomials (see activationRow).
  if (approximate) mapping.transcendentalEvaluator = kernelspec::TranscendentalEvaluator::ONEDNN_ELTWISE;
  mapping.vendorEdges = oneDnnActivationGradientEdges(activation);
  return mapping;
}

// ── REDUCE/1 rows ────────────────────────────────────────────────────────────
// Mirrors reductions.cpp's oneDnnReduceMappings() exactly. No MAX/MIN entries
// (NaN-order ambiguity, same reasoning reductions.cpp documented).
std::vector<ProgramApiMapping> reduceMappings() {
  // One row per storage type this CPU computes: dnnl::reduction accumulates a 16-bit source in f32 and
  // rounds the result once into its storage, native's f32 accumulator; the summation order is the
  // vendor's (a fold-order difference the parity tests hold to the envelope).
  std::vector<ProgramApiMapping> out;
  for (DataType storage : wideEltwiseStorage()) {
    out.push_back(kernelspec::reduceRegionMapping(kReduceApi, "reduction_sum", 1, storage,
                                                  kernelspec::ReduceMonoid::SUM,
                                                  kernelspec::ReduceFinalizeShape::IDENTITY));
    out.push_back(kernelspec::reduceRegionMapping(kReduceApi, "reduction_mean", 1, storage,
                                                  kernelspec::ReduceMonoid::SUM,
                                                  kernelspec::ReduceFinalizeShape::DIVIDE_BY_COUNT));
    out.push_back(kernelspec::reduceRegionMapping(kReduceApi, "reduction_mul", 1, storage,
                                                  kernelspec::ReduceMonoid::PROD,
                                                  kernelspec::ReduceFinalizeShape::IDENTITY));
  }
  return out;
}

// ── POOL/1 rows ──────────────────────────────────────────────────────────────
// Max and average pooling, forward and backward, at any spatial rank and
// dilation: dnnl's pooling primitive takes the region's dilations directly
// (onednnPrimitives.cpp buildPool), and the primitive's capability() admits
// spatial rank 2 or 3. A fixed-rank tuple would also pin unit dilations
// (windowRegionMapping), which only oneDNN Graph's AvgPool op needs -- it has
// no dilation attribute -- so these tuples leave the rank open. The average
// tuples differ only in the divisor rule (include/exclude padding). Forward
// rows loop over kernelspec::oneDnnIsaHalfTypes({FLOAT32}) -- FLOAT32
// unconditionally, BFLOAT16/HALF only where this host's effective CPU ISA
// computes them, mirroring onednnConvolution.cpp's own identical HALF/BFLOAT16
// row-widening idiom -- because buildPool runs the forward primitive at the
// operand's own storage type. Backward rows claim FLOAT32, HALF and BFLOAT16
// on every ISA: buildPoolBackward stages HALF/BFLOAT16 operands to and from
// f32 with the framework's own exact casts, so no 16-bit oneDNN arithmetic or
// reorder runs. DOUBLE is deliberately NOT in either list: oneDNN's CPU
// pooling implementation list (oneDNN-3.8.1/src/cpu/cpu_pooling_list.cpp)
// registers no f64 kernel for pooling_forward or pooling_backward at all
// (only f32/bf16/f16/f8_e5m2/f8_e4m3/s32/s8/u8), so a DOUBLE row here would
// claim a build dnnl_pooling_forward_primitive_desc_create always refuses --
// a measured vendor fact, not an unprobed assumption; see
// poolAdmissionRejection's matching defense-in-depth decline below.
// A pool tuple's `.compute` is not read: windowRegionMapping derives the pool's compute type from `.storage` (pooling
// ADR 0181 rule 2: AccT for every backward and average, storage for a max forward) and gives a pool tuple no
// accumulator slot (`types[2]` is `unknown`, RowDispatch.h's WindowRegionTuple doc). The widening lives inside the
// primitive: buildPoolBackward
// (onednnPrimitives.cpp) runs HALF/BFLOAT16 pooling_backward on f32 staging and f32 descriptors (native's AccT,
// AggregateType<T>), picks an implementation that folds in native's ascending order, and rounds diff_src back to
// storage once with native's own cast -- the same split cuDNN uses (RESAMPLE_COMP_TYPE, cudnnPrimitives.cu
// setResampleDescriptorNoThrow).
// OneDnnPoolingPrimitive::capability() (onednnPrimitives.cpp's
// poolAdmissionRejection) pairs this with the matching forward ISA check, so widening
// the row here cannot admit a call the primitive itself would refuse.
std::vector<ProgramApiMapping> poolMappings() {
  using Expansion = kernelspec::ConvolutionExpansion;
  using Tuple = kernelspec::WindowRegionTuple;
  std::vector<ProgramApiMapping> out;
  // Forward rows: the primitive runs at the operand's own storage type (buildPool), which oneDNN computes
  // only where the ISA does (cpu/platform.cpp has_data_type_support), so HALF/BFLOAT16 stay ISA-gated.
  for (DataType type : kernelspec::oneDnnIsaHalfTypes({DataType::FLOAT32}, kernelspec::OneDnnTypeCheck::DATA_TYPE)) {
    out.push_back(kernelspec::windowRegionMapping(
        kPoolApi, Tuple{Expansion::MAX_POOL, "MaxPool", 1, 1, true, false, false, 0, 0, type, type}));
    for (int includePad : {0, 1})
      out.push_back(kernelspec::windowRegionMapping(
          kPoolApi, Tuple{Expansion::AVG_POOL, "AvgPool", 1, 1, true, true, false, 0, includePad, type, type}));
  }
  // Backward rows: the primitive runs on f32 only. HALF/BFLOAT16 operands are staged to and from f32 by
  // the framework's own exact casts (OneDnnPoolingPrimitive::run), so no 16-bit oneDNN arithmetic or
  // reorder runs and the row holds on every ISA.
  for (DataType type : {DataType::FLOAT32, DataType::HALF, DataType::BFLOAT16}) {
    out.push_back(kernelspec::windowRegionMapping(
        kPoolApi, Tuple{Expansion::MAX_POOL_BP, "MaxPoolBackward", 2, 1, true, false, true, 0, 0, type, type}));
    for (int includePad : {0, 1})
      out.push_back(kernelspec::windowRegionMapping(
          kPoolApi,
          Tuple{Expansion::AVG_POOL_BP, "AvgPoolBackward", 2, 1, true, true, true, 0, includePad, type, type}));
  }
  // MAX_POOL forward only, at the installed cpu_pooling_list.cpp's integer
  // forward kernels (ref_pooling_fwd_t<s8,s32>/<u8,s32>, plus
  // jit_uni_i8i8_pooling_fwd_t<s8/u8> on x64 -- no ISA gate needed, every one
  // of those CPU_INSTANCE entries is unconditional, unlike the
  // CPU_INSTANCE_X64(..., bf16/f16) rows the half-type loop above gates).
  // INT32 is deliberately NOT in this list even though
  // cpu_pooling_list.cpp:90 also registers ref_pooling_fwd_t<s32>: that
  // kernel's ker_max (ref_pooling.cpp:100,115) accumulates the running max in
  // `float`, not `s32`, so any INT32 magnitude >= 2^24 can lose exactness in
  // the comparison itself -- a measured vendor-kernel limitation, not a build
  // failure, so INT32 MAX_POOL forward stays a native slot region
  // (poolAdmissionRejection below declines it explicitly, mirroring why
  // DOUBLE/BFLOAT16/HALF rows are absent from the float loop above). INT8/
  // UINT8 max pooling is registered and bit-exact: ref_pooling.cpp's ker_max
  // is a plain `>` comparison, matching native's own `val > max` in
  // convolutions_pooling2d.cpp exactly, and every tap value is always exact
  // in float32 at this width; the all-padding-window seed agrees too, since
  // dnnl seeds with numeric_limits<T>::lowest() and native's own running max
  // now seeds with the same value (helpers/max_fold_seed.h's maxFoldSeed<T>()
  // == DataTypeUtils::min<T>() for an integer, not the old, wrapping
  // -DataTypeUtils::max<T>()). No seed correction is needed at either
  // registration or run time.
  // AVG_POOL at these same widths is NOT registered here even though the
  // identical ref_pooling_fwd_t<s32/s8,s32/u8,s32> primitive also builds for
  // pooling_avg_*: dnnl's ref_pooling.cpp divides the float accumulator by
  // num_summands and rounds with cpu::q10n::saturate_and_round
  // (round-to-nearest-even via the CPU's MXCSR mode), while native's
  // convolutions_pooling2d.cpp/convolutions_pooling3d.cpp pooling2d_/
  // pooling3d_ divide with a plain integer `sum /= static_cast<T>(a*r)`
  // (truncates toward zero) -- a measured rounding mismatch, not a build
  // failure, so AVG_POOL at these widths stays a native slot region
  // (poolAdmissionRejection below declines it explicitly). MAX_POOL_BP/
  // AVG_POOL_BP are not registered here either: ref_pooling_bwd_t::pd_t::init
  // (ref_pooling.hpp) hard-requires diff_src_type/diff_dst_type in
  // {f32, bf16, f16} for every backward kernel this build has -- there is no
  // s32/s8/u8 entry in REG_BWD_PK at all, so a backward row at these widths
  // would claim a build dnnl_pooling_backward_primitive_desc_create always
  // refuses, mirroring why DOUBLE is absent from the float loop above.
  for (DataType type : {DataType::INT8, DataType::UINT8}) {
    out.push_back(kernelspec::windowRegionMapping(
        kPoolApi, Tuple{Expansion::MAX_POOL, "MaxPool", 1, 1, true, false, false, 0, 0, type, type}));
  }
  return out;
}

// ── NORM/1 rows ──────────────────────────────────────────────────────────────
// softmax,
// log_softmax, softmax_bp and batchnorm (2/4 params). There is no batchnorm_bp
// row: dnnl::batch_normalization_backward under use_global_stats returns the
// direct input-gradient term (gamma * stdInv * g) and the scale/shift gradients,
// while the op's input gradient also carries the batch-moment terms
// dfdm*dmdx + dfdv*(dvdm*dmdx + dvdx) (generic/nn/batchnorm.cpp:216-292) --
// the vendor alone does not reproduce the op, and no native code completes a
// vendor result, so every batchnorm_bp call runs the native op. LOCAL_RESPONSE
// (ADR-0159, LRN as a NORM extension): FLOAT32 only, matching lrn.cpp's
// proven domain and the campaign's required parity
// scope (depth_radius 1/2/5, non-multiple channel counts, fp32) -- HALF/
// BFLOAT16 are not claimed here without a proven dnnl::lrn_forward domain for
// them. LOCAL_RESPONSE_BP (lrn_bp, dnnl::lrn_backward) takes the same FLOAT32
// scope. Softmax/LogSoftmax/SoftmaxBackward/BatchNormInference
// claim HALF/BFLOAT16 storage only where
// kernelspec::oneDnnIsaHalfTypes (the same kernelspec::oneDnnIsaComputes
// predicate onednnUtils::operandRejection's default computeTypes path reads
// at call time) admits them on this host, so a host without the ISA never
// registers -- and so never samples or claims -- the 16-bit rows, and a host
// with it claims exactly what the runtime capability check later accepts.
std::vector<ProgramApiMapping> normMappings() {
  using Kind = kernelspec::NormRegionKind;
  std::vector<ProgramApiMapping> out;
  // LRN forward and backward: one row per storage type this CPU computes (the descriptors take the
  // operand's storage type, getONEDNNMemoryDescLrn).
  for (DataType storage : wideEltwiseStorage()) {
    out.push_back(kernelspec::lrnRegionMapping(kNormApi, "Lrn", 1, storage, storage));
    out.push_back(kernelspec::lrnBackwardRegionMapping(kNormApi, "LrnBackward", 1, storage, storage));
  }
  // Softmax and LogSoftmax evaluate their exponential (and LogSoftmax its log) with oneDNN's own JIT eltwise
  // injector: oneDNN 3.8.1 src/cpu/x64/jit_uni_softmax.cpp builds jit_uni_eltwise_injector with
  // alg_kind::eltwise_exp for every forward softmax and alg_kind::eltwise_log for log_softmax. Those are the very
  // polynomials TranscendentalUlpBounds.h declares under ONEDNN_ELTWISE for the activation rows (activationRow
  // above), so these rows name that evaluator too; the inventory then states oneDNN's declared figure for them
  // instead of the composed one. This is the vendor-transcendental class of ADR-0179 and the PROPOSED part of
  // ADR-0196: a declared bound until the user rules on that class. SoftmaxBackward takes softmax's output and
  // evaluates no transcendental, so it stays EXACT.
  const auto vendorExpRow = [](ProgramApiMapping mapping) {
    mapping.transcendentalEvaluator = kernelspec::TranscendentalEvaluator::ONEDNN_ELTWISE;
    return mapping;
  };
  for (DataType storage : kernelspec::oneDnnIsaHalfTypes({DataType::FLOAT32}, kernelspec::OneDnnTypeCheck::DATA_TYPE)) {
    std::vector<DataType> accumulators = {storage};
    if (storage != DataType::FLOAT32) accumulators.push_back(DataType::FLOAT32);
    for (DataType accumulator : accumulators) {
      // Softmax also normalizes by reciprocal-multiply (jit_uni_softmax.cpp: uni_vdivps(vsum, vone, vsum), then
      // uni_vmulps(src, src, vsum)) where native divides once: two accumulator-type roundings after the fold
      // against the SOFTMAX family's one, declared here for the fold envelope (COVERAGE_DELEGATION_FOLD_ROUNDINGS).
      out.push_back(withLiteral(
          vendorExpRow(kernelspec::normRegionMapping(kNormApi, "Softmax", 1, Kind::SOFTMAX, storage, accumulator, 0, 1)),
          "fold_epilogue_roundings", kernelspec::programInts("fold_epilogue_roundings", {2})));
      out.push_back(vendorExpRow(
          kernelspec::normRegionMapping(kNormApi, "LogSoftmax", 1, Kind::LOG_SOFTMAX, storage, accumulator, 0, 1)));
      out.push_back(
          kernelspec::normRegionMapping(kNormApi, "SoftmaxBackward", 1, Kind::SOFTMAX_BP, storage, accumulator, 2, 1));
      // 2: neither gamma nor beta; 3: exactly one of them (the call's affine_terms says which); 4: both.
      for (int params : {2, 3, 4})
        out.push_back(kernelspec::normRegionMapping(kNormApi, "BatchNormInference", 1, Kind::BATCHNORM, storage,
                                                    accumulator, params, 1));
    }
  }
  return out;
}

// ── CONTRACT/1 rows ──────────────────────────────────────────────────────────
// The eager bare contraction (eagerContractMapping, the eager region's own
// attribute set). A transposed operand reaches the primitive as a strided view
// (transposedLastTwo), whose memory descriptor binds the real strides. HALF/BFLOAT16
// storage (same-type and the mixed-into-FLOAT32 pairs below) is claimed only
// where kernelspec::oneDnnIsaHalfTypes admits it: OneDnnMatmulPrimitive::
// capability()/mixedRejection (onednnPrimitives.cpp) decline a same-type
// operand with onednnUtils::operandRejection's default (ISA-gated) computeTypes
// and gate the mixed pair with the identical kernelspec::oneDnnIsaComputes
// check, so registering a 16-bit row this host's ISA cannot compute would
// claim a dtype the primitive always declines.
std::vector<ProgramApiMapping> matmulRows() {
  std::vector<ProgramApiMapping> rows;
  for (DataType storage : kernelspec::oneDnnIsaHalfTypes({DataType::FLOAT32}, kernelspec::OneDnnTypeCheck::DATA_TYPE)) {
    std::vector<DataType> computes = {storage};
    if (storage != DataType::FLOAT32) computes.push_back(DataType::FLOAT32);
    for (DataType compute : computes)
      rows.push_back(kernelspec::eagerContractMapping(kMatmulApi, "MatMul", 1, storage, compute, true));
  }
  // Mixed storage into FLOAT32, at native's FLOAT32 compute: the 16-bit
  // floating pairs, and the u8/s8 x s8 pairs oneDNN accumulates in s32
  // (OneDnnMatmulPrimitive::mixedRejection bounds K so no partial sum
  // saturates). Integer results (s8 x s8 -> s8 / s32) stay native: native
  // accumulates same-type integers wrapping in that type and mixed integers in
  // INT64, which a saturating s32 accumulator does not reproduce.
  for (DataType half : kernelspec::oneDnnIsaHalfTypes({}, kernelspec::OneDnnTypeCheck::DATA_TYPE))
    rows.push_back(kernelspec::eagerContractMapping(kMatmulApi, "MatMul", 1, half, half, DataType::FLOAT32,
                                                    DataType::FLOAT32, true));
  // The integer pairs only where the byte product itself is exact
  // (kernelspec::oneDnnInt8ProductExact: VNNI); elsewhere oneDNN saturates each
  // pair of byte products at 16 bits and the row is native's.
  if (kernelspec::oneDnnInt8ProductExact())
    for (DataType left : {DataType::INT8, DataType::UINT8})
      rows.push_back(kernelspec::eagerContractMapping(kMatmulApi, "MatMul", 1, left, DataType::INT8,
                                                      DataType::FLOAT32, DataType::FLOAT32, true));
  return rows;
}

// ── CONTRACT_EPILOGUE/1 rows ─────────────────────────────────────────────────
// xw_plus_b and every matmul whose own epilogue is one family the post-op
// profile fuses (eagerContractEpilogueMappings over onednnEpilogueProfile()):
// the central executor admits the region's own epilogue against that profile
// (DelegatedOp::epilogue) and the primitive reads it (bias = operand 2) with
// regionEpilogue(). Same
// kernelspec::oneDnnIsaHalfTypes gate as matmulRows above, for the same reason.
std::vector<ProgramApiMapping> matmulEpilogueRows() {
  std::vector<ProgramApiMapping> rows;
  for (DataType storage : kernelspec::oneDnnIsaHalfTypes({DataType::FLOAT32}, kernelspec::OneDnnTypeCheck::DATA_TYPE)) {
    std::vector<DataType> computes = {storage};
    if (storage != DataType::FLOAT32) computes.push_back(DataType::FLOAT32);
    for (DataType compute : computes)
      for (auto& row : kernelspec::eagerContractEpilogueMappings(kMatmulApi, "MatMulEpilogue", 1, storage, compute,
                                                                 true, onednnUtils::onednnEpilogueProfile())) {
        if (row.operands.size() == 2) row.entry = "MatMulActivation";
        // A RELU, CLAMP, LEAKY_RELU, SIGMOID, SILU or GELU_SIGMOID region's activation runs as the vendor's eltwise
        // over the matmul's own result (onednnPrimitives.cpp's runActivation): its edges read native's output, the
        // one value both sides apply the activation to that the call holds no operand for (and, for CLAMP's NaN pick
        // and the swish family's flushed factor, the pre-activation).
        for (const kernelspec::ProgramAttribute& constraint : row.constraints) {
          if (constraint.name != "epilogue_family" || constraint.integers.empty()) continue;
          const auto family = static_cast<kernelspec::EpilogueFamily>(constraint.integers[0]);
          if (family == kernelspec::EpilogueFamily::RELU || family == kernelspec::EpilogueFamily::BIAS_RELU)
            row.vendorEdges = oneDnnReluEdges(VendorEdgeOperand::NATIVE_OUTPUT);
          if (family == kernelspec::EpilogueFamily::CLAMP || family == kernelspec::EpilogueFamily::BIAS_CLAMP)
            row.vendorEdges = oneDnnClampEdges(VendorEdgeOperand::NATIVE_OUTPUT);
          if (family == kernelspec::EpilogueFamily::LEAKY_RELU ||
              family == kernelspec::EpilogueFamily::BIAS_LEAKY_RELU)
            row.vendorEdges = oneDnnLeakyReluEdges(VendorEdgeOperand::NATIVE_OUTPUT);
          if (family == kernelspec::EpilogueFamily::SIGMOID || family == kernelspec::EpilogueFamily::BIAS_SIGMOID)
            row.vendorEdges = oneDnnSigmoidEdges(VendorEdgeOperand::NATIVE_OUTPUT);
          if (family == kernelspec::EpilogueFamily::SILU || family == kernelspec::EpilogueFamily::BIAS_SILU ||
              family == kernelspec::EpilogueFamily::GELU_SIGMOID ||
              family == kernelspec::EpilogueFamily::BIAS_GELU_SIGMOID)
            row.vendorEdges = oneDnnSwishEdges(true);
        }
        rows.push_back(std::move(row));
      }
  }
  return rows;
}

DeviceProfile oneDnnDeviceProfile() {
  DeviceProfile device;
  device.engine = "oneDNN";
  device.deviceId = "cpu";
  device.ordinal = 0;
  device.hostMemory = true;
  device.apis = {{kElementwiseApi, 1}, {kLayoutApi, 1}, {kResampleApi, 1}, {kReduceApi, 1}, {kPoolApi, 1},
                 {kNormApi, 1}, {kMatmulApi, 1}, {kOneDnnConvolutionApi, 1},
                 // DENSE_RECURRENCE/1 (lstmLayer/gru rows below): a mapping whose api the device
                 // does not enumerate never resolves (resolveProgramRegionMapping's hasApi check).
                 {kDenseRecurrenceApi, 1}};
  return device;
}

std::vector<DelegatedOp> oneDnnOps() {
  std::vector<DelegatedOp> ops;

  // ELEMENTWISE/1 activations: one row per storage type activationStorage() names for the activation
  // -- the types its kOnednnActivationTable forward mask allows that this host computes. That is
  // FLOAT32, plus BFLOAT16 / HALF where kernelspec::oneDnnIsaHalfTypes admits them and the build
  // compiled their domain scan, the pair OneDnnEltwisePrimitive::capability's ISA gate holds them to. A
  // host without the ISA, or a build without the scan (HAS_BFLOAT16 / HAS_FLOAT16 undefined), therefore
  // registers no 16-bit row capability() declines on every call.
  // approximateTranscendental comes from onednnApproximateActivationMask (mkldnnUtils.cpp), the list the
  // post-op profile also reads, so a primitive is never approximate standalone and exact as a post-op.
  const auto addActivation = [&ops](const char* entry, EpilogueActivation activation) {
    const bool approximate =
        (onednnUtils::onednnApproximateActivationMask() & kernelspec::epilogueActivationBit(activation)) != 0;
    for (DataType storage : activationStorage(activation, /*gradient=*/false))
      ops.push_back(kernelspec::delegate(activationRow(entry, activation, approximate, storage),
                                         oneDnnEltwisePrimitive()));
  };
  addActivation("eltwise_relu", EpilogueActivation::RELU);
  // CLAMP (ADR-0159 Section 5): mkldnn/clip.cpp's PLATFORM_CHECK(clipbyvalue) proved FLOAT32 /
  // BFLOAT16 / HALF. This one entry serves every op the central classifier recognizes as a CLAMP shape
  // (relu6/hardtanh's own activation rows, and clip_by_value's select-chain,
  // kernelspec::EpilogueDescriptor.cpp) -- never keyed on an op name.
  addActivation("eltwise_clamp", EpilogueActivation::CLAMP);
  addActivation("eltwise_leaky_relu", EpilogueActivation::LEAKY_RELU);
  addActivation("eltwise_exp", EpilogueActivation::EXP);
  addActivation("eltwise_mish", EpilogueActivation::MISH);
  addActivation("eltwise_soft_relu", EpilogueActivation::LOG_SIGMOID);
  addActivation("eltwise_gelu_tanh", EpilogueActivation::GELU_TANH);
  addActivation("eltwise_swish", EpilogueActivation::SILU);
  addActivation("eltwise_swish", EpilogueActivation::GELU_SIGMOID);
  // swish (generic runtime beta, ADR-0159 G18): the SAME "eltwise_swish" entry
  // SILU/GELU_SIGMOID above share, for the central, parameterized EpilogueActivation::SWISH
  // (kOnednnActivationTable's ALPHA rule reads offered.activationAlpha as beta at run time --
  // mkldnnUtils.cpp). Same permission gate as SILU/GELU_SIGMOID.
  addActivation("eltwise_swish", EpilogueActivation::SWISH);
  // ADR-0159 Section 5 item G3: SOFTPLUS/HARD_SIGMOID/ELU, each proved over FLOAT32/BFLOAT16/HALF by
  // mkldnn/softplus.cpp, hardsigmoid.cpp and elu.cpp. SOFTPLUS reuses the SAME dnnl algorithm entry
  // LOG_SIGMOID above does (eltwise_soft_relu, resolved to alpha=+1 vs -1 at
  // run time by onednnActivationAlgorithm) -- the same (api, entry) sharing
  // precedent "eltwise_swish" already establishes for SILU/GELU_SIGMOID two
  // lines up. HARD_SIGMOID/ELU get their own entries: dnnl's native
  // eltwise_hardsigmoid / eltwise_elu.
  addActivation("eltwise_soft_relu", EpilogueActivation::SOFTPLUS);
  addActivation("eltwise_hardsigmoid", EpilogueActivation::HARD_SIGMOID);
  // ELU's dnnl primitive evaluates alpha * (exp(x) - 1) (the naive form)
  // rather than native's TRUE expm1, exactly the same "vendor intrinsic
  // less precise than native" situation EXP/MISH's own approximate rows
  // are in (mkldnn/elu.cpp's own forward comment measures the ULP gap),
  // so this needs the SAME permission those rows declare.
  addActivation("eltwise_elu", EpilogueActivation::ELU);
  // SIGMOID / TANH: dnnl's eltwise_logistic / eltwise_tanh, the algorithms the post-op profile already
  // fuses (cuDNN, MIOpen and ACL register the same two standalone rows).
  addActivation("eltwise_logistic", EpilogueActivation::SIGMOID);
  addActivation("eltwise_tanh", EpilogueActivation::TANH);

  // UNARY_MATH: square.cpp, sqrt.cpp, abs.cpp, negative.cpp, round.cpp. SQUARE and CUBE
  // (ADR-0159 Section 3a) are now ONE shared binary_mul-based primitive via
  // integerPowRow -- see its own comment above -- not dnnl's eltwise_square/eltwise_pow
  // algorithms. This REPLACES the prior eltwise_square-based square row (same FLOAT32-only
  // domain, same bit-exact result -- eltwise_square and one binary_mul(x,x) compute the
  // identical single multiply, just through a different dnnl primitive kind) and gives cube a row
  // for the first time (its old hand file in eltwise_misc.cpp used the exact same binary_mul +
  // post-op recipe by hand; it is deleted now that this row derives it centrally).
  // One row per storage type this CPU computes (wideEltwiseStorage); a 16-bit operand is widened
  // exactly, computed in f32 and rounded once into its storage.
  for (DataType storage : wideEltwiseStorage()) {
    ops.push_back(kernelspec::delegate(integerPowRow(storage, "pow_multiply_square", /*exponent=*/2.0),
                                       oneDnnEltwisePrimitive()));
    ops.push_back(kernelspec::delegate(integerPowRow(storage, "pow_multiply_cube", /*exponent=*/3.0),
                                       oneDnnEltwisePrimitive()));
    ops.push_back(kernelspec::delegate(
        unaryRow(storage, "eltwise_sqrt", kernelspec::ExprOp::SQRT, "eltwise_sqrt", 0.0, 0.0),
        oneDnnEltwisePrimitive()));
    // The f32 sign clear is native's fabsf; the vendor's f16 / bf16 store keeps a NaN's payload where native writes
    // the canonical NaN (no part of the VALUE_COMPUTE contract) and flushes a bf16 subnormal (declared: unaryRow).
    ops.push_back(kernelspec::delegate(
        unaryRow(storage, "eltwise_abs", kernelspec::ExprOp::ABS, "eltwise_abs", 0.0, 0.0),
        oneDnnEltwisePrimitive()));
    // -1 * x + -0 is native's -x except at NaN (the multiply keeps the NaN's sign, no part of the VALUE_COMPUTE
    // contract) and a bf16 subnormal the store flushes (declared: unaryRow).
    ops.push_back(kernelspec::delegate(
        unaryRow(storage, "eltwise_neg", kernelspec::ExprOp::NEG, "eltwise_linear", -1.0, -0.0),
        oneDnnEltwisePrimitive()));
    // dnnl eltwise_round rounds half to even (nearbyintf), which is ExprOp::RINT
    // (rint, p_rint). It is not ExprOp::ROUND (Round, p_round = roundf, half away
    // from zero). Claiming ROUND ran Round as rint: 0.5 -> 0, 2.5 -> 2, -88.5 -> -88.
    ops.push_back(kernelspec::delegate(
        unaryRow(storage, "eltwise_round", kernelspec::ExprOp::RINT, "eltwise_round", 0.0, 0.0),
        oneDnnEltwisePrimitive()));
  }
  // UNARY_MATH, constant-exponent POW idiom (ADR-0159 Section 3a): reciprocal is
  // eltwise_pow(alpha=1, beta=-1), which dnnl computes as alpha / x (one correctly rounded
  // division, native's 1 / x), bit-identical to native over the whole FLOAT32 domain, so
  // approximateTranscendental stays false. rsqrt has no row (unaryRow's comment states why).
  //
  // cube is not an eltwise_pow row either: dnnl's eltwise_pow(alpha=1, beta=3) measured 36/256 1-ulp
  // diffs against native in KernelSpecLaneRowParityTest (ONEDNN_GRAPH/cube/FLOAT/EMIT) -- a real power
  // (exp(3*log|x|) in the oneDNN JIT), not two correctly-rounded multiplies. cube is the
  // integerPowRow above: ONE binary_mul primitive with one binary_mul post-op folding in the third
  // factor ((x*x)*x in one jit_uni_binary_t launch).
  for (DataType storage : wideEltwiseStorage())
    ops.push_back(kernelspec::delegate(
        unaryRow(storage, "eltwise_reciprocal", kernelspec::ExprOp::POW, "eltwise_pow", 1.0, -1.0, /*exponent=*/-1.0),
        oneDnnEltwisePrimitive()));

#ifdef HAVE_MKL_VML
  // UNARY_MATH, VML-backed (ADR-0159 Section 3a): erf/erfc, the deleted
  // erf.cpp's own PLATFORM_TRANSFORM_STRICT_IMPL(Erf/Erfc, ENGINE_ONEDNN). No "onednn_alg"
  // literal (unlike every other unaryRow above): oneDnnVmlErfPrimitive::run() distinguishes Erf
  // from Erfc off the classifier's own "unary_op" attribute directly (ExprOp::ERF vs ExprOp::ERFC
  // -- RowDispatch.cpp's classifyUnaryMathDispatch), since a VML row needs nothing else attached.
  // FLOAT32 and DOUBLE both registered (the deleted hand file's own admission); dnnl's own eltwise
  // primitives below cannot create an f64 primitive descriptor at all, which is why every OTHER
  // row in this file is FLOAT32-only. ~1 ulp of erff/erfcf (VML_HA mode, the hand file's own
  // measurement), so approximateTranscendental=true, the same permission EXP/LOG/... already use.
  for (DataType storage : {DataType::FLOAT32, DataType::DOUBLE}) {
    ops.push_back(kernelspec::delegate(
        kernelspec::unaryElementwiseMapping(kElementwiseApi, "vml_erf", 1, kernelspec::ExprOp::ERF, storage, storage,
                                            /*approximateTranscendental=*/true),
        oneDnnVmlErfPrimitive()));
    ops.push_back(kernelspec::delegate(
        kernelspec::unaryElementwiseMapping(kElementwiseApi, "vml_erfc", 1, kernelspec::ExprOp::ERFC, storage,
                                            storage, /*approximateTranscendental=*/true),
        oneDnnVmlErfPrimitive()));
  }
#endif  // HAVE_MKL_VML

  // ELEMENTWISE_BINARY/1 BINARY_OP: pow, scalar exponent (operand 1
  // SINGLE_ELEMENT -- ElementwiseBinaryRegion.h's classifier proves this
  // shape for ANY op whose body reads its second operand as one element
  // everywhere, never keyed on "Pow" by name). Registered once per storage
  // type the now-deleted mkldnn/pow.cpp's own PLATFORM_CHECK proved
  // (FLOAT32/BFLOAT16/HALF via isSupportedEltwiseType +
  // floatStorageScanCompiled, the same pair every other widened row here
  // uses, so wideEltwiseStorage() is the set it registers over on this
  // host). The exponent's actual VALUE is read at call time
  // (onednnPrimitives.cpp's runPow) and folded into the artifact cache key
  // (kernelspec::valueBakedCacheKeySuffix) rather than being part of this
  // row's own compile-time identity -- the "new exponent-keyed cache-key
  // infrastructure" pow.cpp's own header comment named as missing (now
  // DelegationBackend.h's valueBakedCacheKeySuffix, ADR-0159 Section 3a).
  // approximateTranscendental under ONEDNN_ELTWISE (TranscendentalUlpBounds.h,
  // kTranscendentalSourceOneDnnPow). The general path is the SAME libm powf
  // native calls, but the JIT's closed forms for e == -1, 0.5 and 2 are
  // correctly rounded where glibc's powf is within 0.82 ULP, so they may sit
  // one ULP from native.
  for (DataType storage : wideEltwiseStorage()) {
    ProgramApiMapping mapping = kernelspec::binaryElementwiseMapping(
        kElementwiseApi, "eltwise_pow", 1, kernelspec::ExprOp::POW, storage, storage, storage,
        kernelspec::ElementwisePlacements{kernelspec::ElementwisePlacement::FULL,
                                          kernelspec::ElementwisePlacement::SINGLE_ELEMENT});
    mapping.approximateTranscendental = true;
    mapping.transcendentalEvaluator = kernelspec::TranscendentalEvaluator::ONEDNN_ELTWISE;
    ops.push_back(kernelspec::delegate(mapping, oneDnnEltwisePrimitive()));
  }

  // prelu (ELEMENTWISE_BINARY/1 IDIOM PRELU, onednnIdiomPrimitives.cpp's OneDnnPreluPrimitive): one
  // dnnl::prelu_forward, x read in full and alpha in full, broadcast at its right-aligned shape, or as one
  // element; one row per storage type this CPU computes. It runs as the vendor op. jit_uni_prelu_forward_kernel
  // computes fma(min(0, x), alpha, max(0, x)) in FLOAT32, maxps / minps returning x on a NaN or a zero tie, and stores
  // it once; native's x < 0 ? T(AccT(x) * AccT(alpha)) : x is the same single rounding of the same exact product.
  // They part in two places, declared on the row:
  //   - a non-finite alpha (input 1) at x >= 0: the vendor's 0 * alpha is NaN where native returns x;
  //   - a zero result: alpha * x + 0 is +0 where native's product (a zero alpha, or x == -0 against a negative
  //     alpha) is -0.
  // Everything else, NaN, the infinities and gradual underflow included, is native's value; the bf16 store flushes.
  {
    using kernelspec::ElementwisePlacement;
    const std::vector<VendorEdgeFact> preluEdges = {
        vendorEdgeOn(VendorEdgeOperand::INPUT1,
                     vendorEdge(VendorEdgeKind::NONFINITE_OPERAND, "onednn-prelu-fma-zero-times-nonfinite-alpha")),
        vendorEdgeOn(VendorEdgeOperand::NATIVE_OUTPUT,
                     vendorEdge(VendorEdgeKind::SIGNED_ZERO, 0.0, true, 0.0, true, 0.0, false,
                                "onednn-prelu-fma-zero-product-plus-zero-is-plus-zero")),
        oneDnnBf16StoreFlush(VendorEdgeOperand::INPUT0)};
    for (DataType storage : wideEltwiseStorage())
      for (ElementwisePlacement alpha :
           {ElementwisePlacement::FULL, ElementwisePlacement::BROADCAST, ElementwisePlacement::SINGLE_ELEMENT}) {
        ProgramApiMapping mapping =
            kernelspec::binaryIdiomMapping(kElementwiseApi, "prelu", 1, kernelspec::BinaryIdiom::PRELU, storage,
                                           kernelspec::ElementwisePlacements{ElementwisePlacement::FULL, alpha});
        mapping.vendorEdges = preluEdges;
        ops.push_back(kernelspec::delegate(mapping, oneDnnPreluPrimitive()));
      }
  }

  // squared_difference and axpy have no row: each is several dnnl primitives chained through
  // intermediate buffers (binary_sub then eltwise_square; binary_mul then binary_add), so those ops
  // run native.
  //
  // ELEMENTWISE_BINARY/1 ADD, SUB, MUL and DIV use one correctly rounded f32 primitive
  // (OneDnnBinaryArithmeticPrimitive), which treats its two sources alike and differs between
  // ops only in the algorithm it names. The rows are therefore the product of the ops and of
  // the ways two operands are placed over the result: both result-shaped, a one-element or a
  // broadcast operand on either side, and both broadcast. Operand order is the central body's
  // own. DIV is NOT interchangeable with multiplying by a reciprocal -- that is a different
  // rounding contract -- and SUB is not ADD of a negation the caller would have to materialize.
  // One row per storage type this CPU computes (wideEltwiseStorage): a 16-bit operand is widened exactly
  // and the result rounded once into its storage, as native's float16 / bfloat16 arithmetic does.
  {
    using kernelspec::ElementwisePlacement;
    struct BinaryOp {
      const char* entry;
      kernelspec::ExprOp op;
    };
    struct BinaryPlacement {
      const char* suffix;
      ElementwisePlacement a;
      ElementwisePlacement b;
    };
    const BinaryOp binaryOps[] = {{"binary_add", kernelspec::ExprOp::ADD},
                                  {"binary_sub", kernelspec::ExprOp::SUB},
                                  {"binary_mul", kernelspec::ExprOp::MUL},
                                  {"binary_div", kernelspec::ExprOp::DIV}};
    const BinaryPlacement binaryPlacements[] = {
        {"", ElementwisePlacement::FULL, ElementwisePlacement::FULL},
        {"_single", ElementwisePlacement::FULL, ElementwisePlacement::SINGLE_ELEMENT},
        {"_broadcast", ElementwisePlacement::FULL, ElementwisePlacement::BROADCAST},
        {"_single_left", ElementwisePlacement::SINGLE_ELEMENT, ElementwisePlacement::FULL},
        {"_broadcast_left", ElementwisePlacement::BROADCAST, ElementwisePlacement::FULL},
        {"_broadcast_both", ElementwisePlacement::BROADCAST, ElementwisePlacement::BROADCAST}};
    for (DataType storage : wideEltwiseStorage())
      for (const BinaryOp& binary : binaryOps)
        for (const BinaryPlacement& placement : binaryPlacements) {
          const std::string entry = std::string(binary.entry) + placement.suffix;
          ops.push_back(kernelspec::delegate(
              kernelspec::binaryElementwiseMapping(kElementwiseApi, entry.c_str(), 1, binary.op, storage, storage,
                                                   storage, kernelspec::ElementwisePlacements{placement.a, placement.b}),
              oneDnnBinaryArithmeticPrimitive()));
        }
  }

  // CAST/1 (ADR-0141): reorder-based dtype conversion -- see onednnIdiomPrimitives.cpp's
  // OneDnnCastPrimitive. One row per (from, to) pair of the central element table that the
  // primitive's own capability() admits when asked with a call carrying only the pair (no operands).
  // The pair rule, castPairRejection, is written once in that file and is the same one every
  // executing call is held to, so no registered row is a pair the primitive declines. It admits the
  // exact conversions and every conversion into a float, and its comment states why each other pair is
  // left to native (float -> integer truncation, integer wrap: different functions; DOUBLE and FLOAT8,
  // which the CPU reorder does not convert). INT32 -> BFLOAT16 is the one admitted pair the reorder
  // rounds twice where native rounds once; its mapping declares that (oneDnnInt32ToBf16CastEdges).
  // FLOAT32 -> BFLOAT16 is the one pair whose source reaches the bf16 store as an f32 subnormal (the
  // two share the exponent field); its mapping declares the store's flush (oneDnnBf16StoreFlush).
  // The 16-bit float pairs are present where this host's ISA computes the type.
  for (int fromKind = 1; fromKind < kernelspec::kElementKindCount; ++fromKind)
    for (int toKind = 1; toKind < kernelspec::kElementKindCount; ++toKind) {
      const DataType from = kernelspec::dataTypeOf(static_cast<kernelspec::ElementKind>(fromKind));
      const DataType to = kernelspec::dataTypeOf(static_cast<kernelspec::ElementKind>(toKind));
      ProgramApiMapping mapping =
          kernelspec::castDelegateMapping(kElementwiseApi, castEntryName(from, to).c_str(), 1, from, to);
      if (from == DataType::INT32 && to == DataType::BFLOAT16) mapping.vendorEdges = oneDnnInt32ToBf16CastEdges();
      if (from == DataType::FLOAT32 && to == DataType::BFLOAT16)
        mapping.vendorEdges = {oneDnnBf16StoreFlush(VendorEdgeOperand::INPUT0)};
      kernelspec::ResolvedProgramCall pair;
      pair.constraints = mapping.constraints;
      if (!oneDnnCastPrimitive().capability(pair, {}, {}).empty()) continue;
      ops.push_back(kernelspec::delegate(std::move(mapping), oneDnnCastPrimitive()));
    }

  // TERNARY_SELECT/1 (ADR-0159 G18, TernarySelectRegion.h): select and the
  // three-input Where, z = truth(c) ? x : y, as dnnl binary_select. The
  // primitive binds a BOOL condition; every other condition storage reaches it
  // through denseAs(BOOL), native's own truth conversion
  // (ternarySelectTruthConditionStorages), under its own entry since one
  // (api, entry) carries one binding set. The two values are shaped like the
  // result; the condition is shaped like it too, or broadcasts to it by unit
  // axes (dnnl's binary_md_check lets src2's extent on an axis be 1) -- select's
  // one flag per dim-0 slice. The value types are kernelspec::oneDnnIsaHalfTypes({FLOAT32}): FLOAT32
  // always, BFLOAT16 and HALF where this host's ISA computes them. That is the
  // set oneDnnSelectPrimitive's capability() admits (onednnUtils::
  // operandRejection's default computeTypes read the same
  // kernelspec::oneDnnIsaComputes), so a host without the ISA registers no
  // 16-bit row it would decline on every call. capability() also builds the
  // descriptor, so an unsupported pair declines.
  struct SelectPlacement {
    const char* suffix;
    kernelspec::ElementwisePlacement condition;
  };
  const SelectPlacement selectPlacementForms[] = {{"", kernelspec::ElementwisePlacement::FULL},
                                                  {"_broadcast", kernelspec::ElementwisePlacement::BROADCAST}};
  for (const SelectPlacement& form : selectPlacementForms) {
    const kernelspec::TernarySelectPlacements selectPlacements{form.condition, kernelspec::ElementwisePlacement::FULL,
                                                               kernelspec::ElementwisePlacement::FULL};
    const std::string plainEntry = std::string("binary_select") + form.suffix;
    const std::string truthEntry = std::string("binary_select_truth") + form.suffix;
    for (DataType storage : kernelspec::oneDnnIsaHalfTypes({DataType::FLOAT32}, kernelspec::OneDnnTypeCheck::DATA_TYPE)) {
      ops.push_back(kernelspec::delegate(
          kernelspec::ternarySelectMapping(kElementwiseApi, plainEntry.c_str(), 1, storage, DataType::BOOL,
                                           selectPlacements),
          oneDnnSelectPrimitive()));
      for (DataType condition : kernelspec::ternarySelectTruthConditionStorages())
        ops.push_back(kernelspec::delegate(
            kernelspec::ternarySelectMapping(kElementwiseApi, truthEntry.c_str(), 1, storage, condition,
                                             selectPlacements),
            oneDnnSelectPrimitive(), {{kernelspec::denseAs(DataType::BOOL)}, {}, {}}, {{}}));
    }
  }

  // ELEMENTWISE_BINARY/1 ACTIVATION_GRADIENT: relu_bp, relu6_bp, hardtanh_bp,
  // lrelu_bp, softplus_bp, hardsigmoid_bp, elu_bp, sigmoid_bp, tanh_bp, silu_bp, fused_gelu_bp. One
  // row per storage type activationStorage() names for the activation's kOnednnActivationTable
  // BACKWARD mask: FLOAT32, plus BFLOAT16 / HALF where this host computes them, same reasoning as the
  // forward rows above. The transcendental gradients declare approximateTranscendental, matching their
  // forward rows (dnnl's eltwise_backward re-evaluates exp()/tanh() with its own kernel, not native's
  // sd_exp/sd_sigmoid/sd_tanh). SILU and GELU_SIGMOID share eltwise_swish's backward, resolved to
  // k = 1 or 1.702 at run time from activationScale, as their forward rows share its forward.
  const auto addActivationGradient = [&ops](const char* entry, EpilogueActivation activation, bool approximate) {
    for (DataType storage : activationStorage(activation, /*gradient=*/true))
      ops.push_back(kernelspec::delegate(activationGradientRow(entry, activation, approximate, storage),
                                         oneDnnEltwisePrimitive()));
  };
  addActivationGradient("eltwise_relu_bp", EpilogueActivation::RELU, false);
  addActivationGradient("eltwise_clamp_bp", EpilogueActivation::CLAMP, false);
  addActivationGradient("eltwise_leaky_relu_bp", EpilogueActivation::LEAKY_RELU, false);
  addActivationGradient("eltwise_soft_relu_bp", EpilogueActivation::SOFTPLUS, true);
  addActivationGradient("eltwise_hardsigmoid_bp", EpilogueActivation::HARD_SIGMOID, false);
  addActivationGradient("eltwise_elu_bp", EpilogueActivation::ELU, true);
  addActivationGradient("eltwise_logistic_bp", EpilogueActivation::SIGMOID, true);
  addActivationGradient("eltwise_tanh_bp", EpilogueActivation::TANH, true);
  addActivationGradient("eltwise_swish_bp", EpilogueActivation::SILU, true);
  addActivationGradient("eltwise_swish_bp", EpilogueActivation::GELU_SIGMOID, true);

  // LAYOUT/1 (ADR-0159 Section 3e/3e-2). PERMUTE/TRANSPOSE share the
  // identical coordinate math (LayoutContract's own doc comment) and the
  // same onednnLayoutPrimitives.h run() body (native permute+assign, never
  // oneDNN's reorder -- the proven-unsafe path for a non-contiguous permuted
  // VIEW); registered as two rows since they are two distinct canonical ops.
  // SQUEEZE/FLATTEN/FLATTEN_2D are a flat C-order copy, admitted for a dense
  // row-major pair only (the primitive's capability()). The mapping matches by
  // expansion, not by entry name, so it binds every RESHAPE-expansion row
  // (reshape, reshape_no_copy, reshapeas, expand_dims included) whose region
  // states copy_order 'c' (flatCopyLayoutMapping's constraint); an 'f'
  // traversal runs the op's own body.
  //
  // Storage types: every fixed-width element the framework stores (ElementTypeTable.h, every
  // ElementKind but NONE), on every host. Every LAYOUT/1 row below moves elements without
  // arithmetic: the flat copies, the slice, concat and the split family describe every operand to
  // oneDNN as u8 bytes (LayoutCopyForm's byte carrier, onednnLayoutPrimitives.cpp), which no ISA
  // gates and which returns every bit pattern unchanged; the permute rows copy natively. The
  // PLATFORM_CHECKs these rows replaced admitted FLOAT32, INT8, UINT8, INT32 and the 16-bit floats
  // under the ISA rule because they described each element at its own oneDNN type, a reorder through
  // f32 arithmetic.
  std::vector<DataType> copyStorages;
  for (int kind = 1; kind < kernelspec::kElementKindCount; ++kind)
    copyStorages.push_back(kernelspec::dataTypeOf(static_cast<kernelspec::ElementKind>(kind)));
  for (DataType storage : copyStorages) {
    ops.push_back(kernelspec::delegate(
        kernelspec::permuteLayoutMapping(kLayoutApi, "reorder_permute", 1, storage,
                                         kernelspec::LayoutExpansion::PERMUTE),
        oneDnnLayoutPrimitive()));
    ops.push_back(kernelspec::delegate(
        kernelspec::permuteLayoutMapping(kLayoutApi, "reorder_transpose", 1, storage,
                                         kernelspec::LayoutExpansion::TRANSPOSE),
        oneDnnLayoutPrimitive()));
  }
  for (DataType storage : copyStorages)
    for (const char* entry : {"reorder_squeeze", "reorder_flatten", "reorder_flatten_2d"})
      ops.push_back(kernelspec::delegate(
          kernelspec::flatCopyLayoutMapping(kLayoutApi, entry, 1, storage, kernelspec::LayoutExpansion::RESHAPE),
          oneDnnLayoutPrimitive()));
  // SLICE: slice and strided_slice resolve to one window (LayoutContract: begin, stride and the
  // output axis of every input axis, masks folded in), which the primitive copies as a strided
  // view of the input (sliceCopy). One row serves both ops; a reversed window runs native.
  for (DataType storage : copyStorages)
    ops.push_back(kernelspec::delegate(kernelspec::sliceLayoutMapping(kLayoutApi, "reorder_slice", 1, storage),
                                       oneDnnLayoutPrimitive()));

  // LAYOUT/1, variadic arity (ADR-0159 G6):
  // CONCAT (N data inputs -> 1 output) and SPLIT/SPLIT_V/UNSTACK (1 data
  // input -> N outputs). concatLayoutMapping/splitLikeLayoutMapping set
  // variadicOperands/variadicResults instead of a literal permutation
  // (LayoutRegionMapping.h); the same oneDnnLayoutPrimitive() dispatches on
  // the "expansion" attribute to concatCopy/splitCopy
  // (onednnLayoutPrimitives.cpp), ports of concat.cpp's concatMKLDNN and
  // split.cpp's splitMKLDNN. No OperandBinding adapter chain is registered
  // here: CONCAT never needed a dense-operand rule (oneDNN's own strided
  // memory descriptor already tolerates an arbitrary-stride operand), and
  // SPLIT's densify-before-reorder and zero-extent-output exceptions are
  // both inlined in the primitive's own capability()/run() rather than a
  // bound adapter, per the Lead's own split.cpp precedent.
  // concatCopy and splitCopy describe every copyStorages element as u8 bytes (the byte carrier), so
  // dnnl::concat and the split family's reorders move bytes and every one is bit-exact.
  for (DataType storage : copyStorages)
    ops.push_back(kernelspec::delegate(kernelspec::concatLayoutMapping(kLayoutApi, "reorder_concat", 1, storage),
                                       oneDnnLayoutPrimitive()));
  ops.push_back(kernelspec::delegate(
      kernelspec::indexReadRegionMapping(kLayoutApi, "indexed_reorder", 1), oneDnnIndexReadPrimitive()));
  for (DataType storage : copyStorages) {
    ops.push_back(kernelspec::delegate(
        kernelspec::splitLikeLayoutMapping(kLayoutApi, "reorder_split", 1, storage,
                                           kernelspec::LayoutExpansion::SPLIT),
        oneDnnLayoutPrimitive()));
    ops.push_back(kernelspec::delegate(
        kernelspec::splitLikeLayoutMapping(kLayoutApi, "reorder_split_v", 1, storage,
                                           kernelspec::LayoutExpansion::SPLIT_V),
        oneDnnLayoutPrimitive()));
    ops.push_back(kernelspec::delegate(
        kernelspec::splitLikeLayoutMapping(kLayoutApi, "reorder_unstack", 1, storage,
                                           kernelspec::LayoutExpansion::UNSTACK),
        oneDnnLayoutPrimitive()));
  }

  // RESAMPLE/1 (ADR-0159 Section 3e-2). NEAREST only -- see
  // kResampleApi's doc comment above and onednnResamplePrimitives.h for why
  // oneDNN has no BILINEAR row here. oneDNN's one nearest rule is the half-pixel-centers rule, so each mapping
  // constrains the region's "nearest_index_rule" to it (oneDnnResampleNearestIndexRule, derived beside
  // onednnNearestIndex): the central describer states, per call, whether the op's own index sequence equals that
  // rule, and oneDNN is offered those calls in every coordinate transform; coordinate_transform passes through
  // for capability() to read. The primitive's own capability() still exhaustively re-verifies
  // (sameNearestIndices, ported from resize.cpp) that oneDNN's FLOAT evaluation of that rule agrees with the
  // op's own resizeNearestSourceIndex for this call's exact (in, out, alignCorners, halfPixelCenters); a
  // disagreement declines centrally and the generic op runs, exactly as resize.cpp's hand-written
  // PLATFORM_CHECK already does.
  //
  // One mapping per row the primitive resamples (oneDnnResampleRows, the list
  // its capability() reads too): the region's type is the op's output type for
  // the image -- the image's own type for a float image, FLOAT32 or (nearest's
  // exact copy) the image's own type for an integer image
  // (helpers::imageResizeOutputType). An image type oneDNN's
  // resampling does not load (16- and 64-bit integers, DOUBLE, FLOAT8) or
  // whose conversion differs from the op's has no row and the generic op
  // runs; it is never a registered row the primitive declines. A HALF image is a row where the ISA computes
  // HALF; BFLOAT16 is not (oneDNN's float store flushes a bfloat16 subnormal the op copies).
  for (const OneDnnResampleRow& row : oneDnnResampleRows())
    ops.push_back(kernelspec::delegate(
        kernelspec::resampleNearestRegionMapping(kResampleApi, "resampling_nearest", 1, row.image, row.output,
                                                 oneDnnResampleNearestIndexRule()),
        oneDnnResamplePrimitive()));

  // REDUCE/1.
  for (const ProgramApiMapping& mapping : reduceMappings())
    ops.push_back(kernelspec::delegate(mapping, oneDnnReductionPrimitive()));

  // POOL/1.
  for (const ProgramApiMapping& mapping : poolMappings())
    ops.push_back(kernelspec::delegate(mapping, oneDnnPoolingPrimitive()));

  // NORM/1: softmax family uses the softmax primitive; batchnorm family uses
  // the batch_normalization primitive; LOCAL_RESPONSE (Lrn) and
  // LOCAL_RESPONSE_BP (LrnBackward) use the lrn primitives.
  for (const ProgramApiMapping& mapping : normMappings()) {
    const bool isBatchnorm = mapping.entry == "BatchNormInference";
    if (mapping.entry == "Lrn")
      ops.push_back(kernelspec::delegate(mapping, oneDnnLrnPrimitive()));
    else if (mapping.entry == "LrnBackward")
      ops.push_back(kernelspec::delegate(mapping, oneDnnLrnBackwardPrimitive()));
    else
      ops.push_back(kernelspec::delegate(mapping, isBatchnorm ? oneDnnBatchNormPrimitive() : oneDnnSoftmaxPrimitive()));
  }

  // CONTRACT/1: plain matmul.
  for (auto& row : matmulRows())
    ops.push_back(kernelspec::delegate(std::move(row), oneDnnMatmulPrimitive(),
                                       {{kernelspec::transposedLastTwo(0)}, {kernelspec::transposedLastTwo(1)}}));
  // CONTRACT_EPILOGUE/1: the region's own epilogue fused as post-ops.
  // Biased families bind operand 2 dense on their own entry; activation-only
  // families have two operands.
  for (auto& row : matmulEpilogueRows()) {
    DelegatedOp op =
        row.operands.size() == 3
            ? kernelspec::delegate(std::move(row), oneDnnMatmulPrimitive(),
                                   {{kernelspec::transposedLastTwo(0)}, {kernelspec::transposedLastTwo(1)},
                                    {kernelspec::denseC()}})
            : kernelspec::delegate(std::move(row), oneDnnMatmulPrimitive(),
                                   {{kernelspec::transposedLastTwo(0)}, {kernelspec::transposedLastTwo(1)}});
    op.epilogue = &onednnUtils::onednnEpilogueProfile();
    ops.push_back(std::move(op));
  }

  // CONTRACT_LIST/1 (ADR-0159 Section 5 G5): batched_gemm's operand-list contraction, one
  // dnnl::matmul per pair (batched_gemm.cpp's OneDnnBatchedGemmPrimitive, which replaced the
  // hand PLATFORM_IMPL). FLOAT32, and HALF/BFLOAT16 -- accumulated in FLOAT32, native's AggregateType
  // -- only where the ISA computes them (the hand CHECK's oneDnnIsaComputes, read at registration
  // so a host without it never claims the 16-bit rows).
  for (DataType storage : kernelspec::oneDnnIsaHalfTypes({DataType::FLOAT32}, kernelspec::OneDnnTypeCheck::DATA_TYPE))
    ops.push_back(kernelspec::delegate(
        kernelspec::contractListMapping(kMatmulApi, "MatMulList", 1, storage, DataType::FLOAT32),
        oneDnnBatchedGemmPrimitive()));

  // CONVOLUTION/1: conv / depthwise / deconv, forward and backward (onednnConvolution.h).
  appendOneDnnConvolutionOps(ops);

  // DENSE_RECURRENCE/1: lstmLayer (onednnDenseRecurrencePrimitives.h; gru follows the same
  // registration pattern once its own PLATFORM_IMPL/PLATFORM_CHECK are converted). Both rows'
  // postgemm kernels build their sigmoid gate (i/f/o) through oneDNN's shared
  // jit_uni_eltwise_injector (alg_kind::eltwise_logistic), which is both a few-ULP approximation
  // of native sd_sigmoid's correctly-rounded value in the normal range (approximateTranscendental,
  // the same permission the standalone oneDNN eltwise_logistic row already requires) AND,
  // separately, a hard-zero of any subnormal result instead of producing it at all
  // (preservesSubnormals=false -- DenseRecurrenceRegionMapping.h's own comment on both
  // parameters; ADR-0155 Section 9 item 5's gap, reached through the RNN postgemm path rather
  // than the standalone eltwise primitive, which the central ELEMENTWISE/1 exclusion never
  // covered). Neither oneDnnLstmLayerPrimitive nor oneDnnGruPrimitive sets any FTZ/DAZ/denormal
  // mode of its own (searched: no fpmath_mode / set_rnn_tparams / denormal / FTZ / DAZ / fesetenv
  // call anywhere under ops/declarable/platform/mkldnn/) -- this is oneDNN's own internal RNN JIT
  // behavior, not something our invocation enables or can disable.
  const VendorEdgeFact rnnSubnormalFlush = vendorEdgeOn(
      VendorEdgeOperand::NATIVE_OUTPUT,
      vendorEdgeFor(DataType::FLOAT32,
                    vendorEdge(VendorEdgeKind::FLUSH_TO_ZERO, -kEdgeUnbounded, true, kEdgeUnbounded, true,
                               static_cast<double>(std::numeric_limits<float>::min()), false,
                               "onednn-rnn-postgemm-jit-eltwise-flushes-subnormals")));
  auto lstmMapping = kernelspec::denseRecurrenceRegionMapping(
      kDenseRecurrenceApi, "onednn_lstm_layer", 1, kOneDnnDenseRecurrenceUniformStorage,
      kernelspec::DenseRecurrenceOpKind::LSTM_LAYER,
      /*approximateTranscendental=*/true,
      /*preservesSubnormals=*/false);
  lstmMapping.vendorEdges.push_back(rnnSubnormalFlush);
  ops.push_back(kernelspec::delegate(std::move(lstmMapping), oneDnnLstmLayerPrimitive()));
  auto gruMapping = kernelspec::denseRecurrenceRegionMapping(
      kDenseRecurrenceApi, "onednn_gru", 1, kOneDnnDenseRecurrenceUniformStorage,
      kernelspec::DenseRecurrenceOpKind::GRU,
      /*approximateTranscendental=*/true,
      /*preservesSubnormals=*/false);
  gruMapping.vendorEdges.push_back(rnnSubnormalFlush);
  ops.push_back(kernelspec::delegate(std::move(gruMapping), oneDnnGruPrimitive()));

  return ops;
}

}  // namespace

[[maybe_unused]] const bool oneDnnDelegationBackendRegistered =
    kernelspec::registerDelegationBackendProvider("oneDNN", samediff::Engine::ENGINE_ONEDNN, &oneDnnDeviceProfile,
                                                  &oneDnnOps);

}  // namespace platforms
}  // namespace ops
}  // namespace sd
