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

#include <config.h>

#if HAVE_OPENVINO

#include <graph/cpu/OpenVinoGraphBackend.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/LegacyOpTypeCodes.h>
#include <helpers/shape.h>
#include <array/ArrayOptions.h>
#include <ops/declarable/helpers/causal_conv1d.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <openvino/runtime/properties.hpp>
#include <system/Environment.h>
#include <system/common.h>

#if defined(__F16C__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#if HAVE_ONEDNN
#include <dnnl.h>
#endif

namespace sd {
namespace graph {

// ─── ISA detection ─────────────────────────────────────────────────────────
// Query OneDNN once at startup to determine if the CPU has native FP16 support
// (AVX512-FP16 / AMX-FP16). If not, the OpenVINO backend must promote f16
// parameters to f32 so ALL ops compute in f32. Without this, CPUs like AMD
// Ryzen (no AVX512-FP16) silently produce zeros for f16 matmul/compute.
static bool cpuHasNativeFp16() {
#if HAVE_ONEDNN
  dnnl_cpu_isa_t isa = dnnl_get_effective_cpu_isa();
  return (isa >= dnnl_cpu_isa_avx512_core_amx_fp16);
#else
  return false;  // conservative: assume no FP16 if we can't check
#endif
}

static const bool kCpuHasNativeFp16 = cpuHasNativeFp16();

static bool isOpenVinoDenseC(NDArray* array) {
  if (array == nullptr || array->isEmpty() || array->rankOf() == 0) return true;
  return array->ordering() == 'c' &&
         shape::strideDescendingCAscendingF(array->shapeInfo());
}

// ─── Numeric contract ──────────────────────────────────────────────────────
// OpenVINO CPU plugin arithmetic, probed against the bundled runtime with
// inference_precision=f32:
//  - f32, i16/u16, i32/u32 and boolean arithmetic matches eager (integer ops
//    wrap exactly like eager).
//  - f16/bf16 values are computed in f32: an intermediate Convert to f16/bf16
//    does not round (70000 stays finite), so narrow storage is not honoured
//    inside an island.
//  - f64 is computed in f32; i64/u64 are computed in 32 bits.
//  - i8/u8 add/sub saturate where eager wraps.
// Up-conversion of a narrow value into f32/i32 is exact, so narrow values may
// enter an island, but a slot that produces or computes in one runs natively.
// The exception is a matmul whose eager product is one f32 product rounded
// once into HALF/BFLOAT16 storage: it ends its island and runIsland makes
// that rounding with the eager conversion (see the MatMul contract).
// f32 transcendental kernels are OpenVINO's own approximations, so float
// islands match eager within kernel ULP tolerance rather than bit-exactly.

// Storage types whose OpenVINO CPU arithmetic matches eager exactly.
static bool isOvExactType(DataType type) {
  switch (type) {
    case DataType::FLOAT32:
    case DataType::INT32:
    case DataType::UINT32:
    case DataType::INT16:
    case DataType::UINT16:
    case DataType::BOOL:
      return true;
    default:
      return false;
  }
}

// Narrow storage types that convert exactly into an exact computation type;
// valid as island inputs, never as island-computed values.
static bool isOvExactInputOnlyType(DataType type) {
  switch (type) {
    case DataType::HALF:
    case DataType::BFLOAT16:
    case DataType::INT8:
    case DataType::UINT8:
      return true;
    default:
      return false;
  }
}

// Eager mixed-type arithmetic computes in promote_type3<X, Y, Z>
// (types/type_promote.h): the highest type_rank among operands and output,
// the earlier type winning ties. These mirror that ranking at runtime.
static int eagerTypeRank(DataType type) {
  switch (type) {
    case DataType::BOOL: return 1;
    case DataType::INT8:
    case DataType::UINT8: return 2;
    case DataType::INT16:
    case DataType::UINT16: return 3;
    case DataType::INT32:
    case DataType::UINT32: return 4;
    case DataType::INT64:
    case DataType::UINT64: return 5;
    case DataType::HALF:
    case DataType::BFLOAT16: return 6;
    case DataType::FLOAT32: return 7;
    case DataType::DOUBLE: return 8;
    default: return -1;
  }
}

static int eagerTypeRank(const ov::element::Type& type) {
  if (type == ov::element::boolean) return 1;
  if (type == ov::element::i8 || type == ov::element::u8) return 2;
  if (type == ov::element::i16 || type == ov::element::u16) return 3;
  if (type == ov::element::i32 || type == ov::element::u32) return 4;
  if (type == ov::element::i64 || type == ov::element::u64) return 5;
  if (type == ov::element::f16 || type == ov::element::bf16) return 6;
  if (type == ov::element::f32) return 7;
  if (type == ov::element::f64) return 8;
  return -1;
}

// OpenVINO computes i64/u64 in 32 bits, so an immutable i64/u64 constant is
// exact only when every value fits in int32.
static bool ovConstantFitsInt32(NDArray* array) {
  if (array == nullptr) return false;
  if (array->lengthOf() == 0) return true;
  if (!isOpenVinoDenseC(array) || array->buffer() == nullptr) return false;
  const LongType length = array->lengthOf();
  if (array->dataType() == DataType::INT64) {
    const auto* values = array->bufferAsT<LongType>();
    for (LongType index = 0; index < length; ++index) {
      if (values[index] < std::numeric_limits<int32_t>::min() ||
          values[index] > std::numeric_limits<int32_t>::max()) {
        return false;
      }
    }
    return true;
  }
  if (array->dataType() == DataType::UINT64) {
    const auto* values = array->bufferAsT<uint64_t>();
    for (LongType index = 0; index < length; ++index) {
      if (values[index] >
          static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
      }
    }
    return true;
  }
  return false;
}

// Output-slot indices and plan-slot indices are distinct index spaces once a
// multi-output op precedes a consumer; map each output slot to its producing
// plan slot and output ordinal.
static std::unordered_map<int, std::pair<int, int>> mapOutputProducers(
    NativeSlot* slots, int lastSlot) {
  std::unordered_map<int, std::pair<int, int>> producers;
  for (int slot = 0; slot <= lastSlot; ++slot) {
    for (int output = 0; output < slots[slot].wiring.numOutputs; ++output) {
      producers[slots[slot].wiring.outputSlotIndices[output]] = {slot, output};
    }
  }
  return producers;
}

// Eager storage dtype of output ordinal `ordinal` of plan slot `slotIndex`:
// the bound array when present, else the cached inferred shape.
static bool resolveSlotOutputDataType(NativeSlot* slots, int slotIndex,
                                      int ordinal, NDArray** outputSlots,
                                      int totalOutputSlots, DataType& type) {
  const int outputSlot = slots[slotIndex].wiring.outputSlotIndices[ordinal];
  if (outputSlots != nullptr && outputSlot >= 0 &&
      outputSlot < totalOutputSlots && outputSlots[outputSlot] != nullptr) {
    type = outputSlots[outputSlot]->dataType();
    return true;
  }
  const auto& cached = slots[slotIndex].shapeCache.cachedOutputShapes;
  if (ordinal < static_cast<int>(cached.size()) && cached[ordinal] != nullptr) {
    type = ArrayOptions::dataType(cached[ordinal]);
    return true;
  }
  return false;
}

// Eager storage dtype of input `input` of plan slot `slotIndex`; `external`
// is the bound array when the input is a graph input.
static bool resolveSlotInputDataType(
    NativeSlot* slots, int slotIndex, int input,
    const std::unordered_map<int, std::pair<int, int>>& producers,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    DataType& type, NDArray*& external) {
  const int source = slots[slotIndex].wiring.inputSourceIndices[input];
  external = nullptr;
  if (source < 0) {
    const int index = -(source + 1);
    if (externalInputs != nullptr && index < numExternalInputs) {
      external = externalInputs[index];
    }
    if (external == nullptr) return false;
    type = external->dataType();
    return true;
  }
  if (outputSlots != nullptr && source < totalOutputSlots &&
      outputSlots[source] != nullptr) {
    type = outputSlots[source]->dataType();
    return true;
  }
  const auto producer = producers.find(source);
  return producer != producers.end() &&
         resolveSlotOutputDataType(slots, producer->second.first,
                                   producer->second.second, outputSlots,
                                   totalOutputSlots, type);
}

static bool isOvNarrowFloatType(DataType type) {
  return type == DataType::HALF || type == DataType::BFLOAT16;
}

// Host-computed TF/native-style padding split for one spatial dim:
// pads_begin = floor(totalPad/2), pads_end = totalPad - pads_begin, where
// totalPad = max(0, (o-1)*s + eK - i) and eK = (k-1)*d + 1. This matches
// calcPadding2D/calcPadding3D/calcPaddingDeconv2D's SAME-mode pH (see
// libnd4j/include/ops/declarable/helpers/convolutions.h) interpreted as an
// asymmetric split: native's im2col/col2im apply a single pH value as a
// begin-offset and rely on the already-fixed output extent to bound the far
// side, which is exactly equivalent to this explicit begin/end split.
static void ovSamePad(int64_t i, int64_t o, int64_t k, int64_t s, int64_t d,
                      int64_t& padBegin, int64_t& padEnd) {
  const int64_t eK = (k - 1) * d + 1;
  const int64_t total = std::max<int64_t>(0, (o - 1) * s + eK - i);
  padBegin = total / 2;
  padEnd = total - padBegin;
}

// Fetches a plan slot's known (already-allocated) output array dims, the
// same source native's ConvolutionUtils::outputHeight/outputWidth read
// instead of recomputing the output size. Returns false if the output slot
// or its shape is not known at compile time.
static bool ovKnownOutputDims(NativeSlot* slots, int s, NDArray** outputSlots,
                              int totalOutputSlots, std::vector<int64_t>& dims) {
  if (slots[s].wiring.numOutputs <= 0) return false;
  const int outIdx = slots[s].wiring.outputSlotIndices[0];
  if (outIdx < 0 || outIdx >= totalOutputSlots || outputSlots == nullptr ||
      outputSlots[outIdx] == nullptr) {
    return false;
  }
  dims.clear();
  NDArray* out = outputSlots[outIdx];
  for (int d = 0; d < out->rankOf(); d++) dims.push_back(out->sizeAt(d));
  return true;
}

// Transposes a 4D/5D tensor between channel-last (NHWC/NDHWC) and
// channel-second (NCHW/NCDHW) layouts. Shared by conv2d/conv3d/
// depthwise_conv2d/maxpool2d/avgpool2d/deconv2d/deconv3d, all of which
// implement their actual math in OpenVINO's fixed [N,C,spatial...] layout.
static ov::Output<ov::Node> ovToChannelSecond(const ov::Output<ov::Node>& x, bool is3D) {
  std::vector<int64_t> perm = is3D ? std::vector<int64_t>{0, 4, 1, 2, 3}
                                   : std::vector<int64_t>{0, 3, 1, 2};
  auto permConst = ov::op::v0::Constant::create(ov::element::i64, {perm.size()}, perm);
  return std::make_shared<ov::op::v1::Transpose>(x, permConst)->output(0);
}
static ov::Output<ov::Node> ovToChannelLast(const ov::Output<ov::Node>& x, bool is3D) {
  std::vector<int64_t> perm = is3D ? std::vector<int64_t>{0, 2, 3, 4, 1}
                                   : std::vector<int64_t>{0, 2, 3, 1};
  auto permConst = ov::op::v0::Constant::create(ov::element::i64, {perm.size()}, perm);
  return std::make_shared<ov::op::v1::Transpose>(x, permConst)->output(0);
}

// Permutes a conv2d/deconv2d weight tensor from its native wFormat layout
// (see ConvolutionUtils::expectWeightsShape(wFormat,kH,kW,iC,oC) in
// convolutions.h: 0=[kH,kW,iC,oC], 1=[oC,iC,kH,kW], 2=[oC,kH,kW,iC]) into
// OV's required 4D filter layout: [oC,iC,kH,kW] for Convolution, or
// [iC,oC,kH,kW] for ConvolutionBackpropData (deconv2d's own call site passes
// iC/oC reversed into the SAME helper, so swapping iC<->oC in both the
// source and the OV target convention cancels out and this one permutation
// table serves both ops).
static ov::Output<ov::Node> ovPermuteWeights4D(const ov::Output<ov::Node>& w, int64_t wFormat) {
  if (wFormat == 1) return w;
  std::vector<int64_t> perm = (wFormat == 0) ? std::vector<int64_t>{3, 2, 0, 1}
                                             : std::vector<int64_t>{0, 3, 1, 2};
  auto permConst = ov::op::v0::Constant::create(ov::element::i64, {4}, perm);
  return std::make_shared<ov::op::v1::Transpose>(w, permConst)->output(0);
}
// Same reasoning as ovPermuteWeights4D, generalized to conv3dnew/deconv3d's
// 5D filters (ConvolutionUtils::expectWeightsShape(wFormat,kD,kH,kW,iC,oC)):
// 0=[kD,kH,kW,iC,oC], 1=[oC,iC,kD,kH,kW], 2=[oC,kD,kH,kW,iC] -> OV's
// [oC,iC,kD,kH,kW] (Convolution) / [iC,oC,kD,kH,kW] (ConvolutionBackpropData).
static ov::Output<ov::Node> ovPermuteWeights5D(const ov::Output<ov::Node>& w, int64_t wFormat) {
  if (wFormat == 1) return w;
  std::vector<int64_t> perm = (wFormat == 0) ? std::vector<int64_t>{4, 3, 0, 1, 2}
                                             : std::vector<int64_t>{0, 4, 1, 2, 3};
  auto permConst = ov::op::v0::Constant::create(ov::element::i64, {5}, perm);
  return std::make_shared<ov::op::v1::Transpose>(w, permConst)->output(0);
}

// Reads one static extent of a weight tensor's *native* (un-permuted) layout.
// Returns true and sets outDim only when that dimension is statically known.
// Used to replicate native's "derive kernel size from the weight tensor when
// the iArg is <= 0" fallback (see conv2d.cpp/conv3d.cpp/depthwiseConv2d.cpp/
// deconv2d.cpp/deconv3d.cpp) directly against the OV weight input, before any
// ovPermuteWeights4D/5D transpose runs.
static bool ovStaticWeightDim(const ov::Output<ov::Node>& w, int64_t idx, int64_t& outDim) {
  const auto& wShape = w.get_partial_shape();
  if (wShape.rank().is_dynamic() || idx < 0 || idx >= wShape.rank().get_length()) return false;
  if (!wShape[idx].is_static()) return false;
  outDim = wShape[idx].get_length();
  return true;
}

// conv2d is the one op among the five convolution lowerings whose native
// fallback (ConvolutionUtils::sizeOfKh/sizeOfKw in convolutions.h) IS
// wFormat-aware; conv3d/depthwiseConv2d/deconv2d/deconv3d instead read the
// raw weights->sizeAt(0/1[/2]) regardless of wFormat (see conv3d.cpp:47-49,
// depthwiseConv2d.cpp:47-48, deconv2d.cpp:50-51, deconv3d.cpp:47-49) -- this
// lowering replicates that exactly rather than "fixing" what native does.
static bool ovResolveConvKernel2D(const ov::Output<ov::Node>& weights, int64_t wFormat,
                                   bool wFormatAware, int64_t rawKhIdx, int64_t rawKwIdx,
                                   int64_t& kH, int64_t& kW) {
  if (kH > 0 && kW > 0) return true;
  int64_t khIdx = rawKhIdx, kwIdx = rawKwIdx;
  if (wFormatAware) {
    // sizeOfKh: wFormat 0->0, 1->2, else->1.  sizeOfKw: wFormat 0->1, 1->3, else->2.
    khIdx = (wFormat == 0) ? 0 : (wFormat == 1) ? 2 : 1;
    kwIdx = (wFormat == 0) ? 1 : (wFormat == 1) ? 3 : 2;
  }
  int64_t resolvedH = kH, resolvedW = kW;
  if (resolvedH <= 0 && !ovStaticWeightDim(weights, khIdx, resolvedH)) return false;
  if (resolvedW <= 0 && !ovStaticWeightDim(weights, kwIdx, resolvedW)) return false;
  if (resolvedH <= 0 || resolvedW <= 0) return false;
  kH = resolvedH;
  kW = resolvedW;
  return true;
}

// 3D counterpart of ovResolveConvKernel2D; all four 3D/depthwise/deconv
// fallbacks that use a raw index are wFormat-oblivious (see the comment
// above), so this only needs the raw kD/kH/kW indices (always 0,1,2).
static bool ovResolveConvKernel3D(const ov::Output<ov::Node>& weights,
                                   int64_t& kD, int64_t& kH, int64_t& kW) {
  int64_t resolvedD = kD, resolvedH = kH, resolvedW = kW;
  if (resolvedD <= 0 && !ovStaticWeightDim(weights, 0, resolvedD)) return false;
  if (resolvedH <= 0 && !ovStaticWeightDim(weights, 1, resolvedH)) return false;
  if (resolvedW <= 0 && !ovStaticWeightDim(weights, 2, resolvedW)) return false;
  if (resolvedD <= 0 || resolvedH <= 0 || resolvedW <= 0) return false;
  kD = resolvedD;
  kH = resolvedH;
  kW = resolvedW;
  return true;
}

// Declared native synonyms only; these are internal dispatch keys, never case folding.
static std::string ovDispatchName(const std::string& name) {
  if (name == "Sub" || name == "sub") return "subtract";
  if (name == "Mul") return "multiply";
  if (name == "Div") return "divide";
  if (name == "realdiv") return "RealDiv";
  if (name == "RDiv") return "reversedivide";
  if (name == "RSub") return "reversesubtract";
  if (name == "squareddifference") return "squaredsubtract";
  if (name == "bias_add") return "biasadd";
  if (name == "equal") return "equals";
  if (name == "set" || name == "copy") return "assign";
  if (name == "linear") return "identity";
  if (name == "mMul" || name == "mmul" || name == "gemm" || name == "gemv" || name == "dot") return "matmul";
  if (name == "tensordot") return "tensormmul";
  if (name == "get_rows") return "gather";
  if (name == "concat_v2" || name == "concatv2" || name == "ParallelConcat") return "concat";
  if (name == "pack" || name == "Pack") return "stack";
  if (name == "unpack") return "unstack";
  if (name == "AvgPool2D" || name == "AvgPool" || name == "avgpool") return "avgpool2d";
  if (name == "MaxPool2D" || name == "MaxPool" || name == "maxpool") return "maxpool2d";
  if (name == "Floor") return "floor";
  if (name == "Log1p") return "log1p";
  if (name == "reduce_normmax" || name == "reduce_norm_max") return "normmax";
  if (name == "lrelu") return "leakyrelu";
  // The declared convolution op is conv3dnew; conv3d is only this backend's internal key.
  if (name == "conv3dnew") return "conv3d";
  return name;
}

static bool isOvDenseMatMulOp(const std::string& opName) {
  return ovDispatchName(opName) == "matmul";
}

static bool isOvPowerContract(const NativeSlot& slot) {
  if (slot.ident.opName == "pow") {
    return slot.legacy.legacyOpType == LEGACY_SCALAR && slot.legacy.legacyOpNum == 31 &&
           slot.wiring.numInputs == 1 && slot.args.numTArgs >= 1 && slot.args.tArgs != nullptr;
  }
  return slot.ident.opName != "Pow" || slot.wiring.numInputs == 2;
}

// ─── MatMul contract ───────────────────────────────────────────────────────
// Dense matmul (generic/blas/matmul.cpp) is lowered as MatMul(a, b,
// transposeA, transposeB) from its integer arguments; its transZ and
// arithmetic arguments and alpha/beta floating arguments are lowered only at
// their defaults. Its storage contract is not elementwise promotion: the CPU
// MmulHelper computes in a's type (b is cast to it) and stores into the
// output once. The product is f32 when a is FLOAT32 and b widens exactly, or
// when a and b share HALF/BFLOAT16 storage (AggregateType accumulates in
// f32). The island computes that product in f32. A narrow output takes one
// round-to-nearest-even store, which runIsland makes with the eager
// conversion; the unrounded f32 value must not reach another island
// operation, so such a slot (a narrow anchor) ends its island.
// xw_plus_b casts x and w to their pairwise result type and the bias to x's
// type. tensormmul, batched_gemm and xw_plus_b's transposes take arguments
// that MatMul(a, b) does not express.
static std::string ovMatMulNativeReason(
    NativeSlot* slots, int slotIndex,
    const std::unordered_map<int, std::pair<int, int>>& producers,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots, bool& narrowAnchor) {
  narrowAnchor = false;
  const NativeSlot& slot = slots[slotIndex];
  const std::string opName = ovDispatchName(slot.ident.opName);
  const auto& args = slot.args;
  if (opName == "batch_matmul" ||
      opName == "tensormmul" ||
      opName == "batched_gemm") {
    return opName + " arguments are not lowered by MatMul(a, b)";
  }
  const bool xwPlusB = opName == "xw_plus_b";
  if (!xwPlusB && !isOvDenseMatMulOp(opName)) return {};

  if (xwPlusB) {
    for (int argument = 0; argument < args.numIArgs && argument < 3; ++argument) {
      if (args.iArgs[argument] != 0) return "xw_plus_b transposes are not lowered";
    }
  } else {
    const bool transposeOutput = args.numIArgs > 2 && args.iArgs[2] != 0;
    const bool serialArithmetic = args.numIArgs > 3 && args.iArgs[3] != 0;
    const double alpha = args.numTArgs > 0 ? args.tArgs[0] : 1.0;
    const double beta = args.numTArgs > 1 ? args.tArgs[1] : 0.0;
    if (transposeOutput || serialArithmetic || alpha != 1.0 || beta != 0.0) {
      return "matmul transZ/arithmetic/alpha/beta are not lowered";
    }
  }
  const int numInputs = xwPlusB ? 3 : 2;
  if (slot.wiring.numInputs != numInputs || slot.wiring.numOutputs != 1) {
    return opName + " expects " + std::to_string(numInputs) + " inputs and one output";
  }
  DataType types[3] = {DataType::UNKNOWN, DataType::UNKNOWN, DataType::UNKNOWN};
  DataType z = DataType::UNKNOWN;
  NDArray* external = nullptr;
  for (int input = 0; input < numInputs; ++input) {
    if (!resolveSlotInputDataType(slots, slotIndex, input, producers,
                                  externalInputs, numExternalInputs, outputSlots,
                                  totalOutputSlots, types[input], external)) {
      return opName + " input dtype is unknown at compile time";
    }
  }
  if (!resolveSlotOutputDataType(slots, slotIndex, 0, outputSlots,
                                 totalOutputSlots, z)) {
    return opName + " output dtype is unknown at compile time";
  }
  const DataType a = types[0], b = types[1];
  auto widensToF32 = [](DataType type) {
    return type == DataType::FLOAT32 || isOvNarrowFloatType(type);
  };

  if (xwPlusB) {
    if (a == DataType::FLOAT32 && widensToF32(b) && widensToF32(types[2]) &&
        z == DataType::FLOAT32 &&
        DataTypeUtils::pickPairwiseResultType(a, b) == DataType::FLOAT32) {
      return {};
    }
    return "xw_plus_b casts " + DataTypeUtils::asString(a) + " x " +
           DataTypeUtils::asString(b) + " + " + DataTypeUtils::asString(types[2]) +
           " -> " + DataTypeUtils::asString(z) + " outside an f32 product";
  }

  const bool f32Product = (a == DataType::FLOAT32 && widensToF32(b)) ||
                          (isOvNarrowFloatType(a) && b == a);
  if (f32Product && a == DataType::FLOAT32 && z == DataType::FLOAT32) return {};
  if (f32Product && isOvNarrowFloatType(z) && (a == DataType::FLOAT32 || z == a)) {
    narrowAnchor = true;
    return {};
  }
  return "matmul computes " + DataTypeUtils::asString(a) + " x " +
         DataTypeUtils::asString(b) + " -> " + DataTypeUtils::asString(z) +
         " in its first operand's storage, not as one f32 product";
}

// Empty when the slot's storage and computation types are exact in OpenVINO
// CPU; otherwise the reason the slot must run natively.
static std::string ovPrecisionNativeReason(
    NativeSlot* slots, int slotIndex,
    const std::unordered_map<int, std::pair<int, int>>& producers,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots) {
  const auto& wiring = slots[slotIndex].wiring;
  DataType computeType = DataType::UNKNOWN;
  auto admit = [&](DataType type) {
    if (eagerTypeRank(type) > eagerTypeRank(computeType)) computeType = type;
  };

  for (int output = 0; output < wiring.numOutputs; ++output) {
    DataType type = DataType::UNKNOWN;
    if (!resolveSlotOutputDataType(slots, slotIndex, output, outputSlots,
                                   totalOutputSlots, type)) {
      return "output " + std::to_string(output) +
             " dtype is unknown at compile time";
    }
    if (!isOvExactType(type)) {
      return "output dtype " + DataTypeUtils::asString(type) +
             " is not computed exactly by OpenVINO CPU";
    }
    admit(type);
  }

  for (int input = 0; input < wiring.numInputs; ++input) {
    const int source = wiring.inputSourceIndices[input];
    NDArray* array = nullptr;
    DataType type = DataType::UNKNOWN;
    if (!resolveSlotInputDataType(slots, slotIndex, input, producers,
                                  externalInputs, numExternalInputs,
                                  outputSlots, totalOutputSlots, type, array)) {
      return "input " + std::to_string(input) +
             " dtype is unknown at compile time";
    }
    if (isOvExactType(type) || isOvExactInputOnlyType(type)) {
      admit(type);
      continue;
    }
    const bool immutableConstant =
        source < 0 && wiring.inputSourceTypes != nullptr &&
        wiring.inputSourceTypes[input] == SOURCE_CONSTANT;
    if ((type == DataType::INT64 || type == DataType::UINT64) &&
        immutableConstant && ovConstantFitsInt32(array)) {
      admit(DataType::INT32);
      continue;
    }
    return "input dtype " + DataTypeUtils::asString(type) +
           " is not computed exactly by OpenVINO CPU";
  }

  if (computeType != DataType::UNKNOWN && !isOvExactType(computeType)) {
    return "computation dtype " + DataTypeUtils::asString(computeType) +
           " is not computed exactly by OpenVINO CPU";
  }
  return {};
}

// Empty when this op's exact iArg/wiring combination below implements the
// native op's full contract; otherwise the specific unimplemented
// combination, so the slot runs natively instead of silently approximating.
// Checked purely from iArgs/wiring (no tensor values needed), so this can
// run before island construction, mirroring ovMatMulNativeReason /
// ovPrecisionNativeReason above.
static std::string ovOpContractNativeReason(NativeSlot* slots, int slotIndex) {
  const NativeSlot& slot = slots[slotIndex];
  const std::string opName = ovDispatchName(slot.ident.opName);
  const auto& args = slot.args;

  static const std::unordered_set<std::string> kReduceOps = {
      "reduce_sum",     "reduce_max",       "reduce_mean",    "reduce_min",
      "reduce_prod",    "reduce_norm1",     "reduce_norm2",   "reduce_logsumexp",
      "reduce_variance", "reduce_stdev",    "normmax"};
  if (kReduceOps.count(opName) > 0) {
    // The lowering below reads axes from iArgs only. The 2-input (tensor-axes)
    // overload's axes are only known at execution time, not compile time.
    if (slot.wiring.numInputs >= 2) {
      return opName +
             ": dynamic tensor-valued axes input is not supported by this lowering";
    }
  }

  if (opName == "avgpool2d") {
    // OV AvgPool v1 has no dilation parameter at all.
    const int64_t dH = (args.numIArgs > 6) ? args.iArgs[6] : 1;
    const int64_t dW = (args.numIArgs > 7) ? args.iArgs[7] : 1;
    if (dH != 1 || dW != 1) {
      return "avgpool2d: OpenVINO AvgPool has no dilation support (dH/dW must both be 1)";
    }
    const int64_t extraParam0 = (args.numIArgs > 9) ? args.iArgs[9] : 0;
    if (extraParam0 != 0 && extraParam0 != 1) {
      return "avgpool2d: extraParam0 (iArgs[9]) must be 0 (exclude pad) or 1 (include pad)";
    }
  }

  if (opName == "depthwise_conv2d") {
    // Native depthwise_conv2d's own contract only documents VALID(0)/SAME(1);
    // decline anything else rather than guessing at an unverified CAUSAL path.
    const int64_t paddingMode = (args.numIArgs > 8) ? args.iArgs[8] : 0;
    if (paddingMode != 0 && paddingMode != 1) {
      return "depthwise_conv2d: only VALID(0)/SAME(1) padding modes are implemented";
    }
  }

  return {};
}

// Gather-family index contract (shared with the native CPU/CUDA helpers, the
// MLIR lowering and the Vulkan lowering): an index is CLAMPED into
// [0, dim - 1] per axis, c = v < 0 ? 0 : (v >= dim ? dim - 1 : v); negative
// indices are NOT wrapped. OpenVINO v8 Gather/GatherND wrap negative indices and
// zero-fill (Gather) or leave undefined (GatherND) out-of-range ones, so the
// clamp is materialized in-graph before the gather. It is computed from ShapeOf
// on the device-side graph, never from a host read of the indices.
//
// Clamp `indices` against data.shape[axis] (gather / embedding_lookup). `axis`
// may be negative; the v8 Gather over the static shape vector resolves it.
static ov::Output<ov::Node> ovClampGatherAxisIndices(const ov::Output<ov::Node>& data,
                                                     const ov::Output<ov::Node>& indices,
                                                     int64_t axis) {
  ov::Output<ov::Node> idx = indices;
  if (idx.get_element_type() != ov::element::i64)
    idx = std::make_shared<ov::op::v0::Convert>(idx, ov::element::i64)->output(0);
  auto shapeOf = std::make_shared<ov::op::v3::ShapeOf>(data, ov::element::i64);
  auto axisConst = ov::op::v0::Constant::create(ov::element::i64, {}, {axis});
  auto zeroAxis = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
  auto dim = std::make_shared<ov::op::v8::Gather>(shapeOf->output(0), axisConst, zeroAxis);
  auto one = ov::op::v0::Constant::create(ov::element::i64, {}, {1});
  auto lowest = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
  auto highest = std::make_shared<ov::op::v1::Subtract>(dim->output(0), one);
  auto atLeastZero = std::make_shared<ov::op::v1::Maximum>(idx, lowest);
  return std::make_shared<ov::op::v1::Minimum>(atLeastZero->output(0), highest->output(0))->output(0);
}

// Clamp every coordinate of gather_nd `indices` ([..., depth]) against
// data.shape[d] for d in [0, depth). Requires a static index depth; returns an
// empty Output (caller declines the slot) when the depth is dynamic or exceeds
// a static data rank.
static ov::Output<ov::Node> ovClampGatherNdIndices(const ov::Output<ov::Node>& data,
                                                   const ov::Output<ov::Node>& indices) {
  const auto& idxShape = indices.get_partial_shape();
  if (idxShape.rank().is_dynamic() || idxShape.rank().get_length() < 1) return {};
  const auto& depthDim = idxShape[idxShape.rank().get_length() - 1];
  if (depthDim.is_dynamic()) return {};
  const int64_t depth = depthDim.get_length();
  const auto& dataRank = data.get_partial_shape().rank();
  if (depth < 1 || (dataRank.is_static() && depth > dataRank.get_length())) return {};

  ov::Output<ov::Node> idx = indices;
  if (idx.get_element_type() != ov::element::i64)
    idx = std::make_shared<ov::op::v0::Convert>(idx, ov::element::i64)->output(0);
  std::vector<int64_t> leading(static_cast<size_t>(depth));
  for (int64_t d = 0; d < depth; d++) leading[static_cast<size_t>(d)] = d;
  auto shapeOf = std::make_shared<ov::op::v3::ShapeOf>(data, ov::element::i64);
  auto leadingConst = ov::op::v0::Constant::create(ov::element::i64, {static_cast<size_t>(depth)}, leading);
  auto zeroAxis = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
  auto dims = std::make_shared<ov::op::v8::Gather>(shapeOf->output(0), leadingConst, zeroAxis);
  auto one = ov::op::v0::Constant::create(ov::element::i64, {}, {1});
  auto lowest = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
  auto highest = std::make_shared<ov::op::v1::Subtract>(dims->output(0), one);
  auto atLeastZero = std::make_shared<ov::op::v1::Maximum>(idx, lowest);
  // [..., depth] vs [depth] broadcasts numpy-style along the last axis.
  return std::make_shared<ov::op::v1::Minimum>(atLeastZero->output(0), highest->output(0))->output(0);
}

// ─── sd_expm1 / sd_log1p subgraphs ──────────────────────────────────────────
// The OpenVINO opset has no Expm1 / Log1p, and its Elu / Selu / SoftPlus / Mish
// (and a composed log(x + 1)) evaluate exp(x) - 1 and log(1 + e^x), which cancel
// near 0 (expm1(1e-10) -> 0, softplus(-20) -> 0) where the native sd_expm1 /
// sd_log1p (templatemath.h) keep every digit. These build Kahan's forms instead:
// u - 1 is exact for u = exp(x) and for u = 1 + x, so the quotient restores the
// digits the rounding of u dropped. The CPU plugin runs them at the f32
// inference precision this backend pins. Constants carry the input's element type.
static ov::Output<ov::Node> ovScalarLike(const ov::Output<ov::Node>& x, double value) {
  return ov::op::v0::Constant::create(x.get_element_type(), ov::Shape{}, {value})->output(0);
}

// cmp ? ifTrue : ifFalse with cmp a C-style ordered comparison (false on NaN).
static ov::Output<ov::Node> ovSelect(const std::shared_ptr<ov::Node>& cmp, const ov::Output<ov::Node>& ifTrue,
                                     const ov::Output<ov::Node>& ifFalse) {
  return std::make_shared<ov::op::v1::Select>(cmp->output(0), ifTrue, ifFalse)->output(0);
}

// sd_exp's argument clamp to [-88, 88]; NaN fails both compares and passes through.
static ov::Output<ov::Node> ovClampExpArg(const ov::Output<ov::Node>& x) {
  auto hi = ovScalarLike(x, 88.0);
  auto lo = ovScalarLike(x, -88.0);
  auto upper = ovSelect(std::make_shared<ov::op::v1::Greater>(x, hi), hi, x);
  return ovSelect(std::make_shared<ov::op::v1::Less>(upper, lo), lo, upper);
}

// sd_exp<float16> / sd_expm1<float16> cap the float result at the FLOAT16 max
// (65504) before narrowing. An ordered compare keeps NaN (ov Minimum's NaN
// handling is plugin-defined). Other element types pass through unchanged.
static ov::Output<ov::Node> ovCapHalfMax(const ov::Output<ov::Node>& r) {
  if (r.get_element_type() != ov::element::f16) return r;
  auto halfMax = ovScalarLike(r, 65504.0);
  return ovSelect(std::make_shared<ov::op::v1::Greater>(r, halfMax), halfMax, r);
}

// sd_exp: exp of the [-88, 88]-clamped argument, FLOAT16 capped at 65504.
static ov::Output<ov::Node> ovSdExp(const ov::Output<ov::Node>& x) {
  return ovCapHalfMax(std::make_shared<ov::op::v0::Exp>(ovClampExpArg(x))->output(0));
}

// sd_log: p_log substitutes SD_EPSILON for an exact zero (either sign) before
// the log. The epsilon constant carries x's element type, so FLOAT16 /
// BFLOAT16 use the half-rounded epsilon exactly like p_log<float16/bfloat16>.
static ov::Output<ov::Node> ovSdLog(const ov::Output<ov::Node>& x) {
  auto isZero = std::make_shared<ov::op::v1::Equal>(x, ovScalarLike(x, 0.0));
  auto guarded = ovSelect(isZero, ovScalarLike(x, SD_EPSILON), x);
  return std::make_shared<ov::op::v0::Log>(guarded)->output(0);
}

// FLOAT16 / BFLOAT16 are storage types: sd_sigmoid and Swish evaluate in float
// and narrow once. Widen here, narrow with ovNarrowFrom.
static ov::Output<ov::Node> ovWidenHalf(const ov::Output<ov::Node>& x) {
  const auto type = x.get_element_type();
  if (type != ov::element::f16 && type != ov::element::bf16) return x;
  return std::make_shared<ov::op::v0::Convert>(x, ov::element::f32)->output(0);
}

static ov::Output<ov::Node> ovNarrowFrom(const ov::Output<ov::Node>& wide, const ov::Output<ov::Node>& like) {
  if (wide.get_element_type() == like.get_element_type()) return wide;
  return std::make_shared<ov::op::v0::Convert>(wide, like.get_element_type())->output(0);
}

// sd_sigmoid<ComputeT>: 1 / (1 + sd_exp(-x)) with the clamped exp, in float for
// 16-bit storage (no FLOAT16 cap: the exp is a float there). Returns the wide value.
static ov::Output<ov::Node> ovSdSigmoidWide(const ov::Output<ov::Node>& wideX) {
  auto one = ovScalarLike(wideX, 1.0);
  auto negX = std::make_shared<ov::op::v0::Negative>(wideX)->output(0);
  auto e = std::make_shared<ov::op::v0::Exp>(ovClampExpArg(negX))->output(0);
  auto denom = std::make_shared<ov::op::v1::Add>(one, e)->output(0);
  return std::make_shared<ov::op::v1::Divide>(one, denom)->output(0);
}

static ov::Output<ov::Node> ovSdSigmoid(const ov::Output<ov::Node>& x) {
  return ovNarrowFrom(ovSdSigmoidWide(ovWidenHalf(x)), x);
}

// sd_tanh<X, X> for s >= +0 or NaN (Mish's softplus): both native branches
// (the float copysign form and the generic pos_tanh) reduce there to
// p = pow((X)M_E, s * -2); (1 - p) / (1 + p). ov Tanh is a different formula.
static ov::Output<ov::Node> ovSdTanhNonNegative(const ov::Output<ov::Node>& s) {
  auto one = ovScalarLike(s, 1.0);
  auto e = ovScalarLike(s, 2.718281828459045235360287);
  auto exponent = std::make_shared<ov::op::v1::Multiply>(s, ovScalarLike(s, -2.0))->output(0);
  auto p = std::make_shared<ov::op::v1::Power>(e, exponent)->output(0);
  auto num = std::make_shared<ov::op::v1::Subtract>(one, p)->output(0);
  auto den = std::make_shared<ov::op::v1::Add>(one, p)->output(0);
  return std::make_shared<ov::op::v1::Divide>(num, den)->output(0);
}

// Swish / SiLU: AccT x * sd_sigmoid<AccT>(x), one narrowing to the storage type.
static ov::Output<ov::Node> ovSdSilu(const ov::Output<ov::Node>& x) {
  auto wideX = ovWidenHalf(x);
  auto product = std::make_shared<ov::op::v1::Multiply>(wideX, ovSdSigmoidWide(wideX))->output(0);
  return ovNarrowFrom(product, x);
}

// ops.h GELU (legacy transform "gelu"): d1 * sd_sigmoid<X, X>((X)1.702f * d1), each step a T
// operation. ov Gelu is the erf / tanh form, a different function.
static ov::Output<ov::Node> ovSdGelu(const ov::Output<ov::Node>& x) {
  auto scaled = std::make_shared<ov::op::v1::Multiply>(ovScalarLike(x, 1.702f), x)->output(0);
  return std::make_shared<ov::op::v1::Multiply>(x, ovSdSigmoid(scaled))->output(0);
}

// fused_gelu helper: x * (1 / (1 + sd_exp<float>(-1.702f * x))) evaluated in float for every
// float storage type, one narrowing to T.
static ov::Output<ov::Node> ovSdFusedGelu(const ov::Output<ov::Node>& x) {
  ov::Output<ov::Node> wideX = x;
  if (x.get_element_type() != ov::element::f32) {
    wideX = std::make_shared<ov::op::v0::Convert>(x, ov::element::f32)->output(0);
  }
  auto scaled = std::make_shared<ov::op::v1::Multiply>(ovScalarLike(wideX, 1.702f), wideX)->output(0);
  auto product = std::make_shared<ov::op::v1::Multiply>(wideX, ovSdSigmoidWide(scaled))->output(0);
  return ovNarrowFrom(product, x);
}

// scalar::RELU: x < threshold ? threshold : x with the threshold in T (NaN passes through).
static ov::Output<ov::Node> ovSdRelu(const ov::Output<ov::Node>& x, double threshold) {
  auto thr = ovScalarLike(x, threshold);
  return ovSelect(std::make_shared<ov::op::v1::Less>(x, thr), thr, x);
}

// scalar::RELU6: r = RELU(x, threshold); r < 6 ? r : 6 (a NaN r gives 6).
static ov::Output<ov::Node> ovSdRelu6(const ov::Output<ov::Node>& x, double threshold) {
  auto r = ovSdRelu(x, threshold);
  auto six = ovScalarLike(r, 6.0);
  return ovSelect(std::make_shared<ov::op::v1::Less>(r, six), r, six);
}

// sd_expm1: clamp, then u == 1 ? x : (u - 1 == -1 ? -1 : (u - 1) * (x / log(u))), u = exp(x).
// FLOAT16 results are clamped to the FLOAT16 max like sd_exp<float16>.
static ov::Output<ov::Node> ovSdExpm1(const ov::Output<ov::Node>& x) {
  auto c = ovClampExpArg(x);
  auto one = ovScalarLike(x, 1.0);
  auto minusOne = ovScalarLike(x, -1.0);
  auto u = std::make_shared<ov::op::v0::Exp>(c)->output(0);
  auto um1 = std::make_shared<ov::op::v1::Subtract>(u, one)->output(0);
  auto logU = std::make_shared<ov::op::v0::Log>(u)->output(0);
  auto ratio = std::make_shared<ov::op::v1::Divide>(c, logU)->output(0);
  ov::Output<ov::Node> r = std::make_shared<ov::op::v1::Multiply>(um1, ratio)->output(0);
  r = ovSelect(std::make_shared<ov::op::v1::Equal>(um1, minusOne), minusOne, r);
  r = ovSelect(std::make_shared<ov::op::v1::Equal>(u, one), c, r);
  return ovCapHalfMax(r);
}

// sd_log1p: u == 1 ? x : (log(u) == u ? log(u) : log(u) * (x / (u - 1))), u = 1 + x (the
// log(u) == u arm is u = +inf). The pole x == -1 is sd_log(0) = log(SD_EPSILON) of the
// element-typed epsilon (p_log's substitution); x < -1 and NaN give NaN.
static ov::Output<ov::Node> ovSdLog1p(const ov::Output<ov::Node>& x) {
  auto one = ovScalarLike(x, 1.0);
  auto u = std::make_shared<ov::op::v1::Add>(x, one)->output(0);
  auto logU = std::make_shared<ov::op::v0::Log>(u)->output(0);
  auto um1 = std::make_shared<ov::op::v1::Subtract>(u, one)->output(0);
  auto ratio = std::make_shared<ov::op::v1::Divide>(x, um1)->output(0);
  ov::Output<ov::Node> r = std::make_shared<ov::op::v1::Multiply>(logU, ratio)->output(0);
  r = ovSelect(std::make_shared<ov::op::v1::Equal>(logU, u), logU, r);
  r = ovSelect(std::make_shared<ov::op::v1::Equal>(u, one), x, r);
  auto pole = std::make_shared<ov::op::v0::Log>(ovScalarLike(x, SD_EPSILON))->output(0);
  return ovSelect(std::make_shared<ov::op::v1::Equal>(x, ovScalarLike(x, -1.0)), pole, r);
}

// sd_softplus: (x > 0 ? x : 0) + sd_log1p(sd_exp(-|x|)).
static ov::Output<ov::Node> ovSdSoftplus(const ov::Output<ov::Node>& x) {
  auto zero = ovScalarLike(x, 0.0);
  auto maxVal = ovSelect(std::make_shared<ov::op::v1::Greater>(x, zero), x, zero);
  auto negAbs = std::make_shared<ov::op::v0::Negative>(std::make_shared<ov::op::v0::Abs>(x)->output(0));
  auto expNeg = ovSdExp(negAbs->output(0));
  return std::make_shared<ov::op::v1::Add>(maxVal, ovSdLog1p(expNeg))->output(0);
}

// Thread-local native executor for mixed-segment interleaving
thread_local OpenVinoGraphBackend::NativeSlotExecutor OpenVinoGraphBackend::nativeExecutor_ = nullptr;

void OpenVinoGraphBackend::setNativeSlotExecutor(NativeSlotExecutor executor) {
  nativeExecutor_ = std::move(executor);
}

void OpenVinoGraphBackend::clearNativeSlotExecutor() {
  nativeExecutor_ = nullptr;
}

// ─── Singleton ──────────────────────────────────────────────────────────────

OpenVinoGraphBackend& OpenVinoGraphBackend::getInstance() {
  static OpenVinoGraphBackend* instance = nullptr;
  static std::once_flag initFlag;
  std::call_once(initFlag, []() {
    instance = new OpenVinoGraphBackend();
  });
  return *instance;
}

OpenVinoGraphBackend::OpenVinoGraphBackend() {
  // Configure OpenVINO for low-latency single-request inference (autoregressive decode).
  try {
    int numThreads = sd::Environment::getInstance().maxMasterThreads();
    if (numThreads <= 0) numThreads = std::thread::hardware_concurrency();
    core_.set_property("CPU", ov::inference_num_threads(numThreads));

    // LATENCY mode = single stream, all threads for intra-op parallelism.
    // THROUGHPUT mode replicates model buffers per stream → OOM on large models.
    // For autoregressive decode (single request), LATENCY with many threads
    // gives maximum parallelism within each matmul/attention op.
    core_.set_property("CPU", ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));

    // Single outstanding infer request — no queuing overhead for sequential decode.
    core_.set_property("CPU", ov::hint::num_requests(1));

    // Disable hyper-threading: use physical cores only.
    // HT siblings share execution units and memory bandwidth — using both
    // halves effective per-thread bandwidth for memory-bound matmul/attention.
    core_.set_property("CPU", ov::hint::enable_hyper_threading(false));

    // Pin threads to physical cores to eliminate OS scheduler jitter between
    // decode steps. On Linux this is the default with LATENCY hint, but
    // setting explicitly ensures it's active regardless of platform.
    core_.set_property("CPU", ov::hint::enable_cpu_pinning(true));

    // On hybrid CPUs (Intel Alder Lake+), prefer P-cores only.
    // E-cores have lower IPC and clock speed — mixing them in slows down
    // the critical path for latency-sensitive decode.
    core_.set_property("CPU", ov::hint::scheduling_core_type(ov::hint::SchedulingCoreType::PCORE_ONLY));

    // Pin f32 inference precision. The plugin otherwise defaults to bf16 on
    // AMX/AVX512_BF16 machines, which would make f32 islands diverge from
    // eager by machine (see the numeric contract above).
    core_.set_property("CPU", ov::hint::inference_precision(ov::element::f32));

    // Enable OpenVINO disk cache for compiled models.
    // Content-based: identical model topologies share cached artifacts across
    // process restarts, eliminating recompilation overhead on warm starts.
    const char* home = std::getenv("HOME");
    if (home) {
      std::string cacheDir = std::string(home) + "/.nd4j/openvino_cache";
      core_.set_property(ov::cache_dir(cacheDir));
      DSP_DIAG(COMPILE, "OpenVINO: configured CPU with %d threads, LATENCY mode, "
               "HT=off, pinning=on, P-core-only, disk cache=%s",
               numThreads, cacheDir.c_str());
    } else {
      DSP_DIAG(COMPILE, "OpenVINO: configured CPU with %d threads, LATENCY mode, "
               "HT=off, pinning=on, P-core-only (no disk cache — HOME not set)",
               numThreads);
    }
    DSP_DIAG(COMPILE, "OpenVINO: CPU native FP16 ISA: %s (f16 island inputs %s; "
             "inference precision f32)",
             kCpuHasNativeFp16 ? "YES" : "NO",
             kCpuHasNativeFp16 ? "converted by the plugin" : "converted to f32 on the host");
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
    DSP_DIAG(COMPILE, "OpenVINO: failed to set properties: %s", e.what());
  }
}

OpenVinoGraphBackend::~OpenVinoGraphBackend() = default;

// ─── Availability ───────────────────────────────────────────────────────────

bool OpenVinoGraphBackend::isAvailable() const {
  // If we compiled with HAVE_OPENVINO, the runtime is available
  // Check that "CPU" device is present
  try {
    auto devices = const_cast<ov::Core&>(core_).get_available_devices();
    for (const auto& dev : devices) {
      if (dev == "CPU") return true;
    }
  } catch (...) {
    safeSetErrorContext(1, "OpenVinoGraphBackend: failed to enumerate available devices");
    return false;
  }
  return false;
}

bool OpenVinoGraphBackend::isResolvable(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_OPENVINO ||
         request.executionMode == GraphExecutionMode::GEM_AUTO ||
         request.executionMode == GraphExecutionMode::GEM_PORTABLE_REPLAY;
}

int OpenVinoGraphBackend::resolutionPriority(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_OPENVINO ? 1000 : 600;
}

// ─── Data type mapping ──────────────────────────────────────────────────────

ov::element::Type OpenVinoGraphBackend::mapDataType(DataType dt) {
  switch (dt) {
    case DataType::FLOAT32: return ov::element::f32;
    case DataType::HALF: return ov::element::f16;
    case DataType::BFLOAT16: return ov::element::bf16;
    case DataType::DOUBLE: return ov::element::f64;
    case DataType::INT8: return ov::element::i8;
    case DataType::INT16: return ov::element::i16;
    case DataType::INT32: return ov::element::i32;
    case DataType::INT64: return ov::element::i64;
    case DataType::UINT8: return ov::element::u8;
    case DataType::UINT16: return ov::element::u16;
    case DataType::UINT32: return ov::element::u32;
    case DataType::UINT64: return ov::element::u64;
    case DataType::BOOL: return ov::element::boolean;
    default:
      throw std::invalid_argument("OpenVINO has no element type for " +
                                  DataTypeUtils::asString(dt));
  }
}

// ─── Op mappability check ───────────────────────────────────────────────────

bool OpenVinoGraphBackend::isOpenVinoMappable(const std::string& opName) {
  // Use a static set for O(1) lookup
  // Exact native declarations, declared synonyms, and legacy op names only.
  // Import-framework spellings (Add, MatMul, Conv3d, ...) are not native aliases.
  static const std::unordered_set<std::string> mappable = {
    "add", "subtract", "Sub", "sub", "multiply", "Mul", "divide", "Div", "realdiv", "RealDiv",
    "Pow", "minimum", "maximum", "mod", "floormod", "floordiv",
    "reversedivide", "RDiv", "reversesubtract", "RSub", "squaredsubtract", "squareddifference",
    "min_pairwise", "max_pairwise", "swish_mul", "biasadd", "bias_add", "prelu",
    "bitwise_and", "bitwise_or", "bitwise_xor", "shift_bits", "rshift_bits",
    "relu", "sigmoid", "tanh", "exp", "log", "sqrt", "abs", "neg", "gelu", "silu", "swish", "elu",
    "ceil", "floor", "Floor", "round", "square", "sin", "cos", "erf", "softplus", "mish",
    "hardsigmoid", "hard_sigmoid", "ClipByValue", "clipbyvalue", "Reciprocal", "rsqrt",
    "sign", "erfc", "log1p", "Log1p", "leakyrelu", "lrelu", "selu", "softsign", "hardtanh", "relu6",
    "thresholdedrelu", "toggle_bits", "fused_gelu",
    "pow", "add_scalar", "sub_scalar", "mul_scalar", "div_scalar",
    "matmul", "mmul", "mMul", "gemm", "gemv", "dot", "tensormmul", "tensordot", "batched_gemm",
    "xw_plus_b", "fused_gemm_swiglu", "softmax", "log_softmax", "layer_norm", "rms_norm",
    "rms_norm_linear", "batchnorm", "fused_layer_norm",
    "reduce_sum", "reduce_max", "reduce_mean", "reduce_min", "reduce_prod", "reduce_norm1", "reduce_norm2",
    "reduce_logsumexp", "reduce_variance", "reduce_stdev", "reduce_norm_max", "reduce_normmax",
    "reshape", "reshape_no_copy", "permute", "transpose", "squeeze", "expand_dims", "flatten", "flatten_2d",
    "triu", "broadcast_to", "reshapeas", "gather", "gather_nd", "concat", "split", "split_v",
    "unstack", "unpack", "slice", "strided_slice", "stack", "pack", "Pack", "tile", "repeat", "pad", "mirror_pad", "reverse", "reverse_v2", "embedding_lookup",
    "get_rows", "concat_v2", "concatv2", "ParallelConcat", "AvgPool2D", "AvgPool", "avgpool", "MaxPool2D", "MaxPool", "maxpool",
    "greater", "less", "equals", "equal", "not_equals", "greater_equal", "less_equal",
    "boolean_and", "boolean_or", "boolean_not", "boolean_xor", "select", "Where", "where_np",
    "cast", "Cast", "identity", "linear", "assign", "set", "copy", "zeros_like", "ones_as", "zeros_as",
    "range", "fill", "shape_of", "create", "set_scalar", "min_max_datatype", "eye", "lin_space", "size_at", "size", "rank", "onehot", "sequence_mask",
    "conv2d", "conv3dnew", "depthwise_conv2d", "causal_conv1d", "maxpool2d", "avgpool2d", "deconv2d", "deconv3d",
    "gated_delta_rule", "mamba2_ssm", "rope", "fused_rope", "dot_product_attention", "dot_product_attention_v2",
    "multi_head_dot_product_attention", "onnx_multi_head_attention"
  };

  return mappable.count(opName) > 0;
}

// ─── Native-deferred ops ────────────────────────────────────────────────────
// These ops are in the mappable list (for canFuseSegment coverage), but are
// too complex or stateful to decompose into OV opset. They run natively via
// the NativeSlotExecutor callback during mixed-segment execution.

bool OpenVinoGraphBackend::isNativeDeferredOp(const std::string& opName) {
  // Only genuinely sequential/stateful ops that CAN'T be decomposed into a
  // static OV graph. Everything else should be properly implemented.
  static const std::unordered_set<std::string> deferred = {
    // Sequential SSM recurrence: state[t] depends on state[t-1]. No OV scan op.
    "gated_delta_rule", "mamba2_ssm",
    "rope", "fused_rope",
    "dot_product_attention", "dot_product_attention_v2",
    "multi_head_dot_product_attention", "onnx_multi_head_attention",
  };
  return deferred.count(opName) > 0;
}

// ─── canFuseSegment ─────────────────────────────────────────────────────────

// Ops that benefit from OpenVINO execution even as a single op
static bool isOvSingleOpWorthCompiling(const std::string& opName) {
  static const std::unordered_set<std::string> worthwhile = {
    "matmul", "softmax", "layer_norm", "rms_norm", "rms_norm_linear",
    "fused_gemm_swiglu", "batchnorm", "conv2d", "avgpool2d", "maxpool2d", "Where", "select",
    // Rest of the convolution family: conv2d was already listed, but its
    // siblings pay the same single structural-op OV compile cost for the
    // same benefit (device-side conv instead of a native round-trip), and
    // the accuracy suite exercises all five conv-family ops as single-op
    // graphs (DspOpenVinoAccuracyTest Tests 10-14). Leaving them out would
    // make canFuseSegment silently decline the very F1 kernel-size-from-
    // weights fix for 4 of the 5 ops it covers.
    "conv3d", "depthwise_conv2d", "deconv2d", "deconv3d",
    // Reduce family: a single reduction still saves a full host round-trip
    // (compute the axis-reduce on the OV device graph instead of falling
    // back to native), so the whole family is worth compiling alone, not
    // just the two members (reduce_variance/reduce_stdev) that happened to
    // have existing regression tests asserting OpenVINO compilation.
    "reduce_sum", "reduce_max", "reduce_mean", "reduce_min", "reduce_prod",
    "reduce_norm1", "reduce_norm2", "reduce_logsumexp", "reduce_variance",
    "reduce_stdev", "normmax",
  };
  return worthwhile.count(ovDispatchName(opName)) > 0;
}

bool OpenVinoGraphBackend::canFuseSegment(NativeSlot* slots, int start, int end) {
  if (dsp::hasNonLegacyMatmulArithmetic(slots, start, end)) return false;
  int mappableOps = 0;
  int totalOps = 0;

  for (int i = start; i <= end; i++) {
    if (!isOvPowerContract(slots[i])) return false;
    totalOps++;
    if (isOpenVinoMappable(slots[i].ident.opName)) {
      mappableOps++;
    } else {
      DSP_DIAG(BACKEND, "OpenVinoGraphBackend::canFuseSegment: unmappable op '%s' at slot %d",
               slots[i].ident.opName.c_str(), i);
    }
  }

  // Accept if all ops are either OV-mappable or native-deferred.
  // Need at least 1 OV-compilable op (non-deferred) to justify the segment.
  int ovCompilableOps = 0;
  for (int i = start; i <= end; i++) {
    if (isOpenVinoMappable(slots[i].ident.opName) && !isNativeDeferredOp(slots[i].ident.opName)) {
      ovCompilableOps++;
    }
  }
  bool canFuse = mappableOps == totalOps && ovCompilableOps >= 1;

  // A single-op segment pays the full OV compile/dispatch overhead with no
  // fusion benefit, so it must be independently worthwhile (see
  // isOvSingleOpWorthCompiling) rather than merely "mappable". Segments of
  // 2+ ops are unaffected -- their fusion benefit already justifies the
  // overhead regardless of which individual ops are in the worthwhile list.
  if (canFuse && start == end) {
    canFuse = isOvSingleOpWorthCompiling(slots[start].ident.opName);
    if (!canFuse) {
      DSP_DIAG(SEGMENT,
               "OpenVinoGraphBackend::canFuseSegment [%d-%d]: single op '%s' "
               "is mappable but not worth compiling alone",
               start, end, slots[start].ident.opName.c_str());
    }
  }

  DSP_DIAG(SEGMENT, "OpenVinoGraphBackend::canFuseSegment [%d-%d]: mappable=%d/%d ovCompilable=%d canFuse=%s",
           start, end, mappableOps, totalOps, ovCompilableOps, canFuse ? "true" : "false");
  return canFuse;
}

// ─── computeIslandTopologyHash ──────────────────────────────────────────────
// Produces a slot-index-agnostic hash from canonical operation identity,
// normalized dataflow, exact tensor layouts, frozen arguments, and visible
// outputs. Segments from different transformer layers share a CompiledModel
// only when their complete lowering contract is identical.

uint64_t OpenVinoGraphBackend::computeIslandTopologyHash(
    NativeSlot* slots, int startSlot, int endSlot,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    const std::vector<int>& inputSourceMap,
    const std::vector<int>& outputSourceMap) {

  uint64_t h = 0xcbf29ce484222325ULL;  // FNV-1a offset basis
  auto mix = [&](uint64_t v) {
    h ^= v;
    h *= 0x100000001b3ULL;  // FNV-1a prime
  };

  int numSlots = endSlot - startSlot + 1;
  mix(static_cast<uint64_t>(numSlots));

  // Normalize absolute output-slot and external/boundary source indices so
  // equivalent transformer layers still share despite different slot numbers.
  std::unordered_map<int, uint64_t> internalOutputIdentity;
  for (int s = startSlot; s <= endSlot; ++s) {
    for (int output = 0; output < slots[s].wiring.numOutputs; ++output) {
      const int outputSlot = slots[s].wiring.outputSlotIndices[output];
      internalOutputIdentity[outputSlot] =
          (static_cast<uint64_t>(s - startSlot) << 32) |
          static_cast<uint32_t>(output);
    }
  }
  std::unordered_map<int, size_t> parameterIdentity;
  for (size_t parameter = 0; parameter < inputSourceMap.size(); ++parameter) {
    parameterIdentity.emplace(inputSourceMap[parameter], parameter);
  }

  // buildIsland types an unbound source from its producer's cached inferred
  // shape, so that shape distinguishes otherwise-identical topologies.
  const auto preIslandProducers = mapOutputProducers(slots, startSlot - 1);
  auto mixCachedDescriptor = [&](int producerSlot, int ordinal) {
    const auto& cached = slots[producerSlot].shapeCache.cachedOutputShapes;
    if (ordinal >= static_cast<int>(cached.size()) || cached[ordinal] == nullptr) {
      mix(0);
      return;
    }
    const LongType* shapeInfo = cached[ordinal];
    mix(2);
    mix(static_cast<uint64_t>(ArrayOptions::dataType(shapeInfo)));
    const int rank = shape::rank(shapeInfo);
    mix(static_cast<uint64_t>(rank));
    for (int dimension = 0; dimension < rank; ++dimension) {
      mix(static_cast<uint64_t>(shape::shapeOf(shapeInfo)[dimension]));
    }
  };
  auto mixArrayDescriptor = [&](NDArray* array) {
    if (array == nullptr) {
      mix(0);
      return;
    }
    mix(1);
    mix(static_cast<uint64_t>(array->dataType()));
    mix(static_cast<uint64_t>(array->rankOf()));
    mix(static_cast<uint64_t>(array->ordering()));
    for (int dimension = 0; dimension < array->rankOf(); ++dimension) {
      mix(static_cast<uint64_t>(array->sizeAt(dimension)));
      mix(static_cast<uint64_t>(array->strideAt(dimension)));
    }
  };

  for (int s = startSlot; s <= endSlot; s++) {
    mix(static_cast<uint64_t>(slots[s].ident.opHash));

    // Hash number of inputs and outputs
    mix(static_cast<uint64_t>(slots[s].wiring.numInputs));
    mix(static_cast<uint64_t>(slots[s].wiring.numOutputs));

    // Hash normalized producer identity and the exact bound layout.
    for (int i = 0; i < slots[s].wiring.numInputs; i++) {
      int srcIdx = slots[s].wiring.inputSourceIndices[i];
      const auto internal = internalOutputIdentity.find(srcIdx);
      if (internal != internalOutputIdentity.end()) {
        mix(0x11);
        mix(internal->second);
      } else {
        const auto parameter = parameterIdentity.find(srcIdx);
        mix(0x22);
        mix(parameter != parameterIdentity.end()
                ? static_cast<uint64_t>(parameter->second)
                : std::numeric_limits<uint64_t>::max());
      }
      if (slots[s].wiring.inputSourceTypes != nullptr) {
        mix(static_cast<uint64_t>(slots[s].wiring.inputSourceTypes[i]));
      }
      NDArray* arr = nullptr;
      if (srcIdx < 0) {
        int extIdx = -(srcIdx + 1);
        if (extIdx < numExternalInputs) arr = externalInputs[extIdx];
      } else if (srcIdx < totalOutputSlots) {
        arr = outputSlots[srcIdx];
      }
      const auto producer = preIslandProducers.find(srcIdx);
      if (arr == nullptr && producer != preIslandProducers.end()) {
        mixCachedDescriptor(producer->second.first, producer->second.second);
      } else {
        mixArrayDescriptor(arr);
      }
    }

    for (int output = 0; output < slots[s].wiring.numOutputs; ++output) {
      const int outputSlot = slots[s].wiring.outputSlotIndices[output];
      NDArray* outputArray = outputSlot >= 0 && outputSlot < totalOutputSlots
                                 ? outputSlots[outputSlot]
                                 : nullptr;
      if (outputArray == nullptr) {
        mixCachedDescriptor(s, output);
      } else {
        mixArrayDescriptor(outputArray);
      }
    }

    mix(static_cast<uint64_t>(slots[s].args.numIArgs));
    for (int a = 0; a < slots[s].args.numIArgs; a++) {
      mix(static_cast<uint64_t>(slots[s].args.iArgs[a]));
    }
    mix(static_cast<uint64_t>(slots[s].args.numTArgs));
    for (int a = 0; a < slots[s].args.numTArgs; ++a) {
      uint64_t bits = 0;
      std::memcpy(&bits, &slots[s].args.tArgs[a], sizeof(bits));
      mix(bits);
    }
    mix(static_cast<uint64_t>(slots[s].args.numBArgs));
    for (int a = 0; a < slots[s].args.numBArgs; ++a) {
      mix(slots[s].args.bArgs[a] ? 1 : 0);
    }
    mix(static_cast<uint64_t>(slots[s].args.numDArgs));
    for (int a = 0; a < slots[s].args.numDArgs; ++a) {
      mix(static_cast<uint64_t>(slots[s].args.dArgs[a]));
    }
    mix(static_cast<uint64_t>(slots[s].args.numSArgs));
    for (int a = 0; a < slots[s].args.numSArgs; ++a) {
      for (char character : slots[s].args.sArgs[a]) {
        mix(static_cast<unsigned char>(character));
      }
      mix(0xFF);
    }
  }

  mix(static_cast<uint64_t>(inputSourceMap.size()));
  mix(static_cast<uint64_t>(outputSourceMap.size()));
  for (int outputSlot : outputSourceMap) {
    const auto output = internalOutputIdentity.find(outputSlot);
    mix(output != internalOutputIdentity.end()
            ? output->second
            : std::numeric_limits<uint64_t>::max());
  }

  return h;
}

// ─── buildIsland ────────────────────────────────────────────────────────────
// Builds an OV model from a contiguous range of OV-compilable slots.

OpenVinoGraphBackend::OvIsland OpenVinoGraphBackend::buildIsland(
    NativeSlot* slots, int startSlot, int endSlot,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    int totalSlots,
    const int* requestedOutputSlotIndices,
    int numRequestedOutputs) {

  OvIsland result;
  result.startSlot = startSlot;
  result.endSlot = endSlot;

  // Track tensor nodes by their source index (slot output index or external input)
  // Key: >=0 = outputSlot index, <0 = -(externalInputIndex+1)
  std::unordered_map<int, ov::Output<ov::Node>> tensorMap;

  // Collect which slot outputs are produced within this segment
  std::unordered_set<int> segmentOutputs;
  for (int s = startSlot; s <= endSlot; s++) {
    for (int o = 0; o < slots[s].wiring.numOutputs; o++) {
      segmentOutputs.insert(slots[s].wiring.outputSlotIndices[o]);
    }
  }

  // Scan for concat ops in the segment and collect which (srcIdx, dim) pairs
  // need dynamic dims. Concat inputs on the concat axis may have different sizes
  // (e.g. KV cache [1,3,0,64] vs new token [1,3,679,64]) — marking that axis
  // dynamic prevents OpenVINO's concat shape inference from failing.
  std::unordered_map<int, std::unordered_set<int>> dynamicDims;  // srcIdx -> set of dim indices
  for (int s = startSlot; s <= endSlot; s++) {
    const std::string& op = slots[s].ident.opName;
    if (op == "concat" || op == "Concat" || op == "concat_v2") {
      int axis = (slots[s].args.numIArgs > 0) ? static_cast<int>(slots[s].args.iArgs[0]) : 0;
      for (int inp = 0; inp < slots[s].wiring.numInputs; inp++) {
        int srcIdx = slots[s].wiring.inputSourceIndices[inp];
        if (axis < 0) {
          // Negative axis — resolve later when we know rank
          dynamicDims[srcIdx].insert(-1);  // sentinel: mark all dims dynamic
        } else {
          dynamicDims[srcIdx].insert(axis);
        }
      }
    }
  }

  // Create OV parameters for external inputs and pre-segment slot outputs
  const auto preIslandProducers = mapOutputProducers(slots, startSlot - 1);
  ov::ParameterVector params;
  std::vector<int> inputSourceMap;  // maps param index -> source index
  std::vector<bool> inputIsImmutable;

  for (int s = startSlot; s <= endSlot; s++) {
    for (int inp = 0; inp < slots[s].wiring.numInputs; inp++) {
      int srcIdx = slots[s].wiring.inputSourceIndices[inp];
      if (tensorMap.count(srcIdx)) continue;

      bool isExternal = (srcIdx < 0);
      bool isPreSegment = (!isExternal && segmentOutputs.find(srcIdx) == segmentOutputs.end());

      if (isExternal || isPreSegment) {
        NDArray* arr = nullptr;
        if (isExternal) {
          int extIdx = -(srcIdx + 1);
          if (extIdx < numExternalInputs && externalInputs) arr = externalInputs[extIdx];
        } else {
          if (srcIdx < totalOutputSlots && outputSlots) arr = outputSlots[srcIdx];
        }
        // Use actual shapes for static dims (best performance), with these dims
        // marked dynamic:
        //  1. Concat axes (collected in dynamicDims above)
        //  2. Any dim where compile-time value is 0 (empty placeholder) — these
        //     are typically uninitialized buffers that get populated at runtime
        //  3. If ANY dim of an input is 0, mark ALL dims of that input dynamic
        //     because the whole tensor is "uninitialized" and may grow.
        auto& dynSet = dynamicDims[srcIdx];
        bool allDynamic = dynSet.count(-1) > 0;
        ov::PartialShape pshape;
        ov::element::Type dtype = ov::element::f32;
        int rank = 0;
        const LongType* shapeSrc = nullptr;
        if (arr) {
          if (!isOpenVinoDenseC(arr)) {
            DSP_DIAG(COMPILE,
                     "OpenVINO: parameter source %d has unsupported non-dense-C layout",
                     srcIdx);
            return result;
          }
          rank = arr->rankOf();
          dtype = mapDataType(arr->dataType());
          // Detect empty tensor — any dim == 0
          for (int d = 0; d < rank; d++) {
            if (arr->sizeAt(d) == 0) { allDynamic = true; break; }
          }
        } else if (!isExternal) {
          const auto producer = preIslandProducers.find(srcIdx);
          const auto* cached = producer == preIslandProducers.end()
                                   ? nullptr
                                   : &slots[producer->second.first].shapeCache.cachedOutputShapes;
          const int ordinal = producer == preIslandProducers.end() ? 0 : producer->second.second;
          if (cached != nullptr && ordinal < static_cast<int>(cached->size()) &&
              (*cached)[ordinal] != nullptr) {
            shapeSrc = (*cached)[ordinal];
            rank = shape::rank(shapeSrc);
            dtype = mapDataType(ArrayOptions::dataType(shapeSrc));
            for (int d = 0; d < rank; d++) {
              if (shape::shapeOf(shapeSrc)[d] == 0) { allDynamic = true; break; }
            }
          }
        }
        for (int d = 0; d < rank; d++) {
          int64_t dimVal = arr ? arr->sizeAt(d) : (shapeSrc ? shape::shapeOf(shapeSrc)[d] : -1);
          if (dimVal <= 0 || allDynamic || dynSet.count(d) > 0) {
            pshape.push_back(ov::Dimension::dynamic());
          } else {
            pshape.push_back(dimVal);
          }
        }
        // rank == 0 → empty pshape (true scalar)
        // Use the dtype we already computed (may be from cachedOutputShapes when arr is null)
        //
        // f16 parameters: without native FP16 ISA (AVX512-FP16 / AMX-FP16) the
        // island reads them as f32 and runIsland converts on the host; with it,
        // the plugin converts under the pinned f32 inference precision. The
        // conversion is exact either way, and islands never produce f16 values
        // (see the numeric contract above).
        auto paramDtype = dtype;
        if (!kCpuHasNativeFp16 && dtype == ov::element::f16) {
          paramDtype = ov::element::f32;
        }
        auto param = std::make_shared<ov::op::v0::Parameter>(paramDtype, pshape);
        params.push_back(param);
        tensorMap[srcIdx] = param->output(0);
        inputSourceMap.push_back(srcIdx);
        inputIsImmutable.push_back(
            isExternal && slots[s].wiring.inputSourceTypes != nullptr &&
            slots[s].wiring.inputSourceTypes[inp] == SOURCE_CONSTANT);
        DSP_DIAG(COMPILE, "OpenVINO: buildIsland[%d-%d] param srcIdx=%d shape=%s dtype=%s%s allDynamic=%d hasArr=%d",
                 startSlot, endSlot, srcIdx, pshape.to_string().c_str(),
                 paramDtype.get_type_name().c_str(),
                 (paramDtype != dtype) ? " (promoted from f16 — no native FP16 ISA)" : "",
                 allDynamic, (arr != nullptr));
      }
    }
  }

  // Build OV ops for each slot
  ov::ResultVector results;
  std::vector<int> outputSourceMap;  // maps result index -> outputSlot index

  for (int s = startSlot; s <= endSlot; s++) {
    const std::string opName = ovDispatchName(slots[s].ident.opName);

    if (!isOvPowerContract(slots[s])) {
      throw std::invalid_argument("OpenVINO: pow requires legacy SCALAR #31 with one input and a tArg; Pow requires two inputs");
    }
    if (!isOpenVinoMappable(slots[s].ident.opName)) {
      DSP_DIAG(COMPILE, "OpenVINO: skipping unmappable op '%s' at slot %d", opName.c_str(), s);
      continue;
    }

    // Native-deferred ops: skip silently — compileSegment handled them as NativeRange
    if (isNativeDeferredOp(opName)) {
      continue;
    }

    // Gather input nodes. If any input is missing from tensorMap, that means
    // an upstream slot failed to compile. We do NOT create on-the-fly Parameters
    // for missing inputs — that just creates ghost Parameters that have no source
    // at runtime and cascade into broken models. Fail the segment cleanly so DSP
    // can pick another backend.
    std::vector<ov::Output<ov::Node>> inputs;
    {
      std::string inputInfo;
      for (int inp = 0; inp < slots[s].wiring.numInputs; inp++) {
        int srcIdx = slots[s].wiring.inputSourceIndices[inp];
        if (!inputInfo.empty()) inputInfo += ", ";
        inputInfo += "src" + std::to_string(srcIdx);
        auto it2 = tensorMap.find(srcIdx);
        if (it2 != tensorMap.end()) {
          inputInfo += "=" + it2->second.get_partial_shape().to_string();
        } else {
          inputInfo += "=MISSING";
        }
      }
      DSP_DIAG(COMPILE, "OpenVINO: buildIsland slot %d op '%s' inputs=[%s] numOut=%d outSlots=[%s]",
               s, opName.c_str(), inputInfo.c_str(), slots[s].wiring.numOutputs,
               [&]() -> std::string {
                 std::string r;
                 for (int o = 0; o < slots[s].wiring.numOutputs; o++) {
                   if (!r.empty()) r += ",";
                   r += std::to_string(slots[s].wiring.outputSlotIndices[o]);
                 }
                 return r;
               }().c_str());

      // Diagnostic-only (no functional change): dump the frozen args this
      // slot carries into the lowering above, plus its legacy-op identity.
      // Added while root-causing the AUTO-vs-SLOT_BY_SLOT numeric divergence
      // on bgeEncoder/attnSingleLayer (legacy-first Mean/scalar resolution
      // suspected of feeding the OpenVINO lowering different args than the
      // declarable-op contract the lowering above was written against).
      {
        const auto& dArgsRef = slots[s].args;
        std::string iStr, tStr, bStr;
        for (int a = 0; a < dArgsRef.numIArgs; a++) { if (a) iStr += ","; iStr += std::to_string(dArgsRef.iArgs[a]); }
        for (int a = 0; a < dArgsRef.numTArgs; a++) { if (a) tStr += ","; tStr += std::to_string(dArgsRef.tArgs[a]); }
        for (int a = 0; a < dArgsRef.numBArgs; a++) { if (a) bStr += ","; bStr += (dArgsRef.bArgs[a] ? "1" : "0"); }
        DSP_DIAG(COMPILE, "OpenVINO: buildIsland slot %d args legacyOpType=%d legacyOpNum=%d "
                 "iArgs[%d]=(%s) tArgs[%d]=(%s) bArgs[%d]=(%s)",
                 s, slots[s].legacy.legacyOpType, slots[s].legacy.legacyOpNum,
                 dArgsRef.numIArgs, iStr.c_str(), dArgsRef.numTArgs, tStr.c_str(),
                 dArgsRef.numBArgs, bStr.c_str());
      }
    }
    for (int inp = 0; inp < slots[s].wiring.numInputs; inp++) {
      int srcIdx = slots[s].wiring.inputSourceIndices[inp];
      auto it = tensorMap.find(srcIdx);
      if (it == tensorMap.end()) {
        std::string msg = "OpenVINO: slot " + std::to_string(s) + " op '" + opName +
                          "' missing input source " + std::to_string(srcIdx) +
                          " (upstream slot must have failed to compile)";
        DSP_DIAG(COMPILE, "%s", msg.c_str());
        THROW_EXCEPTION(msg.c_str());
      }
      inputs.push_back(it->second);
    }

    {
      std::shared_ptr<ov::Node> node;

      // OpenVINO elementwise ops require matching operand types. Eager mixed
      // arithmetic computes in promote_type3<X, Y, Z>: the highest-ranked of
      // both operand types and the slot's output type. Convert both operands
      // to that type; narrowing one operand to the other's type (an f32 scale
      // into an i32 activation) would change its value.
      ov::element::Type slotOutputType;
      {
        DataType eagerOutputType = DataType::UNKNOWN;
        if (slots[s].wiring.numOutputs > 0 &&
            resolveSlotOutputDataType(slots, s, 0, outputSlots,
                                      totalOutputSlots, eagerOutputType)) {
          slotOutputType = mapDataType(eagerOutputType);
        }
      }
      auto harmonizeBinaryTypes = [&slotOutputType](ov::Output<ov::Node>& a,
                                                    ov::Output<ov::Node>& b) {
        ov::element::Type target = a.get_element_type();
        if (eagerTypeRank(b.get_element_type()) > eagerTypeRank(target)) {
          target = b.get_element_type();
        }
        if (!slotOutputType.is_dynamic() &&
            eagerTypeRank(slotOutputType) > eagerTypeRank(target)) {
          target = slotOutputType;
        }
        if (a.get_element_type() != target) {
          a = std::make_shared<ov::op::v0::Convert>(a, target)->output(0);
        }
        if (b.get_element_type() != target) {
          b = std::make_shared<ov::op::v0::Convert>(b, target)->output(0);
        }
      };
      // Eager integer division truncates toward zero (C semantics).
      // Divide's default pythondiv=true floors when OpenVINO constant-folds
      // but truncates in the CPU kernel, so state truncation explicitly.
      auto truncatingDivide = [](const ov::Output<ov::Node>& a,
                                 const ov::Output<ov::Node>& b) {
        return std::make_shared<ov::op::v1::Divide>(a, b, false)->output(0);
      };

      // No per-op try/catch — failures propagate up to compileSegment which
      // returns false, and DSP picks another backend at the segment level.
      // ── Binary elementwise ──
      if (opName == "add") {
        if (inputs.size() >= 2) { harmonizeBinaryTypes(inputs[0], inputs[1]); node = std::make_shared<ov::op::v1::Add>(inputs[0], inputs[1]); }
      } else if (opName == "subtract" || opName == "Sub") {
        if (inputs.size() >= 2) { harmonizeBinaryTypes(inputs[0], inputs[1]); node = std::make_shared<ov::op::v1::Subtract>(inputs[0], inputs[1]); }
      } else if (opName == "multiply" || opName == "Mul") {
        if (inputs.size() >= 2) { harmonizeBinaryTypes(inputs[0], inputs[1]); node = std::make_shared<ov::op::v1::Multiply>(inputs[0], inputs[1]); }
      } else if (opName == "divide" || opName == "Div" || opName == "RealDiv") {
        if (inputs.size() >= 2) { harmonizeBinaryTypes(inputs[0], inputs[1]); node = truncatingDivide(inputs[0], inputs[1]).get_node_shared_ptr(); }
      } else if (opName == "pow") {
        if (inputs.size() == 1) {
          auto exponent = ov::op::v0::Constant::create(inputs[0].get_element_type(), ov::Shape{},
                                                       {slots[s].args.tArgs[0]});
          node = std::make_shared<ov::op::v1::Power>(inputs[0], exponent);
        }
      } else if (opName == "Pow") {
        if (inputs.size() == 2) { harmonizeBinaryTypes(inputs[0], inputs[1]); node = std::make_shared<ov::op::v1::Power>(inputs[0], inputs[1]); }
      } else if (opName == "minimum") {
        if (inputs.size() >= 2) { harmonizeBinaryTypes(inputs[0], inputs[1]); node = std::make_shared<ov::op::v1::Minimum>(inputs[0], inputs[1]); }
      } else if (opName == "maximum") {
        if (inputs.size() >= 2) { harmonizeBinaryTypes(inputs[0], inputs[1]); node = std::make_shared<ov::op::v1::Maximum>(inputs[0], inputs[1]); }
      } else if (opName == "floormod") {
        if (inputs.size() >= 2) { harmonizeBinaryTypes(inputs[0], inputs[1]); node = std::make_shared<ov::op::v1::FloorMod>(inputs[0], inputs[1]); }
      } else if (opName == "squaredsubtract") {
        if (inputs.size() >= 2) {
          harmonizeBinaryTypes(inputs[0], inputs[1]);
          auto sub = std::make_shared<ov::op::v1::Subtract>(inputs[0], inputs[1]);
          node = std::make_shared<ov::op::v1::Multiply>(sub->output(0), sub->output(0));
        }
      } else if (opName == "mod") {
        // Eager Mod: x - floor(x / y) * y in the operand type, so integer
        // operands truncate the quotient (C remainder).
        if (inputs.size() >= 2) {
          harmonizeBinaryTypes(inputs[0], inputs[1]);
          auto div = truncatingDivide(inputs[0], inputs[1]);
          auto fl = std::make_shared<ov::op::v0::Floor>(div);
          auto mul = std::make_shared<ov::op::v1::Multiply>(fl->output(0), inputs[1]);
          node = std::make_shared<ov::op::v1::Subtract>(inputs[0], mul->output(0));
        }
      } else if (opName == "floordiv") {
        // Eager FloorDiv: floor(x / y) with the quotient formed in double.
        if (inputs.size() >= 2) {
          harmonizeBinaryTypes(inputs[0], inputs[1]);
          if (inputs[0].get_element_type().is_integral_number()) {
            // The CPU kernel truncates integer division, so floor it exactly:
            // q - (r != 0 && (r < 0) != (y < 0)), with r the C remainder.
            auto type = inputs[0].get_element_type();
            auto zero = ov::op::v0::Constant::create(type, {}, {0});
            auto quotient = truncatingDivide(inputs[0], inputs[1]);
            auto remainder = std::make_shared<ov::op::v1::Mod>(inputs[0], inputs[1]);
            auto inexact = std::make_shared<ov::op::v1::NotEqual>(remainder, zero);
            auto remainderNegative = std::make_shared<ov::op::v1::Less>(remainder, zero);
            auto divisorNegative = std::make_shared<ov::op::v1::Less>(inputs[1], zero);
            auto signsDiffer = std::make_shared<ov::op::v1::NotEqual>(
                remainderNegative, divisorNegative);
            auto roundDown = std::make_shared<ov::op::v1::LogicalAnd>(inexact, signsDiffer);
            auto adjustment = std::make_shared<ov::op::v0::Convert>(roundDown, type);
            node = std::make_shared<ov::op::v1::Subtract>(quotient, adjustment);
          } else {
            auto div = truncatingDivide(inputs[0], inputs[1]);
            node = std::make_shared<ov::op::v0::Floor>(div);
          }
        }
      } else if (opName == "reversedivide") {
        if (inputs.size() >= 2) { harmonizeBinaryTypes(inputs[0], inputs[1]); node = truncatingDivide(inputs[1], inputs[0]).get_node_shared_ptr(); }
      } else if (opName == "reversesubtract") {
        if (inputs.size() >= 2) { harmonizeBinaryTypes(inputs[0], inputs[1]); node = std::make_shared<ov::op::v1::Subtract>(inputs[1], inputs[0]); }
      } else if (opName == "multiply_no_nan") {
        // Compose: Select(Equal(b, 0), 0, a * b)
        if (inputs.size() >= 2) {
          harmonizeBinaryTypes(inputs[0], inputs[1]);
          auto zero = ov::op::v0::Constant::create(inputs[0].get_element_type(), {}, {0});
          auto eq = std::make_shared<ov::op::v1::Equal>(inputs[1], zero);
          auto mul = std::make_shared<ov::op::v1::Multiply>(inputs[0], inputs[1]);
          node = std::make_shared<ov::op::v1::Select>(eq->output(0), zero, mul->output(0));
        }
      } else if (opName == "min_pairwise") {
        if (inputs.size() >= 2) { harmonizeBinaryTypes(inputs[0], inputs[1]); node = std::make_shared<ov::op::v1::Minimum>(inputs[0], inputs[1]); }
      } else if (opName == "max_pairwise") {
        if (inputs.size() >= 2) { harmonizeBinaryTypes(inputs[0], inputs[1]); node = std::make_shared<ov::op::v1::Maximum>(inputs[0], inputs[1]); }
      } else if (opName == "biasadd") {
        if (inputs.size() >= 2) node = std::make_shared<ov::op::v1::Add>(inputs[0], inputs[1]);
      } else if (opName == "prelu") {
        if (inputs.size() >= 2) node = std::make_shared<ov::op::v0::PRelu>(inputs[0], inputs[1]);
      } else if (opName == "bitwise_and") {
        if (inputs.size() >= 2) node = std::make_shared<ov::op::v13::BitwiseAnd>(inputs[0], inputs[1]);
      } else if (opName == "bitwise_or") {
        if (inputs.size() >= 2) node = std::make_shared<ov::op::v13::BitwiseOr>(inputs[0], inputs[1]);
      } else if (opName == "bitwise_xor") {
        if (inputs.size() >= 2) node = std::make_shared<ov::op::v13::BitwiseXor>(inputs[0], inputs[1]);
      } else if (opName == "swish_mul") {
        // Swish (sd_sigmoid with sd_exp's clamp, T-rounded) of the first input, times the second.
        if (inputs.size() >= 2) {
          node = std::make_shared<ov::op::v1::Multiply>(ovSdSilu(inputs[0]), inputs[1]);
        }
      }

      // ── Unary elementwise ──
      else if (opName == "relu") {
        if (inputs.size() >= 1) {
          double threshold = (slots[s].args.numTArgs > 0) ? slots[s].args.tArgs[0] : 0.0;
          node = ovSdRelu(inputs[0], threshold).get_node_shared_ptr();
        }
      } else if (opName == "sigmoid") {
        // sd_sigmoid: 1 / (1 + sd_exp(-x)) with the [-88, 88] clamp (ov Sigmoid is unclamped).
        if (inputs.size() >= 1) node = ovSdSigmoid(inputs[0]).get_node_shared_ptr();
      } else if (opName == "tanh") {
        if (inputs.size() >= 1) node = std::make_shared<ov::op::v0::Tanh>(inputs[0]);
      } else if (opName == "exp") {
        // sd_exp: clamped argument, FLOAT16 result capped at 65504.
        if (inputs.size() >= 1) node = ovSdExp(inputs[0]).get_node_shared_ptr();
      } else if (opName == "log") {
        // sd_log: an exact zero becomes SD_EPSILON (log(0) is never -inf).
        if (inputs.size() >= 1) node = ovSdLog(inputs[0]).get_node_shared_ptr();
      } else if (opName == "sqrt") {
        if (inputs.size() >= 1) node = std::make_shared<ov::op::v0::Sqrt>(inputs[0]);
      } else if (opName == "abs") {
        if (inputs.size() >= 1) node = std::make_shared<ov::op::v0::Abs>(inputs[0]);
      } else if (opName == "neg") {
        if (inputs.size() >= 1) node = std::make_shared<ov::op::v0::Negative>(inputs[0]);
      } else if (opName == "gelu") {
        if (inputs.size() >= 1) node = ovSdGelu(inputs[0]).get_node_shared_ptr();
      } else if (opName == "silu" || opName == "swish") {
        // Swish: x * sd_sigmoid(x) with the clamped exp (ov Swish is unclamped).
        if (inputs.size() >= 1) node = ovSdSilu(inputs[0]).get_node_shared_ptr();
      } else if (opName == "elu") {
        // sd_elu: x >= 0 ? x : alpha * sd_expm1(x) (ov Elu is alpha * (exp(x) - 1)).
        if (inputs.size() >= 1) {
          double alpha = (slots[s].args.numTArgs > 0) ? slots[s].args.tArgs[0] : 1.0;
          auto negBranch = std::make_shared<ov::op::v1::Multiply>(ovScalarLike(inputs[0], alpha),
                                                                  ovSdExpm1(inputs[0]));
          auto nonNegative = std::make_shared<ov::op::v1::GreaterEqual>(inputs[0], ovScalarLike(inputs[0], 0.0));
          node = ovSelect(nonNegative, inputs[0], negBranch->output(0)).get_node_shared_ptr();
        }
      } else if (opName == "ceil") {
        if (inputs.size() >= 1) node = std::make_shared<ov::op::v0::Ceiling>(inputs[0]);
      } else if (opName == "floor" || opName == "Floor") {
        if (inputs.size() >= 1) node = std::make_shared<ov::op::v0::Floor>(inputs[0]);
      } else if (opName == "round") {
        if (inputs.size() >= 1) {
          // sd_round is roundf: halves round away from zero.
          node = std::make_shared<ov::op::v5::Round>(
              inputs[0], ov::op::v5::Round::RoundMode::HALF_AWAY_FROM_ZERO);
        }
      } else if (opName == "square") {
        // Compose: x * x
        if (inputs.size() >= 1) node = std::make_shared<ov::op::v1::Multiply>(inputs[0], inputs[0]);
      } else if (opName == "sin") {
        if (inputs.size() >= 1) node = std::make_shared<ov::op::v0::Sin>(inputs[0]);
      } else if (opName == "cos") {
        if (inputs.size() >= 1) node = std::make_shared<ov::op::v0::Cos>(inputs[0]);
      } else if (opName == "erf") {
        if (inputs.size() >= 1) node = std::make_shared<ov::op::v0::Erf>(inputs[0]);
      } else if (opName == "softplus") {
        // sd_softplus, not ov SoftPlus's log(1 + e^x) (0 for x below ~-17 in f32).
        if (inputs.size() >= 1) node = ovSdSoftplus(inputs[0]).get_node_shared_ptr();
      } else if (opName == "mish") {
        // ops.h Mish: x * sd_tanh(sd_softplus(x)); softplus is >= +0 or NaN.
        if (inputs.size() >= 1) {
          auto tanhSp = ovSdTanhNonNegative(ovSdSoftplus(inputs[0]));
          node = std::make_shared<ov::op::v1::Multiply>(inputs[0], tanhSp);
        }
      } else if (opName == "hardsigmoid") {
        if (inputs.size() >= 1) {
          auto alpha_const = ov::op::v0::Constant::create(ov::element::f32, {}, {0.2f});
          auto beta_const = ov::op::v0::Constant::create(ov::element::f32, {}, {0.5f});
          node = std::make_shared<ov::op::v0::HardSigmoid>(inputs[0], alpha_const, beta_const);
        }
      } else if (opName == "ClipByValue" || opName == "clipbyvalue") {
        if (inputs.size() >= 1) {
          double minVal = (slots[s].args.numTArgs > 0) ? slots[s].args.tArgs[0] : -std::numeric_limits<float>::max();
          double maxVal = (slots[s].args.numTArgs > 1) ? slots[s].args.tArgs[1] : std::numeric_limits<float>::max();
          node = std::make_shared<ov::op::v0::Clamp>(inputs[0], minVal, maxVal);
        }
      } else if (opName == "Reciprocal") {
        // Compose: 1 / x
        if (inputs.size() >= 1) {
          auto one = ov::op::v0::Constant::create(ov::element::f32, {}, {1.0f});
          node = std::make_shared<ov::op::v1::Divide>(one, inputs[0]);
        }
      } else if (opName == "rsqrt") {
        // Compose: 1 / sqrt(x)
        if (inputs.size() >= 1) {
          auto sq = std::make_shared<ov::op::v0::Sqrt>(inputs[0]);
          auto one = ov::op::v0::Constant::create(ov::element::f32, {}, {1.0f});
          node = std::make_shared<ov::op::v1::Divide>(one, sq->output(0));
        }
      } else if (opName == "sign") {
        if (inputs.size() >= 1) node = std::make_shared<ov::op::v0::Sign>(inputs[0]);
      } else if (opName == "log1p" || opName == "Log1p") {
        // sd_log1p (Kahan form; log(x + 1) cancelled near 0).
        if (inputs.size() >= 1) node = ovSdLog1p(inputs[0]).get_node_shared_ptr();
      } else if (opName == "erfc") {
        // Compose: 1 - erf(x)
        if (inputs.size() >= 1) {
          auto one = ov::op::v0::Constant::create(ov::element::f32, {}, {1.0f});
          auto erf_node = std::make_shared<ov::op::v0::Erf>(inputs[0]);
          node = std::make_shared<ov::op::v1::Subtract>(one, erf_node->output(0));
        }
      } else if (opName == "leakyrelu") {
        // Use PRelu with constant slope
        if (inputs.size() >= 1) {
          double alpha = (slots[s].args.numTArgs > 0) ? slots[s].args.tArgs[0] : 0.01;
          auto slope = ov::op::v0::Constant::create(ov::element::f32, {}, {static_cast<float>(alpha)});
          node = std::make_shared<ov::op::v0::PRelu>(inputs[0], slope);
        }
      } else if (opName == "selu") {
        // ops.h SELU: x > 0 ? L * x : L * (A * sd_expm1(x)) with the fixed SELU_ALPHA / SELU_LAMBDA
        // (the native op takes no tArgs); ov Selu is L * (A * exp(x) - A).
        if (inputs.size() >= 1) {
          auto alpha = ovScalarLike(inputs[0], static_cast<float>(1.6732632423543772848170429916717));
          auto lambda = ovScalarLike(inputs[0], static_cast<float>(1.0507009873554804934193349852946));
          auto positive = std::make_shared<ov::op::v1::Multiply>(lambda, inputs[0]);
          auto alphaExpm1 = std::make_shared<ov::op::v1::Multiply>(alpha, ovSdExpm1(inputs[0]));
          auto negative = std::make_shared<ov::op::v1::Multiply>(lambda, alphaExpm1->output(0));
          auto isPositive = std::make_shared<ov::op::v1::Greater>(inputs[0], ovScalarLike(inputs[0], 0.0));
          node = ovSelect(isPositive, positive->output(0), negative->output(0)).get_node_shared_ptr();
        }
      } else if (opName == "softsign") {
        // Compose: x / (1 + |x|)
        if (inputs.size() >= 1) {
          auto one = ov::op::v0::Constant::create(ov::element::f32, {}, {1.0f});
          auto abs_x = std::make_shared<ov::op::v0::Abs>(inputs[0]);
          auto denom = std::make_shared<ov::op::v1::Add>(one, abs_x->output(0));
          node = std::make_shared<ov::op::v1::Divide>(inputs[0], denom->output(0));
        }
      } else if (opName == "hardtanh") {
        if (inputs.size() >= 1) node = std::make_shared<ov::op::v0::Clamp>(inputs[0], -1.0, 1.0);
      } else if (opName == "relu6") {
        if (inputs.size() >= 1) {
          double threshold = (slots[s].args.numTArgs > 0) ? slots[s].args.tArgs[0] : 0.0;
          node = ovSdRelu6(inputs[0], threshold).get_node_shared_ptr();
        }
      } else if (opName == "thresholdedrelu") {
        // Compose: Select(x > theta, x, 0)
        if (inputs.size() >= 1) {
          double theta = (slots[s].args.numTArgs > 0) ? slots[s].args.tArgs[0] : 0.0;
          auto theta_const = ov::op::v0::Constant::create(ov::element::f32, {}, {static_cast<float>(theta)});
          auto zero = ov::op::v0::Constant::create(ov::element::f32, {}, {0.0f});
          auto cmp = std::make_shared<ov::op::v1::Greater>(inputs[0], theta_const);
          node = std::make_shared<ov::op::v1::Select>(cmp->output(0), inputs[0], zero);
        }
      } else if (opName == "fused_gelu") {
        if (inputs.size() >= 1) node = ovSdFusedGelu(inputs[0]).get_node_shared_ptr();
      } else if (opName == "hard_sigmoid") {
        if (inputs.size() >= 1) {
          auto alpha_const = ov::op::v0::Constant::create(ov::element::f32, {}, {0.2f});
          auto beta_const = ov::op::v0::Constant::create(ov::element::f32, {}, {0.5f});
          node = std::make_shared<ov::op::v0::HardSigmoid>(inputs[0], alpha_const, beta_const);
        }
      }
      // ── Scalar ops (second operand from tArgs[0]) ──
      // Create the scalar constant in the SAME dtype as the input to avoid
      // mixed-type validation failures (e.g. f16 input + f32 constant).
      else if (opName == "add_scalar") {
        if (inputs.size() >= 1 && slots[s].args.numTArgs > 0) {
          auto inType = inputs[0].get_element_type();
          auto scalar = ov::op::v0::Constant::create(inType, {}, {static_cast<float>(slots[s].args.tArgs[0])});
          node = std::make_shared<ov::op::v1::Add>(inputs[0], scalar);
        }
      } else if (opName == "sub_scalar") {
        if (inputs.size() >= 1 && slots[s].args.numTArgs > 0) {
          auto inType = inputs[0].get_element_type();
          auto scalar = ov::op::v0::Constant::create(inType, {}, {static_cast<float>(slots[s].args.tArgs[0])});
          node = std::make_shared<ov::op::v1::Subtract>(inputs[0], scalar);
        }
      } else if (opName == "mul_scalar") {
        if (inputs.size() >= 1 && slots[s].args.numTArgs > 0) {
          auto inType = inputs[0].get_element_type();
          auto scalar = ov::op::v0::Constant::create(inType, {}, {static_cast<float>(slots[s].args.tArgs[0])});
          node = std::make_shared<ov::op::v1::Multiply>(inputs[0], scalar);
        }
      } else if (opName == "div_scalar") {
        if (inputs.size() >= 1 && slots[s].args.numTArgs > 0) {
          auto inType = inputs[0].get_element_type();
          auto scalar = ov::op::v0::Constant::create(inType, {}, {static_cast<float>(slots[s].args.tArgs[0])});
          node = std::make_shared<ov::op::v1::Divide>(inputs[0], scalar);
        }
      }

      // ── MatMul ──
      // ovMatMulNativeReason admits only float products with the default
      // transZ/arithmetic/alpha/beta arguments (see the MatMul contract).
      // Both operands are computed in f32: a narrow operand widens exactly,
      // and runIsland rounds a narrow anchor's product into its array.
      else if (isOvDenseMatMulOp(opName)) {
        if (inputs.size() >= 2) {
          for (int operand = 0; operand < 2; ++operand) {
            if (inputs[operand].get_element_type() != ov::element::f32) {
              inputs[operand] = std::make_shared<ov::op::v0::Convert>(
                  inputs[operand], ov::element::f32)->output(0);
            }
          }
          const bool transposeA = slots[s].args.numIArgs > 0 && slots[s].args.iArgs[0] != 0;
          const bool transposeB = slots[s].args.numIArgs > 1 && slots[s].args.iArgs[1] != 0;
          node = std::make_shared<ov::op::v0::MatMul>(inputs[0], inputs[1], transposeA, transposeB);
        }
      } else if (opName == "xw_plus_b") {
        // Compose: MatMul(x, w) + b. ovMatMulNativeReason admits an f32 x
        // with operands that widen exactly, so every operand is computed in f32.
        if (inputs.size() >= 3) {
          for (int operand = 0; operand < 3; ++operand) {
            if (inputs[operand].get_element_type() != ov::element::f32) {
              inputs[operand] = std::make_shared<ov::op::v0::Convert>(
                  inputs[operand], ov::element::f32)->output(0);
            }
          }
          auto mm = std::make_shared<ov::op::v0::MatMul>(inputs[0], inputs[1], false, false);
          node = std::make_shared<ov::op::v1::Add>(mm->output(0), inputs[2]);
        }
      } else if (opName == "fused_gemm_swiglu") {
        // Compose: silu(x @ W_gate) * (x @ W_up)
        // Input 0: x [M, K], Input 1: W_gate [K, N], Input 2: W_up [K, N]
        if (inputs.size() >= 3) {
          auto actType = inputs[0].get_element_type();
          if (inputs[1].get_element_type() != actType) {
            inputs[1] = std::make_shared<ov::op::v0::Convert>(inputs[1], actType)->output(0);
          }
          auto gate = std::make_shared<ov::op::v0::MatMul>(inputs[0], inputs[1], false, false);
          if (inputs[2].get_element_type() != actType) {
            inputs[2] = std::make_shared<ov::op::v0::Convert>(inputs[2], actType)->output(0);
          }
          auto up = std::make_shared<ov::op::v0::MatMul>(inputs[0], inputs[2], false, false);
          auto silu = ovSdSilu(gate->output(0));
          node = std::make_shared<ov::op::v1::Multiply>(silu, up->output(0));
        }
      }

      // ── Softmax ──
      else if (opName == "softmax") {
        if (inputs.size() >= 1) {
          int axis = (slots[s].args.numIArgs > 0) ? static_cast<int>(slots[s].args.iArgs[0]) : -1;
          node = std::make_shared<ov::op::v8::Softmax>(inputs[0], axis);
        }
      } else if (opName == "log_softmax") {
        if (inputs.size() >= 1) {
          int axis = (slots[s].args.numIArgs > 0) ? static_cast<int>(slots[s].args.iArgs[0]) : -1;
          auto sm = std::make_shared<ov::op::v8::Softmax>(inputs[0], axis);
          node = std::make_shared<ov::op::v0::Log>(sm->output(0));
        }
      }
      // ── Normalization (LayerNorm, RMSNorm, BatchNorm) ──
      else if (opName == "layer_norm" ||
               opName == "fused_layer_norm") {
        // Compose: MVN(x, axes, normalize_variance=true, eps) * scale + bias
        if (inputs.size() >= 1) {
          double eps = (slots[s].args.numTArgs > 0) ? slots[s].args.tArgs[0] : 1e-5;
          // Normalize over last axis by default
          int rank = static_cast<int>(inputs[0].get_partial_shape().rank().get_length());
          std::vector<int64_t> axes;
          if (slots[s].args.numIArgs > 0) {
            for (int a = 0; a < slots[s].args.numIArgs; a++) axes.push_back(slots[s].args.iArgs[a]);
          } else {
            axes.push_back(rank - 1);
          }
          auto axes_const = ov::op::v0::Constant::create(ov::element::i64, {axes.size()}, axes);
          auto mvn = std::make_shared<ov::op::v6::MVN>(
              inputs[0], axes_const, true, eps, ov::op::MVNEpsMode::INSIDE_SQRT);
          if (inputs.size() >= 3) {
            // scale (gamma) and bias (beta)
            auto scaled = std::make_shared<ov::op::v1::Multiply>(mvn->output(0), inputs[1]);
            node = std::make_shared<ov::op::v1::Add>(scaled->output(0), inputs[2]);
          } else if (inputs.size() >= 2) {
            // scale only
            node = std::make_shared<ov::op::v1::Multiply>(mvn->output(0), inputs[1]);
          } else {
            node = mvn;
          }
        }
      } else if (opName == "rms_norm") {
        // Compose: x / sqrt(mean(x^2) + eps) * scale
        // Compute in FP32 to avoid HALF overflow on sum-of-squares.
        if (inputs.size() >= 1) {
          double eps = (slots[s].args.numTArgs > 0) ? slots[s].args.tArgs[0] : 1e-5;
          auto origType = inputs[0].get_element_type();

          // Promote to FP32
          auto xF32 = inputs[0];
          if (origType != ov::element::f32)
            xF32 = std::make_shared<ov::op::v0::Convert>(xF32, ov::element::f32)->output(0);

          int rank = static_cast<int>(xF32.get_partial_shape().rank().get_length());
          std::vector<int64_t> axes;
          if (slots[s].args.numIArgs > 0) {
            for (int a = 0; a < slots[s].args.numIArgs; a++) axes.push_back(slots[s].args.iArgs[a]);
          } else {
            axes.push_back(rank - 1);
          }
          auto axes_const = ov::op::v0::Constant::create(ov::element::i64, {axes.size()}, axes);
          auto x_sq = std::make_shared<ov::op::v1::Multiply>(xF32, xF32);
          auto mean_sq = std::make_shared<ov::op::v1::ReduceMean>(x_sq->output(0), axes_const, true);
          auto eps_const = ov::op::v0::Constant::create(ov::element::f32, {}, {static_cast<float>(eps)});
          auto mean_eps = std::make_shared<ov::op::v1::Add>(mean_sq->output(0), eps_const);
          auto rms = std::make_shared<ov::op::v0::Sqrt>(mean_eps->output(0));
          auto normed = std::make_shared<ov::op::v1::Divide>(xF32, rms->output(0));

          std::shared_ptr<ov::Node> result;
          if (inputs.size() >= 2) {
            auto gammaF32 = inputs[1];
            if (gammaF32.get_element_type() != ov::element::f32)
              gammaF32 = std::make_shared<ov::op::v0::Convert>(gammaF32, ov::element::f32)->output(0);
            result = std::make_shared<ov::op::v1::Multiply>(normed->output(0), gammaF32);
          } else {
            result = normed;
          }

          // Cast back to original dtype
          if (origType != ov::element::f32) {
            node = std::make_shared<ov::op::v0::Convert>(result->output(0), origType);
          } else {
            node = result;
          }
        }
      } else if (opName == "rms_norm_linear") {
        // Compose: matmul(rms_norm(x, gamma, eps), W)
        // All computation in FP32 to avoid HALF overflow (sum-of-squares for
        // 1024-dim exceeds 65504) and HALF matmul producing zeros on CPUs
        // without AMX-FP16.
        // Input 0: x, Input 1: gamma, Input 2: W
        if (inputs.size() >= 3) {
          double eps = (slots[s].args.numTArgs > 0) ? slots[s].args.tArgs[0] : 1e-6;

          // Promote inputs to FP32
          auto xF32 = inputs[0];
          if (xF32.get_element_type() != ov::element::f32)
            xF32 = std::make_shared<ov::op::v0::Convert>(xF32, ov::element::f32)->output(0);
          auto gammaF32 = inputs[1];
          if (gammaF32.get_element_type() != ov::element::f32)
            gammaF32 = std::make_shared<ov::op::v0::Convert>(gammaF32, ov::element::f32)->output(0);
          auto wF32 = inputs[2];
          if (wF32.get_element_type() != ov::element::f32)
            wF32 = std::make_shared<ov::op::v0::Convert>(wF32, ov::element::f32)->output(0);

          int rank = static_cast<int>(xF32.get_partial_shape().rank().get_length());
          std::vector<int64_t> axes = {rank - 1};
          auto axes_const = ov::op::v0::Constant::create(ov::element::i64, {axes.size()}, axes);

          // RMSNorm in FP32: x / sqrt(mean(x^2) + eps) * gamma
          auto x_sq = std::make_shared<ov::op::v1::Multiply>(xF32, xF32);
          auto mean_sq = std::make_shared<ov::op::v1::ReduceMean>(x_sq->output(0), axes_const, true);
          auto eps_const = ov::op::v0::Constant::create(ov::element::f32, {}, {static_cast<float>(eps)});
          auto mean_eps = std::make_shared<ov::op::v1::Add>(mean_sq->output(0), eps_const);
          auto rms = std::make_shared<ov::op::v0::Sqrt>(mean_eps->output(0));
          auto normed = std::make_shared<ov::op::v1::Divide>(xF32, rms->output(0));
          auto scaled = std::make_shared<ov::op::v1::Multiply>(normed->output(0), gammaF32);

          // Linear in FP32: scaled @ W
          auto matmulOut = std::make_shared<ov::op::v0::MatMul>(scaled->output(0), wF32, false, false);

          // Cast back to input dtype if needed
          if (inputs[0].get_element_type() != ov::element::f32) {
            node = std::make_shared<ov::op::v0::Convert>(matmulOut->output(0), inputs[0].get_element_type());
          } else {
            node = matmulOut;
          }
        }
      } else if (opName == "batchnorm") {
        // Native contract (ops/declarable/generic/nn/batchnorm.cpp +
        // helpers/cpu/batchnorm.cpp):
        //   inputs: input, mean, variance, [gamma if applyScale], [beta if applyOffset]
        //   iArgs[0]=applyScale, iArgs[1]=applyOffset, iArgs[2..]=axes (default {inRank-1})
        //   tArgs[0]=epsilon (default 1e-5)
        //   output = gamma * ((input - mean) / sqrt(variance + eps)) + beta
        //   (gamma/beta are genuinely optional -- skipped, not 1s/0s)
        if (inputs.size() >= 3) {
          const auto& bnArgs = slots[s].args;
          const bool applyScale = bnArgs.numIArgs > 0 && bnArgs.iArgs[0] != 0;
          const bool applyOffset = bnArgs.numIArgs > 1 && bnArgs.iArgs[1] != 0;
          const double eps = (bnArgs.numTArgs > 0) ? bnArgs.tArgs[0] : 1e-5;

          size_t nextInput = 3;
          ov::Output<ov::Node> gamma, beta;
          bool haveGamma = false, haveBeta = false;
          if (applyScale && inputs.size() > nextInput) {
            gamma = inputs[nextInput];
            haveGamma = true;
            nextInput++;
          }
          if (applyOffset && inputs.size() > nextInput) {
            beta = inputs[nextInput];
            haveBeta = true;
            nextInput++;
          }

          const auto& inPShape = inputs[0].get_partial_shape();
          if (inPShape.rank().is_static()) {
            const int64_t inRank = inPShape.rank().get_length();
            std::vector<int64_t> bnAxes;
            if (bnArgs.numIArgs > 2) {
              for (int a = 2; a < bnArgs.numIArgs; a++) bnAxes.push_back(bnArgs.iArgs[a]);
            } else {
              bnAxes.push_back(inRank - 1);
            }

            // mean/variance/gamma/beta broadcast against input by placing
            // their actual size at each axis position and 1 elsewhere --
            // this is native's per-axis broadcast contract (NOT numpy
            // right-aligned broadcasting), and it reproduces native's
            // "expShape" correctly whether numOfAxes is 1 or more.
            std::vector<int64_t> targetShape(static_cast<size_t>(inRank), 1);
            bool shapeKnown = true;
            for (int64_t ax : bnAxes) {
              int64_t normAx = ax < 0 ? ax + inRank : ax;
              if (normAx < 0 || normAx >= inRank || !inPShape[normAx].is_static()) {
                shapeKnown = false;
                break;
              }
              targetShape[normAx] = inPShape[normAx].get_length();
            }

            if (shapeKnown) {
              auto shapeConst = ov::op::v0::Constant::create(
                  ov::element::i64, {targetShape.size()}, targetShape);
              auto reshapeTo = [&](const ov::Output<ov::Node>& param) -> ov::Output<ov::Node> {
                return std::make_shared<ov::op::v1::Reshape>(param, shapeConst, false)->output(0);
              };

              auto meanR = reshapeTo(inputs[1]);
              auto varR = reshapeTo(inputs[2]);
              auto diff = std::make_shared<ov::op::v1::Subtract>(inputs[0], meanR);
              auto epsConst = ov::op::v0::Constant::create(inputs[2].get_element_type(), {}, {eps});
              auto varEps = std::make_shared<ov::op::v1::Add>(varR, epsConst);
              auto stdDev = std::make_shared<ov::op::v0::Sqrt>(varEps->output(0));
              ov::Output<ov::Node> normalized =
                  std::make_shared<ov::op::v1::Divide>(diff->output(0), stdDev->output(0))->output(0);

              if (haveGamma) {
                normalized = std::make_shared<ov::op::v1::Multiply>(normalized, reshapeTo(gamma))->output(0);
              }
              if (haveBeta) {
                normalized = std::make_shared<ov::op::v1::Add>(normalized, reshapeTo(beta))->output(0);
              }
              node = normalized.get_node_shared_ptr();
            }
          }
        }
      }

      // ── Reduction ──
      // Native contract (ops/declarable/generic/reduce/*.cpp): iArgs hold the
      // axes when the optional 2nd tensor-axes input is absent (the 2-input
      // overload is declined pre-compile by ovOpContractNativeReason, since
      // its axes are only known at execution time). Empty iArgs means
      // "reduce ALL axes" (TF/numpy full-reduction semantics) -- NOT axis -1
      // only. keepDims is bArgs[0] if bArgs are present, else tArgs[0], else
      // false -- EXCEPT reduce_logsumexp, whose own shape-fn reads keepDims
      // from tArgs[0] only (see reduce_logsumexp.cpp), handled separately
      // below.
      else if (opName == "reduce_sum" || opName == "reduce_max" ||
               opName == "reduce_mean" || opName == "reduce_min" ||
               opName == "reduce_prod" || opName == "reduce_norm1" ||
               opName == "reduce_norm2" || opName == "reduce_variance" ||
               opName == "reduce_stdev" || opName == "normmax") {
        if (inputs.size() >= 1 && inputs[0].get_partial_shape().rank().is_static()) {
          const auto& rArgs = slots[s].args;
          const int64_t inRank = inputs[0].get_partial_shape().rank().get_length();
          std::vector<int64_t> axes;
          for (int a = 0; a < rArgs.numIArgs; a++) axes.push_back(rArgs.iArgs[a]);
          if (axes.empty()) {
            for (int64_t d = 0; d < inRank; d++) axes.push_back(d);
          }
          bool keepDims;
          if (rArgs.numBArgs > 0) keepDims = rArgs.bArgs[0];
          else if (rArgs.numTArgs > 0) keepDims = rArgs.tArgs[0] != 0.0;
          else keepDims = false;

          auto axes_const = ov::op::v0::Constant::create(ov::element::i64, {axes.size()}, axes);

          if (opName == "reduce_sum") {
            node = std::make_shared<ov::op::v1::ReduceSum>(inputs[0], axes_const, keepDims);
          } else if (opName == "reduce_max") {
            node = std::make_shared<ov::op::v1::ReduceMax>(inputs[0], axes_const, keepDims);
          } else if (opName == "reduce_mean") {
            node = std::make_shared<ov::op::v1::ReduceMean>(inputs[0], axes_const, keepDims);
          } else if (opName == "reduce_min") {
            node = std::make_shared<ov::op::v1::ReduceMin>(inputs[0], axes_const, keepDims);
          } else if (opName == "reduce_prod") {
            node = std::make_shared<ov::op::v1::ReduceProd>(inputs[0], axes_const, keepDims);
          } else if (opName == "reduce_norm1") {
            // ReduceSum(Abs(x), axes)
            auto abs_x = std::make_shared<ov::op::v0::Abs>(inputs[0]);
            node = std::make_shared<ov::op::v1::ReduceSum>(abs_x->output(0), axes_const, keepDims);
          } else if (opName == "reduce_norm2") {
            // Sqrt(ReduceSum(x*x, axes))
            auto x_sq = std::make_shared<ov::op::v1::Multiply>(inputs[0], inputs[0]);
            auto sum_sq = std::make_shared<ov::op::v1::ReduceSum>(x_sq->output(0), axes_const, keepDims);
            node = std::make_shared<ov::op::v0::Sqrt>(sum_sq->output(0));
          } else if (opName == "normmax") {
            // ReduceMax(Abs(x), axes)
            auto abs_x = std::make_shared<ov::op::v0::Abs>(inputs[0]);
            node = std::make_shared<ov::op::v1::ReduceMax>(abs_x->output(0), axes_const, keepDims);
          } else {
            // reduce_variance / reduce_stdev: mean((x - mean(x))^2), optionally
            // bias-corrected (divide sum-of-squares by N-1 instead of N).
            // Native precedence (reduceStDev.cpp / reduceVariance.cpp) is:
            // if ANY bArgs are present at all, biasCorrected comes ONLY from
            // bArgs[1] (defaulting to false if bArgs has just 1 entry) and
            // tArgs is never consulted; tArgs[1] is used only when bArgs is
            // entirely absent. A plain "iArgs>1 else tArgs>1" check would
            // wrongly pull from tArgs when bArgs is present but short.
            bool biasCorrected = false;
            if (rArgs.numBArgs > 0) {
              if (rArgs.numBArgs > 1) biasCorrected = rArgs.bArgs[1];
            } else if (rArgs.numTArgs > 0) {
              if (rArgs.numTArgs > 1) biasCorrected = rArgs.tArgs[1] != 0.0;
            }

            auto mean_x = std::make_shared<ov::op::v1::ReduceMean>(inputs[0], axes_const, true);
            auto diff = std::make_shared<ov::op::v1::Subtract>(inputs[0], mean_x->output(0));
            auto diff_sq = std::make_shared<ov::op::v1::Multiply>(diff->output(0), diff->output(0));

            std::shared_ptr<ov::Node> variance;
            if (!biasCorrected) {
              variance = std::make_shared<ov::op::v1::ReduceMean>(diff_sq->output(0), axes_const, keepDims);
            } else {
              // N = product of the reduced axes' extents; requires those
              // extents to be statically known (left undeclined otherwise --
              // node stays unset and the missing-producer guard below
              // declines the slot).
              double n = 1.0;
              bool nKnown = true;
              for (int64_t ax : axes) {
                int64_t normAx = ax < 0 ? ax + inRank : ax;
                if (normAx < 0 || normAx >= inRank || !inputs[0].get_partial_shape()[normAx].is_static()) {
                  nKnown = false;
                  break;
                }
                n *= static_cast<double>(inputs[0].get_partial_shape()[normAx].get_length());
              }
              if (nKnown) {
                auto sum_sq = std::make_shared<ov::op::v1::ReduceSum>(diff_sq->output(0), axes_const, keepDims);
                auto nMinus1 = ov::op::v0::Constant::create(sum_sq->get_element_type(), {}, {n - 1.0});
                variance = std::make_shared<ov::op::v1::Divide>(sum_sq->output(0), nMinus1);
              }
            }
            if (variance) {
              node = (opName == "reduce_variance")
                         ? variance
                         : std::static_pointer_cast<ov::Node>(
                               std::make_shared<ov::op::v0::Sqrt>(variance->output(0)));
            }
          }
        }
      } else if (opName == "reduce_logsumexp") {
        // Numerically-stable log(sum(exp(x))) = safeMax + log(sum(exp(x -
        // safeMax))), where safeMax replaces a non-finite (NaN or +-Inf) max
        // with 0 so an all -inf slice reduces to -inf rather than NaN (see
        // reduce_logsumexp.cpp, both the full- and per-axis-reduction
        // branches). keepDims is tArgs[0] only -- reduce_logsumexp's own
        // shape-fn never consults bArgs.
        if (inputs.size() >= 1 && inputs[0].get_partial_shape().rank().is_static()) {
          const auto& lseArgs = slots[s].args;
          const int64_t inRank = inputs[0].get_partial_shape().rank().get_length();
          std::vector<int64_t> axes;
          for (int a = 0; a < lseArgs.numIArgs; a++) axes.push_back(lseArgs.iArgs[a]);
          if (axes.empty()) {
            for (int64_t d = 0; d < inRank; d++) axes.push_back(d);
          }
          const bool keepDims = (lseArgs.numTArgs > 0) ? (lseArgs.tArgs[0] != 0.0) : false;
          auto elemType = inputs[0].get_element_type();

          auto axes_const = ov::op::v0::Constant::create(ov::element::i64, {axes.size()}, axes);
          auto maxVals = std::make_shared<ov::op::v1::ReduceMax>(inputs[0], axes_const, true);

          auto isNan = std::make_shared<ov::op::v1::NotEqual>(maxVals->output(0), maxVals->output(0));
          auto absMax = std::make_shared<ov::op::v0::Abs>(maxVals->output(0));
          auto infConst = ov::op::v0::Constant::create(elemType, {}, {std::numeric_limits<double>::infinity()});
          auto isInf = std::make_shared<ov::op::v1::Equal>(absMax->output(0), infConst);
          auto isNonFinite = std::make_shared<ov::op::v1::LogicalOr>(isNan->output(0), isInf->output(0));
          auto zeroConst = ov::op::v0::Constant::create(elemType, {}, {0.0});
          auto safeMax = std::make_shared<ov::op::v1::Select>(
              isNonFinite->output(0), zeroConst, maxVals->output(0));

          auto shifted = std::make_shared<ov::op::v1::Subtract>(inputs[0], safeMax->output(0));
          auto expShifted = std::make_shared<ov::op::v0::Exp>(shifted->output(0));
          auto sumExp = std::make_shared<ov::op::v1::ReduceSum>(expShifted->output(0), axes_const, true);
          auto logSum = std::make_shared<ov::op::v0::Log>(sumExp->output(0));
          auto resultKeepDims = std::make_shared<ov::op::v1::Add>(logSum->output(0), safeMax->output(0));

          if (keepDims) {
            node = resultKeepDims;
          } else {
            node = std::make_shared<ov::op::v0::Squeeze>(resultKeepDims->output(0), axes_const);
          }
        }
      }

      // ── Shape manipulation ──
      else if (opName == "reshape") {
        if (inputs.size() >= 1) {
          // Get target shape from iArgs, skipping the ordering marker if present
          // ND4J reshape encodes iArgs as [-order, dim0, dim1, ...] where -99=C, -102=F
          std::vector<int64_t> targetShape;
          int startIdx = 0;
          if (slots[s].args.numIArgs > 0) {
            int64_t first = slots[s].args.iArgs[0];
            if (first < 0 && (first == -99 || first == -102)) {
              startIdx = 1;  // skip ordering marker
            }
          }
          for (int a = startIdx; a < slots[s].args.numIArgs; a++) targetShape.push_back(slots[s].args.iArgs[a]);
          if (targetShape.empty() && slots[s].wiring.numOutputs > 0) {
            // Use output slot shape if available
            int outIdx = slots[s].wiring.outputSlotIndices[0];
            if (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots[outIdx]) {
              for (int d = 0; d < outputSlots[outIdx]->rankOf(); d++) {
                targetShape.push_back(outputSlots[outIdx]->sizeAt(d));
              }
            }
          }
          if (!targetShape.empty()) {
            std::string shapeStr = "[";
            for (size_t i = 0; i < targetShape.size(); i++) {
              if (i > 0) shapeStr += ",";
              shapeStr += std::to_string(targetShape[i]);
            }
            shapeStr += "]";
            DSP_DIAG(COMPILE, "OpenVINO: reshape slot %d: iArgs=%d startIdx=%d targetShape=%s input=%s",
                     s, slots[s].args.numIArgs, startIdx, shapeStr.c_str(),
                     inputs[0].get_partial_shape().to_string().c_str());
            auto shape_const = ov::op::v0::Constant::create(
                ov::element::i64, {targetShape.size()}, targetShape);
            // allow_special_zero=true: required for dynamic-shape models where
            // input dims may be unknown at graph construction time. Without this,
            // OV's reshape validation fails when it can't verify element counts.
            node = std::make_shared<ov::op::v1::Reshape>(inputs[0], shape_const, true);
          }
        }
      } else if (opName == "permute" || opName == "transpose") {
        if (inputs.size() >= 1) {
          std::vector<int64_t> perm;
          for (int a = 0; a < slots[s].args.numIArgs; a++) perm.push_back(slots[s].args.iArgs[a]);
          // nd4j permute op takes the permutation from EITHER iArgs OR input[1] (a tensor).
          // If iArgs is empty and we have a second input, use it as the order tensor.
          // OpenVINO Transpose accepts the order as a runtime Output<Node>.
          if (perm.empty() && inputs.size() >= 2) {
            node = std::make_shared<ov::op::v1::Transpose>(inputs[0], inputs[1]);
          } else {
            if (perm.empty()) {
              // No iArgs and no order tensor = simple transpose: reverse dimensions
              auto inputRank = inputs[0].get_partial_shape().rank();
              if (inputRank.is_static()) {
                int rank = static_cast<int>(inputRank.get_length());
                for (int d = rank - 1; d >= 0; d--) perm.push_back(d);
              }
            }
            if (!perm.empty()) {
              auto perm_const = ov::op::v0::Constant::create(
                  ov::element::i64, {perm.size()}, perm);
              node = std::make_shared<ov::op::v1::Transpose>(inputs[0], perm_const);
            }
          }
        }
      } else if (opName == "squeeze") {
        if (inputs.size() >= 1) {
          std::vector<int64_t> axes;
          for (int a = 0; a < slots[s].args.numIArgs; a++) axes.push_back(slots[s].args.iArgs[a]);
          if (!axes.empty()) {
            auto axes_const = ov::op::v0::Constant::create(
                ov::element::i64, {axes.size()}, axes);
            node = std::make_shared<ov::op::v0::Squeeze>(inputs[0], axes_const);
          } else {
            node = std::make_shared<ov::op::v0::Squeeze>(inputs[0]);
          }
        }
      } else if (opName == "expand_dims") {
        if (inputs.size() >= 1) {
          std::vector<int64_t> axes;
          for (int a = 0; a < slots[s].args.numIArgs; a++) axes.push_back(slots[s].args.iArgs[a]);
          if (axes.empty()) axes.push_back(0);
          auto axes_const = ov::op::v0::Constant::create(
              ov::element::i64, {axes.size()}, axes);
          node = std::make_shared<ov::op::v0::Unsqueeze>(inputs[0], axes_const);
        }
      } else if (opName == "reshape_no_copy") {
        // Same as Reshape — skip ordering marker in iArgs
        if (inputs.size() >= 1) {
          std::vector<int64_t> targetShape;
          int startIdx = 0;
          if (slots[s].args.numIArgs > 0) {
            int64_t first = slots[s].args.iArgs[0];
            if (first < 0 && (first == -99 || first == -102)) {
              startIdx = 1;
            }
          }
          for (int a = startIdx; a < slots[s].args.numIArgs; a++) targetShape.push_back(slots[s].args.iArgs[a]);
          if (targetShape.empty() && slots[s].wiring.numOutputs > 0) {
            int outIdx = slots[s].wiring.outputSlotIndices[0];
            if (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots[outIdx]) {
              for (int d = 0; d < outputSlots[outIdx]->rankOf(); d++) {
                targetShape.push_back(outputSlots[outIdx]->sizeAt(d));
              }
            }
          }
          if (!targetShape.empty()) {
            auto shape_const = ov::op::v0::Constant::create(
                ov::element::i64, {targetShape.size()}, targetShape);
            node = std::make_shared<ov::op::v1::Reshape>(inputs[0], shape_const, true);
          }
        }
      } else if (opName == "flatten") {
        // Reshape to 1D (total elements)
        if (inputs.size() >= 1) {
          auto shape_const = ov::op::v0::Constant::create(ov::element::i64, {1}, std::vector<int64_t>{-1});
          node = std::make_shared<ov::op::v1::Reshape>(inputs[0], shape_const, false);
        }
      } else if (opName == "flatten_2d") {
        // Reshape keeping first axis, flatten rest
        if (inputs.size() >= 1) {
          auto shape_const = ov::op::v0::Constant::create(ov::element::i64, {2}, std::vector<int64_t>{0, -1});
          node = std::make_shared<ov::op::v1::Reshape>(inputs[0], shape_const, true);  // special_zero = true
        }
      } else if (opName == "triu") {
        // Upper triangular: compose with constant mask + Select
        // For now, create via ShapeOf + Range + Compare + Select
        if (inputs.size() >= 1) {
          int diag = (slots[s].args.numIArgs > 0) ? static_cast<int>(slots[s].args.iArgs[0]) : 0;
          int rank = static_cast<int>(inputs[0].get_partial_shape().rank().get_length());
          if (rank >= 2) {
            auto shape_of = std::make_shared<ov::op::v3::ShapeOf>(inputs[0], ov::element::i64);
            // Get last two dims for row/col ranges
            auto neg2 = ov::op::v0::Constant::create(ov::element::i64, {1}, {-2});
            auto neg1 = ov::op::v0::Constant::create(ov::element::i64, {1}, {-1});
            auto zero_s = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
            auto one_s = ov::op::v0::Constant::create(ov::element::i64, {}, {1});
            auto nrows = std::make_shared<ov::op::v8::Gather>(shape_of->output(0), neg2, zero_s);
            auto ncols = std::make_shared<ov::op::v8::Gather>(shape_of->output(0), neg1, zero_s);
            auto row_range = std::make_shared<ov::op::v4::Range>(zero_s, nrows->output(0), one_s, ov::element::i64);
            auto col_range = std::make_shared<ov::op::v4::Range>(zero_s, ncols->output(0), one_s, ov::element::i64);
            // Unsqueeze row to [N,1], col stays [M]
            auto unsq_axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
            auto row_col = std::make_shared<ov::op::v0::Unsqueeze>(row_range->output(0), unsq_axis);
            auto diag_const = ov::op::v0::Constant::create(ov::element::i64, {}, {diag});
            auto row_plus_diag = std::make_shared<ov::op::v1::Add>(row_col->output(0), diag_const);
            auto mask = std::make_shared<ov::op::v1::LessEqual>(row_plus_diag->output(0), col_range->output(0));
            // Select requires both branches in the input's element type (triu admits every common dtype).
            auto zero_val = ov::op::v0::Constant::create(inputs[0].get_element_type(), {}, {0});
            node = std::make_shared<ov::op::v1::Select>(mask->output(0), inputs[0], zero_val);
          }
        }
      } else if (opName == "broadcast_to") {
        if (inputs.size() >= 1) {
          std::vector<int64_t> targetShape;
          for (int a = 0; a < slots[s].args.numIArgs; a++) targetShape.push_back(slots[s].args.iArgs[a]);
          if (!targetShape.empty()) {
            auto shape_const = ov::op::v0::Constant::create(
                ov::element::i64, {targetShape.size()}, targetShape);
            node = std::make_shared<ov::op::v3::Broadcast>(
                inputs[0], shape_const, ov::op::BroadcastType::BIDIRECTIONAL);
          } else if (inputs.size() >= 2) {
            // Shape from second input
            node = std::make_shared<ov::op::v3::Broadcast>(
                inputs[0], inputs[1], ov::op::BroadcastType::BIDIRECTIONAL);
          }
        }
      } else if (opName == "reshapeas") {
        // Reshape using second input's shape
        if (inputs.size() >= 2) {
          auto target_shape = std::make_shared<ov::op::v3::ShapeOf>(inputs[1], ov::element::i64);
          node = std::make_shared<ov::op::v1::Reshape>(inputs[0], target_shape->output(0), true);
        }
      }

      // ── Data movement ──
      else if (opName == "gather") {
        if (inputs.size() >= 2) {
          int axis = (slots[s].args.numIArgs > 0) ? static_cast<int>(slots[s].args.iArgs[0]) : 0;
          auto axis_const = ov::op::v0::Constant::create(ov::element::i64, {}, {axis});
          // Per-axis clamp into [0, shape[axis] - 1] (no wrap), matching native gather.
          auto clamped = ovClampGatherAxisIndices(inputs[0], inputs[1], axis);
          node = std::make_shared<ov::op::v8::Gather>(inputs[0], clamped, axis_const);
        }
      } else if (opName == "gather_nd") {
        if (inputs.size() >= 2) {
          // The native gather_nd op takes no IArgs and always gathers with zero
          // batch dims, so the lowering uses batch_dims = 0 regardless of IArgs.
          // Each coordinate is clamped into [0, shape[d] - 1] (no wrap); a
          // dynamic index depth leaves the slot unlowered (segment declines).
          auto clamped = ovClampGatherNdIndices(inputs[0], inputs[1]);
          if (clamped.get_node() != nullptr)
            node = std::make_shared<ov::op::v8::GatherND>(inputs[0], clamped, 0);
        }
      } else if (opName == "concat") {
        if (inputs.size() >= 2) {
          int axis = (slots[s].args.numIArgs > 0) ? static_cast<int>(slots[s].args.iArgs[0]) : 0;
          // Log input shapes for diagnosis
          for (size_t ci = 0; ci < inputs.size(); ci++) {
            DSP_DIAG(COMPILE, "OpenVINO: concat slot %d input[%zu] shape=%s",
                     s, ci, inputs[ci].get_partial_shape().to_string().c_str());
          }
          // Normalize all inputs to the same rank by prepending size-1 dimensions.
          // OpenVINO Concat requires all inputs to have the same rank; if some
          // inputs are scalars (rank 0) or lower rank, reshape them up front.
          int maxRankConcat = 0;
          for (size_t ci = 0; ci < inputs.size(); ci++) {
            auto ps = inputs[ci].get_partial_shape();
            if (ps.rank().is_static()) {
              int r = static_cast<int>(ps.rank().get_length());
              if (r > maxRankConcat) maxRankConcat = r;
            }
          }
          ov::OutputVector concatInputs;
          for (size_t ci = 0; ci < inputs.size(); ci++) {
            auto ps = inputs[ci].get_partial_shape();
            int r = ps.rank().is_static() ? static_cast<int>(ps.rank().get_length()) : maxRankConcat;
            if (r < maxRankConcat) {
              // Prepend (maxRankConcat - r) dimensions of size 1 via successive Unsqueeze(axis=0)
              ov::Output<ov::Node> promoted = inputs[ci];
              for (int d = 0; d < (maxRankConcat - r); d++) {
                auto leading_ax = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
                auto usq = std::make_shared<ov::op::v0::Unsqueeze>(promoted, leading_ax);
                promoted = usq->output(0);
              }
              concatInputs.push_back(promoted);
            } else {
              concatInputs.push_back(inputs[ci]);
            }
          }
          node = std::make_shared<ov::op::v0::Concat>(concatInputs, axis);
        }
      } else if (opName == "split") {
        if (inputs.size() >= 1) {
          int axis = (slots[s].args.numIArgs > 0) ? static_cast<int>(slots[s].args.iArgs[0]) : 0;
          int numSplits = (slots[s].args.numIArgs > 1) ? static_cast<int>(slots[s].args.iArgs[1]) : slots[s].wiring.numOutputs;
          auto axis_const = ov::op::v0::Constant::create(ov::element::i64, {}, {axis});
          node = std::make_shared<ov::op::v1::Split>(inputs[0], axis_const, numSplits);
        }
      } else if (opName == "slice") {
        // nd4j's plain "slice" op (ops/declarable/generic/transforms/slice.cpp)
        // has NO mask prefix at all — its iArgs are simply
        // [begin_0..begin_{rank-1}, size_0..size_{rank-1}] (2*rank ints; see
        // slice.cpp's `block.width() != 3` branch, which is what the DSP
        // compiler bakes into iArgs). This previously fell into the shared
        // "slice"/"strided_slice" branch below, which unconditionally parses
        // iArgs with strided_slice's 5-mask-prefix + begin/end/strides-triplet
        // layout. For a plain slice with numIArgs == 2*rank (e.g. rank=3,
        // numIArgs=6), that misread the first 5 ints as mask bits and left
        // only 1 remaining value, so `argsPerDim = remainingArgs/3` truncated
        // to 0 and was overridden to `rank` — then the begin/end loops read
        // PAST THE END of the iArgs array for every dim but the first,
        // producing garbage begin/end and a zero-sized output. Reproduced
        // deterministically by DspSlotLifecycleAuditTest's bgeEncoder/AUTO and
        // sliceOverIntermediate/AUTO fixtures ("Check 'backward_compatible_check
        // || in_out_elements_equal' failed at reshape_shape_inference.hpp:370"
        // / "OpenVINO set_output_tensor failed"). The native CPU kernel (and
        // EMULATED_REPLAY/SLOT_BY_SLOT modes, which call it directly) parse the
        // exact same iArgs correctly via slice.cpp's own (begin, size) layout,
        // which is why only AUTO/OpenVINO-compiled segments for this fixture
        // failed.
        if (inputs.size() >= 1 && slots[s].args.numIArgs >= 2) {
          int rank = static_cast<int>(inputs[0].get_partial_shape().rank().get_length());
          const int numIArgs = slots[s].args.numIArgs;
          if (rank > 0 && numIArgs >= rank * 2) {
            std::vector<int64_t> begin(rank), end(rank), strides(rank, 1);
            std::vector<int64_t> endMask(rank, 0);
            for (int d = 0; d < rank; d++) {
              int64_t b = slots[s].args.iArgs[d];
              int64_t sz = slots[s].args.iArgs[rank + d];
              begin[d] = b;
              if (sz == -1) {
                // slice.cpp: size == -1 means "to the end of this dimension".
                // Encode via OV's end_mask rather than a concrete end value —
                // the concrete input extent may differ from whatever was true
                // at DSP compile/warmup time.
                end[d] = 0;
                endMask[d] = 1;
              } else {
                end[d] = b + sz;
              }
            }
            std::string beginStr, endStr, endMaskStr;
            for (int d = 0; d < rank; d++) {
              if (d > 0) { beginStr += ","; endStr += ","; endMaskStr += ","; }
              beginStr += std::to_string(begin[d]);
              endStr += std::to_string(end[d]);
              endMaskStr += std::to_string(endMask[d]);
            }
            DSP_DIAG(COMPILE,
                     "OpenVINO: slice slot %d: input=%s rank=%d begin=[%s] "
                     "end=[%s] endMask=[%s] rawIArgs=%d values",
                     s, inputs[0].get_partial_shape().to_string().c_str(), rank,
                     beginStr.c_str(), endStr.c_str(), endMaskStr.c_str(), numIArgs);
            auto begin_const = ov::op::v0::Constant::create(ov::element::i64, {begin.size()}, begin);
            auto end_const = ov::op::v0::Constant::create(ov::element::i64, {end.size()}, end);
            auto strides_const = ov::op::v0::Constant::create(ov::element::i64, {strides.size()}, strides);
            std::vector<int64_t> zeroMask(rank, 0);
            node = std::make_shared<ov::op::v1::StridedSlice>(
                inputs[0], begin_const, end_const, strides_const,
                zeroMask, endMask, std::vector<int64_t>{}, std::vector<int64_t>{},
                std::vector<int64_t>{});
          }
        }
      } else if (opName == "strided_slice") {
        if (inputs.size() >= 1 && slots[s].args.numIArgs >= 2) {
          // nd4j strided_slice iArgs layout:
          //   [beginMask, endMask, ellipsisMask, newAxisMask, shrinkAxisMask,
          //    begin_0..begin_N, end_0..end_N, strides_0..strides_N]
          // First 5 ints are mask flags, then begin/end/strides follow.
          int rank = static_cast<int>(inputs[0].get_partial_shape().rank().get_length());

          // Parse masks from first 5 iArgs (if available)
          // nd4j strided_slice iArgs order: [beginMask, ellipsisMask, endMask, newAxisMask, shrinkAxisMask]
          // (see strided_slice.cpp: INT_ARG(0)=begin_mask, INT_ARG(1)=ellipsis_mask, INT_ARG(2)=end_mask)
          int64_t beginMaskBits = (slots[s].args.numIArgs > 0) ? slots[s].args.iArgs[0] : 0;
          int64_t ellipsisMaskBits = (slots[s].args.numIArgs > 1) ? slots[s].args.iArgs[1] : 0;
          int64_t endMaskBits = (slots[s].args.numIArgs > 2) ? slots[s].args.iArgs[2] : 0;
          int64_t newAxisMaskBits = (slots[s].args.numIArgs > 3) ? slots[s].args.iArgs[3] : 0;
          int64_t shrinkAxisMaskBits = (slots[s].args.numIArgs > 4) ? slots[s].args.iArgs[4] : 0;

          int dataStart = 5;
          int remainingArgs = slots[s].args.numIArgs - dataStart;
          int argsPerDim = remainingArgs / 3;
          if (argsPerDim <= 0) argsPerDim = rank;

          std::vector<int64_t> begin, end, strides;
          for (int d = 0; d < argsPerDim && d < rank; d++) {
            begin.push_back(slots[s].args.iArgs[dataStart + d]);
            end.push_back(slots[s].args.iArgs[dataStart + argsPerDim + d]);
            int64_t stride = (dataStart + 2 * argsPerDim + d < slots[s].args.numIArgs)
                              ? slots[s].args.iArgs[dataStart + 2 * argsPerDim + d] : 1;
            if (stride == 0) stride = 1;  // OpenVINO rejects stride=0
            strides.push_back(stride);
          }

          // Convert bitmask to per-dim vectors for OV
          std::vector<int64_t> beginMask(begin.size(), 0);
          std::vector<int64_t> endMask(end.size(), 0);
          std::vector<int64_t> newAxisMask(begin.size(), 0);
          std::vector<int64_t> shrinkAxisMask(begin.size(), 0);
          std::vector<int64_t> ellipsisMask(begin.size(), 0);
          for (size_t d = 0; d < begin.size(); d++) {
            if (beginMaskBits & (1LL << d)) beginMask[d] = 1;
            if (endMaskBits & (1LL << d)) endMask[d] = 1;
            if (newAxisMaskBits & (1LL << d)) newAxisMask[d] = 1;
            if (shrinkAxisMaskBits & (1LL << d)) shrinkAxisMask[d] = 1;
            if (ellipsisMaskBits & (1LL << d)) ellipsisMask[d] = 1;
          }

          {
            std::string rawArgs = "[";
            for (int ia = 0; ia < slots[s].args.numIArgs; ia++) {
              if (ia > 0) rawArgs += ",";
              rawArgs += std::to_string(slots[s].args.iArgs[ia]);
            }
            rawArgs += "]";
            std::string beginStr = "[", endStr = "[", stridesStr = "[";
            for (size_t i = 0; i < begin.size(); i++) {
              if (i > 0) { beginStr += ","; endStr += ","; stridesStr += ","; }
              beginStr += std::to_string(begin[i]);
              endStr += std::to_string(end[i]);
              stridesStr += std::to_string(strides[i]);
            }
            beginStr += "]"; endStr += "]"; stridesStr += "]";
            DSP_DIAG(COMPILE, "OpenVINO: strided_slice slot %d: input=%s begin=%s end=%s strides=%s "
                     "beginMask=%lld endMask=%lld shrinkMask=%lld newAxisMask=%lld rawIArgs=%s",
                     s, inputs[0].get_partial_shape().to_string().c_str(),
                     beginStr.c_str(), endStr.c_str(), stridesStr.c_str(),
                     (long long)beginMaskBits, (long long)endMaskBits,
                     (long long)shrinkAxisMaskBits, (long long)newAxisMaskBits,
                     rawArgs.c_str());
          }

          auto begin_const = ov::op::v0::Constant::create(ov::element::i64, {begin.size()}, begin);
          auto end_const = ov::op::v0::Constant::create(ov::element::i64, {end.size()}, end);
          auto strides_const = ov::op::v0::Constant::create(ov::element::i64, {strides.size()}, strides);
          // OV requires ellipsis_mask to have at most 1 set bit. If no ellipsis bits are
          // set, pass an empty vector (not a vector of zeros — OV checks vector size for
          // the "at most 1 ellipsis" constraint, which converts the AxisSet from the mask).
          // Same for new_axis and shrink — pass empty when unused to avoid confusing OV's
          // mask-to-AxisSet conversion.
          std::vector<int64_t> newAxisMaskFinal = (newAxisMaskBits != 0) ? newAxisMask : std::vector<int64_t>{};
          std::vector<int64_t> shrinkAxisMaskFinal = (shrinkAxisMaskBits != 0) ? shrinkAxisMask : std::vector<int64_t>{};
          std::vector<int64_t> ellipsisMaskFinal = (ellipsisMaskBits != 0) ? ellipsisMask : std::vector<int64_t>{};
          node = std::make_shared<ov::op::v1::StridedSlice>(
              inputs[0], begin_const, end_const, strides_const,
              beginMask, endMask, newAxisMaskFinal, shrinkAxisMaskFinal, ellipsisMaskFinal);
        }
      } else if (opName == "tile" || opName == "repeat") {
        if (inputs.size() >= 1) {
          std::vector<int64_t> repeats;
          for (int a = 0; a < slots[s].args.numIArgs; a++) repeats.push_back(slots[s].args.iArgs[a]);
          if (!repeats.empty()) {
            auto repeats_const = ov::op::v0::Constant::create(
                ov::element::i64, {repeats.size()}, repeats);
            node = std::make_shared<ov::op::v0::Tile>(inputs[0], repeats_const);
          }
        }
      } else if (opName == "split_v") {
        if (inputs.size() >= 1) {
          int axis = (slots[s].args.numIArgs > 0) ? static_cast<int>(slots[s].args.iArgs[0]) : 0;
          auto axis_const = ov::op::v0::Constant::create(ov::element::i64, {}, {axis});
          // Split lengths from remaining iArgs
          std::vector<int64_t> splitLengths;
          for (int a = 1; a < slots[s].args.numIArgs; a++) splitLengths.push_back(slots[s].args.iArgs[a]);
          if (!splitLengths.empty()) {
            auto lengths_const = ov::op::v0::Constant::create(
                ov::element::i64, {splitLengths.size()}, splitLengths);
            node = std::make_shared<ov::op::v1::VariadicSplit>(inputs[0], axis_const, lengths_const);
          } else if (inputs.size() >= 2) {
            // Split lengths from second input
            node = std::make_shared<ov::op::v1::VariadicSplit>(inputs[0], axis_const, inputs[1]);
          }
        }
      } else if (opName == "unstack") {
        // Split along axis into single-element slices, then squeeze that axis
        if (inputs.size() >= 1) {
          int axis = (slots[s].args.numIArgs > 0) ? static_cast<int>(slots[s].args.iArgs[0]) : 0;
          auto axis_const = ov::op::v0::Constant::create(ov::element::i64, {}, {axis});
          int numSplits = slots[s].wiring.numOutputs;
          if (numSplits <= 0) numSplits = 1;
          auto split_node = std::make_shared<ov::op::v1::Split>(inputs[0], axis_const, numSplits);
          // For multi-output, wire each split output and squeeze
          if (numSplits > 1) {
            auto sq_axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {axis});
            for (int o = 0; o < slots[s].wiring.numOutputs && o < numSplits; o++) {
              int outIdx = slots[s].wiring.outputSlotIndices[o];
              auto squeezed = std::make_shared<ov::op::v0::Squeeze>(split_node->output(o), sq_axes);
              tensorMap[outIdx] = squeezed->output(0);
            }
            continue;  // handled all outputs manually
          } else {
            auto sq_axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {axis});
            node = std::make_shared<ov::op::v0::Squeeze>(split_node->output(0), sq_axes);
          }
        }
      } else if (opName == "stack") {
        // Unsqueeze each input along axis, then concat.
        // All inputs must have the same rank before unsqueeze so that after
        // unsqueeze they all reach rank N+1.  When inputs have mixed ranks
        // (e.g. scalars mixed with rank-1 tensors) we first promote every
        // input to the common (maximum) rank by prepending leading size-1
        // dimensions, then apply the unsqueeze uniformly.
        if (inputs.size() >= 1) {
          int axis = (slots[s].args.numIArgs > 0) ? static_cast<int>(slots[s].args.iArgs[0]) : 0;

          // 1. Find the maximum rank across all inputs.
          int maxRankStack = 0;
          for (size_t i = 0; i < inputs.size(); i++) {
            auto ps = inputs[i].get_partial_shape();
            if (ps.rank().is_static()) {
              int r = static_cast<int>(ps.rank().get_length());
              if (r > maxRankStack) maxRankStack = r;
            }
          }

          // 2. Promote lower-rank inputs to maxRankStack by prepending size-1 dims.
          ov::OutputVector promoted;
          for (size_t i = 0; i < inputs.size(); i++) {
            auto ps = inputs[i].get_partial_shape();
            int r = ps.rank().is_static() ? static_cast<int>(ps.rank().get_length()) : maxRankStack;
            ov::Output<ov::Node> cur = inputs[i];
            for (int d = 0; d < (maxRankStack - r); d++) {
              auto leading_ax = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
              auto usq = std::make_shared<ov::op::v0::Unsqueeze>(cur, leading_ax);
              cur = usq->output(0);
            }
            promoted.push_back(cur);
          }

          // 3. Unsqueeze all (now same-rank) inputs along the stack axis.
          auto ax_const = ov::op::v0::Constant::create(ov::element::i64, {1}, {axis});
          ov::OutputVector unsqueezed;
          for (size_t i = 0; i < promoted.size(); i++) {
            auto usq = std::make_shared<ov::op::v0::Unsqueeze>(promoted[i], ax_const);
            unsqueezed.push_back(usq->output(0));
          }

          // 4. Concatenate along the same axis.
          node = std::make_shared<ov::op::v0::Concat>(unsqueezed, axis);
        }
      } else if (opName == "pad") {
        if (inputs.size() >= 1) {
          // pads_begin and pads_end from iArgs: first half = begin, second half = end
          int rank = static_cast<int>(inputs[0].get_partial_shape().rank().get_length());
          std::vector<int64_t> pads_begin, pads_end;
          if (slots[s].args.numIArgs >= 2 * rank) {
            for (int d = 0; d < rank; d++) {
              pads_begin.push_back(slots[s].args.iArgs[d]);
              pads_end.push_back(slots[s].args.iArgs[rank + d]);
            }
          } else if (inputs.size() >= 3) {
            // pads from inputs[1] and inputs[2]
            auto pb_const = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
            node = std::make_shared<ov::op::v1::Pad>(
                inputs[0], inputs[1], inputs[2], pb_const, ov::op::PadMode::CONSTANT);
            // skip the manual path below
          }
          if (!pads_begin.empty() && !node) {
            auto pb = ov::op::v0::Constant::create(ov::element::i64, {pads_begin.size()}, pads_begin);
            auto pe = ov::op::v0::Constant::create(ov::element::i64, {pads_end.size()}, pads_end);
            float padVal = (slots[s].args.numTArgs > 0) ? static_cast<float>(slots[s].args.tArgs[0]) : 0.0f;
            auto pv = ov::op::v0::Constant::create(ov::element::f32, {}, {padVal});
            node = std::make_shared<ov::op::v1::Pad>(inputs[0], pb, pe, pv, ov::op::PadMode::CONSTANT);
          }
        }
      } else if (opName == "mirror_pad") {
        if (inputs.size() >= 1) {
          int rank = static_cast<int>(inputs[0].get_partial_shape().rank().get_length());
          std::vector<int64_t> pads_begin, pads_end;
          // mode: 0 = REFLECT, 1 = SYMMETRIC
          auto mode = (slots[s].args.numIArgs > 2 * rank) ?
              ((slots[s].args.iArgs[2 * rank] == 1) ? ov::op::PadMode::SYMMETRIC : ov::op::PadMode::REFLECT)
              : ov::op::PadMode::REFLECT;
          if (slots[s].args.numIArgs >= 2 * rank) {
            for (int d = 0; d < rank; d++) {
              pads_begin.push_back(slots[s].args.iArgs[d]);
              pads_end.push_back(slots[s].args.iArgs[rank + d]);
            }
          }
          if (!pads_begin.empty()) {
            auto pb = ov::op::v0::Constant::create(ov::element::i64, {pads_begin.size()}, pads_begin);
            auto pe = ov::op::v0::Constant::create(ov::element::i64, {pads_end.size()}, pads_end);
            node = std::make_shared<ov::op::v1::Pad>(inputs[0], pb, pe, mode);
          }
        }
      } else if (opName == "reverse" || opName == "reverse_v2") {
        if (inputs.size() >= 1) {
          std::vector<int64_t> axes;
          for (int a = 0; a < slots[s].args.numIArgs; a++) axes.push_back(slots[s].args.iArgs[a]);
          if (!axes.empty()) {
            auto axes_const = ov::op::v0::Constant::create(ov::element::i64, {axes.size()}, axes);
            node = std::make_shared<ov::op::v1::Reverse>(
                inputs[0], axes_const, ov::op::v1::Reverse::Mode::INDEX);
          } else if (inputs.size() >= 2) {
            node = std::make_shared<ov::op::v1::Reverse>(
                inputs[0], inputs[1], ov::op::v1::Reverse::Mode::INDEX);
          }
        }
      } else if (opName == "embedding_lookup") {
        // Single-table mode only: Gather on axis 0 with row ids clamped into
        // [0, rows - 1] (no wrap), matching the native op. With more than two
        // inputs, input 1 is a partition table rather than the ids, so the
        // multi-partition mode is left unlowered (segment declines to native).
        if (inputs.size() == 2) {
          auto axis_const = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
          auto clamped = ovClampGatherAxisIndices(inputs[0], inputs[1], 0);
          node = std::make_shared<ov::op::v8::Gather>(inputs[0], clamped, axis_const);
        }
      }

      // ── Comparison ──
      else if (opName == "greater") {
        if (inputs.size() >= 2) node = std::make_shared<ov::op::v1::Greater>(inputs[0], inputs[1]);
      } else if (opName == "less") {
        if (inputs.size() >= 2) node = std::make_shared<ov::op::v1::Less>(inputs[0], inputs[1]);
      } else if (opName == "equals") {
        if (inputs.size() >= 2) node = std::make_shared<ov::op::v1::Equal>(inputs[0], inputs[1]);
      } else if (opName == "not_equals") {
        if (inputs.size() >= 2) node = std::make_shared<ov::op::v1::NotEqual>(inputs[0], inputs[1]);
      } else if (opName == "greater_equal") {
        if (inputs.size() >= 2) node = std::make_shared<ov::op::v1::GreaterEqual>(inputs[0], inputs[1]);
      } else if (opName == "less_equal") {
        if (inputs.size() >= 2) node = std::make_shared<ov::op::v1::LessEqual>(inputs[0], inputs[1]);
      }

      // ── Logical ──
      else if (opName == "boolean_and") {
        if (inputs.size() >= 2) node = std::make_shared<ov::op::v1::LogicalAnd>(inputs[0], inputs[1]);
      } else if (opName == "boolean_or") {
        if (inputs.size() >= 2) node = std::make_shared<ov::op::v1::LogicalOr>(inputs[0], inputs[1]);
      } else if (opName == "boolean_not") {
        if (inputs.size() >= 1) node = std::make_shared<ov::op::v1::LogicalNot>(inputs[0]);
      } else if (opName == "boolean_xor") {
        if (inputs.size() >= 2) node = std::make_shared<ov::op::v1::LogicalXor>(inputs[0], inputs[1]);
      }

      // Where is a native 1-or-3-input op; where_np has a distinct mask-consumption contract.
      else if (opName == "Where" || opName == "select" || opName == "where_np") {
        if (inputs.size() == 1 && opName != "select") {
          auto rank = inputs[0].get_partial_shape().rank();
          if (!rank.is_static() || rank.get_length() == 0) {
            throw std::invalid_argument("OpenVINO: coordinate Where requires a known positive rank");
          }
          auto coordinates = std::make_shared<ov::op::v3::NonZero>(inputs[0], ov::element::i64);
          if (opName == "where_np") {
            // Native where_np returns one vector per coordinate, unlike Where's [count, rank] matrix.
            if (slots[s].wiring.numOutputs != rank.get_length()) {
              throw std::invalid_argument("OpenVINO: where_np coordinate output count does not match rank");
            }
            auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
            for (int output = 0; output < slots[s].wiring.numOutputs; ++output) {
              auto index = ov::op::v0::Constant::create(ov::element::i64, {}, {output});
              tensorMap[slots[s].wiring.outputSlotIndices[output]] =
                  std::make_shared<ov::op::v8::Gather>(coordinates, index, axis)->output(0);
            }
            continue;
          }
          auto order = ov::op::v0::Constant::create(ov::element::i64, {2}, {1, 0});
          node = std::make_shared<ov::op::v1::Transpose>(coordinates, order);
        } else if (inputs.size() == 3) {
          ov::Output<ov::Node> condition = inputs[0];
          if (condition.get_element_type() != ov::element::boolean) {
            auto zero = ov::op::v0::Constant::create(condition.get_element_type(), {}, {0});
            condition = std::make_shared<ov::op::v1::NotEqual>(condition, zero)->output(0);
          }
          if (opName == "where_np") {
            const auto conditionShape = inputs[0].get_partial_shape();
            const auto xShape = inputs[1].get_partial_shape();
            const auto yShape = inputs[2].get_partial_shape();
            // For an equal-shape mask, true positions consume y sequentially, NOT y at that position.
            // A scalar y is the directly expressible Select contract; never miscompile a vector y.
            if (!conditionShape.is_static() || !xShape.is_static() || !yShape.is_static() ||
                conditionShape != xShape || ov::shape_size(yShape.to_shape()) != 1 ||
                inputs[1].get_element_type() != inputs[2].get_element_type()) {
              throw std::invalid_argument("OpenVINO: where_np masked vector/TAD consumption is not a Select contract");
            }
            auto scalarShape = ov::op::v0::Constant::create(ov::element::i64, {0}, std::vector<int64_t>{});
            auto scalarY = std::make_shared<ov::op::v1::Reshape>(inputs[2], scalarShape, false);
            node = std::make_shared<ov::op::v1::Select>(condition, scalarY, inputs[1]);
          } else {
            harmonizeBinaryTypes(inputs[1], inputs[2]);
            node = std::make_shared<ov::op::v1::Select>(condition, inputs[1], inputs[2]);
          }
        }
      }

      // ── Cast ──
      else if (opName == "cast" || opName == "Cast") {
        if (inputs.size() >= 1) {
          ov::element::Type targetType;
          if (slots[s].args.numDArgs > 0) {
            targetType = mapDataType(slots[s].args.dArgs[0]);
          } else if (slots[s].args.numIArgs > 0) {
            // Cast op stores target type as iArg (FlatBuffersMapper byte encoding)
            targetType = mapDataType(static_cast<DataType>(slots[s].args.iArgs[0]));
          } else {
            // Fallback: same type as input (identity cast)
            targetType = inputs[0].get_element_type();
          }
          node = std::make_shared<ov::op::v0::Convert>(inputs[0], targetType);
        }
      }

      // ── Identity / Assign ──
      else if (opName == "assign" && inputs.size() == 2) {
        // Native assign (and declared set/copy synonyms) copies Y over the broadcast shape,
        // not X. Keep the output promotion contract shared with the other binary ops.
        harmonizeBinaryTypes(inputs[0], inputs[1]);
        auto target = std::make_shared<ov::op::v3::ShapeOf>(inputs[0], ov::element::i64);
        node = std::make_shared<ov::op::v3::Broadcast>(inputs[1], target,
                                                     ov::op::BroadcastType::BIDIRECTIONAL);
      } else if (opName == "identity" || opName == "assign") {
        if (inputs.size() == 1) {
          for (int o = 0; o < slots[s].wiring.numOutputs; o++) {
            tensorMap[slots[s].wiring.outputSlotIndices[o]] = inputs[0];
          }
          continue;
        }
      }

      // ── Constant generation ──
      else if (opName == "zeros_like" || opName == "zeros_as") {
        if (inputs.size() >= 1) {
          auto shape_of = std::make_shared<ov::op::v3::ShapeOf>(inputs[0], ov::element::i64);
          auto zero = ov::op::v0::Constant::create(ov::element::f32, {}, {0.0f});
          node = std::make_shared<ov::op::v3::Broadcast>(zero, shape_of->output(0));
        }
      } else if (opName == "ones_like" || opName == "ones_as") {
        if (inputs.size() >= 1) {
          auto shape_of = std::make_shared<ov::op::v3::ShapeOf>(inputs[0], ov::element::i64);
          auto one = ov::op::v0::Constant::create(ov::element::f32, {}, {1.0f});
          node = std::make_shared<ov::op::v3::Broadcast>(one, shape_of->output(0));
        }
      } else if (opName == "range") {
        // Range(start, stop, step) — from tArgs or inputs.
        // OpenVINO Range requires rank-0 (scalar) inputs. Squeeze any rank-1 size-1 inputs.
        // Output type follows input type (don't hardcode f32 — inputs may be i64).
        // Squeeze without axes removes all size-1 dims; for an already-scalar it's a no-op.
        auto toScalar = [](const ov::Output<ov::Node>& in) -> ov::Output<ov::Node> {
          auto pshape = in.get_partial_shape();
          if (pshape.rank().is_static() && pshape.rank().get_length() == 0) return in;
          return std::make_shared<ov::op::v0::Squeeze>(in)->output(0);
        };
        if (inputs.size() >= 3) {
          auto start = toScalar(inputs[0]);
          auto stop = toScalar(inputs[1]);
          auto step = toScalar(inputs[2]);
          // Use input element type as output type
          auto outType = start.get_element_type();
          node = std::make_shared<ov::op::v4::Range>(start, stop, step, outType);
        } else if (slots[s].args.numTArgs >= 3) {
          auto start = ov::op::v0::Constant::create(ov::element::f32, {}, {static_cast<float>(slots[s].args.tArgs[0])});
          auto stop = ov::op::v0::Constant::create(ov::element::f32, {}, {static_cast<float>(slots[s].args.tArgs[1])});
          auto step = ov::op::v0::Constant::create(ov::element::f32, {}, {static_cast<float>(slots[s].args.tArgs[2])});
          node = std::make_shared<ov::op::v4::Range>(start, stop, step, ov::element::f32);
        }
      } else if (opName == "fill") {
        // Broadcast a scalar value to a target shape
        if (inputs.size() >= 2) {
          node = std::make_shared<ov::op::v3::Broadcast>(inputs[1], inputs[0]);
        } else if (inputs.size() >= 1 && slots[s].args.numTArgs > 0) {
          auto val = ov::op::v0::Constant::create(ov::element::f32, {}, {static_cast<float>(slots[s].args.tArgs[0])});
          node = std::make_shared<ov::op::v3::Broadcast>(val, inputs[0]);
        }
      } else if (opName == "shape_of") {
        if (inputs.size() >= 1) {
          node = std::make_shared<ov::op::v3::ShapeOf>(inputs[0], ov::element::i64);
        }
      } else if (opName == "onehot") {
        if (inputs.size() >= 1) {
          int axis = (slots[s].args.numIArgs > 0) ? static_cast<int>(slots[s].args.iArgs[0]) : -1;
          int64_t depth = (slots[s].args.numIArgs > 1) ? slots[s].args.iArgs[1] : 1;
          float onVal = (slots[s].args.numTArgs > 0) ? static_cast<float>(slots[s].args.tArgs[0]) : 1.0f;
          float offVal = (slots[s].args.numTArgs > 1) ? static_cast<float>(slots[s].args.tArgs[1]) : 0.0f;
          auto depth_const = ov::op::v0::Constant::create(ov::element::i64, {}, {depth});
          auto on_const = ov::op::v0::Constant::create(ov::element::f32, {}, {onVal});
          auto off_const = ov::op::v0::Constant::create(ov::element::f32, {}, {offVal});
          node = std::make_shared<ov::op::v1::OneHot>(inputs[0], depth_const, on_const, off_const, axis);
        }
      } else if (opName == "eye") {
        // Compose identity-like pattern: triu(ones) with diag=0 on square matrix
        // Use Range + Unsqueeze + Equal to create identity
        if (slots[s].args.numIArgs >= 1) {
          int64_t n = slots[s].args.iArgs[0];
          int64_t m = (slots[s].args.numIArgs > 1) ? slots[s].args.iArgs[1] : n;
          auto zero = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
          auto one_step = ov::op::v0::Constant::create(ov::element::i64, {}, {1});
          auto n_const = ov::op::v0::Constant::create(ov::element::i64, {}, {n});
          auto m_const = ov::op::v0::Constant::create(ov::element::i64, {}, {m});
          auto rows = std::make_shared<ov::op::v4::Range>(zero, n_const, one_step, ov::element::i64);
          auto cols = std::make_shared<ov::op::v4::Range>(zero, m_const, one_step, ov::element::i64);
          auto unsq_axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
          auto rows_2d = std::make_shared<ov::op::v0::Unsqueeze>(rows->output(0), unsq_axis);
          auto eq = std::make_shared<ov::op::v1::Equal>(rows_2d->output(0), cols->output(0));
          auto one_f = ov::op::v0::Constant::create(ov::element::f32, {}, {1.0f});
          auto zero_f = ov::op::v0::Constant::create(ov::element::f32, {}, {0.0f});
          node = std::make_shared<ov::op::v1::Select>(eq->output(0), one_f, zero_f);
        }
      } else if (opName == "linspace" ||
                 opName == "lin_space") {
        // Compose: start + arange(num) * ((stop - start) / (num - 1))
        if (slots[s].args.numTArgs >= 2 && slots[s].args.numIArgs >= 1) {
          double start = slots[s].args.tArgs[0];
          double stop = slots[s].args.tArgs[1];
          int64_t num = slots[s].args.iArgs[0];
          if (num > 1) {
            double stepVal = (stop - start) / (num - 1);
            auto zeroC = ov::op::v0::Constant::create(ov::element::f32, {}, {0.0f});
            auto numC = ov::op::v0::Constant::create(ov::element::f32, {}, {static_cast<float>(num)});
            auto oneC = ov::op::v0::Constant::create(ov::element::f32, {}, {1.0f});
            auto rng = std::make_shared<ov::op::v4::Range>(zeroC, numC, oneC, ov::element::f32);
            auto stepC = ov::op::v0::Constant::create(ov::element::f32, {}, {static_cast<float>(stepVal)});
            auto startC = ov::op::v0::Constant::create(ov::element::f32, {}, {static_cast<float>(start)});
            auto scaled = std::make_shared<ov::op::v1::Multiply>(rng->output(0), stepC);
            node = std::make_shared<ov::op::v1::Add>(scaled->output(0), startC);
          } else {
            node = std::make_shared<ov::op::v0::Constant>(
                ov::element::f32, ov::Shape{1}, std::vector<float>{static_cast<float>(start)});
          }
        }
      } else if (opName == "sequence_mask") {
        // Compose: unsqueeze(lengths, -1) > arange(maxLen)
        if (inputs.size() >= 1 && slots[s].args.numIArgs >= 1) {
          int64_t maxLen = slots[s].args.iArgs[0];
          auto zeroC = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
          auto maxC = ov::op::v0::Constant::create(ov::element::i64, {}, {maxLen});
          auto oneC = ov::op::v0::Constant::create(ov::element::i64, {}, {1});
          auto rng = std::make_shared<ov::op::v4::Range>(zeroC, maxC, oneC, ov::element::i64);
          auto ax = ov::op::v0::Constant::create(ov::element::i64, {1}, {-1});
          auto uq = std::make_shared<ov::op::v0::Unsqueeze>(inputs[0], ax);
          node = std::make_shared<ov::op::v1::Greater>(uq->output(0), rng->output(0));
        }
      } else if (opName == "create" ||
                 opName == "set_scalar" ||
                 opName == "min_max_datatype") {
        // Broadcast a scalar value to the output shape
        double val = (slots[s].args.numTArgs > 0) ? slots[s].args.tArgs[0] : 0.0;
        if (slots[s].wiring.numOutputs > 0) {
          int outIdx = slots[s].wiring.outputSlotIndices[0];
          if (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots[outIdx]) {
            std::vector<int64_t> targetShape;
            for (int d = 0; d < outputSlots[outIdx]->rankOf(); d++) {
              targetShape.push_back(outputSlots[outIdx]->sizeAt(d));
            }
            if (targetShape.empty()) targetShape.push_back(1);
            auto valC = ov::op::v0::Constant::create(ov::element::f32, {}, {static_cast<float>(val)});
            auto shapeC = ov::op::v0::Constant::create(ov::element::i64, {targetShape.size()}, targetShape);
            node = std::make_shared<ov::op::v3::Broadcast>(valC, shapeC);
          }
        }
      } else if (opName == "size") {
        // Total number of elements
        if (inputs.size() >= 1) {
          auto shapeNode = std::make_shared<ov::op::v3::ShapeOf>(inputs[0], ov::element::i64);
          auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
          node = std::make_shared<ov::op::v1::ReduceProd>(shapeNode->output(0), axes, false);
        }
      } else if (opName == "size_at") {
        // Size of a specific dimension
        if (inputs.size() >= 1) {
          int dim = (slots[s].args.numIArgs > 0) ? static_cast<int>(slots[s].args.iArgs[0]) : 0;
          auto shapeNode = std::make_shared<ov::op::v3::ShapeOf>(inputs[0], ov::element::i64);
          auto idx = ov::op::v0::Constant::create(ov::element::i64, {1}, {static_cast<int64_t>(dim)});
          auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
          node = std::make_shared<ov::op::v8::Gather>(shapeNode->output(0), idx, axis);
        }
      } else if (opName == "rank") {
        // Number of dimensions
        if (inputs.size() >= 1) {
          auto shapeNode = std::make_shared<ov::op::v3::ShapeOf>(inputs[0], ov::element::i64);
          auto shapeOfShape = std::make_shared<ov::op::v3::ShapeOf>(shapeNode->output(0), ov::element::i64);
          node = std::make_shared<ov::op::v0::Squeeze>(shapeOfShape->output(0));
        }
      }
      // ── Bitwise unary ──
      else if (opName == "toggle_bits") {
        if (inputs.size() >= 1) node = std::make_shared<ov::op::v13::BitwiseNot>(inputs[0]);
      }
      // ── Bitwise shift (fallback if not already matched in binary section) ──
      else if (opName == "shift_bits") {
        if (inputs.size() >= 2) node = std::make_shared<ov::op::v15::BitwiseLeftShift>(inputs[0], inputs[1]);
      } else if (opName == "rshift_bits") {
        if (inputs.size() >= 2) node = std::make_shared<ov::op::v15::BitwiseRightShift>(inputs[0], inputs[1]);
      }

      // ── Convolution ──
      // Native contract for conv2d/conv3dnew/depthwise_conv2d/deconv2d/
      // deconv3d (ops/declarable/generic/nn/convo/*.cpp): iArgs carry
      // kernel/stride/pad/dilation, a padding-mode flag, a (possibly
      // inverted) data-format flag and a weight-layout (wFormat) flag; an
      // optional trailing bias input is added in channel-second layout
      // regardless of the op's own data format for the deconv ops (native
      // permutes its output to channel-second before calling addBias there --
      // see deconv2d.cpp/deconv3d.cpp), and in the op's actual data format
      // for conv2d/conv3dnew/depthwise_conv2d (convolutions_conv2d.cpp calls
      // addBias AFTER permuting to the final layout) -- mathematically
      // equivalent since a per-channel broadcast add commutes with a pure
      // axis-reorder transpose, so this lowering always adds bias in
      // channel-second layout for all of these ops, before any final
      // transpose back to channel-last. SAME-mode padding is computed
      // host-side from the known static input/output extents (ovSamePad),
      // matching calcPadding2D/calcPadding3D/calcPaddingDeconv2D's formula;
      // when those extents aren't statically known, or a kernel size can't
      // be resolved from either the iArgs or the weight tensor's static
      // shape, `node` is left unset; if that slot's output is externally
      // visible, the Result-building loop below now declines the whole
      // island (returns with `compiled`/`request` left null) rather than
      // silently dropping the Result for that one output.
      else if (opName == "conv2d") {
        // iArgs: [kH,kW,sH,sW,pH,pW,dH,dW,paddingMode,isNCHW_raw,wFormat]
        // paddingMode: 0=VALID,1=SAME,2=CAUSAL. isNCHW = iArgs[9]==0 (default true).
        if (inputs.size() >= 2) {
          const auto& cArgs = slots[s].args;
          int64_t kH = (cArgs.numIArgs > 0) ? cArgs.iArgs[0] : 0;
          int64_t kW = (cArgs.numIArgs > 1) ? cArgs.iArgs[1] : 0;
          const int64_t sH = (cArgs.numIArgs > 2) ? cArgs.iArgs[2] : 1;
          const int64_t sW = (cArgs.numIArgs > 3) ? cArgs.iArgs[3] : 1;
          const int64_t pH = (cArgs.numIArgs > 4) ? cArgs.iArgs[4] : 0;
          const int64_t pW = (cArgs.numIArgs > 5) ? cArgs.iArgs[5] : 0;
          const int64_t dH = (cArgs.numIArgs > 6) ? cArgs.iArgs[6] : 1;
          const int64_t dW = (cArgs.numIArgs > 7) ? cArgs.iArgs[7] : 1;
          const int64_t paddingMode = (cArgs.numIArgs > 8) ? cArgs.iArgs[8] : 0;
          const bool isNCHW = (cArgs.numIArgs > 9) ? (cArgs.iArgs[9] == 0) : true;
          const int64_t wFormat = (cArgs.numIArgs > 10) ? cArgs.iArgs[10] : 0;

          // kH/kW<=0 means "derive from the weight tensor", exactly like
          // conv2d.cpp's ConvolutionUtils::sizeOfKh/sizeOfKw(weights, wFormat)
          // fallback; when the weight's static shape isn't known this
          // resolves false and `node` stays unset (slot declines cleanly).
          if (inputs.size() >= 2 &&
              ovResolveConvKernel2D(inputs[1], wFormat, /*wFormatAware=*/true, 0, 1, kH, kW)) {
            auto dataNCHW = isNCHW ? inputs[0] : ovToChannelSecond(inputs[0], false);
            const auto& dShape = dataNCHW.get_partial_shape();

            ov::CoordinateDiff pads_begin{pH, pW}, pads_end{pH, pW};
            bool padsReady = true;
            if (paddingMode == 2) {
              pads_begin = {(kH - 1) * dH, (kW - 1) * dW};
              pads_end = {0, 0};
            } else if (paddingMode == 1) {
              std::vector<int64_t> outDims;
              if (dShape.rank().is_static() && dShape[2].is_static() && dShape[3].is_static() &&
                  ovKnownOutputDims(slots, s, outputSlots, totalOutputSlots, outDims) &&
                  outDims.size() == 4) {
                const int64_t iH = dShape[2].get_length(), iW = dShape[3].get_length();
                const int64_t oH = isNCHW ? outDims[2] : outDims[1];
                const int64_t oW = isNCHW ? outDims[3] : outDims[2];
                ovSamePad(iH, oH, kH, sH, dH, pads_begin[0], pads_end[0]);
                ovSamePad(iW, oW, kW, sW, dW, pads_begin[1], pads_end[1]);
              } else {
                padsReady = false;
              }
            }

            if (padsReady) {
              auto weightsOIHW = ovPermuteWeights4D(inputs[1], wFormat);
              ov::Strides strides{static_cast<size_t>(sH), static_cast<size_t>(sW)};
              ov::Strides dilations{static_cast<size_t>(dH), static_cast<size_t>(dW)};
              auto conv = std::make_shared<ov::op::v1::Convolution>(
                  dataNCHW, weightsOIHW, strides, pads_begin, pads_end, dilations);
              ov::Output<ov::Node> result = conv->output(0);
              if (inputs.size() >= 3) {
                auto biasShape = ov::op::v0::Constant::create(
                    ov::element::i64, {4}, std::vector<int64_t>{1, -1, 1, 1});
                auto biasR = std::make_shared<ov::op::v1::Reshape>(inputs[2], biasShape, true)->output(0);
                result = std::make_shared<ov::op::v1::Add>(result, biasR)->output(0);
              }
              node = (isNCHW ? result : ovToChannelLast(result, false)).get_node_shared_ptr();
            }
          }
        }
      } else if (opName == "conv3d") {
        // iArgs: [kD,kH,kW,sD,sH,sW,pD,pH,pW,dD,dH,dW,paddingMode,isNCDHW_raw,wFormat]
        // paddingMode is 0/1 only -- native REQUIRE_TRUE(paddingMode<2) bans causal.
        if (inputs.size() >= 2) {
          const auto& cArgs = slots[s].args;
          int64_t kD = (cArgs.numIArgs > 0) ? cArgs.iArgs[0] : 0;
          int64_t kH = (cArgs.numIArgs > 1) ? cArgs.iArgs[1] : 0;
          int64_t kW = (cArgs.numIArgs > 2) ? cArgs.iArgs[2] : 0;
          const int64_t sD = (cArgs.numIArgs > 3) ? cArgs.iArgs[3] : 1;
          const int64_t sH = (cArgs.numIArgs > 4) ? cArgs.iArgs[4] : 1;
          const int64_t sW = (cArgs.numIArgs > 5) ? cArgs.iArgs[5] : 1;
          const int64_t pD = (cArgs.numIArgs > 6) ? cArgs.iArgs[6] : 0;
          const int64_t pH = (cArgs.numIArgs > 7) ? cArgs.iArgs[7] : 0;
          const int64_t pW = (cArgs.numIArgs > 8) ? cArgs.iArgs[8] : 0;
          const int64_t dD = (cArgs.numIArgs > 9) ? cArgs.iArgs[9] : 1;
          const int64_t dH = (cArgs.numIArgs > 10) ? cArgs.iArgs[10] : 1;
          const int64_t dW = (cArgs.numIArgs > 11) ? cArgs.iArgs[11] : 1;
          const int64_t paddingMode = (cArgs.numIArgs > 12) ? cArgs.iArgs[12] : 0;
          const bool isNCDHW = (cArgs.numIArgs > 13) ? (cArgs.iArgs[13] == 0) : true;
          const int64_t wFormat = (cArgs.numIArgs > 14) ? cArgs.iArgs[14] : 0;

          // kD/kH/kW<=0 means "derive from the weight tensor", matching
          // conv3d.cpp's raw weights->sizeAt(0/1/2) fallback exactly (that
          // read is NOT wFormat-aware in native, so neither is this one).
          if (ovResolveConvKernel3D(inputs[1], kD, kH, kW) && paddingMode < 2) {
            auto dataNCDHW = isNCDHW ? inputs[0] : ovToChannelSecond(inputs[0], true);
            const auto& dShape = dataNCDHW.get_partial_shape();

            ov::CoordinateDiff pads_begin{pD, pH, pW}, pads_end{pD, pH, pW};
            bool padsReady = true;
            if (paddingMode == 1) {
              std::vector<int64_t> outDims;
              if (dShape.rank().is_static() && dShape[2].is_static() && dShape[3].is_static() &&
                  dShape[4].is_static() &&
                  ovKnownOutputDims(slots, s, outputSlots, totalOutputSlots, outDims) &&
                  outDims.size() == 5) {
                const int64_t iD = dShape[2].get_length(), iH = dShape[3].get_length(),
                              iW = dShape[4].get_length();
                const int64_t oD = isNCDHW ? outDims[2] : outDims[1];
                const int64_t oH = isNCDHW ? outDims[3] : outDims[2];
                const int64_t oW = isNCDHW ? outDims[4] : outDims[3];
                ovSamePad(iD, oD, kD, sD, dD, pads_begin[0], pads_end[0]);
                ovSamePad(iH, oH, kH, sH, dH, pads_begin[1], pads_end[1]);
                ovSamePad(iW, oW, kW, sW, dW, pads_begin[2], pads_end[2]);
              } else {
                padsReady = false;
              }
            }

            if (padsReady) {
              auto weightsOIDHW = ovPermuteWeights5D(inputs[1], wFormat);
              ov::Strides strides{static_cast<size_t>(sD), static_cast<size_t>(sH), static_cast<size_t>(sW)};
              ov::Strides dilations{static_cast<size_t>(dD), static_cast<size_t>(dH), static_cast<size_t>(dW)};
              auto conv = std::make_shared<ov::op::v1::Convolution>(
                  dataNCDHW, weightsOIDHW, strides, pads_begin, pads_end, dilations);
              ov::Output<ov::Node> result = conv->output(0);
              if (inputs.size() >= 3) {
                auto biasShape = ov::op::v0::Constant::create(
                    ov::element::i64, {5}, std::vector<int64_t>{1, -1, 1, 1, 1});
                auto biasR = std::make_shared<ov::op::v1::Reshape>(inputs[2], biasShape, true)->output(0);
                result = std::make_shared<ov::op::v1::Add>(result, biasR)->output(0);
              }
              node = (isNCDHW ? result : ovToChannelLast(result, true)).get_node_shared_ptr();
            }
          }
        }
      } else if (opName == "depthwise_conv2d") {
        // iArgs: [kH,kW,sH,sW,pH,pW,dH,dW,paddingMode,isNCHW_raw,wFormat]
        // paddingMode restricted to 0/1 by ovOpContractNativeReason (native's
        // own doc only covers VALID/SAME for this op).
        if (inputs.size() >= 2) {
          const auto& cArgs = slots[s].args;
          int64_t kH = (cArgs.numIArgs > 0) ? cArgs.iArgs[0] : 0;
          int64_t kW = (cArgs.numIArgs > 1) ? cArgs.iArgs[1] : 0;
          const int64_t sH = (cArgs.numIArgs > 2) ? cArgs.iArgs[2] : 1;
          const int64_t sW = (cArgs.numIArgs > 3) ? cArgs.iArgs[3] : 1;
          const int64_t pH = (cArgs.numIArgs > 4) ? cArgs.iArgs[4] : 0;
          const int64_t pW = (cArgs.numIArgs > 5) ? cArgs.iArgs[5] : 0;
          const int64_t dH = (cArgs.numIArgs > 6) ? cArgs.iArgs[6] : 1;
          const int64_t dW = (cArgs.numIArgs > 7) ? cArgs.iArgs[7] : 1;
          const int64_t paddingMode = (cArgs.numIArgs > 8) ? cArgs.iArgs[8] : 0;
          const bool isNCHW = (cArgs.numIArgs > 9) ? (cArgs.iArgs[9] == 0) : true;
          const int64_t wFormat = (cArgs.numIArgs > 10) ? cArgs.iArgs[10] : 0;

          // kH/kW<=0 means "derive from the weight tensor", matching
          // depthwiseConv2d.cpp's raw weights->sizeAt(0/1) fallback (not
          // wFormat-aware in native, so not here either).
          if (ovResolveConvKernel2D(inputs[1], wFormat, /*wFormatAware=*/false, 0, 1, kH, kW) &&
              paddingMode < 2) {
            auto dataNCHW = isNCHW ? inputs[0] : ovToChannelSecond(inputs[0], false);
            const auto& dShape = dataNCHW.get_partial_shape();

            ov::CoordinateDiff pads_begin{pH, pW}, pads_end{pH, pW};
            bool padsReady = true;
            if (paddingMode == 1) {
              std::vector<int64_t> outDims;
              if (dShape.rank().is_static() && dShape[2].is_static() && dShape[3].is_static() &&
                  ovKnownOutputDims(slots, s, outputSlots, totalOutputSlots, outDims) &&
                  outDims.size() == 4) {
                const int64_t iH = dShape[2].get_length(), iW = dShape[3].get_length();
                const int64_t oH = isNCHW ? outDims[2] : outDims[1];
                const int64_t oW = isNCHW ? outDims[3] : outDims[2];
                ovSamePad(iH, oH, kH, sH, dH, pads_begin[0], pads_end[0]);
                ovSamePad(iW, oW, kW, sW, dW, pads_begin[1], pads_end[1]);
              } else {
                padsReady = false;
              }
            }

            if (padsReady) {
              // OV GroupConvolution needs [GROUPS, FC_OUT, FC_IN, kH, kW] =
              // [iC, mC, 1, kH, kW] (native: 0=[kH,kW,iC,mC], 1=[mC,iC,kH,kW],
              // 2=[mC,kH,kW,iC] -- see depthwiseConv2d.cpp).
              std::vector<int64_t> perm4;
              if (wFormat == 0) perm4 = {2, 3, 0, 1};
              else if (wFormat == 1) perm4 = {1, 0, 2, 3};
              else perm4 = {3, 0, 1, 2};
              auto permConst = ov::op::v0::Constant::create(ov::element::i64, {4}, perm4);
              auto wICMC = std::make_shared<ov::op::v1::Transpose>(inputs[1], permConst)->output(0);
              auto unsqAxis = ov::op::v0::Constant::create(ov::element::i64, {1}, std::vector<int64_t>{2});
              auto wGrouped = std::make_shared<ov::op::v0::Unsqueeze>(wICMC, unsqAxis)->output(0);

              ov::Strides strides{static_cast<size_t>(sH), static_cast<size_t>(sW)};
              ov::Strides dilations{static_cast<size_t>(dH), static_cast<size_t>(dW)};
              auto conv = std::make_shared<ov::op::v1::GroupConvolution>(
                  dataNCHW, wGrouped, strides, pads_begin, pads_end, dilations);
              ov::Output<ov::Node> result = conv->output(0);
              if (inputs.size() >= 3) {
                auto biasShape = ov::op::v0::Constant::create(
                    ov::element::i64, {4}, std::vector<int64_t>{1, -1, 1, 1});
                auto biasR = std::make_shared<ov::op::v1::Reshape>(inputs[2], biasShape, true)->output(0);
                result = std::make_shared<ov::op::v1::Add>(result, biasR)->output(0);
              }
              node = (isNCHW ? result : ovToChannelLast(result, false)).get_node_shared_ptr();
            }
          }
        }
      } else if (opName == "maxpool2d") {
        // iArgs: [kH,kW,sH,sW,pH,pW,dH,dW,isSameMode,(unused),isNCHW_raw]
        // isSameMode is a bool cast of a full int (any nonzero -> SAME); isNCHW at index 10.
        if (inputs.size() >= 1) {
          const auto& cArgs = slots[s].args;
          const int64_t kH = (cArgs.numIArgs > 0) ? cArgs.iArgs[0] : 2;
          const int64_t kW = (cArgs.numIArgs > 1) ? cArgs.iArgs[1] : 2;
          const int64_t sH = (cArgs.numIArgs > 2) ? cArgs.iArgs[2] : 1;
          const int64_t sW = (cArgs.numIArgs > 3) ? cArgs.iArgs[3] : 1;
          const int64_t pH = (cArgs.numIArgs > 4) ? cArgs.iArgs[4] : 0;
          const int64_t pW = (cArgs.numIArgs > 5) ? cArgs.iArgs[5] : 0;
          const int64_t dH = (cArgs.numIArgs > 6) ? cArgs.iArgs[6] : 1;
          const int64_t dW = (cArgs.numIArgs > 7) ? cArgs.iArgs[7] : 1;
          const bool isSameMode = (cArgs.numIArgs > 8) && cArgs.iArgs[8] != 0;
          const bool isNCHW = (cArgs.numIArgs > 10) ? (cArgs.iArgs[10] == 0) : true;

          auto dataNCHW = isNCHW ? inputs[0] : ovToChannelSecond(inputs[0], false);
          const auto& dShape = dataNCHW.get_partial_shape();

          ov::Shape pads_begin{static_cast<size_t>(pH), static_cast<size_t>(pW)};
          ov::Shape pads_end{static_cast<size_t>(pH), static_cast<size_t>(pW)};
          bool padsReady = true;
          if (isSameMode) {
            std::vector<int64_t> outDims;
            if (dShape.rank().is_static() && dShape[2].is_static() && dShape[3].is_static() &&
                ovKnownOutputDims(slots, s, outputSlots, totalOutputSlots, outDims) &&
                outDims.size() == 4) {
              const int64_t iH = dShape[2].get_length(), iW = dShape[3].get_length();
              const int64_t oH = isNCHW ? outDims[2] : outDims[1];
              const int64_t oW = isNCHW ? outDims[3] : outDims[2];
              int64_t pb0, pe0, pb1, pe1;
              ovSamePad(iH, oH, kH, sH, dH, pb0, pe0);
              ovSamePad(iW, oW, kW, sW, dW, pb1, pe1);
              pads_begin = ov::Shape{static_cast<size_t>(pb0), static_cast<size_t>(pb1)};
              pads_end = ov::Shape{static_cast<size_t>(pe0), static_cast<size_t>(pe1)};
            } else {
              padsReady = false;
            }
          }

          if (padsReady) {
            ov::Strides strides{static_cast<size_t>(sH), static_cast<size_t>(sW)};
            ov::Strides dilations{static_cast<size_t>(dH), static_cast<size_t>(dW)};
            ov::Shape kernel{static_cast<size_t>(kH), static_cast<size_t>(kW)};
            auto pool = std::make_shared<ov::op::v8::MaxPool>(
                dataNCHW, strides, dilations, pads_begin, pads_end, kernel);
            ov::Output<ov::Node> result = pool->output(0);
            node = (isNCHW ? result : ovToChannelLast(result, false)).get_node_shared_ptr();
          }
        }
      } else if (opName == "avgpool2d") {
        // iArgs: [kH,kW,sH,sW,pH,pW,dH,dW,isSameMode,extraParam0,isNCHW_raw]
        // dH/dW must be 1 and extraParam0 in {0,1} -- enforced pre-compile by
        // ovOpContractNativeReason (OV AvgPool v1 has no dilation parameter).
        // extraParam0: 0 -> excludePad=true, 1 -> excludePad=false (avgpool2d.cpp).
        if (inputs.size() >= 1) {
          const auto& cArgs = slots[s].args;
          const int64_t kH = (cArgs.numIArgs > 0) ? cArgs.iArgs[0] : 2;
          const int64_t kW = (cArgs.numIArgs > 1) ? cArgs.iArgs[1] : 2;
          const int64_t sH = (cArgs.numIArgs > 2) ? cArgs.iArgs[2] : 1;
          const int64_t sW = (cArgs.numIArgs > 3) ? cArgs.iArgs[3] : 1;
          const int64_t pH = (cArgs.numIArgs > 4) ? cArgs.iArgs[4] : 0;
          const int64_t pW = (cArgs.numIArgs > 5) ? cArgs.iArgs[5] : 0;
          const bool isSameMode = (cArgs.numIArgs > 8) && cArgs.iArgs[8] != 0;
          const int64_t extraParam0 = (cArgs.numIArgs > 9) ? cArgs.iArgs[9] : 0;
          const bool isNCHW = (cArgs.numIArgs > 10) ? (cArgs.iArgs[10] == 0) : true;
          const bool excludePad = (extraParam0 == 0);

          auto dataNCHW = isNCHW ? inputs[0] : ovToChannelSecond(inputs[0], false);
          const auto& dShape = dataNCHW.get_partial_shape();

          ov::Shape pads_begin{static_cast<size_t>(pH), static_cast<size_t>(pW)};
          ov::Shape pads_end{static_cast<size_t>(pH), static_cast<size_t>(pW)};
          bool padsReady = true;
          if (isSameMode) {
            std::vector<int64_t> outDims;
            if (dShape.rank().is_static() && dShape[2].is_static() && dShape[3].is_static() &&
                ovKnownOutputDims(slots, s, outputSlots, totalOutputSlots, outDims) &&
                outDims.size() == 4) {
              const int64_t iH = dShape[2].get_length(), iW = dShape[3].get_length();
              const int64_t oH = isNCHW ? outDims[2] : outDims[1];
              const int64_t oW = isNCHW ? outDims[3] : outDims[2];
              int64_t pb0, pe0, pb1, pe1;
              ovSamePad(iH, oH, kH, sH, 1, pb0, pe0);
              ovSamePad(iW, oW, kW, sW, 1, pb1, pe1);
              pads_begin = ov::Shape{static_cast<size_t>(pb0), static_cast<size_t>(pb1)};
              pads_end = ov::Shape{static_cast<size_t>(pe0), static_cast<size_t>(pe1)};
            } else {
              padsReady = false;
            }
          }

          if (padsReady) {
            ov::Strides strides{static_cast<size_t>(sH), static_cast<size_t>(sW)};
            ov::Shape kernel{static_cast<size_t>(kH), static_cast<size_t>(kW)};
            auto pool = std::make_shared<ov::op::v1::AvgPool>(
                dataNCHW, strides, pads_begin, pads_end, kernel, excludePad);
            ov::Output<ov::Node> result = pool->output(0);
            node = (isNCHW ? result : ovToChannelLast(result, false)).get_node_shared_ptr();
          }
        }
      } else if (opName == "deconv2d") {
        // iArgs: [kH,kW,sH,sW,pH,pW,dH,dW,isSameMode,isNCHW_raw,wFormat]
        // isSameMode is a bool cast of a full int (deconv2d.cpp drops any
        // explicit paddingMode argument to calcPaddingDeconv2D, so 1 or 2
        // both resolve to that function's SAME default).
        if (inputs.size() >= 2) {
          const auto& cArgs = slots[s].args;
          int64_t kH = (cArgs.numIArgs > 0) ? cArgs.iArgs[0] : 0;
          int64_t kW = (cArgs.numIArgs > 1) ? cArgs.iArgs[1] : 0;
          const int64_t sH = (cArgs.numIArgs > 2) ? cArgs.iArgs[2] : 1;
          const int64_t sW = (cArgs.numIArgs > 3) ? cArgs.iArgs[3] : 1;
          const int64_t pH = (cArgs.numIArgs > 4) ? cArgs.iArgs[4] : 0;
          const int64_t pW = (cArgs.numIArgs > 5) ? cArgs.iArgs[5] : 0;
          const int64_t dH = (cArgs.numIArgs > 6) ? cArgs.iArgs[6] : 1;
          const int64_t dW = (cArgs.numIArgs > 7) ? cArgs.iArgs[7] : 1;
          const bool isSameMode = (cArgs.numIArgs > 8) && cArgs.iArgs[8] != 0;
          const bool isNCHW = (cArgs.numIArgs > 9) ? (cArgs.iArgs[9] == 0) : true;
          const int64_t wFormat = (cArgs.numIArgs > 10) ? cArgs.iArgs[10] : 0;

          // kH/kW<=0 means "derive from the weight tensor", matching
          // deconv2d.cpp's raw weights->sizeAt(0/1) fallback (not
          // wFormat-aware in native, so not here either).
          if (ovResolveConvKernel2D(inputs[1], wFormat, /*wFormatAware=*/false, 0, 1, kH, kW)) {
            auto dataNCHW = isNCHW ? inputs[0] : ovToChannelSecond(inputs[0], false);
            const auto& dShape = dataNCHW.get_partial_shape();

            ov::CoordinateDiff pads_begin{pH, pW}, pads_end{pH, pW};
            bool padsReady = true;
            if (isSameMode) {
              std::vector<int64_t> outDims;
              if (dShape.rank().is_static() && dShape[2].is_static() && dShape[3].is_static() &&
                  ovKnownOutputDims(slots, s, outputSlots, totalOutputSlots, outDims) &&
                  outDims.size() == 4) {
                const int64_t iH = dShape[2].get_length(), iW = dShape[3].get_length();
                const int64_t oH = isNCHW ? outDims[2] : outDims[1];
                const int64_t oW = isNCHW ? outDims[3] : outDims[2];
                // Deconv SAME padding swaps the input/output roles relative
                // to a forward conv (calcPaddingDeconv2D in convolutions.h).
                ovSamePad(oH, iH, kH, sH, dH, pads_begin[0], pads_end[0]);
                ovSamePad(oW, iW, kW, sW, dW, pads_begin[1], pads_end[1]);
              } else {
                padsReady = false;
              }
            }

            if (padsReady) {
              auto weightsIOHW = ovPermuteWeights4D(inputs[1], wFormat);
              ov::Strides strides{static_cast<size_t>(sH), static_cast<size_t>(sW)};
              ov::Strides dilations{static_cast<size_t>(dH), static_cast<size_t>(dW)};
              auto deconv = std::make_shared<ov::op::v1::ConvolutionBackpropData>(
                  dataNCHW, weightsIOHW, strides, pads_begin, pads_end, dilations);
              ov::Output<ov::Node> result = deconv->output(0);
              if (inputs.size() >= 3) {
                auto biasShape = ov::op::v0::Constant::create(
                    ov::element::i64, {4}, std::vector<int64_t>{1, -1, 1, 1});
                auto biasR = std::make_shared<ov::op::v1::Reshape>(inputs[2], biasShape, true)->output(0);
                result = std::make_shared<ov::op::v1::Add>(result, biasR)->output(0);
              }
              node = (isNCHW ? result : ovToChannelLast(result, false)).get_node_shared_ptr();
            }
          }
        }
      } else if (opName == "deconv3d") {
        // iArgs: [kD,kH,kW,sD,sH,sW,pD,pH,pW,dD,dH,dW,isSameMode,isNCDHW_raw,wFormat]
        if (inputs.size() >= 2) {
          const auto& cArgs = slots[s].args;
          int64_t kD = (cArgs.numIArgs > 0) ? cArgs.iArgs[0] : 0;
          int64_t kH = (cArgs.numIArgs > 1) ? cArgs.iArgs[1] : 0;
          int64_t kW = (cArgs.numIArgs > 2) ? cArgs.iArgs[2] : 0;
          const int64_t sD = (cArgs.numIArgs > 3) ? cArgs.iArgs[3] : 1;
          const int64_t sH = (cArgs.numIArgs > 4) ? cArgs.iArgs[4] : 1;
          const int64_t sW = (cArgs.numIArgs > 5) ? cArgs.iArgs[5] : 1;
          const int64_t pD = (cArgs.numIArgs > 6) ? cArgs.iArgs[6] : 0;
          const int64_t pH = (cArgs.numIArgs > 7) ? cArgs.iArgs[7] : 0;
          const int64_t pW = (cArgs.numIArgs > 8) ? cArgs.iArgs[8] : 0;
          const int64_t dD = (cArgs.numIArgs > 9) ? cArgs.iArgs[9] : 1;
          const int64_t dH = (cArgs.numIArgs > 10) ? cArgs.iArgs[10] : 1;
          const int64_t dW = (cArgs.numIArgs > 11) ? cArgs.iArgs[11] : 1;
          const bool isSameMode = (cArgs.numIArgs > 12) && cArgs.iArgs[12] != 0;
          const bool isNCDHW = (cArgs.numIArgs > 13) ? (cArgs.iArgs[13] == 0) : true;
          const int64_t wFormat = (cArgs.numIArgs > 14) ? cArgs.iArgs[14] : 0;

          // kD/kH/kW<=0 means "derive from the weight tensor", matching
          // deconv3d.cpp's raw weights->sizeAt(0/1/2) fallback exactly.
          if (ovResolveConvKernel3D(inputs[1], kD, kH, kW)) {
            auto dataNCDHW = isNCDHW ? inputs[0] : ovToChannelSecond(inputs[0], true);
            const auto& dShape = dataNCDHW.get_partial_shape();

            ov::CoordinateDiff pads_begin{pD, pH, pW}, pads_end{pD, pH, pW};
            bool padsReady = true;
            if (isSameMode) {
              std::vector<int64_t> outDims;
              if (dShape.rank().is_static() && dShape[2].is_static() && dShape[3].is_static() &&
                  dShape[4].is_static() &&
                  ovKnownOutputDims(slots, s, outputSlots, totalOutputSlots, outDims) &&
                  outDims.size() == 5) {
                const int64_t iD = dShape[2].get_length(), iH = dShape[3].get_length(),
                              iW = dShape[4].get_length();
                const int64_t oD = isNCDHW ? outDims[2] : outDims[1];
                const int64_t oH = isNCDHW ? outDims[3] : outDims[2];
                const int64_t oW = isNCDHW ? outDims[4] : outDims[3];
                ovSamePad(oD, iD, kD, sD, dD, pads_begin[0], pads_end[0]);
                ovSamePad(oH, iH, kH, sH, dH, pads_begin[1], pads_end[1]);
                ovSamePad(oW, iW, kW, sW, dW, pads_begin[2], pads_end[2]);
              } else {
                padsReady = false;
              }
            }

            if (padsReady) {
              auto weightsIODHW = ovPermuteWeights5D(inputs[1], wFormat);
              ov::Strides strides{static_cast<size_t>(sD), static_cast<size_t>(sH), static_cast<size_t>(sW)};
              ov::Strides dilations{static_cast<size_t>(dD), static_cast<size_t>(dH), static_cast<size_t>(dW)};
              auto deconv = std::make_shared<ov::op::v1::ConvolutionBackpropData>(
                  dataNCDHW, weightsIODHW, strides, pads_begin, pads_end, dilations);
              ov::Output<ov::Node> result = deconv->output(0);
              if (inputs.size() >= 3) {
                auto biasShape = ov::op::v0::Constant::create(
                    ov::element::i64, {5}, std::vector<int64_t>{1, -1, 1, 1, 1});
                auto biasR = std::make_shared<ov::op::v1::Reshape>(inputs[2], biasShape, true)->output(0);
                result = std::make_shared<ov::op::v1::Add>(result, biasR)->output(0);
              }
              node = (isNCDHW ? result : ovToChannelLast(result, true)).get_node_shared_ptr();
            }
          }
        }
      }

      // ── Causal Conv1D (depthwise causal 1D convolution with state) ──
      // Decomposes into: transpose → pad → GroupConv1D → bias → activation → transpose
      // Plus a slice for state_out. Has 2 outputs so wires tensorMap directly.
      else if (opName == "causal_conv1d") {
        // inputs[0] = x [B,L,D], inputs[1] = weight [D,K] or [K,D]
        // optional inputs[2] = bias [D] or state_in [B,D,K-1]
        // optional inputs[3] = state_in [B,D,K-1]
        if (inputs.size() >= 2) {
          int activation = (slots[s].args.numIArgs > 0) ? static_cast<int>(slots[s].args.iArgs[0]) : 0;
          int wFormat = (slots[s].args.numIArgs > 1) ? static_cast<int>(slots[s].args.iArgs[1]) : 0;

          auto x_input = inputs[0];  // [B,L,D]
          auto w_input = inputs[1];  // [D,K] or [K,D]
          auto dtype = x_input.get_element_type();

          // Harmonize weight type to match input
          if (w_input.get_element_type() != dtype) {
            w_input = std::make_shared<ov::op::v0::Convert>(w_input, dtype)->output(0);
          }

          // Transpose x from [B,L,D] → [B,D,L] for GroupConv
          auto perm_blk = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{3},
              std::vector<int64_t>{0, 2, 1});
          auto x_bdl = std::make_shared<ov::op::v1::Transpose>(x_input, perm_blk)->output(0);

          // Get K from weight shape. For wFormat=0: weight is [D,K], K is dim 1.
          // For wFormat=1: weight is [K,D], K is dim 0.
          // We need weight in [D,K] order for the reshape below.
          auto w_dk = w_input;
          if (wFormat == 1) {
            // Transpose [K,D] → [D,K]
            auto w_perm = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2},
                std::vector<int64_t>{1, 0});
            w_dk = std::make_shared<ov::op::v1::Transpose>(w_input, w_perm)->output(0);
          }

          // Reshape weight [D,K] → [D,1,1,K] for OV GroupConvolution
          // GroupConv expects: [GROUPS, C_OUT/GROUPS, C_IN/GROUPS, K] = [D, 1, 1, K]
          auto w_shape = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{4},
              std::vector<int64_t>{0, 1, 1, 0});
          // Use ShapeOf + Gather to get D and K dynamically
          auto w_shape_node = std::make_shared<ov::op::v3::ShapeOf>(w_dk);
          auto idx_0 = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{0});
          auto idx_1 = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1});
          auto axis_0 = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0});
          auto D_val = std::make_shared<ov::op::v8::Gather>(w_shape_node, idx_0, axis_0)->output(0);
          auto K_val = std::make_shared<ov::op::v8::Gather>(w_shape_node, idx_1, axis_0)->output(0);
          auto one = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1});
          auto target_shape = std::make_shared<ov::op::v0::Concat>(
              ov::OutputVector{D_val, one, one, K_val}, 0)->output(0);
          auto w_grouped = std::make_shared<ov::op::v1::Reshape>(w_dk, target_shape, true)->output(0);

          // Pad x_bdl [B,D,L] with K-1 zeros on the left (causal padding)
          // Pad format: pads_begin [0,0,K-1], pads_end [0,0,0]
          auto zero_i = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{0});
          auto km1 = std::make_shared<ov::op::v1::Subtract>(K_val, one)->output(0);
          auto pads_begin = std::make_shared<ov::op::v0::Concat>(
              ov::OutputVector{zero_i, zero_i, km1}, 0)->output(0);
          auto pads_end = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{3},
              std::vector<int64_t>{0, 0, 0});
          auto pad_val = std::make_shared<ov::op::v0::Constant>(dtype, ov::Shape{}, std::vector<float>{0.0f});

          // Resolve the backend-neutral op contract first, then lower the
          // resulting semantic roles into OpenVINO nodes. NNAPI and future graph
          // backends can reuse the same resolver without sharing OV tensor types.
          sd::ops::helpers::CausalConv1dInputRoles inputRoles;
          std::string resolutionFailure;
          const bool inputsResolved = sd::ops::helpers::resolveCausalConv1dInputRoles(
              static_cast<int>(inputs.size()),
              [&](int inputIndex) {
                const auto rank = inputs[inputIndex].get_partial_shape().rank();
                return rank.is_static() ? static_cast<int>(rank.get_length()) : -1;
              },
              inputRoles, &resolutionFailure);
          if (!inputsResolved) {
            throw std::runtime_error("OpenVINO causal_conv1d contract is not resolvable: " +
                                     resolutionFailure);
          }

          const bool hasBias = inputRoles.bias >= 0;
          const bool hasStateIn = inputRoles.stateIn >= 0;
          const bool hasActualLen = inputRoles.actualLen >= 0;
          ov::Output<ov::Node> biasNode;
          ov::Output<ov::Node> stateInNode;
          ov::Output<ov::Node> actualLenNode;
          if (hasBias) biasNode = inputs[inputRoles.bias];
          if (hasStateIn) stateInNode = inputs[inputRoles.stateIn];
          if (hasActualLen) actualLenNode = inputs[inputRoles.actualLen];

          ov::Output<ov::Node> x_padded;
          if (hasStateIn) {
            // Concat state_in [B,D,K-1] with x_bdl [B,D,L] along axis 2
            if (stateInNode.get_element_type() != dtype) {
              stateInNode = std::make_shared<ov::op::v0::Convert>(stateInNode, dtype)->output(0);
            }
            x_padded = std::make_shared<ov::op::v0::Concat>(
                ov::OutputVector{stateInNode, x_bdl}, 2)->output(0);
          } else {
            x_padded = std::make_shared<ov::op::v12::Pad>(
                x_bdl, pads_begin, pads_end, pad_val, ov::op::PadMode::CONSTANT)->output(0);
          }

          // GroupConvolution: groups=D, 1D conv along last dim
          // Input: [B,D,L+K-1], Weights: [D,1,1,K]
          // Output: [B,D,L]
          ov::Strides conv_strides{1};
          ov::CoordinateDiff conv_pads_begin{0};
          ov::CoordinateDiff conv_pads_end{0};
          ov::Strides conv_dilations{1};
          auto conv = std::make_shared<ov::op::v1::GroupConvolution>(
              x_padded, w_grouped, conv_strides, conv_pads_begin, conv_pads_end, conv_dilations);
          ov::Output<ov::Node> convOut = conv->output(0);  // [B,D,L]

          if (hasBias) {
            if (biasNode.get_element_type() != dtype) {
              biasNode = std::make_shared<ov::op::v0::Convert>(biasNode, dtype)->output(0);
            }
            // Reshape bias [D] → [1,D,1] for broadcasting with [B,D,L]
            auto bias_shape = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{3},
                std::vector<int64_t>{1, -1, 1});
            auto bias_reshaped = std::make_shared<ov::op::v1::Reshape>(biasNode, bias_shape, false)->output(0);
            convOut = std::make_shared<ov::op::v1::Add>(convOut, bias_reshaped)->output(0);
          }

          // Optional SiLU activation (activation == 1): y = x * sd_sigmoid(x) (clamped exp)
          if (activation == 1) {
            convOut = ovSdSilu(convOut);
          }

          // Transpose convOut [B,D,L] → [B,L,D] for output 0
          auto output0 = std::make_shared<ov::op::v1::Transpose>(convOut, perm_blk)->output(0);

          // State output: last K-1 timesteps of the PADDED sequence → [B,D,K-1]
          // x_padded is [B,D,L+K-1] (concat(stateIn,x) or zero-padded x).
          // The native kernel builds state_out by reaching back into stateIn
          // when L < K. Slicing from x_padded (not x_bdl) replicates this:
          //   decode L=1, K=4: x_padded=[stateIn[0..2], x[0]], last 3 = [stateIn[1], stateIn[2], x[0]]
          //   prefill L=7, K=4: x_padded=[pad/state, x[0..6]], last 3 = [x[4], x[5], x[6]]
          auto xp_shape_node = std::make_shared<ov::op::v3::ShapeOf>(x_padded);
          auto P_val = std::make_shared<ov::op::v8::Gather>(xp_shape_node,
              std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{2}),
              axis_0)->output(0);

          ov::Output<ov::Node> start_state;
          if (hasActualLen) {
            // Native causal_conv1d clamps actualLen to [0,L] and uses it only
            // to choose the state_out window. x_padded starts with K-1 history
            // values, so [actualLen, actualLen + K-1) is exactly the final
            // history after consuming actualLen real input timesteps.
            if (actualLenNode.get_element_type() != ov::element::i64) {
              actualLenNode =
                  std::make_shared<ov::op::v0::Convert>(actualLenNode, ov::element::i64)->output(0);
            }
            auto scalar_as_vector_shape = std::make_shared<ov::op::v0::Constant>(
                ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1});
            auto actual_len_vector = std::make_shared<ov::op::v1::Reshape>(
                actualLenNode, scalar_as_vector_shape, false)->output(0);
            auto x_shape_node = std::make_shared<ov::op::v3::ShapeOf>(x_bdl);
            auto L_val = std::make_shared<ov::op::v8::Gather>(x_shape_node,
                std::make_shared<ov::op::v0::Constant>(
                    ov::element::i64, ov::Shape{1}, std::vector<int64_t>{2}),
                axis_0)->output(0);
            auto non_negative_len =
                std::make_shared<ov::op::v1::Maximum>(actual_len_vector, zero_i)->output(0);
            start_state =
                std::make_shared<ov::op::v1::Minimum>(non_negative_len, L_val)->output(0);
          } else {
            start_state = std::make_shared<ov::op::v1::Subtract>(P_val, km1)->output(0);
          }
          auto end_state = std::make_shared<ov::op::v1::Add>(start_state, km1)->output(0);

          // Pad start/stop/step to rank-3 [0,0,start] / [0,0,end] / [1,1,1]
          auto ss_begin = std::make_shared<ov::op::v0::Concat>(
              ov::OutputVector{zero_i, zero_i, start_state}, 0)->output(0);
          auto ss_end = std::make_shared<ov::op::v0::Concat>(
              ov::OutputVector{zero_i, zero_i, end_state}, 0)->output(0);
          auto ss_step = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{3},
              std::vector<int64_t>{1, 1, 1});
          // begin_mask/end_mask: mask dims 0,1 (batch, channel) so they pass through fully
          std::vector<int64_t> mask_01 = {1, 1, 0};
          auto output1 = std::make_shared<ov::op::v1::StridedSlice>(
              x_padded, ss_begin, ss_end, ss_step, mask_01, mask_01)->output(0);

          // Wire both outputs into tensorMap directly
          if (slots[s].wiring.numOutputs >= 1) {
            tensorMap[slots[s].wiring.outputSlotIndices[0]] = output0;
          }
          if (slots[s].wiring.numOutputs >= 2) {
            tensorMap[slots[s].wiring.outputSlotIndices[1]] = output1;
          }

          DSP_DIAG(COMPILE, "OpenVINO: causal_conv1d slot %d: activation=%d wFormat=%d hasBias=%d hasState=%d "
                   "hasActualLen=%d x_input=%s w_dk=%s x_bdl=%s convOut=%s output0=%s output1=%s",
                   s, activation, wFormat, hasBias, hasStateIn, hasActualLen,
                   x_input.get_partial_shape().to_string().c_str(),
                   w_dk.get_partial_shape().to_string().c_str(),
                   x_bdl.get_partial_shape().to_string().c_str(),
                   convOut.get_partial_shape().to_string().c_str(),
                   output0.get_partial_shape().to_string().c_str(),
                   output1.get_partial_shape().to_string().c_str());
          continue;  // skip standard wiring — already done
        }
      }

      // ── ROPE / Attention / SSM: already filtered by isNativeDeferredOp above ──
      // (These branches are unreachable but kept as defensive guards)

      if (!node) {
        DSP_DIAG(COMPILE, "OpenVINO: failed to create node for '%s' at slot %d",
                 opName.c_str(), s);
        continue;
      }

      // Wire outputs
      for (int o = 0; o < slots[s].wiring.numOutputs; o++) {
        int outIdx = slots[s].wiring.outputSlotIndices[o];
        int nodeOutputIdx = std::min(o, static_cast<int>(node->get_output_size()) - 1);
        tensorMap[outIdx] = node->output(nodeOutputIdx);
      }
    }
  }

  // Materialize only values that cross this island boundary, are requested
  // graph outputs, or are terminal. Keeping island-internal values in OpenVINO
  // avoids writes into view/constant storage and reduces result binding overhead.
  const auto externallyConsumed = computeExternallyVisibleOutputSlots(
      slots, startSlot, endSlot, totalSlots,
      requestedOutputSlotIndices, numRequestedOutputs);
  std::unordered_set<int> emittedOutputs;

  // Create Results in producer order. Deterministic ordering is required because
  // topology-equivalent islands share CompiledModels across transformer layers.
  // If the graph's compute type diverged from the expected output type (e.g. an
  // f32 computation feeding an i32 output), insert a Convert node before the
  // Result. This is a graph-level cast — OpenVINO fuses it into the last kernel
  // so there's no runtime temporary buffer.
  for (int s = startSlot; s <= endSlot; ++s) {
    for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
      const int outIdx = slots[s].wiring.outputSlotIndices[o];
      if (externallyConsumed.count(outIdx) == 0 ||
          !emittedOutputs.insert(outIdx).second) {
        continue;
      }
      auto it = tensorMap.find(outIdx);
      if (it == tensorMap.end()) {
        // An externally visible output has no producer node in this island
        // -- e.g. a conv/deconv lowering above left `node` unset because a
        // kernel size or SAME-pad extent couldn't be resolved. Silently
        // skipping this Result would compile a "successful" island missing
        // one of its outputs; decline the whole island instead so the
        // caller runs it natively.
        DSP_DIAG(COMPILE,
                 "OpenVINO: externally visible output slot %d has no producer "
                 "node in this island -- declining island",
                 outIdx);
        return result;
      }

      auto graphOutput = it->second;
      auto graphType = graphOutput.get_element_type();

      // Determine expected output type from the NDArray that warmup populated
      NDArray* outArr = (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots)
                        ? outputSlots[outIdx] : nullptr;
      if (outArr != nullptr && !isOpenVinoDenseC(outArr)) {
        DSP_DIAG(COMPILE,
                 "OpenVINO: boundary output slot %d has unsupported non-dense-C layout",
                 outIdx);
        return result;
      }
      // Without a bound array the cached inferred shape carries the eager
      // dtype; runIsland binds the array only when the two types agree.
      DataType eagerOutputType = DataType::UNKNOWN;
      if (!resolveSlotOutputDataType(slots, s, o, outputSlots, totalOutputSlots,
                                     eagerOutputType)) {
        DSP_DIAG(COMPILE, "OpenVINO: boundary output slot %d has no known dtype",
                 outIdx);
        return result;
      }
      auto expectedType = mapDataType(eagerOutputType);
      if (isOvNarrowFloatType(eagerOutputType)) {
        // Only a narrow matmul anchor has a narrow output; its f32 product
        // stays f32 here and runIsland rounds it into the array.
        if (!isOvDenseMatMulOp(slots[s].ident.opName) ||
            graphType != ov::element::f32) {
          DSP_DIAG(COMPILE,
                   "OpenVINO: output slot %d of '%s' has narrow dtype %s from graph type %s",
                   outIdx, slots[s].ident.opName.c_str(),
                   expectedType.get_type_name().c_str(),
                   graphType.get_type_name().c_str());
          return result;
        }
      } else if (graphType != expectedType) {
        DSP_DIAG(COMPILE, "OpenVINO: output slot %d type mismatch: graph=%s expected=%s, inserting Convert",
                 outIdx, graphType.get_type_name().c_str(), expectedType.get_type_name().c_str());
        graphOutput = std::make_shared<ov::op::v0::Convert>(graphOutput, expectedType)->output(0);
      }

      results.push_back(std::make_shared<ov::op::v0::Result>(graphOutput));
      outputSourceMap.push_back(outIdx);
    }
  }

  if (params.empty() || results.empty()) {
    DSP_DIAG(COMPILE, "OpenVINO: empty model (params=%zu, results=%zu)",
             params.size(), results.size());
    return result;
  }

  // Build the model — check topology cache first to share CompiledModels
  // across segments with identical op structure (e.g. transformer layers).
  try {
    uint64_t topoHash = computeIslandTopologyHash(
        slots, startSlot, endSlot, externalInputs, numExternalInputs,
        outputSlots, totalOutputSlots, inputSourceMap, outputSourceMap);

    std::shared_ptr<ov::CompiledModel> sharedCompiled;
    {
      std::lock_guard<std::mutex> lock(modelCacheMtx_);
      auto it = modelCache_.find(topoHash);
      if (it != modelCache_.end()) {
        sharedCompiled = it->second;
        DSP_DIAG(COMPILE, "OpenVINO: island [%d-%d] topology HIT (hash=0x%llx) — reusing compiled model",
                 startSlot, endSlot, (unsigned long long)topoHash);
      }
    }

    if (!sharedCompiled) {
      auto model = std::make_shared<ov::Model>(results, params, "dsp_segment");
      auto compiledModel = core_.compile_model(model, "CPU");
      sharedCompiled = std::make_shared<ov::CompiledModel>(compiledModel);
      {
        std::lock_guard<std::mutex> lock(modelCacheMtx_);
        modelCache_[topoHash] = sharedCompiled;
      }
      DSP_DIAG(COMPILE, "OpenVINO: compiled island [%d-%d] with %zu params, %zu results (hash=0x%llx)",
               startSlot, endSlot, params.size(), results.size(), (unsigned long long)topoHash);
    }

    result.compiled = sharedCompiled;
    result.request = std::make_shared<ov::InferRequest>(result.compiled->create_infer_request());
    result.inputSlotMap = inputSourceMap;
    result.inputIsImmutable = inputIsImmutable;
    result.outputSlotMap = outputSourceMap;
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
    // OpenVINO exceptions often have multiline messages with nested cause.
    // Log full message to stderr for visibility.
    fprintf(stderr, "OpenVINO compile_model FAILED island[%d-%d]: %s\n", startSlot, endSlot, e.what());
    fflush(stderr);
    DSP_DIAG(COMPILE, "OpenVINO: compile_model FAILED island[%d-%d] (%zu params, %zu results)",
             startSlot, endSlot, params.size(), results.size());
    // Leave result.compiled / result.request null — caller checks for null to detect failure
  }

  return result;
}

// ─── compileSegment ─────────────────────────────────────────────────────────

bool OpenVinoGraphBackend::compileSegment(
    GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    LongType shapeKey,
    int totalSlots,
    int* requestedOutputSlotIndices,
    int numRequestedOutputs) {

  if (seg.compiledGraphBackendArtifactOwner == this &&
      seg.compiledGraphBackendArtifactShapeKey == shapeKey &&
      seg.compiledGraphBackendArtifact) {
    auto existing = std::static_pointer_cast<CompiledSegment>(
        seg.compiledGraphBackendArtifact);
    std::lock_guard<std::mutex> registryLock(cacheMtx_);
    std::lock_guard<std::mutex> executionLock(*existing->executionMtx);
    if (existing->valid) {
      lastCompilationAudit_ = existing->compilationAudit;
      DSP_DIAG(JIT,
               "OpenVinoGraphBackend::compileSegment [%d-%d]: segment artifact HIT "
               "(shapeKey=0x%llx)",
               seg.def.startSlot, seg.def.endSlot, (long long)shapeKey);
      return true;
    }
  }

  DSP_DIAG(COMPILE, "OpenVinoGraphBackend::compileSegment [%d-%d]: cache MISS, building islands (shapeKey=0x%llx)",
           seg.def.startSlot, seg.def.endSlot, (long long)shapeKey);

  auto compiled = std::make_shared<CompiledSegment>();
  compiled->shapeKey = shapeKey;

  const int segStart = seg.def.startSlot;
  const int segEnd   = seg.def.endSlot;

  // Scan the segment and identify contiguous OV-compilable ranges vs native ranges.
  // A slot is "native" if it's in the deferred set; otherwise it's OV-compilable.
  // Framework elementwise fusion remains atomic: a native fused tail skips because
  // its head executes the complete chain.  If any member is deferred, assign the
  // complete chain to the native range rather than leaving a stale tail output.
  std::vector<bool> nativeSlot(
      static_cast<size_t>(segEnd - segStart + 1), false);
  for (int slotIndex = segStart; slotIndex <= segEnd; ++slotIndex) {
    nativeSlot[static_cast<size_t>(slotIndex - segStart)] =
        isNativeDeferredOp(slots[slotIndex].ident.opName);
  }
  // Slots whose storage or computation dtype OpenVINO CPU does not compute
  // exactly run natively (see the numeric contract at the top of this file).
  // A narrow matmul anchor stays in OpenVINO under the MatMul contract.
  const auto producers = mapOutputProducers(slots, segEnd);
  std::vector<std::string> precisionReason(
      static_cast<size_t>(segEnd - segStart + 1));
  std::vector<bool> narrowMatMulAnchor(
      static_cast<size_t>(segEnd - segStart + 1), false);
  for (int slotIndex = segStart; slotIndex <= segEnd; ++slotIndex) {
    const size_t local = static_cast<size_t>(slotIndex - segStart);
    if (nativeSlot[local]) continue;
    bool narrowAnchor = false;
    std::string reason = ovMatMulNativeReason(
        slots, slotIndex, producers, externalInputs, numExternalInputs,
        outputSlots, totalOutputSlots, narrowAnchor);
    if (reason.empty() && !narrowAnchor) {
      reason = ovPrecisionNativeReason(
          slots, slotIndex, producers, externalInputs, numExternalInputs,
          outputSlots, totalOutputSlots);
    }
    if (reason.empty()) {
      reason = ovOpContractNativeReason(slots, slotIndex);
    }
    if (reason.empty()) {
      narrowMatMulAnchor[local] = narrowAnchor;
      continue;
    }
    DSP_DIAG(COMPILE, "OpenVINO: slot %d '%s' runs natively: %s", slotIndex,
             slots[slotIndex].ident.opName.c_str(), reason.c_str());
    nativeSlot[local] = true;
    precisionReason[local] = "precision: " + reason;
  }
  for (int slotIndex = segStart; slotIndex <= segEnd; ++slotIndex) {
    const FusedChain& chain = slots[slotIndex].fusedChain;
    if (!chain.isFusedChainHead || chain.fusedChainLength < 2) continue;

    bool chainDeferred = false;
    for (int chainIndex = 0; chainIndex < chain.fusedChainLength; ++chainIndex) {
      const int chainSlot = chain.fusedChainSlots[chainIndex];
      if (chainSlot < segStart || chainSlot > segEnd) {
        DSP_DIAG(COMPILE,
                 "OpenVINO: fused chain head=%d crosses segment [%d-%d] "
                 "at slot=%d; rejecting partial-chain lowering",
                 slotIndex, segStart, segEnd, chainSlot);
        return false;
      }
      chainDeferred = chainDeferred ||
          nativeSlot[static_cast<size_t>(chainSlot - segStart)];
    }
    if (!chainDeferred) continue;

    DSP_DIAG(COMPILE,
             "OpenVINO: fused chain head=%d length=%d contains a deferred "
             "operation; assigning the complete chain to native execution",
             slotIndex, chain.fusedChainLength);
    for (int chainIndex = 0; chainIndex < chain.fusedChainLength; ++chainIndex) {
      const int chainSlot = chain.fusedChainSlots[chainIndex];
      nativeSlot[static_cast<size_t>(chainSlot - segStart)] = true;
    }
  }

  int s = segStart;
  while (s <= segEnd) {
    if (nativeSlot[static_cast<size_t>(s - segStart)]) {
      // Start a native range — extend until a non-deferred op
      int nativeStart = s;
      while (s <= segEnd &&
             nativeSlot[static_cast<size_t>(s - segStart)]) {
        // Build audit entry for native slot
        CompilationAuditEntry audit;
        audit.slotIndex = s;
        audit.opName = slots[s].ident.opName;
        audit.wasCompiled = false;
        audit.isNativeHandled = true;
        const std::string& precision =
            precisionReason[static_cast<size_t>(s - segStart)];
        audit.reason = isNativeDeferredOp(slots[s].ident.opName)
                           ? "native-deferred op"
                           : !precision.empty()
                                 ? precision
                                 : "fused chain assigned atomically to native execution";
        compiled->compilationAudit.push_back(audit);
        s++;
      }
      int nativeEnd = s - 1;
      int nativeIdx = static_cast<int>(compiled->nativeRanges.size());
      compiled->nativeRanges.push_back({nativeStart, nativeEnd});
      compiled->executionSchedule.push_back({true, nativeIdx});
      DSP_DIAG(COMPILE, "OpenVINO: native range [%d-%d]", nativeStart, nativeEnd);
    } else {
      // Start an OV island — extend until a native range. A narrow matmul
      // anchor ends it: its f32 product is rounded only by runIsland's store.
      int islandStart = s;
      while (s <= segEnd &&
             !nativeSlot[static_cast<size_t>(s - segStart)]) {
        const bool endsIsland = narrowMatMulAnchor[static_cast<size_t>(s - segStart)];
        s++;
        if (endsIsland) break;
      }
      int islandEnd = s - 1;

      OvIsland island;
      try {
        island = buildIsland(slots, islandStart, islandEnd,
                             externalInputs, numExternalInputs,
                             outputSlots, totalOutputSlots,
                             totalSlots, requestedOutputSlotIndices,
                             numRequestedOutputs);
      } catch (const std::exception& e) {
        safeSetErrorContext(1, e.what());
        DSP_DIAG(COMPILE, "OpenVINO: buildIsland[%d-%d] exception: %s",
                 islandStart, islandEnd, e.what());
        return false;
      } catch (...) {
        safeSetErrorContext(1, "OpenVinoGraphBackend: failed to build compilation island");
        DSP_DIAG(COMPILE, "OpenVINO: buildIsland[%d-%d] unknown exception",
                 islandStart, islandEnd);
        return false;
      }

      bool islandOk = (island.compiled != nullptr && island.request != nullptr);

      // Build audit entries for slots in this island
      for (int sl = islandStart; sl <= islandEnd; sl++) {
        CompilationAuditEntry audit;
        audit.slotIndex = sl;
        audit.opName = slots[sl].ident.opName;
        audit.wasCompiled = islandOk;
        if (!islandOk) audit.reason = "island compilation failed";
        compiled->compilationAudit.push_back(audit);
      }

      if (!islandOk) {
        DSP_DIAG(COMPILE, "OpenVINO: island [%d-%d] failed to compile", islandStart, islandEnd);
        return false;
      }

      int islandIdx = static_cast<int>(compiled->ovIslands.size());
      compiled->ovIslands.push_back(std::move(island));
      compiled->executionSchedule.push_back({false, islandIdx});
      DSP_DIAG(COMPILE, "OpenVINO: OV island [%d-%d] compiled (island %d)",
               islandStart, islandEnd, islandIdx);
    }
  }

  // Segment is valid if at least one OV island compiled successfully
  compiled->valid = !compiled->ovIslands.empty();

  {
    std::lock_guard<std::mutex> registryLock(cacheMtx_);
    lastCompilationAudit_ = compiled->compilationAudit;
  }

  if (!compiled->valid) {
    DSP_DIAG(COMPILE, "OpenVinoGraphBackend::compileSegment [%d-%d]: no OV islands compiled",
             segStart, segEnd);
    return false;
  }

  DSP_DIAG(COMPILE, "OpenVinoGraphBackend::compileSegment [%d-%d]: SUCCESS islands=%d nativeRanges=%d",
           segStart, segEnd, (int)compiled->ovIslands.size(),
           (int)compiled->nativeRanges.size());

  {
    std::lock_guard<std::mutex> registryLock(cacheMtx_);
    compiledArtifacts_.erase(
        std::remove_if(compiledArtifacts_.begin(), compiledArtifacts_.end(),
                       [](const std::weak_ptr<CompiledSegment>& artifact) {
                         return artifact.expired();
                       }),
        compiledArtifacts_.end());
    compiledArtifacts_.push_back(compiled);
  }
  seg.compilationAudit = compiled->compilationAudit;
  seg.setCompiledGraphBackendArtifact(this, shapeKey, compiled);

  seg.def.shapeKeyState.markCompiled(shapeKey);
  return true;
}

// ─── executeSegment ─────────────────────────────────────────────────────────

Status OpenVinoGraphBackend::executeSegment(
    GraphSegment& seg, NativeSlot* slots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    void* stream) {

  if (seg.compiledGraphBackendArtifactOwner != this ||
      !seg.compiledGraphBackendArtifact) {
    DSP_DIAG(EXECUTE, "OpenVINO: seg[%d-%d] has no owned compiled artifact",
             seg.def.startSlot, seg.def.endSlot);
    return Status::BAD_GRAPH;
  }
  auto compiledHandle = std::static_pointer_cast<CompiledSegment>(
      seg.compiledGraphBackendArtifact);
  std::lock_guard<std::mutex> executionLock(*compiledHandle->executionMtx);
  if (!compiledHandle->valid ||
      compiledHandle->shapeKey != seg.def.shapeKeyState.compiledShapeKey ||
      seg.compiledGraphBackendArtifactShapeKey != compiledHandle->shapeKey) {
    DSP_DIAG(EXECUTE, "OpenVINO: seg[%d-%d] has stale compiled artifact",
             seg.def.startSlot, seg.def.endSlot);
    return Status::BAD_GRAPH;
  }

  auto& compiled = *compiledHandle;
  auto fail = [&](const std::string& reason) {
    const std::string message =
        reason + " [OpenVINO segment " +
        std::to_string(seg.def.startSlot) + "-" +
        std::to_string(seg.def.endSlot) +
        ", status=KERNEL_FAILURE (50)]";
    safeSetErrorContext(static_cast<int>(Status::KERNEL_FAILURE), message.c_str());
    return Status::KERNEL_FAILURE;
  };

  // Lambda to execute a single OV island — captures mapDataType via class scope
  auto runIsland = [&](OvIsland& island) -> Status {
    auto ovDtype = [](DataType dt) { return mapDataType(dt); };
    auto& request = *island.request;
    auto& compiledModel = *island.compiled;

    // Initialize caches on first execution
    if (!island.promotionInitialized) {
      island.cachedPromotedInputs.resize(island.inputSlotMap.size());
      island.promotionInitialized = true;
    }
    if (!island.steadyStateCachesInitialized) {
      island.cachedInputShapes.resize(island.inputSlotMap.size());
      island.cachedOutputShapes.resize(island.outputSlotMap.size());
      island.cachedNarrowedOutputs.resize(island.outputSlotMap.size());
      island.steadyStateCachesInitialized = true;
    }

    // Set input tensors (zero-copy from NDArray host buffers)
    for (size_t i = 0; i < island.inputSlotMap.size(); i++) {
      int srcIdx = island.inputSlotMap[i];
      NDArray* arr = nullptr;
      if (srcIdx < 0) {
        int extIdx = -(srcIdx + 1);
        if (extIdx < numExternalInputs) arr = externalInputs[extIdx];
      } else {
        if (srcIdx < totalOutputSlots) arr = outputSlots[srcIdx];
      }
      if (!arr) {
        DSP_DIAG(EXECUTE, "OpenVINO: missing input array for source %d", srcIdx);
        return Status::BAD_INPUT;
      }
      auto modelInputType = compiledModel.input(static_cast<int>(i)).get_element_type();
      auto arrType = ovDtype(arr->dataType());
      // The only representation change an island input admits is the exact
      // f16→f32 parameter promotion chosen by buildIsland.
      const bool promotedInput =
          arrType == ov::element::f16 && modelInputType == ov::element::f32;
      if (modelInputType != arrType && !promotedInput) {
        return fail("OpenVINO input dtype differs from the compiled model: source=" +
                    std::to_string(srcIdx) + ", model=" +
                    modelInputType.get_type_name() + ", array=" +
                    arrType.get_type_name());
      }
      if (arr->buffer() == nullptr) {
        if (arr->isEmpty() || arr->lengthOf() == 0) {
          // Empty array — provide a dummy non-null pointer for OV
          static int8_t dummyBuf[8] = {0};
          auto& shape = island.cachedInputShapes[i];
          int rank = arr->rankOf();
          shape.resize(rank);
          for (int d = 0; d < rank; d++) shape[d] = static_cast<size_t>(arr->sizeAt(d));
          request.set_input_tensor(static_cast<int>(i),
              ov::Tensor(modelInputType, shape, dummyBuf));
          continue;
        }
        DSP_DIAG(EXECUTE, "OpenVINO: input array for source %d has NULL buffer (len=%lld)",
                 srcIdx, (long long)arr->lengthOf());
        return fail("OpenVINO input has a null host buffer: source=" +
                    std::to_string(srcIdx) + ", length=" +
                    std::to_string(arr->lengthOf()));
      }
      auto& shape = island.cachedInputShapes[i];
      int rank = arr->rankOf();
      shape.resize(rank);
      for (int d = 0; d < rank; d++) shape[d] = static_cast<size_t>(arr->sizeAt(d));

      if (promotedInput) {
        // Model expects f32, NDArray holds f16. Use the cached promoted
        // tensor to avoid per-infer() malloc.
        auto& cached = island.cachedPromotedInputs[i];
        size_t numElems = 1;
        for (auto d : shape) numElems *= d;

        // Skip conversion only for immutable SOURCE_CONSTANT externals.
        // Internal output slots (srcIdx >= 0) change every step — their buffer
        // pointer stays the same but data is rewritten by upstream ops. Mutable
        // placeholders and SOURCE_VARIABLE externals can also change in place
        // without changing their address, so they must be converted every call.
        bool isConstantInput = i < island.inputIsImmutable.size() &&
                               island.inputIsImmutable[i];
        if (isConstantInput && cached.lastSourceBuffer == arr->buffer() &&
            cached.tensor && cached.tensor.get_shape() == shape) {
          request.set_input_tensor(static_cast<int>(i), cached.tensor);
        } else {
          // Allocate or reuse the promoted tensor. A dynamic parameter can
          // change shape at a constant element count, so compare shapes.
          if (!cached.tensor || cached.tensor.get_shape() != shape) {
            cached.tensor = ov::Tensor(modelInputType, shape);
          }
          auto* src = static_cast<const ov::float16*>(arr->buffer());
          auto* dst = cached.tensor.data<float>();
#if defined(__F16C__) || defined(__AVX2__)
          size_t e = 0;
          for (; e + 8 <= numElems; e += 8) {
            __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + e));
            __m256 f8 = _mm256_cvtph_ps(h8);
            _mm256_storeu_ps(dst + e, f8);
          }
          for (; e < numElems; e++) dst[e] = static_cast<float>(src[e]);
#else
          for (size_t e = 0; e < numElems; e++) dst[e] = static_cast<float>(src[e]);
#endif
          cached.lastSourceBuffer = arr->buffer();
          request.set_input_tensor(static_cast<int>(i), cached.tensor);
        }
      } else {
        request.set_input_tensor(static_cast<int>(i),
            ov::Tensor(arrType, shape, arr->buffer()));
      }
    }

    // Set output tensors: zero-copy — wrap the NDArray host buffer directly in
    // an OV tensor. buildIsland converts every Result to its array's dtype,
    // except a narrow matmul anchor's f32 result: that is staged in an f32
    // tensor and rounded into its HALF/BFLOAT16 array after infer().
    //
    // Shape selection: use the model output shape when it fits in the NDArray buffer
    // (handles rank differences like [4,1] vs [4]). If the model shape requires MORE
    // elements than the NDArray buffer holds, fall back to the NDArray's own shape
    // to prevent buffer overruns (can happen during frozen execution when the NDArray
    // was allocated for a different shape than the compiled model expects).
    for (size_t i = 0; i < island.outputSlotMap.size(); i++) {
      int outIdx = island.outputSlotMap[i];
      if (outIdx < 0 || outIdx >= totalOutputSlots || !outputSlots[outIdx]) {
        DSP_DIAG(EXECUTE, "OpenVINO: missing output slot %d", outIdx);
        return Status::BAD_OUTPUT;
      }
      NDArray* arr = outputSlots[outIdx];
      // A genuinely empty output legitimately has no host buffer: e.g. a zero-extent
      // dimension that is NOT among a reduction's excluded/reduced axes passes straight
      // through (ShapeUtils::evalReduceShapeInfoEmpty keeps it 0), so the result can
      // still have a 0 in its shape even though every REDUCED axis always collapses to 1
      // under keepDims (reducing a zero-extent axis still writes the op's identity value
      // into the surviving slot -- it is never itself preserved as 0). That is not a
      // missing/failed output; there is simply nothing to copy. Only a non-empty output
      // with a null buffer is a real error.
      const bool outputIsEmpty = arr->isEmpty() || arr->lengthOf() == 0;
      if (arr->buffer() == nullptr && !outputIsEmpty) {
        DSP_DIAG(EXECUTE, "OpenVINO: output slot %d has NULL buffer", outIdx);
        return fail("OpenVINO output has a null host buffer: slot=" +
                    std::to_string(outIdx));
      }

      auto modelOutType = compiledModel.output(static_cast<int>(i)).get_element_type();
      auto arrType = ovDtype(arr->dataType());
      const bool narrowedOutput = modelOutType == ov::element::f32 &&
                                  isOvNarrowFloatType(arr->dataType());
      if (modelOutType != arrType && !narrowedOutput) {
        return fail("OpenVINO output dtype differs from the compiled model: slot=" +
                    std::to_string(outIdx) + ", model=" +
                    modelOutType.get_type_name() + ", array=" +
                    arrType.get_type_name());
      }

      auto& shape = island.cachedOutputShapes[i];
      auto modelOutputShape = compiledModel.output(static_cast<int>(i)).get_partial_shape();
      if (modelOutputShape.is_static()) {
        auto modelShape = modelOutputShape.get_shape();
        // Compute total elements the model shape requires
        size_t modelElements = 1;
        for (auto d : modelShape) modelElements *= d;
        size_t arrElements = static_cast<size_t>(arr->lengthOf());
        // Also check against actual buffer capacity for views
        size_t bufBytes = arr->getDataBuffer()->getLenInBytes();
        size_t elemSize = DataTypeUtils::sizeOf(arr->dataType());
        size_t arrOffset = static_cast<size_t>(arr->offset());
        size_t bufCapacityElements = elemSize > 0 ? (bufBytes / elemSize) - arrOffset : 0;
        if (modelElements <= arrElements && modelElements <= bufCapacityElements) {
          shape = modelShape;
        } else {
          // Model shape exceeds buffer — use NDArray shape to prevent overrun
          DSP_DIAG(EXECUTE, "OpenVINO: output slot %d model shape exceeds buffer "
                   "(modelElems=%zu arrElems=%zu bufCapElems=%zu) — using NDArray shape",
                   outIdx, modelElements, arrElements, bufCapacityElements);
          int rank = arr->rankOf();
          shape.resize(rank);
          for (int d = 0; d < rank; d++) shape[d] = static_cast<size_t>(arr->sizeAt(d));
        }
      } else {
        int rank = arr->rankOf();
        shape.resize(rank);
        for (int d = 0; d < rank; d++) shape[d] = static_cast<size_t>(arr->sizeAt(d));
      }

      try {
        if (narrowedOutput) {
          auto& staged = island.cachedNarrowedOutputs[i];
          if (!staged || staged.get_shape() != shape) {
            staged = ov::Tensor(ov::element::f32, shape);
          }
          request.set_output_tensor(static_cast<int>(i), staged);
        } else {
          void* outBuf = arr->buffer();
          if (outBuf == nullptr && outputIsEmpty) {
            // Zero-element output — OV's Tensor ctor still requires a
            // non-null host pointer even though no bytes will ever be
            // read/written through it. Mirrors the dummy-buffer handling
            // used for empty inputs above.
            static int8_t dummyOutBuf[8] = {0};
            outBuf = dummyOutBuf;
          }
          request.set_output_tensor(static_cast<int>(i),
              ov::Tensor(arrType, shape, outBuf));
        }
      } catch (const std::exception& e) {
        DSP_DIAG(EXECUTE, "OpenVINO: set_output_tensor[%zu] FAILED for slot %d: %s "
                 "(modelShape=%s arrLen=%lld)",
                 i, outIdx, e.what(),
                 modelOutputShape.to_string().c_str(),
                 (long long)arr->lengthOf());
        return fail("OpenVINO set_output_tensor failed for output " +
                    std::to_string(i) + ", slot=" +
                    std::to_string(outIdx) + ": " + e.what());
      }
    }

    // Run inference
    try {
      request.infer();
    } catch (const std::exception& e) {
      DSP_DIAG(EXECUTE, "OpenVINO: infer() failed: %s", e.what());
      return fail(std::string("OpenVINO InferRequest::infer threw: ") + e.what());
    }

    // Post-inference output validation: OV may infer a dynamic output shape that differs
    // from the PartialShape used at set_output_tensor time. Validate that the actual
    // shape reported by each output tensor after infer() fits within the bound NDArray
    // buffer. This catches overruns BEFORE corrupted data can propagate.
    for (size_t i = 0; i < island.outputSlotMap.size(); i++) {
      auto outTensor = request.get_output_tensor(static_cast<int>(i));
      auto actualShape = outTensor.get_shape();
      size_t actualElements = 1;
      for (auto d : actualShape) actualElements *= d;
      int outIdx = island.outputSlotMap[i];
      NDArray* arr = outputSlots[outIdx];
      // A legitimately empty output (zero-length reduced axis, see the
      // dummy-buffer handling above) has no DataBuffer to size — there is
      // nothing to overrun because actualElements is 0 for it too.
      if (actualElements == 0 && (arr->isEmpty() || arr->lengthOf() == 0)) {
        continue;
      }
      size_t bufBytes = arr->getDataBuffer()->getLenInBytes();
      size_t elemSize = DataTypeUtils::sizeOf(arr->dataType());
      size_t arrOffset = static_cast<size_t>(arr->offset());
      size_t bufCapacity = elemSize > 0 ? (bufBytes / elemSize) - arrOffset : 0;
      if (actualElements > bufCapacity) {
        DSP_DIAG(EXECUTE, "OpenVINO: POST-INFER output[%zu] slot %d actual shape exceeds buffer! "
                 "actualElems=%zu bufCap=%zu",
                 i, outIdx, actualElements, bufCapacity);
        return fail("OpenVINO inferred output exceeds its NDArray buffer: output=" +
                    std::to_string(i) + ", slot=" + std::to_string(outIdx) +
                    ", actualElements=" + std::to_string(actualElements) +
                    ", capacity=" + std::to_string(bufCapacity));
      }
    }

    // Round each narrow matmul anchor's f32 product into its array with the
    // eager round-to-nearest-even conversion, the one store usualGemm makes.
    for (size_t i = 0; i < island.outputSlotMap.size(); i++) {
      NDArray* arr = outputSlots[island.outputSlotMap[i]];
      const DataType arrType = arr->dataType();
      if (!isOvNarrowFloatType(arrType) ||
          compiledModel.output(static_cast<int>(i)).get_element_type() != ov::element::f32) {
        continue;
      }
      auto outTensor = request.get_output_tensor(static_cast<int>(i));
      const float* src = outTensor.data<float>();
      const size_t numElems = outTensor.get_size();
      if (arrType == DataType::HALF) {
        auto* dst = static_cast<::float16*>(arr->buffer());
        for (size_t e = 0; e < numElems; e++) dst[e] = ::float16(src[e]);
      } else {
        auto* dst = static_cast<::bfloat16*>(arr->buffer());
        for (size_t e = 0; e < numElems; e++) dst[e] = ::bfloat16(src[e]);
      }
    }

    // Mark output arrays as host-authoritative
    for (size_t i = 0; i < island.outputSlotMap.size(); i++) {
      int outIdx = island.outputSlotMap[i];
      if (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots[outIdx]) {
        outputSlots[outIdx]->tickWriteHost();
      }
    }
    return Status::OK;
  };

  try {
    // Walk the execution schedule in order: OV islands and native ranges interleaved
    for (const auto& step : compiled.executionSchedule) {
      if (!step.isNative) {
        // OV island step
        auto& island = compiled.ovIslands[step.index];
        Status st = runIsland(island);
        if (st != Status::OK) {
          DSP_DIAG(EXECUTE, "OpenVINO: island %d execution failed", step.index);
          return st;
        }
      } else {
        // Native range step
        auto& range = compiled.nativeRanges[step.index];
        if (!nativeExecutor_) {
          DSP_DIAG(EXECUTE, "OpenVINO: native range [%d-%d] requires NativeSlotExecutor but none is set",
                   range.startSlot, range.endSlot);
          return fail("OpenVINO mixed segment requires NativeSlotExecutor for range " +
                      std::to_string(range.startSlot) + "-" +
                      std::to_string(range.endSlot) + " but none is installed");
        }
        Status st = nativeExecutor_(range.startSlot, range.endSlot);
        if (st != Status::OK) {
          DSP_DIAG(EXECUTE, "OpenVINO: native range [%d-%d] execution failed",
                   range.startSlot, range.endSlot);
          return st;
        }
      }
    }

    return Status::OK;

  } catch (const std::exception& e) {
    DSP_DIAG(EXECUTE, "OpenVINO: executeSegment[%d-%d] exception: %s",
             seg.def.startSlot, seg.def.endSlot, e.what());
    return fail(std::string("OpenVINO segment execution threw: ") + e.what());
  } catch (...) {
    DSP_DIAG(EXECUTE, "OpenVINO: executeSegment[%d-%d] unknown exception",
             seg.def.startSlot, seg.def.endSlot);
    return fail("OpenVINO segment execution threw an unknown exception");
  }
}

// ─── invalidateCache ────────────────────────────────────────────────────────

void OpenVinoGraphBackend::invalidateCache() {
  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    for (auto& weakArtifact : compiledArtifacts_) {
      if (auto artifact = weakArtifact.lock()) artifact->invalidate();
    }
    compiledArtifacts_.clear();
  }
  {
    std::lock_guard<std::mutex> lock(modelCacheMtx_);
    modelCache_.clear();
  }
}

// ─── getLastCompilationAudit ────────────────────────────────────────────────

std::vector<CompilationAuditEntry> OpenVinoGraphBackend::getLastCompilationAudit() const {
  std::lock_guard<std::mutex> lock(cacheMtx_);
  return lastCompilationAudit_;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_OPENVINO
