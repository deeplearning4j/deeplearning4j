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

#if HAVE_MLX

#include <graph/cpu/MlxIRBuilder.h>
#include <graph/DspDiagnostics.h>
#include <graph/GraphAnalysisUtils.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/gpu/OpCategoryTable.h>
#include <helpers/shape.h>
#include <helpers/logger.h>
#include <math/templatemath.h>
#include <system/Environment.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>

// MLX C++ API headers
#include <mlx/mlx.h>
#include <mlx/fast.h>

namespace mx = mlx::core;

namespace sd {
namespace graph {

// ─── Helper: unwrap shared_ptr<void> to mx::array& ────────────────────────
static mx::array& unwrap(const std::shared_ptr<void>& p) {
  return *static_cast<mx::array*>(p.get());
}

static std::shared_ptr<void> wrap(mx::array&& arr) {
  return std::shared_ptr<void>(new mx::array(std::move(arr)),
                               [](void* p) { delete static_cast<mx::array*>(p); });
}

// Exact public op spelling -> internal MLX dispatch key. Do not case-fold or
// strip characters from arbitrary names: pow / Pow have different arities.
// The shared table supplies exact-name admission, not a promise of MLX coverage;
// an admitted name without an emitter still returns nullptr below.
static std::string mlxOpKey(const std::string& opName) {
  if (getOpCategoryTable().find(opName) == getOpCategoryTable().end()) return {};
  struct Key { const char* name; const char* key; };
  static constexpr Key keys[] = {
      {"Sub", "subtract"}, {"Mul", "multiply"}, {"Div", "divide"}, {"RealDiv", "realdiv"},
      {"Reciprocal", "reciprocal"}, {"Log1p", "log1p"}, {"Floor", "floor"},
      {"ClipByValue", "clipbyvalue"}, {"Where", "where"}, {"Cast", "cast"},
      {"max_pairwise", "maxpairwise"}, {"min_pairwise", "minpairwise"},
      {"swish_mul", "swishmul"}, {"hard_sigmoid", "hardsigmoid"},
      {"add_scalar", "addscalar"}, {"sub_scalar", "subtractscalar"},
      {"mul_scalar", "multiplyscalar"}, {"div_scalar", "dividescalar"},
      {"greater_equal", "greaterequal"}, {"less_equal", "lessequal"}, {"not_equals", "notequals"},
      {"boolean_and", "booleanand"}, {"boolean_or", "booleanor"},
      {"boolean_not", "booleannot"}, {"boolean_xor", "booleanxor"},
      {"reduce_sum", "reducesum"}, {"reduce_max", "reducemax"}, {"reduce_min", "reducemin"},
      {"reduce_mean", "reducemean"}, {"reduce_prod", "reduceprod"},
      {"reduce_variance", "reducevariance"}, {"reduce_stdev", "reducestdev"},
      {"reduce_norm1", "reducenorm1"}, {"reduce_norm2", "reducenorm2"},
      {"reduce_logsumexp", "reducelogsumexp"}, {"top_k", "topk"}, {"mean_square", "meansquare"},
      {"batched_gemm", "batchedgemm"}, {"xw_plus_b", "xwplusb"},
      {"quantized_matmul", "quantizedmatmul"}, {"log_softmax", "logsoftmax"},
      {"layer_norm", "layernorm"}, {"fused_layer_norm", "fusedlayernorm"}, {"rms_norm", "rmsnorm"},
      {"expand_dims", "expanddims"}, {"flatten_2d", "flatten2d"},
      {"reshape_no_copy", "reshapenocopy"}, {"broadcast_to", "broadcastto"},
      {"gather_nd", "gathernd"}, {"split_v", "splitv"}, {"strided_slice", "stridedslice"},
      {"mirror_pad", "mirrorpad"}, {"scatter_nd_update", "scatterndupdate"},
      {"scatter_nd", "scatternd"}, {"reverse_v2", "reversev2"},
      {"shape_of", "shapeof"}, {"set_scalar", "setscalar"}, {"ones_as", "onesas"},
      {"zeros_like", "zeroslike"}, {"zeros_as", "zerosas"},
      {"min_max_datatype", "minmaxdatatype"}, {"lin_space", "linspace"},
      {"depthwise_conv2d", "depthwiseconv2d"}, {"space_to_depth", "spacetodepth"},
      {"depth_to_space", "depthtospace"}, {"space_to_batch", "spacetobatch"},
      {"batch_to_space", "batchtospace"},
      {"space_to_batch_nd", "spacetobatchnd"}, {"batch_to_space_nd", "batchtospacend"},
      {"resize_bilinear", "resizebilinear"}, {"resize_nearest_neighbor", "resizenearestneighbor"},
      {"resize_bicubic", "resizebicubic"}, {"crop_and_resize", "cropandresize"},
      {"rgb_to_hsv", "rgbtohsv"}, {"hsv_to_rgb", "hsvtorgb"}, {"rgb_to_grs", "rgbtogrs"},
      {"adjust_contrast", "adjustcontrast"}, {"adjust_hue", "adjusthue"},
      {"adjust_saturation", "adjustsaturation"}, {"image_resize", "imageresize"},
      {"onnx_multi_head_attention", "onnxmultiheadattention"},
      {"dot_product_attention", "dotproductattention"}, {"dot_product_attention_v2", "dotproductattentionv2"},
      {"flash_attention", "flashattention"}, {"grouped_query_attention", "groupedqueryattention"},
      {"sliding_window_attention", "slidingwindowattention"}, {"apply_alibi", "applyalibi"},
      {"fused_rms_norm_swiglu", "fusedrmsnormswiglu"},
      {"fused_bias_dropout_residual", "fusedbiasdropoutresidual"},
      {"fused_elementwise_chain", "fusedelementwisechain"}, {"fused_gelu", "fusedgelu"},
      {"kv_cache_update", "kvcacheupdate"}, {"kv_scatter", "kvscatter"}
  };
  for (const auto& key : keys) if (opName == key.name) return key.key;
  return opName;
}

// ═══════════════════════════════════════════════════════════════════════════
// Type mapping
// ═══════════════════════════════════════════════════════════════════════════

int MlxIRBuilder::sdTypeToMlxDtype(sd::DataType dt) {
  switch (dt) {
    case sd::DataType::FLOAT32: return static_cast<int>(mx::float32.val());
    case sd::DataType::HALF: return static_cast<int>(mx::float16.val());
    case sd::DataType::BFLOAT16: return static_cast<int>(mx::bfloat16.val());
    case sd::DataType::INT32: return static_cast<int>(mx::int32.val());
    case sd::DataType::INT64: return static_cast<int>(mx::int64.val());
    case sd::DataType::INT16: return static_cast<int>(mx::int16.val());
    case sd::DataType::INT8: return static_cast<int>(mx::int8.val());
    case sd::DataType::UINT8: return static_cast<int>(mx::uint8.val());
    case sd::DataType::UINT16: return static_cast<int>(mx::uint16.val());
    case sd::DataType::UINT32: return static_cast<int>(mx::uint32.val());
    case sd::DataType::UINT64: return static_cast<int>(mx::uint64.val());
    case sd::DataType::BOOL: return static_cast<int>(mx::bool_.val());
    default: return static_cast<int>(mx::float32.val());
  }
}

static mx::Dtype sdTypeToMlxDtypeInternal(sd::DataType dt) {
  switch (dt) {
    case sd::DataType::FLOAT32: return mx::float32;
    case sd::DataType::HALF: return mx::float16;
    case sd::DataType::BFLOAT16: return mx::bfloat16;
    case sd::DataType::INT32: return mx::int32;
    case sd::DataType::INT64: return mx::int64;
    case sd::DataType::INT16: return mx::int16;
    case sd::DataType::INT8: return mx::int8;
    case sd::DataType::UINT8: return mx::uint8;
    case sd::DataType::UINT16: return mx::uint16;
    case sd::DataType::UINT32: return mx::uint32;
    case sd::DataType::UINT64: return mx::uint64;
    case sd::DataType::BOOL: return mx::bool_;
    default: return mx::float32;
  }
}

static mx::array copyContiguousNdArrayToMlx(NDArray* arr, const std::vector<int>& shape) {
  auto dtype = sdTypeToMlxDtypeInternal(arr->dataType());
  switch (arr->dataType()) {
    case sd::DataType::FLOAT32: return mx::array(arr->bufferAsT<float>(), shape, dtype);
    case sd::DataType::HALF: return mx::array(arr->bufferAsT<float16>(), shape, dtype);
    case sd::DataType::BFLOAT16: return mx::array(arr->bufferAsT<bfloat16>(), shape, dtype);
    case sd::DataType::INT64: return mx::array(arr->bufferAsT<int64_t>(), shape, dtype);
    case sd::DataType::INT32: return mx::array(arr->bufferAsT<int32_t>(), shape, dtype);
    case sd::DataType::INT16: return mx::array(arr->bufferAsT<int16_t>(), shape, dtype);
    case sd::DataType::INT8: return mx::array(arr->bufferAsT<int8_t>(), shape, dtype);
    case sd::DataType::UINT64: return mx::array(arr->bufferAsT<uint64_t>(), shape, dtype);
    case sd::DataType::UINT32: return mx::array(arr->bufferAsT<uint32_t>(), shape, dtype);
    case sd::DataType::UINT16: return mx::array(arr->bufferAsT<uint16_t>(), shape, dtype);
    case sd::DataType::UINT8: return mx::array(arr->bufferAsT<uint8_t>(), shape, dtype);
    case sd::DataType::BOOL: return mx::array(arr->bufferAsT<bool>(), shape, dtype);
    default: throw std::invalid_argument("MlxIRBuilder: unsupported NDArray data type");
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// Static analysis
// ═══════════════════════════════════════════════════════════════════════════

bool MlxIRBuilder::isMlxMappable(const std::string& opName) {
  // Admitted categories whose ops have no native-exact MLX lowering: MLX has no
  // erfc (1 - erf cancels in the tail), batchnorm's (mean, variance, gamma?, beta?)
  // iArg contract is not lowered, and normalize_moments has two outputs.
  // batched_gemm takes (alpha, beta, A list, B list) and tensormmul contracts the
  // iArg axes; the matmul emitter binds neither.
  const std::string key = mlxOpKey(opName);
  if (key == "erfc" || key == "batchnorm" || key == "normalize_moments") return false;
  if (key == "batchedgemm" || key == "tensormmul") return false;

  auto cat = getOpCategoryFromName(opName);
  switch (cat) {
    // Phase 1: element-wise
    case TritonOpCategory::BINARY_ELEMENTWISE:
    case TritonOpCategory::UNARY_ELEMENTWISE:
    case TritonOpCategory::COMPARISON:
    case TritonOpCategory::LOGICAL:
    case TritonOpCategory::TERNARY:
    case TritonOpCategory::IDENTITY:
    case TritonOpCategory::CAST:
    // Phase 2: structured ops
    case TritonOpCategory::REDUCTION:
    case TritonOpCategory::MATMUL:
    case TritonOpCategory::NORMALIZATION:
    case TritonOpCategory::SHAPE_MANIPULATION:
    case TritonOpCategory::DATA_MOVEMENT:
    case TritonOpCategory::CONSTANT_GENERATION:
    // Phase 3: compute-intensive
    case TritonOpCategory::CONVOLUTION:
    case TritonOpCategory::FUSED_ATTENTION:
    // LLM-specific
    case TritonOpCategory::ROPE:
    case TritonOpCategory::FUSED_LLM:
      return true;
    default:
      return false;
  }
}

// The scalar operand of a scalar-family op, as the native op reads it.
// LegacyScalarOp takes tArg 0 (or input 1) and has no default; the declarable
// activations relu / lrelu / elu / thresholdedrelu default a missing tArg, and
// relu6 requires it. A unary emitter binds no input 1.
struct MlxScalarRule {
  const char* key;
  bool declarableHasDefault;
  double declarableDefault;
};

static const MlxScalarRule* mlxScalarRule(const std::string& key) {
  static const MlxScalarRule rules[] = {
      {"relu", true, 0.0}, {"leakyrelu", true, static_cast<double>(0.01f)}, {"elu", true, 1.0},
      {"thresholdedrelu", true, 0.0}, {"relu6", false, 0.0}, {"pow", false, 0.0}, {"logx", false, 0.0},
      {"addscalar", false, 0.0}, {"subtractscalar", false, 0.0}, {"multiplyscalar", false, 0.0},
      {"dividescalar", false, 0.0}, {"rsub_scalar", false, 0.0}, {"rdiv_scalar", false, 0.0}};
  for (const auto& rule : rules) {
    if (key == rule.key) return &rule;
  }
  return nullptr;
}

// Resolves the scalar operand of a slot whose op has a scalar rule; false (with
// a reason) when the native op would read input 1 or a missing tArg.
static bool mlxScalarOperand(const NativeSlot& slot, const MlxScalarRule& rule, double* value,
                             std::string* reason) {
  const bool declarable = slot.legacy.legacyOpType == LEGACY_NOT_SET;
  if (slot.wiring.numInputs >= 2) {
    if (reason) *reason = "takes its scalar operand from input 1, which the unary emitter does not bind";
    return false;
  }
  if (slot.args.numTArgs > 0 && slot.args.tArgs != nullptr) {
    *value = slot.args.tArgs[0];
  } else if (declarable && rule.declarableHasDefault) {
    *value = rule.declarableDefault;
  } else {
    if (reason) *reason = "has no scalar operand in tArg 0";
    return false;
  }
  // lrelu.cpp narrows its tArg to float before applyScalar.
  if (declarable && std::string(rule.key) == "leakyrelu") *value = static_cast<double>(static_cast<float>(*value));
  return true;
}

bool MlxIRBuilder::isSlotContractSupported(const NativeSlot& slot, int outputRank, std::string* reason) {
  auto reject = [&](const std::string& why) {
    if (reason) *reason = why;
    return false;
  };
  if (!isMlxMappable(slot.ident.opName)) return reject("op '" + slot.ident.opName + "' has no MLX lowering");

  // Every emitter yields one MLX array, registered as the slot's single output.
  if (slot.wiring.numOutputs != 1) {
    return reject("MLX emitters produce one output; '" + slot.ident.opName + "' has " +
                  std::to_string(slot.wiring.numOutputs));
  }

  const std::string op = mlxOpKey(slot.ident.opName);
  if (const auto* rule = mlxScalarRule(op)) {
    double scalar = 0.0;
    std::string why;
    if (!mlxScalarOperand(slot, *rule, &scalar, &why)) return reject("'" + slot.ident.opName + "' " + why);
  }

  if (op == "clipbyvalue") {
    // clipbyvalue: x > right ? right : (x < left ? left : x) with the (left, right)
    // tArgs, left < right. The legacy TRANSFORM_SAME ClipByValue (extraParams
    // bounds, no ordering check) and the array-bound form are not lowered.
    if (slot.legacy.legacyOpType != LEGACY_NOT_SET) return reject("legacy ClipByValue is not lowered");
    if (slot.wiring.numInputs != 1) return reject("clip with array bounds is not lowered");
    if (slot.args.numTArgs < 2 || slot.args.tArgs == nullptr) return reject("clip requires (left, right) tArgs");
    if (!(slot.args.tArgs[0] < slot.args.tArgs[1])) return reject("clip requires left < right");
  }

  if (op == "matmul" || op == "mmul") {
    // matmul: z = alpha * op(x) op(y) + beta * z with iArgs (transX, transY, transZ,
    // arithmetic) and tArgs (alpha, beta). The emitter lowers alpha * op(x) op(y):
    // beta reads the prior output, transZ transposes the result, SERIAL_FMA fixes the
    // accumulation order, and native does not form the product when alpha == 0.
    const auto* iArgs = slot.args.iArgs;
    const auto* tArgs = slot.args.tArgs;
    if (slot.wiring.numInputs != 2) return reject("matmul expects exactly x and y");
    if (slot.args.numIArgs > 2 && iArgs != nullptr && iArgs[2] != 0) return reject("matmul with transZ is not lowered");
    if (slot.args.numIArgs > 3 && iArgs != nullptr && iArgs[3] != 0) return reject("SERIAL_FMA matmul is not lowered");
    if (slot.args.numTArgs > 0 && tArgs != nullptr && tArgs[0] == 0.0) return reject("matmul with alpha == 0 is not lowered");
    if (slot.args.numTArgs > 1 && tArgs != nullptr && tArgs[1] != 0.0) return reject("matmul with beta != 0 is not lowered");
  }

  if (op == "xwplusb") {
    // xw_plus_b's iArgs transpose x, w and the result; the emitter lowers x @ w + b.
    for (int i = 0; i < slot.args.numIArgs && slot.args.iArgs != nullptr; i++) {
      if (slot.args.iArgs[i] != 0) return reject("xw_plus_b with transposed operands is not lowered");
    }
    if (slot.wiring.numInputs != 3) return reject("xw_plus_b expects x, w and b");
  }

  if (op == "quantizedmatmul") {
    // The generic quantized_matmul is mmul(input 0, input 1); it reads no transpose
    // iArgs and no scale/bias inputs, so only that plain product matches it.
    if (slot.wiring.numInputs != 2) return reject("quantized_matmul with scale/bias inputs is not lowered");
    for (int i = 1; i < slot.args.numIArgs && slot.args.iArgs != nullptr; i++) {
      if (slot.args.iArgs[i] != 0) return reject("quantized_matmul with transposes is not lowered");
    }
  }

  if (op == "layernorm") {
    // layer_norm normalizes over the iArg axes and scales along dimC (bArg 0 is
    // NCHW, default true: dimC = 1). mx::fast::layer_norm covers only the last
    // axis with the gain on that axis.
    if (slot.wiring.numInputs < 2 || slot.wiring.numInputs > 3) return reject("layer_norm expects input, gain, bias?");
    if (slot.args.numIArgs != 1 || slot.args.iArgs == nullptr) return reject("layer_norm must normalize exactly one axis");
    if (outputRank >= 0) {
      const bool isNCHW = (slot.args.numBArgs > 0 && slot.args.bArgs != nullptr) ? slot.args.bArgs[0] : true;
      const LongType axis = slot.args.iArgs[0] < 0 ? slot.args.iArgs[0] + outputRank : slot.args.iArgs[0];
      const int dimC = isNCHW ? 1 : outputRank - 1;
      if (axis != outputRank - 1 || dimC != outputRank - 1) {
        return reject("layer_norm over a non-last axis or channel dimension is not lowered");
      }
    }
  }

  return true;
}

SegmentProfile MlxIRBuilder::profileSegment(NativeSlot* slots, int startSlot, int endSlot,
                                             NDArray** outputSlots, int totalOutputSlots) {
  return GraphAnalysisUtils::profileSegment(slots, startSlot, endSlot, outputSlots, totalOutputSlots);
}

SegmentAnalysis MlxIRBuilder::analyzeSegment(NativeSlot* slots, int startSlot, int endSlot,
                                              int totalSlots,
                                              NDArray** externalInputs, int numExternalInputs,
                                              NDArray** outputSlots, int totalOutputSlots) {
  SegmentAnalysis analysis;
  analysis.canCompile = true;

  auto profile = profileSegment(slots, startSlot, endSlot, outputSlots, totalOutputSlots);

  if (profile.categoryCounts[static_cast<int>(TritonOpCategory::UNSUPPORTED)] > 0) {
    analysis.canCompile = false;
    analysis.failureReason = "segment contains unsupported ops for MLX";
    return analysis;
  }

  if (profile.totalOps < 2) {
    analysis.canCompile = false;
    analysis.failureReason = "segment too small (need >= 2 ops)";
    return analysis;
  }

  for (int i = startSlot; i <= endSlot; i++) {
    int outputRank = -1;
    if (slots[i].wiring.numOutputs > 0 && outputSlots) {
      const int outIdx = slots[i].wiring.outputSlotIndices[0];
      if (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots[outIdx]) {
        outputRank = outputSlots[outIdx]->rankOf();
      }
    }
    std::string reason;
    if (!isSlotContractSupported(slots[i], outputRank, &reason)) {
      analysis.canCompile = false;
      analysis.failureReason = "slot " + std::to_string(i) + ": " + reason;
      return analysis;
    }
  }

  // Verify all inputs are available
  for (int i = startSlot; i <= endSlot; i++) {
    for (int inp = 0; inp < slots[i].wiring.numInputs; inp++) {
      int srcIdx = slots[i].wiring.inputSourceIndices[inp];
      if (srcIdx < 0) {
        int extIdx = -(srcIdx + 1);
        if (extIdx >= numExternalInputs || !externalInputs || !externalInputs[extIdx]) {
          analysis.canCompile = false;
          analysis.failureReason = "missing external input " + std::to_string(extIdx);
          return analysis;
        }
      }
    }
  }

  return analysis;
}

std::unordered_set<int> MlxIRBuilder::computeExternallyVisibleOutputs(
    NativeSlot* slots, int startSlot, int endSlot, int totalSlots) {
  std::unordered_set<int> internalOutputs;
  for (int i = startSlot; i <= endSlot; i++) {
    for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
      internalOutputs.insert(slots[i].wiring.outputSlotIndices[o]);
    }
  }

  std::unordered_set<int> externalOutputs;
  for (int outIdx : internalOutputs) {
    bool consumedOutside = false;
    for (int i = 0; i < totalSlots; i++) {
      if (i >= startSlot && i <= endSlot) continue;
      for (int inp = 0; inp < slots[i].wiring.numInputs; inp++) {
        if (slots[i].wiring.inputSourceIndices[inp] == outIdx) {
          consumedOutside = true;
          break;
        }
      }
      if (consumedOutside) break;
    }
    if (consumedOutside) {
      externalOutputs.insert(outIdx);
    }
    if (!consumedOutside) {
      for (int o = 0; o < slots[endSlot].wiring.numOutputs; o++) {
        if (slots[endSlot].wiring.outputSlotIndices[o] == outIdx) {
          externalOutputs.insert(outIdx);
        }
      }
    }
  }

  return externalOutputs;
}

// ═══════════════════════════════════════════════════════════════════════════
// Memory bridge
// ═══════════════════════════════════════════════════════════════════════════

// NDArray dtypes with an exact MLX storage counterpart (sdTypeToMlxDtypeInternal's
// float32 default is not a mapping: DOUBLE and the rest have none).
static bool isMlxStorageType(sd::DataType dt) {
  switch (dt) {
    case sd::DataType::FLOAT32:
    case sd::DataType::HALF:
    case sd::DataType::BFLOAT16:
    case sd::DataType::INT64:
    case sd::DataType::INT32:
    case sd::DataType::INT16:
    case sd::DataType::INT8:
    case sd::DataType::UINT64:
    case sd::DataType::UINT32:
    case sd::DataType::UINT16:
    case sd::DataType::UINT8:
    case sd::DataType::BOOL:
      return true;
    default:
      return false;
  }
}

std::shared_ptr<void> MlxIRBuilder::ndArrayToMlxArray(NDArray* arr) {
  if (!arr || arr->isEmpty()) return nullptr;
  if (!isMlxStorageType(arr->dataType())) return nullptr;

  auto rank = arr->rankOf();
  std::vector<int> shape(rank);
  for (int i = 0; i < rank; i++) {
    shape[i] = static_cast<int>(arr->sizeAt(i));
  }

  if (shape::strideDescendingCAscendingF(arr->shapeInfo()) && arr->ordering() == 'c') {
    return wrap(copyContiguousNdArrayToMlx(arr, shape));
  }

  std::unique_ptr<NDArray> duped(arr->dup('c'));
  return wrap(copyContiguousNdArrayToMlx(duped.get(), shape));
}

bool MlxIRBuilder::matchesOutputContract(const std::shared_ptr<void>& mlxArr, NDArray* output,
                                         std::string* reason) {
  auto reject = [&](const std::string& why) {
    if (reason) *reason = why;
    return false;
  };
  if (!mlxArr) return reject("no MLX result");
  if (!output) return reject("framework output array is absent");
  if (!isMlxStorageType(output->dataType())) return reject("output dtype has no MLX storage type");
  const auto& arr = unwrap(mlxArr);
  if (!(arr.dtype() == sdTypeToMlxDtypeInternal(output->dataType()))) {
    return reject("MLX result dtype differs from the output dtype");
  }
  if (static_cast<LongType>(arr.size()) != output->lengthOf()) {
    return reject("MLX result has " + std::to_string(arr.size()) + " elements, output has " +
                  std::to_string(output->lengthOf()));
  }
  return true;
}

void MlxIRBuilder::mlxArrayToNDArray(const std::shared_ptr<void>& mlxArr, NDArray* output) {
  std::string reason;
  if (!matchesOutputContract(mlxArr, output, &reason)) {
    throw std::runtime_error("MlxIRBuilder: " + reason);
  }

  // MLX results can be strided views (transpose, slice, broadcast): materialize a
  // row-contiguous array before reading its buffer linearly.
  auto arr = mx::contiguous(unwrap(mlxArr), false);
  mx::eval(arr);
  if (!arr.flags().row_contiguous) {
    throw std::runtime_error("MlxIRBuilder: MLX result is not row-contiguous after mx::contiguous");
  }
  if (arr.size() == 0) return;

  void* src = arr.data<void>();
  if (output->ordering() == 'c' && shape::strideDescendingCAscendingF(output->shapeInfo())) {
    std::memcpy(output->buffer(), src, arr.nbytes());
    return;
  }

  // Non-dense output view: wrap the dense result with the output's logical shape
  // and let assign() walk the view's strides.
  std::vector<LongType> shape(output->rankOf());
  for (int i = 0; i < output->rankOf(); i++) shape[i] = output->sizeAt(i);
  NDArray dense(src, 'c', shape, output->dataType(), output->getContext(), false);
  output->assign(&dense);
}

// ═══════════════════════════════════════════════════════════════════════════
// Phase 1: Element-wise emit helpers
// ═══════════════════════════════════════════════════════════════════════════

// Swish (ops.h): AccT x * sd_sigmoid<AccT>(x), sd_sigmoid's exp with sd_exp's
// [-88, 88] argument clamp (mx::sigmoid is unclamped). HALF / BFLOAT16 evaluate
// in float and narrow once to the input dtype.
static mx::array mlxSdSilu(const mx::array& a) {
  const bool halfStorage = a.dtype() == mx::float16 || a.dtype() == mx::bfloat16;
  mx::array w = halfStorage ? mx::astype(a, mx::float32) : a;
  auto one = mx::array(1.0f, w.dtype());
  auto e = mx::exp(mx::clip(mx::negative(w), mx::array(-88.0f, w.dtype()), mx::array(88.0f, w.dtype())));
  auto r = mx::multiply(w, mx::divide(one, mx::add(one, e)));
  return halfStorage ? mx::astype(r, a.dtype()) : r;
}

std::shared_ptr<void> MlxIRBuilder::emitBinaryElementwise(const std::string& opName,
                                                            const std::shared_ptr<void>& lhs,
                                                            const std::shared_ptr<void>& rhs) {
  auto& a = unwrap(lhs);
  auto& b = unwrap(rhs);
  std::string op = mlxOpKey(opName);

  if (op == "add" || op == "addscalar") return wrap(mx::add(a, b));
  if (op == "subtract" || op == "sub" || op == "subtractscalar") return wrap(mx::subtract(a, b));
  if (op == "multiply" || op == "mul" || op == "mulscalar" || op == "multiplyscalar") return wrap(mx::multiply(a, b));
  if (op == "divide" || op == "div" || op == "divscalar" || op == "dividescalar") return wrap(mx::divide(a, b));
  if (op == "floormod" || op == "mod" || op == "floormodscalar") return wrap(mx::remainder(a, b));
  // sd_max / sd_min ternaries: a > b ? a : b and a < b ? a : b, so a NaN in a
  // yields b (mx::maximum / mx::minimum propagate NaN from either side).
  if (op == "maximum" || op == "maxpairwise") return wrap(mx::where(mx::greater(a, b), a, b));
  if (op == "minimum" || op == "minpairwise") return wrap(mx::where(mx::less(a, b), a, b));
  if (op == "Pow") return wrap(mx::power(a, b));
  if (op == "squaredsubtract") {
    auto diff = mx::subtract(a, b);
    return wrap(mx::multiply(diff, diff));
  }
  if (op == "reversedivide" || op == "rdiv" || op == "reversedividescalar") return wrap(mx::divide(b, a));
  if (op == "reversesubtract" || op == "rsub" || op == "reversesubtractscalar") return wrap(mx::subtract(b, a));
  if (op == "atan2") return wrap(mx::arctan2(a, b));
  if (op == "realdiv") return wrap(mx::divide(a, b));
  if (op == "floordiv") return wrap(mx::floor(mx::divide(a, b)));
  if (op == "multiplynonan") {
    // multiply but return 0 where either input is NaN
    auto product = mx::multiply(a, b);
    auto nanMask = mx::logical_or(mx::isnan(a), mx::isnan(b));
    return wrap(mx::where(nanMask, mx::array(0.0f, product.dtype()), product));
  }
  if (op == "swishmul") {
    // SwiGLU: the T-rounded Swish of x, times y.
    return wrap(mx::multiply(mlxSdSilu(a), b));
  }
  // prelu (ops.h PReLU): x > 0 ? x : alpha * x, alpha per channel.
  if (op == "prelu") {
    return wrap(mx::where(mx::greater(a, mx::array(0.0f, a.dtype())), a, mx::multiply(b, a)));
  }

  DSP_DIAG(FALLBACK, "MlxIRBuilder: unsupported binary op '%s'", opName.c_str());
  return nullptr;
}

std::shared_ptr<void> MlxIRBuilder::emitUnaryElementwise(const NativeSlot& slot,
                                                           const std::shared_ptr<void>& input) {
  auto& x = unwrap(input);
  const std::string& opName = slot.ident.opName;
  const double* tArgs = slot.args.tArgs;
  const int numTArgs = slot.args.numTArgs;
  std::string op = mlxOpKey(opName);
  // Scalar-family operand (tArg 0 or the declarable default); admission rejects
  // slots without one, so a failed resolution here emits nothing.
  double scalarOperand = 0.0;
  const MlxScalarRule* scalarRule = mlxScalarRule(op);
  if (scalarRule != nullptr && !mlxScalarOperand(slot, *scalarRule, &scalarOperand, nullptr)) return nullptr;

  // ---- native sd::math semantics (math/templatemath.h, math/platformmath.h) ----
  // HALF / BFLOAT16 are storage types: sd_exp / sd_log / sd_expm1 / sd_log1p /
  // sd_sigmoid evaluate in float and narrow once, so the transcendental runs on
  // a float32 widening (MLX's half kernels are not float-then-round). wide /
  // narrow are identities for FLOAT32 (the MLX path admits no DOUBLE).
  // mx::expm1 / mx::log1p are the accurate primitives (MLX CPU: std::expm1 /
  // std::log1p; Metal: the expm1f polynomial kernel and the x * (log(u) / (u - 1))
  // log1p, both built without fast-math), unlike exp(x) - 1 and log(1 + x),
  // which cancel near 0.
  const bool halfStorage = x.dtype() == mx::float16 || x.dtype() == mx::bfloat16;
  // A constant in the storage type, converted once from double like
  // static_cast<T>(scalar) in the native op (no float intermediate rounding).
  auto typed = [&](double v) { return mx::array(v, x.dtype()); };
  auto wconst = [&](float v) { return mx::array(v, halfStorage ? mx::float32 : x.dtype()); };
  auto wide = [&](const mx::array& v) -> mx::array { return halfStorage ? mx::astype(v, mx::float32) : v; };
  auto narrow = [&](const mx::array& w) -> mx::array { return halfStorage ? mx::astype(w, x.dtype()) : w; };
  // One storage-type rounding of a wide intermediate (native T arithmetic).
  auto roundT = [&](const mx::array& w) -> mx::array { return halfStorage ? wide(narrow(w)) : w; };
  // sd_exp<float16> / sd_expm1<float16> cap the float result at the FLOAT16 max;
  // an ordered compare keeps NaN.
  auto capHalf = [&](const mx::array& w) -> mx::array {
    if (x.dtype() != mx::float16) return w;
    auto halfMax = wconst(65504.0f);
    return mx::where(mx::greater(w, halfMax), halfMax, w);
  };
  // sd_exp's argument clamp to [-88, 88] (mx::clip keeps NaN).
  auto clampExpArg = [&](const mx::array& w) { return mx::clip(w, wconst(-88.0f), wconst(88.0f)); };
  // p_log's zero substitute: SD_EPSILON in the storage type (half-rounded for
  // HALF / BFLOAT16, like p_log<float16/bfloat16>), then widened.
  auto epsilonWide = [&]() { return wide(typed(static_cast<float>(SD_EPSILON))); };
  auto sdExp = [&](const mx::array& v) { return narrow(capHalf(mx::exp(clampExpArg(wide(v))))); };
  // sd_log: an exact zero (either sign) becomes SD_EPSILON; never -inf.
  auto sdLog = [&](const mx::array& v) {
    auto w = wide(v);
    auto guarded = mx::where(mx::equal(w, wconst(0.0f)), epsilonWide(), w);
    return narrow(mx::log(guarded));
  };
  auto sdExpm1 = [&](const mx::array& v) { return narrow(capHalf(mx::expm1(clampExpArg(wide(v))))); };
  // sd_log1p: x == -1 is sd_log(0) = log(SD_EPSILON); +inf stays +inf (MLX's
  // Metal u = 1 + x quotient form would give inf / inf there).
  auto sdLog1p = [&](const mx::array& v) {
    auto w = wide(v);
    auto r = mx::log1p(w);
    r = mx::where(mx::equal(w, wconst(std::numeric_limits<float>::infinity())), w, r);
    r = mx::where(mx::equal(w, wconst(-1.0f)), mx::log(epsilonWide()), r);
    return narrow(r);
  };
  // sd_sigmoid<ComputeT>: 1 / (1 + sd_exp(-x)) in float for 16-bit storage (no
  // FLOAT16 cap: the exp is a float there). Takes and returns wide values.
  auto sdSigmoidWide = [&](const mx::array& w) {
    auto one = wconst(1.0f);
    return mx::divide(one, mx::add(one, mx::exp(clampExpArg(mx::negative(w)))));
  };
  auto sdSigmoid = [&](const mx::array& v) { return narrow(sdSigmoidWide(wide(v))); };
  // sd_softplus<T, T>: (x > 0 ? x : 0) + sd_log1p<T>(sd_exp<T>(-|x|)), each step a T.
  auto sdSoftplus = [&](const mx::array& v) {
    auto zero = typed(0.0f);
    auto maxVal = mx::where(mx::greater(v, zero), v, zero);
    auto tail = sdLog1p(sdExp(mx::negative(mx::abs(v))));
    return narrow(mx::add(wide(maxVal), wide(tail)));
  };
  // sd_tanh<T, T> for s >= +0 or NaN (Mish's softplus): the float copysign form
  // and the generic pos_tanh both reduce there to p = pow((T)M_E, s * -2);
  // (1 - p) / (1 + p), every step a T. mx::tanh is a different formula.
  auto sdTanhNonNegative = [&](const mx::array& s) {
    auto e = wide(typed(2.718281828459045f));
    auto one = wconst(1.0f);
    auto p = roundT(mx::power(e, roundT(mx::multiply(wide(s), wconst(-2.0f)))));
    auto num = roundT(mx::subtract(one, p));
    auto den = roundT(mx::add(one, p));
    return narrow(mx::divide(num, den));
  };

  if (op == "abs") return wrap(mx::abs(x));
  if (op == "neg" || op == "negative") return wrap(mx::negative(x));
  if (op == "exp") return wrap(sdExp(x));
  if (op == "log") return wrap(sdLog(x));
  if (op == "logx") {
    // LogX (ops.h): sd_log(d1) / sd_log(d2) with the base d2 = tArg 0 as a T.
    auto num = wide(sdLog(x));
    auto den = wide(sdLog(typed(scalarOperand)));
    return wrap(narrow(mx::divide(num, den)));
  }
  // sd_sqrt evaluates 16-bit storage in float and narrows once; RSqrt (ops.h) is
  // 1 / sd_sqrt(d1) with the quotient a T (mx::rsqrt is a different kernel).
  if (op == "sqrt") return wrap(narrow(mx::sqrt(wide(x))));
  if (op == "rsqrt") {
    auto s = roundT(mx::sqrt(wide(x)));
    return wrap(narrow(mx::divide(mx::array(1.0f, s.dtype()), s)));
  }
  if (op == "square") return wrap(mx::square(x));
  if (op == "pow") {
    // LegacyScalarOp materializes the exponent in the input storage dtype.
    // Keep it a scalar of that dtype, rather than letting MLX promote x.
    return wrap(mx::power(x, typed(scalarOperand)));
  }
  if (op == "ceil") return wrap(mx::ceil(x));
  if (op == "floor") return wrap(mx::floor(x));
  if (op == "round") {
    // sd_round: half away from zero (mx::round is ties-to-even). Every step is
    // exact in the storage type; integers are already rounded.
    if (x.dtype() != mx::float32 && !halfStorage) return input;
    auto ax = mx::abs(x);
    auto fl = mx::floor(ax);
    auto r = mx::where(mx::greater_equal(mx::subtract(ax, fl), typed(0.5f)), mx::add(fl, typed(1.0f)), fl);
    auto signedR = mx::where(mx::less(x, typed(0.0f)), mx::negative(r), r);
    // A zero result keeps the input's sign (round(-0.3) == -0), as copysign does.
    return wrap(mx::where(mx::equal(r, typed(0.0f)), mx::multiply(x, typed(0.0f)), signedR));
  }
  if (op == "sign") return wrap(mx::sign(x));
  if (op == "reciprocal") return wrap(mx::reciprocal(x));
  if (op == "sin") return wrap(mx::sin(x));
  if (op == "cos") return wrap(mx::cos(x));
  if (op == "tan") return wrap(mx::tan(x));
  if (op == "asin") return wrap(mx::arcsin(x));
  if (op == "acos") return wrap(mx::arccos(x));
  if (op == "atan") return wrap(mx::arctan(x));
  if (op == "sinh") return wrap(mx::sinh(x));
  if (op == "cosh") return wrap(mx::cosh(x));
  if (op == "tanh") {
    if (halfStorage) {
      // Generic sd_tanh<X, X>: x <= 0 ? neg_tanh(x) : pos_tanh(x), every step a T;
      // pos_tanh is sdTanhNonNegative. NaN takes pos_tanh and stays NaN.
      auto e = wide(typed(2.718281828459045f));
      auto one = wconst(1.0f);
      auto p = roundT(mx::power(e, roundT(mx::multiply(wide(x), wconst(2.0f)))));
      auto neg = narrow(mx::divide(roundT(mx::subtract(p, one)), roundT(mx::add(p, one))));
      return wrap(mx::where(mx::less_equal(x, typed(0.0f)), neg, sdTanhNonNegative(x)));
    }
    // sd_tanh<float>: sign * neu_tanh with p = pow((float)M_E, -|x| * 2) and
    // (1 - p) / (1 + p); a zero input returns itself (copysign keeps -0).
    if (x.dtype() != mx::float32) return nullptr;
    auto one = typed(1.0f);
    auto p = mx::power(typed(2.718281828459045f), mx::multiply(mx::negative(mx::abs(x)), typed(2.0f)));
    auto mag = mx::divide(mx::subtract(one, p), mx::add(one, p));
    auto signedMag = mx::where(mx::less(x, typed(0.0f)), mx::negative(mag), mag);
    return wrap(mx::where(mx::equal(x, typed(0.0f)), x, signedMag));
  }
  if (op == "erf") return wrap(mx::erf(x));
  // sd_sigmoid with sd_exp's clamp (mx::sigmoid is unclamped).
  if (op == "sigmoid" || op == "logistic") return wrap(sdSigmoid(x));

  // ReLU family. scalar::RELU(x, cutoff): x < cutoff ? cutoff : x, so NaN passes
  // through; scalar::RELU6 then takes r < 6 ? r : 6, which maps NaN to 6.
  if (op == "relu" || op == "relu6") {
    auto cutoff = typed(scalarOperand);
    auto relu = mx::where(mx::less(x, cutoff), cutoff, x);
    if (op == "relu") return wrap(std::move(relu));
    auto six = typed(6.0);
    return wrap(mx::where(mx::less(relu, six), relu, six));
  }
  if (op == "leakyrelu") {
    // scalar::LeakyRELU(x, alpha): x < 0 ? alpha * x : x, alpha stored as T.
    auto alpha = typed(scalarOperand);
    return wrap(mx::where(mx::less(x, typed(0.0)), mx::multiply(alpha, x), x));
  }
  if (op == "elu") {
    // sd_elu: x >= 0 ? x : alpha * sd_expm1(x), alpha = tArg 0 (elu.cpp default 1).
    auto neg = mx::multiply(typed(scalarOperand), sdExpm1(x));
    return wrap(mx::where(mx::greater_equal(x, typed(0.0)), x, neg));
  }
  if (op == "selu") {
    // ops.h SELU: x > 0 ? L * x : L * (A * sd_expm1(x)).
    float lambda = 1.0507009873554804934193349852946f;
    float alphaVal = 1.6732632423543772848170429916717f;
    auto pos = mx::multiply(typed(lambda), x);
    auto neg = mx::multiply(typed(lambda), mx::multiply(typed(alphaVal), sdExpm1(x)));
    return wrap(mx::where(mx::greater(x, typed(0.0f)), pos, neg));
  }
  if (op == "gelu") {
    // GELU (ops.h): d1 * sd_sigmoid<X, X>((X)1.702f * d1), each product a T.
    // The tanh form is PreciseGELU, a different op.
    auto scaled = mx::multiply(typed(1.702f), x);
    return wrap(narrow(mx::multiply(wide(x), wide(sdSigmoid(scaled)))));
  }
  if (op == "softplus") return wrap(sdSoftplus(x));
  if (op == "logsigmoid") {
    // AggregateType<T> throughout: HALF/BFLOAT16 have no capped/stored exp intermediate.
    // Do not take log of a rounded sigmoid (it becomes zero in the positive tail).
    auto expNeg = mx::exp(clampExpArg(mx::negative(wide(x))));
    return wrap(narrow(mx::negative(mx::log1p(expNeg))));
  }
  if (op == "swish" || op == "silu") {
    // Swish (ops.h): AccT x * sd_sigmoid<AccT>(x), one narrowing to the storage type.
    auto w = wide(x);
    return wrap(narrow(mx::multiply(w, sdSigmoidWide(w))));
  }
  if (op == "mish") {
    // ops.h Mish: d1 * sd_tanh<X, X>(sd_softplus<X, X>(d1)); softplus is >= +0 or NaN.
    return wrap(narrow(mx::multiply(wide(x), wide(sdTanhNonNegative(sdSoftplus(x))))));
  }
  if (op == "log1p") return wrap(sdLog1p(x));
  if (op == "expm1") return wrap(sdExpm1(x));
  if (op == "isnan") return wrap(mx::isnan(x));
  if (op == "isinf") return wrap(mx::isinf(x));
  if (op == "clipbyvalue") {
    // clipByValue: x > right ? right : (x < left ? left : x), bounds stored as T.
    // Admission guarantees the (left, right) tArgs with left < right.
    if (numTArgs < 2 || tArgs == nullptr) return nullptr;
    auto left = typed(tArgs[0]);
    auto right = typed(tArgs[1]);
    return wrap(mx::where(mx::greater(x, right), right, mx::where(mx::less(x, left), left, x)));
  }
  // sd_softsign: x / (1 + sd_abs(x)), each step a T.
  if (op == "softsign") {
    return wrap(mx::divide(x, mx::add(typed(1.0), mx::abs(x))));
  }
  if (op == "hardsigmoid") {
    // transform::HardSigmoid takes no arguments: sd_min(1, sd_max(0, 0.2f * x + 0.5f))
    // in T. sd_max(0, v) = 0 > v ? 0 : v and sd_min(1, m) = 1 < m ? 1 : m, so NaN
    // propagates. FLOAT32 parity assumes the host compiler does not contract the
    // affine part into an fma (16-bit T rounds each operator).
    auto affine = mx::add(mx::multiply(typed(0.2f), x), typed(0.5f));
    auto lower = mx::where(mx::less(affine, typed(0.0)), typed(0.0), affine);
    return wrap(mx::where(mx::greater(lower, typed(1.0)), typed(1.0), lower));
  }
  if (op == "hardtanh") {
    // transform::HardTanh takes no arguments: x < -1 ? -1 : (x > 1 ? 1 : x).
    auto negOne = typed(-1.0);
    auto one = typed(1.0);
    return wrap(mx::where(mx::less(x, negOne), negOne, mx::where(mx::greater(x, one), one, x)));
  }
  // Legacy scalar ops: the second operand is tArg 0 stored as T (no default).
  if (op == "addscalar") return wrap(mx::add(x, typed(scalarOperand)));
  if (op == "subtractscalar") return wrap(mx::subtract(x, typed(scalarOperand)));
  if (op == "multiplyscalar") return wrap(mx::multiply(x, typed(scalarOperand)));
  if (op == "dividescalar") return wrap(mx::divide(x, typed(scalarOperand)));
  if (op == "rsub_scalar") return wrap(mx::subtract(typed(scalarOperand), x));
  if (op == "rdiv_scalar") return wrap(mx::divide(typed(scalarOperand), x));
  // fused_gelu: fast GELU approximation x * sigmoid(1.702 * x)
  if (op == "fusedgelu") {
    // GELU (ops.h): d1 * sd_sigmoid<X, X>((X)1.702f * d1), each product a T.
    auto scaled = mx::multiply(typed(1.702f), x);
    return wrap(narrow(mx::multiply(wide(x), wide(sdSigmoid(scaled)))));
  }
  // thresholdRelu helper: x > (T)theta ? x : 0, theta = tArg 0 (default 0).
  if (op == "thresholdedrelu") {
    return wrap(mx::where(mx::greater(x, typed(scalarOperand)), x, typed(0.0)));
  }

  DSP_DIAG(FALLBACK, "MlxIRBuilder: unsupported unary op '%s'", opName.c_str());
  return nullptr;
}

std::shared_ptr<void> MlxIRBuilder::emitComparisonOp(const std::string& opName,
                                                       const std::shared_ptr<void>& lhs,
                                                       const std::shared_ptr<void>& rhs) {
  auto& a = unwrap(lhs);
  auto& b = unwrap(rhs);
  std::string op = mlxOpKey(opName);

  if (op == "greater" || op == "greaterthan") return wrap(mx::greater(a, b));
  if (op == "less" || op == "lessthan") return wrap(mx::less(a, b));
  if (op == "greaterequal" || op == "greaterthanorequal") return wrap(mx::greater_equal(a, b));
  if (op == "lessequal" || op == "lessthanorequal") return wrap(mx::less_equal(a, b));
  if (op == "equals" || op == "equal") return wrap(mx::equal(a, b));
  if (op == "notequals" || op == "notequal") return wrap(mx::not_equal(a, b));

  DSP_DIAG(FALLBACK, "MlxIRBuilder: unsupported comparison op '%s'", opName.c_str());
  return nullptr;
}

std::shared_ptr<void> MlxIRBuilder::emitLogicalOp(const std::string& opName,
                                                    const std::shared_ptr<void>& lhs,
                                                    const std::shared_ptr<void>& rhs) {
  auto& a = unwrap(lhs);
  std::string op = mlxOpKey(opName);

  if (op == "booleanand" || op == "and" || op == "logicaland") {
    return wrap(mx::logical_and(a, unwrap(rhs)));
  }
  if (op == "booleanor" || op == "or" || op == "logicalor") {
    return wrap(mx::logical_or(a, unwrap(rhs)));
  }
  if (op == "booleannot" || op == "not" || op == "logicalnot" || op == "boolnot") {
    return wrap(mx::logical_not(a));
  }
  if (op == "booleanxor" || op == "xor" || op == "logicalxor") {
    auto orResult = mx::logical_or(a, unwrap(rhs));
    auto andResult = mx::logical_and(a, unwrap(rhs));
    return wrap(mx::logical_and(orResult, mx::logical_not(andResult)));
  }

  DSP_DIAG(FALLBACK, "MlxIRBuilder: unsupported logical op '%s'", opName.c_str());
  return nullptr;
}

std::shared_ptr<void> MlxIRBuilder::emitTernaryOp(const std::string& opName,
                                                    const std::shared_ptr<void>& cond,
                                                    const std::shared_ptr<void>& ifTrue,
                                                    const std::shared_ptr<void>& ifFalse) {
  return wrap(mx::where(unwrap(cond), unwrap(ifTrue), unwrap(ifFalse)));
}

std::shared_ptr<void> MlxIRBuilder::emitIdentityOp(const std::shared_ptr<void>& input) {
  return input;
}

std::shared_ptr<void> MlxIRBuilder::emitCastOp(const std::shared_ptr<void>& input,
                                                 sd::DataType targetType) {
  auto& x = unwrap(input);
  auto dtype = sdTypeToMlxDtypeInternal(targetType);
  return wrap(mx::astype(x, dtype));
}

// ═══════════════════════════════════════════════════════════════════════════
// Phase 2: Reduction emit helpers
// ═══════════════════════════════════════════════════════════════════════════

std::shared_ptr<void> MlxIRBuilder::emitReductionOp(const std::string& opName,
                                                      const std::shared_ptr<void>& input,
                                                      const LongType* iArgs, int numIArgs,
                                                      bool keepDims) {
  auto& x = unwrap(input);
  std::string op = mlxOpKey(opName);

  // Build axes vector from iArgs
  std::vector<int> axes;
  if (numIArgs > 0 && iArgs) {
    for (int i = 0; i < numIArgs; i++) {
      axes.push_back(static_cast<int>(iArgs[i]));
    }
  }
  // Empty axes = reduce all dimensions

  // reduce_sum / sum
  if (op == "reducesum" || op == "sum" || op == "reducesumbp") {
    if (axes.empty()) return wrap(mx::sum(x, keepDims));
    return wrap(mx::sum(x, axes, keepDims));
  }
  // reduce_max / max
  if (op == "reducemax" || op == "max" || op == "reduceamax") {
    if (axes.empty()) return wrap(mx::max(x, keepDims));
    return wrap(mx::max(x, axes, keepDims));
  }
  // reduce_min / min
  if (op == "reducemin" || op == "min" || op == "reduceamin") {
    if (axes.empty()) return wrap(mx::min(x, keepDims));
    return wrap(mx::min(x, axes, keepDims));
  }
  // reduce_mean / mean
  if (op == "reducemean" || op == "mean") {
    if (axes.empty()) return wrap(mx::mean(x, keepDims));
    return wrap(mx::mean(x, axes, keepDims));
  }
  // reduce_prod / prod
  if (op == "reduceprod" || op == "prod") {
    if (axes.empty()) return wrap(mx::prod(x, keepDims));
    return wrap(mx::prod(x, axes, keepDims));
  }
  // reduce_variance / variance
  if (op == "reducevariance" || op == "variance") {
    if (axes.empty()) return wrap(mx::var(x, keepDims));
    return wrap(mx::var(x, axes, keepDims));
  }
  // reduce_stdev / stdev
  if (op == "reducestdev" || op == "stdev") {
    if (axes.empty()) {
      auto v = mx::var(x, keepDims);
      return wrap(mx::sqrt(v));
    }
    auto v = mx::var(x, axes, keepDims);
    return wrap(mx::sqrt(v));
  }
  // reduce_norm1 / norm1
  if (op == "reducenorm1" || op == "norm1") {
    auto absX = mx::abs(x);
    if (axes.empty()) return wrap(mx::sum(absX, keepDims));
    return wrap(mx::sum(absX, axes, keepDims));
  }
  // reduce_norm2 / norm2
  if (op == "reducenorm2" || op == "norm2") {
    auto sq = mx::square(x);
    if (axes.empty()) return wrap(mx::sqrt(mx::sum(sq, keepDims)));
    return wrap(mx::sqrt(mx::sum(sq, axes, keepDims)));
  }
  // reduce_logsumexp / logsumexp
  if (op == "reducelogsumexp" || op == "logsumexp") {
    if (axes.empty()) return wrap(mx::logsumexp(x, keepDims));
    return wrap(mx::logsumexp(x, axes, keepDims));
  }
  // argmax
  if (op == "argmax") {
    int axis = (numIArgs > 0 && iArgs) ? static_cast<int>(iArgs[0]) : 0;
    return wrap(mx::argmax(x, axis, keepDims));
  }
  // argmin
  if (op == "argmin") {
    int axis = (numIArgs > 0 && iArgs) ? static_cast<int>(iArgs[0]) : 0;
    return wrap(mx::argmin(x, axis, keepDims));
  }
  // normmax: infinity norm = max(|x|)
  if (op == "normmax") {
    auto absX = mx::abs(x);
    if (axes.empty()) return wrap(mx::max(absX, keepDims));
    return wrap(mx::max(absX, axes, keepDims));
  }

  // cumsum: cumulative sum along axis
  if (op == "cumsum") {
    int axis = (numIArgs > 0 && iArgs) ? static_cast<int>(iArgs[0]) : 0;
    bool exclusive = (numIArgs > 1 && iArgs) ? (iArgs[1] != 0) : false;
    bool reverse = (numIArgs > 2 && iArgs) ? (iArgs[2] != 0) : false;
    return wrap(mx::cumsum(x, axis, reverse, !exclusive));
  }

  // cumprod: cumulative product along axis
  if (op == "cumprod") {
    int axis = (numIArgs > 0 && iArgs) ? static_cast<int>(iArgs[0]) : 0;
    bool exclusive = (numIArgs > 1 && iArgs) ? (iArgs[1] != 0) : false;
    bool reverse = (numIArgs > 2 && iArgs) ? (iArgs[2] != 0) : false;
    return wrap(mx::cumprod(x, axis, reverse, !exclusive));
  }

  // top_k stays native. Its contract (helpers/top_k.h) is two outputs, values and INT64
  // indices, ordered by value with ties to the lower index (sorted) or by index (unsorted);
  // mx::topk returns only values, in an unspecified order, with no tie rule.
  if (op == "topk") {
    DSP_DIAG(FALLBACK, "MlxIRBuilder: top_k has no MLX lowering with indices and the tie rule");
    return nullptr;
  }

  // mean_square: mean(x^2) along last dim — building block for RMS norm
  if (op == "meansquare") {
    auto sq = mx::square(x);
    std::vector<int> lastAxis = {-1};
    return wrap(mx::mean(sq, lastAxis, keepDims));
  }

  DSP_DIAG(FALLBACK, "MlxIRBuilder: unsupported reduction op '%s'", opName.c_str());
  return nullptr;
}

// ═══════════════════════════════════════════════════════════════════════════
// Phase 2: Matmul emit helpers
// ═══════════════════════════════════════════════════════════════════════════

std::shared_ptr<void> MlxIRBuilder::emitMatmulOp(const std::string& opName,
                                                   const std::vector<std::shared_ptr<void>>& inputs,
                                                   const double* tArgs, int numTArgs,
                                                   const LongType* iArgs, int numIArgs) {
  std::string op = mlxOpKey(opName);

  if (inputs.size() < 2) {
    DSP_DIAG(COMPILE, "MlxIRBuilder: matmul needs >= 2 inputs, got %d", static_cast<int>(inputs.size()));
    return nullptr;
  }

  auto& a = unwrap(inputs[0]);
  auto& b = unwrap(inputs[1]);

  // matmul: alpha * op(x) op(y); isSlotContractSupported declined transZ, beta, SERIAL_FMA and alpha == 0
  if (op == "matmul" || op == "mmul") {
    // Check for transpositions from iArgs
    bool transA = (numIArgs > 0 && iArgs) ? (iArgs[0] != 0) : false;
    bool transB = (numIArgs > 1 && iArgs) ? (iArgs[1] != 0) : false;

    auto aT = transA ? mx::swapaxes(a, -2, -1) : a;
    auto bT = transB ? mx::swapaxes(b, -2, -1) : b;

    auto result = mx::matmul(aT, bT);

    // Alpha scaling, in the product's dtype (a float32 scalar would promote a half product)
    if (numTArgs > 0 && tArgs && tArgs[0] != 1.0) {
      result = mx::multiply(result, mx::array(static_cast<float>(tArgs[0]), result.dtype()));
    }

    return wrap(std::move(result));
  }

  // xw_plus_b: output = x @ w + b
  if (op == "xwplusb") {
    auto result = mx::matmul(a, b);
    if (inputs.size() >= 3) {
      result = mx::add(result, unwrap(inputs[2]));
    }
    return wrap(std::move(result));
  }

  // quantized_matmul: matmul with quantized weights
  // MLX supports mx::quantized_matmul natively for INT4/INT8 weights
  if (op == "quantizedmatmul") {
    // iArgs[0] = quant type (0=Q4_0, 1=Q4_1, 2=Q5_0, 3=Q5_1, 4=Q8_0)
    // iArgs[1] = transpose_a, iArgs[2] = transpose_b
    bool transA = (numIArgs > 1 && iArgs) ? (iArgs[1] != 0) : false;
    bool transB = (numIArgs > 2 && iArgs) ? (iArgs[2] != 0) : false;

    auto aT = transA ? mx::swapaxes(a, -2, -1) : a;
    auto bT = transB ? mx::swapaxes(b, -2, -1) : b;

    // If weights are already dequantized (float), just do regular matmul
    // Full quantized_matmul with scales/biases needs inputs[2]=scales, inputs[3]=biases
    if (inputs.size() >= 4) {
      // Use MLX quantized matmul: x @ dequantize(w, scales, biases)
      auto& scales = unwrap(inputs[2]);
      auto& biases = unwrap(inputs[3]);
      int groupSize = (numIArgs > 3 && iArgs) ? static_cast<int>(iArgs[3]) : 64;
      int bits = (numIArgs > 4 && iArgs) ? static_cast<int>(iArgs[4]) : 4;
      // Dequantize and matmul (MLX fuses this internally)
      auto wDequant = mx::dequantize(bT, scales, biases, groupSize, bits);
      return wrap(mx::matmul(aT, wDequant));
    }

    // Fallback: regular matmul (weights already float)
    return wrap(mx::matmul(aT, bT));
  }

  DSP_DIAG(FALLBACK, "MlxIRBuilder: unsupported matmul op '%s'", opName.c_str());
  return nullptr;
}

// ═══════════════════════════════════════════════════════════════════════════
// Phase 2: Normalization emit helpers
// ═══════════════════════════════════════════════════════════════════════════

std::shared_ptr<void> MlxIRBuilder::emitNormalizationOp(const std::string& opName,
                                                          const std::vector<std::shared_ptr<void>>& inputs,
                                                          const LongType* iArgs, int numIArgs,
                                                          const double* tArgs, int numTArgs) {
  if (inputs.empty()) return nullptr;
  auto& x = unwrap(inputs[0]);
  std::string op = mlxOpKey(opName);

  // softmax
  if (op == "softmax") {
    int axis = (numIArgs > 0 && iArgs) ? static_cast<int>(iArgs[0]) : -1;
    return wrap(mx::softmax(x, axis));
  }

  // log_softmax
  if (op == "logsoftmax") {
    int axis = (numIArgs > 0 && iArgs) ? static_cast<int>(iArgs[0]) : -1;
    // log_softmax(x) = x - logsumexp(x, axis, keepdims=true)
    auto lse = mx::logsumexp(x, std::vector<int>{axis}, true);
    return wrap(mx::subtract(x, lse));
  }

  // layer_norm: uses mlx::core::fast::layer_norm for optimized Metal kernel.
  // layer_norm.cpp hardcodes epsilon 1e-5 and takes no tArgs; fused_layer_norm
  // reads tArg 0 (default 1e-5), narrowed to fast::layer_norm's float epsilon.
  // Admission limits layer_norm to the last axis with the gain on that axis.
  if (op == "layernorm" || op == "fusedlayernorm") {
    float eps = 1e-5f;
    if (op == "fusedlayernorm" && numTArgs > 0 && tArgs) eps = static_cast<float>(tArgs[0]);

    // Use MLX fast layer_norm: accumulates in higher precision
    if (inputs.size() >= 3) {
      auto result = mx::fast::layer_norm(x, unwrap(inputs[1]), unwrap(inputs[2]), eps);
      return wrap(std::move(result));
    } else if (inputs.size() >= 2) {
      // weight only, no bias
      auto result = mx::fast::layer_norm(x, unwrap(inputs[1]), std::nullopt, eps);
      return wrap(std::move(result));
    } else {
      // No weight/bias
      auto result = mx::fast::layer_norm(x, std::nullopt, std::nullopt, eps);
      return wrap(std::move(result));
    }
  }

  // rms_norm: uses mlx::core::fast::rms_norm for optimized Metal kernel
  if (op == "rmsnorm") {
    float eps = (numTArgs > 0 && tArgs) ? static_cast<float>(tArgs[0]) : 1e-5f;

    // Use MLX fast rms_norm: accumulates in higher precision
    if (inputs.size() >= 2) {
      auto result = mx::fast::rms_norm(x, unwrap(inputs[1]), eps);
      return wrap(std::move(result));
    } else {
      // rmsNorm_ without gamma: AccT (float for every admitted storage type)
      // x * (1 / sqrt(sumSq / n + eps)), narrowed once to the input dtype.
      const bool halfStorage = x.dtype() == mx::float16 || x.dtype() == mx::bfloat16;
      if (x.dtype() != mx::float32 && !halfStorage) return nullptr;
      auto w = halfStorage ? mx::astype(x, mx::float32) : x;
      if (w.ndim() < 1) return nullptr;
      const int rowLen = w.shape().back();
      auto sumSq = mx::sum(mx::square(w), std::vector<int>{-1}, true);
      auto meanSq = mx::divide(sumSq, mx::array(static_cast<float>(rowLen), mx::float32));
      auto denom = mx::sqrt(mx::add(meanSq, mx::array(eps, mx::float32)));
      auto result = mx::multiply(w, mx::divide(mx::array(1.0f, mx::float32), denom));
      return wrap(halfStorage ? mx::astype(result, x.dtype()) : std::move(result));
    }
  }

  // batchnorm and normalize_moments are rejected by isMlxMappable.
  DSP_DIAG(FALLBACK, "MlxIRBuilder: unsupported normalization op '%s'", opName.c_str());
  return nullptr;
}

// ═══════════════════════════════════════════════════════════════════════════
// Phase 2: Shape manipulation emit helpers
// ═══════════════════════════════════════════════════════════════════════════

std::shared_ptr<void> MlxIRBuilder::emitShapeManipOp(const std::string& opName,
                                                       const std::shared_ptr<void>& input,
                                                       const LongType* iArgs, int numIArgs,
                                                       NDArray* outputArr) {
  auto& x = unwrap(input);
  std::string op = mlxOpKey(opName);

  // reshape
  if (op == "reshape") {
    if (!outputArr) return nullptr;
    auto rank = outputArr->rankOf();
    std::vector<int> newShape(rank);
    for (int i = 0; i < rank; i++) {
      newShape[i] = static_cast<int>(outputArr->sizeAt(i));
    }
    return wrap(mx::reshape(x, newShape));
  }

  // permute / transpose
  if (op == "permute" || op == "transpose") {
    if (numIArgs > 0 && iArgs) {
      std::vector<int> axes(numIArgs);
      for (int i = 0; i < numIArgs; i++) {
        axes[i] = static_cast<int>(iArgs[i]);
      }
      return wrap(mx::transpose(x, axes));
    }
    // No axes specified: reverse all dimensions
    return wrap(mx::transpose(x));
  }

  // expand_dims
  if (op == "expanddims") {
    int axis = (numIArgs > 0 && iArgs) ? static_cast<int>(iArgs[0]) : 0;
    return wrap(mx::expand_dims(x, axis));
  }

  // squeeze
  if (op == "squeeze") {
    if (numIArgs > 0 && iArgs) {
      std::vector<int> axes(numIArgs);
      for (int i = 0; i < numIArgs; i++) {
        axes[i] = static_cast<int>(iArgs[i]);
      }
      return wrap(mx::squeeze(x, axes));
    }
    return wrap(mx::squeeze(x));
  }

  // flatten / flatten_2d
  if (op == "flatten" || op == "flatten2d") {
    return wrap(mx::flatten(x));
  }

  // transpose (explicit, same as permute)
  if (op == "transpose") {
    if (numIArgs > 0 && iArgs) {
      std::vector<int> axes(numIArgs);
      for (int i = 0; i < numIArgs; i++) {
        axes[i] = static_cast<int>(iArgs[i]);
      }
      return wrap(mx::transpose(x, axes));
    }
    return wrap(mx::transpose(x));
  }

  // triu: upper triangular
  if (op == "triu") {
    int k = (numIArgs > 0 && iArgs) ? static_cast<int>(iArgs[0]) : 0;
    return wrap(mx::triu(x, k));
  }

  DSP_DIAG(FALLBACK, "MlxIRBuilder: unsupported shape manipulation op '%s'", opName.c_str());
  return nullptr;
}

// ═══════════════════════════════════════════════════════════════════════════
// Phase 2: Data movement emit helpers
// ═══════════════════════════════════════════════════════════════════════════

std::shared_ptr<void> MlxIRBuilder::emitDataMovementOp(const std::string& opName,
                                                         const std::vector<std::shared_ptr<void>>& inputs,
                                                         const LongType* iArgs, int numIArgs,
                                                         const double* tArgs, int numTArgs,
                                                         NDArray* outputArr) {
  if (inputs.empty()) return nullptr;
  std::string op = mlxOpKey(opName);

  // gather
  if (op == "gather" || op == "gathernd") {
    if (inputs.size() < 2) return nullptr;
    auto& data = unwrap(inputs[0]);
    auto& indices = unwrap(inputs[1]);
    const int dataRank = static_cast<int>(data.ndim());
    auto indicesInt = mx::astype(indices, mx::int32);

    // Gather-family index contract (shared with the native CPU/CUDA helpers and
    // the Vulkan/MLIR/OpenVINO lowerings): every index is CLAMPED into
    // [0, dim - 1] per axis; negative indices are NOT wrapped. mx::take wraps
    // negative indices and does not bound positive ones, so clamp first.
    if (op == "gathernd") {
      // out[t, ...] = data[clamp(idx[t, 0]), ..., clamp(idx[t, depth-1]), ...]
      // (native gather_nd has no batch dims). Linearize the clamped leading
      // coordinates and take rows of data reshaped to [prod(leading), rest...].
      if (indices.ndim() < 1) return nullptr;
      const int depth = static_cast<int>(indices.shape().back());
      if (depth < 1 || depth > dataRank) return nullptr;
      std::vector<int32_t> highest(depth), strides(depth);
      int32_t leadingCount = 1;
      for (int d = depth - 1; d >= 0; d--) {
        const int32_t dim = static_cast<int32_t>(data.shape()[d]);
        if (dim <= 0) return nullptr;
        highest[d] = dim - 1;
        strides[d] = leadingCount;
        leadingCount *= dim;
      }
      auto highestArr = mx::array(highest.data(), {depth}, mx::int32);
      auto stridesArr = mx::array(strides.data(), {depth}, mx::int32);
      auto clamped = mx::clip(indicesInt, mx::array(0), highestArr);
      auto linear = mx::sum(mx::multiply(clamped, stridesArr), -1);
      auto flatShape = data.shape();
      flatShape.erase(flatShape.begin(), flatShape.begin() + depth);
      flatShape.insert(flatShape.begin(), leadingCount);
      return wrap(mx::take(mx::reshape(data, flatShape), linear, 0));
    }

    int axis = (numIArgs > 0 && iArgs) ? static_cast<int>(iArgs[0]) : 0;
    if (axis < 0) axis += dataRank;
    if (axis < 0 || axis >= dataRank) return nullptr;
    const int axisDim = static_cast<int>(data.shape()[axis]);
    if (axisDim <= 0) return nullptr;
    auto clamped = mx::clip(indicesInt, mx::array(0), mx::array(axisDim - 1));
    return wrap(mx::take(data, clamped, axis));
  }

  // concat
  if (op == "concat" || op == "concatbp") {
    int axis = (numIArgs > 0 && iArgs) ? static_cast<int>(iArgs[0]) : 0;
    std::vector<mx::array> arrays;
    for (auto& inp : inputs) {
      arrays.push_back(unwrap(inp));
    }
    return wrap(mx::concatenate(arrays, axis));
  }

  // stack
  if (op == "stack") {
    int axis = (numIArgs > 0 && iArgs) ? static_cast<int>(iArgs[0]) : 0;
    std::vector<mx::array> arrays;
    for (auto& inp : inputs) {
      arrays.push_back(unwrap(inp));
    }
    return wrap(mx::stack(arrays, axis));
  }

  // split / split_v
  if (op == "split" || op == "splitv") {
    auto& data = unwrap(inputs[0]);
    int axis = (numIArgs > 0 && iArgs) ? static_cast<int>(iArgs[0]) : 0;

    if (op == "split" && numIArgs > 1) {
      int numSplits = static_cast<int>(iArgs[1]);
      auto splits = mx::split(data, numSplits, axis);
      // Return the first split for single-output slot (multi-output handled at buildGraph level)
      if (!splits.empty()) return wrap(std::move(splits[0]));
    }

    // split_v: variable-size splits from iArgs
    if (numIArgs > 1) {
      std::vector<int> indices;
      int cumSum = 0;
      for (int i = 1; i < numIArgs; i++) {
        cumSum += static_cast<int>(iArgs[i]);
        indices.push_back(cumSum);
      }
      auto splits = mx::split(data, indices, axis);
      if (!splits.empty()) return wrap(std::move(splits[0]));
    }

    return nullptr;
  }

  // tile
  if (op == "tile") {
    auto& data = unwrap(inputs[0]);
    if (numIArgs > 0 && iArgs) {
      std::vector<int> reps(numIArgs);
      for (int i = 0; i < numIArgs; i++) {
        reps[i] = static_cast<int>(iArgs[i]);
      }
      return wrap(mx::tile(data, reps));
    }
    // If reps from second input
    if (inputs.size() >= 2) {
      // Evaluate the reps array to get values
      auto& repsArr = unwrap(inputs[1]);
      mx::eval(repsArr);
      auto repsData = repsArr.data<int32_t>();
      int ndim = static_cast<int>(repsArr.size());
      std::vector<int> reps(ndim);
      for (int i = 0; i < ndim; i++) reps[i] = repsData[i];
      return wrap(mx::tile(data, reps));
    }
    return nullptr;
  }

  // strided_slice
  if (op == "stridedslice") {
    auto& data = unwrap(inputs[0]);
    // iArgs layout: [begin0, begin1, ..., end0, end1, ..., strides0, strides1, ...]
    int rank = static_cast<int>(data.ndim());
    if (numIArgs < rank * 3) {
      DSP_DIAG(SHAPE, "MlxIRBuilder: strided_slice needs 3*rank iArgs, got %d for rank %d",
                numIArgs, rank);
      return nullptr;
    }

    std::vector<int> starts(rank), stops(rank), strides(rank);
    for (int i = 0; i < rank; i++) {
      starts[i] = static_cast<int>(iArgs[i]);
      stops[i] = static_cast<int>(iArgs[rank + i]);
      strides[i] = static_cast<int>(iArgs[2 * rank + i]);
    }

    return wrap(mx::slice(data, starts, stops, strides));
  }

  // scatter_nd family stays native. The contract (helpers::scatterND): scatter_nd takes
  // (indices, updates, shape) and adds into zeros, scatter_nd_add/_sub accumulate every
  // duplicate onto the input, scatter_nd_update keeps the last duplicate, and any index row
  // outside the output is skipped. MLX scatter leaves duplicate order unspecified and does not
  // skip out-of-range rows, so no MLX lowering reproduces it.
  if (op == "scatternd" || op == "scatterndupdate" || op == "scatterndadd" || op == "scatterndsub") {
    DSP_DIAG(FALLBACK, "MlxIRBuilder: '%s' has no MLX lowering with the scatterND contract", opName.c_str());
    return nullptr;
  }

  // embedding_lookup: table[indices] via mx::take
  if (op == "embeddinglookup") {
    // Single-table mode only: with more than two inputs, input 1 is a partition
    // table rather than the ids, so the multi-partition mode stays native.
    if (inputs.size() != 2) return nullptr;
    auto& table = unwrap(inputs[0]);
    auto& indices = unwrap(inputs[1]);
    if (table.ndim() < 1) return nullptr;
    const int rows = static_cast<int>(table.shape()[0]);
    if (rows <= 0) return nullptr;
    // Row ids are clamped into [0, rows - 1] (no wrap), matching the native op.
    auto indicesInt = mx::astype(indices, mx::int32);
    auto clamped = mx::clip(indicesInt, mx::array(0), mx::array(rows - 1));
    return wrap(mx::take(table, clamped, 0));
  }

  // repeat: replicate array elements along axis
  if (op == "repeat") {
    auto& data = unwrap(inputs[0]);
    if (numIArgs >= 2 && iArgs) {
      int repeats = static_cast<int>(iArgs[0]);
      int axis = static_cast<int>(iArgs[1]);
      return wrap(mx::repeat(data, repeats, axis));
    } else if (numIArgs >= 1 && iArgs) {
      int repeats = static_cast<int>(iArgs[0]);
      return wrap(mx::repeat(data, repeats));
    }
    return nullptr;
  }

  // pad: add padding to array
  if (op == "pad") {
    if (inputs.size() < 2) return nullptr;
    auto& data = unwrap(inputs[0]);
    // padding spec from second input (Nx2 array of [before, after] per dim)
    auto& padSpec = unwrap(inputs[1]);
    mx::eval(padSpec);

    int ndim = static_cast<int>(data.ndim());
    std::vector<std::pair<int, int>> padWidths;
    padWidths.reserve(ndim);
    auto padData = padSpec.data<int32_t>();
    for (int i = 0; i < ndim; i++) {
      padWidths.emplace_back(padData[2 * i], padData[2 * i + 1]);
    }

    // Pad mode from iArgs[0]: 0=constant, 1=reflect, 2=edge
    float padValue = (numTArgs > 0 && tArgs) ? static_cast<float>(tArgs[0]) : 0.0f;
    return wrap(mx::pad(data, padWidths, mx::array(padValue)));
  }

  // slice: extract sub-tensor (simpler than strided_slice)
  if (op == "slice") {
    auto& data = unwrap(inputs[0]);
    int rank = static_cast<int>(data.ndim());
    if (numIArgs < rank * 2) return nullptr;

    std::vector<int> starts(rank), sizes(rank);
    for (int i = 0; i < rank; i++) {
      starts[i] = static_cast<int>(iArgs[i]);
      sizes[i] = static_cast<int>(iArgs[rank + i]);
    }
    // Convert sizes to stops
    std::vector<int> stops(rank);
    for (int i = 0; i < rank; i++) {
      stops[i] = starts[i] + sizes[i];
    }
    return wrap(mx::slice(data, starts, stops));
  }

  // kv_cache_update: copy new K/V into cache at position offset
  if (op == "kvcacheupdate") {
    // inputs: [key_cache, value_cache, new_keys, new_values]
    // iArgs[0] = start position
    if (inputs.size() < 4) return nullptr;
    // Return updated key cache — actual in-place update done at execution level
    // For MLX lazy graph, concatenate or slice-assign
    auto& cache = unwrap(inputs[0]);
    auto& newKV = unwrap(inputs[2]);
    int startPos = (numIArgs > 0 && iArgs) ? static_cast<int>(iArgs[0]) : 0;
    int newLen = newKV.shape(1);  // seq_len dimension

    // Slice: cache[:, startPos:startPos+newLen, :, :] = newKV
    // MLX doesn't have slice_update, so concatenate old prefix + new + old suffix
    if (startPos == 0) {
      // Replacing from beginning
      auto suffix = mx::slice(cache, {0, newLen}, {cache.shape(0), cache.shape(1)});
      return wrap(mx::concatenate({newKV, suffix}, 1));
    }
    auto prefix = mx::slice(cache, {0, 0}, {cache.shape(0), startPos});
    int endPos = startPos + newLen;
    if (endPos < cache.shape(1)) {
      auto suffix = mx::slice(cache, {0, endPos}, {cache.shape(0), cache.shape(1)});
      return wrap(mx::concatenate({prefix, newKV, suffix}, 1));
    }
    return wrap(mx::concatenate({prefix, newKV}, 1));
  }

  // kv_scatter: scatter KV pairs into cache
  if (op == "kvscatter") {
    if (inputs.size() < 2) return nullptr;
    // Fall through to native — complex scatter semantics
    return nullptr;
  }

  DSP_DIAG(FALLBACK, "MlxIRBuilder: unsupported data movement op '%s'", opName.c_str());
  return nullptr;
}

// ═══════════════════════════════════════════════════════════════════════════
// Phase 2: Constant generation emit helpers
// ═══════════════════════════════════════════════════════════════════════════

std::shared_ptr<void> MlxIRBuilder::emitConstantGenOp(const std::string& opName,
                                                        const std::vector<std::shared_ptr<void>>& inputs,
                                                        const double* tArgs, int numTArgs,
                                                        const LongType* iArgs, int numIArgs,
                                                        NDArray* outputArr) {
  std::string op = mlxOpKey(opName);

  if (!outputArr) {
    DSP_DIAG(COMPILE, "MlxIRBuilder: constant gen op '%s' needs output array for shape", opName.c_str());
    return nullptr;
  }

  auto rank = outputArr->rankOf();
  std::vector<int> shape(rank);
  for (int i = 0; i < rank; i++) {
    shape[i] = static_cast<int>(outputArr->sizeAt(i));
  }
  auto dtype = sdTypeToMlxDtypeInternal(outputArr->dataType());

  // zeros_like / zeros_as / zeroslike
  if (op == "zeroslike" || op == "zerosas") {
    return wrap(mx::zeros(shape, dtype));
  }

  // ones_like / ones_as / oneslike
  if (op == "oneslike" || op == "onesas") {
    return wrap(mx::ones(shape, dtype));
  }

  // create (fill with zero by default)
  if (op == "create") {
    return wrap(mx::zeros(shape, dtype));
  }

  // set_scalar: fill with tArgs[0]
  if (op == "setscalar") {
    float val = (numTArgs > 0 && tArgs) ? static_cast<float>(tArgs[0]) : 0.0f;
    return wrap(mx::full(shape, mx::array(val), dtype));
  }

  // range: start, stop, step from tArgs
  if (op == "range") {
    float start = (numTArgs > 0 && tArgs) ? static_cast<float>(tArgs[0]) : 0.0f;
    float stop = (numTArgs > 1 && tArgs) ? static_cast<float>(tArgs[1]) : 1.0f;
    float step = (numTArgs > 2 && tArgs) ? static_cast<float>(tArgs[2]) : 1.0f;
    return wrap(mx::arange(start, stop, step, dtype));
  }

  // shape_of: return the shape as an array
  if (op == "shapeof") {
    if (!inputs.empty()) {
      auto& x = unwrap(inputs[0]);
      auto xShape = x.shape();
      std::vector<int32_t> shapeVals(xShape.begin(), xShape.end());
      return wrap(mx::array(shapeVals.data(), {static_cast<int>(shapeVals.size())}, mx::int32));
    }
    return nullptr;
  }

  // min_max_datatype: return type limits
  if (op == "minmaxdatatype") {
    return wrap(mx::zeros(shape, dtype));
  }

  // eye: identity matrix
  if (op == "eye") {
    int n = shape.size() > 0 ? shape[0] : 1;
    int m = shape.size() > 1 ? shape[1] : n;
    return wrap(mx::eye(n, m, 0, dtype));
  }

  // linspace: evenly spaced values
  if (op == "linspace") {
    float start = (numTArgs > 0 && tArgs) ? static_cast<float>(tArgs[0]) : 0.0f;
    float stop = (numTArgs > 1 && tArgs) ? static_cast<float>(tArgs[1]) : 1.0f;
    int num = shape.size() > 0 ? shape[0] : 100;
    return wrap(mx::linspace(start, stop, num, dtype));
  }

  // fill: fill with value
  if (op == "fill") {
    float val = (numTArgs > 0 && tArgs) ? static_cast<float>(tArgs[0]) : 0.0f;
    return wrap(mx::full(shape, mx::array(val), dtype));
  }

  // onehot: one-hot encoding
  if (op == "onehot") {
    if (!inputs.empty()) {
      auto& indices = unwrap(inputs[0]);
      auto indicesInt = mx::astype(indices, mx::int32);
      int depth = (numIArgs > 0 && iArgs) ? static_cast<int>(iArgs[0]) : shape.back();
      // Build one-hot manually: eye(depth)[indices]
      auto eye = mx::eye(depth);
      return wrap(mx::take(eye, indicesInt, 0));
    }
    return nullptr;
  }

  DSP_DIAG(FALLBACK, "MlxIRBuilder: unsupported constant gen op '%s'", opName.c_str());
  return nullptr;
}

// ═══════════════════════════════════════════════════════════════════════════
// Phase 3: Convolution emit helpers
// ═══════════════════════════════════════════════════════════════════════════

std::shared_ptr<void> MlxIRBuilder::emitConvolutionOp(const std::string& opName,
                                                        const std::vector<std::shared_ptr<void>>& inputs,
                                                        const LongType* iArgs, int numIArgs,
                                                        NDArray* outputArr) {
  if (inputs.size() < 2) return nullptr;
  std::string op = mlxOpKey(opName);

  auto& input = unwrap(inputs[0]);
  auto& filter = unwrap(inputs[1]);

  // conv2d
  // libnd4j uses NCHW, MLX conv2d expects NHWC
  // iArgs: [kH, kW, sH, sW, pH, pW, dH, dW, isSameMode, isNCHW, wFormat]
  if (op == "conv2d") {
    int sH = (numIArgs > 2) ? static_cast<int>(iArgs[2]) : 1;
    int sW = (numIArgs > 3) ? static_cast<int>(iArgs[3]) : 1;
    int pH = (numIArgs > 4) ? static_cast<int>(iArgs[4]) : 0;
    int pW = (numIArgs > 5) ? static_cast<int>(iArgs[5]) : 0;
    int dH = (numIArgs > 6) ? static_cast<int>(iArgs[6]) : 1;
    int dW = (numIArgs > 7) ? static_cast<int>(iArgs[7]) : 1;
    bool isNCHW = (numIArgs > 9) ? (iArgs[9] != 0) : true;

    // Convert NCHW -> NHWC for MLX
    auto inputNHWC = isNCHW ? mx::transpose(input, {0, 2, 3, 1}) : input;

    // Filter: libnd4j OIHW -> MLX expects OHWI
    auto filterOHWI = mx::transpose(filter, {0, 2, 3, 1});

    // MLX conv2d with padding, stride, dilation
    auto result = mx::conv2d(inputNHWC, filterOHWI,
                              {sH, sW},     // stride
                              {pH, pW},     // padding
                              {dH, dW},     // dilation
                              1);           // groups

    // Add bias if present
    if (inputs.size() >= 3) {
      result = mx::add(result, unwrap(inputs[2]));
    }

    // Convert back NHWC -> NCHW if needed
    if (isNCHW) {
      result = mx::transpose(result, {0, 3, 1, 2});
    }

    return wrap(std::move(result));
  }

  // depthwise_conv2d
  if (op == "depthwiseconv2d") {
    int sH = (numIArgs > 2) ? static_cast<int>(iArgs[2]) : 1;
    int sW = (numIArgs > 3) ? static_cast<int>(iArgs[3]) : 1;
    int pH = (numIArgs > 4) ? static_cast<int>(iArgs[4]) : 0;
    int pW = (numIArgs > 5) ? static_cast<int>(iArgs[5]) : 0;
    int dH = (numIArgs > 6) ? static_cast<int>(iArgs[6]) : 1;
    int dW = (numIArgs > 7) ? static_cast<int>(iArgs[7]) : 1;
    bool isNCHW = (numIArgs > 9) ? (iArgs[9] != 0) : true;

    auto inputNHWC = isNCHW ? mx::transpose(input, {0, 2, 3, 1}) : input;
    int inChannels = inputNHWC.shape(-1);

    // Depthwise: groups = in_channels
    auto filterOHWI = mx::transpose(filter, {0, 2, 3, 1});

    auto result = mx::conv2d(inputNHWC, filterOHWI,
                              {sH, sW}, {pH, pW}, {dH, dW},
                              inChannels);

    if (inputs.size() >= 3) {
      result = mx::add(result, unwrap(inputs[2]));
    }
    if (isNCHW) {
      result = mx::transpose(result, {0, 3, 1, 2});
    }

    return wrap(std::move(result));
  }

  // conv3d: not yet optimized in MLX — decompose to 2D slices or fall back
  if (op == "conv3d") {
    DSP_DIAG(FALLBACK, "MlxIRBuilder: conv3d not yet implemented in MLX backend");
    return nullptr;
  }

  // im2col / col2im: helper ops
  // im2col: extract image patches into columns for matrix-multiply convolution
  // Input: NCHW [N, C, H, W] -> Output: [N, C*kH*kW, outH*outW]
  // iArgs: [kH, kW, sH, sW, pH, pW, dH, dW, isSameMode]
  if (op == "im2col") {
    int kH = (numIArgs > 0) ? static_cast<int>(iArgs[0]) : 3;
    int kW = (numIArgs > 1) ? static_cast<int>(iArgs[1]) : 3;
    int sH = (numIArgs > 2) ? static_cast<int>(iArgs[2]) : 1;
    int sW = (numIArgs > 3) ? static_cast<int>(iArgs[3]) : 1;
    int pH = (numIArgs > 4) ? static_cast<int>(iArgs[4]) : 0;
    int pW = (numIArgs > 5) ? static_cast<int>(iArgs[5]) : 0;
    int dH = (numIArgs > 6) ? static_cast<int>(iArgs[6]) : 1;
    int dW = (numIArgs > 7) ? static_cast<int>(iArgs[7]) : 1;

    // Use a 1x1 identity convolution approach via as_strided
    // Simpler approach: pad, then use sliding window via unfold-like semantics
    // MLX doesn't have a direct im2col, but we can do it via conv2d with identity filter

    // Convert NCHW -> NHWC for MLX
    auto inputNHWC = mx::transpose(input, {0, 2, 3, 1});

    int C = input.shape(1);
    // Create identity filter: [C*kH*kW, kH, kW, C] that extracts each patch element
    // Each output channel corresponds to one (c, kh, kw) combination
    int outChannels = C * kH * kW;
    auto identityFilter = mx::zeros({outChannels, kH, kW, C}, mx::float32);
    mx::eval(identityFilter);

    // Fill identity: filter[c*kH*kW + kh*kW + kw, kh, kw, c] = 1.0
    // This is complex to set up dynamically — use the conv2d approach directly
    // For now, fall back to letting the op execute natively
    DSP_DIAG(FALLBACK, "MlxIRBuilder: im2col using native fallback");
    return nullptr;
  }

  // col2im: inverse of im2col — fold columns back into image
  if (op == "col2im") {
    DSP_DIAG(FALLBACK, "MlxIRBuilder: col2im using native fallback");
    return nullptr;
  }

  // Backprop variants: always fall back to native execution
  if (op == "im2colbp" || op == "col2imbp") {
    DSP_DIAG(FALLBACK, "MlxIRBuilder: %s using native fallback", op.c_str());
    return nullptr;
  }

  // conv1d: 1D convolution — MLX supports conv1d natively
  if (op == "conv1d") {
    int sW = (numIArgs > 2) ? static_cast<int>(iArgs[2]) : 1;
    int pW = (numIArgs > 4) ? static_cast<int>(iArgs[4]) : 0;
    int dW = (numIArgs > 6) ? static_cast<int>(iArgs[6]) : 1;

    auto result = mx::conv1d(input, filter, sW, pW, dW, 1);
    if (inputs.size() >= 3) {
      result = mx::add(result, unwrap(inputs[2]));
    }
    return wrap(std::move(result));
  }

  // Pooling ops: fall back to native for now
  if (op == "maxpool2d" || op == "avgpool2d" || op == "maxpool3d" || op == "avgpool3d") {
    DSP_DIAG(FALLBACK, "MlxIRBuilder: %s using native fallback", op.c_str());
    return nullptr;
  }

  DSP_DIAG(FALLBACK, "MlxIRBuilder: unsupported convolution op '%s'", opName.c_str());
  return nullptr;
}

// ═══════════════════════════════════════════════════════════════════════════
// Phase 3: Fused attention emit helpers
// ═══════════════════════════════════════════════════════════════════════════

std::shared_ptr<void> MlxIRBuilder::emitFusedAttentionOp(const std::string& opName,
                                                           const std::vector<std::shared_ptr<void>>& inputs,
                                                           const double* tArgs, int numTArgs,
                                                           const LongType* iArgs, int numIArgs) {
  std::string op = mlxOpKey(opName);

  // Scaled dot-product attention via MLX fast SDPA kernel
  // mlx::core::fast::scaled_dot_product_attention(Q, K, V, scale, mask)
  // Dispatches to optimized Metal shader on Apple Silicon
  if (op == "multiheadattention" || op == "onnxmultiheadattention" || op == "dotproductattentionv2") {

    if (inputs.size() < 3) {
      DSP_DIAG(COMPILE, "MlxIRBuilder: attention needs >= 3 inputs (Q, K, V), got %d",
                static_cast<int>(inputs.size()));
      return nullptr;
    }

    auto& Q = unwrap(inputs[0]);
    auto& K = unwrap(inputs[1]);
    auto& V = unwrap(inputs[2]);

    // Scale factor
    float scale = 1.0f;
    if (numTArgs > 0 && tArgs) {
      scale = static_cast<float>(tArgs[0]);
    } else {
      // Auto-compute: 1/sqrt(dk)
      int dk = K.shape(-1);
      scale = 1.0f / sd::math::sd_sqrt<float, float>(static_cast<float>(dk));
    }

    // Use MLX native fast SDPA — optimized Metal kernel
    // Signature: scaled_dot_product_attention(q, k, v, scale, mask, stream)
    // mask can be a bool/additive array broadcastable to [B, N, T_q, T_kv]
    if (inputs.size() >= 4 && inputs[3]) {
      auto& mask = unwrap(inputs[3]);
      auto result = mx::fast::scaled_dot_product_attention(Q, K, V, scale, mask);
      return wrap(std::move(result));
    } else {
      auto result = mx::fast::scaled_dot_product_attention(Q, K, V, scale, std::nullopt);
      return wrap(std::move(result));
    }
  }

  // flash_attention: same as SDPA but always causal
  if (op == "flashattention") {
    if (inputs.size() < 3) return nullptr;

    auto& Q = unwrap(inputs[0]);
    auto& K = unwrap(inputs[1]);
    auto& V = unwrap(inputs[2]);

    bool causal = (numIArgs > 0 && iArgs) ? (iArgs[0] != 0) : true;
    float scale = 1.0f;
    if (numTArgs > 0 && tArgs) {
      scale = static_cast<float>(tArgs[0]);
    } else {
      int dk = K.shape(-1);
      scale = 1.0f / sd::math::sd_sqrt<float, float>(static_cast<float>(dk));
    }

    if (inputs.size() >= 4 && inputs[3]) {
      return wrap(mx::fast::scaled_dot_product_attention(Q, K, V, scale, unwrap(inputs[3])));
    }
    // For causal, we could pass "causal" string mask but MLX C++ API may differ
    // Use explicit causal mask
    if (causal) {
      int seqLen = Q.shape(-2);
      int kvLen = K.shape(-2);
      auto causalMask = mx::triu(mx::full({seqLen, kvLen}, mx::array(-std::numeric_limits<float>::infinity())), 1);
      return wrap(mx::fast::scaled_dot_product_attention(Q, K, V, scale, causalMask));
    }
    return wrap(mx::fast::scaled_dot_product_attention(Q, K, V, scale, std::nullopt));
  }

  // grouped_query_attention: GQA with head repeating
  if (op == "groupedqueryattention") {
    if (inputs.size() < 3) return nullptr;

    auto& Q = unwrap(inputs[0]);  // [B, seqLen, numHeads, headDim]
    auto& K = unwrap(inputs[1]);  // [B, kvLen, numKVHeads, headDim]
    auto& V = unwrap(inputs[2]);  // [B, kvLen, numKVHeads, headDim]

    int numHeads = (numIArgs > 0 && iArgs) ? static_cast<int>(iArgs[0]) : Q.shape(2);
    int numKVHeads = (numIArgs > 1 && iArgs) ? static_cast<int>(iArgs[1]) : numHeads;
    bool causal = (numIArgs > 2 && iArgs) ? (iArgs[2] != 0) : true;

    float scale = 1.0f;
    if (numTArgs > 0 && tArgs) {
      scale = static_cast<float>(tArgs[0]);
    } else {
      int dk = Q.shape(-1);
      scale = 1.0f / sd::math::sd_sqrt<float, float>(static_cast<float>(dk));
    }

    // Reshape Q/K/V to [B, numHeads, seqLen, headDim] for SDPA
    auto Qr = mx::transpose(Q, {0, 2, 1, 3});
    auto Kr = mx::transpose(K, {0, 2, 1, 3});
    auto Vr = mx::transpose(V, {0, 2, 1, 3});

    // Repeat K/V heads to match Q heads for GQA
    if (numKVHeads < numHeads) {
      int repeats = numHeads / numKVHeads;
      // Expand: [B, numKVHeads, kvLen, headDim] -> [B, numHeads, kvLen, headDim]
      Kr = mx::repeat(Kr, repeats, 1);
      Vr = mx::repeat(Vr, repeats, 1);
    }

    // Build mask
    std::optional<mx::array> mask;
    if (inputs.size() >= 4 && inputs[3]) {
      mask = unwrap(inputs[3]);
    } else if (causal) {
      int seqLen = Qr.shape(-2);
      int kvLen = Kr.shape(-2);
      mask = mx::triu(mx::full({seqLen, kvLen}, mx::array(-std::numeric_limits<float>::infinity())), 1);
    }

    auto result = mx::fast::scaled_dot_product_attention(Qr, Kr, Vr, scale, mask);
    // Transpose back: [B, numHeads, seqLen, headDim] -> [B, seqLen, numHeads, headDim]
    result = mx::transpose(result, {0, 2, 1, 3});
    return wrap(std::move(result));
  }

  // sliding_window_attention: local attention with fixed window
  if (op == "slidingwindowattention") {
    if (inputs.size() < 3) return nullptr;

    auto& Q = unwrap(inputs[0]);
    auto& K = unwrap(inputs[1]);
    auto& V = unwrap(inputs[2]);

    int windowSize = (numIArgs > 0 && iArgs) ? static_cast<int>(iArgs[0]) : 4096;
    int numHeads = (numIArgs > 1 && iArgs) ? static_cast<int>(iArgs[1]) : Q.shape(2);
    int numKVHeads = (numIArgs > 2 && iArgs) ? static_cast<int>(iArgs[2]) : numHeads;

    float scale = (numTArgs > 0 && tArgs) ? static_cast<float>(tArgs[0])
                : 1.0f / sd::math::sd_sqrt<float, float>(static_cast<float>(Q.shape(-1)));

    auto Qr = mx::transpose(Q, {0, 2, 1, 3});
    auto Kr = mx::transpose(K, {0, 2, 1, 3});
    auto Vr = mx::transpose(V, {0, 2, 1, 3});

    if (numKVHeads < numHeads) {
      int repeats = numHeads / numKVHeads;
      Kr = mx::repeat(Kr, repeats, 1);
      Vr = mx::repeat(Vr, repeats, 1);
    }

    // Build sliding window causal mask
    int seqLen = Qr.shape(-2);
    int kvLen = Kr.shape(-2);
    auto fullMask = mx::full({seqLen, kvLen}, mx::array(-std::numeric_limits<float>::infinity()));
    // Allow attending to positions within window
    auto causalMask = mx::triu(fullMask, 1);
    auto windowMask = mx::tril(fullMask, -windowSize);
    auto mask = mx::maximum(causalMask, windowMask);

    auto result = mx::fast::scaled_dot_product_attention(Qr, Kr, Vr, scale, mask);
    result = mx::transpose(result, {0, 2, 1, 3});
    return wrap(std::move(result));
  }

  // apply_alibi: add ALiBi linear bias to attention scores
  if (op == "applyalibi") {
    // This op takes attention scores and adds linear position bias
    // For integration with SDPA, we'd need to compute the bias mask
    // Fall back to native for now — ALiBi is less common in Apple Silicon models
    DSP_DIAG(FALLBACK, "MlxIRBuilder: apply_alibi using native fallback");
    return nullptr;
  }

  DSP_DIAG(FALLBACK, "MlxIRBuilder: unsupported attention op '%s'", opName.c_str());
  return nullptr;
}

// ═══════════════════════════════════════════════════════════════════════════
// LLM: Rotary Position Embedding (RoPE)
// ═══════════════════════════════════════════════════════════════════════════

std::shared_ptr<void> MlxIRBuilder::emitRopeOp(const std::string& opName,
                                                 const std::vector<std::shared_ptr<void>>& inputs,
                                                 const double* tArgs, int numTArgs,
                                                 const LongType* iArgs, int numIArgs) {
  if (inputs.empty()) return nullptr;
  auto& x = unwrap(inputs[0]);
  const bool backward = opName == "rope_bp";

  // fused_rope with a cos/sin cache (3 inputs) or a runtime position tensor (2 inputs)
  // has no mx::fast::rope equivalent: offset is a compile-time int in MLX 0.22.
  if (opName == "fused_rope" && inputs.size() > 1) {
    DSP_DIAG(FALLBACK, "MlxIRBuilder: fused_rope with %d inputs (cached cos/sin or runtime position) is not lowerable",
             static_cast<int>(inputs.size()));
    return nullptr;
  }
  // rope_bp's first input is the forward input; the rotated tensor is the gradient.
  if (backward && inputs.size() < 2) return nullptr;
  auto& data = backward ? unwrap(inputs[1]) : x;

  // Native layout (llm_ops.cpp rope): [batch, seq, heads, headDim] or [batch, seq, headDim].
  const int rank = data.ndim();
  if (rank != 3 && rank != 4) {
    DSP_DIAG(FALLBACK, "MlxIRBuilder: %s rank %d is not lowerable", opName.c_str(), rank);
    return nullptr;
  }

  // iArgs (RoPE.java order): [ropeType, positionOffset, rotaryDims]
  // ropeType 1 = adjacent pairs (2i, 2i+1); anything else = split-half (i, i+half)
  // (helpers/cpu/fused_llm_ops.cpp fusedRoPE).
  const int ropeType = (numIArgs > 0 && iArgs) ? static_cast<int>(iArgs[0]) : 0;
  const int positionOffset = (numIArgs > 1 && iArgs) ? static_cast<int>(iArgs[1]) : 0;
  const int rotaryDims = (numIArgs > 2 && iArgs) ? static_cast<int>(iArgs[2]) : 0;
  const int headDim = data.shape(-1);
  // Native rotates the full head unless 0 < rotaryDims < headDim.
  const int dims = (rotaryDims > 0 && rotaryDims < headDim) ? rotaryDims : headDim;
  if (dims % 2 != 0) {
    DSP_DIAG(FALLBACK, "MlxIRBuilder: %s odd rotary dims %d is not lowerable", opName.c_str(), dims);
    return nullptr;
  }

  const float freqBase = (numTArgs > 0 && tArgs) ? static_cast<float>(tArgs[0]) : 10000.0f;
  // theta = (offset + s) * freqScale / base^(2i/dims); MLX scales the positions, which is
  // the same product. The backward pass is the rotation by -theta.
  float freqScale = (numTArgs > 1 && tArgs) ? static_cast<float>(tArgs[1]) : 1.0f;
  if (backward) freqScale = -freqScale;

  const bool traditional = ropeType == 1;

  // mx::fast::rope indexes positions along axis -2; native positions run along the
  // sequence axis 1, so rank-4 input is rotated as [batch, heads, seq, headDim].
  if (rank == 4) {
    auto bhsd = mx::swapaxes(data, 1, 2);
    auto rotated = mx::fast::rope(bhsd, dims, traditional, freqBase, freqScale, positionOffset);
    return wrap(mx::swapaxes(rotated, 1, 2));
  }
  return wrap(mx::fast::rope(data, dims, traditional, freqBase, freqScale, positionOffset));
}

// ═══════════════════════════════════════════════════════════════════════════
// LLM: Fused mega-kernels
// ═══════════════════════════════════════════════════════════════════════════

std::shared_ptr<void> MlxIRBuilder::emitFusedLlmOp(const std::string& opName,
                                                      const std::vector<std::shared_ptr<void>>& inputs,
                                                      const double* tArgs, int numTArgs,
                                                      const LongType* iArgs, int numIArgs,
                                                      const bool* bArgs, int numBArgs) {
  std::string op = mlxOpKey(opName);

  // fused_rms_norm_swiglu: silu(rms_norm(input) @ W_gate) * (rms_norm(input) @ W_up)
  if (op == "fusedrmsnormswiglu") {
    if (inputs.size() < 4) {
      DSP_DIAG(COMPILE, "MlxIRBuilder: fused_rms_norm_swiglu needs 4 inputs, got %d",
                static_cast<int>(inputs.size()));
      return nullptr;
    }

    auto& x = unwrap(inputs[0]);
    auto& gamma = unwrap(inputs[1]);
    auto& wGate = unwrap(inputs[2]);
    auto& wUp = unwrap(inputs[3]);

    float eps = (numTArgs > 0 && tArgs) ? static_cast<float>(tArgs[0]) : 1e-5f;

    // Step 1: RMS norm with fast kernel
    auto normed = mx::fast::rms_norm(x, gamma, eps);

    // Step 2: Gate projection + SiLU
    auto gate = mx::matmul(normed, wGate);
    auto gateActivated = mlxSdSilu(gate);  // silu with sd_exp's clamp

    // Step 3: Up projection
    auto up = mx::matmul(normed, wUp);

    // Step 4: Element-wise multiply
    return wrap(mx::multiply(gateActivated, up));
  }

  // fused_bias_dropout_residual: dropout(input + bias) + residual. Args: I_ARG(0) seed,
  // T_ARG(0) dropout probability, B_ARG(0) training. The native dropout mask is the
  // shared dropout RandomGenerator stream (helpers/dropout.h), which MLX does not
  // reproduce, so only the inference form (training off or p == 0) lowers here.
  if (op == "fusedbiasdropoutresidual") {
    if (inputs.size() < 3) return nullptr;
    auto& input = unwrap(inputs[0]);
    auto& bias = unwrap(inputs[1]);
    auto& residual = unwrap(inputs[2]);

    const double dropProb = (numTArgs > 0 && tArgs) ? tArgs[0] : 0.0;
    const bool training = (numBArgs > 0 && bArgs) ? bArgs[0] : false;
    if (!(dropProb >= 0.0 && dropProb <= 1.0)) {
      DSP_DIAG(COMPILE, "MlxIRBuilder: fused_bias_dropout_residual dropout probability %f outside [0, 1]", dropProb);
      return nullptr;
    }
    if (training && dropProb > 0.0) {
      DSP_DIAG(COMPILE, "MlxIRBuilder: fused_bias_dropout_residual with active dropout (p=%f) not lowered: "
                        "the mask is the native dropout RandomGenerator stream", dropProb);
      return nullptr;
    }
    const int rank = static_cast<int>(input.ndim());
    if (rank < 1 || bias.ndim() != 1 || bias.shape(0) != input.shape(rank - 1) ||
        residual.shape() != input.shape() || bias.dtype() != input.dtype() || residual.dtype() != input.dtype()) {
      DSP_DIAG(COMPILE, "MlxIRBuilder: fused_bias_dropout_residual operands outside the op contract "
                        "(bias of length input.size(-1), residual of the input shape, one dtype)");
      return nullptr;
    }

    // The native helper adds in float for HALF / BFLOAT16 storage and rounds once.
    const bool halfStorage = input.dtype() == mx::float16 || input.dtype() == mx::bfloat16;
    auto wide = [&](const mx::array& v) -> mx::array { return halfStorage ? mx::astype(v, mx::float32) : v; };
    auto sum = mx::add(mx::add(wide(input), wide(bias)), wide(residual));
    return wrap(halfStorage ? mx::astype(sum, input.dtype()) : sum);
  }

  // fused_elementwise_chain: sequence of elementwise ops in one kernel
  // For MLX this decomposes to individual ops (MLX handles fusion in its graph evaluator)
  if (op == "fusedelementwisechain") {
    if (inputs.empty()) return nullptr;
    // The chain is specified via iArgs op codes
    // For now, fall through to native — the chain semantics are complex
    DSP_DIAG(FALLBACK, "MlxIRBuilder: fused_elementwise_chain using native fallback");
    return nullptr;
  }

  DSP_DIAG(FALLBACK, "MlxIRBuilder: unsupported fused LLM op '%s'", opName.c_str());
  return nullptr;
}

// ═══════════════════════════════════════════════════════════════════════════
// Graph construction (all phases)
// ═══════════════════════════════════════════════════════════════════════════

MlxIRBuilder::MlxGraph MlxIRBuilder::buildGraph(
    NativeSlot* slots, int startSlot, int endSlot,
    int totalSlots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots) {

  MlxGraph graph;

  // SSA map: slot output index -> mlx array (as shared_ptr<void>)
  std::unordered_map<int, std::shared_ptr<void>> ssaMap;

  for (int si = startSlot; si <= endSlot; si++) {
    auto& slot = slots[si];
    auto cat = getOpCategoryFromName(slot.ident.opName);

    // Resolve inputs from SSA map or external inputs
    std::vector<std::shared_ptr<void>> inputs;
    for (int inp = 0; inp < slot.wiring.numInputs; inp++) {
      int srcIdx = slot.wiring.inputSourceIndices[inp];
      std::shared_ptr<void> mlxInput;

      if (srcIdx < 0) {
        int extIdx = -(srcIdx + 1);
        if (extIdx < numExternalInputs && externalInputs && externalInputs[extIdx]) {
          mlxInput = ndArrayToMlxArray(externalInputs[extIdx]);
        }
      } else {
        auto it = ssaMap.find(srcIdx);
        if (it != ssaMap.end()) {
          mlxInput = it->second;
        } else if (srcIdx < totalOutputSlots && outputSlots && outputSlots[srcIdx]) {
          mlxInput = ndArrayToMlxArray(outputSlots[srcIdx]);
        }
      }

      if (!mlxInput) {
        DSP_DIAG(COMPILE, "MlxIRBuilder: null input %d for slot %d (op=%s)",
                  inp, si, slot.ident.opName.c_str());
        graph.valid = false;
        return graph;
      }
      inputs.push_back(mlxInput);
    }

    // Get the output NDArray for shape reference (needed by some ops)
    NDArray* outArr = nullptr;
    if (slot.wiring.numOutputs > 0) {
      int outIdx = slot.wiring.outputSlotIndices[0];
      if (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots) {
        outArr = outputSlots[outIdx];
      }
    }

    // Dispatch to emit helper based on category
    std::shared_ptr<void> result;

    switch (cat) {
      // ── Phase 1: Element-wise ──
      case TritonOpCategory::BINARY_ELEMENTWISE:
        if (inputs.size() >= 2) {
          result = emitBinaryElementwise(slot.ident.opName, inputs[0], inputs[1]);
        }
        break;

      case TritonOpCategory::UNARY_ELEMENTWISE:
        if (slot.ident.opName == "pow" &&
            (slot.legacy.legacyOpType != LEGACY_SCALAR || slot.legacy.legacyOpNum != 31 ||
             inputs.size() != 1 || slot.args.numTArgs < 1 || slot.args.tArgs == nullptr)) {
          DSP_DIAG(COMPILE, "MlxIRBuilder: pow requires legacy SCALAR #31 with a tArg exponent");
          graph.valid = false;
          return graph;
        }
        if (inputs.size() >= 1) {
          result = emitUnaryElementwise(slot, inputs[0]);
        }
        break;

      case TritonOpCategory::COMPARISON:
        if (inputs.size() >= 2) {
          result = emitComparisonOp(slot.ident.opName, inputs[0], inputs[1]);
        }
        break;

      case TritonOpCategory::LOGICAL:
        if (inputs.size() >= 1) {
          auto rhs = (inputs.size() >= 2) ? inputs[1] : nullptr;
          result = emitLogicalOp(slot.ident.opName, inputs[0], rhs);
        }
        break;

      case TritonOpCategory::TERNARY:
        if (inputs.size() >= 3) {
          result = emitTernaryOp(slot.ident.opName, inputs[0], inputs[1], inputs[2]);
        }
        break;

      case TritonOpCategory::IDENTITY:
        if (inputs.size() >= 1) {
          result = emitIdentityOp(inputs[0]);
        }
        break;

      case TritonOpCategory::CAST:
        if (inputs.size() >= 1 && outArr) {
          result = emitCastOp(inputs[0], outArr->dataType());
        }
        break;

      // ── Phase 2: Structured ops ──
      case TritonOpCategory::REDUCTION:
        if (inputs.size() >= 1) {
          // keepDims is typically bArgs[0]
          bool keepDims = (slot.args.numBArgs > 0 && slot.args.bArgs) ? slot.args.bArgs[0] : false;
          result = emitReductionOp(slot.ident.opName, inputs[0],
                                   slot.args.iArgs, slot.args.numIArgs, keepDims);
        }
        break;

      case TritonOpCategory::MATMUL:
        result = emitMatmulOp(slot.ident.opName, inputs,
                               slot.args.tArgs, slot.args.numTArgs,
                               slot.args.iArgs, slot.args.numIArgs);
        break;

      case TritonOpCategory::NORMALIZATION:
        result = emitNormalizationOp(slot.ident.opName, inputs,
                                      slot.args.iArgs, slot.args.numIArgs,
                                      slot.args.tArgs, slot.args.numTArgs);
        break;

      case TritonOpCategory::SHAPE_MANIPULATION:
        if (inputs.size() >= 1) {
          result = emitShapeManipOp(slot.ident.opName, inputs[0],
                                    slot.args.iArgs, slot.args.numIArgs, outArr);
        }
        break;

      case TritonOpCategory::DATA_MOVEMENT:
        result = emitDataMovementOp(slot.ident.opName, inputs,
                                     slot.args.iArgs, slot.args.numIArgs,
                                     slot.args.tArgs, slot.args.numTArgs, outArr);
        break;

      case TritonOpCategory::CONSTANT_GENERATION:
        result = emitConstantGenOp(slot.ident.opName, inputs,
                                    slot.args.tArgs, slot.args.numTArgs,
                                    slot.args.iArgs, slot.args.numIArgs, outArr);
        break;

      // ── Phase 3: Compute-intensive ops ──
      case TritonOpCategory::CONVOLUTION:
        result = emitConvolutionOp(slot.ident.opName, inputs,
                                    slot.args.iArgs, slot.args.numIArgs, outArr);
        break;

      case TritonOpCategory::FUSED_ATTENTION:
        result = emitFusedAttentionOp(slot.ident.opName, inputs,
                                       slot.args.tArgs, slot.args.numTArgs,
                                       slot.args.iArgs, slot.args.numIArgs);
        break;

      // ── LLM-specific ops ──
      case TritonOpCategory::ROPE:
        result = emitRopeOp(slot.ident.opName, inputs,
                             slot.args.tArgs, slot.args.numTArgs,
                             slot.args.iArgs, slot.args.numIArgs);
        break;

      case TritonOpCategory::FUSED_LLM:
        result = emitFusedLlmOp(slot.ident.opName, inputs,
                                  slot.args.tArgs, slot.args.numTArgs,
                                  slot.args.iArgs, slot.args.numIArgs,
                                  slot.args.bArgs, slot.args.numBArgs);
        break;

      default:
        DSP_DIAG(FALLBACK, "MlxIRBuilder: unsupported category for op '%s'", slot.ident.opName.c_str());
        graph.valid = false;
        return graph;
    }

    if (!result) {
      DSP_DIAG(COMPILE, "MlxIRBuilder: emit failed for slot %d (op=%s)", si, slot.ident.opName.c_str());
      graph.valid = false;
      return graph;
    }

    // Register outputs in SSA map
    for (int o = 0; o < slot.wiring.numOutputs; o++) {
      int outIdx = slot.wiring.outputSlotIndices[o];
      ssaMap[outIdx] = result;
    }
  }

  // Collect externally visible outputs
  auto externalOutputs = computeExternallyVisibleOutputs(slots, startSlot, endSlot, totalSlots);
  for (int outIdx : externalOutputs) {
    auto it = ssaMap.find(outIdx);
    if (it != ssaMap.end()) {
      graph.outputArrays[outIdx] = it->second;
    }
  }

  // Also include all outputs of the segment (conservative)
  for (int si = startSlot; si <= endSlot; si++) {
    for (int o = 0; o < slots[si].wiring.numOutputs; o++) {
      int outIdx = slots[si].wiring.outputSlotIndices[o];
      if (graph.outputArrays.find(outIdx) == graph.outputArrays.end()) {
        auto it = ssaMap.find(outIdx);
        if (it != ssaMap.end()) {
          graph.outputArrays[outIdx] = it->second;
        }
      }
    }
  }

  graph.valid = true;
  return graph;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLX
