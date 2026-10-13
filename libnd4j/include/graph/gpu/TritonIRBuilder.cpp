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
// TritonIRBuilder — Core:
//   Constructor/destructor, setSectionedBlockSizeOverride, clearSectionedBlockSizeOverride,
//   isTritonMappable, getOpCategory, isElementwiseCompatible,
//   generateKernelName, dumpSectionBreakdown, dumpArgMapping.
//   Op mapping table (buildOpTable, getOpTable).
//
// Split files:
//   TritonIRBuilder_analysis.cpp  — profileSegment, matchPatterns, classifyAndAnalyze,
//                                   analyzeSegment, classifySegment, selectTileConfig
//   TritonIRBuilder_types.cpp     — getMLIRType, splatConstantF32, splatConstantI32
//   TritonIRBuilder_emitters.cpp  — emitBinaryElementwise, emitUnaryElementwise,
//                                   emitComparisonOp, emitLogicalOp, emitTernaryOp,
//                                   emitNormalizationOp
//   TritonIRBuilder_kernels.cpp   — emitMatmulKernel, emitFusedAttentionKernel
//   TritonIRBuilder_module.cpp    — buildModule, buildSectionedModule
//   TritonIRBuilder_sections.cpp  — identifySections, computeSectionGrid, emitGridSync,
//                                   emitThreadfenceBarrier, emit*Section, dump*
//   TritonIRBuilder_internal.h    — Shared inline helpers (type helpers, utility, CUDA)
//

#include <config.h>

#if HAVE_TRITON

#include <graph/gpu/TritonIRBuilder.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspHashUtils.h>
#include <graph/gpu/TritonIRBuilder_internal.h>
#include <graph/gpu/OpCategoryTable.h>
#include <helpers/logger.h>
#include <system/Environment.h>
#include <system/common.h>

#include <cstdint>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>


namespace sd {
namespace graph {

using namespace ir_builder_internal;

// ─── Op mapping table ───────────────────────────────────────────────────────

// Every key is an exact spelling a slot can carry (NativeSlot::ident.opName): a
// declared custom-op name, one of its DECLARE_SYN spellings, or a legacy op's
// Java opName. Lookup is exact and case-sensitive; spellings that are none of
// those never reach a slot and have no rows. Emitters that dispatch on the name
// rather than tritonIrOp key on tritonOpKey() (TritonIRBuilder_internal.h),
// which maps each DECLARE_SYN spelling below to its declared primary name.
static std::unordered_map<std::string, TritonOpMapping> buildOpTable() {
  std::unordered_map<std::string, TritonOpMapping> table;

  // Binary element-wise
  table["add"]       = {"add",       TritonOpCategory::BINARY_ELEMENTWISE, "arith.addf",     false};
  table["subtract"]  = {"subtract",  TritonOpCategory::BINARY_ELEMENTWISE, "arith.subf",     false};
  table["Sub"]       = {"Sub",       TritonOpCategory::BINARY_ELEMENTWISE, "arith.subf",     false};
  table["multiply"]  = {"multiply",  TritonOpCategory::BINARY_ELEMENTWISE, "arith.mulf",     false};
  table["Mul"]       = {"Mul",       TritonOpCategory::BINARY_ELEMENTWISE, "arith.mulf",     false};
  table["divide"]    = {"divide",    TritonOpCategory::BINARY_ELEMENTWISE, "arith.divf",     false};
  table["Div"]       = {"Div",       TritonOpCategory::BINARY_ELEMENTWISE, "arith.divf",     false};
  table["RealDiv"]   = {"RealDiv",   TritonOpCategory::BINARY_ELEMENTWISE, "arith.divf",     false};
  table["maximum"]   = {"maximum",   TritonOpCategory::BINARY_ELEMENTWISE, "arith.maximumf", false};
  table["minimum"]   = {"minimum",   TritonOpCategory::BINARY_ELEMENTWISE, "arith.minimumf", false};
  // Native FloorMod is sign-adjusted fmod and native Mod is d1 - floor(d1/d2)*d2;
  // neither has arith.remf (truncated remainder) semantics for mixed signs.
  table["floormod"]  = {"floormod",  TritonOpCategory::BINARY_ELEMENTWISE, "custom.floormod", true};
  table["mod"]       = {"mod",       TritonOpCategory::BINARY_ELEMENTWISE, "custom.mod",      true};
  table["floordiv"]  = {"floordiv",  TritonOpCategory::BINARY_ELEMENTWISE, "custom.floordiv", true};
  // Registered native name: tf_atan2(y, x) applies Atan2 with input 0 as y.
  table["tf_atan2"]  = {"tf_atan2",  TritonOpCategory::BINARY_ELEMENTWISE, "math.atan2",     false};

  // Custom binary ops
  table["reversedivide"]    = {"reversedivide",    TritonOpCategory::BINARY_ELEMENTWISE, "custom.reversediv",   true};
  table["reversesubtract"]  = {"reversesubtract",  TritonOpCategory::BINARY_ELEMENTWISE, "custom.reversesub",   true};
  table["squaredsubtract"]  = {"squaredsubtract",  TritonOpCategory::BINARY_ELEMENTWISE, "custom.squaredsub",   true};
  // Two-input broadcastable Pow (custom op). The legacy scalar "pow" is a
  // separate, unary row below.
  table["Pow"]              = {"Pow",              TritonOpCategory::BINARY_ELEMENTWISE, "custom.pow",          true};
  table["swish_mul"]        = {"swish_mul",        TritonOpCategory::BINARY_ELEMENTWISE, "custom.swish_mul",    true};
  // maximum/minimum ARE MaxPairwise/MinPairwise natively (sd_max/sd_min select).
  table["max_pairwise"]     = {"max_pairwise",     TritonOpCategory::BINARY_ELEMENTWISE, "arith.maximumf",      false};
  table["min_pairwise"]     = {"min_pairwise",     TritonOpCategory::BINARY_ELEMENTWISE, "arith.minimumf",      false};

  // Unary element-wise
  table["relu"]       = {"relu",       TritonOpCategory::UNARY_ELEMENTWISE, "custom.relu",     true};
  table["sigmoid"]    = {"sigmoid",    TritonOpCategory::UNARY_ELEMENTWISE, "custom.sigmoid",  true};
  table["tanh"]       = {"tanh",       TritonOpCategory::UNARY_ELEMENTWISE, "custom.tanh",     true};
  table["gelu"]       = {"gelu",       TritonOpCategory::UNARY_ELEMENTWISE, "custom.gelu",     true};
  table["exp"]        = {"exp",        TritonOpCategory::UNARY_ELEMENTWISE, "math.exp",        false};
  table["log"]        = {"log",        TritonOpCategory::UNARY_ELEMENTWISE, "math.log",        false};
  table["abs"]        = {"abs",        TritonOpCategory::UNARY_ELEMENTWISE, "math.absf",       false};
  table["sqrt"]       = {"sqrt",       TritonOpCategory::UNARY_ELEMENTWISE, "math.sqrt",       false};
  table["square"]     = {"square",     TritonOpCategory::UNARY_ELEMENTWISE, "custom.square",   true};
  // Legacy scalar Pow (x, tArg exponent). The two-input custom op is "Pow" (binary).
  table["pow"]        = {"pow",        TritonOpCategory::UNARY_ELEMENTWISE, "custom.pow",      true};
  table["neg"]        = {"neg",        TritonOpCategory::UNARY_ELEMENTWISE, "arith.negf",      false};
  table["Reciprocal"] = {"Reciprocal", TritonOpCategory::UNARY_ELEMENTWISE, "custom.reciprocal", true};
  table["rsqrt"]      = {"rsqrt",      TritonOpCategory::UNARY_ELEMENTWISE, "custom.rsqrt",    true};
  table["sign"]       = {"sign",       TritonOpCategory::UNARY_ELEMENTWISE, "custom.sign",     true};
  table["erf"]        = {"erf",        TritonOpCategory::UNARY_ELEMENTWISE, "math.erf",        false};
  table["erfc"]       = {"erfc",       TritonOpCategory::UNARY_ELEMENTWISE, "custom.erfc",     true};
  // Clip rows. "clipbyvalue" is the declared custom op (ops/declarable/headers/transforms.h);
  // "ClipByValue" is both its declared synonym (DECLARE_SYN in clip_by_value.cpp, the name
  // the Java ClipByValue op sends) and the name of the legacy TRANSFORM_SAME op 19
  // (loops/legacy_ops.h), whose bounds are extraParams. The module builders tell them apart by the slot's legacy op
  // type and number, never by a case-folded name (emitClipByValueSlot in
  // TritonIRBuilder_module.cpp); a slot under either name that is neither op declines.
  // "clamp" and "clip_by_value" are not libnd4j ops and have no rows.
  table["clipbyvalue"]= {"clipbyvalue",TritonOpCategory::UNARY_ELEMENTWISE, "custom.clamp",    true};
  table["ClipByValue"]= {"ClipByValue",TritonOpCategory::UNARY_ELEMENTWISE, "custom.clamp",    true};
  table["log1p"]      = {"log1p",      TritonOpCategory::UNARY_ELEMENTWISE, "math.log1p",      false};
  table["Log1p"]      = {"Log1p",      TritonOpCategory::UNARY_ELEMENTWISE, "math.log1p",      false};
  table["expm1"]      = {"expm1",      TritonOpCategory::UNARY_ELEMENTWISE, "custom.expm1",    true};
  table["logsigmoid"] = {"logsigmoid", TritonOpCategory::UNARY_ELEMENTWISE, "custom.logsigmoid", true};
  table["ceil"]       = {"ceil",       TritonOpCategory::UNARY_ELEMENTWISE, "math.ceil",       false};
  table["floor"]      = {"floor",      TritonOpCategory::UNARY_ELEMENTWISE, "math.floor",      false};
  table["Floor"]      = {"Floor",      TritonOpCategory::UNARY_ELEMENTWISE, "math.floor",      false};
  table["round"]      = {"round",      TritonOpCategory::UNARY_ELEMENTWISE, "math.roundeven",  false};
  table["sin"]        = {"sin",        TritonOpCategory::UNARY_ELEMENTWISE, "math.sin",        false};
  table["cos"]        = {"cos",        TritonOpCategory::UNARY_ELEMENTWISE, "math.cos",        false};

  // Activations
  table["leakyrelu"]   = {"leakyrelu",   TritonOpCategory::UNARY_ELEMENTWISE, "custom.leakyrelu",   true};
  table["silu"]        = {"silu",        TritonOpCategory::UNARY_ELEMENTWISE, "custom.silu",        true};
  table["swish"]       = {"swish",       TritonOpCategory::UNARY_ELEMENTWISE, "custom.silu",        true};
  table["mish"]        = {"mish",        TritonOpCategory::UNARY_ELEMENTWISE, "custom.mish",        true};
  table["elu"]         = {"elu",         TritonOpCategory::UNARY_ELEMENTWISE, "custom.elu",         true};
  table["selu"]        = {"selu",        TritonOpCategory::UNARY_ELEMENTWISE, "custom.selu",        true};
  table["softplus"]    = {"softplus",    TritonOpCategory::UNARY_ELEMENTWISE, "custom.softplus",    true};
  table["softsign"]    = {"softsign",    TritonOpCategory::UNARY_ELEMENTWISE, "custom.softsign",    true};
  table["hard_sigmoid"]= {"hard_sigmoid",TritonOpCategory::UNARY_ELEMENTWISE, "custom.hard_sigmoid",true};
  table["hardtanh"]    = {"hardtanh",    TritonOpCategory::UNARY_ELEMENTWISE, "custom.hardtanh",    true};
  table["relu6"]       = {"relu6",       TritonOpCategory::UNARY_ELEMENTWISE, "custom.relu6",       true};

  // Activation backward ops (relu_bp, relu6_bp, sigmoid_bp, tanh_bp, elu_bp, ...)
  // have no rows: native computes derivative(x) * eps through the legacy
  // scalar/pairwise transforms (NaN/Inf eps propagates through the multiply,
  // relu6_bp passes x == 6, sd_exp/sd_tanh math). The custom.*_bp lowerings in
  // emitBinaryElementwise select/approximate instead, so these ops are not
  // Triton-mappable and run natively.

  // Scalar binary ops (treated as unary with tArgs)
  table["add_scalar"]      = {"add_scalar",      TritonOpCategory::UNARY_ELEMENTWISE, "custom.add_scalar",      true};
  table["mul_scalar"]      = {"mul_scalar",      TritonOpCategory::UNARY_ELEMENTWISE, "custom.multiply_scalar", true};
  table["div_scalar"]      = {"div_scalar",      TritonOpCategory::UNARY_ELEMENTWISE, "custom.divide_scalar",   true};
  table["sub_scalar"]      = {"sub_scalar",      TritonOpCategory::UNARY_ELEMENTWISE, "custom.subtract_scalar", true};
  table["rsub_scalar"]     = {"rsub_scalar",     TritonOpCategory::UNARY_ELEMENTWISE, "custom.rsub_scalar",     true};
  table["rdiv_scalar"]     = {"rdiv_scalar",     TritonOpCategory::UNARY_ELEMENTWISE, "custom.rdiv_scalar",     true};

  // Comparison ops
  // emitComparisonOp keys on tritonOpKey(); not-equal is native d1 != d2 (UNE).
  // "Equals"/"NotEquals" are DECLARE_SYNs of the BOOLEAN_OPs eq_scalar/neq_scalar
  // (element 0, status result), not per-element comparisons, so they have no rows.
  table["greater"]      = {"greater",      TritonOpCategory::COMPARISON,  "arith.cmpf OGT", false};
  table["greater_equal"]= {"greater_equal",TritonOpCategory::COMPARISON,  "arith.cmpf OGE", false};
  table["less"]         = {"less",         TritonOpCategory::COMPARISON,  "arith.cmpf OLT", false};
  table["less_equal"]   = {"less_equal",   TritonOpCategory::COMPARISON,  "arith.cmpf OLE", false};
  table["equals"]       = {"equals",       TritonOpCategory::COMPARISON,  "arith.cmpf OEQ", false};
  table["not_equals"]   = {"not_equals",   TritonOpCategory::COMPARISON,  "arith.cmpf UNE", false};

  // Scalar comparison ops
  table["greaterthan_scalar"]        = {"greaterthan_scalar",        TritonOpCategory::COMPARISON,  "arith.cmpf OGT", false};
  table["greaterthanorequal_scalar"] = {"greaterthanorequal_scalar", TritonOpCategory::COMPARISON,  "arith.cmpf OGE", false};
  table["lessthan_scalar"]           = {"lessthan_scalar",           TritonOpCategory::COMPARISON,  "arith.cmpf OLT", false};
  table["lessthanorequal_scalar"]    = {"lessthanorequal_scalar",    TritonOpCategory::COMPARISON,  "arith.cmpf OLE", false};
  table["equals_scalar"]             = {"equals_scalar",             TritonOpCategory::COMPARISON,  "arith.cmpf OEQ", false};
  table["notequals_scalar"]          = {"notequals_scalar",          TritonOpCategory::COMPARISON,  "arith.cmpf UNE", false};

  // Logical ops (emitLogicalOp keys on tritonOpKey()).
  table["boolean_and"]  = {"boolean_and",  TritonOpCategory::LOGICAL, "arith.andi", false};
  table["boolean_or"]   = {"boolean_or",   TritonOpCategory::LOGICAL, "arith.ori",  false};
  table["boolean_xor"]  = {"boolean_xor",  TritonOpCategory::LOGICAL, "arith.xori", false};
  table["boolean_not"]  = {"boolean_not",  TritonOpCategory::LOGICAL, "custom.not", true};

  // Ternary/select ops (a 1-input Where returns coordinates; the module builders
  // fail the build for a ternary slot with fewer than 3 inputs).
  table["Where"]    = {"Where",    TritonOpCategory::TERNARY, "arith.select", false};
  table["where_np"] = {"where_np", TritonOpCategory::TERNARY, "arith.select", false};
  table["select"]   = {"select",   TritonOpCategory::TERNARY, "arith.select", false};

  // Cast / type conversion
  table["cast"]       = {"cast",       TritonOpCategory::CAST, "custom.cast", true};
  table["Cast"]       = {"Cast",       TritonOpCategory::CAST, "custom.cast", true};

  // Identity / no-op (SSA forwarding)
  table["identity"]   = {"identity",   TritonOpCategory::IDENTITY, "identity", false};
  table["assign"]     = {"assign",     TritonOpCategory::IDENTITY, "identity", false};
  table["stop_gradient"] = {"stop_gradient", TritonOpCategory::IDENTITY, "identity", false};

  // Matmul
  // "mmul" is the DECLARE_SYN of matmul (tritonOpKey -> "matmul"). batched_gemm has no row:
  // its alpha/beta/A-list/B-list ABI has no Triton emitter (see isTritonMappable).
  table["matmul"]     = {"matmul",     TritonOpCategory::MATMUL, "tt.dot",     false};
  table["mmul"]       = {"mmul",       TritonOpCategory::MATMUL, "tt.dot",     false};

  // Fused attention
  table["dot_product_attention"]    = {"dot_product_attention",    TritonOpCategory::FUSED_ATTENTION, "custom.flash_attn", true};
  table["dot_product_attention_v2"] = {"dot_product_attention_v2", TritonOpCategory::FUSED_ATTENTION, "custom.flash_attn", true};

  // Reductions
  table["reduce_sum"]    = {"reduce_sum",    TritonOpCategory::REDUCTION, "tt.reduce sum",  false};
  table["reduce_mean"]   = {"reduce_mean",   TritonOpCategory::REDUCTION, "tt.reduce mean", true};
  table["reduce_max"]    = {"reduce_max",    TritonOpCategory::REDUCTION, "tt.reduce max",  false};
  table["reduce_min"]    = {"reduce_min",    TritonOpCategory::REDUCTION, "tt.reduce min",  false};
  table["reduce_prod"]   = {"reduce_prod",   TritonOpCategory::REDUCTION, "tt.reduce prod", false};
  table["reduce_norm2"]  = {"reduce_norm2",  TritonOpCategory::REDUCTION, "custom.norm2",   true};
  table["reduce_norm1"]  = {"reduce_norm1",  TritonOpCategory::REDUCTION, "custom.norm1",   true};
  table["reduce_logsumexp"] = {"reduce_logsumexp", TritonOpCategory::REDUCTION, "custom.logsumexp", true};
  table["argmax"]        = {"argmax",        TritonOpCategory::REDUCTION, "custom.argmax",  true};
  table["argmin"]        = {"argmin",        TritonOpCategory::REDUCTION, "custom.argmin",  true};
  // max(|x|): the C++ op is reduce_norm_max (parity_ops.h); Java NormMax.opName()
  // emits "reduce_normmax". Both spellings are real; "norm_max" was not.
  table["reduce_norm_max"] = {"reduce_norm_max", TritonOpCategory::REDUCTION, "tt.reduce max", false};
  table["reduce_normmax"]  = {"reduce_normmax",  TritonOpCategory::REDUCTION, "tt.reduce max", false};
  table["reduce_variance"]= {"reduce_variance",TritonOpCategory::REDUCTION, "custom.variance", true};
  table["reduce_stdev"]  = {"reduce_stdev",  TritonOpCategory::REDUCTION, "custom.stdev",   true};

  // Normalization ops
  table["softmax"]              = {"softmax",              TritonOpCategory::NORMALIZATION, "custom.softmax",      true};
  table["log_softmax"]          = {"log_softmax",          TritonOpCategory::NORMALIZATION, "custom.log_softmax",  true};
  table["layer_norm"]           = {"layer_norm",           TritonOpCategory::NORMALIZATION, "custom.layer_norm",   true};
  table["rms_norm"]             = {"rms_norm",             TritonOpCategory::NORMALIZATION, "custom.rms_norm",     true};
  table["skip_rms_norm"]        = {"skip_rms_norm",        TritonOpCategory::NORMALIZATION, "custom.skip_rms_norm", true};
  // rms_norm_linear: fused norm+matmul with single-pass Triton kernel
  table["rms_norm_linear"]      = {"rms_norm_linear",      TritonOpCategory::MATMUL,        "custom.rms_norm_linear", true};
  // fused_gemm_swiglu: GatedMLP, treated as MATMUL for segment/section handling
  table["fused_gemm_swiglu"]    = {"fused_gemm_swiglu",    TritonOpCategory::MATMUL,        "custom.fused_gemm_swiglu", true};
  // batchnorm has no NORMALIZATION emitter (it needs mean/variance/gamma/beta
  // operands the single-input normalization emitters do not model), so it has
  // no row and executes natively.
  // normalize_moments intentionally absent: it produces two outputs (mean,
  // variance) which the single-output normalization emitters cannot express —
  // the previous entries here shadowed OpCategoryTable.h's UNSUPPORTED and
  // routed it into normalization sections whose emitter throws. It executes
  // natively until a two-output emitter exists.

  // rms_norm_bp, layer_norm_bp and fused_layer_norm_bp intentionally absent.
  // Native computes them as a decomposition of reduce::Mean/Sum, SummaryStats
  // variance, Sqrt and divide over every leading row; a single-kernel emitter
  // with an unordered row reduce, rsqrt and cross-row atomic dgamma/dbeta
  // cannot reproduce those bits, and fused_layer_norm_bp has no native CUDA
  // kernel to match. They execute natively until a bit-exact lowering exists.

  // Rotary position embedding ops
  table["fused_rope"]           = {"fused_rope",           TritonOpCategory::ROPE, "custom.rope",     true};
  table["rope"]                 = {"rope",                 TritonOpCategory::ROPE, "custom.rope",     true};

  // Shape manipulation (logical transforms, no data movement in Triton IR)
  table["reshape"]       = {"reshape",       TritonOpCategory::SHAPE_MANIPULATION, "custom.reshape",     true};
  table["permute"]       = {"permute",       TritonOpCategory::SHAPE_MANIPULATION, "custom.permute",     true};
  table["transpose"]     = {"transpose",     TritonOpCategory::SHAPE_MANIPULATION, "custom.transpose",   true};
  table["expand_dims"]   = {"expand_dims",   TritonOpCategory::SHAPE_MANIPULATION, "custom.expand_dims", true};
  table["squeeze"]       = {"squeeze",       TritonOpCategory::SHAPE_MANIPULATION, "custom.squeeze",     true};
  table["flatten"]       = {"flatten",       TritonOpCategory::SHAPE_MANIPULATION, "custom.flatten",     true};

  // Data movement ops
  table["gather"]        = {"gather",        TritonOpCategory::DATA_MOVEMENT, "custom.gather",      true};
  table["gather_nd"]     = {"gather_nd",     TritonOpCategory::DATA_MOVEMENT, "custom.gather_nd",   true};
  table["concat"]        = {"concat",        TritonOpCategory::DATA_MOVEMENT, "custom.concat",      true};
  table["strided_slice"]       = {"strided_slice",       TritonOpCategory::DATA_MOVEMENT, "custom.strided_slice", true};
  table["slice"]               = {"slice",               TritonOpCategory::DATA_MOVEMENT, "custom.slice",         true};
  table["split"]               = {"split",               TritonOpCategory::DATA_MOVEMENT, "custom.split",         true};
  table["split_v"]             = {"split_v",             TritonOpCategory::DATA_MOVEMENT, "custom.split_v",       true};
  table["stack"]               = {"stack",               TritonOpCategory::DATA_MOVEMENT, "custom.stack",         true};
  table["tile"]                = {"tile",                TritonOpCategory::DATA_MOVEMENT, "custom.tile",          true};
  // broadcast_to: classified as IDENTITY so it fuses into elementwise sections.
  // The elementwise preloader handles N-D broadcast indexing (unravel→mod→ravel)
  // instead of flat modular indexing, which is correct for arbitrary dimension broadcasting.
  table["broadcast_to"]          = {"broadcast_to",          TritonOpCategory::IDENTITY,       "identity",             false};
  table["scatter_nd"]          = {"scatter_nd",          TritonOpCategory::DATA_MOVEMENT, "custom.scatter_nd",    true};
  table["scatter_nd_update"]   = {"scatter_nd_update",   TritonOpCategory::DATA_MOVEMENT, "custom.scatter_nd_update", true};

  // Constant generation ops (the lowering keys on tritonOpKey(): zeros_like and
  // zeroslike are DECLARE_SYNs of zeros_as).
  table["ones_as"]             = {"ones_as",             TritonOpCategory::CONSTANT_GENERATION, "custom.ones_like",  true};
  table["zeros_like"]          = {"zeros_like",          TritonOpCategory::CONSTANT_GENERATION, "custom.zeros_like", true};
  table["zeros_as"]            = {"zeros_as",            TritonOpCategory::CONSTANT_GENERATION, "custom.zeros_like", true};
  table["zeroslike"]           = {"zeroslike",           TritonOpCategory::CONSTANT_GENERATION, "custom.zeros_like", true};
  table["range"]               = {"range",               TritonOpCategory::CONSTANT_GENERATION, "custom.range",      true};
  table["shape_of"]            = {"shape_of",            TritonOpCategory::CONSTANT_GENERATION, "custom.shape_of",   true};
  // size_at / rank have no constant-generation lowering (the section builder
  // rejects them), so they have no rows and are not Triton-mappable.
  table["create"]              = {"create",              TritonOpCategory::CONSTANT_GENERATION, "custom.create",     true};
  table["set_scalar"]          = {"set_scalar",          TritonOpCategory::CONSTANT_GENERATION, "custom.create",     true};
  table["min_max_datatype"]    = {"min_max_datatype",    TritonOpCategory::CONSTANT_GENERATION, "custom.min_max_datatype", true};

  // Convolution ops
  table["conv2d"]              = {"conv2d",              TritonOpCategory::CONVOLUTION, "custom.conv2d", true};
  // conv2d_bp / deconv2d / deconv2d_bp / col2im_bp intentionally absent: the
  // CONVOLUTION section emitter only implements forward conv2d, im2col,
  // col2im and im2col_bp (which lowers to col2im). The previous entries here
  // claimed emitters that never existed, routing these ops into compiled conv
  // sections that either skipped them or mis-emitted the forward-conv2d
  // kernel over their inputs. They execute natively until real emitters
  // exist; the CONVOLUTION section guard in TritonIRBuilder_module.cpp also
  // invalidates any conv-family stragglers from OpCategoryTable.h.
  table["im2col"]              = {"im2col",              TritonOpCategory::CONVOLUTION, "custom.im2col", true};
  table["im2col_bp"]           = {"im2col_bp",           TritonOpCategory::CONVOLUTION, "custom.im2col_bp", true};
  table["col2im"]              = {"col2im",              TritonOpCategory::CONVOLUTION, "custom.col2im", true};

  return table;
}

const std::unordered_map<std::string, TritonOpMapping>& TritonIRBuilder::getOpTable() {
  // -fno-threadsafe-statics is set in CompilerFlags.cmake, so C++11 magic statics
  // are NOT thread-safe. Use std::call_once to protect concurrent initialization.
  static std::once_flag flag;
  static std::unordered_map<std::string, TritonOpMapping> table;
  std::call_once(flag, [&]() { table = buildOpTable(); });
  return table;
}

// ─── Public API ─────────────────────────────────────────────────────────────

TritonIRBuilder::TritonIRBuilder() = default;
TritonIRBuilder::~TritonIRBuilder() = default;

void TritonIRBuilder::setSectionedBlockSizeOverride(int blockSize) {
  if (blockSize <= 0) {
    sectionedBlockSizeOverride_ = 0;
    return;
  }
  // Ensure power of 2 and reasonable range
  int p = 64;
  while (p < blockSize && p < 4096) p <<= 1;
  sectionedBlockSizeOverride_ = p;
  DSP_DIAG(JIT, "TritonIRBuilder: sectioned block size override set to %d", sectionedBlockSizeOverride_);
}

void TritonIRBuilder::clearSectionedBlockSizeOverride() {
  sectionedBlockSizeOverride_ = 0;
}

// getSectionedCooperativeTargetBlocks() moved to TritonIRBuilder_cuda.cu
// (requires NVCC for CUDA device queries, kept separate from MLIR code)

bool TritonIRBuilder::isTritonMappable(const std::string& opName) {
  const auto& table = getOpTable();
  if (table.find(opName) != table.end()) return true;
  // Fall back to OpCategoryTable.h (shared category-only table with broader coverage).
  // Only categories whose section emitters dispatch on the category itself are
  // mappable from that table. Elementwise, comparison, logical, ternary,
  // identity, cast, reduction, normalization, rope and constant-generation ops
  // are lowered through their op-table row; without one the module build fails,
  // so admitting them here would only route the segment into a failing compile.
  // UNSUPPORTED entries are never mappable. MATMUL is not mappable from that table
  // either: the matmul emitters lower only matmul/mmul (input 0 @ input 1 into output 0)
  // and the rms_norm_linear/fused_gemm_swiglu kernels, all of which have op-table rows.
  // tensormmul, batched_gemm, xw_plus_b and quantized_matmul would be read as that ABI,
  // dropping their axes, alpha/beta lists, bias, quantization scales and extra outputs.
  const auto& catTable = getOpCategoryTable();
  auto catIt = catTable.find(opName);
  if (catIt != catTable.end()) {
    switch (catIt->second) {
      case TritonOpCategory::MATMUL:
        DSP_DIAG(FALLBACK,
                 "TritonIRBuilder::isTritonMappable: MATMUL-category op '%s' has no Triton emitter "
                 "for its argument layout (only matmul/mmul, rms_norm_linear and fused_gemm_swiglu "
                 "lower) — routing to native execution.",
                 opName.c_str());
        return false;
      case TritonOpCategory::FUSED_ATTENTION:
      case TritonOpCategory::SHAPE_MANIPULATION:
      case TritonOpCategory::DATA_MOVEMENT:
      case TritonOpCategory::CONVOLUTION:
        return true;
      default:
        DSP_DIAG(FALLBACK,
                 "TritonIRBuilder::isTritonMappable: op '%s' is categorized in OpCategoryTable.h "
                 "but has no buildOpTable() row (no lowering) — routing to native execution.",
                 opName.c_str());
        return false;
    }
  }
  // OpDescriptor traits are NOT sufficient for mappability. An op having traits
  // means it's classified for DSP segmentation, but that does NOT mean the Triton IR
  // builder can emit MLIR code for it. Only ops explicitly listed in getOpTable() or
  // OpCategoryTable.h have corresponding IR emission logic. The trait-based fallback
  // caused false positives (e.g. thresholdedrelu_bp classified as UNARY_ELEMENTWISE
  // but with no IR emission code), leading to KERNEL_FAILURE on compilation.
  DSP_DIAG(FALLBACK,
           "TritonIRBuilder::isTritonMappable: op '%s' has no entry in buildOpTable() or "
           "OpCategoryTable.h — routing to native execution. "
           "Add to OpCategoryTable.h for Triton compilation support.",
           opName.c_str());
  return false;
}

TritonOpCategory TritonIRBuilder::getOpCategory(const std::string& opName) {
  const auto& table = getOpTable();
  auto it = table.find(opName);
  if (it != table.end()) return it->second.category;
  // Fall back to OpCategoryTable.h (shared category-only table with broader coverage).
  const auto& catTable = getOpCategoryTable();
  auto catIt = catTable.find(opName);
  if (catIt != catTable.end()) return catIt->second;
  // Do NOT use an OpDescriptor trait-based fallback here. Descriptor traits classify
  // ops for DSP segmentation, but the Triton IR builder can only emit code for ops
  // explicitly listed in getOpTable() or OpCategoryTable.h. Using trait fallback causes
  // ops to be placed in ELEMENTWISE sections without IR emission support, leading to
  // empty kernels and KERNEL_FAILURE.
  DSP_DIAG(FALLBACK, "TritonIRBuilder::getOpCategory: op '%s' not found in buildOpTable() "
            "or OpCategoryTable.h — classifying as UNSUPPORTED for Triton. "
            "Add to OpCategoryTable.h for Triton compilation support.", opName.c_str());
  return TritonOpCategory::UNSUPPORTED;
}

bool TritonIRBuilder::isElementwiseCompatible(TritonOpCategory cat) {
  return sd::graph::isElementwiseCompatible(cat);
}

// ─── Kernel name generation ─────────────────────────────────────────────────

static uint64_t hashKernelNameFNV1a(const std::string& text) {
  return sd::graph::dsp::fnv1a64String(text);
}

std::string TritonIRBuilder::generateKernelName(NativeSlot* slots, int startSlot, int endSlot) {
  std::ostringstream ss;
  ss << "triton_fused";
  for (int i = startSlot; i <= endSlot; i++) {
    ss << "_" << slots[i].ident.opName;
  }
  std::string name = ss.str();
  if (name.size() > 200) {
    uint64_t suffixHash = hashKernelNameFNV1a(name);
    name = name.substr(0, 176) + "_h" + std::to_string(static_cast<unsigned long long>(suffixHash));
  }
  return name;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_TRITON
