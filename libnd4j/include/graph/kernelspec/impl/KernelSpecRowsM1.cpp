/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch M1: binary _bp ops (ops/declarable/generic/broadcastable/*.cpp). See KernelSpecBatchRows.h.
// Each row states the native gradient exactly; gradients are reduced over the broadcast axes of their
// input (bodyOutputs {k, true}), as add_bp/subtract_bp/multiply_bp do in KernelSpecOpTable.cpp.

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/OperandExtent.h>
#include <graph/kernelspec/RowGraph.h>
#include <graph/kernelspec/impl/KernelSpecBatchRows.h>
#include <graph/kernelspec/impl/KernelSpecBuiltinRegistration.h>
#include <ops/declarable/OpDescriptor.h>
#include <system/op_boilerplate.h>

#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

// relu_layer [x, w, b] -> relu(x * w + b) (nn/relu_layer.cpp:28-58): native runs ops::xw_plus_b into the output, then
// applyScalar(RELU, tArg 0 or 0.0) on it in place. The composite is those two row calls. The rule states what the
// graph is exact for: x, w, b and the output of one floating type (an FP8 call runs native's WIDEN_COMPUTE
// legalization, which the graph does not restate), and native's REQUIREd matrix / vector extents.
std::string reluLayerExtent(const OperandExtentCall& call) {
  if (call.inputShapes.size() != 3) return "relu_layer wires x, w and b";
  const DataType storage = call.inputType(0);
  if (!DataTypeUtils::isR(storage) || call.inputType(1) != storage || call.inputType(2) != storage ||
      call.outputType(0) != storage)
    return "the composite states one floating type for x, w, b and the output";
  if (storage == DataType::FLOAT8 || storage == DataType::FLOAT8_E5M2)
    return "an FP8 call, which native's FP8 legalization computes in FLOAT32";
  const std::vector<LongType>& x = call.inputShapes[0];
  const std::vector<LongType>& w = call.inputShapes[1];
  const std::vector<LongType>& b = call.inputShapes[2];
  if (x.size() != 2 || w.size() != 2 || b.size() != 1) return "relu_layer REQUIREs a matrix x and w and a vector b";
  if (x[1] != w[0]) return "relu_layer REQUIREs x's columns to equal w's rows";
  if (b[0] != w[1]) return "relu_layer REQUIREs b's length to equal w's columns";
  return std::string();
}

RowGraph buildReluLayerGraph() {
  RowGraph graph;
  graph.opLabel = "relu_layer";
  graph.realInputs = 3;
  graph.realOutputs = 1;
  graph.inputRanks = {2, 2, 1};
  graph.nodes = {
      {"xw_plus_b", {RowValue::input(0), RowValue::input(1), RowValue::input(2)}, RowValue::node(0), {}, {}, {}},
      {"relu", {RowValue::node(0)}, RowValue::output(0), {}, {ArgBinding::parentTArg(0, 0.0)}, {}},
  };
  graph.operandExtent = &reluLayerExtent;
  return graph;
}

}  // namespace

bool registerM1Rows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
    rowErr.clear();
  };
  (void)require;

  // The binary _bp signature (inputs x, y, gradO; outputs gradX, gradY), the same rule add_bp states in
  // KernelSpecOpTable.cpp binaryGradient: promotedF32 covers (F16|BF16|F32) -> F32 (uniform F32, promoted
  // F16/BF16, and mixed half/float gradients like (F16, F16, F32) -> F32) and promotedF64 covers
  // (F16|BF16|F32|F64) -> F64.
  auto binaryGradient = [](const char* name) {
    KernelTypeSignature promotedF32;
    promotedF32.inputs.assign(3, KDT_F16 | KDT_BF16 | KDT_F32);
    promotedF32.sameInputTypes = false;
    promotedF32.output = KDT_F32;
    promotedF32.outputRule = KernelOutputRule::ANY_IN_MASK;
    promotedF32.compute = KernelComputeType::OUTPUT;
    promotedF32.bodyDescribes = true;
    KernelTypeSignature promotedF64;
    promotedF64.inputs.assign(3, KDT_F16 | KDT_BF16 | KDT_F32 | KDT_F64);
    promotedF64.sameInputTypes = false;
    promotedF64.output = KDT_F64;
    promotedF64.outputRule = KernelOutputRule::ANY_IN_MASK;
    promotedF64.compute = KernelComputeType::OUTPUT;
    promotedF64.bodyDescribes = true;
    auto builder = KernelSpecBuilder(name)
                       .category(KernelCategory::BINARY_ELEMENTWISE)
                       .inputs(3)
                       .dtypes(KDT_F32 | KDT_F64)
                       .signature(promotedF32)
                       .signature(promotedF64)
                       .indexSpaceInput(2);
    return builder;
  };

  // divide.cpp:137-239 and realdiv.cpp:91-194 state the same gradient. gradX = eps / y. gradY =
  // -(eps * x) / (y * y) per element (the broadcast branch negates x before the product, which is exact).
  // Each native binary op rounds to the gradient type; the broadcast-axis sum is the row's sumsBroadcastAxes.
  auto divideGradients = [](ExprGraph& g) {
    const Expr x = g.input(0);
    const Expr y = g.input(1);
    const Expr eps = g.input(2);
    const Expr gradX = storageRound(eps / y);
    const Expr numerator = -storageRound(eps * x);
    const Expr denominator = storageRound(y * y);
    const Expr gradY = storageRound(storageRound(numerator) / denominator);
    return std::vector<Expr>{gradX, gradY};
  };

#if NOT_EXCLUDED(OP_divide)
  require(binaryGradient("divide_bp")
              .notes("divide_bp: gradX = eps / y; gradY = -(eps * x) / (y * y), each op rounded to the gradient "
                     "type (FLOAT32 for HALF/BFLOAT16); both reduced over their input's broadcast axes")
              .bodyOutputs(divideGradients, {{0, true}, {1, true}})
              .registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_realdiv)
  require(binaryGradient("realdiv_bp")
              .notes("realdiv_bp: the divide_bp gradient, gradX = eps / y; gradY = -(eps * x) / (y * y); each op "
                     "rounded to the gradient type; both reduced over their input's broadcast axes")
              .bodyOutputs(divideGradients, {{0, true}, {1, true}})
              .registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_reversedivide)
  // reverse_divide.cpp:54-171. Forward z = y / x, so gradX = -(eps * y) / (x * x) and gradY = eps / x.
  require(binaryGradient("reversedivide_bp")
              .notes("reversedivide_bp (z = y / x): gradX = -(eps * y) / (x * x); gradY = eps / x; each op rounded "
                     "to the gradient type; both reduced over their input's broadcast axes")
              .bodyOutputs(
                  [](ExprGraph& g) {
                    const Expr x = g.input(0);
                    const Expr y = g.input(1);
                    const Expr eps = g.input(2);
                    const Expr numerator = storageRound(eps * y);
                    const Expr denominator = storageRound(x * x);
                    const Expr gradX = -storageRound(numerator / denominator);
                    const Expr gradY = storageRound(eps / x);
                    return std::vector<Expr>{gradX, gradY};
                  },
                  {{0, true}, {1, true}})
              .registerSpec(&rowErr));
#endif
  // Same-type binary gradient (no FLOAT32 promotion): the gradient carries each input's own dtype, the
  // native shape fn returns CONSTANT(x) / CONSTANT(y). Used by reversesubtract_bp below.
  auto sameTypeBinaryGradient = [](const char* name) {
    KernelTypeSignature floating;
    floating.inputs.assign(3, KDT_FLOAT_TYPES);
    floating.output = KDT_FLOAT_TYPES;
    floating.bodyDescribes = true;
    return KernelSpecBuilder(name)
        .category(KernelCategory::BINARY_ELEMENTWISE)
        .inputs(3)
        .dtypes(KDT_FLOAT_TYPES)
        .signature(floating)
        .indexSpaceInput(2);
  };

#if NOT_EXCLUDED(OP_reversesubtract)
  {
    // reverse_subtract.cpp:61-102: z = y - x, so gradX = -eps and gradY = eps. gradX is summed over x's
    // broadcast axes BEFORE its negation (as subtract_bp, KernelSpecOpTable.cpp:4654-4661), so -0 matches.
    KernelOutputSpec gradX{0, true};
    gradX.epilogue.setRoot(-gradX.epilogue.input(0));
    require(sameTypeBinaryGradient("reversesubtract_bp")
                .notes("reversesubtract_bp (z = y - x): gradX = -eps reduced over x's broadcast axes; gradY = eps "
                       "reduced over y's broadcast axes; output dtypes are the input dtypes")
                .bodyOutputs([](ExprGraph& g) { return std::vector<Expr>{g.input(2), g.input(2)}; },
                             {gradX, {1, true}})
                .registerSpec(&rowErr));
  }
#endif
#if NOT_EXCLUDED(OP_squaredsubtract)
  // squared_subtract.cpp:68-176: z = (x - y)^2, so gradX = eps * (2 * (x - y)) and gradY = eps * (2 * (y - x)).
  // Each native op rounds to the input storage type (ts = 2 in x's dtype, :77); each per-element product is
  // reduced over its input's broadcast axes (broadcast branch :127-167; the scalar branch multiplies per element
  // before its sum, :100-123).
  require(sameTypeBinaryGradient("squaredsubtract_bp")
              .notes("squaredsubtract_bp (z = (x - y)^2): gradX = eps * (2 * (x - y)), gradY = eps * (2 * (y - x)), "
                     "each op rounded to the input dtype, both reduced over their input's broadcast axes")
              .bodyOutputs(
                  [](ExprGraph& g) {
                    const Expr x = g.input(0);
                    const Expr y = g.input(1);
                    const Expr eps = g.input(2);
                    const Expr gradX = storageRound(eps * storageRound(g.c(2.0) * storageRound(x - y)));
                    const Expr gradY = storageRound(eps * storageRound(g.c(2.0) * storageRound(y - x)));
                    return std::vector<Expr>{gradX, gradY};
                  },
                  {{0, true}, {1, true}})
              .registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_floordiv)
  // floordiv.cpp:97-125: the gradient is zero. gradX->assign(0.0f) and gradY->assign(0.0f) (:110-112), each
  // shaped like its input (shape fn :117-125). eps is not read (0 * NaN would differ from native's zeros).
  require(sameTypeBinaryGradient("floordiv_bp")
              .notes("floordiv_bp: gradX and gradY are +0 of their input shapes; eps is not read")
              .bodyOutputs([](ExprGraph& g) { return std::vector<Expr>{g.c(0.0), g.c(0.0)}; },
                           {{0, true}, {1, true}})
              .registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_floormod)
  // floormod.cpp:54-137. Forward z = x - y * floor(x / y): gradX = eps reduced over x's broadcast axes
  // (:89-95); contribution = -(floor(x / y) * eps) in the gradient type (:84-87), reduced over y's axes
  // (:98-104). The FloorDiv quotient is native double (KernelSpecFusedMembers.cpp:332-357), so it sits in
  // DOUBLE compute scope and is rounded to the gradient type before the product.
  require(binaryGradient("floormod_bp")
              .notes("floormod_bp (z = x - y * floor(x / y)): gradX = eps reduced over x's broadcast axes; gradY = "
                     "-(floor(x / y) * eps) reduced over y's broadcast axes; gradient type FLOAT32 for HALF/BFLOAT16")
              .bodyOutputs(
                  [](ExprGraph& g) {
                    const Expr x = g.input(0);
                    const Expr y = g.input(1);
                    const Expr eps = g.input(2);
                    Expr quotient = floor(x / y);
                    g.setNodePolicy(quotient, DataType::DOUBLE, false);
                    const Expr gradY = -storageRound(storageRound(quotient) * eps);
                    return std::vector<Expr>{eps, gradY};
                  },
                  {{0, true}, {1, true}})
              .registerSpec(&rowErr));
#endif

  // ---- merge _bp (transforms/merge_{add,avg,max}.cpp) ---------------------------------------------------------------
  // N forward inputs and the gradient -> N gradients, each of its forward input's shape (validateInputDimensionsMatch).
  // Each row states the two-input form (inputs x0, x1, gradient; outputs gradX0, gradX1) exactly: a lane admits a call
  // whose arity is the row's and declines another, which native runs. The signatures are the all-one-type cells; a
  // mixed call (an output of another type) is native's converting store / staged routing, which no signature claims.
  // mergeadd_bp forwards the gradient unchanged: IDENTITY, which names no trait. mergeavg_bp and mergemax_bp compute
  // each gradient per position over the operands: BINARY_ELEMENTWISE, the category their descriptors state
  // (OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_VARIADIC_ELEMENTWISE, as the forward merges).
  auto mergeGradient = [](const char* name, KernelCategory category) {
    KernelSpecBuilder builder(name);
    builder.category(category).traits(kernelCategoryTrait(category)).inputs(3).indexSpaceInput(2);
    return builder;
  };
#if NOT_EXCLUDED(OP_mergeadd)
  // helpers::mergeAddBp_ (helpers/cpu/merge.cpp:523, SD_COMMON_TYPES): every output takes the gradient unchanged.
  require(mergeGradient("mergeadd_bp", KernelCategory::IDENTITY)
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(builtinNativeFloatSignature(3))
              .signature(builtinIntegerSignature(3))
              .signature(builtinDescribedBoolSignature(3, "mergeAddBp_'s bool instantiation copies the gradient"))
              .notes("mergeadd_bp (two inputs): gradX0 = gradX1 = gradient, a bit copy")
              .bodyOutputs([](ExprGraph& g) { return std::vector<Expr>{g.input(2), g.input(2)}; },
                           {{0, false}, {1, false}})
              .registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_mergeavg)
  // helpers::mergeAvgBp_ (helpers/cpu/merge.cpp:407-454, SD_FLOAT_TYPES): v = gradient / T(N) in T, stored to every
  // output. A HALF / BFLOAT16 quotient formed in FLOAT32 and rounded once is that T division.
  require(mergeGradient("mergeavg_bp", KernelCategory::BINARY_ELEMENTWISE)
              .dtypes(KDT_FLOAT_TYPES)
              .signature(builtinNativeFloatSignature(3))
              .notes("mergeavg_bp (two inputs): gradX0 = gradX1 = gradient / 2 in the gradient's type")
              .bodyOutputs(
                  [](ExprGraph& g) {
                    const Expr share = g.input(2) / g.c(2.0);
                    return std::vector<Expr>{share, share};
                  },
                  {{0, false}, {1, false}})
              .registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_mergemax)
  // helpers::mergeMaxBp_ (helpers/cpu/merge.cpp:256-340, SD_COMMON_TYPES) on one storage type: the forward's winner
  // (fold from input 0; operand i displaces the running max by sd_mergeMaxWins: the running max is not NaN and the
  // operand is NaN or strictly greater, ADR-0182) takes the gradient, every other output +0 (OUTPUT_NULLIFIED).
  require(mergeGradient("mergemax_bp", KernelCategory::BINARY_ELEMENTWISE)
              .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL)
              .signature(builtinNativeFloatSignature(3))
              .signature(builtinIntegerSignature(3))
              .signature(builtinDescribedBoolSignature(
                  3, "mergeMaxBp_'s bool instantiation: true displaces false, the same strict operand > max rule"))
              .notes("mergemax_bp (two inputs): the gradient goes to input 1 when it wins the NaN-first max "
                     "(x0 not NaN and (x1 NaN or x1 > x0)), else to input 0; the other gradient is +0")
              .bodyOutputs(
                  [](ExprGraph& g) {
                    const Expr x0 = g.input(0);
                    const Expr x1 = g.input(1);
                    const Expr gradient = g.input(2);
                    const Expr secondWins = logicalAnd(logicalNot(ne(x0, x0)), logicalOr(ne(x1, x1), x1 > x0));
                    return std::vector<Expr>{select(secondWins, g.c(0.0), gradient),
                                             select(secondWins, gradient, g.c(0.0))};
                  },
                  {{0, false}, {1, false}})
              .registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_relu_layer)
  {
    // MATMUL: a contraction whose program is the graph, as lora_matmul's and fused_gemm_swiglu_bp's; the descriptor
    // states OP_TRAIT_MATMUL. Sample x [2, 4], w [4, 3], b [3]; tArg 0 (the RELU cutoff) defaults to 0.
    static const RowGraph graph = buildReluLayerGraph();
    require(KernelSpecBuilder("relu_layer")
                .category(KernelCategory::MATMUL)
                .traits(kernelCategoryTrait(KernelCategory::MATMUL))
                .dtypes(KDT_COMMON_TYPES)
                .inputs(3)
                .sampleInputShapes({{2, 4}, {4, 3}, {3}})
                .notes("relu_layer: relu(xw_plus_b(x, w, b), cutoff tArg 0), a composite of the xw_plus_b and relu rows")
                .composite(&graph)
                .registerSpec(&rowErr));
  }
#endif
  return ok;
}

}  // namespace kernelspec
}  // namespace sd
