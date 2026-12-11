/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch E (plan E1-E5): the body-less plan-level rows. Switch/Merge
// style ops are CONTROL, the list family is LIST, assert/print/seed/checkpoint
// copy ops are HOST_EFFECT. Each row states arity, operand roles and dtypes
// (ADR-0161 signature) and nothing else; its lane verdict is NATIVE_DEFERRED
// (KernelLaneCoverage.cpp centralLaneCoverage: the lane neither lowers nor
// declines the row, the plan runs it).
// The test fixtures and the string ops are NOT rows -- they are named
// coverage-contract exemptions (CoverageExemptions.cpp). Rows land here as each
// op's plan mechanism is stated; see KernelSpecBatchRows.h.
//
// Rows (every one guarded by the NOT_EXCLUDED macro its own op's translation unit and header use, so a selective build
// registers exactly the rows of the ops it compiles):
//   CONTROL      autoregressive_decode, Switch, While, OpScope, Conditional, Return, invoke
//   LIST         clone_list, create_list, delete_list, gather_list, pick_list, read_list, scatter_list, size_list,
//                split_list, stack_list, unstack_list, write_list
//   HOST_EFFECT  Assert, check_numerics, checkpoint_offload_d2h, checkpoint_prefetch_h2d, get_seed, print_affinity,
//                print_variable, random_crop, set_seed
// Each row's dtype mask is the set its op's own DECLARE_TYPES admits at the operand that keys the census cell (an op
// that declares none takes DeclarableOp::registerTypes' same-mode, any-type default: KDT_COMMON_TYPES, the widest
// mask a row can state); its arity is the one its descriptor declares, the minimum where it declares a variadic count.

#include <graph/kernelspec/KernelDTypeBits.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/impl/KernelSpecBatchRows.h>
#include <system/op_boilerplate.h>

#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

// A body-less plan-level identity row (ADR-0169 decision 2): the op's name, its category, the arity its descriptor
// declares and the dtypes its DECLARE_TYPES admits -- never a body, a reduction or any other program
// (KernelSpec::validate rejects one on these categories). category() resets the arity, so inputs() follows it.
KernelSpecBuilder planRow(const char* name, KernelCategory category, int inputs, uint32_t dtypes) {
  KernelSpecBuilder builder(name);
  builder.category(category).traits(kernelCategoryTrait(category)).dtypes(dtypes).inputs(inputs);
  return builder;
}

// The storage types a KernelDTypeMask names, in kernelDTypeBitNames() order.
std::vector<DataType> storageTypesOf(uint32_t mask) {
  std::vector<DataType> types;
  for (const auto& bit : kernelDTypeBitNames())
    if ((mask & bit.first) != 0) types.push_back(kernelDTypeBitToDataType(bit.first));
  return types;
}

}  // namespace

bool registerERows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
    rowErr.clear();
  };
  (void)require;

#if NOT_EXCLUDED(OP_autoregressive_decode)
  // autoregressive_decode (nn/autoregressive_decode.cpp, guarded by
  // OP_autoregressive_decode): the whole native decode loop as one op. It is
  // control flow, not a kernel: the host drives a data-dependent number of
  // replays of the decoder plan the op is handed (plan and context handles ride
  // in iArgs 5-8), sampling a token between replays and stopping on EOS, a stop
  // sequence or maxNewTokens (OP_TRAIT_NATIVE_HOST_LOOP: "host-orchestrated
  // per-step control loop", NativeSlot::requiresLiveHostExecution -- the slot
  // runs live on the host, never inside a lane's segment or a captured graph).
  // The ops of the decoder body are ordinary plan slots with rows of their own,
  // so what a lane covers of a decode is the coverage of those rows; this row
  // states only the op's identity (ADR-0169 decision 2), and every lane's
  // verdict for it is NATIVE_DEFERRED with that explanation.
  //
  // Identity: three required inputs (prefill embeddings, embedding table, input
  // ids; further optional inputs carry the attention mask, position ids, KV
  // buffers and the plan's external inputs) and the dtypes the op's own
  // DECLARE_TYPES admits (floating inputs, INT64 ids, INT8 quantized KV). The declared call
  // arguments are what native reads BEFORE the body runs: the op's
  // NATIVE_HOST_LOOP_OP_IMPL(autoregressive_decode, 3, 3, false, 3, 5) declares 3 tArgs and
  // 5 iArgs as its minimum (autoregressive_decode.cpp). iArg 0 (maxNewTokens) sizes the three
  // outputs -- generated token ids INT64 [maxNewTokens], token count INT64 [1], timing FLOAT32
  // [16]. The 3 tArgs are the sampler contract (0: temperature, 1: topP, 2: topK as a double,
  // the op's own documented order); their sample values are the op's own defaults (a neutral
  // temperature, no nucleus cut, no top-k cut), declared here on the row so the census samples
  // a call native ACCEPTS, as for every other row. Without them the op refuses the call before
  // its body runs ("3 TArgs, 0 supplied").
  require(KernelSpecBuilder("autoregressive_decode")
              .category(KernelCategory::CONTROL)
              .traits(kernelCategoryTrait(KernelCategory::CONTROL))
              .dtypes(KDT_F32 | KDT_F16 | KDT_BF16 | KDT_F64 | KDT_I64 | KDT_I32 | KDT_I8)
              .inputs(3)
              .iArgDefault("maxNewTokens", 0, 4)
              .sampleTArgs({1.0, 1.0, 0.0})
              .registerSpec(&rowErr));
#endif

  // ---- CONTROL -----------------------------------------------------------------------------------------------------

#if NOT_EXCLUDED(OP_Switch)
  // Switch (flow/flow_control_ops.cpp, DIVERGENT_OP_IMPL(Switch, 2, 2, true), guard OP_Switch; synonyms switch, if):
  // the branch op. NativePlanCompiler.cpp resolves a node named "switch" to a CF_SWITCH control slot before any op
  // lookup (ADR-0153: data routing that leaves one output live and the other dead), so the plan runs it and no lane
  // lowers or declines it. Identity: (signal, condition) -> (branch 0, branch 1). The op declares no DECLARE_TYPES, so
  // it takes DeclarableOp::registerTypes' same-mode, any-type default.
  require(planRow("Switch", KernelCategory::CONTROL, 2, KDT_COMMON_TYPES)
              .literalIntInput(1, {1}, DataType::BOOL)
              .registerSpec(&rowErr));
#endif

  // While, OpScope, Conditional, Return (flow/flow_control_ops.cpp, LOGIC_OP_IMPL; the guards are OP_While, OP_Scope
  // -- OpScope's own guard in both its header and its source -- OP_Conditional and OP_Return): the GraphExecutioner's
  // loop, scope, branch and return nodes. LogicOp::validateAndExecute is a placeholder ("LogicOps should NOT be ever
  // called", BAD_INPUT) and LogicOp::calculateOutputShape returns no shapes: the control flow is the executor's,
  // around the ops of its scopes, which are ordinary slots with rows and lane verdicts of their own. The descriptor
  // declares no arity beyond the default one input and one output and no DECLARE_TYPES (same-mode, any type). The
  // empty shape list is a LogicOp's answer by design, which describeRowSample's sample builder takes for a CONTROL
  // row (RowDispatchDescribe.cpp, noStaticOutputShapes).
#if NOT_EXCLUDED(OP_While)
  require(planRow("While", KernelCategory::CONTROL, 1, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_Scope)
  require(planRow("OpScope", KernelCategory::CONTROL, 1, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_Conditional)
  require(planRow("Conditional", KernelCategory::CONTROL, 1, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_Return)
  require(planRow("Return", KernelCategory::CONTROL, 1, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_invoke)
  // invoke (parity_ops/invoke.cpp, CUSTOM_OP_IMPL(invoke, 2, 2, false, 0, 0), guard OP_invoke): the call of another
  // graph (SameDiff's function invocation), present in libnd4j for metadata only -- its body returns VALIDATION and
  // its shape function returns an empty SHAPELIST, so the call is the executor's, never a kernel's. The empty shape
  // list is the CONTROL answer describeRowSample's sample builder takes (RowDispatchDescribe.cpp, noStaticOutputShapes).
  // Identity: two inputs (the descriptor's minimum); DECLARE_TYPES: ANY in and out, the same-mode any-type mask.
  require(planRow("invoke", KernelCategory::CONTROL, 2, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif

  // ---- LIST --------------------------------------------------------------------------------------------------------

  // The twelve list ops (generic/list/*.cpp, LIST_OP_IMPL, each guarded by OP_<name>) operate on the NDArrayList the
  // plan threads between slots, never on a tensor kernel: DeclarableListOp (impl/DeclarableListOp.cpp) grants every
  // one OP_TRAIT_NATIVE_HOST_LOOP | OP_TRAIT_DYNAMIC_OUTPUT_SIZE | OP_TRAIT_STATEFUL and InputType_NUMERIC_SET, which
  // NativeSlot::isListOp() reads (ADR-0152: list slots, executeListSlot), and its calculateOutputShape throws "should
  // never be called" -- a list has no static shape function, which describeRowSample's sample builder takes for a LIST
  // row (RowDispatchDescribe.cpp, noStaticOutputShapes). None declares DECLARE_TYPES, so each takes the same-mode,
  // any-type default (KDT_COMMON_TYPES). Arity is the LIST_OP_IMPL count: the list handle is input 0, then the index /
  // value / size operands; create_list (-2) takes its height from an iArg or one optional input and has no list
  // operand yet, delete_list (-2) takes the list and an optional index.
#if NOT_EXCLUDED(OP_clone_list)
  require(planRow("clone_list", KernelCategory::LIST, 1, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_create_list)
  require(planRow("create_list", KernelCategory::LIST, 0, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_delete_list)
  require(planRow("delete_list", KernelCategory::LIST, 1, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_gather_list)
  require(planRow("gather_list", KernelCategory::LIST, 2, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_pick_list)
  require(planRow("pick_list", KernelCategory::LIST, 1, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_read_list)
  require(planRow("read_list", KernelCategory::LIST, 1, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_scatter_list)
  require(planRow("scatter_list", KernelCategory::LIST, 1, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_size_list)
  require(planRow("size_list", KernelCategory::LIST, 1, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_split_list)
  require(planRow("split_list", KernelCategory::LIST, 2, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_stack_list)
  require(planRow("stack_list", KernelCategory::LIST, 1, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_unstack_list)
  require(planRow("unstack_list", KernelCategory::LIST, 1, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif
#if NOT_EXCLUDED(OP_write_list)
  require(planRow("write_list", KernelCategory::LIST, 2, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif

  // ---- HOST_EFFECT -------------------------------------------------------------------------------------------------

#if NOT_EXCLUDED(OP_Assert)
  // Assert (parity_ops/assert.cpp, OP_IMPL(Assert, 1, 1, false), guard OP_Assert): reads element 0 of its condition
  // on the host and fails the node ("Assertion failed for node") when it is false; a held assertion forwards its
  // input. One input; DECLARE_TYPES: any input type, same mode (the output has the input's shape and type), FP8
  // included, so the mask names KDT_FP8_TYPES beside KDT_COMMON_TYPES. The condition's samples hold a TRUE value in
  // every element (operandEdges at every storage the row admits): the generic fill puts 0 / false at element 0 in
  // every dtype, so each cell would exercise only the refusal. BOOL's one true value is 1; every other storage takes
  // small positive integers exact in all of them, E4M3 and E5M2 included.
  {
    const uint32_t assertDtypes = static_cast<uint32_t>(KDT_COMMON_TYPES) | static_cast<uint32_t>(KDT_FP8_TYPES);
    require(planRow("Assert", KernelCategory::HOST_EFFECT, 1, assertDtypes)
                .operandEdges(0, {edgeAt(1.0)}, {DataType::BOOL})
                .operandEdges(0, {edgeAt(1.0), edgeAt(2.0), edgeAt(3.0), edgeAt(5.0), edgeAt(7.0)},
                              storageTypesOf(assertDtypes & ~static_cast<uint32_t>(KDT_BOOL)))
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_check_numerics)
  // check_numerics (parity_ops/check_numerics.cpp, CUSTOM_OP_IMPL(check_numerics, -1, 1, true, 0, 0), guard
  // OP_check_numerics): reduces IsFinite over its input on the host and fails the node ("CheckNumerics: ...", with the
  // optional UTF8 message input 1) when an element is NaN or infinite; a finite input is forwarded unchanged. Like
  // Assert, the result is the host-side check, not a tensor transform. One input (input 1 is the optional message);
  // DECLARE_TYPES: ALL_FLOATS in and out, the output has the input's shape and type. The generic sample fill is finite,
  // so the sample is a call native accepts.
  require(planRow("check_numerics", KernelCategory::HOST_EFFECT, 1, KDT_FLOAT_TYPES).registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_checkpoint_offload_d2h)
  // checkpoint_offload_d2h (nn/async_checkpoint_offload.cpp, CUSTOM_OP_IMPL(checkpoint_offload_d2h, 1, 1, false, 0, 2),
  // guard OP_checkpoint_offload_d2h): the async device-to-pinned-host checkpoint copy -- a cross-device transfer
  // issued by checkpointOffloadD2H (the stream and pinned flag ride in iArgs 0 and 1, which the shape function does
  // not read), not a kernel. DECLARE_TYPES: ALL_FLOATS, ALL_INTS and BOOL in and out; the output has the input's
  // shape and type.
  require(planRow("checkpoint_offload_d2h", KernelCategory::HOST_EFFECT, 1, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_checkpoint_prefetch_h2d)
  // checkpoint_prefetch_h2d (nn/async_checkpoint_offload.cpp, CUSTOM_OP_IMPL(checkpoint_prefetch_h2d, 1, 1, false, 0, 1),
  // guard OP_checkpoint_prefetch_h2d): the host-to-device prefetch of an offloaded checkpoint; the target device rides
  // in iArg 0. Same types and shape rule as checkpoint_offload_d2h.
  require(planRow("checkpoint_prefetch_h2d", KernelCategory::HOST_EFFECT, 1, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_get_seed)
  // get_seed (random/get_seed.cpp, NATIVE_HOST_LOOP_OP_IMPL(get_seed, -2, 1, false, 0, 0), guard OP_get_seed):
  // writes the active generator's root state to a scalar INT64 on the host (OP_TRAIT_NATIVE_HOST_LOOP, so the plan
  // runs the slot live and never records it into a capture; NativeDynamicShapePlan.h names the host RNG control ops).
  // Its optional inputs only order it after other ops and its shape function never reads one, so the row states the
  // generator form: no input, and the one dtype its DECLARE_TYPES gives the output (INT64), which keys the census cell.
  require(planRow("get_seed", KernelCategory::HOST_EFFECT, 0, KDT_I64).registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_print_affinity)
  // print_affinity (util/print_affinity.cpp, CUSTOM_OP_IMPL(print_affinity, 1, 1, true, 0, 0), guard
  // OP_print_affinity): prints the operand's host/device actuality, affinity and pointers (sd_printf) and returns a
  // scalar INT32 placeholder -- a host print, no tensor result. DECLARE_TYPES: input 0 any type (input 1 strings).
  require(planRow("print_affinity", KernelCategory::HOST_EFFECT, 1, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_print_variable)
  // print_variable (util/print_variable.cpp, CUSTOM_OP_IMPL(print_variable, 1, 1, true, 0, 0), guard
  // OP_print_variable): prints the operand (printIndexedBuffer, or print_special on a device backend) under an
  // optional string message and returns a scalar INT32 placeholder. DECLARE_TYPES: input 0 any type (input 1 strings).
  require(planRow("print_variable", KernelCategory::HOST_EFFECT, 1, KDT_COMMON_TYPES).registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_random_crop)
  // random_crop (random/random_crop.cpp, NATIVE_HOST_LOOP_OP_IMPL(random_crop, 2, 1, false, 0, 0), guard
  // OP_random_crop; ADR-0169 names no category for it). A window of its input at an offset drawn from the context
  // generator, copied by the backend executioner's assign: helpers/impl/random_crop.cpp runs it entirely on the host
  // for every backend and keeps it live under graph capture (OP_TRAIT_STATEFUL | OP_TRAIT_NATIVE_HOST_LOOP,
  // NativeSlot::requiresLiveHostExecution), like the other host RNG control ops, so the plan performs it and no lane
  // has a program for it -- HOST_EFFECT is the body-less category that states exactly that. DECLARE_TYPES: any type,
  // same mode (the output has the input's type). The shape function sizes the output from the VALUES of input 1
  // (OP_TRAIT_VALUE_DEPENDENT_SHAPE, shape-value input 1), so the sample states them: a [4, 4] input cropped to the
  // [2, 2] shape vector.
  require(planRow("random_crop", KernelCategory::HOST_EFFECT, 2, KDT_COMMON_TYPES)
              .sampleInputShapes({{4, 4}, {2}})
              .literalIntInput(/*operandIndex*/ 1, {2, 2}, DataType::INT64, {2})
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_set_seed)
  // set_seed (random/set_seed.cpp, NATIVE_HOST_LOOP_OP_IMPL(set_seed, -2, 1, false, 0, -2), guard OP_set_seed):
  // reseeds the active generator in place (an iArg, or one scalar integer operand when it has none) and writes the
  // seed to a scalar float output -- seed state, a host step the plan runs live (OP_TRAIT_STATEFUL |
  // OP_TRAIT_NATIVE_HOST_LOOP). DECLARE_TYPES: integer seed operand (ALL_INTS), float output (ALL_FLOATS); the row
  // states the operand form, whose type keys the census cell. The body REQUIRE_TRUEs a scalar seed operand
  // (set_seed.cpp:49), so the sample operand is rank 0; the shape function ignores it and always returns a scalar
  // (FLOAT32, or D_ARG(0)).
  require(planRow("set_seed", KernelCategory::HOST_EFFECT, 1, KDT_INTEGER_TYPES)
              .sampleInputShapes({{}})
              .registerSpec(&rowErr));
#endif

  return ok;
}

}  // namespace kernelspec
}  // namespace sd
