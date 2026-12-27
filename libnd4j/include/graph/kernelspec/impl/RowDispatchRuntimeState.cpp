/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <array/DataTypeUtils.h>
#include <execution/KernelStatusRecord.h>
#include <graph/RandomGenerator.h>
#include <graph/RandomGeneratorDeviceState.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/LaneKind.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/IndexWidth.h>
#include <graph/kernelspec/RuntimeShapeTable.h>
#include <ops/declarable/helpers/stridedSliceHelpers.h>
#include <ops/declarable/helpers/token_sample_semantics.h>
#include <system/op_boilerplate.h>

#include <cstring>
#include <limits>
#include <sstream>

namespace sd {
namespace kernelspec {
namespace {

RuntimeStateContent runtimeContent(const RowDispatch& dispatch, size_t stateIndex) {
  if (stateIndex >= dispatch.runtimeState.size() ||
      dispatch.runtimeStateContents.size() != dispatch.runtimeState.size())
    THROW_EXCEPTION("runtimeStateBytes: runtime operands and content descriptors do not match");
  if (dispatch.runtimeState[stateIndex].role != OperandRole::RUNTIME_STATE)
    THROW_EXCEPTION("runtimeStateBytes: expected a runtime-state operand");
  return dispatch.runtimeStateContents[stateIndex];
}

bool isScalarOperand(const RowDispatch& dispatch, size_t stateIndex) {
  const RuntimeStateContent content = runtimeContent(dispatch, stateIndex);
  return content == RuntimeStateContent::STEP_SEED || content == RuntimeStateContent::GENERATED_OFFSET;
}

// SHAPE_TABLE (ADR-0194): the dispatch's operand records, serialized at the
// width class the operand's element type names. The plan's own described
// shapes and strides are the values: they are fixed for the plan, and
// another plan sharing the artifact binds its own table.
std::vector<uint8_t> shapeTableBytes(const RowDispatch& dispatch, size_t stateIndex,
                                     const std::vector<LongType>& iArgs) {
  const SlotOperand& operand = dispatch.runtimeState[stateIndex];
  if (operand.type != DataType::INT32 && operand.type != DataType::INT64)
    THROW_EXCEPTION("runtimeStateBytes: SHAPE_TABLE must be an INT32 or INT64 operand");
  const RuntimeShapeTableLayout layout = RuntimeShapeTableLayout::of(dispatch.slot, shapeTableArgumentCount(dispatch));
  if (operand.shape != std::vector<LongType>{static_cast<LongType>(layout.words())} ||
      operand.strides != std::vector<LongType>{1})
    THROW_EXCEPTION("runtimeStateBytes: SHAPE_TABLE operand is not the dense table its slot's layout states");
  std::vector<int64_t> words;
  // The runtime integral scalars from this execution's own iArgs (ruling 4551550c condition 3: the existing refresh).
  writeRuntimeShapeTable(layout, dispatch.slot, dispatch.shapeTableIArgs, iArgs, integralScalarValues(dispatch, iArgs),
                         words);
  // Condition 2: a word past the narrow range was described WIDE (appendRuntimeShapeTable); a NARROW table it no
  // longer fits is refused by runtimeShapeTableBytes, never truncated.
  return runtimeShapeTableBytes(words,
                                operand.type == DataType::INT32 ? IndexWidthClass::NARROW : IndexWidthClass::WIDE);
}

void validateRuntimeState(const RowDispatch& dispatch, size_t stateIndex) {
  if (runtimeContent(dispatch, stateIndex) != RuntimeStateContent::GENERATOR)
    THROW_EXCEPTION("runtimeStateGenerator: the operand does not hold a generator");
  const SlotOperand& operand = dispatch.runtimeState[stateIndex];
  if (operand.role != OperandRole::RUNTIME_STATE || operand.type != DataType::UINT32 ||
      operand.shape != std::vector<LongType>{4})
    THROW_EXCEPTION("runtimeStateGenerator: expected a UINT32[4] generator operand");
  if (dispatch.randomStateSource == RowDispatch::RandomStateSource::NONE)
    THROW_EXCEPTION("runtimeStateGenerator: the dispatch declares no random stream");
}

LongType iArgAt(const std::vector<LongType>& iArgs, int ordinal, const char* what) {
  if (ordinal < 0 || static_cast<size_t>(ordinal) >= iArgs.size()) {
    const std::string message = std::string("runtimeStateBytes: the execution's IArgs carry no ") + what;
    THROW_EXCEPTION(message.c_str());
  }
  return iArgs[static_cast<size_t>(ordinal)];
}

// BOUND_WORDS (ADR-0194): word k of the dispatch's tArg bounds in the
// operand's T, from the execution's live tArgs (scalarBoundWordBits, the
// words clip_bound_words.h defines for native and every lane alike).
std::vector<uint8_t> boundWordBytes(const RowDispatch& dispatch, size_t stateIndex, const std::vector<double>& tArgs) {
  const SlotOperand& operand = dispatch.runtimeState[stateIndex];
  if (operand.shape != std::vector<LongType>{1} || operand.strides != std::vector<LongType>{1})
    THROW_EXCEPTION("runtimeStateBytes: a BOUND_WORDS operand is one dense element");
  int word = 0;
  for (size_t state = 0; state < stateIndex; ++state)
    if (runtimeContent(dispatch, state) == RuntimeStateContent::BOUND_WORDS) ++word;
  const KernelSpec* spec = dispatch.map.invocation.spec;
  if (spec == nullptr || word >= scalarBoundWordCount(spec))
    THROW_EXCEPTION("runtimeStateBytes: the dispatch's row declares no such bound word");
  const uint64_t bits =
      scalarBoundWordBits(spec, operand.type, tArgs.data(), static_cast<int>(tArgs.size()), word);
  std::vector<uint8_t> bytes(static_cast<size_t>(DataTypeUtils::sizeOf(operand.type)));
  for (size_t byte = 0; byte < bytes.size(); ++byte) bytes[byte] = static_cast<uint8_t>(bits >> (byte * 8));
  return bytes;
}

// How many leading tArgs are BOUND_WORDS bounds: half the dispatch's words
// (a value and a compare per bound).
size_t boundWordTArgCount(const RowDispatch& dispatch) {
  size_t words = 0;
  for (size_t state = 0; state < dispatch.runtimeState.size(); ++state)
    if (runtimeContent(dispatch, state) == RuntimeStateContent::BOUND_WORDS) ++words;
  return words / 2;
}

bool hasTokenParamsState(const RowDispatch& dispatch) {
  for (size_t state = 0; state < dispatch.runtimeState.size(); ++state)
    if (runtimeContent(dispatch, state) == RuntimeStateContent::TOKEN_PARAMS) return true;
  return false;
}

std::vector<uint8_t> tokenParamsBytes(const RowDispatch& dispatch, size_t stateIndex,
                                      const std::vector<LongType>& iArgs, const std::vector<double>& tArgs) {
  const SlotOperand& operand = dispatch.runtimeState[stateIndex];
  if (operand.type != DataType::FLOAT32 && operand.type != DataType::DOUBLE)
    THROW_EXCEPTION("runtimeStateBytes: TOKEN_PARAMS must be FLOAT32 or DOUBLE");
  const bool asDouble = operand.type == DataType::DOUBLE;
  auto tArgAt = [&](size_t i, double fallback) { return i < tArgs.size() ? tArgs[i] : fallback; };
  std::vector<double> values;
  if (dispatch.kind == RowProgramKind::TOKEN_SAMPLER) {
    const double temperature = tArgAt(0, 0.0);
    const double topP = tArgAt(1, 0.0);
    const int32_t topK = !iArgs.empty() ? static_cast<int32_t>(iArgs[0]) : 0;
    const double invTemp = static_cast<double>(ops::helpers::tokenSampleInverseTemperature(temperature));
    const double topPF = static_cast<double>(static_cast<float>(topP));
    values = {invTemp, static_cast<double>(topK), topPF, static_cast<double>(topK > 0 ? topK - 1 : 0)};
  } else if (dispatch.kind == RowProgramKind::TOKEN_FILTER) {
    const auto kind = dispatch.tokenFilter.kind;
    if (kind == TokenSamplerExpansion::PENALTIES) {
      const double rep = tArgAt(0, 1.0);
      const double freq = tArgAt(1, 0.0);
      const double pres = tArgAt(2, 0.0);
      const double minP = tArgAt(3, 0.0);
      const double logMinP = minP > 0.0 ? ops::helpers::tokenSampleMinPLogThreshold<double>(minP) : 0.0;
      values = {rep, freq, pres, logMinP};
    } else if (kind == TokenSamplerExpansion::TYPICAL_P) {
      values = {tArgAt(0, 1.0)};
    } else if (kind == TokenSamplerExpansion::XTC) {
      values = {tArgAt(0, 0.0), tArgAt(1, 0.1)};
    } else {
      THROW_EXCEPTION("runtimeStateBytes: TOKEN_PARAMS on unsupported TOKEN_FILTER kind");
    }
  } else {
    THROW_EXCEPTION("runtimeStateBytes: TOKEN_PARAMS requires TOKEN_SAMPLER or TOKEN_FILTER");
  }
  if (operand.shape.size() != 1 || static_cast<size_t>(operand.shape[0]) != values.size() ||
      operand.strides != std::vector<LongType>{1})
    THROW_EXCEPTION("runtimeStateBytes: TOKEN_PARAMS shape differs from its content");
  const size_t elemSize = asDouble ? sizeof(double) : sizeof(float);
  std::vector<uint8_t> bytes(values.size() * elemSize);
  for (size_t i = 0; i < values.size(); ++i) {
    if (asDouble) {
      uint64_t bits = 0;
      const double v = values[i];
      std::memcpy(&bits, &v, sizeof(double));
      for (size_t b = 0; b < 8; ++b) bytes[i * 8 + b] = static_cast<uint8_t>(bits >> (b * 8));
    } else {
      uint32_t bits = 0;
      const float v = static_cast<float>(values[i]);
      std::memcpy(&bits, &v, sizeof(float));
      for (size_t b = 0; b < 4; ++b) bytes[i * 4 + b] = static_cast<uint8_t>(bits >> (b * 8));
    }
  }
  return bytes;
}

std::vector<uint8_t> scalarBytes(const RowDispatch& dispatch, size_t stateIndex, const std::vector<LongType>& iArgs) {
  const SlotOperand& operand = dispatch.runtimeState[stateIndex];
  const auto content = runtimeContent(dispatch, stateIndex);
  const bool seed = content == RuntimeStateContent::STEP_SEED;
  if (!seed && content != RuntimeStateContent::GENERATED_OFFSET)
    THROW_EXCEPTION("runtimeStateBytes: invalid runtime scalar content");
  // STEP_SEED is UINT32 [2]: the seed's two words, lo = x & 0xffffffff then hi = (x >> 32) & 0xffffffff, the lower and
  // upper 32 bits of its two's-complement value. Its 8 little-endian bytes below ARE those two little-endian words, for
  // EVERY INT64 value (the shift's arithmetic or logical fill is masked away, so hi is bytes 4..7 either way): the
  // split wordGraph(0) / wordGraph(1) (TokenStageHooks.h) took of the INT64 seed before, and native's own Philox key
  // (philoxBlockFromWords, RandomGenerator.h: key0 = (uint32)root, key1 = (uint32)(root >> 32) of the uint64 root).
  // Only a positive seed is staged here (the FIXED source, TokenSamplerContract.h; a seed <= 0 draws from the
  // context generator instead), but the identity does not depend on it. GENERATED_OFFSET is INT32 [1].
  const DataType type = seed ? DataType::UINT32 : DataType::INT32;
  const std::vector<LongType> shape{LongType{seed ? 2 : 1}};
  if (operand.type != type || operand.shape != shape || operand.strides != std::vector<LongType>{1})
    THROW_EXCEPTION("runtimeStateBytes: scalar dtype or dense layout differs from its content");
  const int ordinal = runtimeStateIArgOrdinal(dispatch, stateIndex);
  const LongType value = iArgAt(iArgs, ordinal, seed ? "sampling seed IArg" : "generated offset IArg");
  if (seed && value <= 0)
    THROW_EXCEPTION("runtimeStateBytes: STEP_SEED requires a positive sampling seed");
  if (!seed && (value < 0 || value > std::numeric_limits<int32_t>::max()))
    THROW_EXCEPTION("runtimeStateBytes: generated offset must be a nonnegative INT32");
  const uint64_t word = static_cast<uint64_t>(value);
  std::vector<uint8_t> bytes(seed ? 8 : 4);
  for (size_t byte = 0; byte < bytes.size(); ++byte) bytes[byte] = static_cast<uint8_t>(word >> (byte * 8));
  return bytes;
}

}  // namespace

RuntimeStateContent runtimeStateContent(const RowDispatch& dispatch, size_t stateIndex) {
  return runtimeContent(dispatch, stateIndex);
}

bool dispatchDrawsRuntimeState(const RowDispatch& dispatch) {
  // The per-call contents (RowDispatch.h section 2b): a generator draw and the
  // IArg-sourced scalars a decode step changes. A plan-fixed content (the
  // SHAPE_TABLE, or any later content whose value is a function of the plan's
  // own description) is not a draw: it neither orders the dispatch against
  // other draws nor stops a range from fusing it.
  for (size_t state = 0; state < dispatch.runtimeState.size(); ++state) {
    switch (runtimeContent(dispatch, state)) {
      case RuntimeStateContent::GENERATOR:
      case RuntimeStateContent::STEP_SEED:
      case RuntimeStateContent::GENERATED_OFFSET:
      case RuntimeStateContent::TOKEN_PARAMS:
        return true;
      default:
        break;
    }
  }
  return false;
}

void appendRuntimeShapeTable(RowDispatch& dispatch, const std::vector<LongType>& derivedCounts) {
  for (size_t state = 0; state < dispatch.runtimeState.size(); ++state)
    if (runtimeContent(dispatch, state) == RuntimeStateContent::SHAPE_TABLE)
      THROW_EXCEPTION("appendRuntimeShapeTable: the dispatch already carries its SHAPE_TABLE operand");
  const RuntimeShapeTableLayout layout = RuntimeShapeTableLayout::of(dispatch.slot, shapeTableArgumentCount(dispatch));
  std::vector<int64_t> words;
  // The integral words enter the width class with every other word (ruling 4551550c condition 2): one past the narrow
  // range makes the table WIDE.
  writeRuntimeShapeTable(layout, dispatch.slot, dispatch.shapeTableIArgs, dispatch.slot.iArgs,
                         integralScalarValues(dispatch, dispatch.slot.iArgs), words);
  std::string unrepresentable;
  const IndexWidthClass width = runtimeShapeTableIndexWidth(layout, words, derivedCounts, unrepresentable);
  if (!unrepresentable.empty()) THROW_EXCEPTION(("appendRuntimeShapeTable: " + unrepresentable).c_str());
  SlotOperand table;
  // The reserved runtime-operand id range describeRuntimeState assigns
  // (RowDispatchSelect.cpp): kUnwiredOperand + 1 + the operand's index.
  table.id = SlotOperand::kUnwiredOperand + 1 + static_cast<LongType>(dispatch.runtimeState.size());
  table.role = OperandRole::RUNTIME_STATE;
  table.type = runtimeShapeTableType(width);
  table.shape = {static_cast<LongType>(layout.words())};
  table.strides = {1};
  dispatch.runtimeState.push_back(table);
  dispatch.runtimeStateContents.push_back(RuntimeStateContent::SHAPE_TABLE);
}

size_t shapeTableArgumentCount(const RowDispatch& dispatch) {
  return dispatch.shapeTableIArgs.size() + dispatch.integralScalarSources.size();
}

namespace {

bool carriesShapeTable(const RowDispatch& dispatch) {
  for (size_t state = 0; state < dispatch.runtimeState.size(); ++state)
    if (runtimeContent(dispatch, state) == RuntimeStateContent::SHAPE_TABLE) return true;
  return false;
}

// Direct write of range shape-table words from DispatchKernel's tensor operands without
// constructing a temporary SlotDescriptor copy.
template <typename GetIArgs>
std::vector<int64_t> rangeShapeTableWordsDirect_(const std::vector<RowDispatch>& members,
                                                 const DispatchKernel& kernel,
                                                 const RuntimeShapeTableLayout& layout,
                                                 GetIArgs&& iArgsForMember) {
  if (kernel.memberArguments.size() != members.size())
    THROW_EXCEPTION("rangeShapeTableBytes: one iArg list and one argument-word span per range member are required");
  if (layout.inputs() > kernel.inputs.size() || layout.outputs() != kernel.outputs.size())
    THROW_EXCEPTION("rangeShapeTableBytes: the table's records do not name the range kernel's operands");
  std::vector<int64_t> words(static_cast<size_t>(layout.words()), 0);
  size_t argPos = 0;
  for (size_t m = 0; m < members.size(); ++m) {
    const DispatchKernel::MemberArgumentWords& span = kernel.memberArguments[m];
    if (span.start != argPos)
      THROW_EXCEPTION("rangeShapeTableBytes: the members' argument words are not consecutive");
    if (span.end == span.start) continue;
    const RowDispatch& member = members[m];
    const std::vector<LongType>& memberIArgs = iArgsForMember(m);
    for (const int ordinal : member.shapeTableIArgs) {
      if (argPos >= layout.arguments())
        THROW_EXCEPTION("writeRuntimeShapeTable: the size-argument ordinals and trailing words do not match the layout");
      words[static_cast<size_t>(layout.argumentWord(argPos++))] =
          static_cast<int64_t>(iArgAt(memberIArgs, ordinal, "SHAPE_TABLE size IArg"));
    }
    const std::vector<LongType> scalars = integralScalarValues(member, memberIArgs);
    for (const LongType s : scalars) {
      if (argPos >= layout.arguments())
        THROW_EXCEPTION("writeRuntimeShapeTable: the size-argument ordinals and trailing words do not match the layout");
      words[static_cast<size_t>(layout.argumentWord(argPos++))] = static_cast<int64_t>(s);
    }
    if (argPos != span.end || span.integralScalars != span.start + member.shapeTableIArgs.size())
      THROW_EXCEPTION("rangeShapeTableBytes: a member's argument words differ from its span");
  }
  if (argPos != layout.arguments())
    THROW_EXCEPTION("writeRuntimeShapeTable: the size-argument ordinals and trailing words do not match the layout");
  auto writeOp = [&](ShapeTableOperandKind kind, size_t ordinal, const SlotOperand& operand) {
    const ShapeTableOperandRef ref{kind, static_cast<int32_t>(ordinal)};
    if (operand.strides.size() != operand.shape.size()) {
      THROW_EXCEPTION(("writeRuntimeShapeTable: " +
                       std::string(kind == ShapeTableOperandKind::INPUT ? "input" : "output") + " " +
                       std::to_string(ordinal) + " is described with " + std::to_string(operand.shape.size()) +
                       " extents and " + std::to_string(operand.strides.size()) + " strides")
                          .c_str());
    }
    const int rank = static_cast<int>(operand.shape.size());
    if (rank != layout.rank(ref)) {
      THROW_EXCEPTION(("writeRuntimeShapeTable: " +
                       std::string(kind == ShapeTableOperandKind::INPUT ? "input" : "output") + " " +
                       std::to_string(ordinal) + " has rank " + std::to_string(rank) +
                       ", the artifact was compiled for rank " + std::to_string(layout.rank(ref)))
                          .c_str());
    }
    words[static_cast<size_t>(layout.offsetWord(ref))] = 0;
    for (int axis = 0; axis < rank; ++axis) {
      words[static_cast<size_t>(layout.extentWord(ref, axis))] = static_cast<int64_t>(operand.shape[static_cast<size_t>(axis)]);
      words[static_cast<size_t>(layout.strideWord(ref, axis))] = static_cast<int64_t>(operand.strides[static_cast<size_t>(axis)]);
    }
  };
  for (size_t i = 0; i < layout.inputs(); ++i) writeOp(ShapeTableOperandKind::INPUT, i, kernel.inputs[i]);
  for (size_t k = 0; k < layout.outputs(); ++k) writeOp(ShapeTableOperandKind::OUTPUT, k, kernel.outputs[k]);
  return words;
}

// The range table's words (ADR-0194 R5): each record from the kernel's described tensor operand (offset 0: every
// lane binds view-shifted pointers, as shapeTableBytes), then each member's argument words -- its shapeTableIArgs
// sizes, then its SCALAR_INTEGRAL values -- from that member's own `iArgs`.
std::vector<int64_t> rangeShapeTableWords(const std::vector<RowDispatch>& members, const DispatchKernel& kernel,
                                          const RuntimeShapeTableLayout& layout,
                                          const std::vector<std::vector<LongType>>& iArgs) {
  if (iArgs.size() != members.size())
    THROW_EXCEPTION("rangeShapeTableBytes: one iArg list and one argument-word span per range member are required");
  return rangeShapeTableWordsDirect_(members, kernel, layout,
                                     [&](size_t m) -> const std::vector<LongType>& { return iArgs[m]; });
}

}  // namespace

void appendRangeShapeTable(const std::vector<RowDispatch>& members, DispatchRangePlan& plan) {
  DispatchKernel& kernel = plan.kernel;
  if (plan.inputs.size() != members.size())
    THROW_EXCEPTION("appendRangeShapeTable: the plan wires no inputs for some member");
  if (kernel.shapeTableInput >= 0) THROW_EXCEPTION("appendRangeShapeTable: the range already carries its SHAPE_TABLE");
  std::vector<DispatchKernel::MemberArgumentWords> spans;
  spans.reserve(members.size());
  bool any = false;
  size_t arguments = 0;
  for (const RowDispatch& member : members) {
    DispatchKernel::MemberArgumentWords span;
    span.start = span.integralScalars = span.end = arguments;
    if (carriesShapeTable(member)) {
      any = true;
      span.integralScalars = arguments + member.shapeTableIArgs.size();
      arguments += shapeTableArgumentCount(member);
      span.end = arguments;
    }
    spans.push_back(span);
  }
  if (!any) return;
  // The records: every tensor kernel input (they precede the RUNTIME_STATE inputs, planDispatchRange), then the
  // kernel outputs.
  size_t tensorInputs = 0;
  while (tensorInputs < kernel.inputs.size() && kernel.inputs[tensorInputs].role != OperandRole::RUNTIME_STATE)
    ++tensorInputs;
  for (size_t i = tensorInputs; i < kernel.inputs.size(); ++i)
    if (kernel.inputs[i].role != OperandRole::RUNTIME_STATE)
      THROW_EXCEPTION("appendRangeShapeTable: a tensor input follows the range's runtime operands");
  std::vector<int> inputRanks;
  std::vector<int> outputRanks;
  inputRanks.reserve(tensorInputs);
  outputRanks.reserve(kernel.outputs.size());
  for (size_t i = 0; i < tensorInputs; ++i) inputRanks.push_back(static_cast<int>(kernel.inputs[i].shape.size()));
  for (const SlotOperand& output : kernel.outputs) outputRanks.push_back(static_cast<int>(output.shape.size()));
  const RuntimeShapeTableLayout layout(std::move(inputRanks), std::move(outputRanks), arguments);
  kernel.memberArguments = std::move(spans);
  // Classified at the members' described iArgs, as appendRuntimeShapeTable classifies one dispatch's (ruling
  // 4551550c condition 2: one word past the narrow range makes the table WIDE).
  const std::vector<int64_t> words = rangeShapeTableWordsDirect_(
      members, kernel, layout,
      [&](size_t m) -> const std::vector<LongType>& { return members[m].slot.iArgs; });
  std::string unrepresentable;
  IndexWidthClass width = runtimeShapeTableIndexWidth(layout, words, {}, unrepresentable);
  if (!unrepresentable.empty()) THROW_EXCEPTION(("appendRangeShapeTable: " + unrepresentable).c_str());
  // Never narrower than a member's own table: a member described WIDE stays WIDE inside the range.
  for (const RowDispatch& member : members)
    for (size_t state = 0; state < member.runtimeState.size(); ++state)
      if (runtimeContent(member, state) == RuntimeStateContent::SHAPE_TABLE &&
          member.runtimeState[state].type == runtimeShapeTableType(IndexWidthClass::WIDE))
        width = IndexWidthClass::WIDE;
  SlotOperand table;
  // The next id of the range-wide reserved runtime-operand numbering (planDispatchRange).
  table.id = SlotOperand::kUnwiredOperand + 1 + static_cast<LongType>(kernel.runtimeStateSources.size());
  table.role = OperandRole::RUNTIME_STATE;
  table.type = runtimeShapeTableType(width);
  table.shape = {static_cast<LongType>(layout.words())};
  table.strides = {1};
  const int argument = static_cast<int>(kernel.inputs.size());
  kernel.inputs.push_back(table);
  kernel.runtimeStateSources.push_back(DispatchKernel::RuntimeStateSource{
      DispatchKernel::RuntimeStateSource::kRangeShapeTable, DispatchKernel::RuntimeStateSource::kRangeShapeTable});
  kernel.shapeTableInput = argument;
  kernel.shapeTableLayout = layout;
  // Each member's own SHAPE_TABLE input -- slot inputs + state, the ordinal its templates read -- is the range's.
  for (size_t m = 0; m < members.size(); ++m)
    for (size_t state = 0; state < members[m].runtimeState.size(); ++state) {
      if (runtimeContent(members[m], state) != RuntimeStateContent::SHAPE_TABLE) continue;
      const size_t at = members[m].slot.inputs.size() + state;
      if (at >= plan.inputs[m].size())
        THROW_EXCEPTION("appendRangeShapeTable: a member's SHAPE_TABLE input is not wired");
      plan.inputs[m][at] = RangeSource{argument};
    }
}

std::vector<uint8_t> rangeShapeTableBytes(const std::vector<RowDispatch>& members, const DispatchKernel& kernel,
                                          const std::vector<std::vector<LongType>>& liveIArgs) {
  if (kernel.shapeTableInput < 0 || static_cast<size_t>(kernel.shapeTableInput) >= kernel.inputs.size())
    THROW_EXCEPTION("rangeShapeTableBytes: the range kernel carries no SHAPE_TABLE");
  const SlotOperand& operand = kernel.inputs[static_cast<size_t>(kernel.shapeTableInput)];
  if (operand.type != DataType::INT32 && operand.type != DataType::INT64)
    THROW_EXCEPTION("rangeShapeTableBytes: SHAPE_TABLE must be an INT32 or INT64 operand");
  if (operand.shape != std::vector<LongType>{static_cast<LongType>(kernel.shapeTableLayout.words())} ||
      operand.strides != std::vector<LongType>{1})
    THROW_EXCEPTION("rangeShapeTableBytes: SHAPE_TABLE operand is not the dense table its layout states");
  const std::vector<int64_t> words = rangeShapeTableWords(members, kernel, kernel.shapeTableLayout, liveIArgs);
  return runtimeShapeTableBytes(words,
                                operand.type == DataType::INT32 ? IndexWidthClass::NARROW : IndexWidthClass::WIDE);
}

namespace {

// One value of a resolved slice window (ExprArgSource::SLICE_WINDOW_*): x axis `source.ordinal`'s first index, step or
// count.
std::string sliceWindowValue(const SliceWindowCall& call, const RowDispatch::IntegralScalarSource& source,
                             LongType& value) {
  if (source.ordinal < 0 || static_cast<size_t>(source.ordinal) >= call.begin.size())
    return "reads window axis " + std::to_string(source.ordinal) + " of a rank-" + std::to_string(call.begin.size()) +
           " window";
  const size_t axis = static_cast<size_t>(source.ordinal);
  switch (static_cast<ExprArgSource>(source.selector)) {
    case ExprArgSource::SLICE_WINDOW_BEGIN:
      value = call.begin[axis];
      return "";
    case ExprArgSource::SLICE_WINDOW_STRIDE:
      value = call.stride[axis];
      return "";
    case ExprArgSource::SLICE_WINDOW_COUNT:
      value = call.count[axis];
      return "";
    default:
      return "names argument source " + std::to_string(source.selector) + ", which is no window value";
  }
}

const KernelSpec* sliceWindowRowOf(const RowDispatch* dispatch, const SlotDescriptor& slot) {
  if (dispatch != nullptr && dispatch->row != nullptr) return dispatch->row;
  return KernelSpecRegistry::getInstance().find(slot.opName);
}

// The live window of a slice-window dispatch. It is refused when the execution's controls give the window another
// structure than the one its program was described with (the axis map, the broadcast form or the empty form): the
// program's text holds that structure, so only the window values may change per execution.
std::string liveSliceWindow(const RowDispatch& dispatch, const std::vector<LongType>& iArgs, SliceWindowCall& live) {
  const KernelSpec* row = sliceWindowRowOf(&dispatch, dispatch.slot);
  if (row == nullptr)
    return "reads the slice window of " + dispatch.slot.opName + ", which no registered row declares";
  std::string why = resolveSliceWindowCall(*row, dispatch.slot, iArgs, live);
  if (!why.empty()) return why;
  SliceWindowCall described;
  why = resolveSliceWindowCall(*row, dispatch.slot, dispatch.slot.iArgs, described);
  if (!why.empty()) return "the described window no longer resolves: " + why;
  if (live.dataAxisOf != described.dataAxisOf || live.broadcast != described.broadcast || live.empty != described.empty)
    return "the execution's window controls give another axis map, broadcast or empty form than the one the program "
           "was described with";
  return "";
}

std::string shapeText(const std::vector<LongType>& shape) {
  std::ostringstream text;
  text << '[';
  for (size_t i = 0; i < shape.size(); ++i) text << (i ? ", " : "") << shape[i];
  text << ']';
  return text.str();
}

}  // namespace

std::string integralScalarSourceValue(const RowDispatch::IntegralScalarSource& source, const SlotDescriptor& slot,
                                      const std::vector<LongType>& iArgs, LongType& value) {
  if (source.op == ExprOp::INPUT_EXTENT) {
    if (source.ordinal < 0 || static_cast<size_t>(source.ordinal) >= slot.inputs.size())
      return "reads the shape of input " + std::to_string(source.ordinal) + ", which the call does not bind as a tensor";
    const std::vector<LongType>& shape = slot.inputs[static_cast<size_t>(source.ordinal)].shape;
    if (source.selector == kExprInputExtentRank) {
      value = static_cast<LongType>(shape.size());
      return "";
    }
    if (source.selector == kExprInputExtentNumel) {
      LongType count = 1;
      for (LongType extent : shape) count *= extent;
      value = count;
      return "";
    }
    const int32_t axis = exprOutputCoordAxis(source.selector, shape.size());
    if (axis < 0)
      return "reads axis " + std::to_string(source.selector) + " of input " + std::to_string(source.ordinal) +
             ", whose rank is " + std::to_string(shape.size());
    value = shape[static_cast<size_t>(axis)];
    return "";
  }
  if (source.op != ExprOp::ARG_PARAM) return std::string("names ") + exprOpName(source.op) + ", which is no call value";
  // A slice-gradient row's window value: the native resolution of this call's window (resolveSliceWindowCall).
  if (exprArgSourceIsSliceWindow(source.selector)) {
    const KernelSpec* row = sliceWindowRowOf(nullptr, slot);
    if (row == nullptr) return "reads the slice window of " + slot.opName + ", which no registered row declares";
    SliceWindowCall call;
    const std::string why = resolveSliceWindowCall(*row, slot, iArgs, call);
    if (!why.empty()) return why;
    return sliceWindowValue(call, source, value);
  }
  if (source.ordinal < 0) return "reads argument " + std::to_string(source.ordinal);
  const size_t k = static_cast<size_t>(source.ordinal);
  if (static_cast<ExprArgSource>(source.selector) == ExprArgSource::BARG) {
    if (k >= slot.bArgs.size())
      return "reads bArg " + std::to_string(source.ordinal) + ", which the call does not give and no row declares a " +
             "native default for";
    value = slot.bArgs[k] != 0 ? 1 : 0;
    return "";
  }
  if (k < iArgs.size()) {
    value = iArgs[k];
    return "";
  }
  if (source.hasDefault) {
    value = source.defaultValue;
    return "";
  }
  return "reads iArg " + std::to_string(source.ordinal) + ", which the call does not give and the row declares no " +
         "native default for (KernelSpec::iArgDefaults)";
}

std::vector<LongType> integralScalarValues(const RowDispatch& dispatch, const std::vector<LongType>& iArgs) {
  std::vector<LongType> values;
  values.reserve(dispatch.integralScalarSources.size());
  // Every window value of a slice-window program comes from one resolution of the execution's window, checked
  // against the structure the program was described with (liveSliceWindow).
  SliceWindowCall window;
  bool windowRead = false;
  for (const RowDispatch::IntegralScalarSource& source : dispatch.integralScalarSources) {
    LongType value = 0;
    std::string why;
    if (source.part >= 0) {
      // A composite's source hoisted from its row-call part: the part's value. That is plan-fixed by
      // rowCallPartStateRejection, so it is read against the part's own described slot and arguments.
      if (static_cast<size_t>(source.part) >= dispatch.matmulParts.size()) {
        why = "names part " + std::to_string(source.part) + ", which the composite does not hold";
      } else {
        const RowDispatch& part = dispatch.matmulParts[static_cast<size_t>(source.part)];
        why = integralScalarSourceValue(source, part.slot, part.slot.iArgs, value);
      }
    } else if (source.op == ExprOp::ARG_PARAM && exprArgSourceIsSliceWindow(source.selector)) {
      if (!windowRead) {
        why = liveSliceWindow(dispatch, iArgs, window);
        windowRead = why.empty();
      }
      if (why.empty()) why = sliceWindowValue(window, source, value);
    } else {
      why = integralScalarSourceValue(source, dispatch.slot, iArgs, value);
    }
    if (!why.empty()) THROW_EXCEPTION(("integralScalarValues: the execution's SCALAR_INTEGRAL " + why).c_str());
    values.push_back(value);
  }
  return values;
}

std::string resolveSliceWindowCall(const KernelSpec& row, const SlotDescriptor& slot, const std::vector<LongType>& iArgs,
                                   SliceWindowCall& call) {
  call = SliceWindowCall{};
  if (!row.sliceWindowScatter) return row.name + " declares no slice window";
  if (slot.inputs.size() < 2) return row.name + ": x and dL/dz (inputs 0 and 1) are both required";
  const bool masked = row.layoutSliceArgs == LayoutSliceArgs::MASKED_BEGIN_END_STRIDE;
  const size_t dataInputIndex = (!masked && slot.inputs.size() == 4) ? 3u : 1u;
  if (dataInputIndex >= slot.inputs.size()) return row.name + ": dL/dz input is missing";
  const std::vector<LongType>& xShape = slot.inputs[0].shape;
  const std::vector<LongType>& dataShape = slot.inputs[dataInputIndex].shape;
  std::vector<ops::StridedSliceAxisWindow> window;
  std::vector<int> dataAxisOf;
  bool sliceForm = false;
  auto readControlTensor = [&](size_t idx, std::vector<LongType>& out) -> std::string {
    if (idx >= slot.inputs.size())
      return row.name + ": window control input " + std::to_string(idx) + " is missing";
    const SlotOperand& ctrl = slot.inputs[idx];
    if (!ctrl.valuesKnown)
      return row.name + ": window control input " + std::to_string(idx) + " values are not host-available";
    out.clear();
    out.reserve(ctrl.values.size());
    for (double v : ctrl.values) out.push_back(static_cast<LongType>(v));
    return "";
  };
  if (masked) {
#if NOT_EXCLUDED(OP_strided_slice)
    std::vector<LongType> begin, end, strides, triplets, gather;
    int beginMask = iArgs.size() > 0 ? static_cast<int>(iArgs[0]) : 0;
    int ellipsisMask = iArgs.size() > 1 ? static_cast<int>(iArgs[1]) : 0;
    int endMask = iArgs.size() > 2 ? static_cast<int>(iArgs[2]) : 0;
    int newAxisMask = iArgs.size() > 3 ? static_cast<int>(iArgs[3]) : 0;
    int shrinkAxisMask = iArgs.size() > 4 ? static_cast<int>(iArgs[4]) : 0;
    std::string why;
    if (slot.inputs.size() == 2) {
      if (iArgs.size() <= 5)
        return row.name + ": no begin/end/stride IArgs follow the five masks";
      why = ops::readStridedSliceIArgControls(iArgs, begin, end, strides);
    } else if (slot.inputs.size() == 4 || slot.inputs.size() == 5) {
      why = readControlTensor(2, begin);
      if (why.empty()) why = readControlTensor(3, end);
      if (why.empty()) {
        if (slot.inputs.size() == 5)
          why = readControlTensor(4, strides);
        else
          strides.assign(begin.size(), 1);
      }
    } else {
      return row.name + ": unexpected input count " + std::to_string(slot.inputs.size());
    }
    if (!why.empty()) return row.name + ": " + why;
    why = ops::resolveStridedSliceBpWindow(xShape, begin, end, strides, beginMask, ellipsisMask, endMask, newAxisMask,
                                           shrinkAxisMask, triplets, window, gather);
    if (!why.empty()) return row.name + ": " + why;
    // dL/dz is the forward's output: one axis per gather entry that is not a shrunk x axis.
    for (const LongType g : gather) {
      if (g == ops::kShrinkAxisGatherIndex) continue;
      if (g == ops::kNewAxisGatherIndex) {
        dataAxisOf.push_back(-1);
        continue;
      }
      if (g < 0 || static_cast<size_t>(g) >= window.size())
        return row.name + ": the resolution walks dL/dz over source " + std::to_string(g) + ", which is no x axis";
      dataAxisOf.push_back(static_cast<int>(g));
    }
#else
    return row.name + ": strided_slice is excluded from this artifact";
#endif
  } else {
#if NOT_EXCLUDED(OP_slice)
    sliceForm = true;
    const size_t rank = xShape.size();
    std::vector<LongType> begin, size;
    std::string why;
    if (slot.inputs.size() == 2) {
      if (iArgs.size() < 2 * rank)
        return row.name + ": needs a begin and a size per x axis (" + std::to_string(2 * rank) + " IArgs), got " +
               std::to_string(iArgs.size());
      begin.assign(iArgs.begin(), iArgs.begin() + static_cast<std::ptrdiff_t>(rank));
      size.assign(iArgs.begin() + static_cast<std::ptrdiff_t>(rank),
                  iArgs.begin() + static_cast<std::ptrdiff_t>(2 * rank));
    } else if (slot.inputs.size() == 4) {
      why = readControlTensor(1, begin);
      if (why.empty()) why = readControlTensor(2, size);
      if (!why.empty()) return why;
    } else {
      return row.name + ": unexpected input count " + std::to_string(slot.inputs.size());
    }
    bool emptyWindow = false;
    why = ops::sliceWindow(xShape, begin, size, window, emptyWindow);
    if (!why.empty()) return row.name + ": " + why;
    for (size_t a = 0; a < rank; ++a) dataAxisOf.push_back(static_cast<int>(a));
#else
    return row.name + ": slice is excluded from this artifact";
#endif
  }
  LongType windowElements = 1;
  for (const ops::StridedSliceAxisWindow& axis : window) {
    call.begin.push_back(axis.begin);
    call.stride.push_back(axis.stride);
    call.count.push_back(axis.count);
    windowElements *= axis.count;
  }
  LongType dataElements = 1;
  for (const LongType extent : dataShape) dataElements *= extent;
  if (dataElements == 0) {
    // Nothing to place: the gradient is the zero the native op writes first.
    if (windowElements != 0)
      return row.name + ": dL/dz " + shapeText(dataShape) + " holds no element, but the window holds " +
             std::to_string(windowElements);
    call.empty = true;
    call.dataAxisOf = dataAxisOf;
    return "";
  }
  // One dL/dz element read at element 0 wherever the window holds. This covers a one-element window, and for
  // slice_bp a rank-0 dL/dz (NDArray::assign broadcasts a scalar source; an empty window places nothing).
  if (dataElements == 1 && (windowElements == 1 || (sliceForm && dataShape.empty()))) {
    call.broadcast = true;
    call.dataAxisOf.assign(dataShape.size(), -1);
    return "";
  }
  std::vector<LongType> expected;
  for (const int axis : dataAxisOf) expected.push_back(axis < 0 ? 1 : call.count[static_cast<size_t>(axis)]);
  if (dataShape != expected)
    return row.name + ": dL/dz " + shapeText(dataShape) + " is not the window's " + shapeText(expected) +
           ". Native pairs a dL/dz of another shape through a reshape in that operand's own order, which this "
           "program does not state";
  call.dataAxisOf = dataAxisOf;
  return "";
}

bool dispatchRecordsKernelStatus(const DeviceProfile& device) {
  return engineMemoryDomain(device.engine) == LaneMemoryDomain::DEVICE && !device.hostMemory;
}

void appendKernelStatusRecord(RowDispatch& dispatch, int32_t code) {
  if (code <= KERNEL_STATUS_OK) THROW_EXCEPTION("appendKernelStatusRecord: a status record needs a producer code");
  if (dispatch.kernelStatusCode != KERNEL_STATUS_OK)
    THROW_EXCEPTION("appendKernelStatusRecord: the dispatch already carries its status record");
  SlotOperand record;
  // Outside the runtime-operand ids (kUnwiredOperand + 1 + a runtime-state
  // index) and every plan id (>= 0, or a small negative external input), so
  // no range or binding ever matches it to a plan array.
  record.id = SlotOperand::kUnwiredOperand + 1 + (LongType(1) << 30);
  record.role = OperandRole::STATUS_RECORD;
  record.type = DataType::INT32;
  record.shape = {static_cast<LongType>(KERNEL_STATUS_WORDS)};
  record.strides = {1};
  dispatch.kernelStatus = record;
  dispatch.kernelStatusCode = code;
}

int runtimeStateIArgOrdinal(const RowDispatch& dispatch, size_t stateIndex) {
  const auto content = runtimeContent(dispatch, stateIndex);
  if (content == RuntimeStateContent::GENERATOR || content == RuntimeStateContent::SHAPE_TABLE ||
      content == RuntimeStateContent::BOUND_WORDS || content == RuntimeStateContent::TOKEN_PARAMS)
    return -1;
  const bool seed = content == RuntimeStateContent::STEP_SEED;
  if (dispatch.kind == RowProgramKind::TOKEN_SAMPLER)
    return seed ? dispatch.tokenSampler.seedIArg : dispatch.tokenSampler.generatedOffsetIArg;
  if (dispatch.kind == RowProgramKind::TOKEN_FILTER)
    return seed ? dispatch.tokenFilter.seedIArg : dispatch.tokenFilter.generatedOffsetIArg;
  THROW_EXCEPTION("runtimeStateIArgOrdinal: scalar content has no central argument projection");
}

CompilationIArgRule compilationIArgRule(const RowDispatch& dispatch) {
  CompilationIArgRule rule;
  if (dispatch.kind == RowProgramKind::TOKEN_SAMPLER) {
    rule.seedIArg = dispatch.tokenSampler.seedIArg;
    rule.generatedOffsetIArg = dispatch.tokenSampler.generatedOffsetIArg;
    const auto expansion = dispatch.tokenSampler.row != nullptr ? dispatch.tokenSampler.row->tokenSamplerExpansion
                                                              : TokenSamplerExpansion::NONE;
    if ((expansion == TokenSamplerExpansion::TOKEN_SAMPLE ||
         expansion == TokenSamplerExpansion::TOKEN_SAMPLE_PROBABILITIES) &&
        dispatch.tokenSampler.mode == TokenSamplerMode::SAMPLE) {
      if (!dispatch.slot.iArgs.empty()) {
        rule.tokenTopKIArg = 0;
        rule.tokenTopKVocab = dispatch.tokenSampler.vocabSize;
      }
      rule.tokenTArgClass = 1;
      rule.tokenAccIsDouble = dispatch.tokenSampler.accType == DataType::DOUBLE;
    }
  } else if (dispatch.kind == RowProgramKind::TOKEN_FILTER) {
    rule.seedIArg = dispatch.tokenFilter.seedIArg;
    rule.generatedOffsetIArg = dispatch.tokenFilter.generatedOffsetIArg;
    const auto& fc = dispatch.tokenFilter;
    rule.tokenAccIsDouble = fc.accType == DataType::DOUBLE;
    if (fc.kind == TokenSamplerExpansion::PENALTIES && (fc.penaltiesActive || fc.minPActive)) {
      rule.tokenTArgClass = 2;
    } else if (fc.kind == TokenSamplerExpansion::TYPICAL_P && fc.typicalPActive) {
      rule.tokenTArgClass = 3;
    } else if (fc.kind == TokenSamplerExpansion::XTC && fc.xtcActive) {
      rule.tokenTArgClass = 4;
    }
  }
  rule.shapeTableIArgs = dispatch.shapeTableIArgs;
  // Ruling 4551550c condition 1: an iArg the program reads only as a SCALAR_INTEGRAL value (valueOnly, decided once
  // by describeMap) is a value of the kernel interface, read from the table each execution.
  for (const RowDispatch::IntegralScalarSource& source : dispatch.integralScalarSources)
    if (source.part < 0 && source.valueOnly && source.op == ExprOp::ARG_PARAM &&
        static_cast<ExprArgSource>(source.selector) == ExprArgSource::IARG)
      rule.valueIArgs.push_back(source.ordinal);
  // A slice-window MAP (KernelSpec::sliceWindowScatter) reads its window only as SCALAR_INTEGRAL values its table
  // carries (resolveSliceWindowCall). Those values come from the begin and end masks and from every begin/end/stride
  // (strided_slice_bp) or begin/size (slice_bp) IArg. The ellipsis, new-axis and shrink masks (IArgs 1, 3 and 4) shape
  // the axis map the program text holds, so they stay structural; the IArg count stays as well.
  if (dispatch.kind == RowProgramKind::MAP && dispatch.row != nullptr && dispatch.row->sliceWindowScatter) {
    const bool masked = dispatch.row->layoutSliceArgs == LayoutSliceArgs::MASKED_BEGIN_END_STRIDE;
    for (size_t k = 0; k < dispatch.slot.iArgs.size(); ++k)
      if (!masked || k == 0 || k == 2 || k >= 5) rule.valueIArgs.push_back(static_cast<int>(k));
  }
  rule.boundTArgs = static_cast<int>(boundWordTArgCount(dispatch));
  return rule;
}

void CompilationIArgRule::applyTArgs(std::vector<double>& args) const {
  // ADR-0194 BOUND_WORDS: the bound tArgs are run-time words, never part of the compiled program's identity.
  for (int k = 0; k < boundTArgs && static_cast<size_t>(k) < args.size(); ++k) args[k] = static_cast<double>(k);
  if (tokenTArgClass == 1) {
    if (!args.empty()) args[0] = args[0] > 0.0 ? 1.0 : 0.0;
    if (args.size() > 1) {
      const double p = tokenAccIsDouble ? args[1] : static_cast<double>(static_cast<float>(args[1]));
      args[1] = (p > 0.0 && p < 1.0) ? 0.5 : (p <= 0.0 ? 0.0 : 1.0);
    }
  } else if (tokenTArgClass == 2) {
    const double rep = args.size() > 0 ? args[0] : 1.0;
    const double freq = args.size() > 1 ? args[1] : 0.0;
    const double pres = args.size() > 2 ? args[2] : 0.0;
    const bool active = rep != 1.0 || freq != 0.0 || pres != 0.0;
    if (args.size() > 0) args[0] = active ? 2.0 : 1.0;
    if (args.size() > 1) args[1] = 0.0;
    if (args.size() > 2) args[2] = 0.0;
    if (args.size() > 3) args[3] = args[3] > 0.0 ? 0.5 : 0.0;
  } else if (tokenTArgClass == 3) {
    if (!args.empty()) args[0] = (args[0] > 0.0 && args[0] < 1.0) ? 0.5 : (args[0] <= 0.0 ? 0.0 : 1.0);
  } else if (tokenTArgClass == 4) {
    const bool active = !args.empty() && args[0] > 0.0;
    if (args.size() > 0) args[0] = active ? 0.5 : 0.0;
    if (args.size() > 1) args[1] = active ? 0.1 : args[1];
  }
}

void CompilationIArgRule::apply(std::vector<LongType>& args) const {
  if (seedIArg >= 0 && static_cast<size_t>(seedIArg) < args.size()) args[seedIArg] = args[seedIArg] > 0 ? 1 : 0;
  if (generatedOffsetIArg >= 0 && static_cast<size_t>(generatedOffsetIArg) < args.size()) args[generatedOffsetIArg] = 0;
  if (tokenTopKIArg >= 0 && static_cast<size_t>(tokenTopKIArg) < args.size()) {
    const int32_t k = static_cast<int32_t>(args[static_cast<size_t>(tokenTopKIArg)]);
    args[static_cast<size_t>(tokenTopKIArg)] = (k > 0 && k < tokenTopKVocab) ? 1 : 0;
  }
  // ADR-0194: a size argument the program reads from its SHAPE_TABLE is a
  // run-time value, never part of the compiled program's identity. Like the
  // seed above, it keeps only its class: a nonpositive value (which the op's
  // own checks reject) as it is, a positive one as 1, and one past the narrow
  // index range as the first such value, so a compilation descriptor admits
  // and sizes its index width exactly as the live call does.
  for (const int ordinal : shapeTableIArgs) {
    if (ordinal < 0 || static_cast<size_t>(ordinal) >= args.size()) continue;
    LongType& value = args[static_cast<size_t>(ordinal)];
    if (value >= 1) value = indexValueNeeds64Bit(value) ? kNarrowIndexLimit + 1 : 1;
  }
  // A value-only iArg (ruling 4551550c condition 1) keeps its index-width class only (condition 2: the table that
  // carries it is WIDE exactly when the value lies past the narrow range): 0, or the first value past that range.
  for (const int ordinal : valueIArgs) {
    if (ordinal < 0 || static_cast<size_t>(ordinal) >= args.size()) continue;
    LongType& value = args[static_cast<size_t>(ordinal)];
    value = indexValueNeeds64Bit(value) ? kNarrowIndexLimit + 1 : 0;
  }
}

std::vector<LongType> compilationIArgs(const RowDispatch& dispatch, const std::vector<LongType>& live) {
  std::vector<LongType> projected = live;
  compilationIArgRule(dispatch).apply(projected);
  return projected;
}

std::vector<double> compilationTArgs(const RowDispatch& dispatch, const std::vector<double>& live) {
  std::vector<double> projected = live;
  compilationIArgRule(dispatch).applyTArgs(projected);
  return projected;
}

SlotDescriptor compilationSlotDescriptor(const RowDispatch& dispatch) {
  SlotDescriptor result = dispatch.slot;
  result.iArgs = compilationIArgs(dispatch, dispatch.slot.iArgs);
  result.tArgs = compilationTArgs(dispatch, dispatch.slot.tArgs);
  return result;
}

int runtimeBoundWordState(const RowDispatch& dispatch, int word) {
  int seen = 0;
  for (size_t state = 0; state < dispatch.runtimeState.size(); ++state) {
    if (runtimeContent(dispatch, state) != RuntimeStateContent::BOUND_WORDS) continue;
    if (seen == word) return static_cast<int>(state);
    ++seen;
  }
  THROW_EXCEPTION("runtimeBoundWordState: the dispatch carries no such BOUND_WORDS operand");
}

std::string runtimeStateBindingRejection(const RowDispatch& dispatch, const std::vector<LongType>& liveIArgs) {
  if (dispatch.kind != RowProgramKind::TOKEN_SAMPLER && dispatch.kind != RowProgramKind::TOKEN_FILTER) return "";
  const int offset = dispatch.kind == RowProgramKind::TOKEN_SAMPLER ? dispatch.tokenSampler.generatedOffsetIArg
                                                                 : dispatch.tokenFilter.generatedOffsetIArg;
  if (offset >= 0 && (static_cast<size_t>(offset) >= liveIArgs.size() || liveIArgs[offset] < 0 ||
                     liveIArgs[offset] > std::numeric_limits<int32_t>::max()))
    return "runtime state generatedOffset must remain a nonnegative INT32 at its declared IArg ordinal";
  if (compilationIArgs(dispatch, liveIArgs) != compilationSlotDescriptor(dispatch).iArgs)
    return "runtime state sampling source class or immutable argument policy differs from its compilation descriptor";
  return "";
}

std::string runtimeStateBindingRejection(const RowDispatch& dispatch, const std::vector<LongType>& liveIArgs,
                                         const std::vector<double>& liveTArgs) {
  const std::string iArgs = runtimeStateBindingRejection(dispatch, liveIArgs);
  if (!iArgs.empty()) return iArgs;
  if (hasTokenParamsState(dispatch)) {
    if (compilationTArgs(dispatch, liveTArgs) != compilationSlotDescriptor(dispatch).tArgs)
      return "runtime state: token parameter activity class differs from its compilation descriptor";
  }
  if (boundWordTArgCount(dispatch) == 0) return "";
  if (compilationTArgs(dispatch, liveTArgs) != compilationSlotDescriptor(dispatch).tArgs)
    return "runtime state: a tArg other than the bound words differs from its compilation descriptor";
  const std::string bounds = kernelExprTArgInputRejection(
      dispatch.map.invocation.spec, static_cast<int>(dispatch.slot.inputs.size()), liveTArgs.data(),
      static_cast<int>(liveTArgs.size()));
  if (!bounds.empty()) return "runtime state: " + bounds;
  return "";
}

graph::RandomGenerator runtimeStateGenerator(const RowDispatch& dispatch, size_t stateIndex,
                                             const graph::RandomGenerator& generator) {
  validateRuntimeState(dispatch, stateIndex);
  switch (dispatch.randomStateSource) {
    case RowDispatch::RandomStateSource::LIVE:
      return generator;
    case RowDispatch::RandomStateSource::RESET: {
      // Materialization must not mutate/publish the live stream, nor register
      // a device copy of a temporary. The persistent reset happens exactly
      // once in advanceRuntimeState; this copy follows applySeedArgument's
      // setStates contract without its host-write notification.
      graph::RandomGenerator draw = generator;
      if (dispatch.randomSeedValue != 0)
        draw.setStates(dispatch.randomSeedValue, dispatch.randomSeedValue ^ 0xdeadbeef);
      return draw;
    }
    case RowDispatch::RandomStateSource::DERIVED:
      return graph::RandomGenerator(dispatch.randomStreamSource.rootSeed,
                                   dispatch.randomSeedValue != 0 ? dispatch.randomSeedValue : generator.nodeState());
    case RowDispatch::RandomStateSource::NONE:
      break;
  }
  THROW_EXCEPTION("runtimeStateGenerator: invalid random stream source");
}

std::vector<uint8_t> runtimeStateBytes(const RowDispatch& dispatch, size_t stateIndex,
                                      const graph::RandomGenerator& generator, const std::vector<LongType>& iArgs) {
  return runtimeStateBytes(dispatch, stateIndex, &generator, iArgs);
}

namespace {
std::vector<uint8_t> runtimeStateBytesOf(const RowDispatch& dispatch, size_t stateIndex,
                                         const graph::RandomGenerator* generator, const std::vector<LongType>& iArgs,
                                         const std::vector<double>* tArgs) {
  if (stateIndex >= dispatch.runtimeState.size())
    THROW_EXCEPTION("runtimeStateBytes: state index is outside the dispatch");
  const std::string rejection = tArgs != nullptr ? runtimeStateBindingRejection(dispatch, iArgs, *tArgs)
                                                 : runtimeStateBindingRejection(dispatch, iArgs);
  if (!rejection.empty()) THROW_EXCEPTION(rejection.c_str());
  if (runtimeContent(dispatch, stateIndex) == RuntimeStateContent::SHAPE_TABLE)
    return shapeTableBytes(dispatch, stateIndex, iArgs);
  if (runtimeContent(dispatch, stateIndex) == RuntimeStateContent::BOUND_WORDS) {
    // Never the described slot's tArgs: an artifact two plans share binds each plan's own bounds.
    if (tArgs == nullptr) THROW_EXCEPTION("runtimeStateBytes: BOUND_WORDS requires the execution's live tArgs");
    return boundWordBytes(dispatch, stateIndex, *tArgs);
  }
  if (runtimeContent(dispatch, stateIndex) == RuntimeStateContent::TOKEN_PARAMS) {
    return tokenParamsBytes(dispatch, stateIndex, iArgs, tArgs != nullptr ? *tArgs : dispatch.slot.tArgs);
  }
  if (isScalarOperand(dispatch, stateIndex)) return scalarBytes(dispatch, stateIndex, iArgs);
  if (generator == nullptr) THROW_EXCEPTION("runtimeStateBytes: GENERATOR requires the live generator");
  const graph::RandomGenerator draw = runtimeStateGenerator(dispatch, stateIndex, *generator);
  // UINT32 words in the central ABI's little-endian byte order. Do not copy
  // object padding or depend on the host's byte order.
  const uint64_t states[] = {static_cast<uint64_t>(draw.rootState()), static_cast<uint64_t>(draw.nodeState())};
  std::vector<uint8_t> bytes(16);
  for (size_t state = 0; state < 2; ++state)
    for (size_t byte = 0; byte < 8; ++byte)
      bytes[state * 8 + byte] = static_cast<uint8_t>(states[state] >> (byte * 8));
  return bytes;
}
}  // namespace

std::vector<uint8_t> runtimeStateBytes(const RowDispatch& dispatch, size_t stateIndex,
                                      const graph::RandomGenerator* generator, const std::vector<LongType>& iArgs) {
  return runtimeStateBytesOf(dispatch, stateIndex, generator, iArgs, nullptr);
}

std::vector<uint8_t> runtimeStateBytes(const RowDispatch& dispatch, size_t stateIndex,
                                      const graph::RandomGenerator* generator, const std::vector<LongType>& iArgs,
                                      const std::vector<double>& tArgs) {
  return runtimeStateBytesOf(dispatch, stateIndex, generator, iArgs, &tArgs);
}

std::vector<uint8_t> runtimeStateBytes(const RowDispatch& dispatch, size_t stateIndex,
                                      const graph::RandomGenerator& generator) {
  return runtimeStateBytes(dispatch, stateIndex, generator, dispatch.slot.iArgs);
}

uint64_t runtimeStateAdvanceSteps(const RowDispatch& dispatch) {
  if (dispatch.randomDrawCount < 0) THROW_EXCEPTION("runtimeStateAdvanceSteps: negative draw count");
  if (dispatch.randomStateSource == RowDispatch::RandomStateSource::NONE) return 0;
  if (dispatch.randomStateSource == RowDispatch::RandomStateSource::DERIVED && dispatch.randomSeedValue != 0)
    return 0;
  return static_cast<uint64_t>(dispatch.randomDrawCount);
}

void advanceRuntimeState(const RowDispatch& dispatch, graph::RandomGenerator& generator) {
  const uint64_t steps = runtimeStateAdvanceSteps(dispatch);
  if (dispatch.randomStateSource == RowDispatch::RandomStateSource::RESET)
    applyRandomSeedArgument(generator, dispatch.randomSeedValue);
  // rewindH(0) changes state: an empty draw must not call it. A seeded local
  // stream likewise never changes the persistent generator. Each invocation
  // rewinds separately; counts from adjacent draws cannot be added together.
  if (steps != 0) {
    generator.rewindH(steps);
    graph::randomStateHostWritten(&generator);
  }
}

}  // namespace kernelspec
}  // namespace sd
