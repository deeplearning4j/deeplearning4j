#ifndef LIBND4J_GRAPH_KERNELSPEC_ROW_GRAPH_H
#define LIBND4J_GRAPH_KERNELSPEC_ROW_GRAPH_H

#include <string>
#include <utility>
#include <vector>

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/OperandExtent.h>
#include <graph/kernelspec/RowDispatch.h>

namespace sd {
namespace kernelspec {

// ADR-0156 composite-row-program, v3: replaces CompositeProgram's closed
// GEMM/REDUCE/COMBINE node-kind enum (and its per-op combine codes --
// PERMUTE/SQRT_ADD_EPS/DIVIDE/MULTIPLY) with a graph of plain ROW CALLS. A
// node never carries its own math; it names an EXISTING, already-registered
// KernelSpec row (RowGraphNode::rowName) and binds that row's own iArgs/
// tArgs/bArgs from literals or from the composite row's own args. Adding a
// row that happens to reuse rows this materializer already stages (matmul,
// reduce_sum, add, multiply, mul_scalar) costs zero new C++: only a new
// RowGraph DATA declaration in impl/RowGraph.cpp. That is the sprawl fix --
// a one-off bug can no longer live inside a per-op `describe*` function,
// because there is no such function: every node lowers through its named
// row's own existing, already-validated lane program.
//
// lora_matmul.cpp:81-149 is the canonical example this models: forward is
// three `matmul` calls, a `mul_scalar` and an `add`, in exactly that order.
// RowGraph.nodes is declared in that SAME order -- native's own step order,
// never a hand-picked scratch-number order -- and describeRowGraph
// (RowDispatchSelect.cpp) assigns scratch ordinals by node position.
//
// There are no optional nodes. Native skips its scale step when scaling ==
// 1.0 (lora_matmul.cpp:126); RowGraph always runs the `mul_scalar` node,
// because x*1.0 == x exactly in IEEE, so the result is bit-identical either
// way and no node needs a runtime-value-dependent C++ branch.

// ── The axis set of a call (P5 ruling B; the shared axis foundation the reduce composites consume) ──
// Where a composite's axes come from and how they normalize: native's own convention, resolved against the call's
// ACTUAL rank and shape at walk time (resolveAxisSet / axisSetFormValues, impl/RowGraph.cpp), so ONE rank-free graph
// (RowGraph::rank == -1) states every rank and every axis list of its op. An axis list native rejects
// (shape::checkDimensions throws) is a typed decline of the call, never a throw: native runs it and raises its own
// error.
struct AxisSetSource {
  // IARGS: the call's iArgs from `firstArg` on (ismax: every iArg is a dim). INPUT_VALUES: the values of real input
  // `input`, which the description must hold (SlotOperand::holdsValues) as integers; otherwise the call declines.
  enum class Kind : uint8_t { IARGS, INPUT_VALUES };
  // An empty list: DECLINE (the op states no axis set then), or ALL_AXES (native's whole-array reduction).
  enum class WhenEmpty : uint8_t { DECLINE, ALL_AXES };
  // SOLE_INT_MAX: a list of exactly {INT_MAX} (DataTypeUtils::max<int>()) is every axis -- ismax's whole-array
  // sentinel (helpers/cpu/ismax.cpp). NONE: INT_MAX is an ordinary dim (out of range, so a decline).
  enum class WholeArraySentinel : uint8_t { NONE, SOLE_INT_MAX };
  Kind kind = Kind::IARGS;
  int firstArg = 0;
  int input = -1;
  WhenEmpty whenEmpty = WhenEmpty::DECLINE;
  WholeArraySentinel wholeArraySentinel = WholeArraySentinel::NONE;

  static AxisSetSource iArgsFrom(int first, WhenEmpty empty = WhenEmpty::DECLINE,
                                 WholeArraySentinel sentinel = WholeArraySentinel::NONE) {
    AxisSetSource s;
    s.kind = Kind::IARGS;
    s.firstArg = first;
    s.whenEmpty = empty;
    s.wholeArraySentinel = sentinel;
    return s;
  }
  static AxisSetSource valuesOfInput(int in, WhenEmpty empty = WhenEmpty::DECLINE,
                                     WholeArraySentinel sentinel = WholeArraySentinel::NONE) {
    AxisSetSource s;
    s.kind = Kind::INPUT_VALUES;
    s.input = in;
    s.whenEmpty = empty;
    s.wholeArraySentinel = sentinel;
    return s;
  }
};

// How an ArgBinding::axisSet expands into a node's iArgs, for the resolved axes R of a rank-n shape and K, the other
// axes -- both ascending:
//   AXES                    R (a reduce node's dims).
//   PERMUTE_TO_END          K then R: the permutation moving R to the end. R ascending is the C order native's TAD
//                           over R walks, so a flattened R is IndexMax's own index order.
//   INVERSE_PERMUTE_TO_END  that permutation's inverse.
//   PERMUTED_DIMS           the shape under PERMUTE_TO_END: [shape[K]..., shape[R]...].
//   FLATTENED_DIMS          [shape[K]..., prod shape[R]]; [prod shape[R]] when K is empty.
//   EXTENT_PRODUCT          prod shape[R], one iArg (a onehot depth).
// A product that overflows INT64 declines the call.
enum class AxisSetForm : uint8_t {
  AXES,
  PERMUTE_TO_END,
  INVERSE_PERMUTE_TO_END,
  PERMUTED_DIMS,
  FLATTENED_DIMS,
  EXTENT_PRODUCT
};

// `source`'s axes for `call` at rank `rank`, normalized exactly as shape::checkDimensions normalizes them (a negative
// axis += rank once; a list of more than one sorted and deduplicated): ascending and unique. false, with `reason`, for
// a list native rejects (more axes than the rank, an axis outside [0, rank) after normalization), an empty list under
// WhenEmpty::DECLINE, or INPUT_VALUES the description does not hold as integers.
bool resolveAxisSet(const AxisSetSource& source, const SlotDescriptor& call, int rank, std::vector<int>& axes,
                    std::string& reason);
// Appends `form`'s values for the resolved `axes` of `shape` to `iArgs`. false, with `reason`, for an axis outside the
// shape or an extent product that overflows INT64.
bool axisSetFormValues(AxisSetForm form, const std::vector<int>& axes, const std::vector<LongType>& shape,
                       std::vector<LongType>& iArgs, std::string& reason);

// A bound int/double/bool argument for a row-call node's iArgs/tArgs/bArgs.
// LITERAL: a fixed value baked into the graph (e.g. a GEMM's alpha, always
//   1.0 for these rows -- scaling is its own separate `mul_scalar` node).
// PARENT_IARG/PARENT_TARG/PARENT_BARG: read index `parentIndex` out of the
//   COMPOSITE row's OWN args (the slot's real iArgs/tArgs/bArgs), falling
//   back to `defaultInt`/`defaultDouble`/`defaultBool` when the caller
//   omitted that arg -- lora_matmul's transposeWeight is bArg 0 (default
//   true), its scaling is tArg 0 (default 1.0).
// PARENT_BARG may itself feed an iArg slot (a GEMM's transRight, for
//   instance): `boolToInt` converts the resolved bool to 0/1, honoring
//   `negate` first (loha_matmul_bp's dLdInputBase reads !transposeWeight).
//   PARENT_IARG takes the same `boolToInt`/`negate` pair when the COMPOSITE
//   row's own flag is already an iArg (matmul_bp_bp's transX/transY/transZ):
//   it normalizes the parent's raw int to a bool first (nonzero == true),
//   then applies `negate`, then converts back to 0/1 -- parentIArgAsBool.
// DTYPE: a dtype of the CALL's own operands (the cast points of an op whose native body stores an intermediate in an
//   operand's type, or accumulates in the accumulator of two of them), or -- `typeMaximum` -- the bound of the
//   symmetric grid of one operand's type as the call's accumulator holds it (a quantizer's +-qmax); see the DTYPE
//   fields below.
struct ArgBinding {
  enum class Kind : uint8_t {
    LITERAL,
    PARENT_IARG,
    PARENT_TARG,
    PARENT_BARG,
    SHAPE,
    DTYPE,
    INPUT_SCALAR,
    AXIS_SET,
    ARITH,
    ROUND_ORDINAL
  };
  Kind kind = Kind::LITERAL;

  LongType literalInt = 0;
  double literalDouble = 0.0;
  bool literalBool = false;

  int parentIndex = -1;
  LongType defaultInt = 0;
  double defaultDouble = 1.0;
  bool defaultBool = false;
  bool negate = false;
  bool boolToInt = false;  // PARENT_BARG/PARENT_IARG feeding an iArg slot: resolves to 0/1, not a raw passthrough.

  // SHAPE: the product of a value's dims in [loAxis, hiAxis) (1 for an empty
  // range) -- real input `shapeValueInput` when >= 0, else node
  // `shapeValueNode`'s result, else real output `shapeValueOutput`'s own
  // declared shape when >= 0. A reshape node's target dims; describeRowGraph
  // resolves it (resolveInt has no shapes). `allDims`: every dim of that
  // shape, one iArg each, instead of the [loAxis, hiAxis) product -- a
  // reshape node targeting a real output's own whole shape at any rank
  // (ArgBinding::dimsOfOutput, dora_matmul_bp's dLdMagnitude).
  int shapeValueNode = -1;
  int shapeValueInput = -1;
  int shapeValueOutput = -1;   // SHAPE over real output `shapeValueOutput`'s declared shape
  bool allDims = false;        // SHAPE expanding to one iArg per dim of the named value, not one product
  // Rank-agnostic alternatives to the fixed [loAxis,hiAxis) product below:
  // resolved against the named value's ACTUAL rank at walk time, never a
  // baked axis range, so the SAME graph serves every rank it admits (the
  // fold's leading-product is 1 leading dim's product at rank 2, 2+ at
  // rank 3+). Mutually exclusive with loAxis/hiAxis and with each other;
  // checked before them in RowGraphWalk.h.
  bool leadingProduct = false;
  bool trailingDim = false;
  int loAxis = 0;
  int hiAxis = 0;

  // DTYPE: the type of the real inputs `typeInputs` and the real outputs `typeOutputs` the call wires, bound before
  // any node is walked (rowGraphBindOperandTypes), so ONE graph states the cast points of every dtype combination a
  // native op takes -- where it stores an intermediate in an operand's type (ggml_qmatmul_lora_bp keeps every
  // intermediate in the activations' type), and where it accumulates in the DOUBLE_OR_FLOAT32 accumulator of two
  // storages (ggml_qmatmul: `typeAccumulator`, DOUBLE when either named operand is DOUBLE and FLOAT32 otherwise,
  // helpers/ggml_qmatmul.h), or in the type an op whose value inputs each admit any type converts them all to before it
  // computes (`typeFloatingJoin`: ops::helpers::valueInputJoinType, value_input_stage.h -- the promotion join of the
  // floating ones, FLOAT32 when none is floating -- the ONE rule gruCell, sruCell and every recurrent op read). One
  // named operand binds its own type; several need `typeAccumulator` or `typeFloatingJoin`. The iArg a binding
  // resolves to is the DataType ordinal (a "cast" node's target) or, with `typeCodec`, that type's code in the op's
  // own code space (ggml_dequantize's outputDtype iArg is a GgmlDequantOutputType code, not an ordinal). A binding
  // still of this kind when a walk reaches it names an operand the call does not carry, or one of unknown type, and
  // the walk declines the call (RowGraphWalk.h): a node never reads a dtype nothing bound.
  std::vector<int> typeInputs;
  std::vector<int> typeOutputs;
  bool typeAccumulator = false;
  bool typeFloatingJoin = false;
  LongType (*typeCodec)(DataType) = nullptr;
  // DTYPE `typeMaximum`: not a type but a VALUE of one -- qmax = DataTypeUtils::max of the ONE operand `typeInputs` /
  // `typeOutputs` names (a symmetric quantizer's codes), converted to the DOUBLE_OR_FLOAT32 accumulator of the real
  // inputs `maximumAccumulatorInputs` (DOUBLE when any is DOUBLE, FLOAT32 otherwise: simdOps::AggregateType of every
  // floating input), negated when `negate`. The conversion is native's own symmetricGridBound<AccT>
  // (helpers/symmetric_grid_bound.h, the ONE rule both read). It binds to a LITERAL double, so a lane reads it as an
  // ordinary tArg scalar leaf (resolveDouble's LITERAL case, RowGraphWalk.h's tArg loop), and only in a tArg slot: an
  // ordinal/codec binding binds only in an iArg slot. A binding in the other slot, a code type without a symmetric
  // grid, or a qmax the accumulator does not hold exactly leaves it DTYPE, and the walk declines the call on it; the
  // graph's operandExtent rule states that domain with native's own reason (rowGraphTypeMaximumDefect).
  bool typeMaximum = false;
  std::vector<int> maximumAccumulatorInputs;

  // The dtype of real input `input` (a DataType ordinal), or its code in `codec`'s space.
  static ArgBinding typeOfInput(int input, LongType (*codec)(DataType) = nullptr) {
    ArgBinding b;
    b.kind = Kind::DTYPE;
    b.typeInputs = {input};
    b.typeCodec = codec;
    return b;
  }
  // The dtype of real output `output` (a DataType ordinal), or its code in `codec`'s space.
  static ArgBinding typeOfOutput(int output, LongType (*codec)(DataType) = nullptr) {
    ArgBinding b;
    b.kind = Kind::DTYPE;
    b.typeOutputs = {output};
    b.typeCodec = codec;
    return b;
  }
  // The DOUBLE_OR_FLOAT32 accumulator of the named real inputs' and outputs' storages (a DataType ordinal), or its
  // code in `codec`'s space.
  static ArgBinding accumulatorOf(std::vector<int> inputs, std::vector<int> outputs,
                                  LongType (*codec)(DataType) = nullptr) {
    ArgBinding b;
    b.kind = Kind::DTYPE;
    b.typeInputs = std::move(inputs);
    b.typeOutputs = std::move(outputs);
    b.typeAccumulator = true;
    b.typeCodec = codec;
    return b;
  }
  // The compute type of the named real inputs, ops::helpers::valueInputJoinType of their types (a DataType ordinal): a
  // cast node's target where native converts every value input before it computes (gruCell.cpp, sruCell.cpp).
  static ArgBinding floatingJoinOf(std::vector<int> inputs) {
    ArgBinding b;
    b.kind = Kind::DTYPE;
    b.typeInputs = std::move(inputs);
    b.typeFloatingJoin = true;
    return b;
  }
  // The bound of real output `output`'s symmetric grid (its codes' qmax) in the accumulator of real inputs
  // `accumulatorInputs`, or its negation: a clamp's tArg bound (fused_norm_quantize's clamp(x / scale, -qmax, qmax))
  // and a scale's divisor.
  static ArgBinding typeMaximumOfOutput(int output, std::vector<int> accumulatorInputs, bool negative = false) {
    ArgBinding b;
    b.kind = Kind::DTYPE;
    b.typeOutputs = {output};
    b.typeMaximum = true;
    b.maximumAccumulatorInputs = std::move(accumulatorInputs);
    b.negate = negative;
    return b;
  }

  static ArgBinding shapeOfInput(int input, int lo, int hi) {
    ArgBinding b;
    b.kind = Kind::SHAPE;
    b.shapeValueInput = input;
    b.loAxis = lo;
    b.hiAxis = hi;
    return b;
  }
  static ArgBinding shapeOfNode(int node, int lo, int hi) {
    ArgBinding b;
    b.kind = Kind::SHAPE;
    b.shapeValueNode = node;
    b.loAxis = lo;
    b.hiAxis = hi;
    return b;
  }
  // Real output `output`'s whole declared shape, one iArg per dim: a reshape
  // node targeting that output's own shape -- native's output->assign(value)
  // of a same-length value (dora_matmul_bp's dLdMagnitude), at any rank.
  static ArgBinding dimsOfOutput(int output) {
    ArgBinding b;
    b.kind = Kind::SHAPE;
    b.shapeValueOutput = output;
    b.allDims = true;
    return b;
  }
  // Product of every dim but the named INPUT's own last one, resolved
  // against its ACTUAL rank at walk time (RowGraphWalk.h), not a baked
  // [loAxis,hiAxis) range: the fold's own leading-dims target. At rank 2
  // this is simply the input's dim 0 (an identity fold); at rank 3+ it is
  // the product of every leading dim (lora_matmul's B*S).
  static ArgBinding leadingProductOfInput(int input) {
    ArgBinding b;
    b.kind = Kind::SHAPE;
    b.shapeValueInput = input;
    b.leadingProduct = true;
    return b;
  }
  // The named INPUT's own trailing (last) dim, resolved against its ACTUAL
  // rank at walk time -- the fold's companion binding.
  static ArgBinding trailingDimOfInput(int input) {
    ArgBinding b;
    b.kind = Kind::SHAPE;
    b.shapeValueInput = input;
    b.trailingDim = true;
    return b;
  }

  static ArgBinding literal(LongType v) {
    ArgBinding b;
    b.kind = Kind::LITERAL;
    b.literalInt = v;
    return b;
  }
  static ArgBinding literal(double v) {
    ArgBinding b;
    b.kind = Kind::LITERAL;
    b.literalDouble = v;
    return b;
  }
  // A bool literal also resolves as 0/1 in an iArg slot (a GEMM node's trans
  // flags; the literal counterpart of parentBArgAsI): resolveInt reads
  // literalInt, so leaving it 0 turned every literal `true` trans into false.
  static ArgBinding literalBoolArg(bool v) {
    ArgBinding b;
    b.kind = Kind::LITERAL;
    b.literalBool = v;
    b.literalInt = v ? 1 : 0;
    return b;
  }
  static ArgBinding parentIArg(int index, LongType fallback) {
    ArgBinding b;
    b.kind = Kind::PARENT_IARG;
    b.parentIndex = index;
    b.defaultInt = fallback;
    return b;
  }
  // A parent iArg read as a flag feeding an iArg slot (a GEMM node's trans
  // flags when the composite row's own flags are iArgs, as matmul_bp_bp's
  // transX/transY/transZ are): resolves to 0/1, honoring `negate` -- the
  // iArg counterpart of parentBArgAsI.
  static ArgBinding parentIArgAsBool(int index, bool fallback, bool negate = false) {
    ArgBinding b = parentIArg(index, fallback ? 1 : 0);
    b.negate = negate;
    b.boolToInt = true;
    return b;
  }
  static ArgBinding parentTArg(int index, double fallback) {
    ArgBinding b;
    b.kind = Kind::PARENT_TARG;
    b.parentIndex = index;
    b.defaultDouble = fallback;
    return b;
  }
  static ArgBinding parentBArg(int index, bool fallback, bool negate = false) {
    ArgBinding b;
    b.kind = Kind::PARENT_BARG;
    b.parentIndex = index;
    b.defaultBool = fallback;
    b.negate = negate;
    return b;
  }
  // Same as parentBArg, but resolves into an iArg slot (0/1) instead of a
  // bArg slot -- a GEMM node's transLeft/transRight are iArgs of the
  // "matmul" row, even though the COMPOSITE row's own flag is a bArg.
  static ArgBinding parentBArgAsI(int index, bool fallback, bool negate = false) {
    ArgBinding b = parentBArg(index, fallback, negate);
    b.boolToInt = true;
    return b;
  }

  // Element 0 of a REAL INPUT, read at RUN TIME (U7 rowgraph-loop): the
  // data-dependent trip count of a LOOP node or a STORE_AT coordinate the call
  // supplies as data. The named input's dtype must be INT64 -- the graph's
  // OperandExtentCheck states that requirement (a rule, not a new field), and
  // a graph whose rule is absent declines the call rather than reading an
  // untyped element. resolveInt returns -1 for this kind (no plan-time value
  // exists); RowGraphWalk's scalarInput policy hook is the only resolution
  // path.
  static ArgBinding inputScalar(int input) {
    ArgBinding b;
    b.kind = Kind::INPUT_SCALAR;
    b.parentIndex = input;
    return b;
  }

  // AXIS_SET (P5 ruling B): the call's axis set `axisSource`, resolved against real input `axisShapeInput`'s ACTUAL
  // rank and shape and expanded into this iArg slot as `axisForm`'s values -- one or several iArgs, as a SHAPE
  // binding's allDims is (RowGraphWalk.h). iArg slots only (KernelSpecConsistency.cpp checks it). resolveInt returns
  // -1 for this kind: the walk expands it and never asks.
  AxisSetSource axisSource;
  AxisSetForm axisForm = AxisSetForm::AXES;
  int axisShapeInput = -1;
  static ArgBinding axisSet(AxisSetSource source, AxisSetForm form, int shapeInput) {
    ArgBinding b;
    b.kind = Kind::AXIS_SET;
    b.axisSource = source;
    b.axisForm = form;
    b.axisShapeInput = shapeInput;
    return b;
  }

  // ARITH (ADR-0184 P3): shape arithmetic over other bindings -- ONE INT64 value resolved at walk time against the
  // call's real shapes and arguments (RowGraphWalk.h). AFFINE is arithConstant + sum_k arithCoefficients[k] *
  // arithTerms[k]; EXACT_QUOTIENT is arithTerms[0] / arithTerms[1], declined when the division is inexact or by 0
  // (rowArithCombine), never rounded. A term is a LITERAL, a parent iArg (or a parent bArg as 0/1), a single-extent
  // SHAPE (never allDims), or ARITH itself; every intermediate is checked against INT64 overflow, and an overflow
  // declines. iArg slots and STORE_AT coordinates only (KernelSpecConsistency.cpp checks it). resolveInt returns -1 for
  // this kind: the walk resolves it and never asks. Added for the extents a native op derives by arithmetic --
  // group_norm's channels / groups, upsampling's extent * factor, an adaptive pool's window bounds.
  enum class ArithForm : uint8_t { AFFINE, EXACT_QUOTIENT, CEIL_QUOTIENT, PRODUCT };
  ArithForm arithForm = ArithForm::AFFINE;
  std::vector<ArgBinding> arithTerms;
  std::vector<LongType> arithCoefficients;  // AFFINE: one per term; binary forms: none
  LongType arithConstant = 0;
  static ArgBinding affine(std::vector<std::pair<LongType, ArgBinding>> terms, LongType constant = 0) {
    ArgBinding b;
    b.kind = Kind::ARITH;
    b.arithForm = ArithForm::AFFINE;
    for (auto& term : terms) {
      b.arithCoefficients.push_back(term.first);
      b.arithTerms.push_back(std::move(term.second));
    }
    b.arithConstant = constant;
    return b;
  }
  static ArgBinding exactQuotient(ArgBinding numerator, ArgBinding denominator) {
    ArgBinding b;
    b.kind = Kind::ARITH;
    b.arithForm = ArithForm::EXACT_QUOTIENT;
    b.arithTerms.push_back(std::move(numerator));
    b.arithTerms.push_back(std::move(denominator));
    return b;
  }
  static ArgBinding ceilQuotient(ArgBinding numerator, ArgBinding denominator) {
    ArgBinding b;
    b.kind = Kind::ARITH;
    b.arithForm = ArithForm::CEIL_QUOTIENT;
    b.arithTerms.push_back(std::move(numerator));
    b.arithTerms.push_back(std::move(denominator));
    return b;
  }
  static ArgBinding product(ArgBinding left, ArgBinding right) {
    ArgBinding b;
    b.kind = Kind::ARITH;
    b.arithForm = ArithForm::PRODUCT;
    b.arithTerms.push_back(std::move(left));
    b.arithTerms.push_back(std::move(right));
    return b;
  }

  // ROUND_ORDINAL (ADR-0205): this node's enclosing LOOP's current round ordinal, 0-based, as an INT64 device value.
  // Legal only in a storeCoords binding of a node inside a LOOP body that declares ordinalInput >= 0
  // (KernelSpecConsistency.cpp checks it). resolveInt returns -1: the walk resolves it via the round ordinal hook or
  // lowers the slice write against the loop's ordinal scratch.
  static ArgBinding roundOrdinal() {
    ArgBinding b;
    b.kind = Kind::ROUND_ORDINAL;
    return b;
  }

  // The composite call's own arguments are its SlotDescriptor's.
  LongType resolveInt(const SlotDescriptor& call) const {
    switch (kind) {
      case Kind::LITERAL:
        return literalInt;
      case Kind::PARENT_IARG: {
        const LongType raw = parentIndex >= 0 && static_cast<size_t>(parentIndex) < call.iArgs.size()
                                 ? call.iArgs[static_cast<size_t>(parentIndex)]
                                 : defaultInt;
        if (!boolToInt) return raw;
        return ((raw != 0) != negate) ? 1 : 0;
      }
      case Kind::PARENT_BARG: {
        const bool raw = parentIndex >= 0 && static_cast<size_t>(parentIndex) < call.bArgs.size()
                             ? call.bArgs[static_cast<size_t>(parentIndex)] != 0
                             : defaultBool;
        const bool resolved = negate ? !raw : raw;
        return resolved ? 1 : 0;
      }
      case Kind::DTYPE:
        // Unbound (rowGraphBindOperandTypes replaces every bound one with a literal): -1 is no DataType ordinal and no
        // code of any codec, and the walk declines a DTYPE binding before it asks (RowGraphWalk.h).
        return -1;
      case Kind::INPUT_SCALAR:
        // A run-time value, not plan-time: no integer exists at describe time. The walk's scalarInput
        // policy hook resolves it (a reference policy reads the element; a lowering policy lowers the
        // load), and the LOOP node's trip-count/STORE_AT coordinate consumers take that resolved
        // value. A policy without the hook fails closed (RowGraphWalk.h), never resolves 0.
        return -1;
      case Kind::AXIS_SET:
        // Shape-dependent and possibly several iArgs: RowGraphWalk.h expands it before it would ask.
        return -1;
      case Kind::ARITH:
        // Shape-dependent: RowGraphWalk.h resolves its terms and combines them (rowArithCombine) before it would ask.
        return -1;
      case Kind::ROUND_ORDINAL:
        // Loop-round device ordinal: RowGraphWalk.h resolves via roundOrdinal or lowers as slice store (ADR-0205).
        return -1;
      default:
        return literalInt;
    }
  }
  double resolveDouble(const SlotDescriptor& call) const {
    switch (kind) {
      case Kind::LITERAL:
        return literalDouble;
      case Kind::PARENT_TARG:
        return parentIndex >= 0 && static_cast<size_t>(parentIndex) < call.tArgs.size()
                   ? call.tArgs[static_cast<size_t>(parentIndex)]
                   : defaultDouble;
      default:
        return literalDouble;
    }
  }
  bool resolveBool(const SlotDescriptor& call) const {
    switch (kind) {
      case Kind::LITERAL:
        return literalBool;
      case Kind::PARENT_BARG: {
        const bool raw = parentIndex >= 0 && static_cast<size_t>(parentIndex) < call.bArgs.size()
                             ? call.bArgs[static_cast<size_t>(parentIndex)] != 0
                             : defaultBool;
        return negate ? !raw : raw;
      }
      default:
        return literalBool;
    }
  }
};

// ArgBinding::Kind::ARITH's combination of its already-resolved `terms` (one per arithTerms entry, in order) into
// `value`. false, with `reason`, for an inexact or zero-divisor EXACT_QUOTIENT, a malformed binding, or any
// intermediate that overflows INT64: the walk declines the call, never rounds or wraps.
bool rowArithCombine(const ArgBinding& binding, const std::vector<LongType>& terms, LongType& value,
                     std::string& reason);

// A value a node reads or writes, by position. INPUT/OUTPUT name a real slot
// operand; NODE names an earlier node's result -- its result 0, or (ADR-0184
// D2, `result` below) a multi-result node's later one. An INPUT value
// may be arg-guarded: lora_matmul_bp's dLdWeightRaw and loha_matmul_bp's
// dLdWeightRaw each swap WHICH real input is `left` vs `right` depending on
// transposeWeight (MatmulContract.cpp:327/346) -- data on the value
// reference itself, never a per-op C++ branch.
struct RowValue {
  enum class Kind : uint8_t { INPUT, OUTPUT, NODE };
  Kind kind = Kind::NODE;
  int index = -1;
  int guardArgIndex = -1;
  bool guardNegate = false;
  int guardAltIndex = -1;
  // true: this INPUT operand may arrive at describe time one rank below the
  // owning RowGraph's own `rank` (dora_matmul's magnitude -- native's own
  // [out_features] OR [out_features,1] contract, dora_matmul.cpp:43/87-93).
  // describeRowGraph (RowDispatchSelect.cpp) appends ITS real operand's own
  // trailing unit axis the first time it sees this flag on any node operand,
  // before any shape check runs -- a dense [out] and [out,1] buffer read
  // back through the exact same flat offset (RowDispatchTemplates.h's
  // stridedElementOffset: "the size-1-axis rule: never contributes" skips a
  // shape-1 axis's term unconditionally, so the coordinate a broadcast read
  // forces to 0 there never has to matter), so every later shapeOf() call in
  // this function and every lane's own MatmulScratchCombine broadcast read
  // sees an ordinary rank-`graph.rank` operand and needs no lift-aware
  // branch of its own. False (default) for every other operand, including
  // every pre-existing lora/loha row's.
  bool liftRank = false;
  // true: this INPUT operand may arrive at describe time at a rank ABOVE the
  // owning RowGraph's own `rank` (lora_matmul's/lora_matmul_bp's `input`/
  // `dLdOut`, [B,S,K]/[B,S,out] for rank-3, vs this graph's own normalized
  // rank-2 [B,K]/[B,out] every GEMM/add node runs at). describeRowGraph
  // admits any rank > expected for an operand flagged this way; the graph
  // itself is responsible for an explicit leading "reshape" node
  // (ArgBinding::leadingProductOfInput/trailingDimOfInput below) that folds
  // it down to `rank` before any other node reads it -- the operand itself
  // is never implicitly reshaped, the same non-negotiable reason liftRank's
  // own doc gives (shape/strides would desync). False (default) for every
  // operand that is never folded.
  bool foldLeadingRank = false;
  // ADR-0184 D2 (the multi-result node): which result of the NODE it names --
  // 0 is the node's `result`, k >= 1 its moreResults[k - 1] (RowGraphNode
  // below). 0 for every INPUT/OUTPUT value and every single-result node, so
  // every value declared before D2 names exactly what it named before.
  int result = 0;
  // ADR-0184 P4: which call arguments guardArgIndex reads. BARG (the default, every guard declared before P4:
  // lora/loha's transposeWeight) reads bArg k, and a call that omits it reads true. IARG reads iArg k tested against 0,
  // as native's (bool)INT_ARG(k) does (fused_batch_norm's isTraining = (bool)INT_ARG(1)); native reads that iArg
  // unconditionally, so a call that omits it has no choice to make and declines (guardRejection). Appended last, so
  // every positional RowValue{...} initializer above stays valid.
  // OUTPUT_INTEGRAL reads no argument: it tests whether real output guardArgIndex's type is an integer type
  // (DataTypeUtils::isZ), the choice a native op makes on its output's dtype -- fused_norm_quantize's snap, rint onto
  // an integer grid and the value itself onto a floating one (helpers/symmetric_quant). A call that does not type that
  // output has no choice to make and declines (guardRejection).
  enum class GuardSource : uint8_t { BARG, IARG, OUTPUT_INTEGRAL };
  GuardSource guardSource = GuardSource::BARG;

  static RowValue input(int i) { return RowValue{Kind::INPUT, i, -1, false, -1}; }
  static RowValue inputLifted(int i) {
    RowValue v = input(i);
    v.liftRank = true;
    return v;
  }
  static RowValue inputFolded(int i) {
    RowValue v = input(i);
    v.foldLeadingRank = true;
    return v;
  }
  static RowValue inputGuarded(int whenTrue, int argIndex, bool negate, int whenFalse) {
    return RowValue{Kind::INPUT, whenTrue, argIndex, negate, whenFalse};
  }
  // The NODE-kind counterpart of inputGuarded: selects between two earlier
  // NODE results (e.g. two FOLDED intermediates) by the same parent bArg
  // convention, instead of between two real inputs. lora_matmul_bp's
  // dLdWeight GEMM needs this once `input`/`dLdOut` are each folded through
  // their own leading reshape node (B.4 below) -- the guard must then choose
  // between the two folded NODE values, not the two raw real inputs.
  // RowGraphWalk.h's valueOf NODE case resolves this through the SAME
  // resolveInputIndex() inputGuarded already uses (B.2 below) -- one
  // mechanism, two Kinds, not a second guard implementation.
  static RowValue nodeGuarded(int whenTrue, int argIndex, bool negate, int whenFalse) {
    return RowValue{Kind::NODE, whenTrue, argIndex, negate, whenFalse};
  }
  // inputGuarded / nodeGuarded with the guard read from iArg `iArgIndex` (GuardSource::IARG) instead of a bArg.
  static RowValue inputGuardedByIArg(int whenTrue, int iArgIndex, bool negate, int whenFalse) {
    RowValue v = inputGuarded(whenTrue, iArgIndex, negate, whenFalse);
    v.guardSource = GuardSource::IARG;
    return v;
  }
  static RowValue nodeGuardedByIArg(int whenTrue, int iArgIndex, bool negate, int whenFalse) {
    RowValue v = nodeGuarded(whenTrue, iArgIndex, negate, whenFalse);
    v.guardSource = GuardSource::IARG;
    return v;
  }
  // nodeGuarded by real output `output`'s type (GuardSource::OUTPUT_INTEGRAL): node `whenIntegral` for an integer type,
  // node `whenFloating` otherwise.
  static RowValue nodeGuardedByOutputIntegral(int whenIntegral, int output, int whenFloating) {
    RowValue v = nodeGuarded(whenIntegral, output, false, whenFloating);
    v.guardSource = GuardSource::OUTPUT_INTEGRAL;
    return v;
  }
  static RowValue output(int i) { return RowValue{Kind::OUTPUT, i, -1, false, -1}; }
  static RowValue node(int nodeIndex) { return RowValue{Kind::NODE, nodeIndex, -1, false, -1}; }
  // Result k of node `nodeIndex` (ADR-0184 D2): a later node's operand reading
  // it, or the node's own moreResults[k - 1] entry naming an intermediate.
  // nodeResult(i, 0) is node(i).
  static RowValue nodeResult(int nodeIndex, int k) {
    RowValue v = node(nodeIndex);
    v.result = k;
    return v;
  }

  // The index this value names for `call`: `index` unguarded, else `index` or `guardAltIndex` by the guard's argument
  // (guardSource). -1 when an IARG guard's iArg is absent (guardRejection states why; describeRowGraph declines
  // such a call before it resolves any operand).
  int resolveInputIndex(const SlotDescriptor& call) const {
    if (guardArgIndex < 0) return index;
    const size_t k = static_cast<size_t>(guardArgIndex);
    bool raw = true;
    if (guardSource == GuardSource::OUTPUT_INTEGRAL) {
      if (k >= call.outputs.size() || call.outputs[k].type == DataType::UNKNOWN) return -1;
      raw = DataTypeUtils::isZ(call.outputs[k].type);
    } else if (guardSource == GuardSource::IARG) {
      if (k >= call.iArgs.size()) return -1;
      raw = call.iArgs[k] != 0;
    } else if (k < call.bArgs.size()) {
      raw = call.bArgs[k] != 0;
    }
    return (raw != guardNegate) ? index : guardAltIndex;
  }
  // Empty when `call` gives the argument this value's guard reads; otherwise why the guard cannot choose. Only an
  // IARG guard can fail: a BARG guard reads true for an omitted bArg.
  std::string guardRejection(const SlotDescriptor& call) const {
    if (guardArgIndex < 0 || guardSource == GuardSource::BARG) return "";
    if (guardSource == GuardSource::OUTPUT_INTEGRAL) {
      const size_t k = static_cast<size_t>(guardArgIndex);
      if (k < call.outputs.size() && call.outputs[k].type != DataType::UNKNOWN) return "";
      return "an operand guard reads the type of output " + std::to_string(guardArgIndex) +
             ", which the call does not type";
    }
    if (static_cast<size_t>(guardArgIndex) < call.iArgs.size()) return "";
    return "an operand guard reads iArg " + std::to_string(guardArgIndex) + ", which the call does not give";
  }
};

// One ROW CALL. `rowName` must be a registered KernelSpec row (checked by
// the catalog self-check and, defensively, by describeRowGraph itself).
// `operands` are positional, matching the row's own real-input order
// (operands[0] is the row's input 0, and so on); `result` is this node's
// output 0, and `moreResults` (below) its outputs 1.. when the called row
// returns several (ADR-0184 D2). iArgs/tArgs/
// bArgs are this CALLED row's own arg list, each entry an ArgBinding --
// e.g. a "matmul" node's iArgs are [transLeft, transRight, transOut] and
// its tArgs are [alpha], exactly like matmulBackwardSyntheticSlot already
// builds (MatmulContract.cpp).
struct RowGraphNode {
  std::string rowName;
  std::vector<RowValue> operands;
  RowValue result;
  std::vector<ArgBinding> iArgs;
  std::vector<ArgBinding> tArgs;
  std::vector<ArgBinding> bArgs;

  // ── The three ADR-0184 building blocks (:125-140; ADR-0156 P5; U7 rowgraph-loop) ──
  // CALL nodes (every existing node) ignore everything below. The three kinds are
  // plan-time DATA on the same node struct, resolved by RowGraphWalk.h's policy
  // hooks -- never a new op-shaped describer, and a lane that lacks the hook
  // fails closed naming the missing primitive (ADR-0184 decision 4).
  //
  // Which of the four shapes this node is. CALL is the default so every existing
  // graph is unchanged bit for bit.
  enum class Kind : uint8_t { CALL, LOOP, STORE_AT, KEYED_FOLD };
  Kind nodeKind = Kind::CALL;

  // LOOP: the body is OWNED, never a pointer. rowGraphWithInputCasts
  // (impl/RowGraph.cpp) copies each node and moves NODE/guardAltIndex/SHAPE
  // indices past inserted cast nodes, and rowGraphBindOperandTypes rewrites
  // DTYPE bindings in place; both passes RECURSE into this body, so a pointer
  // body would either mutate a shared static declaration or silently miss the
  // renumbering (a stale index into a graph that gained cast nodes).
  //
  // The container (not a bare member) is the incomplete-type recursion breaker:
  // RowGraph's own nodes hold RowGraphNode, which must hold a RowGraph -- a
  // std::vector member of incomplete type is well-formed (C++17), a bare
  // member is not. Empty = not a LOOP node; a LOOP node holds exactly one
  // body at loopBodies[0].
  //
  // Semantics: carried_0 = this node's operands[0 .. carriedInputs); each round
  // runs `body` with its real inputs [0, carriedInputs) bound to the carried
  // values, real input `ordinalInput` bound to the round's INT64 ordinal
  // (0 .. trips-1), and its remaining real inputs read from the PARENT graph's
  // own values (INPUT/NODE/OUTPUT RowValues inside the body name the parent's,
  // resolved by the walk); the next carried state is the body's real outputs
  // [0, carriedOutputs), and this node's result is the final one when
  // `result` is a NODE value (carriedOutputs == 1) or an OUTPUT it stores.
  // A body node whose `result` names a PARENT real output and whose
  // `storeCoords` are non-empty is a slice store into that parent output
  // (ADR-0205); it is not carried state and not a body real output.
  //
  // Trip count = iArgs[0] (LITERAL for a constant, SHAPE for an extent,
  // PARENT_IARG for a caller arg, INPUT_SCALAR for a data-dependent value read
  // from a real input's element 0, whose dtype the graph's OperandExtentCheck
  // must require to be INT64); iArgs[1] is the OPTIONAL max-trip SHAPE binding
  // that bounds a data-dependent count for scratch sizing -- a data-dependent
  // trip count is bounded by a declared extent, never emulated by masks over a
  // full-extent loop (ADR-0168).
  std::vector<RowGraph> loopBodies;
  int carriedInputs = 0;
  int carriedOutputs = 0;
  int ordinalInput = -1;

  // STORE_AT: writes this node's real OUTPUT (`result` names it) at a
  // computed index. Each coordinate is one ArgBinding resolved by the walk --
  // LITERAL, PARENT_IARG, SHAPE (an extent of a value the operands name) or
  // INPUT_SCALAR -- composed additively when several name one axis (the walk
  // sums them; multiplication stays a caller-side reshape node, exactly as the
  // alpha rows' blocked index is a reshape today). The lane primitive is the
  // existing output write (CarriedRegion::store's own narrow-to-output-type);
  // the physical store type is the output's declared type.
  std::vector<ArgBinding> storeCoords;

  // KEYED_FOLD: `operands` = {values..., keys...} (the LAST operands are the
  // key streams, one per key axis); iArgs = {keyCount, keyAxis0, ...} where
  // keyCount is the class count (a SHAPE binding of the values' class axis or
  // a PARENT_IARG). Ascending index order, identity start (zero for empty
  // classes), out-of-range keys dropped: Option (S) lowers rank-1 KEYED_FOLD
  // onto the segment-SUM ScatterIndexProgram with
  // SegmentKeyDomain::DROP_OUTSIDE (multi-rank declines honestly until a
  // consumer exists). keyCount etc. live in iArgs so
  // rowGraphWithInputCasts/BindOperandTypes treat them like every other binding.
  //
  // The accumulator, which is also the result's type: DOUBLE (the caller
  // narrows via a cast node), or, for the one-values one-key-stream fold,
  // the type iArgs[2] states (a DataType ordinal, usually a DTYPE binding).
  // A stated accumulator is one rowGraphKeyedFoldAccumulator admits and the
  // values' own type, so the graph casts its values to it first: FLOAT32
  // sums round at every add as a native float accumulator does, INT64 sums
  // wrap modulo 2^64. The reference hook (ReferenceLaneHarness.cpp) and the
  // lowering (RowDispatchSelect.cpp) both read it.

  // ── The multi-result node (ADR-0184 D2) ──
  // A CALL node whose row returns 1 + moreResults.size() results: result 0 is
  // `result`, result k is moreResults[k - 1] -- a real OUTPUT it writes, or
  // RowValue::nodeResult(thisNode, k) for an intermediate a later node reads
  // through that same RowValue. Last in the struct, so every positional node
  // declaration above stays valid; empty (every node before D2) is a
  // single-result node. Only a CALL node returns several results: the walk
  // (RowGraphWalk.h) fails closed on any other kind that names more.
  std::vector<RowValue> moreResults;
};

// The row's complete program. `rank` is the uniform rank every real operand
// must share for this graph to admit the lane -- phase P1's four ported
// rows are rank-2 only (matching this round's scope; lora_matmul's native
// rank-3 path still runs on every lane through the ordinary NATIVE
// fallback, exactly like any other declined row). `nodes` is DATA: a
// `static const RowGraph` per row, declared where the row's old `describe*`
// function used to live (RowDispatchSelect.cpp), never a function that
// branches per op.
struct RowGraph {
  const char* opLabel = "";
  int realInputs = 0;
  int realOutputs = 0;
  // -1: rank-free -- every real input at the CALL's own rank (real input 0's), strictly: `inputRanks` empty, no
  // liftRank/foldLeadingRank operand (each is relative to a fixed rank), and a real input at any other rank declines
  // (describeRowGraphNodes). Its axis-dependent iArgs are AXIS_SET or rank-relative SHAPE bindings (kIsMaxGraph).
  int rank = 2;
  std::vector<RowGraphNode> nodes;
  // Per real input, its rank, when the inputs do not share `rank`
  // (multi_lora_matmul's [B,in] input, [N,in,r] adapters and [B] ids).
  // Empty: every input is at `rank`.
  std::vector<int> inputRanks;
  // This graph's OWN sample input shapes (KernelSpec::sampleInputShapes'
  // per-graph counterpart), one shape per real input ordinal. Required for
  // every RowGraph registered through a row's `compositeAlternatives`
  // (ADR-0156 Decision 1): an alternative is deliberately admitted at a
  // DIFFERENT real-input rank/shape than its row's own sampleInputShapes
  // (which already drive `composite`, the primary graph, through the row
  // itself) -- without its own sample geometry here, KernelSpecConsistency.
  // cpp's crossCheckRowGraphs and the reference harness's REFERENCE_GRAPH
  // probe have nothing to materialize this graph at, and silently check
  // only the primary graph forever. Empty for every RowGraph that is only
  // ever a row's primary `composite` (rowGraphSampleShapes below falls back
  // to the row's own sampleInputShapes in that case); KernelSpec::validate()
  // requires every compositeAlternatives entry to set this.
  std::vector<std::vector<int64_t>> sampleInputShapes;
  // Null (every RowGraph that states no extent its real inputs must hold): the
  // graph admits any operand length its nodes' own rows admit. Non-null: the
  // extent the call's NATIVE op REQUIREs of its real inputs, which no rank
  // admission or node row states for them -- the packed weights of
  // ggml_qmatmul / ggml_qmatmul_lora, a GATHERED operand of the ggml_dequantize
  // node whose own row can only state the coverage native's dequantize needs,
  // not the format set and exact length the qmatmul op itself REQUIREs
  // (OperandExtent.h). describeRowGraphNodes evaluates it, after rank
  // admission and before any node is walked, against the call's real input
  // shapes, real output 0's shape, integer arguments and real input and output
  // dtypes; a reason declines the call and native runs it and raises its own
  // error. A rule also states the domain its graph is exact for when that is
  // narrower than native's (the FLOAT32 rank-2 primaries of the lora ops): a
  // call it declines falls to the next candidate graph (KernelSpec::
  // compositeAlternatives) and, when every one declines, to native.
  OperandExtentCheck operandExtent = nullptr;
  // Rank-free graphs only (rank == -1): the real inputs the call may wire at ANY rank, exempt from the call-rank rule --
  // a reduce _bp composite's gradO at rank r-|R| under keepDims=false, or an optional axes input. Real input 0 is
  // never exempt (it defines the call's rank). The graph's nodes read an exempt input only through rank-agnostic
  // calls (a reshape to [-1, 1], an allDims/leadingProduct/trailingDim SHAPE binding), and each node's own row
  // admission still runs; KernelSpecConsistency.cpp rejects an AXIS_SET or a fixed-range SHAPE binding over one.
  // Appended last: RowGraph is aggregate-initialized positionally (every `const RowGraph k... = {...}` above).
  std::vector<int> anyRankInputs;
  // This graph's OWN sample integer arguments, (iArg ordinal, value) pairs, for a graph its row selects by an integer
  // argument (an operandExtent rule reading one). rowGraphSampleRow sets each on the row's iArgDefaults (that
  // ordinal's value replaced, or the ordinal added), so crossCheckRowGraphs, the reference harness's REFERENCE_GRAPH
  // replay and the composition probes all materialize the graph at a call it admits. A graph states every ordinal up
  // to the highest it sets, so a generic construction that passes the defaults in ordinal order passes each at its
  // position. Empty: the row's own iArgDefaults. Appended at the END of the struct, after anyRankInputs, so every
  // existing positional aggregate-init list stays valid.
  std::vector<std::pair<int, LongType>> sampleIArgs;
  // true: this graph's sample (rowGraphSampleRow) carries none of its row's sampleTArgs. An alternative whose native
  // form is selected by a floating-point argument's ABSENCE needs it -- clipbynorm's clip operand, which native reads
  // only when no floating-point clip is given -- because its row's own sample carries the argument the primary graph
  // reads. Appended after sampleIArgs for the same positional-initialization reason.
  bool sampleWithoutTArgs = false;
  // This graph's OWN sample floating-point arguments, for a graph its row selects by a floating-point argument's VALUE
  // (norm's mode, T_ARG(0)). Non-empty: rowGraphSampleRow replaces its row's sampleTArgs with them, so every
  // materialization of the graph runs at a mode it admits. Appended after sampleWithoutTArgs for the same
  // positional-initialization reason.
  std::vector<double> sampleTArgs;
  // This graph's OWN literal integer operands (KernelSpec::literalIntInputs), for an alternative that reads by value an
  // operand its row's primary does not wire -- norm's axes tensor (real input 1), which an AxisSetSource::valuesOfInput
  // axis set reads only from an operand the description holds. Non-empty: rowGraphSampleRow replaces its row's
  // literalIntInputs with them. Appended last for the same reason.
  std::vector<LiteralIntInputSpec> sampleLiteralIntInputs;
  // This graph's OWN sample boolean arguments, for a graph its row selects by a flag's VALUE (concat_bp's B_ARG(0):
  // the axis is read from a tensor operand). Non-empty: rowGraphSampleRow replaces its row's sampleBArgs with them.
  // Appended last for the same positional-initialization reason.
  std::vector<bool> sampleBArgs;
  // true: this graph's sample (rowGraphSampleRow) carries none of its row's iArgDefaults, nor any sampleIArgs of its
  // own: a form native selects by the integer arguments' ABSENCE (concat_bp's axis tensor stands in for the axis
  // iArg). Appended last for the same reason.
  bool sampleWithoutIArgs = false;
};

// The accumulators a KEYED_FOLD node may state in iArgs[2] (RowGraphNode's KEYED_FOLD doc): the types a native
// accumulator holds as themselves, DOUBLE and FLOAT32 for a floating sum and INT64 for an integer sum that wraps.
inline bool rowGraphKeyedFoldAccumulator(DataType type) {
  return type == DataType::DOUBLE || type == DataType::FLOAT32 || type == DataType::INT64;
}

// The RowGraph data declarations this file provides (impl/RowGraph.cpp).
// `extern`, not merely `const`: a namespace-scope `const` has internal
// linkage by default, which would make these invisible to
// KernelSpecOpTable.cpp's `.composite(&kLoraMatmulGraph)` registration
// calls.
extern const RowGraph kLoraMatmulGraph;
extern const RowGraph kLoraMatmulBackwardGraph;
extern const RowGraph kLohaMatmulGraph;
extern const RowGraph kLohaMatmulBackwardGraph;
extern const RowGraph kLokrMatmulGraph;
extern const RowGraph kLokrMatmulBackwardGraph;
extern const RowGraph kDoraMatmulGraph;
extern const RowGraph kDoraMatmulBackwardGraph;
extern const RowGraph kMultiLoraMatmulGraph;
extern const RowGraph kMultiLoraMatmulBackwardGraph;
extern const RowGraph kMatmulBpBpGraph;
extern const RowGraph kMatmulBpBpEpsScalarVectorGraph;
extern const RowGraph kFusedQkNormRopeGraph;
extern const RowGraph kFusedQkNormRopePositionGraph;
// pointwise_conv2d: one conv2d row call with the 1x1 geometry as literals and the layout and wFormat taken from the
// op's own iArgs. The primary graph is the bias-less call. The biased calls are its compositeAlternatives entries,
// one per bias rank native admits: [oC], [1, oC] / [oC, 1], or a scalar when oC == 1.
extern const RowGraph kPointwiseConv2dGraph;
extern const RowGraph kPointwiseConv2dBiasGraph;
extern const RowGraph kPointwiseConv2dBiasRank2Graph;
extern const RowGraph kPointwiseConv2dBiasScalarGraph;
// The ggml_qmatmul family: a ggml_dequantize node into the central GEMM (ADR-0184). The primary graphs state the rank-2
// call -- ggml_qmatmul and ggml_qmatmul_bp for every dtype combination native takes (the GEMM writes the real output,
// so its single rounding is native's), ggml_qmatmul_lora and ggml_qmatmul_lora_bp for FLOAT32 storage throughout (the
// lora graphs are FLOAT32 only; the typed intermediates native's lora ops hold in the activations' type are a PARKED
// open item, whose graphs would state cast(GEMM(...), typeOfInput(0)) per intermediate and never cast the inputs --
// they wait on the central GEMM compute type matching native's mixedGemmComputeType, unverified until a run). The
// "Rank3" alternatives (KernelSpec::compositeAlternatives) state rank-3 activations folded into M and unfolded again.
extern const RowGraph kGgmlQmatmulGraph;
extern const RowGraph kGgmlQmatmulRank3Graph;
extern const RowGraph kGgmlQmatmulBackwardGraph;
extern const RowGraph kGgmlQmatmulBackwardRank3Graph;
extern const RowGraph kGgmlQmatmulLoraGraph;
extern const RowGraph kGgmlQmatmulLoraBackwardGraph;

// The quantize composites (ADR-0184 Q2 rows; impl/RowGraph.cpp's "quantize composites" section): one absolute-maximum
// fold node per row (the legacy reduce_same/AMax row) and MAP encode nodes. fp8_quantize's per-token modes, one graph
// per fp8Format (E4M3 the primary, E5M2 its alternative), and kv_cache_quantize's separate-scales layout, one graph per
// KVQuantFormat (INT8 the primary; FP8 E4M3, FP8 E5M2 and INT4 at an even and at an odd row length the alternatives).
// Per-group fp8_quantize (mode 2) and the row-inline kv layout are declined with typed reasons naming the ADR-0184
// block each is owed.
extern const RowGraph kFp8QuantizeGraph;
extern const RowGraph kFp8QuantizeE5M2Graph;
extern const RowGraph kKvCacheQuantizeInt8Graph;
extern const RowGraph kKvCacheQuantizeFp8E4M3Graph;
extern const RowGraph kKvCacheQuantizeFp8E5M2Graph;
extern const RowGraph kKvCacheQuantizeInt4Graph;
extern const RowGraph kKvCacheQuantizeInt4OddGraph;
extern const RowGraph kKvCacheQuantizeInt8InlineGraph;
extern const RowGraph kKvCacheQuantizeFp8E4M3InlineGraph;
extern const RowGraph kKvCacheQuantizeFp8E5M2InlineGraph;
extern const RowGraph kKvCacheQuantizeInt4InlineGraph;
extern const RowGraph kKvCacheQuantizeInt4OddInlineGraph;
extern const RowGraph kFakeQuantWithMinMaxVarsGraph;
extern const RowGraph kFakeQuantWithMinMaxVarsArgsGraph;
extern const RowGraph kFakeQuantWithMinMaxVarsPerChannelGraph;

// The ctc_loss forward-loss composite (U7 rowgraph-loop UNIT 3; the ADR-0184
// decision-3 CTC exception migration's first consumer): the forward half of
// emitCtcTensorized (CtcLatticeTemplates.h) as row calls in flat index space,
// with one LOOP node whose body is the per-frame state step. The dispatch
// routes a building-block composite through its row's carried program (the
// CTC carrier, describeCtcCarrierProgram); the graph is the declared form and
// the reference harness replays it bit-exact against native ctc_loss.
extern const RowGraph kCtcLossGraph;

// sparse_softmax_cross_entropy_loss_with_logits forward composite (RowGraph.cpp): per-row loss from log_softmax and onehot.
extern const RowGraph kSparseSoftmaxCrossEntropyGraph;

// contrastive_loss and contrastive_loss_grad (generic/loss/contrastive_loss.cpp): GEMM + log_softmax compositions of
// the CLIP-style symmetric cross entropy and its unit-upstream gradient.
extern const RowGraph kContrastiveLossGraph;
extern const RowGraph kContrastiveLossGradGraph;

// sparse_softmax_cross_entropy_loss_with_logits_grad (generic/loss/sparseSoftmaxCrossEntropyWithLogits.cpp:135-193):
// dLdLogits = softmax(logits) - onehot(labels). Composite of live rows.
extern const RowGraph kSparseSoftmaxCrossEntropyGradGraph;

// softmax_cross_entropy_loss_with_logits and its grad (softmaxCrossEntropyWithLogits.cpp): rank-2 composites over
// log_softmax/exp/neg/multiply/reduce_sum (RowGraph.cpp).
extern const RowGraph kSoftmaxCrossEntropyLossWithLogitsGraph;
extern const RowGraph kSoftmaxCrossEntropyLossWithLogitsGradGraph;

// reduce_prod_bp (generic/reduce/reduce_prod.cpp): the rank-free (rank -1) exclusive forward and reverse cumprod over
// each TAD of the iArg dims, their product times gradO, in gradI's type (RowGraph.cpp; ADR-0184 frontier P10).
extern const RowGraph kReduceProdBpGraph;

// gruCell and sruCell single-step recurrent cells (gruCell.cpp:48, sruCell.cpp:47) as slice/matmul/gate compositions.
extern const RowGraph kGruCellGraph;
extern const RowGraph kSruCellGraph;

// moe_expert_ffn (llm_compat_ops.cpp:185-256): onehot-gated dense expert contraction ending in one tensormmul.
extern const RowGraph kMoeExpertFfnGraph;

// fused_norm_quantize (generic/nn/fused_norm_quantize.cpp; ADR-0184 Q2 graph 3): normalize, then quantize each row
// symmetrically onto the codes' grid, as row calls. One graph per cell of normType (RMSNorm, LayerNorm) x beta
// (absent, present); each graph's rule admits its own cell only (RowGraph.cpp). Each serves both grids: the codes'
// type chooses the snap (RowValue::GuardSource::OUTPUT_INTEGRAL).
extern const RowGraph kFusedNormQuantizeGraph;
extern const RowGraph kFusedNormQuantizeBetaGraph;
extern const RowGraph kFusedNormQuantizeLayerGraph;
extern const RowGraph kFusedNormQuantizeLayerBetaGraph;

// ismax (generic/nn/convo/ismax.cpp, helpers/cpu/ismax.cpp): the rank-free (rank -1) one-hot of the IndexMax over the
// call's dims, as transpose / reshape / argmax / onehot / reshape / transpose / cast row calls (P5 ruling B).
extern const RowGraph kIsMaxGraph;

// reduce_max_bp / reduce_min_bp (generic/reduce/reduce_max.cpp, reduce_min.cpp): the rank-free (rank -1) scatter of
// gradO onto the IndexMax / IndexMin of each tensor along the dims, every other element +0, as a Where over the
// one-hot of the argmax / argmin (P5 ruling B; gradO is the any-rank input 1).
extern const RowGraph kReduceMaxBpGraph;
extern const RowGraph kReduceMinBpGraph;

// fused_gemm_swiglu_bp (ADR-0184 D2's first consumer): the SwiGLU backward as row calls, its derivative ONE
// multi-result swish_mul_bp node (RowGraphNode::moreResults) writing dGate and dUp.
extern const RowGraph kFusedGemmSwigluBackwardGraph;

// clipbynorm / clipbyavgnorm and their backprops (generic/transforms/clip_by_norm.cpp, clip_by_averaged_norm.cpp;
// helpers/cpu/clip.cpp, helpers/cuda/clip.cu): rank-free (rank -1) row calls in native's step order over the iArg axis
// set (none is every axis). Each primary reads the floating-point clip; its ClipOperand alternative reads the clip
// operand (input 1 forward, input 2 backward).
extern const RowGraph kClipByNormGraph;
extern const RowGraph kClipByNormClipOperandGraph;
extern const RowGraph kClipByNormBpGraph;
extern const RowGraph kClipByNormBpClipOperandGraph;
extern const RowGraph kClipByAvgNormGraph;
extern const RowGraph kClipByAvgNormClipOperandGraph;
extern const RowGraph kClipByAvgNormBpGraph;
extern const RowGraph kClipByAvgNormBpClipOperandGraph;

// norm (generic/reduce/norm.cpp): ONE row call per graph -- reduce_float/NormFrobenius, reduce_norm2, reduce_norm1,
// reduce_norm_max or reduce_float/NormP over the rank-free axis set -- one graph per fold and axis source (the iArgs, or
// real input 1's values when the call wires it). Each graph's rule decodes native's mode, (int)T_ARG(0), through
// native's own switch and admits the calls that switch sends to its fold.
extern const RowGraph kNormFrobeniusGraph;
extern const RowGraph kNormNorm2Graph;
extern const RowGraph kNormNorm1Graph;
extern const RowGraph kNormNormMaxGraph;
extern const RowGraph kNormNormPGraph;
extern const RowGraph kNormFrobeniusAxesInputGraph;
extern const RowGraph kNormNorm2AxesInputGraph;
extern const RowGraph kNormNorm1AxesInputGraph;
extern const RowGraph kNormNormMaxAxesInputGraph;
extern const RowGraph kNormNormPAxesInputGraph;

// Every RowGraph declared above, wired into a row (KernelSpec::composite) or
// not. The reference harness replays each through its nodes' own native ops
// and requires the composite native op's bits (the native op is the
// baseline): a graph proves itself faithful before it is registered.
const std::vector<const RowGraph*>& declaredRowGraphs();

// The scratch ordinal each node of `graph` writes, in declared order: a
// reshape of an earlier node aliases that node's ordinal, a node writing a real
// output holds none (-1), every other node takes the next ordinal. The one rule
// describeRowGraph assigns scratch by, and the one the reference harness reads
// a lane's per-node scratch through. `scratchCount` is the ordinals assigned.
std::vector<int> rowGraphScratchOrdinals(const RowGraph& graph, int& scratchCount);

// ADR-0184 D2: the scratch ordinal of each multi-result node's result k >= 1
// ([node][k - 1]; -1 for a result written to a real output), numbered from
// `scratchCount` on, which it advances. Called after rowGraphScratchOrdinals,
// so every result-0 ordinal keeps the number it has without multi-result
// nodes -- the numbering of every graph declared before D2, bit for bit
// (KernelSpecConsistency.cpp's ROW_GRAPH_ORDINAL_NUMBERING pins it). Empty
// inner vectors for every single-result node.
std::vector<std::vector<int>> rowGraphMoreResultScratchOrdinals(const RowGraph& graph, int& scratchCount);

// The real inputs a call of `graph`'s own op converts before its body runs: the op's VALUE inputs
// (OpDescriptor::isValueInput -- DeclarableOp::execute casts each to OpDescriptor::valueInputComputeType, output 0's
// type or a staged float output's T) whose wired type is not that type. One entry per real input; all false for an
// op that declares no VALUE input.
std::vector<bool> rowGraphConvertedInputs(const RowGraph& graph, const SlotDescriptor& call,
                                          const std::vector<DataType>& inputTypes, DataType outputType);

// `graph` as that call runs it: each converted input (`converted`, from rowGraphConvertedInputs) is read through a
// leading "cast" node to `type`, and every operand that named the input names that node. An arg-guarded operand is
// resolved against `call`'s arguments first, so a guard that chooses between a converted and an unconverted input needs no mixed
// form. Node positions -- NODE operands, their guards' alternatives, results and SHAPE bindings -- move by the number
// of cast nodes; a SHAPE binding over a real input still names the input (a cast keeps the shape). The graph itself
// when no input is converted. Every consumer of one call -- describeRowGraph, the reference harness's native replay
// and its per-node scratch comparison -- walks this graph, so they agree on node positions and scratch ordinals.
RowGraph rowGraphWithInputCasts(const RowGraph& graph, const SlotDescriptor& call, const std::vector<bool>& converted,
                                DataType type);

// `graph` with every ArgBinding::Kind::DTYPE binding replaced by the literal it names in this call: the type (or the
// DOUBLE_OR_FLOAT32 accumulator of the types) of the real inputs `inputTypes` and real outputs `outputTypes` the call
// wires, as a DataType ordinal or, for a binding with a codec, that type's code. Returns true, with the result in
// `bound`, when the graph holds any DTYPE binding; false, with `bound` untouched, when it holds none -- the caller
// then lowers `graph` itself, as it does when no input is converted. A binding that names an operand the call does
// not wire, or one of unknown type, stays DTYPE: the walk (RowGraphWalk.h) declines the call on it. Node positions and
// SHAPE bindings are untouched, so this composes with rowGraphWithInputCasts in either order.
bool rowGraphBindOperandTypes(const RowGraph& graph, const std::vector<DataType>& inputTypes,
                              const std::vector<DataType>& outputTypes, RowGraph& bound);

// A typeMaximum binding (ArgBinding::typeMaximumOfOutput) for a call of these operand types: "" with `bound` set to the
// literal rowGraphBindOperandTypes binds it to (qmax in the accumulator, negated when the binding negates), otherwise
// why it has none -- the call does not wire a named operand, or wires one of unknown type, or native's own
// symmetricGridBound reason (no symmetric grid; qmax not exact in the accumulator). A graph's operandExtent rule
// returns this reason, so the call declines with native's words before any walk reaches the unbound binding.
std::string rowGraphTypeMaximumDefect(const ArgBinding& binding, const std::vector<DataType>& inputTypes,
                                      const std::vector<DataType>& outputTypes, double& bound);

// All the steps: the graph one call of `graph`'s op runs, given the call's own input and output-0 types -- its DTYPE
// bindings bound (the call's other outputs, which the caller does not pass, leave a binding naming one unbound), then
// the casts of the converted inputs, which read them in the type rowGraphConvertedInputs converts them to.
// RowGraph::operandExtent evaluated against `call`'s real operand shapes, dtypes and integer arguments: "" when the
// graph has no rule or the call satisfies it, else the rule's reason. A call the rule declines never runs the graph:
// describeRowGraph routes it to native, and the reference harness's REFERENCE_GRAPH probe reports it OUT_OF_DOMAIN
// rather than holding the graph to native where the graph never runs.
std::string rowGraphOperandRejection(const RowGraph& graph, const SlotDescriptor& call);

RowGraph rowGraphForCall(const RowGraph& graph, const SlotDescriptor& call, const std::vector<DataType>& inputTypes,
                         DataType outputType);
// Zero-copy variant: returns `graph` directly when no DTYPE binding or type cast rewrites it,
// otherwise populates `ownedStorage` and returns a reference to it.
const RowGraph& rowGraphForCallRef(const RowGraph& graph, const SlotDescriptor& call,
                                   const std::vector<DataType>& inputTypes, DataType outputType,
                                   RowGraph& ownedStorage);

// The ONE generic materializer: lowers any RowGraph onto RowDispatch::
// matmulParts (a GEMM node, a REDUCE-identical node, or any other
// registered row run as its own staged row-call part -- RowDispatchSelect.
// cpp's classifyRowGraphNode reads each row's own declared KernelSpec
// properties, never its name) and RowDispatch::matmulCombines (the one
// dense copy a reshape/alias node whose source is a real input, or whose
// destination is a real output, still needs -- stagedRealInputCopy). Any
// node may write a row's real output directly; no node exists only to
// relay a scratch value across that boundary (ADR-0156 v3). Declared here,
// DEFINED in RowDispatchSelect.cpp: it runs the graph once through
// walkRowGraph (RowGraphWalk.h) with RowGraphLoweringPolicy, then
// materializes each node via stagedGemmPartFromCall/rebaseStagedGemmPart,
// stagedReducePart/rebaseStagedReducePart, stagedRowCallPart or
// stagedRealInputCopy, decline/bindTypes/outputTypeOf -- every one of
// which is internal-linkage to that translation unit already. The composite
// call's arguments and operands are d.slot's.
void describeRowGraph(RowDispatch& d, const KernelSpec* row, const RowGraph& graph);

// Every RowGraph `row` declares, in selection order: `row.composite` first
// (when non-null), then each of `row.compositeAlternatives` in declared
// order -- the EXACT order and set RowDispatchSelect.cpp's
// selectCompositeGraph tries. Shared by KernelSpecConsistency.cpp's
// crossCheckRowGraphs and the reference harness's REFERENCE_GRAPH probe so
// both dynamic checks enumerate a row's graphs identically, never a
// hand-rolled `{composite, alternatives...}` loop kept in sync by hand in
// two places.
std::vector<const RowGraph*> rowGraphCandidates(const KernelSpec& row);

// `row`'s own sample input shapes to materialize `graph` at: `graph`'s own
// sampleInputShapes when it set any (every compositeAlternatives entry
// must), else `row.sampleInputShapes` (the primary `composite`, which
// shares the row's own declared sample by construction).
const std::vector<std::vector<int64_t>>& rowGraphSampleShapes(const KernelSpec& row, const RowGraph& graph);

// `row` with sampleInputShapes replaced by rowGraphSampleShapes(row, graph):
// lets the existing row-keyed sample builders (describeRowSample,
// reference::buildReferenceSampleInstance) materialize `graph` at ITS OWN
// sample geometry, without a second, graph-keyed sample builder. KernelSpec
// is routinely copied this way already (RowDispatchSelect.cpp's
// `KernelSpec resolved = *row` pattern); every other field, including
// `composite`/`compositeAlternatives` themselves, passes through unchanged,
// except the iArgDefaults `graph.sampleIArgs` sets (RowGraph::sampleIArgs).
KernelSpec rowGraphSampleRow(const KernelSpec& row, const RowGraph& graph);

// The stable census selector of `graph` (ADR-0141, 2026-11-27): "graph" followed by the graph's DECLARED sample, spelled
// in [A-Za-z0-9_] so it stands in a census row token "<row>@<selector>":
//   _s<d0>x<d1>...      per RowGraph::sampleInputShapes entry, in operand order (a rank-0 shape is "_s")
//   _n                  RowGraph::sampleWithoutTArgs
//   _t<number>          per RowGraph::sampleTArgs entry, in order
//   _z                  RowGraph::sampleWithoutIArgs
//   _i<ordinal>v<int>   per RowGraph::sampleIArgs pair, in declared order
//   _b<0|1>...          RowGraph::sampleBArgs, one digit per flag in order, when the graph declares any
//   _l<operand>v<int>x<int>...  per RowGraph::sampleLiteralIntInputs entry, in declared order
// An integer is its decimal digits with a leading '-' spelled 'm'. A number is the shortest decimal that reads back as
// the same double, with '-' spelled 'm', the decimal point 'p' and an exponent's '+' dropped (nan, inf and minf for
// the non-finite). A primary composite that declares no sample of its own is "graph": it runs at its row's sample.
// The token is a function of the graph's declaration alone, so reordering a row's candidates cannot relabel a cell,
// and a changed declared sample -- a changed call -- is a new token. The census refuses two graphs of one row that
// spell one selector (KernelLaneCoverage.cpp's rowGraphAlternativesOf); it never relabels them.
std::string rowGraphSelector(const RowGraph& graph);

// Which of `row`'s declared graphs (rowGraphCandidates order) RowDispatchSelect.
// cpp's selectCompositeGraph would pick for `sample`: the first candidate whose
// own dispatchRowGraph(sample, row, candidate) (RowGraphDispatch.h) does not
// decline, or nullptr when every one declines (selectCompositeGraph's own NATIVE
// fallback). This reproduces that function's exact precedence through the
// already-declared dispatchRowGraph primitive -- not a parallel copy of its
// decision logic kept in sync by hand -- because selectCompositeGraph's own
// algorithm IS "try composite, then each alternative in order, first
// non-declining wins", and dispatchRowGraph already runs any one candidate
// standalone. Callers needing the resulting RowDispatch call dispatchRowGraph
// themselves on the returned graph; this only answers "which graph". A row with a call-built graph
// (callBuiltRowGraph) answers with that graph when every declared one declines.
const RowGraph* selectedRowGraphFor(const KernelSpec& row, const SlotDescriptor& sample);

// The graph of a call no declared graph states. A row whose native op branches on more arguments than a declared list
// can enumerate (lstmLayer_bp: five integer arguments, eight flags, up to seven floating ones) states one builder
// beside its declared sample graphs: the graph of `call`, built from the call's own arguments the first time dispatch
// sees them and kept for the process, one per distinct argument set. Null for a row with no builder, and -- with
// native's own reason in `why` -- for a call native refuses. selectCompositeGraph and selectedRowGraphFor try it after
// the row's declared graphs; the census and the catalog checks read the declared graphs only (rowGraphCandidates).
const RowGraph* callBuiltRowGraph(const KernelSpec& row, const SlotDescriptor& call, std::string* why = nullptr);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_KERNELSPEC_ROW_GRAPH_H
