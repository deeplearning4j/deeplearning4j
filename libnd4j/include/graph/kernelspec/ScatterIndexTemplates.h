/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_SCATTERINDEXTEMPLATES_H
#define LIBND4J_KERNELSPEC_SCATTERINDEXTEMPLATES_H
#include <array/DataTypeUtils.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/ExprGraphLane.h>
#include <graph/kernelspec/IndexMovement.h>
#include <graph/kernelspec/OnlineSoftmaxTemplates.h>
#include <graph/kernelspec/RowSoftmaxTemplates.h>
#include <graph/kernelspec/RuntimeShapeTable.h>
#include <graph/kernelspec/ScatterUpdateTemplates.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

// The index-tensor SCATTER family (IndexMovement.h): scatter_add/sub/mul/div/
// max/min/upd, scatter_nd, scatter_nd_add/sub/update and get_rows_bp, as one
// central owner-computes program (helpers/cpu/scatter.cpp scatter_ and
// scatterND_, helpers/cuda/scatter.cu).
//
// Native resolves every index row once, groups the valid rows by target with
// ascending row id inside a group, and lets one work item own each output
// element:
//   ADD/SUB  acc = +0 in AccT; acc = acc (+|-) (AccT)y[u] per valid row u in
//            ascending order; z = (Y)((AccT)z + acc), rounded once. The
//            single-axis family applies a target named once directly
//            (z (+|-)= y); the ND family always folds.
//   other    z op= y per valid row in ascending order, rounded to storage per
//            row; REPLACE leaves the last row's update.
// A target no valid row names keeps its base. A row with any coordinate
// outside the output is skipped. Updates are converted to the output's storage
// first (static_cast).
//
// Output position P owns its element: it reads its base (data[P], or +0 when
// the row builds a fresh output), then a LOOP over the index rows TAKEs each
// row's coordinates, compares them with P's own target digits and TAKEs the
// row's update at u * sliceLen + (P mod sliceLen). Every store is P's own:
// no table, no sort, no data-dependent write. An out-of-range coordinate never
// equals one of P's digits, so the skip needs no separate predicate. LOOP is a
// streamed primitive, so a whole-space lane declines the family.

namespace sd {
namespace kernelspec {

// The operands the program addresses, by kernel position.
struct ScatterIndexOperands {
  std::vector<LongType> dataShape, indicesShape, updatesShape, outputShape;
  DataType dataType = DataType::UNKNOWN;
  DataType indicesType = DataType::UNKNOWN;
  DataType updatesType = DataType::UNKNOWN;
  DataType outputType = DataType::UNKNOWN;
  // Row-shaped segment programs (IndexMovement::segmentRows): the gradient and
  // forward operands, the second output (a GRADIENT's copy of the ids; absent:
  // UNKNOWN), how many outputs the slot binds, and the slot's iArgs.
  std::vector<LongType> gradientShape, forwardShape, idsCopyShape;
  DataType gradientType = DataType::UNKNOWN;
  DataType forwardType = DataType::UNKNOWN;
  DataType idsCopyType = DataType::UNKNOWN;
  int outputs = 1;
  std::vector<LongType> iArgs;
  // ADR-0194: the dispatch's SHAPE_TABLE runtime operand -- its kernel input,
  // element type and layout -- or shapeTable = -1 when it carries none. A
  // row-shaped segment program then reads its extents and its segment count
  // from it instead of holding them.
  int shapeTable = -1;
  DataType shapeTableType = DataType::UNKNOWN;
  RuntimeShapeTableLayout shapeTableLayout;
  // The dispatch's kernel status record producer code (RowDispatch::kernelStatusCode: KERNEL_STATUS_SCATTER_INDEX /
  // _SCATTER_ND_INDEX, KERNEL_STATUS_SEGMENT_IDS_ORDER / _RANGE), 0 when it records nothing. describeScatterIndex
  // sets it for a scatter that checks its indices, and for a segment reduction that validates its ids, on a lane
  // binding device memory.
  int32_t statusCode = 0;
  // The output axis a single-axis scatter's ids address, in [0, rank): the row's own (0 for scatter_add and its
  // siblings), or the call's for a row that names its axis per call (gather_bp: its axis tensor, else iArg 0).
  // dispatchScatterIndexProgram resolves it; a tuple scatter and a segment program do not read it.
  int axis = 0;
};

// Output elements times index rows above this are not run owner-computes:
// every output element reads every index row.
constexpr LongType kScatterIndexOwnerWork = LongType{1} << 28;
// A small constant number of scatter index rows keeps owner-computes strictly
// linear in the output pass (e.g. wide-index scatter_nd over >2^31 elements
// with a handful of updated rows) rather than quadratic in rows * outputs.
constexpr LongType kScatterIndexLinearRows = 8;

// The stage parts of a SCATTER_INDEX plan (IndexedWriteStageHooks.cpp
// familyStages): the value stage writes z; a row-shaped GRADIENT's second
// stage copies the ids into its second output.
constexpr int kScatterIndexValuePart = -1;
constexpr int kScatterIndexIdsCopyPart = 1;

struct ScatterIndexProgram {
  std::string reason;
  // Kernel inputs: the base (-1 when the row builds a fresh output), the
  // indices and the updates; kernel output 0 is z.
  int data = -1, indices = -1, updates = -1, output = 0;
  IndexMonoid monoid = IndexMonoid::REPLACE;
  int64_t opCode = 6;
  bool singleAxis = true;
  DataType storage = DataType::UNKNOWN;
  DataType compute = DataType::UNKNOWN;
  DataType indexStorage = DataType::UNKNOWN;
  DataType updatesStorage = DataType::UNKNOWN;
  DataType updatesCompute = DataType::UNKNOWN;
  // Positions, coordinates and row counters, exact for any index storage.
  DataType index = DataType::INT64;
  std::vector<LongType> shape;
  // Index rows, coordinates per row, and elements per addressed slice.
  LongType rows = 0, depth = 1, sliceLen = 0;
  // (u) -> [u * depth + k for k < depth]: row u's coordinate positions.
  ExprGraph coordinates;
  // (P, u, c_0 .. c_{depth-1}) -> [u * sliceLen + P mod sliceLen, whether
  // (c) is P's target]. A single-axis scatter past axis 0 reads row u's
  // update in P's own leading block: (block * rows + u) * sliceLen + P mod
  // sliceLen, block being P / (slices * sliceLen).
  ExprGraph hit;
  // (current, update) -> the monoid's result, in `compute`.
  ExprGraph fold;
  // (base, acc) -> base + acc, in `compute` (ADD/SUB).
  ExprGraph combine;
  // (flag) -> flag != 0 (ADD/SUB's row counters; a segment's row count).
  ExprGraph isSet;
  // Segment rows (IndexMovement::segment): the reduction and whether the ids
  // are sorted. `compute` is then the reduction's accumulator, `fold` its
  // combine (acc, row value) and `updates` the data rows.
  SegmentReduction segment = SegmentReduction::NONE;
  bool sortedSegments = false;
  // (count) -> count + 1, in `index`: the rows a position has folded (MAX,
  // MIN, MEAN and SQRT_N count them).
  ExprGraph increment;
  // (acc, count) -> acc / count (MEAN) or acc / sqrt(count) (SQRT_N), in
  // `compute`.
  ExprGraph finish;
  // (zero) -> the value of a segment no row names, in `compute`.
  ExprGraph empty;

  // Row-shaped segment programs (IndexMovement::segmentRows, segmentRowProgramOf):
  // z is shaped like the data rows (`updates`); `rows` counts the ids,
  // `sliceLen` a row's elements and `classes` the segments an id may name --
  // a row whose id lies outside [0, classes) reads nothing and stores 0.
  SegmentRowForm rowForm = SegmentRowForm::NONE;
  int gradient = -1, forward = -1;
  DataType gradientStorage = DataType::UNKNOWN, forwardStorage = DataType::UNKNOWN;
  LongType classes = 0;
  // A GRADIENT's second output, the ids copied in its storage, and its shape.
  DataType idsCopyStorage = DataType::UNKNOWN;
  std::vector<LongType> idsCopyShape;
  // (P) -> P / sliceLen: the data row of position P, in `index`.
  ExprGraph rowOf;
  // (P, id) -> [id * sliceLen + P mod sliceLen where id names a segment, else
  // 0; whether it does], in `index`: the segment gradient's element of P.
  ExprGraph own;
  // (P, u, id_u, id) -> [u * sliceLen + P mod sliceLen, id_u == id], in
  // `index`: row u's element in P's column, and whether u is in P's segment.
  ExprGraph member;
  // Per-form graphs in `compute` (segmentRowUse lists each with its arity):
  //   tie     (x, fwd) -> x is its segment's extremum (MAX / MIN)
  //   isZero  (v) -> v == 0 (PROD)
  //   seed    (zero) -> -inf (SOFTMAX's max fold)
  //   term    (acc, a, b) -> SOFTMAX acc + exponential(a, max b);
  //                          SOFTMAX_GRADIENT acc + a * b
  //   finish  MEAN / SQRT_N (go, count); PROD (go, fwd, x, zeros);
  //           SOFTMAX (x, max, sum); SOFTMAX_GRADIENT (out, grad, dot)
  // `fold` is MAX / MIN's segment fold, PROD's nonzero product or SOFTMAX's
  // max fold; `increment` / `isSet` count rows as the reductions do.
  ExprGraph tie, isZero, seed, term;
  // MAX / MIN's gradient follows the forward's FIRST NaN (ADR-0182): the member loop also carries the first NaN row `u`
  // of the segment's column (`rows` = none), and the gradient goes to the NaN element whose own row is that row.
  //   nanOf       (v) -> v is NaN, in `compute`
  //   unsetOf     (first) -> no NaN row recorded yet (first == rows), in `index`
  //   selectedOf  (ownRow, first) -> ownRow == first || first == rows, in `index`
  ExprGraph nanOf, unsetOf, selectedOf;
  int finishInputs = 0;
  // ADR-0194: the extents read at run time. With `runtimeExtents` the program
  // reads the SHAPE_TABLE at kernel input `shapeTable` (elements of
  // `tableType`): `rowsWord` is z's extent 0 (the ids' count, which every form
  // requires equal), `sliceWords` z's later extents (their product is a row's
  // elements, S) and `classesWord` the segment count C (segment_softmax's K
  // argument; a GRADIENT's gradient extent 0). The graphs above then take
  // those values as inputs where they would hold literals:
  //   rowOf       (P, S) -> P / S
  //   own         (P, id, S, C)
  //   member      (P, u, id_u, id, S)
  //   unsetOf     (first, R)
  //   selectedOf  (ownRow, first, R)
  // and every LOOP runs R rounds (Emitter::loopRuntime). `rows`, `sliceLen`
  // and `classes` keep this plan's values: admission (kScatterIndexOwnerWork)
  // and the program variant that reads nothing (rowValuesRead) read them; the
  // program text does not.
  bool runtimeExtents = false;
  int shapeTable = -1;
  DataType tableType = DataType::UNKNOWN;
  int32_t rowsWord = -1, classesWord = -1;
  std::vector<int32_t> sliceWords;
  // (e_1 .. e_{r-1}) -> their product, in `index`: S for a z of rank 3 or more
  // (rank 2 reads its one word; rank 1 holds S = 1).
  ExprGraph sliceOf;
  // The kernel status record (execution/KernelStatusRecord.h) of a scatter that checks its indices on a lane binding
  // device memory: statusCode is its producer code (0: the program records nothing) and
  //   refusal (c_0 .. c_{depth-1}) -> [the first coordinate outside its output dimension, that dimension's extent,
  //            whether any coordinate is outside], in `index`
  // the record's position, limit and refuse for one index row -- the index native's checkIndices names. The row LOOP
  // carries the first refusing row (ascending) and each position claims the record with it once the LOOP ends; the
  // row's update is skipped as without the check.
  // A segment reduction (segmentIndexProgramOf) records its ids the same way, with the rule native's segment check
  // states (helpers/segment_semantics.h rangeIdViolation / sortedIdViolation / idBefore):
  //   refusal (id)               -> [id, the class count, id outside [0, classes)]                unsorted_segment_*
  //   refusal (id, id before, u) -> [id, the id before it (id itself at row 0), id < 0 or below]  segment_*
  // where the LOOP carries the id of the row before (0 ahead of row 0, so `below` is `negative` there).
  int32_t statusCode = 0;
  ExprGraph refusal;

  bool supported() const { return reason.empty(); }
  bool recordsRefusal() const { return statusCode != 0; }
  bool rowShaped() const { return rowForm != SegmentRowForm::NONE; }
  // Whether the value stage reads any operand: an empty output, or a gradient
  // with no segment to read, stores zeros only.
  bool rowValuesRead() const { return rows > 0 && sliceLen > 0 && classes > 0; }
  bool copiesIds() const { return idsCopyStorage != DataType::UNKNOWN; }
  // Whether the value stage LOOPs over the rows of its segment.
  bool rowLoops() const {
    return rowForm != SegmentRowForm::GRADIENT || segment != SegmentReduction::SUM;
  }
  // Whether a row count (or PROD's zero count) crosses from `index` into `compute`.
  bool rowCountsInCompute() const {
    return rowForm == SegmentRowForm::GRADIENT &&
           (segment == SegmentReduction::MEAN || segment == SegmentReduction::SQRT_N ||
            segment == SegmentReduction::PROD);
  }

  // The kernel inputs, and their storages, the value stage reads.
  std::vector<std::pair<int, DataType>> rowReads() const {
    std::vector<std::pair<int, DataType>> reads;
    switch (rowForm) {
      case SegmentRowForm::GRADIENT:
        reads.emplace_back(gradient, gradientStorage);
        if (segment == SegmentReduction::MAX || segment == SegmentReduction::MIN || segment == SegmentReduction::PROD)
          reads.emplace_back(updates, updatesStorage);
        break;
      case SegmentRowForm::SOFTMAX: reads.emplace_back(updates, updatesStorage); break;
      case SegmentRowForm::SOFTMAX_GRADIENT:
        reads.emplace_back(gradient, gradientStorage);
        reads.emplace_back(forward, forwardStorage);
        break;
      case SegmentRowForm::NONE: break;
    }
    return reads;
  }

  ProgramStageUse segmentRowUse() const {
    ProgramStageUse u;
    u.region(index, storage);
    u.region(compute, storage);
    if (!rowValuesRead()) return u;
    u.region(index, indexStorage);
    u.take(indexStorage);
    for (const auto& read : rowReads()) {
      u.region(compute, read.second);
      u.take(read.second);
    }
    // ADR-0194: the extents are words TAKEn from the shape table and
    // converted into `index`, then graph inputs.
    if (runtimeExtents) {
      u.region(index, tableType);
      u.take(tableType);
      if (sliceWords.size() > 1)
        u.graph("segment row slice", sliceOf, static_cast<int>(sliceWords.size()), false, index, storage);
    }
    const int extents = runtimeExtents ? 1 : 0;
    u.graph("segment row", rowOf, 1 + extents, false, index, storage);
    u.graph("segment row own element", own, 2 + 2 * extents, false, index, storage);
    if (rowLoops()) {
      u.graph("scatter index coordinates", coordinates, 1, false, index, storage);
      u.graph("segment row member", member, 4 + extents, false, index, storage);
    }
    const bool extremum = rowForm == SegmentRowForm::GRADIENT &&
                          (segment == SegmentReduction::MAX || segment == SegmentReduction::MIN);
    const bool product = rowForm == SegmentRowForm::GRADIENT && segment == SegmentReduction::PROD;
    if (extremum || product || rowForm == SegmentRowForm::SOFTMAX)
      u.graph("segment row fold", fold, 2, false, compute, storage);
    // MEAN / SQRT_N count the segment's rows, PROD its zeros, MAX / MIN the
    // rows folded so far (the fold seeds from the first).
    if (rowForm == SegmentRowForm::GRADIENT && rowLoops())
      u.graph("segment row count", increment, 1, false, index, storage);
    if (extremum) u.graph("segment row flag", isSet, 1, true, index, storage);
    if (extremum) u.graph("segment row extremum tie", tie, 2, true, compute, storage);
    if (extremum) u.graph("segment row nan", nanOf, 1, true, compute, storage);
    if (extremum) u.graph("segment row first nan unset", unsetOf, 1 + extents, true, index, storage);
    if (extremum) u.graph("segment row first nan selected", selectedOf, 2 + extents, true, index, storage);
    if (product) u.graph("segment row zero", isZero, 1, true, compute, storage);
    if (rowForm == SegmentRowForm::SOFTMAX) u.graph("segment row softmax seed", seed, 1, false, compute, storage);
    if (rowForm == SegmentRowForm::SOFTMAX || rowForm == SegmentRowForm::SOFTMAX_GRADIENT)
      u.graph("segment row term", term, 3, false, compute, storage);
    if (finishInputs > 0) u.graph("segment row finish", finish, finishInputs, false, compute, storage);
    return u;
  }

  // The ids-copy stage: TAKE each id and convert it to the second output's storage.
  ProgramStageUse idsCopyUse() const {
    ProgramStageUse u;
    u.region(index, idsCopyStorage);
    u.region(index, indexStorage);
    u.take(indexStorage);
    return u;
  }
  bool accumulates() const { return monoid == IndexMonoid::ADD || monoid == IndexMonoid::SUB; }
  bool converts() const { return updatesStorage != storage; }
  // The segment reduction into [segments] rows (a row-shaped program also
  // names `segment` -- the reduction a GRADIENT differentiates -- but is not one).
  bool segmented() const { return segment != SegmentReduction::NONE && rowForm == SegmentRowForm::NONE; }
  bool finishes() const { return segment == SegmentReduction::MEAN || segment == SegmentReduction::SQRT_N; }
  bool seedsFromFirstRow() const { return segment == SegmentReduction::MAX || segment == SegmentReduction::MIN; }
  bool countsRows() const { return seedsFromFirstRow() || finishes(); }

  ProgramStageUse segmentUse() const {
    ProgramStageUse u;
    u.region(index, storage);
    u.region(compute, storage);
    if (rows == 0 || countsRows()) u.graph("segment empty value", empty, 1, false, compute, storage);
    if (rows == 0) return u;
    u.region(index, indexStorage);
    u.take(indexStorage);
    u.region(compute, updatesStorage);
    u.take(updatesStorage);
    u.graph("scatter index coordinates", coordinates, 1, false, index, storage);
    u.graph("scatter index hit", hit, 3, false, index, storage);
    if (recordsRefusal()) u.graph("segment ids refusal", refusal, sortedSegments ? 3 : 1, false, index, storage);
    u.graph("segment fold", fold, 2, false, compute, storage);
    if (countsRows()) u.graph("segment row count", increment, 1, false, index, storage);
    // The counted reductions' row counter, and the flag of the refusal a recording program carries.
    if (countsRows() || recordsRefusal()) u.graph("segment row flag", isSet, 1, true, index, storage);
    if (finishes()) u.graph("segment finish", finish, 2, false, compute, storage);
    return u;
  }

  ProgramStageUse use() const {
    if (rowShaped()) return segmentRowUse();
    if (segmented()) return segmentUse();
    ProgramStageUse u;
    u.region(index, storage);
    if (data >= 0) u.take(storage);
    else u.region(compute, storage);
    if (rows == 0) return u;
    u.region(index, indexStorage);
    u.take(indexStorage);
    u.region(index, updatesStorage);
    u.take(updatesStorage);
    if (converts()) u.region(updatesCompute, updatesStorage);
    u.graph("scatter index coordinates", coordinates, 1, false, index, storage);
    u.graph("scatter index hit", hit, static_cast<int>(2 + depth), false, index, storage);
    if (recordsRefusal()) u.graph("scatter index refusal", refusal, static_cast<int>(depth), false, index, storage);
    if (opCode != 6) u.graph("scatter index fold", fold, 2, false, compute, storage);
    if (accumulates()) u.graph("scatter index combine", combine, 2, false, compute, storage);
    // ADD / SUB's row counters and the carried refusal's flag.
    if (accumulates() || recordsRefusal()) u.graph("scatter index row flag", isSet, 1, true, index, storage);
    return u;
  }
};

namespace scatter_index_templates {

inline LongType elementsOf(const std::vector<LongType>& shape) {
  LongType n = 1;
  for (LongType extent : shape) n *= extent;
  return n;
}

inline bool numeric(DataType type) {
  return type != DataType::BOOL && (DataTypeUtils::isR(type) || DataTypeUtils::isZ(type));
}

// The storages native's segment kernels instantiate (helpers/{cpu,cuda}/
// segment*: SD_NUMERIC_TYPES, the types segment_semantics.h's AccArith and
// AccOrd name).
inline bool segmentNative(DataType type) {
  switch (type) {
    case DataType::HALF:
    case DataType::BFLOAT16:
    case DataType::FLOAT32:
    case DataType::DOUBLE:
    case DataType::INT8:
    case DataType::INT16:
    case DataType::INT32:
    case DataType::INT64:
    case DataType::UINT8:
    case DataType::UINT16:
    case DataType::UINT32:
    case DataType::UINT64:
      return true;
    default:
      return false;
  }
}

// segment_semantics.h's AccOf<X, Z> as the type the program folds in;
// UNKNOWN outside native's segment kernels.
//   MEAN, SQRT_N  AccFloat: DOUBLE when X or Z is DOUBLE or X is an integer,
//                 FLOAT32 otherwise (Z is floating).
//   SUM, PROD     AccArith: FLOAT32 for HALF / BFLOAT16 / FLOAT32, DOUBLE for
//                 DOUBLE; integers modulo 2^32 / 2^64.
//   MAX, MIN      AccOrd: the same floats; integers in an order-preserving
//                 type that holds every value.
// For the integers both are integral promotion (scatterUpdateComputeType:
// narrow integers in INT32, 32- and 64-bit ones in themselves). A sum or
// product wraps to the low bits AccArith's unsigned accumulator holds and the
// store keeps exactly those bits; INT32 orders UINT8 / UINT16 as UINT32 does.
inline DataType segmentAccumulatorType(SegmentReduction r, DataType x, DataType z) {
  if (!segmentNative(x) || !segmentNative(z)) return DataType::UNKNOWN;
  if (r == SegmentReduction::MEAN || r == SegmentReduction::SQRT_N) {
    if (!DataTypeUtils::isR(z)) return DataType::UNKNOWN;
    return x == DataType::DOUBLE || z == DataType::DOUBLE || !DataTypeUtils::isR(x) ? DataType::DOUBLE
                                                                                   : DataType::FLOAT32;
  }
  return scatterUpdateComputeType(z);
}

// The largest finite value of a native floating segment storage
// (DataTypeUtils::max<Z>, which segment_semantics.h's lowestOf / highestOf
// read), exact as a double.
inline double segmentFloatMax(DataType z) {
  switch (z) {
    case DataType::HALF: return static_cast<double>(static_cast<float>(DataTypeUtils::max<float16>()));
    case DataType::BFLOAT16: return static_cast<double>(static_cast<float>(DataTypeUtils::max<bfloat16>()));
    case DataType::FLOAT32: return static_cast<double>(DataTypeUtils::max<float>());
    default: return DataTypeUtils::max<double>();
  }
}

// The value of a segment no row names (segment_semantics.h emptySorted /
// emptyUnsorted) as a literal of `g`, exact in the accumulator: 1 for PROD;
// for an unsorted MAX / MIN numeric_limits<Z>::lowest() / max() (-max / max
// for a float, min / max for an integer); 0 otherwise. A 64-bit integer
// extreme is not a double: it is the infinity an integral lane materializes as
// the type's min / max (ReduceContract.h integralConstantBits), and the
// accumulator is then Z itself.
inline Expr segmentEmptyLiteral(ExprGraph& g, SegmentReduction r, bool sorted, DataType z) {
  if (r == SegmentReduction::PROD) return g.c(1.0);
  if (sorted || (r != SegmentReduction::MAX && r != SegmentReduction::MIN)) return g.c(0.0);
  const bool highest = r == SegmentReduction::MIN;
  if (DataTypeUtils::isR(z)) {
    const double extreme = segmentFloatMax(z);
    return g.c(highest ? extreme : -extreme);
  }
  const ElementTypeInfo& info = elementTypeInfo(z);
  const int bits = info.valueBits;
  if (bits >= 64) return g.c(highest ? std::numeric_limits<double>::infinity()
                                     : (info.isUnsignedInteger() ? 0.0 : -std::numeric_limits<double>::infinity()));
  if (info.isUnsignedInteger()) return g.c(highest ? std::ldexp(1.0, bits) - 1.0 : 0.0);
  return g.c(highest ? std::ldexp(1.0, bits - 1) - 1.0 : -std::ldexp(1.0, bits - 1));
}

}  // namespace scatter_index_templates

// The segment form of the program (IndexMovement::segment, ADR-0132): output
// position P = (s, e) folds, in ascending row order, the data rows r whose id
// is s -- data[r * sliceLen + e] widened to the accumulator -- with the
// reduction's combine, then stores
//   SUM, PROD     the fold from 0 / 1 (also a segment no row names);
//   MAX, MIN      the fold seeded by the first such row, or the empty value;
//   MEAN, SQRT_N  the sum divided by count / sqrt(count), or 0;
// narrowed to z's storage. Host-current ids are validated before the program
// runs (IndexCheckGuard's segment rule). Ids the host could not read reach the
// program on a lane binding device memory: a row whose id names no segment of
// z is dropped by the hit test, and the program records the first row
// breaking native's rule (o.statusCode, the refusal graph below).
inline ScatterIndexProgram segmentIndexProgramOf(const IndexMovement& m, const ScatterIndexOperands& o) {
  using scatter_index_templates::elementsOf;
  ScatterIndexProgram p;
  auto reject = [&](const std::string& why) {
    p.reason = why;
    return p;
  };
  const std::string op = std::string(m.sortedSegments ? "segment_" : "unsorted_segment_") +
                         segmentReductionName(m.segment);
  if (m.direction != IndexDirection::SCATTER || m.tadIArgs || m.indexDepth != 0 || m.axis != 0 ||
      m.dataOperand >= 0 || m.zeroFillOutOfRange || m.stackedDataInputs || m.clampOutOfRange)
    return reject(op + ": a segment row scatters along axis 0 into a fresh output");
  p.segment = m.segment;
  p.sortedSegments = m.sortedSegments;
  p.monoid = m.monoid;
  p.singleAxis = true;
  p.indices = m.indexOperand;
  p.updates = m.updatesOperand;
  if (p.indices < 0 || p.updates < 0) return reject(op + ": the segment row names no ids or data operand");

  p.storage = o.outputType;
  p.indexStorage = o.indicesType;
  p.updatesStorage = o.updatesType;
  p.compute = scatter_index_templates::segmentAccumulatorType(m.segment, o.updatesType, o.outputType);
  if (p.compute == DataType::UNKNOWN)
    return reject(op + " from " + DataTypeUtils::asString(o.updatesType) + " into " +
                  DataTypeUtils::asString(o.outputType) + " is outside native's segment kernels");
  p.updatesCompute = p.compute;
  if (!p.finishes() && o.outputType != o.updatesType)
    return reject(op + ": the output type (" + DataTypeUtils::asString(o.outputType) + ") should be the input type (" +
                  DataTypeUtils::asString(o.updatesType) + ")");
  if (o.indicesType == DataType::BOOL || !DataTypeUtils::isZ(o.indicesType))
    return reject(op + ": segment ids must be integral");

  // The op's own shape preconditions (segment_*.cpp / unsorted_segment_*.cpp).
  if (o.updatesShape.empty()) return reject(op + ": the input should have rank >= 1, but it is a scalar");
  const LongType ids = elementsOf(o.indicesShape);
  const size_t idsRank = o.indicesShape.size();
  if (m.sortedSegments) {
    const bool vector = ids > 0 && (idsRank == 1 || (idsRank == 2 && (o.indicesShape[0] == 1 || o.indicesShape[1] == 1)));
    if (!vector) return reject(op + ": segment indexes array should be a vector");
  } else if (idsRank < 1 || ids < 1) {
    return reject(op + ": segment indexes array should be a non-empty array");
  }
  if (ids != o.updatesShape[0])
    return reject(op + ": segment indexes array length should be equal to the input first dimension, but " +
                  std::to_string(ids) + " != " + std::to_string(o.updatesShape[0]));
  if (o.outputShape.empty() ||
      std::vector<LongType>(o.outputShape.begin() + 1, o.outputShape.end()) !=
          std::vector<LongType>(o.updatesShape.begin() + 1, o.updatesShape.end()))
    return reject(op + ": the output is not [segments] followed by the input's dimensions after the first");
  p.shape = o.outputShape;

  {
    ExprGraph& g = p.empty;
    g.setRoot(g.input(0) * g.c(0.0) +
              scatter_index_templates::segmentEmptyLiteral(g, m.segment, m.sortedSegments, o.outputType));
  }
  const LongType outputs = elementsOf(o.outputShape);
  const LongType segments = o.outputShape[0];
  p.depth = 1;
  p.rows = ids;
  p.sliceLen = segments > 0 ? outputs / segments : 0;
  if (outputs == 0 || p.sliceLen == 0) {
    p.rows = 0;
    return p;
  }
  if (outputs > kScatterIndexOwnerWork / p.rows)
    return reject(op + ": the owner-computes segment reduction reads all " + std::to_string(p.rows) +
                  " rows for each of " + std::to_string(outputs) + " output elements, past its bound of " +
                  std::to_string(kScatterIndexOwnerWork) + " element-rows");

  {
    ExprGraph& g = p.coordinates;
    g.setRoot(g.input(0) + g.c(0.0));
  }
  {
    // (P, u, id_u) -> [u * sliceLen + P mod sliceLen, id_u == P / sliceLen].
    ExprGraph& g = p.hit;
    const Expr position = g.input(0), u = g.input(1);
    const Expr target = indexQuotient(g, position, p.sliceLen);
    const Expr j = indexRemainder(g, position, p.sliceLen);
    g.setRoot((p.sliceLen == 1 ? u : u * exactIndexLiteral(g, p.sliceLen)) + j);
    g.addOutput(eq(g.input(2), target));
  }
  // A segment reduction on a lane binding device memory (o.statusCode): one row's refusal, by native's rule
  // (helpers/segment_semantics.h; helpers/cuda/segment.cu segmentCheckRecordKernel records the same pair). Unsorted
  // ids lie in [0, classes), the classes being the output's first extent; sorted ids are non-negative and never
  // descend, and the record names the id before the offending one (the offending id itself at row 0).
  if (o.statusCode != 0) {
    p.statusCode = o.statusCode;
    ExprGraph& g = p.refusal;
    const Expr id = g.input(0);
    g.setRoot(id + g.c(0.0));
    if (m.sortedSegments) {
      const Expr before = g.input(1), u = g.input(2);
      g.addOutput(select(u > 0.0, before, id));
      g.addOutput(logicalOr(id < 0.0, id < before));
    } else {
      const Expr classes = exactIndexLiteral(g, segments);
      g.addOutput(classes);
      g.addOutput(logicalNot(logicalAnd(id >= 0.0, id < classes)));
    }
  }
  {
    // segment_semantics.h combine(acc, v): NaN-FIRST (ADR-0182). MAX / MIN take v when it orders past acc or is NaN,
    // but only while acc is not itself NaN: the first NaN in row order wins and keeps its bits. The program folds in
    // ascending row order (owner-computes), so the ordered form is exact on every lane.
    ExprGraph& f = p.fold;
    const Expr acc = f.input(0), v = f.input(1);
    const bool floating = DataTypeUtils::isR(p.compute);
    switch (m.segment) {
      case SegmentReduction::SUM:
      case SegmentReduction::MEAN:
      case SegmentReduction::SQRT_N: f.setRoot(acc + v); break;
      case SegmentReduction::PROD: f.setRoot(acc * v); break;
      case SegmentReduction::MAX:
        f.setRoot(select(floating ? logicalAnd(eq(acc, acc), logicalOr(v > acc, ne(v, v))) : v > acc, v, acc));
        break;
      case SegmentReduction::MIN:
        f.setRoot(select(floating ? logicalAnd(eq(acc, acc), logicalOr(v < acc, ne(v, v))) : v < acc, v, acc));
        break;
      default: return reject(op + ": no segment combine");
    }
  }
  if (p.countsRows()) p.increment.setRoot(p.increment.input(0) + p.increment.c(1.0));
  if (p.countsRows() || p.recordsRefusal()) p.isSet.setRoot(truthy(p.isSet.input(0)));
  if (p.finishes()) {
    // segment_semantics.h finalize: acc / (A)count, acc / sqrt((A)count).
    ExprGraph& g = p.finish;
    const Expr count = g.input(1);
    g.setRoot(g.input(0) / (m.segment == SegmentReduction::MEAN ? count : sqrt(count)));
  }
  return p;
}

// The row-shaped form (IndexMovement::segmentRows, ADR-0132): output position
// P = (r, e) reads its own row's id s = ids[r]. A row whose id names a segment
// (s in [0, classes)) computes, in the form's accumulator,
//   GRADIENT          helpers/segment_semantics.h's Grad* of `segment`: SUM the
//                     segments' gradient go[s, e]; MEAN / SQRT_N go / count and
//                     go / sqrt(count) over the segment's rows; MAX / MIN go
//                     where x[r, e] is the segment's extremum (compared
//                     exactly, a NaN equal to a NaN), else 0; PROD GradProd
//                     from the product of the segment's nonzero elements,
//                     rounded to z's storage as native stores its forward, and
//                     their number of zeros;
//   SOFTMAX           RowSoftmaxTemplates.h's softmax of the segment's column;
//   SOFTMAX_GRADIENT  softmaxGradient(out, grad, the segment's sum of
//                     grad * out);
// and stores it rounded to z's storage; every other row stores 0. The data,
// gradient and forward operands are read in z's storage first, as native
// converts them to the output's type (ADR-0132). Every segment fold visits the
// rows in ascending order, as native's do. A GRADIENT's second output is a
// copy of the ids (its own stage, IndexedWriteStageHooks.cpp familyStages).
inline ScatterIndexProgram segmentRowProgramOf(const IndexMovement& m, const ScatterIndexOperands& o) {
  using scatter_index_templates::elementsOf;
  using scatter_index_templates::segmentNative;
  ScatterIndexProgram p;
  auto reject = [&](const std::string& why) {
    p.reason = why;
    return p;
  };
  std::string op;
  switch (m.segmentRows) {
    case SegmentRowForm::GRADIENT:
      op = std::string(m.sortedSegments ? "segment_" : "unsorted_segment_") + segmentReductionName(m.segment) + "_bp";
      break;
    case SegmentRowForm::SOFTMAX: op = "segment_softmax"; break;
    case SegmentRowForm::SOFTMAX_GRADIENT: op = "segment_softmax_bp"; break;
    case SegmentRowForm::NONE: return reject("the row names no row-shaped segment program");
  }
  if (m.direction != IndexDirection::SCATTER || m.tadIArgs || m.indexDepth != 0 || m.axis != 0 ||
      m.dataOperand >= 0 || m.zeroFillOutOfRange || m.stackedDataInputs || m.clampOutOfRange)
    return reject(op + ": a row-shaped segment program reads its segment along axis 0 into a fresh output");
  const bool gradientForm = m.segmentRows == SegmentRowForm::GRADIENT;
  const bool softmaxForm = !gradientForm;
  p.rowForm = m.segmentRows;
  p.segment = gradientForm ? m.segment : SegmentReduction::NONE;
  p.sortedSegments = m.sortedSegments;
  p.monoid = m.monoid;
  p.singleAxis = true;
  p.indices = m.indexOperand;
  p.updates = m.updatesOperand;
  p.gradient = m.gradientOperand;
  p.forward = m.forwardOperand;
  if (p.indices < 0 || p.updates < 0) return reject(op + ": the row names no ids or data operand");
  if (gradientForm && p.segment == SegmentReduction::NONE)
    return reject(op + ": the gradient row differentiates no segment reduction");
  if (m.segmentRows != SegmentRowForm::SOFTMAX && p.gradient < 0)
    return reject(op + ": the row names no gradient operand");
  if (m.segmentRows == SegmentRowForm::SOFTMAX_GRADIENT && p.forward < 0)
    return reject(op + ": the row names no forward output operand");

  p.storage = o.outputType;
  p.indexStorage = o.indicesType;
  p.updatesStorage = o.updatesType;
  p.gradientStorage = o.gradientType;
  p.forwardStorage = o.forwardType;
  if (o.indicesType == DataType::BOOL || !DataTypeUtils::isZ(o.indicesType))
    return reject(op + ": segment ids must be integral");

  // The op's own shape preconditions (segment_*.cpp, unsorted_segment_*.cpp, segment_softmax.cpp), with its messages.
  const LongType ids = elementsOf(o.indicesShape);
  const size_t idsRank = o.indicesShape.size();
  if (gradientForm) {
    if (o.updatesShape.empty()) return reject(op + ": the input should have rank >= 1, but it is a scalar.");
    if (ids != o.updatesShape[0])
      return reject(op + ": segment indexes array length should be equal to the input first dimension, but " +
                    std::to_string(ids) + " != " + std::to_string(o.updatesShape[0]) + ".");
    if (o.gradientShape.size() != o.updatesShape.size())
      return reject(op + ": the gradient should have the rank of the input, but " +
                    std::to_string(o.gradientShape.size()) + " != " + std::to_string(o.updatesShape.size()) + ".");
    for (size_t d = 1; d < o.updatesShape.size(); ++d)
      if (o.gradientShape[d] != o.updatesShape[d])
        return reject(op + ": the gradient and the input should have equal dimensions after the first, but dimension " +
                      std::to_string(d) + " is " + std::to_string(o.gradientShape[d]) + " != " +
                      std::to_string(o.updatesShape[d]) + ".");
  } else {
    if (o.updatesShape.empty()) return reject(op + ": logits must have rank >= 1, got a scalar");
    const bool vector =
        ids > 0 && (idsRank == 1 || (idsRank == 2 && (o.indicesShape[0] == 1 || o.indicesShape[1] == 1)));
    if (!vector) return reject(op + ": segmentIds must be 1D, got rank " + std::to_string(idsRank));
    if (ids != o.updatesShape[0])
      return reject(op + ": segmentIds length (" + std::to_string(ids) + ") must equal logits.shape[0] (" +
                    std::to_string(o.updatesShape[0]) + ")");
    if (o.iArgs.empty()) return reject(op + ": the number of segments K is given by no iArg 0");
    if (o.iArgs[0] < 1) return reject(op + ": K must be >= 1, got " + std::to_string(o.iArgs[0]));
    if (m.segmentRows == SegmentRowForm::SOFTMAX_GRADIENT &&
        (o.forwardShape != o.updatesShape || o.gradientShape != o.updatesShape))
      return reject(op + ": the forward output and the gradient must have the shape of the logits");
  }
  if (o.outputShape != o.updatesShape)
    return reject(op + ": the output is not shaped like the input");

  // Types: z's storage T is native's instantiation type; every operand is read in T.
  const DataType z = o.outputType;
  if (gradientForm) {
    if (!segmentNative(z) || !segmentNative(o.gradientType))
      return reject(op + " from a " + DataTypeUtils::asString(o.gradientType) + " gradient into " +
                    DataTypeUtils::asString(z) + " is outside native's segment kernels");
    const bool readsInput = p.segment == SegmentReduction::MAX || p.segment == SegmentReduction::MIN ||
                            p.segment == SegmentReduction::PROD;
    if (readsInput && !segmentNative(o.updatesType))
      return reject(op + " reads a " + DataTypeUtils::asString(o.updatesType) +
                    " input, outside native's segment kernels");
    if ((p.segment == SegmentReduction::PROD || p.segment == SegmentReduction::MEAN ||
         p.segment == SegmentReduction::SQRT_N) &&
        !DataTypeUtils::isR(z))
      return reject(op + ": native's backprop of a segment " + segmentReductionName(p.segment) +
                    " instantiates floating outputs only, not " + DataTypeUtils::asString(z));
    p.compute = scatter_index_templates::segmentAccumulatorType(p.segment, z, z);
    if (p.compute == DataType::UNKNOWN)
      return reject(op + " into " + DataTypeUtils::asString(z) + " is outside native's segment kernels");
  } else {
    if (!DataTypeUtils::isR(z) || z == DataType::BOOL)
      return reject(op + ": the logits are floating, not " + DataTypeUtils::asString(z));
    if (m.segmentRows == SegmentRowForm::SOFTMAX && o.updatesType != z)
      return reject(op + ": the output type (" + DataTypeUtils::asString(z) + ") must be the logits type (" +
                    DataTypeUtils::asString(o.updatesType) + ")");
    if (m.segmentRows == SegmentRowForm::SOFTMAX_GRADIENT &&
        (o.updatesType != z || o.forwardType != z || o.gradientType != z))
      return reject(op + ": the logits, the forward output, the gradient and the output must share one type");
    // segment_semantics.h AccFloat<X, X>: DOUBLE for DOUBLE, FLOAT32 otherwise.
    p.compute = z == DataType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32;
  }
  p.updatesCompute = p.compute;

  // A GRADIENT's second output: the ids, copied (outIndices->assign(indices)).
  if (gradientForm) {
    if (o.outputs < 2 || o.idsCopyType == DataType::UNKNOWN)
      return reject(op + ": the ids output is not bound");
    if (o.idsCopyType == DataType::BOOL || !DataTypeUtils::isZ(o.idsCopyType))
      return reject(op + ": the ids output must be integral, not " + DataTypeUtils::asString(o.idsCopyType));
    if (elementsOf(o.idsCopyShape) != ids)
      return reject(op + ": the ids output holds " + std::to_string(elementsOf(o.idsCopyShape)) + " elements, not " +
                    std::to_string(ids));
    p.idsCopyStorage = o.idsCopyType;
    p.idsCopyShape = o.idsCopyShape;
  }

  p.shape = o.outputShape;
  p.depth = 1;
  p.rows = ids;
  const LongType outputs = elementsOf(o.outputShape);
  p.sliceLen = ids > 0 ? outputs / ids : 0;
  p.classes = gradientForm ? (o.gradientShape.empty() ? 0 : o.gradientShape[0]) : o.iArgs[0];
  if (o.shapeTable >= 0) {
    // ADR-0194: the extents and the segment count, from the SHAPE_TABLE.
    if (o.shapeTableType != DataType::INT32 && o.shapeTableType != DataType::INT64)
      return reject(op + ": the shape table is not an INT32 or INT64 operand");
    const ShapeTableOperandRef z{ShapeTableOperandKind::OUTPUT, 0};
    const auto rank = static_cast<int32_t>(o.outputShape.size());
    if (o.shapeTableLayout.rank(z) != rank) return reject(op + ": the shape table does not describe z's rank");
    p.runtimeExtents = true;
    p.shapeTable = o.shapeTable;
    p.tableType = o.shapeTableType;
    p.rowsWord = o.shapeTableLayout.extentWord(z, 0);
    for (int32_t axis = 1; axis < rank; ++axis) p.sliceWords.push_back(o.shapeTableLayout.extentWord(z, axis));
    if (gradientForm) {
      p.classesWord =
          o.shapeTableLayout.extentWord(ShapeTableOperandRef{ShapeTableOperandKind::INPUT, p.gradient}, 0);
    } else {
      if (o.shapeTableLayout.arguments() < 1)
        return reject(op + ": the shape table carries no word for the segment count K");
      p.classesWord = o.shapeTableLayout.argumentWord(0);
    }
  }
  if (!p.rowValuesRead()) return p;
  if (p.rowLoops() && outputs > kScatterIndexOwnerWork / p.rows)
    return reject(op + ": the owner-computes segment program reads all " + std::to_string(p.rows) +
                  " rows for each of " + std::to_string(outputs) + " output elements, past its bound of " +
                  std::to_string(kScatterIndexOwnerWork) + " element-rows");

  const LongType K = p.sliceLen;
  if (p.runtimeExtents) {
    // The same graphs over run-time S (a row's elements) and C (the segment
    // count): no extent is a literal, and no unit extent is special
    // (x / 1 and x - (x / 1) * 1 are exact).
    {
      ExprGraph& g = p.rowOf;
      g.setRoot(g.input(0) / g.input(1));
    }
    {
      // (P, id, S, C) -> [id * S + P mod S where id names a segment, else 0; whether it does].
      ExprGraph& g = p.own;
      const Expr position = g.input(0), id = g.input(1), slice = g.input(2), classes = g.input(3);
      const Expr valid = logicalAnd(id >= g.c(0.0), id < classes);
      g.setRoot(select(valid, id * slice + (position - (position / slice) * slice), g.c(0.0)));
      g.addOutput(valid);
    }
    if (p.sliceWords.size() > 1) {
      ExprGraph& g = p.sliceOf;
      Expr product = g.input(0);
      for (size_t axis = 1; axis < p.sliceWords.size(); ++axis) product = product * g.input(static_cast<int>(axis));
      g.setRoot(product);
    }
  } else {
    {
      ExprGraph& g = p.rowOf;
      g.setRoot(K == 1 ? g.input(0) + g.c(0.0) : indexQuotient(g, g.input(0), K));
    }
    {
      // (P, id) -> [id * K + P mod K where id names a segment, else 0; whether it does].
      ExprGraph& g = p.own;
      const Expr position = g.input(0), id = g.input(1);
      const Expr valid = logicalAnd(id >= g.c(0.0), id < exactIndexLiteral(g, p.classes));
      const Expr element = (K == 1 ? id : id * exactIndexLiteral(g, K)) + indexRemainder(g, position, K);
      g.setRoot(select(valid, element, g.c(0.0)));
      g.addOutput(valid);
    }
  }
  if (p.rowLoops()) {
    p.coordinates.setRoot(p.coordinates.input(0) + p.coordinates.c(0.0));
    // (P, u, id_u, id[, S]) -> [u * K + P mod K, id_u == id].
    ExprGraph& g = p.member;
    const Expr position = g.input(0), u = g.input(1);
    if (p.runtimeExtents) {
      const Expr slice = g.input(4);
      g.setRoot(u * slice + (position - (position / slice) * slice));
    } else {
      g.setRoot((K == 1 ? u : u * exactIndexLiteral(g, K)) + indexRemainder(g, position, K));
    }
    g.addOutput(eq(g.input(2), g.input(3)));
    if (gradientForm) p.increment.setRoot(p.increment.input(0) + p.increment.c(1.0));
  }

  const bool floating = DataTypeUtils::isR(p.compute);
  switch (p.rowForm) {
    case SegmentRowForm::GRADIENT:
      switch (p.segment) {
        case SegmentReduction::SUM: break;
        case SegmentReduction::MEAN:
        case SegmentReduction::SQRT_N: {
          // segment_semantics.h GradMean / GradSqrtN: (A)go / (A)count, / sqrt((A)count).
          ExprGraph& g = p.finish;
          const Expr count = g.input(1);
          g.setRoot(g.input(0) / (p.segment == SegmentReduction::MEAN ? count : sqrt(count)));
          p.finishInputs = 2;
          break;
        }
        case SegmentReduction::MAX:
        case SegmentReduction::MIN: {
          // The forward's fold (segmentIndexProgramOf): NaN-first, the first NaN in row order wins.
          ExprGraph& f = p.fold;
          const Expr acc = f.input(0), v = f.input(1);
          const bool maximum = p.segment == SegmentReduction::MAX;
          const Expr orders = maximum ? v > acc : v < acc;
          f.setRoot(select(floating ? logicalAnd(eq(acc, acc), logicalOr(orders, ne(v, v))) : orders, v, acc));
          p.isSet.setRoot(truthy(p.isSet.input(0)));
          // GradCompare: exact equality, a NaN equal to a NaN; the selection among the NaN elements below.
          ExprGraph& t = p.tie;
          const Expr x = t.input(0), fwd = t.input(1);
          t.setRoot(floating ? logicalOr(eq(x, fwd), logicalAnd(ne(x, x), ne(fwd, fwd))) : eq(x, fwd));
          // ADR-0182: the backward follows the forward's first NaN. The member loop carries the first NaN row of the
          // segment's column (p.rows = none); a NaN extremum's gradient goes to the element whose own row is that row.
          // Finite extrema are unchanged (no NaN row is recorded, so `selected` holds).
          p.nanOf.setRoot(ne(p.nanOf.input(0), p.nanOf.input(0)));  // constant false for an integral compute type
          if (p.runtimeExtents) {
            // R is the graphs' last input.
            p.unsetOf.setRoot(eq(p.unsetOf.input(0), p.unsetOf.input(1)));
            p.selectedOf.setRoot(logicalOr(eq(p.selectedOf.input(0), p.selectedOf.input(1)),
                                           eq(p.selectedOf.input(1), p.selectedOf.input(2))));
          } else {
            p.unsetOf.setRoot(eq(p.unsetOf.input(0), exactIndexLiteral(p.unsetOf, p.rows)));
            p.selectedOf.setRoot(logicalOr(eq(p.selectedOf.input(0), p.selectedOf.input(1)),
                                           eq(p.selectedOf.input(1), exactIndexLiteral(p.selectedOf, p.rows))));
          }
          break;
        }
        case SegmentReduction::PROD: {
          // SegProdNonZero's combine and SegZeroCount's predicate.
          ExprGraph& f = p.fold;
          const Expr acc = f.input(0), v = f.input(1);
          f.setRoot(select(ne(v, f.c(0.0)), acc * v, acc));
          p.isZero.setRoot(eq(p.isZero.input(0), p.isZero.c(0.0)));
          // GradProd: x == 0 -> zeros == 1 ? go * fwd : 0; otherwise zeros == 0 ? go * fwd / x : 0.
          ExprGraph& g = p.finish;
          const Expr go = g.input(0), fwd = g.input(1), x = g.input(2), zeros = g.input(3);
          const Expr scaled = go * fwd;
          g.setRoot(select(eq(x, g.c(0.0)), select(eq(zeros, g.c(1.0)), scaled, g.c(0.0)),
                           select(eq(zeros, g.c(0.0)), scaled / x, g.c(0.0))));
          p.finishInputs = 4;
          break;
        }
        default: return reject(op + ": no segment gradient for " + segmentReductionName(p.segment));
      }
      break;
    case SegmentRowForm::SOFTMAX: {
      {
        ExprGraph& f = p.fold;
        const ExprGraphLane lane{f};
        f.setRoot(rowSoftmaxMaxCombine(lane, f.input(0), rowSoftmaxMaxCandidate(lane, f.input(1))));
      }
      {
        ExprGraph& g = p.seed;
        g.setRoot(g.input(0) * g.c(0.0) + ExprGraphLane{g}.negativeInfinity());
      }
      {
        ExprGraph& g = p.term;
        const ExprGraphLane lane{g};
        g.setRoot(g.input(0) + rowSoftmaxExponential(lane, g.input(1), g.input(2)));
      }
      {
        ExprGraph& g = p.finish;
        const ExprGraphLane lane{g};
        g.setRoot(rowSoftmaxProbability(lane, rowSoftmaxExponential(lane, g.input(0), g.input(1)),
                                        rowSoftmaxSumFloor(lane, g.input(2))));
        p.finishInputs = 3;
      }
      break;
    }
    case SegmentRowForm::SOFTMAX_GRADIENT: {
      {
        ExprGraph& g = p.term;
        g.setRoot(g.input(0) + g.input(1) * g.input(2));
      }
      {
        ExprGraph& g = p.finish;
        const ExprGraphLane lane{g};
        g.setRoot(softmaxGradient(lane, g.input(0), g.input(1), g.input(2)));
        p.finishInputs = 3;
      }
      break;
    }
    case SegmentRowForm::NONE: break;
  }
  return p;
}

inline ScatterIndexProgram scatterIndexProgramOf(const IndexMovement& m, const ScatterIndexOperands& o) {
  using namespace scatter_update_templates;
  using scatter_index_templates::elementsOf;
  using scatter_index_templates::numeric;
  // A segment reduction that validates its ids records them (segmentIndexProgramOf). A row-shaped program states no
  // record, and a DROP_OUTSIDE fold (ADR-0204 (a)) validates nothing.
  if (o.statusCode != 0 &&
      (m.segmentRows != SegmentRowForm::NONE ||
       (m.segment != SegmentReduction::NONE && m.keyDomain == SegmentKeyDomain::DROP_OUTSIDE))) {
    ScatterIndexProgram rejected;
    rejected.reason = "a row-shaped segment program or a drop-outside keyed fold checks no ids, so it claims no kernel "
                      "status record";
    return rejected;
  }
  if (m.segmentRows != SegmentRowForm::NONE) return segmentRowProgramOf(m, o);
  if (m.segment != SegmentReduction::NONE) return segmentIndexProgramOf(m, o);
  ScatterIndexProgram p;
  auto reject = [&](const std::string& why) {
    p.reason = why;
    return p;
  };
  if (m.direction != IndexDirection::SCATTER || m.tadIArgs)
    return reject("the row is not an index-tensor SCATTER");
  if (m.zeroFillOutOfRange || m.stackedDataInputs)
    return reject("the row's zero-fill or stacked-table index contract is not the skip contract");
  p.monoid = m.monoid;
  p.opCode = scatterFoldOpCode(m.monoid);
  p.singleAxis = m.indexDepth == 0;
  // Axis 0 of a rank-0 output is the one slice the output is (slices = 1 below).
  if (p.singleAxis && (o.axis < 0 || (o.axis > 0 && static_cast<size_t>(o.axis) >= o.outputShape.size())))
    return reject("the single-axis scatter's axis " + std::to_string(o.axis) + " does not address its rank-" +
                  std::to_string(o.outputShape.size()) + " output");
  if (!p.singleAxis && !p.accumulates() && p.monoid != IndexMonoid::REPLACE)
    return reject("a tuple scatter folds only ADD, SUB or REPLACE");
  p.data = m.dataOperand;
  p.indices = m.indexOperand;
  p.updates = m.updatesOperand;
  if (p.indices < 0 || p.updates < 0) return reject("the scatter row names no index or updates operand");

  p.storage = o.outputType;
  if (!numeric(p.storage)) return reject("scatter writes a numeric output");
  p.compute = scatterUpdateComputeType(p.storage);
  if (p.data >= 0 && (o.dataType != p.storage || o.dataShape != o.outputShape))
    return reject("the scatter base and output differ in type or shape");
  if (o.indicesType == DataType::BOOL || !DataTypeUtils::isZ(o.indicesType))
    return reject("scatter indices must be integral");
  if (!numeric(o.updatesType)) return reject("scatter updates must be numeric");
  p.indexStorage = o.indicesType;
  p.updatesStorage = o.updatesType;
  p.updatesCompute = scatterUpdateComputeType(o.updatesType);
  p.shape = o.outputShape;

  const LongType outputs = elementsOf(o.outputShape);
  const LongType ids = elementsOf(o.indicesShape);
  const LongType updates = elementsOf(o.updatesShape);
  std::vector<LongType> targets;
  // The output elements ahead of one addressed slice's block: the product of the extents before a single-axis
  // scatter's axis (1 at axis 0, and for a tuple scatter, whose coordinates address the leading axes). The updates
  // then hold `rows` slices in each of those `outer` blocks (gather's output: table[:axis] + ids + table[axis+1:]).
  LongType outer = 1;
  if (p.singleAxis) {
    p.depth = 1;
    p.rows = ids;
    const size_t axis = static_cast<size_t>(o.axis);
    const LongType slices = o.outputShape.empty() ? 1 : o.outputShape[axis];
    targets = {slices};
    for (size_t k = 0; k < axis; ++k) outer *= o.outputShape[k];
    p.sliceLen = slices > 0 && outer > 0 ? outputs / slices / outer : 0;
  } else {
    if (o.indicesShape.empty()) return reject("tuple indices need a trailing coordinate axis");
    p.depth = o.indicesShape.back();
    if (p.depth < 1 || p.depth > static_cast<LongType>(o.outputShape.size()))
      return reject("the index tuple depth does not address the output's rank");
    p.rows = ids / p.depth;
    targets.assign(o.outputShape.begin(), o.outputShape.begin() + p.depth);
    p.sliceLen = elementsOf(std::vector<LongType>(o.outputShape.begin() + p.depth, o.outputShape.end()));
  }
  // Native returns before touching an empty operand: z is its base.
  if (outputs == 0 || ids == 0 || updates == 0 || p.sliceLen == 0) {
    p.rows = 0;
    return p;
  }
  if (updates != outer * p.rows * p.sliceLen)
    return reject("scatter updates hold " + std::to_string(updates) + " elements, not one slice of " +
                  std::to_string(p.sliceLen) + " per index row (" + std::to_string(p.rows) + ")" +
                  (outer == 1 ? std::string() : " in each of " + std::to_string(outer) + " leading blocks"));
  if (p.rows > kScatterIndexLinearRows && outputs > kScatterIndexOwnerWork / p.rows)
    return reject("the owner-computes scatter reads all " + std::to_string(p.rows) + " index rows for each of " +
                  std::to_string(outputs) + " output elements, past its bound of " +
                  std::to_string(kScatterIndexOwnerWork) + " element-rows");

  {
    ExprGraph& g = p.coordinates;
    const Expr u = g.input(0);
    const Expr first = p.depth == 1 ? u : u * exactIndexLiteral(g, p.depth);
    g.setRoot(first + g.c(0.0));
    for (LongType k = 1; k < p.depth; ++k) g.addOutput(first + exactIndexLiteral(g, k));
  }
  {
    ExprGraph& g = p.hit;
    const Expr position = g.input(0), u = g.input(1);
    const Expr target = indexQuotient(g, position, p.sliceLen);
    const Expr j = indexRemainder(g, position, p.sliceLen);
    const auto digits = indexDigits(g, target, targets);
    Expr hit = eq(g.input(2), digits.at(0));
    for (LongType k = 1; k < p.depth; ++k) hit = logicalAnd(hit, eq(g.input(static_cast<int>(2 + k)), digits.at(k)));
    // Past axis 0 `target` is block * slices + (P's own slice): the digit above is P's slice, and row u's update is
    // slice block * rows + u of the updates.
    const Expr slice =
        outer == 1 ? u : indexQuotient(g, target, targets.at(0)) * exactIndexLiteral(g, p.rows) + u;
    g.setRoot((p.sliceLen == 1 ? slice : slice * exactIndexLiteral(g, p.sliceLen)) + j);
    g.addOutput(hit);
  }
  // A scatter that checks its indices on device memory (o.statusCode): one index row's refusal. Native's
  // checkIndices compares every coordinate with the output dimension it indexes (scatter: the output's first
  // dimension; scatter_nd: dimension k for coordinate k) and reports the first one outside [0, extent).
  if (o.statusCode != 0) {
    p.statusCode = o.statusCode;
    ExprGraph& g = p.refusal;
    const LongType last = p.depth - 1;
    std::vector<Expr> inAxes;
    for (LongType k = 0; k < p.depth; ++k) {
      const Expr c = g.input(static_cast<int>(k));
      inAxes.push_back(logicalAnd(c >= 0.0, c < exactIndexLiteral(g, targets[static_cast<size_t>(k)])));
    }
    Expr id = g.input(static_cast<int>(last));
    Expr limit = exactIndexLiteral(g, targets[static_cast<size_t>(last)]);
    Expr inRange = inAxes[static_cast<size_t>(last)];
    for (LongType k = last; k-- > 0;) {
      id = select(inAxes[static_cast<size_t>(k)], id, g.input(static_cast<int>(k)));
      limit = select(inAxes[static_cast<size_t>(k)], limit, exactIndexLiteral(g, targets[static_cast<size_t>(k)]));
      inRange = logicalAnd(inAxes[static_cast<size_t>(k)], inRange);
    }
    g.setRoot(id + g.c(0.0));
    g.addOutput(limit);
    g.addOutput(logicalNot(inRange));
  }
  if (p.opCode != 6) {
    ExprGraph& f = p.fold;
    const Expr a = f.input(0), b = f.input(1);
    switch (p.opCode) {
      case 0: f.setRoot(a + b); break;
      case 1: f.setRoot(a - b); break;
      case 2: f.setRoot(a * b); break;
      case 3: f.setRoot(quotient(f, a, b, p.compute)); break;
      // sd_max / sd_min(z, y): z > y ? z : y, z < y ? z : y -- a NaN on
      // either side yields the update.
      case kScatterFoldMax: f.setRoot(select(a > b, a, b)); break;
      case kScatterFoldMin: f.setRoot(select(a < b, a, b)); break;
      default: return reject("scatter fold code " + std::to_string(p.opCode) + " has no fold");
    }
  }
  if (p.accumulates()) p.combine.setRoot(p.combine.input(0) + p.combine.input(1));
  // ADD / SUB's row counters, and the flag of the refusal a checking scatter carries.
  if (p.accumulates() || p.recordsRefusal()) p.isSet.setRoot(truthy(p.isSet.input(0)));
  return p;
}

// The segment form (segmentIndexProgramOf) at output position `position`, in
// z's storage. One LOOP over the rows carries the accumulator (and, for the
// counted reductions, the rows folded so far in the index region); the store
// is the position's own.
template <typename Regions>
typename Regions::Value emitSegmentOwnerComputes(Regions& r, const ScatterIndexProgram& p,
                                                 const typename Regions::Value& position) {
  using Value = typename Regions::Value;
  const auto& shape = r.shape;
  auto index = r.at(p.index, p.storage);
  auto value = r.at(p.compute, p.storage);
  if (p.rows == 0) return value.narrow(value.map(p.empty, {value.fill(shape, 0.0)}, shape), p.storage);
  auto ids = r.at(p.index, p.indexStorage);
  auto data = r.at(p.compute, p.updatesStorage);
  std::vector<uint8_t> boolean;
  struct Row {
    Value value, hit, u, id;
  };
  // Row `round`'s data value for this position, in the accumulator, whether
  // the row's id names this position's segment, and the row and its id.
  auto rowAt = [&](const Value& round) {
    const Value u = index.broadcast(round, shape);
    const auto at = index.mapAll(p.coordinates, {u}, shape, boolean);
    const Value id = ids.narrowFrom(ids.take(r.input(p.indices), at.at(0), shape, p.indexStorage), p.index,
                                    p.indexStorage);
    const auto addressed = index.mapAll(p.hit, {position, u, id}, shape, boolean);
    const Value v = data.widen(data.take(r.input(p.updates), addressed.at(0), shape, p.updatesStorage),
                               p.updatesStorage);
    return Row{v, addressed.at(1), u, id};
  };
  // A reduction that records its ids (recordsRefusal): the LOOP also carries the first row, ascending, whose id
  // breaks native's rule -- (refused flag, that id, the record's limit) and, for sorted ids, the id of the row before
  // -- and each position claims the kernel status record with it once the LOOP ends, as a checking scatter does
  // (emitScatterIndexOwnerComputes). The row itself is dropped or kept by the hit test alone, as without the record.
  const bool records = p.recordsRefusal();
  std::vector<Value> refusalSeed;
  std::vector<Value> unit;
  if (records) {
    const Value none = index.fill(shape, 0.0);
    unit.push_back(index.fill(shape, 1.0));
    refusalSeed = {none, none, none};
    if (p.sortedSegments) refusalSeed.push_back(none);
  }
  auto carryRefusal = [&](const std::vector<Value>& carried, size_t at, const Row& row, std::vector<Value>& next) {
    std::vector<Value> inputs{row.id};
    if (p.sortedSegments) inputs.insert(inputs.end(), {carried[at + 3], row.u});
    const auto refusal = index.mapAll(p.refusal, std::move(inputs), shape, boolean);
    const Value seen = index.map(p.isSet, {carried[at]}, shape);
    const Value& refuse = refusal.at(2);
    next.push_back(index.select(refuse, unit.at(0), carried[at]));
    next.push_back(index.select(seen, carried[at + 1], index.select(refuse, refusal.at(0), carried[at + 1])));
    next.push_back(index.select(seen, carried[at + 2], index.select(refuse, refusal.at(1), carried[at + 2])));
    if (p.sortedSegments) next.push_back(row.id);
  };
  auto recordRefusal = [&](const std::vector<Value>& state, size_t at) {
    index.recordKernelStatus(index.map(p.isSet, {state[at]}, shape), p.statusCode, state[at + 1], state[at + 2]);
  };
  if (!p.countsRows()) {
    const double identity = p.segment == SegmentReduction::PROD ? 1.0 : 0.0;
    std::vector<Value> initial{value.fill(shape, identity)};
    initial.insert(initial.end(), refusalSeed.begin(), refusalSeed.end());
    const auto acc = index.loop(p.rows, std::move(initial),
                                [&](const std::vector<Value>& carried, const Value& round) {
                                  const Row row = rowAt(round);
                                  const Value folded = value.map(p.fold, {carried[0], row.value}, shape);
                                  std::vector<Value> out{value.select(row.hit, folded, carried[0])};
                                  if (records) carryRefusal(carried, 1, row, out);
                                  return out;
                                });
    if (records) recordRefusal(acc, 1);
    return value.narrow(acc[0], p.storage);
  }
  // Carried: the rows folded so far, the accumulator and, when the program
  // records, the refusal.
  const Value zero = value.fill(shape, 0.0);
  std::vector<Value> initial{index.fill(shape, 0.0), zero};
  initial.insert(initial.end(), refusalSeed.begin(), refusalSeed.end());
  const auto state = index.loop(
      p.rows, std::move(initial), [&](const std::vector<Value>& carried, const Value& round) {
        const Row row = rowAt(round);
        Value next = value.map(p.fold, {carried[1], row.value}, shape);
        if (p.seedsFromFirstRow()) next = value.select(index.map(p.isSet, {carried[0]}, shape), next, row.value);
        std::vector<Value> out{index.select(row.hit, index.map(p.increment, {carried[0]}, shape), carried[0]),
                               value.select(row.hit, next, carried[1])};
        if (records) carryRefusal(carried, 2, row, out);
        return out;
      });
  if (records) recordRefusal(state, 2);
  Value result = state[1];
  if (p.finishes()) result = value.map(p.finish, {state[1], value.narrowFrom(state[0], p.compute, p.index)}, shape);
  result = value.select(index.map(p.isSet, {state[0]}, shape), result, value.map(p.empty, {zero}, shape));
  return value.narrow(result, p.storage);
}

// The row-shaped forms (segmentRowProgramOf) at output position `position`,
// in z's storage. Position P lies in data row rowOf(P), whose id names its
// segment; a row whose id names none stores 0. The segment's other rows are
// the rows u whose id equals P's, visited in ascending order by one LOOP per
// fold, each reading P's column of row u (member). Every operand is read in
// z's storage first, as native converts it to the output's type, then
// widened to the accumulator; the result is rounded once to z's storage.
template <typename Regions>
typename Regions::Value emitSegmentRowOwnerComputes(Regions& r, const ScatterIndexProgram& p,
                                                    const typename Regions::Value& position) {
  using Value = typename Regions::Value;
  const auto& shape = r.shape;
  auto index = r.at(p.index, p.storage);
  auto value = r.at(p.compute, p.storage);
  if (!p.rowValuesRead()) return value.narrow(value.fill(shape, 0.0), p.storage);
  auto ids = r.at(p.index, p.indexStorage);
  std::vector<uint8_t> boolean;
  // Kernel input `input`, stored as `type`, at `at`, in the accumulator.
  auto read = [&](int input, DataType type, const Value& at) {
    auto source = r.at(p.compute, type);
    Value v = source.take(r.input(input), at, shape, type);
    if (type != p.storage) v = source.narrowFrom(v, p.storage, type);
    return value.widen(v, p.storage);
  };
  auto idAt = [&](const Value& at) {
    return ids.narrowFrom(ids.take(r.input(p.indices), at, shape, p.indexStorage), p.index, p.indexStorage);
  };
  // ADR-0194: S (a row's elements), C (the segment count) and R (the rows),
  // TAKEn from the SHAPE_TABLE and broadcast over the stage, then R at [1]
  // (a uniform LOOP trip count); none when the program holds its extents.
  constexpr int kSlice = 0, kClasses = 1, kRows = 2, kRounds = 3;
  std::vector<Value> runtime;
  if (p.runtimeExtents) {
    auto table = r.at(p.index, p.tableType);
    auto word = [&](int32_t w) {
      const Value at = index.fill({1}, static_cast<double>(w));
      return table.narrowFrom(table.take(r.input(p.shapeTable), at, {1}, p.tableType), p.index, p.tableType);
    };
    const Value rows = word(p.rowsWord);
    Value slice = p.sliceWords.size() == 1 ? word(p.sliceWords.front()) : index.fill({1}, 1.0);
    if (p.sliceWords.size() > 1) {
      std::vector<Value> extents;
      for (const int32_t w : p.sliceWords) extents.push_back(word(w));
      slice = index.map(p.sliceOf, std::move(extents), {1});
    }
    const Value classes = word(p.classesWord);
    runtime = {index.broadcast(slice, shape), index.broadcast(classes, shape), index.broadcast(rows, shape), rows};
  }
  // A graph's inputs, with the run-time extents it reads appended.
  auto with = [&](std::vector<Value> inputs, std::initializer_list<int> extents) {
    if (p.runtimeExtents)
      for (const int e : extents) inputs.push_back(runtime.at(static_cast<size_t>(e)));
    return inputs;
  };
  // `body` over every row, in ascending order.
  auto loopRows = [&](std::vector<Value> initial, const typename TensorTokenArgs<Value>::Body& body) {
    return p.runtimeExtents ? index.loopRuntime(runtime.at(kRounds), std::move(initial), body)
                            : index.loop(p.rows, std::move(initial), body);
  };
  const Value id = idAt(index.map(p.rowOf, with({position}, {kSlice}), shape));
  const auto own = index.mapAll(p.own, with({position, id}, {kSlice, kClasses}), shape, boolean);
  const Value zero = value.fill(shape, 0.0);
  // Row `round`'s element in P's column, and whether the row is in P's segment.
  auto memberAt = [&](const Value& round) {
    const Value u = index.broadcast(round, shape);
    const auto at = index.mapAll(p.coordinates, {u}, shape, boolean);
    return index.mapAll(p.member, with({position, u, idAt(at.at(0)), id}, {kSlice}), shape, boolean);
  };
  // One ascending fold over the segment: `step(carried, element)` returns the
  // next carried values, each kept where the row is not a member.
  auto foldSegment = [&](std::vector<Value> initial, const std::vector<bool>& inIndex, const auto& step) {
    return loopRows(std::move(initial), [&](const std::vector<Value>& carried, const Value& round) {
      const auto member = memberAt(round);
      const std::vector<Value> next = step(carried, member.at(0));
      std::vector<Value> kept;
      for (size_t k = 0; k < carried.size(); ++k)
        kept.push_back(inIndex[k] ? index.select(member.at(1), next[k], carried[k])
                                  : value.select(member.at(1), next[k], carried[k]));
      return kept;
    });
  };
  // foldSegment's twin whose `step` also receives the loop row `u` (the member loop's own row index), for the folds that
  // record WHICH row they saw (MAX / MIN's first NaN, ADR-0182).
  auto foldSegmentRows = [&](std::vector<Value> initial, const std::vector<bool>& inIndex, const auto& step) {
    return loopRows(std::move(initial), [&](const std::vector<Value>& carried, const Value& round) {
      const auto member = memberAt(round);
      const std::vector<Value> next = step(carried, member.at(0), index.broadcast(round, shape));
      std::vector<Value> kept;
      for (size_t k = 0; k < carried.size(); ++k)
        kept.push_back(inIndex[k] ? index.select(member.at(1), next[k], carried[k])
                                  : value.select(member.at(1), next[k], carried[k]));
      return kept;
    });
  };
  Value result = zero;
  switch (p.rowForm) {
    case SegmentRowForm::GRADIENT: {
      const Value go = read(p.gradient, p.gradientStorage, own.at(0));
      switch (p.segment) {
        case SegmentReduction::SUM: result = go; break;
        case SegmentReduction::MEAN:
        case SegmentReduction::SQRT_N: {
          const auto count = foldSegment({index.fill(shape, 0.0)}, {true},
                                         [&](const std::vector<Value>& c, const Value&) {
                                           return std::vector<Value>{index.map(p.increment, {c[0]}, shape)};
                                         });
          result = value.map(p.finish, {go, value.narrowFrom(count[0], p.compute, p.index)}, shape);
          break;
        }
        case SegmentReduction::MAX:
        case SegmentReduction::MIN: {
          // The forward fold, seeded from the segment's first row, and the segment's first NaN row (p.rows = none): the
          // gradient follows the forward (ADR-0182), so a NaN extremum's gradient goes to the NaN element whose own row
          // is the first one; finite extrema are unchanged (no NaN row is recorded, `selected` holds).
          const Value none =
              p.runtimeExtents ? runtime.at(kRows) : index.fill(shape, static_cast<double>(p.rows));
          const auto state = foldSegmentRows(
              {index.fill(shape, 0.0), zero, none}, {true, false, true},
              [&](const std::vector<Value>& c, const Value& at, const Value& u) {
                const Value v = read(p.updates, p.updatesStorage, at);
                const Value folded = value.map(p.fold, {c[1], v}, shape);
                const Value recorded = index.select(index.map(p.unsetOf, with({c[2]}, {kRows}), shape), u, c[2]);
                return std::vector<Value>{index.map(p.increment, {c[0]}, shape),
                                          value.select(index.map(p.isSet, {c[0]}, shape), folded, v),
                                          index.select(value.map(p.nanOf, {v}, shape), recorded, c[2])};
              });
          const Value x = read(p.updates, p.updatesStorage, position);
          const Value ownRow = index.map(p.rowOf, with({position}, {kSlice}), shape);
          const Value selected = index.map(p.selectedOf, with({ownRow, state[2]}, {kRows}), shape);
          result = value.select(value.map(p.tie, {x, state[1]}, shape), value.select(selected, go, zero), zero);
          break;
        }
        case SegmentReduction::PROD: {
          // The product of the segment's nonzero elements, stored to z's storage as
          // native stores its forward, and the segment's zeros.
          const auto state = foldSegment(
              {index.fill(shape, 0.0), value.fill(shape, 1.0)}, {true, false},
              [&](const std::vector<Value>& c, const Value& at) {
                const Value v = read(p.updates, p.updatesStorage, at);
                return std::vector<Value>{
                    index.select(value.map(p.isZero, {v}, shape), index.map(p.increment, {c[0]}, shape), c[0]),
                    value.map(p.fold, {c[1], v}, shape)};
              });
          const Value forward = value.widen(value.narrow(state[1], p.storage), p.storage);
          const Value x = read(p.updates, p.updatesStorage, position);
          result = value.map(p.finish, {go, forward, x, value.narrowFrom(state[0], p.compute, p.index)}, shape);
          break;
        }
        default: THROW_EXCEPTION("segment row program: no gradient for this segment reduction");
      }
      break;
    }
    case SegmentRowForm::SOFTMAX: {
      const auto maximum = foldSegment({value.map(p.seed, {zero}, shape)}, {false},
                                       [&](const std::vector<Value>& c, const Value& at) {
                                         return std::vector<Value>{
                                             value.map(p.fold, {c[0], read(p.updates, p.updatesStorage, at)}, shape)};
                                       });
      const auto sum = foldSegment({zero}, {false}, [&](const std::vector<Value>& c, const Value& at) {
        return std::vector<Value>{
            value.map(p.term, {c[0], read(p.updates, p.updatesStorage, at), maximum[0]}, shape)};
      });
      result = value.map(p.finish, {read(p.updates, p.updatesStorage, position), maximum[0], sum[0]}, shape);
      break;
    }
    case SegmentRowForm::SOFTMAX_GRADIENT: {
      const auto dot = foldSegment({zero}, {false}, [&](const std::vector<Value>& c, const Value& at) {
        return std::vector<Value>{value.map(
            p.term, {c[0], read(p.gradient, p.gradientStorage, at), read(p.forward, p.forwardStorage, at)}, shape)};
      });
      result = value.map(p.finish,
                         {read(p.forward, p.forwardStorage, position), read(p.gradient, p.gradientStorage, position),
                          dot[0]},
                         shape);
      break;
    }
    case SegmentRowForm::NONE: THROW_EXCEPTION("segment row program: the program names no row-shaped form");
  }
  return value.narrow(value.select(own.at(1), result, zero), p.storage);
}

// A row-shaped GRADIENT's second output at position `position`: the id there,
// converted to the output's storage (outIndices->assign(indices)).
template <typename Regions>
typename Regions::Value emitSegmentIdsCopy(Regions& r, const ScatterIndexProgram& p,
                                           const typename Regions::Value& position) {
  using Value = typename Regions::Value;
  if (!p.copiesIds()) THROW_EXCEPTION("segment ids copy: the program has no ids output");
  auto ids = r.at(p.index, p.indexStorage);
  const Value id = ids.take(r.input(p.indices), position, r.shape, p.indexStorage);
  if (p.idsCopyStorage == p.indexStorage) return id;
  return ids.narrowFrom(id, p.idsCopyStorage, p.indexStorage);
}

// z at output position `position` (C order), in z's storage. `Regions` is
// OrderTemplates.h's region concept; the program reads TAKE, SELECT, WIDEN,
// NARROW, FILL, BROADCAST, LOOP and the ExprGraphs scatterIndexProgramOf built.
template <typename Regions>
typename Regions::Value emitScatterIndexOwnerComputes(Regions& r, const ScatterIndexProgram& p,
                                                      const typename Regions::Value& position) {
  using Value = typename Regions::Value;
  if (!p.supported()) THROW_EXCEPTION(p.reason.c_str());
  if (p.rowShaped()) return emitSegmentRowOwnerComputes(r, p, position);
  if (p.segmented()) return emitSegmentOwnerComputes(r, p, position);
  const auto& shape = r.shape;
  auto index = r.at(p.index, p.storage);
  auto value = r.at(p.compute, p.storage);
  const Value base = p.data >= 0 ? index.take(r.input(p.data), position, shape, p.storage)
                                 : value.narrow(value.fill(shape, 0.0), p.storage);
  if (p.rows == 0) return base;
  auto ids = r.at(p.index, p.indexStorage);
  auto updates = r.at(p.index, p.updatesStorage);
  auto converted = r.at(p.updatesCompute, p.updatesStorage);
  std::vector<uint8_t> boolean;
  // A scatter that checks its indices on device memory (recordsRefusal): the LOOP also carries the first row,
  // ascending, with a coordinate outside the output -- (refused flag, that coordinate, its dimension's extent) --
  // and each position claims the kernel status record with it once the LOOP ends. Every position carries the same
  // three values, so the record names the first refused row whichever position claims first.
  const bool records = p.recordsRefusal();
  struct Row {
    Value update, hit;
    std::vector<Value> refusal;
  };
  // Row `round`'s update for this position, in z's storage, whether the row
  // targets this position and, when the program records, the row's refusal
  // [coordinate, extent, refuse].
  auto rowAt = [&](const Value& round) {
    const Value u = index.broadcast(round, shape);
    const auto at = index.mapAll(p.coordinates, {u}, shape, boolean);
    std::vector<Value> coordinates;
    for (const Value& coordinate : at)
      coordinates.push_back(ids.narrowFrom(ids.take(r.input(p.indices), coordinate, shape, p.indexStorage), p.index,
                                           p.indexStorage));
    std::vector<Value> inputs{position, u};
    inputs.insert(inputs.end(), coordinates.begin(), coordinates.end());
    const auto addressed = index.mapAll(p.hit, std::move(inputs), shape, boolean);
    Value update = updates.take(r.input(p.updates), addressed.at(0), shape, p.updatesStorage);
    if (p.converts()) update = converted.narrowFrom(update, p.storage, p.updatesStorage);
    Row row{update, addressed.at(1), {}};
    if (records) row.refusal = index.mapAll(p.refusal, std::move(coordinates), shape, boolean);
    return row;
  };
  // The carried refusal after `row`: the first refusing row keeps its coordinate and extent.
  auto carryRefusal = [&](const std::vector<Value>& carried, size_t at, const Row& row, const Value& one,
                          std::vector<Value>& next) {
    const Value seen = index.map(p.isSet, {carried[at]}, shape);
    const Value& refuse = row.refusal.at(2);
    next.push_back(index.select(refuse, one, carried[at]));
    next.push_back(index.select(seen, carried[at + 1], index.select(refuse, row.refusal.at(0), carried[at + 1])));
    next.push_back(index.select(seen, carried[at + 2], index.select(refuse, row.refusal.at(1), carried[at + 2])));
  };
  auto recordRefusal = [&](const std::vector<Value>& state, size_t at) {
    index.recordKernelStatus(index.map(p.isSet, {state[at]}, shape), p.statusCode, state[at + 1], state[at + 2]);
  };
  if (!p.accumulates()) {
    std::vector<Value> initial{base};
    // `one` when the program records.
    std::vector<Value> unit;
    if (records) {
      const Value zero = index.fill(shape, 0.0);
      unit.push_back(index.fill(shape, 1.0));
      initial.insert(initial.end(), {zero, zero, zero});
    }
    const auto chain =
        index.loop(p.rows, std::move(initial), [&](const std::vector<Value>& carried, const Value& round) {
          const Row row = rowAt(round);
          Value next = row.update;
          if (p.opCode != 6)
            next = value.narrow(
                value.map(p.fold, {value.widen(carried[0], p.storage), value.widen(row.update, p.storage)}, shape),
                p.storage);
          std::vector<Value> out{index.select(row.hit, next, carried[0])};
          if (records) carryRefusal(carried, 1, row, unit.at(0), out);
          return out;
        });
    if (records) recordRefusal(chain, 1);
    return chain[0];
  }
  // Carried: whether a row targets P, whether a second one does, the first
  // such row's update, the AccT fold from +0 and, when the program records,
  // the refusal.
  const Value zero = index.fill(shape, 0.0), one = index.fill(shape, 1.0);
  std::vector<Value> initial{zero, zero, base, value.fill(shape, 0.0)};
  if (records) initial.insert(initial.end(), {zero, zero, zero});
  const auto state = index.loop(
      p.rows, std::move(initial), [&](const std::vector<Value>& carried, const Value& round) {
        const Row row = rowAt(round);
        const Value seen = index.map(p.isSet, {carried[0]}, shape);
        const Value folded = value.map(p.fold, {carried[3], value.widen(row.update, p.storage)}, shape);
        std::vector<Value> out{index.select(row.hit, one, carried[0]),
                               index.select(row.hit, carried[0], carried[1]),
                               index.select(row.hit, index.select(seen, carried[2], row.update), carried[2]),
                               value.select(row.hit, folded, carried[3])};
        if (records) carryRefusal(carried, 4, row, one, out);
        return out;
      });
  if (records) recordRefusal(state, 4);
  const Value wide = value.widen(base, p.storage);
  Value result = value.narrow(value.map(p.combine, {wide, state[3]}, shape), p.storage);
  if (p.singleAxis) {
    const Value direct =
        value.narrow(value.map(p.fold, {wide, value.widen(state[2], p.storage)}, shape), p.storage);
    result = index.select(index.map(p.isSet, {state[1]}, shape), result, direct);
  }
  return index.select(index.map(p.isSet, {state[0]}, shape), result, base);
}

}  // namespace kernelspec
}  // namespace sd
#endif
