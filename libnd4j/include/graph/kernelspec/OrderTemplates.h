/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_ORDERTEMPLATES_H
#define LIBND4J_KERNELSPEC_ORDERTEMPLATES_H

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/OrderContract.h>
#include <graph/kernelspec/RuntimeShapeTable.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

// The central ORDER program, and the index-program vocabulary the indexed
// families (ORDER, SCATTER_UPDATE, COMPACTION) share.
//
// Every program here is written over typed REGIONS, never over a backend.
// A region is one (compute, storage) type binding of the lane's tabled
// primitives; the caller supplies `Regions`:
//
//   using Value = ...;
//   std::vector<LongType> shape;                // the presented stage shape
//   Region at(DataType compute, DataType storage);
//   int input(int kernelInput) const;           // the stream a kernel input is bound to
//   int scratch(int scratchId) const;           // the stream a stage scratch is bound to
//
// and each Region provides the tabled tokens: fill, widen, narrow,
// narrowFrom (NARROW of a storage value), broadcast, select, take, map,
// mapAll and loop. Index arithmetic is an ExprGraph in an integral region;
// every data-dependent read is a TAKE at a position that graph computed and
// clamped; every store happens at the stage's own position. No program here
// stores at a data-dependent position: an indexed write is always expressed
// as the gather that owns the destination.

namespace sd {
namespace kernelspec {

// ── shared index-program vocabulary ─────────────────────────────────────────

// One (compute, storage) binding a program's tokens run under.
struct ProgramRegion {
  DataType compute = DataType::UNKNOWN;
  DataType storage = DataType::UNKNOWN;
  bool operator==(const ProgramRegion& other) const {
    return compute == other.compute && storage == other.storage;
  }
};

// One ExprGraph a program maps, with the region it runs in and its arity.
// `predicate`: the graph's root is boolean (a SELECT mask).
struct ProgramRegionGraph {
  std::string role;
  const ExprGraph* graph = nullptr;
  int inputs = 0;
  bool predicate = false;
  ProgramRegion region;
};

// What a program stage reaches: the graphs it maps, every region it binds
// and every storage type it TAKEs. Admission walks exactly this list.
struct ProgramStageUse {
  std::vector<ProgramRegionGraph> graphs;
  std::vector<ProgramRegion> regions;
  std::vector<DataType> takes;
  void region(DataType compute, DataType storage) {
    const ProgramRegion r{compute, storage};
    if (std::find(regions.begin(), regions.end(), r) == regions.end()) regions.push_back(r);
  }
  void take(DataType type) {
    if (std::find(takes.begin(), takes.end(), type) == takes.end()) takes.push_back(type);
  }
  void graph(const std::string& role, const ExprGraph& g, int inputs, bool predicate, DataType compute,
             DataType storage) {
    graphs.push_back(ProgramRegionGraph{role, &g, inputs, predicate, ProgramRegion{compute, storage}});
    region(compute, storage);
  }
};

// Expr literals are doubles: a value outside the int32 range is split in two
// exact halves, so an integral binding still reads it exactly.
inline Expr exactIndexLiteral(ExprGraph& g, LongType value) {
  if (value >= std::numeric_limits<int32_t>::min() && value <= std::numeric_limits<int32_t>::max())
    return g.c(static_cast<double>(value));
  const LongType radix = LongType{1} << 32;
  return g.c(static_cast<double>(value / radix)) * static_cast<double>(radix) +
         g.c(static_cast<double>(value % radix));
}

// Non-negative integral a / b and a % b by a positive constant, from DIV,
// MUL and SUB only.
inline Expr indexQuotient(ExprGraph& g, Expr a, LongType b) {
  return b == 1 ? a : a / exactIndexLiteral(g, b);
}
inline Expr indexRemainder(ExprGraph& g, Expr a, LongType b) {
  if (b == 1) return g.c(0.0);
  return a - indexQuotient(g, a, b) * exactIndexLiteral(g, b);
}

// The row-major (last axis fastest) digits of `linear` over `shape`. A zero
// or unit extent contributes the digit 0.
inline std::vector<Expr> indexDigits(ExprGraph& g, Expr linear, const std::vector<LongType>& shape) {
  std::vector<Expr> digits(shape.size());
  for (size_t d = shape.size(); d-- > 0;) {
    const LongType extent = std::max<LongType>(1, shape[d]);
    if (extent == 1) {
      digits[d] = g.c(0.0);
      continue;
    }
    digits[d] = indexRemainder(g, linear, extent);
    linear = indexQuotient(g, linear, extent);
  }
  return digits;
}

// Dense row-major weights of `shape`.
inline std::vector<LongType> rowMajorWeights(const std::vector<LongType>& shape) {
  std::vector<LongType> weights(shape.size(), 1);
  for (size_t d = shape.size(); d-- > 1;) weights[d - 1] = weights[d] * std::max<LongType>(1, shape[d]);
  return weights;
}

// Σ digits[d] · weights[d], skipping zero weights.
inline Expr indexCompose(ExprGraph& g, const std::vector<Expr>& digits, const std::vector<LongType>& weights) {
  Expr sum = g.c(0.0);
  for (size_t d = 0; d < digits.size(); ++d) {
    if (weights[d] == 0) continue;
    sum = sum + (weights[d] == 1 ? digits[d] : digits[d] * exactIndexLiteral(g, weights[d]));
  }
  return sum;
}

inline Expr indexMinimum(Expr a, Expr b) { return select(a < b, a, b); }

// 1 / 0 of a boolean.
inline Expr indexFlag(ExprGraph& g, Expr condition) { return select(condition, g.c(1.0), g.c(0.0)); }

// Whether every extent product stays inside the int32 range.
inline bool fitsInt32Positions(const std::vector<std::vector<LongType>>& shapes) {
  for (const auto& shape : shapes) {
    LongType count = 1;
    for (LongType extent : shape) {
      if (extent < 0 || (extent != 0 && count > std::numeric_limits<int32_t>::max() / extent)) return false;
      count *= extent;
    }
  }
  return true;
}

// The comparison type an ORDER key (or a compaction equality) runs in: the
// key's own exact domain. Narrow integers and BOOL compare in INT32, every
// floating key below DOUBLE in FLOAT32 (each converts exactly).
inline DataType orderCompareType(DataType key) {
  // Every float at 16 bits or wider (ElementTypeTable.h) takes its held-as
  // type; every >=32-bit integer stays itself; everything else (BOOL,
  // narrower integers, the two FP8 formats) compares in INT32.
  const ElementTypeInfo& info = elementTypeInfo(key);
  if (info.isFloat() && info.storageBits >= 16) return info.heldAs;
  if (info.isInteger() && info.valueBits >= 32) return key;
  return DataType::INT32;
}

inline KernelComputeType orderComparatorCompute(DataType key) {
  const DataType compare = orderCompareType(key);
  return compare == DataType::DOUBLE ? KernelComputeType::DOUBLE
         : compare == DataType::FLOAT32 ? KernelComputeType::NATIVE_FLOAT : KernelComputeType::INTEGRAL;
}

// ── the ORDER comparator ────────────────────────────────────────────────────

// ORDER's two expression domains are never merged: keys compare in their
// own compute type (OrderComparator::keyBefore), original positions in
// INT64 (OrderComparator::indexBefore). The structural combination
// "keyDecides ? keyBefore : indexBefore" is `combine`, over the three
// booleans each converted to an INT64 0/1 in the index region; `accumulate`
// adds one comparison to a running rank.
struct OrderBefore {
  OrderComparator comparator;
  ExprGraph combine;     // (decides01, keyBefore01, indexBefore01) -> before01
  ExprGraph accumulate;  // (count, before01) -> count + before01

  static OrderBefore of(bool descending, DataType key) {
    OrderBefore result;
    result.comparator = orderComesBeforeExpr(descending, orderComparatorCompute(key));
    {
      ExprGraph& g = result.combine;
      // decides01 is a stored boolean: its truth.
      g.setRoot(select(truthy(g.input(0)), g.input(1), g.input(2)));
    }
    {
      ExprGraph& g = result.accumulate;
      g.setRoot(g.input(0) + g.input(1));
    }
    return result;
  }

  void use(ProgramStageUse& use, DataType key) const {
    use.graph("ORDER keyBefore", comparator.keyBefore, 2, true, orderCompareType(key), key);
    use.graph("ORDER indexBefore", comparator.indexBefore, 2, true, DataType::INT64, DataType::INT64);
    use.graph("ORDER combine", combine, 3, false, DataType::INT64, DataType::INT64);
    use.graph("ORDER accumulate", accumulate, 2, false, DataType::INT64, DataType::INT64);
  }
};

// 1 when (a, ia) comes before (b, ib), else 0, in the index region: the
// comparator's key half in the key's compare region, its index half and the
// combination in INT64.
template <typename IndexRegion, typename KeyRegion, typename Value>
Value emitOrderComesBefore(IndexRegion& index, KeyRegion& keys, const OrderBefore& before, const Value& a,
                           const Value& ia, const Value& b, const Value& ib, const Value& one, const Value& zero,
                           const std::vector<LongType>& shape) {
  std::vector<uint8_t> boolean;
  const auto flags = keys.mapAll(before.comparator.keyBefore, {a, b}, shape, boolean);
  if (flags.size() != 2) THROW_EXCEPTION("ORDER keyBefore must yield keyDecides and keyBefore");
  const Value decides = index.select(flags[0], one, zero);
  const Value keyFirst = index.select(flags[1], one, zero);
  const Value indexFirst = index.select(index.map(before.comparator.indexBefore, {ia, ib}, shape), one, zero);
  return index.map(before.combine, {decides, keyFirst, indexFirst}, shape);
}

// ── top-k membership (in_top_k), shared by ORDER and COMPACTION ─────────────

// out[r] is true iff target t = targets[r] lies in [0, classes) and fewer
// than k elements of predictions row r come before (predictions[r, t], t)
// under the descending total order (top_k.h's topKRanksBefore).
struct TopKMembership {
  std::string reason;
  int predictions = -1, targets = -1, output = -1;
  DataType predictionType = DataType::UNKNOWN, targetType = DataType::UNKNOWN, outputType = DataType::UNKNOWN;
  LongType rows = 0, classes = 0, k = 0;
  bool alwaysFalse = false;  // no class, or k <= 0
  OrderBefore before;
  ExprGraph target;  // (r, t) -> [safe target, prediction position, valid01]
  ExprGraph other;   // (r, j) -> [prediction position, j]
  ExprGraph result;  // (rank, valid01) -> member01

  bool supported() const { return reason.empty(); }

  void use(ProgramStageUse& use) const {
    use.region(DataType::INT64, outputType);
    use.region(DataType::INT64, DataType::INT64);
    if (alwaysFalse) return;
    use.region(DataType::INT64, targetType);
    use.region(DataType::INT64, predictionType);
    use.take(targetType);
    use.take(predictionType);
    use.graph("top-k target", target, 2, false, DataType::INT64, DataType::INT64);
    use.graph("top-k candidate", other, 2, false, DataType::INT64, DataType::INT64);
    use.graph("top-k result", result, 2, false, DataType::INT64, DataType::INT64);
    before.use(use, predictionType);
  }
};

inline TopKMembership topKMembershipOf(int predictions, int targets, int output,
                                       const std::vector<LongType>& predictionShape, DataType predictionType,
                                       DataType targetType, DataType outputType, LongType k) {
  TopKMembership m;
  m.predictions = predictions;
  m.targets = targets;
  m.output = output;
  m.predictionType = predictionType;
  m.targetType = targetType;
  m.outputType = outputType;
  m.k = k;
  if (predictionShape.size() != 2) {
    m.reason = "top-k membership needs rank-2 predictions";
    return m;
  }
  if (!DataTypeUtils::isZ(targetType)) {
    m.reason = "top-k membership targets must be integral";
    return m;
  }
  m.rows = predictionShape[0];
  m.classes = predictionShape[1];
  m.alwaysFalse = m.classes <= 0 || k <= 0;
  m.before = OrderBefore::of(true, predictionType);
  {
    ExprGraph& g = m.target;
    const Expr r = g.input(0), t = g.input(1);
    const Expr valid = logicalAnd(t >= g.c(0.0), t < exactIndexLiteral(g, m.classes));
    const Expr safe = select(valid, t, g.c(0.0));
    g.setRoot(safe);
    g.addOutput(r * exactIndexLiteral(g, std::max<LongType>(1, m.classes)) + safe);
    g.addOutput(indexFlag(g, valid));
  }
  {
    ExprGraph& g = m.other;
    const Expr r = g.input(0), j = g.input(1);
    g.setRoot(r * exactIndexLiteral(g, std::max<LongType>(1, m.classes)) + j);
    g.addOutput(j + g.c(0.0));
  }
  {
    ExprGraph& g = m.result;
    // input 1 is target's validity flag (indexFlag, 0 / 1): its truth.
    g.setRoot(indexFlag(g, logicalAnd(truthy(g.input(1)), g.input(0) < exactIndexLiteral(g, k))));
  }
  return m;
}

// The membership of row `position`, in the output's storage.
template <typename Regions>
typename Regions::Value emitTopKMembership(Regions& r, const TopKMembership& m,
                                           const typename Regions::Value& position) {
  using Value = typename Regions::Value;
  const auto& shape = r.shape;
  auto index = r.at(DataType::INT64, DataType::INT64);
  auto stored = r.at(DataType::INT64, m.outputType);
  if (m.alwaysFalse) return stored.narrow(index.fill(shape, 0.0), m.outputType);
  auto targets = r.at(DataType::INT64, m.targetType);
  auto keys = r.at(DataType::INT64, m.predictionType);
  auto compare = r.at(orderCompareType(m.predictionType), m.predictionType);
  std::vector<uint8_t> boolean;
  const Value raw = targets.take(r.input(m.targets), position, shape, m.targetType);
  const Value target = targets.narrowFrom(raw, DataType::INT64, m.targetType);
  const auto at = index.mapAll(m.target, {position, target}, shape, boolean);
  const Value own =
      compare.widen(keys.take(r.input(m.predictions), at[1], shape, m.predictionType), m.predictionType);
  const Value one = index.fill(shape, 1.0), zero = index.fill(shape, 0.0);
  const auto rank = index.loop(m.classes, {zero}, [&](const std::vector<Value>& carried, const Value& round) {
    const auto candidate = index.mapAll(m.other, {position, index.broadcast(round, shape)}, shape, boolean);
    const Value key = compare.widen(keys.take(r.input(m.predictions), candidate[0], shape, m.predictionType),
                                    m.predictionType);
    const Value first =
        emitOrderComesBefore(index, compare, m.before, key, candidate[1], own, at[0], one, zero, shape);
    return std::vector<Value>{index.map(m.before.accumulate, {carried[0], first}, shape)};
  });
  return stored.narrow(index.map(m.result, {rank[0], at[2]}, shape), m.outputType);
}

// ── the ORDER program ───────────────────────────────────────────────────────

// The stages an ORDER program runs (their values are KernelStage::part).
// The order is a bitonic network over INT64 element indices, never over
// keys:
//   SEED    writes each line's identity permutation, padded to the network
//           width W (a power of two >= n) with indices >= n, which order
//           after every element, and the first round word;
//   STEP    one compare-exchange round: each position reads its own index
//           and its partner's, compares the keys TAKEn at those indices
//           (emitOrderComesBefore) and keeps the index its side of the pair
//           owns;
//   COPY    moves the round's indices back and advances the round word;
//   GATHER  writes output position i of a line from the i-th ordered index.
// One KernelStages::loops range repeats {STEP, COPY} L(L+1)/2 times
// (W = 2^L, ADR-0184 decision 3). (key, original index) under the
// comparator is a strict total order, so every sorting network yields the
// one permutation native's composite order defines. An unsorted top_k orders
// its k selected indices again, by index alone, through SELECT_SEED and a
// second {SELECT_STEP, SELECT_COPY} range of width nextPow2(k). A membership
// row (in_top_k) is one MEMBERSHIP stage.
enum class OrderStage : int {
  SEED = 0,
  GATHER = 1,
  MEMBERSHIP = 2,
  STEP = 3,
  COPY = 4,
  SELECT_SEED = 5,
  SELECT_STEP = 6,
  SELECT_COPY = 7
};

// The INT64 scratch every network stage binds, in this order
// (KernelStage::scratch {0, 1, 2}): the indices a round reads and writes,
// and the round word every position carries: log2(k) * 64 + log2(j) for the
// round's block distance k and pair distance j.
enum class OrderScratch : int { PING = 0, PONG = 1, ROUND = 2 };
constexpr int kOrderScratchCount = 3;

// One bitonic network over INT64 indices: `width` (W, a power of two)
// entries per line and `trips` = L(L+1)/2 compare-exchange rounds for
// W = 2^L. A round reads `from` and writes `to`; COPY moves `to` back into
// `from`, so the ordered indices end in `from`. `keyed`: the sort network,
// comparing (key, index) with padding indices last; otherwise the selection
// network, comparing indices alone.
struct OrderNetwork {
  LongType width = 1;
  LongType trips = 0;
  int from = static_cast<int>(OrderScratch::PING);
  int to = static_cast<int>(OrderScratch::PONG);
  bool keyed = true;
  ExprGraph step;     // (q, round) -> [partner position, ownsFirst01]
  ExprGraph advance;  // (round) -> [the next round]
  ExprGraph choose;   // keyed: (ownsFirst01, ownValid01, partnerValid01, partnerBefore01, own, partner) -> index;
                      // otherwise (ownsFirst01, own, partner) -> index
  int chooseInputs() const { return keyed ? 6 : 3; }
};

// What the dispatcher knows of the slot's operands, by kernel position.
struct OrderOperands {
  std::vector<std::vector<LongType>> inputShapes, outputShapes;
  std::vector<DataType> inputTypes, outputTypes;
  std::vector<char> outputOrders;
  // Kernel positions of the contract's plan sources / output slots (-1:
  // outside the slot).
  int key = -1, pair = -1, target = -1;
  std::vector<int> outputs;
};

struct OrderProgram {
  std::string reason;
  OrderKind kind = OrderKind::FULL_SORT;
  int keyInput = -1, pairInput = -1;
  int keyOutput = -1, pairOutput = -1, indexOutput = -1;
  DataType keyType = DataType::UNKNOWN, pairType = DataType::UNKNOWN, indexType = DataType::UNKNOWN;
  LongType lines = 0, length = 0, selected = 0;
  bool unsortedSelection = false;
  std::vector<LongType> gatherShape;
  OrderBefore before;
  OrderNetwork sort;          // the (key, index) network over every line
  OrderNetwork selection;     // an unsorted top_k's index network over its k selected entries
  ExprGraph seed;             // (q) -> [the identity index q mod the sort width]
  ExprGraph keyAt;            // (q, index) -> [key position of (line of q, clamped index), valid01]
  ExprGraph selectionSource;  // (q) -> [the sort-network position selection position q copies]
  ExprGraph selectionSeed;    // (q, sorted index) -> [that index, or the padding index n + i past k]
  ExprGraph gatherSource;     // (q) -> [the final network's position of output position q's index]
  ExprGraph gatherAddress;    // (q, index) -> [key position, pair position, index]
  TopKMembership membership;

  bool supported() const { return reason.empty(); }
  bool pairs() const { return pairInput >= 0; }
  bool indexes() const { return indexOutput >= 0; }
  // The entries every network scratch holds: each line at the sort width
  // (k <= n keeps the selection network inside it).
  LongType networkEntries() const { return lines * sort.width; }
  LongType sortPositions() const { return lines * sort.width; }
  LongType selectionPositions() const { return lines * selection.width; }
  // The network a stage runs, and the one whose `from` GATHER reads.
  const OrderNetwork& network(OrderStage stage) const {
    return stage == OrderStage::SELECT_SEED || stage == OrderStage::SELECT_STEP || stage == OrderStage::SELECT_COPY
               ? selection
               : sort;
  }
  const OrderNetwork& gatherNetwork() const { return unsortedSelection ? selection : sort; }
  LongType gatherElements() const {
    LongType count = 1;
    for (LongType extent : gatherShape) count *= extent;
    return count;
  }

  ProgramStageUse use(OrderStage stage) const {
    ProgramStageUse u;
    if (kind == OrderKind::IN_TOP_K) {
      membership.use(u);
      return u;
    }
    u.region(DataType::INT64, DataType::INT64);
    switch (stage) {
      case OrderStage::SEED:
        u.graph("ORDER seed", seed, 1, false, DataType::INT64, DataType::INT64);
        break;
      case OrderStage::STEP:
      case OrderStage::SELECT_STEP: {
        const OrderNetwork& net = network(stage);
        u.take(DataType::INT64);
        u.graph("ORDER step", net.step, 2, false, DataType::INT64, DataType::INT64);
        u.graph("ORDER choose", net.choose, net.chooseInputs(), false, DataType::INT64, DataType::INT64);
        if (net.keyed) {
          u.region(DataType::INT64, keyType);
          u.take(keyType);
          u.graph("ORDER key position", keyAt, 2, false, DataType::INT64, DataType::INT64);
          before.use(u, keyType);
        }
        break;
      }
      case OrderStage::COPY:
      case OrderStage::SELECT_COPY:
        u.take(DataType::INT64);
        u.graph("ORDER advance", network(stage).advance, 1, false, DataType::INT64, DataType::INT64);
        break;
      case OrderStage::SELECT_SEED:
        u.take(DataType::INT64);
        u.graph("ORDER selection source", selectionSource, 1, false, DataType::INT64, DataType::INT64);
        u.graph("ORDER selection seed", selectionSeed, 2, false, DataType::INT64, DataType::INT64);
        break;
      case OrderStage::GATHER:
        u.region(DataType::INT64, keyType);
        u.take(DataType::INT64);
        u.take(keyType);
        u.graph("ORDER gather source", gatherSource, 1, false, DataType::INT64, DataType::INT64);
        u.graph("ORDER gather position", gatherAddress, 2, false, DataType::INT64, DataType::INT64);
        if (pairs()) {
          u.region(DataType::INT64, pairType);
          u.take(pairType);
        }
        if (indexes()) u.region(DataType::INT64, indexType);
        break;
      case OrderStage::MEMBERSHIP:
        break;
    }
    return u;
  }
};

namespace order_templates {

// One sort line's axes: `whole` sorts every element of each operand in its
// own row-major order; otherwise `lineAxes` (ascending) form the line and
// the remaining axes enumerate lines row-major.
struct OrderLines {
  bool whole = true;
  std::vector<int> lineAxes;
};

inline void splitAxes(const std::vector<LongType>& shape, const OrderLines& lines, std::vector<LongType>& outer,
                      std::vector<LongType>& inner) {
  for (size_t a = 0; a < shape.size(); ++a) {
    const bool line = std::find(lines.lineAxes.begin(), lines.lineAxes.end(), static_cast<int>(a)) !=
                      lines.lineAxes.end();
    (line ? inner : outer).push_back(shape[a]);
  }
}

// The row-major position, in `shape`, of element `j` of line `line`.
inline Expr lineAddress(ExprGraph& g, const std::vector<LongType>& shape, const OrderLines& lines, Expr line,
                        Expr j) {
  if (lines.whole) return j + g.c(0.0);
  std::vector<LongType> outer, inner;
  splitAxes(shape, lines, outer, inner);
  const auto outerDigits = indexDigits(g, line, outer);
  const auto innerDigits = indexDigits(g, j, inner);
  const auto weights = rowMajorWeights(shape);
  Expr address = g.c(0.0);
  size_t o = 0, i = 0;
  for (size_t a = 0; a < shape.size(); ++a) {
    const bool inLine = std::find(lines.lineAxes.begin(), lines.lineAxes.end(), static_cast<int>(a)) !=
                        lines.lineAxes.end();
    const Expr digit = inLine ? innerDigits[i++] : outerDigits[o++];
    if (std::max<LongType>(1, shape[a]) == 1) continue;
    address = address + (weights[a] == 1 ? digit : digit * exactIndexLiteral(g, weights[a]));
  }
  return address;
}

// (line, position in line) of the row-major position `q` of `shape`.
inline std::pair<Expr, Expr> lineOf(ExprGraph& g, const std::vector<LongType>& shape, const OrderLines& lines,
                                    Expr q) {
  if (lines.whole) return {g.c(0.0), q};
  const auto digits = indexDigits(g, q, shape);
  std::vector<Expr> outerDigits, innerDigits;
  std::vector<LongType> outer, inner;
  for (size_t a = 0; a < shape.size(); ++a) {
    const bool inLine = std::find(lines.lineAxes.begin(), lines.lineAxes.end(), static_cast<int>(a)) !=
                        lines.lineAxes.end();
    (inLine ? innerDigits : outerDigits).push_back(digits[a]);
    (inLine ? inner : outer).push_back(shape[a]);
  }
  return {indexCompose(g, outerDigits, rowMajorWeights(outer)), indexCompose(g, innerDigits, rowMajorWeights(inner))};
}

inline LongType elementsOf(const std::vector<LongType>& shape) {
  LongType count = 1;
  for (LongType extent : shape) count *= extent;
  return count;
}

// More than one non-unit axis.
inline bool multiAxis(const std::vector<LongType>& shape) {
  int axes = 0;
  for (LongType extent : shape) axes += extent > 1 ? 1 : 0;
  return axes > 1;
}

// The widest network ORDER builds: a line's indices and every block distance
// a round shifts out (2^L for width 2^L) stay inside INT64; the positions
// (lines * width) are checked against INT64 separately.
constexpr LongType kOrderNetworkMaxWidth = LongType{1} << 61;

// The smallest power of two holding `entries` (1 <= entries <=
// kOrderNetworkMaxWidth) entries.
inline LongType networkWidth(LongType entries) {
  // The one derivation the plan and a runtime table word share (ruling 2babb1eb (i)).
  return derivedShapeWord(ShapeWordRule::NEXT_POW2, entries);
}

// A round word is levelK * kOrderRoundRadix + levelJ (OrderScratch::ROUND);
// both levels are at most 62. The first round, (k, j) = (2, 1), is levels
// (1, 0).
constexpr LongType kOrderRoundLevelBits = 6;
constexpr LongType kOrderRoundRadix = LongType{1} << kOrderRoundLevelBits;
constexpr LongType kOrderFirstRound = kOrderRoundRadix;

// The compare-exchange rounds of a bitonic network of `width` = 2^L
// entries: L(L+1)/2.
inline LongType networkTrips(LongType width) {
  // `width` is already a power of two, so its NEXT_POW2 is itself (derivedShapeWord, ruling 2babb1eb (i)).
  return derivedShapeWord(ShapeWordRule::BITONIC_ROUNDS, width);
}

}  // namespace order_templates

// The bitonic network over `width` entries per line (a power of two),
// reading `from` and writing `to` each round. A round's block distance k and
// pair distance j (both powers of two, carried as their levels in one round
// word): position i pairs with i ^ j, and the pair's lower position keeps the
// entry that comes first when i & k == 0 (an ascending block), the later one
// otherwise. ADVANCE halves j, or once j == 1 doubles k and restarts j at the
// old k: the first round is (2, 1), the last (width, 1). Shifts and bit
// operations, never divisions, decode the word and pick the pair: the word is
// a run-time value, and a run-time 64-bit divisor is the SPIR-V divide-chain
// miscompile class (ADR-0194 section 7).
inline OrderNetwork orderNetworkOf(LongType width, OrderScratch from, OrderScratch to, bool keyed) {
  using order_templates::kOrderRoundLevelBits;
  using order_templates::kOrderRoundRadix;
  OrderNetwork net;
  net.width = width;
  net.trips = order_templates::networkTrips(width);
  net.from = static_cast<int>(from);
  net.to = static_cast<int>(to);
  net.keyed = keyed;
  {
    ExprGraph& g = net.step;
    const Expr q = g.input(0), round = g.input(1);
    const Expr k = shiftLeft(g.c(1.0), shiftRight(round, g.c(static_cast<double>(kOrderRoundLevelBits))));
    const Expr j = shiftLeft(g.c(1.0), bitAnd(round, g.c(static_cast<double>(kOrderRoundRadix - 1))));
    const Expr line = indexQuotient(g, q, width);
    const Expr i = q - line * exactIndexLiteral(g, width);
    g.setRoot(line * exactIndexLiteral(g, width) + bitXor(i, j));
    const Expr lower = indexFlag(g, eq(bitAnd(i, j), g.c(0.0)));
    const Expr ascending = indexFlag(g, eq(bitAnd(i, k), g.c(0.0)));
    g.addOutput(indexFlag(g, eq(lower, ascending)));
  }
  {
    ExprGraph& g = net.advance;
    const Expr round = g.input(0);
    const Expr levelK = shiftRight(round, g.c(static_cast<double>(kOrderRoundLevelBits)));
    const Expr levelJ = bitAnd(round, g.c(static_cast<double>(kOrderRoundRadix - 1)));
    const Expr inner = levelJ > g.c(0.0);
    const Expr nextK = select(inner, levelK, levelK + g.c(1.0));
    const Expr nextJ = select(inner, levelJ - g.c(1.0), levelK);
    g.setRoot(nextK * g.c(static_cast<double>(kOrderRoundRadix)) + nextJ);
  }
  {
    ExprGraph& g = net.choose;
    if (keyed) {
      // A valid entry comes before a padding one, two padding entries order
      // by index, two valid ones by (key, index) (input 3).
      const Expr ownsFirst = g.input(0), ownValid = truthy(g.input(1)), partnerValid = truthy(g.input(2));
      const Expr own = g.input(4), partner = g.input(5);
      const Expr partnerFirst = select(partnerValid, select(ownValid, g.input(3), g.c(1.0)),
                                       select(ownValid, g.c(0.0), indexFlag(g, partner < own)));
      g.setRoot(select(eq(ownsFirst, partnerFirst), partner, own));
    } else {
      const Expr ownsFirst = g.input(0), own = g.input(1), partner = g.input(2);
      g.setRoot(select(eq(ownsFirst, indexFlag(g, partner < own)), partner, own));
    }
  }
  return net;
}

// The ORDER program of a decoded contract. Native association is the
// composite (key, original index) total order (top_k.h's
// legacySortComesBefore / topKRanksBefore), a strict total order within a
// line, so the network's permutation is unique and every output position is
// written from exactly one element.
//
// A single-operand sort of floating keys is exact: native keeps
// equal-comparing keys (signed zeros, NaN payloads) in their logical input
// order on every artifact -- CPU's std::stable_sort (specials_single.hpp
// sortInLegacyOrder), CUDA's Key kernels carrying the original index for the
// full sort, and its odd-even TAD kernel breaking ties by logical position
// (loops/cuda/specials) -- which is the composite order's original-index
// tie-break.
// Declined, each with its reason: a single-operand sort whose output is
// F-ordered over more than one axis (native sorts that buffer in memory
// order), and a paired TAD sort whose companion shape differs from the key's.
inline OrderProgram orderProgramOf(const OrderContract& c, const OrderOperands& operands) {
  using namespace order_templates;
  OrderProgram p;
  auto reject = [&](const std::string& why) {
    p.reason = why;
    return p;
  };
  if (!c.supported()) return reject(c.reason);
  p.kind = c.kind;
  const bool pair = c.kind == OrderKind::PAIR_SORT || c.kind == OrderKind::PAIR_TAD_SORT;
  const bool tad = c.kind == OrderKind::TAD_SORT || c.kind == OrderKind::PAIR_TAD_SORT;
  const bool top = c.kind == OrderKind::TOP_K;
  if (operands.key < 0) return reject("the ORDER key is not a kernel input");
  const auto inputShape = [&](int input) -> const std::vector<LongType>& {
    return operands.inputShapes.at(static_cast<size_t>(input));
  };
  if (c.kind == OrderKind::IN_TOP_K) {
    if (operands.target < 0 || operands.outputs.empty() || operands.outputs[0] < 0)
      return reject("in_top_k targets and output must be kernel operands");
    p.membership = topKMembershipOf(operands.key, operands.target, operands.outputs[0], inputShape(operands.key),
                                    operands.inputTypes.at(static_cast<size_t>(operands.key)),
                                    operands.inputTypes.at(static_cast<size_t>(operands.target)),
                                    operands.outputTypes.at(static_cast<size_t>(operands.outputs[0])), c.k);
    if (!p.membership.supported()) return reject(p.membership.reason);
    return p;
  }
  const int expectedOutputs = pair || top ? 2 : 1;
  if (static_cast<int>(operands.outputs.size()) != expectedOutputs)
    return reject("ORDER outputs do not match the contract");
  for (int output : operands.outputs)
    if (output < 0) return reject("an ORDER output is not a kernel output");
  p.keyInput = operands.key;
  p.keyType = operands.inputTypes.at(static_cast<size_t>(p.keyInput));
  const auto& keyShape = inputShape(p.keyInput);
  const int keyInputPosition = pair ? c.row->orderArgs.keyInput : 0;
  if (pair) {
    if (operands.pair < 0) return reject("the paired ORDER operand is not a kernel input");
    p.pairInput = operands.pair;
    p.pairType = operands.inputTypes.at(static_cast<size_t>(p.pairInput));
    p.keyOutput = operands.outputs.at(static_cast<size_t>(keyInputPosition));
    p.pairOutput = operands.outputs.at(static_cast<size_t>(1 - keyInputPosition));
  } else {
    p.keyOutput = operands.outputs.at(0);
    if (top) {
      p.indexOutput = operands.outputs.at(1);
      p.indexType = operands.outputTypes.at(static_cast<size_t>(p.indexOutput));
    }
  }
  if (!pair && !top) {
    // The line's own element order: the whole array for FULL_SORT, the TAD
    // axes for TAD_SORT. Native walks an F-ordered line in memory order.
    const auto& out = operands.outputShapes.at(static_cast<size_t>(p.keyOutput));
    std::vector<LongType> line;
    if (tad) {
      for (int axis : c.dims)
        if (axis >= 0 && axis < static_cast<int>(out.size())) line.push_back(out[static_cast<size_t>(axis)]);
    } else {
      line = out;
    }
    if (operands.outputOrders.at(static_cast<size_t>(p.keyOutput)) == 'f' && multiAxis(line))
      return reject("native single-operand sort walks an F-ordered line in memory order");
  }
  if (c.kind == OrderKind::PAIR_TAD_SORT && inputShape(p.pairInput) != keyShape)
    return reject("paired TAD sort lines need equal key and companion shapes");

  OrderLines lines;
  if (tad || top) {
    lines.whole = false;
    lines.lineAxes = c.dims;
  }
  std::vector<LongType> outer, inner;
  if (lines.whole) {
    p.lines = 1;
    p.length = elementsOf(keyShape);
  } else {
    splitAxes(keyShape, lines, outer, inner);
    p.lines = elementsOf(outer);
    p.length = elementsOf(inner);
  }
  if (p.lines <= 0 || p.length <= 0) return reject("an empty ORDER operand has no element to place");
  p.selected = top ? static_cast<LongType>(c.k) : p.length;
  p.unsortedSelection = top && !c.sorted;
  p.gatherShape = operands.outputShapes.at(static_cast<size_t>(p.keyOutput));
  if (p.gatherElements() != p.lines * p.selected) return reject("the ORDER output does not hold its selected lines");
  if (pair && elementsOf(operands.outputShapes.at(static_cast<size_t>(p.pairOutput))) != p.gatherElements())
    return reject("the paired ORDER outputs differ in length");
  if (top && operands.outputShapes.at(static_cast<size_t>(p.indexOutput)) != p.gatherShape)
    return reject("top_k values and indices differ in shape");
  if (!DataTypeUtils::isZ(p.indexType) && top) return reject("top_k indices must be integral");
  p.before = OrderBefore::of(top ? true : c.descending, p.keyType);
  // top_k.cpp:51-52: native requires 0 < k <= the line's length.
  if (top && (p.selected <= 0 || p.selected > p.length))
    return reject("top_k selects " + std::to_string(p.selected) + " of a line of " + std::to_string(p.length) +
                  " elements");

  const LongType n = p.length;
  if (n > kOrderNetworkMaxWidth)
    return reject("an ORDER line of " + std::to_string(n) + " elements exceeds the widest network");
  const LongType width = networkWidth(n);
  if (p.lines > std::numeric_limits<LongType>::max() / width)
    return reject("the ORDER network's positions overflow INT64");
  p.sort = orderNetworkOf(width, OrderScratch::PING, OrderScratch::PONG, true);
  if (p.unsortedSelection)
    p.selection = orderNetworkOf(networkWidth(p.selected), OrderScratch::PONG, OrderScratch::PING, false);
  {
    ExprGraph& g = p.seed;
    const Expr q = g.input(0);
    g.setRoot(q - indexQuotient(g, q, width) * exactIndexLiteral(g, width));
  }
  {
    ExprGraph& g = p.keyAt;
    const Expr q = g.input(0), entry = g.input(1);
    const Expr valid = entry < exactIndexLiteral(g, n);
    g.setRoot(lineAddress(g, keyShape, lines, indexQuotient(g, q, width), select(valid, entry, g.c(0.0))));
    g.addOutput(indexFlag(g, valid));
  }
  if (p.unsortedSelection) {
    // Selection entry i < k of a line is the line's i-th sorted index; every
    // later entry pads with the index n + i, which orders after all of them.
    const LongType selectionWidth = p.selection.width;
    {
      ExprGraph& g = p.selectionSource;
      const Expr q = g.input(0);
      const Expr line = indexQuotient(g, q, selectionWidth);
      const Expr i = q - line * exactIndexLiteral(g, selectionWidth);
      g.setRoot(line * exactIndexLiteral(g, width) + select(i < exactIndexLiteral(g, p.selected), i, g.c(0.0)));
    }
    {
      ExprGraph& g = p.selectionSeed;
      const Expr q = g.input(0), sorted = g.input(1);
      const Expr i = q - indexQuotient(g, q, selectionWidth) * exactIndexLiteral(g, selectionWidth);
      g.setRoot(select(i < exactIndexLiteral(g, p.selected), sorted, exactIndexLiteral(g, n) + i));
    }
  }
  // Output position q: (line, i), i its position in the output line.
  const LongType gatherWidth = p.gatherNetwork().width;
  const auto lineAndPosition = [&](ExprGraph& g, Expr q) -> std::pair<Expr, Expr> {
    if (!top) return lineOf(g, p.gatherShape, lines, q);
    const Expr line = indexQuotient(g, q, p.selected);
    return {line, q - line * exactIndexLiteral(g, p.selected)};
  };
  {
    ExprGraph& g = p.gatherSource;
    const auto at = lineAndPosition(g, g.input(0));
    g.setRoot(at.first * exactIndexLiteral(g, gatherWidth) + at.second);
  }
  {
    ExprGraph& g = p.gatherAddress;
    const Expr q = g.input(0), entry = g.input(1);
    const Expr line = lineAndPosition(g, q).first;
    const Expr safe = select(entry < exactIndexLiteral(g, n), entry, g.c(0.0));
    g.setRoot(lineAddress(g, keyShape, lines, line, safe));
    g.addOutput(pair ? lineAddress(g, inputShape(p.pairInput), lines, line, safe) : g.c(0.0));
    g.addOutput(entry + g.c(0.0));
  }
  return p;
}

namespace order_templates {

inline int scratchId(OrderScratch scratch) { return static_cast<int>(scratch); }

// INT64 entry `at` of network scratch `scratch`.
template <typename Regions, typename IndexRegion>
typename Regions::Value scratchEntry(Regions& r, IndexRegion& index, int scratch,
                                     const typename Regions::Value& at) {
  return index.widen(index.take(r.scratch(scratch), at, r.shape, DataType::INT64), DataType::INT64);
}

// The round word every network position starts from: (k, j) = (2, 1).
template <typename Regions, typename IndexRegion>
void appendFirstRound(Regions& r, IndexRegion& index, std::vector<std::pair<int, typename Regions::Value>>& stores) {
  stores.push_back({scratchId(OrderScratch::ROUND),
                    index.narrow(index.fill(r.shape, static_cast<double>(kOrderFirstRound)), DataType::INT64)});
}

}  // namespace order_templates

// SEED: sort-network entry `position` (line-major: line * W + i) holds i,
// with the first round's words. Every store is (stage-local scratch, INT64
// value at the stage's own position).
template <typename Regions>
std::vector<std::pair<int, typename Regions::Value>> emitOrderSeed(Regions& r, const OrderProgram& p,
                                                                   const typename Regions::Value& position) {
  using Value = typename Regions::Value;
  auto index = r.at(DataType::INT64, DataType::INT64);
  const Value entry = index.map(p.seed, {position}, r.shape);
  std::vector<std::pair<int, Value>> stores{{p.sort.from, index.narrow(entry, DataType::INT64)}};
  order_templates::appendFirstRound(r, index, stores);
  return stores;
}

// STEP: one compare-exchange round of `net` at `position`: the index the
// position's side of its pair owns, for `net.to`.
template <typename Regions>
typename Regions::Value emitOrderStep(Regions& r, const OrderProgram& p, const OrderNetwork& net,
                                      const typename Regions::Value& position) {
  using Value = typename Regions::Value;
  using order_templates::scratchEntry;
  using order_templates::scratchId;
  const auto& shape = r.shape;
  auto index = r.at(DataType::INT64, DataType::INT64);
  std::vector<uint8_t> boolean;
  const Value round = scratchEntry(r, index, scratchId(OrderScratch::ROUND), position);
  const auto pairing = index.mapAll(net.step, {position, round}, shape, boolean);
  const Value own = scratchEntry(r, index, net.from, position);
  const Value partner = scratchEntry(r, index, net.from, pairing[0]);
  if (!net.keyed) return index.narrow(index.map(net.choose, {pairing[1], own, partner}, shape), DataType::INT64);
  auto keys = r.at(DataType::INT64, p.keyType);
  auto compare = r.at(orderCompareType(p.keyType), p.keyType);
  const auto ownAt = index.mapAll(p.keyAt, {position, own}, shape, boolean);
  const auto partnerAt = index.mapAll(p.keyAt, {position, partner}, shape, boolean);
  const Value ownKey = compare.widen(keys.take(r.input(p.keyInput), ownAt[0], shape, p.keyType), p.keyType);
  const Value partnerKey = compare.widen(keys.take(r.input(p.keyInput), partnerAt[0], shape, p.keyType), p.keyType);
  const Value one = index.fill(shape, 1.0), zero = index.fill(shape, 0.0);
  const Value partnerFirst =
      emitOrderComesBefore(index, compare, p.before, partnerKey, partner, ownKey, own, one, zero, shape);
  return index.narrow(index.map(net.choose, {pairing[1], ownAt[1], partnerAt[1], partnerFirst, own, partner}, shape),
                      DataType::INT64);
}

// COPY: the round's index back into `net.from`, and the next round word.
template <typename Regions>
std::vector<std::pair<int, typename Regions::Value>> emitOrderCopy(Regions& r, const OrderNetwork& net,
                                                                   const typename Regions::Value& position) {
  using Value = typename Regions::Value;
  using order_templates::scratchEntry;
  using order_templates::scratchId;
  auto index = r.at(DataType::INT64, DataType::INT64);
  const Value round = scratchEntry(r, index, scratchId(OrderScratch::ROUND), position);
  const Value next = index.map(net.advance, {round}, r.shape);
  return std::vector<std::pair<int, Value>>{
      {net.from, index.narrow(scratchEntry(r, index, net.to, position), DataType::INT64)},
      {scratchId(OrderScratch::ROUND), index.narrow(next, DataType::INT64)}};
}

// SELECT_SEED: selection-network entry `position` holds its line's i-th
// sorted index (i < k) or the padding index n + i, with the first round's
// words.
template <typename Regions>
std::vector<std::pair<int, typename Regions::Value>> emitOrderSelectionSeed(Regions& r, const OrderProgram& p,
                                                                            const typename Regions::Value& position) {
  using Value = typename Regions::Value;
  auto index = r.at(DataType::INT64, DataType::INT64);
  const Value source = index.map(p.selectionSource, {position}, r.shape);
  const Value sorted = order_templates::scratchEntry(r, index, p.sort.from, source);
  const Value entry = index.map(p.selectionSeed, {position, sorted}, r.shape);
  std::vector<std::pair<int, Value>> stores{{p.selection.from, index.narrow(entry, DataType::INT64)}};
  order_templates::appendFirstRound(r, index, stores);
  return stores;
}

// GATHER: every output of position `position`, (kernel output, value in
// that output's storage), from the line's ordered index at the position.
template <typename Regions>
std::vector<std::pair<int, typename Regions::Value>> emitOrderGather(Regions& r, const OrderProgram& p,
                                                                     const typename Regions::Value& position) {
  using Value = typename Regions::Value;
  const auto& shape = r.shape;
  auto index = r.at(DataType::INT64, DataType::INT64);
  auto keys = r.at(DataType::INT64, p.keyType);
  std::vector<uint8_t> boolean;
  const Value source = index.map(p.gatherSource, {position}, shape);
  const Value entry = order_templates::scratchEntry(r, index, p.gatherNetwork().from, source);
  const auto at = index.mapAll(p.gatherAddress, {position, entry}, shape, boolean);
  std::vector<std::pair<int, Value>> outputs{{p.keyOutput, keys.take(r.input(p.keyInput), at[0], shape, p.keyType)}};
  if (p.pairs())
    outputs.push_back(
        {p.pairOutput, r.at(DataType::INT64, p.pairType).take(r.input(p.pairInput), at[1], shape, p.pairType)});
  if (p.indexes()) outputs.push_back({p.indexOutput, r.at(DataType::INT64, p.indexType).narrow(at[2], p.indexType)});
  return outputs;
}

}  // namespace kernelspec
}  // namespace sd
#endif
