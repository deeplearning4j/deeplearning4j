/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_COMPACTIONTEMPLATES_H
#define LIBND4J_KERNELSPEC_COMPACTIONTEMPLATES_H

#include <graph/kernelspec/CoordinateCompactionContract.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/KernelLaneTables.h>
#include <graph/kernelspec/OrderTemplates.h>

#include <algorithm>
#include <limits>
#include <string>
#include <utility>
#include <vector>

// The central COMPACTION program (ADR-0144): where / where_np coordinates,
// unique, unique_with_counts, listdiff, their count-only forms, where_np's
// replacement form, the selection forms of where / where_np, and in_top_k.
//
// A compaction is a sequence of position stages over INT64 scratch:
//
//   FLAGS      flag[i] = 1 when item i is kept, else 0            -> scratch 0
//   SCAN_SEED  e[i] = i > 0 ? flag[i - 1] : 0, i in [0, length]
//   SCAN_STEP  s = 0 .. S-1: e[i] += i >= 2^s ? e[i - 2^s] : 0     (Hillis-Steele)
//              -- after the last step scratch 1 holds the exclusive prefix,
//              prefix[length] the kept count (compactionTotalScratch)
//   GATHER     output position o reads the kept item whose prefix is o: the
//              smallest i with prefix[i + 1] > o, by binary search
//   INVERSE    unique's inverse index: prefix[first equal item]
//   COUNT      the count-only forms' scalar: prefix[length]
//   REPLACE    where_np's replacement: kept items take y[prefix[i]]
//
// Every stage writes only its own position (an output element or a scratch
// element); the kept item of an output position is found by the gather that
// owns it, never by a store at a data-dependent position. The selection forms
// and in_top_k are one SELECT or MEMBERSHIP stage with no scratch.
//
// A data-dependent output (where's coordinates, unique's values and counts,
// listdiff's values and indices) is written at its ADR-0144 upper bound: the
// program is admitted only when the dispatch describes that output at the
// bound widenCompactionContractToUpperBound gives, so its addressing never
// depends on the kept count. Positions past the count hold the gather of the
// last item and are cut off by the count readback.
//
// The programs use OrderTemplates.h's region concept.

namespace sd {
namespace kernelspec {

enum class CompactionPart : int {
  FLAGS = 0,
  SCAN_SEED,
  SCAN_STEP,
  GATHER,
  INVERSE,
  COUNT,
  SELECT,
  MEMBERSHIP,
  REPLACE,
  NMS,
  NMS_RANK
};

// KernelStage::part of a compaction stage: the part and its argument (the
// SCAN_STEP index).
constexpr int kCompactionPartStride = 1 << 16;
inline int compactionPartCode(CompactionPart part, int argument = 0) {
  return static_cast<int>(part) * kCompactionPartStride + argument;
}
inline CompactionPart compactionPartOf(int code) { return static_cast<CompactionPart>(code / kCompactionPartStride); }
inline int compactionPartArgument(int code) { return code % kCompactionPartStride; }

// The kept count's scratch element: buffer 1 (the final prefix), element
// conditionLength (or element 0 for NON_MAX_SUPPRESSION). The selection forms
// and in_top_k publish no count.
struct CompactionTotalScratch {
  bool valid = false;
  int buffer = -1;
  LongType element = 0;
};

inline CompactionTotalScratch compactionTotalScratch(const CoordinateCompactionContract& c) {
  using Kind = KernelSpec::CompactionKind;
  CompactionTotalScratch result;
  if (!c.ok()) return result;
  if (c.kind == Kind::IN_TOP_K || c.rowSelection || c.broadcastSelection) return result;
  if (c.kind == Kind::NON_MAX_SUPPRESSION) {
    result.valid = true;
    result.buffer = 1;
    result.element = 0;
    return result;
  }
  result.valid = true;
  result.buffer = 1;
  result.element = c.conditionLength;
  return result;
}

// Whether binary64 holds every value of `type` exactly: BOOL, a float format
// whose exponent and fraction fit binary64's 11 and 52 bits, or an integer
// whose magnitude fits binary64's 53-bit significand. A conversion to DOUBLE
// and back then returns every non-NaN value unchanged.
inline bool doubleHoldsEvery(DataType type) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  if (info.isBool()) return true;
  if (info.isFloat()) return info.exponentBits <= 11 && info.mantissaBits <= 52;
  if (info.isInteger()) return info.valueBits - (info.isUnsignedInteger() ? 0 : 1) <= 53;
  return false;
}

// One value a compaction stage writes: kernel output `target`, or (scratch)
// the stage's local scratch `target`, both at the stage's own position.
template <typename Value>
struct CompactionStore {
  bool scratch = false;
  int target = 0;
  Value value;
};

struct CompactionProgram {
  using Kind = KernelSpec::CompactionKind;
  std::string reason;
  CoordinateCompactionContract c;
  enum class Form { MEMBERSHIP, SELECT, REPLACE, COUNT, GATHER, NMS } form = Form::GATHER;
  LongType length = 0;
  int scanSteps = 0;
  LongType gatherRows = 0;
  DataType keyType = DataType::UNKNOWN;   // FLAGS' compared / tested operand
  DataType diffType = DataType::UNKNOWN;  // listdiff's exclusion operand
  bool throughDouble = false;             // listdiff's e<double> round trip of a written value
  // The same round trip on FLAGS' equality key, only where DOUBLE cannot hold every key value
  // (doubleHoldsEvery): elsewhere static_cast<T>((double)x) is x for every non-NaN x and NaN
  // equals nothing either way, so native's FirstIndex match in T is unchanged without it.
  bool keyThroughDouble = false;

  // shared INT64 graphs
  ExprGraph accumulate;  // (a, b) -> a + b
  ExprGraph isZero;      // (v) -> v == 0
  ExprGraph nonZero;     // (v) -> v != 0
  ExprGraph truth;       // (x) -> truthy(x): x's native bool conversion, in x's compare type
  ExprGraph equal;       // (a, b) -> a == b, in the key's compare type
  ExprGraph round;       // (p, j) -> [j, j < p]
  ExprGraph pairCount;   // (count, match01, before01) -> count + match01 * before01
  ExprGraph seed;        // (i) -> [max(i - 1, 0), i > 0]
  std::vector<ExprGraph> steps;  // (i) -> [i, i >= 2^s ? i - 2^s : 0, i >= 2^s]
  ExprGraph total;       // (p) -> length
  ExprGraph gatherRow;   // (q) -> [kept position o, coordinate axis]
  ExprGraph searchMid;   // (lo, hi) -> [min(mid + 1, length), mid]
  ExprGraph searchStep;  // (lo, hi, mid, prefix, o) -> [lo', hi']
  ExprGraph item;        // (lo) -> min(lo, max(length - 1, 0))
  ExprGraph digits;      // (item, axis) -> [coordinate on axis, coordinate 0 .. rank - 1]
  ExprGraph first;       // (first, j, p, match01) -> the first equal j <= p, else first
  ExprGraph replace;     // (p, prefix) -> [p, replacement position]
  ExprGraph selectAt;    // (q) -> [condition, x, y positions]
  int searchRounds = 0;
  TopKMembership membership;

  struct NmsGraphs {
    DataType workType = DataType::FLOAT32;
    ExprGraph isCand;        // (score, scoreThr) -> 0/1
    ExprGraph rankStep;      // (candI, si, i, candJ, sj, j, rank) -> nextRank
    ExprGraph orderVal;      // (cand, i) -> cand ? i : -1
    ExprGraph clampCap;      // (maxOut, outCap) -> min(max(maxOut, 0), outCap)
    ExprGraph candActive;    // (candIdx, numSel, effCap) -> 0/1
    ExprGraph iou;           // (ay1, ax1, ay2, ax2, by1, bx1, by2, bx2) -> IoU
    ExprGraph suppressStep;  // (keep, k, numSel, sim, overlapThr) -> nextKeep
    ExprGraph selectIf;      // (flag, a, b) -> flag > 0.5 ? a : b
    ExprGraph add1If;        // (flag, a) -> flag > 0.5 ? a + 1 : a
    ExprGraph inRange;       // (k, numSel) -> k < numSel ? 1 : 0
    ExprGraph stepInc;       // (v) -> v + 1
    ExprGraph flagToBool;    // (flag) -> bool(flag > 0.5)
  } nms;

  bool supported() const { return reason.empty(); }

  ProgramStageUse use(CompactionPart part, int argument) const {
    ProgramStageUse u;
    if (part == CompactionPart::NMS_RANK) {
      const DataType w = nms.workType;
      u.graph("nms isCand", nms.isCand, 2, false, w, w);
      u.graph("nms rankStep", nms.rankStep, 7, false, w, w);
      u.graph("nms orderVal", nms.orderVal, 2, false, w, w);
      u.graph("nms stepInc", nms.stepInc, 1, false, w, w);
      return u;
    }
    if (part == CompactionPart::NMS) {
      const DataType w = nms.workType;
      u.graph("nms clampCap", nms.clampCap, 2, false, w, w);
      u.graph("nms candActive", nms.candActive, 3, false, w, w);
      if (c.nmsVariant != 2) u.graph("nms iou", nms.iou, 8, false, w, w);
      u.graph("nms suppressStep", nms.suppressStep, 5, false, w, w);
      u.graph("nms selectIf", nms.selectIf, 3, false, w, w);
      u.graph("nms add1If", nms.add1If, 2, false, w, w);
      u.graph("nms inRange", nms.inRange, 2, false, w, w);
      u.graph("nms stepInc", nms.stepInc, 1, false, w, w);
      u.graph("nms flagToBool", nms.flagToBool, 1, true, w, w);
      return u;
    }
    const auto& types = c.outputTypes;
    auto index = [&](DataType storage) { u.region(DataType::INT64, storage); };
    index(DataType::INT64);
    switch (part) {
      case CompactionPart::MEMBERSHIP:
        membership.use(u);
        break;
      case CompactionPart::SELECT:
        index(types.at(0));
        u.graph("compaction selection address", selectAt, 1, false, DataType::INT64, DataType::INT64);
        u.graph("compaction condition truth", truth, 1, true, orderCompareType(c.inputTypes.at(0)), c.inputTypes.at(0));
        index(c.inputTypes.at(0));
        u.take(c.inputTypes.at(0));
        u.take(types.at(0));
        break;
      case CompactionPart::FLAGS:
        u.take(keyType);
        index(keyType);
        if (c.kind == Kind::WHERE_COORDINATES || c.kind == Kind::WHERE_NP) {
          u.graph("compaction condition truth", truth, 1, true, orderCompareType(keyType), keyType);
          break;
        }
        u.graph("compaction round", round, 2, false, DataType::INT64, DataType::INT64);
        u.graph("compaction count", pairCount, 3, false, DataType::INT64, DataType::INT64);
        u.graph("compaction kept", isZero, 1, true, DataType::INT64, DataType::INT64);
        if (c.kind == Kind::LIST_DIFF) {
          u.take(diffType);
          index(diffType);
          u.graph("compaction equality", equal, 2, true, orderCompareType(diffType), diffType);
          if (keyThroughDouble) u.region(DataType::DOUBLE, keyType);
        } else {
          u.graph("compaction equality", equal, 2, true, orderCompareType(keyType), keyType);
        }
        break;
      case CompactionPart::SCAN_SEED:
        u.take(DataType::INT64);
        u.graph("compaction scan seed", seed, 1, false, DataType::INT64, DataType::INT64);
        break;
      case CompactionPart::SCAN_STEP:
        u.take(DataType::INT64);
        u.graph("compaction scan step", steps.at(static_cast<size_t>(argument)), 1, false, DataType::INT64,
                DataType::INT64);
        u.graph("compaction scan add", accumulate, 2, false, DataType::INT64, DataType::INT64);
        break;
      case CompactionPart::COUNT:
        u.take(DataType::INT64);
        index(types.at(0));
        u.graph("compaction total", total, 1, false, DataType::INT64, DataType::INT64);
        break;
      case CompactionPart::REPLACE:
        u.take(DataType::INT64);
        u.take(c.inputTypes.at(1));
        u.take(c.inputTypes.at(2));
        index(types.at(0));
        u.graph("compaction replacement address", replace, 2, false, DataType::INT64, DataType::INT64);
        u.graph("compaction kept", nonZero, 1, true, DataType::INT64, DataType::INT64);
        break;
      case CompactionPart::INVERSE:
        u.take(DataType::INT64);
        u.take(keyType);
        index(keyType);
        index(types.at(1));
        u.graph("compaction round", round, 2, false, DataType::INT64, DataType::INT64);
        u.graph("compaction equality", equal, 2, true, orderCompareType(keyType), keyType);
        u.graph("compaction first equal", first, 4, false, DataType::INT64, DataType::INT64);
        break;
      case CompactionPart::GATHER:
        u.take(DataType::INT64);
        u.graph("compaction gather row", gatherRow, 1, false, DataType::INT64, DataType::INT64);
        u.graph("compaction search midpoint", searchMid, 2, false, DataType::INT64, DataType::INT64);
        u.graph("compaction search step", searchStep, 5, false, DataType::INT64, DataType::INT64);
        u.graph("compaction kept item", item, 1, false, DataType::INT64, DataType::INT64);
        for (DataType type : types) index(type);
        if (c.kind == Kind::WHERE_COORDINATES || c.kind == Kind::WHERE_NP) {
          u.graph("compaction coordinates", digits, 2, false, DataType::INT64, DataType::INT64);
          break;
        }
        u.take(keyType);
        index(keyType);
        if (c.kind == Kind::UNIQUE_COUNTS) {
          u.graph("compaction round", round, 2, false, DataType::INT64, DataType::INT64);
          u.graph("compaction equality", equal, 2, true, orderCompareType(keyType), keyType);
          u.graph("compaction count", accumulate, 2, false, DataType::INT64, DataType::INT64);
        }
        if (c.kind == Kind::LIST_DIFF && throughDouble) u.region(DataType::DOUBLE, keyType);
        break;
      case CompactionPart::NMS:
      case CompactionPart::NMS_RANK:
        break;
    }
    return u;
  }
};

namespace compaction_templates {

inline LongType elements(const std::vector<LongType>& shape) {
  LongType count = 1;
  for (LongType extent : shape) count *= extent;
  return count;
}

// The position, in `from` (right-aligned against `to`), of the element the
// output digits address; a unit extent broadcasts.
inline Expr broadcastPosition(ExprGraph& g, const std::vector<Expr>& outputDigits, const std::vector<LongType>& to,
                              const std::vector<LongType>& from) {
  std::vector<Expr> digits;
  for (size_t d = 0; d < from.size(); ++d)
    digits.push_back(from[d] == 1 ? g.c(0.0) : outputDigits[to.size() - from.size() + d]);
  return indexCompose(g, digits, rowMajorWeights(from));
}

// The number of Hillis-Steele doublings that cover `count` positions.
inline int doublingsOver(LongType count) {
  int steps = 0;
  while (count > 1 && (LongType{1} << steps) < count) ++steps;
  return steps;
}

}  // namespace compaction_templates

// The program of a decoded contract. `c.outputShapes` are the extents the
// dispatch describes (its kernel's store bounds).
inline CompactionProgram compactionProgramOf(const CoordinateCompactionContract& contract) {
  using Kind = KernelSpec::CompactionKind;
  using namespace compaction_templates;
  CompactionProgram p;
  auto reject = [&](const std::string& why) {
    p.reason = why;
    return p;
  };
  if (!contract.ok()) return reject(contract.reason);
  p.c = contract;
  const auto& c = p.c;
  p.length = c.conditionLength;
  if (p.length < 0 || p.length > std::numeric_limits<LongType>::max() / 4)
    return reject("the compaction length does not fit the INT64 prefix");
  {
    ExprGraph& g = p.accumulate;
    g.setRoot(g.input(0) + g.input(1));
  }
  {
    ExprGraph& g = p.isZero;
    g.setRoot(eq(g.input(0), g.c(0.0)));
  }
  {
    ExprGraph& g = p.nonZero;
    g.setRoot(ne(g.input(0), g.c(0.0)));
  }
  {
    // The condition's native bool conversion (where's `cond != (C)0` truth),
    // not a count comparison like isZero / nonZero above.
    ExprGraph& g = p.truth;
    g.setRoot(truthy(g.input(0)));
  }
  {
    ExprGraph& g = p.equal;
    g.setRoot(eq(g.input(0), g.input(1)));
  }
  {
    ExprGraph& g = p.round;
    const Expr position = g.input(0), j = g.input(1);
    g.setRoot(j + g.c(0.0));
    g.addOutput(j < position);
  }
  {
    ExprGraph& g = p.pairCount;
    g.setRoot(g.input(0) + g.input(1) * g.input(2));
  }

  if (c.kind == Kind::IN_TOP_K) {
    p.form = CompactionProgram::Form::MEMBERSHIP;
    p.membership = topKMembershipOf(0, 1, 0, c.inputShapes.at(0), c.inputTypes.at(0), c.inputTypes.at(1),
                                    c.outputTypes.at(0), c.k);
    if (!p.membership.supported()) return reject(p.membership.reason);
    return p;
  }
  if (c.kind == Kind::NON_MAX_SUPPRESSION) {
    p.form = CompactionProgram::Form::NMS;
    p.nms.workType = c.inputTypes.at(0) == DataType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32;
    const bool isV2 = c.nmsVariant == 0;
    {
      ExprGraph& g = p.nms.isCand;
      const Expr s = g.input(0), thr = g.input(1);
      g.setRoot(select(isV2 ? (s >= thr) : (s > thr), g.c(1.0), g.c(0.0)));
    }
    {
      ExprGraph& g = p.nms.rankStep;
      const Expr candI = g.input(0), si = g.input(1), i = g.input(2);
      const Expr candJ = g.input(3), sj = g.input(4), j = g.input(5), rank = g.input(6);
      const Expr jCand = candJ > g.c(0.5);
      const Expr visitsBefore = logicalOr(sj > si, logicalAnd(eq(sj, si), j < i));
      const Expr beforeCand = logicalAnd(jCand, visitsBefore);
      const Expr beforeNonCand = logicalOr(jCand, j < i);
      const Expr inc = select(candI > g.c(0.5), select(beforeCand, g.c(1.0), g.c(0.0)),
                              select(beforeNonCand, g.c(1.0), g.c(0.0)));
      g.setRoot(rank + inc);
    }
    {
      ExprGraph& g = p.nms.orderVal;
      g.setRoot(select(g.input(0) > g.c(0.5), g.input(1), g.c(-1.0)));
    }
    {
      ExprGraph& g = p.nms.clampCap;
      g.setRoot(min(max(g.input(0), g.c(0.0)), g.input(1)));
    }
    {
      ExprGraph& g = p.nms.candActive;
      g.setRoot(select(logicalAnd(g.input(0) >= g.c(0.0), g.input(1) < g.input(2)), g.c(1.0), g.c(0.0)));
    }
    if (c.nmsVariant != 2) {
      ExprGraph& g = p.nms.iou;
      const Expr ay1 = g.input(0), ax1 = g.input(1), ay2 = g.input(2), ax2 = g.input(3);
      const Expr by1 = g.input(4), bx1 = g.input(5), by2 = g.input(6), bx2 = g.input(7);
      const Expr aYMin = min(ay1, ay2), aYMax = max(ay1, ay2);
      const Expr aXMin = min(ax1, ax2), aXMax = max(ax1, ax2);
      const Expr bYMin = min(by1, by2), bYMax = max(by1, by2);
      const Expr bXMin = min(bx1, bx2), bXMax = max(bx1, bx2);
      const Expr areaA = (aYMax - aYMin) * (aXMax - aXMin);
      const Expr areaB = (bYMax - bYMin) * (bXMax - bXMin);
      const Expr iy = max(min(aYMax, bYMax) - max(aYMin, bYMin), g.c(0.0));
      const Expr ix = max(min(aXMax, bXMax) - max(aXMin, bXMin), g.c(0.0));
      const Expr inter = iy * ix;
      const Expr denom = areaA + areaB - inter;
      const Expr zeroArea = logicalOr(logicalOr(areaA <= g.c(0.0), areaB <= g.c(0.0)), denom <= g.c(0.0));
      g.setRoot(select(zeroArea, g.c(0.0), inter / select(denom <= g.c(0.0), g.c(1.0), denom)));
    }
    {
      ExprGraph& g = p.nms.suppressStep;
      const Expr keep = g.input(0), k = g.input(1), numSel = g.input(2), sim = g.input(3), overlapThr = g.input(4);
      const Expr sup = isV2 ? (sim > overlapThr) : (sim >= overlapThr);
      g.setRoot(select(logicalAnd(keep > g.c(0.5), logicalAnd(k < numSel, sup)), g.c(0.0), keep));
    }
    {
      ExprGraph& g = p.nms.selectIf;
      g.setRoot(select(g.input(0) > g.c(0.5), g.input(1), g.input(2)));
    }
    {
      ExprGraph& g = p.nms.add1If;
      g.setRoot(select(g.input(0) > g.c(0.5), g.input(1) + g.c(1.0), g.input(1)));
    }
    {
      ExprGraph& g = p.nms.inRange;
      g.setRoot(select(g.input(0) < g.input(1), g.c(1.0), g.c(0.0)));
    }
    {
      ExprGraph& g = p.nms.stepInc;
      g.setRoot(g.input(0) + g.c(1.0));
    }
    {
      ExprGraph& g = p.nms.flagToBool;
      g.setRoot(g.input(0) > g.c(0.5));
    }
    return p;
  }
  if (c.rowSelection || c.broadcastSelection) {
    p.form = CompactionProgram::Form::SELECT;
    if (c.inputTypes.size() != 3 || c.inputTypes[1] != c.outputTypes.at(0) || c.inputTypes[2] != c.outputTypes.at(0))
      return reject("the selection's x and y storage must be the output's");
    const auto& out = c.outputShapes.at(0);
    ExprGraph& g = p.selectAt;
    const Expr q = g.input(0);
    const auto zDigits = indexDigits(g, q, out);
    LongType rowSize = 1;
    for (size_t d = 1; d < out.size(); ++d) rowSize *= out[d];
    const Expr condition = c.rowSelection ? indexQuotient(g, q, std::max<LongType>(1, rowSize))
                                          : broadcastPosition(g, zDigits, out, c.inputShapes[0]);
    const Expr x = c.broadcastSelection ? broadcastPosition(g, zDigits, out, c.inputShapes[1]) : q + g.c(0.0);
    const Expr y = c.broadcastSelection ? broadcastPosition(g, zDigits, out, c.inputShapes[2]) : q + g.c(0.0);
    g.setRoot(condition + g.c(0.0));
    g.addOutput(x + g.c(0.0));
    g.addOutput(y + g.c(0.0));
    return p;
  }

  // ADR-0144: every data-dependent output must be described at its bound.
  {
    CoordinateCompactionContract bound = c;
    widenCompactionContractToUpperBound(bound);
    for (size_t o = 0; o < bound.outputIsDataDependentLength.size(); ++o) {
      if (!bound.outputIsDataDependentLength[o]) continue;
      if (c.outputShapes.at(o) != bound.outputShapes.at(o))
        return reject("ADR-0144: data-dependent output " + std::to_string(o) + " is described at " +
                      std::to_string(c.outputLengths.at(o)) + " elements, not at its upper bound " +
                      std::to_string(bound.outputLengths.at(o)) +
                      "; the dispatch kernel's store bound must be the upper bound");
    }
  }

  p.keyType = c.inputTypes.at(0);
  if (c.kind == Kind::LIST_DIFF) {
    p.diffType = c.inputTypes.at(1);
    p.throughDouble = true;
    p.keyThroughDouble = !doubleHoldsEvery(p.keyType);
  }
  p.scanSteps = doublingsOver(p.length + 1);
  {
    ExprGraph& g = p.seed;
    const Expr i = g.input(0);
    const Expr after = i > g.c(0.0);
    g.setRoot(select(after, i - g.c(1.0), g.c(0.0)));
    g.addOutput(after);
  }
  for (int s = 0; s < p.scanSteps; ++s) {
    ExprGraph g;
    const Expr i = g.input(0);
    const LongType distance = LongType{1} << s;
    const Expr reaches = i >= exactIndexLiteral(g, distance);
    g.setRoot(i + g.c(0.0));
    g.addOutput(select(reaches, i - exactIndexLiteral(g, distance), g.c(0.0)));
    g.addOutput(reaches);
    p.steps.push_back(std::move(g));
  }

  if (c.countOnly) {
    p.form = CompactionProgram::Form::COUNT;
    ExprGraph& g = p.total;
    g.setRoot(g.input(0) * g.c(0.0) + exactIndexLiteral(g, p.length));
    return p;
  }
  if (c.replacement) {
    p.form = CompactionProgram::Form::REPLACE;
    if (c.inputTypes.size() != 3 || c.inputTypes[2] != c.outputTypes.at(0))
      return reject("where_np's replacement storage must be the output's");
    const LongType replacements = c.inputLengths.at(2);
    if (replacements <= 0) return reject("where_np's replacement operand is empty");
    ExprGraph& g = p.replace;
    const Expr position = g.input(0), prefix = g.input(1);
    g.setRoot(position + g.c(0.0));
    g.addOutput(c.scalarReplacement ? g.c(0.0) : indexMinimum(prefix, exactIndexLiteral(g, replacements - 1)));
    return p;
  }

  p.form = CompactionProgram::Form::GATHER;
  const bool coordinates = c.kind == Kind::WHERE_COORDINATES || c.kind == Kind::WHERE_NP;
  p.gatherRows = c.outputLengths.at(0);
  for (size_t o = 1; o < c.outputLengths.size(); ++o) {
    const bool gathered = c.kind == Kind::WHERE_NP || c.kind == Kind::LIST_DIFF ||
                          (c.kind == Kind::UNIQUE_COUNTS && o == 2);
    if (gathered && c.outputLengths[o] != p.gatherRows)
      return reject("the gathered compaction outputs differ in length");
  }
  if (c.kind == Kind::WHERE_COORDINATES && c.rank <= 0) return reject("a scalar condition has no coordinate axis");
  {
    ExprGraph& g = p.gatherRow;
    const Expr q = g.input(0);
    if (c.kind == Kind::WHERE_COORDINATES) {
      g.setRoot(indexQuotient(g, q, c.rank));
      g.addOutput(indexRemainder(g, q, c.rank));
    } else {
      g.setRoot(q + g.c(0.0));
      g.addOutput(g.c(0.0));
    }
  }
  {
    ExprGraph& g = p.searchMid;
    const Expr lo = g.input(0), hi = g.input(1);
    const Expr mid = (lo + hi) / g.c(2.0);
    g.setRoot(indexMinimum(mid + g.c(1.0), exactIndexLiteral(g, p.length)));
    g.addOutput(mid);
  }
  {
    ExprGraph& g = p.searchStep;
    const Expr lo = g.input(0), hi = g.input(1), mid = g.input(2), prefix = g.input(3), o = g.input(4);
    const Expr live = mid < hi;
    const Expr right = prefix > o;
    g.setRoot(select(logicalAnd(live, logicalNot(right)), mid + g.c(1.0), lo));
    g.addOutput(select(logicalAnd(live, right), mid, hi));
  }
  p.searchRounds = doublingsOver(p.length + 1) + 1;
  {
    ExprGraph& g = p.item;
    g.setRoot(indexMinimum(g.input(0), exactIndexLiteral(g, std::max<LongType>(p.length - 1, 0))));
  }
  if (coordinates) {
    ExprGraph& g = p.digits;
    const Expr kept = g.input(0), axis = g.input(1);
    const auto axes = indexDigits(g, kept, c.conditionShape);
    Expr chosen = g.c(0.0);
    for (size_t a = axes.size(); a-- > 0;) chosen = select(eq(axis, g.c(static_cast<double>(a))), axes[a], chosen);
    g.setRoot(chosen);
    for (const Expr& digit : axes) g.addOutput(digit + g.c(0.0));
  }
  if (c.kind == Kind::UNIQUE || c.kind == Kind::UNIQUE_COUNTS) {
    ExprGraph& g = p.first;
    const Expr current = g.input(0), j = g.input(1), position = g.input(2), match = g.input(3);
    const Expr unset = eq(current, exactIndexLiteral(g, p.length));
    // `match` is a 0 / 1 flag (select(equal, 1, 0)): its truth.
    g.setRoot(select(logicalAnd(logicalAnd(unset, j <= position), truthy(match)), j, current));
  }
  return p;
}

// The stages, in launch order. Local scratch order per stage is the one the
// emitters below read: FLAGS {flags}; SCAN_SEED {flags, out}; SCAN_STEP
// {in, out}; COUNT / GATHER / INVERSE {prefix}; REPLACE {flags, prefix}.
inline KernelStages compactionStagesOf(const CompactionProgram& p) {
  using Form = CompactionProgram::Form;
  using Kind = KernelSpec::CompactionKind;
  KernelStages plan;
  plan.staged = true;
  if (!p.supported()) {
    plan.rejection = p.reason;
    return plan;
  }
  auto stage = [&](CompactionPart part, int argument, LongType rows, std::vector<int> scratch) {
    plan.stages.push_back(KernelStage{compactionPartCode(part, argument), -1, rows, 0, std::move(scratch)});
  };
  if (p.form == Form::MEMBERSHIP) {
    stage(CompactionPart::MEMBERSHIP, 0, p.c.outputLengths.at(0), {});
    return plan;
  }
  if (p.form == Form::SELECT) {
    stage(CompactionPart::SELECT, 0, p.c.outputLengths.at(0), {});
    return plan;
  }
  if (p.form == Form::NMS) {
    // scratch 0: order[0..N-1] + selected[N..2N-1] + keepSlot[2N] in workType;
    // scratch 1: [1] INT64 selected count.
    // Stage 0 (NMS_RANK, rows=N) computes each box's visiting rank in parallel
    // (O(N) per thread instead of O(N^2) on one thread). Stage 1 (NMS, rows=1)
    // runs greedy suppression (skipping inactive candidates) and output gather.
    plan.scratch.push_back(KernelScratch{std::max<LongType>(1, 2 * p.length + 1), p.nms.workType});
    plan.scratch.push_back(KernelScratch{1, DataType::INT64});
    if (p.length > 0) stage(CompactionPart::NMS_RANK, 0, p.length, {0});
    stage(CompactionPart::NMS, 0, 1, {0, 1});
    return plan;
  }
  plan.scratch.push_back(KernelScratch{std::max<LongType>(1, p.length), DataType::INT64});
  plan.scratch.push_back(KernelScratch{p.length + 1, DataType::INT64});
  if (p.scanSteps > 0) plan.scratch.push_back(KernelScratch{p.length + 1, DataType::INT64});
  // Buffer k of the scan holds its value after k steps; buffer S is scratch 1.
  auto buffer = [&](int k) { return (p.scanSteps - k) % 2 == 0 ? 1 : 2; };
  stage(CompactionPart::FLAGS, 0, p.length, {0});
  stage(CompactionPart::SCAN_SEED, 0, p.length + 1, {0, buffer(0)});
  for (int s = 0; s < p.scanSteps; ++s) stage(CompactionPart::SCAN_STEP, s, p.length + 1, {buffer(s), buffer(s + 1)});
  if (p.form == Form::COUNT) {
    stage(CompactionPart::COUNT, 0, 1, {1});
    return plan;
  }
  if (p.form == Form::REPLACE) {
    stage(CompactionPart::REPLACE, 0, p.c.outputLengths.at(0), {0, 1});
    return plan;
  }
  stage(CompactionPart::GATHER, 0, p.gatherRows, {1});
  if (p.c.kind == Kind::UNIQUE || p.c.kind == Kind::UNIQUE_COUNTS)
    stage(CompactionPart::INVERSE, 0, p.length, {1});
  return plan;
}

// The value(s) the stage `part` writes at its own position `position`.
template <typename Regions>
std::vector<CompactionStore<typename Regions::Value>> emitCompactionStage(Regions& r, const CompactionProgram& p,
                                                                          CompactionPart part, int argument,
                                                                          const typename Regions::Value& position) {
  using Kind = KernelSpec::CompactionKind;
  using Value = typename Regions::Value;
  using Store = CompactionStore<Value>;
  if (!p.supported()) THROW_EXCEPTION(p.reason.c_str());
  const auto& c = p.c;
  const auto& shape = r.shape;
  std::vector<uint8_t> boolean;
  auto index = r.at(DataType::INT64, DataType::INT64);
  auto at = [&](DataType storage) { return r.at(DataType::INT64, storage); };
  auto compare = [&](DataType storage) { return r.at(orderCompareType(storage), storage); };
  const Value one = index.fill(shape, 1.0), zero = index.fill(shape, 0.0);
  auto prefixAt = [&](int local, const Value& where) {
    return index.widen(index.take(r.scratch(local), where, shape, DataType::INT64), DataType::INT64);
  };
  // listdiff compares, and writes, static_cast<T>(x.e<double>(i)).
  auto keyValue = [&](const Value& raw) {
    if (!p.throughDouble) return raw;
    auto wide = r.at(DataType::DOUBLE, p.keyType);
    return wide.narrow(wide.widen(raw, p.keyType), p.keyType);
  };
  // The number of j in [0, count) (j < position when `before`) whose
  // operand `input` equals `key`.
  auto matches = [&](int input, DataType type, LongType count, const Value& key, bool before) {
    auto keys = compare(type);
    const auto counted = index.loop(count, {zero}, [&](const std::vector<Value>& carried, const Value& round) {
      const auto j = index.mapAll(p.round, {position, index.broadcast(round, shape)}, shape, boolean);
      const Value other = keys.widen(at(type).take(r.input(input), j[0], shape, type), type);
      const Value match = index.select(keys.map(p.equal, {other, key}, shape), one, zero);
      const Value earlier = before ? index.select(j[1], one, zero) : one;
      return std::vector<Value>{index.map(p.pairCount, {carried[0], match, earlier}, shape)};
    });
    return counted[0];
  };

  switch (part) {
    case CompactionPart::MEMBERSHIP:
      return {Store{false, 0, emitTopKMembership(r, p.membership, position)}};
    case CompactionPart::SELECT: {
      const auto where = index.mapAll(p.selectAt, {position}, shape, boolean);
      const DataType conditionType = c.inputTypes.at(0), outputType = c.outputTypes.at(0);
      auto tested = compare(conditionType);
      const Value condition =
          tested.widen(at(conditionType).take(r.input(0), where[0], shape, conditionType), conditionType);
      auto stored = at(outputType);
      const Value x = stored.take(r.input(1), where[1], shape, outputType);
      const Value y = stored.take(r.input(2), where[2], shape, outputType);
      return {Store{false, 0, stored.select(tested.map(p.truth, {condition}, shape), x, y)}};
    }
    case CompactionPart::FLAGS: {
      auto keys = compare(p.keyType);
      const Value raw = at(p.keyType).take(r.input(0), position, shape, p.keyType);
      Value kept;
      if (c.kind == Kind::WHERE_COORDINATES || c.kind == Kind::WHERE_NP) {
        kept = keys.map(p.truth, {keys.widen(raw, p.keyType)}, shape);
      } else if (c.kind == Kind::LIST_DIFF) {
        auto excluded = compare(p.diffType);
        const Value key = excluded.widen(p.keyThroughDouble ? keyValue(raw) : raw, p.diffType);
        kept = index.map(p.isZero, {matches(1, p.diffType, c.inputLengths.at(1), key, false)}, shape);
      } else {
        const Value key = keys.widen(raw, p.keyType);
        kept = index.map(p.isZero, {matches(0, p.keyType, p.length, key, true)}, shape);
      }
      return {Store{true, 0, index.narrow(index.select(kept, one, zero), DataType::INT64)}};
    }
    case CompactionPart::SCAN_SEED: {
      const auto from = index.mapAll(p.seed, {position}, shape, boolean);
      const Value flag = prefixAt(0, from[0]);
      return {Store{true, 1, index.narrow(index.select(from[1], flag, zero), DataType::INT64)}};
    }
    case CompactionPart::SCAN_STEP: {
      const auto from = index.mapAll(p.steps.at(static_cast<size_t>(argument)), {position}, shape, boolean);
      const Value own = prefixAt(0, from[0]);
      const Value earlier = index.select(from[2], prefixAt(0, from[1]), zero);
      return {Store{true, 1, index.narrow(index.map(p.accumulate, {own, earlier}, shape), DataType::INT64)}};
    }
    case CompactionPart::COUNT: {
      const Value total = prefixAt(0, index.map(p.total, {position}, shape));
      return {Store{false, 0, at(c.outputTypes.at(0)).narrow(total, c.outputTypes.at(0))}};
    }
    case CompactionPart::REPLACE: {
      const Value kept = index.map(p.nonZero, {prefixAt(0, position)}, shape);
      const auto where = index.mapAll(p.replace, {position, prefixAt(1, position)}, shape, boolean);
      const DataType outputType = c.outputTypes.at(0);
      auto stored = at(outputType);
      const Value x = stored.take(r.input(1), where[0], shape, outputType);
      const Value y = stored.take(r.input(2), where[1], shape, outputType);
      return {Store{false, 0, stored.select(kept, y, x)}};
    }
    case CompactionPart::INVERSE: {
      auto keys = compare(p.keyType);
      const Value key = keys.widen(at(p.keyType).take(r.input(0), position, shape, p.keyType), p.keyType);
      const Value none = index.narrow(index.fill(shape, static_cast<double>(p.length)), DataType::INT64);
      const auto found = index.loop(p.length, {none}, [&](const std::vector<Value>& carried, const Value& round) {
        const auto j = index.mapAll(p.round, {position, index.broadcast(round, shape)}, shape, boolean);
        const Value other = keys.widen(at(p.keyType).take(r.input(0), j[0], shape, p.keyType), p.keyType);
        const Value match = index.select(keys.map(p.equal, {other, key}, shape), one, zero);
        return std::vector<Value>{index.map(p.first, {carried[0], j[0], position, match}, shape)};
      });
      const DataType inverseType = c.outputTypes.at(1);
      return {Store{false, 1, at(inverseType).narrow(prefixAt(0, found[0]), inverseType)}};
    }
    case CompactionPart::GATHER:
      break;
    case CompactionPart::NMS:
    case CompactionPart::NMS_RANK:
      return {};
  }

  const auto row = index.mapAll(p.gatherRow, {position}, shape, boolean);
  const Value last = index.narrow(index.fill(shape, static_cast<double>(p.length)), DataType::INT64);
  const auto bounds = index.loop(p.searchRounds, {zero, last}, [&](const std::vector<Value>& carried, const Value&) {
    const auto mid = index.mapAll(p.searchMid, {carried[0], carried[1]}, shape, boolean);
    const Value prefix = prefixAt(0, mid[0]);
    const auto next = index.mapAll(p.searchStep, {carried[0], carried[1], mid[1], prefix, row[0]}, shape, boolean);
    return std::vector<Value>{next[0], next[1]};
  });
  const Value kept = index.map(p.item, {bounds[0]}, shape);
  std::vector<Store> stores;
  if (c.kind == Kind::WHERE_COORDINATES || c.kind == Kind::WHERE_NP) {
    const auto axes = index.mapAll(p.digits, {kept, row[1]}, shape, boolean);
    if (c.kind == Kind::WHERE_COORDINATES) {
      stores.push_back(Store{false, 0, at(c.outputTypes.at(0)).narrow(axes[0], c.outputTypes.at(0))});
    } else {
      for (size_t o = 0; o < c.outputTypes.size(); ++o)
        stores.push_back(Store{false, static_cast<int>(o), at(c.outputTypes[o]).narrow(axes.at(1 + o), c.outputTypes[o])});
    }
    return stores;
  }
  const Value raw = at(p.keyType).take(r.input(0), kept, shape, p.keyType);
  stores.push_back(Store{false, 0, keyValue(raw)});
  if (c.kind == Kind::LIST_DIFF)
    stores.push_back(Store{false, 1, at(c.outputTypes.at(1)).narrow(kept, c.outputTypes.at(1))});
  if (c.kind == Kind::UNIQUE_COUNTS) {
    auto keys = compare(p.keyType);
    const Value key = keys.widen(raw, p.keyType);
    const auto counted = index.loop(p.length, {zero}, [&](const std::vector<Value>& carried, const Value& round) {
      const auto j = index.mapAll(p.round, {kept, index.broadcast(round, shape)}, shape, boolean);
      const Value other = keys.widen(at(p.keyType).take(r.input(0), j[0], shape, p.keyType), p.keyType);
      const Value match = index.select(keys.map(p.equal, {other, key}, shape), one, zero);
      return std::vector<Value>{index.map(p.accumulate, {carried[0], match}, shape)};
    });
    stores.push_back(Store{false, 2, at(c.outputTypes.at(2)).narrow(counted[0], c.outputTypes.at(2))});
  }
  return stores;
}

// Stage 0 of greedy non-max suppression (CompactionPart::NMS_RANK, rows = N):
// each invocation i computes box i's unique position in the exact visiting order
// (candidates descending by score, ties by lower index; non-candidates after all
// candidates with value -1) in O(N) parallel work and writes scratch0[rank] = orderVal.
template <typename WorkRegion>
void emitCompactionNmsRank(WorkRegion& work, const CompactionProgram& p, const typename WorkRegion::Index& i) {
  using Value = typename WorkRegion::Value;
  using Index = typename WorkRegion::Index;
  using Values = typename WorkRegion::Values;
  using Indices = typename WorkRegion::Indices;
  const auto& c = p.c;
  const auto& nms = p.nms;
  const LongType N = p.length;
  if (N <= 0) return;
  const Value zero = work.constant(0.0);
  const Index idx0 = work.index(0);
  auto scalarCoords = [&](size_t inputIdx) { return Indices(c.inputShapes.at(inputIdx).size(), idx0); };
  const Value scoreThr = c.nmsScoreFromInput ? work.load(4, scalarCoords(4)) : work.constant(c.nmsScoreThreshold);
  const Value iV = work.valueOfIndex(i);
  const Value si = work.load(1, {i});
  const Value candI = work.apply(nms.isCand, {si, scoreThr});
  const Values inner = work.loop(N, {zero, zero}, [&](const Index& j, const Values& js) -> Values {
    const Value jV = js[0];
    const Value rank = js[1];
    const Value sj = work.load(1, {j});
    const Value candJ = work.apply(nms.isCand, {sj, scoreThr});
    const Value nextRank = work.apply(nms.rankStep, {candI, si, iV, candJ, sj, jV, rank});
    return {work.apply(nms.stepInc, {jV}), nextRank};
  });
  const Index rankIdx = work.indexOfValue(inner[1]);
  work.scratchStore(rankIdx, work.apply(nms.orderVal, {candI, iV}));
}

// Stage 1 of greedy non-max suppression (V2 / V3 / OVERLAPS, helpers/image_suppression.h):
// one carried invocation consuming scratch 0 ([2*N+1] workType: order[0..N-1] from NMS_RANK,
// selected[N..2N-1], keepSlot[2N]) and scratch 1 ([1] INT64: numSelected at element 0),
// writing output 0[0..outputCapacity-1] (INT32).
template <typename WorkRegion, typename CountRegion>
void emitCompactionNms(WorkRegion& work, CountRegion& countScratch, const CompactionProgram& p,
                       LongType outputCapacity) {
  using Value = typename WorkRegion::Value;
  using Index = typename WorkRegion::Index;
  using Values = typename WorkRegion::Values;
  using Indices = typename WorkRegion::Indices;
  const auto& c = p.c;
  const auto& nms = p.nms;
  const LongType N = p.length;
  const Value zero = work.constant(0.0);
  const Index idx0 = work.index(0);
  if (N <= 0 || outputCapacity <= 0) {
    countScratch.scratchStore(idx0, zero);
    return;
  }
  const LongType cap = std::min(outputCapacity, N);
  const Index idx1 = work.index(1);
  const Index idx2 = work.index(2);
  const Index idx3 = work.index(3);
  const Index nIdx = work.index(N);
  const Index keepSlot = work.index(2 * N);
  auto scalarCoords = [&](size_t inputIdx) { return Indices(c.inputShapes.at(inputIdx).size(), idx0); };
  const Value outCapV = work.constant(static_cast<double>(cap));
  const Value effCap = c.nmsMaxOutFromInput
                           ? work.apply(nms.clampCap, {work.load(2, scalarCoords(2)), outCapV})
                           : work.apply(nms.clampCap, {work.constant(static_cast<double>(c.nmsMaxOut)), outCapV});
  const Value overlapThr = c.nmsOverlapFromInput ? work.load(3, scalarCoords(3)) : work.constant(c.nmsOverlapThreshold);

  // Zero-initialize selected[0..cap-1] in scratch0[N..N+cap-1].
  work.loop(cap, {zero}, [&](const Index& k, const Values& st) -> Values {
    work.scratchStore(work.add(nIdx, k), zero);
    return {work.apply(nms.stepInc, {st[0]})};
  });

  // Pass 2: greedy suppression in visiting order (skipping inner cap loop when !active).
  const Values selectedState = work.loop(N, {zero}, [&](const Index& r, const Values& st) -> Values {
    const Value numSel = st[0];
    const Value candIdxV = work.scratchLoad(r);
    const Value active = work.apply(nms.candActive, {candIdxV, numSel, effCap});
    const Value safeCandV = work.apply(nms.selectIf, {active, candIdxV, zero});
    work.scratchStore(keepSlot, zero);
    work.when(work.apply(nms.flagToBool, {active}), [&]() {
      const Index safeCand = work.indexOfValue(safeCandV);
      Value ay1 = zero, ax1 = zero, ay2 = zero, ax2 = zero;
      if (c.nmsVariant != 2) {
        ay1 = work.load(0, {safeCand, idx0});
        ax1 = work.load(0, {safeCand, idx1});
        ay2 = work.load(0, {safeCand, idx2});
        ax2 = work.load(0, {safeCand, idx3});
      }
      const Values check = work.loop(cap, {zero, active}, [&](const Index& k, const Values& ks) -> Values {
        const Value kV = ks[0];
        const Value keep = ks[1];
        const Value chosenInRange = work.apply(nms.inRange, {kV, numSel});
        const Value chosenRaw = work.scratchLoad(work.add(nIdx, k));
        const Value safeChosenV = work.apply(nms.selectIf, {chosenInRange, chosenRaw, zero});
        const Index safeChosen = work.indexOfValue(safeChosenV);
        Value sim = zero;
        if (c.nmsVariant == 2) {
          sim = work.load(0, {safeCand, safeChosen});
        } else {
          const Value by1 = work.load(0, {safeChosen, idx0});
          const Value bx1 = work.load(0, {safeChosen, idx1});
          const Value by2 = work.load(0, {safeChosen, idx2});
          const Value bx2 = work.load(0, {safeChosen, idx3});
          sim = work.apply(nms.iou, {ay1, ax1, ay2, ax2, by1, bx1, by2, bx2});
        }
        const Value nextKeep = work.apply(nms.suppressStep, {keep, kV, numSel, sim, overlapThr});
        return {work.apply(nms.stepInc, {kV}), nextKeep};
      });
      work.scratchStore(keepSlot, check[1]);
    });
    const Value keep = work.scratchLoad(keepSlot);
    const Value writePosV = work.apply(nms.selectIf, {keep, numSel, zero});
    const Index writeSlot = work.add(nIdx, work.indexOfValue(writePosV));
    const Value prevVal = work.scratchLoad(writeSlot);
    work.scratchStore(writeSlot, work.apply(nms.selectIf, {keep, safeCandV, prevVal}));
    return {work.apply(nms.add1If, {keep, numSel})};
  });
  const Value numSelected = selectedState[0];

  // Pass 3: write output 0[0..outputCapacity-1] (zero-padded past numSelected) and INT64 count to scratch 1[0].
  work.loop(outputCapacity, {zero}, [&](const Index& k, const Values& ks) -> Values {
    const Value kV = ks[0];
    const Value inR = work.apply(nms.inRange, {kV, numSelected});
    const Value safeIdx = work.apply(nms.selectIf, {inR, kV, zero});
    const Value val = work.apply(nms.selectIf, {inR, work.scratchLoad(work.add(nIdx, work.indexOfValue(safeIdx))), zero});
    work.store(0, {k}, val);
    return {work.apply(nms.stepInc, {kV})};
  });
  countScratch.scratchStore(idx0, numSelected);
}

}  // namespace kernelspec
}  // namespace sd
#endif
