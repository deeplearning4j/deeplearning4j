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
#ifndef LIBND4J_KERNELSPEC_SCATTERUPDATETEMPLATES_H
#define LIBND4J_KERNELSPEC_SCATTERUPDATETEMPLATES_H
#include <array/DataTypeUtils.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/OrderTemplates.h>
#include <graph/kernelspec/ScatterUpdateContract.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

// scatter_update's TAD_IARGS fold (helpers/cpu/scatterUpdateAndSimple.cpp
// scatterUpdate / scatterUpdateTads), as one central owner-computes program.
//
// Native seeds z with the operand, then for every group of entries naming the
// same operand TAD (stable-sorted by target, so ascending entry position
// inside a group) applies the group's entries to that TAD in order. Element k
// of the TAD (row-major over the TAD's own shape, INDEX2COORDS) pairs with
// element k of updates TAD e. Every `*target op= value` rounds to storage, so
// a chain of duplicate entries rounds once per entry.
//
// The program is owned by the output element: position P of the output reads
// its seed, tests every group's target TAD against its own TAD index, and for
// the matching group folds that group's entries in order, narrowing to
// storage after every entry. Indices are compile-time IArgs, so every group
// target and every entry's updates TAD base is a constant of the address
// graph: no table, no data-dependent store, one writer per element.
//
// The TAD geometry is the logical one: the TAD axes D (IArgs dims, negative
// counted from the end, repeats collapsed, none / the lone -1 or SD_MAX_INT
// sentinel = every axis), TADs numbered row-major over the remaining axes.
// The program accepts a fold only when ConstantTadHelper's packs agree with
// that geometry (offsets and squeezed shape/stride), so the logical program
// addresses exactly the elements native's physical walk does.

namespace sd {
namespace kernelspec {

// Fold codes past scatter_update's own [0,6] IArgs numbering: the scatter_max/scatter_min
// duplicate-index fold (IndexMovement.h's IndexMonoid::MAX/MIN). describeScatterUpdateTadFold
// admits only [0,6], so scatter_update never reaches them.
constexpr int64_t kScatterFoldMax = 7;
constexpr int64_t kScatterFoldMin = 8;

// The fold code of an IndexMovement row's duplicate-index monoid (scatter_add/sub/mul/div/
// max/min/upd, scatter_nd, scatter_nd_update), so both op families fold through one switch.
inline int64_t scatterFoldOpCode(IndexMonoid monoid) {
  switch (monoid) {
    case IndexMonoid::ADD: return 0;
    case IndexMonoid::SUB: return 1;
    case IndexMonoid::MUL: return 2;
    case IndexMonoid::DIV: return 3;
    case IndexMonoid::MAX: return kScatterFoldMax;
    case IndexMonoid::MIN: return kScatterFoldMin;
    case IndexMonoid::REPLACE:
    default: return 6;
  }
}

// The opcode fold over pure arithmetic lane primitives (addF/subF/mulF/divF,
// greaterF/lessF, select), used by ScatterIndexTemplates.h's index fold.
template <typename Lane>
typename Lane::Value applyScatterFold(Lane& lane, int64_t opCode, typename Lane::Value current,
                                       typename Lane::Value value) {
  switch (opCode) {
    case 0: return lane.addF(current, value);
    case 1: return lane.subF(current, value);
    case 2: return lane.mulF(current, value);
    case 3: return lane.divF(current, value);
    case 4: return lane.subF(value, current);
    case 5: return lane.divF(value, current);
    // sd_max(z, y) / sd_min(z, y), accumulator first: z > y ? z : y and z < y ? z : y. The
    // comparison is false when either side is NaN, so a NaN on either side yields the update.
    case kScatterFoldMax: return lane.select(lane.greaterF(current, value), current, value);
    case kScatterFoldMin: return lane.select(lane.lessF(current, value), current, value);
    case 6:
    default: return value;
  }
}

// The compute type a storage type folds in: DOUBLE in DOUBLE, every other
// floating storage in FLOAT32, BOOL and integers narrower than 32 bits in
// INT32 (C++'s integral promotion), wider integers in themselves.
inline DataType scatterUpdateComputeType(DataType storage) {
  return floatAccumulatorOf(storage, FloatAccumulatorPolicy::INTEGER_PROMOTING);
}

// Logical C-order coordinates through an operand's own strides.
template <typename Lane>
typename Lane::Value scatterCoordinateOffset(Lane& lane, typename Lane::Value linear,
                                             const std::vector<LongType>& shape,
                                             const std::vector<LongType>& strides, bool fortran = false) {
  auto offset = lane.constant(static_cast<LongType>(0));
  for (int step = 0; step < static_cast<int>(shape.size()); ++step) {
    const int d = fortran ? step : static_cast<int>(shape.size()) - 1 - step;
    auto extent = lane.constant(shape[d]);
    auto coordinate = lane.remV(linear, extent);
    linear = lane.divV(linear, extent);
    offset = lane.add(offset, lane.mul(coordinate, lane.constant(strides[d])));
  }
  return offset;
}

// ── the owner-computes program ──────────────────────────────────────────────

// The operands the program addresses, by kernel position: input 0 the
// operand (seed), input 1 the updates, output 0 z.
struct ScatterUpdateOperands {
  std::vector<LongType> dataShape, updatesShape, outputShape;
  std::vector<LongType> updatesStrides, outputStrides;
  std::vector<LongType> iArgs;
  int shapeTableInput = -1;
  int32_t shapeTableBase = 0;
  DataType shapeTableType = DataType::INT32;
};

struct ScatterUpdateProgram {
  std::string reason;
  bool noOpFold = false;
  bool looped = false;
  LongType entries = 0;
  int data = 0, updates = 1, output = 0;
  int shapeTableInput = -1;
  int64_t opCode = 6;
  DataType storage = DataType::UNKNOWN;
  DataType compute = DataType::UNKNOWN;
  DataType index = DataType::INT32;
  DataType shapeTableType = DataType::INT32;
  std::vector<LongType> shape;
  // (P) -> [P, hit_0 .. hit_{G-1}, the update position of every applied
  // entry, group by group, in application order] (unrolled form), or (P) -> [P] (looped form).
  ExprGraph address;
  // Looped form (> kScatterUpdateUnrolledEntries):
  // tablePos: (round) -> [shapeTableBase + round]
  // loopStep: (P, round, targetTad) -> [updatePos, hit]
  ExprGraph tablePos;
  ExprGraph loopStep;
  // (current, update) -> the opcode's result, in `compute`
  ExprGraph fold;
  // Per group, how many entries the address graph lists for it (unrolled form).
  std::vector<int> groupEntries;

  bool supported() const { return reason.empty(); }
  bool folds() const { return !noOpFold && (looped || !groupEntries.empty()); }

  ProgramStageUse use() const {
    ProgramStageUse u;
    u.region(index, storage);
    u.take(storage);
    u.graph("scatter_update address", address, 1, false, index, storage);
    if (looped) {
      u.region(index, shapeTableType);
      u.take(shapeTableType);
      u.graph("scatter_update tablePos", tablePos, 1, false, index, storage);
      u.graph("scatter_update loopStep", loopStep, 3, false, index, storage);
    }
    if (folds() && opCode != 6) u.graph("scatter_update fold", fold, 2, false, compute, storage);
    return u;
  }
};

namespace scatter_update_templates {

// The TAD axes the IArgs name for an operand of `rank` (ConstantTadHelper's
// rule), ascending and distinct; false when an axis is out of range.
inline bool tadAxes(const std::vector<LongType>& iArgs, int rank, std::vector<int>& axes) {
  axes.clear();
  const LongType count = iArgs.size() > 1 ? iArgs[1] : 0;
  const bool whole = count <= 0 || (count == 1 && iArgs.size() > 2 &&
                                    (iArgs[2] == -1 || iArgs[2] == static_cast<LongType>(SD_MAX_INT)));
  if (whole) {
    for (int a = 0; a < rank; ++a) axes.push_back(a);
    return true;
  }
  for (LongType i = 0; i < count; ++i) {
    LongType axis = iArgs.at(static_cast<size_t>(2 + i));
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) return false;
    axes.push_back(static_cast<int>(axis));
  }
  std::sort(axes.begin(), axes.end());
  axes.erase(std::unique(axes.begin(), axes.end()), axes.end());
  return true;
}

inline bool isAxis(const std::vector<int>& axes, size_t a) {
  return std::find(axes.begin(), axes.end(), static_cast<int>(a)) != axes.end();
}

// The (extent, stride) pairs of `axes` (or of the other axes), unit extents dropped.
inline std::vector<std::pair<LongType, LongType>> squeezed(const std::vector<LongType>& shape,
                                                          const std::vector<LongType>& strides) {
  std::vector<std::pair<LongType, LongType>> result;
  for (size_t a = 0; a < shape.size(); ++a)
    if (shape[a] != 1) result.push_back({shape[a], strides.at(a)});
  return result;
}

// Whether `pack`'s TAD shape/stride and offsets are the logical geometry of
// `shape`/`strides` over `axes`: TAD t starts at its row-major outer digits
// times the operand strides, and its elements walk the TAD axes in order.
inline bool packMatches(const std::vector<LongType>& shape, const std::vector<LongType>& strides,
                        const std::vector<int>& axes, const std::vector<int64_t>& packShape,
                        const std::vector<int64_t>& packStride, const std::vector<int64_t>& offsets,
                        LongType checkedTads) {
  std::vector<LongType> inner, innerStrides, outer, outerStrides;
  for (size_t a = 0; a < shape.size(); ++a) {
    if (isAxis(axes, a)) {
      inner.push_back(shape[a]);
      innerStrides.push_back(strides.at(a));
    } else {
      outer.push_back(shape[a]);
      outerStrides.push_back(strides.at(a));
    }
  }
  std::vector<LongType> ps(packShape.begin(), packShape.end()), pst(packStride.begin(), packStride.end());
  if (squeezed(ps, pst) != squeezed(inner, innerStrides)) return false;
  LongType tads = 1;
  for (LongType extent : outer) tads *= extent;
  if (static_cast<LongType>(offsets.size()) < std::min(tads, checkedTads)) return false;
  for (LongType t = 0; t < std::min(tads, checkedTads); ++t) {
    LongType rest = t, offset = 0;
    for (size_t d = outer.size(); d-- > 0;) {
      const LongType extent = std::max<LongType>(1, outer[d]);
      offset += (rest % extent) * outerStrides[d];
      rest /= extent;
    }
    if (offset != offsets[static_cast<size_t>(t)]) return false;
  }
  return true;
}

// The logical row-major position of element `k` (an Expr) of TAD `t` (a
// constant) of an operand: outer digits of t, TAD digits of k.
inline Expr tadElement(ExprGraph& g, const std::vector<LongType>& shape, const std::vector<int>& axes, LongType t,
                       Expr k) {
  std::vector<LongType> inner, outer;
  for (size_t a = 0; a < shape.size(); ++a) (isAxis(axes, a) ? inner : outer).push_back(shape[a]);
  const auto weights = rowMajorWeights(shape);
  const auto innerDigits = indexDigits(g, k, inner);
  LongType base = 0, rest = t;
  std::vector<LongType> outerDigit(outer.size(), 0);
  for (size_t d = outer.size(); d-- > 0;) {
    const LongType extent = std::max<LongType>(1, outer[d]);
    outerDigit[d] = rest % extent;
    rest /= extent;
  }
  Expr position = g.c(0.0);
  size_t i = 0, o = 0;
  for (size_t a = 0; a < shape.size(); ++a) {
    if (isAxis(axes, a)) {
      const Expr digit = innerDigits[i++];
      if (std::max<LongType>(1, shape[a]) != 1)
        position = position + (weights[a] == 1 ? digit : digit * exactIndexLiteral(g, weights[a]));
    } else {
      base += outerDigit[o++] * weights[a];
    }
  }
  return base == 0 ? position : position + exactIndexLiteral(g, base);
}

// The logical row-major position of element `k` (an Expr) of TAD `t` (an Expr)
// of an operand: outer digits of t, TAD digits of k.
inline Expr tadElementDynamic(ExprGraph& g, const std::vector<LongType>& shape, const std::vector<int>& axes, Expr t,
                              Expr k) {
  std::vector<LongType> inner, outer;
  for (size_t a = 0; a < shape.size(); ++a) (isAxis(axes, a) ? inner : outer).push_back(shape[a]);
  const auto weights = rowMajorWeights(shape);
  const auto innerDigits = indexDigits(g, k, inner);
  const auto outerDigits = indexDigits(g, t, outer);
  Expr position = g.c(0.0);
  size_t i = 0, o = 0;
  for (size_t a = 0; a < shape.size(); ++a) {
    const Expr digit = isAxis(axes, a) ? innerDigits[i++] : outerDigits[o++];
    if (std::max<LongType>(1, shape[a]) != 1)
      position = position + (weights[a] == 1 ? digit : digit * exactIndexLiteral(g, weights[a]));
  }
  return position;
}

// sd_quotient<T>(a, b) under `compute`: a floating plain divide; an integral
// x / 0 = 0 and, for a signed type, x / -1 = the wrapped negation. The
// divisor is made safe first, so no lane evaluates a trapping division.
inline Expr quotient(ExprGraph& g, Expr a, Expr b, DataType compute) {
  if (!DataTypeUtils::isZ(compute)) return a / b;
  const bool signedCompute = !DataTypeUtils::isU(compute);
  const Expr zero = g.c(0.0), one = g.c(1.0);
  if (!signedCompute) return select(eq(b, zero), zero, a / select(eq(b, zero), one, b));
  const Expr minusOne = g.c(-1.0);
  const Expr unsafe = logicalOr(eq(b, zero), eq(b, minusOne));
  const Expr divided = a / select(unsafe, one, b);
  return select(eq(b, zero), zero, select(eq(b, minusOne), zero - a, divided));
}

}  // namespace scatter_update_templates

// Entries above this many are not host-unrolled into one address graph; they
// loop over the indices carried in the SHAPE_TABLE runtime state.
constexpr int64_t kScatterUpdateUnrolledEntries = 1024;

inline ScatterUpdateProgram scatterUpdateProgramOf(const ScatterUpdateTadFold& fold,
                                                   const ScatterUpdateOperands& operands) {
  using namespace scatter_update_templates;
  ScatterUpdateProgram p;
  auto reject = [&](const std::string& why) {
    p.reason = why;
    return p;
  };
  if (!fold.reason.empty()) return reject(fold.reason);
  p.storage = fold.dtype;
  p.compute = scatterUpdateComputeType(fold.dtype);
  p.noOpFold = fold.noOpFold;
  p.opCode = fold.opCode;
  p.shape = operands.outputShape;
  if (operands.dataShape != operands.outputShape) return reject("scatter_update output and operand shapes differ");
  p.index = fitsInt32Positions({operands.outputShape, operands.updatesShape}) ? DataType::INT32 : DataType::INT64;
  const bool folding = !fold.noOpFold && fold.groupStarts.size() > 1;
  if (folding) {
    const auto entries = static_cast<int64_t>(fold.order.size());
    const bool useLoop = entries > kScatterUpdateUnrolledEntries;
    if (useLoop && operands.shapeTableInput < 0)
      return reject("scatter_update folds " + std::to_string(entries) + " entries; the address graph unrolls at most " +
                    std::to_string(kScatterUpdateUnrolledEntries));
    if (operands.updatesStrides.size() != operands.updatesShape.size() ||
        operands.outputStrides.size() != operands.outputShape.size())
      return reject("scatter_update operand strides are not described");
    std::vector<int> xAxes, yAxes;
    if (!tadAxes(operands.iArgs, static_cast<int>(operands.outputShape.size()), xAxes) ||
        !tadAxes(operands.iArgs, static_cast<int>(operands.updatesShape.size()), yAxes))
      return reject("scatter_update TAD dimensions are outside an operand's rank");
    if (!packMatches(operands.outputShape, operands.outputStrides, xAxes, fold.xShape, fold.xStride, fold.xTadOffsets,
                     std::numeric_limits<LongType>::max()))
      return reject("scatter_update's output TAD pack is not the logical TAD geometry of its dimensions");
    if (!packMatches(operands.updatesShape, operands.updatesStrides, yAxes, fold.yShape, fold.yStride, fold.yTadOffsets,
                     entries))
      return reject("scatter_update's updates TAD pack is not the logical TAD geometry of its dimensions");
    std::vector<LongType> xInner, yInner, xOuter;
    for (size_t a = 0; a < operands.outputShape.size(); ++a)
      (isAxis(xAxes, a) ? xInner : xOuter).push_back(operands.outputShape[a]);
    for (size_t a = 0; a < operands.updatesShape.size(); ++a)
      if (isAxis(yAxes, a)) yInner.push_back(operands.updatesShape[a]);

    if (useLoop) {
      p.looped = true;
      p.entries = entries;
      p.shapeTableInput = operands.shapeTableInput;
      p.shapeTableType = operands.shapeTableType;
      if (p.shapeTableType == DataType::INT64) p.index = DataType::INT64;
      p.address.setRoot(p.address.input(0) + p.address.c(0.0));
      p.tablePos.setRoot(p.tablePos.input(0) + exactIndexLiteral(p.tablePos, operands.shapeTableBase));
      ExprGraph& step = p.loopStep;
      const Expr position = step.input(0);
      const Expr u = step.input(1);
      const Expr targetTad = step.input(2);
      const auto digits = indexDigits(step, position, operands.outputShape);
      std::vector<Expr> outerDigits, innerDigits;
      for (size_t a = 0; a < digits.size(); ++a) (isAxis(xAxes, a) ? innerDigits : outerDigits).push_back(digits[a]);
      const Expr tad = indexCompose(step, outerDigits, rowMajorWeights(xOuter));
      const Expr k = indexCompose(step, innerDigits, rowMajorWeights(xInner));
      const Expr updatePos = tadElementDynamic(step, operands.updatesShape, yAxes, u, k);
      const Expr hit = eq(tad, targetTad);
      step.setRoot(updatePos + step.c(0.0));
      step.addOutput(hit);
    } else {
      ExprGraph& g = p.address;
      const Expr position = g.input(0);
      const auto digits = indexDigits(g, position, operands.outputShape);
      std::vector<Expr> outerDigits, innerDigits;
      for (size_t a = 0; a < digits.size(); ++a) (isAxis(xAxes, a) ? innerDigits : outerDigits).push_back(digits[a]);
      const Expr tad = indexCompose(g, outerDigits, rowMajorWeights(xOuter));
      const Expr k = indexCompose(g, innerDigits, rowMajorWeights(xInner));
      g.setRoot(position + g.c(0.0));
      const size_t groups = fold.groupStarts.size() - 1;
      for (size_t group = 0; group < groups; ++group)
        g.addOutput(eq(tad, exactIndexLiteral(g, fold.groupTargetTad[group])));
      for (size_t group = 0; group < groups; ++group) {
        // An assign chain leaves the last entry's update; earlier ones are dead.
        LongType first = fold.groupStarts[group], last = fold.groupStarts[group + 1];
        if (p.opCode == 6) first = last - 1;
        p.groupEntries.push_back(static_cast<int>(last - first));
        for (LongType at = first; at < last; ++at)
          g.addOutput(tadElement(g, operands.updatesShape, yAxes, fold.order[static_cast<size_t>(at)], k));
      }
    }
    if (p.opCode != 6) {
      ExprGraph& f = p.fold;
      const Expr a = f.input(0), b = f.input(1);
      switch (p.opCode) {
        case 0: f.setRoot(a + b); break;
        case 1: f.setRoot(a - b); break;
        case 2: f.setRoot(a * b); break;
        case 3: f.setRoot(quotient(f, a, b, p.compute)); break;
        case 4: f.setRoot(b - a); break;
        case 5: f.setRoot(quotient(f, b, a, p.compute)); break;
        default: return reject("scatter_update opcode " + std::to_string(p.opCode) + " has no fold");
      }
    }
  } else {
    p.address.setRoot(p.address.input(0) + p.address.c(0.0));
  }
  return p;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SCATTERUPDATETEMPLATES_H
