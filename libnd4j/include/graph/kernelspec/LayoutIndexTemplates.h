/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 * See the NOTICE file distributed with this work for additional information.
 ******************************************************************************/
#ifndef LIBND4J_KERNELSPEC_LAYOUTINDEXTEMPLATES_H
#define LIBND4J_KERNELSPEC_LAYOUTINDEXTEMPLATES_H

#include <graph/kernelspec/LayoutContract.h>
#include <exceptions/ErrorContextProbeGuard.h>

#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace sd {
namespace kernelspec {

// Native REPEAT's exclusive prefix ends. Zero-count entries have empty ranges;
// they must not acquire an output coordinate. This is shared coordinate math,
// not a backend's argument decoder or a backend-specific op equation.
inline std::vector<LongType> repeatPrefixEnds(const std::vector<LongType>& repeats) {
  std::vector<LongType> ends;
  ends.reserve(repeats.size());
  LongType end = 0;
  for (LongType count : repeats) {
    if (count < 0 || count > std::numeric_limits<LongType>::max() - end)
      THROW_EXCEPTION("REPEAT prefix is negative or overflows the index type");
    end += count;
    ends.push_back(end);
  }
  return ends;
}

// Primitives supplies only index constants, divide, less, greaterEqual,
// logicalAnd and select.
// Value may be a scalar index, a SIMD vector, or one value per SIMT invocation.
// Every output lane evaluates independently; no GPU execution is serialized.
// The caller unravels the output coordinate and projects this source coordinate
// through the input's own strides. The decoded contract owns axis/count ABI.
template <typename Primitives, typename Value>
Value repeatSourceCoordinate(const LayoutContract& contract, Value outputCoordinate, Primitives& lane) {
  if (!contract.supported() || contract.expansion != LayoutExpansion::REPEAT || contract.repeats.empty())
    THROW_EXCEPTION("REPEAT coordinate requires a supported shared layout contract");
  if (contract.repeats.size() == 1) {
    // An empty output has no source coordinate. Keeping the token well-defined
    // also permits masked vector lanes without ever creating a divide by zero.
    if (contract.repeats[0] == 0) return lane.constant(0);
    return lane.divide(outputCoordinate, lane.constant(contract.repeats[0]));
  }
  const auto ends = repeatPrefixEnds(contract.repeats);
  Value source = lane.constant(0);
  LongType begin = 0;
  for (size_t i = 0; i < ends.size(); ++i) {
    auto afterBegin = lane.greaterEqual(outputCoordinate, lane.constant(begin));
    auto beforeEnd = lane.less(outputCoordinate, lane.constant(ends[i]));
    auto owns = lane.logicalAnd(afterBegin, beforeEnd);
    source = lane.select(owns, lane.constant(static_cast<LongType>(i)), source);
    begin = ends[i];
  }
  return source;
}

// Flat logical position -> relative element address, including F traversal,
// negative/stepped strides and rank-zero tensors. Buffer pointers are already
// shifted to the view origin. A lane supplies typed index primitives only.
template <typename Primitives, typename Value>
Value layoutLogicalOffset(const std::vector<LongType>& shape, const std::vector<LongType>& strides,
                          Value linear, bool fortran, Primitives& lane) {
  if (shape.size() != strides.size()) THROW_EXCEPTION("layout shape/stride ranks differ");
  Value address = lane.constant(0);
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    const size_t d = fortran ? axis : shape.size() - 1 - axis;
    // Empty tensors have no live lanes. Keep masked lanes' divisors defined.
    const auto extent = lane.constant(shape[d] > 0 ? shape[d] : 1);
    const auto coord = lane.remainder(linear, extent);
    linear = lane.divide(linear, extent);
    address = lane.add(address, lane.multiply(coord, lane.constant(strides[d])));
  }
  return address;
}

// A runtime operand's cardinality is metadata, never its value. The index loader
// below addresses its own logical strides and converts to native LongType.
inline LongType layoutOperandLength(const LayoutContract& c, int input) {
  LongType n = 1;
  for (LongType d : c.inputShapes.at(input)) n *= d;
  return n;
}

// Runtime reverse is an axis SET (duplicates do not toggle). Negative axes wrap
// once, matching shape::checkDimensions. Only the primitive loader is lane-owned.
template <typename Primitives, typename Loader>
auto reverseAxisSelected(const LayoutContract& c, int dimension, Primitives& lane, Loader loadIndex) {
  auto selected = lane.equal(lane.constant(0), lane.constant(1));
  for (int axis : c.axes)
    selected = lane.logicalOr(selected, lane.equal(lane.constant(axis), lane.constant(dimension)));
  if (c.axesInput >= 0) {
    for (LongType j = 0; j < layoutOperandLength(c, c.axesInput); ++j) {
      auto axis = loadIndex(c.axesInput, j);
      axis = lane.select(lane.less(axis, lane.constant(0)),
                         lane.add(axis, lane.constant(c.outputShape.size())), axis);
      selected = lane.logicalOr(selected, lane.equal(axis, lane.constant(dimension)));
    }
  }
  return selected;
}

template <typename Primitives, typename Value, typename Loader>
Value reverseSourceCoordinate(const LayoutContract& c, int dimension, Value coordinate,
                              Primitives& lane, Loader loadIndex) {
  return lane.select(reverseAxisSelected(c, dimension, lane, loadIndex),
      lane.subtract(lane.constant(c.outputShape[dimension] - 1), coordinate), coordinate);
}

// Shift normalization is signed LongType modulo, as native e<LongType> and
// normalizedShift specify. Subtraction avoids coordinate+dimension overflow.
template <typename Primitives, typename Value>
Value rollBackwardCoordinate(Value coordinate, Value rawShift, LongType dimension, Primitives& lane) {
  if (dimension <= 1) return lane.constant(0);
  auto dim = lane.constant(dimension);
  auto shift = lane.signedRemainder(rawShift, dim);
  shift = lane.select(lane.less(shift, lane.constant(0)), lane.add(shift, dim), shift);
  return lane.select(lane.less(coordinate, shift),
      lane.subtract(dim, lane.subtract(shift, coordinate)), lane.subtract(coordinate, shift));
}

// Per-axis roll composes duplicate axes additively, unlike reverse's set. A
// linear roll uses the same primitive with dimension=total element count.
template <typename Primitives, typename Value, typename Loader>
Value rollSourceCoordinate(const LayoutContract& c, int dimension, Value coordinate,
                           Primitives& lane, Loader loadIndex) {
  const LongType count = c.shiftsInput >= 0 ? layoutOperandLength(c, c.shiftsInput) : c.shifts.size();
  for (LongType j = 0; j < count; ++j) {
    auto shift = c.shiftsInput >= 0 ? loadIndex(c.shiftsInput, j) : lane.constant(c.shifts[j]);
    auto axis = c.axesInput >= 0 ? loadIndex(c.axesInput, j) : lane.constant(c.axes[j]);
    axis = lane.select(lane.less(axis, lane.constant(0)), lane.add(axis, lane.constant(c.outputShape.size())), axis);
    auto moved = rollBackwardCoordinate(coordinate, shift, c.outputShape[dimension], lane);
    coordinate = lane.select(lane.equal(axis, lane.constant(dimension)), moved, coordinate);
  }
  return coordinate;
}

// pad / mirror_pad source coordinate along one axis (helpers/cpu/pad.cpp):
// x = coordinate - before. CONSTANT returns x; padSourceInBounds decides where
// the fill is stored instead. REFLECT mirrors about the edge element (-x,
// 2*extent-2-x), SYMMETRIC about the edge itself (-x-1, 2*extent-1-x). The
// PAD contract admits at most one reflection, so one fold is native's equation.
// `before` is a baked constant or a device-read padding; extent is the input's
// own axis length (or element count for mirror_pad's linear form).
template <typename Primitives, typename Value>
Value padSourceCoordinate(LayoutBoundaryRule boundary, Value coordinate, Value before, LongType extent,
                          Primitives& lane) {
  auto x = lane.subtract(coordinate, before);
  if (boundary == LayoutBoundaryRule::CONSTANT) return x;
  const LongType edge = boundary == LayoutBoundaryRule::SYMMETRIC ? 1 : 0;
  auto folded = lane.select(lane.less(x, lane.constant(0)), lane.subtract(lane.constant(-edge), x), x);
  return lane.select(lane.greaterEqual(folded, lane.constant(extent)),
                     lane.subtract(lane.constant(2 * extent - 2 + edge), folded), folded);
}

// CONSTANT boundary: whether padSourceCoordinate's x addresses the input.
template <typename Primitives, typename Value>
Value padSourceInBounds(Value source, LongType extent, Primitives& lane) {
  return lane.logicalAnd(lane.greaterEqual(source, lane.constant(0)), lane.less(source, lane.constant(extent)));
}

// ExprOp::INPUT_SHIFTED's wrapped coordinate (cross's length-3 stencil,
// KernelSpec::offsetReadAxis / usesOffsetRead): the one shared formula every
// lane -- CPU-MLIR (KernelExprMlirEmitter.h's kspecReadShiftedPosition),
// Triton (TritonKernelExprLane.cpp's foldShiftedPosition), Vulkan (which
// calls kspecReadShiftedPosition directly), NVRTC and PTX -- composes to fold
// a shifted axis coordinate, so the modular wrap and negative-offset sign
// handling can never drift between lanes. Same sign-normalization idiom as
// rollBackwardCoordinate above (signedRemainder, then correct a negative
// result by adding the extent back once). Primitives supplies only constant,
// add, signedRemainder, less and select; this is pure index arithmetic, never
// a backend's argument decoder or a backend-specific op equation. Callers
// compose the result themselves: CPU-MLIR/Triton/Vulkan add
// shiftedAxisCoordinate(...) * scale to a base position with the shifted
// axis's own scale zeroed; NVRTC/PTX instead already have the unshifted
// axis's contribution folded into a running offset and add
// (shiftedAxisCoordinate(...) - coordinate) * stride as a delta.
//
// `extent` is a Value, not a host-side LongType: CPU-MLIR/Triton/Vulkan's
// extent is known at MLIR-build time, so those callers just pass
// lane.constant(extent); NVRTC/PTX's extent (shape.v[shiftAxis], since
// shiftAxis itself is a runtime launch argument -- the generated kernel text
// stays shape-agnostic) is only available as a kernel-runtime value, so it
// cannot be forced through lane.constant() internally. Taking it as a Value
// lets both domains instantiate the identical template.
template <typename Primitives, typename Value>
Value shiftedAxisCoordinate(Value coordinate, int64_t offset, Value extent, Primitives& lane) {
  auto shifted = lane.signedRemainder(lane.add(coordinate, lane.constant(offset)), extent);
  return lane.select(lane.less(shifted, lane.constant(0)), lane.add(shifted, extent), shifted);
}

// Shared one-sided triangular predicate. Lanes supply index subtraction and
// signed comparison only; neither a backend recipe nor a scalar math catalogue
// may restate the equation. Every GPU lane owns one independent coordinate.
template <typename Primitives, typename Value>
Value triangularLayoutKeep(Value row, Value column, LongType diagonal, Primitives& lane) {
  return lane.greaterEqual(lane.subtract(column, row), lane.constant(diagonal));
}

// Shared two-sided band predicate (matrix_band_part): keep (row, column) when
// row - column <= lower and column - row <= upper, where a negative bound keeps
// that whole side. Bounds are lane values, so iArg constants and runtime bound
// tensors share one equation. Lanes supply index subtraction, signed less and
// lessEqual, logicalOr and logicalAnd; each GPU lane owns one coordinate.
template <typename Primitives, typename Value>
Value bandLayoutKeep(Value row, Value column, Value lower, Value upper, Primitives& lane) {
  auto zero = lane.constant(0);
  auto below = lane.logicalOr(lane.less(lower, zero), lane.lessEqual(lane.subtract(row, column), lower));
  auto above = lane.logicalOr(lane.less(upper, zero), lane.lessEqual(lane.subtract(column, row), upper));
  return lane.logicalAnd(below, above);
}

// Shared WINDOW (win_part / win_unpart) source coordinate: maps one rank-4
// output coordinate to the rank-4 source coordinate in the other layout. The
// decoded contract already proved the shapes match the native partition, so
// Hb = H/w and Wb = W/w come from its image shape (win_part's input,
// win_unpart's output). Lanes supply only index constant, add, multiply, and
// unsigned divide/remainder; each GPU lane owns one independent coordinate.
template <typename Primitives, typename Value>
std::vector<Value> windowSourceCoordinates(const LayoutContract& contract, const std::vector<Value>& out,
                                           Primitives& lane) {
  if (!contract.supported() || contract.expansion != LayoutExpansion::WINDOW || contract.windowSize <= 0 ||
      out.size() != 4)
    THROW_EXCEPTION("WINDOW coordinate requires a supported rank-4 shared layout contract");
  const auto& image = contract.windowUnpart ? contract.outputShape : contract.inputShapes.at(0);
  const LongType w = contract.windowSize;
  const LongType blocksH = image.at(1) / w, blocksW = image.at(2) / w;
  const auto window = lane.constant(w);
  // An empty image has no coordinate; a unit divisor keeps masked lanes defined.
  const auto blocksWide = lane.constant(blocksW > 0 ? blocksW : 1);
  if (contract.windowUnpart) {
    // out = [n, h, x, c] in the image; source window = (n*Hb + h/w)*Wb + x/w.
    auto rowBlock = lane.add(lane.multiply(out[0], lane.constant(blocksH)), lane.divide(out[1], window));
    auto flat = lane.add(lane.multiply(rowBlock, lane.constant(blocksW)), lane.divide(out[2], window));
    return {flat, lane.remainder(out[1], window), lane.remainder(out[2], window), out[3]};
  }
  // out = [window, i, j, c]; source image coordinate of that window's (i, j).
  const auto perImage = lane.constant(blocksH * blocksW > 0 ? blocksH * blocksW : 1);
  auto inImage = lane.remainder(out[0], perImage);
  return {lane.divide(out[0], perImage), lane.add(lane.multiply(lane.divide(inImage, blocksWide), window), out[1]),
          lane.add(lane.multiply(lane.remainder(inImage, blocksWide), window), out[2]), out[3]};
}

// Logical linear index of a coordinate (C order, or F order: dimension 0
// fastest). Lanes supply index constant, add and multiply.
template <typename Primitives, typename Value>
Value layoutComposeLinear(const std::vector<LongType>& shape, const std::vector<Value>& coordinates, bool fortran,
                          Primitives& lane) {
  if (coordinates.size() != shape.size()) THROW_EXCEPTION("layout coordinate rank differs from its shape");
  Value linear = lane.constant(0);
  for (size_t i = 0; i < shape.size(); ++i) {
    const size_t d = fortran ? shape.size() - 1 - i : i;
    linear = lane.add(lane.multiply(linear, lane.constant(shape[d])), coordinates[d]);
  }
  return linear;
}

// Inverse of layoutComposeLinear. Lanes supply index constant and unsigned
// divide/remainder; a linear index is never negative.
template <typename Primitives, typename Value>
std::vector<Value> layoutDecomposeLinear(const std::vector<LongType>& shape, Value linear, bool fortran,
                                         Primitives& lane) {
  std::vector<Value> coordinates(shape.size(), linear);
  for (size_t i = 0; i < shape.size(); ++i) {
    const size_t d = fortran ? i : shape.size() - 1 - i;
    // Empty tensors have no live lanes. Keep masked lanes' divisors defined.
    const auto extent = lane.constant(shape[d] > 0 ? shape[d] : 1);
    coordinates[d] = lane.remainder(linear, extent);
    linear = lane.divide(linear, extent);
  }
  return coordinates;
}

// One DATA operand read of an output element: operand `input` (a dataSrcs /
// inputShapes index) at `coordinates` (the operand's own logical rank; empty
// for rank 0). `owns` is the condition under which this read is the stored
// value; `unconditional` means no condition was built. A lane loads only under
// `owns` (a branch or a masked load), so a padded border, a dropped band or
// another source's range is never read.
template <typename Value, typename Predicate>
struct LayoutSourceRead {
  int input = 0;
  bool unconditional = true;
  Predicate owns{};
  std::vector<Value> coordinates;
};

// LayoutFill / layoutFill, the value an output element stores when no read owns it: LayoutContract.h.

// Every LOGICAL layout family's output-coordinate map (ADR-0141 M5): output
// `output`'s coordinate `out` (its own logical rank) -> the DATA reads that may
// supply it, in order. A multi-read family's conditions partition the output,
// so with LayoutFill::Kind::NONE a lane may take the last read as the default;
// otherwise the fill is stored where no read owns the element. Lanes supply
// index constant, add, subtract, multiply, unsigned divide/remainder,
// signedRemainder, equal, less, lessEqual, greaterEqual, logicalAnd, logicalOr
// and select, plus `loadIndex(input, j)`, element j of a runtime index operand
// as an index value. Loads, dtype conversion and stores stay lane-owned; no
// lane restates a family's coordinate equation.
template <typename Primitives, typename Value, typename Loader>
auto layoutSourceReads(const LayoutContract& c, size_t output, const std::vector<Value>& out, Primitives& lane,
                       Loader loadIndex) {
  using Predicate = decltype(lane.equal(lane.constant(0), lane.constant(0)));
  using Read = LayoutSourceRead<Value, Predicate>;
  if (!c.supported() || c.storageAction != LayoutStorageAction::LOGICAL)
    THROW_EXCEPTION("layout source reads require a supported LOGICAL layout contract");
  const bool multiOutput = c.expansion == LayoutExpansion::SPLIT || c.expansion == LayoutExpansion::SPLIT_V ||
                           c.expansion == LayoutExpansion::UNSTACK;
  if (output != 0 && (!multiOutput || output >= c.chunkExtents.size()))
    THROW_EXCEPTION("layout output index is outside the contract's outputs");
  std::vector<Read> reads;
  auto read = [&](int input, std::vector<Value> coordinates) -> Read& {
    Read r;
    r.input = input;
    r.coordinates = std::move(coordinates);
    reads.push_back(std::move(r));
    return reads.back();
  };
  auto own = [&](Read& r, Predicate owns) {
    r.owns = r.unconditional ? owns : lane.logicalAnd(r.owns, owns);
    r.unconditional = false;
  };
  auto zeros = [&](size_t rank) { return std::vector<Value>(rank, lane.constant(0)); };
  auto inside = [&](Value x, LongType begin, LongType end) {
    return lane.logicalAnd(lane.greaterEqual(x, lane.constant(begin)), lane.less(x, lane.constant(end)));
  };
  // A multi-source partition (STACK/CONCAT/flatten) with one live source
  // needs no condition.
  auto dropSoleCondition = [&]() {
    if (reads.size() == 1) reads[0].unconditional = true;
  };
  const auto& data = c.inputShapes.empty() ? c.outputShape : c.inputShapes[0];
  switch (c.expansion) {
    case LayoutExpansion::PERMUTE:
    case LayoutExpansion::TRANSPOSE: {
      auto& r = read(0, zeros(data.size()));
      for (size_t d = 0; d < c.permutation.size(); ++d) r.coordinates[c.permutation[d]] = out[d];
      break;
    }
    case LayoutExpansion::RESHAPE: {
      // reshape/expand_dims/squeeze traverse both operands in copyOrder;
      // flatten concatenates its inputs, each traversed in its own order.
      const bool fortranOut = c.copyOrder == 'f' && !c.fortranOrderFlatten;
      const bool fortranIn = c.copyOrder == 'f' || c.fortranOrderFlatten;
      auto linear = layoutComposeLinear(c.outputShape, out, fortranOut, lane);
      LongType begin = 0;
      for (size_t k = 0; k < c.inputShapes.size(); ++k) {
        const LongType length = layoutOperandLength(c, static_cast<int>(k));
        if (length == 0) continue;
        auto& r = read(static_cast<int>(k), layoutDecomposeLinear(
            c.inputShapes[k], lane.subtract(linear, lane.constant(begin)), fortranIn, lane));
        own(r, inside(linear, begin, begin + length));
        begin += length;
      }
      dropSoleCondition();
      break;
    }
    case LayoutExpansion::TILE: {
      auto& r = read(0, out);
      for (size_t d = 0; d < data.size(); ++d)
        r.coordinates[d] = lane.remainder(out[d], lane.constant(data[d] > 0 ? data[d] : 1));
      break;
    }
    case LayoutExpansion::REPEAT: {
      auto& r = read(0, out);
      r.coordinates[c.axis] = repeatSourceCoordinate(c, out[c.axis], lane);
      break;
    }
    case LayoutExpansion::SLICE: {
      auto& r = read(0, zeros(data.size()));
      for (size_t d = 0; d < data.size(); ++d) {
        // A runtime begin tensor holds input axis d's begin at element d (slice.cpp's asVectorT).
        const auto begin = c.sliceBeginInput >= 0 ? loadIndex(c.sliceBeginInput, static_cast<LongType>(d))
                                                  : lane.constant(c.sliceBegin[d]);
        r.coordinates[d] = c.sliceOutputAxis[d] < 0 ? begin
            : lane.add(begin, lane.multiply(out[c.sliceOutputAxis[d]], lane.constant(c.sliceStride[d])));
      }
      break;
    }
    case LayoutExpansion::BROADCAST: {
      if (c.dataSrcs.empty()) break;  // T_ARG/INT_ARG constant: layoutFill only
      auto& r = read(0, zeros(data.size()));
      if (c.scalarBroadcast) break;
      const size_t lead = out.size() - data.size();
      for (size_t d = 0; d < data.size(); ++d)
        if (data[d] != 1) r.coordinates[d] = out[lead + d];
      break;
    }
    case LayoutExpansion::REVERSE: {
      auto& r = read(0, out);
      for (size_t d = 0; d < out.size(); ++d)
        r.coordinates[d] = reverseSourceCoordinate(c, static_cast<int>(d), out[d], lane, loadIndex);
      break;
    }
    case LayoutExpansion::ROLL: {
      if (c.rollLinear) {
        auto shift = c.shiftsInput >= 0 ? loadIndex(c.shiftsInput, 0) : lane.constant(c.shifts.at(0));
        LongType total = 1;
        for (LongType extent : c.outputShape) total *= extent;
        auto linear = rollBackwardCoordinate(layoutComposeLinear(c.outputShape, out, false, lane), shift, total, lane);
        read(0, layoutDecomposeLinear(data, linear, false, lane));
        break;
      }
      auto& r = read(0, out);
      for (size_t d = 0; d < out.size(); ++d)
        r.coordinates[d] = rollSourceCoordinate(c, static_cast<int>(d), out[d], lane, loadIndex);
      break;
    }
    case LayoutExpansion::PAD: {
      const bool constant = c.boundary == LayoutBoundaryRule::CONSTANT;
      const LongType length = layoutOperandLength(c, 0);
      if (length == 0) {
        // Only CONSTANT admits an empty input (LayoutContract.cpp): every
        // element is the fill and nothing is read.
        if (!constant) THROW_EXCEPTION("PAD of an empty input requires the CONSTANT boundary");
        break;
      }
      if (c.padLinear) {
        // mirror_pad's scalar/vector form folds the output's linear index.
        auto source = padSourceCoordinate(c.boundary, layoutComposeLinear(c.outputShape, out, false, lane),
                                          lane.constant(c.padAxes.at(0).before), length, lane);
        auto& r = read(0, layoutDecomposeLinear(data, source, false, lane));
        if (constant) own(r, padSourceInBounds(source, length, lane));
        break;
      }
      auto& r = read(0, zeros(data.size()));
      for (size_t d = 0; d < data.size(); ++d) {
        r.coordinates[d] = padSourceCoordinate(c.boundary, out[d], lane.constant(c.padAxes[d].before), data[d], lane);
        if (constant) own(r, padSourceInBounds(r.coordinates[d], data[d], lane));
      }
      break;
    }
    case LayoutExpansion::BAND_MASK: {
      if (c.bandScalarZero) break;  // native triu_bp scalar gradI: +0, no DATA read
      if (out.empty()) THROW_EXCEPTION("BAND_MASK output has no column coordinate");
      auto row = out.size() >= 2 ? out[out.size() - 2] : lane.constant(0);
      auto column = out.back();
      Predicate keep{};
      if (c.triangular) {
        keep = triangularLayoutKeep(row, column, c.bandLower, lane);
      } else {
        auto lower = c.bandLowerInput >= 0 ? loadIndex(c.bandLowerInput, 0) : lane.constant(c.bandLower);
        auto upper = c.bandUpperInput >= 0 ? loadIndex(c.bandUpperInput, 0) : lane.constant(c.bandUpper);
        keep = bandLayoutKeep(row, column, lower, upper, lane);
      }
      // A scalar gradO broadcasts; a vector triu input is every matrix row.
      std::vector<Value> source;
      if (!c.bandScalarData && data.size() == 1) source = {column};
      else if (!c.bandScalarData) source = out;
      own(read(0, std::move(source)), keep);
      break;
    }
    case LayoutExpansion::WINDOW:
      read(0, windowSourceCoordinates(c, out, lane));
      break;
    case LayoutExpansion::STACK: {
      std::vector<Value> source = out;
      source.erase(source.begin() + c.axis);
      for (size_t k = 0; k < c.dataSrcs.size(); ++k)
        own(read(static_cast<int>(k), source), lane.equal(out[c.axis], lane.constant(static_cast<LongType>(k))));
      dropSoleCondition();
      break;
    }
    case LayoutExpansion::UNSTACK: {
      std::vector<Value> source = out;
      source.insert(source.begin() + c.axis, lane.constant(static_cast<LongType>(output)));
      read(0, std::move(source));
      break;
    }
    case LayoutExpansion::SPLIT:
    case LayoutExpansion::SPLIT_V: {
      LongType begin = 0;
      for (size_t o = 0; o < output; ++o) begin += c.chunkExtents[o];
      auto& r = read(0, out);
      r.coordinates[c.axis] = lane.add(out[c.axis], lane.constant(begin));
      break;
    }
    case LayoutExpansion::CONCAT: {
      LongType begin = 0;
      for (size_t k = 0; k < c.inputShapes.size(); ++k) {
        if (layoutOperandLength(c, static_cast<int>(k)) == 0) continue;
        // A rank-0 input (concat.cpp: a scalar joins a vector as one element) holds
        // its single element at no coordinate.
        const bool scalar = c.inputShapes[k].empty();
        const LongType extent = scalar ? 1 : c.inputShapes[k][c.axis];
        auto& r = read(static_cast<int>(k), scalar ? std::vector<Value>{} : out);
        if (!scalar) r.coordinates[c.axis] = lane.subtract(out[c.axis], lane.constant(begin));
        own(r, inside(out[c.axis], begin, begin + extent));
        begin += extent;
      }
      dropSoleCondition();
      break;
    }
    default:
      THROW_EXCEPTION("layout contract has no coordinate program");
  }
  if (reads.empty() && layoutFill(c).kind == LayoutFill::Kind::NONE)
    THROW_EXCEPTION("layout contract stores neither a read nor a fill");
  return reads;
}

// A LOGICAL layout contract's coordinate program as integer words, for a lane
// whose emitter runs behind a serialization boundary (Vulkan stage
// attributes). The words carry exactly what layoutSourceReads and layoutFill
// read -- the data operand count and shapes, the family's fields and its
// runtime operand indices -- plus every output's own shape (outputShape is
// output 0's). Plan source IDs, the row and runtime guards stay with the
// decoded contract; the program is never a second decoder.
struct LayoutProgram {
  LayoutContract contract;
  std::vector<std::vector<LongType>> outputShapes;
};

inline std::vector<LongType> layoutProgramWords(const LayoutContract& c,
                                                const std::vector<std::vector<LongType>>& outputShapes) {
  if (!c.supported() || c.storageAction != LayoutStorageAction::LOGICAL)
    THROW_EXCEPTION("layout program requires a supported LOGICAL layout contract");
  if (c.inputShapes.size() != c.dataSrcs.size() || outputShapes.empty() || outputShapes[0] != c.outputShape)
    THROW_EXCEPTION("layout program operand shapes disagree with the contract");
  std::vector<LongType> w;
  auto bits = [](double value) {
    LongType raw = 0;
    std::memcpy(&raw, &value, sizeof(raw));
    return raw;
  };
  auto list = [&w](const auto& values) {
    w.push_back(static_cast<LongType>(values.size()));
    for (auto value : values) w.push_back(static_cast<LongType>(value));
  };
  const LongType flags = (c.copyOrder == 'f' ? 1 : 0) | (c.fortranOrderFlatten ? 2 : 0) |
                         (c.scalarBroadcast ? 4 : 0) | (c.rollLinear ? 8 : 0) | (c.padLinear ? 16 : 0) |
                         (c.triangular ? 32 : 0) | (c.bandScalarZero ? 64 : 0) | (c.bandScalarData ? 128 : 0) |
                         (c.windowUnpart ? 256 : 0) | (c.integerFill ? 512 : 0) | (c.bandGradient ? 1024 : 0);
  w.insert(w.end(), {static_cast<LongType>(c.expansion), flags, static_cast<LongType>(c.axis),
                     static_cast<LongType>(c.boundary), c.bandLower, c.bandUpper, c.windowSize,
                     static_cast<LongType>(c.axesInput), static_cast<LongType>(c.shiftsInput),
                     static_cast<LongType>(c.bandLowerInput), static_cast<LongType>(c.bandUpperInput),
                     static_cast<LongType>(c.padValueInput), bits(c.fillConstant), c.integerFillConstant,
                     bits(c.padConstant)});
  w.push_back(static_cast<LongType>(c.inputShapes.size()));
  for (const auto& shape : c.inputShapes) list(shape);
  w.push_back(static_cast<LongType>(outputShapes.size()));
  for (const auto& shape : outputShapes) list(shape);
  list(c.permutation);
  list(c.repeats);
  list(c.chunkExtents);
  list(c.axes);
  list(c.shifts);
  w.push_back(static_cast<LongType>(c.padAxes.size()));
  for (const auto& pad : c.padAxes) {
    w.push_back(pad.before);
    w.push_back(pad.after);
  }
  list(c.sliceBegin);
  list(c.sliceEnd);
  list(c.sliceStride);
  list(c.sliceOutputAxis);
  w.push_back(static_cast<LongType>(c.sliceBeginInput));
  return w;
}

// Inverse of layoutProgramWords. False (with `why`) for words that are not a
// complete program.
inline bool layoutProgramFromWords(const LongType* words, size_t count, LayoutProgram& program, std::string& why) {
  size_t at = 0;
  bool ok = true;
  auto next = [&]() -> LongType {
    if (at >= count) {
      ok = false;
      return 0;
    }
    return words[at++];
  };
  auto list = [&](auto& values) {
    using Element = typename std::decay_t<decltype(values)>::value_type;
    const LongType n = next();
    values.clear();
    if (n < 0 || static_cast<size_t>(n) > count - at) {
      ok = false;
      return;
    }
    for (LongType i = 0; i < n; ++i) values.push_back(static_cast<Element>(next()));
  };
  auto real = [&]() {
    const LongType raw = next();
    double value = 0.0;
    std::memcpy(&value, &raw, sizeof(value));
    return value;
  };
  program = LayoutProgram{};
  LayoutContract& c = program.contract;
  c.expansion = static_cast<LayoutExpansion>(next());
  const LongType flags = next();
  c.copyOrder = (flags & 1) ? 'f' : 'c';
  c.fortranOrderFlatten = (flags & 2) != 0;
  c.scalarBroadcast = (flags & 4) != 0;
  c.rollLinear = (flags & 8) != 0;
  c.padLinear = (flags & 16) != 0;
  c.triangular = (flags & 32) != 0;
  c.bandScalarZero = (flags & 64) != 0;
  c.bandScalarData = (flags & 128) != 0;
  c.windowUnpart = (flags & 256) != 0;
  c.integerFill = (flags & 512) != 0;
  c.bandGradient = (flags & 1024) != 0;
  c.axis = static_cast<int>(next());
  c.boundary = static_cast<LayoutBoundaryRule>(next());
  c.bandLower = next();
  c.bandUpper = next();
  c.windowSize = next();
  c.axesInput = static_cast<int>(next());
  c.shiftsInput = static_cast<int>(next());
  c.bandLowerInput = static_cast<int>(next());
  c.bandUpperInput = static_cast<int>(next());
  c.padValueInput = static_cast<int>(next());
  c.fillConstant = real();
  c.integerFillConstant = next();
  c.padConstant = real();
  const LongType inputs = next();
  if (inputs < 0 || static_cast<size_t>(inputs) > count - at) ok = false;
  for (LongType k = 0; ok && k < inputs; ++k) {
    c.inputShapes.emplace_back();
    list(c.inputShapes.back());
  }
  const LongType outputs = next();
  if (outputs < 1 || static_cast<size_t>(outputs) > count - at) ok = false;
  for (LongType o = 0; ok && o < outputs; ++o) {
    program.outputShapes.emplace_back();
    list(program.outputShapes.back());
  }
  list(c.permutation);
  list(c.repeats);
  list(c.chunkExtents);
  list(c.axes);
  list(c.shifts);
  const LongType pads = next();
  if (pads < 0 || static_cast<size_t>(pads) > (count - at) / 2) ok = false;
  for (LongType d = 0; ok && d < pads; ++d) {
    LayoutPadAxis pad;
    pad.before = next();
    pad.after = next();
    c.padAxes.push_back(pad);
  }
  list(c.sliceBegin);
  list(c.sliceEnd);
  list(c.sliceStride);
  list(c.sliceOutputAxis);
  c.sliceBeginInput = static_cast<int>(next());
  if (!ok || at != count) {
    why = "layout program words are malformed";
    return false;
  }
  // Plan source IDs are not part of the program; only the operand count is.
  c.dataSrcs.assign(c.inputShapes.size(), 0);
  c.outputShape = program.outputShapes[0];
  return true;
}

// A decoded program's structural check, run before a lane emits anything:
// every output's layoutSourceReads on host integers (coordinate 0), so a
// program the templates reject fails before any IR exists instead of
// mid-emission. Arithmetic wraps like the device index lanes.
inline bool layoutProgramCheck(const LayoutProgram& program, std::string& why) {
  struct Probe {
    static LongType wrap(uint64_t v) { return static_cast<LongType>(v); }
    LongType constant(LongType v) { return v; }
    LongType add(LongType x, LongType y) { return wrap(static_cast<uint64_t>(x) + static_cast<uint64_t>(y)); }
    LongType subtract(LongType x, LongType y) { return wrap(static_cast<uint64_t>(x) - static_cast<uint64_t>(y)); }
    LongType multiply(LongType x, LongType y) { return wrap(static_cast<uint64_t>(x) * static_cast<uint64_t>(y)); }
    LongType divide(LongType x, LongType y) { return y == 0 ? 0 : wrap(static_cast<uint64_t>(x) / static_cast<uint64_t>(y)); }
    LongType remainder(LongType x, LongType y) { return y == 0 ? 0 : wrap(static_cast<uint64_t>(x) % static_cast<uint64_t>(y)); }
    LongType signedRemainder(LongType x, LongType y) { return y == 0 || y == -1 ? 0 : x % y; }
    bool equal(LongType x, LongType y) { return x == y; }
    bool less(LongType x, LongType y) { return x < y; }
    bool lessEqual(LongType x, LongType y) { return x <= y; }
    bool greaterEqual(LongType x, LongType y) { return x >= y; }
    bool logicalOr(bool x, bool y) { return x || y; }
    bool logicalAnd(bool x, bool y) { return x && y; }
    LongType select(bool condition, LongType x, LongType y) { return condition ? x : y; }
  } probe;
  try {
    // This trial treats any exception as an ordinary DECLINE (why = e.what();
    // return false) and keeps going -- it never rethrows. Without this guard,
    // a THROW_EXCEPTION fired by the arithmetic below (or anything it calls)
    // would leave its safeSetErrorContext side effect on the thread past this
    // function's return, surfacing on the next unrelated native call.
    const ErrorContextProbeGuard errorContextGuard;
    const LayoutContract& c = program.contract;
    for (size_t o = 0; o < program.outputShapes.size(); ++o) {
      const std::vector<LongType> out(program.outputShapes[o].size(), 0);
      const auto reads = layoutSourceReads(c, o, out, probe, [](int, LongType) { return LongType{0}; });
      for (const auto& read : reads) {
        if (read.input < 0 || static_cast<size_t>(read.input) >= c.inputShapes.size() ||
            read.coordinates.size() != c.inputShapes[read.input].size()) {
          why = "layout program reads an operand at a coordinate of the wrong rank";
          return false;
        }
      }
    }
    const auto fill = layoutFill(c);
    if (fill.kind == LayoutFill::Kind::OPERAND &&
        (fill.input < 0 || static_cast<size_t>(fill.input) >= c.inputShapes.size())) {
      why = "layout program fills from a missing operand";
      return false;
    }
  } catch (const std::exception& e) {
    why = e.what();
    return false;
  }
  return true;
}

}  // namespace kernelspec
}  // namespace sd
#endif
