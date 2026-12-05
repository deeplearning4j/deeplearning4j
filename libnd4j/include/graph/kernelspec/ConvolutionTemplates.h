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

#ifndef LIBND4J_KERNELSPEC_CONVOLUTIONTEMPLATES_H
#define LIBND4J_KERNELSPEC_CONVOLUTIONTEMPLATES_H

#include <graph/kernelspec/ConvolutionContract.h>
#include <graph/kernelspec/KernelLaneTables.h>
#include <system/common.h>

#include <cstdint>

// ADR-0141: the conv/pool window-walk algorithm -- position mapping, the
// closed-form in-bounds tap count (avg-pool-bp's O(1) divisor) and the
// maxpool tie predicate -- lives ONCE here, as `template <typename Lane>`
// code over lane primitives. A lane (Triton, Vulkan today; NVRTC, PTX,
// CPU-MLIR tomorrow) supplies only the primitive operations below; it may
// NOT re-derive the position formulas, the divisor's closed form or the tie
// rule on its own.
//
// Before this file existed, TritonConvolutionProgram.cpp's emitAvgPoolBackward
// independently re-derived the in-bounds tap count via an exclusive-upper-bound
// ceil-div formula (ceilDivByConst(hi)-ceilDivByConst(lo), no clamp-then-+1),
// while a since-removed Vulkan-local helper used an inclusive floor-div-
// then-+1 formula (VulkanOpLowerings.cpp carries no function under that name;
// Vulkan does not currently instantiate this header's templates at all --
// that remains open work).
// The two historical formulas were intended to be mathematically
// equivalent restatements of the SAME native rule
// (convolutions_pooling2dBP.cpp:176-205: hstart/hend are clamped to the
// window's first/last in-bounds tap, then ceil((hend-hstart)/gIStep) recovers
// the count), but two independently-typed derivations is exactly the
// "same formula in two lane directories" defect this header exists to retire:
// correctness now rests on reading one formula once, not auditing two.
//
// Required Lane primitives (duck-typed, no base class):
//   using Value = <lane's IR value type>;
//   Value constant(int64_t) const;                      // scalar/splatted literal
//   Value add(Value, Value) const;
//   Value subtract(Value, Value) const;
//   Value multiply(Value, Value) const;
//   Value divideSigned(Value, Value) const;              // truncating signed /
//   Value remainderSigned(Value, Value) const;           // truncating signed %
//   Value ceilDivideSigned(Value, Value) const;
//   Value floorDivideSigned(Value, Value) const;
//   Value maxSigned(Value, Value) const;
//   Value minSigned(Value, Value) const;
//   Value greaterOrEqual(Value, Value) const;            // signed >=, boolean result
//   Value lessThan(Value, Value) const;                  // signed <, boolean result
//   Value equal(Value, Value) const;                     // signed ==, boolean result
//   Value logicalAnd(Value, Value) const;
//   Value orderedGreaterFloat(Value, Value) const;        // float >, false if either is NaN
//   Value select(Value condition, Value onTrue, Value onFalse) const;
//
// A lane's own loop/branch constructs, load/store and address formation,
// scratch allocation and launch/dispatch marshalling stay lane-local (per
// the binding rule); only the arithmetic sequences below are shared.

namespace sd {
namespace kernelspec {

// Every function below takes already-unpacked per-dimension int64_t scalars
// (stride/pad/dilation/extent/kernel) rather than a packed window-geometry
// struct: each lane derives those scalars from its own representation
// (Vulkan from an MLIR attribute on the op; Triton from
// kernelspec::ConvolutionContract) and loops over spatial dimensions itself
// -- that derivation and the per-dimension loop are lane/orchestration
// concerns, not part of the shared formulas themselves.

// value = value * factor, skipping the multiply when factor == 1 (every
// lane's constant-folder would otherwise have to notice this itself).
template <typename Lane>
typename Lane::Value multiplyByConstant(Lane& lane, typename Lane::Value value, int64_t factor) {
  if (factor == 1) return value;
  return lane.multiply(value, lane.constant(factor));
}

// 0 <= position < extent (signed: positions left of the image are negative).
template <typename Lane>
typename Lane::Value inWindowRange(Lane& lane, typename Lane::Value position, int64_t extent) {
  return lane.logicalAnd(lane.greaterOrEqual(position, lane.constant(0)),
                          lane.lessThan(position, lane.constant(extent)));
}

// Loop-invariant half of the forward tap position: nd4j's shared forward
// convention is
//   input = outputPos * stride - pad + tap * dilation
// (see convolutions_conv2d.cpp / convolutions_pooling2d.cpp's forward scans,
// and the CUDA equivalents); `base = outputPos * stride - pad` does not
// depend on `tap`, so every lane computes it ONCE per output position,
// outside its k-loop, and passes the result into forwardTapPosition below
// for every tap. Splitting the formula at this exact point (rather than
// letting each lane re-derive its own loop-invariant hoist) keeps the hoist
// itself part of the shared formula instead of a lane-local optimization
// that could silently drift from the unhoisted form.
template <typename Lane>
typename Lane::Value forwardTapBase(Lane& lane, typename Lane::Value outputPos, int64_t stride, int64_t pad) {
  typename Lane::Value position = multiplyByConstant(lane, outputPos, stride);
  if (pad != 0) {
    position = lane.subtract(position, lane.constant(pad));
  }
  return position;
}

// Input position read by kernel tap `tap`, given the output position's
// already-computed forwardTapBase: input = base + tap * dilation. Used by
// both the pooling forward window walk and conv's forward im2col-style
// gather.
template <typename Lane>
typename Lane::Value forwardTapPosition(Lane& lane, typename Lane::Value base, typename Lane::Value tap,
                                         int64_t dilation) {
  return lane.add(base, multiplyByConstant(lane, tap, dilation));
}

// The output position whose kernel tap `tap` reads input position
// `inputPos`, and whether it exists: t = inputPos + pad - tap*dilation must
// be a non-negative multiple of the stride, strictly below outputExtent
// (native col2im's gather condition -- see helpers/cpu/convolutions.cpp's
// col2im and the CUDA col2im kernel, both of which this backward position
// mirrors). Shared by conv's input-gradient gather and any pooling-style
// backward gather expressed as "which forward window, if any, wrote here".
// `valid` is ANDed with the caller's running validity, not overwritten.
template <typename Lane>
typename Lane::Value backwardTapPosition(Lane& lane, typename Lane::Value inputPos, typename Lane::Value tap,
                                          int64_t stride, int64_t pad, int64_t dilation, int64_t outputExtent,
                                          typename Lane::Value& valid) {
  typename Lane::Value t = inputPos;
  if (pad != 0) {
    t = lane.add(t, lane.constant(pad));
  }
  t = lane.subtract(t, multiplyByConstant(lane, tap, dilation));
  typename Lane::Value ok = lane.greaterOrEqual(t, lane.constant(0));
  typename Lane::Value o = t;
  if (stride != 1) {
    typename Lane::Value strideValue = lane.constant(stride);
    o = lane.divideSigned(t, strideValue);
    typename Lane::Value remainder = lane.remainderSigned(t, strideValue);
    ok = lane.logicalAnd(ok, lane.equal(remainder, lane.constant(0)));
  }
  ok = lane.logicalAnd(ok, lane.lessThan(o, lane.constant(outputExtent)));
  valid = lane.logicalAnd(valid, ok);
  return o;
}

// O(1) in-bounds tap count for one spatial dimension of an avg-pool-bp (or
// any exclude-padding average) window: counts tap in [0, kernel) with
// 0 <= start + tap*dilation < extent. THE canonical closed form of native's
// clamp-then-ceil-div divisor (convolutions_pooling2dBP.cpp:176-205:
// hstart/hend are nudged by dilation-aligned steps to the first/last
// in-bounds tap, then ceil((hend-hstart)/gIStep) recovers the tap count;
// gIStep folds in the dilation scale). O(1) per dimension, replacing an
// O(kernelVolume) per-candidate rescan (O(kernelVolume^2) over the whole
// window). Every lane multiplies this across its spatial dimensions itself
// (that product, and gating it to 0 when the candidate output window itself
// is out of bounds, is lane-local orchestration, not part of this formula).
template <typename Lane>
typename Lane::Value inBoundsTapCount(Lane& lane, typename Lane::Value start, int64_t dilation, int64_t extent,
                                       int64_t kernel) {
  typename Lane::Value dilationValue = lane.constant(dilation);
  typename Lane::Value negStart = lane.subtract(lane.constant(0), start);
  typename Lane::Value kLow = lane.ceilDivideSigned(negStart, dilationValue);
  kLow = lane.maxSigned(kLow, lane.constant(0));
  typename Lane::Value kHigh = lane.subtract(lane.constant(extent - 1), start);
  kHigh = lane.floorDivideSigned(kHigh, dilationValue);
  kHigh = lane.minSigned(kHigh, lane.constant(kernel - 1));
  typename Lane::Value count = lane.add(lane.subtract(kHigh, kLow), lane.constant(1));
  return lane.maxSigned(count, lane.constant(0));
}

// Maxpool forward/backward tie predicate: `candidate` becomes the new
// running best over `currentBest` iff it is ORDERED strictly greater --
// IEEE 754 compare, which is false whenever either operand is NaN. This is
// native's own rule (convolutions_pooling2d.cpp/.cu's forward scan: plain
// `if (val > max) max = val`, a C/CUDA `>` on floats, which is the ordered
// predicate): a NaN tap can never become -- or dislodge -- the running best,
// and because the scan only overwrites on STRICT `>`, the first tap to reach
// a given maximum value is the one kept, matching native's "ties keep the
// first occurrence" behavior for free. A lane's own running-best sentinel
// initialization (Triton: preloaded -inf/tap-0; Vulkan: an explicit "unset"
// flag alongside the running best) is lane-local first-iteration handling
// layered on top of this per-candidate comparison, not part of it.
template <typename Lane>
typename Lane::Value maxPoolCandidateWins(Lane& lane, typename Lane::Value candidate,
                                           typename Lane::Value currentBest) {
  return lane.orderedGreaterFloat(candidate, currentBest);
}

// Value-only sibling of maxPoolCandidateWins above: folds one candidate into
// the running best using the SAME ordered-`>` predicate, via the lane's
// `select` primitive -- i.e. native's `if (val > max) max = val` restated as
// a branch-free select. This is NOT equivalent to arith.maxnumf/llvm.maxnum
// (ignores a NaN operand in favor of the other, and its signed-zero tie
// behavior is a separate, unproven rule): this fold's NaN and tie behavior
// is defined entirely by maxPoolCandidateWins above, so the two can never
// drift apart. A lane that also needs the raw boolean (e.g. to track which
// tap won, for backward argmax) calls maxPoolCandidateWins directly for that
// and may still call this fold for the value -- the predicate is computed
// twice in that case, which every lane's own canonicalizer/CSE pass is
// expected to collapse, not a second copy of the rule.
template <typename Lane>
typename Lane::Value maxPoolFold(Lane& lane, typename Lane::Value candidate, typename Lane::Value currentBest) {
  return lane.select(maxPoolCandidateWins(lane, candidate, currentBest), candidate, currentBest);
}

// ConvolutionColumnProgram and convolutionColumnProgramOf, the complete window program a contract
// decodes to, are contract vocabulary: ConvolutionContract.h. Its stages:
KernelStages convolutionColumnStagesOf(const ConvolutionColumnProgram& program);

// `position` is the launch's C-order output position. Every runtime loop,
// padding choice, source address, conversion and fold step is stated here.
// The result is storage-typed, including the padding of a pure-copy stage.
template <typename IndexEmitter, typename ValueEmitter>
typename IndexEmitter::Value emitConvolutionColumnProgram(IndexEmitter& index,
    ValueEmitter& value, const ConvolutionColumnProgram& program,
    const typename IndexEmitter::Value& position, const std::vector<LongType>& shape) {
  using Value = typename IndexEmitter::Value;
  if (!program.ok()) THROW_EXCEPTION(program.rejection.c_str());
  if (program.emptySource)
    return value.narrow(value.fill(shape, program.reverse ? 0.0 : program.padding), program.storage);
  auto read = [&](const Value& round) {
    std::vector<uint8_t> boolean;
    return index.mapAll(program.address, {position, index.broadcast(round, shape)}, shape, boolean);
  };
  if (!program.reverse) {
    const auto at = read(index.fill(shape, 0.0));
    return value.select(at[1], index.take(0, at[0], shape, program.storage),
                        value.narrow(value.fill(shape, program.padding), program.storage));
  }
  const auto sum = index.loop(program.rounds, {value.fill(shape, 0.0)},
      [&](const std::vector<Value>& carried, const Value& round) {
        const auto at = read(round);
        const auto element = value.widen(index.take(0, at[0], shape, program.storage), program.storage);
        const auto next = value.map(program.add, {carried[0], element}, shape);
        // Skipping a missing tap is not adding zero: signed zero and NaNs
        // must not acquire a contribution absent from native's window walk.
        return std::vector<Value>{value.select(at[1], next, carried[0])};
      });
  return value.narrow(sum[0], program.storage);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CONVOLUTIONTEMPLATES_H
