/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_POOLINGTEMPLATES_H
#define LIBND4J_KERNELSPEC_POOLINGTEMPLATES_H

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/ConvolutionContract.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/WindowProgram.h>

namespace sd {
namespace kernelspec {

inline bool poolingRow(const KernelSpec* row) {
  if (row == nullptr) return false;
  const auto e = row->convolutionExpansion;
  return e == ConvolutionExpansion::MAX_POOL || e == ConvolutionExpansion::MAX_POOL_BP ||
         e == ConvolutionExpansion::AVG_POOL || e == ConvolutionExpansion::AVG_POOL_BP ||
         e == ConvolutionExpansion::PNORM_POOL || e == ConvolutionExpansion::PNORM_POOL_BP;
}

// The complete window program, not a per-lane pool recipe. Stream 0 is x,
// stream 1 (backward only) is gradO, and stream 2 is the winning-tap scratch.
// The lane binds streams through their own storage ABI and strides.
struct PoolingProgram {
  ConvolutionContract contract;
  std::vector<LongType> inputShape, pooledShape;
  DataType gradientType = DataType::UNKNOWN;
  // >=1 only for a forward (non-backward) MAX_POOL row with its own second,
  // user-visible output -- max_pool_with_argmax, never maxpool2d/maxpool3dnew
  // (one output) or any *_BP row (their own part 1 is already the
  // backward-only argmax scratch, never a real output). -1 when the row has
  // no such output.
  int argmaxOutSlot = -1;
  // The resolved dtype of that second output (ALL_INDICES per
  // max_pool_with_argmax's own DECLARE_TYPES). Meaningless unless
  // argmaxOutSlot >= 0. Never contract.inputType/gradientType: an index
  // output's dtype is independent of the pooled value's own dtype.
  DataType argmaxOutType = DataType::UNKNOWN;
  // bArg(0) on the op itself (TensorFlow MaxPoolWithArgmax's
  // includeBatchInIndex, documented on helpers/max_pooling.h's own
  // flat-index contract). Meaningless unless argmaxOutSlot >= 0.
  bool includeBatchInIndex = false;
  // adaptive_maxpool2d_bp_bp only (KernelSpec::convolutionAdaptivePooling):
  // a forward (pooled-output) cardinality row that still takes a second,
  // equally input-shaped operand (stream 1, the second-order upstream
  // gradient u) -- poolingStagesOf/emitPoolingStage route this row's one
  // real output through part 4 instead of part 0's plain window max.
  bool secondOperandAtWinningTap = false;
  bool average() const {
    return contract.expansion == ConvolutionExpansion::AVG_POOL ||
           contract.expansion == ConvolutionExpansion::AVG_POOL_BP;
  }
  double epsilon = 1e-8;
  bool pnorm() const {
    return contract.expansion == ConvolutionExpansion::PNORM_POOL ||
           contract.expansion == ConvolutionExpansion::PNORM_POOL_BP;
  }
  bool maximum() const { return !average() && !pnorm(); }
  bool backward() const {
    return contract.expansion == ConvolutionExpansion::MAX_POOL_BP ||
           contract.expansion == ConvolutionExpansion::AVG_POOL_BP ||
           contract.expansion == ConvolutionExpansion::PNORM_POOL_BP;
  }
  int spatial() const { return static_cast<int>(contract.rank); }
  int axis(int d) const { return contract.isNCHW ? 2 + d : 1 + d; }
  LongType taps() const {
    LongType n = 1;
    for (int d = 0; d < spatial(); ++d) n *= contract.kernel[d];
    return n;
  }
  DataType computeType() const { return backward() ? gradientType : contract.inputType; }
  // The type the window values fold in (the running max and the tap value the window sum widens). A BOOL storage
  // is a predicate in the window program, which admits no numeric operand (window_family::Walk refuses a BOOL
  // comparison or arithmetic), so it folds as the 0/1 UINT8 it holds: native's max over bool is the integral
  // `cand > cur` of templatemath.h's sd_nanFirstMaxReplaces, whose result over 0/1 values is their OR. Every other
  // storage folds in itself. computeType() stays the storage (the round-to type of every store).
  DataType foldType() const {
    const DataType storage = computeType();
    return storage == DataType::BOOL ? DataType::UINT8 : storage;
  }
  // Pooling ADR 0181 rule 2: the arithmetic type a window primitive computes in, i.e. the `compute` a vendor pool
  // tuple declares. AccT = accumulatorType(storage) for every backward and every non-max forward (native folds
  // those sums in AccT and rounds to storage once); a max forward stays at storage, because a max fold rounds
  // nothing and a widening cast would canonicalize NaN bits (rule 5). computeType() is deliberately NOT
  // redefined: the templates below use it as the round-to (storage) type, and rejection() compares it with
  // contract.inputType.
  DataType accumulateType() const {
    return (backward() || !maximum()) ? DataTypeUtils::accumulatorType(computeType()) : computeType();
  }
  // Native folds a window's sum in AccT = AggregateType<T> (f32 for HALF/BFLOAT16, int32/uint32 for
  // 8/16-bit integers) and casts to T once at the store: convolutions_pooling2d/3d.cpp (avg, pnorm),
  // convolutions_pooling2d/3dBP.cpp (pnorm's power sum and pnormPoolScale<AccT>) and
  // adaptive_pooling2d_bp_bp.cpp (the tie sum). DataTypeUtils::accumulatorType is that mapping.
  DataType sumType() const { return DataTypeUtils::accumulatorType(foldType()); }
  std::string rejection() const {
    if (!contract.supported()) return contract.reason;
    if (!poolingRow(contract.row)) return "row is not a pooling program";
    if (spatial() < 2 || spatial() > 3 || inputShape.size() != static_cast<size_t>(spatial() + 2) ||
        inputShape.size() != pooledShape.size()) return "pooling requires rank-4/rank-5 operands";
    const int channel = contract.isNCHW ? 1 : spatial() + 1;
    if (inputShape[0] != pooledShape[0] || inputShape[channel] != pooledShape[channel])
      return "pooling changes batch or channel extent";
    for (int d = 0; d < spatial(); ++d)
      if (contract.kernel[d] <= 0 || contract.stride[d] <= 0 || contract.dilation[d] <= 0 ||
          inputShape[axis(d)] <= 0) return "pooling requires positive windows, strides, dilations and input extents";
    if (taps() > std::numeric_limits<int32_t>::max()) return "pooling tap index exceeds native scratch ABI";
    // Max pooling reads no seed (the first in-range tap seeds the fold, ADR 0181 rule 5), so the only storage gate
    // is whether a window program folds the type: every element type folds as itself, BOOL as its 0/1 UINT8
    // (foldType()), except the 8-bit floats, which have no window program yet.
    const DataType seedType = backward() ? computeType() : contract.inputType;
    if (pnorm() && (contract.pnorm <= 0 || !(epsilon >= 0) ||
        epsilon >= std::numeric_limits<double>::infinity())) return "p-norm exponent/epsilon is invalid";
    if (pnorm() && (!DataTypeUtils::isR(contract.inputType) || computeType() != contract.inputType))
      return "p-norm pooling requires matching floating storage types";
    if (maximum() && seedType != DataType::BOOL && !hasNativeMaxSeed(seedType))
      return std::string("max pooling has no window fold for ") + DataTypeUtils::asString(seedType);
    // A BOOL window is a forward max only: its 0/1 UINT8 carrier folds the max (foldType()), and no native
    // average, p-norm or gradient is defined over predicates.
    if (computeType() == DataType::BOOL && (backward() || !maximum()))
      return "a BOOL window pools only as a forward max";
    if (argmaxOutSlot >= 0 && (backward() || !maximum()))
      return "pooling argmax output is forward MAX_POOL only";
    if (secondOperandAtWinningTap && (backward() || !maximum()))
      return "pooling second-operand winning-tap sum is forward MAX_POOL only";
    return {};
  }
};

// The native pooling kernels the program reproduces. They agree on every
// division except forward average with extraParam0 outside {0, 1}: the host
// kernels (helpers/cpu pooling2d_ / pooling3d_) and the CUDA 3D kernel leave
// the window sum undivided, while the CUDA 2D kernel (avgPooling2dCuda)
// divides it by the valid-tap count.
enum class PoolingNative : uint8_t { HOST, DEVICE };

inline bool poolingForwardDivides(const PoolingProgram& p, PoolingNative native) {
  return p.contract.avgPoolDivides || (native == PoolingNative::DEVICE && p.spatial() == 2);
}

// part 0 = forward; part 1 = max's ordered argmax (backward scratch only);
// part 2 = gradient gather; part 3 = forward MAX_POOL's own real argmax
// output (max_pool_with_argmax), only ever pushed alongside part 0, never
// alongside parts 1/2. Both lanes get their stage count, work and scratch
// from this producer.
inline KernelStages poolingStagesOf(const PoolingProgram& program) {
  KernelStages plan;
  plan.staged = true;
  plan.rejection = program.rejection();
  if (!plan.ok()) return plan;
  const LongType pooled = window_program::elements(program.pooledShape);
  if (!program.backward()) {
    KernelStage stage;
    // part 4 (adaptive_maxpool2d_bp_bp's dual-operand winning-tap sum)
    // replaces part 0's plain window max as this row's one real output --
    // the two never coexist (secondOperandAtWinningTap implies no argmax
    // output either, enforced by PoolingProgram::rejection()).
    stage.part = program.secondOperandAtWinningTap ? 4 : 0; stage.rows = pooled;
    plan.stages.push_back(stage);
    if (program.argmaxOutSlot >= 0) {
      // Same one-pooled-row-per-position cardinality as part 0 above; part 3
      // is forward MAX_POOL's own real argmax output, never the backward-only
      // part-1 scratch (the two never coexist on the same program).
      KernelStage argmax;
      argmax.part = 3; argmax.rows = pooled;
      plan.stages.push_back(argmax);
    }
  } else {
    if (program.maximum()) {
      plan.scratch.push_back({pooled, DataType::INT32});
      KernelStage scan;
      scan.part = 1; scan.rows = pooled; scan.scratch = {0};
      plan.stages.push_back(scan);
    }
    KernelStage gather;
    gather.part = 2; gather.rows = window_program::elements(program.inputShape);
    if (program.maximum()) gather.scratch = {0};
    plan.stages.push_back(gather);
  }
  return plan;
}

namespace pooling_templates {
template <typename Lane>
std::vector<typename Lane::Value> scan(Lane& lane, const PoolingProgram& p,
                                       const std::vector<typename Lane::Value>& output, typename Lane::Value mask) {
  using V = typename Lane::Value;
  window_program::Ops<Lane> e(lane);
  // The fold's own type: the storage, BOOL's 0/1 UINT8 (PoolingProgram::foldType). The tap value is cast into it
  // once; the caller casts the running max back to the storage at the store.
  const DataType type = p.foldType();
  const auto& c = p.contract;
  const V zero = e.number(0, type);
  // No sentinel seed: the running max starts at +0 only so that an all-padding (empty) window pools to +0
  // (ADR 0181 rules 1 and 5); the first in-range tap replaces it unconditionally (carried[1] < 0 below).
  const V seed = zero;
  const V none = e.integer(-1);
  // The window sum (avg's values, pnorm's |x|^p terms) folds in sumType from a +0 seed, as native's
  // AccT sum does; the running max/argmax stay in `type`.
  const DataType sumType = p.sumType();
  std::vector<LongType> kernel;
  for (int d = 0; d < p.spatial(); ++d) kernel.push_back(c.kernel[d]);
  return lane.loop(p.taps(), {seed, none, e.number(0, sumType), e.integer(0)},
      [&](V tap, const std::vector<V>& carried) {
        const auto k = e.coordinates(tap, kernel);
        std::vector<V> source = output;
        V valid = mask;
        for (int d = 0; d < p.spatial(); ++d) {
          const int a = p.axis(d);
          source[a] = e.add(e.sub(e.mul(output[a], e.integer(c.stride[d])), e.integer(c.padBefore[d])),
                            e.mul(k[d], e.integer(c.dilation[d])));
          valid = e.both(valid, e.inRange(source[a], p.inputShape[a]));
        }
        const V value = e.cast(lane.take(0, e.linear(source, p.inputShape), valid, c.inputType), type);
        // The lane mirror of helpers/max_fold_seed.h's WindowMaxFold over templatemath.h's
        // sd_nanFirstMaxReplaces (ADR 0181 rule 5, ADR 0182 NaN-first): the first in-range tap seeds the fold;
        // afterwards `cand` replaces `cur` iff `!isnan(cur) && (isnan(cand) || cand > cur)`, so the first NaN
        // wins with its own bits and a tie (including -0 / +0) keeps the first tap. ne(x, x) is the unordered
        // NaN test (false for integers); eq(x, x) is its negation. An empty window leaves best = +0 and
        // bestTap = -1 (no gradient).
        const V first = e.both(valid, e.lt(carried[1], e.integer(0)));
        const V currentIsNumber = e.eq(carried[0], carried[0]);
        const V candidateIsNaN = e.binary(ExprOp::CMP_NE, value, value);
        const V replaces = e.both(valid, e.both(currentIsNumber, e.either(candidateIsNaN, e.gt(value, carried[0]))));
        const V takes = e.either(first, replaces);
        const V best = e.choose(takes, value, carried[0]);
        const V bestTap = e.choose(takes, tap, carried[1]);
        const V widened = e.cast(value, sumType);
        const V mapped = p.pnorm() ? e.binary(ExprOp::POW, e.unary(ExprOp::ABS, widened),
                                                  e.number(c.pnorm, sumType)) : widened;
        const V sum = e.choose(valid, e.add(carried[2], mapped), carried[2]);
        const V count = e.add(carried[3], e.choose(valid, e.integer(1), e.integer(0)));
        return std::vector<V>{best, bestTap, sum, count};
      });
}

template <typename Lane>
typename Lane::Value validCount(Lane& lane, const PoolingProgram& p,
                                 const std::vector<typename Lane::Value>& output) {
  window_program::Ops<Lane> e(lane);
  auto count = e.integer(1);
  for (int d = 0; d < p.spatial(); ++d) {
    const auto& c = p.contract;
    const auto base = e.sub(e.mul(output[p.axis(d)], e.integer(c.stride[d])), e.integer(c.padBefore[d]));
    const auto lo = e.max(e.integer(0), e.div(e.add(e.sub(e.integer(0), base), e.integer(c.dilation[d] - 1)),
                                             e.integer(c.dilation[d])));
    const auto hi = e.min(e.integer(c.kernel[d]),
        e.max(e.integer(0), e.div(e.add(e.sub(e.integer(p.inputShape[p.axis(d)] - 1), base),
                                                 e.integer(c.dilation[d])), e.integer(c.dilation[d]))));
    count = e.mul(count, e.max(e.integer(0), e.sub(hi, lo)));
  }
  return count;
}
}  // namespace pooling_templates

// Per-position program. The driver supplies only its scheduled C-order item
// and lane mask, then stores the returned value in the stage's destination.
template <typename Lane>
typename Lane::Value emitPoolingStage(Lane& lane, const PoolingProgram& p, int part,
                                      typename Lane::Value item, typename Lane::Value mask,
                                      PoolingNative native) {
  using V = typename Lane::Value;
  window_program::Ops<Lane> e(lane);
  const auto& c = p.contract;
  const DataType type = p.computeType();
  if (part == 3) {
    // Forward MAX_POOL's own argmax output (max_pool_with_argmax): the same
    // scan() part 0/1 already run, re-deriving the winning tap's own
    // absolute input coordinates with scan()'s own per-axis arithmetic
    // (never a second tie-break), then encoding helpers/max_pooling.h's own
    // TensorFlow MaxPoolWithArgmax flat-index contract for an NHWC-logical
    // (b, y, x, c) input: ((b*H + y)*W + x)*C + c when includeBatchInIndex,
    // otherwise (y*W + x)*C + c. b/c are invariant through the pooling
    // window (pooling never mixes batches or channels), so they come
    // straight from the current pooled position; only the spatial
    // coordinates vary with the winning tap.
    const auto output = e.coordinates(item, p.pooledShape);
    const auto scan = pooling_templates::scan(lane, p, output, mask);
    std::vector<LongType> kernel;
    for (int d = 0; d < p.spatial(); ++d) kernel.push_back(c.kernel[d]);
    const auto k = e.coordinates(scan[1], kernel);
    V flat = p.includeBatchInIndex ? output[0] : e.integer(0);
    for (int d = 0; d < p.spatial(); ++d) {
      const int a = p.axis(d);
      const V coord = e.add(e.sub(e.mul(output[a], e.integer(c.stride[d])), e.integer(c.padBefore[d])),
                            e.mul(k[d], e.integer(c.dilation[d])));
      flat = e.add(e.mul(flat, e.integer(p.inputShape[a])), coord);
    }
    const int channelAxis = c.isNCHW ? 1 : p.spatial() + 1;
    flat = e.add(e.mul(flat, e.integer(p.inputShape[channelAxis])), output[channelAxis]);
    return e.cast(flat, p.argmaxOutType);
  }
  if (part == 4) {
    // adaptive_maxpool2d_bp_bp's own dual gather (helpers/cpu/
    // adaptive_pooling2d_bp_bp.cpp's adaptiveMaxPool2dBpBp_): for each
    // pooled window, sum the second operand (u, stream 1) over every tap
    // tied with x's own window max -- ties (exact equality) all contribute,
    // never a single winning tap, unlike part 2's maxpool2d_bp gradient
    // gather below (deliberately single-winner for a first-order
    // backward). scan() first (reusing its own per-axis source arithmetic)
    // to get the true window max regardless of tie order, then a second
    // pass re-walks the same taps to accumulate u where x re-reads equal
    // to that max -- native's own two-pass loop, not an approximation.
    const auto output = e.coordinates(item, p.pooledShape);
    const auto scan = pooling_templates::scan(lane, p, output, mask);
    const V best = scan[0];
    std::vector<LongType> kernel;
    for (int d = 0; d < p.spatial(); ++d) kernel.push_back(c.kernel[d]);
    // The tie sum folds in sumType and casts once (adaptive_pooling2d_bp_bp.cpp's AccT sum).
    const DataType sumType = p.sumType();
    const auto result = lane.loop(p.taps(), {e.number(0, sumType)}, [&](V tap, const std::vector<V>& carried) {
      const auto k = e.coordinates(tap, kernel);
      std::vector<V> source = output;
      V valid = mask;
      for (int d = 0; d < p.spatial(); ++d) {
        const int a = p.axis(d);
        source[a] = e.add(e.sub(e.mul(output[a], e.integer(c.stride[d])), e.integer(c.padBefore[d])),
                          e.mul(k[d], e.integer(c.dilation[d])));
        valid = e.both(valid, e.inRange(source[a], p.inputShape[a]));
      }
      const V position = e.linear(source, p.inputShape);
      // Compared with `best` (scan's fold-typed window max), so the tap value is read in the fold type too.
      const V value = e.cast(lane.take(0, position, valid, c.inputType), p.foldType());
      const V tied = e.both(valid, e.eq(value, best));
      const V u = e.cast(lane.take(1, position, tied, p.gradientType), sumType);
      return std::vector<V>{e.choose(tied, e.add(carried[0], u), carried[0])};
    });
    return e.cast(result[0], type);
  }
  if (part != 2) {
    const auto output = e.coordinates(item, p.pooledShape);
    const auto scan = pooling_templates::scan(lane, p, output, mask);
    if (part == 1) return e.cast(scan[1], DataType::INT32);
    // scan[2] is the sumType window sum; the root / division run in sumType too and the result
    // casts to `type` once, as native's AccT tail does.
    const DataType sumType = p.sumType();
    if (p.pnorm())
      return e.cast(e.binary(ExprOp::POW, scan[2], e.div(e.number(1, sumType), e.number(c.pnorm, sumType))), type);
    // The running max is held in the fold type; the store is the storage (BOOL stores its 0/1 UINT8 max).
    if (p.maximum()) return e.cast(scan[0], type);
    // Forward extraParam0 == 1 divides by the window size, 0 by the valid-tap
    // count; any other value follows poolingForwardDivides. Backward's
    // extraParam0 outside {0, 1} requests no division.
    if (!poolingForwardDivides(p, native)) return e.cast(scan[2], type);
    // ADR 0181 rule 1: an avg-exclude window with no in-range tap is the empty sum, +0, and never divides
    // (scan[3] == 0 would be 0/0). Its sum is the +0 seed, so a divisor of 1 yields exactly +0.
    const auto divisor = c.avgPoolIncludePad
        ? e.integer(p.taps())
        : e.choose(e.gt(scan[3], e.integer(0)), scan[3], e.integer(1));
    return e.cast(e.div(scan[2], e.cast(divisor, sumType)), type);
  }
  const auto input = e.coordinates(item, p.inputShape);
  std::vector<LongType> kernel;
  for (int d = 0; d < p.spatial(); ++d) kernel.push_back(c.kernel[d]);
  const V zero = e.number(0, type);
  // The window's contributions fold in sumType (AggregateType<T>: f32 for HALF/BFLOAT16) from a +0 seed and cast to
  // `type` once after the loop, as native's AccT scatter (cpu) / AccT gather (cuda) do. `zero` stays `type`: the
  // p-norm sign below reads it.
  const DataType gradSumType = p.sumType();
  const auto result = lane.loop(p.taps(), {e.number(0, gradSumType)}, [&](V round, const std::vector<V>& carried) {
    // Reverse tap order gives ASCENDING pooled coordinates, the native
    // scatter-add association, without atomics or write races.
    const V tap = e.sub(e.integer(p.taps() - 1), round);
    const auto k = e.coordinates(tap, kernel);
    std::vector<V> output = input;
    V valid = mask;
    for (int d = 0; d < p.spatial(); ++d) {
      const int a = p.axis(d);
      const V numerator = e.sub(e.add(input[a], e.integer(c.padBefore[d])), e.mul(k[d], e.integer(c.dilation[d])));
      output[a] = e.div(numerator, e.integer(c.stride[d]));
      valid = e.both(valid, e.eq(e.rem(numerator, e.integer(c.stride[d])), e.integer(0)));
      valid = e.both(valid, e.inRange(output[a], p.pooledShape[a]));
    }
    const V position = e.linear(output, p.pooledShape);
    if (p.maximum()) {
      const V winner = e.cast(lane.take(2, position, valid, DataType::INT32), DataType::INT64);
      valid = e.both(valid, e.eq(tap, winner));
    }
    V gradient = e.cast(lane.take(1, position, valid, p.gradientType), type);
    if (p.pnorm()) {
      // A gather owns one input-gradient element and visits its covering
      // windows in native order. The same ordered scan supplies their power
      // sums; no atomic accumulation or independent lane recipe is involved.
      // native: valO *= T(pnormPoolScale<AccT>(sum, p, eps)) -- the guard and the pow in AccT, one
      // cast to T; the product chain below stays in T.
      const DataType acc = p.sumType();
      const V sum = pooling_templates::scan(lane, p, output, valid)[2];
      const V accZero = e.number(0, acc);
      const V eps = e.number(p.epsilon, acc);
      const V guarded = e.choose(e.lt(sum, eps), eps, sum);
      const V isZero = e.eq(guarded, accZero);
      const V base = e.choose(isZero, e.number(1, acc), guarded);
      const V exponent = e.div(e.sub(e.number(1, acc), e.number(c.pnorm, acc)), e.number(c.pnorm, acc));
      const V scale = e.cast(e.choose(isZero, accZero, e.binary(ExprOp::POW, base, exponent)), type);
      const V value = e.cast(lane.take(0, item, valid, c.inputType), type);
      gradient = e.mul(e.mul(e.mul(gradient, scale),
          e.binary(ExprOp::POW, e.unary(ExprOp::ABS, value),
                   e.sub(e.number(c.pnorm, type), e.number(1, type)))),
          e.choose(e.gt(value, zero), e.number(1, type),
                   e.choose(e.lt(value, zero), e.number(-1, type), zero)));
    }
    // The addend is formed in sumType: AccT(gradO) / AccT(divisor) for an average (native: convolutions_pooling2d/3dBP.cpp
    // and the CUDA gathers), the exact widening of the T-typed max / p-norm gradient otherwise.
    V addend = e.cast(gradient, gradSumType);
    if (p.average() && c.avgPoolDivides) {
      const V divisor = c.avgPoolIncludePad ? e.integer(p.taps()) : pooling_templates::validCount(lane, p, output);
      addend = e.div(addend, e.cast(divisor, gradSumType));
    }
    return std::vector<V>{e.choose(valid, e.add(carried[0], addend), carried[0])};
  });
  return e.cast(result[0], type);
}

}  // namespace kernelspec
}  // namespace sd
#endif
