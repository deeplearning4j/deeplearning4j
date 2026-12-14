/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional information
 * regarding copyright ownership.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_KERNELSPEC_ATTENTIONTEMPLATES_H
#define LIBND4J_KERNELSPEC_ATTENTIONTEMPLATES_H

#include <system/common.h>
#include <graph/kernelspec/OnlineSoftmaxTemplates.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace sd {
namespace kernelspec {

// Attention addressing belongs to the program, not to a lane's storage ABI.
// Offsets below are logical element offsets; a lane's READ still applies its
// operand's own physical strides. Dense pointer lanes use AttentionRowLayout
// only after their ordinary dense-C admission check.
struct AttentionRowLayout {
  LongType batchStride;
  LongType headStride;
  LongType rowStride;
};

inline AttentionRowLayout attentionRowLayout(LongType sequence, LongType heads, LongType features, bool bshd) {
  return {sequence * heads * features, bshd ? features : sequence * features, bshd ? heads * features : features};
}

template <typename Lane>
typename Lane::Value attentionRowBase(const Lane& lane, const AttentionRowLayout& layout,
                                      typename Lane::Value batch, typename Lane::Value head) {
  return lane.add(lane.multiply(batch, lane.constant(layout.batchStride)),
                  lane.multiply(head, lane.constant(layout.headStride)));
}

template <typename Index>
struct AttentionQueryPosition {
  Index batch;
  Index head;
  Index row;
  Index kvHead;
};

// The position, coordinate and key-bound helpers below are addressing
// arithmetic over an index provider's Index (RowDispatch's DispatchIO): only
// constant, add, subtract, multiply, divide, remainder, less and select, the
// integer primitive set every lane's Index carries, unified or split. All
// values reaching divide/remainder have positive shape-derived divisors.

// The row launch order is (batch, query, query-head), the order native's
// BSHD output visits. Grouped heads all read head / (Hq / Hkv), never head % Hkv.
template <typename IO, typename Index>
AttentionQueryPosition<Index> attentionQueryPosition(IO& io, const Index& unit, LongType heads, LongType kvHeads,
                                                     LongType queryRows) {
  const Index head = io.remainder(unit, io.constant(heads));
  const Index batchRow = io.divide(unit, io.constant(heads));
  return {io.divide(batchRow, io.constant(queryRows)), head, io.remainder(batchRow, io.constant(queryRows)),
          io.divide(head, io.constant(heads / kvHeads))};
}

// Logical indices of rank-3 [B,S,H*D] and rank-4 [B,S,H,D] operands (BSHD/
// BHSD). For the rank-3 single-head flash form H is one; ONNX's packed heads
// have H > one.
//
// When `channelFirst` is set (AttentionContract::channelFirst --
// dot_product_attention.cpp / multi_head_dot_product_attention.cpp's own
// native ABI: features before time), the same call instead returns indices
// of a rank-4 [B,H,D,S] or rank-3 [B,D,S] operand. Either branch returns
// coordinates in the operand's own physical axis order; a lane's READ still
// applies that operand's own strides, exactly as for BSHD/BHSD.
template <typename IO, typename Index>
std::vector<Index> attentionBshdIndices(IO& io, int rank, LongType heads, LongType features, const Index& batch,
                                        const Index& row, const Index& head, const Index& feature,
                                        bool channelFirst = false) {
  if (channelFirst) {
    if (rank == 4) return {batch, head, feature, row};
    return {batch, feature, row};
  }
  if (rank == 4) return {batch, row, head, feature};
  if (rank == 2) return {row, feature};
  if (heads == 1) return {batch, row, feature};
  return {batch, row, io.add(io.multiply(head, io.constant(features)), feature)};
}

// Scale is applied to the completed contraction, never to Q before QK^T.
// Moving it into Q changes rounding and can overflow Q even when the final
// scaled dot is representable. The lane supplies a rounded multiply primitive.
// The contract rounds configured scales as native's Config::scale does, but keeps
// the automatic 1/sqrt(D) calculation in double for DOUBLE accumulators.
template <typename Lane>
typename Lane::Value attentionScaledDot(const Lane& lane, typename Lane::Value dot, double scale) {
  return lane.multiply(dot, lane.constant(scale));
}

// The host row kernel (FlashAttentionHelper.cpp cpuDecode4D_) splits each q.k
// dot over kAttentionHostDotLanes partial sums: partial l folds the terms
// d = l (mod kAttentionHostDotLanes) in ascending d, each starting from zero,
// and attentionHostDotJoin combines the partials in one fixed tree.
constexpr int kAttentionHostDotLanes = 8;

// Native CUDA decode attention (fusedGQADecodeKernel, FlashAttentionHelper.cu)
// tiles the key dimension in chunks of this many KV positions per iteration of
// its outer tile loop (FlashAttentionHelper.cu's own GQA_DECODE_TILE_SIZE_KV,
// which this mirrors so the central device fold declaration
// (AttentionStageHooks.h attentionDeviceFoldOrder) states the tile width
// without the kernelspec layer including a CUDA-only helper TU). Unlike the
// block's thread count (BLOCK_SIZE_FUSED_GQA_DECODE, environment-overridable
// through getLaunchDims), the tile width is not currently overridable; keep
// both constants equal if either changes.
constexpr LongType kAttentionDeviceDecodeTileKV = 256;

template <typename Lane>
typename Lane::Value attentionHostDotJoin(const Lane& lane, const std::vector<typename Lane::Value>& parts) {
  return lane.add(lane.add(lane.add(parts[0], parts[4]), lane.add(parts[1], parts[5])),
                  lane.add(lane.add(parts[2], parts[6]), lane.add(parts[3], parts[7])));
}

// The host row kernel's keys for query row `queryRow`: [begin, end), with the
// query rows right-aligned to the last key, the causal end at the row's own
// position, and a window keeping the `window` keys that end there.
struct AttentionKeyRange {
  LongType begin = 0;
  LongType end = 0;
};

inline AttentionKeyRange attentionHostKeyRange(LongType queryRow, LongType queryRows, LongType keyRows, bool causal,
                                               LongType window) {
  const LongType position = queryRow + std::max<LongType>(keyRows - queryRows, 0);
  AttentionKeyRange range;
  range.end = std::max<LongType>(causal ? std::min<LongType>(position + 1, keyRows) : keyRows, 0);
  range.begin = causal && window > 0 ? std::max<LongType>(0, position - window + 1) : 0;
  return range;
}

// The host row kernel keeps P@V in a binary-scaled frame: each weight enters
// the accumulator times 2^-e and the normalized output takes 2^e, with e the
// frexp exponent of the key count. Both factors are exact powers of two.
inline int attentionHostNumeratorExponent(LongType keyRows) {
  int exponent = 0;
  std::frexp(static_cast<float>(keyRows), &exponent);
  return exponent;
}

// A rank-2 bias has no batch or head axis; rank 3 is [B,Q,C], rank 4
// [B,H,Q,C]. The contract validates broadcasting before these programs run.
// Logical indices leave storage order and physical strides to READ.
template <typename Lane>
std::vector<typename Lane::Value> attentionBiasIndices(const Lane& lane, const std::vector<LongType>& shape,
                                                        typename Lane::Value batch, typename Lane::Value head,
                                                        typename Lane::Value query, typename Lane::Value key) {
  const auto zero = lane.constant(0);
  auto index = [&](size_t axis, typename Lane::Value value) { return shape[axis] == 1 ? zero : value; };
  if (shape.size() == 4) return {index(0, batch), index(1, head), index(2, query), index(3, key)};
  if (shape.size() == 3) return {index(0, batch), index(1, query), index(2, key)};
  return {index(0, query), index(1, key)};
}

// Dense pointer lanes lower the same logical coordinates to their storage ABI.
// In particular, a singleton head contributes no head offset and a wider bias
// keeps its own last-axis pitch instead of seqK's pitch.
template <typename Lane>
typename Lane::Value attentionBiasOffset(const Lane& lane, const std::vector<LongType>& shape,
                                          typename Lane::Value batch, typename Lane::Value head,
                                          typename Lane::Value query, typename Lane::Value key) {
  const auto indices = attentionBiasIndices(lane, shape, batch, head, query, key);
  auto offset = lane.constant(0);
  for (size_t d = 0; d < shape.size(); ++d)
    offset = lane.add(lane.multiply(offset, lane.constant(shape[d])), indices[d]);
  return offset;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ATTENTIONTEMPLATES_H
