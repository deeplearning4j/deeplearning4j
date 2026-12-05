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

#ifndef LIBND4J_OPS_HELPERS_CPU_ROWBLOCKFOLD_H
#define LIBND4J_OPS_HELPERS_CPU_ROWBLOCKFOLD_H

#include <graph/kernelspec/ReduceBlock.h>
#include <system/common.h>

// The one shared row-block fold every native CPU row kernel that declares a
// KernelSpec reduceBlock (ReduceBlock.h / ADR-0141) must use, so native CPU
// agrees with native CUDA's warpReduceSum/blockReduceSum tree (and every
// compiled lane that reproduces this row's declared order, KernelTemplates.h
// nativeOrderOf) bit-for-bit instead of its own, different association.
// Originally two copies (rms_norm.cpp, layer_norm.cpp); hoisted here so a
// migrated helper never re-derives or re-copies the tree shape.
namespace sd {
namespace ops {
namespace helpers {

constexpr int kRowBlockFoldMaxLanes = 1024;

// Merges a power-of-two-wide (or identity-padded) partials array exactly as
// device_primitives.cuh's warpReduceSum's shuffle-down tree does: position i
// merges with i + width, width halving from n/2 to 1, via `merge`.
template <typename AccT, typename Merge>
static SD_INLINE void rowBlockTreeMerge(AccT* partials, int width, const Merge& merge) {
  for (; width > 0; width /= 2)
    for (int i = 0; i < width; ++i) partials[i] = merge(partials[i], partials[i + width]);
}

// Folds value(i) for i in [0, rowLen) the way the row's resolved block does:
// `lanes` partials starting at `identity`, lane l accumulating elements l,
// l + lanes, l + 2*lanes, ... via `accumulate`, merged by a binary tree
// (via `merge`) within each `group` lanes (one warp's warpReduceSum), then
// one more such tree -- zero(identity)-padded to `group` wide, exactly as
// blockReduceSum pads missing warp slots with the identity -- over the group
// totals. `accumulate` and `merge` may differ (layer_norm's variance pass
// folds each element with its own multiplyAdd step but still MERGES partial
// sums by plain addition); for a plain sum/max/min fold they are the same
// operation, the 2-template-argument overload below.
template <typename AccT, typename Value, typename Accumulate, typename Merge>
static AccT rowBlockFold(LongType rowLen, const kernelspec::ReduceBlock& block, AccT identity, const Value& value,
                         const Accumulate& accumulate, const Merge& merge) {
  const int lanes = block.lanes > 0 ? block.lanes : 1;
  const int group = block.group > 0 ? block.group : lanes;
  AccT partials[kRowBlockFoldMaxLanes];
  for (int i = 0; i < lanes; ++i) partials[i] = identity;
  for (LongType i = 0; i < rowLen; ++i) {
    const int lane = static_cast<int>(i % lanes);
    partials[lane] = accumulate(partials[lane], value(i));
  }
  const int groups = lanes / group;
  for (int g = 0; g < groups; ++g) rowBlockTreeMerge(partials + g * group, group / 2, merge);
  AccT groupTotals[kRowBlockFoldMaxLanes];
  for (int g = 0; g < group; ++g) groupTotals[g] = identity;
  for (int g = 0; g < groups; ++g) groupTotals[g] = partials[g * group];
  rowBlockTreeMerge(groupTotals, group / 2, merge);
  return groupTotals[0];
}

// rms_norm.cpp's own shape: plain addition, identity 0 (sumSq += v * v).
template <typename AccT, typename Value>
static AccT rowBlockFold(LongType rowLen, const kernelspec::ReduceBlock& block, const Value& value) {
  auto add = [](AccT a, AccT b) { return a + b; };
  return rowBlockFold<AccT>(rowLen, block, AccT(0), value, add, add);
}

// layer_norm.cpp's own shape: a caller-supplied per-element accumulate (its
// own multiplyAdd variance step), identity 0, merge always plain addition --
// summing partial SUMS across lanes is addition regardless of how one lane
// folded its own elements into its partial (layer_norm.cpp's own comment on
// this, preserved: the merge step is always plain addition, as
// blockReduceSum's own tree is, regardless of what `accumulate` folded).
template <typename AccT, typename Value, typename Accumulate>
static AccT rowBlockFold(LongType rowLen, const kernelspec::ReduceBlock& block, const Value& value,
                         const Accumulate& accumulate) {
  auto add = [](AccT a, AccT b) { return a + b; };
  return rowBlockFold<AccT>(rowLen, block, AccT(0), value, accumulate, add);
}

// layer_norm.cpp's rowBlockFoldPair: two correlated plain-addition folds
// (the backward pass's sumA and sumAX, from the same per-element value2)
// sharing one lane assignment, each merged by its own tree.
template <typename AccT, typename Value2>
static void rowBlockFoldPair(LongType rowLen, const kernelspec::ReduceBlock& block, const Value2& value2, AccT* out0,
                             AccT* out1) {
  const int lanes = block.lanes > 0 ? block.lanes : 1;
  const int group = block.group > 0 ? block.group : lanes;
  AccT p0[kRowBlockFoldMaxLanes], p1[kRowBlockFoldMaxLanes];
  for (int i = 0; i < lanes; ++i) {
    p0[i] = AccT(0);
    p1[i] = AccT(0);
  }
  for (LongType i = 0; i < rowLen; ++i) {
    const int lane = static_cast<int>(i % lanes);
    AccT v0, v1;
    value2(i, v0, v1);
    p0[lane] += v0;
    p1[lane] += v1;
  }
  auto add = [](AccT a, AccT b) { return a + b; };
  const int groups = lanes / group;
  for (int g = 0; g < groups; ++g) {
    rowBlockTreeMerge(p0 + g * group, group / 2, add);
    rowBlockTreeMerge(p1 + g * group, group / 2, add);
  }
  AccT t0[kRowBlockFoldMaxLanes], t1[kRowBlockFoldMaxLanes];
  for (int g = 0; g < group; ++g) {
    t0[g] = AccT(0);
    t1[g] = AccT(0);
  }
  for (int g = 0; g < groups; ++g) {
    t0[g] = p0[g * group];
    t1[g] = p1[g * group];
  }
  rowBlockTreeMerge(t0, group / 2, add);
  rowBlockTreeMerge(t1, group / 2, add);
  *out0 = t0[0];
  *out1 = t1[0];
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPS_HELPERS_CPU_ROWBLOCKFOLD_H
