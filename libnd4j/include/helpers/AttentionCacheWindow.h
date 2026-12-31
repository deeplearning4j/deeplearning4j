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

#ifndef LIBND4J_ATTENTION_CACHE_WINDOW_H
#define LIBND4J_ATTENTION_CACHE_WINDOW_H

#include <system/common.h>

namespace sd {

// The key bound of one attention call over a key buffer of seqKV rows, the one rule every fused attention kernel
// shares: FlashAttentionHelper's CPU rows (cpuDecode4D_, cpuBoundedWeightedValueSum4D_), its CUDA kernels
// (fusedGQAAttentionWithScores4DKernel, fusedGQADecodeKernel, the INT8 decode kernel, boundedWeightedValueSum4DKernel)
// and the CPU INT8 decode (fusedGQADecodeQuantisedCpu).
//
// A current window is a call that hands the cache position (`position`, the op's INT64 cache_position, read where
// it lives: a host pointer on host builds, the device pointer inside a CUDA kernel, so a captured graph replays
// whatever value it holds) beside currentSeq >= 0 producer rows. A caller passes position == nullptr for a call
// without a window.
//   - A window with rows (currentSeq > 0) that fits the buffer (0 <= start <= seqKV - currentSeq): rows
//     [start, start + currentSeq) are read from the window, the written prefix is [0, start + currentSeq), and query
//     row qi sits at cache row start + qi.
//   - A window without rows (currentSeq == 0, 0 <= start <= seqKV): the call adds no key. The written prefix is
//     [0, start) and the query rows are right-aligned to it, qi at max(start - seqQ, 0) + qi -- the very bound a
//     call without a window has over a buffer of exactly those start rows (concat mode over the past
//     cache[.., :start, ..]). start == 0 is an empty prefix: every row sees no key, a zero-mass row, which the
//     shared softmax outputs as zeros (OnlineSoftmaxTemplates.h softmaxInverseMass).
//   - No window: the prefix is the whole buffer [0, seqKV), the query rows right-aligned to its end,
//     qi at max(seqKV - seqQ, 0) + qi.
//   - A window outside those ranges (start < 0, or start + currentSeq > seqKV) is refused, by the whole-window rule
//     of the KV in-place writers (kv_scatter.h): a call never attends rows its writer refuses to write.
//     positionOutOfRange is set, with requestedStart and startLimit = seqKV - currentSeq (the largest admissible
//     start). The window attends no key (writtenKV 0), so every row is a zero-mass row and outputs zeros. A CUDA
//     kernel records its producer code (KERNEL_STATUS_ATTENTION_*, execution/KernelStatusRecord.h) from one thread
//     of the launch; a CPU kernel throws the same text (throwKernelStatus) before computing any row.
// A causal call further caps row qi's keys at queryPosition(qi) + 1.
struct AttentionCacheWindow {
  // The window's first cache row, or -1 without a valid window.
  LongType start;
  // Keys [0, writtenKV) are attended (before the causal cap); rows past it are unwritten or stale.
  LongType writtenKV;
  // Query row qi sits at cache row queryOffset + qi.
  LongType queryOffset;
  // Whether rows [start, start + currentSeq) are read from the current window instead of the buffer.
  bool readsWindow;
  // Whether the call handed a window whose position is outside its range (refused, see above).
  bool positionOutOfRange;
  // The window start the call asked for (the position's value, -1 without a window) and the largest admissible
  // start, seqKV - currentSeq: the report a refusal carries.
  LongType requestedStart;
  LongType startLimit;

  SD_HOST_DEVICE SD_INLINE LongType queryPosition(LongType queryRow) const { return queryOffset + queryRow; }
};

SD_HOST_DEVICE SD_INLINE AttentionCacheWindow attentionCacheWindow(const LongType* position, LongType currentSeq,
                                                                   LongType seqKV, LongType seqQ) {
  const LongType start = position != nullptr ? position[0] : -1;
  const LongType startLimit = seqKV - currentSeq;
  // Whole window: [start, start + currentSeq) inside [0, seqKV); a window without rows may start at seqKV itself.
  const bool valid = position != nullptr && currentSeq >= 0 && start >= 0 && start <= startLimit;
  AttentionCacheWindow window;
  window.positionOutOfRange = position != nullptr && !valid;
  window.requestedStart = start;
  window.startLimit = startLimit;
  window.readsWindow = valid && currentSeq > 0;
  window.start = valid ? start : -1;
  // A valid window's prefix ends at start + currentSeq (<= seqKV); a refused one attends no key.
  window.writtenKV = valid ? start + currentSeq : (window.positionOutOfRange ? 0 : seqKV);
  window.queryOffset = window.readsWindow ? start : (window.writtenKV > seqQ ? window.writtenKV - seqQ : 0);
  return window;
}

struct KvPositionArg {
  const LongType* ptr;
  LongType batchStride;

  SD_HOST_DEVICE SD_INLINE KvPositionArg() : ptr(nullptr), batchStride(0) {}
  SD_HOST_DEVICE SD_INLINE KvPositionArg(const LongType* p, LongType stride = 0) : ptr(p), batchStride(stride) {}
  SD_HOST_DEVICE SD_INLINE const LongType* atBatch(LongType batchIdx) const {
    return ptr != nullptr ? (ptr + batchIdx * batchStride) : nullptr;
  }
};

SD_HOST_DEVICE SD_INLINE AttentionCacheWindow attentionCacheWindowForBatch(const LongType* position,
                                                                           LongType posBatchStride,
                                                                           LongType batchIdx,
                                                                           LongType currentSeq,
                                                                           LongType seqKV,
                                                                           LongType seqQ) {
  return attentionCacheWindow(position != nullptr ? (position + batchIdx * posBatchStride) : nullptr,
                              currentSeq, seqKV, seqQ);
}

}  // namespace sd

#endif  // LIBND4J_ATTENTION_CACHE_WINDOW_H
