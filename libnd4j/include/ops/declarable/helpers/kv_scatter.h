/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#ifndef LIBND4J_HELPERS_KV_SCATTER_H
#define LIBND4J_HELPERS_KV_SCATTER_H

#include <system/op_boilerplate.h>
#include <array/NDArray.h>
#include <execution/KernelStatusRecord.h>

#include <cstdint>
#include <string>

namespace sd {
namespace graph { struct GraphCompilationPolicy; }
namespace ops {
namespace helpers {

/**
 * Copy present[batch, heads, lastPos, dim] -> output[batch, heads, cachePos, dim]
 *
 * @param present   [batch, heads, seqLen, dim] source tensor
 * @param output    [batch, heads, maxKvLen, dim] destination tensor (modified in-place)
 * @param cachePos  position along dim 2 in output to write to
 * @param context   launch context
 */
SD_LIB_HIDDEN void kvScatter(NDArray* present, NDArray* output,
                              LongType cachePos, LaunchContext* context);

/**
 * Descriptor for one KV scatter entry in the batched kernel.
 */
struct KvScatterEntry {
    const void* srcPtr;   // present's specialBuffer
    void* dstPtr;         // static buffer's specialBuffer
    LongType heads;
    LongType srcSeqLen;
    LongType dstSeqLen;
    LongType dim;
    LongType lastPos;     // srcSeqLen - 1
    LongType cachePos;
};

/**
 * Batch multiple KV scatter operations into a single kernel launch.
 * Eliminates per-mapping kernel launch overhead (60 launches → 1).
 *
 * @param entries    array of scatter descriptors
 * @param numEntries number of entries
 * @param dtype      data type of all entries (must be uniform)
 * @param context    launch context
 */
SD_LIB_HIDDEN void kvScatterBatched(const KvScatterEntry* entries, int numEntries,
                                      DataType dtype, LaunchContext* context);

// ═══════════════════════════════════════════════════════════════════════════════
// Checked dynamic-position KV scatter (kv_scatter_dynamic and the DSP plan's
// post-execute scatter).
//
// The cache position is an int64 scalar that lives where the backend executes
// (device memory on CUDA/Vulkan, host memory on CPU). The kernel reads it, range
// checks it against each static buffer's sequence capacity and, on failure,
// writes a status record instead of writing out of bounds. The position is
// advanced on the execution stream after the scatter; nothing on the hot path
// reads it from the host.
//
// Status record: the kernel status record format (execution/KernelStatusRecord.h),
// KV_SCATTER_STATUS_WORDS raw 32-bit words
//   [0] code (KV_SCATTER_STATUS_OK / KV_SCATTER_STATUS_POSITION_OUT_OF_RANGE),
//   [1] position low word, [2] position high word,
//   [3] limit low word,    [4] limit high word.
// The first failure is sticky until the record is cleared. As an NDArray the
// record is a FLOAT32 [KV_SCATTER_STATUS_WORDS] buffer holding these raw words
// (the Vulkan kernel ABI requires floating outputs); read it through
// decodeKernelStatus, never as float values. The plan runtime and the op output
// own their records; the KV in-place writers below record into the device's
// LaunchContext record instead.
// ═══════════════════════════════════════════════════════════════════════════════

constexpr int KV_SCATTER_STATUS_WORDS = KERNEL_STATUS_WORDS;
constexpr int32_t KV_SCATTER_STATUS_OK = KERNEL_STATUS_OK;
constexpr int32_t KV_SCATTER_STATUS_POSITION_OUT_OF_RANGE = KERNEL_STATUS_KV_SCATTER_POSITION;

/** Decoded status record of the checked scatter. */
using KvScatterStatusReport = KernelStatusReport;

/**
 * Checked scatter: for every pair i,
 *   statics[i][b, h, pos, :] = presents[i][b, h, presents[i].sizeAt(2) - 1, :]
 * where pos is read from `position` (INT64, one element) on the execution
 * stream. A position outside [0, statics[i].sizeAt(2)) writes nothing for that
 * pair and records KV_SCATTER_STATUS_POSITION_OUT_OF_RANGE in `status`.
 * Every array is rank 4 [batch, heads, seq, dim]; strides are honoured.
 */
SD_LIB_HIDDEN void kvScatterDynamic(NDArray* position, NDArray* status,
                                    NDArray** statics, NDArray** presents,
                                    int numPairs, LaunchContext* context);

/** position += 1 on the execution stream, ordered after earlier work. */
SD_LIB_HIDDEN void kvScatterAdvance(NDArray* position, LaunchContext* context);

/**
 * Backend-owned state of a plan-managed checked scatter: the caller-owned
 * position scalar, a device status record and the asynchronous publication of
 * that record to the host. Created once at configure time.
 */
struct KvScatterRuntime;

/**
 * Create the runtime for a caller-owned position scalar. The scalar must live
 * where the backend executes (device memory of the launch context's device on
 * CUDA/Vulkan). Returns nullptr and fills `error` when it does not. The plan's
 * artifact policy is retained for Vulkan descriptor dispatch (no eager-policy
 * override of a precompiled-only plan).
 */
SD_LIB_HIDDEN KvScatterRuntime* kvScatterRuntimeCreate(LongType* position, LaunchContext* context,
                                                       std::string& error,
                                                       const graph::GraphCompilationPolicy& policy);

/** Wait for the runtime's queued work and release it. Null is a no-op. */
SD_LIB_HIDDEN void kvScatterRuntimeDestroy(KvScatterRuntime* runtime);

/**
 * Enqueue the checked scatter of every pair, the device-side position advance
 * and the asynchronous publication of the status record. No host wait.
 * Throws when the work cannot be enqueued.
 */
SD_LIB_HIDDEN void kvScatterRuntimeScatter(KvScatterRuntime* runtime, NDArray** statics,
                                           NDArray** presents, int numPairs, LaunchContext* context);

/**
 * Non-blocking: if a published status record has landed, decode it into
 * `report` and return true. Returns false when no new record is available.
 */
SD_LIB_HIDDEN bool kvScatterRuntimePoll(KvScatterRuntime* runtime, KvScatterStatusReport& report);

/** Set the position and clear the status record on the execution stream. */
SD_LIB_HIDDEN void kvScatterRuntimeReset(KvScatterRuntime* runtime, LongType position,
                                         LaunchContext* context);

/**
 * Read the position and the status record: one asynchronous copy plus one wait
 * on the execution stream (the only host wait of the runtime).
 */
SD_LIB_HIDDEN LongType kvScatterRuntimeRead(KvScatterRuntime* runtime, LaunchContext* context,
                                            KvScatterStatusReport& report);

/**
 * Write new K/V data at cache_position into the past KV buffer in-place.
 *
 * Cache position is read from a device-side pointer (CUDA) or host pointer (CPU),
 * making this CUDA graph compatible: the pointer address is baked in at capture
 * time; the value changes between replays.
 *
 * Layout: pastKv is BHSD [batch, numKvHeads, maxSeqLen, headDim].
 *         newKv is BSHD [batch, seqKV, numKvHeads, headDim] after reshape.
 *         Typically seqKV=1 during decode.
 *
 * The kernel writes newKv[b, s, h, d] → pastKv[b, h, cachePos+s, d].
 *
 * Whole-window admission: the window [cachePos, cachePos + seqKV) must fit
 * maxSeqLen (seqKV == 0 admits cachePos == maxSeqLen). Otherwise nothing is
 * written: CPU throws, CUDA records KERNEL_STATUS_KV_IN_PLACE_WRITE in the
 * device's LaunchContext kernel status record (execution/KernelStatusRecord.h),
 * surfaced at the next op, plan boundary or decode readback.
 *
 * @param pastKv      [batch, numKvHeads, maxSeqLen, headDim] BHSD — modified in-place
 * @param newKv       [batch, seqKV, numKvHeads, headDim] BSHD — source data
 * @param cachePosPtr pointer to int64 cache position (device on CUDA, host on CPU)
 * @param context     launch context
 */
SD_LIB_HIDDEN void kvInPlaceWrite(NDArray* pastKv, NDArray* newKv,
                                   const void* cachePosPtr, LaunchContext* context,
                                   LongType cachePosBatchStride = 0);

/**
 * Fused K+V pair variant of kvInPlaceWrite (BHSD pastK/pastV, BSHD newK/newV).
 * Executes both K and V scatters in a single CUDA kernel launch when their
 * dtypes and batch/seq/head geometry match, falling back to sequential
 * kvInPlaceWrite calls otherwise. Preserves whole-window admission and refusal
 * precedence (K checked before V).
 */
SD_LIB_HIDDEN void kvInPlaceWritePair(NDArray* pastK, NDArray* newK,
                                       NDArray* pastV, NDArray* newV,
                                       const void* cachePosPtr, LaunchContext* context,
                                       LongType cachePosBatchStride = 0);

/**
 * Write new K/V data at cache_position into a BSHD-layout KV cache in-place.
 *
 * Unlike kvInPlaceWrite (BHSD pastKv, BSHD newKv), both arrays here are BSHD.
 * This is used by dot_product_attention_v2 where the KV cache is BSHD.
 *
 * Rank-4 BSHD (including arbitrary strided views):
 *              cache [batch, maxSeqLen, numKvHeads, headDim]
 *              newKv  [batch, seqKV, numKvHeads, headDim]
 *              Writes newKv[b, s, h, d] → cache[b, cachePos+s, h, d].
 *
 * Rank-3 BSF:  cache [batch, maxSeqLen, features]
 *              newKv  [batch, seqKV, features]
 *              Writes newKv[b, s, f] → cache[b, cachePos+s, f].
 *
 * Cache position is read from a device-side pointer (CUDA) or host pointer (CPU),
 * making this CUDA graph compatible.
 *
 * Source and cache strides are honored; neither array is required to be C-contiguous.
 *
 * Whole-window admission as kvInPlaceWrite (KERNEL_STATUS_KV_IN_PLACE_WRITE_BSHD).
 *
 * @param cache       BSHD [batch, maxSeqLen, heads, dim] or BSF [batch, maxSeqLen, features] — modified in-place
 * @param newKv       BSHD [batch, seqKV, heads, dim] or BSF [batch, seqKV, features] — source data
 * @param cachePosPtr pointer to int64 cache position (device on CUDA, host on CPU)
 * @param context     launch context
 */
SD_LIB_HIDDEN void kvInPlaceWriteBSHD(NDArray* cache, NDArray* newKv,
                                       const void* cachePosPtr, LaunchContext* context,
                                       LongType cachePosBatchStride = 0);

/**
 * Fused K+V pair variant of kvInPlaceWriteBSHD (BSHD/BSF caches and sources).
 * Executes both K and V scatters in a single CUDA kernel launch when their
 * dtypes, rank, and batch/seq geometry match, falling back to sequential
 * kvInPlaceWriteBSHD calls otherwise. Preserves whole-window admission and
 * refusal precedence (K checked before V).
 */
SD_LIB_HIDDEN void kvInPlaceWriteBSHDPair(NDArray* cacheK, NDArray* newK,
                                           NDArray* cacheV, NDArray* newV,
                                           const void* cachePosPtr, LaunchContext* context,
                                           LongType cachePosBatchStride = 0);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
