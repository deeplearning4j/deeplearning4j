/* ******************************************************************************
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

//
// Kernel status record: how a device kernel that must not write out of range reports a rejected
// request without a host wait and without __trap.
//
// Record format (shared by every owner): KERNEL_STATUS_WORDS raw 32-bit words
//   [0] code     KERNEL_STATUS_OK, or the producer code of the first failure (one code per producer,
//                so a report names the kernel that refused), or KERNEL_STATUS_CLAIMED while a
//                device writer is filling words 1-4;
//   [1] position low word, [2] position high word,
//   [3] limit low word,    [4] limit high word.
// The first failure is sticky until its owner clears the record. A refusing kernel writes nothing
// else: the record replaces the out-of-range write.
//
// Owners:
//   - the plan-owned kv_scatter runtime and the kv_scatter_dynamic status output (kv_scatter.h);
//   - the device's LaunchContext (this header): one record per device for producers that have no
//     plan or op output to carry a status (the KV in-place writers). CUDA owns it here; Vulkan owns
//     one INT32[KERNEL_STATUS_WORDS] pool record per device (execution/vulkan/LaunchContext.cpp),
//     which its compiled lanes claim with KERNEL_STATUS_CLAIM_BIT; CPU has none, because every CPU
//     producer validates the host-resident position and throws the same text describeKernelStatus()
//     renders.
//
// The LaunchContext record surfaces, without a host wait, at:
//   - the entry of the next DeclarableOp::execute on that device (surfaceKernelStatus);
//   - NativeDynamicShapePlan::execute / executeSteadyState entry (consume) and exit (publish);
//   - the native decode loop's token readback (NativeDynamicShapePlan::checkKvScatterStatus).
// Consuming a failure clears the record, so the same process continues with valid requests.
// Every consume and publish asks DebugHelper::streamIsBeingCaptured(stream) first, before any event query or copy:
// under stream capture nothing is queried, published or cleared; a replay publishes at the plan exit.
// CUDA creates the record with the device's managed LaunchContext (LaunchContext::defaultContext()), before any
// capture can begin, so a producer recorded into a graph never allocates it.
//
// The record is the reporting channel for the device-side scatter index checks of
// INC-ca8e9e89a7d2 as well: that migration adds a producer code here instead of a second format.
//
#ifndef LIBND4J_KERNEL_STATUS_RECORD_H
#define LIBND4J_KERNEL_STATUS_RECORD_H

#include <system/common.h>

#include <cstdint>
#include <limits>
#include <string>

namespace sd {

class LaunchContext;
class KernelStatusRecord;

constexpr int KERNEL_STATUS_WORDS = 5;
constexpr int32_t KERNEL_STATUS_OK = 0;
// A device writer won the record and is still filling words 1-4. Never a reportable code.
constexpr int32_t KERNEL_STATUS_CLAIMED = -1;
// Segment ids read on the device (helpers/cuda/segment.cu), whose host copy is stale, so the op cannot check them
// without a host wait. ORDER: sorted ids where an id is negative or smaller than the one before it (position = that
// id, limit = the id before it, or the id itself when it is the first). RANGE: an id outside [0, limit) of the
// classes (position = that id). The segment kernels still drop an id outside their classes; the record turns the
// violation into a refusal. Host-actual ids are checked by the op on the host instead.
constexpr int32_t KERNEL_STATUS_SEGMENT_IDS_ORDER = 14;
constexpr int32_t KERNEL_STATUS_SEGMENT_IDS_RANGE = 15;
static_assert(KERNEL_STATUS_SEGMENT_IDS_ORDER > 0 && KERNEL_STATUS_SEGMENT_IDS_RANGE > 0,
              "a producer code is positive: never KERNEL_STATUS_OK or CLAIMED");
// kv_scatter: position outside [0, limit) of a static buffer (limit = its sequence capacity).
constexpr int32_t KERNEL_STATUS_KV_SCATTER_POSITION = 1;
// KV in-place writers: the window [position, position + rows) does not fit the cache. The record's limit is
// the largest admissible window start, capacity - rows, so the rule is 0 <= position <= limit (a call
// without rows may start at the capacity itself).
constexpr int32_t KERNEL_STATUS_KV_IN_PLACE_WRITE = 2;
constexpr int32_t KERNEL_STATUS_KV_IN_PLACE_WRITE_BSHD = 3;
constexpr int32_t KERNEL_STATUS_KV_QUANTISED_INT8_WRITE = 4;
constexpr int32_t KERNEL_STATUS_KV_QUANTISED_FP8_WRITE = 5;
constexpr int32_t KERNEL_STATUS_KV_QUANTISED_INT4_WRITE = 6;
// Attention over a cache window (helpers/AttentionCacheWindow.h): the window [position, position + rows) does not fit
// the key buffer. As for the writers, the limit is the largest admissible start, keys - rows. The refused call
// attends no key: its output rows are zero.
constexpr int32_t KERNEL_STATUS_ATTENTION_WINDOW = 7;
constexpr int32_t KERNEL_STATUS_ATTENTION_WINDOW_QUANTISED = 8;
constexpr int32_t KERNEL_STATUS_ATTENTION_WINDOW_VALUE_SUM = 9;
// gather / gather_nd asked to check their indices (checkIndices) while the indices are device-resident, so the
// generic op cannot read them without a host wait: the first index outside [0, limit) of the dimension it indexes
// (limit = that dimension's size). The kernel still writes the defined zero slice for it (ADR 0128) and never
// clamps; the record turns it into a refusal. Without checkIndices the zero slice is the whole contract.
constexpr int32_t KERNEL_STATUS_GATHER_INDEX = 10;
constexpr int32_t KERNEL_STATUS_GATHER_ND_INDEX = 11;

// scatter / scatter_nd asked to check their indices (checkIndices): the first index outside [0, limit) of the
// dimension it indexes (scatter: the output's first dimension, its length for a rank-1 output; scatter_nd: the output
// dimension of the offending coordinate). The kernel drops that row's update, as it does without checkIndices; the
// record turns it into a refusal. Host-actual indices are checked by the op on the host instead.
constexpr int32_t KERNEL_STATUS_SCATTER_INDEX = 12;
constexpr int32_t KERNEL_STATUS_SCATTER_ND_INDEX = 13;

// The claim of a writer whose atomics have no compare-and-swap (SPIR-V reached through MLIR's MemRefToSPIRV:
// memref.atomic_rmw add/and/or/min/max only): an atomic OR of this bit into word 0. The one writer that reads
// KERNEL_STATUS_OK fills words 1-4 and ORs its code in; every later writer's OR leaves word 0 as it is. The host reads
// such a record only after the queue completed every writer, and decodeKernelStatus clears the bit, so both protocols
// decode alike. Codes are allocated ascending from 1 and stay below it.
constexpr int32_t KERNEL_STATUS_CLAIM_BIT = int32_t{1} << 30;

/** A decoded status record. */
struct KernelStatusReport {
  int32_t code = KERNEL_STATUS_OK;
  LongType position = 0;
  LongType limit = 0;
};

/** Decode KERNEL_STATUS_WORDS raw status words. */
inline KernelStatusReport decodeKernelStatus(const int32_t* words) {
  KernelStatusReport report;
  // A claim-bit writer (KERNEL_STATUS_CLAIM_BIT) leaves the bit beside its code; CLAIMED (every bit) stays CLAIMED.
  report.code = words[0] == KERNEL_STATUS_CLAIMED ? words[0] : (words[0] & ~KERNEL_STATUS_CLAIM_BIT);
  report.position = static_cast<LongType>((static_cast<uint64_t>(static_cast<uint32_t>(words[2])) << 32) |
                                          static_cast<uint64_t>(static_cast<uint32_t>(words[1])));
  report.limit = static_cast<LongType>((static_cast<uint64_t>(static_cast<uint32_t>(words[4])) << 32) |
                                       static_cast<uint64_t>(static_cast<uint32_t>(words[3])));
  return report;
}

// The claim compares word 0 against KERNEL_STATUS_OK. A compiled lane whose compare-and-swap takes no per-element
// mask (Triton's tt.atomic_cas) compares every element that must not claim against KERNEL_STATUS_UNCLAIMABLE
// instead: word 0 never holds it, so that element's swap never happens. It is no code, no claim and not OK.
constexpr int32_t KERNEL_STATUS_UNCLAIMABLE = std::numeric_limits<int32_t>::min();
static_assert(KERNEL_STATUS_OK != KERNEL_STATUS_UNCLAIMABLE, "word 0 holds KERNEL_STATUS_OK, so it is no sentinel");
static_assert(KERNEL_STATUS_CLAIMED != KERNEL_STATUS_UNCLAIMABLE,
              "word 0 holds KERNEL_STATUS_CLAIMED while a writer fills the record, so it is no sentinel");
// Every producer code is positive, so none is the sentinel, CLAIMED or OK. A new code joins this list.
static_assert(KERNEL_STATUS_KV_SCATTER_POSITION > 0 && KERNEL_STATUS_KV_IN_PLACE_WRITE > 0 &&
                  KERNEL_STATUS_KV_IN_PLACE_WRITE_BSHD > 0 && KERNEL_STATUS_KV_QUANTISED_INT8_WRITE > 0 &&
                  KERNEL_STATUS_KV_QUANTISED_FP8_WRITE > 0 && KERNEL_STATUS_KV_QUANTISED_INT4_WRITE > 0 &&
                  KERNEL_STATUS_ATTENTION_WINDOW > 0 && KERNEL_STATUS_ATTENTION_WINDOW_QUANTISED > 0 &&
                  KERNEL_STATUS_ATTENTION_WINDOW_VALUE_SUM > 0 && KERNEL_STATUS_GATHER_INDEX > 0 &&
                  KERNEL_STATUS_GATHER_ND_INDEX > 0 && KERNEL_STATUS_SCATTER_INDEX > 0 &&
                  KERNEL_STATUS_SCATTER_ND_INDEX > 0 && KERNEL_STATUS_SEGMENT_IDS_ORDER > 0 &&
                  KERNEL_STATUS_SEGMENT_IDS_RANGE > 0,
              "a producer code is positive: never KERNEL_STATUS_OK, CLAIMED or UNCLAIMABLE");

/** The producer a code names ("kvInPlaceWrite", ...); "unknown producer" for a code no producer owns. */
SD_LIB_EXPORT const char* kernelStatusProducer(int32_t code);

/** The diagnostic of a failed report. Device records and CPU throws render the same text. */
SD_LIB_EXPORT std::string describeKernelStatus(const KernelStatusReport& report);

/** Throw describeKernelStatus(report). CPU producers use it so their refusal reads like the device record. */
[[noreturn]] SD_LIB_EXPORT void throwKernelStatus(const KernelStatusReport& report);

/**
 * Non-blocking: if a publication of the context's device record has landed and carries a failure, clear
 * the record (ordered on the stream, after the publication), fill `report` and return true. Returns false
 * when the backend has no device record, nothing was ever recorded, the publication is in flight, it
 * carries no failure, or `streamPtr`'s stream is being captured (the failure stays for a later consumer).
 * `streamPtr` is a stream POINTER (cudaStream_t*), or nullptr for the context's stream.
 */
SD_LIB_EXPORT bool consumeKernelStatus(LaunchContext* context, void* streamPtr, KernelStatusReport& report);

/** consumeKernelStatus on the context's stream; throws describeKernelStatus() of a consumed failure. */
SD_LIB_EXPORT void surfaceKernelStatus(LaunchContext* context);

/**
 * Asynchronously publish the context's device record to its host mirror (D2H + event on the stream). No
 * host wait. Skipped while the stream is being captured, while the previous publication is in flight
 * (the record is sticky, so a later publication carries the failure), or when nothing was ever recorded.
 * `streamPtr` as in consumeKernelStatus.
 */
SD_LIB_EXPORT void publishKernelStatus(LaunchContext* context, void* streamPtr);

#if defined(SD_CUDA)
/**
 * The device words producers pass to their kernels. The record exists from the device's first
 * LaunchContext::defaultContext(); creating it later while the context's stream is being captured is an
 * invariant violation and throws.
 */
SD_LIB_HIDDEN int32_t* kernelStatusDeviceWords(LaunchContext* context);

/** Allocate a cleared record on `deviceId`; the clear is ordered on `streamValue` (a cudaStream_t). */
SD_LIB_HIDDEN KernelStatusRecord* createKernelStatusRecord(int deviceId, void* streamValue);
#endif

// matrix_band_part over bound tensors (inputs 1 and 2), which the CUDA kernel reads on every launch: the first bound its
// limit refuses (position = the bound, limit = the matrix rows for the lower bound, its columns for the upper one). A
// bound is admitted when negative (keep every diagonal on that side) or at most its limit (TF's rule). The kernel still
// writes the band as given (a bound above its limit keeps every diagonal on its side); the record turns it into a
// refusal.
// CPU and host-actual bounds refuse at the call with the same text.
constexpr int32_t KERNEL_STATUS_MATRIX_BAND_LOWER = 16;
constexpr int32_t KERNEL_STATUS_MATRIX_BAND_UPPER = 17;
static_assert(KERNEL_STATUS_MATRIX_BAND_LOWER > 0 && KERNEL_STATUS_MATRIX_BAND_UPPER > 0,
              "a producer code is positive: never KERNEL_STATUS_OK or KERNEL_STATUS_CLAIMED");
// The largest code so far; a new code joins here, and every code stays below the claim bit.
static_assert(KERNEL_STATUS_MATRIX_BAND_UPPER < KERNEL_STATUS_CLAIM_BIT,
              "a producer code stays below KERNEL_STATUS_CLAIM_BIT, which a claim-bit writer ORs beside it");

#if defined(__CUDACC__)
/**
 * Record a failure from device code: the first writer claims the record, fills words 1-4, then publishes
 * its code; later writers leave the first failure in place. Any number of threads may call it (the claim is one
 * atomicCAS); a producer that can refuse once per launch calls it from one thread.
 */
SD_INLINE SD_DEVICE void recordKernelStatus(int32_t* words, int32_t code, LongType position, LongType limit) {
  if (atomicCAS(reinterpret_cast<int*>(words), static_cast<int>(KERNEL_STATUS_OK),
                static_cast<int>(KERNEL_STATUS_CLAIMED)) != static_cast<int>(KERNEL_STATUS_OK)) {
    return;
  }
  const auto upos = static_cast<unsigned long long>(position);
  const auto ulim = static_cast<unsigned long long>(limit);
  words[1] = static_cast<int32_t>(static_cast<uint32_t>(upos & 0xffffffffull));
  words[2] = static_cast<int32_t>(static_cast<uint32_t>(upos >> 32));
  words[3] = static_cast<int32_t>(static_cast<uint32_t>(ulim & 0xffffffffull));
  words[4] = static_cast<int32_t>(static_cast<uint32_t>(ulim >> 32));
  __threadfence();
  atomicExch(reinterpret_cast<int*>(words), static_cast<int>(code));
}
#endif

}  // namespace sd

#endif  // LIBND4J_KERNEL_STATUS_RECORD_H
