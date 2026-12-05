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

#ifndef LIBND4J_KERNELSPEC_MATMULEPILOGUEBINDING_H
#define LIBND4J_KERNELSPEC_MATMULEPILOGUEBINDING_H

#include <array/NDArray.h>
#include <graph/kernelspec/EpilogueDescriptor.h>

#include <cstdint>

// How a fused producer epilogue chain reaches the native helper that may
// apply it, and how the chain learns what was applied. The producer is an op
// whose native helper can append a bias, a residual add and/or an activation
// (EpilogueDescriptor.h's chain order):
//   MATMUL         FusionPass MATMUL_BIAS_ACTIVATION: matmul [-> bias add]
//                  [-> residual add] [-> activation] [-> residual add]
//   BIASED_MATMUL  the same chain after a GEMM that consumed its own bias
//                  operand (xw_plus_b, isBiasedGemmRow): no bias member
//   CONVOLUTION    FusionPass CONVOLUTION_BIAS_ACTIVATION: conv [-> bias add]
//                  [-> residual add] [-> activation] [-> residual add], the
//                  bias add only for a conv without its own bias operand
//   NORM           FusionPass NORM_ACTIVATION: forward batchnorm -> activation, and nothing
//                  else -- no bias member (the row's own gamma/beta already serve the affine
//                  role a second bias would double-apply) and no residual member either.
// A delegated op is exactly one vendor call (ADR-0184), so no delegation backend claims an
// offer: the consumers are the native matmul helpers (cuBLASLt in helpers/cuda/MmulHelper.cu and
// Vulkan's xw_plus_b program in helpers/vulkan/MmulHelper.cpp, both for MATMUL). A producer kind
// with no consumer leaves every member to execute as its own op, exactly as EpilogueOffer's own
// "an offer nobody claims leaves every member to execute" contract guarantees.
//
// The plan OFFERS the chain's central EpilogueDescriptor for one producer
// execution, bound to the exact output extent (data buffer, element offset,
// length) the producer writes and to the producer kind. A consumer of that
// kind that writes exactly that extent may CLAIM it, decides
// with admitEpilogue against its own declared profile how many chain members
// it applies, and records that count only after it has enqueued them. The
// chain's members then skip only what was recorded for THIS execution of THIS
// plan; everything else executes as the ordinary op.
//
// The kind is part of the claim: a native convolution lowers to a GEMM that
// writes the convolution's own output extent, and that inner GEMM must never
// claim (and apply along its own N axis) the convolution's channel bias.
// Likewise native xw_plus_b runs a plain GEMM into its output and adds its
// bias afterwards: that inner GEMM (a MATMUL consumer) must never apply the
// BIASED_MATMUL chain's activation before the bias exists.
//
// Consequently no path can drop a member: a consumer that does not run (a
// different GEMM path, a capture-time Lt fallback, a nested call on a
// temporary, a batched sub-problem) never records a count, and an offer that
// nobody claims leaves every member to execute. The record is keyed by the
// output extent and the plan's execution generation, never by thread or by
// an integer epilogue code.
//
// Host bookkeeping only (one mutex, one map): no CUDA call, safe on a capture
// or replay dispatch path.
namespace sd {
namespace kernelspec {

enum class EpilogueProducer : uint8_t { MATMUL = 0, CONVOLUTION = 1, BIASED_MATMUL = 2, NORM = 3 };

// The chain members an offered descriptor carries (epilogueChainOrder).
SD_LIB_EXPORT int epilogueChainMembers(const EpilogueDescriptor& offered);
// The 1-based position of the member with `role` in that order (0: the
// descriptor has no such member). FusionPass stores it on each member slot.
SD_LIB_EXPORT int epilogueMemberOrdinal(const EpilogueDescriptor& offered, EpilogueMember role);

// Whether `bias` is bindable as a dense, rank-1, `channels`-length bias operand of the SAME dtype as
// `referenceType` (the producer's own output/C dtype) -- the ONE shape rule a claimed
// EpilogueClaim::bias or a vendor's own declared bias INPUT role needs, regardless of which of
// the two it is. `bias` may be null (not bindable). Contiguity is checked on the last axis
// (stride(rank - 1) == 1).
//
// Takes `const NDArray*` and `const_cast`s internally to reach NDArray's own (non-const-
// qualified) accessors -- the same idiom accelerateUtils.cpp's own denseFloat32/sameOps already
// use for this exact reason, not a new pattern.
//
// Callers: cuBLASLt (helpers/cuda/MmulHelper.cu) and Vulkan (helpers/vulkan/MmulHelper.cpp) for a
// claimed epilogue's bias, and Accelerate's convolution for its own bias operand and its bias
// gradient (accelerateUtils.cpp).
SD_LIB_EXPORT bool matmulBiasBindable(const NDArray* bias, DataType referenceType, LongType channels);

// What a consumer claimed.
struct EpilogueClaim {
  EpilogueDescriptor descriptor;  // members; the producer's own linear part is the consumer's
  NDArray* bias = nullptr;        // null when the chain has no bias member
  // The residual operand (the producer output's shape; null without a
  // residual member). A consumer binds it only after checking its shape,
  // type and that it does not overlap the output.
  NDArray* residual = nullptr;
  int members = 0;                // chain members offered (epilogueChainMembers)
};

// The plan-side offer for one producer execution (RAII: the offer closes
// when this goes out of scope; the recorded consumption stays for the
// members).
class SD_LIB_EXPORT EpilogueOffer {
 public:
  EpilogueOffer() = default;
  EpilogueOffer(const EpilogueOffer&) = delete;
  EpilogueOffer& operator=(const EpilogueOffer&) = delete;
  ~EpilogueOffer();

  // Opens the offer for `output`'s extent. `plan`/`generation` identify the
  // plan execution whose members will consult the record. A descriptor with
  // a bias (residual) member opens only with its bias (residual) array.
  void open(EpilogueProducer producer, const EpilogueDescriptor& descriptor, NDArray* bias, NDArray* output,
            const void* plan, int64_t generation, NDArray* residual = nullptr);
  // Forgets a consumption by an attempt that failed (before a retry).
  void reopen();
  // Members a consumer applied (0 when none claimed).
  int consumed() const;
  bool active() const { return active_; }

 private:
  const void* buffer_ = nullptr;
  LongType offset_ = 0;
  LongType length_ = 0;
  bool active_ = false;
};

// Forgets any record for `output` (every member of its chain executes): a
// producer that executes without an offer retires a stale one.
SD_LIB_EXPORT void withdrawEpilogue(NDArray* output);

// Cheap pre-check for consumers (one relaxed atomic load): no offer is open
// anywhere in the process.
SD_LIB_EXPORT bool anyEpilogueOffered();
// Consumer: the open, unconsumed offer of `producer` for exactly `output`'s
// extent.
SD_LIB_EXPORT bool claimEpilogue(EpilogueProducer producer, NDArray* output, EpilogueClaim& claim);
// Consumer: whether an open, unconsumed offer of `producer` exists for
// `output` (no claim).
SD_LIB_EXPORT bool epilogueOffered(EpilogueProducer producer, NDArray* output);
// Consumer: the first `members` chain members were enqueued for `output`.
SD_LIB_EXPORT void consumeEpilogue(NDArray* output, int members);

// Chain member `ordinal` (epilogueMemberOrdinal) whose in-place input is the
// producer's output: whether the producer's consumer applied it in this plan
// execution. The last member retires the record.
SD_LIB_EXPORT bool epilogueMemberApplied(NDArray* producerOutput, int ordinal, const void* plan, int64_t generation);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_MATMULEPILOGUEBINDING_H
