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

#ifndef LIBND4J_KERNELSPEC_ATTENTIONREGIONMAPPING_H
#define LIBND4J_KERNELSPEC_ATTENTIONREGIONMAPPING_H

#include <graph/kernelspec/AttentionContract.h>
#include <graph/kernelspec/RowDispatch.h>

#include <string>
#include <vector>

// ADR-0159 Section 3t: the ATTENTION/1 delegation region, projected from the one shared
// AttentionContract (RowDispatch::attention, filled by describeAttentionFamily through
// describeAttentionContract -- the same decode the Triton stage hooks, the oneDNN Graph / OpenVINO
// partition lanes and MLX read). Nothing here re-decodes an op's inputs or args: every fact below
// is a field of that contract, so a delegated vendor and every lowering lane admit the same calls
// for the same reasons.
//
// Where a call is declined, and why (one place per reason):
//   - AttentionContract (describeAttentionContract): a rank >= 1 query/value mask ("query/value
//     mask"), training dropout ("dropout"), INT8 KV caches/scales, and an op output other than 0
//     that a later slot or the caller reads ("output N is read; only output 0 is written"). The
//     region never sees these calls.
//   - projectAttentionRegion (below): the two contract cases ATTENTION/1 has no vocabulary for --
//     the in-place KV-cache write at a device cache position, and ONNX past-KV dual buffers
//     (attentionRegionCacheWriteDecline / attentionRegionDualBufferDecline).
//   - A vendor mapping's constraints (attentionRegionMapping): the causal alignment it builds; no
//     sliding window; BSHD Q/K. A non-matching call simply resolves no mapping.
//   - A vendor primitive's capability(): what only that vendor knows (oneDNN: f32 only, no grouped
//     KV heads, the compiled partition).
//
// The projected attribute vocabulary ("constraint" names are matched at resolution and carried on
// the call's constraints; the rest pass through):
//   compute_type             {accumulator}                                         (constraint)
//   storage_type             {storage}                                             (constraint)
//   attention_causal         {AttentionCausalAlignment}                            (constraint)
//   attention_window         {window}   0 = unwindowed                             (constraint)
//   attention_layout         {qIsBSHD, kIsBSHD}                                    (constraint)
//   attention_roles          {q, k, v, bias}   region-input positions, bias -1 when absent
//   attention_heads          {batch, qHeads, kvHeads, seqQ, seqK, headDim, valueDim}
//   attention_scale          {scale}   resolved: the op's own scale, else 1 / sqrt(headDim)
//   attention_softmax_policy {fullyExcludedRowIsZero (always 1), normalizeBeforePv}
//   attention_projection_roles {wq, wk, wv, wo}   region-input positions; PROJECTED ROWS ONLY
//     (AttentionContract::projected) -- q/k/v under attention_roles are then the RAW,
//     pre-projection operands (not yet head-split) and attention_heads is already the
//     POST-projection geometry (attentionProjectionGeometry); a consumer admitting a
//     projected row reads both attribute sets together. Absent entirely for an unprojected
//     row: every attribute this region projects for one stays exactly what it was before
//     this field existed (resolveProgramRegionMapping's closed-world attribute check means a
//     mapping that does not pass this name through can never resolve a projected row, same
//     as before -- only a NEW mapping built to read it can).
// Every slot input binds in the native op's order (variadic): the roles name Q/K/V/bias among them,
// and the remaining inputs are the op's ignored placeholders (empty or rank-0 masks, absent caches).
// The one result is output 0, [B, Sq, Hq, Dv] (or [B, Sq, Hq * Dv] for packed Q).
//
// Semantics a vendor must reproduce (AttentionContract.h): out = softmax(scale * Q K^T + bias) V
// per (batch, query head), query head h reading KV head h / (qHeads / kvHeads). The bias is
// [.., seqQ, cols >= seqK] and its first seqK columns apply (rank 4 is [batch, 1 or qHeads, seqQ,
// cols]; ranks 2 and 3 occur only for batch 1). A key a row cannot see contributes nothing, and a
// row that sees no key at all (a bias that excludes every key with -inf) outputs zeros.
namespace sd {
namespace kernelspec {

// Which keys a causal query row sees. Query row r sits at key position r + max(seqK - seqQ, 0)
// (AttentionContract.h) and sees keys up to it.
//   NONE:         every key (non-causal, or causal with one query row that sits at the last key
//                 and no window).
//   TOP_LEFT:     row r sees keys [0, r] (seqK <= seqQ: the offset is 0).
//   BOTTOM_RIGHT: row r sees keys [0, r + seqK - seqQ] (seqK > seqQ > 1, or one row with a window).
enum class AttentionCausalAlignment : int { NONE = 0, TOP_LEFT = 1, BOTTOM_RIGHT = 2 };

// The contract's causal mask as the alignment above (NONE when the contract is not causal).
AttentionCausalAlignment attentionCausalAlignment(const AttentionContract& contract);

// The projection's own typed declines: the contract admits these calls, ATTENTION/1 states neither.
const char* attentionRegionCacheWriteDecline();
const char* attentionRegionDualBufferDecline();

// dispatchProgramMetadata's ATTENTION case: fills `result` with the vocabulary above and returns
// true, or sets result.reason and returns false.
bool projectAttentionRegion(const RowDispatch& d, DispatchProgramMetadata& result);

// The ATTENTION/1 mapping a vendor SDPA primitive registers: one storage type computed in
// `compute`, one causal alignment, unwindowed, BSHD Q and K. Declares approximateTranscendental:
// every vendor SDPA evaluates the softmax's exp and its row reductions in its own order, so its
// result is bound-close to native, never bit-identical.
ProgramApiMapping attentionRegionMapping(const std::string& api, const std::string& entry, int revision,
                                         DataType storage, DataType compute, AttentionCausalAlignment causal,
                                         ProgramRoute route = ProgramRoute::DELEGATE);

// The one shared decode every ATTENTION/1 VendorPrimitive calls instead of parsing call attributes
// itself. `reason` non-empty means the call's attributes do not state a complete region (never
// expected for a call projectAttentionRegion produced).
struct AttentionRegion {
  std::string reason;
  bool ok() const { return reason.empty(); }

  // Positions in the call's inputs (every slot input, in the native op's order); bias is -1 when
  // the call has none.
  int qInput = -1, kInput = -1, vInput = -1, biasInput = -1;
  int batch = 0, qHeads = 0, kvHeads = 0, seqQ = 0, seqK = 0, headDim = 0, valueDim = 0;
  bool qIsBSHD = true, kIsBSHD = true;
  AttentionCausalAlignment causal = AttentionCausalAlignment::NONE;
  int window = 0;
  float scale = 1.0f;
  bool fullyExcludedRowIsZero = true;
  bool normalizeBeforePv = true;
  // Positions in the call's inputs of the Wq/Wk/Wv/Wo projection weights
  // (attention_projection_roles); -1 for every role when the call's own
  // mapping never passed that attribute through (every unprojected row, and
  // any projected row resolved against a mapping with no projection
  // vocabulary -- decodeAttentionRegion leaves them at this default rather
  // than failing, since the attribute is optional/conditional, read through
  // callAttribute, never the throwing callInts/callReals/callText).
  bool projected = false;
  int wqInput = -1, wkInput = -1, wvInput = -1, woInput = -1;
};

AttentionRegion decodeAttentionRegion(const ResolvedProgramCall& call);

// The pass-through attributes decodeAttentionRegion reads with the throwing accessors (callInts /
// callReals). Every ATTENTION/1 VendorPrimitive returns this from attributeReads(), so the
// registration audit checks the one list both sides share. The constraints (attention_causal,
// attention_window, attention_layout) are read through callAttribute and are not listed.
const std::vector<const char*>& attentionAttributeReads();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ATTENTIONREGIONMAPPING_H
