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

// The plain family hooks of ATTENTION, ATTENTION_BP and WINDOW
// (AttentionStageHooks.h): their stage plans, the WINDOW stage types, and the
// native-reference checks every plan applies first.

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/ArtifactKind.h>
#include <graph/DspDiagnostics.h>
#include <graph/GraphBackendCostModel.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/RowGraph.h>
#include <graph/kernelspec/RuntimeOracles.h>
#include <graph/kernelspec/StageSchedule.h>
#include <helpers/IntegerScalar.h>
#include <helpers/ManualBatchedGemmAlpha.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

KernelStages rejected(std::string reason) {
  KernelStages plan;
  plan.rejection = std::move(reason);
  return plan;
}

// present_key/present_value (AttentionContract::presentKeySlot/presentValueSlot) run as their own
// KernelStage(s) -- part == 1 / 2 for the current-K/V copy, same numbering AttentionContract.cpp's
// own aux-output loop uses for output index `o` -- beside the primary row program's stage
// (part == -1), never inside its store region: present K/V does not depend on the query row/head
// the primary stage walks, so folding it into that walk would redundantly rewrite the whole K/V
// tensor once per query row instead of once. `curRows` is every (batch, kvHead,
// current-key-sequence-position) triple over c.curSeq rows (AttentionStageHooks.h's
// emitAttentionAuxRows), lanes 0 (a plain sequential/positions stage, the same convention the
// primary stage's own KernelStage already uses for both fold orders below). curSeq == seqK when
// there is no past K/V (pastSeq == 0), so this is exactly the previous no-past row count.
//
// dualBuffer (onnx_multi_head_attention's past-K/V concat branch) additionally needs the past
// rows [0, pastSeq) copied into present K/V: a separate pair of stages (part == 3 / 4) over
// c.pastSeq rows, reading pastKSrc/pastVSrc -- already [B, kvH, pastSeq, D] (BHSD), the op's own
// present-output layout -- so emitAttentionAuxRows copies them verbatim instead of permuting like
// the current-K/V copy does.
//
// dot_product_attention_v2's attentionScores/attentionLogits (AttentionContract::scoresSlot/
// logitsSlot) get one more stage (part == kAttentionScoresLogitsPart) over batch * seqQ *
// qHeads rows -- the SAME geometry the primary stage itself walks, not curRows' (batch, kvHead,
// key-position) space the present-K/V copy above uses, since this stage folds the full key
// range per query row rather than copying one key/value row independently of the query. Only
// ever appended when AttentionContract.cpp's own admission has already set one of the two slots
// (both outputs route through the SAME stage, AttentionStageHooks.h's emitAttentionScoresRows).
void appendAttentionAuxStages(KernelStages& plan, const AttentionContract& c) {
  const LongType curRows = static_cast<LongType>(c.batch) * c.kvHeads * c.curSeq;
  const LongType curKeyElems = curRows * c.headDim;
  const LongType curValElems = curRows * c.valueDim;
  if (c.gguf && c.curSeq > 0) {
    // Native writes the cache (kvInPlaceWriteBSHD_, kv_scatter.cpp:332-379) before attending over
    // it (dot_product_attention_v2.cpp:333-334 precede :337-341's keys=keyCache/values=
    // valueCache read), so these two stages must run before the primary stage (part == -1,
    // already the sole element of plan.stages here -- familyStages pushes it before calling this
    // function) and before every aux stage this function appends below, including
    // kAttentionScoresLogitsPart, which folds the same cache this write updates. insert(begin())
    // rather than a reordered push_back keeps every call site above unchanged.
    // Launching one position per (batch, kvHead, seq, feature) element keeps emitted IR O(1) in
    // headDim/valueDim instead of unrolling D loads/stores per row and coalesces GPU writes.
    plan.stages.insert(plan.stages.begin(),
                       KernelStage{attention_family::kAttentionCacheWriteValuePart, -1, curValElems, 0, {}});
    plan.stages.insert(plan.stages.begin(),
                       KernelStage{attention_family::kAttentionCacheWriteKeyPart, -1, curKeyElems, 0, {}});
  } else if (c.gguf && c.curSeq == 0) {
    // Empty current KV window (curSeq == 0): no cache elements to write, but the 1-row
    // key-stage window check must still run to record KERNEL_STATUS_ATTENTION_CACHE_WINDOW
    // whenever cache_position lies outside [0, cacheMaxSeq].
    plan.stages.insert(plan.stages.begin(),
                       KernelStage{attention_family::kAttentionCacheWriteKeyPart, -1, 1, 0, {}});
  }
  if (c.presentKeySlot >= 0 && curKeyElems > 0) plan.stages.push_back(KernelStage{1, -1, curKeyElems, 0, {}});
  if (c.presentValueSlot >= 0 && curValElems > 0) plan.stages.push_back(KernelStage{2, -1, curValElems, 0, {}});
  if (c.dualBuffer || (!c.gguf && c.pastSeq > 0)) {
    const LongType pastRows = static_cast<LongType>(c.batch) * c.kvHeads * c.pastSeq;
    if (c.presentKeySlot >= 0) plan.stages.push_back(KernelStage{3, -1, pastRows * c.headDim, 0, {}});
    if (c.presentValueSlot >= 0) plan.stages.push_back(KernelStage{4, -1, pastRows * c.valueDim, 0, {}});
  }
  if (c.scoresSlot >= 0 || c.logitsSlot >= 0) {
    const LongType queryRows = static_cast<LongType>(c.batch) * c.seqQ * c.qHeads;
    plan.stages.push_back(KernelStage{attention_family::kAttentionScoresLogitsPart, -1, queryRows, 0, {}});
  }
  plan.staged = plan.stages.size() > 1;
}

LongType ceilDivide(LongType a, LongType b) { return b > 0 ? (a + b - 1) / b : 0; }

// The bytes of one device-fold accumulator: native's FlashAccType -- DOUBLE
// accumulates in DOUBLE, every other storage type in FLOAT32
// (FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32, the attention accumulator rule).
LongType attentionAccumulatorBytes(DataType storageType) {
  return static_cast<LongType>(
      DataTypeUtils::sizeOfElement(floatAccumulatorOf(storageType, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32)));
}

// No lane is declined because a registered platform helper (nativeHelperEngineFor, RuntimeOracles.h) would run the
// call natively. The oracle every lane is held to is libnd4j's own kernel (ADR-0134; ReferenceLaneHarness runs it
// with helpers withdrawn, and the census admits under the same scope). Whether a helper is registered is routing
// policy, not the lane's arithmetic. A helper's distance from that kernel is the delegation's own envelope, tested
// on its own (ADR-0201 Decision 4).

std::string attentionHostRowRejection(const RowDispatch& d, const LaneTableTraits& traits) {
  const AttentionContract& c = d.attention;
  const std::string name = row_dispatch::memberName(d);
  // A whole-tensor lane never reaches here: familyStages plans its one whole stage (attention_whole)
  // before the host row kernel's declines are asked.
  if (kCudaArtifact) {
    // attentionDeviceFoldOrder declares exactly the block-tree fold
    // fusedGQADecodeKernel's own launch resolves for this shape (the same
    // getLaunchDims("fused_gqa_decode") value native reads), so the decline
    // below cites a real, shape-specific width instead of a static guess.
    // This is a HOST_CHUNKS lane's decline (familyStages routes a DEVICE_BLOCK lane to
    // attentionDeviceRowRejection instead): a device-block lane emits that tree -- the block-cooperative
    // tiling, warp-shuffle tree and online-softmax rescale -- through emitDeviceBlockRows, at the width
    // attentionDeviceFoldOrderFor resolves; this lane's scalar host-row folds do not.
    const attention_family::AttentionHostRowOperands probe = attention_family::attentionHostRowOperands(d);
    const attention_family::AttentionDeviceFold fold =
        probe.ok() ? attention_family::attentionDeviceFoldOrder(c, probe.type) : attention_family::AttentionDeviceFold{};
    const std::string width = fold.threads > 0
        ? std::to_string(fold.threads) + " threads (" + std::to_string(fold.warps()) + " warps of 32 lanes)"
        : "a width this shape/dtype does not resolve on this build";
    return name + ": native CUDA attention (fusedGQADecodeKernel, fusedAttentionCuda, cuBLAS) folds each key "
                  "tile with a two-level warp-shuffle block-tree reduction declared centrally "
                  "(attention_family::attentionDeviceFoldOrder: " + width + "; BLOCK_SIZE_FUSED_GQA_DECODE "
                  "overrides both it and native's own launch together); a device-block lane emits that "
                  "block-cooperative tiling/tree (attentionDeviceRowRejection), a host-chunks lane's scalar "
                  "host-row folds do not reproduce it";
  }
  // A non-CUDA device build (Vulkan) does not compile helpers/impl/FlashAttentionHelper.cpp
  // (MainBuildFlow.cmake's SD_VULKAN helper allowlist admits only FlashAttentionHelper_shape.cpp),
  // so there is no native CUDA kernel to mirror. The central row program declares the
  // block-tree SHAPE a device fold must use (attention_family::AttentionDeviceFold: a two-level
  // warp/group tree over kAttentionDeviceDecodeTileKV-key tiles, AttentionTemplates.h), and a
  // device-block lane (the SPIR-V SIMT lane, either flavor) states its own WIDTH from its
  // DeviceProfile subgroup width (attentionDeviceFoldOrderFor) and emits that shape
  // (attentionDeviceRowRejection, emitDeviceBlockRows; there is no native reference to match
  // bit-exactly, so parity is to native CPU at a documented tolerance, per ADR). Only a
  // HOST_CHUNKS lane reaches this decline.
  if (!kHostArtifact)
    return name + ": this device build has no native attention kernel (FlashAttentionHelper.cpp is a host TU "
                  "outside the device source set) for a host-chunks lane to mirror; the central attention row "
                  "program declares the device block-tree SHAPE (attention_family::AttentionDeviceFold), which "
                  "a device-block lane folds at the width its own DeviceProfile states "
                  "(attentionDeviceFoldOrderFor), never a host-chunks lane's scalar host-row folds";
  if (traits.foldOrder != LaneFoldOrder::HOST_CHUNKS)
    return name + ": the host row kernel weighs keys with std::exp in scalar folds; only a host lane "
                  "reproduces them";
  // AttentionContract.cpp's own admission already excludes dot_product_attention_v2 masks,
  // training dropout and INT8 KV scales/caches before a cacheWrite row is ever returned as
  // supported (its own cacheWrite branch, "dropout" / "query/value mask" / "INT8 KV scale
  // caches" / "INT8 KV cache" rejects), so every accepted cacheWrite row reaches here as the
  // plain, maskless FlashAttentionHelper::forward() call -- never forwardMasked. A no-cache
  // prefill call (attentionArgs.cacheWrite true but c.gguf false: no active cache/position) is
  // therefore identical to the generic flash-attention row this function already admits below
  // and must not decline on the static cacheWrite row-type flag alone -- that previously
  // declined every dot_product_attention_v2 call, cache or not, on an inaccurate premise. The
  // genuinely active in-place-cache call (c.gguf) now reaches the same admission below too:
  // appendAttentionAuxStages' cache-write stages reproduce kvInPlaceWriteBSHD_ centrally, and
  // attentionHostKeySegments/logitAt's own attentionKeyExcludedGraph mask (emitHostRows) cover
  // the position-bounded causal read -- the host row kernel's own seqQ == 1 restriction below
  // already matches the cache form's own causal admission (AttentionContract.cpp's gguf branch).
  if (c.queryMaskSrc >= 0 || c.valueMaskSrc >= 0)
    return name + ": query/value mask is not lowered by the host row kernel";
  if (c.seqQ != 1)
    return name + ": a " + std::to_string(c.seqQ) +
           "-row query runs FlashAttentionHelper's workspace path (MmulHelper::matmul), whose association no "
           "lane reproduces; the host row kernel runs single-row queries";
  const attention_family::AttentionHostRowOperands operands = attention_family::attentionHostRowOperands(d);
  if (!operands.ok()) return operands.reason;
  const bool packed = d.row != nullptr && d.row->attentionArgs.packedHeads;
  if (!packed && operands.queryRank != 4)
    return name + ": rank-" + std::to_string(operands.queryRank) +
           " attention runs FlashAttentionHelper::forward3D (MmulHelper::matmul), not the host row kernel";
  // A native-float bias of any width is read in its own storage and widened to compute (emitHostRows'
  // readBias), the same B -> accumulator conversion native's <T, B> row kernel applies. Any other bias
  // storage native converts to the accumulator through NDArray::cast first.
  if (operands.bias >= 0) {
    const DataType biasType = d.slot.inputs.at(static_cast<size_t>(operands.bias)).type;
    if (!isNativeFloatStorage(biasType))
      return name + ": native converts the " + DataTypeUtils::asString(biasType) +
             " bias to the accumulator through NDArray::cast before the row kernel; the row program reads a "
             "native-float bias";
  }
  return "";
}

// The device-block fold's own admission: unlike attentionHostRowRejection
// (which the overall build/traits gate directs here only for a HOST_CHUNKS
// lane, FamilyStageHooks' blanket "no device lane runs attention yet"
// decline no longer applies once a device lane's own cooperative fold
// clears GraphBackendCostModel's floor), this never declines on
// traits.foldOrder or the host row kernel's single-row-query restriction --
// emitDeviceBlockRows' KernelStage already covers every (batch, query,
// query-head) row regardless of seqQ, and folds its KV axis cooperatively
// instead of running the host's sequential LOOP. A split past/current KV buffer (dualBuffer)
// is the same fold over the same [0, seqK) key positions: native concatenates the past cache
// and the current window into one key sequence ahead of its fused kernel, so the block tree's
// thread-strided order belongs to the key POSITION, never to the buffer that holds it.
// emitDeviceBlockRows re-addresses each position's K and V only (attentionKeyFromPastGraph
// selects the segment, attentionCacheWriteSelectGraph picks the stored value), and the
// admission below asks the lane for exactly those two graphs. An active in-place KV cache (gguf) now reaches the same
// admission below: emitDeviceBlockRows' own scoreTile already masks via g.masked +
// attentionKeyExcludedGraph whenever the row is bounded (causal/window), and that graph is now
// gguf-aware (reads cachePosSrc through ExprOp::INPUT_GATHER instead of baking a static causal
// offset), so no device-side emission change was needed for the cache's own causal bound;
// appendAttentionAuxStages' cache-write stages reproduce kvInPlaceWrite centrally.
std::string attentionDeviceRowRejection(const RowDispatch& d, const LaneTableTraits& traits) {
  const AttentionContract& c = d.attention;
  const std::string name = row_dispatch::memberName(d);
  // The lane's own declared fold order is what makes this its admission: a DEVICE_BLOCK lane folds each key tile
  // cooperatively across one workgroup (KernelStage::lanes invocations), a HOST_CHUNKS lane runs the host row kernel
  // (attentionHostRowRejection). No build kind decides which: the planner routes here by the same trait.
  if (traits.foldOrder != LaneFoldOrder::DEVICE_BLOCK)
    return name + ": the cooperative key-tile fold is a device-block lane's; a host-chunks lane runs the host row kernel";
  if (c.valueMaskSrc >= 0) {
    const int vmInput = dispatchInputOf(d, c.valueMaskSrc);
    if (vmInput < 0) return name + ": the value mask is not one of the slot's own operands";
    const std::vector<LongType>& vm = d.slot.inputs.at(static_cast<size_t>(vmInput)).shape;
    if (vm.empty() || vm.size() > 4 || vm.back() != c.seqK)
      return name + ": the value mask's declared shape does not match the contract's key length";
  }
  if (c.queryMaskSrc >= 0) {
    const int qmInput = dispatchInputOf(d, c.queryMaskSrc);
    if (qmInput < 0) return name + ": the query mask is not one of the slot's own operands";
    std::vector<LongType> qm = d.slot.inputs.at(static_cast<size_t>(qmInput)).shape;
    while (qm.size() > 2 && qm.back() == 1) qm.pop_back();
    while (qm.size() > 2 && qm.front() == 1) qm.erase(qm.begin());
    if (qm.size() > 2) return name + ": the query mask's declared shape is not [B, Sq] or [Sq]";
  }
  // attentionScores/attentionLogits (scoresSlot/logitsSlot) materialize through their own
  // dedicated KernelStage (kAttentionScoresLogitsPart, admitAttentionScoresStage/
  // emitAttentionScoresRows), admitted and emitted on every lane that admits this primary stage
  // -- a device-cooperative row's own per-(batch, query, qHead) decomposition
  // (attentionQueryPosition), not the host row kernel's single-row-query one -- so no decline is
  // needed here; it is not this function's own primary-stage fold that produces either output.
  // AttentionContract.cpp's own cacheWrite admission already rejects an INT8 cache
  // ("INT8 KV cache"), so a gguf row here always has a float cache; cachePosSrc's causal bound
  // now reaches scoreTile's existing g.masked + attentionKeyExcludedGraph admission below
  // unchanged (that graph is gguf-aware), and the cache write itself is a separate stage
  // (appendAttentionAuxStages, admitAttentionCacheWriteStage), not this function's concern.
  // A no-cache dot_product_attention_v2 call (attentionArgs.cacheWrite true but c.gguf false)
  // is, by AttentionContract.cpp's own admission (masks/dropout/INT8 already rejected there),
  // the plain maskless FlashAttentionHelper::forward() call -- identical to the generic
  // flash-attention row this function already admits below, and must not decline on the static
  // cacheWrite row-type flag alone. attentionHostRowOperands resolves operands.key/value to the
  // cache itself for a gguf row (not the raw current K/V), matching native's own
  // keys = keyCache/values = valueCache reassignment.
  const attention_family::AttentionHostRowOperands operands = attention_family::attentionHostRowOperands(d);
  if (!operands.ok()) return operands.reason;
  const bool packed = d.row != nullptr && d.row->attentionArgs.packedHeads;
  if (!packed && operands.queryRank != 4 && operands.queryRank != 3 && operands.queryRank != 2)
    return name + ": a rank-" + std::to_string(operands.queryRank) +
           " attention operand is neither rank-2 [S,D], packed [B,S,H*D], nor [B,S,H,D]";
  // A native-float bias of any width is read in its own storage and widened to compute (emitDeviceBlockRows'
  // readBias), matching native's <T, B> fused kernels; any other bias storage native casts first.
  if (operands.bias >= 0) {
    const DataType biasType = d.slot.inputs.at(static_cast<size_t>(operands.bias)).type;
    if (!isNativeFloatStorage(biasType))
      return name + ": native converts the " + DataTypeUtils::asString(biasType) +
             " bias to the accumulator through NDArray::cast before the fused kernel; the device-block program "
             "reads a native-float bias";
  }
  // The SAME order and walk count emission uses (attentionDeviceFoldOrderFor,
  // attentionDeviceWalks): the floor is checked against what is actually
  // emitted, never a separately re-derived shape.
  const int splitK = attention_family::attentionSplitKCount(d, traits);
  const ReduceOrder order =
      splitK > 1 ? attention_family::attentionSplitKOrder(d)
                 : attention_family::attentionDeviceFoldOrderFor(d, operands.type);
  const LongType walks = attention_family::attentionDeviceWalks(d, order, operands.type);
  if (kCudaArtifact) {
    // On CUDA, in-place KV-cache attention (dot_product_attention_v2 forwardMasked and
    // onnx_multi_head_attention with cache_position) stays on native FlashAttentionHelper.cu
    // rather than walking the full cache capacity in the Triton device-block fold
    // (preserving 341 tok/s SmolDocling decode, DspOnnxMhaCachePositionCaptureTest, and
    // DeviceBlockAttentionLoweringTest#cacheWriteNeverPlansDeviceBlock).
    if (c.gguf) {
      return name + ": in-place KV-cache attention runs native forwardMasked / fusedGQADecodeKernel on CUDA";
    }
    const attention_family::AttentionDeviceFold fold = attention_family::attentionDeviceFoldOrder(c, operands.type);
    if (fold.threads <= 0 || !graph::GraphBackendCostModel::clearsAttentionDeviceFloor(fold.threads))
      return name + ": this shape/dtype does not clear the CUDA device-block attention floor "
                    "(attention_family::attentionDeviceFoldOrder / GraphBackendCostModel::clearsAttentionDeviceFloor)";
    // Triton CUDA attention admission is preserved (ADR-0136 C/S2, F.8):
    // the price of the emitted fold against native fused attention is
    // recorded for measurement, never used to move attention out of the
    // lane. Changing admission needs its own measured 250-token sweep.
    if (DSP_DIAG_ENABLED(COMPILE)) {
      graph::GraphBackendCostModel::AttentionTrafficShape shape;
      shape.batch = c.batch;
      shape.seqQ = c.seqQ;
      shape.qHeads = c.qHeads;
      shape.kvHeads = c.kvHeads;
      shape.seqK = c.seqK;
      shape.headDim = c.headDim;
      shape.elementBytes = static_cast<LongType>(DataTypeUtils::sizeOfElement(operands.type));
      shape.hasBias = operands.bias >= 0;
      shape.causal = c.causal;
      shape.window = c.window;
      shape.gguf = c.gguf;
      shape.splitKeys = attention_family::attentionKeysSplit(c);
      DSP_DIAG(COMPILE, "ATTENTION_DEVICE_BLOCK priced: %s emittedBytes=%lld nativeBytes=%lld walks=%lld lanes=%d",
               name.c_str(),
               static_cast<long long>(graph::GraphBackendCostModel::attentionDeviceBlockBytes(shape, order.lanes, walks)),
               static_cast<long long>(graph::GraphBackendCostModel::attentionNativeDeviceBytes(shape)),
               static_cast<long long>(walks), order.lanes);
    }
    return "";
  }
  // Every other device-block lane (Vulkan's SHADER flavor, Level Zero's KERNEL flavor: the SPIR-V SIMT lane) is
  // admitted by its device's own profile, the facts attentionDeviceFoldOrderFor and attentionDeviceFeatureTileWidth
  // read for the emitted fold. A library built for the host CPU that drives a device (Level Zero) admits exactly what
  // a device build does from the same floor: the build kind is not a capability, and a profile that reports no
  // subgroup width or workgroup memory (0) declines here by the floor itself.
  const auto& device = d.slot.device;
  // One walk's fold tree stages max, mass and the walk's P@V accumulators
  // per lane in workgroup memory.
  const LongType lanes = order.lanes > 0 ? order.lanes : 1;
  const LongType features = ceilDivide(c.valueDim, walks);
  const LongType required = lanes * (features + 2) * attentionAccumulatorBytes(operands.type);
  if (!graph::GraphBackendCostModel::clearsAttentionVulkanSharedMemFloor(device.subgroupSize, device.sharedMemoryBytes,
                                                                   required))
    return name + ": this shape/dtype does not clear the device-block attention floor "
                  "(GraphBackendCostModel::clearsAttentionVulkanSharedMemFloor: " + std::to_string(required) +
           " B of fold state against " + std::to_string(device.sharedMemoryBytes) + " B of workgroup memory, " +
           std::to_string(device.subgroupSize) + "-wide subgroup)";
  return "";
}

}  // namespace

namespace attention_family {

int attentionDotLanes() { return kCudaArtifact ? 1 : kAttentionHostDotLanes; }

// FlashAttentionHelper::forward4D on a host build: every in-place KV call (the hasCurrentWindow branch) and the
// hostRowPath gate (seqLenQ == 1, query / key / value / output in one storage, any scores / logits output a
// [B, H, Sq, Sk] array of that storage, a bias its broadcast mapping reads, after the ONNX [.., Sk, Sq] flip) run
// runHostRows -> cpuDecode4D_ (kAttentionHostDotLanes partials). Everything else runs the workspace path's
// MmulHelper::matmul(Q, K^T) -- batchedGemm's `val = val + a * b` over ascending K -- and a rank-3 unpacked query
// runs forward3D's MmulHelper::matmul: one chain either way.
int attentionWholeDotLanes(const RowDispatch& d) {
  if (kCudaArtifact || !kHostArtifact) return attentionDotLanes();
  const AttentionContract& c = d.attention;
  if (c.gguf) return kAttentionHostDotLanes;
  const AttentionHostRowOperands o = attentionHostRowOperands(d);
  if (!o.ok()) return 1;
  const bool packed = d.row != nullptr && d.row->attentionArgs.packedHeads;
  if (!packed && o.queryRank != 4) return 1;
  if (c.seqQ != 1) return 1;
  const DataType queryType = o.type;
  const auto inputType = [&](int input) { return d.slot.inputs.at(static_cast<size_t>(input)).type; };
  if (inputType(o.key) != queryType || inputType(o.value) != queryType ||
      d.slot.outputs.at(static_cast<size_t>(o.output)).type != queryType)
    return 1;
  const std::vector<LongType> bhqk{c.batch, c.qHeads, c.seqQ, c.seqK};
  for (int slot : {c.scoresSlot, c.logitsSlot}) {
    if (slot < 0) continue;
    const int output = dispatchOutputOf(d, slot);
    if (output < 0) return 1;
    const SlotOperand& aux = d.slot.outputs.at(static_cast<size_t>(output));
    if (aux.empty()) continue;
    if (aux.type != queryType || aux.shape != bhqk) return 1;
  }
  if (o.bias >= 0) {
    std::vector<LongType> bias = d.slot.inputs.at(static_cast<size_t>(o.bias)).shape;
    const size_t rank = bias.size();
    if (c.seqQ != c.seqK && rank >= 2 && bias[rank - 2] == c.seqK && bias[rank - 1] == c.seqQ)
      std::swap(bias[rank - 2], bias[rank - 1]);
    const auto fits = [](LongType size, LongType full) { return size == 1 || size == full; };
    const LongType keys = rank >= 1 ? bias[rank - 1] : 1;
    const bool keyFits = keys == 1 || keys >= c.seqK;
    LongType length = 1;
    for (LongType extent : bias) length *= extent;
    bool readable = length == 1;
    if (rank == 4) readable = fits(bias[0], c.batch) && fits(bias[1], c.qHeads) && fits(bias[2], c.seqQ) && keyFits;
    else if (rank == 3) readable = fits(bias[0], c.batch) && fits(bias[1], c.seqQ) && keyFits;
    else if (rank == 2) readable = fits(bias[0], c.seqQ) && keyFits;
    else if (rank == 1) readable = keyFits;
    if (!readable) return 1;
  }
  return kAttentionHostDotLanes;
}

AttentionForwardRoute attentionWholeForwardRoute(const RowDispatch& d) {
  const AttentionHostRowOperands o = attentionHostRowOperands(d);
  if (!o.ok()) THROW_EXCEPTION(o.reason.c_str());
  const bool packed = d.row != nullptr && d.row->attentionArgs.packedHeads;
  const bool masked = d.attention.queryMaskSrc >= 0 || d.attention.valueMaskSrc >= 0;
  return attentionForwardRoute((packed || masked) ? 4 : o.queryRank, d.attention.gguf, kCudaArtifact);
}

bool attentionWholeScalesQuery(const RowDispatch& d) {
  // A device build's kernels and the host row kernel (cpuDecode4D_, FlashAttentionHelper.cpp:326) scale the finished
  // dot; only the workspace GEMM (attentionWholeDotLanes' one chain) can take manualBatchedGemm's fast path.
  if (kCudaArtifact || !kHostArtifact) return false;
  if (attentionWholeDotLanes(d) != 1) return false;
  const AttentionHostRowOperands o = attentionHostRowOperands(d);
  if (!o.ok()) THROW_EXCEPTION(o.reason.c_str());
  // A = Q (query storage), B = K^T dup'd dense (key storage), C = the work buffer (query storage).
  const DataType key = d.slot.inputs.at(static_cast<size_t>(o.key)).type;
  if (!manualBatchedGemmScalesLeftOperand(o.type, key, o.type)) return false;
  // forward4D's A is its dense [B, H, Sq, D] permuted workspace copy (FlashAttentionHelper.cpp:1996-2006), which always
  // passes the layout gate; forward3D's A is the caller's own query (FlashAttentionHelper.cpp:1358).
  if (attentionWholeForwardRoute(d) != AttentionForwardRoute::FORWARD3D_HOST_WORKSPACE) return true;
  const SlotOperand& query = d.slot.inputs.at(static_cast<size_t>(o.query));
  if (query.strides.size() != query.shape.size())
    THROW_EXCEPTION("attentionWholeScalesQuery: the query operand carries no strides, so manualBatchedGemm's layout "
                    "gate cannot be decided for forward3D's workspace GEMM");
  return manualBatchedGemmFastLayout(static_cast<int>(query.shape.size()), query.shape.data(), query.strides.data());
}

// softmaxWeight(score, rowMax): INPUT(0) the score, INPUT(1) the row max. The one
// weight graph the host rows, the device fold's mass pass and its P@V walk all map.
static ExprGraph attentionWeightGraph() {
  return exprGraphOf([](ExprGraph& graph) {
    const AttentionBpSoftmaxExprLane lane(graph, false);
    return softmaxWeight(lane, graph.input(0), graph.input(1));
  });
}

AttentionHostRowGraphs attentionHostRowGraphs(const AttentionContract& c) {
  AttentionHostRowGraphs g;
  g.dotLanes = attentionDotLanes();
  g.dotStep = contractProductSumGraph();
  if (g.dotLanes == 1) {
    // One sequential chain (native CUDA's own `score += q[d] * k[d]`): the dot is the chain itself.
    g.dotJoin = exprGraphOf([](ExprGraph& graph) { return graph.input(0); });
  } else {
    if (g.dotLanes != kAttentionHostDotLanes)
      THROW_EXCEPTION("attentionHostRowGraphs: attentionHostDotJoin's tree joins exactly kAttentionHostDotLanes partials");
    g.dotJoin = exprGraphOf([](ExprGraph& graph) {
      const ExprGraphLane lane{graph};
      std::vector<Expr> parts;
      for (int l = 0; l < kAttentionHostDotLanes; ++l) parts.push_back(graph.input(l));
      return attentionHostDotJoin(lane, parts);
    });
  }
  const double scale = c.scale;
  g.scaled = exprGraphOf([scale](ExprGraph& graph) {
    const ExprGraphLane lane{graph};
    return attentionScaledDot(lane, graph.input(0), scale);
  });
  g.biased = exprGraphOf([](ExprGraph& graph) { return graph.input(0) + graph.input(1); });
  g.rowMax = exprGraphOf([](ExprGraph& graph) {
    const ExprGraphLane lane{graph};
    return softmaxRowMax(lane, graph.input(0), graph.input(1));
  });
  g.weight = attentionWeightGraph();
  g.massStep = exprGraphOf([](ExprGraph& graph) { return graph.input(0) + graph.input(1); });
  const int exponent = attentionHostNumeratorExponent(c.seqK);
  g.numerator = exprGraphOf(
      [exponent](ExprGraph& graph) { return graph.input(0) * graph.c(std::ldexp(1.0, -exponent)); });
  g.inverseMass = exprGraphOf([](ExprGraph& graph) {
    const ExprGraphLane lane{graph};
    return softmaxInverseMass(lane, graph.input(0));
  });
  g.outputScale = exprGraphOf(
      [exponent](ExprGraph& graph) { return graph.input(0) * graph.c(std::ldexp(1.0, exponent)); });
  g.product = exprGraphOf([](ExprGraph& graph) { return graph.input(0) * graph.input(1); });
  g.masked = exprGraphOf([](ExprGraph& graph) {
    const ExprGraphLane lane{graph};
    return select(truthy(graph.input(1)), softmaxMaskedScore(lane), graph.input(0));
  });
  return g;
}

// The in-place cache's key exclusion over [query row = graph.input(0), key = graph.input(1)] for the cache
// position expression `pos`, the ONE formula both entry points below evaluate.
static Expr attentionCacheExclusion(const AttentionContract& c, ExprGraph& graph, const Expr& pos) {
  const Expr key = graph.input(1);
  // Whole-window refusal rule (helpers/AttentionCacheWindow.h): a window [pos, pos + curSeq) outside
  // [0, cacheMaxSeq] attends no key (every row is a zero-mass row -> all-zero output).
  const Expr refused = logicalOr(pos < graph.c(0.0), pos > graph.c(static_cast<double>(c.cacheMaxSeq - c.curSeq)));
  // FlashAttentionHelper.cpp:174's unconditional hard prefix cap: keys at or past
  // min(pos + curSeq, cacheMaxSeq) are never read, independent of the causal diagonal below.
  const Expr cap = min(pos + graph.c(static_cast<double>(c.curSeq)), graph.c(static_cast<double>(c.cacheMaxSeq)));
  Expr excluded = logicalOr(refused, key >= cap);
  // Causal diagonal & sliding window: right-aligned query row qi sits at max(pos + curSeq - seqQ, 0) + qi.
  // For curSeq == seqQ (standard write), this simplifies to pos + qi (when pos >= 0);
  // for curSeq == 0 (empty current window over cache prefix [0, pos)), it gives max(pos - seqQ, 0) + qi.
  if (c.causal || c.window > 0) {
    const Expr qBase = max(pos + graph.c(static_cast<double>(c.curSeq - c.seqQ)), graph.c(0.0));
    const Expr qPos = qBase + graph.input(0);
    if (c.causal) excluded = logicalOr(excluded, key > qPos);
    if (c.window > 0) {
      const double reach = static_cast<double>(c.window - 1);
      excluded = logicalOr(excluded, key < qPos - graph.c(reach));
      if (!c.causal) excluded = logicalOr(excluded, key > qPos + graph.c(reach));
    }
  }
  return excluded;
}

ExprGraph attentionKeyExcludedGraph(const AttentionContract& c) {
  return exprGraphOf([&](ExprGraph& graph) {
    const Expr key = graph.input(1);
    if (c.gguf) {
      // cachePosSrc is a genuinely decode-step-dynamic device value (kv_scatter.cpp:351's
      // cachePos, FlashAttentionHelper.cpp:156/.cu:711's currentStart), never known when this
      // graph is built, so it is read fresh through ExprOp::INPUT_GATHER -- the same primitive
      // KvCacheStageHooks.h's kv_scatter_dynamic family already uses for its own per-call
      // position read -- instead of the static max(seqK - seqQ, 0) offset below, which is
      // meaningless once seqK is the cache's full length (AttentionContract.cpp's gguf branch).
      const Expr pos = graph.inputGather(c.cachePosSrc, std::vector<Expr>(static_cast<size_t>(c.cachePosRank), graph.c(0.0)));
      return attentionCacheExclusion(c, graph, pos);
    }
    const Expr position =
        graph.input(0) + graph.c(static_cast<double>(std::max<LongType>(c.seqK - c.seqQ, 0)));
    Expr excluded = c.causal ? key > position : ne(graph.c(0.0), graph.c(0.0));
    if (c.window > 0) {
      const double reach = static_cast<double>(c.window - 1);
      excluded = logicalOr(excluded, key < position - graph.c(reach));
      if (!c.causal) excluded = logicalOr(excluded, key > position + graph.c(reach));
    }
    return excluded;
  });
}

Expr attentionCacheInclusion(const AttentionContract& c, ExprGraph& graph, const Expr& pos) {
  const Expr key = graph.input(1);
  const Expr fits = logicalAnd(pos >= graph.c(0.0), pos <= graph.c(static_cast<double>(c.cacheMaxSeq - c.curSeq)));
  const Expr cap = min(pos + graph.c(static_cast<double>(c.curSeq)), graph.c(static_cast<double>(c.cacheMaxSeq)));
  Expr included = logicalAnd(fits, key < cap);
  if (c.causal || c.window > 0) {
    const Expr qBase = max(pos + graph.c(static_cast<double>(c.curSeq - c.seqQ)), graph.c(0.0));
    const Expr qPos = qBase + graph.input(0);
    if (c.causal) included = logicalAnd(included, key <= qPos);
    if (c.window > 0) {
      const double reach = static_cast<double>(c.window - 1);
      included = logicalAnd(included, key >= qPos - graph.c(reach));
      if (!c.causal) included = logicalAnd(included, key <= qPos + graph.c(reach));
    }
  }
  return included;
}

ExprGraph attentionKeyIncludedGraph(const AttentionContract& c) {
  return exprGraphOf([&](ExprGraph& graph) {
    const Expr key = graph.input(1);
    if (c.gguf) {
      const Expr pos =
          graph.inputGather(c.cachePosSrc, std::vector<Expr>(static_cast<size_t>(c.cachePosRank), graph.c(0.0)));
      return attentionCacheInclusion(c, graph, pos);
    }
    const Expr position =
        graph.input(0) + graph.c(static_cast<double>(std::max<LongType>(c.seqK - c.seqQ, 0)));
    Expr included = c.causal ? key <= position : eq(graph.c(0.0), graph.c(0.0));
    if (c.window > 0) {
      const double reach = static_cast<double>(c.window - 1);
      included = logicalAnd(included, key >= position - graph.c(reach));
      if (!c.causal) included = logicalAnd(included, key <= position + graph.c(reach));
    }
    return included;
  });
}

ExprGraph attentionSplitKeyExcludedGraph(const AttentionContract& c) {
  return exprGraphOf([&](ExprGraph& graph) {
    const Expr key = graph.input(1) + graph.input(2);
    Expr excluded = key >= graph.c(static_cast<double>(c.seqK));
    if (c.gguf) {
      const Expr pos =
          graph.inputGather(c.cachePosSrc, std::vector<Expr>(static_cast<size_t>(c.cachePosRank), graph.c(0.0)));
      const Expr refused = logicalOr(pos < graph.c(0.0), pos > graph.c(static_cast<double>(c.cacheMaxSeq - c.curSeq)));
      const Expr cap = min(pos + graph.c(static_cast<double>(c.curSeq)), graph.c(static_cast<double>(c.cacheMaxSeq)));
      excluded = logicalOr(excluded, logicalOr(refused, key >= cap));
      if (c.causal || c.window > 0) {
        const Expr qBase = max(pos + graph.c(static_cast<double>(c.curSeq - c.seqQ)), graph.c(0.0));
        const Expr qPos = qBase + graph.input(0);
        if (c.causal) excluded = logicalOr(excluded, key > qPos);
        if (c.window > 0) {
          const double reach = static_cast<double>(c.window - 1);
          excluded = logicalOr(excluded, key < qPos - graph.c(reach));
          if (!c.causal) excluded = logicalOr(excluded, key > qPos + graph.c(reach));
        }
      }
      return excluded;
    }
    const Expr position =
        graph.input(0) + graph.c(static_cast<double>(std::max<LongType>(c.seqK - c.seqQ, 0)));
    if (c.causal) excluded = logicalOr(excluded, key > position);
    if (c.window > 0) {
      const double reach = static_cast<double>(c.window - 1);
      excluded = logicalOr(excluded, key < position - graph.c(reach));
      if (!c.causal) excluded = logicalOr(excluded, key > position + graph.c(reach));
    }
    return excluded;
  });
}

ExprGraph attentionSplitKeyIncludedGraph(const AttentionContract& c) {
  return exprGraphOf([&](ExprGraph& graph) {
    const Expr key = graph.input(1) + graph.input(2);
    Expr included = key < graph.c(static_cast<double>(c.seqK));
    if (c.gguf) {
      const Expr pos =
          graph.inputGather(c.cachePosSrc, std::vector<Expr>(static_cast<size_t>(c.cachePosRank), graph.c(0.0)));
      const Expr fits = logicalAnd(pos >= graph.c(0.0), pos <= graph.c(static_cast<double>(c.cacheMaxSeq - c.curSeq)));
      const Expr cap = min(pos + graph.c(static_cast<double>(c.curSeq)), graph.c(static_cast<double>(c.cacheMaxSeq)));
      included = logicalAnd(included, logicalAnd(fits, key < cap));
      if (c.causal || c.window > 0) {
        const Expr qBase = max(pos + graph.c(static_cast<double>(c.curSeq - c.seqQ)), graph.c(0.0));
        const Expr qPos = qBase + graph.input(0);
        if (c.causal) included = logicalAnd(included, key <= qPos);
        if (c.window > 0) {
          const double reach = static_cast<double>(c.window - 1);
          included = logicalAnd(included, key >= qPos - graph.c(reach));
          if (!c.causal) included = logicalAnd(included, key <= qPos + graph.c(reach));
        }
      }
      return included;
    }
    const Expr position =
        graph.input(0) + graph.c(static_cast<double>(std::max<LongType>(c.seqK - c.seqQ, 0)));
    if (c.causal) included = logicalAnd(included, key <= position);
    if (c.window > 0) {
      const double reach = static_cast<double>(c.window - 1);
      included = logicalAnd(included, key >= position - graph.c(reach));
      if (!c.causal) included = logicalAnd(included, key <= position + graph.c(reach));
    }
    return included;
  });
}

// attentionKeyExcludedGraph's in-place-cache exclusion with the cache position carried as
// graph.input(2) (AttentionStageHooks.h's declaration has the full contract).
ExprGraph attentionCacheKeyExcludedGraph(const AttentionContract& c) {
  return exprGraphOf([&](ExprGraph& graph) { return attentionCacheExclusion(c, graph, graph.input(2)); });
}

// The dot_product_attention_v2 in-place KV-cache write's destination row
// (AttentionStageHooks.h's declaration has the full contract): cachePosSrc's position + the
// row's own current-seq offset (graph.input(0)), clamped into [0, cacheMaxSeq).
ExprGraph attentionCacheWriteIndexGraph(const AttentionContract& c) {
  return exprGraphOf([&](ExprGraph& graph) {
    const Expr pos = graph.inputGather(c.cachePosSrc, std::vector<Expr>(static_cast<size_t>(c.cachePosRank), graph.c(0.0)));
    const Expr dstSeq = pos + graph.input(0);
    const Expr cap = graph.c(static_cast<double>(c.cacheMaxSeq));
    const Expr clampedHigh = select(dstSeq >= cap, cap - graph.c(1.0), dstSeq);
    return select(clampedHigh < graph.c(0.0), graph.c(0.0), clampedHigh);
  });
}

// The dot_product_attention_v2 in-place KV-cache write's destination-in-range predicate
// (AttentionStageHooks.h's declaration has the full contract): the whole window fits the cache
// (helpers/kv_window.h KvWindow::admits: 0 <= position <= cacheMaxSeq - curSeq; a refused window
// writes nothing) and cachePosSrc's position + graph.input(0) (the row's own current-seq offset)
// falls inside [0, cacheMaxSeq). A raw boolean, admitted with predicate=true -- the same convention
// attentionKeyExcludedGraph uses.
ExprGraph attentionCacheWriteBoundGraph(const AttentionContract& c) {
  return exprGraphOf([&](ExprGraph& graph) {
    const Expr pos = graph.inputGather(c.cachePosSrc, std::vector<Expr>(static_cast<size_t>(c.cachePosRank), graph.c(0.0)));
    const Expr dstSeq = pos + graph.input(0);
    const Expr cap = graph.c(static_cast<double>(c.cacheMaxSeq));
    const Expr fits = logicalAnd(pos >= 0.0, pos <= static_cast<double>(c.cacheMaxSeq - c.curSeq));
    return logicalAnd(fits, logicalAnd(dstSeq >= graph.c(0.0), dstSeq < cap));
  });
}

// The window's refusal (AttentionStageHooks.h's declaration): cachePosSrc's position lies outside
// [0, cacheMaxSeq - curSeq]. A raw boolean; graph.input(0) (the row's offset) is not read.
ExprGraph attentionCacheWindowRefusedGraph(const AttentionContract& c) {
  return exprGraphOf([&](ExprGraph& graph) {
    const Expr pos = graph.inputGather(c.cachePosSrc, std::vector<Expr>(static_cast<size_t>(c.cachePosRank), graph.c(0.0)));
    return logicalOr(pos < 0.0, pos > static_cast<double>(c.cacheMaxSeq - c.curSeq));
  });
}

// The window's start as the record reports it (AttentionStageHooks.h's declaration): cachePosSrc's
// position, widened into the INT64 index region. graph.input(0) is not read.
ExprGraph attentionCacheWindowStartGraph(const AttentionContract& c) {
  return exprGraphOf([&](ExprGraph& graph) {
    return graph.inputGather(c.cachePosSrc, std::vector<Expr>(static_cast<size_t>(c.cachePosRank), graph.c(0.0)));
  });
}

// The dot_product_attention_v2 in-place KV-cache write's per-feature stored value
// (AttentionStageHooks.h's declaration has the full contract): graph.input(0) (the new K/V
// value) when graph.input(2) (attentionCacheWriteBoundGraph's raw boolean) is true, else
// graph.input(1) (the cache's own existing value).
ExprGraph attentionCacheWriteSelectGraph(const AttentionContract&) {
  return exprGraphOf(
      [](ExprGraph& graph) { return select(truthy(graph.input(2)), graph.input(0), graph.input(1)); });
}

// The split past/current KV buffer's segment predicate (AttentionStageHooks.h's declaration has
// the full contract): graph.input(0), a key position in [0, seqK), lies in the past cache when it
// falls below pastSeq. A raw boolean over the INT64 index region, admitted with predicate=true --
// the same convention attentionKeyExcludedGraph uses.
ExprGraph attentionKeyFromPastGraph(LongType pastSeq) {
  return exprGraphOf(
      [pastSeq](ExprGraph& graph) { return graph.input(0) < graph.c(static_cast<double>(pastSeq)); });
}

AttentionDeviceFold attentionDeviceFoldOrder(const AttentionContract& c, DataType storageType) {
  AttentionDeviceFold fold;
  if (!c.supported()) return fold;
  const int dtypeSize = static_cast<int>(DataTypeUtils::sizeOfElement(storageType));
  // The SAME launch native's fusedGQADecodeLauncher resolves (FlashAttentionHelper.cu), asked through the
  // fusedGqaDecodeThreads oracle, so an environment override to BLOCK_SIZE_FUSED_GQA_DECODE changes this
  // declaration and native's own launch together, and getFusedGQADecodeDims' own heuristic (128 below seqKV<64 &&
  // headDim<128, 256 otherwise) is read once rather than re-guessed in prose. 0 on a build without that launch.
  fold.threads = fusedGqaDecodeThreads(c.qHeads, c.batch, c.seqK, c.headDim, dtypeSize);
  return fold;
}

ReduceOrder attentionDeviceFoldOrderFor(const RowDispatch& d, DataType storageType) {
  const AttentionContract& c = d.attention;
  if (kCudaArtifact) {
    const AttentionDeviceFold fold = attentionDeviceFoldOrder(c, storageType);
    if (fold.threads > 0) return ReduceOrder{fold.threads, AttentionDeviceFold::kWarpWidth, 1, 0};
  } else {
    // Any other device-block lane (the SPIR-V SIMT lane under either flavor) states its fold width from its
    // DeviceProfile's subgroup width. Only device-block programs ask (the declarative table keys on
    // LANE_FOLD_ORDER_DEVICE_BLOCK), and a profile with no subgroup width (0) resolves the default below.
    const int subgroup = d.slot.device.subgroupSize;
    if (subgroup >= AttentionDeviceFold::kMinSpirvSubgroupWidth) {
      const int base = static_cast<int>(nextPowerOfTwo(subgroup));
      // Low-row decode (e.g. SmolDocling decoder: batch=1, seqQ=1, qHeads=9, seqK=4608):
      // a single subgroup per head leaves >95% of a discrete GPU idle. Scale to up to
      // 256 lanes (multi-subgroup workgroup) ONLY when rows <= 64 and seqK >= 256 so
      // high-row vision/prefill (rows >= 10,000) stays at 1 subgroup per row.
      const LongType rows = c.batch * c.seqQ * c.qHeads;
      int lanes = base;
      const LongType maxWorkgroup =
          d.slot.device.maxWorkgroupSize > 0 ? std::min<LongType>(256, d.slot.device.maxWorkgroupSize) : 256;
      if (rows <= 64 && c.seqK >= 64 && base < maxWorkgroup) {
        const LongType maxByShmem =
            d.slot.device.sharedMemoryBytes > 0
                ? d.slot.device.sharedMemoryBytes / (34 * attentionAccumulatorBytes(storageType))
                : maxWorkgroup;
        const LongType maxBySeqK = nextPowerOfTwo(c.seqK);
        const int target = static_cast<int>(std::min<LongType>(maxWorkgroup, std::min<LongType>(maxByShmem, maxBySeqK)));
        while (lanes * 2 <= target) lanes *= 2;
      }
      return ReduceOrder{lanes, base, 1, 0};
    }
  }
  const ReduceBlock block = resolveReduceBlock(reduceKernelBlock(), c.seqK);
  return ReduceOrder{block.lanes > 0 ? block.lanes : 1, block.group > 0 ? block.group : 1, 1, 0};
}

ReduceOrder attentionSplitKOrder(const RowDispatch& d) {
  const int subgroup = d.slot.device.subgroupSize;
  const int base = subgroup >= AttentionDeviceFold::kWarpWidth
                       ? static_cast<int>(nextPowerOfTwo(subgroup))
                       : AttentionDeviceFold::kWarpWidth;
  return ReduceOrder{base, base, 1, 0};
}

int attentionSplitKCount(const RowDispatch& d, const LaneTableTraits& traits) {
  if (kCudaArtifact) return 1;
  if (traits.wholeSpace || traits.foldOrder != LaneFoldOrder::DEVICE_BLOCK) return 1;
  const AttentionContract& c = d.attention;
  if (!c.supported() || attentionForwardRunsStagedProgram(c)) return 1;
  if (c.scoresSlot >= 0 || c.logitsSlot >= 0 || c.queryMaskSrc >= 0 || c.valueMaskSrc >= 0) return 1;
  const bool largeF16OrF32Head =
      c.valueDim > 64 && c.valueDim <= 256 && (c.valueDim % 32) == 0 && (c.headDim % 32) == 0 &&
      c.headDim >= 32 && c.headDim <= 256 && !d.slot.inputs.empty() &&
      (d.slot.inputs[0].type == DataType::FLOAT32 || d.slot.inputs[0].type == DataType::HALF);
  if (c.valueDim <= 0 || (c.valueDim > 64 && !largeF16OrF32Head)) return 1;
  const LongType rows = static_cast<LongType>(c.batch) * c.seqQ * c.qHeads;
  const LongType maxSplitKRows = (c.seqQ == 1) ? 128 : 32;
  if (rows <= 0 || rows > maxSplitKRows || c.seqK < 512) return 1;
  if (d.slot.device.subgroupSize < AttentionDeviceFold::kWarpWidth) return 1;
  const int base = static_cast<int>(nextPowerOfTwo(d.slot.device.subgroupSize));
  if (d.slot.device.maxWorkgroupSize > 0 && base > d.slot.device.maxWorkgroupSize) return 1;
  return 32;
}

ExprGraph attentionDeviceFinalize(LongType feature, bool normalized) {
  const int32_t input = static_cast<int32_t>(3 + feature);
  if (normalized) return exprGraphOf([input](ExprGraph& g) { return g.input(input); });
  return exprGraphOf([input](ExprGraph& g) {
    const ExprGraphLane lane{g};
    return lane.multiply(g.input(input), softmaxInverseMass(lane, g.input(2)));
  });
}

ReducePass attentionDevicePass(LongType features, bool normalized) {
  const ExprGraph identity = exprGraphOf([](ExprGraph& g) { return g.input(0); });
  ReducePass pass = reducePass(ReduceMonoid::ONLINE_SOFTMAX, -std::numeric_limits<double>::infinity(), identity,
                               attentionDeviceFinalize(0, normalized));
  pass.extras.push_back(ReduceExtra{ReduceMonoid::SUM, 0.0, identity});  // mass
  // onlineSoftmaxPassGraphs (KernelTemplates.h): an ONLINE_SOFTMAX extra is
  // the normalized running mean, a SUM extra the deferred numerator.
  const ReduceMonoid accumulator = normalized ? ReduceMonoid::ONLINE_SOFTMAX : ReduceMonoid::SUM;
  for (LongType f = 0; f < features; ++f) pass.extras.push_back(ReduceExtra{accumulator, 0.0, identity});
  return pass;
}

std::vector<ReducePass> attentionDeviceMassPasses() {
  // Native's tile (fusedGQADecodeKernel Steps 2 and 4) reduces the max first, then sums
  // softmaxWeight(score, finishedMax) through the same thread-strided folds and shuffle
  // trees. An ONLINE_SOFTMAX pass instead merges (max, mass) partials pairwise
  // (onlineSoftmaxMergeMass), summing exp(s - partialMax) * exp(partialMax - max): a
  // different rounding of the same mass. Pass 0's MAX is the max onlineSoftmaxPassGraphs'
  // slot 0 already folds; pass 1's map reads it as the earlier result at INPUT(1).
  const ExprGraph identity = exprGraphOf([](ExprGraph& g) { return g.input(0); });
  return {reducePass(ReduceMonoid::MAX, -std::numeric_limits<double>::infinity(), identity, identity),
          reducePass(ReduceMonoid::SUM, 0.0, attentionWeightGraph(), identity)};
}

ExprGraph attentionOnlineSoftmaxFrameGraph() {
  // Multi-output scalar graph mirroring fusedGQADecodeKernel Step 3:
  // inputs: (runningMax, runningMass, tileMax) -> outputs: (newMax, rescaledMass).
  ExprGraph graph;
  const AttentionBpSoftmaxExprLane lane(graph, false);
  const auto frame = onlineSoftmaxFrame(lane, graph.input(0), graph.input(1), graph.input(2));
  graph.setRoot(frame.max);
  graph.addOutput(frame.mass);
  return graph;
}

ExprGraph attentionOnlineSoftmaxTileBlendGraph() {
  // Multi-output scalar graph mirroring fusedGQADecodeKernel Step 4 (normalizeBeforePv=true):
  // inputs: (rescaledMass, tileMass, tileMax) -> outputs: (newMass, tileOldWeight, tileInvLNew).
  // When tileMax == -inf (an all-masked trailing/leading tile that native skips via kvStart < maxKV),
  // keep tileOldWeight = 1.0 and tileInvLNew = 0.0 so the previous accumulator is bit-preserved.
  ExprGraph graph;
  const AttentionBpSoftmaxExprLane lane(graph, false);
  const Expr rescaledMass = graph.input(0);
  const Expr tileMass = graph.input(1);
  const Expr tileMax = graph.input(2);
  const Expr maskedTile = lane.equal(tileMax, softmaxMaskedScore(lane));
  const OnlineSoftmaxFrame<Expr> frame{tileMax, rescaledMass, lane.constant(1.0)};
  const auto blend = onlineSoftmaxBlend(lane, frame, tileMass, /*normalizeBeforePv=*/true);
  const Expr oldWeight = lane.select(maskedTile, lane.constant(1.0), blend.accumulatorWeight);
  const Expr invLNew = lane.select(maskedTile, lane.constant(0.0), blend.weightScale);
  graph.setRoot(blend.mass);
  graph.addOutput(oldWeight);
  graph.addOutput(invLNew);
  return graph;
}

bool attentionDevicePvSequential(const RowDispatch& d, DataType storageType) {
  // On non-CUDA device lanes (Vulkan / Level Zero SPIR-V), attentionDevicePass
  // unrolls one accumulator (with exp + mul + add, plus div when normalized) per
  // feature in a single ReducePass, expanding on subnormal-flushing GPUs to
  // ~312k SPIR-V words (~600 soft-float call sites) and >120s driver pipeline
  // compiles at headDim=64 for both FLOAT and HALF/BFLOAT16 (which compute in
  // FLOAT32). The two-phase sequential tile path evaluates only 2 exps, 1 div,
  // and a runtime LOOP over 16-feature tiles (~15-20x smaller SPIR-V, <1s
  // pipeline compile) with exact IEEE-754 accuracy across all float storage types.
  if (!kCudaArtifact) return true;
  // On CUDA, HALF (normalized == false) already folds P@V bit-exactly through
  // attentionDevicePass's deferred SUM extras: onlineSoftmaxMergeMass never
  // divides, so merging two already-weighted singleton partials and folding
  // them sequentially (onlineSoftmaxFrame/Blend's own chain) reach the
  // identical expression. Only normalizeBeforePv's ONLINE_SOFTMAX/mean
  // extras (onlineSoftmaxMergeMean) take a per-side DIVISION no native lane
  // ever evaluates, which this declaration routes around -- regressing
  // HALF's already-correct path to fix that would be its own bug.
  if (!attentionNormalizeBeforePv(storageType)) return false;
  // Native's fusedGQADecodeKernel is the only kernel this association
  // reproduces on CUDA -- the SAME gate attentionDeviceFoldOrderFor reads
  // before trusting attentionDeviceFoldOrder's width at all.
  return attentionDeviceFoldOrder(d.attention, storageType).threads > 0;
}

LongType attentionDeviceFeatureTileWidth(const RowDispatch& d, const ReduceOrder& order, DataType storageType) {
  const LongType D = d.attention.valueDim > 0 ? d.attention.valueDim : 1;
  const LongType lanes = order.lanes > 0 ? order.lanes : 1;
  const LongType slotBytes = lanes * attentionAccumulatorBytes(storageType);
  // Live per lane beside the feature accumulators: max, mass and the
  // attentionDotLanes() partials of the score's dot.
  const LongType fixedSlots = 2 + attentionDotLanes();
  LongType width = D;
  const auto bound = [&](LongType budgetBytes, LongType besideFeatures) {
    if (budgetBytes <= 0) return;  // undeclared: no bound
    const LongType forFeatures = budgetBytes / slotBytes - besideFeatures;
    width = std::min(width, std::max<LongType>(1, forFeatures));
  };
  bound(d.slot.device.registerFileBytes, fixedSlots);
  // A non-CUDA device lane's fold tree stages max, mass and the walk's
  // accumulators in workgroup memory (attentionDeviceRowRejection's floor); a
  // profile that declares no workgroup memory (0) is no bound.
  if (!kCudaArtifact) bound(d.slot.device.sharedMemoryBytes, 2);
  return width;
}

LongType attentionDeviceWalks(const RowDispatch& d, const ReduceOrder& order, DataType storageType) {
  const LongType D = d.attention.valueDim > 0 ? d.attention.valueDim : 1;
  return ceilDivide(D, std::max<LongType>(1, attentionDeviceFeatureTileWidth(d, order, storageType)));
}

AttentionHostRowOperands attentionHostRowOperands(const RowDispatch& d) {
  const AttentionContract& c = d.attention;
  AttentionHostRowOperands o;
  o.query = dispatchInputOf(d, c.qSrc);
  // The primary row program attends over the FULL cache once AttentionContract::gguf is active --
  // native's own `keys = keyCache; values = valueCache` reassignment (dot_product_attention_v2.cpp
  // :303-304) runs AFTER kvInPlaceWrite, so every key position the primary stage below walks
  // (c.seqK, already the cache's full length for gguf) must read the cache, not c.kSrc/c.vSrc --
  // the raw current K/V the cache-write stage (appendAttentionAuxStages) reads FROM and writes
  // INTO the cache, never what the primary stage attends over once gguf is active.
  o.key = dispatchInputOf(d, c.gguf ? c.keyCacheSrc : c.kSrc);
  o.value = dispatchInputOf(d, c.gguf ? c.valueCacheSrc : c.vSrc);
  o.output = dispatchOutputOf(d, c.outSlot);
  if (c.dualBuffer) {
    o.pastKey = dispatchInputOf(d, c.pastKSrc);
    o.pastValue = dispatchInputOf(d, c.pastVSrc);
  }
  if (c.hasBias) o.bias = dispatchInputOf(d, c.biasSrc);
  const bool missing = o.query < 0 || o.key < 0 || o.value < 0 || o.output < 0 ||
                       (c.dualBuffer && (o.pastKey < 0 || o.pastValue < 0)) || (c.hasBias && o.bias < 0);
  if (missing) {
    o.reason = row_dispatch::memberName(d) + ": an attention operand is not one of the slot's own operands";
    return o;
  }
  o.queryRank = static_cast<int>(d.slot.inputs.at(static_cast<size_t>(o.query)).shape.size());
  o.keyRank = static_cast<int>(d.slot.inputs.at(static_cast<size_t>(o.key)).shape.size());
  o.type = d.slot.inputs.at(static_cast<size_t>(o.query)).type;
  return o;
}

std::vector<AttentionKeySegment> attentionHostKeySegments(const AttentionContract& c) {
  std::vector<AttentionKeySegment> segments;
  auto add = [&](bool past, LongType begin, LongType end, LongType offset) {
    if (end > begin) segments.push_back(AttentionKeySegment{past, begin, end, offset});
  };
  if (c.gguf) {
    // cachePosSrc (the cache position) is read fresh every decode step -- never known when this
    // segment list is built, at admission/shape-freeze time -- so the walk cannot be narrowed to
    // a static [begin, end) the way the non-cache causal/window case below is. It visits every
    // cache row instead and relies on emitHostRows' own per-key attentionKeyExcludedGraph mask
    // (the same "masked score -inf" trick the device-cooperative fold already uses) to exclude
    // rows at or past min(pos + curSeq, cacheMaxSeq) from the softmax.
    add(false, 0, c.seqK, 0);
    return segments;
  }
  const AttentionKeyRange keys = attentionHostKeyRange(0, c.seqQ, c.seqK, c.causal, c.window);
  if (!c.dualBuffer) {
    add(false, keys.begin, keys.end, 0);
    return segments;
  }
  // Past keys [0, pastSeq) precede the current window's [pastSeq, seqK).
  const LongType past = c.pastSeq;
  add(true, keys.begin, std::min<LongType>(keys.end, past), 0);
  add(false, std::max<LongType>(keys.begin, past), keys.end, past);
  return segments;
}

}  // namespace attention_family

namespace window_family {

PoolingNative windowPoolingNative() {
  return kCudaArtifact ? PoolingNative::DEVICE : PoolingNative::HOST;
}

namespace {

// The window_program lane (WindowProgram.h) that records instead of computing: it holds no lane
// value, only each value's type, and follows the types exactly as window_family::Walk does (a
// comparison and a logical yield a predicate, a choice its branches' type, an arithmetic graph its
// operands' type), appending one WindowGraphUse for every graph ask the Walk makes and one for its
// position. The graphs are the Walk's own: windowChoiceGraph / windowCompareGraph /
// windowLogicalGraph, and the program's own graph for an arithmetic expression.
class WindowUseTrace {
 public:
  using Value = TypedValue<char>;

  explicit WindowUseTrace(const KernelStage& stage) : rows_(stage.rows) {}

  // The stage's position: Walk::position's OFFSET ask over the stage's rows.
  void offset() {
    WindowGraphUse use;
    use.kind = WindowUseKind::OFFSET;
    use.type = DataType::INT64;
    use.shape = std::vector<LongType>{rows_};
    use.scales = std::vector<LongType>{1};
    use.what = "window position";
    uses_.push_back(std::move(use));
  }

  std::vector<WindowGraphUse> release() { return std::move(uses_); }

  // ── the window_program lane ──

  Value integer(LongType) { return {char(), DataType::INT64}; }
  Value constant(double, DataType type) { return {char(), type}; }
  Value convert(const Value&, DataType type) { return {char(), type}; }

  Value expression(const ExprGraph& graph, const std::vector<Value>& inputs) {
    const ExprOp op = windowRootOp(graph);
    switch (windowRootOf(op)) {
      case WindowRoot::LOGICAL:
        record(windowLogicalGraph(op), static_cast<int>(inputs.size()), DataType::INT64, "window logical");
        return {char(), DataType::BOOL};
      case WindowRoot::COMPARE:
        record(windowCompareGraph(op), 2, representationOf(inputs.at(0).type), "window comparison");
        return {char(), DataType::BOOL};
      default: {
        const DataType type = inputs.empty() ? DataType::UNKNOWN : inputs.front().type;
        record(graph, static_cast<int>(inputs.size()), representationOf(type), "window expression");
        return {char(), type};
      }
    }
  }

  Value select(const Value&, const Value& yes, const Value&) {
    record(windowChoiceGraph(), 3, representationOf(yes.type), "window choice");
    return {char(), yes.type};
  }

  template <typename Body>
  std::vector<Value> loop(LongType, std::vector<Value> carried, Body&& body) {
    const size_t open = uses_.size();
    WindowGraphUse bracket;
    bracket.kind = WindowUseKind::LOOP_OPEN;
    bracket.what = "window loop";
    uses_.push_back(bracket);
    body(Value{char(), DataType::INT64}, carried);
    bracket.kind = WindowUseKind::LOOP_CLOSE;
    uses_[open].closeAt = uses_.size();
    uses_.push_back(bracket);
    return carried;
  }

  // Walk::take's masked-off position reads element 0: a choice over INT64 positions.
  Value take(int, const Value& position, const Value& mask, DataType type) {
    select(mask, position, integer(0));
    return {char(), type};
  }

 private:
  const LongType rows_;
  std::vector<WindowGraphUse> uses_;

  void record(ExprGraph graph, int inputs, DataType type, const char* what) {
    WindowGraphUse use;
    use.kind = WindowUseKind::GRAPH;
    use.graph = std::move(graph);
    use.inputs = inputs;
    use.type = type;
    use.what = what;
    uses_.push_back(std::move(use));
  }
};

}  // namespace

std::vector<WindowGraphUse> windowGraphUses(const RowDispatch& dispatch, const KernelStage& stage) {
  const WindowInvocation& w = dispatch.window;
  WindowUseTrace trace(stage);
  window_program::Ops<WindowUseTrace> ops(trace);
  // Walk::run, without a lane: the position, its range mask, then the program.
  trace.offset();
  const WindowUseTrace::Value item{char(), DataType::INT64};
  const WindowUseTrace::Value mask = ops.lt(item, ops.integer(stage.rows));
  if (w.pooling) emitPoolingStage(trace, w.pool, stage.part, item, mask, windowPoolingNative());
  else emitResizeStage(trace, w.resize, item, mask);
  return trace.release();
}

}  // namespace window_family

namespace attention_whole {

// What the whole-tensor composition reads of one ATTENTION dispatch (AttentionStageHooks.h's Plan),
// from the dispatch alone: the AttentionContract's geometry, the operands' ordinals, ranks, storage
// types and declared shapes, and the exact reason a dispatch is outside the composition. Admission
// (attention_whole::admit), emission (attention_whole::emit) and the planner (familyStages) all ask
// this one function, so none of them restates a layout or a decline.
Plan planOf(const RowDispatch& d) {
  Plan p;
  const AttentionContract& c = d.attention;
  const std::string name = row_dispatch::memberName(d);
  const auto decline = [&](const std::string& why) {
    p.reason = name + ": " + why;
    return p;
  };
  if (!c.supported()) return decline(c.reason);
  // dot_product_attention's key mask and softmax-weights output are stages of the staged native-mirror program
  // (dispatchAttentionFwdStages); this composition builds neither.
  if (c.keyMaskSrc >= 0) return decline("the composition builds no dot_product_attention key mask");
  if (c.weightsSlot >= 0) return decline("the composition writes no dot_product_attention softmax weights");
  // A projected or channel-first row composes the staged native-mirror program's own arithmetic (Graphs::staged).
  if (attentionForwardRunsStagedProgram(c)) {
    const AttentionBpStages staged = dispatchAttentionFwdStages(d, LaneTableTraits{});
    if (!staged.ok()) return decline(staged.schedule.rejection);
  }
  // A projected row (multi_head_dot_product_attention) carries RAW channel-first [B, nIn, S] operands and
  // reaches its heads through the Wq / Wk / Wv contractions (qIsBSHD / kIsBSHD are false and channelFirst is
  // not set on it), so the layout test below is the other rows'.
  if (!c.projected && !c.channelFirst && (!c.qIsBSHD || (!c.kIsBSHD && !c.dualBuffer && !c.cacheBhsd)))
    return decline("the attention composition reads BSHD, packed or channel-first operands, not another layout");
  if (c.channelFirst && c.dualBuffer)
    return decline("a split past/current KV buffer is read in the [B, S, H, D] layout, never channel-first");
  const attention_family::AttentionHostRowOperands o = attention_family::attentionHostRowOperands(d);
  if (!o.ok()) {
    p.reason = o.reason;
    return p;
  }
  // P@V follows the route native takes (attentionForwardRoute): emit composes FORWARD4D's numerator form and
  // FORWARD3D_HOST_WORKSPACE's stored probabilities, nothing else. On a CUDA build, FlashAttentionHelper::forward4D
  // runs fusedGQADecodeKernel (device-block cooperative fold with normalize-before-P@V for F32/F64/BF16 and no
  // host 2^e numerator scaling or intermediate logit rounding), which emitDeviceBlockRows reproduces; decline
  // the host whole-tensor numerator composition on CUDA just as FORWARD3D_DEVICE is declined below.
  if (!attentionForwardRunsStagedProgram(c)) {
    if (kCudaArtifact)
      return decline("native CUDA attention runs fusedGQADecodeKernel (device-block cooperative fold), "
                     "a P@V form the host whole-tensor numerator composition does not compose");
    const AttentionForwardRoute route = attention_family::attentionWholeForwardRoute(d);
    if (route != AttentionForwardRoute::FORWARD4D && route != AttentionForwardRoute::FORWARD3D_HOST_WORKSPACE)
      return decline(std::string("native runs this call as ") + attentionForwardRouteName(route) +
                     " (FlashAttentionHelper::forward3D's device kernels), a P@V form the composition does not compose");
  }

  p.batch = c.batch;
  p.heads = c.qHeads;
  p.kvHeads = c.kvHeads;
  p.seqQ = c.seqQ;
  p.seqK = c.seqK;
  p.headDim = c.headDim;
  p.valueDim = c.valueDim;
  p.pastSeq = c.pastSeq;
  p.curSeq = c.curSeq;
  if (p.batch < 1 || p.heads < 1 || p.kvHeads < 1 || p.seqQ < 1 || p.seqK < 1 || p.headDim < 1 || p.valueDim < 1)
    return decline("an attention extent is empty");
  if (p.heads % p.kvHeads != 0) return decline("the query heads are not a multiple of the KV heads");
  p.group = p.heads / p.kvHeads;
  p.channelFirst = c.channelFirst;
  // An in-place cache call (c.gguf) is bounded whatever its mask: native caps every such call at the written prefix
  // min(cachePosition + curSeq, cacheMaxSeq), causal or not (FlashAttentionHelper.cpp:172-175, :264-267, :325-329,
  // :1587-1592), so the key exclusion applies to it unconditionally (attentionCacheExclusion's hard cap).
  p.bounded = c.causal || c.window > 0 || c.gguf;
  p.dual = c.dualBuffer && c.pastSeq > 0;
  p.type = o.type;
  if (!DataTypeUtils::isR(p.type)) return decline("attention computes over floating-point operands");

  p.query = o.query;
  p.key = o.key;
  p.value = o.value;
  p.bias = o.bias;
  p.output = o.output;
  if (p.dual) {
    p.pastKey = o.pastKey;
    p.pastValue = o.pastValue;
    if (c.curSeq < 0 || c.pastSeq + c.curSeq != c.seqK)
      return decline("the split KV buffer's past and current rows do not make up the key extent");
  }
  const auto input = [&](int ordinal) -> const SlotOperand& { return d.slot.inputs.at(static_cast<size_t>(ordinal)); };
  const auto elements = [](const std::vector<LongType>& shape) {
    LongType count = 1;
    for (LongType extent : shape) count *= extent;
    return count;
  };
  // A projected row's weights: Wq / Wk / Wv [H, F, nIn] and Wo [H * Dv, outputDim], with the raw widths the
  // contract recorded (the raw operands themselves are query / key / value above).
  p.projected = c.projected;
  if (p.projected) {
    p.wq = dispatchInputOf(d, c.wqSrc);
    p.wk = dispatchInputOf(d, c.wkSrc);
    p.wv = dispatchInputOf(d, c.wvSrc);
    p.wo = dispatchInputOf(d, c.woSrc);
    if (p.wq < 0 || p.wk < 0 || p.wv < 0 || p.wo < 0)
      return decline("a projection weight is not one of the slot's own operands");
    p.nInQ = c.rawNInQ;
    p.nInK = c.rawNInK;
    p.nInV = c.rawNInV;
    p.outputDim = c.outputDim;
    if (p.nInQ < 1 || p.nInK < 1 || p.nInV < 1 || p.outputDim < 1) return decline("a projection extent is empty");
  }
  // An active in-place KV cache: the caches are the key / value operands (attentionHostRowOperands), the current
  // window and the position the write reads.
  p.cacheWrite = c.gguf;
  if (p.cacheWrite) {
    p.curKey = dispatchInputOf(d, c.kSrc);
    p.curValue = dispatchInputOf(d, c.vSrc);
    p.position = dispatchInputOf(d, c.cachePosSrc);
    if (p.curKey < 0 || p.curValue < 0 || p.position < 0)
      return decline("the in-place cache's current K/V window or position is not one of the slot's own operands");
    // Any integer storage (AttentionContract's admission): the position is WIDENed into the index region where
    // it is read (AttentionWholeTemplates.h's positionGrid, the INPUT_GATHERs of the cache-write graphs).
    if (!isIntegerScalarType(input(p.position).type) || elements(input(p.position).shape) != 1)
      return decline("the in-place cache's position is not one integer element");
    if (c.curSeq < 0 || c.cacheMaxSeq != c.seqK)
      return decline("the in-place cache's window or length differs from the key extent");
  }
  for (int ordinal : {p.key, p.value, p.pastKey, p.pastValue, p.bias, p.curKey, p.curValue, p.wq, p.wk, p.wv, p.wo})
    if (ordinal >= 0 && input(ordinal).type != p.type)
      return decline("every attention operand is held in the query's storage type");
  p.queryRank = o.queryRank;
  p.keyRank = o.keyRank;
  p.valueRank = static_cast<int>(input(p.value).shape.size());
  for (int rank : {p.queryRank, p.keyRank, p.valueRank})
    if (rank != 3 && rank != 4) return decline("attention operands are rank 3 (packed) or rank 4");
  if (p.channelFirst && ((p.queryRank == 3 && p.heads != 1) || ((p.keyRank == 3 || p.valueRank == 3) && p.kvHeads != 1)))
    return decline("a rank-3 channel-first operand holds a single head");
  if (p.projected && (p.queryRank != 3 || p.keyRank != 3 || p.valueRank != 3))
    return decline("a projected row's raw operands are rank 3 [batch, features, sequence]");
  // The BSHD in-place cache attends a rank-4 query; the ONNX BHSD form takes packed rank-3 query rows (heads split by
  // toBhsd) over rank-4 caches. The contract admits the packed form only with cacheBhsd.
  if (p.cacheWrite && (p.keyRank != 4 || p.valueRank != 4 || (p.queryRank != 4 && !c.cacheBhsd)))
    return decline("the in-place cache attends rank-4 caches and a rank-4 query (rank-3 packed query for the BHSD form)");

  const LongType currentRows = p.dual ? p.curSeq : p.seqK;
  if (p.projected) {
    if (elements(input(p.query).shape) != p.batch * p.nInQ * p.seqQ ||
        elements(input(p.key).shape) != p.batch * p.nInK * p.seqK ||
        elements(input(p.value).shape) != p.batch * p.nInV * p.seqK ||
        elements(input(p.wq).shape) != p.heads * p.headDim * p.nInQ ||
        elements(input(p.wk).shape) != p.heads * p.headDim * p.nInK ||
        elements(input(p.wv).shape) != p.heads * p.valueDim * p.nInV ||
        elements(input(p.wo).shape) != p.heads * p.valueDim * p.outputDim)
      return decline("an operand's declared shape differs from the contract's projected geometry");
  } else if (elements(input(p.query).shape) != p.batch * p.seqQ * p.heads * p.headDim ||
             elements(input(p.key).shape) != p.batch * currentRows * p.kvHeads * p.headDim ||
             elements(input(p.value).shape) != p.batch * currentRows * p.kvHeads * p.valueDim) {
    return decline("an operand's declared shape differs from the contract's geometry");
  }
  if (p.dual && (elements(input(p.pastKey).shape) != p.batch * p.kvHeads * p.pastSeq * p.headDim ||
                 elements(input(p.pastValue).shape) != p.batch * p.kvHeads * p.pastSeq * p.valueDim))
    return decline("a past K/V buffer's declared shape differs from the contract's geometry");
  if (p.cacheWrite && (elements(input(p.curKey).shape) != p.batch * p.curSeq * p.kvHeads * p.headDim ||
                       elements(input(p.curValue).shape) != p.batch * p.curSeq * p.kvHeads * p.valueDim))
    return decline("the in-place cache's current K/V window differs from the contract's geometry");

  p.scoresShape = {p.batch, p.heads, p.seqQ, p.seqK};
  p.keptShape = {p.batch, p.heads, p.seqQ, 1};
  p.outputShape = {p.batch, p.heads, p.seqQ, p.valueDim};
  p.maskShape = {p.seqQ, p.seqK};

  if (p.bias >= 0) {
    // Additive logits bias [.., Sq, cols]: rank 4 [B or 1, H or 1, Sq or 1, cols], rank 3 [B or 1, Sq or 1, cols] (the
    // heads broadcast), rank 2 [Sq or 1, cols], rank 1 [cols] (native's gqaBiasStrides4D mapping). cols is 1 (one
    // value per row, broadcast over the keys like every other size-1 axis) or at least seqK: native applies the
    // leading seqK columns, so a wider bias is a column prefix (the composition takes it with OFFSET + TAKE) and the
    // first seqK columns are all that is read.
    const std::vector<LongType>& shape = input(p.bias).shape;
    p.biasRank = static_cast<int>(shape.size());
    const auto fits = [](LongType extent, LongType expected) { return extent == 1 || extent == expected; };
    if (p.biasRank < 1 || p.biasRank > 4) return decline("an attention bias is rank 1, 2, 3 or 4");
    if (p.seqQ != p.seqK && p.biasRank >= 2 && shape[static_cast<size_t>(p.biasRank - 2)] == p.seqK &&
        shape.back() == p.seqQ)
      return decline("transposed [.., tv, tq] attention bias runs through the row/device-block attention stages");
    p.biasColumns = shape.back();
    if (p.biasColumns != 1 && p.biasColumns < p.seqK)
      return decline("the bias's column extent " + std::to_string(p.biasColumns) + " is narrower than the key extent " +
                     std::to_string(p.seqK));
    if (p.biasRank == 4) {
      if (!fits(shape[0], p.batch) || !fits(shape[1], p.heads) || !fits(shape[2], p.seqQ))
        return decline("the rank-4 bias does not broadcast over [batch, heads, query rows]");
      p.biasShape = shape;
    } else if (p.biasRank == 3) {
      if (!fits(shape[0], p.batch) || !fits(shape[1], p.seqQ))
        return decline("the rank-3 bias does not broadcast over [batch, query rows]");
      p.biasShape = {shape[0], 1, shape[1], shape[2]};
    } else if (p.biasRank == 2) {
      if (!fits(shape[0], p.seqQ)) return decline("the rank-2 bias does not broadcast over the query rows");
      p.biasShape = {1, 1, shape[0], shape[1]};
    } else {
      p.biasShape = {1, 1, 1, shape[0]};
    }
    // The part of the bias that applies: its own broadcast extents and the leading seqK columns.
    p.biasSliceShape = p.biasShape;
    p.biasSliceShape.back() = p.seqK;
  }

  if (c.valueMaskSrc >= 0) {
    p.valueMask = dispatchInputOf(d, c.valueMaskSrc);
    if (p.valueMask < 0) return decline("the value mask is not one of the slot's own operands");
    const std::vector<LongType>& vm = input(p.valueMask).shape;
    if (vm.empty() || vm.size() > 4 || vm.back() != p.seqK)
      return decline("the value mask's declared shape does not match the contract's key length");
    if (vm.size() == 4) p.valueMaskShape = vm;
    else if (vm.size() == 3) p.valueMaskShape = {vm[0], 1, vm[1], vm[2]};
    else if (vm.size() == 2) p.valueMaskShape = {vm[0], 1, 1, vm[1]};
    else p.valueMaskShape = {1, 1, 1, vm[0]};
  }
  if (c.queryMaskSrc >= 0) {
    p.queryMask = dispatchInputOf(d, c.queryMaskSrc);
    if (p.queryMask < 0) return decline("the query mask is not one of the slot's own operands");
    std::vector<LongType> qm = input(p.queryMask).shape;
    while (qm.size() > 2 && qm.back() == 1) qm.pop_back();
    while (qm.size() > 2 && qm.front() == 1) qm.erase(qm.begin());
    if (qm.size() > 2) return decline("the query mask's declared shape is not [B, Sq] or [Sq]");
    const LongType qmB = qm.size() == 2 ? qm[0] : 1;
    const LongType qmS = qm.size() == 2 ? qm[1] : (qm.size() == 1 ? qm[0] : 1);
    p.queryMaskShape = {qmB, 1, qmS, 1};
  }

  // The outputs: output 0 and the aux outputs a later slot or the caller reads (present K/V, scores, logits).
  const auto auxOutput = [&](int slot, const char* what, int& ordinal, LongType expected) -> bool {
    if (slot < 0) return true;
    ordinal = dispatchOutputOf(d, slot);
    if (ordinal < 0) {
      decline(std::string("the ") + what + " output is not one of the slot's own outputs");
      return false;
    }
    if (elements(d.slot.outputs.at(static_cast<size_t>(ordinal)).shape) != expected) {
      decline(std::string("the ") + what + " output's declared shape differs from the contract's geometry");
      return false;
    }
    return true;
  };
  p.declaredOutputShape = d.slot.outputs.at(static_cast<size_t>(p.output)).shape;
  // A projected row's output is [B, outputDim, Sq] (the Wo projection's width), every other row's the attended values.
  if (elements(p.declaredOutputShape) != (p.projected ? p.batch * p.outputDim * p.seqQ
                                                      : p.batch * p.seqQ * p.heads * p.valueDim))
    return decline("the output's declared shape differs from the contract's geometry");
  const LongType presentKeys = p.batch * p.kvHeads * p.seqK * p.headDim;
  const LongType presentValues = p.batch * p.kvHeads * p.seqK * p.valueDim;
  const LongType logitElements = p.batch * p.heads * p.seqQ * p.seqK;
  // A refused aux output has already recorded its reason in p.reason.
  if (!auxOutput(c.presentKeySlot, "present_key", p.presentKey, presentKeys)) return p;
  if (!auxOutput(c.presentValueSlot, "present_value", p.presentValue, presentValues)) return p;
  if (!auxOutput(c.scoresSlot, "attention scores", p.scores, logitElements)) return p;
  if (!auxOutput(c.logitsSlot, "attention logits", p.logits, logitElements)) return p;
  return p;
}

}  // namespace attention_whole

KernelStages familyStages(FamilyTag<RowProgramKind::ATTENTION>, const RowDispatch& d,
                          const LaneTableTraits& traits) {
  const AttentionContract& c = d.attention;
  if (traits.wholeSpace) {
    // A whole-tensor lane holds every operand as one tensor: ONE stage of whole tensors, composed over the
    // lane's own primitives (attention_whole, AttentionWholeTemplates.h) for every dispatch planOf states,
    // whatever the lane's fold order. It is asked before the host row kernel's declines and before the device
    // floor (attentionDeviceRowRejection): a whole-space lane never reaches either.
    const attention_whole::Plan whole = attention_whole::planOf(d);
    if (!whole.ok()) return rejected(whole.reason);
    KernelStages plan;
    plan.stages.push_back(KernelStage{-1, -1, 1, 0, {}});
    return plan;
  }
  // A projected or channel-first row runs the staged native-mirror program on every lane
  // (attentionForwardRunsStagedProgram), never the fused row walk below.
  if (attentionForwardRunsStagedProgram(c)) return dispatchAttentionFwdStages(d, traits).schedule;
  if (!c.qIsBSHD || (!c.kIsBSHD && !c.dualBuffer && !c.cacheBhsd))
    return rejected("the attention row fold addresses BSHD/BHSD operands");
  if (traits.foldOrder == LaneFoldOrder::HOST_CHUNKS) {
    const std::string why = attentionHostRowRejection(d, traits);
    if (!why.empty()) return rejected(why);
    KernelStages plan;
    plan.stages.push_back(KernelStage{-1, -1, static_cast<LongType>(c.batch) * c.seqQ * c.qHeads, 0, {}});
    appendAttentionAuxStages(plan, c);
    return plan;
  }
  // A device lane's own admission (attentionDeviceRowRejection), not the
  // host row kernel's: emitDeviceBlockRows folds its KV axis cooperatively
  // across KernelStage::lanes invocations rather than running the host's
  // sequential LOOP, so the same (cache-write / dual-buffer /
  // GGUF / operand / device floor) checks a device lane needs are its own
  // function, never the host-only decline text.
  const std::string why = attentionDeviceRowRejection(d, traits);
  if (!why.empty()) {
    DSP_DIAG(COMPILE, "ATTENTION_DEVICE_BLOCK declined: %s", why.c_str());
    return rejected(why);
  }
  const attention_family::AttentionHostRowOperands operands = attention_family::attentionHostRowOperands(d);
  const int splitK = operands.ok() ? attention_family::attentionSplitKCount(d, traits) : 1;
  const ReduceOrder order =
      operands.ok()
          ? (splitK > 1 ? attention_family::attentionSplitKOrder(d)
                        : attention_family::attentionDeviceFoldOrderFor(d, operands.type))
          : ReduceOrder{0, 0, 1, 0};
  const LongType walks = operands.ok() ? attention_family::attentionDeviceWalks(d, order, operands.type) : 0;
  const LongType rows = static_cast<LongType>(c.batch) * c.seqQ * c.qHeads;
  DSP_DIAG(COMPILE,
           "ATTENTION_DEVICE_BLOCK planned: %s rows=%lld lanes=%d splitK=%d walks=%lld accumulators=%lld normalized=%d "
           "seqQ=%d seqK=%d qHeads=%d kvHeads=%d headDim=%d causal=%d window=%d bias=%d",
           row_dispatch::memberName(d).c_str(), static_cast<long long>(rows), order.lanes, splitK,
           static_cast<long long>(walks), static_cast<long long>(c.valueDim) + 2,
           operands.ok() && attentionNormalizeBeforePv(operands.type) ? 1 : 0, c.seqQ, c.seqK, c.qHeads, c.kvHeads,
           c.headDim, c.causal ? 1 : 0, c.window, c.hasBias ? 1 : 0);
  KernelStages plan;
  if (splitK > 1) {
    const DataType accType = floatAccumulatorOf(operands.type, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32);
    const LongType scratchElems = rows * static_cast<LongType>(splitK) * (static_cast<LongType>(c.valueDim) + 2);
    plan.scratch.push_back(KernelScratch{scratchElems, accType});
    plan.stages.push_back(
        KernelStage{attention_family::kAttentionSplitKPart, -1, rows * static_cast<LongType>(splitK), order.lanes, {0}});
    plan.stages.push_back(KernelStage{attention_family::kAttentionSplitKCombinePart, -1, rows, order.lanes, {0}});
  } else {
    plan.stages.push_back(KernelStage{-1, -1, rows, order.lanes, {}});
  }
  appendAttentionAuxStages(plan, c);
  return plan;
}

void familyLaneTypes(FamilyTag<RowProgramKind::ATTENTION>, const RowDispatch& d,
                     const KernelStage& stage, LaneTypes& types) {
  // A fused-row-walk row keeps dispatchLaneTypes' default row compute/storage
  // (FamilyStageDispatch.h's own doc): the fused row walk has one uniform
  // storage/compute type throughout, unlike the staged program below, whose
  // stages vary (query storage vs. the softmax accumulator, exactly like
  // ATTENTION_BP's own familyLaneTypes).
  if (!attentionForwardRunsStagedProgram(d.attention)) return;
  const auto plan = dispatchAttentionFwdStages(d, LaneTableTraits{});
  if (!plan.ok() || stage.part < 0 || static_cast<size_t>(stage.part) >= plan.steps.size()) return;
  types.row = nullptr;
  types.compute = plan.steps[static_cast<size_t>(stage.part)].math.computeType;
  types.storage = plan.steps[static_cast<size_t>(stage.part)].storage;
  types.scalars.clear();
}

// Native reductions/fold orders shared by both attention programs that
// recompute softmax natively: ATTENTION_BP's own gradient program and the
// forward ATTENTION family's own projected recompute (dispatchAttentionFwdStages
// below). Identical derivation (CUDA block/launch sizing, or the plain
// single-block default off-CUDA) regardless of which one is asking.
AttentionBpOrders attentionBpNativeOrdersOf(const AttentionBpContract& c) {
  const auto& a = c.attention;
  AttentionBpOrders orders;
  orders.softmax = orders.rowDot = orders.group = orders.bias = ReduceOrder{1, 1, 1, 0};
  // A legacy row (dot_product_attention(_bp), the multi-head forms) runs the softmax and softmax_bp
  // OPS, whose row mass and s * dy row sum fold through the softmax row block on every build
  // (helpers/cpu/SoftmaxNumerics.h, helpers/cpu/softmax_bp.cpp, helpers/cuda/softmax_bp.cu).
  if (c.legacy) {
    const auto block = resolveReduceBlock(softmaxRowBlock(), a.seqK);
    orders.softmax = orders.rowDot = ReduceOrder{block.lanes, block.group, 1, 0};
  }
  const bool cuda = kCudaArtifact;
  if (cuda) {
    const auto reductionOrder = [&](LongType count) {
      const auto block = resolveReduceBlock(reduceKernelBlock(), count, ReduceLaunch::BLOCK);
      return ReduceOrder{block.lanes, block.group, 1, 0};
    };
    if (!c.legacy) orders.rowDot = reductionOrder(a.seqK);
    orders.group = reductionOrder(a.qHeads / a.kvHeads);
    if (c.biasOutput >= 0) {
      const auto bias = attentionBpBiasGradientLayout(c);
      LongType count = 1;
      for (int axis : bias.foldAxes) count *= bias.space.at(static_cast<size_t>(axis));
      orders.bias = reductionOrder(count);
    }
    if (!c.legacy) {
      const int threads = fusedCausalSoftmaxThreads(static_cast<LongType>(a.batch) * a.qHeads * a.seqQ, a.seqK,
                                                    static_cast<int>(DataTypeUtils::sizeOfElement(c.accumulatorType)));
      orders.softmax = ReduceOrder{threads, 32, 1, 0};
    }
  }
  return orders;
}

// A stage's `lanes` is its cooperating invocations per row (KernelStage::lanes),
// not its step's fold width. A HOST_CHUNKS lane runs each fold on ONE invocation
// (dispatchStageWidthRejection) and replays the step's {lanes, group} tree inside
// it from step.order (runStreamedPasses / paddedWarpStreamedPass), so its fold
// stages carry one lane whatever the native block width -- the same rule MATMUL's
// fold stage follows (dispatchFamilyStages). A DEVICE_BLOCK lane folds across the
// order's lanes; a REDUCE step's native fold order (resolveReduceBlock et al.)
// does not always resolve a power-of-two lane count while the stage's `lanes`
// must name one, so that case widens to the fold's group squared. Shared by both
// dispatchAttentionBpStages and dispatchAttentionFwdStages so neither can forget
// it for the other.
void attentionBpFixupReduceLanes(AttentionBpStages& program, const LaneTableTraits& traits) {
  const bool host = traits.foldOrder == LaneFoldOrder::HOST_CHUNKS;
  for (size_t i = 0; i < program.steps.size(); ++i) {
    const auto& step = program.steps[i];
    auto& stage = program.schedule.stages[i];
    if (host) {
      if (stage.lanes > 1) stage.lanes = 1;
    } else if (step.math.primitive == TensorOp::REDUCE && !kernel_templates::powerOfTwo(step.order.lanes)) {
      stage.lanes = step.order.group * step.order.group;
    }
  }
}

AttentionBpStages dispatchAttentionBpStages(const RowDispatch& d, const LaneTableTraits& traits) {
  const AttentionBpContract& c = d.attentionBp;
  AttentionBpStages failed;
  const auto reject = [&](const std::string& why) { failed.schedule.rejection = why; return failed; };
  if (!c.supported()) return reject(c.reason.empty() ? c.attention.reason : c.reason);
  const auto& a = c.attention;
  // Validate every product before the shared workspace builder multiplies
  // dimensions, including its largest scores/head-gradient intermediates.
  const LongType limit = std::numeric_limits<LongType>::max() / std::max<size_t>(1, DataTypeUtils::sizeOfElement(c.accumulatorType));
  const auto checkShape = [&](const std::vector<LongType>& shape) -> std::string {
    LongType count = 1;
    for (LongType extent : shape) {
      if (extent <= 0 || count > limit / extent) return "attention backward workspace geometry/bytes exceed INT64 or are empty";
      count *= extent;
    }
    return "";
  };
  for (const auto& shape : std::vector<std::vector<LongType>>{
           {a.batch, a.qHeads, a.seqQ, a.seqK}, {a.batch, a.qHeads, a.seqQ, a.headDim},
           {a.batch, a.qHeads, a.seqK, a.headDim}, {a.batch, a.qHeads, a.seqK, c.valueDim}}) {
    const std::string why = checkShape(shape);
    if (!why.empty()) return reject(why);
  }
  if (a.projected) {
    // The projection weights/raw operands PROJECT_Q/K/V, UNPROJECT_OUTPUT_GRAD,
    // WEIGHT_GRAD_WO/WQ/WK/WV and UNPROJECT_QUERY/KEY/VALUE_GRAD read/write
    // (AttentionBpTemplates.h's `a.projected` branch), validated the same way
    // as the shared shapes above before the stage program multiplies them.
    for (const auto& shape : std::vector<std::vector<LongType>>{
             {a.qHeads, a.headDim, c.rawNInQ}, {a.qHeads, a.headDim, c.rawNInK},
             {a.qHeads, c.valueDim, c.rawNInV}, {a.qHeads * c.valueDim, c.outputDim},
             {a.batch, c.outputDim, a.seqQ}, {a.batch, c.rawNInQ, a.seqQ},
             {a.batch, c.rawNInK, a.seqK}, {a.batch, c.rawNInV, a.seqK}}) {
      const std::string why = checkShape(shape);
      if (!why.empty()) return reject(why);
    }
  }
  const AttentionBpOrders orders = attentionBpNativeOrdersOf(c);
  const bool cuda = kCudaArtifact;
  auto program = attentionBpStagesOf(c, orders, cuda ? AttentionBpNativeMath::CUDA : AttentionBpNativeMath::HOST);
  attentionBpFixupReduceLanes(program, traits);
  return program;
}

// The forward ATTENTION family's own staged program for a projected row
// (AttentionStageHooks.h's own doc on this declaration): builds the
// AttentionBpContract wrapper MULTI_HEAD_PROJECTED's own backward contract
// populates for the SAME Wq/Wk/Wv/Wo ABI (describeAttentionBpContract's
// multiHeadProjected branch, AttentionContract.cpp) straight from this
// row's own AttentionContract (already carrying rawNInQ/rawNInK/rawNInV/
// outputDim and wqSrc/wkSrc/wvSrc/woSrc -- AttentionContract.h/.cpp), then
// drives the exact same attentionProjectedQkvStagesOf/
// attentionProbabilitiesStagesOf/attentionBpAppendPart machinery backward's
// `a.projected` branch uses for the identical native recompute, terminating
// in RAW_WO + the new PROJECT_OUTPUT part instead of backward's weight
// gradients. A forward row has none of backward's gradient-only fields
// (gradInput/dWxOutput/queryMask/valueMask/bias), so those stay at their
// AttentionBpContract default (-1 / 0.0).
bool attentionForwardRunsStagedProgram(const AttentionContract& c) { return c.projected || c.channelFirst; }

// A channel-first row (dot_product_attention.cpp:80-118) reads its own slot
// operands through the legacy [B,(H),D,S] data maps (attentionBpDataMap):
// QUERY/KEY/VALUE -> attentionProbabilitiesStagesOf (matmul(K,Q,transX),
// /= sqrt(D), the mask complement subtract, softmax stored in T) ->
// ATTENTION_OUTPUT (matmul(values, weights)) [-> ATTENTION_WEIGHTS].
AttentionBpStages dispatchAttentionFwdStages(const RowDispatch& d, const LaneTableTraits& traits) {
  const AttentionContract& a0 = d.attention;
  AttentionBpStages failed;
  const auto reject = [&](const std::string& why) { failed.schedule.rejection = why; return failed; };
  if (!a0.supported()) return reject(a0.reason);
  if (!attentionForwardRunsStagedProgram(a0))
    return reject("attention forward's staged program is the projected / channel-first rows' native mirror");
  AttentionBpContract c;
  c.attention = a0;
  c.legacy = true;
  // dot_product_attention's legacy normalization (`weights /= sqrt(D)`, D the projected
  // per-head width), the same divisor backward's decode sets (AttentionContract.cpp's
  // c.legacy branch); attentionProbabilitiesStagesOf emits SCALE_LOGITS only when
  // c.scale != 1. a0.scale is 1 / sqrt(a0.headDim) exactly when the normalization iArg is
  // set (AttentionContract.cpp's channelFirst decode), else 1.
  c.normalizationDivisor = a0.scale != 1.0 ? sd::math::sd_sqrt<double, double>(static_cast<double>(a0.headDim)) : 1.0;
  c.scale = 1.0 / c.normalizationDivisor;
  c.valueDim = a0.valueDim;
  c.storageType = d.storage;
  c.accumulatorType = floatAccumulatorOf(c.storageType, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32);
  c.qInput = 0; c.kInput = 1; c.vInput = 2;
  for (const SlotOperand& operand : d.slot.inputs)
    c.inputs.push_back(AttentionBpArray{operand.shape, operandLiveType(operand), operand.empty()});
  c.gradInput = -1;
  if (a0.keyMaskSrc >= 0) {
    c.valueMaskInput = a0.keyMaskSrc;
    // Already rank 2 and broadcasting over [batch, keys] (describeAttentionContract).
    c.valueMaskShape2 = c.inputs.at(static_cast<size_t>(a0.keyMaskSrc)).shape;
  }
  if (a0.projected) {
    c.rawNInQ = a0.rawNInQ;
    c.rawNInK = a0.rawNInK;
    c.rawNInV = a0.rawNInV;
    c.outputDim = a0.outputDim;
    c.wqInput = 3; c.wkInput = 4; c.wvInput = 5; c.woInput = 6;
    c.outputs.push_back(AttentionBpArray{{a0.batch, a0.outputDim, a0.seqQ}, c.storageType, false});
    if (a0.weightsSlot >= 0) {
      c.outputs.push_back(AttentionBpArray{{a0.batch, a0.qHeads, a0.seqK, a0.seqQ}, c.storageType, false});
    }
  } else {
    // dot_product_attention's own ABI: queries 0, keys 1, values 2, mask 3; output 0 and, under
    // outputWeights, the softmax weights at output 1. The slot's operands in order (input i is
    // source i), so the legacy data/mask maps address the caller tensors exactly.
    for (const SlotOperand& operand : d.slot.outputs)
      c.outputs.push_back(AttentionBpArray{operand.shape, operandLiveType(operand), operand.empty()});
  }
  const auto& a = c.attention;
  // Validate every product before the stage program multiplies dimensions,
  // including its largest score/projection intermediates -- the exact same
  // shapes dispatchAttentionBpStages validates for its own `a.projected`
  // branch, since this program shares every one of those parts.
  const LongType limit = std::numeric_limits<LongType>::max() / std::max<size_t>(1, DataTypeUtils::sizeOfElement(c.accumulatorType));
  const auto checkShape = [&](const std::vector<LongType>& shape) -> std::string {
    LongType count = 1;
    for (LongType extent : shape) {
      if (extent <= 0 || count > limit / extent) return "attention forward workspace geometry/bytes exceed INT64 or are empty";
      count *= extent;
    }
    return "";
  };
  std::vector<std::vector<LongType>> shapes{
      {a.batch, a.qHeads, a.seqQ, a.seqK}, {a.batch, a.qHeads, a.seqQ, a.headDim},
      {a.batch, a.qHeads, a.seqK, a.headDim}, {a.batch, a.qHeads, a.seqK, c.valueDim}};
  if (a0.projected)
    shapes.insert(shapes.end(), {{a.qHeads, a.headDim, c.rawNInQ}, {a.qHeads, a.headDim, c.rawNInK},
                                 {a.qHeads, c.valueDim, c.rawNInV}, {a.qHeads * c.valueDim, c.outputDim},
                                 {a.batch, c.outputDim, a.seqQ}, {a.batch, c.rawNInQ, a.seqQ},
                                 {a.batch, c.rawNInK, a.seqK}, {a.batch, c.rawNInV, a.seqK}});
  for (const auto& shape : shapes) {
    const std::string why = checkShape(shape);
    if (!why.empty()) return reject(why);
  }
  const AttentionBpOrders orders = attentionBpNativeOrdersOf(c);
  const auto nativeMath = kCudaArtifact ? AttentionBpNativeMath::CUDA : AttentionBpNativeMath::HOST;
  AttentionBpStages result;
  auto& plan = result.schedule;
  plan.staged = true;
  auto scratch = [&](LongType n, DataType type) {
    const int stream = static_cast<int>(plan.scratch.size());
    plan.scratch.push_back(KernelScratch{n, type});
    return stream;
  };
  auto part = [&](AttentionBpPart which, LongType n, int destination, std::vector<int> reads) {
    attentionBpAppendPart(result, c, nativeMath, which, n, destination, std::move(reads));
  };
  if (!a0.projected) {
    const LongType B = a.batch, H = a.qHeads, K = a.kvHeads, Sq = a.seqQ, Sk = a.seqK;
    const LongType D = a.headDim, Dv = c.valueDim;
    const int q = scratch(B * H * Sq * D, c.storageType);
    const int k = scratch(B * K * Sk * D, c.storageType);
    const int v = scratch(B * K * Sk * Dv, c.storageType);
    part(AttentionBpPart::QUERY, B * H * Sq * D, q, {});
    part(AttentionBpPart::KEY, B * K * Sk * D, k, {});
    part(AttentionBpPart::VALUE, B * K * Sk * Dv, v, {});
    const auto probs = attentionProbabilitiesStagesOf(result, c, orders, nativeMath, q, k);
    part(AttentionBpPart::ATTENTION_OUTPUT, B * H * Dv * Sq, -1, {probs.pd, v});
    if (a0.weightsSlot >= 0) part(AttentionBpPart::ATTENTION_WEIGHTS, B * H * Sq * Sk, -1, {probs.p});
    attentionBpFixupReduceLanes(result, traits);
    return result;
  }
  const auto qkv = attentionProjectedQkvStagesOf(result, c, nativeMath);
  const auto probs = attentionProbabilitiesStagesOf(result, c, orders, nativeMath, qkv.q, qkv.k);
  const LongType B = a.batch, H = a.qHeads, Sq = a.seqQ, Dv = c.valueDim, O = c.outputDim;
  // Recomputes the pre-Wo attention output from this program's own
  // softmax probabilities and projected V, then projects it through Wo
  // into the op's real output -- native's multiHeadProject output step
  // (multi_head_dot_product_attention.cpp:127-139), the forward mirror of
  // WEIGHT_GRAD_WO's identical {B,Q,H,V}x{H,V,O} contraction.
  const int attnOut = scratch(B * Sq * H * Dv, c.storageType);
  part(AttentionBpPart::FORWARD_ATTN_OUT, B * Sq * H * Dv, attnOut, {probs.pd, qkv.v});
  const int woS = scratch(H * Dv * O, c.storageType);
  part(AttentionBpPart::RAW_WO, H * Dv * O, woS, {});
  part(AttentionBpPart::PROJECT_OUTPUT, B * O * Sq, -1, {attnOut, woS});
  if (a0.weightsSlot >= 0) part(AttentionBpPart::ATTENTION_WEIGHTS, B * H * Sq * a.seqK, -1, {probs.p});
  attentionBpFixupReduceLanes(result, traits);
  return result;
}

KernelStages familyStages(FamilyTag<RowProgramKind::ATTENTION_BP>, const RowDispatch& d, const LaneTableTraits& traits) {
  return dispatchAttentionBpStages(d, traits).schedule;
}

void familyLaneTypes(FamilyTag<RowProgramKind::ATTENTION_BP>, const RowDispatch& d,
                     const KernelStage& stage, LaneTypes& types) {
  const auto plan = dispatchAttentionBpStages(d, LaneTableTraits{});
  if (!plan.ok() || stage.part < 0 || static_cast<size_t>(stage.part) >= plan.steps.size()) return;
  types.row = nullptr;
  types.compute = plan.steps[static_cast<size_t>(stage.part)].math.computeType;
  types.storage = plan.steps[static_cast<size_t>(stage.part)].storage;
  types.scalars.clear();
}

KernelStages familyStages(FamilyTag<RowProgramKind::WINDOW>, const RowDispatch& d, const LaneTableTraits& traits) {
  if (traits.wholeSpace)
    return rejected(row_dispatch::memberName(d) +
                    ": a whole-tensor lane reaches pooling and resize only through its API mappings");
  return d.window.stages();
}

void familyLaneTypes(FamilyTag<RowProgramKind::WINDOW>, const RowDispatch& d, const KernelStage& stage,
                     LaneTypes& types) {
  const int realOutput = (d.window.pooling && stage.part == 3) ? d.window.pool.argmaxOutSlot : 0;
  const DataType storage = d.window.pooling && stage.part == 1 ? DataType::INT32 : d.slot.outputs.at(realOutput).type;
  types.row = nullptr;
  types.compute = window_family::representationOf(storage);
  types.storage = storage;
  // Forward MAX_POOL performs pure bit-exact ordering/selection without
  // floating-point arithmetic, so when its representation equals its storage
  // (e.g. DOUBLE), lanes that hold and move 64-bit storage without FP64 Eltwise
  // (OpenVINO's openVinoWindowMaxFold) admit it as storageOnly.
  if (d.window.pooling && d.window.pool.maximum() && !d.window.pool.backward() && stage.part <= 0 &&
      d.slot.outputs.size() == 1 && types.compute == types.storage) {
    types.storageOnly = true;
  }
  types.scalars.clear();
}

}  // namespace kernelspec
}  // namespace sd
