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

//
// Stage 1 of ADR-0142 (CPU-AUTO profitability floor + GEM_AUTO ranking
// consolidation). See GraphBackendCostModel.h for the full contract.
// clearsProfitabilityFloor() reproduces the decision a prior
// MlirCpuGraphBackend::canFuseSegment/canResolveSegment override computed
// locally before this file existed and before that override was removed
// (see the header comment: no current call site). clearsEagerElementFloor()
// reproduces platform/mlir/mlirUtils.cpp's eager-path element-count floor the
// same way. rankForAuto() is an intentional no-op this stage -- see the
// header comment for why a real reorder would not be safe yet (plan-local
// backendPriority_ override interaction).
//

#include <graph/GraphBackendCostModel.h>
#include <graph/kernelspec/AttentionContract.h>

namespace sd {
namespace graph {

bool GraphBackendCostModel::clearsProfitabilityFloor(int segSize, bool noCompetingLaneSingleton,
                                                      bool explicitSegmentOverride) {
  return explicitSegmentOverride || noCompetingLaneSingleton || segSize >= 2;
}

bool GraphBackendCostModel::clearsEagerElementFloor(LongType elementCount) {
  constexpr LongType minimumElements = 1024;
  return elementCount >= minimumElements;
}

bool GraphBackendCostModel::clearsAttentionDeviceFloor(int threads) {
  return threads >= sd::kernelspec::attention_family::AttentionDeviceFold::kWarpWidth;
}

bool GraphBackendCostModel::clearsAttentionVulkanSharedMemFloor(int subgroupSize, LongType sharedMemoryBytes,
                                                                  LongType requiredBytes) {
  if (subgroupSize < sd::kernelspec::attention_family::AttentionDeviceFold::kMinSpirvSubgroupWidth) return false;
  if (sharedMemoryBytes <= 0 || requiredBytes <= 0) return false;
  return requiredBytes <= sharedMemoryBytes;
}

namespace {

// The query rows per tile native's flash kernel reads K/V once for
// (FlashAttentionHelper.cu TILE_SIZE_Q, a CUDA-TU constant this host TU
// cannot include).
constexpr LongType kNativeFlashQueryTile = 64;

LongType ceilDiv(LongType a, LongType b) { return b > 0 ? (a + b - 1) / b : 0; }

// The keys native loads for query row `row` (right-aligned causal end, the
// window's start), the same bound attentionKeyExcludedGraph states.
struct KeyRange {
  LongType begin = 0, end = 0;
};

KeyRange nativeKeyRange(const GraphBackendCostModel::AttentionTrafficShape& s, LongType row) {
  // The in-place KV cache's visible-key count depends on the decode-step-dynamic cache position
  // (AttentionContract::cachePosSrc), never a static shape fact -- the max(seqK - seqQ, 0)
  // offset below is meaningless once seqK is the cache's full length (AttentionContract.cpp's
  // gguf branch), so this prices gguf the same conservative way the no-causal/no-window case
  // already is: the full seqK.
  if (s.gguf || (!s.causal && s.window <= 0)) return {0, s.seqK};
  const LongType position = row + std::max<LongType>(s.seqK - s.seqQ, 0);
  const LongType end = s.causal ? std::min<LongType>(s.seqK, position + 1) : s.seqK;
  const LongType begin = s.window > 0 ? std::max<LongType>(0, position - s.window + 1) : 0;
  return {begin, std::max(begin, end)};
}

LongType nativeVisibleKeys(const GraphBackendCostModel::AttentionTrafficShape& s, LongType row) {
  const KeyRange range = nativeKeyRange(s, row);
  return range.end - range.begin;
}

}  // namespace

double GraphBackendCostModel::attentionDeviceBlockBytes(const AttentionTrafficShape& s, int lanes, LongType walks) {
  if (lanes <= 0 || walks <= 0) return 0.0;
  const double rows = static_cast<double>(s.batch) * s.seqQ * s.qHeads;
  const LongType chunks = ceilDiv(s.seqK, lanes);
  const double paddedKeys = static_cast<double>(chunks) * lanes;
  const double D = static_cast<double>(s.headDim);
  // A split past/current key sequence loads each position's K and V element from both segments and picks
  // one (emitDeviceBlockRows' keyedRead): every K and V read happens twice.
  const double kvReads = s.splitKeys ? 2.0 : 1.0;
  const double perWalk = kvReads * paddedKeys * D + static_cast<double>(chunks) * D + (s.hasBias ? paddedKeys : 0.0);
  const double perRow = static_cast<double>(walks) * perWalk + kvReads * paddedKeys * D + D;
  return rows * perRow * static_cast<double>(s.elementBytes);
}

double GraphBackendCostModel::attentionNativeDeviceBytes(const AttentionTrafficShape& s) {
  const double D = static_cast<double>(s.headDim);
  const bool perRowKernel = s.seqQ <= 1 || s.qHeads > s.kvHeads;
  double elements = 0.0;
  if (perRowKernel) {
    for (LongType row = 0; row < s.seqQ; ++row) {
      const double keys = static_cast<double>(nativeVisibleKeys(s, row));
      elements += 2.0 * keys * D + 2.0 * D + (s.hasBias ? keys : 0.0);
    }
    elements *= static_cast<double>(s.batch) * s.qHeads;
  } else {
    for (LongType tile = 0; tile * kNativeFlashQueryTile < s.seqQ; ++tile) {
      const LongType first = tile * kNativeFlashQueryTile;
      const LongType last = std::min<LongType>(s.seqQ, first + kNativeFlashQueryTile) - 1;
      const LongType keys = std::max<LongType>(0, nativeKeyRange(s, last).end - nativeKeyRange(s, first).begin);
      elements += 2.0 * static_cast<double>(keys) * D;
    }
    for (LongType row = 0; row < s.seqQ; ++row)
      elements += 2.0 * D + (s.hasBias ? static_cast<double>(nativeVisibleKeys(s, row)) : 0.0);
    elements *= static_cast<double>(s.batch) * s.qHeads;
  }
  // A split past/current key sequence is concatenated into one K and one V ahead of the fused kernel
  // (onnx_multi_head_attention's standard concat mode): each is read from its two segments and
  // written once at the joined length, per (batch, KV head).
  if (s.splitKeys) elements += 4.0 * static_cast<double>(s.batch) * s.kvHeads * s.seqK * D;
  return elements * static_cast<double>(s.elementBytes);
}

bool GraphBackendCostModel::attentionDeviceBlockBeatsNative(const AttentionTrafficShape& s, int lanes,
                                                             LongType walks) {
  const double emitted = attentionDeviceBlockBytes(s, lanes, walks);
  return emitted > 0.0 && emitted < attentionNativeDeviceBytes(s);
}

bool GraphBackendCostModel::hostIsAppleSiliconChip() {
#if defined(__APPLE__)
  return true;
#else
  return false;
#endif
}

void GraphBackendCostModel::rankForAuto(const GraphBackendRequest& request,
                                         std::vector<GraphBackend*>& candidates) {
  // Stage 1: no-op by design. `candidates` is returned exactly as received.
  // Do not add scoring logic here without updating ADR-0142's stage-1
  // "zero behavior change" claim, its proof, and the stage-1
  // backend-selection-is-unchanged platform-tests case.
  (void)request;
  (void)candidates;
}

}  // namespace graph
}  // namespace sd
