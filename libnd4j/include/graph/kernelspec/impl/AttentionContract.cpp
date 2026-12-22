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

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/AttentionContract.h>
#include <graph/kernelspec/AttentionTemplates.h>
#include <graph/kernelspec/AttentionBpTemplates.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <helpers/IntegerScalar.h>
#include <math/templatemath.h>

#include <limits>

namespace sd {
namespace kernelspec {

namespace {

struct AttentionProjectionGeometry {
  LongType batch = 0, heads = 0, seqQ = 0, seqK = 0, headDim = 0, valueDim = 0, outputDim = 0;
  std::string reason;
};

AttentionProjectionGeometry attentionProjectionGeometry(const std::vector<std::vector<LongType>>& s) {
  AttentionProjectionGeometry g;
  if (s.size() < 7 || s[0].size() != 3 || s[1].size() != 3 || s[2].size() != 3 ||
      s[3].size() != 3 || s[4].size() != 3 || s[5].size() != 3 || s[6].size() != 2) {
    g.reason = "projected attention needs Q,K,V,Wq,Wk,Wv of rank 3 and Wo of rank 2";
    return g;
  }
  g.batch = s[0][0]; g.seqQ = s[0][2]; g.seqK = s[1][2];
  g.heads = s[3][0]; g.headDim = s[3][1]; g.valueDim = s[5][1]; g.outputDim = s[6][1];
  if (s[1][0] != g.batch || s[2][0] != g.batch || s[2][2] != g.seqK ||
      s[4][0] != g.heads || s[5][0] != g.heads || s[4][1] != g.headDim ||
      s[3][2] != s[0][1] || s[4][2] != s[1][1] || s[5][2] != s[2][1] ||
      g.heads <= 0 || g.valueDim <= 0 || g.heads > std::numeric_limits<LongType>::max() / g.valueDim ||
      s[6][0] != g.heads * g.valueDim)
    g.reason = "projected attention batch/sequence/projection geometry mismatch";
  return g;
}

// The operand a SlotDescriptor source names: input i is source i, output k is
// source slot.inputs.size() + k. nullptr outside both ranges.
const SlotOperand* operandOfSource(const SlotDescriptor& slot, int source) {
  if (source < 0) return nullptr;
  const size_t s = static_cast<size_t>(source);
  if (s < slot.inputs.size()) return &slot.inputs[s];
  const size_t k = s - slot.inputs.size();
  return k < slot.outputs.size() ? &slot.outputs[k] : nullptr;
}

// Whether an output operand has storage to write: a plan output slot (id >= 0)
// or an operand described outside a plan (kUnwiredOperand, eager execution,
// which binds the op's own output array). A plan's negative index names no slot.
bool outputMaterialized(const SlotOperand& output) {
  return output.id >= 0 || output.id == SlotOperand::kUnwiredOperand;
}

// Element count of input i: 0 when the input is empty or outside slot.inputs.
LongType inputLength(const SlotDescriptor& slot, int i) {
  if (i < 0 || static_cast<size_t>(i) >= slot.inputs.size()) return 0;
  const SlotOperand& operand = slot.inputs[static_cast<size_t>(i)];
  return operand.empty() ? 0 : operand.elements();
}

// Rank of input i: 0 outside slot.inputs.
int inputRank(const SlotDescriptor& slot, int i) {
  if (i < 0 || static_cast<size_t>(i) >= slot.inputs.size()) return 0;
  return static_cast<int>(slot.inputs[static_cast<size_t>(i)].shape.size());
}

AttentionBpArray attentionBpArrayOf(const SlotOperand& operand) {
  AttentionBpArray array;
  array.shape = operand.shape;
  array.type = operandLiveType(operand);
  array.empty = operand.empty();
  return array;
}

}  // namespace

// Mirrors the input decoding of dot_product_attention_v2,
// onnx_multi_head_attention, and the FlashAttentionHelper ops flash_attention,
// grouped_query_attention and sliding_window_attention, over the slot's own
// operands (input i is source i; output k is source slot.inputs.size() + k).
AttentionContract describeAttentionContract(const SlotDescriptor& slot) {
  AttentionContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };
  const int n = static_cast<int>(slot.inputs.size());
  // Input i is source i (see operandOfSource).
  auto src = [](int i) { return i; };
  auto resolveShape = [&](int s) -> std::vector<LongType> {
    const SlotOperand* operand = operandOfSource(slot, s);
    return operand ? operand->shape : std::vector<LongType>();
  };
  auto resolveDtype = [&](int s) -> DataType {
    const SlotOperand* operand = operandOfSource(slot, s);
    return operand ? operandLiveType(*operand) : DataType::UNKNOWN;
  };
  // Absent (i >= n) and empty inputs both have length 0.
  auto lenOf = [&](int i) -> LongType { return inputLength(slot, i); };
  auto dimsOf = [&](int i) { return i >= 0 && i < n ? resolveShape(src(i)) : std::vector<LongType>(); };
  auto rankOf = [&](int i) { return static_cast<int>(dimsOf(i).size()); };
  auto dimsStr = [](const std::vector<LongType>& d) {
    std::string s = "[";
    for (size_t i = 0; i < d.size(); i++) s += (i ? "," : "") + std::to_string(d[i]);
    return s + "]";
  };

  // Five forward ops have a contract. Every other attention op (v1, the
  // multi-head op with its projections, alibi, and all *_bp backward ops) is
  // outside it.
  const KernelSpec* row = slotRow(slot);
  if (!row || !row->attentionArgs.present) return reject("no row-declared attention bindings");
  const auto& binding = row->attentionArgs;
  if (n > binding.maxInputs) return reject("attention input count exceeds its row bindings");
  if (n < 3 || slot.outputs.empty()) return reject("needs Q, K, V and an output");

  // DPA v2 inputs are (Q, V, K, ...); the others are (Q, K, V, ...).
  const int kIn = binding.keyInput;
  const int vIn = binding.valueInput;
  c.qSrc = src(binding.queryInput);
  c.kSrc = src(kIn);
  c.vSrc = src(vIn);
  c.outSlot = n;
  const bool emptyCurrentWithPast =
      binding.packedHeads && (lenOf(kIn) == 0 || lenOf(vIn) == 0) &&
      lenOf(binding.keyCacheInput) > 0 && rankOf(binding.keyCacheInput) > 0 &&
      lenOf(binding.valueCacheInput) > 0 && rankOf(binding.valueCacheInput) > 0;
  if (lenOf(binding.queryInput) == 0 || (!emptyCurrentWithPast && (lenOf(kIn) == 0 || lenOf(vIn) == 0)))
    return reject("Q, K or V is empty");
  const DataType qType = resolveDtype(c.qSrc);
  if (!isNativeFloatStorage(qType)) return reject("Q dtype " + DataTypeUtils::asString(qType) + " is not a float type");
  const auto qDims = dimsOf(binding.queryInput);
  auto kDims = dimsOf(kIn);
  auto vDims = dimsOf(vIn);
  LongType batch = 0, qHeads = 1, kvHeads = 1, seqQ = 0, seqK = 0, headDim = 0, valueDim = 0;
  LongType pastSeq = 0, curSeq = 0;
  double scale = 0.0;
  std::vector<int> operands;
  if (!emptyCurrentWithPast) {
    operands.push_back(c.kSrc);
    operands.push_back(c.vSrc);
  }

  // Bias, read through native's broadcast-safe logical [batch, head, query, key] mapping
  // (FlashAttentionHelper.cu gqaBiasStrides4D, the directBiasReadable rule of
  // FlashAttentionHelper.cpp's forward4D, which both packedHeads and DPA v2 reach): rank 4
  // [batch, heads, rows, cols], rank 3 [batch, rows, cols], rank 2 [rows, cols], rank 1 [cols],
  // the absent leading axes broadcast. Every axis is its full extent or 1, and a size-1 axis
  // (the key axis included) is read at stride 0. allowWider: native slices a wider bias to its
  // first cols columns. Native's ONNX [.., seqKV, seqQ] flip (forward4D) never meets an admitted
  // shape: without allowWider the rows/cols rules below exclude it, and the one allowWider caller
  // (DPA v2 input 8) is sliced to the key count by dot_product_attention_v2.cpp before forward4D.
  auto takeBias = [&](int i, LongType cols, bool allowWider) -> std::string {
    const auto b = dimsOf(i);
    const int r = static_cast<int>(b.size());
    const std::string what = "bias input " + std::to_string(i) + " " + dimsStr(b);
    if (r < 1 || r > 4) return what + " is not rank 1-4";
    if (!isNativeFloatStorage(resolveDtype(src(i)))) return what + " is not a float type";
    auto fits = [](LongType extent, LongType full) { return extent == 1 || extent == full; };
    const LongType columns = b[r - 1];
    const bool columnsFit = columns == 1 || (allowWider ? columns >= cols : columns == cols);
    const bool normalFits = columnsFit && (r < 2 || fits(b[r - 2], seqQ));
    const bool transposedFits = r >= 2 && seqQ != cols && b[r - 2] == cols && columns == seqQ;
    if (!normalFits && !transposedFits) {
      return what + " does not broadcast over [.., " + std::to_string(seqQ) + ", " + std::to_string(cols) + "]";
    }
    const bool indexable = r == 4 ? fits(b[0], batch) && fits(b[1], qHeads) : r == 3 ? fits(b[0], batch) : true;
    if (!indexable) {
      return what + " does not broadcast over batch " + std::to_string(batch) +
             (r == 4 ? " and " + std::to_string(qHeads) + " heads" : std::string());
    }
    c.hasBias = true;
    c.biasSrc = src(i);
    c.biasShape = b;
    return {};
  };

  // Rank 3 [B, S, D] is one head; rank 4 is BSHD [B, S, H, D] with K and V
  // [B, S, kvH, D] (V's own D free), query head h reading KV head h / (H / kvH).
  // channelFirst (dot_product_attention.cpp / multi_head_dot_product_attention.cpp): rank 3
  // [B, F, T]; rank 4 [B, H, F, T] (heads before features, no grouped-head support -- kvHeads
  // always equals qHeads). Both conventions require Q/K's own feature/head-dim axis equal and
  // K/V's own sequence axis equal; neither requires V's feature/head-dim axis to match K's, and
  // neither requires Q's sequence axis (seqQ, read but never compared here) to match K/V's.
  auto takeHeads = [&]() -> std::string {
    if (binding.projectionInput >= 0) {
      std::vector<std::vector<LongType>> shapes{qDims, kDims, vDims};
      for (int i = 0; i < 4; ++i) shapes.push_back(dimsOf(binding.projectionInput + i));
      const auto g = attentionProjectionGeometry(shapes);
      if (!g.reason.empty()) return g.reason;
      batch = g.batch; qHeads = kvHeads = g.heads; seqQ = g.seqQ; seqK = g.seqK;
      headDim = g.headDim; valueDim = g.valueDim;
      c.projected = true;
      c.qIsBSHD = c.kIsBSHD = false;
      // Wq/Wk/Wv/Wo's own plan sources (same src() convention as qSrc/kSrc/
      // vSrc above): a consumer that admits `projected` rows reads these
      // alongside the post-projection geometry attentionProjectionGeometry
      // already derived above, instead of only seeing the raw, not-yet-
      // head-split Q/K/V.
      c.wqSrc = src(binding.projectionInput);
      c.wkSrc = src(binding.projectionInput + 1);
      c.wvSrc = src(binding.projectionInput + 2);
      c.woSrc = src(binding.projectionInput + 3);
      // Raw (pre-projection) feature widths of Q/K/V (qDims/kDims/vDims[1],
      // already validated rank-3 [B, nIn, seq] by attentionProjectionGeometry
      // above) and the post-Wo output width g.outputDim (Wo's own [H*V, O]
      // second dim) -- the same values AttentionBpContract::rawNInQ/rawNInK/
      // rawNInV/outputDim already carry for the backward row, read once here
      // for a projected-forward consumer (dispatchAttentionFwdStages,
      // AttentionStageHooks.cpp).
      c.rawNInQ = static_cast<int>(qDims[1]);
      c.rawNInK = static_cast<int>(kDims[1]);
      c.rawNInV = static_cast<int>(vDims[1]);
      c.outputDim = static_cast<int>(g.outputDim);
      return {};
    }
    if (binding.channelFirst) {
      if (qDims.size() == 3) {
        if (kDims.size() != 3 || vDims.size() != 3) return "channel-first Q needs rank-3 K and V";
        batch = qDims[0];
        headDim = qDims[1];
        seqQ = qDims[2];
        if (kDims[0] != batch || kDims[1] != headDim) return "K " + dimsStr(kDims) + " does not match Q " + dimsStr(qDims);
        if (vDims[0] != batch || vDims[2] != kDims[2]) return "V " + dimsStr(vDims) + " does not match K " + dimsStr(kDims);
        seqK = kDims[2];
        valueDim = vDims[1];
      } else if (qDims.size() == 4) {
        batch = qDims[0];
        qHeads = qDims[1];
        headDim = qDims[2];
        seqQ = qDims[3];
        if (kDims.size() != 4 || kDims[0] != batch || kDims[1] != qHeads || kDims[2] != headDim) {
          return "K " + dimsStr(kDims) + " does not match Q " + dimsStr(qDims);
        }
        if (vDims.size() != 4 || vDims[0] != batch || vDims[1] != qHeads || vDims[3] != kDims[3]) {
          return "V " + dimsStr(vDims) + " does not match K " + dimsStr(kDims);
        }
        kvHeads = qHeads;  // no grouped-kv-head support in this layout
        seqK = kDims[3];
        valueDim = vDims[2];
      } else {
        return "Q rank " + std::to_string(qDims.size()) + " (attention takes rank 3 or 4)";
      }
      c.qIsBSHD = c.kIsBSHD = false;
      c.channelFirst = true;
      return {};
    }
    if (qDims.size() == 2) {
      if (kDims.size() != 2 || vDims.size() != 2 || kDims[0] != vDims[0] || kDims[1] != qDims[1])
        return "rank-2 K/V must match Q [S, D]";
      batch = 1;
      seqQ = qDims[0];
      seqK = kDims[0];
      headDim = qDims[1];
      valueDim = vDims[1];
      return {};
    } else if (qDims.size() == 3) {
      if (kDims.size() != 3 || vDims.size() != 3 || kDims[0] != vDims[0] || kDims[1] != vDims[1])
        return "rank-3 K/V must share batch and sequence axes";
      valueDim = vDims[2];
      batch = qDims[0];
      seqQ = qDims[1];
      headDim = qDims[2];
      if (kDims[0] != batch || kDims[2] != headDim) return "K/V " + dimsStr(kDims) + " do not match Q " + dimsStr(qDims);
    } else if (qDims.size() == 4) {
      batch = qDims[0];
      seqQ = qDims[1];
      qHeads = qDims[2];
      headDim = qDims[3];
      if (kDims.size() != 4 || vDims.size() != 4 || kDims[0] != vDims[0] ||
          kDims[1] != vDims[1] || kDims[2] != vDims[2])
        return "K/V must share batch, sequence and KV-head axes";
      valueDim = vDims[3];
      kvHeads = kDims[2];
      if (kDims[0] != batch || kDims[3] != headDim || kvHeads <= 0 || qHeads % kvHeads != 0) {
        return "K/V " + dimsStr(kDims) + " do not match Q " + dimsStr(qDims);
      }
    } else {
      return "Q rank " + std::to_string(qDims.size()) + " (attention takes rank 3 or 4)";
    }
    seqK = kDims[1];
    return {};
  };

  if (binding.cacheWrite) {
    // dot_product_attention_v2.cpp:385 "applyDropout = training && dropout > 0.0":
    // a nonzero T_ARG(1) (drop probability) is the identity unless B_ARG(1)
    // (training) is also true -- inference-mode dropout (training=false, the
    // row's own default) or p==0 never draws a keep mask, so it must not
    // decline admission on the probability alone.
    const bool trainingFlag = slot.bArgs.size() > 1 && slot.bArgs[1] != 0;
    if (trainingFlag && slot.tArgs.size() > 1 && slot.tArgs[1] != 0.0) return reject("dropout");
    // Quantised (INT8-stored: INT8 / FP8 / INT4) KV caches are the native op's own route for ANY window length W >= 1
    // (dot_product_attention_v2's in-place quantised write + fused quantised decode, multi-row with the in-window
    // causal mask): the compiled lanes carry no quantised-cache reader, so this admission declines the whole form
    // rather than lowering it to a float attention over INT8 bytes. It is a lane scope, not a single-token guard.
    if (lenOf(binding.keyScaleInput) > 0 || lenOf(binding.valueScaleInput) > 0) return reject("INT8 KV scale caches");
    const bool hasKeyCache = lenOf(binding.keyCacheInput) > 0 && rankOf(binding.keyCacheInput) >= 2;
    if (hasKeyCache && resolveDtype(src(binding.keyCacheInput)) == INT8) return reject("INT8 KV cache");
    if (slot.iArgs.size() > 1) {
      const LongType kvFmt = slot.iArgs[1];
      if (kvFmt < 0 || kvFmt > 3) return reject("unsupported KV quantization format");
      if (hasKeyCache && kvFmt != 0) return reject("non-zero KV quantization format");
    }
    if (slot.iArgs.size() > 2) {
      const LongType win = slot.iArgs[2];
      if (win < 0 || win > static_cast<LongType>(std::numeric_limits<int>::max()))
        return reject("unsupported sliding window size");
      c.window = static_cast<int>(win);
    }
    c.causal = !slot.bArgs.empty() && slot.bArgs[0] != 0;
    scale = !slot.tArgs.empty() ? slot.tArgs[0] : 1.0;

    // Native promotes a rank-3 K/V [B, S, kvH * D] beside a rank-4 Q.
    if (qDims.size() == 4) {
      if (kDims.size() == 3 && qDims[3] > 0 && kDims[2] % qDims[3] == 0)
        kDims = {kDims[0], kDims[1], kDims[2] / qDims[3], qDims[3]};
      if (vDims.size() == 3 && kDims.size() == 4 && kDims[2] > 0 && vDims[2] % kDims[2] == 0)
        vDims = {vDims[0], vDims[1], kDims[2], vDims[2] / kDims[2]};
    }
    const std::string why = takeHeads();
    if (!why.empty()) return reject(why);

    // Native ignores empty and rank-0 masks (dot_product_attention_v2.cpp:632-637,
    // FlashAttentionHelper::forwardMasked). Validate non-empty masks against native's exact broadcast rules.
    if (lenOf(binding.valueMaskInput) > 0 && rankOf(binding.valueMaskInput) > 0) {
      const auto vm = dimsOf(binding.valueMaskInput);
      const LongType vmSeqK =
          (lenOf(binding.keyCacheInput) > 0 && rankOf(binding.keyCacheInput) >= 2 &&
           lenOf(binding.valueCacheInput) > 0 && rankOf(binding.valueCacheInput) >= 2 &&
           lenOf(binding.positionInput) > 0)
              ? dimsOf(binding.keyCacheInput)[1]
              : seqK;
      if (vm.empty() || vm.size() > 4 || vm.back() != vmSeqK)
        return reject("value mask " + dimsStr(vm) + " must be rank 1-4 ending in key length " + std::to_string(vmSeqK));
      std::vector<LongType> vm4 = {1, 1, 1, vmSeqK};
      if (vm.size() == 4) vm4 = vm;
      else if (vm.size() == 3) vm4 = {vm[0], 1, vm[1], vm[2]};
      else if (vm.size() == 2) vm4 = {vm[0], 1, 1, vm[1]};
      const std::vector<LongType> target4 = {batch, qHeads, seqQ, vmSeqK};
      for (size_t ax = 0; ax < 4; ++ax) {
        if (vm4[ax] != 1 && vm4[ax] != target4[ax])
          return reject("value mask " + dimsStr(vm) + " does not broadcast over [B, H, Sq, Sk]");
      }
      c.valueMaskSrc = src(binding.valueMaskInput);
    }
    if (lenOf(binding.queryMaskInput) > 0 && rankOf(binding.queryMaskInput) > 0) {
      std::vector<LongType> qm = dimsOf(binding.queryMaskInput);
      while (qm.size() > 2 && qm.back() == 1) qm.pop_back();
      while (qm.size() > 2 && qm.front() == 1) qm.erase(qm.begin());
      if (qm.size() > 2) return reject("query mask " + dimsStr(dimsOf(binding.queryMaskInput)) + " is not [B, Sq] or [Sq]");
      const LongType qmB = qm.size() == 2 ? qm[0] : 1;
      const LongType qmS = qm.size() == 2 ? qm[1] : (qm.size() == 1 ? qm[0] : 1);
      if ((qmB != 1 && qmB != batch) || (qmS != 1 && qmS != seqQ))
        return reject("query mask " + dimsStr(dimsOf(binding.queryMaskInput)) + " does not broadcast over [B, Sq]");
      c.queryMaskSrc = src(binding.queryMaskInput);
    }

    // Inputs 5 and 6 are the key and value caches when both are present. With
    // a cache position (input 7) the op writes the current K/V into them and
    // attends over them; without one native ignores them.
    const bool caches = lenOf(binding.keyCacheInput) > 0 && rankOf(binding.keyCacheInput) >= 2 && lenOf(binding.valueCacheInput) > 0 && rankOf(binding.valueCacheInput) >= 2;
    if (caches && lenOf(binding.positionInput) > 0) {
      const auto kc = dimsOf(binding.keyCacheInput);
      const auto vc = dimsOf(binding.valueCacheInput);
      if (qDims.size() == 3) {
        if (kc.size() != 3 || vc.size() != 3 || kc[0] != batch || kc[2] != headDim ||
            vc[0] != batch || vc[1] != kc[1] || vc[2] != valueDim) {
          return reject("KV caches " + dimsStr(kc) + " / " + dimsStr(vc) + " are not [B, C, D]");
        }
      } else if (qDims.size() == 4) {
        if (kc.size() != 4 || vc.size() != 4 || kc[0] != batch || kc[2] != kvHeads || kc[3] != headDim ||
            vc[0] != batch || vc[1] != kc[1] || vc[2] != kvHeads || vc[3] != valueDim) {
          return reject("KV caches " + dimsStr(kc) + " / " + dimsStr(vc) + " are not [B, C, kvH, D]");
        }
      } else {
        return reject("KV-cache attention requires rank-3 or rank-4 Q");
      }
      // Every integer position native takes (kv_window.h: isIntegerScalarType, read as INT64 through
      // integerScalarAsLong); each compiled read WIDENs it into the INT64 index region (an INPUT_GATHER's
      // gatherWidening, the whole-tensor WIDEN), which the lane admits or declines.
      if (lenOf(binding.positionInput) != 1 || !isIntegerScalarType(resolveDtype(src(binding.positionInput))))
        return reject("cache position is not one integer element");
      if (seqK != seqQ) return reject("current K/V window differs from the query rows");
      // The cache form attends keys [0, min(P + seqQ, C)) for every query row (FlashAttentionHelper.cpp:172-175,
      // :264-267), and masks causally per row (key <= P + qi) on top of that when causal. Every attention emitter
      // (AttentionStageHooks.cpp::attentionCacheExclusion/Inclusion and VulkanFusedDecodeAttentionToSpirv) enforces
      // both the written-prefix cap and the per-row causal diagonal, while the host row kernel gates seqQ == 1 itself.
      c.gguf = true;
      c.keyCacheSrc = src(binding.keyCacheInput);
      c.valueCacheSrc = src(binding.valueCacheInput);
      c.cachePosSrc = src(binding.positionInput);
      c.cachePosRank = static_cast<int>(rankOf(binding.positionInput));
      seqK = kc[1];
      // The rows kvInPlaceWriteBSHD_ writes (kv_scatter.cpp:332-379): the query/current-K/V row
      // count, already required to equal seqQ above (the `seqK != seqQ` reject, before seqK is
      // reassigned to the cache's full length on the next line).
      curSeq = seqQ;
      operands.push_back(c.keyCacheSrc);
      operands.push_back(c.valueCacheSrc);
      // A rank-0/rank-1 candidate here is an absent optional bias (Java's
      // "no bias" placeholder), not a present one of the wrong rank: guard
      // on rank the same way the non-cache bias-at-input-8 branch below
      // already does, instead of handing takeBias a shape it can only
      // reject with "is not rank 2-4".
      if (lenOf(binding.biasInput) > 0 && rankOf(binding.biasInput) >= 2) {
        const std::string biasWhy = takeBias(binding.biasInput, seqK, false);
        if (!biasWhy.empty()) return reject(biasWhy);
      }
    } else {
      // Input 5 is a bias when input 6 is absent and it is [.., tq, tv] (broadcast-safe or wider) or ONNX [.., tv, tq].
      if (!(lenOf(binding.valueCacheInput) > 0 && rankOf(binding.valueCacheInput) >= 2) && lenOf(binding.keyCacheInput) > 0 && rankOf(binding.keyCacheInput) >= 2) {
        const auto b = dimsOf(binding.keyCacheInput);
        const LongType rows = b[b.size() - 2], cols = b.back();
        const bool normalFits = (rows == seqQ || rows == 1) && (cols == seqK || cols == 1 || cols > seqK);
        const bool transposedFits = seqQ != seqK && rows == seqK && cols == seqQ;
        if (normalFits || transposedFits) {
          const std::string biasWhy = takeBias(binding.keyCacheInput, seqK, normalFits);
          if (!biasWhy.empty()) return reject(biasWhy);
        }
      }
      // Otherwise input 8, sliced to the key count when wider (or ONNX [.., tv, tq]). Native ignores a narrower one.
      if (!c.hasBias && lenOf(binding.biasInput) > 0 && rankOf(binding.biasInput) >= 2) {
        const auto b8 = dimsOf(binding.biasInput);
        if (b8.back() >= seqK || (seqQ != seqK && b8[b8.size() - 2] == seqK && b8.back() == seqQ)) {
          const std::string biasWhy = takeBias(binding.biasInput, seqK, true);
          if (!biasWhy.empty()) return reject(biasWhy);
        }
      }
    }
  } else if (binding.packedHeads) {
    if (slot.iArgs.size() < 2 || slot.iArgs[0] <= 0) return reject("head count or causal arg missing");
    // Optional cached RoPE inputs (slots 7/8: rope_cos, rope_sin) route directly to native
    // onnx_multi_head_attention -> FlashAttentionHelper (in-register decode RoPE / cached fallback).
    if (lenOf(7) > 0 && rankOf(7) > 0) {
      return reject("fused RoPE inputs route to native FlashAttentionHelper");
    }
    const bool inPlace = lenOf(binding.positionInput) > 0;
    const bool pastK = lenOf(binding.keyCacheInput) > 0 && rankOf(binding.keyCacheInput) > 0;
    const bool pastV = lenOf(binding.valueCacheInput) > 0 && rankOf(binding.valueCacheInput) > 0;
    if (pastK != pastV) return reject("only one of past K/V is set");
    if (emptyCurrentWithPast) {
      if (qDims.size() != 3) {
        return reject("Q " + dimsStr(qDims) + " is not rank 3");
      }
      batch = qDims[0];
      seqQ = qDims[1];
      qHeads = slot.iArgs[0];
      headDim = qDims[2] / qHeads;
      if (headDim <= 0) return reject("query head dimension is not positive");
      if (qDims[2] % qHeads != 0) return reject("hidden sizes do not split into heads");
      const auto pk = dimsOf(binding.keyCacheInput);
      const auto pv = dimsOf(binding.valueCacheInput);
      if (pk.size() != 4 || pv.size() != 4 || pk[0] != batch || pv[0] != batch || pk[1] != pv[1] ||
          pk[2] != pv[2] || pk[3] != headDim) {
        return reject("past K/V " + dimsStr(pk) + " / " + dimsStr(pv) + " are not [B, kvH, S, D]");
      }
      kvHeads = pk[1];
      valueDim = pv[3];
      if (kvHeads <= 0 || valueDim <= 0 || qHeads % kvHeads != 0) {
        return reject(std::to_string(qHeads) + " query heads do not group over " + std::to_string(kvHeads) +
                      " KV heads");
      }
      curSeq = 0;
    } else {
      if (qDims.size() != 3 || kDims.size() != 3 || vDims.size() != 3 || kDims[0] != qDims[0] ||
          vDims[0] != qDims[0] || vDims[1] != kDims[1]) {
        return reject("Q " + dimsStr(qDims) + " / K " + dimsStr(kDims) + " / V " + dimsStr(vDims) +
                      " are not rank 3 with common batch and KV sequence axes");
      }
      batch = qDims[0];
      seqQ = qDims[1];
      qHeads = slot.iArgs[0];
      headDim = qDims[2] / qHeads;
      if (headDim <= 0) return reject("query head dimension is not positive");
      if (qDims[2] % qHeads != 0 || kDims[2] % headDim != 0) return reject("hidden sizes do not split into heads");
      kvHeads = kDims[2] / headDim;
      if (kvHeads <= 0 || qHeads % kvHeads != 0 || vDims[2] % kvHeads != 0) {
        return reject(std::to_string(qHeads) + " query heads do not group over " + std::to_string(kvHeads) +
                      " KV heads");
      }
      valueDim = vDims[2] / kvHeads;
      curSeq = kDims[1];
    }
    c.causal = slot.iArgs[1] != 0;
    scale = !slot.tArgs.empty() ? slot.tArgs[0] : 0.0;
    // Past K/V [B, kvH, pastSeq, D] (BHSD) precede the current keys. Native
    // (onnx_multi_head_attention.cpp) treats an empty or rank-0 input as absent
    // and any rank >= 1 past as present, one element ([1,1,1,1]) included.
    // An active in-place KV cache (the position input): the past K/V are its BHSD caches, written at row P, not a split past buffer.
    if (pastK) {
      const auto pk = dimsOf(binding.keyCacheInput);
      const auto pv = dimsOf(binding.valueCacheInput);
      if (pk.size() != 4 || pv.size() != 4 || pk[0] != batch || pk[1] != kvHeads || pk[3] != headDim ||
          pv[0] != batch || pv[1] != kvHeads || pv[2] != pk[2] || pv[3] != valueDim) {
        return reject("past K/V " + dimsStr(pk) + " / " + dimsStr(pv) + " are not [B, kvH, S, D]");
      }
      if (inPlace) {
        // onnx_multi_head_attention's in-place KV cache (onnx_multi_head_attention.cpp:306-353): the current K/V rows
        // [B, S, kvH * D] (or an empty 0-row window) are written into the BHSD caches at row P (input 6) and attention
        // runs over the caches with seqK = C.
        if (curSeq != seqQ && curSeq != 0) {
          return reject("in-place KV cache writes " + std::to_string(curSeq) + " rows for " + std::to_string(seqQ) +
                        " query rows");
        }
        // The position is one integer element, the same rule dot_product_attention_v2 applies to its cache position.
        if (lenOf(binding.positionInput) != 1 || !isIntegerScalarType(resolveDtype(src(binding.positionInput))))
          return reject("cache position is not one integer element");
        c.gguf = true;
        c.cacheBhsd = true;
        c.kIsBSHD = false;
        c.keyCacheSrc = src(binding.keyCacheInput);
        c.valueCacheSrc = src(binding.valueCacheInput);
        c.cachePosSrc = src(binding.positionInput);
        c.cachePosRank = static_cast<int>(rankOf(binding.positionInput));
        seqK = pk[2];
        operands.push_back(c.keyCacheSrc);
        operands.push_back(c.valueCacheSrc);
      } else if (curSeq == 0) {
        // Concat mode with empty current K/V and non-empty past: attend directly over BHSD pastK/pastV
        // without touching the empty current K/V operands, and copy pastK/pastV to present_key/present_value.
        c.dualBuffer = false;
        c.cacheBhsd = true;
        c.kIsBSHD = false;
        c.kSrc = src(binding.keyCacheInput);
        c.vSrc = src(binding.valueCacheInput);
        c.pastKSrc = src(binding.keyCacheInput);
        c.pastVSrc = src(binding.valueCacheInput);
        pastSeq = pk[2];
        operands.push_back(c.pastKSrc);
        operands.push_back(c.pastVSrc);
        seqK = pastSeq;
      } else {
        c.dualBuffer = true;
        c.kIsBSHD = false;
        c.pastKSrc = src(binding.keyCacheInput);
        c.pastVSrc = src(binding.valueCacheInput);
        pastSeq = pk[2];
        operands.push_back(c.pastKSrc);
        operands.push_back(c.pastVSrc);
        seqK = pastSeq + curSeq;
      }
    } else {
      // Native (onnx_multi_head_attention.cpp:219) sets useInPlaceKv only when cachePosInput AND pastKey AND pastValue
      // are all present; without past K/V caches, cachePosInput is ignored and normal self-attention runs.
      seqK = pastSeq + curSeq;
    }
    // The same absent rule for the bias: native broadcasts a rank >= 1 one-element
    // bias to every logit, so it is present here too; forward4D (FlashAttentionHelper.cpp:4370)
    // slices a wider bias to its leading seqKV columns, matching AttentionStageHooks's biasSliceShape.
    if (lenOf(binding.biasInput) > 0 && rankOf(binding.biasInput) > 0) {
      const std::string why = takeBias(binding.biasInput, seqK, true);
      if (!why.empty()) return reject(why);
    }
  } else {
    // FlashAttentionHelper::forward over (Q, K, V) alone: tArg 0 is the scale
    // (absent or <= 0: 1 / sqrt(D)) and the head counts are the shapes'. flash
    // and GQA mask causally unless bArg 0 is false; sliding_window_attention
    // always does, within the iArg 0 window (default 4096).
    if (qDims.size() != kDims.size()) return reject("Q, K and V ranks differ");
    const std::string why = takeHeads();
    if (!why.empty()) return reject(why);
    scale = !slot.tArgs.empty() ? slot.tArgs[0] : 0.0;
    if (binding.channelFirst) {
      scale = !slot.iArgs.empty() && slot.iArgs[0] != 0
          ? 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(headDim)) : 1.0;
      c.causal = false;
      // dot_product_attention.cpp:86-111: a non-empty mask is reshaped to [mB, (1,) mS, 1] and its
      // complement broadcast-subtracted from the [B, (H,) keys, queries] weights, so it is rank 2
      // and broadcasts over [batch, keys]; native fails on anything else. An empty mask is ignored.
      if (binding.valueMaskInput >= 0 && lenOf(binding.valueMaskInput) > 0) {
        const auto m = dimsOf(binding.valueMaskInput);
        if (m.size() != 2) return reject("mask " + dimsStr(m) + " is not dot_product_attention's [batch, keys]");
        if ((m[0] != 1 && m[0] != batch) || (m[1] != 1 && m[1] != seqK))
          return reject("mask " + dimsStr(m) + " does not broadcast over [" + std::to_string(batch) + ", " +
                        std::to_string(seqK) + "]");
        c.keyMaskSrc = src(binding.valueMaskInput);
      }
    } else if (binding.windowIArg >= 0) {
      c.causal = true;
      const LongType window = attentionWindowArgument(slot, binding.windowIArg);
      if (window <= 0 || window > std::numeric_limits<int>::max()) {
        return reject("window " + std::to_string(window) + " is not a positive int");
      }
      c.window = static_cast<int>(window);
    } else if (binding.causalBArg >= 0) {
      c.causal = static_cast<size_t>(binding.causalBArg) < slot.bArgs.size()
                     ? slot.bArgs[static_cast<size_t>(binding.causalBArg)] != 0
                     : binding.causalDefault;
    } else {
      c.causal = binding.causalDefault;
    }
  }

  // The contract's dimensions are int.
  for (LongType d : {batch, qHeads, kvHeads, seqQ, seqK, headDim, valueDim, pastSeq, curSeq}) {
    if (d < 0 || d > std::numeric_limits<int>::max()) return reject("a dimension exceeds int");
  }
  // Output 0 must be one of the slot's operands with an output slot. A
  // descriptor built outside a plan (eager execution) carries kUnwiredOperand
  // on every operand it has: unwired is not unmaterialized. Only a plan's own
  // negative output index (no slot for it) is.
  if (slot.outputs.empty() || !outputMaterialized(slot.outputs[0])) return reject("output 0 is not materialized");
  const auto outDims = resolveShape(c.outSlot);
  const DataType outType = resolveDtype(c.outSlot);
  auto expectedOutput = qDims;
  const size_t valueAxis = binding.channelFirst ? qDims.size() - 2 : qDims.size() - 1;
  expectedOutput[valueAxis] = binding.packedHeads ? qHeads * valueDim : valueDim;
  if (c.projected) expectedOutput = {batch, dimsOf(binding.projectionInput + 3)[1], seqQ};
  if (outDims != expectedOutput || outType != qType) {
    return reject("output " + dimsStr(outDims) + " " + DataTypeUtils::asString(outType) + " differs from expected " +
                  dimsStr(expectedOutput) + " " + DataTypeUtils::asString(qType));
  }
  for (int s : operands) {
    const DataType opType = resolveDtype(s);
    if (opType != qType) {
      // dot_product_attention_v2 (binding.cacheWrite) auto-casts K/V (and float KV caches) to Q's
      // dtype (dot_product_attention_v2.cpp:615-622; kvInPlaceWriteBSHD casts incoming K/V to
      // cache dtype). Accept any native-float K/V/cache so mixed-float attention lowers natively.
      if (binding.cacheWrite && isNativeFloatStorage(opType)) continue;
      return reject("K/V/cache dtype " + DataTypeUtils::asString(opType) + " differs from Q");
    }
  }
  // Output 0 is the only output a lane writes. An aux output (outputs 1/2) is
  // demanded when it is materialized (id >= 0) and not elided by slot.optionalOutputs;
  // attentionAuxOutputsElided re-checks the runtime conditions the native slot
  // executor honors before it omits an aux buffer: a non-empty query/value mask,
  // or an active KV-cache write, still needs the aux buffers for softmax/dropout
  // bookkeeping even when the compiler marked them optional.
  // onnx_multi_head_attention's present_key/present_value (outputs 1/2) get the
  // mirrored Java-side elision (DynamicShapePlanCompiler.java, "DSP compile:
  // eliding N dead onnx_multi_head_attention present_key/present_value
  // outputs"). Unlike dot_product_attention_v2 there is no training/dropout/
  // flash gate and no in-place cache-write aliasing to recheck here: the op's
  // own native body already guards every present_key/value write behind
  // block.outputWidth() > 1 / > 2 (onnx_multi_head_attention.cpp:105-106,
  // 259-260,342,348,412,420), and present_key/value are always a freshly
  // concatenated buffer, never the same buffer as the past_key/past_value
  // inputs -- so pure liveness (already proved by the Java pass before
  // setting optionalOutputMask) is the whole safety condition. The shared
  // predicate (attentionAuxOutputsElided, AttentionContract.h) owns the
  // op-name list and the mask/cache rank thresholds, so
  // NativeDynamicShapePlan_slotexec.cpp's runtime recheck can never drift
  // from this admission-time one.
  const bool auxOutputsElided = attentionAuxOutputsElided(slot);
  // ONNX's present_key/present_value (output 1/2) are producible centrally
  // -- without declining the call -- for both packedHeads branches:
  // no-past-K/V (a pure copy of the current K/V rows the fold already
  // reads, onnx_multi_head_attention.cpp:349-368) and the past-K/V concat
  // branch (dualBuffer: past rows [0, pastSeq) copied verbatim from
  // pastKSrc/pastVSrc -- already BHSD, the op's own present-output layout
  // -- and current rows [pastSeq, seqK) copied the same way the no-past
  // case always has, onnx_multi_head_attention.cpp:262-311). Both are
  // written by AttentionStageHooks.h's emitAttentionAuxRows from dedicated
  // KernelStages (appendAttentionAuxStages) beside the primary row program.
  // DPA v2's attentionScores (output 1, dot_product_attention_v2.cpp:395)/
  // attentionLogits (output 2, :396) are producible the same way whenever this
  // row is v2 (binding.cacheWrite, mutually exclusive with onnxPresentKvProducible
  // below): AttentionStageHooks.h's emitAttentionScoresRows writes both from one
  // dedicated KernelStage beside the primary row program, on every lane that admits the primary
  // stage -- see AttentionContract.h's scoresSlot/logitsSlot doc comment for the native semantics
  // matched and the unrelated decline (gguf) that still applies on every lane.
  const bool onnxPresentKvProducible = binding.packedHeads;
  const bool v2ScoresLogitsProducible = binding.cacheWrite;
  // dot_product_attention / multi_head_dot_product_attention softmax weights (output 1,
  // outputWeights): the staged native-mirror program's own probabilities, written by its
  // ATTENTION_WEIGHTS part (AttentionBpTemplates.h).
  const bool dpaWeightsProducible = c.channelFirst || c.projected;
  for (int o = 1; o < static_cast<int>(slot.outputs.size()); o++) {
    if (!outputMaterialized(slot.outputs[static_cast<size_t>(o)])) continue;
    if (auxOutputsElided && static_cast<size_t>(o) < slot.optionalOutputs.size() &&
        slot.optionalOutputs[static_cast<size_t>(o)] != 0)
      continue;
    const int aux = n + o;
    if (dpaWeightsProducible && o == 1) {
      // DECLARE_SHAPE_FN(dot_product_attention): [B, (H,) keys, queries].
      // DECLARE_SHAPE_FN(multi_head_dot_product_attention): [B, H, keys, queries].
      std::vector<LongType> expectedWeights;
      if (c.projected) {
        expectedWeights = {batch, qHeads, seqK, seqQ};
      } else {
        expectedWeights = qDims;
        expectedWeights[qDims.size() - 2] = seqK;
      }
      if (resolveShape(aux) != expectedWeights || resolveDtype(aux) != qType)
        return reject("weights output " + dimsStr(resolveShape(aux)) + " " + DataTypeUtils::asString(resolveDtype(aux)) +
                      " differs from expected " + dimsStr(expectedWeights) + " " + DataTypeUtils::asString(qType));
      c.weightsSlot = aux;
      continue;
    }
    // An in-place (gguf) ONNX cache skips present K/V (native's skipPresentOutput): the cache is the K/V state.
    if (c.gguf && onnxPresentKvProducible && (o == 1 || o == 2)) continue;
    if (onnxPresentKvProducible && o == 1) { c.presentKeySlot = aux; continue; }
    if (onnxPresentKvProducible && o == 2) { c.presentValueSlot = aux; continue; }
    if (v2ScoresLogitsProducible && o == 1) { c.scoresSlot = aux; continue; }
    if (v2ScoresLogitsProducible && o == 2) { c.logitsSlot = aux; continue; }
    return reject("output " + std::to_string(o) + " is materialized; only output 0 is written");
  }

  c.buffers = operands;
  c.buffers.push_back(c.qSrc);
  c.buffers.push_back(c.outSlot);
  if (c.presentKeySlot >= 0) c.buffers.push_back(c.presentKeySlot);
  if (c.presentValueSlot >= 0) c.buffers.push_back(c.presentValueSlot);
  if (c.scoresSlot >= 0) c.buffers.push_back(c.scoresSlot);
  if (c.logitsSlot >= 0) c.buffers.push_back(c.logitsSlot);
  if (c.weightsSlot >= 0) c.buffers.push_back(c.weightsSlot);
  // The key mask keeps its own storage (native forms its complement in it), so it is never in
  // `operands`' Q-dtype parity check.
  if (c.keyMaskSrc >= 0) c.buffers.push_back(c.keyMaskSrc);
  if (c.queryMaskSrc >= 0) c.buffers.push_back(c.queryMaskSrc);
  if (c.valueMaskSrc >= 0) c.buffers.push_back(c.valueMaskSrc);
  if (c.hasBias) c.buffers.push_back(c.biasSrc);
  // cachePosSrc shares no dtype with Q (INT64 vs. a float type), so it is never pushed into
  // `operands` above (which the dtype-parity loop over `operands` checks against qType) -- only
  // into `buffers`, the same way biasSrc/wqSrc/wkSrc/wvSrc/woSrc already are, so a lane's
  // addressing/dispatch-operand resolution (dispatchInputOf) sees it.
  if (c.gguf) c.buffers.push_back(c.cachePosSrc);
  if (c.projected) {
    c.buffers.push_back(c.wqSrc);
    c.buffers.push_back(c.wkSrc);
    c.buffers.push_back(c.wvSrc);
    c.buffers.push_back(c.woSrc);
  }
  c.batch = static_cast<int>(batch);
  c.qHeads = static_cast<int>(qHeads);
  c.kvHeads = static_cast<int>(kvHeads);
  c.seqQ = static_cast<int>(seqQ);
  c.seqK = static_cast<int>(seqK);
  c.headDim = static_cast<int>(headDim);
  c.valueDim = static_cast<int>(valueDim);
  c.pastSeq = static_cast<int>(pastSeq);
  c.curSeq = static_cast<int>(curSeq);
  c.cacheMaxSeq = c.gguf ? c.seqK : 0;
  c.scale = scale > 0.0 ? scale : 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(headDim));
  return c;
}

// See AttentionContract.h for the full contract. Input lengths and ranks are
// read from the slot's own operands, so admission and the runtime recheck share
// this one implementation instead of each re-deriving the op-name list and the
// mask/cache rank thresholds.
bool attentionAuxOutputsElided(const SlotDescriptor& slot) {
  std::vector<LongType> lengths;
  std::vector<int> ranks;
  for (int i = 0; i < static_cast<int>(slot.inputs.size()); ++i) {
    lengths.push_back(inputLength(slot, i));
    ranks.push_back(inputRank(slot, i));
  }
  return attentionAuxOutputsElided(slotRow(slot), lengths, ranks);
}

bool attentionAuxOutputsElided(const KernelSpec* row, const std::vector<LongType>& inputLengths,
                               const std::vector<int>& inputRanks) {
  if (!row || !row->attentionArgs.present) return false;
  const auto& binding = row->attentionArgs;
  // onnx_multi_head_attention is the one declared packedHeads row with no mask
  // inputs and no cache write (AttentionArgSpec): its aux outputs (scores/
  // logits) are always elided. Every other row with no cache-write ABI keeps
  // its aux outputs live, decided below by the same cache/mask binding
  // dot_product_attention_v2 declares.
  if (binding.packedHeads) return true;
  if (!binding.cacheWrite) return false;
  const auto lenOf = [&](int i) -> LongType {
    return i >= 0 && static_cast<size_t>(i) < inputLengths.size() ? inputLengths[static_cast<size_t>(i)] : 0;
  };
  const auto rankOf = [&](int i) -> int {
    return i >= 0 && static_cast<size_t>(i) < inputRanks.size() ? inputRanks[static_cast<size_t>(i)] : 0;
  };
  // Native ignores empty and rank-0 masks (AttentionContract.cpp's own
  // cacheWrite-branch comment above): a non-empty query/value mask forces
  // the fallback path, which needs scores/logits for its softmax/dropout
  // bookkeeping. Active KV-cache inference with no masks/dropout runs the
  // fused flash helper (dot_product_attention_v2.cpp:635-641) and compiled
  // attention stages without needing dead scores/logits buffers.
  if ((lenOf(binding.queryMaskInput) > 0 && rankOf(binding.queryMaskInput) > 0) ||
      (lenOf(binding.valueMaskInput) > 0 && rankOf(binding.valueMaskInput) > 0)) {
    return false;
  }
  return true;
}

LongType attentionWindowArgument(const SlotDescriptor& slot, int windowIArg) {
  if (windowIArg < 0) return 0;
  return windowIArg < static_cast<int>(slot.iArgs.size()) ? slot.iArgs[static_cast<size_t>(windowIArg)] : 4096;
}

bool attentionNormalizeBeforePv(DataType storageType) {
  // See the declaration's doc in AttentionContract.h and FlashAttentionHelper.cu's
  // FlashNormalizeBeforePv<T> for the native CUDA expression of this identical rule: HALF is the
  // only storage dtype whose own maximum magnitude leaves enough headroom under the float32
  // accumulator's maximum to defer the softmax reciprocal; every other dtype must normalize the
  // running P@V accumulator online instead.
  return storageType != DataType::HALF;
}

// Central backward shape/argument ABI. No backend checks belong here: this
// describes native's workspace program, including optional inputs it ignores.
AttentionBpContract describeAttentionBpContract(AttentionBpKind kind, const SlotDescriptor& slot) {
  AttentionBpContract c;
  c.kind = kind;
  for (const SlotOperand& operand : slot.inputs) c.inputs.push_back(attentionBpArrayOf(operand));
  for (const SlotOperand& operand : slot.outputs) c.outputs.push_back(attentionBpArrayOf(operand));
  const auto& inputs = c.inputs;
  const auto& outputs = c.outputs;
  auto reject = [&](const std::string& why) { c.reason = why; return c; };
  auto length = [](const AttentionBpArray& array) -> LongType {
    if (array.empty) return 0;
    LongType n = 1;
    for (LongType d : array.shape) {
      if (d < 0 || (d != 0 && n > std::numeric_limits<LongType>::max() / d)) return -1;
      n *= d;
    }
    return n;
  };
  auto present = [&](int i) {
    return i >= 0 && i < static_cast<int>(inputs.size()) && length(inputs[static_cast<size_t>(i)]) > 0;
  };
  auto optional = [&](int i) { return present(i) ? i : -1; };
  const bool v2 = kind == AttentionBpKind::DOT_PRODUCT_V2;
  const bool multiHeadProjected = kind == AttentionBpKind::MULTI_HEAD_PROJECTED;
  c.legacy = kind == AttentionBpKind::DOT_PRODUCT || multiHeadProjected;
  if (v2) {
    c.kInput = 2; c.vInput = 1; c.gradInput = 6;
    c.kOutput = 2; c.vOutput = 1;
    if (inputs.size() < 7 || inputs.size() > 11 || outputs.size() < 3 || outputs.size() > 4)
      return reject("attention v2 backward needs 7-11 inputs and 3-4 outputs");
    c.logitsInput = optional(5); c.keepInput = optional(7);
    c.queryMaskInput = optional(8); c.valueMaskInput = optional(9); c.biasInput = optional(10);
    if (c.queryMaskInput >= 0 && inputs[8].shape.empty()) c.queryMaskInput = -1;
    if (c.valueMaskInput >= 0 && inputs[9].shape.empty()) c.valueMaskInput = -1;
    if (outputs.size() == 4 && length(outputs[3]) > 0) c.biasOutput = 3;
  } else if (multiHeadProjected) {
    // multi_head_dot_product_attention_bp (generic/nn/multi_head_dot_product_attention.cpp:177-301):
    // Q,K,V,Wq,Wk,Wv,Wo,dO; dO (input 7) is the gradient of the op's *final*, post-output-projection
    // output ([batch,outSize,timestepsQ]), not of V's own (pre-projection) attention output, so it is
    // exempt from the shared gc[3] == vc[3] check below. Outputs are dQ,dK,dV,dWq,dWk,dWv,dWo; only
    // dQ/dK/dV (0,1,2, this ABI's own qOutput/kOutput/vOutput defaults) are this contract's.
    if (slot.iArgs.empty()) return reject("multi-head attention backward needs its normalization argument");
    c.gradInput = 7;
    if ((inputs.size() != 8 && inputs.size() != 9) || outputs.size() != 7) {
      return reject("multi-head attention backward needs 8 or 9 inputs and 7 outputs");
    }
    c.valueMaskInput = optional(8);
    if (c.valueMaskInput >= 0 && inputs[static_cast<size_t>(c.valueMaskInput)].shape.size() != 2)
      return reject("multi-head attention backward mask must be [batch,keys]");
  } else {
    const size_t maximum = kind == AttentionBpKind::FLASH ? 6 : c.legacy ? 5 : 4;
    if (inputs.size() < 4 || inputs.size() > maximum || outputs.size() != 3)
      return reject("attention backward input/output count does not match its ABI");
    if (c.legacy) {
      if (slot.iArgs.empty()) return reject("legacy attention backward needs its normalization argument");
      c.valueMaskInput = optional(4);
      if (c.valueMaskInput >= 0 && inputs[static_cast<size_t>(c.valueMaskInput)].shape.size() != 2)
        return reject("legacy attention backward mask must be [batch,keys]");
    }
  }
  for (const auto& array : inputs) if (length(array) < 0) return reject("attention input has invalid/overflowing shape");
  for (const auto& array : outputs) if (length(array) < 0) return reject("attention output has invalid/overflowing shape");
  const auto& q = inputs[static_cast<size_t>(c.qInput)];
  const auto& k = inputs[static_cast<size_t>(c.kInput)];
  const auto& v = inputs[static_cast<size_t>(c.vInput)];
  const auto& go = inputs[static_cast<size_t>(c.gradInput)];
  const int rank = static_cast<int>(q.shape.size());
  if (rank < (v2 ? 2 : 3) || rank > 4) return reject("attention backward query rank is outside its native ABI");
  if (!isNativeFloatStorage(q.type) || !isNativeFloatStorage(k.type) || !isNativeFloatStorage(v.type) ||
      !isNativeFloatStorage(go.type))
    return reject("attention backward Q,K,V,dO must be real floating point");
  auto canonical = [&](const AttentionBpArray& array, LongType packedFeatures) -> std::vector<LongType> {
    const auto& s = array.shape;
    if (c.legacy) {
      if (s.size() == 3) return {s[0], 1, s[2], s[1]};
      if (s.size() == 4) return {s[0], s[1], s[3], s[2]};
    } else {
      if (rank == 2 && s.size() == 2) return {1, 1, s[0], s[1]};
      if (rank == 3 && s.size() == 3) return {s[0], 1, s[1], s[2]};
      if (rank == 4 && s.size() == 4) return {s[0], s[2], s[1], s[3]};
      if (v2 && rank == 4 && packedFeatures > 0 && s.size() == 3 && s[2] % packedFeatures == 0)
        return {s[0], s[2] / packedFeatures, s[1], packedFeatures};
    }
    return {};
  };
  const auto qc = canonical(q, 0), kc = canonical(k, rank == 4 ? q.shape[3] : 0);
  const LongType valueFeatures = rank == 4 && v.shape.size() == 3 && kc.size() == 4 && kc[1] > 0 &&
      v.shape[2] % kc[1] == 0 ? v.shape[2] / kc[1] : 0;
  const auto vc = canonical(v, valueFeatures), gc = canonical(go, 0);
  if (qc.size() != 4 || kc.size() != 4 || vc.size() != 4 || gc.size() != 4)
    return reject("attention backward operand ranks do not match the query layout");
  if (kc[0] != qc[0] || vc[0] != qc[0] || gc[0] != qc[0] || (!multiHeadProjected && kc[3] != qc[3]) || vc[1] != kc[1] ||
      vc[2] != kc[2] || gc[1] != qc[1] || gc[2] != qc[2] || (!multiHeadProjected && gc[3] != vc[3]) ||
      kc[1] <= 0 || qc[1] <= 0 || qc[1] % kc[1] != 0 || (c.legacy && qc[1] != kc[1]))
    return reject("attention backward batch/head/sequence/feature geometry mismatch");
  for (LongType dim : {qc[0], qc[1], qc[2], qc[3], kc[1], kc[2], vc[3]})
    if (dim > std::numeric_limits<int>::max()) return reject("attention geometry exceeds its contract index range");
  for (const auto& pair : {std::pair<int, int>{c.qInput, c.qOutput}, {c.kInput, c.kOutput}, {c.vInput, c.vOutput}}) {
    const auto& source = inputs[static_cast<size_t>(pair.first)];
    const auto& target = outputs[static_cast<size_t>(pair.second)];
    if (source.shape != target.shape || !isNativeFloatStorage(target.type)) return reject("attention gradient shape/type mismatch");
  }
  auto& a = c.attention;
  a.batch = static_cast<int>(qc[0]); a.qHeads = static_cast<int>(qc[1]); a.seqQ = static_cast<int>(qc[2]);
  a.headDim = static_cast<int>(qc[3]); a.kvHeads = static_cast<int>(kc[1]); a.seqK = static_cast<int>(kc[2]);
  a.qIsBSHD = a.kIsBSHD = !c.legacy;
  c.valueDim = static_cast<int>(vc[3]);
  a.valueDim = c.valueDim;
  if (multiHeadProjected) {
    std::vector<std::vector<LongType>> shapes;
    for (const auto& input : inputs) shapes.push_back(input.shape);
    const auto g = attentionProjectionGeometry(shapes);
    if (!g.reason.empty()) return reject(g.reason);
    if (go.shape != std::vector<LongType>{g.batch, g.outputDim, g.seqQ})
      return reject("projected attention dO must match the post-Wo output");
    for (int i = 3; i < 7; ++i)
      if (inputs[i].shape != outputs[i].shape || !isNativeFloatStorage(outputs[i].type) || inputs[i].type != v.type)
        return reject("projected attention weight-gradient shape/type mismatch");
    // `g` is the POST-projection geometry attentionProjectionGeometry validated
    // from Q/K/V together with Wq/Wk/Wv/Wo; write it back onto `a`/`c` here.
    // qc/kc/vc above (and the a.batch/qHeads/seqQ/headDim/kvHeads/seqK/valueDim
    // assignment before this `if`) were computed from canonical() of the RAW,
    // pre-projection Q/K/V, whose last axis is the raw feature width nIn, not
    // a real per-head dimension -- AttentionContract.h's own projected-fields
    // doc. normalizationDivisor below reads a.headDim after this block runs,
    // so it must already be the projected headDim (native's dot_product_attention_bp
    // divides by sqrt of the PROJECTED per-head width, the same D used to build
    // projectedQueries/Keys/Values), not nIn. a.qIsBSHD/kIsBSHD stay `!c.legacy`
    // (false) from above: the projected scratch this row's own PROJECT_Q/K/V
    // stages produce is channel-first [B,H,D,S] (D before S), the exact layout
    // the rest of this legacy pipeline already assumes for that flag.
    a.batch = static_cast<int>(g.batch);
    a.qHeads = a.kvHeads = static_cast<int>(g.heads);
    a.seqQ = static_cast<int>(g.seqQ);
    a.seqK = static_cast<int>(g.seqK);
    a.headDim = static_cast<int>(g.headDim);
    c.valueDim = a.valueDim = static_cast<int>(g.valueDim);
    c.wqInput = 3; c.wkInput = 4; c.wvInput = 5; c.woInput = 6;
    c.dWqOutput = 3; c.dWkOutput = 4; c.dWvOutput = 5; c.dWoOutput = 6;
    c.rawNInQ = static_cast<int>(q.shape[1]);
    c.rawNInK = static_cast<int>(k.shape[1]);
    c.rawNInV = static_cast<int>(v.shape[1]);
    c.outputDim = static_cast<int>(g.outputDim);
    a.projected = true;
  }
  c.storageType = c.legacy ? v.type : q.type;
  c.accumulatorType = floatAccumulatorOf(c.storageType, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32);
  // Legacy matmul's mixed-storage arithmetic is not the workspace assignment
  // performed by backward4D. Keep the two contracts distinct.
  if (c.legacy && (q.type != c.storageType || k.type != c.storageType || go.type != c.storageType))
    return reject("legacy mixed-storage matmul is not a query-workspace backward contract");
  if (c.legacy) {
    c.normalizationDivisor = slot.iArgs[0] != 0
        ? sd::math::sd_sqrt<double, double>(static_cast<double>(a.headDim)) : 1.0;
    c.scale = 1.0 / c.normalizationDivisor;
  } else {
    const double argument = !slot.tArgs.empty() ? slot.tArgs[0] : v2 ? 1.0 : 0.0;
    c.scale = argument > 0.0 ? argument
                             : 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(a.headDim));
    a.causal = !slot.bArgs.empty() ? slot.bArgs[0] != 0 : !v2;
  }
  // Backward4D keeps its resolved scale in double. In particular automatic
  // scale for DOUBLE must not round through float.
  a.scale = c.scale;
  if (v2) {
    const double drop = slot.tArgs.size() > 1 ? slot.tArgs[1] : 0.0;
    if (!(drop >= 0.0 && drop <= 1.0)) return reject("attention drop probability must be in [0,1]");
    const bool training = slot.bArgs.size() > 1 && slot.bArgs[1] != 0;
    c.dropout = training ? drop : 0.0;
    c.keepScale = c.dropout < 1.0 ? 1.0 / (1.0 - c.dropout) : 0.0;
  }
  const LongType scoreDims[] = {qc[0], qc[1], qc[2], kc[2]};
  LongType scoreCount = 1;
  for (LongType d : scoreDims) {
    if (d != 0 && scoreCount > std::numeric_limits<LongType>::max() / d)
      return reject("attention score workspace exceeds LongType range");
    scoreCount *= d;
  }
  // GQA materializes separate per-query-head gradients before reduction.
  // Check those larger shapes as well as the caller's smaller KV tensors.
  for (LongType width : {qc[3], vc[3]}) {
    LongType count = 1;
    for (LongType d : {qc[0], qc[1], kc[2], width}) {
      if (d != 0 && count > std::numeric_limits<LongType>::max() / d)
        return reject("attention expanded head workspace exceeds LongType range");
      count *= d;
    }
  }
  if (c.logitsInput >= 0 && length(inputs[static_cast<size_t>(c.logitsInput)]) != scoreCount)
    return reject("attention forward logits length does not match [B,H,Sq,Sk]");
  if (c.dropout > 0.0 && (c.keepInput < 0 || length(inputs[static_cast<size_t>(c.keepInput)]) != scoreCount))
    return reject("attention training dropout needs the forward keep mask");
  auto mask = [&](int input, LongType steps, std::vector<LongType>& normalized) {
    if (input < 0) return true;
    auto s = inputs[static_cast<size_t>(input)].shape;
    while (s.size() > 2 && s.back() == 1) s.pop_back();
    while (s.size() > 2 && s.front() == 1) s.erase(s.begin());
    if (s.size() > 2) return false;
    normalized = {1, 1};
    if (s.size() == 2) normalized = s;
    else if (s.size() == 1) normalized[1] = s[0];
    return (normalized[0] == 1 || normalized[0] == qc[0]) && (normalized[1] == 1 || normalized[1] == steps);
  };
  if (!mask(c.queryMaskInput, qc[2], c.queryMaskShape2) || !mask(c.valueMaskInput, kc[2], c.valueMaskShape2))
    return reject("attention mask does not broadcast to [B,S]");
  if (c.biasOutput >= 0 && c.biasInput < 0) return reject("attention bias gradient needs its forward bias");
  if (c.biasOutput >= 0 && !isNativeFloatStorage(outputs[static_cast<size_t>(c.biasOutput)].type))
    return reject("attention bias gradient must be real floating point");
  if (c.biasInput >= 0) {
    auto s = inputs[static_cast<size_t>(c.biasInput)].shape;
    if (s.size() > 4) return reject("attention bias rank exceeds four");
    const size_t n = s.size();
    if (n >= 2 && s[n - 2] == kc[2] && s[n - 1] == qc[2] && qc[2] != kc[2]) {
      std::swap(s[n - 2], s[n - 1]);
      c.biasFlipped = true;
    }
    c.biasShape4 = {1, 1, 1, 1};
    if (n == 4) c.biasShape4 = s;
    else if (n == 3) c.biasShape4 = {s[0], 1, s[1], s[2]};
    else if (n == 2) c.biasShape4 = {1, 1, s[0], s[1]};
    else if (n == 1) c.biasShape4[3] = s[0];
    for (size_t d = 0; d < 4; ++d) {
      const LongType extent = c.biasShape4[d];
      if (extent != 1 && (d == 3 ? extent < kc[2] : extent != scoreDims[d]))
        return reject("attention bias does not broadcast to [B,H,Sq,Sk]");
    }
    a.hasBias = true;
    a.biasShape = inputs[static_cast<size_t>(c.biasInput)].shape;
    if (c.biasOutput >= 0 && outputs[static_cast<size_t>(c.biasOutput)].shape != a.biasShape)
      return reject("attention bias gradient must have the forward bias shape");
  }
  return c;
}

}  // namespace kernelspec
}  // namespace sd
