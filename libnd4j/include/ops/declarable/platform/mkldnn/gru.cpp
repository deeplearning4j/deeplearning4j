/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// OneDNN implementation of GRU (Gated Recurrent Unit) operations
//

#include <array/NDArrayFactory.h>
#include <graph/dispatch/DelegationBackend.h>
#include <graph/kernelspec/DenseRecurrenceRegionMapping.h>
#include <graph/kernelspec/OneDnnNumerics.h>
#include <graph/kernelspec/RecurrentLayerContract.h>
#include <helpers/MKLDNNStream.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/platform_boilerplate.h>

#include "mkldnnUtils.h"
#include "onednnDenseRecurrencePrimitives.h"

using namespace dnnl;

namespace sd {
namespace ops {
namespace platforms {

using kernelspec::ResolvedProgramCall;
using kernelspec::VendorPrimitive;

//////////////////////////////////////////////////////////////////////
// gruCell (ADR-0159): the hand PLATFORM_IMPL/CHECK(gruCell, ENGINE_ONEDNN) pair is RETIRED, and
// gruCell runs natively.
// - The op publishes r, u and c as well as h (generic/nn/recurrent/gruCell.cpp). No vendor RNN primitive
//   exposes per-gate activations: oneDNN keeps them in an implementation-defined workspace (forward_training
//   only), cuDNN in an opaque reserve space. So the DENSE_RECURRENCE/1 region, whose GRU output is h alone,
//   cannot serve the cell, even as a one-step sequence.
// - The deleted helper rebuilt the cell from matmuls whose sum and eltwise_logistic / eltwise_tanh post-ops
//   are outside the trust domain the derived rows enforce. oneDNN has no admitted sigmoid row, because its
//   logistic numerics differ from native's.

//////////////////////////////////////////////////////////////////////
// Full gru layer (CUSTOM_OP_IMPL(gru,...), generic/nn/recurrent/gru.cpp) --
// the full-sequence op (x [time, bS, nIn]), distinct from the single-step
// gruCell above. Its flags and operand roles come from the central
// kernelspec::GruContract. Mapping it onto OneDNN's GRU primitives needs two
// corrections:
//   - native's weight/bias gate order is [reset, update, cell]
//     (ops/declarable/helpers/impl/gru.cpp's own gruCell helper comment:
//     "3*nOut means following sequence: reset, update, cell"), but OneDNN's
//     ldigo layout documents (dnnl_types.h) "For GRU cells, the gates order
//     is update, reset and output gate" for EVERY GRU cell kind -- the
//     reset/update column blocks must swap; candidate stays third. Weights
//     (ldigo) only ever carry 3 gates; only the bias layout differs between
//     the two cell kinds below.
//   - linearBeforeReset (the gru contract's decode of native's bArg 0)
//     selects which OneDNN primitive matches native's two cell-gate
//     formulas (recurrent/gru.cpp's own banner):
//       true (native's own default when no bArg is given):
//         zc = x*Wxc + bc + r*(hI*Whc + bRc) is exactly dnnl_lbr_gru's
//         documented formula c_t = tanh(W_c*x_t + b_cx + r_t*(U_c*h_{t-1}
//         + b_ch)), bias order [b_u, b_r, b_cx, b_ch] with b_ch = bRc
//         (zero-filled when bRc is absent).
//       false: zc = x*Wxc + bc + (r*hI)*Whc + bRc adds bRc at the same
//         point as bc (not inside the r-gated term), so it folds losslessly
//         into a single combined 3rd bias block (bc + bRc) for
//         dnnl_vanilla_gru -- no separate bias slot needed, and no
//         precision loss versus computing it unfolded.
// Both corrections are declared as a kernelspec::DenseRecurrenceGateLayout
// (vendor gate order {update, reset, candidate} = native {1, 0, 2}, ldigo
// column blocks, CANDIDATE_HIDDEN_BLOCK or FOLDED bias) and applied by the
// shared kernelspec::packDenseRecurrence* helpers.
static kernelspec::DenseRecurrenceGateLayout oneDnnGruGateLayout(bool linearBeforeReset) {
  return kernelspec::DenseRecurrenceGateLayout{{1, 0, 2},
                                               kernelspec::DenseRecurrenceMatrixOrientation::GATE_COLUMNS,
                                               linearBeforeReset
                                                   ? kernelspec::DenseRecurrenceBiasLayout::CANDIDATE_HIDDEN_BLOCK
                                                   : kernelspec::DenseRecurrenceBiasLayout::FOLDED};
}

static bool oneDnnGruIsDenseC_(NDArray* arr) {
  if (arr == nullptr) return false;
  const LongType* si = arr->shapeInfo();
  if (shape::order(si) != 'c' || !shape::strideDescendingCAscendingF(const_cast<LongType*>(si))) return false;
  const int r = shape::rank(si);
  const LongType* shp = shape::shapeOf(si);
  const LongType* str = shape::stride(si);
  LongType expected = 1;
  for (int d = r - 1; d >= 0; --d) {
    if (shp[d] > 1 && str[d] != expected) return false;
    expected *= shp[d];
  }
  return true;
}

static void gruLayerMKLDNN(NDArray* x, NDArray* hI, NDArray* Wx, NDArray* Wh, NDArray* b, NDArray* bRc,
                           NDArray* h, bool linearBeforeReset, LongType seqLen, LongType batchSize,
                           LongType inputSize, LongType hiddenSize) {
  // x:   [seqLen, batchSize, inputSize]
  // hI:  [batchSize, hiddenSize]
  // Wx:  [inputSize, 3*hiddenSize]   (native gate order: reset, update, cell)
  // Wh:  [hiddenSize, 3*hiddenSize]  (native gate order: reset, update, cell)
  // b:   [3*hiddenSize]              (native gate order: reset, update, cell)
  // bRc: [hiddenSize] or nullptr     (recurrent-only candidate bias)
  // h:   [seqLen, batchSize, hiddenSize] -- the op's only output

  const int numDirections = 1;
  const int numLayers = 1;
  const int numWeightGates = 3;  // weights are always 3-gated; only the bias differs for LBR.
  const kernelspec::DenseRecurrenceGateLayout gateLayout = oneDnnGruGateLayout(linearBeforeReset);
  const int numBiasGates = gateLayout.biasBlocks();  // 4 for lbr_gru, 3 for vanilla gru

  // oneDNN tnc/ldnc format tags address dense C-order buffers; materialize any permuted/strided/F-order views
  // (e.g. ONNX layout=1 batch-major permute views) before binding raw pointers.
  NDArray* xOwned = oneDnnGruIsDenseC_(x) ? nullptr : x->dup('c');
  NDArray* hIOwned = oneDnnGruIsDenseC_(hI) ? nullptr : hI->dup('c');
  const bool hAliased = (h->dataBuffer() == x->dataBuffer() || h->dataBuffer() == hI->dataBuffer());
  std::vector<LongType> hShape = {seqLen, batchSize, hiddenSize};
  NDArray* hOwned = (oneDnnGruIsDenseC_(h) && !hAliased)
                        ? nullptr
                        : new NDArray('c', hShape, h->dataType(), h->getContext());
  NDArray* xDense = xOwned != nullptr ? xOwned : x;
  NDArray* hIDense = hIOwned != nullptr ? hIOwned : hI;
  NDArray* hDense = hOwned != nullptr ? hOwned : h;

  NDArray* wxPermuted = kernelspec::packDenseRecurrenceWeights(Wx, gateLayout);
  NDArray* whPermuted = kernelspec::packDenseRecurrenceWeights(Wh, gateLayout);
  NDArray* biasPermuted = kernelspec::packDenseRecurrenceBias(
      b, bRc, Wx, kernelspec::denseRecurrenceNativeGates(kernelspec::DenseRecurrenceOpKind::GRU, false), gateLayout);

  // dst_iter is a real buffer this helper discards, not a zero/default
  // descriptor: this op has no last-state output to forward it to, and
  // there is no in-repo precedent yet for OneDNN's "zero memory descriptor
  // means skip me" RNN convention to copy with confidence. A real scratch
  // buffer is strictly safer than an unverified optional-descriptor path.
  NDArray* dstIterScratch = NDArrayFactory::create<float>('c', {batchSize, hiddenSize}, b->getContext());

  dnnl::memory::dims srcLayerDims = {seqLen, batchSize, inputSize};
  dnnl::memory::dims srcIterDims = {numLayers, numDirections, batchSize, hiddenSize};
  dnnl::memory::dims weightLayerDims = {numLayers, numDirections, inputSize, numWeightGates, hiddenSize};
  dnnl::memory::dims weightIterDims = {numLayers, numDirections, hiddenSize, numWeightGates, hiddenSize};
  dnnl::memory::dims biasDims = {numLayers, numDirections, numBiasGates, hiddenSize};
  dnnl::memory::dims dstLayerDims = {seqLen, batchSize, hiddenSize};
  dnnl::memory::dims dstIterDims = {numLayers, numDirections, batchSize, hiddenSize};

  auto srcLayerMd = dnnl::memory::desc(srcLayerDims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::tnc);
  auto srcIterMd = dnnl::memory::desc(srcIterDims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::ldnc);
  auto weightLayerMd =
      dnnl::memory::desc(weightLayerDims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::ldigo);
  auto weightIterMd =
      dnnl::memory::desc(weightIterDims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::ldigo);
  auto biasMd = dnnl::memory::desc(biasDims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::ldgo);
  auto dstLayerMd = dnnl::memory::desc(dstLayerDims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::tnc);
  auto dstIterMd = dnnl::memory::desc(dstIterDims, dnnl::memory::data_type::f32, dnnl::memory::format_tag::ldnc);

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  // One stream per thread per engine, owned centrally (ADR-0155 Section 5).
  dnnl::stream& stream = onednnUtils::threadStream();

  std::unordered_map<int, dnnl::memory> args;
  dnnl::memory srcLayerMem(srcLayerMd, engine, xDense->buffer());
  args[DNNL_ARG_SRC_LAYER] = srcLayerMem;
  dnnl::memory srcIterMem(srcIterMd, engine, hIDense->buffer());
  args[DNNL_ARG_SRC_ITER] = srcIterMem;
  dnnl::memory weightLayerMem(weightLayerMd, engine, wxPermuted->buffer());
  args[DNNL_ARG_WEIGHTS_LAYER] = weightLayerMem;
  dnnl::memory weightIterMem(weightIterMd, engine, whPermuted->buffer());
  args[DNNL_ARG_WEIGHTS_ITER] = weightIterMem;
  dnnl::memory biasMem(biasMd, engine, biasPermuted->buffer());
  args[DNNL_ARG_BIAS] = biasMem;
  dnnl::memory dstLayerMem(dstLayerMd, engine, hDense->buffer());
  args[DNNL_ARG_DST_LAYER] = dstLayerMem;
  dnnl::memory dstIterMem(dstIterMd, engine, dstIterScratch->buffer());
  args[DNNL_ARG_DST_ITER] = dstIterMem;

  if (linearBeforeReset) {
    dnnl::lbr_gru_forward::primitive_desc gruPrimDesc(engine, dnnl::prop_kind::forward_inference,
                                                       dnnl::rnn_direction::unidirectional_left2right, srcLayerMd,
                                                       srcIterMd, weightLayerMd, weightIterMd, biasMd, dstLayerMd,
                                                       dstIterMd, kernelspec::oneDnnStrictAttr());
    dnnl::lbr_gru_forward(gruPrimDesc).execute(stream, args);
  } else {
    dnnl::gru_forward::primitive_desc gruPrimDesc(engine, dnnl::prop_kind::forward_inference,
                                                   dnnl::rnn_direction::unidirectional_left2right, srcLayerMd,
                                                   srcIterMd, weightLayerMd, weightIterMd, biasMd, dstLayerMd,
                                                   dstIterMd, kernelspec::oneDnnStrictAttr());
    dnnl::gru_forward(gruPrimDesc).execute(stream, args);
  }

  stream.wait();

  if (hOwned != nullptr) {
    h->assign(hOwned);
    delete hOwned;
  }
  delete xOwned;
  delete hIOwned;
  delete wxPermuted;
  delete whPermuted;
  delete biasPermuted;
  delete dstIterScratch;
}

// ADR-0159 item E: derived delegation, the same conversion lstmLayer.cpp
// got. gruLayerMKLDNN above is the vendor-call body; its gate packing is the shared
// kernelspec::packDenseRecurrence* helpers. gruCell is a DIFFERENT op (single-timestep cell) with
// no DENSE_RECURRENCE coverage, and runs natively (see the note at the top of this file).
// The dense-recurrence region of `call`, decoded once per call through its DelegationCallState.
static const kernelspec::DenseRecurrenceRegion& gruRegion(const ResolvedProgramCall& call,
                                                          kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::DenseRecurrenceRegion>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeDenseRecurrenceRegion(c); });
}

class OneDnnGruPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "oneDnnGru"; }
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping&) const override {
    return kernelspec::denseRecurrenceAttributeReads();
  }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const kernelspec::DenseRecurrenceRegion& region = gruRegion(call, state);
    if (!region.ok()) return region.reason;
    if (region.op != kernelspec::DenseRecurrenceOpKind::GRU) return "not a gru region";
    if (region.seqLenInput >= 0) return "oneDNN GRU doesn't support per-batch sequence lengths";
    // OneDNN's GRU/LBR-GRU primitives hard-code sigmoid(gates)/tanh(candidate) with no clipping --
    // only admit native's own "historical defaults" (helpers/impl/gru.cpp's gruActivate: no
    // activation iArgs/tArgs keeps the historical sigmoid/tanh, no-clip operations
    // unconditionally). Checking the resolved ids against those exact defaults is the value-level
    // equivalent of the old PLATFORM_CHECK's `!contract.hasActivationArgs` flag: any call whose
    // explicit TArgs happen to equal the defaults is mathematically identical either way, so
    // admitting it here is never a wrong-result risk, only a harmlessly more permissive match.
    // gru's sentinel convention is clip < 0 means absent (DenseRecurrenceRegion's own comment) --
    // gruLayerMKLDNN below takes no clip parameter at all, so a real clip MUST decline even when
    // gateAct/cellAct otherwise match the defaults (clip is independent of which activation ids
    // were supplied).
    if (region.clipValue >= 0.0) return "oneDNN GRU has no cell-clip parameter";
    if (region.gateAct != kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::SIGMOID) ||
        region.cellAct != kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::TANH))
      return "oneDNN GRU requires sigmoid gate and tanh candidate activations";

    NDArray* x = inputs.at(static_cast<size_t>(region.xInput));
    NDArray* hI = inputs.at(static_cast<size_t>(region.hIInput));
    NDArray* Wx = inputs.at(static_cast<size_t>(region.wxInput));
    NDArray* Wh = inputs.at(static_cast<size_t>(region.whInput));
    NDArray* b = inputs.at(static_cast<size_t>(region.bInput));
    NDArray* bRc = region.bRcInput >= 0 ? inputs.at(static_cast<size_t>(region.bRcInput)) : nullptr;
    NDArray* h = outputs.at(static_cast<size_t>(region.hOutput));

    if (x->rankOf() != 3) return "oneDNN GRU requires a rank-3 input";
    if (hI->rankOf() != 2) return "oneDNN GRU requires a rank-2 initial hidden state";
    if (x->dataType() != kOneDnnDenseRecurrenceUniformStorage || hI->dataType() != x->dataType() ||
        Wx->dataType() != x->dataType() || Wh->dataType() != x->dataType() ||
        b->dataType() != x->dataType() || h->dataType() != x->dataType())
      return "oneDNN GRU requires FLOAT32 operands";
    if (bRc != nullptr && bRc->dataType() != x->dataType()) return "oneDNN GRU requires a FLOAT32 bRc";
    return "";
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    // The region capability() decoded for this call.
    const kernelspec::DenseRecurrenceRegion& region = gruRegion(call, state);

    NDArray* x = inputs.at(static_cast<size_t>(region.xInput));          // [seqLen, batchSize, inputSize]
    NDArray* hI = inputs.at(static_cast<size_t>(region.hIInput));        // [batchSize, hiddenSize]
    NDArray* Wx = inputs.at(static_cast<size_t>(region.wxInput));        // [inputSize, 3*hiddenSize]
    NDArray* Wh = inputs.at(static_cast<size_t>(region.whInput));        // [hiddenSize, 3*hiddenSize]
    NDArray* b = inputs.at(static_cast<size_t>(region.bInput));          // [3*hiddenSize]
    NDArray* bRc = region.bRcInput >= 0 ? inputs.at(static_cast<size_t>(region.bRcInput)) : nullptr;
    auto h = outputs.at(static_cast<size_t>(region.hOutput));            // [seqLen, batchSize, hiddenSize]

    const bool linearBeforeReset = region.linearBeforeReset;

    const LongType seqLen = x->sizeAt(0);
    const LongType batchSize = x->sizeAt(1);
    const LongType inputSize = x->sizeAt(2);
    const LongType hiddenSize = hI->sizeAt(1);

    gruLayerMKLDNN(x, hI, Wx, Wh, b, bRc, h, linearBeforeReset, seqLen, batchSize, inputSize, hiddenSize);

    return sd::Status::OK;
  }
};

kernelspec::VendorPrimitive& oneDnnGruPrimitive() {
  static OneDnnGruPrimitive primitive;
  return primitive;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
