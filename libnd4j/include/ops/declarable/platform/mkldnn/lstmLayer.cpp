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
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <graph/dispatch/DelegationBackend.h>
#include <graph/kernelspec/DenseRecurrenceRegionMapping.h>
#include <graph/kernelspec/OneDnnElements.h>
#include <graph/kernelspec/OneDnnNumerics.h>
#include <graph/kernelspec/RecurrentLayerContract.h>
#include <ops/declarable/OpRegistrator.h>

#include "mkldnnUtils.h"
#include "onednnDenseRecurrencePrimitives.h"

using namespace dnnl;

namespace sd {
namespace ops {
namespace platforms {

using kernelspec::ResolvedProgramCall;
using kernelspec::VendorPrimitive;

static void lstmLayerMKLDNN(NDArray* x, NDArray* Wx, NDArray* Wr, NDArray* b, NDArray* hI,
                            NDArray* cI, const std::vector<double>& params, NDArray* h, NDArray* hL, NDArray* cL) {
  // equations (no peephole connections)
  // it  = σ(Wxi * xt  +  Wri * ht-1  +  bi)
  // ft  = σ(Wxf * xt  +  Wrf * ht-1  +  bf)
  // c't = tanh(Wxc * xt  +  Wrc * ht-1  +  bc)
  // ct  = ft ◦ ct-1 + it ◦ c't
  // ot  = σ(Wxo * xt  +  Wro * ht-1  +  bo)
  // ht  = ot ◦ tanh(ct)

  // notations:
  // bS - batch size
  // sL - sequence length, number of time steps
  // nIn - input size
  // nOut - output size (hidden size)

  //     INPUTS:

  // *******
  // input x:
  // 1) [sL, bS, nIn]  when dataFormat == 0

  // *******
  // input weights Wx:
  // 1) [1, 1, nIn, 4*nOut] when directionMode <  2
  // 2) [1, 2, nIn, 4*nOut] when directionMode >= 2

  // *******
  // recurrent weights Wr:
  // 1) [1, 1, nOut, 4*nOut] when directionMode <  2
  // 2) [1, 2, nOut, 4*nOut] when directionMode >= 2

  // *******
  // biases b:
  // 1) [1, 1, 4*nOut] when directionMode <  2
  // 2) [1, 2, 4*nOut] when directionMode >= 2

  // *******
  // initial output hI:
  // 1) [1, 1, bS, nOut] when directionMode <  2
  // 2) [1, 2, bS, nOut] when directionMode >= 2

  // *******
  // initial cell state cI (same shape as in hI):
  // 1) [1, 1, bS, nOut] when directionMode <  2
  // 2) [1, 2, bS, nOut] when directionMode >= 2

  //     OUTPUTS:

  // *******
  // output h:
  // 1) [sL, bS, nOut]    when directionMode <= 2 && dataFormat == 0
  // 2) [sL, bS, 2*nOut]  when directionMode == 3 && dataFormat == 0

  // *******
  // output at last step hL:
  // 1) [1, 1, bS, nOut] when directionMode <  2
  // 2) [1, 2, bS, nOut] when directionMode >= 2

  // *******
  // cell state at last step cL (same shape as in hL):
  // 1) [1, 1, bS, nOut] when directionMode <  2
  // 2) [1, 2, bS, nOut] when directionMode >= 2

  // !!! dimension 4*nOut implies order it, ft, c't, ot
  // !!! dimension 3*nOut implies order it, ft, ot

  // params = {dataFormat, directionMode, cellClip, gateAct, gateAlpha, gateBeta, cellAct, cellAlpha, cellBeta, outAct,
  // outAlpha, outBeta};

  // dataFormat:  0 = [sL, bS, nIn]
  // directionMode:  0 = forward, 1 = backward, 2 = bidirectional sum, 3 = bidirectional concat

  const int dataFormat = params[0];
  const int directionMode = params[1];

  const int sL = x->sizeAt(0);  // dataFormat == 0 ?  x->sizeAt(0) : x->sizeAt(1);
  const int bS = x->sizeAt(1);  // dataFormat == 0 ?  x->sizeAt(1) : x->sizeAt(0);
  const int nIn = x->sizeAt(-1);
  const int nOut = Wx->sizeAt(-1);

  const int dirDim = directionMode < 2 ? 1 : 2;  // number of dimensionss, 1 unidirectional, 2 for bidirectional
  const int hDirDim =
      directionMode <= 2 ? 1 : 2;  // for h array, take into account bidirectional_sum mode (directionMode == 2)

  // evaluate direction
  rnn_direction direction;
  switch (directionMode) {
    case 0:
      direction = rnn_direction::unidirectional_left2right;
      break;
    case 1:
      direction = rnn_direction::unidirectional_right2left;
      break;
    case 2:
      direction = rnn_direction::bidirectional_sum;
      break;
    default:
      direction = rnn_direction::bidirectional_concat;
  }

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());

  dnnl::memory::desc x_user_md, wx_user_md, wr_user_md, b_user_md, hI_user_md, cI_user_md, h_user_md, hL_user_md,
      cL_user_md, x_lstm_md, wx_lstm_md, wr_lstm_md, b_lstm_md, hI_lstm_md, cI_lstm_md, h_lstm_md, hL_lstm_md,
      cL_lstm_md;

  // input type
  dnnl::memory::data_type xType;
  if (x->dataType() == DataType::FLOAT32)
    xType = dnnl::memory::data_type::f32;
  else if (x->dataType() == DataType::HALF)
    xType = dnnl::memory::data_type::f16;
  else
    xType = dnnl::memory::data_type::u8;

  // weights type
  dnnl::memory::data_type wType = xType;
  if (xType == dnnl::memory::data_type::u8) wType = dnnl::memory::data_type::s8;

  // bias type
  dnnl::memory::data_type bType = xType;
  if (xType == dnnl::memory::data_type::u8) bType = dnnl::memory::data_type::f32;

  // output type
  dnnl::memory::data_type hType;
  if (h->dataType() == DataType::FLOAT32)
    hType = dnnl::memory::data_type::f32;
  else if (h->dataType() == DataType::HALF)
    hType = dnnl::memory::data_type::f16;
  else
    hType = dnnl::memory::data_type::u8;

  // memory descriptors for arrays
  // x
  x_lstm_md = dnnl::memory::desc({sL, bS, nIn}, xType, dnnl::memory::format_tag::any);
  // x_user_md = dataFormat == 0 ? dnnl::memory::desc({sL, bS, nIn}, type, dnnl::memory::format_tag::tnc) :
  // dnnl::memory::desc({bS, sL, nIn}, type, dnnl::memory::format_tag::ntc);
  x_user_md = dnnl::memory::desc({sL, bS, nIn}, xType, dnnl::memory::format_tag::tnc);
  onednnUtils::setBlockStrides(*x, x_user_md);

  // wx
  wx_lstm_md = dnnl::memory::desc({1, dirDim, nIn, 4, nOut}, wType, dnnl::memory::format_tag::any);
  wx_user_md = dnnl::memory::desc({1, dirDim, nIn, 4, nOut}, wType, dnnl::memory::format_tag::ldigo);
  onednnUtils::setBlockStrides(*Wx, wx_user_md);

  // wr
  wr_lstm_md = dnnl::memory::desc({1, dirDim, nOut, 4, nOut}, wType, dnnl::memory::format_tag::any);
  wr_user_md = dnnl::memory::desc({1, dirDim, nOut, 4, nOut}, wType, dnnl::memory::format_tag::ldigo);
  onednnUtils::setBlockStrides(*Wr, wr_user_md);

  // h
  h_lstm_md = dnnl::memory::desc({sL, bS, hDirDim * nOut}, hType, dnnl::memory::format_tag::any);
  // h_user_md = dataFormat == 0 ? dnnl::memory::desc({sL, bS, hDirDim*nOut}, type, dnnl::memory::format_tag::tnc) :
  // dnnl::memory::desc({bS, sL, hDirDim*nOut}, type, dnnl::memory::format_tag::ntc);
  h_user_md = dnnl::memory::desc({sL, bS, hDirDim * nOut}, hType, dnnl::memory::format_tag::tnc);
  onednnUtils::setBlockStrides(*h, h_user_md);

  // b
  if (b) {
    b_lstm_md = dnnl::memory::desc({1, dirDim, 4, nOut}, bType, dnnl::memory::format_tag::any);
    b_user_md = dnnl::memory::desc({1, dirDim, 4, nOut}, bType, dnnl::memory::format_tag::ldgo);
    onednnUtils::setBlockStrides(*b, b_user_md);
  }

  // hI
  if (hI) {
    hI_lstm_md = dnnl::memory::desc({1, dirDim, bS, nOut}, xType, dnnl::memory::format_tag::any);
    hI_user_md = dnnl::memory::desc({1, dirDim, bS, nOut}, xType, dnnl::memory::format_tag::ldnc);
    onednnUtils::setBlockStrides(*hI, hI_user_md);
  }

  // cI
  if (cI) {
    cI_lstm_md = dnnl::memory::desc({1, dirDim, bS, nOut}, xType, dnnl::memory::format_tag::any);
    cI_user_md = dnnl::memory::desc({1, dirDim, bS, nOut}, xType, dnnl::memory::format_tag::ldnc);
    onednnUtils::setBlockStrides(*cI, cI_user_md);
  }

  // hL
  if (hL) {
    hL_lstm_md = dnnl::memory::desc({1, dirDim, bS, nOut}, hType, dnnl::memory::format_tag::any);
    hL_user_md = dnnl::memory::desc({1, dirDim, bS, nOut}, hType, dnnl::memory::format_tag::ldnc);
    // setBlockStrides will create a new memory descriptor with explicit strides
    onednnUtils::setBlockStrides(*hL, hL_user_md);
  }

  if (cL) {
    cL_lstm_md = dnnl::memory::desc({1, dirDim, bS, nOut}, hType, dnnl::memory::format_tag::ldnc);
    cL_user_md = dnnl::memory::desc({1, dirDim, bS, nOut}, hType, dnnl::memory::format_tag::ldnc);
    onednnUtils::setBlockStrides(*cL, cL_user_md);
  }

  // lstm primitive description (OneDNN 3.x API)
  // One stream per thread per engine, owned centrally (ADR-0155 Section 5).
  dnnl::stream& stream = onednnUtils::threadStream();

  lstm_forward::primitive_desc lstm_prim_desc(engine, prop_kind::forward_inference, direction, x_lstm_md, hI_lstm_md,
                                               cI_lstm_md, wx_lstm_md, wr_lstm_md, b_lstm_md, h_lstm_md,
                                               hL_lstm_md, cL_lstm_md, kernelspec::oneDnnStrictAttr());

  // arguments (memory buffers) necessary for calculations
  std::unordered_map<int, dnnl::memory> args;

  // provide memory and check whether reorder is required
  // x
  onednnUtils::loadDataToMklStream(*x, engine, stream, x_user_md, lstm_prim_desc.src_layer_desc(),
                                   args[DNNL_ARG_SRC_LAYER]);

  // wx
  onednnUtils::loadDataToMklStream(*Wx, engine, stream, wx_user_md, lstm_prim_desc.weights_layer_desc(),
                                   args[DNNL_ARG_WEIGHTS_LAYER]);

  // wr
  onednnUtils::loadDataToMklStream(*Wr, engine, stream, wr_user_md, lstm_prim_desc.weights_iter_desc(),
                                   args[DNNL_ARG_WEIGHTS_ITER]);

  // h
  auto h_user_mem = onednnUtils::loadDataToMklStream(*h, engine, stream, h_user_md, lstm_prim_desc.dst_layer_desc(),
                                                     args[DNNL_ARG_DST_LAYER]);

  // b
  if (b)
    onednnUtils::loadDataToMklStream(*b, engine, stream, b_user_md, lstm_prim_desc.bias_desc(), args[DNNL_ARG_BIAS]);

  // hI
  if (hI)
    onednnUtils::loadDataToMklStream(*hI, engine, stream, hI_user_md, lstm_prim_desc.src_iter_desc(),
                                     args[DNNL_ARG_SRC_ITER]);

  // cI
  if (cI)
    onednnUtils::loadDataToMklStream(*cI, engine, stream, cI_user_md, lstm_prim_desc.src_iter_c_desc(),
                                     args[DNNL_ARG_SRC_ITER_C]);

  dnnl::memory hL_user_mem, cL_user_mem, hL_lstm_mem, cL_lstm_mem;

  // hL
  if (hL)
    hL_user_mem = onednnUtils::loadDataToMklStream(*hL, engine, stream, hL_user_md, lstm_prim_desc.dst_iter_desc(),
                                                   args[DNNL_ARG_DST_ITER]);

  // cL
  if (cL)
    cL_user_mem = onednnUtils::loadDataToMklStream(*cL, engine, stream, cL_user_md, lstm_prim_desc.dst_iter_c_desc(),
                                                   args[DNNL_ARG_DST_ITER_C]);

  // run calculations
  lstm_forward(lstm_prim_desc).execute(stream, args);

  // reorder outputs if necessary
  // Guard hL and cL reorders: when retLastH/retLastC == false, hL_user_mem and cL_user_mem are
  // never initialized (default dnnl::memory{}), and calling .get_desc() on an uninitialized
  // oneDNN memory object throws "object is not initialized".
  if (lstm_prim_desc.dst_layer_desc() != h_user_mem.get_desc())
    reorder(args[DNNL_ARG_DST_LAYER], h_user_mem, kernelspec::oneDnnStrictAttr())
        .execute(stream, args[DNNL_ARG_DST_LAYER], h_user_mem);
  if (hL && lstm_prim_desc.dst_iter_desc() != hL_user_mem.get_desc())
    reorder(args[DNNL_ARG_DST_ITER], hL_user_mem, kernelspec::oneDnnStrictAttr())
        .execute(stream, args[DNNL_ARG_DST_ITER], hL_user_mem);
  if (cL && lstm_prim_desc.dst_iter_c_desc() != cL_user_mem.get_desc())
    reorder(args[DNNL_ARG_DST_ITER_C], cL_user_mem, kernelspec::oneDnnStrictAttr())
        .execute(stream, args[DNNL_ARG_DST_ITER_C], cL_user_mem);

  stream.wait();
}

//////////////////////////////////////////////////////////////////////////
// ADR-0159 item E: derived delegation. The vendor-call body
// (lstmLayerMKLDNN above) is unchanged; only the parameter-extraction glue below is new --
// operand/output roles and activation/layout facts come from decodeDenseRecurrenceRegion(call)
// (DenseRecurrenceRegionMapping.h), never from a local INT_ARG/T_ARG/B_ARG decode or a
// graph::Context. capability() is this file's old PLATFORM_CHECK, decline-for-decline;
// run()'s shape validation is the old PLATFORM_IMPL's REQUIRE_TRUE set, preserved as
// THROW_EXCEPTION (a malformed shape that slipped past capability() is a genuine defect, not a
// reason to silently fall back to native).
// The dense-recurrence region of `call`, decoded once per call through its DelegationCallState.
static const kernelspec::DenseRecurrenceRegion& lstmLayerRegion(const ResolvedProgramCall& call,
                                                                kernelspec::DelegationCallState& state) {
  return state.region<kernelspec::DenseRecurrenceRegion>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeDenseRecurrenceRegion(c); });
}

class OneDnnLstmLayerPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "oneDnnLstmLayer"; }
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping&) const override {
    return kernelspec::denseRecurrenceAttributeReads();
  }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const kernelspec::DenseRecurrenceRegion& region = lstmLayerRegion(call, state);
    if (!region.ok()) return region.reason;
    if (region.op != kernelspec::DenseRecurrenceOpKind::LSTM_LAYER) return "not an lstmLayer region";

    // oneDNN's LSTM cell is fixed: sigmoid gates, tanh cell and output activations.
    if (region.gateAct != kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::SIGMOID) ||
        region.cellAct != kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::TANH) ||
        region.outAct != kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::TANH))
      return "oneDNN LSTM requires sigmoid gate and tanh cell/output activations";
    // The vendored oneDNN C API's LSTM primitive-desc creator
    // (dnnl_lstm_forward_primitive_desc_create, dnnl.h:2879-2893) takes no clip parameter at any
    // level (flags/attr included); native's cellClip clamps the cell state inside every timestep,
    // which has no C-API equivalent at any oneDNN version this repo vendors.
    if (region.clipValue != 0.0) return "oneDNN LSTM has no cell-clip parameter";
    if (region.hOutput < 0) return "oneDNN LSTM requires the full-sequence output to always be returned";
    if (region.wpInput >= 0) return "oneDNN LSTM doesn't support peephole connections";
    if (region.seqLenInput >= 0)
      return "oneDNN LSTM doesn't support an array specifying max time step per batch example";
    const int dataFormat = static_cast<int>(region.dataFormat);
    if (dataFormat >= 2) return "oneDNN LSTM only supports TNC and NTC data formats";
    const int directionMode = static_cast<int>(region.direction);
    if (directionMode >= 4) return "oneDNN LSTM doesn't support the bidirectional-extra-output-dimension mode";
    if ((region.hLOutput >= 0) != (region.cLOutput >= 0))
      return "oneDNN LSTM requires returning both or neither of last-H and last-C";
    if ((region.hIInput >= 0) != (region.cIInput >= 0))
      return "oneDNN LSTM requires both or neither of initial H and initial C";

    NDArray* x = inputs.at(static_cast<size_t>(region.xInput));
    NDArray* Wx = inputs.at(static_cast<size_t>(region.wxInput));
    NDArray* Wr = inputs.at(static_cast<size_t>(region.whInput));
    NDArray* b = region.bInput >= 0 ? inputs.at(static_cast<size_t>(region.bInput)) : nullptr;
    NDArray* hI = region.hIInput >= 0 ? inputs.at(static_cast<size_t>(region.hIInput)) : nullptr;
    NDArray* cI = region.cIInput >= 0 ? inputs.at(static_cast<size_t>(region.cIInput)) : nullptr;
    NDArray* h = outputs.at(static_cast<size_t>(region.hOutput));
    NDArray* hL = region.hLOutput >= 0 ? outputs.at(static_cast<size_t>(region.hLOutput)) : nullptr;
    NDArray* cL = region.cLOutput >= 0 ? outputs.at(static_cast<size_t>(region.cLOutput)) : nullptr;

    const DataType xType = x->dataType();
    const DataType WxType = Wx->dataType();
    const DataType WrType = Wr->dataType();
    const DataType bType = b != nullptr ? b->dataType() : (xType == DataType::HALF ? xType : DataType::FLOAT32);
    const DataType hIType = hI != nullptr ? hI->dataType() : xType;
    const DataType cIType = cI != nullptr ? cI->dataType() : xType;
    const DataType hType = h->dataType();
    const DataType hLType = hL != nullptr ? hL->dataType() : xType;
    const DataType cLType = cL != nullptr ? cL->dataType() : xType;
    // HALF needs oneDNN's forward-RNN f16 admission (rnn/rnn_utils.hpp:707-715: has_data_type_support
    // and avx512_core_fp16 || avx2_vnni_2), the central fact.
    if (xType == DataType::HALF && !kernelspec::oneDnnIsaComputes(DataType::HALF, kernelspec::OneDnnTypeCheck::DATA_TYPE))
      return "oneDNN LSTM HALF compute needs oneDNN's f16 data-type support (avx512_core_fp16 or avx2_vnni_2)";
    const bool allFloat32 = xType == kOneDnnDenseRecurrenceUniformStorage && WxType == xType &&
                            WrType == xType && bType == xType &&
                            hIType == xType && cIType == xType &&
                            hType == xType && hLType == xType && cLType == xType;
    const bool allHalf = xType == DataType::HALF && WxType == DataType::HALF && WrType == DataType::HALF &&
                         bType == DataType::HALF && hIType == DataType::HALF && cIType == DataType::HALF &&
                         hType == DataType::HALF && hLType == DataType::HALF && cLType == DataType::HALF;
    const bool quantized = xType == DataType::UINT8 && WxType == DataType::INT8 && WrType == DataType::INT8 &&
                           bType == DataType::FLOAT32 && hIType == DataType::UINT8 && cIType == DataType::UINT8 &&
                           ((hType == DataType::FLOAT32 && hLType == DataType::FLOAT32 && cLType == DataType::FLOAT32) ||
                            (hType == DataType::UINT8 && hLType == DataType::UINT8 && cLType == DataType::UINT8));
    if (!allFloat32 && !allHalf && !quantized) return "oneDNN LSTM requires a supported dtype combination";
    return "";
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    // The region capability() decoded for this call.
    const kernelspec::DenseRecurrenceRegion& region = lstmLayerRegion(call, state);

    NDArray* const x = inputs.at(static_cast<size_t>(region.xInput));
    NDArray* const Wx = inputs.at(static_cast<size_t>(region.wxInput));
    NDArray* const Wr = inputs.at(static_cast<size_t>(region.whInput));
    NDArray* const b = region.bInput >= 0 ? inputs.at(static_cast<size_t>(region.bInput)) : nullptr;
    NDArray* const hI = region.hIInput >= 0 ? inputs.at(static_cast<size_t>(region.hIInput)) : nullptr;
    NDArray* const cI = region.cIInput >= 0 ? inputs.at(static_cast<size_t>(region.cIInput)) : nullptr;
    auto h = outputs.at(static_cast<size_t>(region.hOutput));
    auto hL = region.hLOutput >= 0 ? outputs.at(static_cast<size_t>(region.hLOutput)) : nullptr;
    auto cL = region.cLOutput >= 0 ? outputs.at(static_cast<size_t>(region.cLOutput)) : nullptr;

    const int dataFormat = static_cast<int>(region.dataFormat);        // 0 = [sL, bS, nIn], 1 = [bS, sL, nIn]
    const int directionMode = static_cast<int>(region.direction);
    const double cellClip = region.clipValue;  // 0 here, always (capability() declined otherwise)

    // evaluate dimensions
    const sd::LongType sL = x->sizeAt(dataFormat);
    const sd::LongType bS = dataFormat == 0 ? x->sizeAt(1) : x->sizeAt(0);
    const sd::LongType nIn = x->sizeAt(2);
    const sd::LongType nOut = Wx->sizeAt(-1) / 4;

    // inputs validations -- a shape that slips past capability()'s dtype/flag admission into a
    // genuinely malformed rank/extent is a defect, not a fallback case: throw, matching the old
    // PLATFORM_IMPL's REQUIRE_TRUE(false, ...) behavior exactly.
    if (directionMode < 2) {  // no bidirectional
      if (Wx->rankOf() != 2 || Wx->sizeAt(0) != nIn)
        THROW_EXCEPTION(("LSTM_LAYER_MKLDNN operation: wrong shape of input weights, expected is " +
                         ShapeUtils::shapeAsString({nIn, 4 * nOut}) + ", but got " + ShapeUtils::shapeAsString(Wx) +
                         " instead !")
                            .c_str());
      if (Wr->rankOf() != 2 || Wr->sizeAt(0) != nOut || Wr->sizeAt(1) != 4 * nOut)
        THROW_EXCEPTION(("LSTM_LAYER_MKLDNN operation: wrong shape of recurrent weights, expected is " +
                         ShapeUtils::shapeAsString({nOut, 4 * nOut}) + ", but got " + ShapeUtils::shapeAsString(Wr) +
                         " instead !")
                            .c_str());
      if (b != nullptr && (b->rankOf() != 1 || b->sizeAt(0) != 4 * nOut))
        THROW_EXCEPTION(("LSTM_LAYER_MKLDNN operation: wrong shape of biases, expected is " +
                         ShapeUtils::shapeAsString({4 * nOut}) + ", but got " + ShapeUtils::shapeAsString(b) +
                         " instead !")
                            .c_str());
      if (hI != nullptr && (hI->rankOf() != 2 || hI->sizeAt(0) != bS || hI->sizeAt(1) != nOut))
        THROW_EXCEPTION(("LSTM_LAYER_MKLDNN operation: wrong shape of initial output, expected is " +
                         ShapeUtils::shapeAsString({bS, nOut}) + ", but got " + ShapeUtils::shapeAsString(hI) +
                         " instead !")
                            .c_str());
      if (cI != nullptr && (cI->rankOf() != 2 || cI->sizeAt(0) != bS || cI->sizeAt(1) != nOut))
        THROW_EXCEPTION(("LSTM_LAYER_MKLDNN operation: wrong shape of initial cell state, expected is " +
                         ShapeUtils::shapeAsString({bS, nOut}) + ", but got " + ShapeUtils::shapeAsString(cI) +
                         " instead !")
                            .c_str());
    } else {  // bidirectional
      if (Wx->rankOf() != 3 || Wx->sizeAt(0) != 2 || Wx->sizeAt(1) != nIn)
        THROW_EXCEPTION(("LSTM_LAYER_MKLDNN operation: wrong shape of input weights, expected is " +
                         ShapeUtils::shapeAsString({2, nIn, 4 * nOut}) + ", but got " + ShapeUtils::shapeAsString(Wx) +
                         " instead !")
                            .c_str());
      if (Wr->rankOf() != 3 || Wr->sizeAt(0) != 2 || Wr->sizeAt(1) != nOut || Wr->sizeAt(2) != 4 * nOut)
        THROW_EXCEPTION(("LSTM_LAYER_MKLDNN operation: wrong shape of recurrent weights, expected is " +
                         ShapeUtils::shapeAsString({2, nOut, 4 * nOut}) + ", but got " + ShapeUtils::shapeAsString(Wr) +
                         " instead !")
                            .c_str());
      if (b != nullptr && (b->rankOf() != 2 || b->sizeAt(0) != 2 || b->sizeAt(1) != 4 * nOut))
        THROW_EXCEPTION(("LSTM_LAYER_MKLDNN operation: wrong shape of biases, expected is " +
                         ShapeUtils::shapeAsString({2, 4 * nOut}) + ", but got " + ShapeUtils::shapeAsString(b) +
                         " instead !")
                            .c_str());
      if (hI != nullptr && (hI->rankOf() != 3 || hI->sizeAt(0) != 2 || hI->sizeAt(1) != bS || hI->sizeAt(2) != nOut))
        THROW_EXCEPTION(("LSTM_LAYER_MKLDNN operation: wrong shape of initial output, expected is " +
                         ShapeUtils::shapeAsString({2, bS, nOut}) + ", but got " + ShapeUtils::shapeAsString(hI) +
                         " instead !")
                            .c_str());
      if (cI != nullptr && (cI->rankOf() != 3 || cI->sizeAt(0) != 2 || cI->sizeAt(1) != bS || cI->sizeAt(2) != nOut))
        THROW_EXCEPTION(("LSTM_LAYER_MKLDNN operation: wrong shape of initial cell state, expected is " +
                         ShapeUtils::shapeAsString({2, bS, nOut}) + ", but got " + ShapeUtils::shapeAsString(cI) +
                         " instead !")
                            .c_str());
    }

    std::vector<double> params = {static_cast<double>(dataFormat), static_cast<double>(directionMode),
                                 static_cast<double>(cellClip)};

    const int dirDim = directionMode < 2 ? 1 : 2;  // number of dimensions, 1 unidirectional, 2 for bidirectional

    auto isDenseC = [](NDArray* arr) -> bool {
      if (arr == nullptr) return true;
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
    };

    // permute x and h to tnc format if they have ntc format
    NDArray *xP(const_cast<NDArray*>(x)), *hP(h);
    if (dataFormat == 1) {
      std::vector<sd::LongType> permute = {1, 0, 2};
      xP = x->permute(permute.data(), 3, false, false);
      hP = h->permute(permute.data(), 3, false, false);
    }

    // Materialize dense C-order staging buffers for F-order or non-contiguous views so C-order
    // gate reshaping ([..., 4*nOut] -> [..., 4, nOut]) never scrambles F-order weights and
    // outputs written to staged views are always copied back into h/hL/cL (matching mkldnn/gru.cpp).
    NDArray *xDenseOwned(nullptr), *wxDenseOwned(nullptr), *wrDenseOwned(nullptr), *bDenseOwned(nullptr);
    NDArray *hIDenseOwned(nullptr), *cIDenseOwned(nullptr);
    NDArray *hDenseOwned(nullptr), *hLDenseOwned(nullptr), *cLDenseOwned(nullptr);

    auto materializeInputC = [&](NDArray* src, NDArray*& owned) -> NDArray* {
      if (src == nullptr || isDenseC(src)) return src;
      std::vector<sd::LongType> shp(src->shapeOf(), src->shapeOf() + src->rankOf());
      owned = new NDArray('c', shp, src->dataType(), src->getContext());
      owned->assign(src);
      return owned;
    };
    auto stageOutputC = [&](NDArray* dst, NDArray*& owned) -> NDArray* {
      if (dst == nullptr || isDenseC(dst)) return dst;
      std::vector<sd::LongType> shp(dst->shapeOf(), dst->shapeOf() + dst->rankOf());
      owned = new NDArray('c', shp, dst->dataType(), dst->getContext());
      return owned;
    };

    NDArray* xIn = materializeInputC(xP, xDenseOwned);
    NDArray* wxIn = materializeInputC(Wx, wxDenseOwned);
    NDArray* wrIn = materializeInputC(Wr, wrDenseOwned);
    NDArray* bIn = materializeInputC(b, bDenseOwned);
    NDArray* hIIn = materializeInputC(hI, hIDenseOwned);
    NDArray* cIIn = materializeInputC(cI, cIDenseOwned);

    NDArray* hOut = stageOutputC(hP, hDenseOwned);
    NDArray* hLOut = stageOutputC(hL, hLDenseOwned);
    NDArray* cLOut = stageOutputC(cL, cLDenseOwned);

    // reshape dense C-order arrays in accordance to mkl allowed formats (logical C-order gate split)
    NDArray *WxR(nullptr), *WrR(nullptr), *bR(nullptr), *hIR(nullptr), *cIR(nullptr), *hLR(nullptr), *cLR(nullptr);

    std::vector<sd::LongType> shapeOne = {1, dirDim, nIn, 4, nOut};
    WxR = wxIn->reshape('c', shapeOne, false);
    std::vector<sd::LongType> shapeOneWr = {1, dirDim, nOut, 4, nOut};
    WrR = wrIn->reshape('c', shapeOneWr, false);

    std::vector<sd::LongType> shapeTwo = {1, dirDim, 4, nOut};
    if (bIn)
      bR = bIn->reshape('c', shapeTwo, false);
    else
      bR = new NDArray('c', shapeTwo, x->dataType(), x->getContext());  // already nullified

    std::vector<sd::LongType> shapeThree = {1, dirDim, bS, nOut};
    if (hIIn) hIR = hIIn->reshape('c', shapeThree, false);
    if (cIIn) cIR = cIIn->reshape('c', shapeThree, false);
    if (hLOut) hLR = hLOut->reshape('c', shapeThree, false);
    if (cLOut) cLR = cLOut->reshape('c', shapeThree, false);

    lstmLayerMKLDNN(xIn, WxR, WrR, bR, hIR, cIR, params, hOut, hLR, cLR);

    delete WxR;
    delete WrR;
    delete bR;
    delete hIR;
    delete cIR;
    delete hLR;
    delete cLR;

    if (hDenseOwned != nullptr) {
      hP->assign(hDenseOwned);
      delete hDenseOwned;
    }
    if (hLDenseOwned != nullptr) {
      hL->assign(hLDenseOwned);
      delete hLDenseOwned;
    }
    if (cLDenseOwned != nullptr) {
      cL->assign(cLDenseOwned);
      delete cLDenseOwned;
    }

    delete xDenseOwned;
    delete wxDenseOwned;
    delete wrDenseOwned;
    delete bDenseOwned;
    delete hIDenseOwned;
    delete cIDenseOwned;

    if (dataFormat == 1) {
      delete xP;
      delete hP;
    }

    return sd::Status::OK;
  }
};

kernelspec::VendorPrimitive& oneDnnLstmLayerPrimitive() {
  static OneDnnLstmLayerPrimitive primitive;
  return primitive;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
