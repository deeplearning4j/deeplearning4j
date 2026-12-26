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
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <config.h>
#include <system/op_boilerplate.h>
#include <array/NDArrayFactory.h>
#if NOT_EXCLUDED(OP_lstmLayer)

#include <graph/kernelspec/RecurrentActivationIds.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/recurrent.h>
#include <ops/declarable/helpers/value_input_stage.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>
#include <ops/declarable/helpers/lstmLayer.h>

namespace sd {
namespace ops {
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU) && \
    defined(__aarch64__) && !(defined(HAVE_ONEDNN) && HAVE_ONEDNN)
namespace platforms {
SD_LIB_HIDDEN bool tryRunCpuDirectF32LstmB1(
    NDArray* x, NDArray* Wx, NDArray* Wr, NDArray* b, NDArray* hI, NDArray* cI,
    int directionMode, NDArray* h, NDArray* hL, NDArray* cL, int dataFormat);
}  // namespace platforms
#endif

namespace {
// The arrays lstmLayer_bp makes to expand a scalar gradient to the full shape are read by the time loop's kernels, which
// the op's stream is still running when the body returns, or when a failed shape validation throws past the end of it.
// This guard retires them on every path through MmulHelper::deleteTemporary, in the reverse of the order they were made;
// the std::unique_ptr it replaces freed them by a plain delete, under those kernels.
struct LstmLayerBpTemporaries {
  NDArray* dLdh = nullptr;
  NDArray* dLdhL = nullptr;
  NDArray* dLdcL = nullptr;
  ~LstmLayerBpTemporaries() {
    MmulHelper::deleteTemporary(dLdcL);
    MmulHelper::deleteTemporary(dLdhL);
    MmulHelper::deleteTemporary(dLdh);
  }
};
}  // namespace

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(lstmLayer, 3, 1, false, 1, 5) {
  // equations (no peephole connections)
  // it  = σ(Wxi * xt  +  Wri * ht-1  +  bi)
  // ft  = σ(Wxf * xt  +  Wrf * ht-1  +  bf)
  // c't = tanh(Wxc * xt  +  Wrc * ht-1  +  bc)
  // ct  = ft ◦ ct-1 + it ◦ c't
  // ot  = σ(Wxo * xt  +  Wro * ht-1  +  bo)
  // ht  = ot ◦ tanh(ct)

  // equations (peephole connections are present)
  // it  = σ(Wxi * xt  +  Wri * ht-1  +  Wpi ◦ ct-1  +  bi)
  // ft  = σ(Wxf * xt  +  Wrf * ht-1  +  Wpf ◦ ct-1  +  bf)
  // c't = tanh(Wxc * xt  +  Wrc * ht-1  +  bc)
  // ct  = clip(ft ◦ ct-1 + it ◦ c't)
  // ot  = σ(Wxo * xt  +  Wro * ht-1  +  Wpo ◦ ct  +  bo)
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
  // 2) [bS, sL, nIn]  when dataFormat == 1
  // 3) [bS, nIn, sL]  when dataFormat == 2

  // *******
  // input weights Wx:
  // 1) [nIn, 4*nOut]    when directionMode <  2
  // 2) [2, nIn, 4*nOut] when directionMode >= 2

  // *******
  // recurrent weights Wr:
  // 1) [nOut, 4*nOut]    when directionMode <  2
  // 2) [2, nOut, 4*nOut] when directionMode >= 2

  // *******
  // peephole weights Wp, optional:
  // 1) [3*nOut]    when directionMode <  2
  // 2) [2, 3*nOut] when directionMode >= 2

  // *******
  // biases b, optional:
  // 1) [4*nOut]    when directionMode <  2
  // 2) [2, 4*nOut] when directionMode >= 2

  // *******
  // sequence length array seqLen, optional:
  // 1) [bS]

  // *******
  // initial output hI, optional:
  // 1) [bS, nOut]    when directionMode <  2
  // 2) [2, bS, nOut] when directionMode >= 2

  // *******
  // initial cell state cI (same shape as in hI), optional:
  // 1) [bS, nOut]    when directionMode <  2
  // 2) [2, bS, nOut] when directionMode >= 2

  //     OUTPUTS:

  // *******
  // output h, optional:
  // 1) [sL, bS, nOut]    when directionMode <= 2 && dataFormat == 0
  // 2) [bS, sL, nOut]    when directionMode <= 2 && dataFormat == 1
  // 3) [bS, nOut, sL]    when directionMode <= 2 && dataFormat == 2
  // 4) [sL, bS, 2*nOut]  when directionMode == 3 && dataFormat == 0
  // 5) [bS, sL, 2*nOut]  when directionMode == 3 && dataFormat == 1
  // 6) [bS, 2*nOut, sL]  when directionMode == 3 && dataFormat == 2
  // 7) [sL, 2, bS, nOut] when directionMode == 4 && dataFormat == 3

  // *******
  // output at last step hL, optional:
  // 1) [bS, nOut]    when directionMode <  2
  // 2) [2, bS, nOut] when directionMode >= 2

  // *******
  // cell state at last step cL (same shape as in hL), optional:
  // 1) [bS, nOut]    when directionMode <  2
  // 2) [2, bS, nOut] when directionMode >= 2

  // !!! dimension 4*nOut implies order it, ft, c't, ot
  // !!! dimension 3*nOut implies order it, ft, ot

  const auto dataFormat = INT_ARG(0);  // for unidirectional: 0 = [sL, bS, nIn], 1 = [bS, sL ,nIn], 2 = [bS, nIn, sL],
  // for bidirectional: 3 = [sL, bS, nIn] && [sL, 2, bS, nOut] (for ONNX)
  const auto directionMode = INT_ARG(1);
  // direction: 0 = fwd, 1 = bwd, 2 = bidirectional sum, 3 = bidirectional concat, 4 = bidirectional
  // extra output dim (in conjunction with format dataFormat = 3)

  // integer numbers corresponding to activations: 0=tanh, 1=relu, 2=sigmoid, 3=affine, 4=leaky relu, 5= thresholded
  // relu, 6=scaled tanh, 7=hard sigmoid, 8=ELU, 9=softsign, 10=softplus
  const auto gateAct = INT_ARG(2);  // activation for input (i), forget (f) and output (o) gates
  const auto cellAct = INT_ARG(3);  // activation for cell state (c)
  const auto outAct = INT_ARG(4);   // activation for output (h)

  REQUIRE_TRUE(block.numB() >= 8, 0,
               "LSTM_LAYER operation: 8 boolean arguments (hasBiases, hasSeqLen, hasInitH, hasInitC, hasPH, "
               "retFullSeq, retLastH, retLastC) are required, got %i", block.numB());
  const auto hasBiases = B_ARG(0);   // indicates whether biases array is provided
  const auto hasSeqLen = B_ARG(1);   // indicates whether seqLen array is provided
  const auto hasInitH = B_ARG(2);    // indicates whether initial output is provided
  const auto hasInitC = B_ARG(3);    // indicates whether initial cell state is provided
  const auto hasPH = B_ARG(4);       // indicates whether peephole connections are present
  const auto retFullSeq = B_ARG(5);  // indicates whether to return whole time sequence h {h_0, h_1, ... , h_sL-1}
  const auto retLastH = B_ARG(6);    // indicates whether to return output at last time step only
  const auto retLastC = B_ARG(7);    // indicates whether to return cells state at last time step only

  const auto gateActHasAlpha = kernelspec::recurrentActivationReadsAlpha(gateAct);
  const auto cellActHasAlpha = kernelspec::recurrentActivationReadsAlpha(cellAct);
  const auto outActHasAlpha = kernelspec::recurrentActivationReadsAlpha(outAct);
  const auto gateActHasBeta = kernelspec::recurrentActivationReadsBeta(gateAct);
  const auto cellActHasBeta = kernelspec::recurrentActivationReadsBeta(cellAct);
  const auto outActHasBeta = kernelspec::recurrentActivationReadsBeta(outAct);
  constexpr int hardSigmoid = kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::HARD_SIGMOID);

  // Old callers (including the typed Java wrapper) omit HardSigmoid pairs. Keep
  // their 0.2/0.5 defaults; an explicit packet supplies a pair for EVERY selected
  // HardSigmoid, interleaved with the existing gate/cell/output parameters.
  const LongType legacyNumT = 1 + gateActHasAlpha + gateActHasBeta + cellActHasAlpha + cellActHasBeta +
                             outActHasAlpha + outActHasBeta;
  const LongType hardSigmoidNumT =
      2 * ((gateAct == hardSigmoid) + (cellAct == hardSigmoid) + (outAct == hardSigmoid));
  const bool hasHardSigmoidParams = hardSigmoidNumT != 0 && block.numT() == legacyNumT + hardSigmoidNumT;
  REQUIRE_TRUE(hardSigmoidNumT == 0 || block.numT() == legacyNumT || hasHardSigmoidParams, 0,
               "LSTM_LAYER operation: supply either no HardSigmoid parameters or alpha/beta for every "
               "HardSigmoid activation !");

  LongType count = 1;
  const auto cellClip = T_ARG(0);  // cell clipping value, if it = 0 then do not apply clipping
  const auto gateAlpha = gateAct == hardSigmoid ? (hasHardSigmoidParams ? T_ARG(count++) : 0.2) :
                                      (gateActHasAlpha ? T_ARG(count++) : 0);
  const auto gateBeta = gateAct == hardSigmoid ? (hasHardSigmoidParams ? T_ARG(count++) : 0.5) :
                                     (gateActHasBeta ? T_ARG(count++) : 0);
  const auto cellAlpha = cellAct == hardSigmoid ? (hasHardSigmoidParams ? T_ARG(count++) : 0.2) :
                                      (cellActHasAlpha ? T_ARG(count++) : 0);
  const auto cellBeta = cellAct == hardSigmoid ? (hasHardSigmoidParams ? T_ARG(count++) : 0.5) :
                                     (cellActHasBeta ? T_ARG(count++) : 0);
  const auto outAlpha = outAct == hardSigmoid ? (hasHardSigmoidParams ? T_ARG(count++) : 0.2) :
                                    (outActHasAlpha ? T_ARG(count++) : 0);
  const auto outBeta = outAct == hardSigmoid ? (hasHardSigmoidParams ? T_ARG(count++) : 0.5) :
                                   (outActHasBeta ? T_ARG(count++) : 0);

  const auto x = INPUT_VARIABLE(0);   // input
  const auto Wx = INPUT_VARIABLE(1);  // input weights
  const auto Wr = INPUT_VARIABLE(2);  // recurrent weights

  count = 3;
  const auto b = hasBiases ? INPUT_VARIABLE(count++) : nullptr;       // biases
  const auto seqLen = hasSeqLen ? INPUT_VARIABLE(count++) : nullptr;  // seqLen vector
  const auto hI = hasInitH ? INPUT_VARIABLE(count++) : nullptr;       // initial output
  const auto cI = hasInitC ? INPUT_VARIABLE(count++) : nullptr;       // initial cell state
  const auto Wp = hasPH ? INPUT_VARIABLE(count++) : nullptr;          // peephole weights

  REQUIRE_TRUE(dataFormat < 3 || (dataFormat == 3 && directionMode == 4), 0,
               "LSTM_LAYER operation: if argument dataFormat = 3, then directionMode = 4, but got dataFormat = %i and "
               "directionMode = %i instead !",
               dataFormat, directionMode);
  REQUIRE_TRUE(cellClip >= 0, 0, "LSTM_LAYER operation: cell clipping value should be nonnegative (>=0) !");
  REQUIRE_TRUE(retFullSeq || retLastH || retLastC, 0,
               "LSTM_LAYER operation: please specify what output arrays to produce !");

  count = 0;
  auto h = retFullSeq ? OUTPUT_VARIABLE(count++) : nullptr;  // output
  auto hL = retLastH ? OUTPUT_VARIABLE(count++) : nullptr;   // output at last step
  auto cL = retLastC ? OUTPUT_VARIABLE(count++) : nullptr;   // cell state at last step

  // evaluate dimensions
  const LongType sL = dataFormat == 3 ? x->sizeAt(0) : x->sizeAt(dataFormat);
  const LongType bS = dataFormat == 1 || dataFormat == 2 ? x->sizeAt(0) : x->sizeAt(1);
  const LongType nIn = dataFormat == 2 ? x->sizeAt(1) : x->sizeAt(2);
  const LongType nOut = Wx->sizeAt(-1) / 4;

  // inputs validations
  if (directionMode < 2) {  // no bidirectional

    // Wx validation
    if (Wx->rankOf() != 2 || Wx->sizeAt(0) != nIn)
    REQUIRE_TRUE(false, 0, "LSTM_LAYER operation: wrong shape of input weights, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({nIn, 4 * nOut}).c_str(), ShapeUtils::shapeAsString(Wx).c_str());
    // Wr validation
    if (Wr->rankOf() != 2 || Wr->sizeAt(0) != nOut || Wr->sizeAt(1) != 4 * nOut)
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER operation: wrong shape of recurrent weights, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({nOut, 4 * nOut}).c_str(), ShapeUtils::shapeAsString(Wr).c_str());
    // biases validation
    if (b != nullptr && (b->rankOf() != 1 || b->sizeAt(0) != 4 * nOut))
    REQUIRE_TRUE(false, 0, "LSTM_LAYER operation: wrong shape of biases, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({4 * nOut}).c_str(), ShapeUtils::shapeAsString(b).c_str());
    // initial output validation
    if (hI != nullptr && (hI->rankOf() != 2 || hI->sizeAt(0) != bS || hI->sizeAt(1) != nOut))
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER operation: wrong shape of initial output, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({bS, nOut}).c_str(), ShapeUtils::shapeAsString(hI).c_str());
    // initial cell  validation
    if (cI != nullptr && (cI->rankOf() != 2 || cI->sizeAt(0) != bS || cI->sizeAt(1) != nOut))
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER operation: wrong shape of initial cell state, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({bS, nOut}).c_str(), ShapeUtils::shapeAsString(cI).c_str());
    // peephole weights validation
    if (Wp != nullptr && (Wp->rankOf() != 1 || Wp->sizeAt(0) != 3 * nOut))
    REQUIRE_TRUE(false, 0, "LSTM_LAYER operation: wrong peephole weights, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({3 * nOut}).c_str(), ShapeUtils::shapeAsString(Wp).c_str());
  } else {  // bidirectional
    // Wx validation
    if (Wx->rankOf() != 3 || Wx->sizeAt(0) != 2 || Wx->sizeAt(1) != nIn)
    REQUIRE_TRUE(false, 0, "LSTM_LAYER operation: wrong shape of input weights, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({2, nIn, 4 * nOut}).c_str(), ShapeUtils::shapeAsString(Wx).c_str());
    // Wr validation
    if (Wr->rankOf() != 3 || Wr->sizeAt(0) != 2 || Wr->sizeAt(1) != nOut || Wr->sizeAt(2) != 4 * nOut)
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER operation: wrong shape of recurrent weights, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({2, nOut, 4 * nOut}).c_str(), ShapeUtils::shapeAsString(Wr).c_str());
    // biases validation
    if (b != nullptr && (b->rankOf() != 2 || b->sizeAt(0) != 2 || b->sizeAt(1) != 4 * nOut))
    REQUIRE_TRUE(false, 0, "LSTM_LAYER operation: wrong shape of biases, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({2, 4 * nOut}).c_str(), ShapeUtils::shapeAsString(b).c_str());
    // initial output validation
    if (hI != nullptr && (hI->rankOf() != 3 || hI->sizeAt(0) != 2 || hI->sizeAt(1) != bS || hI->sizeAt(2) != nOut))
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER operation: wrong shape of initial output, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({2, bS, nOut}).c_str(), ShapeUtils::shapeAsString(hI).c_str());
    // initial cell  validation
    if (cI != nullptr && (cI->rankOf() != 3 || cI->sizeAt(0) != 2 || cI->sizeAt(1) != bS || cI->sizeAt(2) != nOut))
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER operation: wrong shape of initial cell state, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({2, bS, nOut}).c_str(), ShapeUtils::shapeAsString(cI).c_str());
    // peephole weights validation
    if (Wp != nullptr && (Wp->rankOf() != 2 || Wp->sizeAt(0) != 2 || Wp->sizeAt(1) != 3 * nOut))
    REQUIRE_TRUE(false, 0, "LSTM_LAYER operation: wrong peephole weights, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({2, 3 * nOut}).c_str(), ShapeUtils::shapeAsString(Wp).c_str());
  }

  std::vector<double> params = {
      static_cast<double>(dataFormat), static_cast<double>(directionMode), static_cast<double>(cellClip),
      static_cast<double>(gateAct),    static_cast<double>(gateAlpha),     static_cast<double>(gateBeta),
      static_cast<double>(cellAct),    static_cast<double>(cellAlpha),     static_cast<double>(cellBeta),
      static_cast<double>(outAct),     static_cast<double>(outAlpha),      static_cast<double>(outBeta)};

#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN) && !defined(SD_TPU) && \
    defined(__aarch64__) && !(defined(HAVE_ONEDNN) && HAVE_ONEDNN)
  // Wave 145: Direct ARM64 NEON FP32 bS=1 LSTM/BiLSTM fast path in non-oneDNN CPU builds
  // (linux-arm64-compile, linux-arm64, macosx-arm64).
  if (bS == 1 && h != nullptr && seqLen == nullptr && Wp == nullptr && cellClip == 0.0 &&
      gateAct == 2 && cellAct == 0 && outAct == 0 &&
      x->dataType() == DataType::FLOAT32 && Wx->dataType() == DataType::FLOAT32 &&
      Wr->dataType() == DataType::FLOAT32 && h->dataType() == DataType::FLOAT32) {
    std::vector<NDArray*> inList = {x, Wx, Wr};
    if (b != nullptr) inList.push_back(b);
    if (hI != nullptr) inList.push_back(hI);
    if (cI != nullptr) inList.push_back(cI);
    std::vector<NDArray*> outList = {h};
    if (hL != nullptr) outList.push_back(hL);
    if (cL != nullptr) outList.push_back(cL);
    NDArray::preparePrimaryUse(outList, inList);
    if (sd::ops::platforms::tryRunCpuDirectF32LstmB1(
            x, Wx, Wr, b, hI, cI, static_cast<int>(directionMode), h, hL, cL, static_cast<int>(dataFormat))) {
      NDArray::registerPrimaryUse(outList, inList);
      return Status::OK;
    }
  }
#endif

  if (directionMode == 0) {  // forward

    helpers::lstmLayerTimeLoop(x, Wx, Wr, b, seqLen, hI, cI, Wp, params, true, h, hL, cL);
  } else if (directionMode == 1) {  // backward

    helpers::lstmLayerTimeLoop(x, Wx, Wr, b, seqLen, hI, cI, Wp, params, false, h, hL, cL);
  } else {  // bidirectional

    NDArray *WxFwd = (*Wx)({0, 1, 0, 0, 0, 0});
    NDArray *WxBwd = (*Wx)({1, 2, 0, 0, 0, 0});
    NDArray *WrFwd = (*Wr)({0, 1, 0, 0, 0, 0});
    NDArray *WrBwd = (*Wr)({1, 2, 0, 0, 0, 0});


    NDArray *WpFwd(nullptr), *WpBwd(nullptr), *bFwd(nullptr), *bBwd(nullptr), *hIFwd(nullptr), *hIBwd(nullptr),
        *cIFwd(nullptr), *cIBwd(nullptr), *hLFwd(nullptr), *hLBwd(nullptr), *cLFwd(nullptr), *cLBwd(nullptr),
        *hFwd(nullptr), *hBwd(nullptr);

    if (Wp) {
      WpFwd = (*Wp)({0, 1, 0, 0});
      WpBwd = (*Wp)({1, 2, 0, 0});
    }
    if (b) {
      bFwd = (*b)({0, 1, 0, 0});
      bBwd = (*b)({1, 2, 0, 0});
    }
    if (hI) {
      hIFwd = (*hI)({0, 1, 0, 0, 0, 0});
      hIBwd = (*hI)({1, 2, 0, 0, 0, 0});
    }
    if (cI) {
      cIFwd =(*cI)({0, 1, 0, 0, 0, 0});
      cIBwd = (*cI)({1, 2, 0, 0, 0, 0});
    }
    if (hL) {
      hLFwd = (*hL)({0, 1, 0, 0, 0, 0});
      hLBwd = (*hL)({1, 2, 0, 0, 0, 0});
    }
    if (cL) {
      cLFwd = (*cL)({0, 1, 0, 0, 0, 0});
      cLBwd = (*cL)({1, 2, 0, 0, 0, 0});
    }

    if (h) {
      if (directionMode == 2) {  // sum
        hFwd = h;
        // an array of its own (zeroed): NDArray(NDArray*, bool, context) wraps the other array's buffer, so the
        // backward pass overwrote the forward outputs and the sum doubled the backward ones
        hBwd = new NDArray(h->shapeInfo(), false, h->getContext());
      } else if (directionMode == 3) {  // concat
        hFwd = dataFormat <= 1 ? (*h)({0, 0, 0, 0, 0, nOut}) : (*h)({0, 0, 0, nOut, 0, 0});
        hBwd = dataFormat <= 1 ? (*h)({0, 0, 0, 0, nOut, 2 * nOut}) : (*h)({0, 0, nOut, 2 * nOut, 0, 0});
      } else {  // directionMode == 4
        hFwd = (*h)({0, 0, 0, 1, 0, 0, 0, 0});
        hBwd = (*h)({0, 0, 1, 2, 0, 0, 0, 0});
      }
    }

    helpers::lstmLayerTimeLoop(x, WxFwd, WrFwd, bFwd, seqLen, hIFwd, cIFwd, WpFwd, params, true, hFwd, hLFwd, cLFwd);
    helpers::lstmLayerTimeLoop(x, WxBwd, WrBwd, bBwd, seqLen, hIBwd, cIBwd, WpBwd, params, false, hBwd, hLBwd, cLBwd);

    if (h && directionMode == 2) *h += *hBwd;

    delete WpFwd;
    delete WpBwd;
    delete bFwd;
    delete bBwd;
    delete hIFwd;
    delete hIBwd;
    delete cIFwd;
    delete cIBwd;
    delete hLFwd;
    delete hLBwd;
    delete cLFwd;
    delete cLBwd;
    // hBwd is an array of its own in the sum mode (read by the `+=` above, asynchronously, so it is retired behind that
    // kernel on the op's stream) and a view of h in the other modes (deleteTemporary then deletes the view alone)
    MmulHelper::deleteTemporary(hBwd);
    delete WxFwd;
    delete WxBwd;
    delete WrFwd;
    delete WrBwd;
    if (hFwd != h) delete hFwd;
  }

  return Status::OK;
}

// lstmLayer/lstmLayer_bp admit ANY at every input (x, Wx, Wr, b, seqLen, hI,
// cI, Wp[, dLdh, dLdhL, dLdcL]) against a float-only output, but seqLen is a
// per-batch sequence length used as an index/mask, never as a value computed
// with the gates -- it must never be converted (helpers::lstmLayerTimeLoop[Bp]
// takes it straight through). Its position shifts with hasBiases (the only
// earlier optional input in the fixed x,Wx,Wr,b?,seqLen?,hI?,cI?,Wp? layout
// both ops share), so a fixed index list cannot express this; hence the
// OpDescriptor::ValueInputFn escape hatch instead of setValueInputs. See
// ADR-0131.
//
// lstmLayer_bp's seqLen gradient sits at the same position among its outputs
// as seqLen among its inputs. The body nullifies it (an index has a zero
// gradient), and the shape function gives it the gradients' joined floating
// type over the inputs this function names VALUE.
static bool lstmLayerValueInputs(int index, const std::vector<bool>& bArgs) {
  if (index < 3) return true;  // x, Wx, Wr: always present, always VALUE
  const bool hasBiases = bArgs.size() > 0 && bArgs[0];
  const bool hasSeqLen = bArgs.size() > 1 && bArgs[1];
  const int seqLenIndex = 3 + (hasBiases ? 1 : 0);
  if (hasSeqLen && index == seqLenIndex) return false;
  return true;  // b, hI, cI, Wp, and (on lstmLayer_bp) dLdh/dLdhL/dLdcL
}

DECLARE_TYPES(lstmLayer) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->setValueInputFn(&lstmLayerValueInputs);
}

DECLARE_SHAPE_FN(lstmLayer) {
  const auto dataFormat = INT_ARG(0);  // for unidirectional: 0 = [sL, bS, nIn], 1 = [bS, sL ,nIn], 2 = [bS, nIn, sL],
  // for bidirectional: 3 = [sL, 2, bS, nIn] (for ONNX)
  const auto directionMode = INT_ARG(1);  // direction: 0 = fwd, 1 = bwd, 2 = bidirectional sum, 3 = bidirectional
  // concat, 4 = bidirectional extra output dim

  REQUIRE_TRUE(block.numB() >= 8, 0,
               "LSTM_LAYER operation: 8 boolean arguments (hasBiases, hasSeqLen, hasInitH, hasInitC, hasPH, "
               "retFullSeq, retLastH, retLastC) are required, got %i", block.numB());
  const auto retFullSeq = B_ARG(5);  // indicates whether to return whole h {h_0, h_1, ... , h_sL-1}, if true, format
  // would be [sL,bS,nOut] (exact shape depends on dataFormat argument)
  const auto retLastH = B_ARG(6);    // indicates whether to return output at last time step only, in this case shape
  // would be [bS, nOut] (exact shape depends on dataFormat argument)
  const auto retLastC = B_ARG(7);  // indicates whether to return cells state at last time step only, in this case shape
  // would be [bS, nOut] (exact shape depends on dataFormat argument)

  auto xSI = inputShape->at(0);   // input
  auto WxSI = inputShape->at(1);  // input weights

  // evaluate dimensions
  const LongType sL = dataFormat == 3 ? shape::sizeAt(xSI, static_cast<LongType>(0)) : shape::sizeAt(xSI, static_cast<LongType>(dataFormat));
  const LongType bS = dataFormat == 1 || dataFormat == 2 ? shape::sizeAt(xSI, static_cast<LongType>(0)) : shape::sizeAt(xSI, static_cast<LongType>(1));
  const LongType nIn = dataFormat == 2 ? shape::sizeAt(xSI, static_cast<LongType>(1)) : shape::sizeAt(xSI, static_cast<LongType>(2));
  const LongType nOut = shape::sizeAt(WxSI, static_cast<LongType>(-1)) / 4;

  const DataType xDataType = ArrayOptions::dataType(xSI);
  DataType type;
  if (DataTypeUtils::isR(xDataType))
    type = xDataType;
  else
    type = FLOAT32;

  const char xOrder = shape::order(xSI);
  auto shapes = SHAPELIST();

  // evaluate h shape (output)
  if (retFullSeq) {
    std::vector<LongType> hShape;

    if (directionMode <= 2) {  // single direction or bidirectional with sum
      if (dataFormat == 0)
        hShape = {sL, bS, nOut};
      else if (dataFormat == 1)
        hShape = {bS, sL, nOut};
      else if (dataFormat == 2)
        hShape = {bS, nOut, sL};
    } else if (directionMode == 3) {  // bidirectional with concat

      if (dataFormat == 0)
        hShape = {sL, bS, 2 * nOut};
      else if (dataFormat == 1)
        hShape = {bS, sL, 2 * nOut};
      else if (dataFormat == 2)
        hShape = {bS, 2 * nOut, sL};
    } else {  // bidirectional with extra output dimension equal to 2
      hShape = {sL, 2, bS, nOut};
    }

    shapes->push_back(ConstantShapeHelper::getInstance().createShapeInfo(type, xOrder, hShape));
  }

  // evaluate hL shape (output at last step)
  if (retLastH) {
    std::vector<LongType> hLShape;

    if (directionMode < 2)
      hLShape = {bS, nOut};
    else
      hLShape = {2, bS, nOut};

    shapes->push_back(ConstantShapeHelper::getInstance().createShapeInfo(type, xOrder, hLShape));

    if (retLastC)  // cL and hL have same shapes
      shapes->push_back(shapes->at(shapes->size() - 1));
  }

  // evaluate cL shape (cell state at last step)
  if (retLastC && !retLastH) {
    std::vector<LongType> cLShape;

    if (directionMode < 2)
      cLShape = {bS, nOut};
    else
      cLShape = {2, bS, nOut};

    shapes->push_back(ConstantShapeHelper::getInstance().createShapeInfo(type, xOrder, cLShape));
  }

  return shapes;
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(lstmLayer_bp, 4, 1, false, 1, 5) {
  // equations (no peephole connections)
  // it  = σ(Wxi * xt  +  Wri * ht-1  +  bi)
  // ft  = σ(Wxf * xt  +  Wrf * ht-1  +  bf)
  // c't = tanh(Wxc * xt  +  Wrc * ht-1  +  bc)
  // ct  = ft ◦ ct-1 + it ◦ c't
  // ot  = σ(Wxo * xt  +  Wro * ht-1  +  bo)
  // ht  = ot ◦ tanh(ct)

  // equations (peephole connections are present)
  // it  = σ(Wxi * xt  +  Wri * ht-1  +  Wpi ◦ ct-1  +  bi)
  // ft  = σ(Wxf * xt  +  Wrf * ht-1  +  Wpf ◦ ct-1  +  bf)
  // c't = tanh(Wxc * xt  +  Wrc * ht-1  +  bc)
  // ct  = clip(ft ◦ ct-1 + it ◦ c't)
  // ot  = σ(Wxo * xt  +  Wro * ht-1  +  Wpo ◦ ct  +  bo)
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
  // 2) [bS, sL, nIn]  when dataFormat == 1
  // 3) [bS, nIn, sL]  when dataFormat == 2

  // *******
  // input weights Wx:
  // 1) [nIn, 4*nOut]    when directionMode <  2
  // 2) [2, nIn, 4*nOut] when directionMode >= 2

  // *******
  // recurrent weights Wr:
  // 1) [nOut, 4*nOut]    when directionMode <  2
  // 2) [2, nOut, 4*nOut] when directionMode >= 2

  // *******
  // peephole weights Wp, optional:
  // 1) [3*nOut]    when directionMode <  2
  // 2) [2, 3*nOut] when directionMode >= 2

  // *******
  // biases b, optional:
  // 1) [4*nOut]    when directionMode <  2
  // 2) [2, 4*nOut] when directionMode >= 2

  // *******
  // sequence length array seqLen, optional:
  // 1) [bS]

  // *******
  // initial output hI, optional:
  // 1) [bS, nOut]    when directionMode <  2
  // 2) [2, bS, nOut] when directionMode >= 2

  // *******
  // initial cell state cI (same shape as in hI), optional:
  // 1) [bS, nOut]    when directionMode <  2
  // 2) [2, bS, nOut] when directionMode >= 2

  // *******
  // gradient vs. output dLdh, optional:
  // 1) [sL, bS, nOut]    when directionMode <= 2 && dataFormat == 0
  // 2) [bS, sL, nOut]    when directionMode <= 2 && dataFormat == 1
  // 3) [bS, nOut, sL]    when directionMode <= 2 && dataFormat == 2
  // 4) [sL, bS, 2*nOut]  when directionMode == 3 && dataFormat == 0
  // 5) [bS, sL, 2*nOut]  when directionMode == 3 && dataFormat == 1
  // 6) [bS, 2*nOut, sL]  when directionMode == 3 && dataFormat == 2
  // 7) [sL, 2, bS, nOut] when directionMode == 4 && dataFormat == 3

  // *******
  // gradient vs output at last time step dLdhL, optional:
  // 1) [bS, nOut]    when directionMode <  2
  // 2) [2, bS, nOut] when directionMode >= 2

  // *******
  // gradient vs cell state at last time step dLdcL(same shape as in dLdhL), optional:
  // 1) [bS, nOut]    when directionMode <  2
  // 2) [2, bS, nOut] when directionMode >= 2

  //     OUTPUTS:

  // *******
  // gradient vs. input dLdx:
  // 1) [sL, bS, nIn]  when dataFormat == 0
  // 2) [bS, sL, nIn]  when dataFormat == 1
  // 3) [bS, nIn, sL]  when dataFormat == 2

  // *******
  // gradient vs. input weights dLdWx:
  // 1) [nIn, 4*nOut]    when directionMode <  2
  // 2) [2, nIn, 4*nOut] when directionMode >= 2

  // *******
  // gradient vs. recurrent weights dLdWr:
  // 1) [nOut, 4*nOut]    when directionMode <  2
  // 2) [2, nOut, 4*nOut] when directionMode >= 2

  // *******
  // gradient vs. peephole weights dLdWp, optional:
  // 1) [3*nOut]    when directionMode <  2
  // 2) [2, 3*nOut] when directionMode >= 2

  // *******
  // gradient vs. biases dLdb, optional:
  // 1) [4*nOut]    when directionMode <  2
  // 2) [2, 4*nOut] when directionMode >= 2

  // gradient vs. sequence length array dLdsL, optional (do not calculate it!!!):
  // 1) [bS] always

  // *******
  // gradient vs. initial output dLdhI, optional:
  // 1) [bS, nOut]    when directionMode <  2
  // 2) [2, bS, nOut] when directionMode >= 2

  // *******
  // gradient vs. initial cell state dLdcI (same shape as in dLdhI), optional:
  // 1) [bS, nOut]    when directionMode <  2
  // 2) [2, bS, nOut] when directionMode >= 2

  // !!! dimension 4*nOut implies order it, ft, c't, ot
  // !!! dimension 3*nOut implies order it, ft, ot

  const auto dataFormat = INT_ARG(0);  // for unidirectional: 0 = [sL, bS, nIn], 1 = [bS, sL ,nIn], 2 = [bS, nIn, sL],
  // for bidirectional: 3 = [sL, bS, nIn] && [sL, 2, bS, nOut] (for ONNX)
  const auto directionMode = INT_ARG(1);
  // direction: 0 = fwd, 1 = bwd, 2 = bidirectional sum, 3 = bidirectional concat, 4 = bidirectional
  // extra output dim (in conjunction with format dataFormat = 3)

  // integer numbers corresponding to activations: 0=tanh, 1=relu, 2=sigmoid, 3=affine, 4=leaky relu, 5= thresholded
  // relu, 6=scaled tanh, 7=hard sigmoid, 8=ELU, 9=softsign, 10=softplus
  const auto gateAct = INT_ARG(2);  // activation for input (i), forget (f) and output (o) gates
  const auto cellAct = INT_ARG(3);  // activation for cell state (c)
  const auto outAct = INT_ARG(4);   // activation for output (h)

  REQUIRE_TRUE(block.numB() >= 8, 0,
               "LSTM_LAYER_BP operation: 8 boolean arguments (hasBiases, hasSeqLen, hasInitH, hasInitC, hasPH, "
               "retFullSeq, retLastH, retLastC) are required, got %i", block.numB());
  const auto hasBiases = B_ARG(0);   // indicates whether biases array is provided
  const auto hasSeqLen = B_ARG(1);   // indicates whether seqLen array is provided
  const auto hasInitH = B_ARG(2);    // indicates whether initial output is provided
  const auto hasInitC = B_ARG(3);    // indicates whether initial cell state is provided
  const auto hasPH = B_ARG(4);       // indicates whether peephole connections are present
  const auto retFullSeq = B_ARG(5);  // indicates whether gradient vs. outputs is given for whole time sequence dLdh
  // {dLdh_0, dLdh_1, ... , dLdh_sL-1}
  const auto retLastH = B_ARG(6);    // indicates whether gradient vs. output at last time step (dLdhL) is given
  const auto retLastC = B_ARG(7);    // indicates whether gradient vs. cell state at last time step (dLdcL) is given

  const auto gateActHasAlpha = kernelspec::recurrentActivationReadsAlpha(gateAct);
  const auto cellActHasAlpha = kernelspec::recurrentActivationReadsAlpha(cellAct);
  const auto outActHasAlpha = kernelspec::recurrentActivationReadsAlpha(outAct);
  const auto gateActHasBeta = kernelspec::recurrentActivationReadsBeta(gateAct);
  const auto cellActHasBeta = kernelspec::recurrentActivationReadsBeta(cellAct);
  const auto outActHasBeta = kernelspec::recurrentActivationReadsBeta(outAct);
  constexpr int hardSigmoid = kernelspec::recurrentActivationId(kernelspec::RecurrentActivationId::HARD_SIGMOID);

  // Match forward decoding exactly, including omitted legacy HardSigmoid pairs.
  const LongType legacyNumT = 1 + gateActHasAlpha + gateActHasBeta + cellActHasAlpha + cellActHasBeta +
                             outActHasAlpha + outActHasBeta;
  const LongType hardSigmoidNumT =
      2 * ((gateAct == hardSigmoid) + (cellAct == hardSigmoid) + (outAct == hardSigmoid));
  const bool hasHardSigmoidParams = hardSigmoidNumT != 0 && block.numT() == legacyNumT + hardSigmoidNumT;
  REQUIRE_TRUE(hardSigmoidNumT == 0 || block.numT() == legacyNumT || hasHardSigmoidParams, 0,
               "LSTM_LAYER_BP operation: supply either no HardSigmoid parameters or alpha/beta for every "
               "HardSigmoid activation !");

  LongType count = 1;
  const auto cellClip = T_ARG(0);  // cell clipping value, if it = 0 then do not apply clipping
  const auto gateAlpha = gateAct == hardSigmoid ? (hasHardSigmoidParams ? T_ARG(count++) : 0.2) :
                                      (gateActHasAlpha ? T_ARG(count++) : 0);
  const auto gateBeta = gateAct == hardSigmoid ? (hasHardSigmoidParams ? T_ARG(count++) : 0.5) :
                                     (gateActHasBeta ? T_ARG(count++) : 0);
  const auto cellAlpha = cellAct == hardSigmoid ? (hasHardSigmoidParams ? T_ARG(count++) : 0.2) :
                                      (cellActHasAlpha ? T_ARG(count++) : 0);
  const auto cellBeta = cellAct == hardSigmoid ? (hasHardSigmoidParams ? T_ARG(count++) : 0.5) :
                                     (cellActHasBeta ? T_ARG(count++) : 0);
  const auto outAlpha = outAct == hardSigmoid ? (hasHardSigmoidParams ? T_ARG(count++) : 0.2) :
                                    (outActHasAlpha ? T_ARG(count++) : 0);
  const auto outBeta = outAct == hardSigmoid ? (hasHardSigmoidParams ? T_ARG(count++) : 0.5) :
                                   (outActHasBeta ? T_ARG(count++) : 0);

  REQUIRE_TRUE(dataFormat < 3 || (dataFormat == 3 && directionMode == 4), 0,
               "LSTM_LAYER_BP operation: if argument dataFormat = 3, then directionMode = 4, but got dataFormat = %i "
               "and directionMode = %i instead !",
               dataFormat, directionMode);
  REQUIRE_TRUE(cellClip >= 0, 0, "LSTM_LAYER_BP operation: cell clipping value should be nonnegative (>=0) !");
  REQUIRE_TRUE(
      retFullSeq || retLastH || retLastC, 0,
      "LSTM_LAYER_BP operation: please specify at least one of three input gradient arrays: dLdh, dLdhL or dLdcL !");

  const auto x = INPUT_VARIABLE(0);   // input
  const auto Wx = INPUT_VARIABLE(1);  // input weights
  const auto Wr = INPUT_VARIABLE(2);  // recurrent weights

  // evaluate dimensions
  const LongType sL = dataFormat == 3 ? x->sizeAt(0) : x->sizeAt(dataFormat);
  const LongType bS = dataFormat == 1 || dataFormat == 2 ? x->sizeAt(0) : x->sizeAt(1);
  const LongType nIn = dataFormat == 2 ? x->sizeAt(1) : x->sizeAt(2);
  const LongType nOut = Wx->sizeAt(-1) / 4;

  // continue with input
  count = 3;
  const auto b = hasBiases ? INPUT_VARIABLE(count++) : nullptr;       // biases
  const auto seqLen = hasSeqLen ? INPUT_VARIABLE(count++) : nullptr;  // seqLen vector
  const auto hI = hasInitH ? INPUT_VARIABLE(count++) : nullptr;       // initial output
  const auto cI = hasInitC ? INPUT_VARIABLE(count++) : nullptr;       // initial cell state
  const auto Wp = hasPH ? INPUT_VARIABLE(count++) : nullptr;          // peephole weights

  NDArray *dLdh = nullptr;
  NDArray *dLdhL = nullptr;
  NDArray *dLdcL = nullptr;
  LstmLayerBpTemporaries temporaries;
  std::vector<LongType> expdLdhShape;
  // gradient vs. output
  if (retFullSeq) {
    int factor = directionMode <= 2 ? 1 : 2;
    if (dataFormat == 0)
      expdLdhShape = std::vector<LongType>{sL, bS, factor * nOut};
    else if (dataFormat == 1)
      expdLdhShape = std::vector<LongType>{bS, sL, factor * nOut};
    else if (dataFormat == 2)
      expdLdhShape = std::vector<LongType>{bS, factor * nOut, sL};
    else
      expdLdhShape = std::vector<LongType>{sL, 2, bS, nOut};

    dLdh = INPUT_VARIABLE(count++);
    if (dLdh->isScalar()) {
      temporaries.dLdh = NDArrayFactory::valueOf(expdLdhShape, *dLdh, x->ordering());
      dLdh = temporaries.dLdh;
    }
  }
  // gradient vs. output at last time step
  if (retLastH) {
    dLdhL = INPUT_VARIABLE(count++);
    if (dLdhL->isScalar()) {
      std::vector<sd::LongType> shape =  directionMode < 2 ? std::vector<LongType>{bS, nOut} : std::vector<LongType>{2, bS, nOut};
      temporaries.dLdhL = NDArrayFactory::valueOf(shape, *dLdhL, x->ordering());
      // refresh
      dLdhL = temporaries.dLdhL;
    }
  }
  // gradient vs. cell state at last time step
  if (retLastC) {
    dLdcL = INPUT_VARIABLE(count++);
    if (dLdcL->isScalar()) {
      std::vector<sd::LongType> shape = directionMode < 2 ? std::vector<LongType>{bS, nOut} : std::vector<LongType>{2, bS, nOut};
      temporaries.dLdcL = NDArrayFactory::valueOf(shape, *dLdcL, x->ordering());
      // refresh
      dLdcL = temporaries.dLdcL;
    }
  }

  // The VALUE inputs arrive in their widen-only floating join (OpDescriptor::valueInputComputeType /
  // ValueInputDtypeGuard), x's type now, and any floating gradient narrower than that join is already staged by
  // ValueInputDtypeGuard; ValueInputStage remains a zero-cost no-op for already-staged gradients and handles any
  // remaining non-fastpath VariableSpace callers. A staged gradient the helper accumulates into starts at zero.
  helpers::ValueInputStage stage(x->dataType(), block.launchContext());
  auto accumulated = [&stage](NDArray* out) -> NDArray* {
    NDArray* staged = stage.output(out);
    if (staged != out) staged->nullify();
    return staged;
  };
  count = 3;
  auto dLdx = stage.output(OUTPUT_VARIABLE(0));                             // gradient vs. input
  auto dLdWx = accumulated(OUTPUT_NULLIFIED(1));                            // gradient vs. input weights
  auto dLdWr = accumulated(OUTPUT_NULLIFIED(2));                            // gradient vs. recurrent weights
  auto dLdb = hasBiases ? accumulated(OUTPUT_NULLIFIED(count++)) : nullptr;  // gradient vs. biases
  // gradient vs. seqLen: an index, so zero. Read as an input before, which left this output unwritten.
  auto dLdsL = hasSeqLen ? OUTPUT_NULLIFIED(count++) : nullptr;
  auto dLdhI = hasInitH ? accumulated(OUTPUT_NULLIFIED(count++)) : nullptr;  // gradient vs. initial output
  auto dLdcI = hasInitC ? accumulated(OUTPUT_NULLIFIED(count++)) : nullptr;  // gradient vs. initial cell state
  auto dLdWp = hasPH ? accumulated(OUTPUT_NULLIFIED(count)) : nullptr;       // gradient vs. peephole weights

  // inputs validations
  if (directionMode < 2) {  // no bidirectional

    // Wx validation
    if (Wx->rankOf() != 2 || Wx->sizeAt(0) != nIn)
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER_BP operation: wrong shape of input weights, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({nIn, 4 * nOut}).c_str(), ShapeUtils::shapeAsString(Wx).c_str());
    // Wr validation
    if (Wr->rankOf() != 2 || Wr->sizeAt(0) != nOut || Wr->sizeAt(1) != 4 * nOut)
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER_BP operation: wrong shape of recurrent weights, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({nOut, 4 * nOut}).c_str(), ShapeUtils::shapeAsString(Wr).c_str());
    // biases validation
    if (b != nullptr && (b->rankOf() != 1 || b->sizeAt(0) != 4 * nOut))
    REQUIRE_TRUE(false, 0, "LSTM_LAYER_BP operation: wrong shape of biases, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({4 * nOut}).c_str(), ShapeUtils::shapeAsString(b).c_str());
    // initial output validation
    if (hI != nullptr && (hI->rankOf() != 2 || hI->sizeAt(0) != bS || hI->sizeAt(1) != nOut))
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER_BP operation: wrong shape of initial output, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({bS, nOut}).c_str(), ShapeUtils::shapeAsString(hI).c_str());
    // initial cell  validation
    if (cI != nullptr && (cI->rankOf() != 2 || cI->sizeAt(0) != bS || cI->sizeAt(1) != nOut))
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER_BP operation: wrong shape of initial cell state, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({bS, nOut}).c_str(), ShapeUtils::shapeAsString(cI).c_str());
    // peephole weights validation
    if (Wp != nullptr && (Wp->rankOf() != 1 || Wp->sizeAt(0) != 3 * nOut))
    REQUIRE_TRUE(false, 0, "LSTM_LAYER_BP operation: wrong peephole weights, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({3 * nOut}).c_str(), ShapeUtils::shapeAsString(Wp).c_str());
    // gradient vs. output at last time step validation
    if (dLdhL != nullptr && (dLdhL->rankOf() != 2 || dLdhL->sizeAt(0) != bS || dLdhL->sizeAt(1) != nOut))
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER_BP operation: wrong shape of gradient vs. output at last time step, expected is %s, but "
                 "got %s instead !",
                 ShapeUtils::shapeAsString({bS, nOut}).c_str(), ShapeUtils::shapeAsString(dLdhL).c_str());
    // gradient vs. cell state at last time step validation
    if (dLdcL != nullptr && (dLdcL->rankOf() != 2 || dLdcL->sizeAt(0) != bS || dLdcL->sizeAt(1) != nOut))
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER_BP operation: wrong shape of gradient vs. cell state at last time, expected is %s, but "
                 "got %s instead !",
                 ShapeUtils::shapeAsString({bS, nOut}).c_str(), ShapeUtils::shapeAsString(dLdcL).c_str());
  } else {  // bidirectional
    // Wx validation
    if (Wx->rankOf() != 3 || Wx->sizeAt(0) != 2 || Wx->sizeAt(1) != nIn)
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER_BP operation: wrong shape of input weights, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({2, nIn, 4 * nOut}).c_str(), ShapeUtils::shapeAsString(Wx).c_str());
    // Wr validation
    if (Wr->rankOf() != 3 || Wr->sizeAt(0) != 2 || Wr->sizeAt(1) != nOut || Wr->sizeAt(2) != 4 * nOut)
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER_BP operation: wrong shape of recurrent weights, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({2, nOut, 4 * nOut}).c_str(), ShapeUtils::shapeAsString(Wr).c_str());
    // biases validation
    if (b != nullptr && (b->rankOf() != 2 || b->sizeAt(0) != 2 || b->sizeAt(1) != 4 * nOut))
    REQUIRE_TRUE(false, 0, "LSTM_LAYER_BP operation: wrong shape of biases, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({2, 4 * nOut}).c_str(), ShapeUtils::shapeAsString(b).c_str());
    // initial output validation
    if (hI != nullptr && (hI->rankOf() != 3 || hI->sizeAt(0) != 2 || hI->sizeAt(1) != bS || hI->sizeAt(2) != nOut))
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER_BP operation: wrong shape of initial output, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({2, bS, nOut}).c_str(), ShapeUtils::shapeAsString(hI).c_str());
    // initial cell  validation
    if (cI != nullptr && (cI->rankOf() != 3 || cI->sizeAt(0) != 2 || cI->sizeAt(1) != bS || cI->sizeAt(2) != nOut))
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER_BP operation: wrong shape of initial cell state, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({2, bS, nOut}).c_str(), ShapeUtils::shapeAsString(cI).c_str());
    // peephole weights validation
    if (Wp != nullptr && (Wp->rankOf() != 2 || Wp->sizeAt(0) != 2 || Wp->sizeAt(1) != 3 * nOut))
    REQUIRE_TRUE(false, 0, "LSTM_LAYER_BP operation: wrong peephole weights, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({2, 3 * nOut}).c_str(), ShapeUtils::shapeAsString(Wp).c_str());
    // gradient vs. output at last time step validation
    if (dLdhL != nullptr &&
        (dLdhL->rankOf() != 3 || dLdhL->sizeAt(0) != 2 || dLdhL->sizeAt(1) != bS || dLdhL->sizeAt(2) != nOut))
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER_BP operation: wrong shape of gradient vs. output at last time step, expected is %s, but "
                 "got %s instead !",
                 ShapeUtils::shapeAsString({2, bS, nOut}).c_str(), ShapeUtils::shapeAsString(dLdhL).c_str());
    // gradient vs. cell state at last time step validation
    if (dLdcL != nullptr &&
        (dLdcL->rankOf() != 3 || dLdcL->sizeAt(0) != 2 || dLdcL->sizeAt(1) != bS || dLdcL->sizeAt(2) != nOut))
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER_BP operation: wrong shape of gradient vs. cell state at last time, expected is %s, but "
                 "got %s instead !",
                 ShapeUtils::shapeAsString({2, bS, nOut}).c_str(), ShapeUtils::shapeAsString(dLdcL).c_str());
  }

  // gradient vs. output  validation
  if (dLdh) {
    REQUIRE_TRUE(
        dLdh->isSameShape(expdLdhShape), 0,
        "LSTM_LAYER_CELL_BP operation: wrong shape of gradient vs. output, expected is %s, but got %s instead !",
        ShapeUtils::shapeAsString(expdLdhShape).c_str(), ShapeUtils::shapeAsString(dLdh).c_str());
  }

  std::vector<double> params = {
      static_cast<double>(dataFormat), static_cast<double>(directionMode), static_cast<double>(cellClip),
      static_cast<double>(gateAct),    static_cast<double>(gateAlpha),     static_cast<double>(gateBeta),
      static_cast<double>(cellAct),    static_cast<double>(cellAlpha),     static_cast<double>(cellBeta),
      static_cast<double>(outAct),     static_cast<double>(outAlpha),      static_cast<double>(outBeta)};

  if (directionMode == 0) {  // forward

    helpers::lstmLayerTimeLoopBp(x, Wx, Wr, b, seqLen, hI, cI, Wp, dLdh, dLdhL, dLdcL, params, true, dLdx, dLdWx, dLdWr,
                                 dLdb, dLdhI, dLdcI, dLdWp);

  } else if (directionMode == 1) {  // backward

    helpers::lstmLayerTimeLoopBp(x, Wx, Wr, b, seqLen, hI, cI, Wp, dLdh, dLdhL, dLdcL, params, false, dLdx, dLdWx,
                                 dLdWr, dLdb, dLdhI, dLdcI, dLdWp);

  } else {  // bidirectional

    NDArray *WxFwd = (*Wx)({0, 1, 0, 0, 0, 0});
    NDArray *WxBwd = (*Wx)({1, 2, 0, 0, 0, 0});
    NDArray *dLdWxFwd = (*dLdWx)({0, 1, 0, 0, 0, 0});
    NDArray *dLdWxBwd = (*dLdWx)({1, 2, 0, 0, 0, 0});

    NDArray *WrFwd = (*Wr)({0, 1, 0, 0, 0, 0});
    NDArray *WrBwd = (*Wr)({1, 2, 0, 0, 0, 0});
    NDArray *dLdWrFwd = (*dLdWr)({0, 1, 0, 0, 0, 0});
    NDArray *dLdWrBwd = (*dLdWr)({1, 2, 0, 0, 0, 0});



    NDArray *WpFwd(nullptr), *WpBwd(nullptr), *bFwd(nullptr), *bBwd(nullptr), *hIFwd(nullptr), *hIBwd(nullptr),
        *cIFwd(nullptr), *cIBwd(nullptr), *dLdhFwd(nullptr), *dLdhBwd(nullptr), *dLdhLFwd(nullptr), *dLdhLBwd(nullptr),
        *dLdcLFwd(nullptr), *dLdcLBwd(nullptr), *dLdWpFwd(nullptr), *dLdWpBwd(nullptr), *dLdbFwd(nullptr),
        *dLdbBwd(nullptr), *dLdhIFwd(nullptr), *dLdhIBwd(nullptr), *dLdcIFwd(nullptr), *dLdcIBwd(nullptr);

    if (Wp) {
      WpFwd = (*Wp)({0, 1, 0, 0});
      WpBwd = (*Wp)({1, 2, 0, 0});
      dLdWpFwd = (*dLdWp)({0, 1, 0, 0});
      dLdWpBwd = (*dLdWp)({1, 2, 0, 0});
    }
    if (b) {
      bFwd = (*b)({0, 1, 0, 0});
      bBwd = (*b)({1, 2, 0, 0});
      dLdbFwd = (*dLdb)({0, 1, 0, 0});
      dLdbBwd = (*dLdb)({1, 2, 0, 0});
    }
    if (hI) {
      hIFwd = (*hI)({0, 1, 0, 0, 0, 0});
      hIBwd = (*hI)({1, 2, 0, 0, 0, 0});
      dLdhIFwd = (*dLdhI)({0, 1, 0, 0, 0, 0});
      dLdhIBwd = (*dLdhI)({1, 2, 0, 0, 0, 0});
    }
    if (cI) {
      cIFwd = (*cI)({0, 1, 0, 0, 0, 0});
      cIBwd = (*cI)({1, 2, 0, 0, 0, 0});
      dLdcIFwd = (*dLdcI)({0, 1, 0, 0, 0, 0});
      dLdcIBwd = (*dLdcI)({1, 2, 0, 0, 0, 0});
    }
    if (dLdhL) {
      dLdhLFwd = (*dLdhL)({0, 1, 0, 0, 0, 0});
      dLdhLBwd = (*dLdhL)({1, 2, 0, 0, 0, 0});
    }
    if (dLdcL) {
      dLdcLFwd = (*dLdcL)({0, 1, 0, 0, 0, 0});
      dLdcLBwd = (*dLdcL)({1, 2, 0, 0, 0, 0});
    }

    if (dLdh) {
      if (directionMode == 2) {  // sum
        dLdhFwd = dLdh;
        dLdhBwd = dLdh;
      } else if (directionMode == 3) {  // concat
        dLdhFwd = dataFormat <= 1 ? (*dLdh)({0, 0, 0, 0, 0, nOut}) : (*dLdh)({0, 0, 0, nOut, 0, 0});
        dLdhBwd = dataFormat <= 1 ? (*dLdh)({0, 0, 0, 0, nOut, 2 * nOut})
                                              : (*dLdh)({0, 0, nOut, 2 * nOut, 0, 0});
      } else {  // directionMode == 4
        dLdhFwd = (*dLdh)({0, 0, 0, 1, 0, 0, 0, 0});
        dLdhBwd = (*dLdh)({0, 0, 1, 2, 0, 0, 0, 0});
      }
    }



    NDArray *dLdxBwd = dLdx->ulike();

    helpers::lstmLayerTimeLoopBp(x, WxFwd, WrFwd, bFwd, seqLen, hIFwd, cIFwd, WpFwd, dLdhFwd, dLdhLFwd, dLdcLFwd,
                                 params, true, dLdx,dLdWxFwd, dLdWrFwd, dLdbFwd, dLdhIFwd, dLdcIFwd, dLdWpFwd);
    helpers::lstmLayerTimeLoopBp(x, WxBwd, WrBwd, bBwd, seqLen, hIBwd, cIBwd, WpBwd, dLdhBwd, dLdhLBwd, dLdcLBwd,
                                 params, false, dLdxBwd, dLdWxBwd, dLdWrBwd, dLdbBwd, dLdhIBwd, dLdcIBwd, dLdWpBwd);

    *dLdx += *dLdxBwd;
    // dLdxBwd is an array of its own that the `+=` above reads asynchronously: retired behind it on the op's stream
    // (it was never freed at all before)
    MmulHelper::deleteTemporary(dLdxBwd);

    delete WpFwd;
    delete WpBwd;
    delete bFwd;
    delete bBwd;
    delete hIFwd;
    delete hIBwd;
    delete cIFwd;
    delete cIBwd;
    delete dLdhLFwd;
    delete dLdhLBwd;
    delete dLdcLFwd;
    delete dLdcLBwd;
    delete dLdWpFwd;
    delete dLdWpBwd;
    delete dLdbFwd;
    delete dLdbBwd;
    delete dLdhIFwd;
    delete dLdhIBwd;
    delete dLdcIFwd;
    delete dLdcIBwd;
    delete WxFwd;
    delete WxBwd;
    delete dLdWxFwd;
    delete dLdWxBwd;

    delete dLdWrBwd;
    delete WrFwd;
    delete WrBwd;
    delete dLdWrFwd;
    if (!(dLdh && directionMode == 2)) {
      delete dLdhFwd;
      delete dLdhBwd;
    }

  }

  stage.commit();
  return Status::OK;
}

DECLARE_TYPES(lstmLayer_bp) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->setValueInputFn(&lstmLayerValueInputs);
}

DECLARE_SHAPE_FN(lstmLayer_bp) {
  REQUIRE_TRUE(block.numB() >= 5, 0,
               "LSTM_LAYER_BP operation: the boolean arguments hasBiases, hasSeqLen, hasInitH, hasInitC and hasPH "
               "are required, got %i", block.numB());
  const auto hasBiases = B_ARG(0);  // indicates whether biases array is provided
  const auto hasSeqLen = B_ARG(1);  // indicates whether seqLen array is provided
  const auto hasInitH = B_ARG(2);   // indicates whether initial output is provided
  const auto hasInitC = B_ARG(3);   // indicates whether initial cell state is provided
  const auto hasPH = B_ARG(4);      // indicates whether peephole connections are present

  int count = 3;
  auto xSI = inputShape->at(0);                                                  // input
  auto WxSI = inputShape->at(1);                                                 // input weights
  auto WrSI = inputShape->at(2);                                                 // recurrent weights
  LongType* const bSI = hasBiases ? inputShape->at(count++) : nullptr;           // biases
  LongType* const seqLenSI = hasSeqLen ? inputShape->at(count++) : nullptr;      // seqLen vector
  LongType* const hISI = hasInitH ? inputShape->at(count++) : nullptr;           // initial output
  LongType* const cISI = hasInitC ? inputShape->at(count++) : nullptr;           // initial cell state
  LongType* const WpSI = hasPH ? inputShape->at(count++) : nullptr;              // peephole weights

  // Widen only (widened_gradient_operands.h): each gradient keeps its operand's shape info and type, as before, when
  // that type is floating; the gradient of an integer or bool operand (seqLen's, zero, among them) has the joined
  // floating type of the VALUE inputs (lstmLayerValueInputs: every input but seqLen). The call converts the value
  // inputs to their floating join before the body runs (OP_TRAIT_STAGED_FLOAT_OUTPUT), so an integer x computes in it.
  std::vector<DataType> valueTypes;
  for (int i = 0; i < static_cast<int>(inputShape->size()); i++)
    if (lstmLayerValueInputs(i, *block.getBArguments())) valueTypes.push_back(ArrayOptions::dataType(inputShape->at(i)));
  const DataType joined = joinedFloatingOutputType(*this->getOpDescriptor(), valueTypes);
  auto gradientOf = [&](LongType* operand) -> LongType* {
    const DataType own = ArrayOptions::dataType(operand);
    const DataType type = helpers::widenedGradientType(own, joined);
    return type == own ? operand : ConstantShapeHelper::getInstance().createShapeInfo(type, operand);
  };

  auto outShapes = SHAPELIST(gradientOf(xSI), gradientOf(WxSI), gradientOf(WrSI));

  if (bSI != nullptr) {
    outShapes->push_back(gradientOf(bSI));
  }
  if (seqLenSI != nullptr) {
    outShapes->push_back(gradientOf(seqLenSI));
  }
  if (hISI != nullptr) {
    outShapes->push_back(gradientOf(hISI));
  }
  if (cISI != nullptr) {
    outShapes->push_back(gradientOf(cISI));
  }

  if (WpSI != nullptr) {
    outShapes->push_back(gradientOf(WpSI));
  }

  return outShapes;
}

}  // namespace ops
}  // namespace sd

#endif
