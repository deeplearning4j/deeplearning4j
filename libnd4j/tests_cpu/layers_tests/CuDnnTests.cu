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
// @author raver119@gmail.com
//
// ADR-0159 / ADR-0184: cuDNN is a delegation backend (a vendor op list plus automatic translation,
// platform/cudnn/cudnnOps.cu). The hand-written PLATFORM_<op>_ENGINE_CUDA classes this file used to instantiate and call
// are retired, so every case runs the op the way a caller does, ops::<op>::execute. DeclarableOp::execute dispatches
// through KernelDispatchHelper: a call the cuDNN DerivedDelegationHelper on ENGINE_CUDA admits goes to cuDNN, any other
// call runs the native body. Admission is read through the one API dispatch itself uses,
// KernelDispatchHelper::shouldUseHelper; the numeric comparisons keep the tolerances the helper-class cases had.
//
#include <config.h>
#include <array/NDArrayFactory.h>
#include <execution/Engine.h>
#include <helpers/KernelSelectionEnvironment.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/Environment.h>
#include <system/env_functions.h>

#include <cmath>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include "testlayers.h"

using namespace sd;

class CuDnnTests : public NDArrayTests {
 public:
};

namespace {

NDArray integers(std::vector<LongType> shape, std::vector<double> values, DataType dtype) {
  return NDArray('c', shape, values, dtype, LaunchContext::defaultContext());
}

NDArray zeros(std::vector<LongType> shape, DataType dtype) {
  return NDArray('c', shape, dtype, LaunchContext::defaultContext());
}

// |native - delegated| <= atol + rtol * |native|, element by element.
void expectClose(NDArray &native, NDArray &delegated, double atol, double rtol, const std::string &what) {
  ASSERT_TRUE(native.isSameShape(delegated)) << what;
  for (LongType i = 0; i < native.lengthOf(); ++i) {
    const double expected = native.e<double>(i);
    const double actual = delegated.e<double>(i);
    ASSERT_TRUE(std::isfinite(actual)) << what << " element " << i;
    EXPECT_LE(std::fabs(expected - actual), atol + rtol * std::fabs(expected))
        << what << " element " << i << ": native " << expected << ", delegated " << actual;
  }
}

// Native runs with helpers disallowed on its own context, on the default launch context (the test's current device).
void runNative(ops::DeclarableOp &op, Context &ctx) {
  ctx.allowHelpers(false);
  ASSERT_EQ(sd::Status::OK, op.execute(&ctx));
}

struct Layout {
  char order;
  std::vector<LongType> shape;
  std::vector<LongType> strides;
};

Layout layoutOf(NDArray &array) {
  Layout layout{array.ordering(), {}, {}};
  for (int i = 0; i < array.rankOf(); ++i) {
    layout.shape.push_back(array.sizeAt(i));
    layout.strides.push_back(array.strideAt(i));
  }
  return layout;
}

void expectSameLayout(const Layout &before, NDArray &after, const std::string &what) {
  const Layout now = layoutOf(after);
  EXPECT_EQ(before.order, now.order) << what;
  EXPECT_EQ(before.shape, now.shape) << what;
  EXPECT_EQ(before.strides, now.strides) << what;
}

std::vector<double> valuesOf(NDArray &array) {
  std::vector<double> values(static_cast<size_t>(array.lengthOf()));
  for (LongType i = 0; i < array.lengthOf(); ++i) values[static_cast<size_t>(i)] = array.e<double>(i);
  return values;
}

}  // namespace

#if defined(HAVE_CUDNN) && HAVE_CUDNN
namespace {

// Deterministic sign-mixed values; distinct phases keep x, states, weights and biases different from each other.
NDArray patterned(std::vector<LongType> shape, DataType dtype, double phase, double scale) {
  LongType length = 1;
  for (auto extent : shape) length *= extent;
  std::vector<double> data(static_cast<size_t>(length));
  for (LongType i = 0; i < length; ++i)
    data[static_cast<size_t>(i)] = scale * std::sin(0.61 * static_cast<double>(i) + phase);
  return NDArray('c', shape, data, dtype, LaunchContext::defaultContext());
}

// fp16 data with FLOAT accumulation on the cuDNN side; native accumulates per its own kernels.
constexpr double kHalfAtol = 2e-2;
constexpr double kHalfRtol = 2e-2;

// A delegated call runs the way every caller's does: execute. The dispatcher hands it to the cuDNN helper on ENGINE_CUDA
// when the call is admitted. Admission is asked first, through the API dispatch itself uses, so the comparison with
// native can never be native against native by accident: a call cuDNN declines (or a process that has helpers switched
// off) fails here instead of passing vacuously.
void runDelegated(ops::DeclarableOp &op, Context &ctx, const std::string &what) {
  ASSERT_TRUE(ctx.helpersAllowed() && sd::env_helpersAllowed()) << what << ": helpers are disabled for this call";
  ASSERT_TRUE(ops::platforms::KernelDispatchHelper::shouldUseHelper(&op, ctx))
      << what << ": the cuDNN delegation backend did not admit the call";
  ASSERT_EQ(sd::Status::OK, op.execute(&ctx)) << what;
}


}  // namespace
#endif

// The retired PLATFORM_<op>_ENGINE_CUDA instantiations proved every cuDNN helper was still linked into the binary. The
// evidence is now the registry: cudnnOps.cu registers one DerivedDelegationHelper on ENGINE_CUDA per canonical KernelSpec
// row the cuDNN op list resolves (the rank-3 rows of cudnnConvolutionRows() / cudnnPoolRows() are conv3dnew and the 3D
// pools). ctc_loss / ctc_loss_grad are the inverse: cuDNN lists no CTC op (ADR-0184), so neither has a helper.
TEST_F(CuDnnTests, helpers_includer) {
#if defined(HAVE_CUDNN) && HAVE_CUDNN
  auto &registrator = ops::OpRegistrator::getInstance();
  const auto helperOf = [&registrator](const char *name) -> ops::platforms::PlatformHelper * {
    auto *op = registrator.getOperation(name);
    EXPECT_NE(nullptr, op) << name << " is not a registered op";
    return op == nullptr ? nullptr : registrator.findPlatformHelper(op->getOpHash(), samediff::ENGINE_CUDA);
  };

  for (const char *name : {"conv2d", "conv2d_bp", "conv3dnew", "conv3dnew_bp", "depthwise_conv2d",
                           "depthwise_conv2d_bp", "batchnorm", "avgpool2d", "avgpool2d_bp", "maxpool2d",
                           "maxpool2d_bp", "avgpool3dnew", "avgpool3dnew_bp", "maxpool3dnew", "maxpool3dnew_bp", "gru",
                           "static_rnn", "dynamic_rnn", "lstmLayer"}) {
    auto *helper = helperOf(name);
    EXPECT_NE(nullptr, helper) << name << ": the cuDNN delegation backend registered no helper on ENGINE_CUDA";
    if (helper != nullptr) sd_printf("Initialized [%s]\n", helper->name().c_str());
  }

  EXPECT_EQ(nullptr, helperOf("ctc_loss")) << "cuDNN lists no CTC op (ADR-0184): ctc_loss runs on the native body";
  EXPECT_EQ(nullptr, helperOf("ctc_loss_grad"))
      << "cuDNN lists no CTC op (ADR-0184): ctc_loss_grad runs on the native body";
#endif
}

// gru, HALF: x != hI, non-zero biases; the cuDNN delegation row vs native gruTimeLoop.
TEST_F(CuDnnTests, gru_half_helper_matches_native) {
#if defined(HAVE_CUDNN) && HAVE_CUDNN
  const LongType time = 5, bS = 3, nIn = 4, nOut = 6;
  auto x = patterned({time, bS, nIn}, HALF, 0.1, 0.8);
  auto hI = patterned({bS, nOut}, HALF, 1.7, 0.5);
  auto Wx = patterned({nIn, 3 * nOut}, HALF, 0.4, 0.35);
  auto Wh = patterned({nOut, 3 * nOut}, HALF, 2.3, 0.3);
  auto b = patterned({3 * nOut}, HALF, 0.9, 0.25);
  auto hNative = zeros({time, bS, nOut}, HALF);
  auto hCudnn = zeros({time, bS, nOut}, HALF);

  auto bind = [&](Context &ctx, NDArray *h) {
    ctx.setInputArray(0, &x);
    ctx.setInputArray(1, &hI);
    ctx.setInputArray(2, &Wx);
    ctx.setInputArray(3, &Wh);
    ctx.setInputArray(4, &b);
    ctx.setOutputArray(0, h);
    ctx.setBArguments(std::vector<bool>{true});  // linearBeforeReset: the only GRU form cuDNN has
  };
  ops::gru op;
  Context nativeCtx(1);
  bind(nativeCtx, &hNative);
  runNative(op, nativeCtx);

  Context helperCtx(2);
  bind(helperCtx, &hCudnn);
  runDelegated(op, helperCtx, "gru HALF");

  expectClose(hNative, hCudnn, kHalfAtol, kHalfRtol, "gru h");
#endif
}

// gru with the optional recurrent cell bias bRc (input 5), FLOAT, no B arg (default linearBeforeReset = true):
// cuDNN carries bRc as the recurrent bias of linear layer 5, inside r * (hI Wh_c + bRc), exactly like native.
TEST_F(CuDnnTests, gru_recurrent_cell_bias_helper_matches_native) {
#if defined(HAVE_CUDNN) && HAVE_CUDNN
  const LongType time = 4, bS = 2, nIn = 3, nOut = 5;
  auto x = patterned({time, bS, nIn}, FLOAT32, 0.2, 0.9);
  auto hI = patterned({bS, nOut}, FLOAT32, 1.3, 0.6);
  auto Wx = patterned({nIn, 3 * nOut}, FLOAT32, 0.5, 0.4);
  auto Wh = patterned({nOut, 3 * nOut}, FLOAT32, 2.1, 0.35);
  auto b = patterned({3 * nOut}, FLOAT32, 0.7, 0.3);
  auto bRc = patterned({nOut}, FLOAT32, 2.9, 0.8);
  auto hNative = zeros({time, bS, nOut}, FLOAT32);
  auto hCudnn = zeros({time, bS, nOut}, FLOAT32);
  auto hNoBRc = zeros({time, bS, nOut}, FLOAT32);

  auto bind = [&](Context &ctx, NDArray *h, bool withBRc) {
    ctx.setInputArray(0, &x);
    ctx.setInputArray(1, &hI);
    ctx.setInputArray(2, &Wx);
    ctx.setInputArray(3, &Wh);
    ctx.setInputArray(4, &b);
    if (withBRc) ctx.setInputArray(5, &bRc);
    ctx.setOutputArray(0, h);
  };
  ops::gru op;
  Context nativeCtx(1);
  bind(nativeCtx, &hNative, true);
  runNative(op, nativeCtx);

  Context helperCtx(2);
  bind(helperCtx, &hCudnn, true);
  runDelegated(op, helperCtx, "gru with bRc");

  expectClose(hNative, hCudnn, 1e-4, 1e-4, "gru h with bRc");

  // bRc must actually change the result, otherwise the comparison above proves nothing about its placement
  Context noBRcCtx(3);
  bind(noBRcCtx, &hNoBRc, false);
  runNative(op, noBRcCtx);
  double maxDiff = 0.0;
  for (LongType i = 0; i < hNative.lengthOf(); ++i)
    maxDiff = std::fmax(maxDiff, std::fabs(hNative.e<double>(i) - hNoBRc.e<double>(i)));
  EXPECT_GT(maxDiff, 1e-2);
#endif
}

// gru with linearBeforeReset = false (reset-before-linear) has no cuDNN equivalent: the delegation row declines it, so
// the dispatcher finds no admitted helper and the native body computes it. linearBeforeReset = true stays admitted.
TEST_F(CuDnnTests, gru_reset_before_linear_rejected_by_helper) {
#if defined(HAVE_CUDNN) && HAVE_CUDNN
  const LongType time = 2, bS = 2, nIn = 3, nOut = 4;
  auto x = patterned({time, bS, nIn}, FLOAT32, 0.2, 0.9);
  auto hI = patterned({bS, nOut}, FLOAT32, 1.3, 0.6);
  auto Wx = patterned({nIn, 3 * nOut}, FLOAT32, 0.5, 0.4);
  auto Wh = patterned({nOut, 3 * nOut}, FLOAT32, 2.1, 0.35);
  auto b = patterned({3 * nOut}, FLOAT32, 0.7, 0.3);
  auto h = zeros({time, bS, nOut}, FLOAT32);
  auto hNative = zeros({time, bS, nOut}, FLOAT32);

  auto bind = [&](Context &ctx, NDArray *out, bool linearBeforeReset) {
    ctx.setInputArray(0, &x);
    ctx.setInputArray(1, &hI);
    ctx.setInputArray(2, &Wx);
    ctx.setInputArray(3, &Wh);
    ctx.setInputArray(4, &b);
    ctx.setOutputArray(0, out);
    ctx.setBArguments(std::vector<bool>{linearBeforeReset});
  };
  ops::gru op;

  Context declinedCtx(1);
  bind(declinedCtx, &h, false);
  EXPECT_FALSE(ops::platforms::KernelDispatchHelper::shouldUseHelper(&op, declinedCtx));
  // The declined call still computes, on the native body: it equals the helpers-off run.
  ASSERT_EQ(sd::Status::OK, op.execute(&declinedCtx));
  Context nativeCtx(2);
  bind(nativeCtx, &hNative, false);
  runNative(op, nativeCtx);
  expectClose(hNative, h, 1e-5, 1e-5, "gru reset-before-linear h");

  Context admittedCtx(3);
  bind(admittedCtx, &h, true);
  EXPECT_TRUE(ops::platforms::KernelDispatchHelper::shouldUseHelper(&op, admittedCtx));
#endif
}

// static_rnn, HALF: x != h0, both bias halves non-zero; outputs h and hFinal.
TEST_F(CuDnnTests, static_rnn_half_helper_matches_native) {
#if defined(HAVE_CUDNN) && HAVE_CUDNN
  const LongType time = 4, bS = 3, nIn = 5, nU = 4;
  auto x = patterned({time, bS, nIn}, HALF, 0.3, 0.7);
  auto Wx = patterned({nIn, nU}, HALF, 1.1, 0.4);
  auto Wh = patterned({nU, nU}, HALF, 2.9, 0.35);
  auto b = patterned({2 * nU}, HALF, 0.6, 0.3);
  auto h0 = patterned({bS, nU}, HALF, 1.9, 0.5);
  auto hNative = zeros({time, bS, nU}, HALF);
  auto hFinalNative = zeros({bS, nU}, HALF);
  auto hCudnn = zeros({time, bS, nU}, HALF);
  auto hFinalCudnn = zeros({bS, nU}, HALF);

  auto bind = [&](Context &ctx, NDArray *h, NDArray *hFinal) {
    ctx.setInputArray(0, &x);
    ctx.setInputArray(1, &Wx);
    ctx.setInputArray(2, &Wh);
    ctx.setInputArray(3, &b);
    ctx.setInputArray(4, &h0);
    ctx.setOutputArray(0, h);
    ctx.setOutputArray(1, hFinal);
  };
  ops::static_rnn op;
  Context nativeCtx(1);
  bind(nativeCtx, &hNative, &hFinalNative);
  runNative(op, nativeCtx);

  Context helperCtx(2);
  bind(helperCtx, &hCudnn, &hFinalCudnn);
  runDelegated(op, helperCtx, "static_rnn HALF");

  expectClose(hNative, hCudnn, kHalfAtol, kHalfRtol, "static_rnn h");
  expectClose(hFinalNative, hFinalCudnn, kHalfAtol, kHalfRtol, "static_rnn hFinal");
#endif
}

#if defined(HAVE_CUDNN) && HAVE_CUDNN
namespace {
// lstmLayer, HALF, forward, time-major: sigmoid gates, tanh cell/output, no peepholes, no clipping; x != hI != cI,
// non-zero biases; optional per-sample sequence lengths.
void checkLstmLayerHalf(bool withSeqLen) {
  const LongType sL = 5, bS = 3, nIn = 4, nOut = 3;
  auto x = patterned({sL, bS, nIn}, HALF, 0.2, 0.8);
  auto Wx = patterned({nIn, 4 * nOut}, HALF, 1.3, 0.35);
  auto Wr = patterned({nOut, 4 * nOut}, HALF, 2.1, 0.3);
  auto b = patterned({4 * nOut}, HALF, 0.7, 0.25);
  auto seqLen = integers({bS}, {static_cast<double>(sL), static_cast<double>(sL - 2), 1.0}, INT32);
  auto hI = patterned({bS, nOut}, HALF, 2.7, 0.5);
  auto cI = patterned({bS, nOut}, HALF, 0.5, 0.6);

  auto hNative = zeros({sL, bS, nOut}, HALF), hLNative = zeros({bS, nOut}, HALF), cLNative = zeros({bS, nOut}, HALF);
  auto hCudnn = zeros({sL, bS, nOut}, HALF), hLCudnn = zeros({bS, nOut}, HALF), cLCudnn = zeros({bS, nOut}, HALF);

  auto bind = [&](Context &ctx, NDArray *h, NDArray *hL, NDArray *cL) {
    int input = 0;
    ctx.setInputArray(input++, &x);
    ctx.setInputArray(input++, &Wx);
    ctx.setInputArray(input++, &Wr);
    ctx.setInputArray(input++, &b);
    if (withSeqLen) ctx.setInputArray(input++, &seqLen);
    ctx.setInputArray(input++, &hI);
    ctx.setInputArray(input++, &cI);
    ctx.setOutputArray(0, h);
    ctx.setOutputArray(1, hL);
    ctx.setOutputArray(2, cL);
    // dataFormat 0 ([sL, bS, nIn]), directionMode 0 (forward), gate sigmoid (2), cell tanh (0), output tanh (0)
    ctx.setIArguments(std::vector<LongType>{0, 0, 2, 0, 0});
    // hasBiases, hasSeqLen, hasInitH, hasInitC, hasPH, retFullSeq, retLastH, retLastC
    ctx.setBArguments(std::vector<bool>{true, withSeqLen, true, true, false, true, true, true});
    ctx.setTArguments(std::vector<double>{0.0});  // no cell clipping
  };
  ops::lstmLayer op;
  Context nativeCtx(1);
  bind(nativeCtx, &hNative, &hLNative, &cLNative);
  runNative(op, nativeCtx);

  const std::string variant = withSeqLen ? "lstmLayer(seqLen) " : "lstmLayer ";
  Context helperCtx(2);
  bind(helperCtx, &hCudnn, &hLCudnn, &cLCudnn);
  runDelegated(op, helperCtx, variant + "HALF");

  expectClose(hNative, hCudnn, kHalfAtol, kHalfRtol, variant + "h");
  expectClose(hLNative, hLCudnn, kHalfAtol, kHalfRtol, variant + "hL");
  expectClose(cLNative, cLCudnn, kHalfAtol, kHalfRtol, variant + "cL");
}
}  // namespace
#endif

TEST_F(CuDnnTests, lstmLayer_half_helper_matches_native) {
#if defined(HAVE_CUDNN) && HAVE_CUDNN
  checkLstmLayerHalf(false);
#endif
}

TEST_F(CuDnnTests, lstmLayer_half_seqLen_helper_matches_native) {
#if defined(HAVE_CUDNN) && HAVE_CUDNN
  checkLstmLayerHalf(true);
#endif
}

namespace {
// ctc_loss / ctc_loss_grad on the op's contract input (log-softmax normalised logits, loss.h). No vendor lists either op:
// cudnnCTCLoss_v8 applies a softmax (CUDNN_LOSS_NORMALIZATION_SOFTMAX) to its input where the op reads log-probabilities,
// and a vendor result is never edited by native code (ADR-0184, cudnnOps.cu), so cuDNN has no CTC row and the native op
// computes -- on every build, with or without cuDNN. The case pins that live path: the admission API reports no helper,
// an ordinary execute equals the helpers-off run, and neither run reshapes, permutes or rewrites its inputs, including
// logits that are a permuted view of time-major storage. The values themselves are pinned against the reference
// implementation by DeclarableOpsTests2 (ctc_loss_test1, ctc_loss_grad_test1); the Java side asserts the same absence of
// a vendor row (CtcRegionParityTest). Every sample uses its full input length and a feasible, blank-free label
// (blank 0), so native writes every gradient entry.
void checkCtcRunsNative(bool timeMajorStorage) {
  const LongType batch = 2, maxT = 8, classes = 5, maxL = 3;
  // [batch, maxT, classes] logits, optionally viewed from time-major [maxT, batch, classes] storage.
  std::vector<LongType> storageShape =
      timeMajorStorage ? std::vector<LongType>{maxT, batch, classes} : std::vector<LongType>{batch, maxT, classes};
  NDArray storage = zeros(storageShape, FLOAT32);
  NDArray *permuted = nullptr;
  if (timeMajorStorage) {
    std::vector<LongType> toBatchMajor = {1, 0, 2};
    permuted = storage.permute(toBatchMajor, false, false);
  }
  NDArray &logits = timeMajorStorage ? *permuted : storage;
  for (LongType b = 0; b < batch; ++b) {
    for (LongType t = 0; t < maxT; ++t) {
      double raw[classes];
      double maxRaw = -1e300;
      for (LongType c = 0; c < classes; ++c) {
        raw[c] = 1.5 * std::sin(0.9 * static_cast<double>(b * 31 + t * 7 + c) + 0.3);
        maxRaw = std::fmax(maxRaw, raw[c]);
      }
      double sum = 0.0;
      for (LongType c = 0; c < classes; ++c) sum += std::exp(raw[c] - maxRaw);
      for (LongType c = 0; c < classes; ++c)
        logits.p<float>(b, t, c, static_cast<float>(raw[c] - maxRaw - std::log(sum)));
    }
  }
  auto labels = integers({batch, maxL}, {1, 2, 3, 4, 1, 0}, INT32);
  auto labelLengths = integers({batch}, {3, 2}, INT32);
  auto logitLengths = integers({batch}, {static_cast<double>(maxT), static_cast<double>(maxT)}, INT32);

  const Layout logitsLayout = layoutOf(logits);
  const Layout labelsLayout = layoutOf(labels);
  const std::vector<double> logitsValues = valuesOf(logits);
  const std::vector<double> labelsValues = valuesOf(labels);

  auto bind = [&](Context &ctx, NDArray *out) {
    ctx.setInputArray(0, &labels);
    ctx.setInputArray(1, &logits);
    ctx.setInputArray(2, &labelLengths);
    ctx.setInputArray(3, &logitLengths);
    ctx.setOutputArray(0, out);
    ctx.setIArguments(std::vector<LongType>{0});  // blank index
  };
  auto expectInputsUntouched = [&](const std::string &after) {
    expectSameLayout(logitsLayout, logits, "logits after " + after);
    expectSameLayout(labelsLayout, labels, "labels after " + after);
    EXPECT_EQ(logitsValues, valuesOf(logits)) << "logits values after " << after;
    EXPECT_EQ(labelsValues, valuesOf(labels)) << "labels values after " << after;
  };
  const std::string variant = timeMajorStorage ? " (time-major view)" : "";

  auto lossLive = zeros({batch}, FLOAT32);
  auto lossNative = zeros({batch}, FLOAT32);
  ops::ctc_loss lossOp;
  Context lossLiveCtx(1);
  bind(lossLiveCtx, &lossLive);
  EXPECT_FALSE(ops::platforms::KernelDispatchHelper::shouldUseHelper(&lossOp, lossLiveCtx))
      << "ctc_loss" << variant << ": cuDNN lists no CTC op (ADR-0184), so no helper may admit it";
  EXPECT_EQ(sd::Status::OK, lossOp.execute(&lossLiveCtx)) << "ctc_loss" << variant;
  expectInputsUntouched("ctc_loss" + variant);
  Context lossNativeCtx(2);
  bind(lossNativeCtx, &lossNative);
  runNative(lossOp, lossNativeCtx);
  expectInputsUntouched("native ctc_loss" + variant);
  // FLOAT32 on both sides, one native body: the helpers-on and helpers-off runs agree within float round-off.
  expectClose(lossNative, lossLive, 1e-3, 1e-3, "ctc_loss" + variant);

  auto gradLive = zeros({batch, maxT, classes}, FLOAT32);
  auto gradNative = zeros({batch, maxT, classes}, FLOAT32);
  ops::ctc_loss_grad gradOp;
  Context gradLiveCtx(3);
  bind(gradLiveCtx, &gradLive);
  EXPECT_FALSE(ops::platforms::KernelDispatchHelper::shouldUseHelper(&gradOp, gradLiveCtx))
      << "ctc_loss_grad" << variant << ": cuDNN lists no CTC op (ADR-0184), so no helper may admit it";
  EXPECT_EQ(sd::Status::OK, gradOp.execute(&gradLiveCtx)) << "ctc_loss_grad" << variant;
  expectInputsUntouched("ctc_loss_grad" + variant);
  Context gradNativeCtx(4);
  bind(gradNativeCtx, &gradNative);
  runNative(gradOp, gradNativeCtx);
  expectInputsUntouched("native ctc_loss_grad" + variant);
  expectClose(gradNative, gradLive, 1e-3, 1e-3, "ctc_loss_grad" + variant);

  delete permuted;
}
}  // namespace

TEST_F(CuDnnTests, ctc_loss_runs_native_and_keeps_inputs) { checkCtcRunsNative(false); }

TEST_F(CuDnnTests, ctc_loss_time_major_view_runs_native_and_keeps_inputs) { checkCtcRunsNative(true); }

// lrn_bp, FLOAT32, NON-uniform gradO: cudnnLRNCrossChannelBackward and native lrnBP both compute
//   dx_j = g_j f_j^-beta - 2 alpha beta x_j sum_{|i-j|<=depth} g_i x_i f_i^(-beta-1)
// A uniform gradO cannot tell this from g_j (f_j^-beta - 2ab x_j sum x_i f_i^(-beta-1)), so gradO varies per element.
// The hand-computed row {1, -2, 3, 0.5} (depth 1, bias 2, alpha 0.5, beta 0.75, gradO {0.5, -1, 2, 1.5}) pins both
// paths to the true gradient; the patterned tensor covers many rows and a depth-2 window.
TEST_F(CuDnnTests, lrn_bp_non_uniform_gradO_helper_matches_native) {
#if defined(HAVE_CUDNN) && HAVE_CUDNN
  ops::lrn_bp op;

  auto check = [&](NDArray &x, NDArray &gradO, const std::vector<double> &tArgs, LongType depth,
                   const std::string &what) -> std::pair<NDArray, NDArray> {
    std::vector<LongType> shape;
    for (int i = 0; i < x.rankOf(); ++i) shape.push_back(x.sizeAt(i));
    auto gradNative = zeros(shape, x.dataType());
    auto gradCudnn = zeros(shape, x.dataType());
    auto bind = [&](Context &ctx, NDArray *gradI) {
      ctx.setInputArray(0, &x);
      ctx.setInputArray(1, &gradO);
      ctx.setOutputArray(0, gradI);
      ctx.setTArguments(tArgs);
      ctx.setIArguments(std::vector<LongType>{depth});
    };
    Context nativeCtx(1);
    bind(nativeCtx, &gradNative);
    runNative(op, nativeCtx);

    Context helperCtx(2);
    bind(helperCtx, &gradCudnn);
    runDelegated(op, helperCtx, what);

    expectClose(gradNative, gradCudnn, 1e-5, 1e-4, what);
    return {gradNative, gradCudnn};
  };

  auto x = integers({1, 1, 1, 4}, {1., -2., 3., 0.5}, FLOAT32);
  auto gradO = integers({1, 1, 1, 4}, {0.5, -1., 2., 1.5}, FLOAT32);
  auto hand = check(x, gradO, {2., 0.5, 0.75}, 1, "lrn_bp hand-computed row");
  auto expected = integers({1, 1, 1, 4}, {0.1027838105, 0.1329743918, -0.07152058689, 0.3011335405}, FLOAT32);
  expectClose(expected, hand.first, 1e-5, 1e-4, "lrn_bp native vs hand-computed");
  expectClose(expected, hand.second, 1e-5, 1e-4, "lrn_bp cuDNN vs hand-computed");

  auto xp = patterned({2, 3, 2, 7}, FLOAT32, 0.2, 1.6);
  auto gp = patterned({2, 3, 2, 7}, FLOAT32, 1.9, 1.1);
  check(xp, gp, {1.5, 0.3, 0.75}, 2, "lrn_bp patterned");

  // cuDNN documents no in-place LRN backward: a gradI aliasing input or gradO must stay on native.
  Context aliasCtx(3);
  aliasCtx.setInputArray(0, &xp);
  aliasCtx.setInputArray(1, &gp);
  aliasCtx.setOutputArray(0, &gp);
  aliasCtx.setTArguments(std::vector<double>{1.5, 0.3, 0.75});
  aliasCtx.setIArguments(std::vector<LongType>{2});
  EXPECT_FALSE(ops::platforms::KernelDispatchHelper::shouldUseHelper(&op, aliasCtx))
      << "lrn_bp with gradI aliasing gradO was admitted by the cuDNN delegation backend";
#endif
}

// An asymmetric lrn window (INT arg 1 depthAfter != INT arg 0 depthBefore, e.g. an even ONNX LRN size) has no cuDNN
// form (cuDNN's window is the centred 2 * depth + 1): both delegation rows decline it, so the dispatcher finds no
// admitted helper and native computes it. An explicit symmetric pair {d, d} is the single-arg window and stays eligible.
TEST_F(CuDnnTests, lrn_asymmetric_window_rejected_by_helper) {
#if defined(HAVE_CUDNN) && HAVE_CUDNN
  auto x = patterned({2, 3, 2, 7}, FLOAT32, 0.2, 1.6);
  auto gradO = patterned({2, 3, 2, 7}, FLOAT32, 1.9, 1.1);
  auto out = zeros({2, 3, 2, 7}, FLOAT32);
  auto gradI = zeros({2, 3, 2, 7}, FLOAT32);
  const std::vector<double> tArgs = {1.5, 0.3, 0.75};

  ops::lrn ffOp;
  ops::lrn_bp bpOp;

  auto usable = [&](const std::vector<LongType> &iArgs) -> std::pair<bool, bool> {
    Context ffCtx(1);
    ffCtx.setInputArray(0, &x);
    ffCtx.setOutputArray(0, &out);
    ffCtx.setTArguments(tArgs);
    ffCtx.setIArguments(iArgs);

    Context bpCtx(2);
    bpCtx.setInputArray(0, &x);
    bpCtx.setInputArray(1, &gradO);
    bpCtx.setOutputArray(0, &gradI);
    bpCtx.setTArguments(tArgs);
    bpCtx.setIArguments(iArgs);
    return {ops::platforms::KernelDispatchHelper::shouldUseHelper(&ffOp, ffCtx),
            ops::platforms::KernelDispatchHelper::shouldUseHelper(&bpOp, bpCtx)};
  };

  for (const auto &iArgs : std::vector<std::vector<LongType>>{{0, 1}, {1, 2}, {2, 0}}) {
    auto u = usable(iArgs);
    EXPECT_FALSE(u.first) << "lrn admitted window {" << iArgs[0] << ", " << iArgs[1] << "}";
    EXPECT_FALSE(u.second) << "lrn_bp admitted window {" << iArgs[0] << ", " << iArgs[1] << "}";
  }
  for (const auto &iArgs : std::vector<std::vector<LongType>>{{2}, {2, 2}}) {
    auto u = usable(iArgs);
    EXPECT_TRUE(u.first) << "lrn declined symmetric window of " << iArgs.size() << " INT args";
    EXPECT_TRUE(u.second) << "lrn_bp declined symmetric window of " << iArgs.size() << " INT args";
  }
#endif
}

// A build that links cuDNN and oneDNN together still has exactly one helper engine on this device artifact:
// KernelDispatchHelper::helperEngines() is {the artifact's own engine} off the CPU artifact, so an ENGINE_ONEDNN helper
// can never take the call, and Context::setTargetEngine (which this case used to pin ENGINE_CUDA / ENGINE_CPU with) is
// read nowhere. conv2d with a bias is also not a cuDNN row (cudnnConvolutionRows(): the forward rows bind no bias, since
// cudnnConvolutionForward plus cudnnAddTensor is two vendor calls), so the live call runs the native body; whichever
// engine a future row gives it, the hand-computed result must stand, and so must the helpers-off run.
TEST_F(CuDnnTests, mixed_helpers_test_1) {
#if defined(HAVE_CUDNN) && HAVE_CUDNN && defined(HAVE_ONEDNN) && HAVE_ONEDNN

  int bS = 2, iH = 4, iW = 3, iC = 4, oC = 3, kH = 3, kW = 2, sH = 1, sW = 1, pH = 0, pW = 0, dH = 1, dW = 1;
  int oH = 2, oW = 2;
  int paddingMode = 0;  // 1-SAME, 0-VALID;
  int dataFormat = 0;   // 1-NHWC, 0-NCHW

  std::vector<LongType> inputShape = {bS, iC, iH, iW};
  std::vector<LongType> weightsShape = {oC, iC, kH, kW};
  std::vector<LongType> biasShape = {oC};
  std::vector<LongType> outputShape = {bS, oC, oH, oW};
  std::vector<double> biasValues = {1, 2, 3};
  std::vector<double> expValues = {61.f, 61.f, 61.f, 61.f, 177.2f, 177.2f, 177.2f, 177.2f,
                                   293.4f, 293.4f, 293.4f, 293.4f, 61.f, 61.f, 61.f, 61.f,
                                   177.2f, 177.2f, 177.2f, 177.2f, 293.4f, 293.4f, 293.4f, 293.4f};
  NDArray input('c', inputShape, FLOAT32);
  NDArray weights('c', weightsShape, FLOAT32);
  NDArray bias('c', biasShape, biasValues, FLOAT32);
  NDArray expOutput('c', outputShape, expValues, FLOAT32);
  NDArray zLive('c', outputShape, FLOAT32);
  NDArray zNative('c', outputShape, FLOAT32);

  input = 2.f;
  weights.linspace(0.1, 0.1);
  weights.permutei({2, 3, 1, 0}, false, false);

  input.syncToHost();
  weights.syncToHost();
  bias.syncToHost();

  sd::ops::conv2d op;

  const samediff::Engine *engines = nullptr;
  const int engineCount = ops::platforms::KernelDispatchHelper::helperEngines(engines);
  ASSERT_EQ(1, engineCount);
  ASSERT_EQ(samediff::ENGINE_CUDA, engines[0]);

  // Ordinary execution: the dispatcher walks the one engine above and runs the native body for a call no helper admits.
  Context live(1);
  live.setInputArray(0, &input);
  live.setInputArray(1, &weights);
  live.setInputArray(2, &bias);
  live.setOutputArray(0, &zLive);
  live.setIArguments({kH, kW, sH, sW, pH, pW, dH, dW, paddingMode, dataFormat});
  auto statusLive = op.execute(&live);

  ASSERT_EQ(sd::Status::OK, statusLive);
  ASSERT_TRUE(expOutput.equalsTo(zLive));

  // The same call with helpers disallowed: the native body, on its own context.
  Context nativeCtx(2);
  nativeCtx.setInputArray(0, &input);
  nativeCtx.setInputArray(1, &weights);
  nativeCtx.setInputArray(2, &bias);
  nativeCtx.setOutputArray(0, &zNative);
  nativeCtx.setIArguments({kH, kW, sH, sW, pH, pW, dH, dW, paddingMode, dataFormat});
  runNative(op, nativeCtx);

  ASSERT_TRUE(expOutput.equalsTo(zNative));
#endif
}
