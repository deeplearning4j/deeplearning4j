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
#include <array/NDArrayFactory.h>
#include <execution/Engine.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/PlatformHelper.h>

#include <cmath>
#include <initializer_list>
#include <string>
#include <vector>

#include "testlayers.h"

#if defined(HAVE_CUDNN) && HAVE_CUDNN
#include <ops/declarable/platform/cudnn/cudnnUtils.h>

#endif

using namespace sd;

class CuDnnTests : public NDArrayTests {
 public:
};

static void printer(std::initializer_list<ops::platforms::PlatformHelper*> helpers) {
  for (auto v : helpers) {
    sd_printf("Initialized [%s]\n", v->name().c_str());
  }
}

TEST_F(CuDnnTests, helpers_includer) {
  // we need this block, to make sure all helpers are still available within binary, and not optimized out by linker
#if defined(HAVE_CUDNN) && HAVE_CUDNN
  ops::platforms::PLATFORM_conv2d_ENGINE_CUDA conv2d;
  ops::platforms::PLATFORM_conv2d_bp_ENGINE_CUDA conv2d_bp;
  ops::platforms::PLATFORM_conv3dnew_ENGINE_CUDA conv3dnew;
  ops::platforms::PLATFORM_conv3dnew_bp_ENGINE_CUDA conv3dnew_bp;
  ops::platforms::PLATFORM_depthwise_conv2d_ENGINE_CUDA depthwise_conv2d;
  ops::platforms::PLATFORM_depthwise_conv2d_bp_ENGINE_CUDA depthwise_conv2d_bp;
  ops::platforms::PLATFORM_batchnorm_ENGINE_CUDA batchnorm;
  ops::platforms::PLATFORM_avgpool2d_ENGINE_CUDA avgpool2d;
  ops::platforms::PLATFORM_avgpool2d_bp_ENGINE_CUDA avgpool2d_bp;
  ops::platforms::PLATFORM_maxpool2d_ENGINE_CUDA maxpool2d;
  ops::platforms::PLATFORM_maxpool2d_bp_ENGINE_CUDA maxpool2d_bp;
  ops::platforms::PLATFORM_avgpool3dnew_ENGINE_CUDA avgpool3dnew;
  ops::platforms::PLATFORM_avgpool3dnew_bp_ENGINE_CUDA avgpool3dnew_bp;
  ops::platforms::PLATFORM_maxpool3dnew_ENGINE_CUDA maxpool3dnew;
  ops::platforms::PLATFORM_maxpool3dnew_bp_ENGINE_CUDA maxpool3dnew_bp;

  printer({&conv2d});
  printer({&conv2d_bp});
  printer({&conv3dnew});
  printer({&conv3dnew_bp});
  printer({&depthwise_conv2d});
  printer({&depthwise_conv2d_bp});
  printer({&batchnorm});
  printer({&avgpool2d});
  printer({&avgpool2d_bp});
  printer({&maxpool2d});
  printer({&maxpool2d_bp});
  printer({&avgpool3dnew});
  printer({&avgpool3dnew_bp});
  printer({&maxpool3dnew});
  printer({&maxpool3dnew_bp});

  ops::platforms::PLATFORM_gru_ENGINE_CUDA gru;
  ops::platforms::PLATFORM_static_rnn_ENGINE_CUDA static_rnn;
  ops::platforms::PLATFORM_dynamic_rnn_ENGINE_CUDA dynamic_rnn;
  ops::platforms::PLATFORM_lstmLayer_ENGINE_CUDA lstmLayer;
  printer({&gru, &static_rnn, &dynamic_rnn, &lstmLayer});
#if CUDNN_VERSION >= CUDNN_CTC_DEVICE_API_VERSION
  ops::platforms::PLATFORM_ctc_loss_ENGINE_CUDA ctc_loss;
  ops::platforms::PLATFORM_ctc_loss_grad_ENGINE_CUDA ctc_loss_grad;
  printer({&ctc_loss, &ctc_loss_grad});
#endif
#endif
}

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

NDArray integers(std::vector<LongType> shape, std::vector<double> values, DataType dtype) {
  return NDArray('c', shape, values, dtype, LaunchContext::defaultContext());
}

NDArray zeros(std::vector<LongType> shape, DataType dtype) {
  return NDArray('c', shape, dtype, LaunchContext::defaultContext());
}

// |native - cuDNN| <= atol + rtol * |native|, element by element.
void expectClose(NDArray &native, NDArray &cudnn, double atol, double rtol, const std::string &what) {
  ASSERT_TRUE(native.isSameShape(cudnn)) << what;
  for (LongType i = 0; i < native.lengthOf(); ++i) {
    const double expected = native.e<double>(i);
    const double actual = cudnn.e<double>(i);
    ASSERT_TRUE(std::isfinite(actual)) << what << " element " << i;
    EXPECT_LE(std::fabs(expected - actual), atol + rtol * std::fabs(expected))
        << what << " element " << i << ": native " << expected << ", cuDNN " << actual;
  }
}

// The helper is invoked directly so the comparison can never silently fall back to native; native runs with helpers
// disallowed on its own context. Both use the default launch context (the test's current device).
void runHelper(ops::platforms::PlatformHelper &helper, Context &ctx) {
  ASSERT_TRUE(helper.isUsable(ctx)) << helper.name();
  ASSERT_EQ(sd::Status::OK, helper.invokeHelper(ctx)) << helper.name();
}

void runNative(ops::DeclarableOp &op, Context &ctx) {
  ctx.allowHelpers(false);
  ASSERT_EQ(sd::Status::OK, op.execute(&ctx));
}

// fp16 data with FLOAT accumulation on the cuDNN side; native accumulates per its own kernels.
constexpr double kHalfAtol = 2e-2;
constexpr double kHalfRtol = 2e-2;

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
#endif

// gru, HALF: x != hI, non-zero biases; cuDNN helper vs native gruTimeLoop.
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

  ops::platforms::PLATFORM_gru_ENGINE_CUDA helper;
  Context helperCtx(2);
  bind(helperCtx, &hCudnn);
  runHelper(helper, helperCtx);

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

  ops::platforms::PLATFORM_gru_ENGINE_CUDA helper;
  Context helperCtx(2);
  bind(helperCtx, &hCudnn, true);
  runHelper(helper, helperCtx);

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

// gru with linearBeforeReset = false (reset-before-linear) has no cuDNN equivalent: the helper must decline it
// before invocation so native computes it.
TEST_F(CuDnnTests, gru_reset_before_linear_rejected_by_helper) {
#if defined(HAVE_CUDNN) && HAVE_CUDNN
  const LongType time = 2, bS = 2, nIn = 3, nOut = 4;
  auto x = patterned({time, bS, nIn}, FLOAT32, 0.2, 0.9);
  auto hI = patterned({bS, nOut}, FLOAT32, 1.3, 0.6);
  auto Wx = patterned({nIn, 3 * nOut}, FLOAT32, 0.5, 0.4);
  auto Wh = patterned({nOut, 3 * nOut}, FLOAT32, 2.1, 0.35);
  auto b = patterned({3 * nOut}, FLOAT32, 0.7, 0.3);
  auto h = zeros({time, bS, nOut}, FLOAT32);

  Context ctx(1);
  ctx.setInputArray(0, &x);
  ctx.setInputArray(1, &hI);
  ctx.setInputArray(2, &Wx);
  ctx.setInputArray(3, &Wh);
  ctx.setInputArray(4, &b);
  ctx.setOutputArray(0, &h);
  ctx.setBArguments(std::vector<bool>{false});

  ops::platforms::PLATFORM_gru_ENGINE_CUDA helper;
  EXPECT_FALSE(helper.isUsable(ctx));

  ctx.setBArguments(std::vector<bool>{true});
  EXPECT_TRUE(helper.isUsable(ctx));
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

  ops::platforms::PLATFORM_static_rnn_ENGINE_CUDA helper;
  Context helperCtx(2);
  bind(helperCtx, &hCudnn, &hFinalCudnn);
  runHelper(helper, helperCtx);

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

  ops::platforms::PLATFORM_lstmLayer_ENGINE_CUDA helper;
  Context helperCtx(2);
  bind(helperCtx, &hCudnn, &hLCudnn, &cLCudnn);
  runHelper(helper, helperCtx);

  const std::string variant = withSeqLen ? "lstmLayer(seqLen) " : "lstmLayer ";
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

#if defined(HAVE_CUDNN) && HAVE_CUDNN && CUDNN_VERSION >= CUDNN_CTC_DEVICE_API_VERSION
namespace {
// ctc_loss / ctc_loss_grad on the op's contract input (log-softmax normalised logits, loss.h): cuDNN v8 (SOFTMAX
// normalisation, gradients w.r.t. the unnormalised activations) vs native. Every sample uses its full input length
// and a feasible, blank-free label (blank 0), so native writes every gradient entry. The inputs must come back with
// the same shape, strides and values (the helper must never permute or rewrite them).
void checkCtcAgainstNative(bool timeMajorStorage) {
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

  auto lossNative = zeros({batch}, FLOAT32);
  auto lossCudnn = zeros({batch}, FLOAT32);
  ops::ctc_loss lossOp;
  Context lossNativeCtx(1);
  bind(lossNativeCtx, &lossNative);
  runNative(lossOp, lossNativeCtx);
  ops::platforms::PLATFORM_ctc_loss_ENGINE_CUDA lossHelper;
  Context lossHelperCtx(2);
  bind(lossHelperCtx, &lossCudnn);
  runHelper(lossHelper, lossHelperCtx);
  expectInputsUntouched("ctc_loss" + variant);
  // FLOAT32 on both sides; native recurses in log space, cuDNN with its own scaling, so allow float round-off.
  expectClose(lossNative, lossCudnn, 1e-3, 1e-3, "ctc_loss" + variant);

  auto gradNative = zeros({batch, maxT, classes}, FLOAT32);
  auto gradCudnn = zeros({batch, maxT, classes}, FLOAT32);
  ops::ctc_loss_grad gradOp;
  Context gradNativeCtx(3);
  bind(gradNativeCtx, &gradNative);
  runNative(gradOp, gradNativeCtx);
  ops::platforms::PLATFORM_ctc_loss_grad_ENGINE_CUDA gradHelper;
  Context gradHelperCtx(4);
  bind(gradHelperCtx, &gradCudnn);
  runHelper(gradHelper, gradHelperCtx);
  expectInputsUntouched("ctc_loss_grad" + variant);
  expectClose(gradNative, gradCudnn, 1e-3, 1e-3, "ctc_loss_grad" + variant);

  delete permuted;
}
}  // namespace
#endif

TEST_F(CuDnnTests, ctc_loss_helper_matches_native_and_keeps_inputs) {
#if defined(HAVE_CUDNN) && HAVE_CUDNN && CUDNN_VERSION >= CUDNN_CTC_DEVICE_API_VERSION
  checkCtcAgainstNative(false);
#endif
}

TEST_F(CuDnnTests, ctc_loss_time_major_view_helper_matches_native_and_keeps_inputs) {
#if defined(HAVE_CUDNN) && HAVE_CUDNN && CUDNN_VERSION >= CUDNN_CTC_DEVICE_API_VERSION
  checkCtcAgainstNative(true);
#endif
}

// lrn_bp, FLOAT32, NON-uniform gradO: cudnnLRNCrossChannelBackward and native lrnBP both compute
//   dx_j = g_j f_j^-beta - 2 alpha beta x_j sum_{|i-j|<=depth} g_i x_i f_i^(-beta-1)
// A uniform gradO cannot tell this from g_j (f_j^-beta - 2ab x_j sum x_i f_i^(-beta-1)), so gradO varies per element.
// The hand-computed row {1, -2, 3, 0.5} (depth 1, bias 2, alpha 0.5, beta 0.75, gradO {0.5, -1, 2, 1.5}) pins both
// paths to the true gradient; the patterned tensor covers many rows and a depth-2 window.
TEST_F(CuDnnTests, lrn_bp_non_uniform_gradO_helper_matches_native) {
#if defined(HAVE_CUDNN) && HAVE_CUDNN
  ops::lrn_bp op;
  ops::platforms::PLATFORM_lrn_bp_ENGINE_CUDA helper;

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
    runHelper(helper, helperCtx);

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
  EXPECT_FALSE(helper.isUsable(aliasCtx)) << helper.name();
#endif
}

// An asymmetric lrn window (INT arg 1 depthAfter != INT arg 0 depthBefore, e.g. an even ONNX LRN size) has no cuDNN
// form (cuDNN's window is the centred 2 * depth + 1): both helpers must decline it before invocation so native
// computes it. An explicit symmetric pair {d, d} is the single-arg window and stays eligible.
TEST_F(CuDnnTests, lrn_asymmetric_window_rejected_by_helper) {
#if defined(HAVE_CUDNN) && HAVE_CUDNN
  auto x = patterned({2, 3, 2, 7}, FLOAT32, 0.2, 1.6);
  auto gradO = patterned({2, 3, 2, 7}, FLOAT32, 1.9, 1.1);
  auto out = zeros({2, 3, 2, 7}, FLOAT32);
  auto gradI = zeros({2, 3, 2, 7}, FLOAT32);
  const std::vector<double> tArgs = {1.5, 0.3, 0.75};

  ops::platforms::PLATFORM_lrn_ENGINE_CUDA ffHelper;
  ops::platforms::PLATFORM_lrn_bp_ENGINE_CUDA bpHelper;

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
    return {ffHelper.isUsable(ffCtx), bpHelper.isUsable(bpCtx)};
  };

  for (const auto &iArgs : std::vector<std::vector<LongType>>{{0, 1}, {1, 2}, {2, 0}}) {
    auto u = usable(iArgs);
    EXPECT_FALSE(u.first) << ffHelper.name() << " admitted window {" << iArgs[0] << ", " << iArgs[1] << "}";
    EXPECT_FALSE(u.second) << bpHelper.name() << " admitted window {" << iArgs[0] << ", " << iArgs[1] << "}";
  }
  for (const auto &iArgs : std::vector<std::vector<LongType>>{{2}, {2, 2}}) {
    auto u = usable(iArgs);
    EXPECT_TRUE(u.first) << ffHelper.name() << " declined symmetric window of " << iArgs.size() << " INT args";
    EXPECT_TRUE(u.second) << bpHelper.name() << " declined symmetric window of " << iArgs.size() << " INT args";
  }
#endif
}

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
  NDArray zCUDA('c', outputShape, FLOAT32);
  NDArray zMKL('c', outputShape, FLOAT32);

  input = 2.f;
  weights.linspace(0.1, 0.1);
  weights.permutei({2, 3, 1, 0}, false, false);

  input.syncToHost();
  weights.syncToHost();
  bias.syncToHost();

  sd::ops::conv2d op;

  // cuDNN part
  Context cuda(1);
  cuda.setTargetEngine(samediff::Engine::ENGINE_CUDA);
  cuda.setInputArray(0, &input);
  cuda.setInputArray(1, &weights);
  cuda.setInputArray(2, &bias);
  cuda.setOutputArray(0, &zCUDA);
  cuda.setIArguments({kH, kW, sH, sW, pH, pW, dH, dW, paddingMode, dataFormat});
  auto statusCUDA = op.execute(&cuda);

  ASSERT_EQ(sd::Status::OK, statusCUDA);
  ASSERT_TRUE(expOutput.equalsTo(zCUDA));

  // MKL-DNN part
  Context mkl(1);
  mkl.setTargetEngine(samediff::Engine::ENGINE_CPU);
  mkl.setInputArray(0, &input);
  mkl.setInputArray(1, &weights);
  mkl.setInputArray(2, &bias);
  mkl.setOutputArray(0, &zMKL);
  mkl.setIArguments({kH, kW, sH, sW, pH, pW, dH, dW, paddingMode, dataFormat});
  auto statusMKL = op.execute(&mkl);

  zMKL.tickWriteHost();

  ASSERT_EQ(sd::Status::OK, statusMKL);
  ASSERT_TRUE(expOutput.equalsTo(zMKL));
#endif
}
