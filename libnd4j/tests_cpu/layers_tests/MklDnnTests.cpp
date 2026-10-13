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

// config.h defines HAVE_ONEDNN as 0/1 (#cmakedefine01); include it before testing the value.
#include <config.h>

#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
#include <array/NDArrayFactory.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/platform/mkldnn/mkldnnUtils.h>

#include <initializer_list>

#include "testlayers.h"

using namespace sd;

class MklDnnTests : public NDArrayTests {
 public:
};

static void printer(std::initializer_list<sd::ops::platforms::PlatformHelper*> helpers) {
  for (auto v : helpers) {
    sd_printf("Initialized [%s]\n", v->name().c_str());
  }
}

TEST_F(MklDnnTests, helpers_includer) {
  // we need this block, to make sure all helpers are still available within binary, and not optimized out by linker
  // oneDNN helpers register on ENGINE_ONEDNN (mkldnnUtils.h), never ENGINE_CPU.
  sd::ops::platforms::PLATFORM_conv2d_ENGINE_ONEDNN conv2d;
  sd::ops::platforms::PLATFORM_conv2d_bp_ENGINE_ONEDNN conv2d_bp;

  sd::ops::platforms::PLATFORM_conv3dnew_ENGINE_ONEDNN conv3d;
  sd::ops::platforms::PLATFORM_conv3dnew_bp_ENGINE_ONEDNN conv3d_bp;

  sd::ops::platforms::PLATFORM_avgpool2d_ENGINE_ONEDNN avgpool2d;
  sd::ops::platforms::PLATFORM_avgpool2d_bp_ENGINE_ONEDNN avgpool2d_bp;

  sd::ops::platforms::PLATFORM_maxpool2d_ENGINE_ONEDNN maxpool2d;
  sd::ops::platforms::PLATFORM_maxpool2d_bp_ENGINE_ONEDNN maxpool2d_bp;

  sd::ops::platforms::PLATFORM_avgpool3dnew_ENGINE_ONEDNN avgpool3d;
  sd::ops::platforms::PLATFORM_avgpool3dnew_bp_ENGINE_ONEDNN avgpool3d_bp;

  sd::ops::platforms::PLATFORM_maxpool3dnew_ENGINE_ONEDNN maxpool3d;
  sd::ops::platforms::PLATFORM_maxpool3dnew_bp_ENGINE_ONEDNN maxpool3d_bp;

  sd::ops::platforms::PLATFORM_lrn_ENGINE_ONEDNN lrn;

  sd::ops::platforms::PLATFORM_batchnorm_ENGINE_ONEDNN batchnorm;

  sd::ops::platforms::PLATFORM_matmul_ENGINE_ONEDNN matmul;

  sd::ops::platforms::PLATFORM_softmax_ENGINE_ONEDNN softmax;

  sd::ops::platforms::PLATFORM_softmax_bp_ENGINE_ONEDNN softmax_bp;

  sd::ops::platforms::PLATFORM_tanh_ENGINE_ONEDNN tanh;

  sd::ops::platforms::PLATFORM_tanh_bp_ENGINE_ONEDNN tanh_bp;

  sd::ops::platforms::PLATFORM_xw_plus_b_ENGINE_ONEDNN xw_plus_b;

  sd::ops::platforms::PLATFORM_xw_plus_b_bp_ENGINE_ONEDNN xw_plus_b_bp;

  printer({&conv2d,       &conv2d_bp, &conv3d,       &conv3d_bp, &avgpool2d,    &avgpool2d_bp, &maxpool2d,
           &maxpool2d_bp, &avgpool3d, &avgpool3d_bp, &maxpool3d, &maxpool3d_bp, &lrn,          &batchnorm,
           &matmul,       &softmax,   &softmax_bp,   &tanh,      &tanh_bp,      &xw_plus_b,    &xw_plus_b_bp});
}

TEST_F(MklDnnTests, test_tanh_1) {
  auto x = NDArrayFactory::create<float>(1.0f);
  auto z = NDArrayFactory::create<float>(0.0f);

  sd::ops::tanh op;
  auto status = op.execute({&x}, {&z});

  ASSERT_EQ(sd::Status::OK, status);
}

TEST_F(MklDnnTests, test_tanh_2) {
  auto x = NDArrayFactory::create<float>('c', {1}, {1.0f});
  auto z = NDArrayFactory::create<float>('c', {1}, {0.0f});

  sd::ops::tanh op;
  auto status = op.execute({&x}, {&z});

  ASSERT_EQ(sd::Status::OK, status);
}

// oneDNN lrn_across_channels is the centred window 2 * depth + 1: an asymmetric lrn window (INT arg 1 depthAfter !=
// INT arg 0 depthBefore, e.g. an even ONNX LRN size) must be declined before invocation so native computes it. An
// explicit symmetric pair {d, d} is the single-arg window and stays eligible.
TEST_F(MklDnnTests, lrn_asymmetric_window_rejected_by_helper) {
  NDArray x('c', {2, 3, 2, 7}, sd::DataType::FLOAT32);
  NDArray out('c', {2, 3, 2, 7}, sd::DataType::FLOAT32);
  x.linspace(-2., 0.05);

  sd::ops::platforms::PLATFORM_lrn_ENGINE_ONEDNN helper;
  auto usable = [&](const std::vector<sd::LongType>& iArgs) -> bool {
    sd::graph::Context ctx(1);
    ctx.setInputArray(0, &x);
    ctx.setOutputArray(0, &out);
    ctx.setTArguments(std::vector<double>{1.5, 0.3, 0.75});
    ctx.setIArguments(iArgs);
    return helper.isUsable(ctx);
  };

  for (const auto& iArgs : std::vector<std::vector<sd::LongType>>{{0, 1}, {1, 2}, {2, 0}}) {
    EXPECT_FALSE(usable(iArgs)) << helper.name() << " admitted window {" << iArgs[0] << ", " << iArgs[1] << "}";
  }
  EXPECT_TRUE(usable(std::vector<sd::LongType>{2})) << helper.name() << " declined the single-arg window";
  EXPECT_TRUE(usable(std::vector<sd::LongType>{2, 2})) << helper.name() << " declined the explicit symmetric window";
}

#endif
