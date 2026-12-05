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
#include <execution/Engine.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/Environment.h>

#include <initializer_list>
#include <vector>

#include "testlayers.h"

using namespace sd;

class MklDnnTests : public NDArrayTests {
 public:
};

namespace {


}  // namespace

// The retired PLATFORM_<op>_ENGINE_ONEDNN instantiations proved every oneDNN helper was still linked into the binary and
// not optimized out. The evidence is now the registry: ADR-0159 retired the hand-written classes, and onednnOps.cpp
// registers one DerivedDelegationHelper on ENGINE_ONEDNN (never ENGINE_CPU) per canonical KernelSpec row its op list
// resolves. tanh and xw_plus_b_bp are the inverse: oneDNN has no bit-exact tanh primitive, and xw_plus_b_bp is two GEMMs
// plus a reduction, which no single oneDNN op computes (ADR-0184), so neither has a helper and both run natively.
TEST_F(MklDnnTests, helpers_includer) {
  auto& registrator = sd::ops::OpRegistrator::getInstance();
  const auto helperOf = [&registrator](const char* name) -> sd::ops::platforms::PlatformHelper* {
    auto* op = registrator.getOperation(name);
    EXPECT_NE(nullptr, op) << name << " is not a registered op";
    return op == nullptr ? nullptr : registrator.findPlatformHelper(op->getOpHash(), samediff::ENGINE_ONEDNN);
  };

  for (const char* name : {"conv2d", "conv2d_bp", "conv3dnew", "conv3dnew_bp", "avgpool2d", "avgpool2d_bp", "maxpool2d",
                           "maxpool2d_bp", "avgpool3dnew", "avgpool3dnew_bp", "maxpool3dnew", "maxpool3dnew_bp", "lrn",
                           "batchnorm", "matmul", "softmax", "softmax_bp", "xw_plus_b"}) {
    auto* helper = helperOf(name);
    EXPECT_NE(nullptr, helper) << name << ": the oneDNN delegation backend registered no helper on ENGINE_ONEDNN";
    if (helper != nullptr) sd_printf("Initialized [%s]\n", helper->name().c_str());
  }

  EXPECT_EQ(nullptr, helperOf("tanh")) << "oneDNN has no tanh row: tanh runs on the native body";
  EXPECT_EQ(nullptr, helperOf("xw_plus_b_bp")) << "no oneDNN op implements xw_plus_b_bp (ADR-0184): it runs natively";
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
// explicit symmetric pair {d, d} is the single-arg window and stays eligible. The question is about the oneDNN engine
// alone (a CPU artifact walks several helper engines), so it is put to the helper the dispatcher itself would consult
// for ENGINE_ONEDNN: the registry's (op hash, engine) entry, through the version-checked gate selectUsableHelpers uses.
TEST_F(MklDnnTests, lrn_asymmetric_window_rejected_by_helper) {
  NDArray x('c', {2, 3, 2, 7}, sd::DataType::FLOAT32);
  NDArray out('c', {2, 3, 2, 7}, sd::DataType::FLOAT32);
  x.linspace(-2., 0.05);

  sd::ops::lrn op;
  auto* helper = sd::ops::OpRegistrator::getInstance().findPlatformHelper(op.getOpHash(), samediff::ENGINE_ONEDNN);
  ASSERT_NE(nullptr, helper) << "the oneDNN delegation backend registered no lrn helper on ENGINE_ONEDNN";
  auto usable = [&](const std::vector<sd::LongType>& iArgs) -> bool {
    sd::graph::Context ctx(1);
    ctx.setInputArray(0, &x);
    ctx.setOutputArray(0, &out);
    ctx.setTArguments(std::vector<double>{1.5, 0.3, 0.75});
    ctx.setIArguments(iArgs);
    return helper->isUsableWithVersionCheck(ctx);
  };

  for (const auto& iArgs : std::vector<std::vector<sd::LongType>>{{0, 1}, {1, 2}, {2, 0}}) {
    EXPECT_FALSE(usable(iArgs)) << helper->name() << " admitted window {" << iArgs[0] << ", " << iArgs[1] << "}";
  }
  EXPECT_TRUE(usable(std::vector<sd::LongType>{2})) << helper->name() << " declined the single-arg window";
  EXPECT_TRUE(usable(std::vector<sd::LongType>{2, 2})) << helper->name() << " declined the explicit symmetric window";
}

#endif
