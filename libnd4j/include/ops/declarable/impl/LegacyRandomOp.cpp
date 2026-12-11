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
// Created by raver119 on 16.10.2017.
//
#include <array/NDArrayFactory.h>
#include <graph/kernelspec/RandomGenerationContract.h>
#include <helpers/RandomLauncher.h>
#include <legacy/NativeOpExecutioner.h>
#include <loops/random.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/LegacyRandomOp.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/helpers/assign.h>
#include <ops/declarable/helpers/random.h>
#include <system/common.h>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN

LegacyRandomOp::LegacyRandomOp() : LegacyOp(1) {
  this->getOpDescriptor()->addTraits(OP_TRAIT_STATEFUL);
}

LegacyRandomOp::LegacyRandomOp(int opNum) : LegacyOp(1, opNum) {
  this->getOpDescriptor()->addTraits(OP_TRAIT_STATEFUL);
  // Every RANDOM_OPS functor writes each output element from a value
  // generator: Linspace from its arithmetic sequence, the rest from their
  // RandomGenerationContract draw (dropout variants apply the drawn mask to
  // their input, like the modern dropout op). The KernelSpec table places
  // each of them in CONSTANT_GENERATION, which this descriptor must state.
  this->getOpDescriptor()->addTraits(OP_TRAIT_CONSTANT_GENERATION | OP_TRAIT_FULLY_WRITING);
}

LegacyOp* LegacyRandomOp::clone() { return new LegacyRandomOp(this->_opNum); }

template <typename T>
Status LegacyRandomOp::validateAndExecute_(Context& block, NDArray* z) {
  // Generator-only random ops have no tensor input; transform-style random ops
  // still use input[0]. Keep the shared implementation valid for both forms.
  auto input = block.width() > 0 ? INPUT_VARIABLE(0) : nullptr;

  int opNum = block.opNum() < 0 ? this->_opNum : block.opNum();

  switch (opNum) {
    case random::UniformDistribution: {
      // uniform distribution
      T from, to;
      if (block.width() > 2) {
        auto arg1 = INPUT_VARIABLE(1);
        auto arg2 = INPUT_VARIABLE(2);
        REQUIRE_TRUE(arg1->isScalar(), 0, "Uniform: Second argument must be scalar");
        REQUIRE_TRUE(arg2->isScalar(), 0, "Uniform: Third argument must be scalar");

        from = arg1->e<T>(0);
        to = arg2->e<T>(0);
      } else if (block.getTArguments()->size() == 2) {
        from = T_ARG(0);
        to = T_ARG(1);
      } else {
        REQUIRE_TRUE(false, 0, "Uniform requires either TArgs or 3 arguments to be present");
      }


      RandomLauncher::fillUniform(block.launchContext(), block.randomGenerator(), z, from, to);

    } break;
    case random::DropOut: {
      REQUIRE_TRUE(input != nullptr, 0, "DropOut requires an input array");

      T prob;
      if (block.width() > 1) {
        auto arg = INPUT_VARIABLE(1);
        REQUIRE_TRUE(arg->isScalar(), 0, "DropOut: Second argument must be scalar");

        prob = arg->e<T>(0);
      } else if (block.getTArguments()->size() > 0) {
        prob = T_ARG(0);
      } else {
        REQUIRE_TRUE(false, 0, "DropOut requires either TArgs or second argument to be present");
      }

      // An in-place draw already holds x in z. A draw buffer in the compute type (the stored path)
      // is a different array even when the op is in place, so it takes x from the input.
      if (!block.isInplace() || z != input) z->assign(input);

      RandomLauncher::applyDropOut(block.launchContext(), block.randomGenerator(), z, prob);
    } break;
    case random::DropOutInverted: {
      REQUIRE_TRUE(input != nullptr, 0, "DropOutInverted requires an input array");
      // Legacy inverted dropout: kept -> x / p, dropped -> 0, p = retain probability
      // (ops/random_ops.h DropOutInverted). The custom `dropout` op is a different contract
      // (unscaled output, INT_ARG seed, binary mask output) and must not be substituted here.

      T prob;
      if (block.width() > 1) {
        auto arg = INPUT_VARIABLE(1);
        REQUIRE_TRUE(arg->isScalar(), 0, "DropOutInverted: Second argument must be scalar");

        prob = arg->e<T>(0);
      } else if (block.getTArguments()->size() > 0) {
        prob = T_ARG(0);
      } else {
        REQUIRE_TRUE(false, 0, "DropOutInverted requires either TArgs or second argument to be present");
      }

      // An in-place draw already holds x in z. A draw buffer in the compute type (the stored path)
      // is a different array even when the op is in place, so it takes x from the input.
      if (!block.isInplace() || z != input) z->assign(input);

      RandomLauncher::applyInvertedDropOut(block.launchContext(), block.randomGenerator(), z, prob);
    } break;
    case random::GaussianDistribution: {
      // gaussian distribution
      T mean, stdev;
      if (block.width() > 2) {
        auto arg1 = INPUT_VARIABLE(1);
        auto arg2 = INPUT_VARIABLE(2);
        REQUIRE_TRUE(arg1->isScalar(), 0, "Gaussian: Second argument must be scalar");
        REQUIRE_TRUE(arg2->isScalar(), 0, "Gaussian: Third argument must be scalar");

        mean = arg1->e<T>(0);
        stdev = arg2->e<T>(0);
      } else if (block.getTArguments()->size() == 2) {
        mean = T_ARG(0);
        stdev = T_ARG(1);
      } else {
        REQUIRE_TRUE(false, 0, "Gaussian requires either TArgs or 3 arguments to be present");
      }

      if (block.shapeFunctionOverride() && input != nullptr) {
        REQUIRE_TRUE(input->lengthOf() == z->lengthOf(), 0,
                     "Gaussian: per-element means length (%lld) must match output length (%lld)",
                     (long long)input->lengthOf(), (long long)z->lengthOf());
        auto* outVar = OUTPUT_VARIABLE(0);
        const bool castStored = (z != outVar && input->dataType() == outVar->dataType());
        NDArray* yDrawn = castStored ? input->cast(z->dataType()) : input;
        ExtraArguments extras({static_cast<double>(mean), static_cast<double>(stdev)});
        NDArray::prepareSpecialUse({z}, {yDrawn});
        NativeOpExecutioner::execRandom(block.launchContext(), random::GaussianDistribution,
                                        &block.randomGenerator(), sd::LegacyTensorArg::fromArray(z),
                                        sd::LegacyTensorArg::fromArray(yDrawn), sd::LegacyTensorArg::fromArray(z),
                                        extras.argumentsAsT(z->dataType()));
        NDArray::registerSpecialUse({z}, {yDrawn});
        if (yDrawn != input) delete yDrawn;
      } else {
        // Generator-only form: no shape tensor; the output already has the shape either way.
        REQUIRE_TRUE(input == nullptr || input->isVector(), 0, "Gaussian requires pure shape as first argument");

        RandomLauncher::fillGaussian(block.launchContext(), block.randomGenerator(), z, mean, stdev);
      }

    } break;
    case random::BernoulliDistribution: {
      // bernoulli distribution
      T prob;
      if (block.width() > 1) {
        auto arg1 = INPUT_VARIABLE(1);
        REQUIRE_TRUE(arg1->isScalar(), 0, "Bernoulli: Second argument must be scalar");

        prob = arg1->e<T>(0);
      } else if (block.getTArguments()->size() > 0) {
        prob = T_ARG(0);
      } else {
        REQUIRE_TRUE(false, 0, "Bernoulli requires either 1 TArg or 2 arguments to be present");
      }

      if (block.shapeFunctionOverride() && input != nullptr) {
        REQUIRE_TRUE(input->lengthOf() == z->lengthOf(), 0,
                     "Bernoulli: per-element probability length (%lld) must match output length (%lld)",
                     (long long)input->lengthOf(), (long long)z->lengthOf());
        auto* outVar = OUTPUT_VARIABLE(0);
        const bool castStored = (z != outVar && input->dataType() == outVar->dataType());
        NDArray* xDrawn = castStored ? input->cast(z->dataType()) : input;
        ExtraArguments extras({static_cast<double>(prob)});
        NDArray::prepareSpecialUse({z}, {xDrawn});
        NativeOpExecutioner::execRandom(block.launchContext(), random::BernoulliDistribution,
                                        &block.randomGenerator(), sd::LegacyTensorArg::fromArray(xDrawn),
                                        sd::LegacyTensorArg::fromArray(z), extras.argumentsAsT(z->dataType()));
        NDArray::registerSpecialUse({z}, {xDrawn});
        if (xDrawn != input) delete xDrawn;
      } else {
        // Generator-only form: no shape tensor; the output already has the shape either way.
        REQUIRE_TRUE(input == nullptr || input->isVector(), 0, "Bernoulli requires pure shape as first argument");

        RandomLauncher::fillBernoulli(block.launchContext(), block.randomGenerator(), z, prob);
      }

    } break;
    case random::BinomialDistribution:
    case random::BinomialDistributionEx: {
      // Binomial distribution: both legacy ops draw `trials` Bernoulli samples with probability prob
      T prob;
      int trials;
      if (block.width() > 2) {
        auto arg1 = INPUT_VARIABLE(1);
        auto arg2 = INPUT_VARIABLE(2);
        REQUIRE_TRUE(arg1->isScalar(), 0, "Binomial: Second argument must be scalar");
        REQUIRE_TRUE(arg2->isScalar(), 0, "Binomial: Third argument must be scalar");

        trials = arg1->e<int>(0);
        prob = arg2->e<T>(0);
      } else if (block.getTArguments()->size() == 2 && block.getIArguments()->empty()) {
        // The legacy ops' extra arguments, in the order the kernels read them: [trials, prob]
        trials = static_cast<int>(T_ARG(0));
        prob = T_ARG(1);
      } else if (block.getTArguments()->size() == 1 && block.getIArguments()->size() == 1) {
        trials = INT_ARG(0);
        prob = T_ARG(0);
      } else {
        REQUIRE_TRUE(false, 0, "Binomial requires either TArgs/IArgs or 3 arguments to be present");
      }

      if (block.shapeFunctionOverride() && input != nullptr) {
        auto* outVar = OUTPUT_VARIABLE(0);
        NDArray* ySrc = (opNum == random::BinomialDistributionEx && block.width() == 2) ? INPUT_VARIABLE(1) : input;
        const bool castStored = (z != outVar && ySrc->dataType() == outVar->dataType());
        NDArray* yDrawn = (castStored || ySrc->dataType() != z->dataType()) ? ySrc->cast(z->dataType()) : ySrc;
        ExtraArguments extras({static_cast<double>(trials), static_cast<double>(prob)});
        NDArray::prepareSpecialUse({z}, {yDrawn});
        NativeOpExecutioner::execRandom(block.launchContext(), opNum, &block.randomGenerator(),
                                        sd::LegacyTensorArg::fromArray(z), sd::LegacyTensorArg::fromArray(yDrawn),
                                        sd::LegacyTensorArg::fromArray(z), extras.argumentsAsT(z->dataType()));
        NDArray::registerSpecialUse({z}, {yDrawn});
        if (yDrawn != ySrc) delete yDrawn;
      } else {
        // Generator-only form: no shape tensor; the output already has the shape either way.
        REQUIRE_TRUE(input == nullptr || input->isVector(), 0, "Binomial requires pure shape as first argument");

        RandomLauncher::fillBinomial(block.launchContext(), block.randomGenerator(), z, trials, prob);
      }

    } break;
    case random::LogNormalDistribution: {
      // lognorm distribution
      T mean, stdev;
      if (block.width() > 2) {
        auto arg1 = INPUT_VARIABLE(1);
        auto arg2 = INPUT_VARIABLE(2);
        REQUIRE_TRUE(arg1->isScalar(), 0, "LogNormal: Second argument must be scalar");
        REQUIRE_TRUE(arg2->isScalar(), 0, "LogNormal: Third argument must be scalar");

        mean = arg1->e<T>(0);
        stdev = arg2->e<T>(0);
      } else if (block.getTArguments()->size() == 2) {
        mean = T_ARG(0);
        stdev = T_ARG(1);
      } else {
        REQUIRE_TRUE(false, 0, "LogNormal requires either TArgs or 3 arguments to be present");
      }

      if (block.shapeFunctionOverride() && input != nullptr) {
        REQUIRE_TRUE(input->lengthOf() == z->lengthOf(), 0,
                     "LogNormal: per-element means length (%lld) must match output length (%lld)",
                     (long long)input->lengthOf(), (long long)z->lengthOf());
        auto* outVar = OUTPUT_VARIABLE(0);
        const bool castStored = (z != outVar && input->dataType() == outVar->dataType());
        NDArray* yDrawn = castStored ? input->cast(z->dataType()) : input;
        ExtraArguments extras({static_cast<double>(mean), static_cast<double>(stdev)});
        NDArray::prepareSpecialUse({z}, {yDrawn});
        NativeOpExecutioner::execRandom(block.launchContext(), random::LogNormalDistribution,
                                        &block.randomGenerator(), sd::LegacyTensorArg::fromArray(z),
                                        sd::LegacyTensorArg::fromArray(yDrawn), sd::LegacyTensorArg::fromArray(z),
                                        extras.argumentsAsT(z->dataType()));
        NDArray::registerSpecialUse({z}, {yDrawn});
        if (yDrawn != input) delete yDrawn;
      } else {
        // Generator-only form: no shape tensor; the output already has the shape either way.
        REQUIRE_TRUE(input == nullptr || input->isVector(), 0, "LogNormal requires pure shape as first argument");

        RandomLauncher::fillLogNormal(block.launchContext(), block.randomGenerator(), z, mean, stdev);
      }

    } break;
    case random::TruncatedNormalDistribution: {
      // truncated norm distribution
      T mean, stdev;
      if (block.width() > 2) {
        auto arg1 = INPUT_VARIABLE(1);
        auto arg2 = INPUT_VARIABLE(2);
        REQUIRE_TRUE(arg1->isScalar(), 0, "TruncatedNormal: Second argument must be scalar");
        REQUIRE_TRUE(arg2->isScalar(), 0, "TruncatedNormal: Third argument must be scalar");

        mean = arg1->e<T>(0);
        stdev = arg2->e<T>(0);
      } else if (block.getTArguments()->size() == 2) {
        mean = T_ARG(0);
        stdev = T_ARG(1);
      } else {
        REQUIRE_TRUE(false, 0, "TruncatedNormal requires either TArgs or 3 arguments to be present");
      }

      if (block.shapeFunctionOverride() && input != nullptr) {
        REQUIRE_TRUE(input->lengthOf() == z->lengthOf(), 0,
                     "TruncatedNormal: per-element means length (%lld) must match output length (%lld)",
                     (long long)input->lengthOf(), (long long)z->lengthOf());
        auto* outVar = OUTPUT_VARIABLE(0);
        const bool castStored = (z != outVar && input->dataType() == outVar->dataType());
        NDArray* yDrawn = castStored ? input->cast(z->dataType()) : input;
        ExtraArguments extras({static_cast<double>(mean), static_cast<double>(stdev)});
        NDArray::prepareSpecialUse({z}, {yDrawn});
        NativeOpExecutioner::execRandom(block.launchContext(), random::TruncatedNormalDistribution,
                                        &block.randomGenerator(), sd::LegacyTensorArg::fromArray(z),
                                        sd::LegacyTensorArg::fromArray(yDrawn), sd::LegacyTensorArg::fromArray(z),
                                        extras.argumentsAsT(z->dataType()));
        NDArray::registerSpecialUse({z}, {yDrawn});
        if (yDrawn != input) delete yDrawn;
      } else {
        // Generator-only form: no shape tensor; the output already has the shape either way.
        REQUIRE_TRUE(input == nullptr || input->isVector(), 0, "TruncatedNormal requires pure shape as first argument");

        RandomLauncher::fillTruncatedNormal(block.launchContext(), block.randomGenerator(), z, mean, stdev);
      }
    } break;
    case random::PoissonDistribution: {
      // Poisson samples with rate lambda
      T lambda;
      if (block.width() > 1) {
        auto arg1 = INPUT_VARIABLE(1);
        REQUIRE_TRUE(arg1->isScalar(), 0, "Poisson: Second argument must be scalar");

        lambda = arg1->e<T>(0);
      } else if (block.getTArguments()->size() == 1) {
        lambda = T_ARG(0);
      } else {
        REQUIRE_TRUE(false, 0, "Poisson requires either 1 TArg or 2 arguments to be present");
      }

      if (block.shapeFunctionOverride() && input != nullptr) {
        REQUIRE_TRUE(input->lengthOf() == z->lengthOf(), 0,
                     "Poisson: per-element lambda length (%lld) must match output length (%lld)",
                     (long long)input->lengthOf(), (long long)z->lengthOf());
        auto* outVar = OUTPUT_VARIABLE(0);
        const bool castStored = (z != outVar && input->dataType() == outVar->dataType());
        NDArray* xDrawn = castStored ? input->cast(z->dataType()) : input;
        ExtraArguments extras({static_cast<double>(lambda)});
        NDArray::prepareSpecialUse({z}, {xDrawn});
        NativeOpExecutioner::execRandom(block.launchContext(), random::PoissonDistribution,
                                        &block.randomGenerator(), sd::LegacyTensorArg::fromArray(xDrawn),
                                        sd::LegacyTensorArg::fromArray(z), extras.argumentsAsT(z->dataType()));
        NDArray::registerSpecialUse({z}, {xDrawn});
        if (xDrawn != input) delete xDrawn;
      } else {
        // Generator-only form: no shape tensor; the output already has the shape either way.
        REQUIRE_TRUE(input == nullptr || input->isVector(), 0, "Poisson requires pure shape as first argument");

        RandomLauncher::fillPoisson(block.launchContext(), block.randomGenerator(), z, lambda);
      }
    } break;
    case random::GammaDistribution: {
      // Gamma samples with shape alpha and rate beta
      T alpha, beta;
      if (block.width() > 2) {
        auto arg1 = INPUT_VARIABLE(1);
        auto arg2 = INPUT_VARIABLE(2);
        REQUIRE_TRUE(arg1->isScalar(), 0, "Gamma: Second argument must be scalar");
        REQUIRE_TRUE(arg2->isScalar(), 0, "Gamma: Third argument must be scalar");

        alpha = arg1->e<T>(0);
        beta = arg2->e<T>(0);
      } else if (block.getTArguments()->size() == 2) {
        alpha = T_ARG(0);
        beta = T_ARG(1);
      } else {
        REQUIRE_TRUE(false, 0, "Gamma requires either 2 TArgs or 3 arguments to be present");
      }

      if (block.shapeFunctionOverride() && input != nullptr) {
        REQUIRE_TRUE(input->lengthOf() == z->lengthOf(), 0,
                     "Gamma: per-element alpha length (%lld) must match output length (%lld)",
                     (long long)input->lengthOf(), (long long)z->lengthOf());
        auto* outVar = OUTPUT_VARIABLE(0);
        const bool castStoredX = (z != outVar && input->dataType() == outVar->dataType());
        NDArray* xDrawn = castStoredX ? input->cast(z->dataType()) : input;
        ExtraArguments extras({static_cast<double>(alpha), static_cast<double>(beta)});
        // Per-element beta (y) is INPUT_VARIABLE(1) only when block.width() == 2 (parameters from TArgs);
        // when block.width() > 2, inputs 1 and 2 are the scalar alpha and beta parameters read above.
        if (block.width() == 2) {
          auto y = INPUT_VARIABLE(1);
          REQUIRE_TRUE(y->lengthOf() == z->lengthOf(), 0,
                       "Gamma: per-element beta length (%lld) must match output length (%lld)",
                       (long long)y->lengthOf(), (long long)z->lengthOf());
          const bool castStoredY = (z != outVar && y->dataType() == outVar->dataType());
          NDArray* yDrawn = castStoredY ? y->cast(z->dataType()) : y;
          NDArray::prepareSpecialUse({z}, {xDrawn, yDrawn});
          NativeOpExecutioner::execRandom(block.launchContext(), random::GammaDistribution,
                                          &block.randomGenerator(), sd::LegacyTensorArg::fromArray(xDrawn),
                                          sd::LegacyTensorArg::fromArray(yDrawn), sd::LegacyTensorArg::fromArray(z),
                                          extras.argumentsAsT(z->dataType()));
          NDArray::registerSpecialUse({z}, {xDrawn, yDrawn});
          if (yDrawn != y) delete yDrawn;
        } else {
          NDArray::prepareSpecialUse({z}, {xDrawn});
          NativeOpExecutioner::execRandom(block.launchContext(), random::GammaDistribution,
                                          &block.randomGenerator(), sd::LegacyTensorArg::fromArray(xDrawn),
                                          sd::LegacyTensorArg::fromArray(z), extras.argumentsAsT(z->dataType()));
          NDArray::registerSpecialUse({z}, {xDrawn});
        }
        if (xDrawn != input) delete xDrawn;
      } else {
        // Generator-only form: no shape tensor; the output already has the shape either way.
        REQUIRE_TRUE(input == nullptr || input->isVector(), 0, "Gamma requires pure shape as first argument");

        RandomLauncher::fillGamma(block.launchContext(), block.randomGenerator(), z, alpha, beta);
      }
    } break;
    case random::ExponentialDistribution:
    case random::ExponentialDistributionInv: {
      // Exponential samples with rate lambda; the Inv op is the inverse-CDF draw (ops/random_ops.h)
      T lambda;
      if (block.width() > 1) {
        auto arg1 = INPUT_VARIABLE(1);
        REQUIRE_TRUE(arg1->isScalar(), 0, "Exponential: Second argument must be scalar");

        lambda = arg1->e<T>(0);
      } else if (block.getTArguments()->size() == 1) {
        lambda = T_ARG(0);
      } else {
        REQUIRE_TRUE(false, 0, "Exponential requires either 1 TArg or 2 arguments to be present");
      }

      if (block.shapeFunctionOverride() && input != nullptr) {
        REQUIRE_TRUE(input->lengthOf() == z->lengthOf(), 0,
                     "Exponential: per-element lambda length (%lld) must match output length (%lld)",
                     (long long)input->lengthOf(), (long long)z->lengthOf());
        auto* outVar = OUTPUT_VARIABLE(0);
        const bool castStored = (z != outVar && input->dataType() == outVar->dataType());
        NDArray* xDrawn = castStored ? input->cast(z->dataType()) : input;
        ExtraArguments extras({static_cast<double>(lambda)});
        NDArray::prepareSpecialUse({z}, {xDrawn});
        NativeOpExecutioner::execRandom(block.launchContext(), opNum, &block.randomGenerator(),
                                        sd::LegacyTensorArg::fromArray(xDrawn), sd::LegacyTensorArg::fromArray(z),
                                        extras.argumentsAsT(z->dataType()));
        NDArray::registerSpecialUse({z}, {xDrawn});
        if (xDrawn != input) delete xDrawn;
      } else {
        // Generator-only form: no shape tensor; the output already has the shape either way.
        REQUIRE_TRUE(input == nullptr || input->isVector(), 0, "Exponential requires pure shape as first argument");

        if (opNum == random::ExponentialDistribution)
          RandomLauncher::fillExponential(block.launchContext(), block.randomGenerator(), z, lambda);
        else
          RandomLauncher::fillExponentialInv(block.launchContext(), block.randomGenerator(), z, lambda);
      }
    } break;
    case random::ProbablisticMerge: {
      // z[i] = draw <= probability ? y[i] : x[i] (ops/random_ops.h): both operands are data
      REQUIRE_TRUE(input != nullptr && block.width() > 1, 0, "ProbablisticMerge requires two input arrays");
      auto y = INPUT_VARIABLE(1);

      T probability;
      if (block.width() > 2) {
        auto arg = INPUT_VARIABLE(2);
        REQUIRE_TRUE(arg->isScalar(), 0, "ProbablisticMerge: Third argument must be scalar");

        probability = arg->e<T>(0);
      } else if (block.getTArguments()->size() == 1) {
        probability = T_ARG(0);
      } else {
        REQUIRE_TRUE(false, 0, "ProbablisticMerge requires either 1 TArg or 3 arguments to be present");
      }

      REQUIRE_TRUE(input->lengthOf() == z->lengthOf() && y->lengthOf() == z->lengthOf(), 0,
                   "ProbablisticMerge: both inputs must hold as many elements as the output: %lld and %lld vs %lld",
                   (long long)input->lengthOf(), (long long)y->lengthOf(), (long long)z->lengthOf());

      // The draw loop reads both operands in z's type. A draw buffer in the compute type (the stored
      // path) differs from a non-floating operand, which is converted once, as DropOut's input is.
      NDArray* xDrawn = input->dataType() == z->dataType() ? input : input->cast(z->dataType());
      NDArray* yDrawn = y->dataType() == z->dataType() ? y : y->cast(z->dataType());

      RandomLauncher::applyProbablisticMerge(block.launchContext(), block.randomGenerator(), xDrawn, yDrawn,
                                             probability, z);

      if (xDrawn != input) delete xDrawn;
      if (yDrawn != y) delete yDrawn;
    } break;
    case random::AlphaDropOut: {
      REQUIRE_TRUE(input != nullptr, 0, "AlphaDropOut requires an input array");

      T prob, a, b, pa;
      if (block.width() > 4) {
        auto arg1 = INPUT_VARIABLE(1);
        auto arg2 = INPUT_VARIABLE(2);
        auto arg3 = INPUT_VARIABLE(3);
        auto arg4 = INPUT_VARIABLE(4);
        REQUIRE_TRUE(arg1->isScalar(), 0, "AlphaDropOut: Second argument must be scalar");
        REQUIRE_TRUE(arg2->isScalar(), 0, "AlphaDropOut: Third argument must be scalar");
        REQUIRE_TRUE(arg3->isScalar(), 0, "AlphaDropOut: Fourth argument must be scalar");
        REQUIRE_TRUE(arg4->isScalar(), 0, "AlphaDropOut: Fifth argument must be scalar");

        prob = arg1->e<T>(0);
        a = arg2->e<T>(0);
        b = arg3->e<T>(0);
        pa = arg4->e<T>(0);
      } else if (block.getTArguments()->size() == 4) {
        prob = T_ARG(0);
        a = T_ARG(1);
        b = T_ARG(2);
        pa = T_ARG(3);
      } else {
        REQUIRE_TRUE(false, 0, "AlphaDropOut requires either TArgs or 5 arguments to be present");
      }

      // An in-place draw already holds x in z. A draw buffer in the compute type (the stored path)
      // is a different array even when the op is in place, so it takes x from the input.
      if (!block.isInplace() || z != input) z->assign(input);

      RandomLauncher::applyAlphaDropOut(block.launchContext(), block.randomGenerator(), z, prob, a, b, pa);
    } break;
    case random::Linspace: {
      // Linspace never reads x (random_ops.h's own op() comment: "No-operand (idx) form only").
      // Java's random.impl.Linspace always sends extraArgs = {from, to, step} as 3 TArgs and
      // leaves the op with zero tensor inputs (x/y forced null); a 3-tensor-input form is kept
      // as a fallback for callers that wire start/to/step as scalars instead. Either way the
      // triple feeds the same formula as random_ops.h's Linspace::op: step == 0 derives the step
      // from (to - from) / (length - 1) (the lerp branch), step != 0 uses it literally.
      double from, to, step;
      if (block.width() > 2) {
        auto arg1 = INPUT_VARIABLE(0);
        auto arg2 = INPUT_VARIABLE(1);
        auto arg3 = INPUT_VARIABLE(2);
        REQUIRE_TRUE(arg1->isScalar(), 0, "Linspace: First argument must be scalar");
        REQUIRE_TRUE(arg2->isScalar(), 0, "Linspace: Second argument must be scalar");
        REQUIRE_TRUE(arg3->isScalar(), 0, "Linspace: Third argument must be scalar");
        from = arg1->e<double>(0);
        to = arg2->e<double>(0);
        step = arg3->e<double>(0);
      } else if (block.getTArguments()->size() == 3) {
        from = T_ARG(0);
        to = T_ARG(1);
        step = T_ARG(2);
      } else {
        REQUIRE_TRUE(false, 0, "Linspace requires either TArgs or 3 arguments to be present");
      }

      if (z->isR()) {
        ExtraArguments extras({from, to, step});
        NDArray::prepareSpecialUse({z}, {});
        NativeOpExecutioner::execRandom(block.launchContext(), random::Linspace, &block.randomGenerator(),
                                        sd::LegacyTensorArg::fromArray(z), extras.argumentsAsT(z->dataType()));
        NDArray::registerSpecialUse({z}, {});
      } else if (step == 0.0) {
        z->linspace(from, (to - from) / (static_cast<double>(z->lengthOf()) - 1.));
      } else {
        z->linspace(from, step);
      }
    } break;
    default: {
      const std::string message =
          "LegacyRandomOp: unknown random operation number " +
          std::to_string(opNum);
      safeSetErrorContext(static_cast<int>(Status::KERNEL_FAILURE), message.c_str());
      return Status::KERNEL_FAILURE;
    }
  }

  traceExecIfNeeded(block);

  return Status::OK;
}

Status LegacyRandomOp::validateAndExecute(Context& block) {
  auto z = OUTPUT_VARIABLE(0);
  int opNum = block.opNum() < 0 ? this->_opNum : block.opNum();
  // choice (opNum random::Choice): source/output dtype is not restricted to
  // SD_FLOAT_TYPES (BOOL/INT*/UINT*/FLOAT* source are all valid), and probabilities may
  // legitimately have a different dtype than source/z -- it cannot go
  // through the SD_FLOAT_TYPES-templated validateAndExecute_<T> selector below (T there is
  // always bound to z's dtype among float types only), so it is validated and dispatched
  // directly here instead, via loops/random.h's execChoice (defined per backend beside
  // its execRandom; see that declaration).
  if (opNum == random::Choice) {
    auto source = INPUT_VARIABLE(0);
    auto probabilities = INPUT_VARIABLE(1);

    const DataType stored = probabilities->dataType();
    REQUIRE_TRUE(stored != DataType::UNKNOWN && !DataTypeUtils::isS(stored), 0,
                "choice: probabilities hold no element values (%s)", DataTypeUtils::asString(stored).c_str());
    REQUIRE_TRUE(z->dataType() == source->dataType(), 0,
                "choice: output dtype must match source dtype: %s vs %s",
                DataTypeUtils::asString(z->dataType()).c_str(),
                DataTypeUtils::asString(source->dataType()).c_str());
    REQUIRE_TRUE(source->lengthOf() == probabilities->lengthOf(), 0,
                "choice: source/probabilities length mismatch: %lld vs %lld",
                (long long)source->lengthOf(), (long long)probabilities->lengthOf());

    // The draw and the CDF walk run in the probabilities' type where the draw loops instantiate it
    // (kernelspec::randomFamilyDrawStorage: a float of 16 bits or more). Probabilities of any other
    // storage (BOOL, INT*, UINT*, FP8) are converted once to their floating compute type, the same
    // type the Choice row's program loads them in and draws in (RandomStageHooks.cpp drawnStorageOf).
    const DataType walk = kernelspec::randomFamilyDrawStorage(stored);
    if (walk == stored) {
      functions::random::execChoice(block.launchContext(), block.randomGenerator(), source, probabilities, z);
      return Status::OK;
    }
    std::vector<LongType>* shape = probabilities->getShapeAsVector();
    NDArray* walked = NDArrayFactory::create(walk, 'c', *shape, block.launchContext());
    delete shape;
#if defined(SD_VULKAN)
    walked->assign(probabilities);
#else
    helpers::assign(block.launchContext(), walked, probabilities);
#endif
    functions::random::execChoice(block.launchContext(), block.randomGenerator(), source, walked, z);
    delete walked;
    return Status::OK;
  }
  // The draw loops (loops/{cpu,cuda}/random) instantiate exactly SD_FLOAT_TYPES: a floating output
  // is drawn in its own type. Every other storage (BOOL, INT*, UINT*, FP8) is drawn in the floating
  // compute type and converted on store. kernelspec::randomFamilyDrawStorage is that rule, the one
  // the shared random programs bind their arithmetic by; a storage with no element values (string,
  // UNKNOWN) is not a floating type and is rejected by the stored path.
  const DataType storage = z->dataType();
  if (DataTypeUtils::isR(storage) && kernelspec::randomFamilyDrawStorage(storage) == storage) {
    BUILD_SINGLE_SELECTOR(storage, return validateAndExecute_, (block, z), SD_FLOAT_TYPES);
  }
  return validateAndExecuteStored_(block, z);
}

// Non-floating output storage: the contract every KernelSpec random row states
// (KernelSpecOpTable.cpp's legacyRandomRow rows; RandomStageHooks.cpp's randomFamilyComputeType) --
// the op draws in its floating compute type and the value is converted to z's storage exactly once,
// on store. Native draws in z's own type only where that type is one the draw loops instantiate
// (validateAndExecute above), so this is the one central stage for every other storage; no
// distribution has its own integer/bool variant.
//
//   * compute type: kernelspec::randomFamilyComputeType(storage) -- FLOAT32 (DOUBLE for 8-byte
//     integers), the same type the shared programs draw in.
//   * store rule: sd::ops::helpers::assign (CPU/CUDA), the framework's conversion for every element
//     type pair, which converts through sd::sd_cast (types/saturating_cast.h): float -> integer is
//     NaN -> 0, truncate toward zero, clamp to the destination's range; anything -> BOOL is x != 0
//     (NaN true). This is kernelspec's ConversionRule::SATURATING_FLOAT_TO_INT / TO_BOOL
//     (ConversionCompositions.h), which the reference lane's storeTensor applies. Vulkan has no
//     declarable-helper assign; its own NDArray::assign lowering converts.
//   * RNG: the draw is the unchanged floating draw (same counters, same rewind), so the generator
//     advances by exactly z's length, as it does for a floating output.
//   * Integer UniformDistribution is the one exception: its row is the typed, bit-exact integer
//     draw (RandomStageHooks.cpp integerUniformPlan: RandomGenerator::relativeT<T>(i, from, to),
//     scaleUnitIntoIntegerRange), not a float draw. On CPU/CUDA it runs through
//     helpers::fillRandomUniform -- the same typed fill the modern randomuniform op uses -- with the
//     bounds truncated into the storage by NDArrayFactory::create(storage, bound) (NDArray::p, which
//     is sd_cast); on Vulkan the central LEGACY_RANDOM lowering runs that same plan.
//   * Linspace is an arithmetic sequence, not a draw: NDArray::linspace already fills any storage.
Status LegacyRandomOp::validateAndExecuteStored_(Context& block, NDArray* z) {
  const DataType storage = z->dataType();
  if (storage == DataType::UNKNOWN || DataTypeUtils::isS(storage)) {
    const std::string message =
        "LegacyRandomOp: unsupported output dtype " + std::to_string(static_cast<int>(storage));
    safeSetErrorContext(static_cast<int>(Status::KERNEL_FAILURE), message.c_str());
    return Status::KERNEL_FAILURE;
  }
  const int opNum = block.opNum() < 0 ? this->_opNum : block.opNum();
  const DataType compute = kernelspec::randomFamilyComputeType(storage);

  // The template argument only types the draw's scalar arguments; Linspace reads none of them and
  // fills z itself.
  if (opNum == random::Linspace) {
    BUILD_SINGLE_SELECTOR(compute, return validateAndExecute_, (block, z), SD_FLOAT_TYPES);
  }

  // A zero-extent output draws nothing and leaves the generator as it was (ADR-0126).
  if (z->lengthOf() == 0) {
    traceExecIfNeeded(block);
    return Status::OK;
  }

  if (opNum == random::UniformDistribution && DataTypeUtils::isZ(storage)) {
    double from, to;
    if (block.width() > 2) {
      auto arg1 = INPUT_VARIABLE(1);
      auto arg2 = INPUT_VARIABLE(2);
      REQUIRE_TRUE(arg1->isScalar(), 0, "Uniform: Second argument must be scalar");
      REQUIRE_TRUE(arg2->isScalar(), 0, "Uniform: Third argument must be scalar");

      from = arg1->e<double>(0);
      to = arg2->e<double>(0);
    } else if (block.getTArguments()->size() == 2) {
      from = T_ARG(0);
      to = T_ARG(1);
    } else {
      REQUIRE_TRUE(false, 0, "Uniform requires either TArgs or 3 arguments to be present");
    }

#if defined(SD_VULKAN)
    // The Vulkan chip's central LEGACY_RANDOM lowering draws an integer z through the shared
    // RandomStageHooks integerUniformPlan (the same bit-exact relativeT<T>(i, from, to) draw), with
    // the bounds carried as z-typed extra arguments (RandomLauncher -> ExtraArguments::argumentsAsT).
    RandomLauncher::fillUniform(block.launchContext(), block.randomGenerator(), z, from, to);
#else
    NDArray* low = NDArrayFactory::create(storage, from, block.launchContext());
    NDArray* high = NDArrayFactory::create(storage, to, block.launchContext());
    helpers::fillRandomUniform(block.launchContext(), block.randomGenerator(), low, high, z);
    delete low;
    delete high;
#endif
    traceExecIfNeeded(block);
    return Status::OK;
  }

  std::vector<LongType>* shape = z->getShapeAsVector();
  NDArray* drawn = NDArrayFactory::create(compute, 'c', *shape, block.launchContext());
  delete shape;

  Status status = Status::OK;
  BUILD_SINGLE_SELECTOR(compute, status = validateAndExecute_, (block, drawn), SD_FLOAT_TYPES);
  if (status == Status::OK) {
#if defined(SD_VULKAN)
    z->assign(drawn);
#else
    helpers::assign(block.launchContext(), z, drawn);
#endif
  }
  delete drawn;
  return status;
}

/**
 * For transform operations, output shape always equals to input shape. With just a few exclusions, like im2col and
 * col2im. But these ops already have CustomOp implementations.
 *
 */
ShapeList* LegacyRandomOp::calculateOutputShape(ShapeList* inputShape, Context& block) {
  // The generator-only form validateAndExecute_ admits (width 0: Java's
  // random.impl.Linspace and every BaseRandomOp(SameDiff, long[] shape) op) has
  // no tensor input to carry the shape. Its shape lives in the caller
  // (BaseRandomOp.shape) and arrives as the caller-provided output, the only
  // shape authority this form has.
  if (inputShape->size() == 0) {
    if (block.isFastPath() && !block.fastpath_out().empty() && block.fastpath_out()[0] != nullptr)
      return SHAPELIST(CONSTANT(const_cast<LongType*>(block.fastpath_out()[0]->shapeInfo())));
    THROW_EXCEPTION("LegacyRandomOp: a generator call with no input needs a caller-provided output to carry its shape");
  }
  auto inShape = inputShape->at(0);
  int opNum = block.opNum() < 0 ? this->_opNum : block.opNum();
  // An op whose native ABI requires x as DATA (kernelspec::describeRandomGenerationOperands:
  // readsX with requiredInputs > 0 -- choice's source, the dropout family's input, merge's
  // operands) writes a verbatim copy of x's own shape and dtype, whatever that dtype is: an
  // integer / BOOL x is data there, never a shape vector (the DataTypeUtils::isZ branch below).
  // The generators (uniform, gaussian, bernoulli, binomial, ...) take input 0 only as a shape
  // vector -- their x/y are optional parameter tensors, requiredInputs == 0 -- so only they reach
  // the branches below.
  const auto operands = kernelspec::describeRandomGenerationOperands(opNum);
  if (operands.has_value() && operands->readsX && operands->requiredInputs > 0) {
    return SHAPELIST(CONSTANT(inShape));
  }
  auto xType = ArrayOptions::dataType(inShape);
  if (DataTypeUtils::isR(xType)) {
    return SHAPELIST(CONSTANT(inShape));
  } else if (DataTypeUtils::isZ(xType)) {
    auto zShapeArr = INPUT_VARIABLE(0);
    auto zShapeVector = zShapeArr->asVectorT<LongType>();
    auto dtype = block.dataType();

    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', zShapeVector));
  } else
    THROW_EXCEPTION("LegacyRandomOp: Unknown input data type!");

  return nullptr;
}

Status LegacyRandomOp::execute(Context* block) { return DeclarableOp::execute(block); }

ResultSet LegacyRandomOp::execute(RandomGenerator& rng, std::initializer_list<NDArray*> inputs,
                                  std::initializer_list<double> tArgs, std::initializer_list<int> iArgs,
                                  bool isInplace) {
  std::vector<NDArray*> ins(inputs);
  std::vector<double> tas(tArgs);
  std::vector<int> ias(iArgs);
  return this->execute(rng, ins, tas, ias, isInplace);
}

ResultSet LegacyRandomOp::execute(RandomGenerator& rng, std::vector<NDArray*>& inputs, std::vector<double>& tArgs,
                                  std::vector<int>& iArgs, bool isInplace) {
  VariableSpace variableSpace;
  ResultSet arrayList;
  // ResultSet arrayList;

  if (isInplace) arrayList.setNonRemovable();

  int cnt = -1;
  std::vector<int> in;
  for (auto v : inputs) {
    if (v == nullptr) continue;

    auto var = new Variable(v);
    var->markRemovable(false);
    in.push_back(cnt);
    variableSpace.putVariable(cnt--, var);
  }

  Context block(1, &variableSpace, false);
  // FIX ME: implement setRng method
  block.setRng(rng);
  block.fillInputs(in);
  block.markInplace(isInplace);

  for (size_t e = 0; e < tArgs.size(); e++) block.getTArguments()->emplace_back(tArgs.at(e));

  for (size_t e = 0; e < iArgs.size(); e++) block.getIArguments()->emplace_back(iArgs.at(e));

  Status status = this->execute(&block);
  arrayList.setStatus(status);
  if (status != Status::OK) return arrayList;

  for (int e = 0; e < DataTypeUtils::max<int>(); e++) {
    std::pair<int, int> pair(1, e);
    if (variableSpace.hasVariable(pair)) {
      auto var = variableSpace.getVariable(pair);
      auto arr = var->getNDArray();
      if (!arr->isAttached()) {
        var->markRemovable(false);
        arrayList.push_back(arr);
      } else {
        arrayList.push_back(arr->detach());
      }
    } else
      break;
  }

  return arrayList;
}

// Every numeric output storage is a valid random output: a floating one is drawn in its own type, any
// other (BOOL, INT*, UINT*) in the floating compute type and converted on store
// (validateAndExecuteStored_). Only a non-numeric (string) output is refused.
static bool isRandomOutputStorage(NDArray* array) { return array->isR() || array->isZ() || array->isB(); }

Status LegacyRandomOp::validateDataTypes(Context& block) {
  if (block.isFastPath()) {
    // in this case we'll roll through pre-defined outputs
    auto fpo = block.fastpath_out();
    for (auto v : fpo) {
      if (v != nullptr) {
        if (!isRandomOutputStorage(v)) return Status::BAD_ARGUMENTS;
      }
    }
  } else {
    std::pair<int, int> pair(block.nodeId(), 0);
    if (block.getVariableSpace()->hasVariable(pair)) {
      auto var = block.variable(pair);
      if (!var->hasNDArray()) return Status::BAD_ARGUMENTS;

      auto arr = var->getNDArray();
      if (!isRandomOutputStorage(arr)) return Status::BAD_ARGUMENTS;
    }
  }

  return Status::OK;
}

BUILD_SINGLE_TEMPLATE( sd::Status LegacyRandomOp::validateAndExecute_, (Context&, NDArray*), SD_FLOAT_TYPES);
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
