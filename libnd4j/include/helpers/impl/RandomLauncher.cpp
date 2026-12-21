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
//  @author raver119@gmail.com
//
#include <array/ExtraArguments.h>
#include <graph/RandomGenerator.h>
#include <helpers/RandomLauncher.h>
#include <helpers/shape.h>
#include <math/templatemath.h>
#include <system/Environment.h>
#include <types/float16.h>
#include <legacy/NativeOpExecutioner.h>
#include <algorithm>

namespace sd {
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
#endif
// Stream ordering: every launcher below is fire-and-forget on context->getCudaStream(). No host
// barrier is needed — the outputs are registered via registerSpecialUse (write events), the RNG
// state upload in execRandom is a stream-ordered pool temp, and the ExtraArguments device buffer
// is freed through the pool on the thread exec stream, which is the same stream every
// LaunchContext launches on (getCudaStream() returns the thread-local exec / DSP gap stream).
// Host reads of the results go through DataBuffer::syncToPrimary. Do NOT add a PointersManager
// synchronize() call here — a sync breaks CUDA graph capture/replay.
void RandomLauncher::applyDropOut(LaunchContext* context, graph::RandomGenerator& rng, NDArray* array,
                                  double retainProb, NDArray* z) {
  if (z == nullptr) z = array;

  ExtraArguments arguments({retainProb});

  NDArray::prepareSpecialUse({z}, {array});

  NativeOpExecutioner::execRandom(context, random::DropOut, &rng, sd::LegacyTensorArg::fromArray(array),
                                  sd::LegacyTensorArg::fromArray(z), arguments.argumentsAsT(z->dataType()));

  NDArray::registerSpecialUse({z}, {array});
}

void RandomLauncher::applyInvertedDropOut(LaunchContext* context, graph::RandomGenerator& rng, NDArray* array,
                                          double retainProb, NDArray* z) {
  if (z == nullptr) z = array;

  ExtraArguments arguments({retainProb});

  NDArray::prepareSpecialUse({z}, {array});

  NativeOpExecutioner::execRandom(context, random::DropOutInverted, &rng, sd::LegacyTensorArg::fromArray(array),
                                  sd::LegacyTensorArg::fromArray(z), arguments.argumentsAsT(z->dataType()));

  NDArray::registerSpecialUse({z}, {array});
}

void RandomLauncher::applyAlphaDropOut(LaunchContext* context, graph::RandomGenerator& rng, NDArray* array,
                                       double retainProb, double alpha, double beta, double alphaPrime, NDArray* z) {
  if (z == nullptr) z = array;

  ExtraArguments arguments({retainProb, alpha, beta, alphaPrime});

  NDArray::prepareSpecialUse({z}, {array});

  NativeOpExecutioner::execRandom(context, random::AlphaDropOut, &rng, sd::LegacyTensorArg::fromArray(array),
                                  sd::LegacyTensorArg::fromArray(z), arguments.argumentsAsT(z->dataType()));

  NDArray::registerSpecialUse({z}, {array});
}

void RandomLauncher::fillBernoulli(LaunchContext* context, graph::RandomGenerator& rng, NDArray* array,
                                   double prob) {
  ExtraArguments arguments({prob});

  NDArray::prepareSpecialUse({array}, {});

  NativeOpExecutioner::execRandom(context, random::BernoulliDistribution, &rng, sd::LegacyTensorArg::fromArray(array),
                                  arguments.argumentsAsT(array->dataType()));

  NDArray::registerSpecialUse({array}, {});
}

void RandomLauncher::fillUniform(LaunchContext* context, graph::RandomGenerator& rng, NDArray* array,
                                 double from, double to) {
  ExtraArguments arguments({from, to});

  NDArray::prepareSpecialUse({array}, {});

  NativeOpExecutioner::execRandom(context, random::UniformDistribution, &rng, sd::LegacyTensorArg::fromArray(array),
                                  arguments.argumentsAsT(array->dataType()));

  NDArray::registerSpecialUse({array}, {});
}

void RandomLauncher::fillGaussian(LaunchContext* context, graph::RandomGenerator& rng, NDArray* array,
                                  double mean, double stdev) {
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
  // 0-ULP bit-exact CPU dense C-order FP32 Box-Muller fast path:
  // computes sd_sqrt(-2 * sd_log(r0)) ONCE per pair, eliminates INDEX2COORDS/COORDS2INDEX,
  // and runs on the zero-futex CPU spin pool (exact match to GaussianDistribution::specialOp + rewindH).
  if (array != nullptr && array->dataType() == DataType::FLOAT32 &&
      shape::isDenseRowMajor(array->shapeInfo())) {
    const LongType zLength = array->lengthOf();
    if (zLength == 0) return;
    NDArray::prepareSpecialUse({array}, {});
    float* z = array->bufferAsT<float>();
    const LongType middle = (zLength % 2) + (zLength / 2);
    const float meanF = static_cast<float>(mean);
    const float stdevF = static_cast<float>(stdev);
    const float twoPi = static_cast<float>(2.0f) * static_cast<float>(3.14159265358979323846);
    const float epsilon = static_cast<float>(1e-5);
    auto fillRange = [&](LongType start, LongType stop) {
      for (LongType e = start; e < stop; ++e) {
        const LongType epm = e + middle;
        const float r0 = rng.relativeT<float>(e, epsilon, 1.0f);
        const float r1 = rng.relativeT<float>(epm, epsilon, 1.0f);
        const float mag = sd::math::sd_sqrt<float, float>(static_cast<float>(-2.0f) * sd::math::sd_log<float, float>(r0));
        const float angle = twoPi * r1;
        z[e] = (mag * sd::math::sd_cos<float, float>(angle)) * stdevF + meanF;
        if (epm < zLength) {
          z[epm] = (mag * sd::math::sd_sin<float, float>(angle)) * stdevF + meanF;
        }
      }
    };
    bool ranSpin = false;
    if (middle >= 2048) {
      const int envMax = std::max(1, Environment::getInstance().maxMasterThreads());
      const int physMax = std::min(16, envMax);
      const bool useWide = (middle > 65536);
      const int cap = useWide ? std::min(physMax, std::max(1, detail::cpuWideSpinPoolMaxThreads()))
                              : std::min(physMax, std::max(1, detail::cpuDecodeSpinPoolMaxThreads()));
      const int workers = static_cast<int>(std::min<LongType>(
          {middle, static_cast<LongType>(cap), std::max<LongType>(2, middle / 2048)}));
      if (workers > 1) {
        struct GaussCtx {
          decltype(fillRange)* fn;
          LongType total;
          int workers;
        } gctx{&fillRange, middle, workers};
        auto spinFn = +[](int tid, void* raw) {
          const auto* c = static_cast<const GaussCtx*>(raw);
          const LongType base = c->total / c->workers;
          const LongType rem = c->total % c->workers;
          const LongType st = tid * base + (tid < rem ? tid : rem);
          const LongType en = st + base + (tid < rem ? 1 : 0);
          if (st < en) (*c->fn)(st, en);
        };
        ranSpin = useWide ? detail::tryRunCpuWideSpinTasks(workers, spinFn, &gctx)
                          : detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &gctx);
      }
    }
    if (!ranSpin) fillRange(0, middle);
    rng.rewindH(zLength);
    NDArray::registerSpecialUse({array}, {});
    return;
  }
#endif
  ExtraArguments arguments({mean, stdev});

  NDArray::prepareSpecialUse({array}, {});

  NativeOpExecutioner::execRandom(context, random::GaussianDistribution, &rng, sd::LegacyTensorArg::fromArray(array),
                                  sd::LegacyTensorArg::fromArray(array), sd::LegacyTensorArg::fromArray(array),
                                  arguments.argumentsAsT(array->dataType()));

  NDArray::registerSpecialUse({array}, {});
}

void RandomLauncher::fillExponential(LaunchContext* context, graph::RandomGenerator& rng, NDArray* array,
                                     double lambda) {
  ExtraArguments arguments({lambda});

  NDArray::prepareSpecialUse({array}, {});

  NativeOpExecutioner::execRandom(context, random::ExponentialDistribution, &rng, sd::LegacyTensorArg::fromArray(array),
                                  arguments.argumentsAsT(array->dataType()));

  NDArray::registerSpecialUse({array}, {});
}

void RandomLauncher::fillExponentialInv(LaunchContext* context, graph::RandomGenerator& rng, NDArray* array,
                                        double lambda) {
  ExtraArguments arguments({lambda});

  NDArray::prepareSpecialUse({array}, {});

  NativeOpExecutioner::execRandom(context, random::ExponentialDistributionInv, &rng,
                                  sd::LegacyTensorArg::fromArray(array), arguments.argumentsAsT(array->dataType()));

  NDArray::registerSpecialUse({array}, {});
}

void RandomLauncher::applyProbablisticMerge(LaunchContext* context, graph::RandomGenerator& rng, NDArray* x,
                                            NDArray* y, double probability, NDArray* z) {
  ExtraArguments arguments({probability});

  NDArray::prepareSpecialUse({z}, {x, y});

  NativeOpExecutioner::execRandom(context, random::ProbablisticMerge, &rng, sd::LegacyTensorArg::fromArray(x),
                                  sd::LegacyTensorArg::fromArray(y), sd::LegacyTensorArg::fromArray(z),
                                  arguments.argumentsAsT(z->dataType()));

  NDArray::registerSpecialUse({z}, {x, y});
}

void RandomLauncher::fillPoisson(LaunchContext* context, graph::RandomGenerator& rng, NDArray* array,
                                 double lambda) {
  ExtraArguments arguments({lambda});

  NDArray::prepareSpecialUse({array}, {});

  NativeOpExecutioner::execRandom(context, random::PoissonDistribution, &rng, sd::LegacyTensorArg::fromArray(array),
                                  arguments.argumentsAsT(array->dataType()));

  NDArray::registerSpecialUse({array}, {});
}

void RandomLauncher::fillGamma(LaunchContext* context, graph::RandomGenerator& rng, NDArray* array, double alpha,
                               double beta) {
  ExtraArguments arguments({alpha, beta});

  NDArray::prepareSpecialUse({array}, {});

  NativeOpExecutioner::execRandom(context, random::GammaDistribution, &rng, sd::LegacyTensorArg::fromArray(array),
                                  arguments.argumentsAsT(array->dataType()));

  NDArray::registerSpecialUse({array}, {});
}

void RandomLauncher::fillLogNormal(LaunchContext* context, graph::RandomGenerator& rng, NDArray* array,
                                   double mean, double stdev) {
  ExtraArguments arguments({mean, stdev});

  NDArray::prepareSpecialUse({array}, {});

  // Log-normal is exp(N(mean, stdev)); dispatching GaussianDistribution here made every
  // LegacyRandomOp(LogNormalDistribution) (graph Node / NativeDynamicShapePlan legacy slots)
  // return plain Gaussian samples on every backend.
  NativeOpExecutioner::execRandom(context, random::LogNormalDistribution, &rng, sd::LegacyTensorArg::fromArray(array),
                                  sd::LegacyTensorArg::fromArray(array), sd::LegacyTensorArg::fromArray(array),
                                  arguments.argumentsAsT(array->dataType()));

  NDArray::registerSpecialUse({array}, {});
}

void RandomLauncher::fillTruncatedNormal(LaunchContext* context, graph::RandomGenerator& rng, NDArray* array,
                                         double mean, double stdev) {
  ExtraArguments arguments({mean, stdev});

  NDArray::prepareSpecialUse({array}, {});

  NativeOpExecutioner::execRandom(
      context, random::TruncatedNormalDistribution, &rng, sd::LegacyTensorArg::fromArray(array),
      sd::LegacyTensorArg::fromArray(array), sd::LegacyTensorArg::fromArray(array),
      arguments.argumentsAsT(array->dataType()));

  NDArray::registerSpecialUse({array}, {});
}

void RandomLauncher::fillBinomial(LaunchContext* context, graph::RandomGenerator& rng, NDArray* array,
                                  int trials, double prob) {
  ExtraArguments arguments({(double)trials, prob});

  NDArray::prepareSpecialUse({array}, {});

  NativeOpExecutioner::execRandom(context, random::BinomialDistributionEx, &rng, sd::LegacyTensorArg::fromArray(array),
                                  sd::LegacyTensorArg::fromArray(array), sd::LegacyTensorArg::fromArray(array),
                                  arguments.argumentsAsT(array->dataType()));

  NDArray::registerSpecialUse({array}, {});
}
}  // namespace sd
