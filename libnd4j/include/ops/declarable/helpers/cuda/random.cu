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
//  @author sgazeos@gmail.com
//
#include <array/NDArrayFactory.h>
#include <string>
#include <graph/Context.h>
#include <graph/RandomGeneratorDeviceState.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/RandomLauncher.h>
#include <helpers/ShapeUtils.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <ops/declarable/helpers/random.h>

#include <memory>
#include <vector>


#include "execution/cuda/LaunchDims.h"
#include "helpers/DebugHelper.h"

namespace sd {
namespace ops {
namespace helpers {

// The samplers read the generator through the device-resident pointer from graph::randomStateAcquire,
// as fillUniformKernel below does: a by-value argument would bake the capture-time state into every
// CUDA graph replay. Each thread copies the state when the kernel runs (not when it is recorded), so
// the many draws of a rejection loop read registers.
template <typename Z, typename C>
static SD_KERNEL void fillGammaKernel(graph::RandomGenerator* rngState, C const* alphas, C const* rates,
                                      LongType parameters, Z* output, const LongType* outputShapeInfo) {
  graph::RandomGenerator rng = *rngState;
  const LongType length = shape::length(outputShapeInfo);
  const LongType rank = shape::rank(outputShapeInfo);
  LongType coords[SD_MAX_RANK];
  LongType offset;
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < length;
       i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const LongType p = i % parameters;
    const C sample = sampleGamma<C>(rng, i, alphas[p], rates != nullptr ? rates[p] : C(1));
    INDEX2COORDS(i, rank, shape::shapeOf(outputShapeInfo), coords);
    COORDS2INDEX(rank, shape::stride(outputShapeInfo), coords, offset);
    output[offset] = static_cast<Z>(sample);
  }
}

template <typename Z>
static void fillRandomGamma_(LaunchContext* context, graph::RandomGenerator& rng, NDArray* alpha, NDArray* beta,
                             NDArray* output) {
  using C = RandomComputeT<Z>;
  // Output element i samples with parameters i % length of alpha and beta broadcast together.
  // evalBroadcastShapeInfo requires a null out-pointer, so alpha's own shape is only the
  // no-beta parameter shape.
  LongType* parameterShape = nullptr;
  if (beta == nullptr) {
    parameterShape = alpha->shapeInfo();
  } else if (!ShapeUtils::evalBroadcastShapeInfo(alpha->shapeInfo(), beta->shapeInfo(), true, parameterShape,
                                                 context->getWorkspace())) {
    THROW_EXCEPTION("random_gamma: alpha and beta shapes are not broadcastable");
  }
  NDArray* alphas = randomParameter(alpha, parameterShape, DataTypeUtils::fromT<C>(), context);
  NDArray* rates = beta != nullptr ? randomParameter(beta, parameterShape, DataTypeUtils::fromT<C>(), context) : nullptr;

  if (output->lengthOf() > 0) {
    auto stream = context->getCudaStream();
    NDArray::prepareSpecialUse({output}, {alphas, rates});
    const dim3 launchDims = getLaunchDims("random_gamma");
    // A transient upload, or under CUDA graph capture the generator's persistent device copy, advanced
    // inside the graph by the same amount the host advances eagerly (graph/RandomGeneratorDeviceState.h).
    // The advance releases a scratch lease, so nothing that throws sits between it and the acquire.
    auto lease = graph::randomStateAcquire(&rng, *stream);
    fillGammaKernel<Z, C><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
        lease.device, reinterpret_cast<C const*>(alphas->specialBuffer()),
        rates != nullptr ? reinterpret_cast<C const*>(rates->specialBuffer()) : nullptr, alphas->lengthOf(),
        reinterpret_cast<Z*>(output->specialBuffer()), output->specialShapeInfo());
    graph::randomStateAdvance(&rng, lease, *stream, static_cast<uint64_t>(output->lengthOf()));
    DebugHelper::checkErrorCode(stream, "fillGammaKernel failed");
    NDArray::registerSpecialUse({output}, {alphas, rates});
  }

  delete alphas;
  delete rates;
}

void fillRandomGamma(LaunchContext* context, graph::RandomGenerator& rng, NDArray* alpha, NDArray* beta,
                     NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), fillRandomGamma_, (context, rng, alpha, beta, output), SD_FLOAT_TYPES);
}
BUILD_SINGLE_TEMPLATE( void fillRandomGamma_,
                      (LaunchContext * context, graph::RandomGenerator& rng, NDArray* alpha, NDArray* beta,
                          NDArray* output),
                      SD_FLOAT_TYPES);

// Reads the generator through the device-resident pointer, as fillGammaKernel above.
template <typename Z, typename C>
static SD_KERNEL void fillPoissonKernel(graph::RandomGenerator* rngState, C const* lambdas, LongType parameters,
                                        Z* output, const LongType* outputShapeInfo) {
  graph::RandomGenerator rng = *rngState;
  const LongType length = shape::length(outputShapeInfo);
  const LongType rank = shape::rank(outputShapeInfo);
  LongType coords[SD_MAX_RANK];
  LongType offset;
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < length;
       i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const C sample = samplePoisson<C>(rng, i, lambdas[i % parameters]);
    INDEX2COORDS(i, rank, shape::shapeOf(outputShapeInfo), coords);
    COORDS2INDEX(rank, shape::stride(outputShapeInfo), coords, offset);
    output[offset] = static_cast<Z>(sample);
  }
}

template <typename Z>
static void fillRandomPoisson_(LaunchContext* context, graph::RandomGenerator& rng, NDArray* lambda, NDArray* output) {
  using C = RandomComputeT<Z>;
  // Output element i samples with lambda i % lambda's length.
  NDArray* lambdas = randomParameter(lambda, lambda->shapeInfo(), DataTypeUtils::fromT<C>(), context);

  if (output->lengthOf() > 0) {
    auto stream = context->getCudaStream();
    NDArray::prepareSpecialUse({output}, {lambdas});
    const dim3 launchDims = getLaunchDims("random_poisson");
    // Leased and advanced as in fillRandomGamma_ above.
    auto lease = graph::randomStateAcquire(&rng, *stream);
    fillPoissonKernel<Z, C><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
        lease.device, reinterpret_cast<C const*>(lambdas->specialBuffer()), lambdas->lengthOf(),
        reinterpret_cast<Z*>(output->specialBuffer()), output->specialShapeInfo());
    graph::randomStateAdvance(&rng, lease, *stream, static_cast<uint64_t>(output->lengthOf()));
    DebugHelper::checkErrorCode(stream, "fillPoissonKernel failed");
    NDArray::registerSpecialUse({output}, {lambdas});
  }

  delete lambdas;
}

void fillRandomPoisson(LaunchContext* context, graph::RandomGenerator& rng, NDArray* lambda, NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), fillRandomPoisson_, (context, rng, lambda, output), SD_FLOAT_TYPES);
}

BUILD_SINGLE_TEMPLATE( void fillRandomPoisson_,
                      (LaunchContext * context, graph::RandomGenerator& rng, NDArray* lambda, NDArray* output),
                      SD_FLOAT_TYPES);

// Like fillGammaKernel/fillPoissonKernel above, this kernel reads the generator through the
// device-resident pointer from graph::randomStateAcquire (see fillRandomUniform_ below): under
// CUDA graph capture, a by-value generator argument would bake the capture-time state into every
// replay, so the pointer is dereferenced here instead of copied into the launch.
template <typename T>
static SD_KERNEL void fillUniformKernel(graph::RandomGenerator* rng, T from, T to, T* output,
                                        const LongType* outputShapeInfo) {
  const LongType length = shape::length(outputShapeInfo);
  const LongType rank = shape::rank(outputShapeInfo);
  LongType coords[SD_MAX_RANK];
  LongType offset;
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < length;
       i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    INDEX2COORDS(i, rank, shape::shapeOf(outputShapeInfo), coords);
    COORDS2INDEX(rank, shape::stride(outputShapeInfo), coords, offset);
    output[offset] = rng->relativeT<T>(i, from, to);
  }
}

template <typename T>
static void fillRandomUniform_(LaunchContext* context, graph::RandomGenerator& rng, NDArray* min, NDArray* max,
                               NDArray* output) {
  T minVal = T(0);
  // Default upper bound: the largest FINITE value, as on CPU (cpu/random.cpp). +inf would make
  // every draw from [0, +inf) inf (or NaN for u == 0).
  T maxVal = DataTypeUtils::max<T>();
  if (min) minVal = min->t<T>(0);
  if (max) maxVal = max->t<T>(0);

  if (output->isR()) {
    RandomLauncher::fillUniform(context, rng, output, minVal, maxVal);
  } else if (output->lengthOf() > 0) {
    auto stream = context->getCudaStream();
    NDArray::prepareSpecialUse({output}, {});
    auto outputBuf = output->dataBuffer()->template specialAsT<T>();
    auto outputShape = output->specialShapeInfo();
    const dim3 launchDims = getLaunchDims("random_uniform");
    // The kernel reads the generator through a device pointer: a transient upload, or under CUDA
    // graph capture the generator's persistent device copy (graph/RandomGeneratorDeviceState.h).
    // The advance releases a scratch lease, so nothing that throws sits between it and the acquire.
    auto lease = graph::randomStateAcquire(&rng, *stream);
    fillUniformKernel<T><<<launchDims.x,launchDims.y, launchDims.z, *stream>>>(lease.device, minVal, maxVal, outputBuf, outputShape);
    // The floating fill rewinds inside the random launcher; the integer fill advances by its element
    // count as on CPU (cpu/random.cpp), so the next fill draws anew.
    graph::randomStateAdvance(&rng, lease, *stream, static_cast<uint64_t>(output->lengthOf()));
    sd::DebugHelper::checkErrorCode(stream, "fillUniformKernel failed");
    NDArray::registerSpecialUse({output}, {});
  }
}

void fillRandomUniform(LaunchContext* context, graph::RandomGenerator& rng, NDArray* min, NDArray* max,
                       NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), fillRandomUniform_, (context, rng, min, max, output), SD_NUMERIC_TYPES);
}

///////////////////////////////////////////////////////////////////
// used https://en.wikipedia.org/wiki/Categorical_distribution
// methods: gumbel trick + softmax + argmax
template <typename X, typename Z>
SD_KERNEL static void fillMultiNomialCuda_(graph::RandomGenerator* devRng, const void* vx, const LongType* xShapeInfo,
                                           void* vz, const LongType* zShapeInfo, const LongType batchValue,
                                           const LongType numOfSamples, const LongType numOfClassX, const LongType dimA, const X minVal,
                                           const X maxVal) {
  const X* x = reinterpret_cast<const X*>(vx);
  Z* z = reinterpret_cast<Z*>(vz);

  __shared__ LongType xDimAstride, zDimAstride, xDimCstride, zDimCstride, dimC;

  if (0 == threadIdx.x) {
    dimC = (0 == dimA) ? 1 : 0;
    zDimAstride = shape::stride(zShapeInfo)[dimA];
    xDimAstride = shape::stride(xShapeInfo)[dimA];
    zDimCstride = shape::stride(zShapeInfo)[dimC];
    xDimCstride = shape::stride(xShapeInfo)[dimC];
  }
  __syncthreads();

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

  for (LongType index = tid; index < batchValue * numOfSamples; index += static_cast<LongType>(gridDim.x) * blockDim.x) {
    LongType nBatchIndex = index / numOfSamples;
    LongType nSampleIndexInBatch = index - (nBatchIndex * numOfSamples);

    const X* xTad = x + (nBatchIndex * xDimCstride);
    Z* zTad = z + (nBatchIndex * zDimCstride);
    Z& arg = zTad[nSampleIndexInBatch * zDimAstride];

    // argmax identity: logit + Gumbel noise is routinely negative for every class
    // (log-probability logits), so starting near zero left arg at its nullified 0.
    X Max = -DataTypeUtils::infinityOrMax<X>();
    LongType nSamplesPerBatch = nBatchIndex * numOfClassX * numOfSamples;
    LongType nClassPerSamples = nSampleIndexInBatch * numOfClassX;

    for (LongType nClass = 0; nClass < numOfClassX; nClass++) {
      LongType nIndex = nSamplesPerBatch + nClassPerSamples + nClass;
      X tValue = (xTad[nClass * xDimAstride] -
                  math::sd_log<X, X>(-math::sd_log<X, X>(devRng->relativeT<X>(nIndex, minVal, maxVal))));
      if (tValue > Max) {
        Max = tValue;
        arg = nClass;
      }
    }
  }
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
SD_HOST static void fillMultiNomialCudaLauncher(const int blocksPerGrid, const int threadsPerBlock,
                                                const cudaStream_t* stream, graph::RandomGenerator* rng,
                                                const uint64_t steps, const void* vx, const LongType* xShapeInfo,
                                                void* vz, const LongType* zShapeInfo, const LongType batchValue,
                                                const LongType numOfSamples, const LongType numOfClassX,
                                                const LongType dimA, const unsigned int sharedMem) {
  const X minVal = DataTypeUtils::min<X>();
  const X maxVal = static_cast<X>(1.0);

  // Leased once the data types have dispatched: the advance releases a scratch lease, so nothing
  // that throws sits between it and the acquire.
  auto lease = graph::randomStateAcquire(rng, *stream);
  fillMultiNomialCuda_<X, Z><<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(
      lease.device, vx, xShapeInfo, vz, zShapeInfo, batchValue, numOfSamples, numOfClassX, dimA, minVal, maxVal);
  graph::randomStateAdvance(rng, lease, *stream, steps);
  sd::DebugHelper::checkErrorCode(const_cast<cudaStream_t *>(stream), "fillMultiNomialCuda_ failed");
}

///////////////////////////////////////////////////////////////////
void fillRandomMultiNomial(LaunchContext* context, graph::RandomGenerator& rng, NDArray& input, NDArray& output,
                           const LongType numOfSamples, const int dimC) {
  LongType dimA = (0 == dimC) ? 1 : 0;

  const LongType batchValue = output.sizeAt(dimC);
  const LongType numOfClassX = input.sizeAt(dimA);

  // Registry key "random_multinomial": GRID = cap on the blocks (the kernel grid-strides), BLOCK = threads per block,
  // SHARED = dynamic shared bytes. Validated before the generator is touched and before the bracket below opens.
  const dim3 dims = getGridStrideLaunchDims("random_multinomial", batchValue * numOfSamples);
  const int threadsPerBlock = static_cast<int>(dims.y);
  const int blocksPerGrid = static_cast<int>(dims.x);

  // The kernel reads the generator through a device pointer: a transient upload, or under CUDA graph
  // capture the generator's persistent device copy, advanced inside the graph by the same amount the
  // host advances eagerly (graph/RandomGeneratorDeviceState.h).
  auto stream = context->getCudaStream();
  const uint64_t steps = static_cast<uint64_t>(output.lengthOf() * numOfClassX);

  // Zero-length output or zero classes draws nothing and must leave the generator unchanged
  // (ADR-0126). randomStateAdvance's repeats defaults to 1, so calling it at all -- even with
  // steps == 0 -- still runs one rewindH-equivalent permutation of the generator's node state
  // (rewindH is not a no-op for steps == 0); the call itself must be skipped, matching
  // fillRandomGamma_/fillRandomPoisson_/fillRandomUniform_'s "lengthOf() > 0" guards above.
  if (steps > 0) {
    NDArray::prepareSpecialUse({&output}, {&input});
    BUILD_DOUBLE_SELECTOR(input.dataType(), output.dataType(), fillMultiNomialCudaLauncher,
                          (blocksPerGrid, threadsPerBlock, stream, &rng, steps, input.specialBuffer(),
                              input.specialShapeInfo(), output.specialBuffer(), output.specialShapeInfo(), batchValue,
                              numOfSamples, numOfClassX, dimA, dims.z),
                          SD_FLOAT_TYPES, SD_INDEXING_TYPES);
    NDArray::registerSpecialUse({&output}, {&input});
  }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
