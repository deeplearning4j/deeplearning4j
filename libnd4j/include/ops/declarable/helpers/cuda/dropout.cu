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
// CUDA implementation of the dropout family - the reference for the contract documented in
// helpers/dropout.h and mirrored by helpers/cpu/dropout.cpp (same RNG indexing, same noise-shape
// mapping, binary mask, unscaled output, alpha affine map, exact gradients).
//
// The RandomGenerator (16-byte POD) and the noise shape are passed to the kernels BY VALUE: no
// per-call device allocation, no host->device copy and no device query. Every operand is addressed
// through its own device shape/strides from specialBuffer() (already shifted to the view base); the
// linear shortcut (offset == logical index) is used only when the host PROVED every operand a gap-free
// c-run (shape::strideDescendingCAscendingF + c order) and no noise shape needs the coordinates.
#include <array/NDArray.h>
#include <helpers/DebugHelper.h>
#include <graph/RandomGeneratorDeviceState.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/dropout.h>
#include <ops/op_types.h>

#include <algorithm>
#include <string>

#include "execution/cuda/LaunchDims.h"

#if NOT_EXCLUDED(OP_dropout)
namespace sd {
namespace ops {
namespace helpers {

// offset == logical C-order linear index for every element of this array.
static bool dropoutCLinear(NDArray* array) {
  if (array == nullptr) return true;
  LongType* shapeInfo = array->shapeInfo();
  if (!shape::strideDescendingCAscendingF(shapeInfo)) return false;
  return shape::rank(shapeInfo) <= 1 || shape::order(shapeInfo) == 'c';
}

// Device shape/stride pointers: specialShapeInfo() is device-resident, so only pointer arithmetic with
// the HOST rank is done here (never dereference the device shape info on the host).
static const LongType* dropoutDeviceShape(NDArray* array) {
  return array == nullptr ? nullptr : array->specialShapeInfo() + 1;
}
static const LongType* dropoutDeviceStrides(NDArray* array) {
  return array == nullptr ? nullptr : array->specialShapeInfo() + 1 + array->rankOf();
}

// Grid-stride launch from the named "dropout" launch dims: dims.y = threads per block, dims.x = grid cap.
// The kernels use no shared memory.
static dim3 dropoutLaunchDims(LaunchContext* context, LongType length) {
  const dim3 dims = getLaunchDims("dropout");
  int maxThreads = 0;
  const auto attrErr = cudaDeviceGetAttribute(&maxThreads, cudaDevAttrMaxThreadsPerBlock, context->getDeviceID());
  if (attrErr != cudaSuccess) {
    std::string msg = "dropout: cannot query the thread limit of device " + std::to_string(context->getDeviceID()) +
                      ": " + cudaGetErrorString(attrErr);
    THROW_EXCEPTION(msg.c_str());
  }
  if (dims.x == 0 || dims.y == 0 || static_cast<int>(dims.y) > maxThreads) {
    std::string msg = "dropout: invalid launch dims (GRID_SIZE_DROPOUT=" + std::to_string(dims.x) +
                      ", BLOCK_SIZE_DROPOUT=" + std::to_string(dims.y) + "); the block size must be in [1, " +
                      std::to_string(maxThreads) + "] and the grid size positive";
    THROW_EXCEPTION(msg.c_str());
  }
  const LongType threads = dims.y;
  const LongType blocks = std::min<LongType>((length + threads - 1) / threads, static_cast<LongType>(dims.x));
  return dim3(static_cast<unsigned int>(blocks), static_cast<unsigned int>(threads), 0);
}

template <typename T>
static SD_KERNEL void dropoutForwardKernel(const T* x, const LongType* xStrides, T* z, const LongType* zStrides, T* m,
                                           const LongType* mStrides, const LongType* shapeOf, const int rank,
                                           const LongType length, const DropoutNoiseShape noise,
                                           graph::RandomGenerator rng, const double keepProb, const bool alphaMode,
                                           const double alpha, const double beta, const double alphaPrime,
                                           const bool dense, graph::RandomGenerator* activeState) {
  // Attention uses precisely the ordinary dropout stream, but its seed must be read on
  // the device for every replay rather than baked into a host kernel argument.
  if (activeState != nullptr) rng.setNodeSeed(activeState->nodeState());
  using AccT = typename simdOps::AggregateType<T>::type;
  const AccT a = static_cast<AccT>(alpha);
  const AccT b = static_cast<AccT>(beta);
  const T dropped = alphaMode ? static_cast<T>(a * static_cast<AccT>(alphaPrime) + b) : static_cast<T>(0);
  const bool needCoords = !dense || noise.rank != 0;
  LongType coords[SD_MAX_RANK];

  for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linear < length;
       linear += static_cast<LongType>(gridDim.x) * blockDim.x) {
    LongType xOffset = linear, zOffset = linear, mOffset = linear;
    if (needCoords) INDEX2COORDS(linear, rank, shapeOf, coords);
    if (!dense) {
      COORDS2INDEX(rank, xStrides, coords, xOffset);
      COORDS2INDEX(rank, zStrides, coords, zOffset);
      if (m != nullptr) COORDS2INDEX(rank, mStrides, coords, mOffset);
    }
    const bool keep = dropoutKeep(rng, dropoutNoiseIndex(noise, rank, coords, linear), keepProb);
    // read before write: input and output may alias (in-place dropout)
    const T xValue = x[xOffset];
    if (keep)
      z[zOffset] = alphaMode ? static_cast<T>(a * static_cast<AccT>(xValue) + b) : xValue;
    else
      z[zOffset] = dropped;
    if (m != nullptr) m[mOffset] = keep ? static_cast<T>(1) : static_cast<T>(0);
  }
}

// gradIn = scale * gradOut * mask (mask == nullptr: scale * gradOut). scale == 1 is exact.
template <typename T>
static SD_KERNEL void dropoutGradKernel(const T* g, const LongType* gStrides, const T* m, const LongType* mStrides,
                                        T* z, const LongType* zStrides, const LongType* shapeOf, const int rank,
                                        const LongType length, const double scale, const bool dense) {
  using AccT = typename simdOps::AggregateType<T>::type;
  const AccT s = static_cast<AccT>(scale);
  LongType coords[SD_MAX_RANK];

  for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linear < length;
       linear += static_cast<LongType>(gridDim.x) * blockDim.x) {
    LongType gOffset = linear, mOffset = linear, zOffset = linear;
    if (!dense) {
      INDEX2COORDS(linear, rank, shapeOf, coords);
      COORDS2INDEX(rank, gStrides, coords, gOffset);
      COORDS2INDEX(rank, zStrides, coords, zOffset);
      if (m != nullptr) COORDS2INDEX(rank, mStrides, coords, mOffset);
    }
    AccT value = s * static_cast<AccT>(g[gOffset]);
    if (m != nullptr) value *= static_cast<AccT>(m[mOffset]);
    z[zOffset] = static_cast<T>(value);
  }
}

template <typename T>
static void dropoutForward_(LaunchContext* context, NDArray* input, NDArray* output, NDArray* mask,
                            const DropoutNoiseShape& noise, LongType seed, double keepProb, bool alphaMode,
                            double alpha, double beta, double alphaPrime,
                            graph::RandomGenerator* activeState = nullptr) {
  const LongType length = input->lengthOf();
  const dim3 launch = dropoutLaunchDims(context, length);
  const bool dense = dropoutCLinear(input) && dropoutCLinear(output) && dropoutCLinear(mask);
  auto stream = context->getCudaStream();

  dropoutForwardKernel<T><<<launch.x, launch.y, 0, *stream>>>(
      reinterpret_cast<const T*>(input->specialBuffer()), dropoutDeviceStrides(input),
      reinterpret_cast<T*>(output->specialBuffer()), dropoutDeviceStrides(output),
      mask != nullptr ? reinterpret_cast<T*>(mask->specialBuffer()) : nullptr, dropoutDeviceStrides(mask),
      dropoutDeviceShape(input), input->rankOf(), length, noise, graph::RandomGenerator(DROPOUT_ROOT_SEED, seed),
      keepProb, alphaMode, alpha, beta, alphaPrime, dense, activeState);
  if (!DebugHelper::inGraphCapture(stream))
    DebugHelper::checkGlobalErrorCode(alphaMode ? "alphaDropoutForwardKernel failed" : "dropoutForwardKernel failed");
}

template <typename T>
static void dropoutGrad_(LaunchContext* context, NDArray* gradOut, NDArray* mask, NDArray* gradIn, double scale) {
  const LongType length = gradIn->lengthOf();
  const dim3 launch = dropoutLaunchDims(context, length);
  const bool dense = dropoutCLinear(gradOut) && dropoutCLinear(mask) && dropoutCLinear(gradIn);
  auto stream = context->getCudaStream();

  dropoutGradKernel<T><<<launch.x, launch.y, 0, *stream>>>(
      reinterpret_cast<const T*>(gradOut->specialBuffer()), dropoutDeviceStrides(gradOut),
      mask != nullptr ? reinterpret_cast<const T*>(mask->specialBuffer()) : nullptr, dropoutDeviceStrides(mask),
      reinterpret_cast<T*>(gradIn->specialBuffer()), dropoutDeviceStrides(gradIn), dropoutDeviceShape(gradIn),
      gradIn->rankOf(), length, scale, dense);
  if (!DebugHelper::inGraphCapture(stream)) DebugHelper::checkGlobalErrorCode("dropoutGradKernel failed");
}

void dropOutFunctor(LaunchContext* context, NDArray* input, NDArray* output, NDArray* mask,
                    const DropoutNoiseShape& noise, LongType seed, double keepProb) {
  if (input->lengthOf() == 0) return;
  NDArray::prepareSpecialUse({output, mask}, {input});
  BUILD_SINGLE_SELECTOR(input->dataType(), dropoutForward_,
                        (context, input, output, mask, noise, seed, keepProb, false, 1.0, 0.0, 0.0), SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output, mask}, {input});
}

void dropOutFunctorFromRng(LaunchContext* context, NDArray* input, NDArray* output, NDArray* mask,
                           graph::RandomGenerator& rng, double keepProb) {
  if (input->lengthOf() == 0) return;
  NDArray::prepareSpecialUse({output, mask}, {input});
  auto stream = context->getCudaStream();
  const auto lease = graph::randomStateAcquire(&rng, *stream);
  const DropoutNoiseShape noise = {};
  BUILD_SINGLE_SELECTOR(input->dataType(), dropoutForward_,
                        (context, input, output, mask, noise, LongType(0), keepProb, false,
                         1.0, 0.0, 0.0, lease.device), SD_FLOAT_TYPES);
  graph::randomStateAdvance(&rng, lease, *stream, static_cast<uint64_t>(input->lengthOf()));
  NDArray::registerSpecialUse({output, mask}, {input});
}

void alphaDropOutFunctor(LaunchContext* context, NDArray* input, NDArray* output, NDArray* mask,
                         const DropoutNoiseShape& noise, LongType seed, double keepProb, double alpha, double beta,
                         double alphaPrime) {
  if (input->lengthOf() == 0) return;
  NDArray::prepareSpecialUse({output, mask}, {input});
  BUILD_SINGLE_SELECTOR(input->dataType(), dropoutForward_,
                        (context, input, output, mask, noise, seed, keepProb, true, alpha, beta, alphaPrime),
                        SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({output, mask}, {input});
}

// dropout_bp: dL/dx = dL/dy * mask, the exact derivative of the forward y = x * mask. The forward's
// mask is REUSED as given - re-running the forward here would overwrite it, drop the gradient wherever
// x == 0 and apply a scale the forward never applied.
void dropOutFunctorBP(LaunchContext* context, NDArray* gradOut, NDArray* mask, NDArray* gradIn) {
  if (gradIn->lengthOf() == 0) return;
  NDArray::prepareSpecialUse({gradIn}, {gradOut, mask});
  BUILD_SINGLE_SELECTOR(gradIn->dataType(), dropoutGrad_, (context, gradOut, mask, gradIn, 1.0), SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({gradIn}, {gradOut, mask});
}

// alpha_dropout_bp: dL/dx = a * dL/dy * mask (dropped elements are the constant a*alphaPrime + b).
void alphaDropOutFunctorBP(LaunchContext* context, NDArray* gradOut, NDArray* mask, NDArray* gradIn, double alpha) {
  if (gradIn->lengthOf() == 0) return;
  NDArray::prepareSpecialUse({gradIn}, {gradOut, mask});
  BUILD_SINGLE_SELECTOR(gradIn->dataType(), dropoutGrad_, (context, gradOut, mask, gradIn, alpha), SD_FLOAT_TYPES);
  NDArray::registerSpecialUse({gradIn}, {gradOut, mask});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
