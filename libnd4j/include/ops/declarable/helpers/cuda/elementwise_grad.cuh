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
// One device pass for the elementwise activation gradients dLdx = grad(x, dLdz).
//
// The CPU helpers (cpu/legacy_helper.cpp) evaluate each gradient as a single
// applyPairwiseLambda body. Composing it on CUDA from a transform into the output
// followed by a pairwise multiply is a different op: it reads dLdz after the
// transform has already overwritten the output, so it is wrong whenever the
// output aliases dLdz, and it cannot express a select such as `x > 0 ? y * d : 0`.
// Each caller supplies the CPU lambda body as a device functor instead.
//
#ifndef LIBND4J_ELEMENTWISE_GRAD_CUH
#define LIBND4J_ELEMENTWISE_GRAD_CUH

#include <array/NDArray.h>
#include <execution/LaunchContext.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <system/op_boilerplate.h>

#include <string>

namespace sd {
namespace ops {
namespace helpers {

// Launch dimensions of a named LaunchDims entry. The environment can override
// them, so they are validated against this device before every launch.
// Per-attribute queries: cudaGetDeviceProperties fills the whole struct and is
// far slower.
inline dim3 validatedLaunchDims(LaunchContext* context, const char* key, const char* opName) {
  const auto dims = getLaunchDims(key);
  const int device = context->getDeviceID();
  int maxGridX = 0;
  int maxThreads = 0;
  int maxBlockX = 0;
  int maxShared = 0;
  if (cudaDeviceGetAttribute(&maxGridX, cudaDevAttrMaxGridDimX, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxThreads, cudaDevAttrMaxThreadsPerBlock, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxBlockX, cudaDevAttrMaxBlockDimX, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxShared, cudaDevAttrMaxSharedMemoryPerBlock, device) != cudaSuccess) {
    const std::string message = std::string(opName) + ": unable to query device launch limits";
    THROW_EXCEPTION(message.c_str());
  }
  if (dims.x == 0 || dims.x > static_cast<unsigned int>(maxGridX) || dims.y == 0 ||
      dims.y > static_cast<unsigned int>(maxThreads) || dims.y > static_cast<unsigned int>(maxBlockX) ||
      dims.z > static_cast<unsigned int>(maxShared)) {
    const std::string message = std::string(opName) + ": invalid launch dimensions";
    THROW_EXCEPTION(message.c_str());
  }
  return dims;
}

// One grid-stride pass dLdx[i] = grad(x[i], dLdz[i]) over logical coordinates. Operand pairing matches
// NDArray::applyPairwiseLambda: a scalar dLdz is broadcast; same-shape operands share coordinates; equal-
// length operands of different shapes pair their e-th elements in C order over their own shapes. Each
// element is read before its own coordinate is written and no pointer is restrict-qualified, so the op
// may run in place on x or on dLdz.
template <typename T, typename Grad>
static SD_KERNEL void elementwiseGradCuda(const T* x, const LongType* xShapeInfo, const T* dLdz,
                                          const LongType* dLdzShapeInfo, T* dLdx, const LongType* dLdxShapeInfo,
                                          const Grad grad, const bool gradIsScalar, const bool sharedCoords) {
  const auto xRank = shape::rank(xShapeInfo);
  const auto xShape = shape::shapeOf(xShapeInfo);
  const auto xStride = shape::stride(xShapeInfo);
  const auto yRank = shape::rank(dLdzShapeInfo);
  const auto yShape = shape::shapeOf(dLdzShapeInfo);
  const auto yStride = shape::stride(dLdzShapeInfo);
  const auto zRank = shape::rank(dLdxShapeInfo);
  const auto zShape = shape::shapeOf(dLdxShapeInfo);
  const auto zStride = shape::stride(dLdxShapeInfo);
  const auto length = shape::length(xShapeInfo);
  const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType linearIndex = start; linearIndex < length; linearIndex += step) {
    LongType coords[SD_MAX_RANK], xOffset, yOffset = 0, zOffset;
    INDEX2COORDS(linearIndex, xRank, xShape, coords);
    COORDS2INDEX(xRank, xStride, coords, xOffset);
    if (sharedCoords) {
      if (!gradIsScalar) COORDS2INDEX(xRank, yStride, coords, yOffset);
      COORDS2INDEX(xRank, zStride, coords, zOffset);
    } else {
      if (!gradIsScalar) {
        INDEX2COORDS(linearIndex, yRank, yShape, coords);
        COORDS2INDEX(yRank, yStride, coords, yOffset);
      }
      INDEX2COORDS(linearIndex, zRank, zShape, coords);
      COORDS2INDEX(zRank, zStride, coords, zOffset);
    }
    const T xv = x[xOffset];
    const T gv = dLdz[yOffset];
    dLdx[zOffset] = grad(xv, gv);
  }
}

// Validates the applyPairwiseLambda operand contract (one dtype; dLdz scalar or of the input's length;
// output of the input's length) and launches elementwiseGradCuda on the context stream.
template <typename T, typename Grad>
static void elementwiseGrad(LaunchContext* context, NDArray* input, NDArray* epsilon, NDArray* output,
                            const Grad grad, const char* opName) {
  if (input->dataType() != epsilon->dataType() || input->dataType() != output->dataType()) {
    const std::string message = std::string(opName) + ": input, gradient and output must have the same data type";
    THROW_EXCEPTION(message.c_str());
  }
  const bool gradIsScalar = epsilon->isScalar();
  if ((!gradIsScalar && epsilon->lengthOf() != input->lengthOf()) || output->lengthOf() != input->lengthOf()) {
    const std::string message = std::string(opName) + ": gradient and output must have the input's length";
    THROW_EXCEPTION(message.c_str());
  }
  if (input->lengthOf() == 0) return;
  const bool sharedCoords = input->isSameShape(output) && (gradIsScalar || input->isSameShape(epsilon));
  const auto dims = validatedLaunchDims(context, "pairwiseTransforms", opName);
  auto stream = context->getCudaStream();
  NDArray::prepareSpecialUse({output}, {input, epsilon});
  elementwiseGradCuda<T, Grad><<<dims.x, dims.y, dims.z, *stream>>>(
      static_cast<const T*>(input->specialBuffer()), input->specialShapeInfo(),
      static_cast<const T*>(epsilon->specialBuffer()), epsilon->specialShapeInfo(),
      static_cast<T*>(output->specialBuffer()), output->specialShapeInfo(), grad, gradIsScalar, sharedCoords);
  DebugHelper::checkErrorCode(stream, opName);
  NDArray::registerSpecialUse({output}, {input, epsilon});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_ELEMENTWISE_GRAD_CUH
