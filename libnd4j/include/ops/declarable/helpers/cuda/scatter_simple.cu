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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 20.04.2018
//

#include <array/NDArrayFactory.h>
#include <array/ResultSet.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>

#include <ops/declarable/helpers/transforms.h>

#include <numeric>

#include "execution/cuda/LaunchDims.h"


namespace sd {
namespace ops {
namespace helpers {

///////////////////////////////////////////////////////////////////
// One thread per TAD: read indices[t], compute offset within the TAD
// using the TAD shape/stride, then scatter updates[t] into input.
template <typename T>
SD_KERNEL static void scatterSimpleCopyCuda(
    void* vInput,            // device buffer of input  (write target)
    const void* vUpdates,    // device buffer of updates (read source)
    const LongType* indicesBuffer,   // device buffer of indices (length = numTads)
    const LongType* updatesShapeInfo,  // device shape info of the updates (their own shape and strides)
    const LongType* indicesShapeInfo,  // device shape info of the indices
    const LongType* tadShapeInfo,    // device TAD shape info (shape + stride embedded)
    const LongType* tadOffsets,      // device TAD offsets into input
    const LongType numTads,
    const LongType tadLen) {

  __shared__ LongType tadRank;
  __shared__ const LongType* tadShape;
  __shared__ const LongType* tadStride;

  if (threadIdx.x == 0) {
    tadRank   = shape::rank(tadShapeInfo);
    tadShape  = shape::shapeOf(tadShapeInfo);
    tadStride = shape::stride(tadShapeInfo);
  }
  __syncthreads();

  auto* inputBuffer   = reinterpret_cast<T*>(vInput);
  const auto* updatesBuffer = reinterpret_cast<const T*>(vUpdates);

  for (LongType t = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; t < numTads; t += static_cast<LongType>(gridDim.x) * blockDim.x) {
    // indices[t] and updates[t] are each operand's LOGICAL element t (C order over its own shape), as the CPU helper
    // reads them (indices.t<LongType>(t), updates.e<T>(t)): a raw buffer read at t is another element for an F-order
    // or strided operand.
    LongType sourceCoords[SD_MAX_RANK];
    LongType indexOffset = 0;
    const LongType indicesRank = shape::rank(indicesShapeInfo);
    INDEX2COORDS(t, indicesRank, shape::shapeOf(indicesShapeInfo), sourceCoords);
    COORDS2INDEX(indicesRank, shape::stride(indicesShapeInfo), sourceCoords, indexOffset);
    const LongType localIndex = indicesBuffer[indexOffset];

    // Bounds check — skip invalid indices rather than hard-fault on device
    if (localIndex < 0 || localIndex >= tadLen) continue;

    // Replicate the host-side INDEX2COORDS / COORDS2INDEX math on device
    LongType coords[SD_MAX_RANK];
    INDEX2COORDS(localIndex, tadRank, tadShape, coords);

    LongType localOffset = 0;
    COORDS2INDEX(tadRank, tadStride, coords, localOffset);

    LongType updateOffset = 0;
    const LongType updatesRank = shape::rank(updatesShapeInfo);
    INDEX2COORDS(t, updatesRank, shape::shapeOf(updatesShapeInfo), sourceCoords);
    COORDS2INDEX(updatesRank, shape::stride(updatesShapeInfo), sourceCoords, updateOffset);
    inputBuffer[tadOffsets[t] + localOffset] = updatesBuffer[updateOffset];
  }
}

///////////////////////////////////////////////////////////////////
template <typename T>
SD_HOST static void scatterSimpleCopyCudaLauncher(
    const cudaStream_t* stream,
    void* vInput,
    const void* vUpdates,
    const LongType* indicesBuffer,
    const LongType* updatesShapeInfo,
    const LongType* indicesShapeInfo,
    const LongType* tadShapeInfo,
    const LongType* tadOffsets,
    const LongType numTads,
    const LongType tadLen) {

  dim3 launchDims = getLaunchDims("scatter_simple");
  scatterSimpleCopyCuda<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
      vInput, vUpdates, indicesBuffer, updatesShapeInfo, indicesShapeInfo, tadShapeInfo, tadOffsets, numTads, tadLen);
  // capture-aware sticky launch-error check (checkErrorCode would synchronize the stream)
  if (!DebugHelper::streamIsBeingCaptured(const_cast<cudaStream_t*>(stream))) {
    DebugHelper::checkGlobalErrorCode("scatterSimpleCopy failed");
  }
}

///////////////////////////////////////////////////////////////////
template <typename T>
static void scatterSimpleCopy(LaunchContext* context, NDArray& input, NDArray& updates,
                              NDArray& indices, const std::vector<LongType>& tadDimensions) {
  if (tadDimensions.empty()) {
    THROW_EXCEPTION("helpers::scatterSimple: TAD dimensions must not be empty for copy operation");
  }

  auto tadPack = ConstantTadHelper::getInstance().tadForDimensions(
      input.shapeInfo(), const_cast<LongType*>(tadDimensions.data()), tadDimensions.size());

  const LongType numTads = tadPack->numberOfTads();
  const LongType tadLen  = shape::length(tadPack->primaryShapeInfo());

  if (indices.lengthOf() != updates.lengthOf()) {
    THROW_EXCEPTION("helpers::scatterSimple: indices and updates must have the same length");
  }
  if (static_cast<LongType>(indices.lengthOf()) != numTads) {
    std::string msg = "scatterSimple CUDA: numTads=" + std::to_string(numTads) +
        " but indices.length=" + std::to_string(indices.lengthOf()) +
        ", input shape=" + ShapeUtils::shapeAsString(&input) +
        ", dims={";
    for (size_t d = 0; d < tadDimensions.size(); d++) {
      if (d > 0) msg += ",";
      msg += std::to_string(tadDimensions[d]);
    }
    msg += "}";
    THROW_EXCEPTION(msg.c_str());
  }

  // The kernel reads the updates as the input's T and the indices as LongType. An operand of another type is
  // converted on the device first, as the CPU helper converts each element (updates.e<T>, indices.t<LongType>),
  // never reinterpreted.
  NDArray* updatesCast = updates.dataType() == input.dataType() ? nullptr : updates.cast(input.dataType());
  NDArray* indicesCast = indices.dataType() == DataType::INT64 ? nullptr : indices.cast(DataType::INT64);
  NDArray& source = updatesCast != nullptr ? *updatesCast : updates;
  NDArray& positions = indicesCast != nullptr ? *indicesCast : indices;

  // Ensure device buffers of updates and indices are up-to-date;
  // input is write-only so it goes in the write list.
  NDArray::prepareSpecialUse({&input}, {&source, &positions});

  scatterSimpleCopyCudaLauncher<T>(
      context->getCudaStream(),
      input.specialBuffer(),
      source.specialBuffer(),
      reinterpret_cast<const LongType*>(positions.specialBuffer()),
      source.specialShapeInfo(),
      positions.specialShapeInfo(),
      tadPack->platformShapeInfo(),
      tadPack->platformOffsets(),
      numTads,
      tadLen);

  NDArray::registerSpecialUse({&input}, {&source, &positions});
  // stream-ordered frees, after the kernel's reads
  delete updatesCast;
  delete indicesCast;
}

///////////////////////////////////////////////////////////////////
void scatterSimple(LaunchContext* context, const int opId, NDArray& input, NDArray& updates,
                   NDArray& indices, const std::vector<LongType>& dimensions) {
  if (opId != 6) THROW_EXCEPTION("scatterSimple: only copy op is supported");

  BUILD_SINGLE_SELECTOR(input.dataType(), scatterSimpleCopy,
                        (context, input, updates, indices, dimensions), SD_COMMON_TYPES);
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
