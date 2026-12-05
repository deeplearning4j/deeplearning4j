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
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See
 * the License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// @author GS <sgazeos@gmail.com>, created on 16.01.2019
//
#include <loops/special_kernels.h>
#include <execution/cuda/LaunchDims.h>

    namespace sd {

  // Shared tile/broadcast indexing contract for both the same-dtype (tileKernel) and
  // mixed-dtype (tileKernelDouble) kernels below. This must match the CPU reference
  // exactly: array/cpu/NDArray.cpp NDArray::tile(NDArray&) delegates to
  // shape::subArrayOffset(...) -> shape::maxIndToMinInd(...), which, when inRank <
  // outRank, maps input dimension d to output dimension (d + (outRank - inRank)) --
  // i.e. the input aligns to the TRAILING (rightmost) output dimensions, not the
  // leading ones. Each input dimension is then tiled via modulo against the
  // (possibly larger) corresponding output dimension. When inRank == outRank the
  // rank difference is 0 and this degenerates to the direct per-dimension modulo.
  //
  // The output offset is always derived from the output's own strides via
  // COORDS2INDEX, which is correct for every output order/view. A direct `outData[i]`
  // fast path is only used when the output is provably fully packed 'c'-contiguous
  // (shape::strideDescendingCAscendingF), never from ews()/order alone.

  template <typename T>
  SD_KERNEL SD_INLINE void tileKernel(void const* inputBuffer,
                            LongType const* inputShape,
                            void* outputBuffer,
                            LongType const* outputShape,
                            LongType resultLength) {

    // Cache shape info to avoid repeated calls
    __shared__ sd::LongType inRank;
    __shared__ const sd::LongType* inShapePtr;
    __shared__ const sd::LongType* inStridePtr;

    __shared__ sd::LongType outRank;
    __shared__ const sd::LongType* outShapePtr;
    __shared__ const sd::LongType* outStridePtr;
    __shared__ sd::LongType rankDiff;
    __shared__ bool outIsPackedC;

    if (threadIdx.x == 0) {
      inRank      = shape::rank(inputShape);
      inShapePtr  = shape::shapeOf(inputShape);
      inStridePtr = shape::stride(inputShape);

      outRank     = shape::rank(outputShape);
      outShapePtr = shape::shapeOf(outputShape);
      outStridePtr= shape::stride(outputShape);

      // Input rank can never exceed output rank for tile/broadcast (enforced by callers);
      // this is the number of leading output dims that have no corresponding input dim.
      rankDiff = outRank - inRank;

      outIsPackedC = shape::order(outputShape) == 'c' &&
                     shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(outputShape));
    }
    __syncthreads();

    const auto inData  = reinterpret_cast<const T*>(inputBuffer);
    auto outData       = reinterpret_cast<T*>(outputBuffer);

    for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < resultLength;
         i += static_cast<LongType>(gridDim.x) * blockDim.x) {
      sd::LongType outCoords[SD_MAX_RANK];
      INDEX2COORDS(i, outRank, outShapePtr, outCoords);

      sd::LongType inCoords[SD_MAX_RANK];
      for (sd::LongType d = 0; d < inRank; d++) {
        inCoords[d] = outCoords[d + rankDiff] % inShapePtr[d];
      }

      sd::LongType inOffset;
      COORDS2INDEX(inRank, inStridePtr, inCoords, inOffset);

      sd::LongType outOffset;
      if (outIsPackedC) {
        outOffset = i;
      } else {
        COORDS2INDEX(outRank, outStridePtr, outCoords, outOffset);
      }

      outData[outOffset] = inData[inOffset];
    }
  }

  // Note: CUDA __global__ kernel functions are implicitly instantiated when called
  // from host wrapper functions. Explicit template instantiation is not supported
  // for __global__ functions.

  template <typename T>
  void tileKernelH(void const* inputBuffer,
                   LongType const* inputShape,
                   void* outputBuffer,
                   LongType const* outputShape,
                   LongType resultLength,
                   cudaStream_t* stream) {

    dim3 launchDims = getLaunchDims("tile");
    tileKernel<T><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
        inputBuffer, inputShape, outputBuffer, outputShape, resultLength);

    sd::DebugHelper::checkErrorCode(stream, "tileKernel failed");
  }

  BUILD_SINGLE_TEMPLATE(
       void tileKernelH,
      (void const* inputBuffer,
       sd::LongType const* inputShape,
       void* outputBuffer,
       sd::LongType const* outputShape,
       sd::LongType resultLength,
       cudaStream_t* stream),
      SD_COMMON_TYPES);

  // Enhancement for different input (Y) and output (X) data types
  template <typename X, typename Y>
  SD_KERNEL SD_INLINE void tileKernelDouble(
      void const* inputBuffer,
      LongType const* inputShape,
      void* outputBuffer,
      LongType const* outputShape,
      LongType resultLength) {

    __shared__ sd::LongType inRank;
    __shared__ const sd::LongType* inShapePtr;
    __shared__ const sd::LongType* inStridePtr;

    __shared__ sd::LongType outRank;
    __shared__ const sd::LongType* outShapePtr;
    __shared__ const sd::LongType* outStridePtr;
    __shared__ sd::LongType rankDiff;
    __shared__ bool outIsPackedC;

    if (threadIdx.x == 0) {
      inRank      = shape::rank(inputShape);
      inShapePtr  = shape::shapeOf(inputShape);
      inStridePtr = shape::stride(inputShape);

      outRank     = shape::rank(outputShape);
      outShapePtr = shape::shapeOf(outputShape);
      outStridePtr= shape::stride(outputShape);

      rankDiff = outRank - inRank;

      outIsPackedC = shape::order(outputShape) == 'c' &&
                     shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(outputShape));
    }
    __syncthreads();

    const auto inData  = reinterpret_cast<const Y*>(inputBuffer);
    auto outData       = reinterpret_cast<X*>(outputBuffer);

    for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < resultLength;
         i += static_cast<LongType>(gridDim.x) * blockDim.x) {
      sd::LongType outCoords[SD_MAX_RANK];
      INDEX2COORDS(i, outRank, outShapePtr, outCoords);

      sd::LongType inCoords[SD_MAX_RANK];
      for (sd::LongType d = 0; d < inRank; d++) {
        inCoords[d] = outCoords[d + rankDiff] % inShapePtr[d];
      }

      sd::LongType inOffset;
      COORDS2INDEX(inRank, inStridePtr, inCoords, inOffset);

      sd::LongType outOffset;
      if (outIsPackedC) {
        outOffset = i;
      } else {
        COORDS2INDEX(outRank, outStridePtr, outCoords, outOffset);
      }

      outData[outOffset] = static_cast<X>(inData[inOffset]);
    }
  }

  // Note: CUDA __global__ kernel functions are implicitly instantiated when called
  // from host wrapper functions. Explicit template instantiation is not supported
  // for __global__ functions.

  // The host wrapper for tileKernelDouble
  template <typename X, typename Y>
  void tileKernelHH(void const* inputBuffer,
                    LongType const* inputShape,
                    void* outputBuffer,
                    LongType const* outputShape,
                    LongType resultLength,
                    cudaStream_t* stream) {

    dim3 launchDims = getLaunchDims("tile");
    tileKernelDouble<X, Y><<<launchDims.x, launchDims.y, launchDims.z, *stream>>>(
        inputBuffer, inputShape, outputBuffer, outputShape, resultLength);

    DebugHelper::checkErrorCode(stream, "tileKernelDouble(...) failed");
  }

  // Must stay a full X x Y cross product (BUILD_DOUBLE_TEMPLATE), not BUILD_SINGLE_TEMPLATE_TWICE:
  // the source (input) and target (output) dtypes are independent -- NDArray::tile(target)/
  // tile(reps, target) can tile a source into a target of a different dtype, and the call sites
  // in NDArray_tile.cu now dispatch via BUILD_DOUBLE_SELECTOR(target.dataType(), this->dataType(), ...)
  // to match. TYPES_A/TYPES_B order here must mirror that call: TYPE_A binds to X (output), TYPE_B to
  // Y (input). See array/cuda/NDArray_repeat.cu for the same double-template convention (169 insts).
  BUILD_DOUBLE_TEMPLATE(
       void tileKernelHH,
      (void const* inputBuffer,
       sd::LongType const* inputShape,
       void* outputBuffer,
       sd::LongType const* outputShape,
       sd::LongType resultLength,
       cudaStream_t* stream),
      SD_COMMON_TYPES, SD_COMMON_TYPES);

}  // namespace sd
