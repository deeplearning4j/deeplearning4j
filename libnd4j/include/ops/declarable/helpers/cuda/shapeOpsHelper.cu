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
// CUDA implementations of shape metadata op helpers.
//
// These use device-to-device operations so they are capturable by CUDA graphs.
// Without this fix, shape_of/size/rank/size_at write to HOST memory then
// syncToDevice (H2D copy). CUDA graph capture records the H2D copy but NOT
// the host-side write. On graph replay, the H2D copy transfers stale data,
// causing downstream ops (gather, etc.) to read zeros.
//
// Fix: Read shape metadata directly from device-side shapeInfo (specialShapeInfo)
// and write to device output buffer using D2D cudaMemcpyAsync or simple kernels.
// Both are fully capturable by CUDA graphs.
//
// The input is in neither prepareSpecialUse nor registerSpecialUse: these helpers
// read only its shapeInfo, never its payload, and syncing it would migrate or
// allocate that payload on this device (a metadata-only input has none at all).
//

#include <ops/declarable/helpers/shapeOpsHelper.h>
#include <helpers/shape.h>
#include <execution/cuda/LaunchDims.h>
#include <system/op_boilerplate.h>

namespace sd {
class DataBuffer;
bool cudaWriteSmallHostMirrorAsync(DataBuffer* db, const void* srcBytes, size_t numBytes,
                                   const cudaStream_t* streamPtr);

namespace ops {
namespace helpers {

template <typename T>
static void tryHostMirrorScalar(LaunchContext* context, NDArray* output, LongType value, bool& mirrored) {
  mirrored = false;
  if (context == nullptr || output == nullptr || output->isEmpty() || output->isView() ||
      output->offset() != 0 || output->lengthOf() != 1) {
    return;
  }
  const T typedVal = static_cast<T>(value);
  mirrored = ::sd::cudaWriteSmallHostMirrorAsync(output->dataBuffer(), &typedVal, sizeof(T),
                                                 context->getCudaStream());
}

template <typename T>
static void tryHostMirrorShape(LaunchContext* context, NDArray* z, const LongType* xShape, int rank, bool& mirrored) {
  mirrored = false;
  if (context == nullptr || z == nullptr || z->isEmpty() || z->isView() || z->offset() != 0 ||
      rank <= 0 || rank > SD_MAX_RANK || z->lengthOf() != rank ||
      (rank > 1 && (z->ews() != 1 || z->ordering() != 'c'))) {
    return;
  }
  T hostShape[SD_MAX_RANK];
  for (int i = 0; i < rank; ++i) {
    hostShape[i] = static_cast<T>(xShape[i]);
  }
  mirrored = ::sd::cudaWriteSmallHostMirrorAsync(z->dataBuffer(), hostShape,
                                                 static_cast<size_t>(rank) * sizeof(T),
                                                 context->getCudaStream());
}

///////////////////////////////////////////////////////////////////
// shape_of: copy rank dimension values from device shapeInfo to device output
//
// Always uses a kernel to read from specialShapeInfo and write to output.
// This is fully capturable by CUDA graphs and works for all output types.
///////////////////////////////////////////////////////////////////

template <typename T>
static SD_KERNEL void shapeOfCudaKernel(const LongType* shapeInfo, void* vz, int rank) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < rank) {
    // shapeInfo layout: [rank, dim0, dim1, ..., stride0, stride1, ..., extra, ews, order]
    // shape::shapeOf equivalent: shapeInfo[idx + 1]
    reinterpret_cast<T*>(vz)[idx] = static_cast<T>(shapeInfo[idx + 1]);
  }
}

template <typename T>
static void shapeOfCudaLauncher(LaunchContext* context, const LongType* deviceShapeInfo,
                                void* deviceOutput, int rank, const dim3& dims) {
  auto stream = context->getCudaStream();
  // Registry key "shape_of": GRID unused (the kernel does not stride, so the grid is exactly ceil(rank / BLOCK), at least one
  // block), BLOCK = threads per block, SHARED = unused dynamic bytes.
  const int blocks = rank > static_cast<int>(dims.y) ? (rank + static_cast<int>(dims.y) - 1) / static_cast<int>(dims.y) : 1;
  shapeOfCudaKernel<T><<<blocks, dims.y, dims.z, *stream>>>(deviceShapeInfo, deviceOutput, rank);
}

void shapeOfHelper(LaunchContext* context, NDArray* x, NDArray* z, int rank) {
  // Eager non-capturing fast path: mirror shape dimensions directly to host + stream-ordered H2D
  // so downstream stack/reshape ops never trigger VALUE_SHAPE_PRODUCER_SYNC. During CUDA graph
  // capture, cudaWriteSmallHostMirrorAsync returns false and we run the capturable kernel below.
  if (rank > 0 && rank <= SD_MAX_RANK) {
    bool mirrored = false;
    BUILD_SINGLE_SELECTOR(z->dataType(), tryHostMirrorShape,
                          (context, z, shape::shapeOf(x->shapeInfo()), rank, mirrored),
                          SD_INTEGER_TYPES);
    if (mirrored) return;
  }

  // Validated before the bracket opens (rank 0 still gets the one block it always had).
  const dim3 dims = getGridStrideLaunchDims("shape_of", rank > 0 ? rank : 1);
  NDArray::prepareSpecialUse({z}, {});

  // Use kernel for all output types — reads directly from device specialShapeInfo
  BUILD_SINGLE_SELECTOR(z->dataType(), shapeOfCudaLauncher,
                        (context, x->specialShapeInfo(), z->specialBuffer(), rank, dims),
                        SD_INTEGER_TYPES);

  NDArray::registerSpecialUse({z}, {});
}

///////////////////////////////////////////////////////////////////
// rank: write input rank (scalar) to device output
///////////////////////////////////////////////////////////////////

template <typename T>
static SD_KERNEL void rankCudaKernel(const LongType* shapeInfo, void* vz) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    reinterpret_cast<T*>(vz)[0] = static_cast<T>(shape::rank(shapeInfo));
  }
}

template <typename T>
static void rankCudaLauncher(LaunchContext* context, const LongType* deviceShapeInfo,
                             void* deviceOutput, const dim3& dims) {
  auto stream = context->getCudaStream();
  // Registry key "shape_scalar_ops": the kernel body runs on thread 0 of block 0, so BLOCK is free (default 1).
  rankCudaKernel<T><<<1, dims.y, dims.z, *stream>>>(deviceShapeInfo, deviceOutput);
}

void rankHelper(LaunchContext* context, NDArray* input, NDArray* output) {
  {
    bool mirrored = false;
    BUILD_SINGLE_SELECTOR(output->dataType(), tryHostMirrorScalar,
                          (context, output, static_cast<LongType>(input->rankOf()), mirrored),
                          SD_COMMON_TYPES);
    if (mirrored) return;
  }

  const dim3 dims = getGridStrideLaunchDims("shape_scalar_ops", 1);
  NDArray::prepareSpecialUse({output}, {});

  BUILD_SINGLE_SELECTOR(output->dataType(), rankCudaLauncher,
                        (context, input->specialShapeInfo(), output->specialBuffer(), dims),
                        SD_COMMON_TYPES);

  NDArray::registerSpecialUse({output}, {});
}

///////////////////////////////////////////////////////////////////
// size: write total element count (scalar) to device output
// shape::length() is SD_HOST_DEVICE, callable from CUDA kernels
///////////////////////////////////////////////////////////////////

template <typename T>
static SD_KERNEL void sizeCudaKernel(const LongType* shapeInfo, void* vz) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    reinterpret_cast<T*>(vz)[0] = static_cast<T>(shape::length(shapeInfo));
  }
}

template <typename T>
static void sizeCudaLauncher(LaunchContext* context, const LongType* deviceShapeInfo,
                             void* deviceOutput, const dim3& dims) {
  auto stream = context->getCudaStream();
  // Registry key "shape_scalar_ops": the kernel body runs on thread 0 of block 0, so BLOCK is free (default 1).
  sizeCudaKernel<T><<<1, dims.y, dims.z, *stream>>>(deviceShapeInfo, deviceOutput);
}

void sizeHelper(LaunchContext* context, NDArray* input, NDArray* output) {
  {
    bool mirrored = false;
    BUILD_SINGLE_SELECTOR(output->dataType(), tryHostMirrorScalar,
                          (context, output, input->lengthOf(), mirrored),
                          SD_COMMON_TYPES);
    if (mirrored) return;
  }

  const dim3 dims = getGridStrideLaunchDims("shape_scalar_ops", 1);
  NDArray::prepareSpecialUse({output}, {});

  BUILD_SINGLE_SELECTOR(output->dataType(), sizeCudaLauncher,
                        (context, input->specialShapeInfo(), output->specialBuffer(), dims),
                        SD_COMMON_TYPES);

  NDArray::registerSpecialUse({output}, {});
}

///////////////////////////////////////////////////////////////////
// size_at: write size of a specific dimension (scalar) to device output
///////////////////////////////////////////////////////////////////

template <typename T>
static SD_KERNEL void sizeAtCudaKernel(const LongType* shapeInfo, void* vz, int dim) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    // dim is already adjusted for negative values by the caller
    reinterpret_cast<T*>(vz)[0] = static_cast<T>(shapeInfo[dim + 1]);
  }
}

template <typename T>
static void sizeAtCudaLauncher(LaunchContext* context, const LongType* deviceShapeInfo,
                               void* deviceOutput, int dim, const dim3& dims) {
  auto stream = context->getCudaStream();
  // Registry key "shape_scalar_ops": the kernel body runs on thread 0 of block 0, so BLOCK is free (default 1).
  sizeAtCudaKernel<T><<<1, dims.y, dims.z, *stream>>>(deviceShapeInfo, deviceOutput, dim);
}

void sizeAtHelper(LaunchContext* context, NDArray* input, NDArray* output, int dim) {
  {
    bool mirrored = false;
    BUILD_SINGLE_SELECTOR(output->dataType(), tryHostMirrorScalar,
                          (context, output, input->sizeAt(dim), mirrored),
                          SD_NUMERIC_TYPES);
    if (mirrored) return;
  }

  const dim3 dims = getGridStrideLaunchDims("shape_scalar_ops", 1);
  NDArray::prepareSpecialUse({output}, {});

  // size_at allows every integer and floating output type.
  BUILD_SINGLE_SELECTOR(output->dataType(), sizeAtCudaLauncher,
                        (context, input->specialShapeInfo(), output->specialBuffer(), dim, dims),
                        SD_NUMERIC_TYPES);

  NDArray::registerSpecialUse({output}, {});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
