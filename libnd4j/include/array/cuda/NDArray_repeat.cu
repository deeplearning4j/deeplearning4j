/* ******************************************************************************
 * NDArray_repeat.cu - Repeat operations (single-template: 13 instantiations)
 * Split from NDArray.cu to reduce object file size for large binary builds
 ******************************************************************************/

#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>
#include <helpers/DebugHelper.h>
#include <memory>
#include "execution/cuda/LaunchDims.h"

namespace sd {

////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL static void repeatCuda(const void* vx, const LongType* xShapeInfo, void* vz,
                                 const LongType* zShapeInfo, const LongType* repeats, const LongType repSize,
                                 const int axis) {
  const T* x = reinterpret_cast<const T*>(vx);
  T* z = reinterpret_cast<T*>(vz);

  __shared__ LongType rank, *sharedMem;
  __shared__ LongType zLen, totalThreads;

  if (threadIdx.x == 0) {
    extern __shared__ unsigned char shmem[];
    sharedMem = reinterpret_cast<LongType*>(shmem);

    rank = shape::rank(zShapeInfo);
    zLen = shape::length(zShapeInfo);

    totalThreads = static_cast<LongType>(gridDim.x) * blockDim.x;
  }

  __syncthreads();

  auto coords = sharedMem + threadIdx.x * rank;

  const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

  for (LongType i = tid; i < zLen; i += totalThreads) {
    INDEX2COORDS(i, rank, shape::shapeOf(zShapeInfo), coords);

    LongType zOffset;
    COORDS2INDEX(rank, shape::stride(zShapeInfo), coords, zOffset);

    if (repSize > 1) {
      for (LongType j = 0; j < repSize; ++j) {
        coords[axis] -= repeats[j];
        if (coords[axis] < 0) {
          coords[axis] = j;
          break;
        }
      }
    } else
      coords[axis] /= repeats[0];

    LongType xOffset;
    COORDS2INDEX(rank, shape::stride(xShapeInfo), coords, xOffset);

    z[zOffset] = x[xOffset];
  }
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void repeatCudaLauncher(const int blocksPerGrid, const int threadsPerBlock, const int sharedMem,
                               const cudaStream_t* stream, const void* vx, const LongType* xShapeInfo, void* vz,
                               const LongType* zShapeInfo, const LongType* repeats, const LongType repSize, const LongType axis) {
  repeatCuda<T>
  <<<blocksPerGrid, threadsPerBlock, sharedMem, *stream>>>(vx, xShapeInfo, vz, zShapeInfo, repeats, repSize, axis);
  DebugHelper::checkGlobalErrorCode("NDArray repeat cuda failed(...) failed");
}

//////////////////////////////////////////////////////////////////////////
// create new array by repeating it the number of times given by repeats
NDArray NDArray::repeat(const int axis, const std::vector<LongType>& repeats) {
  auto nonConst = const_cast<NDArray *>(this);
  std::vector<sd::LongType> shape = ShapeUtils::evalRepeatShape(axis, repeats, *nonConst);
  NDArray output('c', shape, dataType(), getContext());
  dim3 launchDims = getRepeatLaunchDims(output.lengthOf(), output.rankOf());

  PointersManager manager(getContext(), "NDArray::repeat(const int axis, const std::vector<int>& repeats)");

  const LongType* reps = reinterpret_cast<LongType*>(manager.replicatePointer(repeats.data(), repeats.size() * sizeof(LongType)));

  prepareSpecialUse({&output}, {this});
  BUILD_SINGLE_SELECTOR(
      dataType(), repeatCudaLauncher,
      (launchDims.y, launchDims.x, launchDims.z, getContext()->getCudaStream(), specialBuffer(), specialShapeInfo(),
          output.specialBuffer(), output.specialShapeInfo(), reps, repeats.size(), axis),
      SD_COMMON_TYPES);
  registerSpecialUse({&output}, {this});

  // No host wait: `reps` is a PointersManager temporary freed stream-ordered at scope exit, and the
  // output is consumed in stream order / through DataBuffer use tracking.
  return output;
}

//////////////////////////////////////////////////////////////////////////
// fill array by repeating it the number of times given by repeats
void NDArray::repeat(const int axis, const std::vector<LongType>& repeats, NDArray& target) {
  auto nonConst = const_cast<NDArray *>(this);
  std::vector<sd::LongType> shape = ShapeUtils::evalRepeatShape(axis, repeats, *nonConst);

  if (!target.isSameShape(shape))
    THROW_EXCEPTION(
        "NDArray::repeat(const int axis, const std::vector<int>& repeats, NDArray& target) method: wrong shape of "
        "target array!");

  dim3 launchDims = getRepeatLaunchDims(target.lengthOf(), target.rankOf());

  PointersManager manager(getContext(), "NDArray::repeat(const int axis, const std::vector<int>& repeats)");

  const LongType* reps = reinterpret_cast<LongType*>(manager.replicatePointer(repeats.data(), repeats.size() * sizeof(LongType)));
  const DataType targetDataType = target.dataType();
  std::unique_ptr<NDArray> casted;
  NDArray* src = this;
  if (dataType() != targetDataType) {
    casted.reset(this->cast(targetDataType));
    src = casted.get();
  }
  prepareSpecialUse({&target}, {src});
  BUILD_SINGLE_SELECTOR(
      targetDataType, repeatCudaLauncher,
      (launchDims.y, launchDims.x, launchDims.z, getContext()->getCudaStream(), src->specialBuffer(), src->specialShapeInfo(),
          target.specialBuffer(), target.specialShapeInfo(), reps, repeats.size(), axis),
      SD_COMMON_TYPES);
  registerSpecialUse({&target}, {src});
  // No host wait: `reps` is a PointersManager temporary freed stream-ordered at scope exit.
}

}  // namespace sd
