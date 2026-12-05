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
//  @author GS <sgazeos@gmail.com>
//
//  Segment ids on the device: validation (host-actual ids on the host; device ids by kernels that record the first
//  violation in the device's KernelStatusRecord, never read back), conversion of the ids
//  of any integer dtype / rank / strides to one dense int64 sequence, and the per-class boundaries and counts every
//  segment kernel needs. Every kernel strides over its elements with 64 bit indices, so the launch sizes of the
//  segment family only cap the grid.
//
#include <array/NDArray.h>
#include <execution/KernelStatusRecord.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <ops/declarable/helpers/segment.h>
#include <ops/declarable/helpers/segment_common.h>
#include <ops/declarable/helpers/segment_semantics.h>
#include <system/selective_rendering.h>

#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

namespace {

// the launch errors are reported after every enqueue (no synchronization); inside a graph capture there is nothing to
// query
SD_INLINE void segmentCheckLaunch(cudaStream_t* stream, const char* what) {
  if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode(what);
}

SD_INLINE void segmentCudaCheck(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::string message = std::string(what) + " failed: [" + std::to_string(static_cast<int>(status)) + "] " +
                          cudaGetErrorString(status);
    THROW_EXCEPTION(message.c_str());
  }
}

}  // namespace

// -------------------------------------------------------------------------------------------------------------- //
// ids -> dense int64
// -------------------------------------------------------------------------------------------------------------- //
template <typename I>
static SD_KERNEL void segmentReadIdsKernel(const I* ids, const LongType* idsShapeInfo, LongType n, LongType* dense) {
  const LongType rank = shape::rank(idsShapeInfo);
  const LongType* shp = shape::shapeOf(idsShapeInfo);
  const LongType* str = shape::stride(idsShapeInfo);
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    dense[i] = segment_sem::idToLong<I>(ids[segment_sem::logicalOffset(i, rank, shp, str)]);
  }
}

template <typename I>
static void segmentReadIdsLauncher(LaunchContext* context, NDArray* indices, LongType* dense) {
  const LongType n = indices->lengthOf();
  dim3 dims = segmentValidateIndices(n);
  auto stream = context->getCudaStream();
  segmentReadIdsKernel<I><<<dims.x, dims.y, dims.z, *stream>>>(reinterpret_cast<const I*>(indices->specialBuffer()),
                                                                indices->specialShapeInfo(), n, dense);
  segmentCheckLaunch(stream, "segmentReadIdsKernel failed");
}

void segmentReadIds(LaunchContext* context, NDArray* indices, LongType* dense) {
  if (indices->lengthOf() == 0) return;
  BUILD_SINGLE_SELECTOR(indices->dataType(), segmentReadIdsLauncher, (context, indices, dense), SD_INTEGER_TYPES);
}

// -------------------------------------------------------------------------------------------------------------- //
// per class boundaries and counts
// -------------------------------------------------------------------------------------------------------------- //
static SD_KERNEL void segmentBuildRangesKernel(const LongType* ids, LongType n, LongType numClasses, LongType* begin,
                                               LongType* end) {
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const LongType s = ids[i];
    if (s < 0 || s >= numClasses) continue;
    // each boundary of a run is written by exactly one thread, no atomics (sorted ids)
    if (i == 0 || ids[i - 1] != s) begin[s] = i;
    if (i == n - 1 || ids[i + 1] != s) end[s] = i + 1;
  }
}

void segmentBuildRanges(LaunchContext* context, const LongType* ids, LongType n, LongType numClasses, LongType* begin,
                        LongType* end) {
  if (numClasses <= 0) return;
  auto stream = context->getCudaStream();
  segmentCudaCheck(cudaMemsetAsync(begin, 0, static_cast<size_t>(numClasses) * sizeof(LongType), *stream),
                   "segmentBuildRanges memset");
  segmentCudaCheck(cudaMemsetAsync(end, 0, static_cast<size_t>(numClasses) * sizeof(LongType), *stream),
                   "segmentBuildRanges memset");
  if (n <= 0) return;
  dim3 dims = getFillUpSegmentsDims(numClasses, n);
  segmentBuildRangesKernel<<<dims.x, dims.y, dims.z, *stream>>>(ids, n, numClasses, begin, end);
  segmentCheckLaunch(stream, "segmentBuildRangesKernel failed");
}

static SD_KERNEL void segmentCountIdsKernel(const LongType* ids, LongType n, LongType numClasses,
                                            unsigned long long* counts) {
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const LongType s = ids[i];
    if (s >= 0 && s < numClasses) atomicAdd(counts + s, 1ULL);
  }
}

void segmentCountIds(LaunchContext* context, const LongType* ids, LongType n, LongType numClasses,
                     unsigned long long* counts) {
  if (numClasses <= 0) return;
  auto stream = context->getCudaStream();
  segmentCudaCheck(cudaMemsetAsync(counts, 0, static_cast<size_t>(numClasses) * sizeof(unsigned long long), *stream),
                   "segmentCountIds memset");
  if (n <= 0) return;
  dim3 dims = getFillUpSegmentsDims(numClasses, n);
  segmentCountIdsKernel<<<dims.x, dims.y, dims.z, *stream>>>(ids, n, numClasses, counts);
  segmentCheckLaunch(stream, "segmentCountIdsKernel failed");
}

// -------------------------------------------------------------------------------------------------------------- //
// validation
// -------------------------------------------------------------------------------------------------------------- //
static SD_KERNEL void segmentCheckSortedKernel(const LongType* ids, LongType n, unsigned long long* firstBad) {
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    if (segment_sem::sortedIdViolation(ids, i)) atomicMin(firstBad, static_cast<unsigned long long>(i));
  }
}

static SD_KERNEL void segmentCheckRangeKernel(const LongType* ids, LongType n, LongType numClasses,
                                              unsigned long long* firstBad) {
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<LongType>(gridDim.x) * blockDim.x) {
    if (segment_sem::rangeIdViolation(ids[i], numClasses)) atomicMin(firstBad, static_cast<unsigned long long>(i));
  }
}

// The first violation, recorded in the device's KernelStatusRecord (execution/KernelStatusRecord.h): sorted ids
// record (the offending id, the id before it), unsorted ids (the offending id, numClasses). Nothing when the ids are
// valid. One thread; the first claim on the record wins.
static SD_KERNEL void segmentCheckRecordKernel(const LongType* ids, const unsigned long long* firstBad, bool sorted,
                                               LongType numClasses, int32_t* status) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const unsigned long long bad = *firstBad;
  if (bad == ~0ULL) return;
  const LongType position = static_cast<LongType>(bad);
  if (sorted) {
    recordKernelStatus(status, KERNEL_STATUS_SEGMENT_IDS_ORDER, ids[position], segment_sem::idBefore(ids, position));
  } else {
    recordKernelStatus(status, KERNEL_STATUS_SEGMENT_IDS_RANGE, ids[position], numClasses);
  }
}

template <typename I>
static void segmentReadHostIds(NDArray* indices, LongType* dst) {
  segment_sem::host::readIds<I>(indices->bufferAsT<I>(), indices->lengthOf(), indices->rankOf(),
                                shape::shapeOf(indices->shapeInfo()), shape::stride(indices->shapeInfo()), dst);
}

// The check never waits on the host. Ids whose host copy is current (constants, placeholders, host-written ids) are
// checked there with the same rules (segment_semantics.h); a violation returns false with it, and the op fails at
// the call. Ids produced on the device are never read back: the check kernels run on the op's stream and
// segmentCheckRecordKernel records the first violation in the device's KernelStatusRecord
// (KERNEL_STATUS_SEGMENT_IDS_ORDER / _RANGE), which fails the next op on the device or the plan at its exit; this
// returns true for them. Under a CUDA graph capture the kernels are captured with the record armed (the scratch comes
// from the capture workspace) and a replay publishes at the plan exit. Every segment kernel still drops an id outside
// its classes instead of indexing with it.
static bool segmentIdsCheck(LaunchContext* context, NDArray* indices, bool sorted, LongType numClasses,
                            LongType& previous, LongType& offending) {
  const LongType n = indices->lengthOf();
  if (n == 0) return true;
  auto stream = context->getCudaStream();
  if (indices->isActualOnHostSide()) {
    std::vector<LongType> ids(static_cast<size_t>(n));
    BUILD_SINGLE_SELECTOR(indices->dataType(), segmentReadHostIds, (indices, ids.data()), SD_INTEGER_TYPES);
    const LongType bad = sorted ? segment_sem::host::firstSortedViolation(ids.data(), n)
                                : segment_sem::host::firstRangeViolation(ids.data(), n, numClasses);
    if (bad < 0) return true;
    previous = segment_sem::idBefore(ids.data(), bad);
    offending = ids[bad];
    return false;
  }

  // Launch geometry is validated before anything is allocated or prepared (a THROW here must not leave a bracket open).
  // Registry key "segment_check_report": GRID unused (one block), BLOCK = threads per block (the kernel body runs on thread 0
  // of block 0 only), SHARED = unused dynamic bytes.
  const dim3 reportDims = getGridStrideLaunchDims("segment_check_report", 1);
  dim3 dims = segmentValidateIndices(n);
  // The device's record exists from its first LaunchContext::defaultContext(), so this allocates nothing (and never
  // under capture).
  int32_t* status = kernelStatusDeviceWords(context);
  PointersManager manager(context, "segmentIdsCheck");
  NDArray::prepareSpecialUse({}, {indices});
  auto* dense = reinterpret_cast<LongType*>(manager.allocateDevMem(static_cast<size_t>(n) * sizeof(LongType)));
  auto* firstBad = reinterpret_cast<unsigned long long*>(manager.allocateDevMem(sizeof(unsigned long long)));
  segmentCudaCheck(cudaMemsetAsync(firstBad, 0xFF, sizeof(unsigned long long), *stream), "segmentIdsCheck memset");

  segmentReadIds(context, indices, dense);
  if (sorted) {
    segmentCheckSortedKernel<<<dims.x, dims.y, dims.z, *stream>>>(dense, n, firstBad);
  } else {
    segmentCheckRangeKernel<<<dims.x, dims.y, dims.z, *stream>>>(dense, n, numClasses, firstBad);
  }
  segmentCheckLaunch(stream, "segment ids check failed");
  segmentCheckRecordKernel<<<1, reportDims.y, reportDims.z, *stream>>>(dense, firstBad, sorted, numClasses, status);
  segmentCheckLaunch(stream, "segmentCheckRecordKernel failed");
  NDArray::registerSpecialUse({}, {indices});
  // No host wait: a recorded violation reaches the host mirror asynchronously. publishKernelStatus skips itself under
  // capture; a replay publishes at the plan exit.
  publishKernelStatus(context, static_cast<void*>(stream));
  return true;
}

// Sorted ids: no negative id and no id smaller than the one before it. On failure previous holds the id before the
// offending one (the offending one itself for a negative first id) and offending that id.
bool segmentIndicesValidate(LaunchContext* context, NDArray* indices, LongType& previous, LongType& offending) {
  return segmentIdsCheck(context, indices, true, 0, previous, offending);
}

// Unsorted ids: every id in [0, numOfClasses). On failure output holds the first offending id, on success
// numOfClasses.
bool unsortedSegmentIndicesValidate(LaunchContext* context, NDArray* indices, LongType expected, LongType& output) {
  LongType previous = 0;
  LongType offending = 0;
  if (segmentIdsCheck(context, indices, false, expected, previous, offending)) {
    output = expected;
    return true;
  }
  output = offending;
  return false;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
