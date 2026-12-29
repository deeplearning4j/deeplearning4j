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
// Created by agibsonccc on 2/21/16.
//

#define __STDC_CONSTANT_MACROS

// On Windows, include windows.h early so _WINDOWS_ is defined before types.h
// constexpr alias guards are evaluated (avoids BOOL/INT64/etc. typedef conflicts)
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif


#include <fcntl.h>
#if defined(__ANDROID__) || defined(__linux__)
#include <malloc.h>
#endif
#if defined(__ANDROID__)
#include <dlfcn.h>
#endif
#include <array/DataTypeUtils.h>
#include <helpers/BlasHelper.h>
#include <helpers/helper_ptrmap.h>

// Include MKL service header for thread control when MKL is available
#ifdef HAVE_MKL
#include <mkl_service.h>
#endif

#include <execution/ThreadPool.h>
#include <helpers/logger.h>
#include <legacy/NativeOps.h>
#include <dsp/NativeOpsDsp.h>
#include <loops/type_conversions.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/transforms.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/DspBufferPool.h>

namespace sd {
namespace graph {
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
void clearCpuPlanExecutionReusePool();
#endif
void purgeThreadLocalWeightCaches();
}  // namespace graph
}  // namespace sd
#ifdef SD_TPU
#include <graph/tpu/PjrtClientManager.h>
#endif
#if defined(__APPLE__) && defined(HAVE_MPS) && HAVE_MPS
namespace sd {
namespace memory {
bool appleMetalIsUnifiedMemory();
size_t appleMetalTotalMemoryBytes();
size_t appleMetalFreeMemoryBytes();
}  // namespace memory
}  // namespace sd
#endif
#include <memory/MemoryCounter.h>
#include <memory/MultiBackendWorkspace.h>
#include <stdio.h>
#include <stdlib.h>

#include <types/float8.h>
#include <types/types.h>
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>

#else
#include <helpers/mman.h>
#include <io.h>
#endif
#include <errno.h>
#include <ops/declarable/OpExecutionLogger.h>
#include <graph/OpContextLifecycleTracker.h>
#include <array/NDArrayLifecycleTracker.h>
#include <array/DataBufferLifecycleTracker.h>
#include <sys/types.h>

#include <execution/Threads.h>
#include <graph/Context.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/DebugHelper.h>
#include <helpers/ShuffleSlotPlan.h>

#include <memory>
#include <string>
#include <vector>

#include <ops/declarable/OpRegistrator.h>
#include <ops/specials.h>
#include <system/Environment.h>
#ifdef CPU_FEATURES
#include <cpuinfo_x86.h>
#endif

#include <ops/declarable/OpRegistrator.h>
#include <legacy/NativeOpExecutioner.h>
#include <legacy/impl/EagerCallAdmission.h>
#include <legacy/impl/LegacyOpExecution.h>

#include <system/selective_rendering.h>
#include <limits>

namespace {
#if defined(__ANDROID__)
void purgeAndroidAllocator() {
  using MalloptFunction = int (*)(int, int);
  static auto malloptFunction =
      reinterpret_cast<MalloptFunction>(dlsym(RTLD_DEFAULT, "mallopt"));
  if (malloptFunction != nullptr) {
    malloptFunction(M_PURGE, 0);
  }
}
#endif
}  // namespace

//these are mainly for cuda
sd::Pointer lcScalarPointer(OpaqueLaunchContext lc) { return nullptr; }

sd::Pointer lcReductionPointer(OpaqueLaunchContext lc) { return nullptr; }

sd::Pointer lcAllocationPointer(OpaqueLaunchContext lc) { return nullptr; }

sd::Pointer lcExecutionStream(OpaqueLaunchContext lc) { return nullptr; }

sd::Pointer lcCopyStream(OpaqueLaunchContext lc) { return nullptr; }

sd::Pointer lcBlasHandle(OpaqueLaunchContext lc) { return nullptr; }

sd::Pointer lcSolverHandle(OpaqueLaunchContext lc) { return nullptr; }




bool isBlasVersionMatches(int major, int minor, int build) { return true; }




/**
 * This is dummy method for JNI compatibility
 * Since we'll use this from java, jni compiler would like to have method no matter what.
 */
void initializeDevicesAndFunctions() {
#if defined(__GLIBC__) && !defined(__ANDROID__)
  // Prevent glibc dynamic M_MMAP_THRESHOLD inflation (up to 32 MB) from trapping
  // freed multi-MB tensor buffers inside fragmented 64 MB secondary malloc arenas.
  // Respect explicit operator environment overrides if set.
  if (std::getenv("MALLOC_MMAP_THRESHOLD_") == nullptr) {
    mallopt(M_MMAP_THRESHOLD, 256 * 1024);
  }
  if (std::getenv("MALLOC_TRIM_THRESHOLD_") == nullptr) {
    mallopt(M_TRIM_THRESHOLD, 256 * 1024);
  }
#endif
#ifdef SD_TPU
  sd::graph::PjrtClientManager::getInstance().initialize();
#endif
}

/**
 * Initialize the shape cache early to prevent race conditions during static initialization.
 * This ensures ConstantShapeHelper and its internal DirectShapeTrie are fully initialized
 * before any multi-threaded access occurs.
 *
 * Safe to call multiple times - subsequent calls are no-ops.
 */
void initializeShapeCache() {
  sd::ConstantShapeHelper::initializeEarly();
}

/**
 * Initialize the TAD (Tensor-Along-Dimension) cache early to prevent race conditions.
 * This ensures ConstantTadHelper and its internal DirectTadTrie are fully initialized
 * before any multi-threaded access occurs.
 *
 * Safe to call multiple times - subsequent calls are no-ops.
 */
void initializeTadCache() {
  sd::ConstantTadHelper::getInstance();
}

void initializeFunctions(sd::Pointer *functions) { sd::BlasHelper::getInstance().initializeFunctions(functions); }

/**
 * This method acquires memory chunk of requested size on host side
 *
 * @param sd::Pointer sd::Pointer that'll be used for allocation
 * @param memorySize memory size, in bytes
 * @param flags optional parameter
 */
sd::Pointer mallocHost(sd::LongType memorySize, int flags) {
#if defined(SD_ALIGNED_ALLOC)
  return static_cast<sd::Pointer *>(
      aligned_alloc(SD_DESIRED_ALIGNMENT, (memorySize + SD_DESIRED_ALIGNMENT - 1) & (-SD_DESIRED_ALIGNMENT)));
#else
  return reinterpret_cast<sd::Pointer>(new int8_t[memorySize]);
#endif
}

/**
 * This method acquires memory chunk of requested size on specified device
 *
 * PLEASE NOTE: This method is NOT supported and has NO effect in CPU-based backend.
 *
 * @param sd::Pointer sd::Pointer that'll be used for allocation
 * @param memorySize memory size, in bytes
 * @param ptrToDeviceId sd::Pointer to deviceId. For cuda that's just and int, for OpenCL that's sd::Pointer to device_id, etc
 * @param flags optional parameter
 */
sd::Pointer mallocDevice(sd::LongType memorySize, int deviceId, int flags) {
  // not supported
  return 0L;
}

/**
 * This method releases previously allocated host memory space
 *
 * @param sd::Pointer sd::Pointer that'll be freed
 */
int freeHost(sd::Pointer pointer) {
#if defined(SD_ALIGNED_ALLOC)
  free(pointer);
#else
  delete[] reinterpret_cast<int8_t *>(pointer);
#endif
  return 1L;
}

/**
 * This method releases previously allocated memory space on device
 *
 * PLEASE NOTE: This method is NOT supported and has NO effect in CPU-based backend.
 *
 * @param sd::Pointer sd::Pointer that'll be freed
 * @param ptrToDeviceId sd::Pointer to deviceId.
 */
int freeDevice(sd::Pointer pointer, int deviceId) {
  // not supported
  return 0L;
}

/**
 * CPU implementation - memory pools are a CUDA-only feature.
 * Returns false since CPU backend doesn't use memory pools.
 */
bool isMemoryPoolEnabled() {
  return false;
}

/**
 * CPU implementation - no-op since memory pools are CUDA-only.
 */
void setMemoryPoolEnabled(bool enabled) {
  // no-op for CPU
}

/**
 * CPU implementation - returns zeros since memory pools are CUDA-only.
 */
void getMemoryPoolStats(int deviceId, sd::LongType* usedBytes, sd::LongType* reservedBytes) {
  if (usedBytes) *usedBytes = 0;
  if (reservedBytes) *reservedBytes = 0;
}

/**
 * CPU implementation - releases allocator-held free pages back to the OS.
 *
 * On Android the CPU backend allocates graph weights directly through bionic,
 * and after a large import the allocator holds fragmented arenas that inflate
 * RSS past the device LMK watermark while the model serializes. Bionic's
 * mallopt entry point starts at API 26 and M_PURGE at API 28, while libnd4j must
 * remain linkable at lower minimum APIs. Resolve mallopt at runtime so modern
 * devices retain allocator purging without introducing an unavailable symbol
 * into API 21-27 artifacts. On glibc/Linux keep the classic malloc_trim(0).
 */
void trimMemoryPool(int deviceId) {
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
  sd::graph::clearCpuPlanExecutionReusePool();
#endif
  sd::graph::DspBufferPool::forCurrentDevice().trim(0);
  sd::graph::purgeThreadLocalWeightCaches();
#if defined(__ANDROID__)
  purgeAndroidAllocator();
#elif defined(__linux__)
  malloc_trim(0);
#endif
}

void trimMemoryPoolOnStream(int deviceId, void *stream) {
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA)
  sd::graph::clearCpuPlanExecutionReusePool();
#endif
  sd::graph::DspBufferPool::forCurrentDevice().trim(0);
  sd::graph::purgeThreadLocalWeightCaches();
#if defined(__ANDROID__)
  purgeAndroidAllocator();
#elif defined(__linux__)
  malloc_trim(0);
#endif
}

sd::LongType getPinnedHostBytesUsed() {
  return 0;  // no pinned memory on CPU
}

sd::LongType getPinnedHostBytesLimit() {
  return 0;  // no pinned memory on CPU
}

void setPinnedHostBytesLimit(sd::LongType maxBytes) {
  // no-op for CPU
}

void setMemoryPoolSoftLimitPercent(int percent) {
  sd::memory::MemoryCounter::getInstance().setSoftLimitPercent(percent);
}

int getMemoryPoolSoftLimitPercent() {
  return sd::memory::MemoryCounter::getInstance().getSoftLimitPercent();
}

void addExcludedFailoverDevice(int deviceId) {
  // no-op for CPU
}

void removeExcludedFailoverDevice(int deviceId) {
  // no-op for CPU
}

void clearExcludedFailoverDevices() {
  // no-op for CPU
}

bool isDeviceExcludedFromFailover(int deviceId) {
  return false;  // no failover on CPU
}

/**
 * Returns the most threads one parallel call runs on, the calling thread included: the worker pool's
 * team limit, the value setOmpNumThreads sets.
 */
int ompGetMaxThreads() { return samediff::ThreadPool::getInstance().teamLimit(); }

/**
 * Returns the number open mp threads
 */
int ompGetNumThreads() { return omp_get_num_threads(); }

/**
 * Sets how many threads one parallel call runs on, the calling thread included, for the whole process:
 * the worker pool's team limit, which samediff::Threads and oneDNN both draw from, and the OpenMP thread
 * count for libraries that run on OpenMP.
 */
void setOmpNumThreads(int threads) {
  omp_set_num_threads(threads);
  samediff::ThreadPool::getInstance().setTeamLimit(threads);
}

/**
 * Sets the number of threads used by OpenBLAS for BLAS operations.
 * This is separate from OMP threads and specifically controls OpenBLAS's internal threading.
 * Default should be 1 to prevent TLS corruption crashes in multi-threaded Java applications.
 */
void setOpenBlasThreads(int threads) {
  sd::BlasHelper::getInstance().setOpenblasThreads(threads);
  // Also update the Environment setting
  sd::Environment::getInstance().setOpenBlasThreads(sd::BlasHelper::getInstance().getOpenblasThreads());
}

/**
 * Gets the number of threads OpenBLAS is configured to use.
 */
int getOpenBlasThreads() {
  return sd::Environment::getInstance().getOpenBlasThreads();
}

/**
 * Check if BLAS call serialization is enabled.
 */
bool isSerializeBlasCalls() {
  return sd::Environment::getInstance().isSerializeBlasCalls();
}

/**
 * Enable or disable BLAS call serialization.
 */
void setSerializeBlasCalls(bool serialize) {
  sd::Environment::getInstance().setSerializeBlasCalls(serialize);
}

sd::Pointer createContext() { return 0L; }

sd::Pointer createStream() { return 0L; }

sd::Pointer createEvent() { return 0L; }
int getDeviceBlockThreshold(int deviceId) { return 0; }
int getDeviceMajor(int deviceId) { return 0; }
int getDeviceMinor(int deviceId) { return 0; }
int getDeviceSharedThreshold(int deviceId) {return 0; }
int getDeviceId(void* deviceId) { return 0; }

int registerEvent(sd::Pointer event, sd::Pointer stream) { return 0L; }

int setDevice(int deviceId) {
#ifdef SD_TPU
  auto& manager = sd::graph::PjrtClientManager::getInstance();
  return manager.setCurrentDevice(deviceId) ? 0 : -1;
#else
  (void)deviceId;
  return 0L;
#endif
}

void setAvailableDevices(int *devices, int size) {
  // no-op for CPU backend
}

sd::LongType getDeviceFreeMemory(int deviceId) {
#ifdef SD_TPU
  auto& manager = sd::graph::PjrtClientManager::getInstance();
  return manager.isExecutionTarget() ? manager.getDeviceFreeMemory(deviceId) : 0L;
#elif defined(__APPLE__) && defined(HAVE_MPS) && HAVE_MPS
  return deviceId == 0 ? static_cast<sd::LongType>(sd::memory::appleMetalFreeMemoryBytes()) : 0L;
#else
  (void)deviceId;
  return 0L;
#endif
}

sd::LongType getDeviceFreeMemoryDefault() {
#ifdef SD_TPU
  return getDeviceFreeMemory(
      sd::graph::PjrtClientManager::getInstance().getCurrentDevice());
#elif defined(__APPLE__) && defined(HAVE_MPS) && HAVE_MPS
  return getDeviceFreeMemory(0);
#else
  return 0L;
#endif
}

sd::LongType getDeviceTotalMemory(int deviceId) {
#ifdef SD_TPU
  auto& manager = sd::graph::PjrtClientManager::getInstance();
  return manager.isExecutionTarget() ? manager.getDeviceTotalMemory(deviceId) : 0L;
#elif defined(__APPLE__) && defined(HAVE_MPS) && HAVE_MPS
  return deviceId == 0 ? static_cast<sd::LongType>(sd::memory::appleMetalTotalMemoryBytes()) : 0L;
#else
  (void)deviceId;
  return 0L;
#endif
}

int memcpySync(sd::Pointer dst, sd::Pointer src, sd::LongType size, int flags, sd::Pointer reserved) { return 0L; }

int memcpyAsync(sd::Pointer dst, sd::Pointer src, sd::LongType size, int flags, sd::Pointer reserved) { return 0L; }

int memsetSync(sd::Pointer dst, int value, sd::LongType size, int flags, sd::Pointer reserved) { return 0L; }

int memsetAsync(sd::Pointer dst, int value, sd::LongType size, int flags, sd::Pointer reserved) { return 0L; }

int destroyEvent(sd::Pointer event) { return 0L; }

int streamSynchronize(sd::Pointer stream) { return 0L; }

int eventSynchronize(sd::Pointer event) { return 0L; }

int getAvailableDevices() {
#ifdef SD_TPU
  auto& manager = sd::graph::PjrtClientManager::getInstance();
  // The execution target's devices: a TPU platform's, or the CPU client the PJRT CPU oracle option
  // selected. Any other PJRT client is not a device this backend runs on.
  return manager.isExecutionTarget() ? manager.getDeviceCount() : 0;
#else
  // ROUND 6 PATCH D: the CPU backend HAS exactly one addressable device -
  // the host itself (AffinityManager::currentDeviceId() ==
  // INTERNAL_CPU_DEVICE_ID == 0, numberOfDevices() == 1). Returning 0 made
  // NativeOpsBufferOwner.deviceCount() report zero devices, so every
  // OpaqueNDArray creation targeting device 0 failed with "Invalid target
  // device 0 for owning backend with 0 devices" - which broke host-side
  // native execution bindings (captureNativeExecutionBinding) on CPU-only
  // machines. Report the host device so device 0 is valid.
  return 1;
#endif
}

bool isPeerAccessSupported(int srcDevice, int dstDevice) { return false; }

void enableDebugMode(bool reallyEnable) { sd::Environment::getInstance().setDebug(reallyEnable); }

void enableVerboseMode(bool reallyEnable) { sd::Environment::getInstance().setVerbose(reallyEnable); }

void setGridLimit(int gridSize) {
  // no-op
}

void prescanArrayRecursive(sd::Pointer *extras, int *dZ, int *dX, int numElements, int level) {
  THROW_EXCEPTION("prescanArrayRecursive Not implemented");
}



int memcpyConstantAsync(sd::LongType dst, sd::Pointer src, sd::LongType size, int flags, sd::Pointer reserved) {
  // no-op
  return 0L;
}

sd::Pointer getConstantSpace() {
  // no-op
  return 0L;
}
template <typename T>
void pullRowsGeneric(OpaqueNDArray vx, OpaqueNDArray vz, const sd::LongType n, OpaqueNDArray indexes,
                     sd::LongType dimension) {
  auto hX = vx->bufferAsT<T>();
  auto hZ = vz->bufferAsT<T>();

  auto hXShapeInfo = vx->shapeInfo();
  auto hZShapeInfo = vz->shapeInfo();

  auto tadPackX = sd::ConstantTadHelper::getInstance().tadForDimensions(hXShapeInfo, &dimension, 1);
  auto tadPackZ = sd::ConstantTadHelper::getInstance().tadForDimensions(hZShapeInfo, &dimension, 1);

  auto tadShapeInfo = tadPackX->primaryShapeInfo();
  auto tadOffsets = tadPackX->primaryOffsets();
  auto zTadShapeInfo = tadPackZ->primaryShapeInfo();
  auto zTadOffsets = tadPackZ->primaryOffsets();

  const auto tadLength = shape::length(tadShapeInfo);

  const sd::LongType elementsPerThread = n / TAD_THRESHOLD;
  int _threads = static_cast<int>(sd::math::sd_min<sd::LongType>(
      sd::math::sd_max<sd::LongType>(1, elementsPerThread), sd::Environment::getInstance().maxThreads()));

  sd::LongType tadRank = shape::rank(tadShapeInfo);
  sd::LongType *tadShape = shape::shapeOf(tadShapeInfo);
  sd::LongType *tadStride = shape::stride(tadShapeInfo);

  sd::LongType zTadRank = shape::rank(zTadShapeInfo);
  sd::LongType *zTadShape = shape::shapeOf(zTadShapeInfo);
  sd::LongType *zTadStride = shape::stride(zTadShapeInfo);

  // Gather-family index contract (shared with the legacy_pull_rows op and its
  // Vulkan lowering): each TAD id is clamped into [0, numberOfTads - 1];
  // negative ids are NOT wrapped. An empty source has no TAD to clamp to.
  const sd::LongType sourceTadCount = tadPackX->numberOfTads();
  if (n <= 0 || sourceTadCount <= 0) return;
  // INT64 ids (validated by pullRows); the index array may be any (offset/stepped) view:
  // bufferAsT() is already shifted, element offsets are stride-derived.
  const auto *pullIndexes = indexes->bufferAsT<sd::LongType>();
  const sd::LongType indexRank = indexes->rankOf();
  const sd::LongType *indexShape = shape::shapeOf(indexes->shapeInfo());
  const sd::LongType *indexStride = shape::stride(indexes->shapeInfo());

  auto func = PRAGMA_THREADS_FOR {
    sd::LongType indexCoords[SD_MAX_RANK];
    for (auto pull = start; pull < stop; pull++) {
      sd::LongType indexOffset;
      INDEX2COORDS(pull, indexRank, indexShape, indexCoords);
      COORDS2INDEX(indexRank, indexStride, indexCoords, indexOffset);
      sd::LongType sourceTad = pullIndexes[indexOffset];
      if (sourceTad < 0) sourceTad = 0;
      if (sourceTad >= sourceTadCount) sourceTad = sourceTadCount - 1;
      auto xTadOffsetForBlock = tadOffsets[sourceTad];
      auto zTadOffsetForBlock = zTadOffsets[pull];

      auto rX = hX + xTadOffsetForBlock;
      auto rZ = hZ + zTadOffsetForBlock;

      for (sd::LongType i = 0; i < tadLength; i++) {
        sd::LongType xCoords[SD_MAX_RANK];
        sd::LongType zCoords[SD_MAX_RANK];
        sd::LongType xOffset;
        sd::LongType zOffset;

        INDEX2COORDS(i, tadRank, tadShape, xCoords);
        COORDS2INDEX(tadRank, tadStride, xCoords, xOffset);
        INDEX2COORDS(i, zTadRank, zTadShape, zCoords);
        COORDS2INDEX(zTadRank, zTadStride, zCoords, zOffset);

        rZ[zOffset] = rX[xOffset];
      }
    }
  };

  samediff::Threads::parallel_tad(func, 0, n, 1, _threads);
}
void tryPointer(sd::Pointer extra, sd::Pointer p, int len) {
  try {
    auto buf = reinterpret_cast<int8_t *>(p);
    int cnt = 0;
    for (int i = 0; i < len; i++) cnt += buf[cnt];
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void pullRows(sd::Pointer *extraPointers,
              OpaqueNDArray x,
              OpaqueNDArray z,
              sd::LongType n,
              OpaqueNDArray indexes,
              sd::LongType dimension) {
  // Same operand contract as the CUDA and Vulkan pullRows: n INT64 pull ids (the generic
  // reads them as sd::LongType), each clamped into [0, numberOfTads - 1].
  try {
    if (x == nullptr || z == nullptr || indexes == nullptr) {
      THROW_EXCEPTION("pullRows requires non-null arrays");
    }
    if (n < 0 || indexes->lengthOf() < n) {
      THROW_EXCEPTION("pullRows index count is outside the index tensor length");
    }
    if (n == 0) return;
    if (indexes->dataType() != sd::DataType::INT64) {
      THROW_EXCEPTION("pullRows indexes must use INT64 storage");
    }
    auto xType = sd::ArrayOptions::dataType(x->shapeInfo());

    BUILD_SINGLE_SELECTOR(xType, pullRowsGeneric, (x, z, n, indexes, dimension), SD_COMMON_TYPES);
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}
template <typename T>
void tearGeneric(void *vx, sd::LongType const *hXShapeInfo, sd::Pointer *targets, sd::LongType const *hZShapeInfo,
                 sd::LongType const *tadShapeInfo, sd::LongType const *tadOffsets) {
  auto hX = reinterpret_cast<T *>(vx);

  const auto tadLength = shape::length(tadShapeInfo);
  auto numTads = shape::length(hXShapeInfo) / tadLength;

  sd::LongType tadRank = shape::rank(tadShapeInfo);
  sd::LongType *tadShape = shape::shapeOf(tadShapeInfo);
  sd::LongType *tadStride = shape::stride(tadShapeInfo);

  sd::LongType zTadRank = shape::rank(hZShapeInfo);
  sd::LongType *zTadShape = shape::shapeOf(hZShapeInfo);
  sd::LongType *zTadStride = shape::stride(hZShapeInfo);


  auto func = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop; i++) {
      auto hZ = reinterpret_cast<T *>(targets[i]);
      auto s = hX + tadOffsets[i];

      for (sd::LongType j = 0; j < tadLength; j++) {
        sd::LongType xCoords[SD_MAX_RANK];
        sd::LongType zCoords[SD_MAX_RANK];
        sd::LongType xOffset;
        sd::LongType zOffset;

        INDEX2COORDS(j, tadRank, tadShape, xCoords);
        COORDS2INDEX(tadRank, zTadStride, xCoords, xOffset);
        INDEX2COORDS(j, zTadRank, zTadStride, zCoords);
        COORDS2INDEX(zTadRank, zTadStride, zCoords, zOffset);

        hZ[zOffset] = s[xOffset];
      }
    }
  };

  samediff::Threads::parallel_tad(func, 0, numTads);
}

void tear(sd::Pointer *extraPointers, OpaqueDataBuffer *dbX, sd::LongType const *hXShapeInfo,
          sd::LongType const *dXShapeInfo, sd::Pointer *targets, sd::LongType const *hZShapeInfo,
          sd::LongType const *tadShapeInfo, sd::LongType const *tadOffsets) {
  try {
    auto xType = sd::ArrayOptions::dataType(hXShapeInfo);

    BUILD_SINGLE_SELECTOR(xType, tearGeneric,
                          (dbX != nullptr ? dbX->primary() : nullptr, hXShapeInfo, targets, hZShapeInfo, tadShapeInfo, tadOffsets),
                          SD_COMMON_TYPES);
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}



void enableP2P(bool enable) {
  // no-op
}



bool isP2PAvailable() {
  // always TRUE for cpu backend
  return true;
}

void checkP2P() {
  // no-op
}


// Offset of element `element` of slot `slot`: with null TAD offsets the slot is one element of the
// rank-1 array described by slotShapeInfo, otherwise slotShapeInfo is the TAD shape info. Same mapping
// as the CUDA shuffleSlotOffset, so views (any strides/offsets) are addressed logically.
static SD_INLINE sd::LongType shuffleSlotOffset(const sd::LongType *slotShapeInfo, const sd::LongType *tadOffsets,
                                                sd::LongType slot, sd::LongType element) {
  const auto rank = shape::rank(slotShapeInfo);
  const auto *slotShape = shape::shapeOf(slotShapeInfo);
  const auto *slotStride = shape::stride(slotShapeInfo);
  sd::LongType coords[SD_MAX_RANK];
  sd::LongType offset;
  if (tadOffsets == nullptr) {
    INDEX2COORDS(slot, rank, slotShape, coords);
    COORDS2INDEX(rank, slotStride, coords, offset);
    return offset;
  }
  INDEX2COORDS(element, rank, slotShape, coords);
  COORDS2INDEX(rank, slotStride, coords, offset);
  return tadOffsets[slot] + offset;
}

// Executes one array's composed shuffle plan (helpers/ShuffleSlotPlan.h): moves = [sources...,
// destinations...] over the slot id space (x slots first, then z slots when x and z are distinct).
// Pack copies every displaced slot into scratch, unpack writes each one to its destination. Both passes
// are order-free, so they run in parallel over all moveCount * slotLength elements.
template <typename T>
void shuffleGeneric(sd::NDArray *x, sd::NDArray *z, const sd::LongType *xSlotShapeInfo, const sd::LongType *xTadOffsets,
                    const sd::LongType *zSlotShapeInfo, const sd::LongType *zTadOffsets, sd::LongType xSlots,
                    const sd::LongType *moves, sd::LongType moveCount, sd::LongType slotLength) {
  if (moveCount <= 0 || slotLength <= 0) return;
  T *xData = x->bufferAsT<T>();
  T *zData = z->bufferAsT<T>();
  const sd::LongType *sourceSlots = moves;
  const sd::LongType *destinationSlots = moves + moveCount;
  const sd::LongType total = moveCount * slotLength;
  // unique_ptr<T[]> rather than std::vector<T>: vector<bool> packs bits and cannot take concurrent writes.
  std::unique_ptr<T[]> scratch(new T[static_cast<size_t>(total)]);
  T *staged = scratch.get();

  auto pack = PRAGMA_THREADS_FOR {
    for (auto linear = start; linear < stop; linear++) {
      const sd::LongType move = linear / slotLength;
      const sd::LongType element = linear - move * slotLength;
      const sd::LongType slot = sourceSlots[move];
      staged[linear] = slot < xSlots ? xData[shuffleSlotOffset(xSlotShapeInfo, xTadOffsets, slot, element)]
                                     : zData[shuffleSlotOffset(zSlotShapeInfo, zTadOffsets, slot - xSlots, element)];
    }
  };
  samediff::Threads::parallel_for(pack, 0, total);

  auto unpack = PRAGMA_THREADS_FOR {
    for (auto linear = start; linear < stop; linear++) {
      const sd::LongType move = linear / slotLength;
      const sd::LongType element = linear - move * slotLength;
      const sd::LongType slot = destinationSlots[move];
      if (slot < xSlots)
        xData[shuffleSlotOffset(xSlotShapeInfo, xTadOffsets, slot, element)] = staged[linear];
      else
        zData[shuffleSlotOffset(zSlotShapeInfo, zTadOffsets, slot - xSlots, element)] = staged[linear];
    }
  };
  samediff::Threads::parallel_for(unpack, 0, total);
}

// Validates and plans every array with the shared helper before touching any payload, so a rejected map
// (same messages as the CUDA and Vulkan backends) leaves all arrays unchanged. Overlapping or chained maps
// are composed into exact ordered-swap results. Returns false with the error context set on a violation,
// so builds without exceptions do not go on to move data.
static bool runShuffle(OpaqueNDArrayArr x, OpaqueNDArrayArr z, int N, OpaqueNDArray dimension,
                       OpaqueNDArray shuffleMap) {
  auto fail = [](const std::string &message) {
    THROW_EXCEPTION(message.c_str());
    return false;
  };
  if (x == nullptr || z == nullptr || dimension == nullptr || shuffleMap == nullptr)
    return fail("shuffle requires non-null arrays");

  std::string error;
  std::vector<int> map;
  if (!sd::shuffle_plan::readShuffleMap(shuffleMap, map, error)) return fail(error);

  auto dimensionData = reinterpret_cast<sd::LongType *>(dimension->buffer());
  auto dimensionLength = shape::length(dimension->shapeInfo());

  std::vector<sd::shuffle_plan::ShuffleSlotLayout> layouts(static_cast<size_t>(N));
  std::vector<std::vector<sd::LongType>> moves(static_cast<size_t>(N));
  for (int f = 0; f < N; f++) {
    auto &layout = layouts[static_cast<size_t>(f)];
    if (!sd::shuffle_plan::resolveShuffleSlotLayout(x[f], z[f], dimensionData, dimensionLength, layout, error))
      return fail(error);
    if (x[f]->lengthOf() == 0) continue;
    const bool inPlace =
        sd::shuffle_plan::shuffleIsInPlace(x[f]->buffer(), x[f]->shapeInfo(), z[f]->buffer(), z[f]->shapeInfo());
    if (!sd::shuffle_plan::composeShuffleMoves(map, layout.slots, inPlace, moves[static_cast<size_t>(f)], error))
      return fail(error);
  }

  for (int f = 0; f < N; f++) {
    const auto &plan = moves[static_cast<size_t>(f)];
    const auto moveCount = static_cast<sd::LongType>(plan.size() / 2);
    if (moveCount == 0) continue;
    const auto &layout = layouts[static_cast<size_t>(f)];
    const sd::LongType *xSlotShapeInfo = x[f]->shapeInfo();
    const sd::LongType *zSlotShapeInfo = z[f]->shapeInfo();
    const sd::LongType *xTadOffsets = nullptr;
    const sd::LongType *zTadOffsets = nullptr;
    if (layout.xPack != nullptr) {
      xSlotShapeInfo = layout.xPack->primaryShapeInfo();
      zSlotShapeInfo = layout.zPack->primaryShapeInfo();
      xTadOffsets = layout.xPack->primaryOffsets();
      zTadOffsets = layout.zPack->primaryOffsets();
    }
    auto xType = x[f]->dataType();
    BUILD_SINGLE_SELECTOR(xType, shuffleGeneric,
                          (x[f], z[f], xSlotShapeInfo, xTadOffsets, zSlotShapeInfo, zTadOffsets, layout.slots,
                           plan.data(), moveCount, layout.slotLength),
                          SD_COMMON_TYPES);
  }
  return true;
}

void shuffle(sd::Pointer *extras,
             OpaqueNDArrayArr x,
             OpaqueNDArrayArr z,
             int N,
             OpaqueNDArray dimension,
             OpaqueNDArray shuffleMap) {
  if (N <= 0) return;
  try {
    runShuffle(x, z, N, dimension, shuffleMap);
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

bool isExperimentalEnabled() { return sd::Environment::getInstance().isExperimentalBuild(); }

void setOmpMinThreads(int threads) {
  sd::Environment::getInstance().setMaxThreads(threads);
}

int getDevice() {
#ifdef SD_TPU
  return sd::graph::PjrtClientManager::getInstance().getCurrentDevice();
#else
  return 0;
#endif
}



char *name;
bool nameSet = false;

const char *getDeviceName(int deviceId) {
#ifdef SD_TPU
  static thread_local std::string tpuDeviceName;
  auto& manager = sd::graph::PjrtClientManager::getInstance();
  if (!manager.isExecutionTarget() || deviceId < 0 ||
      deviceId >= manager.getDeviceCount()) {
    tpuDeviceName = "TPU unavailable";
  } else {
    tpuDeviceName = manager.getDeviceName(deviceId);
  }
  return tpuDeviceName.c_str();
#else
  try {
    if (!nameSet) {
      name = reinterpret_cast<char *>(malloc(256 * sizeof(char)));

      CHECK_ALLOC(name, "Failed to allocate new string buffer", 256);

      std::memset(name, 0, 256 * sizeof(char));
      nameSet = true;

#ifdef CPU_FEATURES
      cpu_features::FillX86BrandString(name);
      if (name[0] == '\0') {
        sprintf(name, "x86-compatible CPU");
      }
#else
      sprintf(name, "x86-compatible CPU");
#endif
    }
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }

  return name;
#endif
}

const char *vulkanSpirvDiskCacheAbi() {
  // No Vulkan SPIR-V disk cache on this backend (graph/vulkan/
  // VulkanSpirvDiskCache.h is Vulkan-only); every backend must implement this
  // NativeOps.h accessor, so a non-Vulkan build reports "not applicable"
  // rather than linking undefined.
  return "";
}




sd::Pointer initRandom(sd::Pointer *extraPointers, long seed, long bufferSize, sd::Pointer ptrToBuffer) {
  try {
    auto generator = new sd::graph::RandomGenerator(seed, seed);

    return (sd::Pointer)generator;
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
    THROW_EXCEPTION(e.what());
  }
}

void refreshBuffer(sd::Pointer *extraPointers, long seed, sd::Pointer ptrRandom) {
  auto generator = reinterpret_cast<sd::graph::RandomGenerator *>(ptrRandom);

  generator->setStates(seed);
}

void reSeedBuffer(sd::Pointer *extraPointers, long seed, sd::Pointer ptrRandom) {
  auto generator = reinterpret_cast<sd::graph::RandomGenerator *>(ptrRandom);

  generator->setStates(seed);
}

void destroyRandom(sd::Pointer ptrBuffer) {
  auto buffer = reinterpret_cast<sd::graph::RandomGenerator *>(ptrBuffer);
  delete buffer;
}

/**
 * Return the length of a shape buffer
 * based on the pointer
 * @param buffer  the buffer sd::Pointer to check
 * @return
 */
int lengthForShapeBufferPointer(sd::Pointer buffer) {
  auto shapeBuffer = reinterpret_cast<sd::LongType *>(buffer);
  return shape::shapeInfoLength(shape::rank(shapeBuffer));
}

/**
 * The sd::Pointer to get the address for
 *
 * @param address the address to get the pointer
 * @return the sd::Pointer for the given address
 */

sd::Pointer pointerForAddress(sd::LongType address) { return reinterpret_cast<sd::Pointer>(address); }

void sort(sd::Pointer *extraPointers, OpaqueNDArray x, bool descending) {
  try {
    NativeOpExecutioner::execSort(x, descending);
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void sortTad(sd::Pointer *extraPointers, OpaqueNDArray  x,
             sd::LongType *dimension, sd::LongType dimensionLength,
             sd::LongType *tadShapeInfo,  sd::LongType *tadOffsets, bool descending) {
    // an empty array has no TADs to sort (and its TAD length divides its length by zero)
    if (x->lengthOf() == 0) return;
    NativeOpExecutioner::execSort(x, dimension, dimensionLength, descending);

}



namespace {
// The one eager execution of `op` on `context`: execCustomOp2 runs a registered op through it and
// execLegacyOp a legacy family's wrapper (ADR-0203 §7), so both share the admission, the lifecycle
// tagging and the cache cleanup.
sd::Status executeEagerOnContext(sd::ops::DeclarableOp *op, OpaqueContext *context) {
    const bool trackNd = sd::array::NDArrayLifecycleTracker::getInstance().isEnabled();
    const bool trackDb = sd::array::DataBufferLifecycleTracker::getInstance().isEnabled();
    const bool trackCtx = sd::graph::OpContextLifecycleTracker::getInstance().isEnabled();
    if (op->getOpName() != nullptr) {
        const std::string& opName = *op->getOpName();

        // Tag active lifecycle trackers with the op name without TLS string churn when disabled
        if (trackNd) sd::array::NDArrayLifecycleTracker::setCurrentOpContext(opName);
        if (trackDb) sd::array::DataBufferLifecycleTracker::setCurrentOpContext(opName);
        if (trackCtx) {
            sd::graph::OpContextLifecycleTracker::setCurrentOpContext(opName);
            sd::graph::OpContextLifecycleTracker::getInstance().updateContextOpName(context, opName);
        }

#if defined(SD_GCC_FUNCTRACE)
        // Also set for OpExecutionLogger when functrace is enabled
        sd::ops::OpExecutionLogger::setCurrentOpName(opName);
#endif
    }

    // The eager override call's caller-owned input admission (legacy/impl/EagerCallAdmission.h).
    auto result = sd::ops::admitEagerOverrideCall(*op, *context);
    if (result == sd::Status::OK) result = op->execute(context);

    // Clear op context after execution
    if (trackNd) sd::array::NDArrayLifecycleTracker::clearCurrentOpContext();
    if (trackDb) sd::array::DataBufferLifecycleTracker::clearCurrentOpContext();
    if (trackCtx) sd::graph::OpContextLifecycleTracker::clearCurrentOpContext();

#if defined(SD_GCC_FUNCTRACE)
    sd::ops::OpExecutionLogger::clearCurrentOpName();
#endif

    checkAndCleanupCaches();

    return result;
}
}  // namespace

sd::Status execCustomOp2(sd::Pointer *extraPointers, sd::LongType hash, OpaqueContext *context) {
    auto op = sd::ops::OpRegistrator::getInstance().getOperation(hash);
    return executeEagerOnContext(op, context);
}

sd::Status execLegacyOp(sd::Pointer *extraPointers, int legacyOpType, int opNum, OpaqueContext *context,
                        OpaqueRandomGenerator *rng) {
    if (context == nullptr) THROW_EXCEPTION("execLegacyOp: the operation context is null");
    auto op = sd::ops::legacyOpForExecution(legacyOpType, opNum);
    sd::ops::prepareLegacyExecution(legacyOpType, opNum, *op, *context, rng);
    return executeEagerOnContext(op, context);
}



void setShapeBuffer(sd::LongType *inputShapeData,sd::DataType dt,sd::LongType *bufferToSet,char order,int elementWiseStride,bool isEmpty,bool isView) {
  if(inputShapeData == nullptr)
    THROW_EXCEPTION("setShapeBuffer: inputShapeData is null");

  if(bufferToSet == nullptr)
    THROW_EXCEPTION("setShapeBuffer: bufferToSet is null");
  sd::LongType  rank = inputShapeData[0];
  if(rank > SD_MAX_RANK || rank < 0)
    THROW_EXCEPTION("Invalid rank for shape buffer.");
  std::vector<sd::LongType> shape;
  std::vector<sd::LongType> strides;
  //shape, stride, data type
  for(sd::LongType i = 1; i < rank * 2 + 1; i++) {
    if(i <= rank) {
      shape.push_back(inputShapeData[i]);
    } else if(shape.size() == static_cast<size_t>(rank)) {
      strides.push_back(inputShapeData[i]);
    }
  }

  bufferToSet[0] = rank;

  shape::setOrder(bufferToSet,order);

  auto len = shape::shapeInfoLength(rank);

  auto origShape = shape::shapeOf(inputShapeData);
  auto origStride = shape::stride(inputShapeData);
  shape::setShape(bufferToSet,origShape);
  shape::setStride(bufferToSet,origStride);

  sd::ArrayOptions::setDataType(bufferToSet,dt);
  if(isView) {
    sd::ArrayOptions::toggleIsView(bufferToSet);
  }
  if(!sd::ArrayOptions::isEmpty(inputShapeData) && isEmpty) {
    sd::ArrayOptions::toggleIsEmpty(bufferToSet);
  }


  if(rank == 0) {
    //detect when the shape buffer values are unset.
    auto len2 = shape::shapeInfoLength(rank);
    //min number of values in a shape info buffer
    bool allZero = true;
    for(int i = 0; i < len2; i++) {
      if(bufferToSet[i] != 0) {
        allZero = false;
        break;
      }
    }

    if(allZero) {
      THROW_EXCEPTION("Found shape buffer with all zero values. Values likely unset.");
    }
  }
}



////////////////////////////////////////////////////////////////////////


void setGraphContextCudaContext(sd::graph::Context *ptr, void *stream, void *reductionPointer,
                                void *allocationPointer) {}


void saveNpy(std::string fname, const OpaqueDataBuffer *data, const unsigned int *shape, const unsigned int ndims,
             std::string mode) {
  auto dtype = data->getDataBuffer()->getDataType();
  BUILD_SINGLE_SELECTOR(dtype,cnpy::npy_save,(fname,data->getDataBuffer()->primary(),shape,ndims,mode),SD_COMMON_TYPES);
}


namespace {
// The paired sorts read the second array at the positions of the first: they need equal lengths, and a pair without
// elements has nothing to order (its buffers are null).
bool pairedSortHasWork(OpaqueNDArray x, OpaqueNDArray y, const char *operation) {
  if (x->isEmpty() || y->isEmpty()) return false;
  if (x->lengthOf() != y->lengthOf()) {
    std::string message = std::string(operation) + ": keys and values must have the same size";
    THROW_EXCEPTION(message.c_str());
  }
  return true;
}
}  // namespace

void sortByKey(sd::Pointer *extraPointers, OpaqueNDArray x, OpaqueNDArray y,bool descending) {
  try {
    if (!pairedSortHasWork(x, y, "sortByKey")) return;
    auto xType = x->dataType();
    auto yType = y->dataType();
    BUILD_DOUBLE_SELECTOR(xType, yType, sd::DoubleMethods, ::sortByKey(x, y, descending),
                          SD_COMMON_TYPES, SD_COMMON_TYPES);
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void sortByValue(sd::Pointer *extraPointers, OpaqueNDArray x,OpaqueNDArray y, bool descending) {
  try {
    if (!pairedSortHasWork(x, y, "sortByValue")) return;
    auto xType = x->dataType();
    auto yType = y->dataType();
    BUILD_DOUBLE_SELECTOR(xType, yType, sd::DoubleMethods, ::sortByValue(x, y, descending),
                          SD_COMMON_TYPES, SD_COMMON_TYPES);
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void sortTadByKey(sd::Pointer *extraPointers, OpaqueNDArray x, OpaqueNDArray y,
                  OpaqueNDArray dimension, bool descending) {
  try {
    if (!pairedSortHasWork(x, y, "sortTadByKey")) return;
    auto xType = x->dataType();
    auto yType = y->dataType();
    auto dimensionLength = dimension->lengthOf();
    BUILD_DOUBLE_SELECTOR(xType, yType, sd::DoubleMethods, ::sortTadByKey(x, y, dimension, descending), SD_COMMON_TYPES,
                          SD_COMMON_TYPES);
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}
void sortTadByValue(sd::Pointer *extraPointers, OpaqueNDArray x,
                    OpaqueNDArray y,OpaqueNDArray dimension, bool descending) {
  try {
    if (!pairedSortHasWork(x, y, "sortTadByValue")) return;
    auto xType = x->dataType();
    auto yType = y->dataType();
    auto dimensionLength = dimension->lengthOf();
    BUILD_DOUBLE_SELECTOR(xType, yType, sd::DoubleMethods, ::sortTadByValue(x, y, dimension, descending), SD_COMMON_TYPES,
                          SD_COMMON_TYPES);
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}





int binaryLevel() {
#ifdef CPU_FEATURES

  #if defined(F_X64)
  return 1;
#elif defined(F_AVX2)
  return 2;
#elif defined(F_AVX512)
  return 3;
#else
  return 0;
#endif

#else
  return 0;
#endif
}

int optimalLevel() {
#ifdef CPU_FEATURES
  auto features = cpu_features::GetX86Info().features;

  if (features.avx && features.avx2 && features.avx512f && features.avx512vl && features.avx512bw &&
      features.avx512dq && features.avx512cd)
    return 3;
  else if (features.avx && features.avx2)
    return 2;
  else
    return 1;

#else
  return 0;
#endif
}

bool isMinimalRequirementsMet() {
#ifdef CPU_FEATURES
  auto features = cpu_features::GetX86Info().features;

#if defined(F_X64)
  return true;
#elif defined(F_AVX2)
  return features.avx && features.avx2;
#elif defined(F_AVX512)
  // we're optimizing for skylake-avx512 features, so we'll check those out
  return features.avx && features.avx2 && features.avx512f && features.avx512vl && features.avx512bw &&
         features.avx512dq && features.avx512cd;
#else
  return true;
#endif

#else
  return true;
#endif
}

bool isOptimalRequirementsMet() {
#ifdef CPU_FEATURES
  auto b = ::binaryLevel();
  auto o = ::optimalLevel();

  if (b == o)
    return true;
  else
    return false;
#else
  return true;
#endif
}


template <typename T>
void _printHostBuffer(OpaqueDataBuffer *buffer, sd::LongType offset) {
  auto xType = buffer->dataBuffer()->getDataType();
  sd::LongType len = buffer->dataBuffer()->getNumElements();
  auto buff = buffer->dataBuffer()->template primaryAsT<T>();
  sd_printf("Data type %s: ", sd::DataTypeUtils::asString(xType).c_str());
  sd_printf("Host buffer: ",0);
  for(int i = offset; i < len; i++) {
    sd_printf("%f ",(double) buff[i]);
  }

  sd_printf("\n",0);
}
void printDeviceBuffer(OpaqueDataBuffer *buffer)  {
  printDeviceBuffer(buffer, 0);
}
void printDeviceBuffer(OpaqueDataBuffer *buffer, sd::LongType offset) {
  if(buffer->special() != nullptr) {
    sd_printf("Device sd::Pointer address: %d\n", buffer->special());
  } else {
    sd_printf("Device sd::Pointer address: none\n",0);
  }

  if(buffer->primary() != nullptr) {
    sd_printf("Host sd::Pointer address: %d\n", buffer->primary());
  } else  {
    sd_printf("Host sd::Pointer address: none\n",0);
  }

  auto xType = buffer->dataBuffer()->getDataType();
  BUILD_SINGLE_SELECTOR(xType, _printHostBuffer,(buffer,offset),SD_COMMON_TYPES);


}




BUILD_SINGLE_TEMPLATE( void pullRowsGeneric,
                      (OpaqueNDArray, OpaqueNDArray, const sd::LongType, OpaqueNDArray, sd::LongType),
                      SD_COMMON_TYPES);



BUILD_SINGLE_TEMPLATE( void tearGeneric,
                      (void *, sd::LongType const *, sd::Pointer *, sd::LongType const *, sd::LongType const *,sd::LongType const *),
                      SD_COMMON_TYPES);

BUILD_SINGLE_TEMPLATE( void shuffleGeneric,
                      (sd::NDArray *, sd::NDArray *, const sd::LongType *, const sd::LongType *,
                       const sd::LongType *, const sd::LongType *, sd::LongType, const sd::LongType *,
                       sd::LongType, sd::LongType),
                      SD_COMMON_TYPES);

// ========================
// Workspace Management API Implementation (CPU)
// ========================

OpaqueWorkspace createNativeWorkspace(sd::LongType initialSize) {
    return new sd::memory::Workspace(initialSize, 0);
}

void destroyNativeWorkspace(OpaqueWorkspace workspace) {
    if (workspace != nullptr) {
        delete workspace;
    }
}

void workspaceScopeIn(OpaqueWorkspace workspace) {
    if (workspace != nullptr) {
        workspace->scopeIn();
    }
}

void workspaceScopeOut(OpaqueWorkspace workspace) {
    if (workspace != nullptr) {
        workspace->scopeOut();
    }
}

void attachWorkspaceToContext(OpaqueContext* ctx, OpaqueWorkspace workspace) {
    if (ctx != nullptr) {
        ctx->attachWorkspace(workspace);
    }
}

void detachWorkspaceFromContext(OpaqueContext* ctx) {
    if (ctx != nullptr) {
        ctx->forgetWorkspace();
    }
}

sd::LongType getWorkspaceCurrentOffset(OpaqueWorkspace workspace) {
    if (workspace == nullptr) return 0;
    return workspace->getCurrentOffset();
}

sd::LongType getWorkspaceAllocatedSize(OpaqueWorkspace workspace) {
    if (workspace == nullptr) return 0;
    return workspace->getAllocatedSize();
}

// Multi-Backend Workspace API (CPU)

OpaqueMultiBackendWorkspace createNativeMultiBackendWorkspace(
    sd::LongType initialSize, int primaryDeviceType, int primaryDeviceIndex) {
    return sd::memory::createMultiBackendWorkspace(initialSize, primaryDeviceType, primaryDeviceIndex);
}

OpaqueMultiBackendWorkspace createNativeMultiBackendWorkspaceWithConfig(
    sd::LongType initialSize, sd::LongType maxSize, bool crossDeviceMirroring,
    bool asyncTransfers, int primaryDeviceType, int primaryDeviceIndex, const char* id) {
    return sd::memory::createMultiBackendWorkspaceWithConfig(initialSize, maxSize, crossDeviceMirroring,
        asyncTransfers, primaryDeviceType, primaryDeviceIndex, id);
}

void destroyNativeMultiBackendWorkspace(OpaqueMultiBackendWorkspace handle) {
    sd::memory::destroyMultiBackendWorkspace(handle);
}

void* nativeMbwAllocateBytes(OpaqueMultiBackendWorkspace handle, sd::LongType numBytes) {
    return sd::memory::mbwAllocateBytes(handle, numBytes);
}

void nativeMbwScopeIn(OpaqueMultiBackendWorkspace handle) {
    sd::memory::mbwScopeIn(handle);
}

void nativeMbwScopeOut(OpaqueMultiBackendWorkspace handle) {
    sd::memory::mbwScopeOut(handle);
}

void nativeMbwTransferTo(OpaqueMultiBackendWorkspace handle,
    int srcDeviceType, int srcDeviceIndex, int dstDeviceType, int dstDeviceIndex) {
    sd::memory::mbwTransferTo(handle, srcDeviceType, srcDeviceIndex, dstDeviceType, dstDeviceIndex);
}

int nativeMbwGetCoherenceState(OpaqueMultiBackendWorkspace handle,
    int deviceType, int deviceIndex) {
    return sd::memory::mbwGetCoherenceState(handle, deviceType, deviceIndex);
}

void nativeMbwSetCoherenceState(OpaqueMultiBackendWorkspace handle,
    int deviceType, int deviceIndex, int state) {
    sd::memory::mbwSetCoherenceState(handle, deviceType, deviceIndex, state);
}

void nativeMbwSetCrossDeviceMirroring(OpaqueMultiBackendWorkspace handle, bool enabled) {
    sd::memory::mbwSetCrossDeviceMirroring(handle, enabled);
}

sd::LongType nativeMbwGetTotalAllocatedSize(OpaqueMultiBackendWorkspace handle) {
    return sd::memory::mbwGetTotalAllocatedSize(handle);
}

void* nativeMbwAllocateBytesOnDevice(OpaqueMultiBackendWorkspace handle,
    sd::LongType numBytes, int deviceType, int deviceIndex) {
    return sd::memory::mbwAllocateBytesOnDevice(handle, numBytes, deviceType, deviceIndex);
}

void nativeMbwSyncDevice(OpaqueMultiBackendWorkspace handle, int deviceType, int deviceIndex) {
    sd::memory::mbwSyncDevice(handle, deviceType, deviceIndex);
}

void nativeMbwSyncAllDevices(OpaqueMultiBackendWorkspace handle) {
    sd::memory::mbwSyncAllDevices(handle);
}

sd::LongType nativeMbwGetAllocatedSizeOnDevice(OpaqueMultiBackendWorkspace handle,
    int deviceType, int deviceIndex) {
    return sd::memory::mbwGetAllocatedSizeOnDevice(handle, deviceType, deviceIndex);
}

sd::LongType nativeMbwGetCurrentOffset(OpaqueMultiBackendWorkspace handle) {
    return sd::memory::mbwGetCurrentOffset(handle);
}

sd::LongType nativeMbwGetCurrentOffsetOnDevice(OpaqueMultiBackendWorkspace handle,
    int deviceType, int deviceIndex) {
    return sd::memory::mbwGetCurrentOffsetOnDevice(handle, deviceType, deviceIndex);
}

void nativeMbwReleaseOnDevice(OpaqueMultiBackendWorkspace handle, int deviceType, int deviceIndex) {
    sd::memory::mbwReleaseOnDevice(handle, deviceType, deviceIndex);
}

int nativeMbwGetActiveDeviceCount(OpaqueMultiBackendWorkspace handle) {
    return sd::memory::mbwGetActiveDeviceCount(handle);
}

bool nativeMbwHasDeviceAllocation(OpaqueMultiBackendWorkspace handle, int deviceType, int deviceIndex) {
    return sd::memory::mbwHasDeviceAllocation(handle, deviceType, deviceIndex);
}

void nativeMbwEnsureValidOn(OpaqueMultiBackendWorkspace handle, int deviceType, int deviceIndex) {
    sd::memory::mbwEnsureValidOn(handle, deviceType, deviceIndex);
}

void nativeMbwEnsureWorkspaceOnDevice(OpaqueMultiBackendWorkspace handle, int deviceType, int deviceIndex,
                                      sd::LongType minSize) {
    sd::memory::mbwEnsureWorkspaceOnDevice(handle, deviceType, deviceIndex, minSize);
}

void nativeMbwMarkModified(OpaqueMultiBackendWorkspace handle, int deviceType, int deviceIndex) {
    sd::memory::mbwMarkModified(handle, deviceType, deviceIndex);
}

void nativeMbwInvalidateDevice(OpaqueMultiBackendWorkspace handle, int deviceType, int deviceIndex) {
    sd::memory::mbwInvalidateDevice(handle, deviceType, deviceIndex);
}

void nativeMbwInvalidateAllExcept(OpaqueMultiBackendWorkspace handle, int deviceType, int deviceIndex) {
    sd::memory::mbwInvalidateAllExcept(handle, deviceType, deviceIndex);
}

void nativeMbwSetFailNextTransfer(OpaqueMultiBackendWorkspace handle, bool fail) {
    sd::memory::mbwSetFailNextTransfer(handle, fail);
}

// Dynamic Shape Plan configuration methods (CPU implementations)
// These delegate to NativeDynamicShapePlan which exists on both CPU and GPU

void setPlanOutputSlotMaxSizes(sd::Pointer planHandle, sd::LongType numSlots,
                                 const int* slotIndices, const sd::LongType* maxSizes) {
    if (planHandle == nullptr || numSlots <= 0 || slotIndices == nullptr || maxSizes == nullptr) return;
    auto* plan = reinterpret_cast<sd::graph::NativeDynamicShapePlan*>(planHandle);
    plan->setOutputSlotMaxSizes(slotIndices, maxSizes, static_cast<int>(numSlots));
}

void configurePlanKvScatter(sd::Pointer planHandle,
                             const int* presentSlotIndices,
                             const sd::Pointer* staticKvBufferPtrs,
                             sd::LongType numPairs,
                             int dtypeInt,
                             sd::LongType heads,
                             sd::LongType srcSeqLen,
                             sd::LongType dstSeqLen,
                             sd::LongType dim,
                             sd::LongType* kvPositionPtr) {
    auto* error = sd::LaunchContext::defaultContext()->errorReference();
    error->setErrorCode(0);
    error->setErrorMessage("");
    try {
    if (planHandle == nullptr || presentSlotIndices == nullptr ||
        staticKvBufferPtrs == nullptr || numPairs <= 0 || numPairs > 2147483647LL || kvPositionPtr == nullptr) {
        THROW_EXCEPTION("configurePlanKvScatter: missing plan, KV buffers or position / invalid pair count");
    }

    std::vector<sd::NDArray*> staticBufs(numPairs);
    for (sd::LongType i = 0; i < numPairs; i++) {
        staticBufs[i] = reinterpret_cast<sd::NDArray*>(staticKvBufferPtrs[i]);
    }

    auto dtype = static_cast<sd::DataType>(dtypeInt);
    auto* plan = reinterpret_cast<sd::graph::NativeDynamicShapePlan*>(planHandle);
    plan->configureKvScatter(presentSlotIndices, staticBufs.data(),
                              static_cast<int>(numPairs),
                              dtype, heads, srcSeqLen, dstSeqLen, dim,
                              kvPositionPtr);
    } catch (const std::exception& failure) {
        error->setErrorCode(1);
        error->setErrorMessage(failure.what());
    }
}

void resetPlanKvCachePosition(sd::Pointer planHandle, sd::LongType position) {
    auto* error = sd::LaunchContext::defaultContext()->errorReference();
    error->setErrorCode(0);
    error->setErrorMessage("");
    try {
        if (planHandle == nullptr) THROW_EXCEPTION("resetPlanKvCachePosition: missing plan");
        reinterpret_cast<sd::graph::NativeDynamicShapePlan*>(planHandle)->resetKvCachePosition(position);
    } catch (const std::exception& failure) {
        error->setErrorCode(1);
        error->setErrorMessage(failure.what());
    }
}

sd::LongType getPlanKvCachePosition(sd::Pointer planHandle) {
    auto* error = sd::LaunchContext::defaultContext()->errorReference();
    error->setErrorCode(0);
    error->setErrorMessage("");
    try {
        if (planHandle == nullptr) THROW_EXCEPTION("getPlanKvCachePosition: missing plan");
        return reinterpret_cast<sd::graph::NativeDynamicShapePlan*>(planHandle)->getKvCachePosition();
    } catch (const std::exception& failure) {
        error->setErrorCode(1);
        error->setErrorMessage(failure.what());
        return -1LL;
    }
}

// Constant Cache Statistics API (CPU)
SD_LIB_EXPORT sd::LongType getConstantCacheBytes(int deviceId) {
    return sd::ConstantHelper::getInstance().getCachedAmount(deviceId);
}

SD_LIB_EXPORT sd::LongType getTadCacheEntries() {
    return sd::ConstantTadHelper::getInstance().getCachedEntries();
}

SD_LIB_EXPORT sd::LongType getTadCacheBytes() {
    return sd::ConstantTadHelper::getInstance().getCachedBytes();
}

SD_LIB_EXPORT void clearConstantCache() {
    // ConstantHelper doesn't have a purge method - constants are cached for lifetime
    // This is a no-op for now
}

SD_LIB_EXPORT void clearTadCache() {
    sd::ConstantTadHelper::getInstance().clearCache();
}
