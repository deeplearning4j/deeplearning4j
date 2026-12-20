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
// @author raver119@gmail.com
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <array/DataBuffer.h>
#include <array/DataBufferLifecycleTracker.h>
#include <array/DataTypeUtils.h>
#include <execution/Threads.h>
#include <memory/MemoryCounter.h>
#include <system/CanaryConstants.h>
#include <system/Environment.h>
#include <system/env_functions.h>
#include <system/type_boilerplate.h>
#include <types/types.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif

namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail

#if defined(__linux__)
int8_t* cpuAllocateZeroedLargePrimaryBuffer(size_t dataBytes, size_t paddingBytes);
bool cpuReleaseLargePrimaryBufferIfMapped(void* ptr);
#endif

namespace {
int8_t* allocateCanaryPaddedHostBufferCpuFast_(size_t dataBytes, size_t paddingBytes) {
#if defined(__linux__)
  if (dataBytes >= 262144u) {
    if (int8_t* mapped = sd::cpuAllocateZeroedLargePrimaryBuffer(dataBytes, paddingBytes)) {
      return mapped;
    }
  }
#elif defined(SD_ALIGNED_ALLOC)
  if (dataBytes >= 262144u) {
    const size_t requestedBytes = dataBytes + paddingBytes;
    const size_t allocBytes = requestedBytes + SD_ALLOC_PADDING;
    const size_t alignedBytes =
        (allocBytes + SD_DESIRED_ALIGNMENT - 1) & (-static_cast<size_t>(SD_DESIRED_ALIGNMENT));
    auto* buffer = static_cast<int8_t*>(aligned_alloc(SD_DESIRED_ALIGNMENT, alignedBytes));
    if (buffer == nullptr) return nullptr;
    constexpr size_t kChunk = 65536u;
    const LongType numChunks = static_cast<LongType>((dataBytes + kChunk - 1) / kChunk);
    auto func = PRAGMA_THREADS_FOR {
      const size_t byteStart = static_cast<size_t>(start) * kChunk;
      const size_t byteStop = std::min<size_t>(dataBytes, static_cast<size_t>(stop) * kChunk);
      if (byteStop > byteStart) std::memset(buffer + byteStart, 0, byteStop - byteStart);
    };
    samediff::Threads::parallel_tad(func, 0, numChunks);
    CanaryConstants::fillHostCanary(buffer + dataBytes);
    return buffer;
  }
#endif
  return sd::allocateCanaryPaddedHostBuffer(dataBytes, paddingBytes);
}
}  // namespace

SD_LIB_EXPORT DataBufferThreadState& dataBufferThreadState() {
  static thread_local DataBufferThreadState state;
  return state;
}

void DataBuffer::replaceSpecialBuffer(void* newPtr, bool isOwner) {
  // No-op on CPU: there is no device (special) buffer to replace.
}

void DataBuffer::expand(const uint64_t size) {
  throwIfFrozen("expand");
  if (static_cast<LongType>(size) > _lenInBytes) {
    // allocatePrimary charges a non-workspace primary its _lenInBytes and deletePrimary discharges the
    // final _lenInBytes, so charge only the growth over an owned primary. A borrowed one was never charged.
    const LongType ownedBytes = _isOwnerPrimary && _primaryBuffer != nullptr ? _lenInBytes : 0;
    const LongType growth = _workspace == nullptr ? static_cast<LongType>(size) - ownedBytes : 0;
    auto& counter = memory::MemoryCounter::getInstance();
    if (growth > 0 && (!counter.validateSoftLimit(growth) ||
                       (sd::env_isCPU() ? !counter.validateDevice(_deviceId, growth)
                                        : !counter.validateGroup(memory::MemoryType::HOST, growth)))) {
      std::string msg = "DataBuffer::expand: growth of " + std::to_string(growth) +
                        " bytes exceeds HOST memory limits";
      THROW_EXCEPTION(msg.c_str());
    }

    // allocate new buffer
    int8_t* newBuffer = nullptr;
    size_t allocSize = size + (_workspace == nullptr ? static_cast<size_t>(HOST_ALLOC_PADDING) : 0);
    if (_workspace == nullptr) {
      // Zeroes the data and writes the canary prefix only (same region as allocatePrimary).
      newBuffer = allocateCanaryPaddedHostBufferCpuFast_(static_cast<size_t>(size),
                                                         static_cast<size_t>(HOST_ALLOC_PADDING));
      if (newBuffer == nullptr) {
        std::string msg = "DataBuffer::expand: host allocation of " + std::to_string(allocSize) + " bytes failed";
        THROW_EXCEPTION(msg.c_str());
      }
    } else {
      ALLOCATE(newBuffer, _workspace, allocSize, int8_t);
    }
#if defined(SD_GCC_FUNCTRACE)
    // Track the new allocation before swapping pointers
    sd::array::DataBufferLifecycleTracker::getInstance().recordAllocation(
        newBuffer, size, _dataType, sd::array::BufferType::PRIMARY, this, _workspace != nullptr);
#endif

    // copy data from existing buffer
    if (_primaryBuffer != nullptr && _lenInBytes > 0) {
      std::memcpy(newBuffer, _primaryBuffer, _lenInBytes);
    }

    if (_isOwnerPrimary) {
#if defined(SD_GCC_FUNCTRACE)
      // Record deallocation of the old primary buffer before releasing it
      sd::array::DataBufferLifecycleTracker::getInstance().recordDeallocation(
          _primaryBuffer, sd::array::BufferType::PRIMARY);
#endif
      bool releasedMapped = false;
#if defined(__linux__)
      if (_workspace == nullptr) {
        releasedMapped = sd::cpuReleaseLargePrimaryBufferIfMapped(_primaryBuffer);
      }
#endif
      if (!releasedMapped) {
        RELEASE(reinterpret_cast<int8_t*>(_primaryBuffer), _workspace);
      }
    }

    _primaryBuffer = newBuffer;
    _lenInBytes = size;
    _primaryAllocBytes = allocSize;
    _isOwnerPrimary = true;

    if (growth > 0) {
      if (sd::env_isCPU()) counter.countIn(_deviceId, growth);
      counter.countIn(memory::MemoryType::HOST, growth);
    }
  }
}

template <typename T>
void DataBuffer::printHostBufferContent(void* buffer, sd::LongType offset, sd::LongType length) {
  T* typedBuffer = reinterpret_cast<T*>(buffer);

  sd_printf("[ ", 0);
  for (sd::LongType i = offset; i < offset + length; i++) {
    // For numeric types, cast to double for consistent formatting
    if (std::is_arithmetic<T>::value) {
      sd_printf("%g ", (double)typedBuffer[i]);
    } else {
      // For non-numeric types, print as hex
      sd_printf("0x%x ", *reinterpret_cast<int*>(&typedBuffer[i]));
    }
  }
  sd_printf("]", 0);
}
BUILD_SINGLE_TEMPLATE(void DataBuffer::printHostBufferContent,(void* buffer, sd::LongType offset, sd::LongType length),SD_COMMON_TYPES);




// DataBuffer implementation for .cpp file
void DataBuffer::printBufferDebug(const char* msg, sd::LongType offset, sd::LongType limit) {
  if (msg) sd_printf("%s:\n", msg);

  // Print metadata
  sd_printf("DataBuffer: DataType=%s, Length=%lld elements, DeviceId=%d\n",
            DataTypeUtils::asString(_dataType).c_str(), (long long)getNumElements(), deviceId());

  // Print host buffer content
  if (_primaryBuffer != nullptr) {
    sd_printf("Host buffer (@%p): ", _primaryBuffer);

    sd::LongType len = getNumElements();
    sd::LongType printLen = limit < 0 ? len : std::min(len - offset, limit);

    // Print based on datatype
    BUILD_SINGLE_SELECTOR(_dataType, printHostBufferContent,
                          (_primaryBuffer, offset, printLen), SD_COMMON_TYPES);

    if (offset + printLen < len) sd_printf("... ", 0);
    sd_printf("\n", 0);
  } else {
    sd_printf("Host buffer: nullptr\n", 0);
  }

  // Print device info but not content (CPU version)
  if (_specialBuffer != nullptr) {
    sd_printf("Device buffer (@%p): [Not accessible from CPU]\n", _specialBuffer);
  } else {
    sd_printf("Device buffer: nullptr\n", 0);
  }

  // Sync state counters are only meaningful on CUDA builds (printed in cuda/DataBuffer.cu)
}

// Helper template to print host buffer content
template <typename T>
void printHostBufferContent(void* buffer, sd::LongType offset, sd::LongType length) {
  T* typedBuffer = reinterpret_cast<T*>(buffer);

  sd_printf("[ ", 0);
  for (sd::LongType i = offset; i < offset + length; i++) {
    // For numeric types, cast to double for consistent formatting
    if (std::is_arithmetic<T>::value) {
      sd_printf("%g ", (double)typedBuffer[i]);
    } else {
      // For non-numeric types, print as hex
      sd_printf("0x%x ", *reinterpret_cast<int*>(&typedBuffer[i]));
    }
  }
  sd_printf("]", 0);
}

void DataBuffer::printSpecialAllocationTraces() {
  //no op on purpose
}


////////////////////////////////////////////////////////////////////////
void DataBuffer::allocateBuffers(const bool allocBoth) {  // always allocate primary buffer only (cpu case)
  allocatePrimary();
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::copyBufferFrom(const DataBuffer& other,
                                size_t sizeToCopyinBytes,
                                const sd::LongType offsetThis,
                                const sd::LongType offsetOther) {
  if(other._dataType != _dataType) {
    THROW_EXCEPTION("DataBuffer::copyBufferFrom: data types of buffers are different");
  }
  // Offsets count elements; sizes and lengths count bytes.
  const auto sizeOfElement = static_cast<LongType>(DataTypeUtils::sizeOfElement(_dataType));
  const LongType thisOffsetBytes = offsetThis * sizeOfElement;
  const LongType otherOffsetBytes = offsetOther * sizeOfElement;
  if (offsetThis < 0 || offsetOther < 0 || thisOffsetBytes > static_cast<LongType>(getLenInBytes()) ||
      otherOffsetBytes > static_cast<LongType>(other.getLenInBytes())) {
    THROW_EXCEPTION("DataBuffer::copyBufferFrom: copy offset is out of bounds");
  }
  const LongType otherBytes = static_cast<LongType>(other.getLenInBytes()) - otherOffsetBytes;
  const LongType thisBytes = static_cast<LongType>(getLenInBytes()) - thisOffsetBytes;
  if (sizeToCopyinBytes == 0) {
    sizeToCopyinBytes = otherBytes < thisBytes ? otherBytes : thisBytes;
  }
  if (sizeToCopyinBytes == 0) return;
  if(static_cast<LongType>(sizeToCopyinBytes) > otherBytes) {
    std::string errorMessage;
    errorMessage = "DataBuffer::copyBufferFrom: size to copy is larger than source buffer ";
    errorMessage += std::to_string(sizeToCopyinBytes);
    errorMessage += " > ";
    errorMessage += std::to_string(otherBytes);
    THROW_EXCEPTION(errorMessage.c_str());
  }

  if(static_cast<LongType>(sizeToCopyinBytes) > thisBytes) {
    std::string errorMessage;
    errorMessage = "DataBuffer::copyBufferFrom: size to copy is larger than destination buffer ";
    errorMessage += std::to_string(sizeToCopyinBytes);
    errorMessage += " > ";
    errorMessage += std::to_string(thisBytes);
    THROW_EXCEPTION(errorMessage.c_str());
  }

  // CPU buffers keep their data in the primary buffer. A zero-length source may have none, and then
  // there is nothing to copy (getLenInBytes reports one element for it).
  if (other._primaryBuffer == nullptr) {
    if (other._lenInBytes == 0) return;
    THROW_EXCEPTION("DataBuffer::copyBufferFrom: the source has no primary buffer");
  }
  if (_primaryBuffer == nullptr) {
    THROW_EXCEPTION("DataBuffer::copyBufferFrom: destination has no primary buffer");
  }
  // The source may be this buffer, so the two ranges may overlap.
  auto* dstPtr = static_cast<int8_t*>(_primaryBuffer) + thisOffsetBytes;
  const auto* srcPtr = static_cast<const int8_t*>(other._primaryBuffer) + otherOffsetBytes;
  const uintptr_t dstAddr = reinterpret_cast<uintptr_t>(dstPtr);
  const uintptr_t srcAddr = reinterpret_cast<uintptr_t>(srcPtr);
  const bool nonOverlapping = (dstAddr + sizeToCopyinBytes <= srcAddr) || (srcAddr + sizeToCopyinBytes <= dstAddr);
  if (nonOverlapping && sizeToCopyinBytes >= 262144u) {
    constexpr size_t kChunk = 65536u;
    const sd::LongType numChunks = static_cast<sd::LongType>((sizeToCopyinBytes + kChunk - 1u) / kChunk);
    auto copyFunc = PRAGMA_THREADS_FOR {
      const size_t b0 = static_cast<size_t>(start) * kChunk;
      const size_t b1 = std::min<size_t>(sizeToCopyinBytes, static_cast<size_t>(stop) * kChunk);
      if (b1 > b0) std::memcpy(dstPtr + b0, srcPtr + b0, b1 - b0);
    };
    samediff::Threads::parallel_tad(copyFunc, 0, numChunks);
  } else {
    std::memmove(dstPtr, srcPtr, sizeToCopyinBytes);
  }
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::copyBufferFromHost(const void* hostBuffer, size_t sizeToCopyinBytes, const sd::LongType offsetThis,
                                    const sd::LongType offsetHostBuffer) {
  if (hostBuffer == nullptr) return;

  // Offsets count elements; sizes and lengths count bytes.
  const auto sizeOfElement = static_cast<LongType>(DataTypeUtils::sizeOfElement(_dataType));
  const LongType thisOffsetBytes = offsetThis * sizeOfElement;
  if (offsetThis < 0 || offsetHostBuffer < 0 || thisOffsetBytes > static_cast<LongType>(getLenInBytes())) {
    THROW_EXCEPTION("DataBuffer::copyBufferFromHost: copy offset is out of bounds");
  }
  const LongType thisBytes = static_cast<LongType>(getLenInBytes()) - thisOffsetBytes;
  if (sizeToCopyinBytes == 0) sizeToCopyinBytes = thisBytes;
  if (sizeToCopyinBytes == 0) return;
  if (static_cast<LongType>(sizeToCopyinBytes) > thisBytes) {
    THROW_EXCEPTION("DataBuffer::copyBufferFromHost: size to copy is larger than destination buffer");
  }

  if (_primaryBuffer == nullptr) allocatePrimary();
  std::memcpy(static_cast<int8_t*>(_primaryBuffer) + thisOffsetBytes,
              static_cast<const int8_t*>(hostBuffer) + offsetHostBuffer * sizeOfElement, sizeToCopyinBytes);
}

/////////////////////////

template <typename T>
void memcpyWithT(DataBuffer* dst, DataBuffer* src, sd::LongType startingOffset, sd::LongType dstOffset, sd::LongType n) {
  auto sizeOfElement = DataTypeUtils::sizeOfElement(src->getDataType());
  // Calculate copy size in bytes, accounting for offsets
  sd::LongType srcAvailable = src->getLenInBytes() - startingOffset * sizeOfElement;
  sd::LongType dstAvailable = dst->getLenInBytes() - dstOffset * sizeOfElement;
  sd::LongType copyBytes;
  if (n > 0) {
    copyBytes = n * sizeOfElement;
  } else {
    // When n=0, copy as much as fits (min of available src and dst)
    copyBytes = srcAvailable < dstAvailable ? srcAvailable : dstAvailable;
  }
  // Clamp to available space to prevent overruns
  if (copyBytes > srcAvailable) copyBytes = srcAvailable;
  if (copyBytes > dstAvailable) copyBytes = dstAvailable;
  if (copyBytes <= 0) return;

  auto* dstPtr = reinterpret_cast<int8_t*>(dst->primaryAtOffset<T>(dstOffset));
  const auto* srcPtr = reinterpret_cast<const int8_t*>(src->primaryAtOffset<T>(startingOffset));
  if (dstPtr == nullptr || srcPtr == nullptr) {
    THROW_EXCEPTION("DataBuffer::memcpy: missing primary copy storage");
  }
  const uintptr_t dstAddr = reinterpret_cast<uintptr_t>(dstPtr);
  const uintptr_t srcAddr = reinterpret_cast<uintptr_t>(srcPtr);
  const size_t nBytes = static_cast<size_t>(copyBytes);
  const bool nonOverlapping = (dstAddr + nBytes <= srcAddr) || (srcAddr + nBytes <= dstAddr);
  if (nonOverlapping && nBytes >= 262144u) {
    constexpr size_t kChunk = 65536u;
    const sd::LongType numChunks = static_cast<sd::LongType>((nBytes + kChunk - 1u) / kChunk);
    auto copyFunc = PRAGMA_THREADS_FOR {
      const size_t b0 = static_cast<size_t>(start) * kChunk;
      const size_t b1 = std::min<size_t>(nBytes, static_cast<size_t>(stop) * kChunk);
      if (b1 > b0) std::memcpy(dstPtr + b0, srcPtr + b0, b1 - b0);
    };
    samediff::Threads::parallel_tad(copyFunc, 0, numChunks);
  } else {
    std::memcpy(dstPtr, srcPtr, nBytes);
  }
  dst->readPrimary();
}

void DataBuffer::memcpy(DataBuffer* dst, DataBuffer* src,
                        sd::LongType startingOffset, sd::LongType dstOffset, sd::LongType n) {
  // FP8 storage is intentionally outside SD_COMMON_TYPES (and has no selective-rendering
  // flag), so dispatch both formats explicitly. memcpyWithT uses T only for element-offset
  // arithmetic, which is exact for any fixed-width type; string buffers (offset header plus
  // variable-length payload) stay unsupported.
  if (dst->_dataType == DataType::FLOAT8) {
    memcpyWithT<float8>(dst, src, startingOffset, dstOffset, n);
  } else if (dst->_dataType == DataType::FLOAT8_E5M2) {
    memcpyWithT<float8_e5m2>(dst, src, startingOffset, dstOffset, n);
  } else {
    BUILD_SINGLE_SELECTOR(dst->_dataType, memcpyWithT,(dst, src, startingOffset, dstOffset, n),
                          SD_COMMON_TYPES);
  }

  dst->readPrimary();
}




////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////
void DataBuffer::deleteSpecial() {
  // Always reset pointer and ownership flag for consistency with CUDA version
  // Even though CPU doesn't have a special buffer, this ensures clean state
  _specialBuffer = nullptr;
  _isOwnerSpecial = false;
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::freeGpuOnlyNoGuard() {
  // CPU: no GPU buffer to free. On CPU this is called during JVM shutdown
  // (via dbFreeBuffersOnly) to avoid free() crashing on corrupted heap metadata.
  // deletePrimary() now skips free() when canaries are corrupted, so it's safe
  // to call here. deleteSpecial() is a no-op on CPU.
  deleteSpecial();
  deletePrimary();
  closed = true;
}

void DataBuffer::freeGpuOnly() {
  throwIfFrozen("freeGpuOnly");
  freeGpuOnlyNoGuard();
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::freeGpuOnStreamNoGuard(void* stream) {
  // CPU: stream parameter is ignored, just delegates to the no-guard free.
  freeGpuOnlyNoGuard();
}

void DataBuffer::freeGpuOnStream(void* stream) {
  throwIfFrozen("freeGpuOnStream");
  freeGpuOnStreamNoGuard(stream);
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::syncToPrimary(const LaunchContext* context, const bool forceSync) {}

////////////////////////////////////////////////////////////////////////
void DataBuffer::setCountersToZero() {}

////////////////////////////////////////////////////////////////////////
void DataBuffer::copyCounters(const DataBuffer& other) {}

void DataBuffer::writePrimary() const {}
void DataBuffer::writeSpecial() const {}
void DataBuffer::readPrimary() const {}
void DataBuffer::readSpecial() const {}
// Host writes are not recorded on this backend, so no content stamp is ever trusted.
bool DataBuffer::tracksContentWrites() const { return false; }
bool DataBuffer::isPrimaryActual() const { return true; }
bool DataBuffer::isSpecialActual() const { return false; }
void DataBuffer::showBufferLimited() {}



DataBuffer DataBuffer::dup() {
  DataBuffer result;
  result._dataType = _dataType;
  result._lenInBytes = _lenInBytes;
  // Don't copy buffer pointers - allocateBuffers will create new ones
  result._primaryBuffer = nullptr;
  result._specialBuffer = nullptr;
  // Don't copy ownership flags - we'll own the new buffers
  result._isOwnerPrimary = false;
  result._isOwnerSpecial = false;
  result.allocateBuffers(true);
  result.copyCounters(*this);
  result.copyBufferFrom(*this);
  return result;
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::setSpecial(void* special, const bool isOwnerSpecial) {}

////////////////////////////////////////////////////////////////////////
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static bool dbZeroHasAvx2_() {
  static const bool supported = __builtin_cpu_supports("avx2");
  return supported;
}

static __attribute__((target("avx2"))) void dbZeroRangeNtAvx2_(uint8_t* dst, size_t len) {
  size_t i = 0;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
  const size_t head = (32u - (addr & 31u)) & 31u;
  if (head > 0 && head <= len) {
    std::memset(dst, 0, head);
    i = head;
  }
  const __m256i z = _mm256_setzero_si256();
  for (; i + 128u <= len; i += 128u) {
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), z);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32u), z);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64u), z);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96u), z);
  }
  for (; i + 32u <= len; i += 32u) {
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), z);
  }
  if (i < len) {
    std::memset(dst + i, 0, len - i);
  }
  _mm_sfence();
}
#endif

void DataBuffer::setToZeroBuffers(const bool both) {
  auto* dst = reinterpret_cast<uint8_t*>(primary());
  const size_t lenBytes = static_cast<size_t>(getLenInBytes());
  if (dst == nullptr || lenBytes == 0) return;
  if (lenBytes < 131072u) {
    std::memset(dst, 0, lenBytes);
    return;
  }
  const int maxT = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int tierCap = (lenBytes <= 1048576u) ? std::min(8, maxT) : std::min(16, maxT);
  const int workers = static_cast<int>(
      std::max<size_t>(1u, std::min<size_t>(static_cast<size_t>(tierCap), lenBytes / 65536u)));
  const bool useNt =
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
      (lenBytes >= 524288u && dbZeroHasAvx2_());
#else
      false;
#endif
  if (workers <= 1) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useNt) {
      dbZeroRangeNtAvx2_(dst, lenBytes);
      return;
    }
#endif
    std::memset(dst, 0, lenBytes);
    return;
  }
  struct DbZeroCtx {
    uint8_t* base;
    size_t bytes;
    int workers;
    bool useNt;
  } zctx{dst, lenBytes, workers, useNt};
  auto taskFn = +[](int tid, void* raw) {
    const auto* c = static_cast<const DbZeroCtx*>(raw);
    const size_t blocks = (c->bytes + 63u) >> 6;
    const size_t b0 = (static_cast<size_t>(tid) * blocks) / static_cast<size_t>(c->workers);
    const size_t b1 = (static_cast<size_t>(tid + 1) * blocks) / static_cast<size_t>(c->workers);
    const size_t s = b0 << 6;
    const size_t e = std::min<size_t>(c->bytes, b1 << 6);
    if (s >= e) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (c->useNt) {
      dbZeroRangeNtAvx2_(c->base + s, e - s);
      return;
    }
#endif
    std::memset(c->base + s, 0, e - s);
  };
  const bool ranSpin = (workers <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                           ? sd::detail::tryRunCpuDecodeSpinTasks(workers, taskFn, &zctx)
                           : (workers <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                              sd::detail::tryRunCpuWideSpinTasks(workers, taskFn, &zctx));
  if (ranSpin) return;
  auto func = PRAGMA_THREADS_FOR {
    for (LongType tid = start; tid < stop; ++tid) {
      taskFn(static_cast<int>(tid), &zctx);
    }
  };
  samediff::Threads::parallel_tad(func, 0, workers, 1, workers);
}

////////////////////////////////////////////////////////////////////////
void DataBuffer::syncToSpecial(const bool forceSync) {}

////////////////////////////////////////////////////////////////////////
void DataBuffer::allocateSpecial() {}

////////////////////////////////////////////////////////////////////////
void DataBuffer::migrate() {}


template <typename T>
void _printHostBuffer(DataBuffer* buffer, long offset) {
  sd::LongType len = buffer->getNumElements();
  auto buff = buffer->template primaryAsT<T>();


  sd::LongType limit = len;
  if (limit == -1 || limit >= static_cast<LongType>(buffer->getNumElements())) {
    limit = buffer->getNumElements();
  }

  const char* msg = nullptr;
  if (msg != nullptr) {
    printf("%s: ", msg);
  } else {
    printf("[");
  }

  sd::DataType dataType = buffer->getDataType();
  auto baseOffset = offset;
  if (dataType == sd::DataType::DOUBLE || dataType == sd::DataType::FLOAT32) {
    for (sd::LongType e = baseOffset; e < limit; e++) {
      if (e > offset) printf(", ");
      if (dataType == sd::DataType::DOUBLE) {
        double val = static_cast<double>(buff[e]);
        printf("%.15f",val);
      } else {
        printf("%.15f", static_cast<float>(buff[e]));
      }
    }
  } else if (dataType == sd::DataType::INT64 || dataType == sd::DataType::UINT64 ||
             dataType == sd::DataType::INT32 || dataType == sd::DataType::UINT32) {
    for (sd::LongType e = baseOffset; e < limit; e++) {
      if (dataType == sd::DataType::INT64 || dataType == sd::DataType::UINT64) {
        printf("%lld", static_cast<long long>(buff[e]));
      } else {
        printf("%d", static_cast<int>(buff[e]));
      }

      if (e < limit - 1) {
        printf(", ");
      }
    }
  } else if (dataType == sd::DataType::BOOL) {
    for (sd::LongType e = baseOffset; e < limit; e++) {
      if (static_cast<bool>(buff[e])) {
        printf("true");
      } else {
        printf("false");
      }

      if (e < limit - 1) {
        printf(", ");
      }
    }
  } else if (dataType == sd::DataType::UTF8 || dataType == sd::DataType::UTF16 ||
             dataType == sd::DataType::UTF32) {
    for (sd::LongType e = baseOffset; e < limit; e++) {
      printf("\"%s\"", reinterpret_cast<const char*>(&buff[e]));
      if (e < limit - 1) {
        printf(", ");
      }
    }
  }

  printf("]\n");
  fflush(stdout);
}
void DataBuffer::printHostDevice(long offset) {
  auto xType = getDataType();
  BUILD_SINGLE_SELECTOR(xType, _printHostBuffer,(this,offset),SD_COMMON_TYPES);

}


void DataBuffer::showCounters(const char* msg1, const char* msg2) {

}
template <typename T>
void* DataBuffer::primaryAtOffset(const LongType offset) {
  if(_primaryBuffer == nullptr)
    return nullptr;
  T *type = reinterpret_cast<T*>(_primaryBuffer);
  return reinterpret_cast<void *>(type + offset);
}

#define PRIMARYOFFSET(T) template void* DataBuffer::primaryAtOffset<GET_SECOND(T)>(const LongType offset);
ITERATE_LIST((SD_COMMON_TYPES),PRIMARYOFFSET)
template void* DataBuffer::primaryAtOffset<float8>(const LongType offset);
template void* DataBuffer::primaryAtOffset<float8_e5m2>(const LongType offset);

template <typename T>
void* DataBuffer::specialAtOffset(const LongType offset) {
  if(_specialBuffer == nullptr)
    return nullptr;
  T *type = reinterpret_cast<T*>(_specialBuffer);
  return reinterpret_cast<void *>(type + offset);
}

#define SPECIALOFFSET(T) template void* DataBuffer::specialAtOffset<GET_SECOND(T)>(const LongType offset);
ITERATE_LIST((SD_COMMON_TYPES),SPECIALOFFSET)
template void* DataBuffer::specialAtOffset<float8>(const LongType offset);
template void* DataBuffer::specialAtOffset<float8_e5m2>(const LongType offset);

void DataBuffer::waitForSpecialWriteEvent(void* stream) const {
  // No write events on CPU
}

void DataBuffer::recordSpecialWriteEvent(void* stream) const {
  // No write events on CPU
}

void DataBuffer::clearSpecialWriteEvent() const {
  // No write events on CPU
}

// Primary-pending events track async device->host copies; CPU has no device copy, so these are no-ops.
void DataBuffer::recordPrimaryPendingEvent(void* stream) const {}

void DataBuffer::waitPrimaryPending() const {}

void DataBuffer::orderStreamAfterPrimaryPending(void* stream) const {}

void DataBuffer::clearPrimaryPendingEvent() const {}

}  // namespace sd
