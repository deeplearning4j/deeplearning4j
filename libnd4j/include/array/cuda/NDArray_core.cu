/* ******************************************************************************
 * NDArray_core.cu - Core NDArray CUDA functions (sync, buffer, basic ops)
 * Split from NDArray.cu to reduce object file size for large binary builds
 ******************************************************************************/

#include <array/NDArray.h>
#include <array/NDArrayFactory.h>

#include <helpers/PointersManager.h>
#include <helpers/DebugHelper.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <execution/AffinityManager.h>
#include <system/Environment.h>
#include <loops/special_kernels.h>

#if defined(SD_GCC_FUNCTRACE)
#include <exceptions/backward.hpp>
using namespace backward;
#endif

namespace sd {

void* NDArray::platformBuffer() { return specialBuffer(); }

void NDArray::syncToDevice() {
  if(_buffer == nullptr) return;

  auto currentDeviceId = AffinityManager::currentDeviceId();
  auto bufferDeviceId = _buffer->deviceId();

  if (currentDeviceId != _deviceId || currentDeviceId != bufferDeviceId) {
    const_cast<NDArray*>(this)->setShapeInfo(this->shapeInfo());
    _buffer->migrate();
    _deviceId = currentDeviceId;
  }

  _buffer->syncToSpecial();
}

void NDArray::syncToHost() { if(_buffer != nullptr) _buffer->syncToPrimary(getContext()); }
void NDArray::forceSyncToHost() { if(_buffer != nullptr) _buffer->syncToPrimary(getContext(), true); }
void NDArray::tickWriteHost() { if(_buffer != nullptr) _buffer->writePrimary(); }
void NDArray::tickWriteDevice() { if(_buffer != nullptr) _buffer->writeSpecial(); }
void NDArray::tickReadHost() { if(_buffer != nullptr) _buffer->readPrimary(); }
void NDArray::tickReadDevice() { if(_buffer != nullptr) _buffer->readSpecial(); }

void NDArray::tickBothActual() {
  if(_buffer == nullptr) return;
  _buffer->writePrimary();
  _buffer->readSpecial();
}

bool NDArray::isActualOnHostSide() { return _buffer == nullptr ? true : _buffer->isPrimaryActual(); }
bool NDArray::isActualOnDeviceSide() { return _buffer == nullptr ? true : _buffer->isSpecialActual(); }

void NDArray::makeBothBuffersActual() {
  if (!isActualOnHostSide()) syncToHost();
  if (!isActualOnDeviceSide()) syncToDevice();
}

void NDArray::synchronize(const char* msg) {
  // Host barrier on this array's launch stream. It is a required wait: the caller is about to read or free what
  // the stream produced, so a skipped wait is a silent stale read. Both cases where the wait cannot happen THROW:
  // no stream to wait on, and a stream that is being captured (a host cudaStreamSynchronize on it is illegal and
  // would invalidate the capture; the recorded work has not run). The question is ground truth on THIS stream
  // (DebugHelper::streamIsBeingCaptured), not the thread-local region flags: a live gap inside a composite-capture
  // region has them set while nothing is capturing. No CUDA caller exists (every NDArray.hXX call site is under
  // #if !defined(SD_CUDA)), so nothing relied on the old silent returns (INC-30effbd0a500).
  cudaStream_t* streamPtr = getContext() != nullptr ? getContext()->getCudaStream() : nullptr;
  if (streamPtr == nullptr || *streamPtr == nullptr) {
    std::string message = std::string(msg) + ": no launch stream to synchronize";
    THROW_EXCEPTION(message.c_str());
  }
  if (DebugHelper::streamIsBeingCaptured(streamPtr)) {
    std::string message = std::string(msg) + ": host synchronization requested while the launch stream is being captured";
    THROW_EXCEPTION(message.c_str());
  }

  auto res = cudaStreamSynchronize(*streamPtr);
  if (res != 0) {
    std::string message = msg + std::string(": synchronization failed !");
    THROW_EXCEPTION(message.c_str());
  }
}

void NDArray::syncShape() {
  // The shape H2D is enqueued on the LAUNCH stream, the stream every kernel that consumes
  // specialShapeInfo() runs on, so stream order publishes it to them without a host wait.
  // The source is pageable host memory: cudaMemcpyAsync stages a pageable H2D source before
  // returning, so shapeInfo() may change or die afterwards. During CUDA-graph capture the
  // copy goes onto the ACTIVE capture stream so it joins the graph (a copy on another stream
  // would not be recorded → stale specialShapeInfo at replay). captureSafeStream ("which
  // stream") is the single authority — see DebugHelper.h; no capture predicate is asked
  // here because it returns the launch stream when nothing is routed. Do NOT re-derive the
  // tl_* conditions here. Copies go through
  // CudaMemoryPool::memcpyAsync so pool-backed shape storage honours allocation readiness.
  LaunchContext* context = getContext() != nullptr ? getContext() : LaunchContext::defaultContext();
  cudaStream_t* ctxSp = context != nullptr ? context->getCudaStream() : nullptr;
  cudaStream_t ctxStream = ctxSp != nullptr ? *ctxSp : nullptr;
  cudaStream_t stream = DebugHelper::captureSafeStream(ctxStream);
  if (stream == nullptr) {
    THROW_EXCEPTION("NDArray::syncShape: no launch stream is available for the shape upload");
  }
  auto res = memory::CudaMemoryPool::memcpyAsync(const_cast<LongType*>(specialShapeInfo()), shapeInfo(),
                                                 shape::shapeInfoByteLength(shapeInfo()),
                                                 cudaMemcpyHostToDevice, stream);
  if (res != cudaSuccess) {
    std::string message = std::string("NDArray::syncShape: shape upload failed: ") + cudaGetErrorString(res);
    THROW_EXCEPTION(message.c_str());
  }
}

void* NDArray::specialBuffer() {
  if (_buffer == nullptr) {
    return nullptr;
  }

  auto currentDeviceId = AffinityManager::currentDeviceId();
  auto bufferDeviceId = _buffer->deviceId();

  void* specialBuf = _buffer->special();

  if (specialBuf == nullptr || bufferDeviceId != currentDeviceId) {
    syncToDevice();
    // Device migration/H2D readiness does not refresh the host mirror. In
    // particular, frozen storage can remain on its owner device; marking a
    // host read here would hide device writes from the next syncToHost().
    specialBuf = _buffer->special();
    if (specialBuf == nullptr) {
      return nullptr;
    }
  }

  return static_cast<int8_t*>(specialBuf) + (offset() * sizeOfT());
}

void NDArray::prepareSpecialUse(const std::vector<NDArray*>& writeList,
                                const std::vector<NDArray*>& readList, bool synchronizeWritables) {
  for (const auto& a : readList)
    if (a != nullptr) a->syncToDevice();

  for (const auto& a : writeList) {
    if (a != nullptr) {
      auto dataBuffer = a->getDataBuffer();
      if (dataBuffer != nullptr) {
        dataBuffer->allocateSpecial();
      }
      if (synchronizeWritables) a->syncToDevice();
    }
  }
}

void NDArray::registerSpecialUse(const std::vector<NDArray*>& writeList,
                                 const std::vector<NDArray*>& readList) {
  for (const auto& p : readList)
    if (p != nullptr) p->tickReadDevice();

  for (const auto& p : writeList)
    if (p != nullptr) p->tickWriteDevice();
}

void NDArray::preparePrimaryUse(const std::vector<NDArray*>& writeList,
                                const std::vector<NDArray*>& readList, bool synchronizeWritables) {
  for (const auto& a : readList)
    if (a != nullptr) a->syncToHost();

  for (const auto& a : writeList) {
    if (a != nullptr) {
      auto dataBuffer = a->getDataBuffer();
      if (dataBuffer != nullptr) {
        dataBuffer->allocatePrimary();
      }
      if (synchronizeWritables) a->syncToHost();
    }
  }
}

void NDArray::registerPrimaryUse(const std::vector<NDArray*>& writeList,
                                 const std::vector<NDArray*>& readList) {
  for (const auto& p : readList)
    if (p != nullptr) p->tickReadHost();

  for (const auto& p : writeList)
    if (p != nullptr) p->tickWriteHost();
}

void NDArray::printBufferDebug(const char* msg, sd::LongType offset, sd::LongType limit) {
  if (msg) sd_printf("%s:\n", msg);

  if(limit < 0) limit = lengthOf();

  sd_printf("NDArray: Shape=[", 0);
  for (int i = 0; i < rankOf(); i++) {
    sd_printf("%lld", (long long)sizeAt(i));
    if (i < rankOf() - 1) sd_printf(",", 0);
  }
  sd_printf("], DataType=%s,  Order=%c\n",
            DataTypeUtils::asString(dataType()).c_str(), ordering());

#if defined(SD_GCC_FUNCTRACE)
  printf("========================================================\n");
  Printer p;
  StackTrace st;
  st.load_here();
  p.print(st);
  printf("========================================================\n");
  fflush(stdout);
#endif

  if (_buffer != nullptr) {
    _buffer->printBufferDebug("Buffer contents", offset, limit);
  } else {
    sd_printf("Buffer is nullptr\n", 0);
  }
}

void NDArray::swapUnsafe(NDArray& other) {
  auto xType = this->dataType();

  if (xType != other.dataType())
    THROW_EXCEPTION("NDArray::swapUnsage method: both arrays must have the same data type");

  if (specialBuffer() == nullptr || other.specialBuffer() == nullptr)
    THROW_EXCEPTION("NDArray::swapUnsafe method: input array should not be empty!");

  if (lengthOf() != other.lengthOf())
    THROW_EXCEPTION("NDArray::swapUnsafe method: input arrays should have the same length!");

  // Device-to-device swap enqueued on the launch stream; no temporaries and no host reader,
  // so later consumers are ordered by stream order and DataBuffer use tracking.
  prepareSpecialUse({&other, this}, {&other, this});
  BUILD_SINGLE_SELECTOR(xType, templatedSwapUnsafe,
                        (specialBuffer(), specialShapeInfo(), other.specialBuffer(), other.specialShapeInfo(),
                            getContext()->getCudaStream()),
                        SD_COMMON_TYPES);
  registerSpecialUse({&other, this}, {&other, this});
}

}  // namespace sd
