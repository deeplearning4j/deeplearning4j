/* ******************************************************************************
 * NDArray_print.cu - Print buffer operations
 * Split from NDArray.cu to reduce object file size for large binary builds
 ******************************************************************************/

#include <array/NDArray.h>
#include <helpers/DebugHelper.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <system/Environment.h>

#include <vector>

namespace sd {

// Host readback of `bytes` of an array's device buffer for printing: copied on the array's launch
// stream (the stream its producers ran on) through CudaMemoryPool (pool-readiness contract), then a
// stream-scoped wait before the host reads it. Refused during CUDA graph capture: the copy would be
// recorded instead of run, so there would be nothing to print. Returns false when refused.
static bool readSpecialForPrint(LaunchContext* context, const void* special, size_t bytes, std::vector<int8_t>& host) {
  cudaStream_t* stream = context != nullptr ? context->getCudaStream() : nullptr;
  if (stream == nullptr || *stream == nullptr) {
    THROW_EXCEPTION("NDArray::printSpecialBuffer: no launch stream is available for the readback");
  }
  if (DebugHelper::streamIsBeingCaptured(stream)) {
    printf("NDArray::printSpecialBuffer: cannot print a device buffer during CUDA graph capture\n");
    return false;
  }
  host.resize(bytes);
  cudaError_t res = memory::CudaMemoryPool::memcpyAsync(host.data(), special, bytes, cudaMemcpyDeviceToHost, *stream);
  if (res != cudaSuccess) {
    std::string message = std::string("NDArray::printSpecialBuffer: readback copy failed: ") + cudaGetErrorString(res);
    THROW_EXCEPTION(message.c_str());
  }
  DebugHelper::syncForHostRead(stream, "NDArray::printSpecialBuffer");
  return true;
}

//////////////////////////////////////////////////////////////////////////
template <typename T>
void NDArray::printCurrentBuffer(const bool host, const char* msg, const int precision) {
  if (!isScalar() && _length == 0) {
    printf("NDArray::printActualBuffer: array length is zero !\n");
    return;
  }

  // Get print options for truncation
  int edgeItems = Environment::getInstance().printEdgeItems();
  int threshold = Environment::getInstance().printThreshold();
  bool summarize = (_length > threshold);

  if(isScalar()) {
    if(host) {
      if (msg) printf("%s", msg);

      if (buffer() == nullptr) {
        printf("NDArray::printActualBuffer: host buffer is nullptr !\n");
        return;
      }

      const T* buff = bufferAsT<T>();
      printf("%.*f\n", precision, (double)buff[0]);
      return;
    } else {
      if (msg) printf("%s", msg);

      if (specialBuffer() == nullptr) {
        printf("NDArray::printSpecialBuffer: special buffer is nullptr !\n");
        return;
      }

      std::vector<int8_t> hostCopy;
      if (!readSpecialForPrint(getContext(), specialBuffer(), sizeOfT(), hostCopy)) return;
      auto cast = reinterpret_cast<const T*>(hostCopy.data());
      printf("%.*f\n", precision, (double)cast[0]);
      return;
    }
  }

  if (msg) printf("%s", msg);

  // getOffset(i) counts from the start of the data buffer, but bufferAsT() and specialBuffer() already point at the
  // view's first element
  const LongType viewStart = offset();

  // Helper lambda to print elements with truncation
  auto printElements = [&](const T* buff) {
    printf("[");
    if (summarize && _length > 2 * edgeItems) {
      // Print first edgeItems
      for (LongType i = 0; i < edgeItems; i++) {
        printf("%.*f, ", precision, (double)buff[getOffset(i) - viewStart]);
      }
      printf("..., ");
      // Print last edgeItems
      for (LongType i = _length - edgeItems; i < _length; i++) {
        printf("%.*f", precision, (double)buff[getOffset(i) - viewStart]);
        if (i < _length - 1) printf(", ");
      }
    } else {
      for (LongType i = 0; i < _length; i++) {
        printf("%.*f", precision, (double)buff[getOffset(i) - viewStart]);
        if (i < _length - 1) printf(", ");
      }
    }
    printf("]\n");
  };

  if (host) {
    if (buffer() == nullptr || _length == 0) {
      printf("NDArray::printActualBuffer: host buffer is nullptr !\n");
      return;
    }

    const T* buff = bufferAsT<T>();
    printElements(buff);
  } else {
    if (specialBuffer() == nullptr) {
      printf("NDArray::printSpecialBuffer: special buffer is nullptr !\n");
      return;
    }

    // Only copy what we need for printing
    LongType elementsToFetch;
    if (summarize && _length > 2 * edgeItems) {
      elementsToFetch = _length;
    } else {
      elementsToFetch = _length;
    }

    // Relative span: specialBuffer() already points at the view's first element, so size the
    // readback from the view-relative offset, not the absolute buffer offset.
    const auto sizeOfBuffer = sizeOfT() * (getOffset(elementsToFetch - 1) - viewStart + 1);
    std::vector<int8_t> hostCopy;
    if (!readSpecialForPrint(getContext(), specialBuffer(), sizeOfBuffer, hostCopy)) return;

    printElements(reinterpret_cast<const T*>(hostCopy.data()));
  }
}

// #define PRINT_BUFFER(T) template SD_LIB_EXPORT void NDArray::printCurrentBuffer<GET_SECOND(T)>(const bool host, const char* msg, const int precision);
// ITERATE_LIST((SD_COMMON_TYPES), PRINT_BUFFER)
template SD_LIB_EXPORT void NDArray::printCurrentBuffer<bool>(const bool host, const char* msg, const int precision);
template SD_LIB_EXPORT void NDArray::printCurrentBuffer<float16>(const bool host, const char* msg, const int precision);
template SD_LIB_EXPORT void NDArray::printCurrentBuffer<bfloat16>(const bool host, const char* msg, const int precision);
template SD_LIB_EXPORT void NDArray::printCurrentBuffer<float>(const bool host, const char* msg, const int precision);
template SD_LIB_EXPORT void NDArray::printCurrentBuffer<double>(const bool host, const char* msg, const int precision);
template SD_LIB_EXPORT void NDArray::printCurrentBuffer<int8_t>(const bool host, const char* msg, const int precision);
template SD_LIB_EXPORT void NDArray::printCurrentBuffer<uint8_t>(const bool host, const char* msg, const int precision);
template SD_LIB_EXPORT void NDArray::printCurrentBuffer<int16_t>(const bool host, const char* msg, const int precision);
template SD_LIB_EXPORT void NDArray::printCurrentBuffer<int32_t>(const bool host, const char* msg, const int precision);
template SD_LIB_EXPORT void NDArray::printCurrentBuffer<sd::LongType>(const bool host, const char* msg, const int precision);
template SD_LIB_EXPORT void NDArray::printCurrentBuffer<uint16_t>(const bool host, const char* msg, const int precision);
template SD_LIB_EXPORT void NDArray::printCurrentBuffer<uint32_t>(const bool host, const char* msg, const int precision);
template SD_LIB_EXPORT void NDArray::printCurrentBuffer<uint64_t>(const bool host, const char* msg, const int precision);

}  // namespace sd
