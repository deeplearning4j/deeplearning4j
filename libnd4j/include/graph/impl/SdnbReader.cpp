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

#include <graph/SdnbReader.h>
#include <graph/DspDiagnostics.h>
#include <graph/FlatStringStorage.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <helpers/BitwiseUtils.h>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

using namespace ::graph;

namespace sd {
namespace graph {

namespace {

constexpr size_t kLargeTensorBytes = 1024U * 1024U;

#if defined(SD_VULKAN) && !defined(_WIN32)
struct VulkanMadviseEvictBatch {
  size_t pageSize = 4096u;
  uintptr_t safeBase = 0;
  uintptr_t safeLimit = 0;
  uintptr_t pendingStart = 0;
  uintptr_t pendingEnd = 0;
  static constexpr size_t kFlushThresholdBytes = 32u * 1024u * 1024u;

  void flush() {
    if (pendingEnd > pendingStart) {
      (void)::madvise(reinterpret_cast<void*>(pendingStart),
                      static_cast<size_t>(pendingEnd - pendingStart),
                      MADV_DONTNEED);
    }
    pendingStart = 0;
    pendingEnd = 0;
  }

  void add(uintptr_t alignedStart, uintptr_t alignedEnd) {
    if (alignedEnd <= alignedStart) return;
    if (pendingEnd == 0) {
      pendingStart = alignedStart;
      pendingEnd = alignedEnd;
    } else if (alignedStart >= pendingStart && alignedEnd <= pendingEnd) {
      return;
    } else if (alignedStart <= pendingEnd) {
      if (alignedStart < pendingStart) pendingStart = alignedStart;
      if (alignedEnd > pendingEnd) pendingEnd = alignedEnd;
    } else if (safeLimit > safeBase && alignedStart >= safeBase && alignedEnd <= safeLimit &&
               alignedStart - pendingEnd <= pageSize) {
      // Adjacent weight tensors inside the appended payload region separated by at most
      // one boundary page: coalesce to avoid per-tensor mmap_lock/TLB shootdowns.
      pendingEnd = alignedEnd;
    } else {
      flush();
      pendingStart = alignedStart;
      pendingEnd = alignedEnd;
    }
    if (pendingEnd - pendingStart >= kFlushThresholdBytes) {
      flush();
    }
  }
};

thread_local VulkanMadviseEvictBatch* gActiveVulkanEvictBatch = nullptr;

struct ScopedVulkanMadviseEvictBatch {
  VulkanMadviseEvictBatch batch;
  VulkanMadviseEvictBatch* prev = nullptr;
  uintptr_t seqStart = 0;
  uintptr_t seqEnd = 0;

  ScopedVulkanMadviseEvictBatch(const uint8_t* data, size_t size,
                                bool hasAppendedBase, size_t appendedBase) {
    const long sz = ::sysconf(_SC_PAGESIZE);
    batch.pageSize = sz > 0 ? static_cast<size_t>(sz) : 4096u;
    if (data != nullptr && size > 0) {
      const uintptr_t base = reinterpret_cast<uintptr_t>(data);
      const uintptr_t mask = ~(static_cast<uintptr_t>(batch.pageSize) - 1u);
      if (hasAppendedBase && appendedBase < size) {
        batch.safeBase = (base + appendedBase + batch.pageSize - 1u) & mask;
        batch.safeLimit = (base + size) & mask;
      }
      seqStart = (base + batch.pageSize - 1u) & mask;
      seqEnd = (base + size) & mask;
      if (seqEnd > seqStart) {
        (void)::madvise(reinterpret_cast<void*>(seqStart),
                        static_cast<size_t>(seqEnd - seqStart),
                        MADV_SEQUENTIAL);
      }
    }
    prev = gActiveVulkanEvictBatch;
    gActiveVulkanEvictBatch = &batch;
  }

  ~ScopedVulkanMadviseEvictBatch() {
    batch.flush();
    if (seqEnd > seqStart) {
      (void)::madvise(reinterpret_cast<void*>(seqStart),
                      static_cast<size_t>(seqEnd - seqStart),
                      MADV_NORMAL);
    }
    gActiveVulkanEvictBatch = prev;
  }
};
#endif

uint8_t* prepareWritablePrimary(NDArray* array, size_t totalBytes, size_t populatedBytes = 0) {
  if (array == nullptr) return nullptr;

  auto* dataBuffer = array->getDataBuffer();
  if (dataBuffer == nullptr) return nullptr;

  // Device backends may allocate only special/device storage by default. SDNB
  // payloads are host bytes, so explicitly allocate host staging before copy.
  dataBuffer->allocatePrimary();
  auto* primary = static_cast<uint8_t*>(dataBuffer->primary());
  if (primary == nullptr) return nullptr;

  if (totalBytes > populatedBytes) {
    std::memset(primary + populatedBytes, 0, totalBytes - populatedBytes);
  }
  return primary;
}

// SameDiffSerializer records its array layout version under this FlatGraph metadata key (ARRAY_LAYOUT_VERSION).
// From version 2 every payload is its elements in dense 'c' order and FlatArray.byteOrder is the payload's byte
// order. Earlier files (version 1, or no version recorded) hold numeric payloads in the writer's native byte order
// and their ORDERING in byteOrder: 0 = 'c', 1 = 'f'.
constexpr const char* kFormatVersionKey = "nd4j.format.version";
constexpr long kArrayLayoutVersion = 2;

bool storesOrderingInByteOrder(const ::graph::FlatGraph* graph) {
  if (graph == nullptr || graph->metadataKeys() == nullptr) return true;
  const auto* keys = graph->metadataKeys();
  const auto* values = graph->metadataValues();
  for (unsigned int i = 0; i < keys->size(); i++) {
    const auto* key = keys->Get(i);
    if (key == nullptr || std::strcmp(key->c_str(), kFormatVersionKey) != 0) continue;
    const auto* value = values != nullptr && i < values->size() ? values->Get(i) : nullptr;
    const char* text = value == nullptr ? "" : value->c_str();
    char* end = nullptr;
    const long version = std::strtol(text, &end, 10);
    if (*text == '\0' || end == nullptr || *end != '\0') {
      std::string message = "SdnbReader: unreadable ";
      message += kFormatVersionKey;
      message += " '";
      message += text;
      message += "'";
      THROW_EXCEPTION(message.c_str());
    }
    return version < kArrayLayoutVersion;
  }
  return true;
}

// Reverses the bytes of each width-byte element.
void swapElementBytes(uint8_t* bytes, size_t elements, size_t width) {
  for (size_t e = 0; e < elements; e++) std::reverse(bytes + e * width, bytes + (e + 1) * width);
}

// Copies a dense 'f'-ordered payload of shape into destination in 'c' order, width bytes per element.
void copyFOrderToC(uint8_t* destination, const uint8_t* source, const std::vector<LongType>& shape,
                   size_t width) {
  const size_t rank = shape.size();
  std::vector<size_t> fStride(rank);
  size_t elements = 1;
  for (size_t k = 0; k < rank; k++) {
    fStride[k] = elements;
    elements *= static_cast<size_t>(shape[k]);
  }
  std::vector<size_t> coord(rank, 0);
  for (size_t i = 0; i < elements; i++) {
    size_t offset = 0;
    for (size_t k = 0; k < rank; k++) offset += coord[k] * fStride[k];
    std::memcpy(destination + i * width, source + offset * width, width);
    // Next 'c' coordinate: the last axis moves fastest.
    for (size_t k = rank; k-- > 0;) {
      if (++coord[k] < static_cast<size_t>(shape[k])) break;
      coord[k] = 0;
    }
  }
}

// How one FlatArray's stored payload differs from the loaded array's layout ('c', host byte order).
struct PayloadLayout {
  bool fOrder = false;     // legacy 'f' payload of rank > 1: copied into 'c' order element by element
  bool swapBytes = false;  // version-2 payload in the other byte order: each element's bytes reversed
  bool reorders() const { return fOrder || swapBytes; }
};

PayloadLayout payloadLayout(const ::graph::FlatGraph* graph, const ::graph::FlatArray* fa) {
  PayloadLayout layout;
  if (fa == nullptr) return layout;
  // String storage records its own byte order and is always 'c'.
  const auto dtype = fa->dtype();
  if (dtype == ::graph::DType_UTF8 || dtype == ::graph::DType_UTF16 || dtype == ::graph::DType_UTF32) {
    return layout;
  }
  if (storesOrderingInByteOrder(graph)) {
    layout.fOrder = static_cast<int>(fa->byteOrder()) == 1 && fa->shape() != nullptr && fa->shape()->size() > 1;
  } else {
    layout.swapBytes = (fa->byteOrder() == ::graph::ByteOrder_BE) != BitwiseUtils::isBE();
  }
  return layout;
}

// Puts a loaded array's host payload, copied in its stored layout, into the array's own layout.
NDArray* toArrayLayout(NDArray* array, const PayloadLayout& layout) {
  if (array == nullptr || !layout.reorders() || array->lengthOf() == 0) return array;
  auto* primary = static_cast<uint8_t*>(array->buffer());
  const size_t width = DataTypeUtils::sizeOfElement(array->dataType());
  const size_t elements = static_cast<size_t>(array->lengthOf());
  if (primary == nullptr || width == 0) return array;
  if (layout.fOrder) {
    const std::vector<uint8_t> stored(primary, primary + elements * width);
    // getShapeAsVector() returns a heap vector the caller owns.
    std::vector<LongType>* shape = array->getShapeAsVector();
    copyFOrderToC(primary, stored.data(), *shape, width);
    delete shape;
  }
  if (layout.swapBytes && width > 1) swapElementBytes(primary, elements, width);
  array->tickWriteHost();
  return array;
}

}  // namespace

SdnbReader::SdnbReader()
    : data_(nullptr), size_(0), backingOwner_(), fileBacked_(false),
      flatGraph_(nullptr), flatBufferOffset_(0), appendedDataBaseOffset_(0),
      hasAppendedDataBaseOffset_(false) {}

SdnbReader::~SdnbReader() = default;

// Every storage DType maps to its DataType. There is no default type: a value loaded as FLOAT32 because it is
// missing here would be read silently as the wrong bytes. INHERIT names no storage and any other value is a
// corrupt file, so both throw.
DataType SdnbReader::convertDType(::graph::DType fbDtype) {
  switch (fbDtype) {
    case DType_BOOL:        return BOOL;
    case DType_FLOAT8:      return FLOAT8;
    case DType_HALF:        return HALF;
    case DType_HALF2:       return HALF2;
    case DType_FLOAT:       return FLOAT32;
    case DType_DOUBLE:      return DOUBLE;
    case DType_INT8:        return INT8;
    case DType_INT16:       return INT16;
    case DType_INT32:       return INT32;
    case DType_INT64:       return INT64;
    case DType_UINT8:       return UINT8;
    case DType_UINT16:      return UINT16;
    case DType_UINT32:      return UINT32;
    case DType_UINT64:      return UINT64;
    case DType_QINT8:       return QINT8;
    case DType_QINT16:      return QINT16;
    case DType_BFLOAT16:    return BFLOAT16;
    case DType_FLOAT8_E5M2: return FLOAT8_E5M2;
    case DType_UTF8:        return UTF8;
    case DType_UTF16:       return UTF16;
    case DType_UTF32:       return UTF32;
    case DType_INHERIT:
    default: {
      std::string message = "SdnbReader: FlatArray data type ";
      message += std::to_string(static_cast<int>(fbDtype));
      message += " names no storage type";
      THROW_EXCEPTION(message.c_str());
    }
  }
}

// Helper: verify + parse FlatGraph at a given offset within a buffer.
// Returns the FlatGraph pointer on success, nullptr on failure.
static const ::graph::FlatGraph* tryParseFlatGraphAt(const uint8_t* buf, size_t totalSize, size_t offset) {
  if (offset + 4 > totalSize) return nullptr;  // need at least root offset (4 bytes)
  const size_t remaining = totalSize - offset;

  // Use FlatBuffers verifier to prevent out-of-bounds reads / SIGSEGV
  flatbuffers::Verifier verifier(buf + offset, remaining);
  if (!verifier.VerifyBuffer<::graph::FlatGraph>(nullptr)) {
    return nullptr;
  }

  auto* graph = GetFlatGraph(buf + offset);
  if (graph && graph->nodes()) {
    return graph;
  }
  return nullptr;
}

SdnbReader* SdnbReader::open(const void* data, size_t size) {
  return openOwned(data, size, std::shared_ptr<void>(), false);
}

SdnbReader* SdnbReader::openOwned(const void* data, size_t size,
                                  std::shared_ptr<void> owner,
                                  bool fileBacked) {
  if (!data || size < 4) return nullptr;

  auto* reader = new SdnbReader();
  reader->data_ = static_cast<const uint8_t*>(data);
  reader->size_ = size;
  reader->backingOwner_ = std::move(owner);
  reader->fileBacked_ = fileBacked;

  // ── SDNB header-aware parsing ──
  // Java's SameDiffSerializer writes SDNB files with a 32-byte header:
  //   MAGIC "SDNB" (4) + VERSION int32 (4) + ManifestOffset int64 (8)
  //   + ManifestLength int64 (8) + MetadataOffset int64 (8) = 32 bytes
  // The FlatBuffer (FlatGraph) starts at MetadataOffset (always 32 for v1).
  //
  // Check for the SDNB magic first and parse the header to find the
  // FlatBuffer offset. Fall back to raw FlatBuffer parse if no magic.
  static constexpr uint8_t kMagic[4] = {'S', 'D', 'N', 'B'};
  static constexpr size_t kHeaderSize = 32;

  if (size >= kHeaderSize && std::memcmp(data, kMagic, 4) == 0) {
    // SDNB format — read header fields (big-endian, matching Java's DataOutputStream)
    const uint8_t* hdr = reader->data_;

    // Version at offset 4 (4 bytes, big-endian int32)
    // ManifestOffset at offset 8 (8 bytes, big-endian int64)
    // ManifestLength at offset 16 (8 bytes, big-endian int64)
    // MetadataOffset at offset 24 (8 bytes, big-endian int64) = FlatBuffer start
    auto readBigEndianInt64 = [](const uint8_t* p) -> int64_t {
      return (static_cast<int64_t>(p[0]) << 56) | (static_cast<int64_t>(p[1]) << 48) |
             (static_cast<int64_t>(p[2]) << 40) | (static_cast<int64_t>(p[3]) << 32) |
             (static_cast<int64_t>(p[4]) << 24) | (static_cast<int64_t>(p[5]) << 16) |
             (static_cast<int64_t>(p[6]) << 8)  |  static_cast<int64_t>(p[7]);
    };

    const int64_t manifestOffset = readBigEndianInt64(hdr + 8);
    const int64_t manifestLength = readBigEndianInt64(hdr + 16);
    const int64_t metadataOffset = readBigEndianInt64(hdr + 24);
    if (metadataOffset < 0 || static_cast<size_t>(metadataOffset) >= size ||
        manifestOffset < metadataOffset || manifestLength < 0 ||
        static_cast<uint64_t>(manifestOffset) > size ||
        static_cast<uint64_t>(manifestLength) >
            size - static_cast<size_t>(manifestOffset)) {
      DSP_DIAG(COMPILE,
               "SdnbReader::open: invalid SDNB offsets metadata=%lld manifest=%lld length=%lld size=%llu",
               static_cast<long long>(metadataOffset),
               static_cast<long long>(manifestOffset),
               static_cast<long long>(manifestLength),
               static_cast<unsigned long long>(size));
      delete reader;
      return nullptr;
    }

    const size_t fbOffset = static_cast<size_t>(metadataOffset);
    auto* graph = tryParseFlatGraphAt(reader->data_, size, fbOffset);
    if (graph) {
      size_t maxAppendedExtent = 0;
      bool hasAppendedData = false;
      if (graph->variables() != nullptr) {
        for (unsigned int i = 0; i < graph->variables()->size(); i++) {
          const auto* variable = graph->variables()->Get(i);
          const auto* array = variable == nullptr ? nullptr : variable->ndarray();
          if (array == nullptr || array->appendedDataLength() <= 0) continue;

          const int64_t relativeOffset = array->appendedDataOffset();
          const int64_t length = array->appendedDataLength();
          if (relativeOffset < 0 ||
              static_cast<uint64_t>(relativeOffset) >
                  std::numeric_limits<size_t>::max() ||
              static_cast<uint64_t>(length) >
                  std::numeric_limits<size_t>::max() -
                      static_cast<size_t>(relativeOffset)) {
            DSP_DIAG(COMPILE,
                     "SdnbReader::open: invalid appended range offset=%lld length=%lld",
                     static_cast<long long>(relativeOffset),
                     static_cast<long long>(length));
            delete reader;
            return nullptr;
          }
          hasAppendedData = true;
          maxAppendedExtent = std::max(
              maxAppendedExtent,
              static_cast<size_t>(relativeOffset) + static_cast<size_t>(length));
        }
      }

      if (hasAppendedData) {
        const size_t manifestStart = static_cast<size_t>(manifestOffset);
        if (maxAppendedExtent > manifestStart) {
          DSP_DIAG(COMPILE,
                   "SdnbReader::open: appended data extent %llu exceeds manifest offset %llu",
                   static_cast<unsigned long long>(maxAppendedExtent),
                   static_cast<unsigned long long>(manifestStart));
          delete reader;
          return nullptr;
        }
        const size_t appendedDataBase = manifestStart - maxAppendedExtent;
        if (appendedDataBase < fbOffset) {
          DSP_DIAG(COMPILE,
                   "SdnbReader::open: appended data base %llu precedes metadata offset %llu",
                   static_cast<unsigned long long>(appendedDataBase),
                   static_cast<unsigned long long>(fbOffset));
          delete reader;
          return nullptr;
        }
        reader->appendedDataBaseOffset_ = appendedDataBase;
        reader->hasAppendedDataBaseOffset_ = true;
      }

      reader->flatGraph_ = graph;
      reader->flatBufferOffset_ = static_cast<long>(fbOffset);
      return reader;
    }

    DSP_DIAG(COMPILE, "SdnbReader::open: SDNB header found but FlatGraph at offset %zu is invalid",
             fbOffset);
    delete reader;
    return nullptr;
  }

  // No SDNB magic — try as raw FlatBuffer at offset 0
  auto* graph = tryParseFlatGraphAt(reader->data_, size, 0);
  if (graph) {
    reader->flatGraph_ = graph;
    reader->flatBufferOffset_ = 0;
    return reader;
  }

  DSP_DIAG(COMPILE, "SdnbReader::open: could not find valid FlatGraph in data");
  delete reader;
  return nullptr;
}

SdnbReader* SdnbReader::openFile(const char* path) {
#if !defined(_WIN32)
  const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    DSP_DIAG(COMPILE, "SdnbReader::openFile: cannot open %s", path);
    return nullptr;
  }

  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    DSP_DIAG(COMPILE, "SdnbReader::openFile: cannot stat %s", path);
    return nullptr;
  }

  const size_t fileSize = static_cast<size_t>(st.st_size);
  void* mapping = ::mmap(nullptr, fileSize, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (mapping == MAP_FAILED) {
    DSP_DIAG(COMPILE, "SdnbReader::openFile: mmap failed for %s", path);
    return nullptr;
  }

  std::shared_ptr<void> owner(mapping, [fileSize](void* ptr) {
    if (ptr != nullptr) ::munmap(ptr, fileSize);
  });
  return openOwned(mapping, fileSize, std::move(owner), true);
#else
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file.is_open()) {
    DSP_DIAG(COMPILE, "SdnbReader::openFile: cannot open %s", path);
    return nullptr;
  }

  auto fileSize = file.tellg();
  file.seekg(0, std::ios::beg);

  const size_t size = static_cast<size_t>(fileSize);
  auto* buffer = new uint8_t[size];
  file.read(reinterpret_cast<char*>(buffer), static_cast<std::streamsize>(size));
  file.close();

  std::shared_ptr<void> owner(buffer, [](void* ptr) {
    delete[] static_cast<uint8_t*>(ptr);
  });
  return openOwned(buffer, size, std::move(owner), false);
#endif
}

int SdnbReader::numVariables() const {
  if (!flatGraph_ || !flatGraph_->variables()) return 0;
  return flatGraph_->variables()->size();
}

int SdnbReader::numNodes() const {
  if (!flatGraph_ || !flatGraph_->nodes()) return 0;
  return flatGraph_->nodes()->size();
}

NDArray* SdnbReader::loadFlatArray(const ::graph::FlatArray* fa,
                                   bool allowBorrowed,
                                   bool requireFileBacked,
                                   size_t* fileBackedBytes,
                                   size_t* heapOwnedBytes,
                                   size_t* largeHeapOwnedBytes) const {
  if (!fa) return nullptr;

  // Get shape
  auto* shapeVec = fa->shape();
  std::vector<LongType> shape;

  // Shape vector from FlatArray is the full shape info buffer
  // We need to extract rank and dimensions
  // The shape is stored as raw dimensions, not a full shapeInfo buffer
  if (shapeVec != nullptr) {
    for (unsigned int i = 0; i < shapeVec->size(); i++) {
      shape.push_back(shapeVec->Get(i));
    }
  }

  auto dtype = convertDType(fa->dtype());
  size_t elements = 1;
  for (LongType dim : shape) {
    if (dim < 0 || (dim > 0 &&
        elements > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim))) {
      return nullptr;
    }
    elements *= static_cast<size_t>(dim);
  }
  auto recordHeapCopy = [&](size_t bytes) {
    if (heapOwnedBytes != nullptr) *heapOwnedBytes += bytes;
    if (largeHeapOwnedBytes != nullptr && bytes >= kLargeTensorBytes) {
      *largeHeapOwnedBytes += bytes;
    }
  };
  // Appended offsets in Java SDNB metadata are relative to the beginning of
  // the raw-data section. Offset zero is valid and identifies its first tensor.
  // Returns the array's range in the file, or nullptr when it has none inside it.
  auto appendedBytes = [&](size_t& length) -> const uint8_t* {
    const int64_t appendedOffset = fa->appendedDataOffset();
    const int64_t appendedLength = fa->appendedDataLength();
    if (appendedOffset < 0 || appendedLength <= 0 || !hasAppendedDataBaseOffset_) return nullptr;
    const size_t relativeOffset = static_cast<size_t>(appendedOffset);
    if (relativeOffset > std::numeric_limits<size_t>::max() - appendedDataBaseOffset_) return nullptr;
    const size_t absoluteOffset = appendedDataBaseOffset_ + relativeOffset;
    length = static_cast<size_t>(appendedLength);
    if (absoluteOffset > size_ || length > size_ - absoluteOffset) return nullptr;
    return data_ + absoluteOffset;
  };

  // A string array's storage is an offset header plus a variable-length
  // payload, never elements * width (DataTypeUtils::sizeOfElement returns 0
  // for UTF8/UTF16/UTF32), so handle string types before fixed-width sizing.
  if (flat_string_storage::isStringType(dtype)) {
    const int8_t* storage = nullptr;
    size_t storageBytes = 0;
    std::vector<int8_t> joined;
    size_t appendedLength = 0;
    const auto* inlineBuffer = fa->buffer();
    const auto* chunkList = fa->bufferChunks();
    if (inlineBuffer != nullptr && inlineBuffer->size() > 0) {
      storage = inlineBuffer->data();
      storageBytes = inlineBuffer->size();
    } else if (chunkList != nullptr && chunkList->size() > 0) {
      for (unsigned int i = 0; i < chunkList->size(); i++) {
        const auto* chunk = chunkList->Get(i);
        if (chunk != nullptr && chunk->data() != nullptr) {
          joined.insert(joined.end(), chunk->data()->begin(), chunk->data()->end());
        }
      }
      storage = joined.data();
      storageBytes = joined.size();
    } else if (const auto* appended = appendedBytes(appendedLength)) {
      storage = reinterpret_cast<const int8_t*>(appended);
      storageBytes = appendedLength;
    } else if (elements == 0) {
      // No storage for no elements: an empty string array's header is its one zero offset.
      joined.assign(sizeof(LongType), 0);
      storage = joined.data();
      storageBytes = joined.size();
    }
    if (requireFileBacked && storageBytes >= kLargeTensorBytes) return nullptr;
    auto* strings = flat_string_storage::restore(storage, storageBytes, shape,
                                                 static_cast<LongType>(elements), dtype,
                                                 fa->byteOrder(), "SdnbReader::loadFlatArray");
    recordHeapCopy(storageBytes);
    return strings;
  }

  const size_t elementSize = DataTypeUtils::sizeOfElement(dtype);
  if (elementSize == 0 ||
      elements > std::numeric_limits<size_t>::max() / elementSize) {
    return nullptr;
  }
  const size_t bytesNeeded = elements * elementSize;
  // A payload that is not this array's layout (payloadLayout) is copied, never borrowed; the callers of
  // loadFlatArray put the copy into the array's layout (toArrayLayout).
  const bool reorderPayload = payloadLayout(flatGraph_, fa).reorders();

  auto borrowedArray = [&](const uint8_t* bytes, size_t available) -> NDArray* {
    if (!allowBorrowed || reorderPayload || !fileBacked_ || !backingOwner_ ||
        available < bytesNeeded || bytes == nullptr) {
      return nullptr;
    }
    if (fileBackedBytes != nullptr) *fileBackedBytes += bytesNeeded;
    auto* arr = new NDArray(const_cast<uint8_t*>(bytes), 'c', shape, dtype,
                            LaunchContext::defaultContext(), false);
#if defined(SD_VULKAN) && !defined(_WIN32)
    // On Vulkan UMA (e.g. Android), DataBuffer::syncToSpecial() copies the
    // weight tensor into host-mapped VkDeviceMemory, faulting the read-only
    // MAP_PRIVATE .sdz mmap pages into RSS at the same time (~2x model size).
    // Advise the kernel to drop the clean interior file pages immediately;
    // any rare later host read transparently re-faults from disk.
    constexpr size_t kMadviseMinBytes = 256u * 1024u;
    if (bytesNeeded >= kMadviseMinBytes && arr != nullptr &&
        arr->dataBuffer() != nullptr &&
        arr->dataBuffer()->special() != nullptr &&
        arr->dataBuffer()->isSpecialActual()) {
      static const size_t pageSize = []() -> size_t {
        const long sz = ::sysconf(_SC_PAGESIZE);
        return sz > 0 ? static_cast<size_t>(sz) : 4096u;
      }();
      const uintptr_t rawStart = reinterpret_cast<uintptr_t>(bytes);
      const uintptr_t rawEnd = rawStart + bytesNeeded;
      const uintptr_t alignedStart =
          (rawStart + pageSize - 1u) & ~(static_cast<uintptr_t>(pageSize) - 1u);
      const uintptr_t alignedEnd =
          rawEnd & ~(static_cast<uintptr_t>(pageSize) - 1u);
      if (alignedEnd > alignedStart) {
        if (VulkanMadviseEvictBatch* evictBatch = gActiveVulkanEvictBatch) {
          evictBatch->add(alignedStart, alignedEnd);
        } else {
          (void)::madvise(reinterpret_cast<void*>(alignedStart),
                          static_cast<size_t>(alignedEnd - alignedStart),
                          MADV_DONTNEED);
        }
      }
    }
#endif
    return arr;
  };
  auto strictCopyRejected = [&]() {
    return requireFileBacked && bytesNeeded >= kLargeTensorBytes;
  };

  // Check for inline buffer data
  auto* buffer = fa->buffer();
  if (buffer && buffer->size() > 0) {
    if (auto* borrowed = borrowedArray(buffer->Data(), buffer->size())) {
      return borrowed;
    }
    if (strictCopyRejected()) return nullptr;
    auto* arr = new NDArray('c', shape, dtype);
    size_t bytesAvailable = buffer->size();
    size_t bytesToCopy = std::min(bytesNeeded, bytesAvailable);
    auto* destination = prepareWritablePrimary(arr, bytesNeeded, bytesToCopy);
    if (destination == nullptr) {
      delete arr;
      return nullptr;
    }
    std::memcpy(destination, buffer->Data(), bytesToCopy);
    arr->tickWriteHost();
    recordHeapCopy(bytesNeeded);
    return arr;
  }

  // Check for chunked buffer data
  auto* chunks = fa->bufferChunks();
  if (chunks && chunks->size() > 0) {
    if (strictCopyRejected()) return nullptr;
    auto* arr = new NDArray('c', shape, dtype);
    auto* destination = prepareWritablePrimary(arr, bytesNeeded, bytesNeeded);
    if (destination == nullptr) {
      delete arr;
      return nullptr;
    }

    size_t offset = 0;
    for (unsigned int i = 0; i < chunks->size(); i++) {
      auto* chunk = chunks->Get(i);
      if (chunk && chunk->data()) {
        size_t chunkSize = chunk->data()->size();
        if (offset + chunkSize <= bytesNeeded) {
          std::memcpy(destination + offset, chunk->data()->Data(), chunkSize);
          offset += chunkSize;
        }
      }
    }
    if (offset < bytesNeeded) {
      std::memset(destination + offset, 0, bytesNeeded - offset);
    }
    arr->tickWriteHost();
    recordHeapCopy(bytesNeeded);
    return arr;
  }

  size_t appendedLength = 0;
  if (const auto* appended = appendedBytes(appendedLength)) {
    if (auto* borrowed = borrowedArray(appended, appendedLength)) {
      return borrowed;
    }
    if (strictCopyRejected()) return nullptr;
    auto* arr = new NDArray('c', shape, dtype);
    const size_t bytesToCopy = std::min(bytesNeeded, appendedLength);
    auto* destination = prepareWritablePrimary(arr, bytesNeeded, bytesToCopy);
    if (destination == nullptr) {
      delete arr;
      return nullptr;
    }
    std::memcpy(destination, appended, bytesToCopy);
    arr->tickWriteHost();
    recordHeapCopy(bytesNeeded);
    return arr;
  }

  // Empty array (no data)
  if (strictCopyRejected()) return nullptr;
  auto* empty = new NDArray('c', shape, dtype);
  recordHeapCopy(bytesNeeded);
  return empty;
}

NDArray* SdnbReader::loadVariable(const char* name) const {
  if (!flatGraph_ || !flatGraph_->variables() || !name) return nullptr;

  auto* vars = flatGraph_->variables();
  for (unsigned int i = 0; i < vars->size(); i++) {
    auto* fv = vars->Get(i);
    if (fv && fv->name() && fv->name()->str() == name) {
      return toArrayLayout(loadFlatArray(fv->ndarray(), false, false, nullptr,
                                         nullptr, nullptr),
                           payloadLayout(flatGraph_, fv->ndarray()));
    }
  }
  return nullptr;
}

NDArray* SdnbReader::loadVariable(int index) const {
  if (!flatGraph_ || !flatGraph_->variables()) return nullptr;

  auto* vars = flatGraph_->variables();
  if (index < 0 || index >= static_cast<int>(vars->size())) return nullptr;

  auto* fv = vars->Get(index);
  return fv ? toArrayLayout(loadFlatArray(fv->ndarray(), false, false, nullptr,
                                          nullptr, nullptr),
                            payloadLayout(flatGraph_, fv->ndarray()))
            : nullptr;
}

SdnbReader::LoadedModel SdnbReader::loadAll() const {
  return loadAllOwned(false, false);
}

SdnbReader::LoadedModel SdnbReader::loadAllOwned(
    bool inferenceOnly, bool requireFileBacked) const {
  LoadedModel model;
  if (requireFileBacked && (!fileBacked_ || !backingOwner_)) {
    DSP_DIAG(COMPILE,
             "SdnbReader::loadAllOwned: strict file-backed loading requested "
             "for non-mapped storage");
    return model;
  }

  model.graph = flatGraph_;
  if (backingOwner_) model.backingOwners.push_back(backingOwner_);

  if (!flatGraph_ || !flatGraph_->variables()) return model;

  auto* vars = flatGraph_->variables();
  model.variables.reserve(vars->size());
#if defined(SD_VULKAN) && !defined(_WIN32)
  std::unique_ptr<ScopedVulkanMadviseEvictBatch> madviseScope;
  if (inferenceOnly && fileBacked_ && data_ != nullptr && size_ > 0) {
    madviseScope = std::make_unique<ScopedVulkanMadviseEvictBatch>(
        data_, size_, hasAppendedDataBaseOffset_, appendedDataBaseOffset_);
  }
#endif
  for (unsigned int i = 0; i < vars->size(); i++) {
    auto* fv = vars->Get(i);
    if (!fv || !fv->name()) continue;

    std::string name = fv->name()->str();
    auto vtype = fv->variabletype();

    if (vtype == VarType_PLACEHOLDER) {
      model.placeholderNames.push_back(std::move(name));
    } else if (vtype == VarType_CONSTANT || vtype == VarType_VARIABLE) {
      auto* arr = toArrayLayout(
          loadFlatArray(fv->ndarray(), inferenceOnly, requireFileBacked,
                        &model.fileBackedBytes, &model.heapOwnedBytes,
                        &model.largeHeapOwnedBytes),
          payloadLayout(flatGraph_, fv->ndarray()));
      if (arr) {
        model.variables.emplace(std::move(name), arr);
      } else if (requireFileBacked && fv->ndarray() != nullptr) {
        DSP_DIAG(COMPILE,
                 "SdnbReader::loadAllOwned: strict loading rejected variable %s",
                 name.c_str());
        model.graph = nullptr;
        return model;
      }
    }
  }

  DSP_DIAG(COMPILE,
           "SdnbReader::loadAllOwned: vars=%d mappedBytes=%llu heapBytes=%llu "
           "largeHeapBytes=%llu",
           static_cast<int>(model.variables.size()),
           static_cast<unsigned long long>(model.fileBackedBytes),
           static_cast<unsigned long long>(model.heapOwnedBytes),
           static_cast<unsigned long long>(model.largeHeapOwnedBytes));
  return model;
}

}  // namespace graph
}  // namespace sd
