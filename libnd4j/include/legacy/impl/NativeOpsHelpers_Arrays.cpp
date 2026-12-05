/* ******************************************************************************
*
*
* This program and the accompanying materials are made available under the
* terms of the Apache License, Version 2.0 which is available at
* https://www.apache.org/licenses/LICENSE-2.0.
*
*  See the NOTICE file distributed with this work for additional
*  information regarding copyright ownership.
* Unless required by applicable law or agreed to in writing,
* software distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See
* the License for the specific language governing permissions and limitations
* under the License.
*
* SPDX-License-Identifier: Apache-2.0
******************************************************************************/

// On Windows, include windows.h early so _WINDOWS_ is defined before types.h
// constexpr alias guards are evaluated (avoids BOOL/INT64/etc. typedef conflicts)
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <array/ArrayOptions.h>
#include <execution/LaunchContext.h>
#include <helpers/ShapeBuilders.h>
#include <system/common.h>
#include <graph/DspDiagnostics.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <helpers/ConstantTadHelper.h>
#include <legacy/NativeOps.h>
#include <ops/declarable/OpRegistrator.h>

#include "execution/Threads.h"
#include "helpers/OpTracker.h"

#include <cstdio>
#include <string>

#include <fcntl.h>

#include <helpers/BlasHelper.h>
#include <system/PointerValidation.h>
#include <helpers/helper_ptrmap.h>
#include <helpers/logger.h>
#include <legacy/NativeOpExecutioner.h>
#include <legacy/NativeOps.h>
#include <loops/type_conversions.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/transforms.h>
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
#include <sys/types.h>
#include <unordered_map>
#include <memory>


bool experimentalSupport = false;

// External reference to TadPack registry (defined in NativeOpsHelpers_DataBuffers.cpp)
extern std::unordered_map<sd::TadPack*, std::shared_ptr<sd::TadPack>> g_tadPackRegistry;
extern std::mutex g_tadPackMutex;

// OpaqueNDArray allocation tracking
// Note: Not static - these need external linkage for platform-specific deleteNDArray implementations
std::atomic<size_t> g_opaqueArrayCount{0};
std::atomic<size_t> g_opaqueArrayBytes{0};
std::mutex g_opaqueArrayMutex;

// DataBuffer allocation tracking - defined here for all files to use
std::atomic<size_t> g_dataBufferCount{0};
std::atomic<size_t> g_dataBufferBytes{0};
std::mutex g_dataBufferMutex;

// See NativeOps.h's doc comment. Pure bit arithmetic over host shape words: it runs on each call and the text lives in
// a thread-local string. Each flag is exercised on its own copy of the plain word, and the reader is held to the raw
// 64-bit word at every step, so a reader or writer that narrows the word (the int cast ArrayOptions.hXX's
// hasPropertyBitSet once had, which read every flag at bit 32 and above as set and so never wrote it) fails by name.
const char* arrayOptionsFlagSelfCheckReport() {
  static thread_local std::string report;
  report.clear();
  int passed = 0;
  int failed = 0;
  const auto record = [&](const std::string& subject, const std::string& failure) {
    if (failure.empty()) {
      ++passed;
      report += subject + " ok\n";
    } else {
      ++failed;
      report += subject + " FAIL" + failure + "\n";
    }
  };
  // The bit a single-bit flag occupies; -1 for a value that is not exactly one bit.
  const auto bitOf = [](sd::LongType flag) {
    if (flag <= 0 || (flag & (flag - 1)) != 0) return -1;
    int bit = 0;
    while ((static_cast<sd::LongType>(1) << bit) != flag) ++bit;
    return bit;
  };
  sd::LongType* plain = nullptr;
  sd::LongType* scratch = nullptr;
  try {
    const sd::LongType extents[] = {3, 4};
    plain = sd::ShapeBuilders::createShapeInfo(sd::DataType::FLOAT32, 'c', 2, extents, nullptr, false);
    scratch = sd::ShapeBuilders::copyShapeInfo(plain, true, nullptr);
    const sd::LongType plainExtra = sd::ArrayOptions::extra(plain);

    const sd::LongType flags[] = ARRAY_ALL_FLAGS;
    const char* names[] = ARRAY_ALL_FLAG_NAMES;
    for (size_t i = 0; i < sizeof(flags) / sizeof(flags[0]); ++i) {
      const sd::LongType flag = flags[i];
      const std::string subject =
          std::string("ARRAY_OPTIONS_FLAG ") + names[i] + " bit=" + std::to_string(bitOf(flag));
      std::string failure;
      sd::ArrayOptions::setExtra(scratch, plainExtra);
      const bool readPlain = sd::ArrayOptions::hasPropertyBitSet(scratch, flag);
      const bool wordPlain = (plainExtra & flag) == flag;
      if (readPlain != wordPlain)
        failure += " plain: reader=" + std::to_string(readPlain) + " word=" + std::to_string(wordPlain) + ";";
      sd::ArrayOptions::setPropertyBit(scratch, flag);
      if ((sd::ArrayOptions::extra(scratch) & flag) != flag) failure += " set: the word does not hold the flag;";
      if (!sd::ArrayOptions::hasPropertyBitSet(scratch, flag)) failure += " set: the reader does not see the flag;";
      if ((sd::ArrayOptions::extra(scratch) & ~flag) != (plainExtra & ~flag)) failure += " set: other bits changed;";
      sd::ArrayOptions::unsetPropertyBit(scratch, flag);
      if ((sd::ArrayOptions::extra(scratch) & flag) != 0) failure += " unset: the word still holds the flag;";
      if (sd::ArrayOptions::hasPropertyBitSet(scratch, flag)) failure += " unset: the reader still sees the flag;";
      if ((sd::ArrayOptions::extra(scratch) & ~flag) != (plainExtra & ~flag)) failure += " unset: other bits changed;";
      record(subject, failure);
    }

    for (int input = 0; input <= 10; ++input) {
      const std::string subject = "ARRAY_OPTIONS_COPY_OFFSET input=" + std::to_string(input) +
                                  " bit=" + std::to_string(bitOf(sd::ArrayOptions::copyOffsetFlagForInput(input)));
      std::string failure;
      sd::ArrayOptions::setExtra(scratch, plainExtra);
      if (sd::ArrayOptions::hasCopyOffset(scratch, input)) failure += " plain: reads as set;";
      sd::ArrayOptions::toggleCopyOffset(scratch, input);
      if (!sd::ArrayOptions::hasCopyOffset(scratch, input)) failure += " toggled on: reads as unset;";
      for (int other = 0; other <= 10; ++other)
        if (other != input && sd::ArrayOptions::hasCopyOffset(scratch, other))
          failure += " toggled on: input " + std::to_string(other) + " reads as set;";
      sd::ArrayOptions::toggleCopyOffset(scratch, input);
      if (sd::ArrayOptions::hasCopyOffset(scratch, input)) failure += " toggled off: reads as set;";
      if (sd::ArrayOptions::extra(scratch) != plainExtra) failure += " toggled off: the word is not the plain word;";
      record(subject, failure);
    }

    record("ARRAY_OPTIONS_PLAIN hasPaddedBuffer",
           sd::ArrayOptions::hasPaddedBuffer(plain) ? " a plain [3, 4] FLOAT32 shape reads as padded" : "");
    record("ARRAY_OPTIONS_PLAIN elidedOutput", sd::ArrayOptions::hasPropertyBitSet(plain, ARRAY_ELIDED_OUTPUT)
                                                   ? " a plain [3, 4] FLOAT32 shape reads as an elided output"
                                                   : "");
    sd::ArrayOptions::setExtra(scratch, plainExtra);
    sd::ArrayOptions::flagAsPaddedBuffer(scratch);
    const bool paddedWord = (sd::ArrayOptions::extra(scratch) & ARRAY_HAS_PADDED_BUFFER) == ARRAY_HAS_PADDED_BUFFER;
    record("ARRAY_OPTIONS_PADDED flagAsPaddedBuffer",
           paddedWord && sd::ArrayOptions::hasPaddedBuffer(scratch)
               ? ""
               : " flagAsPaddedBuffer left ARRAY_HAS_PADDED_BUFFER unset (word=" + std::to_string(paddedWord) + ")");
  } catch (const std::exception& e) {
    report += std::string("ARRAY_OPTIONS_SELF_CHECK_ERROR ") + e.what() + "\n";
  }
  delete[] plain;
  delete[] scratch;
  report += "ARRAY_OPTIONS_SELF_CHECK passed=" + std::to_string(passed) + " failed=" + std::to_string(failed) + "\n";
  return report.c_str();
}


#include <execution/Threads.h>
#include <graph/Context.h>
#include <graph/RandomGeneratorDeviceState.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/DebugHelper.h>

#include <ops/declarable/OpRegistrator.h>
#include <ops/specials.h>
#include <system/Environment.h>
#ifdef CPU_FEATURES
#include <cpuinfo_x86.h>
#endif
#include <array/DataType.h>
#include <array/DataTypeUtils.h>


// deleteNDArray is implemented in platform-specific files:
// - cpu/NativeOpsHelpers_Arrays_delete.cpp for CPU (no sync needed)
// - cuda/NativeOpsHelpers_Arrays_delete.cu for CUDA (with cudaDeviceSynchronize)

sd::LongType getOpaqueNDArrayOffset(OpaqueNDArray array) {
  return array->offset();
}


const sd::LongType* getOpaqueNDArrayShapeInfo(OpaqueNDArray array) {
  if (array == nullptr) return nullptr;
  return array->shapeInfo();
}



void* getOpaqueNDArrayBuffer(OpaqueNDArray array) {
  // Return nullptr for empty arrays or arrays with null buffers
  // Return nullptr for empty arrays or arrays with null/closed buffers.
  if(array == nullptr || array->dataBuffer() == nullptr
     || array->dataBuffer()->isClosed()) {
    return nullptr;
  }
  return array->buffer();
}

void* getOpaqueNDArraySpecialBuffer(OpaqueNDArray array) {
  // Return nullptr for empty arrays or arrays with null/closed buffers.
  // A closed DataBuffer still has a non-null pointer but its GPU memory
  // has been freed — accessing it would cause cudaMemcpyAsync invalid arg.
  if(array == nullptr || array->dataBuffer() == nullptr
     || array->dataBuffer()->isClosed()) {
    return nullptr;
  }
  return array->specialBuffer();
}

void* getOpaqueNDArrayPrimaryBufferNoSync(OpaqueNDArray array) {
  if (array == nullptr || array->isEmpty() || array->dataBuffer() == nullptr ||
      array->dataBuffer()->isClosed()) {
    return nullptr;
  }
  auto* primary = static_cast<int8_t*>(array->dataBuffer()->primary());
  if (primary == nullptr) return nullptr;
  return primary + array->offset() * array->sizeOfT();
}

void* getOpaqueNDArraySpecialBufferNoSync(OpaqueNDArray array) {
  if (array == nullptr || array->isEmpty() || array->dataBuffer() == nullptr ||
      array->dataBuffer()->isClosed()) {
    return nullptr;
  }
  auto* special = static_cast<int8_t*>(array->dataBuffer()->special());
  if (special == nullptr) return nullptr;
  return special + array->offset() * array->sizeOfT();
}

sd::LongType getShapeInfoLength(OpaqueNDArray array) {
  if (array == nullptr || array->shapeInfo() == nullptr) return 0;
  return shape::shapeInfoLength(array->rankOf());
}

sd::LongType getOpaqueNDArrayLength(OpaqueNDArray array) {
  // Return 0 for empty arrays or arrays with null/invalid buffers.
  // Views sharing a placeholder's DataBuffer become invalid (dangling) after
  // the placeholder is closed via dbClose(): the destructor sets
  // _magicNumber=0xDEADBEEF BEFORE deleteBuffers() sets closed=true.
  // Using isClosed() reads 'closed' from potentially freed memory (UB), which
  // is unreliable when the allocator reuses that memory. isValid() checks
  // (_magicNumber == MAGIC_NUMBER && !closed), reliably detecting freed
  // DataBuffers via the sentinel magic number regardless of allocator behavior.
  if(array == nullptr || array->dataBuffer() == nullptr
     || !array->dataBuffer()->isValid()) {
    // Dangling-wrapper tracing (longViewChain/JIT null-slot): log the
    // failing DataBuffer's identity so it can be pointer-matched against
    // STAGING_ALLOC / canonical-external allocations in the diag trail. Gated
    // on the MEMORY category like the rest of the lifecycle diags.
    if (array != nullptr) {
      auto* db = array->dataBuffer();
      DSP_DIAG(MEMORY, "OPAQUE_LEN_ZERO: arr=%p db=%p dbNull=%d closed=%d valid=%d",
               (void*)array, (void*)db, db == nullptr ? 1 : 0,
               (db != nullptr && db->isClosed()) ? 1 : 0,
               (db != nullptr && db->isValid()) ? 1 : 0);
    }
    return 0;
  }
  return array->lengthOf();
}


OpaqueNDArray createOpaqueNDArray(OpaqueDataBuffer *shapeInfo,
                                  OpaqueDataBuffer *buffer,
                                  OpaqueDataBuffer *specialBuffer,
                                  sd::LongType offset) {
  if(shapeInfo == nullptr) {
    THROW_EXCEPTION("createOpaqueNDArray: Shape info was null!");
  }

  sd::LongType* shapeInfoCast = reinterpret_cast<sd::LongType*>(shapeInfo->primary());

  // If primary() returns nullptr, the NDArray constructor will fail with undefined behavior
  // when it tries to call shape::length(nullptr) and other shape functions.
  // This check provides clear error message at the source rather than cryptic failures downstream.
  if (shapeInfoCast == nullptr) {
    THROW_EXCEPTION("createOpaqueNDArray: shapeInfo->primary() returned nullptr - shape buffer is invalid! "
                    "This indicates the Java-side DataBuffer for shape information is corrupted or deallocated.");
  }

  sd::LongType rank = shapeInfoCast[0];


  if (rank < 0 || rank > SD_MAX_RANK) {
    std::string errorMessage;
    errorMessage += "createOpaqueNDArray: shapeInfo->primary() contains invalid rank: ";
    errorMessage += std::to_string(rank);
    errorMessage += " (expected 0-";
    errorMessage += std::to_string(SD_MAX_RANK);
    errorMessage += "). This indicates memory corruption, use-after-free, or uninitialized host buffer. ";
    errorMessage += "shapeInfo primary ptr: ";
    errorMessage += std::to_string(reinterpret_cast<uintptr_t>(shapeInfoCast));
    THROW_EXCEPTION(errorMessage.c_str());
  }

  // An array is effectively empty if:
  // 1) ARRAY_EMPTY flag is set in native shape info, OR
  // 2) length is 0 (shape like [0,1] or [2,0]), OR
  // 3) rank is 0 and buffer is null — this is the Java Nd4j.empty(DataType) singleton pattern.
  //    Java's javaShapeInformation carries the ARRAY_EMPTY bit but the native DataBuffer does not,
  //    so shape::isEmpty() returns false even though the array is genuinely empty.
  //    NDArray::isEmpty() uses the same rank==0 && _buffer==nullptr fallback for this case.
  bool javaStyleEmpty = (shape::rank(shapeInfoCast) == 0 && buffer == nullptr);
  bool effectivelyEmpty = shape::isEmpty(shapeInfoCast) || shape::length(shapeInfoCast) == 0 || javaStyleEmpty;

  // An empty logical view may keep its backing storage: the NDArray constructor
  // accepts it, and storage-level ops (LayoutContract BUFFER_BYTES, linear_copy)
  // act on the full DataBuffer whatever the logical length. Only a nonempty shape
  // without storage is invalid.
  if(!effectivelyEmpty && buffer == nullptr) {
    THROW_EXCEPTION("createOpaqueNDArray: Shape info was not empty but buffer was null!");
  }

  // The OpaqueDataBuffer wrapper can outlive its underlying DataBuffer after an
  // incorrect close/reuse sequence. Treating the wrapper itself as sufficient
  // creates a non-empty NDArray with a null _buffer and lets the owning op report
  // success without writing anything. Reject that invalid state at the JNI boundary.
  auto* nativeDataBuffer = buffer != nullptr ? buffer->getDataBuffer() : nullptr;
  if (!effectivelyEmpty && nativeDataBuffer == nullptr) {
    std::string errorMessage = "createOpaqueNDArray: non-empty shape has an OpaqueDataBuffer with no underlying DataBuffer";
    errorMessage += " (opaque=" + std::to_string(reinterpret_cast<uintptr_t>(buffer));
    errorMessage += ", shapeLength=" + std::to_string(shape::length(shapeInfoCast)) + ")";
    THROW_EXCEPTION(errorMessage.c_str());
  }

  // Validate buffer integrity before using (debug only — canary scan is O(8K))
  if(nativeDataBuffer != nullptr && sd::Environment::getInstance().isDebug()) {
    nativeDataBuffer->validateIntegrity();
  }

  // For javaStyleEmpty arrays (rank-0, null buffer, Nd4j.empty(DataType) singleton pattern):
  // The Java-side shapeInfo has ARRAY_EMPTY set in its extras, but the native DataBuffer copy may
  // not carry that bit because JavaCPP copies the raw long[] without re-applying Java ArrayOptions.
  // Without ARRAY_EMPTY, NDArray::isEmpty() returns false (checks ARRAY_EMPTY + length==0),
  // BroadcastHelper empty guards don't fire, and the null DataBuffer is dereferenced → SIGSEGV.
  // Fix: create a stack copy of the shapeInfo with ARRAY_EMPTY explicitly set so that all
  // downstream isEmpty() checks and empty-guard code paths see a genuinely-empty descriptor.
  // The NDArray constructor passes this through ConstantShapeHelper which caches the result;
  // the local copy is safe to release after construction.
  sd::LongType shapeInfoLen = shape::shapeInfoLength(shape::rank(shapeInfoCast));
  std::vector<sd::LongType> shapeInfoWithEmpty;
  const sd::LongType* shapeInfoPtr = shapeInfoCast;
  if (javaStyleEmpty && !shape::isEmptyConst(shapeInfoCast)) {
    // Copy only the required shapeInfo bytes (shapeInfoLen elements); the NDArray constructor
    // passes this through ConstantShapeHelper which stores its own permanent copy, so we
    // only need the local copy to survive until the constructor returns.
    shapeInfoWithEmpty.assign(shapeInfoCast, shapeInfoCast + shapeInfoLen);
    sd::ArrayOptions::setPropertyBit(shapeInfoWithEmpty.data(), ARRAY_EMPTY);
    shapeInfoPtr = shapeInfoWithEmpty.data();
  }

  sd::NDArray* ret = new sd::NDArray(
    nativeDataBuffer,
    const_cast<sd::LongType*>(shapeInfoPtr),
    sd::LaunchContext::defaultContext(),
    offset
  );

  // Note: The specialBuffer parameter is intentionally not used here because in practice,
  // Java passes the same OpaqueDataBuffer for both buffer and specialBuffer. The DataBuffer
  // already contains both primary (host) and special (device) pointers correctly configured.
  // Attempting to modify the special buffer here would cause use-after-free issues because
  // setSpecialBuffer() calls deleteSpecial() first.

  if (ret != nullptr) {
    auto* returnedShapeInfo = ret->shapeInfo();
    if (returnedShapeInfo == nullptr ||
        std::memcmp(returnedShapeInfo, shapeInfoPtr, shapeInfoLen * sizeof(sd::LongType)) != 0) {
      std::string errorMessage = "createOpaqueNDArray: native NDArray descriptor differs from the Java-provided descriptor";
      errorMessage += " (requestedExtras=" + std::to_string(shape::extra(shapeInfoPtr));
      errorMessage += ", returnedExtras=" + std::to_string(returnedShapeInfo == nullptr ? -1 : shape::extra(returnedShapeInfo));
      errorMessage += ", requestedEws=" + std::to_string(shape::elementWiseStride(shapeInfoPtr));
      errorMessage += ", returnedEws=" + std::to_string(returnedShapeInfo == nullptr ? -1 : shape::elementWiseStride(returnedShapeInfo));
      errorMessage += ")";
      delete ret;
      THROW_EXCEPTION(errorMessage.c_str());
    }

    sd::ConstantShapeBuffer* shapeBuffer = ret->shapeInfoConstBuffer();

    if (shapeBuffer == nullptr) {
      std::string errorMessage;
      errorMessage += "createOpaqueNDArray: newly created NDArray has nullptr _shapeInfoBuffer! ";
      errorMessage += "NDArray ptr: ";
      errorMessage += std::to_string(reinterpret_cast<uintptr_t>(ret));
      delete ret;
      THROW_EXCEPTION(errorMessage.c_str());
    }

    // Check if shapeBuffer equals ret - this would indicate corruption
    if (reinterpret_cast<uintptr_t>(shapeBuffer) == reinterpret_cast<uintptr_t>(ret)) {
      std::string errorMessage;
      errorMessage += "createOpaqueNDArray: _shapeInfoBuffer equals NDArray ptr! ";
      errorMessage += "This indicates uninitialized memory or constructor failure. ";
      errorMessage += "NDArray ptr: ";
      errorMessage += std::to_string(reinterpret_cast<uintptr_t>(ret));
      delete ret;
      THROW_EXCEPTION(errorMessage.c_str());
    }

    if (!shapeBuffer->isValid()) {
      std::string errorMessage;
      errorMessage += "createOpaqueNDArray: newly created NDArray has invalid _shapeInfoBuffer! ";
      errorMessage += "NDArray ptr: ";
      errorMessage += std::to_string(reinterpret_cast<uintptr_t>(ret));
      errorMessage += ", shapeBuffer ptr: ";
      errorMessage += std::to_string(reinterpret_cast<uintptr_t>(shapeBuffer));
      delete ret;
      THROW_EXCEPTION(errorMessage.c_str());
    }
  }

  // Track allocation
  if (ret != nullptr) {
    size_t bytes = ret->lengthOf() * ret->sizeOfT();
    g_opaqueArrayCount.fetch_add(1, std::memory_order_relaxed);
    g_opaqueArrayBytes.fetch_add(bytes, std::memory_order_relaxed);

    if(sd::Environment::getInstance().isVerbose()) {
      sd_printf("createOpaqueNDArray: allocated array at %p, count=%zu, total_bytes=%zu, this_bytes=%zu\n",
                ret, g_opaqueArrayCount.load(), g_opaqueArrayBytes.load(), bytes);
    }
  }

  return ret;
}

OpaqueNDArray dupNDArray(OpaqueNDArray array, char order) {
  try {
    if (array == nullptr) THROW_EXCEPTION("dupNDArray: the source array is null");
    sd::NDArray* copy = array->dup(order, false);
    if (copy == nullptr) THROW_EXCEPTION("dupNDArray: NDArray::dup returned null");
    // The caller frees the copy with deleteNDArray, which decrements the live OpaqueNDArray count.
    g_opaqueArrayCount.fetch_add(1, std::memory_order_relaxed);
    return copy;
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
    return nullptr;
  }
}

void assignNDArray(OpaqueNDArray target, OpaqueNDArray source) {
  try {
    if (target == nullptr) THROW_EXCEPTION("assignNDArray: the target array is null");
    if (source == nullptr) THROW_EXCEPTION("assignNDArray: the source array is null");
    target->assign(source);
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
  }
}

void syncNDArrayToHost(OpaqueNDArray array) {
  try {
    if (array == nullptr) THROW_EXCEPTION("syncNDArrayToHost: the array is null");
    array->syncToHost();
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
  }
}


void copyBuffer(OpaqueDataBuffer *target, long n,  OpaqueDataBuffer *from, long fromOffset, long targetOffset) {
  sd::DataBuffer::memcpy(target->dataBuffer(), from->dataBuffer(), fromOffset, targetOffset, n);
}

int copyBufferFromNDArray(OpaqueDataBuffer* target, sd::LongType n, OpaqueNDArray from,
                          sd::LongType fromOffset, sd::LongType targetOffset) {
  try {
    if (target == nullptr || from == nullptr)
      THROW_EXCEPTION("copyBufferFromNDArray: null copy operand");
    if (n < 0 || fromOffset < 0 || targetOffset < 0 || fromOffset > from->lengthOf())
      THROW_EXCEPTION("copyBufferFromNDArray: invalid copy range");
    const sd::LongType count = n == 0 ? from->lengthOf() - fromOffset : n;
    if (count > from->lengthOf() - fromOffset)
      THROW_EXCEPTION("copyBufferFromNDArray: source view range exceeded");
    if (count == 0) return 0;
    auto* source = from->dataBuffer();
    auto* destination = target->dataBuffer();
    if (source == nullptr || destination == nullptr || source->isClosed() || destination->isClosed())
      THROW_EXCEPTION("copyBufferFromNDArray: closed or missing storage");
    auto* shapeInfo = from->shapeInfo();
    if (from->isS()) THROW_EXCEPTION("copyBufferFromNDArray: variable-width string storage is unsupported");
    if (shapeInfo == nullptr || from->dataType() != source->getDataType() ||
        source->getDataType() != destination->getDataType())
      THROW_EXCEPTION("copyBufferFromNDArray: descriptor/storage dtype mismatch");
    const auto width = static_cast<sd::LongType>(from->sizeOfT());
    if (width == 0 || source->getLenInBytes() < 0 || destination->getLenInBytes() < 0 ||
        source->getLenInBytes() % width != 0 || destination->getLenInBytes() % width != 0)
      THROW_EXCEPTION("copyBufferFromNDArray: invalid element/storage size");
    const auto sourceElements = static_cast<sd::LongType>(source->getLenInBytes() / width);
    const auto destinationElements = static_cast<sd::LongType>(destination->getLenInBytes() / width);
    const sd::LongType baseOffset = from->offset();
    if (baseOffset < 0 || baseOffset > sourceElements || fromOffset > sourceElements - baseOffset ||
        targetOffset > destinationElements)
      THROW_EXCEPTION("copyBufferFromNDArray: allocation range exceeded");
    // Publication keeps the native descriptor's strides. A whole strided view
    // needs its reachable STORAGE span, not lengthOf() bytes; this copy path never
    // takes a negative (reversed) stride, so the span is checked against `available`
    // rather than kernelspec's generic 64-bit overflow bound.
    const sd::LongType available = sourceElements - baseOffset;
    sd::LongType span = 1;
    if (from->rankOf() > 0) {
      std::vector<sd::LongType> copyShapeVec, copyStridesVec;
      copyShapeVec.reserve(static_cast<size_t>(from->rankOf()));
      copyStridesVec.reserve(static_cast<size_t>(from->rankOf()));
      for (int d = 0; d < from->rankOf(); ++d) {
        const auto dimension = from->sizeAt(d);
        const auto stride = from->stridesOf()[d];
        if (dimension <= 0 || stride < 0)
          THROW_EXCEPTION("copyBufferFromNDArray: invalid or out-of-allocation view geometry");
        copyShapeVec.push_back(dimension);
        copyStridesVec.push_back(stride);
      }
      // Every stride validated non-negative above, so kernelspec::stridedSpanOf's low stays 0
      // (ADR-0141's StridedSpan, VendorTensorLayout.h): the one checked per-axis sum, instead of
      // this loop accumulating its own running total one axis at a time.
      const sd::kernelspec::StridedSpan copyReach = sd::kernelspec::stridedSpanOf(copyShapeVec, copyStridesVec);
      if (!copyReach.valid || copyReach.high > available - 1)
        THROW_EXCEPTION("copyBufferFromNDArray: invalid or out-of-allocation view geometry");
      span = copyReach.high + 1;
    }
    const bool dense = shape::strideDescendingCAscendingF(shapeInfo);
    if (!dense && (fromOffset != 0 || count != from->lengthOf()))
      THROW_EXCEPTION("copyBufferFromNDArray: partial strided storage copy is undefined");
    const sd::LongType storageCount = dense ? count : span;
    if (storageCount > sourceElements - baseOffset - fromOffset ||
        storageCount > destinationElements - targetOffset)
      THROW_EXCEPTION("copyBufferFromNDArray: allocation range exceeded");
    // Keep the original DataBuffer identity and pending events. This does not
    // establish ownership of borrowed physical storage. DataBuffer::memcpy uses
    // unshifted storage: apply the NDArray displacement exactly ONCE here, never
    // wrap specialBuffer()/buffer() (already shifted) in another DataBuffer.
    sd::DataBuffer::memcpy(destination, source, baseOffset + fromOffset, targetOffset, storageCount);
    return 0;
  } catch (const std::exception& e) {
    safeSetErrorContext(1, e.what());
    return -1;
  }
}



int contextNumInputs(void *contextPointer) {
  Context *context = (Context *) contextPointer;
  return context->width();
}

int contextNumOutputs(void *contextPointer) {
  Context *context = (Context *) contextPointer;
  return context->outputWidth();
}



int numInputs(void *execTrace) {
  ExecTrace *trace = (ExecTrace *) execTrace;
  return trace->inputShapeBuffers->size();
}

int numOutputs(void *execTrace) {
  ExecTrace *trace = (ExecTrace *) execTrace;
  return trace->outputShapeBuffers->size();
}

std::vector<bool> * bArgs(void *execTrace) {
  ExecTrace *trace = (ExecTrace *) execTrace;
  return &trace->bArgs;
}

std::vector<std::string> * sArgs(void *execTrace) {
  ExecTrace *trace = (ExecTrace *) execTrace;
  return (&trace->sArguments);
}
std::vector<double> * tArgs(void *execTrace) {
  ExecTrace *trace = (ExecTrace *) execTrace;
  return (&trace->tArgs);

}

std::vector<int> * dArgs(void *execTrace) {
  ExecTrace *trace = (ExecTrace *) execTrace;
  std::vector<int> *dArgs = new std::vector<int>();
  for (size_t e = 0; e < trace->dArgs.size(); e++) {
    dArgs->push_back(trace->dArgs[e]);
  }
  return dArgs;
}

std::vector<sd::LongType> * iArgs(void *execTrace) {
  ExecTrace *trace = (ExecTrace *) execTrace;
  return &(trace->iArgs);
}

std::vector<const sd::LongType *> *inputShapeBuffers(void *execTrace) {
  ExecTrace *trace = (ExecTrace *) execTrace;
  return trace->inputShapeBuffers;
}

std::vector<const sd::LongType *> *outputShapeBuffers(void *execTrace) {
  ExecTrace *trace = (ExecTrace *) execTrace;
  return trace->outputShapeBuffers;
}

char *opName(void *execTrace) {
  ExecTrace *trace = (ExecTrace *) execTrace;
  return const_cast<char *>(trace->opName->c_str());
}

void setElementThreshold(int num) {
  if (num > 0) sd::Environment::getInstance().setElementwiseThreshold(num);
}

void setTADThreshold(int num) {
  if (num > 0) sd::Environment::getInstance().setTadThreshold(num);
}





sd::LongType  getVariablesSetSize(OpaqueVariablesSet *set) { return set->size(); }

sd::Status getVariablesSetStatus(OpaqueVariablesSet *set) { return set->status(); }

OpaqueVariable *getVariable(OpaqueVariablesSet *set, sd::LongType  i) { return set->at(i); }

int getVariableId(Variable *variable) { return variable->id(); }

int getVariableIndex(Variable *variable) { return variable->index(); }

const char *getVariableName(Variable *variable) { return variable->getName()->c_str(); }

sd::LongType  const *getVariableShape(Variable *variable) { return variable->getNDArray()->shapeInfo(); }

void *getVariableBuffer(Variable *variable) { return variable->getNDArray()->buffer(); }




void deletePointerArray(sd::Pointer pointer) {
  sd::Pointer *ptr = reinterpret_cast<sd::Pointer *>(pointer);
  delete[] ptr;
}

void deleteCharArray(sd::Pointer pointer) {
  auto ptr = reinterpret_cast<char *>(pointer);
  delete[] ptr;
}

void deleteIntArray(sd::Pointer pointer) {
  auto ptr = reinterpret_cast<int *>(pointer);
  delete[] ptr;
}

void deleteLongArray(sd::Pointer pointer) {
  auto ptr = reinterpret_cast<sd::LongType  *>(pointer);
  delete[] ptr;
}

void deleteVariablesSet(VariablesSet *pointer) {
  delete pointer;
}

void deleteShapeList(sd::Pointer shapeList) {
  sd::ShapeList *list = reinterpret_cast<sd::ShapeList *>(shapeList);
  delete list;
}

const char *getAllOperations() { return sd::OpTracker::getInstance().exportOperations(); }

sd::Pointer getGraphState(sd::LongType  id) { return (sd::Pointer) new GraphState(id); }

void deleteGraphState(sd::Pointer state) {
  auto stateP = reinterpret_cast<GraphState *>(state);
  delete stateP;
}

sd::Status execCustomOpWithScope_(sd::Pointer *extraPointers, sd::graph::GraphState *state, sd::LongType opHash,
                                  sd::LongType *scopes, int numScopes, sd::Pointer *inputBuffers,
                                  sd::Pointer *inputShapes, int numInputs, sd::Pointer *outputBuffers,
                                  sd::Pointer *outputShapes, int numOutputs) {
  return sd::Status::OK;
}





template <typename T>
SD_INLINE int estimateThresholdGeneric(sd::Pointer *extraPointers, sd::Pointer hX, int N, float threshold) {
  auto buffer = reinterpret_cast<T *>(hX);
  int span = (N / 6) + 8;
  // Cast the threshold to the appropriate type T
  T typedThreshold = static_cast<T>(threshold);

  auto func = PRAGMA_REDUCE_LONG {
    int64_t cnt = 0;
    PRAGMA_OMP_SIMD
    for (auto e = start; e < stop; e++) {
      auto v = sd::math::sd_abs<T,T>(buffer[e]);
      if (v >= typedThreshold) cnt++;
    }

    return cnt;
  };

  return samediff::Threads::parallel_long(
      func, LAMBDA_AL { return _old + _new; }, 0, N);
}

int estimateThreshold(sd::Pointer *extraPointers, sd::Pointer hX, sd::LongType const *hXShapeInfo, int N,
                      float threshold) {
  try {
    auto xType = sd::ArrayOptions::dataType(hXShapeInfo);

    BUILD_SINGLE_SELECTOR(xType, return estimateThresholdGeneric, (extraPointers, hX, N, threshold), SD_FLOAT_TYPES);
  } catch (std::exception &e) {
    safeSetErrorContext(1, e.what());
    return 0;
  }

  return 0;
}



void deleteTadPack(sd::TadPack *ptr) {
  if (!ptr) return;

  // The registry holds a shared_ptr<TadPack> to keep TadPacks alive while Java uses them
  // When Java is done and calls deleteTadPack, we remove it from the registry
  // This decrements the shared_ptr refcount, and if it reaches 0, the TadPack is deleted
  {
    std::lock_guard<std::mutex> lock(g_tadPackMutex);
    auto it = g_tadPackRegistry.find(ptr);
    if (it != g_tadPackRegistry.end()) {
      // Found in registry - erase it (this decrements refcount)
      g_tadPackRegistry.erase(it);
      // DON'T delete ptr manually - shared_ptr destructor will handle it when refcount reaches 0
    } else {
      // Not in registry — either:
      // (a) Another thread already called deleteTadPack for the same pointer
      //     (multiple threads can get the same TadPack* from the shared cache),
      //     so the shared_ptr was already erased and handled cleanup.
      // (b) clearCache() removed the trie's reference and the registry entry
      //     was already erased by a prior deleteTadPack call.
      // In both cases the TadPack is already freed. Do NOT delete again —
      // that would be a double-free (SIGSEGV in ConstantOffsetsBuffer destructor).
    }
  }
}




OpaqueConstantDataBuffer constantBufferLong(sd::DataType dtype, sd::LongType  *data, int length) {
  return sd::ConstantHelper::getInstance().constantBuffer(sd::ConstantDescriptor(data, length), dtype);
}

OpaqueConstantDataBuffer constantBufferDouble(sd::DataType dtype, double *data, int length) {
  return sd::ConstantHelper::getInstance().constantBuffer(sd::ConstantDescriptor(data, length), dtype);
}

OpaqueConstantDataBuffer constantBuffer(sd::DataType dtype, sd::ConstantDescriptor *descriptor) {
  return sd::ConstantHelper::getInstance().constantBuffer(*descriptor, dtype);
}

sd::Pointer getConstantDataBufferPrimary(OpaqueConstantDataBuffer dbf) { return dbf->primary(); }
sd::Pointer getConstantDataBufferSpecial(OpaqueConstantDataBuffer dbf) { return dbf->special(); }
sd::LongType getConstantDataBufferLength(OpaqueConstantDataBuffer dbf) { return dbf->length(); }
sd::LongType getConstantDataBufferSizeOf(OpaqueConstantDataBuffer dbf) { return dbf->sizeOf(); }

sd::Pointer getConstantShapeBufferPrimary(OpaqueConstantShapeBuffer dbf) {
  if (dbf == nullptr) {
    THROW_EXCEPTION("getConstantShapeBufferPrimary: OpaqueConstantShapeBuffer is null");
  }

  // Check if the ConstantShapeBuffer is valid
  if (!dbf->isValid()) {
    THROW_EXCEPTION("getConstantShapeBufferPrimary: ConstantShapeBuffer failed validity check (possible use-after-free or garbage pointer)");
  }

  sd::LongType* primary = const_cast<sd::LongType *>(dbf->primary());
  if (primary == nullptr) {
    THROW_EXCEPTION("getConstantShapeBufferPrimary: primary() returned nullptr");
  }

  // Validate the shape data at this point to catch corruption early
  sd::LongType rank = primary[0];
  if (rank < 0 || rank > SD_MAX_RANK) {
    std::string errorMessage;
    errorMessage += "getConstantShapeBufferPrimary: Shape buffer contains invalid rank: ";
    errorMessage += std::to_string(rank);
    errorMessage += " (expected 0-";
    errorMessage += std::to_string(SD_MAX_RANK);
    errorMessage += "). This indicates memory corruption in the cached shape buffer. ";
    errorMessage += "ConstantShapeBuffer ptr: ";
    errorMessage += std::to_string(reinterpret_cast<uintptr_t>(dbf));
    errorMessage += ", primary ptr: ";
    errorMessage += std::to_string(reinterpret_cast<uintptr_t>(primary));
    THROW_EXCEPTION(errorMessage.c_str());
  }

  return primary;
}

sd::Pointer getConstantShapeBufferSpecial(OpaqueConstantShapeBuffer dbf) { return const_cast<sd::LongType *>(dbf->special()); }

int getConstantShapeBufferRefCount(OpaqueConstantShapeBuffer dbf) {
  if (dbf == nullptr) {
    return -1;
  }
  if (!dbf->isValid()) {
    return -1;
  }
  return dbf->getRefCount();
}

const char* getConstantShapeBufferStackTrace(OpaqueConstantShapeBuffer buffer) {
  if (buffer == nullptr) {
    return "ConstantShapeBuffer is null";
  }

  //
  // ROOT CAUSE: thread_local uses R_X86_64_GOTPC32_TLSDESC relocations which have ±2GB limit
  // When SD_GCC_FUNCTRACE is enabled, binary size exceeds 2GB → TLS relocations fail
  //
  // SOLUTION: Use regular static instead of thread_local
  // - Eliminates all TLS relocations from this function
  // - Trade-off: Not thread-safe (acceptable for debugging function)
  // - If called concurrently by multiple threads, traces may interleave (rare edge case)
  //
  // Linker-level workarounds cannot fix this:
  // TLS relocations are an architectural limitation, not something a linker flag can route around
  static std::string cachedTrace;
  cachedTrace = buffer->getStackTraceAsString();

  return cachedTrace.c_str();
}

Context *createGraphContext(int nodeId) { return new Context(nodeId); }

OpaqueRandomGenerator* getGraphContextRandomGenerator(Context *ptr) { return &ptr->randomGenerator(); }

void markGraphContextInplace(Context *ptr, bool reallyInplace) { ptr->markInplace(reallyInplace); }


// OpaqueNDArrayArr is NDArray** (pointer to array of NDArray pointers).
// Java passes this directly, so arr[i] gives the i-th NDArray*.
void setGraphContextInputArraysArr(OpaqueContext* ptr, int numArrays, OpaqueNDArrayArr arr) {
  if (arr == nullptr)
    THROW_EXCEPTION("setGraphContextInputArraysArr: Input arrays were null!");
  if (ptr == nullptr)
    THROW_EXCEPTION("setGraphContextInputArraysArr: Context was null!");

  // Debug: Print the OpaqueNDArrayArr pointer and raw memory layout
  fprintf(stderr, "=== setGraphContextInputArraysArr DEBUG ===\n");
  fprintf(stderr, "numArrays=%d, arr base ptr=%p\n", numArrays, (void*)arr);
  fflush(stderr);

  // Print raw memory at the arr pointer to see what's actually stored
  uint64_t* rawArr = reinterpret_cast<uint64_t*>(arr);
  fprintf(stderr, "Raw memory at arr (interpreting as uint64_t array):\n");
  for (int i = 0; i < numArrays && i < 5; i++) {
    fprintf(stderr, "  rawArr[%d] at %p = 0x%016lx, arr[%d] = %p\n",
            i, (void*)&rawArr[i], rawArr[i], i, (void*)arr[i]);
    fflush(stderr);
  }
  fprintf(stderr, "===========================================\n");
  fflush(stderr);

  for (int i = 0; i < numArrays; i++) {
    if (arr[i] == nullptr) {
      std::string errorMessage;
      errorMessage += "setGraphContextInputArraysArr: Input array at index ";
      errorMessage += std::to_string(i);
      errorMessage += " was null!";
      THROW_EXCEPTION(errorMessage.c_str());
    }

    sd::NDArray* ndarray = arr[i];

    // DEBUG: Print memory layout of the NDArray pointer to detect corruption
    fprintf(stderr, "  Checking arr[%d]: NDArray ptr=%p\n", i, (void*)ndarray);
    fflush(stderr);
    // Print first 64 bytes at the NDArray address as raw hex to see if it's valid object data
    uint64_t* rawPtr = reinterpret_cast<uint64_t*>(ndarray);
    fprintf(stderr, "    Raw memory at NDArray: [0]=0x%016lx [1]=0x%016lx [2]=0x%016lx [3]=0x%016lx\n",
              rawPtr[0], rawPtr[1], rawPtr[2], rawPtr[3]);
    fflush(stderr);

    // Check the shapeInfo directly from the buffer, not via shapeInfo() which may re-cache
    sd::ConstantShapeBuffer* shapeBuffer = ndarray->shapeInfoConstBuffer();
    fprintf(stderr, "    shapeInfoConstBuffer() returned: %p\n", (void*)shapeBuffer);
    fflush(stderr);
    if (shapeBuffer == nullptr || !shapeBuffer->isValid()) {
      std::string errorMessage;
      errorMessage += "setGraphContextInputArraysArr: Array at index ";
      errorMessage += std::to_string(i);
      errorMessage += " has invalid ConstantShapeBuffer (null or magic check failed). ";
      errorMessage += "NDArray ptr: ";
      errorMessage += std::to_string(reinterpret_cast<uintptr_t>(ndarray));
      errorMessage += ", shapeBuffer ptr: ";
      errorMessage += std::to_string(reinterpret_cast<uintptr_t>(shapeBuffer));
      THROW_EXCEPTION(errorMessage.c_str());
    }

    sd::LongType* shapeInfoPtr = shapeBuffer->primary();
    if (shapeInfoPtr == nullptr) {
      std::string errorMessage;
      errorMessage += "setGraphContextInputArraysArr: Array at index ";
      errorMessage += std::to_string(i);
      errorMessage += " has null primary shapeInfo!";
      THROW_EXCEPTION(errorMessage.c_str());
    }

    sd::LongType rank = shapeInfoPtr[0];
    if (rank < 0 || rank > SD_MAX_RANK) {
      std::string errorMessage;
      errorMessage += "setGraphContextInputArraysArr: Array at index ";
      errorMessage += std::to_string(i);
      errorMessage += " has corrupt shapeInfo! Rank: ";
      errorMessage += std::to_string(rank);
      errorMessage += " (expected 0-";
      errorMessage += std::to_string(SD_MAX_RANK);
      errorMessage += "). NDArray ptr: ";
      errorMessage += std::to_string(reinterpret_cast<uintptr_t>(ndarray));
      errorMessage += ", shapeInfo ptr: ";
      errorMessage += std::to_string(reinterpret_cast<uintptr_t>(shapeInfoPtr));
      errorMessage += ", ConstantShapeBuffer ptr: ";
      errorMessage += std::to_string(reinterpret_cast<uintptr_t>(shapeBuffer));
      THROW_EXCEPTION(errorMessage.c_str());
    }

    ptr->setInputArray(i, arr[i], false);
  }
}



void setGraphContextTArguments(Context *ptr, double *arguments, int numberOfArguments) {
  ptr->setTArguments(arguments, numberOfArguments);
}

void setGraphContextIArguments(Context *ptr, sd::LongType *arguments, int numberOfArguments) {
  ptr->setIArguments(arguments, numberOfArguments);
}

void setGraphContextBArguments(Context *ptr, bool *arguments, int numberOfArguments) {
  ptr->setBArguments(arguments, numberOfArguments);
}

void setGraphContextDArguments(OpaqueContext *ptr, int *arguments, int numberOfArguments) {
  std::vector<sd::DataType> dtypes(numberOfArguments);
  for (int e = 0; e < numberOfArguments; e++) dtypes[e] = sd::DataTypeUtils::fromInt(arguments[e]);

  ptr->setDArguments(dtypes);
}

void setGraphContextSArgument(OpaqueContext *ptr, const char *argument, int index) {
  auto sArgs = ptr->getSArguments();
  while ((int)sArgs->size() <= index) {
    sArgs->push_back(std::string());
  }
  sArgs->at(index) = std::string(argument);
}

void deleteGraphContext(Context *ptr) {
  // Tripwire: validate Context pointer before deletion
  if (ptr == nullptr) {
    return;  // Nothing to delete
  }

  SD_VALIDATE_PTR(ptr, "deleteGraphContext");
  SD_VALIDATE_ALIGNED(ptr, 8, "deleteGraphContext");

  delete ptr;
}

OpaqueRandomGenerator* createRandomGenerator(sd::LongType rootSeed, sd::LongType nodeSeed) {
  try {
    return new RandomGenerator(rootSeed, nodeSeed);
  } catch (std::exception &e) {
    safeSetErrorContext(1, e.what());
    return nullptr;
  }
}

// Host reads and writes of a generator. On CUDA a generator used by a captured CUDA graph also
// owns a device-resident copy that graph replays advance (graph/RandomGeneratorDeviceState.h):
// reads catch the host value up on demand (no wait unless a replay ran since the last read),
// writes schedule an ordered device write before the generator's next device use. Both are
// no-ops on other backends and for generators that were never captured.
sd::LongType getRandomGeneratorRootState(OpaqueRandomGenerator* ptr) {
  // The root state never advances on the device (rewindH moves the node state only, and
  // device-side assignments set the destination's host root), so the host root is always
  // current: no read-back.
  return ptr->rootState();
}

sd::LongType getRandomGeneratorNodeState(OpaqueRandomGenerator* ptr) {
  sd::graph::randomStateSyncToHost(ptr);
  return ptr->nodeState();
}

void setRandomGeneratorStates(OpaqueRandomGenerator* ptr, sd::LongType rootSeed, sd::LongType nodeSeed) {
  ptr->setStates(rootSeed, nodeSeed);
  sd::graph::randomStateHostWritten(ptr);
}

float getRandomGeneratorRelativeFloat(OpaqueRandomGenerator* ptr, sd::LongType index) {
  sd::graph::randomStateSyncToHost(ptr);
  return ptr->relativeT<float>(index);
}

double getRandomGeneratorRelativeDouble(OpaqueRandomGenerator* ptr, sd::LongType index) {
  sd::graph::randomStateSyncToHost(ptr);
  return ptr->relativeT<double>(index);
}

int getRandomGeneratorRelativeInt(OpaqueRandomGenerator* ptr, sd::LongType index) {
  sd::graph::randomStateSyncToHost(ptr);
  return ptr->relativeInt(index);
}

sd::LongType getRandomGeneratorRelativeLong(OpaqueRandomGenerator* ptr, sd::LongType index) {
  sd::graph::randomStateSyncToHost(ptr);
  return ptr->relativeLong(index);
}

int getRandomGeneratorNextInt(OpaqueRandomGenerator* ptr) {
  // to nullify  _nodeState._long ^= (steps ^ 0xdeadbeef);
  // we will use step = 0xdeadbeef
  sd::graph::randomStateSyncToHost(ptr);
  auto result = ptr->relativeInt(1);
  ptr->rewindH(0xdeadbeef);
  sd::graph::randomStateHostWritten(ptr);
  return result;
}

sd::LongType getRandomGeneratorNextLong(OpaqueRandomGenerator* ptr) {
  sd::graph::randomStateSyncToHost(ptr);
  auto result = ptr->relativeLong(1);
  ptr->rewindH(0xdeadbeef);
  sd::graph::randomStateHostWritten(ptr);
  return result;
}

float getRandomGeneratorNextFloat(OpaqueRandomGenerator* ptr) {
  sd::graph::randomStateSyncToHost(ptr);
  auto result = ptr->relativeT<float>(1);
  ptr->rewindH(0xdeadbeef);
  sd::graph::randomStateHostWritten(ptr);
  return result;
}

double getRandomGeneratorNextDouble(OpaqueRandomGenerator* ptr) {
  sd::graph::randomStateSyncToHost(ptr);
  auto result = ptr->relativeT<double>(1);
  ptr->rewindH(0xdeadbeef);
  sd::graph::randomStateHostWritten(ptr);
  return result;
}

void deleteRandomGenerator(OpaqueRandomGenerator* ptr) {
  // Graphs that captured this generator keep its device copy (orphaned) until they are destroyed.
  sd::graph::randomStateRelease(ptr);
  delete ptr;
}


/**
 * Get the shape buffer from a
 * numpy array.
 * An npy buffer starts with its header, so this is shapeBufferForNumpy: a cached constant shape buffer the caller
 * must not free. It allocated an uncached buffer without the data type, which no caller freed.
 * @param npyArray
 * @return
 */
sd::Pointer shapeBufferForNumpyHeader(sd::Pointer npyArray) {
  return shapeBufferForNumpy(npyArray);
}

/**
 *
 * @param npyArray
 * @return
 */
sd::Pointer dataPointForNumpyHeader(sd::Pointer npyArray) {
  cnpy::NpyArray arr = cnpy::loadNpyFromHeader(reinterpret_cast<char*>(npyArray));
  unsigned char* dataToPrint = reinterpret_cast<unsigned char*>(arr.data);
  return dataToPrint;
}

/**
 *
 * @param npyArray
 * @return
 */
sd::Pointer dataPointForNumpyStruct(sd::Pointer npyArrayStruct) {
  cnpy::NpyArray* arrPointer = reinterpret_cast<cnpy::NpyArray*>(npyArrayStruct);
  unsigned char* dataToPrint = reinterpret_cast<unsigned char*>(arrPointer->data);
  return reinterpret_cast<sd::Pointer>(dataToPrint);
}

/**
 *
 * @param npyArray
 * @param fromFile
 * @return
 */
sd::Pointer dataPointForNumpy(sd::Pointer npyArray) {
  char* npyArrayBuffer = reinterpret_cast<char*>(npyArray);
  cnpy::NpyArray arr = cnpy::loadNpyFromPointer(npyArrayBuffer);
  return dataPointForNumpyStruct(reinterpret_cast<sd::Pointer>(&arr));
}

/**
 * Load a numpy array from a file
 * and return it as an sd::Pointer
 * @param path
 * @return
 */
sd::Pointer numpyFromFile(std::string path) {
  char* numpyBuffer = cnpy::loadFile(path.data());
  return reinterpret_cast<sd::Pointer>(numpyBuffer);
}

////// NPZ //////


