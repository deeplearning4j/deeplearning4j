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

#include <fcntl.h>

#include <atomic>
#include <cerrno>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include <graph/Context.h>
#include <execution/LaunchContext.h>
#include <system/common.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/ShapeBuilders.h>
#include <helpers/logger.h>
#include <helpers/shape.h>
#include <legacy/NativeOps.h>
#include <ops/OpTraitTable.h>
#include <ops/declarable/OpExecutionLogger.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/OwnedOutputShapes.h>
#include <types/utf8string.h>

#ifndef _WIN32
#include <sys/mman.h>
#include <sys/types.h>
#include <unistd.h>
#else
#include <helpers/mman.h>
#include <io.h>
#endif


// Allocation counters are owned by NativeOpsHelpers_Arrays.cpp.
extern std::atomic<size_t> g_opaqueArrayCount;
extern std::atomic<size_t> g_opaqueArrayBytes;

/*
 * TypeDef:
 *     void convertTypes(Pointer *extras, DataType srcType, Pointer hX, long N, DataType dstType, Pointer hZ);
 */
OpaqueNDArray getOutputArrayNative(OpaqueContext* ptr, int idx) {
  if(ptr == nullptr)
    return nullptr;
  return ptr->outputArray(idx);
}


OpaqueNDArray getInputArrayNative(OpaqueContext* ptr, int idx) {
  if(ptr == nullptr)
    return nullptr;
  return ptr->array(idx);
}


sd::LongType dataTypeNativeAt(OpaqueContext* ptr, int idx) {
  if(ptr == nullptr)
    return 0;
  return static_cast<sd::LongType>(ptr->dataType(idx));

}


bool bArgAtNative(OpaqueContext* ptr, int idx) {
  if(ptr == nullptr)
    return false;
  return ptr->getBArguments()->at(idx);

}

sd::LongType iArgumentAtNative(OpaqueContext* ptr, int idx) {
  if(ptr == nullptr)
    return 0;
  return ptr->getIArguments()->at(idx);

}

namespace {

constexpr sd::LongType kShapeValueSyncMaxElements = 4096;
constexpr uint32_t kFullShapeValueTraits =
    sd::ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE | sd::ops::OP_TRAIT_DYNAMIC_OUTPUT_SIZE;

bool requiresFullShapeValueSync(sd::ops::DeclarableOp* op) {
  const auto* descriptor = op == nullptr ? nullptr : op->getOpDescriptor();
  return descriptor != nullptr && (descriptor->getTraits() & kFullShapeValueTraits) != 0;
}

bool shouldSyncInputForShape(sd::ops::DeclarableOp* op, sd::NDArray* array, int inputIndex) {
  if (array == nullptr || array->isEmpty()) return false;
  const auto* descriptor = op == nullptr ? nullptr : op->getOpDescriptor();
  if (descriptor != nullptr && !descriptor->usesInputValuesForShape(inputIndex)) return false;
  if (requiresFullShapeValueSync(op)) return true;

  // Shape functions typically inspect only small scalar/index/shape tensors.
  // Skipping forceSyncToHost() for large data inputs avoids replay-time D2H traffic.
  return array->isScalar() || array->lengthOf() <= kShapeValueSyncMaxElements;
}

}  // namespace

sd::LongType numDNative(OpaqueContext* ptr) {
  if(ptr == nullptr)
    return 0;
  return ptr->numD();
}

sd::LongType numBNative(OpaqueContext* ptr) {
  if(ptr == nullptr)
    return 0;
  return ptr->numB();
}

sd::LongType numOutputsNative(OpaqueContext* ptr) {
  if(ptr == nullptr)
    return 0;
  return ptr->outputWidth();
}
sd::LongType numInputsNative(OpaqueContext* ptr) {
  if(ptr == nullptr)
    return 0;
  return ptr->width();
}

double tArgumentNative(OpaqueContext* ptr, int idx) {
  if(ptr == nullptr)
    return 0.0;
  return ptr->getTArguments()->at(idx);
}

sd::LongType numTArgumentsNative(OpaqueContext* ptr) {
  if(ptr == nullptr)
    return 0;
  return ptr->numT();
}

sd::LongType numIArgumentsNative(OpaqueContext* ptr) {
  if(ptr == nullptr)
    return 0;
  return ptr->numI();
}




void setGraphContextOutputArray(OpaqueContext* ptr, int index,OpaqueNDArray arr) {
  if(arr == nullptr)
    THROW_EXCEPTION("setGraphContextOutputArray: Input arrays were null!");

  ptr->setOutputArray(index,arr,false);


}

void setGraphContextInputArray(OpaqueContext* ptr,int index,OpaqueNDArray arr) {
  if(arr == nullptr)
    THROW_EXCEPTION("setGraphContextInputArray: Input arrays were null!");

  ptr->setInputArray(index, arr, false);

}

//note here for javacpp mapping we have to use this odd type alias as a pointer
// OpaqueNDArrayArr is NDArray** (pointer to array of NDArray pointers).
// Java passes this directly, so arr[i] gives the i-th NDArray*.
void setGraphContextOutputArraysArr(OpaqueContext* ptr, int numArrays, OpaqueNDArrayArr arr) {
  if (arr == nullptr) THROW_EXCEPTION("setGraphContextOutputArraysArr: Output arrays were null!");
  if (ptr == nullptr) THROW_EXCEPTION("setGraphContextOutputArraysArr: Context was null!");

  for (int i = 0; i < numArrays; i++) {
    if (arr[i] == nullptr) {
      std::string errorMessage;
      errorMessage += "setGraphContextOutputArraysArr: Output array at index ";
      errorMessage += std::to_string(i);
      errorMessage += " was null!";
      THROW_EXCEPTION(errorMessage.c_str());
    }

    ptr->setOutputArray(i, arr[i], false);
  }
}


sd::LongType getOpaqueNDArrayLeakCount() {
  return static_cast<sd::LongType>(g_opaqueArrayCount.load(std::memory_order_relaxed));
}

sd::LongType getOpaqueNDArrayLeakBytes() {
  return static_cast<sd::LongType>(g_opaqueArrayBytes.load(std::memory_order_relaxed));
}



sd::Pointer createUtf8String(sd::Pointer *extraPointers, const char *string, int length) {
  auto u = new sd::utf8string(string, length);
  return reinterpret_cast<sd::Pointer>(u);
}

sd::LongType getUtf8StringLength(sd::Pointer *extraPointers, sd::Pointer ptr) {
  return reinterpret_cast<sd::utf8string *>(ptr)->_length;
}
char *getUtf8StringBuffer(sd::Pointer *extraPointers, sd::Pointer ptr) {
  return reinterpret_cast<sd::utf8string *>(ptr)->_buffer;
}

void deleteUtf8String(sd::Pointer *extraPointers, sd::Pointer ptr) { delete (reinterpret_cast<sd::utf8string *>(ptr)); }

int dataTypeFromNpyHeader(void *header) { return (int)cnpy::dataTypeFromHeader(reinterpret_cast<char *>(header)); }



OpaqueConstantShapeBuffer shapeBufferEx(int rank, sd::LongType *shape, sd::LongType *strides, sd::DataType dtype,
                                        char order,
                                        sd::LongType ews, sd::LongType extras) {
#ifdef __cpp_exceptions
    auto desc = sd::ShapeBuilders::createShapeInfo(dtype, order,rank, shape, strides,nullptr, extras);
    // The strided ShapeBuilders overload deliberately defaults EWS to -1. This bridge
    // receives the authoritative EWS from Java, so preserve it before interning the
    // descriptor; otherwise distinct descriptors alias in the constant-shape cache.
    desc[shape::shapeInfoLength(rank) - 2] = ews;
    auto buffer = sd::ConstantShapeHelper::getInstance().bufferForShapeInfo(desc);
    delete[] desc;
    return buffer;
#else
    auto desc = sd::ShapeBuilders::createShapeInfo(dtype, order,rank, shape, strides,nullptr, extras);
    // The strided ShapeBuilders overload deliberately defaults EWS to -1. This bridge
    // receives the authoritative EWS from Java, so preserve it before interning the
    // descriptor; otherwise distinct descriptors alias in the constant-shape cache.
    desc[shape::shapeInfoLength(rank) - 2] = ews;
    auto buffer = sd::ConstantShapeHelper::getInstance().bufferForShapeInfo(desc);
    delete[] desc;
    return buffer;
#endif
}

void deleteConstantShapeBuffer(OpaqueConstantShapeBuffer *ptr) {
  // Cache owns all ConstantShapeBuffer objects - JNI should not delete them
  // This function is a no-op now
}

void deleteConstantDataBuffer(OpaqueConstantDataBuffer *ptr) {
  if (ptr != nullptr && *ptr != nullptr) {
    delete *ptr;
  }
}

OpaqueConstantShapeBuffer cacheAndStoreShapeBuffer(sd::LongType *shapeInfo) {
#ifdef __cpp_exceptions
  try {
    auto buffer = sd::ConstantShapeHelper::getInstance().bufferForShapeInfo(shapeInfo);
    return buffer;
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
    THROW_EXCEPTION(e.what());
  }
#else
  auto buffer = sd::ConstantShapeHelper::getInstance().bufferForShapeInfo(shapeInfo);
  return buffer;
#endif

  return nullptr;
}

sd::LongType *mmapFile(sd::Pointer *extraPointers, const char *fileName, sd::LongType length) {
  auto hZ = new sd::LongType[2];
  sd::LongType ptr = 0;
  errno = 0;
#ifdef __cpp_exceptions
  try {
#if defined(_WIN32) || defined(_WIN64)
    _mmap(hZ, static_cast<size_t>(length), fileName);
    _mmap(hZ, static_cast<size_t>(length), fileName);
#else
    int fd = open(fileName, O_RDWR, 0);  // checking for failed fopen
    if (fd < 0) {
      sd_printf("Errno: %i\n", errno);
      THROW_EXCEPTION("Failed to open file for MMAP");
    }

    void *ptr2 = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_FILE | MAP_SHARED, fd, 0);
    if (ptr2 == MAP_FAILED) {
      sd_printf("Errno: %i\n", errno);
      THROW_EXCEPTION("Failed to mmap file");
    }
    hZ[0] = (sd::LongType)ptr2;
    hZ[1] = fd;

#endif

    return hZ;
  } catch (std::exception &e) {
    safeSetErrorContext(1, e.what());
    THROW_EXCEPTION(e.what());
  }
#else
#if defined(_WIN32) || defined(_WIN64)
  _mmap(hZ, static_cast<size_t>(length), fileName);
  _mmap(hZ, static_cast<size_t>(length), fileName);
#else
  int fd = open(fileName, O_RDWR, 0);  // checking for failed fopen
  if (fd < 0) {
    sd_printf("Errno: %i\n", errno);
    safeSetErrorContext(1, "Failed to open file for MMAP");
    return nullptr;
  }

  void *ptr2 = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_FILE | MAP_SHARED, fd, 0);
  if (ptr2 == MAP_FAILED) {
    sd_printf("Errno: %i\n", errno);
    safeSetErrorContext(1, "Failed to mmap file");
    return nullptr;
  }
  hZ[0] = (sd::LongType)ptr2;
  hZ[1] = fd;

#endif
  return hZ;
#endif

  return nullptr;
}
void munmapFile(sd::Pointer *extraPointers, sd::LongType  *ptrMap, sd::LongType  length) {}


const char *getAllCustomOps() { return sd::ops::OpRegistrator::getInstance().getAllCustomOperations(); }

OpaqueShapeList *calculateOutputShapes2(sd::Pointer *extraPointers, sd::LongType hash, OpaqueContext *context) {
#ifdef __cpp_exceptions
  try {
    auto op = sd::ops::OpRegistrator::getInstance().getOperation(hash);

#if defined(SD_GCC_FUNCTRACE)
    // Set op name BEFORE calculateOutputShape so shape allocations are tagged
    if (op->getOpName() != nullptr) {
        sd::ops::OpExecutionLogger::setCurrentOpName(*op->getOpName());
    }
#endif

    sd::ShapeList inShapes;

    for (size_t e = 0; e < context->width(); e++) {
      if (context->array(e) == nullptr) {
        std::string errorMessage = "Input array at index " + std::to_string(e) + " was null!";
#if defined(SD_GCC_FUNCTRACE)
        sd::ops::OpExecutionLogger::clearCurrentOpName();
#endif
        THROW_EXCEPTION(errorMessage.c_str());
      }
      if (shouldSyncInputForShape(op, context->array(e), static_cast<int>(e))) {
        context->array(e)->forceSyncToHost();
      }
      inShapes.push_back(context->array(e)->shapeInfo());
    }

    // Callers allocate op-owned outputs from these shapes; never hand back an input view's strides.
    auto shapeList = sd::ops::ownedOutputShapeList(op->calculateOutputShape(&inShapes, *context));

#if defined(SD_GCC_FUNCTRACE)
    sd::ops::OpExecutionLogger::clearCurrentOpName();
#endif

    return shapeList;
  } catch (std::exception &e) {
#if defined(SD_GCC_FUNCTRACE)
    sd::ops::OpExecutionLogger::clearCurrentOpName();
#endif
    safeSetErrorContext(1, e.what());
    return nullptr;
  }
#else
  auto op = sd::ops::OpRegistrator::getInstance().getOperation(hash);

#if defined(SD_GCC_FUNCTRACE)
  // Set op name BEFORE calculateOutputShape so shape allocations are tagged
  if (op->getOpName() != nullptr) {
      sd::ops::OpExecutionLogger::setCurrentOpName(*op->getOpName());
  }
#endif

  sd::ShapeList inShapes;

  for (size_t e = 0; e < context->width(); e++) {
    if (context->array(e) == nullptr) {
      std::string errorMessage = "Input array at index " + std::to_string(e) + " was null!";
#if defined(SD_GCC_FUNCTRACE)
      sd::ops::OpExecutionLogger::clearCurrentOpName();
#endif
      safeSetErrorContext(1, errorMessage.c_str());
      return nullptr;
    }
    if (shouldSyncInputForShape(op, context->array(e), static_cast<int>(e))) {
      context->array(e)->forceSyncToHost();
    }
    inShapes.push_back(context->array(e)->shapeInfo());
  }

  auto shapeList = sd::ops::ownedOutputShapeList(op->calculateOutputShape(&inShapes, *context));

#if defined(SD_GCC_FUNCTRACE)
  sd::ops::OpExecutionLogger::clearCurrentOpName();
#endif

  return shapeList;
#endif
}

OpaqueShapeList *calculateOutputShapesNoSync(sd::Pointer *extraPointers, sd::LongType hash, OpaqueContext *context) {
#ifdef __cpp_exceptions
  try {
    auto op = sd::ops::OpRegistrator::getInstance().getOperation(hash);

#if defined(SD_GCC_FUNCTRACE)
    if (op->getOpName() != nullptr) {
        sd::ops::OpExecutionLogger::setCurrentOpName(*op->getOpName());
    }
#endif

    sd::ShapeList inShapes;

    for (size_t e = 0; e < context->width(); e++) {
      if (context->array(e) == nullptr) {
        std::string errorMessage = "Input array at index " + std::to_string(e) + " was null!";
#if defined(SD_GCC_FUNCTRACE)
        sd::ops::OpExecutionLogger::clearCurrentOpName();
#endif
        THROW_EXCEPTION(errorMessage.c_str());
      }
      // NO forceSyncToHost() — caller guarantees shape function only reads shape info,
      // not array values. Saves CUDA D2H synchronization overhead.
      inShapes.push_back(context->array(e)->shapeInfo());
    }

    auto shapeList = sd::ops::ownedOutputShapeList(op->calculateOutputShape(&inShapes, *context));

#if defined(SD_GCC_FUNCTRACE)
    sd::ops::OpExecutionLogger::clearCurrentOpName();
#endif

    return shapeList;
  } catch (std::exception &e) {
#if defined(SD_GCC_FUNCTRACE)
    sd::ops::OpExecutionLogger::clearCurrentOpName();
#endif
    safeSetErrorContext(1, e.what());
    return nullptr;
  }
#else
  auto op = sd::ops::OpRegistrator::getInstance().getOperation(hash);

#if defined(SD_GCC_FUNCTRACE)
  if (op->getOpName() != nullptr) {
      sd::ops::OpExecutionLogger::setCurrentOpName(*op->getOpName());
  }
#endif

  sd::ShapeList inShapes;

  for (size_t e = 0; e < context->width(); e++) {
    if (context->array(e) == nullptr) {
      std::string errorMessage = "Input array at index " + std::to_string(e) + " was null!";
#if defined(SD_GCC_FUNCTRACE)
      sd::ops::OpExecutionLogger::clearCurrentOpName();
#endif
      safeSetErrorContext(1, errorMessage.c_str());
      return nullptr;
    }
    // NO forceSyncToHost() — see above
    inShapes.push_back(context->array(e)->shapeInfo());
  }

  auto shapeList = sd::ops::ownedOutputShapeList(op->calculateOutputShape(&inShapes, *context));

#if defined(SD_GCC_FUNCTRACE)
  sd::ops::OpExecutionLogger::clearCurrentOpName();
#endif

  return shapeList;
#endif
}

bool checkOpaqueNDArrayElementsNull(OpaqueNDArrayArr elements,int numElements) {
  for (int i = 0; i < numElements; i++) {
    if (elements[i] == nullptr) return true;
  }
  return false;
}


sd::LongType  getShapeListSize(sd::ShapeList *list) { return list->size(); }

sd::LongType  const *getShape(sd::ShapeList *list, sd::LongType  i) { return list->at(i); }




void toggleOpTrace(bool opTrace) { sd::ops::OpRegistrator::getInstance().toggleTraceOps(opTrace);
}

void purgeOpTrace() { sd::ops::OpRegistrator::getInstance().purgeOpExecs();
}




void printOpTrace() {
  auto execTrace = *sd::ops::OpRegistrator::getInstance().execTrace();
  for(size_t i = 0; i < execTrace.size(); i++) {
    auto curr = execTrace[i];
    if(curr->opName != nullptr) {
      sd_printf("Op name: %s\n", curr->opName->c_str());
    }
    sd_printf(" Input buffers:\n",0);
    if(curr->inputShapeBuffers == nullptr || curr->inputShapeBuffers->size() == 0) {
      sd_printf("No input buffers\n",0);
      continue;
    } else {
      auto currInputShapeBuffers = *(curr->inputShapeBuffers);
      for(size_t j = 0; j < currInputShapeBuffers.size(); j++) {
        auto buff = currInputShapeBuffers[j];
        shape::printShapeInfo(buff);
        sd_printf("\n",0);
      }
    }

    if(curr->outputShapeBuffers == nullptr || curr->outputShapeBuffers->size() == 0) {
      sd_printf("No output buffers\n",0);
      continue;
    } else {
      auto currOutputShapeBuffers = *(curr->outputShapeBuffers);
      for(size_t j = 0; j < curr->outputShapeBuffers->size(); j++) {
        shape::printShapeInfo(currOutputShapeBuffers[j]);
        sd_printf("\n",0);
      }

    }


  }

}


std::vector<ExecTrace*> * listOpTraces() {
  return sd::ops::OpRegistrator::getInstance().execTrace();
}

int bindGraphContextRandomGenerator(OpaqueContext* ptr, sd::LongType opHash, OpaqueRandomGenerator* rng) {
  if (ptr == nullptr) return 0;
  bool consumes = false;
  if (rng != nullptr) {
    auto* op = sd::ops::OpRegistrator::getInstance().getOperation(opHash);
    const auto* descriptor = op != nullptr ? op->getOpDescriptor() : nullptr;
    if (descriptor != nullptr) {
      const std::vector<double>* tArgs = ptr->getTArguments();
      const std::vector<bool>* bArgs = ptr->getBArguments();
      // std::vector<bool> has no contiguous bool storage: copy into a plain array.
      const int numBArgs = bArgs != nullptr ? static_cast<int>(bArgs->size()) : 0;
      std::unique_ptr<bool[]> bFlags(numBArgs > 0 ? new bool[static_cast<size_t>(numBArgs)] : nullptr);
      for (int i = 0; i < numBArgs; i++) bFlags[static_cast<size_t>(i)] = (*bArgs)[static_cast<size_t>(i)];
      consumes = descriptor->consumesRandomState(
          tArgs != nullptr && !tArgs->empty() ? tArgs->data() : nullptr,
          tArgs != nullptr ? static_cast<int>(tArgs->size()) : 0, bFlags.get(), numBArgs);
    }
  }
  ptr->bindRandomGenerator(consumes ? rng : nullptr);
  return consumes ? 1 : 0;
}

unsigned int getOpTraits(const char* opName) {
  if (opName == nullptr) return 0;
  std::string name(opName);
  // Answer with the merged VIEW of descriptor traits and the legacy
  // OpTraitTable, computed here rather than by mutating descriptors via
  // initOpTraits(): OR-ing table bits into live descriptors changes C++
  // plan compilation (slot trait stamping, computeShapeKey gating), while
  // this query-side merge keeps the documented contract for Java/JNI
  // consumers without any side effects. Legacy (non-declarable) transform
  // and scalar families are not in the registry at all and are served
  // straight from the table.
  const auto tableTraits =
      static_cast<unsigned int>(sd::ops::getOpTraitsByName(name));
  auto* op = sd::ops::OpRegistrator::getInstance().getOperation(name);
  const auto* descriptor = op != nullptr ? op->getOpDescriptor() : nullptr;
  if (descriptor != nullptr)
    return static_cast<unsigned int>(descriptor->getTraits()) | tableTraits;
  return tableTraits;
}

