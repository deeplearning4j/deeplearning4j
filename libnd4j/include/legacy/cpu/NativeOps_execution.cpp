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

//
// The legacy exec* JNI family (NativeOps.h) for the host backend, moved verbatim out of
// NativeOps.cpp so a backend with its own legacy dispatch (the TPU build's
// legacy/tpu/NativeOps_execution.cpp) can replace exactly this translation unit.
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

#include <helpers/logger.h>
#include <legacy/NativeOps.h>
#include <dsp/NativeOpsDsp.h>
#include <loops/type_conversions.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/transforms.h>
#include <graph/NativeDynamicShapePlan.h>
#ifdef SD_TPU
#include <graph/tpu/PjrtClientManager.h>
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

#include <system/selective_rendering.h>
#include <limits>

void execBroadcastBool(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x,OpaqueNDArray  y,
                       OpaqueNDArray z,void *extraParams,  OpaqueNDArray dimension) {
    auto tadPackX = sd::ConstantTadHelper::getInstance().tadForDimensions(x->shapeInfo(),
                                                                      dimension->bufferAsT<sd::LongType>(),
                                                                      dimension->lengthOf());
    auto tadPackZ = sd::ConstantTadHelper::getInstance().tadForDimensions(z->shapeInfo(),
                                                                      dimension->bufferAsT<sd::LongType>(),
                                                                      dimension->lengthOf());

    auto hTADShapeInfo = tadPackX->primaryShapeInfo();
    auto hTADOffsets = tadPackX->primaryOffsets();
    auto hTADShapeInfoZ = tadPackZ->primaryShapeInfo();
    auto hTADOffsetsZ = tadPackZ->primaryOffsets();

    sd::NDArray::prepareSpecialUse({z}, {x, y});

    NativeOpExecutioner::execBroadcastBool(nullptr, opNum,
                                           x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                           y->buffer(), y->shapeInfo(), y->specialBuffer(), y->specialShapeInfo(),
                                           z->buffer(), z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo(),
                                           extraParams,
                                           dimension->bufferAsT<sd::LongType>(), dimension->lengthOf(),
                                           hTADShapeInfo, hTADOffsets, hTADShapeInfoZ, hTADOffsetsZ);

    sd::NDArray::registerSpecialUse({z}, {x, y});

}




/**
 *
 * @param opNum
 * @param hX
 * @param hXShapeInfo
 * @param extraParamsVals
 * @param hY
 * @param hYShapeInfo
 * @param hZ
 * @param hZShapeInfo
 */
void execReduce3(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams,OpaqueNDArray y, OpaqueNDArray z) {
  try {
    auto dbX = x->dataBuffer();
    auto dbY = y->dataBuffer();
    auto dbZ = z->dataBuffer();

    x->preparePrimaryUse({z}, {x,y});
    NativeOpExecutioner::execReduce3(nullptr, opNum, dbX != nullptr ? x->buffer() : nullptr,
                                     x->shapeInfo(), dbX != nullptr ? dbX->special() : nullptr,
                                     x->specialShapeInfo(),
                                     extraParams, y->buffer(),
                                     y->shapeInfo(), y->specialBuffer(),
                                     y->specialShapeInfo(),
                                     dbZ != nullptr ? dbZ->primary() : nullptr, z->shapeInfo(),
                                     dbZ != nullptr ? z->specialBuffer() : nullptr,
                                     z->specialShapeInfo());
    x->registerPrimaryUse({z}, {x,y});
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}
/**
 *
 * @param opNum
 * @param hX
 * @param hXShapeInfo
 * @param extraParamsVals
 * @param hY
 * @param hYShapeInfo
 */
void execReduce3Scalar(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x,  void *extraParams ,OpaqueNDArray y, OpaqueNDArray z) {
  try {
    auto dbX = x->dataBuffer();
    auto dbY = y->dataBuffer();
    auto dbZ = z->dataBuffer();

    x->preparePrimaryUse({z}, {x, y});
    NativeOpExecutioner::execReduce3Scalar(nullptr, opNum, dbX != nullptr ? x->buffer() : nullptr,
                                           x->shapeInfo(),
                                           dbX != nullptr ? x->specialBuffer() : nullptr, x->specialShapeInfo(),
                                           extraParams, y->buffer(), y->shapeInfo(),
                                           dbY->special(), y->specialShapeInfo(),
                                           dbZ != nullptr ? z->buffer() : nullptr,
                                           z->shapeInfo(), dbZ != nullptr ? dbZ->special() : nullptr,
                                           z->specialShapeInfo());
    x->registerPrimaryUse({z}, {x, y});
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execRandom(sd::Pointer *extraPointers, int opNum, sd::Pointer state, OpaqueDataBuffer *dbZ,
                const sd::LongType *hZShapeInfo, const sd::LongType *dZShapeInfo, void *extraArguments) {
  try {
    OpaqueDataBuffer::preparePrimaryUse({dbZ}, {});
    NativeOpExecutioner::execRandom(nullptr, opNum, state, dbZ != nullptr ? dbZ->primary() : nullptr, hZShapeInfo, dbZ != nullptr ? dbZ->special() : nullptr, dZShapeInfo,
                                    extraArguments);
    OpaqueDataBuffer::registerPrimaryUse({dbZ}, {});
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execRandom3(sd::Pointer *extraPointers, int opNum, sd::Pointer state, OpaqueDataBuffer *dbX,
                 const sd::LongType *hXShapeInfo, const sd::LongType *dXShapeInfo, OpaqueDataBuffer *dbY,
                 const sd::LongType *hYShapeInfo, const sd::LongType *dYShapeInfo, OpaqueDataBuffer *dbZ,
                 const sd::LongType *hZShapeInfo, const sd::LongType *dZShapeInfo, void *extraArguments) {
  try {
    OpaqueDataBuffer::preparePrimaryUse({dbZ}, {dbX, dbY});
    NativeOpExecutioner::execRandom(nullptr, opNum, state, dbX != nullptr ? dbX->primary() : nullptr, hXShapeInfo, dbX != nullptr ? dbX->special() : nullptr, dXShapeInfo,
                                    dbY->primary(), hYShapeInfo, dbY->special(), dYShapeInfo, dbZ != nullptr ? dbZ->primary() : nullptr,
                                    hZShapeInfo, dbZ != nullptr ? dbZ->special() : nullptr, dZShapeInfo, extraArguments);
    OpaqueDataBuffer::registerPrimaryUse({dbZ}, {dbX, dbY});
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execRandom2(sd::Pointer *extraPointers, int opNum, sd::Pointer state, OpaqueDataBuffer *dbX,
                 const sd::LongType *hXShapeInfo, const sd::LongType *dXShapeInfo, OpaqueDataBuffer *dbZ,
                 const sd::LongType *hZShapeInfo, const sd::LongType *dZShapeInfo, void *extraArguments) {
  try {
    OpaqueDataBuffer::preparePrimaryUse({dbZ}, {dbX});
    NativeOpExecutioner::execRandom(nullptr, opNum, state, dbX != nullptr ? dbX->primary() : nullptr, hXShapeInfo, dbX != nullptr ? dbX->special() : nullptr, dXShapeInfo,
                                    dbZ != nullptr ? dbZ->primary() : nullptr, hZShapeInfo, dbZ != nullptr ? dbZ->special() : nullptr, dZShapeInfo, extraArguments);
    OpaqueDataBuffer::registerPrimaryUse({dbZ}, {dbX});
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execIndexReduceScalar(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x,void *extraParams,
                           OpaqueNDArray z) {
  try {
    NativeOpExecutioner::execIndexReduceScalar(nullptr, opNum,
                                               x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                               extraParams,
                                               z->buffer(), z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo());
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execIndexReduce(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x,
                     void *extraParams,
                     OpaqueNDArray z, OpaqueNDArray dimension
) {
  try {
    // ConstantTadHelper::tadForDimensions throws "Cannot create TADs for empty array"
    // unconditionally -- that guard must stay intact. An empty x folds nothing, so skip
    // TAD creation entirely and let NativeOpExecutioner::execIndexReduce's own EMPTY-typed
    // dispatch (IndexReduce<X,Z>::exec, loops/cpu/indexreduce.hpp) write every z slot's
    // startingIndexValue ("no match") without ever touching the null TAD pointers.
    const sd::LongType *hTADShapeInfo = nullptr;
    const sd::LongType *hTADOffsets = nullptr;
    std::shared_ptr<sd::TadPack> tadPack;
    if (!x->isEmpty()) {
      tadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(x->shapeInfo(),
                                                                       dimension->bufferAsT<sd::LongType>(),
                                                                       dimension->lengthOf());

      hTADShapeInfo = tadPack->primaryShapeInfo();
      hTADOffsets = tadPack->primaryOffsets();
    }

    NativeOpExecutioner::execIndexReduce(nullptr, opNum,
                                         x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                         extraParams,
                                         z->buffer(), z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo(),
                                         dimension->bufferAsT<sd::LongType>(), dimension->lengthOf(),
                                         hTADShapeInfo, hTADOffsets);

  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execBroadcast(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y,
                   OpaqueNDArray z,void *extraInfo, OpaqueNDArray dimension) {
  try {
    auto tadPackX = sd::ConstantTadHelper::getInstance().tadForDimensions(x->shapeInfo(),
                                                                      dimension->bufferAsT<sd::LongType>(),
                                                                      dimension->lengthOf());
    auto tadPackZ = sd::ConstantTadHelper::getInstance().tadForDimensions(z->shapeInfo(),
                                                                      dimension->bufferAsT<sd::LongType>(),
                                                                      dimension->lengthOf());

#if defined(PRINT_INDICES)
    printf("broadcast exec tad full x\n");
    shape::printShapeInfo(x->shapeInfo());
    printf("broadcast exec tad full y\n");
    shape::printShapeInfo(y->shapeInfo());
    printf("broadcast exec tad full z\n");
    shape::printShapeInfo(z->shapeInfo());
#endif
    auto hTADShapeInfo = tadPackX->primaryShapeInfo();
    auto hTADOffsets = tadPackX->primaryOffsets();
    auto hTADShapeInfoZ = tadPackZ->primaryShapeInfo();
    auto hTADOffsetsZ = tadPackZ->primaryOffsets();

    NativeOpExecutioner::execBroadcast(nullptr, opNum,
                                       x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                       y->buffer(), y->shapeInfo(), y->specialBuffer(), y->specialShapeInfo(),
                                       z->buffer(), z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo(),
                                       dimension->bufferAsT<sd::LongType>(), dimension->lengthOf(),
                                       hTADShapeInfo, hTADOffsets, hTADShapeInfoZ, hTADOffsetsZ);

  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execPairwiseTransform(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y,
                           OpaqueNDArray z, void *extraParams) {
  try {
    NativeOpExecutioner::execPairwiseTransform(nullptr, opNum,
                                               x->bufferWithOffset(x->offset()),
                                               x->shapeInfo(),
                                               x->specialBufferWithOffset(x->offset()),
                                               x->specialShapeInfo(),
                                               y->bufferWithOffset(y->offset()),
                                               y->shapeInfo(),
                                               y->specialBufferWithOffset(y->offset()),
                                               y->specialShapeInfo(),
                                               z->bufferWithOffset(z->offset()),
                                               z->shapeInfo(),
                                               const_cast<void *>(z->specialBufferWithOffset(z->offset())),
                                               z->specialShapeInfo(),
                                               extraParams);
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execReduceFloat(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x,
                     void *extraParams, OpaqueNDArray z) {
  try {
    // Validate input pointers to prevent segfault
    if (x == nullptr || z == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("execReduceFloat: null pointer in input parameters");
      return;
    }
    if (x->shapeInfo() == nullptr || z->shapeInfo() == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("execReduceFloat: null shapeInfo in input arrays");
      return;
    }

    NativeOpExecutioner::execReduceFloatScalar(nullptr, opNum,
                                               x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                               extraParams,
                                               z->buffer(), z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo());
    checkAndCleanupCaches();
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execReduceSame(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x,
                    void *extraParams,OpaqueNDArray z) {
  try {
    // Validate input pointers to prevent segfault
    if (x == nullptr || z == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("execReduceSame: null pointer in input parameters");
      return;
    }
    if (x->shapeInfo() == nullptr || z->shapeInfo() == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("execReduceSame: null shapeInfo in input arrays");
      return;
    }

    NativeOpExecutioner::execReduceSameScalar(nullptr, opNum,
                                              x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                              extraParams,
                                              z->buffer(), z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo());
    checkAndCleanupCaches();
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execReduceBool(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams,
                    OpaqueNDArray z, OpaqueNDArray dimension) {
  try {
    // Validate input pointers to prevent segfault
    if (x == nullptr || z == nullptr || dimension == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("execReduceBool: null pointer in input parameters");
      return;
    }
    if (x->shapeInfo() == nullptr || z->shapeInfo() == nullptr || dimension->shapeInfo() == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("execReduceBool: null shapeInfo in input arrays");
      return;
    }

    // Removed unused TAD pack creation that was causing cache bloat and memory leaks
    // The NativeOpExecutioner::execReduceBool handles TAD operations internally
    NativeOpExecutioner::execReduceBool(nullptr, opNum,
                                        x->buffer(), x->shapeInfo(),
                                        x->specialBuffer(), x->specialShapeInfo(),
                                        extraParams,
                                        z->buffer(), z->shapeInfo(),
                                        z->specialBuffer(), z->specialShapeInfo(),
                                        dimension->bufferAsT<sd::LongType> (), dimension->lengthOf());
    checkAndCleanupCaches();
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execReduceLong(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams,
                    OpaqueNDArray z, OpaqueNDArray dimension) {
  try {
    // Validate input pointers to prevent segfault
    if (x == nullptr || z == nullptr || dimension == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("execReduceLong: null pointer in input parameters");
      return;
    }
    if (x->shapeInfo() == nullptr || z->shapeInfo() == nullptr || dimension->shapeInfo() == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("execReduceLong: null shapeInfo in input arrays");
      return;
    }

    // Removed unused TAD pack creation that was causing cache bloat and memory leaks
    // The NativeOpExecutioner::execReduceLong handles TAD operations internally
    NativeOpExecutioner::execReduceLong(nullptr, opNum,
                                        x->buffer(), x->shapeInfo(),
                                        x->specialBuffer(), x->specialShapeInfo(),
                                        extraParams,
                                        z->buffer(), z->shapeInfo(),
                                        z->specialBuffer(), z->specialShapeInfo(),
                                        dimension->bufferAsT<sd::LongType> (), dimension->lengthOf());
    checkAndCleanupCaches();
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execReduceFloat2(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x,void *extraParams,
                      OpaqueNDArray z, OpaqueNDArray dimension) {
  try {
    // Validate input pointers to prevent segfault
    if (x == nullptr || z == nullptr || dimension == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("execReduceFloat2: null pointer in input parameters");
      return;
    }
    if (x->shapeInfo() == nullptr || z->shapeInfo() == nullptr || dimension->shapeInfo() == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("execReduceFloat2: null shapeInfo in input arrays");
      return;
    }

    std::vector<sd::LongType>  dimensions(dimension->lengthOf());
    for(sd::LongType i = 0; i < dimension->lengthOf(); i++) {
      sd::LongType curr = dimension->e<sd::LongType>(i);
      if(curr < 0) {
        curr += x->rankOf();
      }
      dimensions[i] = curr;
    }
    const sd::LongType *zShapeInfoH = z->shapeInfo();
    const sd::LongType *zShapeInfoD = z->specialShapeInfo();

    if (shape::rank(x->shapeInfo()) - dimension->lengthOf() != shape::rank(z->shapeInfo()) && z->lengthOf() != 1) {
      auto zPack = sd::ConstantShapeHelper::getInstance().createShapeInfoWithNoUnitiesForReduce(z->shapeInfo(), &dimensions);
      zShapeInfoH = reinterpret_cast<sd::LongType const *>(zPack->primary());
      zShapeInfoD = reinterpret_cast<sd::LongType const *>(zPack->special());
    }

    std::vector<sd::LongType> *dims = (z->lengthOf() != 1) ?
                                  sd::ShapeUtils::evalDimsForReduceOp(shape::rank(x->shapeInfo()), &dimensions) :
                                  new std::vector<sd::LongType>();

    NativeOpExecutioner::execReduceFloat(nullptr, opNum,
                                         x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                         extraParams,
                                         z->buffer(), zShapeInfoH, z->specialBuffer(), zShapeInfoD,
                                         dims->data(), dims->size());

    delete dims;

    checkAndCleanupCaches();

  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execReduceBool2(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x,
                     void *extraParams,
                     OpaqueNDArray z, OpaqueNDArray dimension) {
  try {
    // Validate input pointers to prevent segfault
    if (x == nullptr || z == nullptr || dimension == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("execReduceBool2: null pointer in input parameters");
      return;
    }
    if (x->shapeInfo() == nullptr || z->shapeInfo() == nullptr || dimension->shapeInfo() == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("execReduceBool2: null shapeInfo in input arrays");
      return;
    }

    std::vector<sd::LongType> dimensions(dimension->lengthOf());
    for(sd::LongType i = 0; i < dimension->lengthOf(); i++) {
      sd::LongType curr = dimension->e<sd::LongType>(i);
      if(curr < 0) {
        curr += x->rankOf();
      }
      dimensions[i] = curr;
    }

    const sd::LongType *zShapeInfoH = z->shapeInfo();
    const sd::LongType *zShapeInfoD = z->specialShapeInfo();

    if (shape::rank(x->shapeInfo()) - dimension->lengthOf() != shape::rank(z->shapeInfo())) {
      auto zPack = sd::ConstantShapeHelper::getInstance().createShapeInfoWithNoUnitiesForReduce(z->shapeInfo(), &dimensions);
      zShapeInfoH = reinterpret_cast<sd::LongType const *>(zPack->primary());
      zShapeInfoD = reinterpret_cast<sd::LongType const *>(zPack->special());
    }

    std::vector<sd::LongType> *dims = (z->lengthOf() != 1) ?
                                  sd::ShapeUtils::evalDimsForReduceOp(shape::rank(x->shapeInfo()), &dimensions) :
                                  new std::vector<sd::LongType>();

    NativeOpExecutioner::execReduceBool(nullptr, opNum,
                                        x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                        extraParams,
                                        z->buffer(), zShapeInfoH, z->specialBuffer(), zShapeInfoD,
                                        dims->data(), dims->size());

    delete dims;

    checkAndCleanupCaches();

  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execReduceSame2(sd::Pointer *extraPointers, int opNum,
                     OpaqueNDArray x,void *extraParams,
                     OpaqueNDArray z, OpaqueNDArray dimension) {
  try {
    // Validate input pointers to prevent segfault
    if (x == nullptr || z == nullptr || dimension == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("execReduceSame2: null pointer in input parameters");
      return;
    }
    if (x->shapeInfo() == nullptr || z->shapeInfo() == nullptr || dimension->shapeInfo() == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("execReduceSame2: null shapeInfo in input arrays");
      return;
    }

    std::vector<sd::LongType> dimensions(dimension->lengthOf());
    for(sd::LongType i = 0; i < dimension->lengthOf(); i++) {
      sd::LongType curr = dimension->e<sd::LongType>(i);
      if(curr < 0) {
        curr += x->rankOf();
      }
      dimensions[i] = curr;
    }

    const sd::LongType *zShapeInfoH = z->shapeInfo();
    const sd::LongType *zShapeInfoD = z->specialShapeInfo();

    if (shape::rank(x->shapeInfo()) - dimension->lengthOf() != shape::rank(z->shapeInfo()) && z->lengthOf() != 1) {
      auto zPack = sd::ConstantShapeHelper::getInstance().createShapeInfoWithNoUnitiesForReduce(z->shapeInfo(), &dimensions);
      zShapeInfoH = reinterpret_cast<sd::LongType const *>(zPack->primary());
      zShapeInfoD = reinterpret_cast<sd::LongType const *>(zPack->special());
    }

    std::vector<sd::LongType> *dims = (z->lengthOf() != 1) ?
                                  sd::ShapeUtils::evalDimsForReduceOp(shape::rank(x->shapeInfo()), &dimensions) :
                                  new std::vector<sd::LongType>();

    NativeOpExecutioner::execReduceSame(nullptr, opNum,
                                        x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                        extraParams,
                                        z->buffer(), zShapeInfoH, z->specialBuffer(), zShapeInfoD,
                                        dims->data(), dims->size());

    delete dims;

    checkAndCleanupCaches();

  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execReduceLong2(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x,
                     void *extraParams,
                     OpaqueNDArray z, OpaqueNDArray dimension) {
  try {
    // Validate input pointers to prevent segfault
    if (x == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("execReduceLong2: input array x is null");
      return;
    }
    if (z == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("execReduceLong2: output array z is null");
      return;
    }
    if (dimension == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("execReduceLong2: dimension array is null");
      return;
    }

    if (x->shapeInfo() == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("execReduceLong2: input array x has null shapeInfo");
      return;
    }
    if (z->shapeInfo() == nullptr) {
      sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
      sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage("execReduceLong2: output array z has null shapeInfo");
      return;
    }

    std::vector<sd::LongType> dimensions(dimension->lengthOf());
    for (sd::LongType i = 0; i < dimension->lengthOf(); i++) {
      sd::LongType curr = dimension->e<sd::LongType>(i);
      if (curr < 0) {
        curr += x->rankOf();
      }
      dimensions[i] = curr;
    }

    const sd::LongType *zShapeInfoH = z->shapeInfo();
    const sd::LongType *zShapeInfoD = z->specialShapeInfo();

    if (shape::rank(x->shapeInfo()) - dimension->lengthOf() != shape::rank(z->shapeInfo()) && z->lengthOf() != 1) {
      auto zPack = sd::ConstantShapeHelper::getInstance().createShapeInfoWithNoUnitiesForReduce(z->shapeInfo(), &dimensions);
      zShapeInfoH = reinterpret_cast<sd::LongType const *>(zPack->primary());
      zShapeInfoD = reinterpret_cast<sd::LongType const *>(zPack->special());
    }

    std::vector<sd::LongType> *dims = (z->lengthOf() != 1) ?
                                  sd::ShapeUtils::evalDimsForReduceOp(shape::rank(x->shapeInfo()), &dimensions) :
                                  new std::vector<sd::LongType>();

    NativeOpExecutioner::execReduceLong(nullptr, opNum,
                                        x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                        extraParams,
                                        z->buffer(), zShapeInfoH, z->specialBuffer(), zShapeInfoD,
                                        dims->data(), dims->size());

    delete dims;

    checkAndCleanupCaches();

  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}


void execReduce3Tad(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams,OpaqueNDArray y,
                    OpaqueNDArray z, OpaqueNDArray dimension) {
  try {
    auto tadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(x->shapeInfo(),
                                                                     dimension->bufferAsT<sd::LongType>(),
                                                                     dimension->lengthOf());

    auto hTADShapeInfo = tadPack->primaryShapeInfo();
    auto hTADOffsets = tadPack->primaryOffsets();

    NativeOpExecutioner::execReduce3TAD(nullptr, opNum,
                                        x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                        extraParams,
                                        y->buffer(), y->shapeInfo(), y->specialBuffer(), y->specialShapeInfo(),
                                        z->buffer(), z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo(),
                                        dimension->bufferAsT<sd::LongType>(), dimension->lengthOf(),
                                        hTADShapeInfo, hTADOffsets, nullptr, nullptr);

    checkAndCleanupCaches();

  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execScalar(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z,
                OpaqueNDArray scalar, void *extraParams) {
  try {
    NativeOpExecutioner::execScalar(nullptr, opNum,
                                    x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                    z->buffer(), z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo(),
                                    scalar->buffer(), scalar->shapeInfo(), scalar->specialBuffer(), scalar->specialShapeInfo(),
                                    extraParams);
    checkAndCleanupCaches();
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execScalarBool(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z,
                    OpaqueNDArray scalar, void *extraParams) {
  try {
    NativeOpExecutioner::execScalarBool(nullptr, opNum,
                                        x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                        z->buffer(), z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo(),
                                        scalar->buffer(), scalar->shapeInfo(), scalar->specialBuffer(), scalar->specialShapeInfo(),
                                        extraParams);
    checkAndCleanupCaches();
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execSummaryStatsScalar(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x,
                            void *extraParams,
                            OpaqueNDArray z,  bool biasCorrected) {
  try {
    NativeOpExecutioner::execSummaryStatsScalar(nullptr, opNum,
                                                x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                                extraParams,
                                                z->buffer(), z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo(),
                                                biasCorrected);
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execSummaryStats(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x,
                      OpaqueNDArray z, void *extraParams, bool biasCorrected) {
  try {
    NativeOpExecutioner::execSummaryStats(nullptr, opNum,
                                          x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                          extraParams,
                                          z->buffer(), z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo(),
                                          biasCorrected);
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execSummaryStatsTad(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x,
                         void *extraParams,OpaqueNDArray z, OpaqueNDArray dimension,
                         bool biasCorrected) {
  try {
    if (x->isEmpty()) {
      // ConstantTadHelper::tadForDimensions throws "Cannot create TADs for empty array"
      // unconditionally -- that guard must stay intact. The n==0 identity for both
      // variance and standard deviation is NaN regardless of biasCorrected (see
      // SummaryStatsData::variance/varianceBiasCorrected), so write it directly to every
      // output element instead of ever building a TAD pack. This is the legacy JNI path
      // reached by Nd4j.exec(new Variance/StandardDeviation(x, z, ..., dims)) via
      // NativeOpExecutioner.java's execSummaryStatsTad call -- distinct from (and in
      // addition to) the SameDiff/declarable LegacyStatsOp.cpp wrapper.
      double nanValue = std::numeric_limits<double>::quiet_NaN();
      z->assign(nanValue);
    } else {
      auto tadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(x->shapeInfo(),
                                                                       dimension->bufferAsT<sd::LongType>(),
                                                                       dimension->lengthOf());

      NativeOpExecutioner::execSummaryStats(nullptr, opNum,
                                            x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                            extraParams,
                                            z->buffer(), z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo(),
                                            dimension->bufferAsT<sd::LongType>(), dimension->lengthOf(),
                                            tadPack->primaryShapeInfo(), tadPack->primaryOffsets(),
                                            biasCorrected);
    }
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execTransformFloat(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x,  void *extraParams,OpaqueNDArray z) {
  try {
    NativeOpExecutioner::execTransformFloat(nullptr, opNum, x->buffer(), x->shapeInfo(), x->specialBuffer(),
                                            x->specialShapeInfo(), z->buffer(), z->shapeInfo(), z->specialBuffer(),
                                            z->specialShapeInfo(), extraParams);
    checkAndCleanupCaches();
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execTransformSame(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x,void *extraParams, OpaqueNDArray z) {
  try {
    NativeOpExecutioner::execTransformSame(nullptr, opNum,
                                           x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                           z->buffer(), z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo(),
                                           extraParams, nullptr, nullptr);
    checkAndCleanupCaches();
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execTransformBool(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x,void *extraParams, OpaqueNDArray z) {
  try {
    NativeOpExecutioner::execTransformBool(nullptr, opNum, x->buffer(), x->shapeInfo(), x->specialBuffer(),
                                           x->specialShapeInfo(), z->buffer(), z->shapeInfo(), z->specialBuffer(),
                                           z->specialShapeInfo(), extraParams);
    checkAndCleanupCaches();
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execTransformAny(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x,void *extraParams, OpaqueNDArray z) {
  try {
    NativeOpExecutioner::execTransformAny(nullptr, opNum, x->buffer(), x->shapeInfo(), x->specialBuffer(),
                                          x->specialShapeInfo(), z->buffer(), z->shapeInfo(), z->specialBuffer(),
                                          z->specialShapeInfo(), extraParams, false);
    checkAndCleanupCaches();
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execTransformStrict(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x,void *extraParams, OpaqueNDArray z) {
  try {
    NativeOpExecutioner::execTransformStrict(nullptr, opNum, x->buffer(), x->shapeInfo(), x->specialBuffer(),
                                             x->specialShapeInfo(), z->buffer(), z->shapeInfo(), z->specialBuffer(),
                                             z->specialShapeInfo(), extraParams);
    checkAndCleanupCaches();
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execReduce3All(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y, OpaqueNDArray z, OpaqueNDArray dimension, void *extraParams) {
  try {
    NativeOpExecutioner::execReduce3All(nullptr, opNum,
                                        x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                        extraParams,
                                        y->buffer(), y->shapeInfo(), y->specialBuffer(), y->specialShapeInfo(),
                                        z->buffer(), z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo(),
                                        dimension->bufferAsT<sd::LongType>(), dimension->lengthOf(),
                                        nullptr, nullptr, nullptr, nullptr);
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execRandom(sd::Pointer *extraPointers, int opNum, sd::Pointer state, OpaqueNDArray z,
                void *extraArguments) {
  try {
    NativeOpExecutioner::execRandom(nullptr, opNum, state,
                                    z->buffer(), z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo(),
                                    extraArguments);
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execRandom3(sd::Pointer *extraPointers, int opNum, sd::Pointer state, OpaqueNDArray x, OpaqueNDArray y, OpaqueNDArray z,
                 void *extraArguments) {
  try {
    NativeOpExecutioner::execRandom(nullptr, opNum, state,
                                    x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                    y->buffer(), y->shapeInfo(), y->specialBuffer(), y->specialShapeInfo(),
                                    z->buffer(), z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo(),
                                    extraArguments);
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execScalarTad(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z,
                   OpaqueNDArray scalar,void *extraParams, OpaqueNDArray dimension) {
  try {
    auto tadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(x->shapeInfo(),
                                                                     dimension->bufferAsT<sd::LongType>(),
                                                                     dimension->lengthOf());
    // z's TADs follow z's own strides, which need not match x's.
    auto zTadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(z->shapeInfo(),
                                                                      dimension->bufferAsT<sd::LongType>(),
                                                                      dimension->lengthOf());

    NativeOpExecutioner::execScalar(nullptr, opNum,
                                    x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                    extraParams,
                                    z->buffer(), z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo(),
                                    scalar->buffer(), scalar->shapeInfo(), scalar->specialBuffer(), scalar->specialShapeInfo(),
                                    dimension->bufferAsT<sd::LongType>(), dimension->lengthOf(),
                                    tadPack->primaryShapeInfo(), tadPack->primaryOffsets(),
                                    zTadPack->primaryShapeInfo(), zTadPack->primaryOffsets());
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

void execScalarBoolTad(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z,
                       OpaqueNDArray scalar, void *extraParams,OpaqueNDArray dimension) {
  try {
    auto tadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(x->shapeInfo(),
                                                                     dimension->bufferAsT<sd::LongType>(),
                                                                     dimension->lengthOf());
    // z's TADs follow z's own strides, which need not match x's.
    auto zTadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(z->shapeInfo(),
                                                                      dimension->bufferAsT<sd::LongType>(),
                                                                      dimension->lengthOf());

    NativeOpExecutioner::execScalarBool(nullptr, opNum,
                                        x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                        extraParams,
                                        z->buffer(), z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo(),
                                        scalar->buffer(), scalar->shapeInfo(), scalar->specialBuffer(), scalar->specialShapeInfo(),
                                        dimension->bufferAsT<sd::LongType>(), dimension->lengthOf(),
                                        tadPack->primaryShapeInfo(), tadPack->primaryOffsets(),
                                        zTadPack->primaryShapeInfo(), zTadPack->primaryOffsets());
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}


void execPairwiseTransformBool(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y,
                               void *extraParams,OpaqueNDArray z) {
  try {
    NativeOpExecutioner::execPairwiseBoolTransform(nullptr, opNum,
                                                   x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                                   y->buffer(), y->shapeInfo(), y->specialBuffer(), y->specialShapeInfo(),
                                                   z->buffer(), z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo(),
                                                   extraParams);
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}




void execRandom2(sd::Pointer *extraPointers, int opNum, sd::Pointer state,
                 OpaqueNDArray x, OpaqueNDArray z, void *extraArguments) {
  try {
    NativeOpExecutioner::execRandom(nullptr, opNum, state,
                                    x->buffer(), x->shapeInfo(), x->specialBuffer(), x->specialShapeInfo(),
                                    z->buffer(), z->shapeInfo(), z->specialBuffer(), z->specialShapeInfo(),
                                    extraArguments);
  } catch (std::exception &e) {
   sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
   sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}
