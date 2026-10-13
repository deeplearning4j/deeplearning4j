/* ******************************************************************************
 * Copyright (c) 2015-2026 The Eclipse Foundation.
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <execution/LaunchContext.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/ShapeUtils.h>
#include <helpers/shape.h>
#include <legacy/NativeOps.h>
#include <legacy/vulkan/VulkanLegacyExecutor.h>
#include <system/Environment.h>

// Operands go in as NDArrays: a Vulkan device pointer cannot carry a view's
// offset, so the raw NativeOpExecutioner ABI would address element zero.
using sd::graph::VulkanLegacyOpFamily;
using sd::graph::executeVulkanLegacyBroadcast;
using sd::graph::executeVulkanLegacyPairwise;
using sd::graph::executeVulkanLegacyReduce;
using sd::graph::executeVulkanLegacyReduce3;
using sd::graph::executeVulkanLegacyScalar;
using sd::graph::executeVulkanLegacyTransform;
using sd::graph::vulkanLegacyTensor;

void execPairwiseTransform(sd::Pointer *extraPointers, int opNum,
                           OpaqueNDArray x, OpaqueNDArray y, OpaqueNDArray z,
                           void *extraParams) {
  try {
    x->prepareSpecialUse({z}, {x, y});

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyPairwise(lc, VulkanLegacyOpFamily::PAIRWISE, opNum, vulkanLegacyTensor(x), vulkanLegacyTensor(y),
                                vulkanLegacyTensor(z), extraParams);

    x->registerSpecialUse({z}, {x, y});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
        e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execPairwiseTransformBool(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y, void *extraParams, OpaqueNDArray z) {
  try {
    x->prepareSpecialUse({z}, {x, y});

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyPairwise(lc, VulkanLegacyOpFamily::PAIRWISE_BOOL, opNum, vulkanLegacyTensor(x),
                                vulkanLegacyTensor(y), vulkanLegacyTensor(z), extraParams);

    x->registerSpecialUse({z}, {x, y});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execSummaryStatsScalar(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z, bool biasCorrected) {
  try {
    x->prepareSpecialUse({z}, {x});

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyReduce(lc, VulkanLegacyOpFamily::SUMMARY_STATS, opNum, vulkanLegacyTensor(x),
                              extraParams, vulkanLegacyTensor(z), nullptr, 0, &biasCorrected);

    x->registerSpecialUse({z}, {x});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execSummaryStatsTad(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z,
                         OpaqueNDArray dimension, bool biasCorrected) {
  try {
    x->prepareSpecialUse({z}, {x});
    dimension->preparePrimaryUse({}, {dimension});

    auto dimensionData = dimension != nullptr ? reinterpret_cast<sd::LongType *>(dimension->buffer()) : nullptr;
    int dimensionLength = static_cast<int>(shape::length(dimension->shapeInfo()));

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyReduce(lc, VulkanLegacyOpFamily::SUMMARY_STATS, opNum, vulkanLegacyTensor(x),
                              extraParams, vulkanLegacyTensor(z), dimensionData, dimensionLength,
                              &biasCorrected);

    x->registerSpecialUse({z}, {x});
    dimension->registerSpecialUse({}, {dimension});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execBroadcastBool(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y, OpaqueNDArray z, void *extraParams, OpaqueNDArray dimension) {
  try {
    x->prepareSpecialUse({z}, {x, y, dimension});

    auto dimensionBuffer = dimension != nullptr ? reinterpret_cast<sd::LongType *>(dimension->buffer()) : nullptr;
    sd::LongType dimensionLength = static_cast<sd::LongType>(shape::length(dimension->shapeInfo()));

    // The Vulkan kernel derives its indexing from the operand shapes and
    // dimensions, so it takes none of the CUDA TAD caches in extraPointers.
    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyBroadcast(lc, VulkanLegacyOpFamily::BROADCAST_BOOL, opNum, vulkanLegacyTensor(x),
                                 vulkanLegacyTensor(y), vulkanLegacyTensor(z), extraParams,
                                 dimensionBuffer, dimensionLength, nullptr, nullptr, nullptr,
                                 nullptr);

    x->registerSpecialUse({z}, {x, y, dimension});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execBroadcast(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y, OpaqueNDArray z, void *extraParams, OpaqueNDArray dimension) {
  try {
    x->prepareSpecialUse({z}, {x, y, dimension});

    auto dimensionBuffer = dimension != nullptr ? reinterpret_cast<sd::LongType *>(dimension->buffer()) : nullptr;
    sd::LongType dimensionLength = static_cast<sd::LongType>(shape::length(dimension->shapeInfo()));

    // The Vulkan kernel derives its indexing from the operand shapes and
    // dimensions, so it takes none of the CUDA TAD caches in extraPointers.
    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyBroadcast(lc, VulkanLegacyOpFamily::BROADCAST, opNum, vulkanLegacyTensor(x),
                                 vulkanLegacyTensor(y), vulkanLegacyTensor(z), nullptr, dimensionBuffer,
                                 dimensionLength, nullptr, nullptr, nullptr, nullptr);

    x->registerSpecialUse({z}, {x, y, dimension});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execScalarBool(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z, OpaqueNDArray scalar, void *extraParams) {
  try {
    x->prepareSpecialUse({z}, {x, scalar});

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyScalar(lc, VulkanLegacyOpFamily::SCALAR_BOOL, opNum, vulkanLegacyTensor(x),
                              vulkanLegacyTensor(scalar), vulkanLegacyTensor(z), extraParams, nullptr, 0,
                              nullptr, nullptr, nullptr, nullptr);

    x->registerSpecialUse({z}, {x, scalar});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execScalarBoolTad(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z, OpaqueNDArray scalar, void *extraParams, OpaqueNDArray dimension) {
  try {
    x->prepareSpecialUse({z}, {x, scalar});
    dimension->preparePrimaryUse({}, {dimension});

    auto dim = dimension != nullptr ? reinterpret_cast<sd::LongType *>(dimension->buffer()) : nullptr;
    sd::LongType dimensionLength = static_cast<sd::LongType>(shape::length(dimension->shapeInfo()));

    auto xTadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(x->shapeInfo(), dim, dimensionLength);
    auto xTadShapeInfo = xTadPack->specialShapeInfo();
    auto xOffsets = xTadPack->specialOffsets();

    auto zTadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(z->shapeInfo(), dim, dimensionLength);
    auto zTadShapeInfo = zTadPack->specialShapeInfo();
    auto zOffsets = zTadPack->specialOffsets();

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyScalar(lc, VulkanLegacyOpFamily::SCALAR_BOOL, opNum, vulkanLegacyTensor(x),
                              vulkanLegacyTensor(scalar), vulkanLegacyTensor(z), extraParams, dim,
                              dimensionLength, xTadShapeInfo, xOffsets, zTadShapeInfo,
                              zOffsets);

    x->registerSpecialUse({z}, {x, scalar});
    dimension->registerSpecialUse({}, {dimension});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execScalar(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z, OpaqueNDArray scalar, void *extraParams) {
  try {
    x->prepareSpecialUse({z}, {x, scalar});

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyScalar(lc, VulkanLegacyOpFamily::SCALAR, opNum, vulkanLegacyTensor(x), vulkanLegacyTensor(scalar),
                              vulkanLegacyTensor(z), extraParams, nullptr, 0, nullptr, nullptr,
                              nullptr, nullptr);

    x->registerSpecialUse({z}, {x, scalar});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execScalarTad(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z, OpaqueNDArray scalar, void *extraParams, OpaqueNDArray dimension) {
  try {
    x->prepareSpecialUse({z}, {x, scalar});
    dimension->preparePrimaryUse({}, {dimension});

    auto dimensionPtr = dimension != nullptr ? reinterpret_cast<sd::LongType *>(dimension->buffer()) : nullptr;
    sd::LongType dimensionLength = static_cast<sd::LongType>(shape::length(dimension->shapeInfo()));

    auto xTadPack =
        sd::ConstantTadHelper::getInstance().tadForDimensions(x->shapeInfo(), dimensionPtr, dimensionLength);
    auto zTadPack =
        sd::ConstantTadHelper::getInstance().tadForDimensions(z->shapeInfo(), dimensionPtr, dimensionLength);

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyScalar(lc, VulkanLegacyOpFamily::SCALAR, opNum, vulkanLegacyTensor(x), vulkanLegacyTensor(scalar),
                              vulkanLegacyTensor(z), extraParams, dimensionPtr, dimensionLength,
                              xTadPack->specialShapeInfo(), xTadPack->specialOffsets(),
                              zTadPack->specialShapeInfo(), zTadPack->specialOffsets());

    x->registerSpecialUse({z}, {x, scalar});
    dimension->registerSpecialUse({}, {dimension});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execReduceFloat(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) {
  try {
    x->prepareSpecialUse({z}, {x});

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyReduce(lc, VulkanLegacyOpFamily::REDUCE_FLOAT, opNum, vulkanLegacyTensor(x), extraParams,
                              vulkanLegacyTensor(z), nullptr, 0);

    x->registerSpecialUse({z}, {x});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execReduceFloat2(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z, OpaqueNDArray dimension) {
  try {
    x->prepareSpecialUse({z}, {x});
    dimension->preparePrimaryUse({}, {dimension});

    auto dimensionData = dimension != nullptr ? reinterpret_cast<sd::LongType *>(dimension->buffer()) : nullptr;
    sd::LongType dimensionLength = static_cast<sd::LongType>(shape::length(dimension->shapeInfo()));

    const auto zLen = shape::length(z->shapeInfo());

    std::vector<sd::LongType> dimensions(dimensionData, dimensionData + dimensionLength);

    bool isFullArrayReduce = (dimensionLength == 1 && (dimensions[0] == -1 || dimensions[0] == SD_MAX_INT));

    const sd::LongType *zShapeInfoH = z->shapeInfo();
    const sd::LongType *zShapeInfoD = z->specialShapeInfo();

    if (!isFullArrayReduce && shape::rank(x->shapeInfo()) - dimensionLength != shape::rank(z->shapeInfo()) && zLen != 1) {
      auto zPack = sd::ConstantShapeHelper::getInstance().createShapeInfoWithNoUnitiesForReduce(z->shapeInfo(), &dimensions);
      zShapeInfoH = reinterpret_cast<sd::LongType const *>(zPack->primary());
      zShapeInfoD = reinterpret_cast<sd::LongType const *>(zPack->special());
    }

    std::vector<sd::LongType> *dims =
        (zLen != 1 && !isFullArrayReduce) ? sd::ShapeUtils::evalDimsForReduceOp(shape::rank(x->shapeInfo()), &dimensions) : new std::vector<sd::LongType>();

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyReduce(lc, VulkanLegacyOpFamily::REDUCE_FLOAT, opNum, vulkanLegacyTensor(x), extraParams,
                              vulkanLegacyTensor(z, zShapeInfoH, zShapeInfoD), dims->data(),
                              dims->size());

    x->registerSpecialUse({z}, {x});
    delete dims;
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execReduceSame(sd::Pointer *extraPointers,
                    int opNum,
                    OpaqueNDArray x,
                    void *extraParams,
                    OpaqueNDArray z) {
  try {
    if (x == nullptr) {
      THROW_EXCEPTION("execReduceSame: input array x is null");
    }
    if (z == nullptr) {
      THROW_EXCEPTION("execReduceSame: output array z is null");
    }

    x->prepareSpecialUse({z}, {x});

    bool xIsEmpty = shape::isEmptyConst(x->shapeInfo());
    bool zIsEmpty = shape::isEmptyConst(z->shapeInfo());

    if (!xIsEmpty && x->specialBuffer() == nullptr) {
      std::string msg = "execReduceSame: input array x has no device buffer after sync. "
                        "Rank: " + std::to_string(shape::rank(x->shapeInfo())) +
                        ", length: " + std::to_string(shape::length(x->shapeInfo()));
      THROW_EXCEPTION(msg.c_str());
    }
    if (!zIsEmpty && z->specialBuffer() == nullptr) {
      std::string msg = "execReduceSame: output array z has no device buffer after sync. "
                        "Rank: " + std::to_string(shape::rank(z->shapeInfo())) +
                        ", length: " + std::to_string(shape::length(z->shapeInfo()));
      THROW_EXCEPTION(msg.c_str());
    }

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyReduce(lc, VulkanLegacyOpFamily::REDUCE_SAME, opNum, vulkanLegacyTensor(x), extraParams,
                              vulkanLegacyTensor(z), nullptr, 0);

    x->registerSpecialUse({z}, {x});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execReduceSame2(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z, OpaqueNDArray dimension) {
  try {
    x->prepareSpecialUse({z}, {x});
    dimension->preparePrimaryUse({}, {dimension});

    auto dimensionData = dimension != nullptr ? reinterpret_cast<sd::LongType *>(dimension->buffer()) : nullptr;
    sd::LongType dimensionLength = static_cast<sd::LongType>(shape::length(dimension->shapeInfo()));

    const auto zLen = shape::length(z->shapeInfo());

    std::vector<sd::LongType> dimensions(dimensionData, dimensionData + dimensionLength);

    bool isFullArrayReduce = (dimensionLength == 1 && (dimensions[0] == -1 || dimensions[0] == SD_MAX_INT));

    const sd::LongType *zShapeInfoH = z->shapeInfo();
    const sd::LongType *zShapeInfoD = z->specialShapeInfo();

    if (!isFullArrayReduce && shape::rank(x->shapeInfo()) - dimensionLength != shape::rank(z->shapeInfo()) && zLen != 1) {
      auto zPack = sd::ConstantShapeHelper::getInstance().createShapeInfoWithNoUnitiesForReduce(z->shapeInfo(), &dimensions);
      zShapeInfoH = reinterpret_cast<sd::LongType const *>(zPack->primary());
      zShapeInfoD = reinterpret_cast<sd::LongType const *>(zPack->special());
    }

    std::vector<sd::LongType> *dims =
        (zLen != 1 && !isFullArrayReduce) ? sd::ShapeUtils::evalDimsForReduceOp(shape::rank(x->shapeInfo()), &dimensions) : new std::vector<sd::LongType>();

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyReduce(lc, VulkanLegacyOpFamily::REDUCE_SAME, opNum, vulkanLegacyTensor(x), extraParams,
                              vulkanLegacyTensor(z, zShapeInfoH, zShapeInfoD), dims->data(),
                              dims->size());

    x->registerSpecialUse({z}, {x});

    delete dims;
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execReduceLong(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z, OpaqueNDArray dimension) {
  try {
    x->prepareSpecialUse({z}, {x});
    dimension->preparePrimaryUse({}, {dimension});

    auto dimensionData = dimension != nullptr ? reinterpret_cast<sd::LongType *>(dimension->buffer()) : nullptr;
    sd::LongType dimensionLength = static_cast<sd::LongType>(shape::length(dimension->shapeInfo()));

    const auto zLen = shape::length(z->shapeInfo());

    std::vector<sd::LongType> dimensions(dimensionData, dimensionData + dimensionLength);

    const sd::LongType *zShapeInfoH = z->shapeInfo();
    const sd::LongType *zShapeInfoD = z->specialShapeInfo();

    if (shape::rank(x->shapeInfo()) - dimensionLength != shape::rank(z->shapeInfo()) && zLen != 1) {
      auto zPack = sd::ConstantShapeHelper::getInstance().createShapeInfoWithNoUnitiesForReduce(z->shapeInfo(), &dimensions);
      zShapeInfoH = reinterpret_cast<sd::LongType const *>(zPack->primary());
      zShapeInfoD = reinterpret_cast<sd::LongType const *>(zPack->special());
    }

    std::vector<sd::LongType> *dims =
        (zLen != 1) ? sd::ShapeUtils::evalDimsForReduceOp(shape::rank(x->shapeInfo()), &dimensions) : new std::vector<sd::LongType>();

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyReduce(lc, VulkanLegacyOpFamily::REDUCE_LONG, opNum, vulkanLegacyTensor(x), extraParams,
                              vulkanLegacyTensor(z, zShapeInfoH, zShapeInfoD), dims->data(),
                              dims->size());

    x->registerSpecialUse({z}, {x});

    delete dims;
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execReduceBool(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z, OpaqueNDArray dimension) {
  try {
    x->prepareSpecialUse({z}, {x});
    dimension->preparePrimaryUse({}, {dimension});

    auto dimensionData = dimension != nullptr ? reinterpret_cast<sd::LongType *>(dimension->buffer()) : nullptr;
    sd::LongType dimensionLength = static_cast<sd::LongType>(shape::length(dimension->shapeInfo()));

    const auto zLen = shape::length(z->shapeInfo());

    std::vector<sd::LongType> dimensions(dimensionData, dimensionData + dimensionLength);

    const sd::LongType *zShapeInfoH = z->shapeInfo();
    const sd::LongType *zShapeInfoD = z->specialShapeInfo();

    if (shape::rank(x->shapeInfo()) - dimensionLength != shape::rank(z->shapeInfo()) && zLen != 1) {
      auto zPack = sd::ConstantShapeHelper::getInstance().createShapeInfoWithNoUnitiesForReduce(z->shapeInfo(), &dimensions);
      zShapeInfoH = reinterpret_cast<sd::LongType const *>(zPack->primary());
      zShapeInfoD = reinterpret_cast<sd::LongType const *>(zPack->special());
    }

    std::vector<sd::LongType> *dims =
        (zLen != 1) ? sd::ShapeUtils::evalDimsForReduceOp(shape::rank(x->shapeInfo()), &dimensions) : new std::vector<sd::LongType>();

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyReduce(lc, VulkanLegacyOpFamily::REDUCE_BOOL, opNum, vulkanLegacyTensor(x), extraParams,
                              vulkanLegacyTensor(z, zShapeInfoH, zShapeInfoD), dims->data(),
                              dims->size());

    x->registerSpecialUse({z}, {x});

    delete dims;
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execReduceLong2(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x,
                     void *extraParams, OpaqueNDArray z,
                     OpaqueNDArray dimension) {
  try {
    x->prepareSpecialUse({z}, {x});
    dimension->preparePrimaryUse({}, {dimension});

    auto dimensionData =
        dimension != nullptr
            ? reinterpret_cast<sd::LongType *>(dimension->buffer())
            : nullptr;
    sd::LongType dimensionLength =
        static_cast<sd::LongType>(shape::length(dimension->shapeInfo()));

    const auto zLen = shape::length(z->shapeInfo());

    std::vector<sd::LongType> dimensions(dimensionData,
                                         dimensionData + dimensionLength);

    bool isFullArrayReduce =
        (dimensionLength == 1 &&
         (dimensions[0] == -1 || dimensions[0] == SD_MAX_INT));

    const sd::LongType *zShapeInfoH = z->shapeInfo();
    const sd::LongType *zShapeInfoD = z->specialShapeInfo();

    if (!isFullArrayReduce &&
        shape::rank(x->shapeInfo()) - dimensionLength !=
            shape::rank(z->shapeInfo()) &&
        zLen != 1) {
      auto zPack = sd::ConstantShapeHelper::getInstance()
                       .createShapeInfoWithNoUnitiesForReduce(z->shapeInfo(),
                                                              &dimensions);
      zShapeInfoH =
          reinterpret_cast<sd::LongType const *>(zPack->primary());
      zShapeInfoD =
          reinterpret_cast<sd::LongType const *>(zPack->special());
    }

    std::vector<sd::LongType> *dims =
        (zLen != 1 && !isFullArrayReduce)
            ? sd::ShapeUtils::evalDimsForReduceOp(shape::rank(x->shapeInfo()),
                                                  &dimensions)
            : new std::vector<sd::LongType>();

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyReduce(lc, VulkanLegacyOpFamily::REDUCE_LONG, opNum, vulkanLegacyTensor(x), extraParams,
                              vulkanLegacyTensor(z, zShapeInfoH, zShapeInfoD), dims->data(),
                              dims->size());

    x->registerSpecialUse({z}, {x});

    delete dims;
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(
        e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execReduceBool2(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z, OpaqueNDArray dimension) {
  try {
    x->prepareSpecialUse({z}, {x});
    dimension->preparePrimaryUse({}, {dimension});

    auto dimensionData = dimension != nullptr ? reinterpret_cast<sd::LongType *>(dimension->buffer()) : nullptr;
    sd::LongType dimensionLength = static_cast<sd::LongType>(shape::length(dimension->shapeInfo()));

    const auto zLen = shape::length(z->shapeInfo());

    std::vector<sd::LongType> dimensions(dimensionData, dimensionData + dimensionLength);

    bool isFullArrayReduce = (dimensionLength == 1 && (dimensions[0] == -1 || dimensions[0] == SD_MAX_INT));

    const sd::LongType *zShapeInfoH = z->shapeInfo();
    const sd::LongType *zShapeInfoD = z->specialShapeInfo();

    if (!isFullArrayReduce && shape::rank(x->shapeInfo()) - dimensionLength != shape::rank(z->shapeInfo()) && zLen != 1) {
      auto zPack = sd::ConstantShapeHelper::getInstance().createShapeInfoWithNoUnitiesForReduce(z->shapeInfo(), &dimensions);
      zShapeInfoH = reinterpret_cast<sd::LongType const *>(zPack->primary());
      zShapeInfoD = reinterpret_cast<sd::LongType const *>(zPack->special());
    }

    std::vector<sd::LongType> *dims =
        (zLen != 1 && !isFullArrayReduce) ? sd::ShapeUtils::evalDimsForReduceOp(shape::rank(x->shapeInfo()), &dimensions) : new std::vector<sd::LongType>();

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyReduce(lc, VulkanLegacyOpFamily::REDUCE_BOOL, opNum, vulkanLegacyTensor(x), extraParams,
                              vulkanLegacyTensor(z, zShapeInfoH, zShapeInfoD), dims->data(),
                              dims->size());

    x->registerSpecialUse({z}, {x});

    delete dims;
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execIndexReduce(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z, OpaqueNDArray dimension) {
  try {
    x->prepareSpecialUse({z}, {x});

    dimension->preparePrimaryUse({}, {dimension});

    auto dimensionData = dimension != nullptr ? reinterpret_cast<sd::LongType *>(dimension->buffer()) : nullptr;
    sd::LongType dimensionLength = static_cast<sd::LongType>(shape::length(dimension->shapeInfo()));

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyReduce(lc, VulkanLegacyOpFamily::INDEX_REDUCE, opNum, vulkanLegacyTensor(x), extraParams,
                              vulkanLegacyTensor(z), dimensionData, dimensionLength);

    x->registerSpecialUse({z}, {x});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execIndexReduceScalar(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) {
  try {
    x->prepareSpecialUse({z}, {x});

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyReduce(lc, VulkanLegacyOpFamily::INDEX_REDUCE, opNum, vulkanLegacyTensor(x), extraParams,
                              vulkanLegacyTensor(z), nullptr, 0);

    x->registerSpecialUse({z}, {x});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execReduce3(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray y, OpaqueNDArray z) {
  try {
    x->prepareSpecialUse({z}, {x, y});

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyReduce3(lc, opNum, vulkanLegacyTensor(x), extraParams, vulkanLegacyTensor(y), vulkanLegacyTensor(z),
                               nullptr, 0);

    x->registerSpecialUse({z}, {x, y});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execReduce3Scalar(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray y, OpaqueNDArray z) {
  try {
    x->prepareSpecialUse({z}, {x, y});

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyReduce3(lc, opNum, vulkanLegacyTensor(x), extraParams, vulkanLegacyTensor(y), vulkanLegacyTensor(z),
                               nullptr, 0);

    x->registerSpecialUse({z}, {x, y});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execReduce3Tad(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray y, OpaqueNDArray z, OpaqueNDArray dimension) {
  try {
    x->prepareSpecialUse({z}, {x, y});
    dimension->preparePrimaryUse({}, {dimension});

    auto dim = dimension != nullptr ? reinterpret_cast<sd::LongType *>(dimension->buffer()) : nullptr;
    sd::LongType dimensionLength = static_cast<sd::LongType>(shape::length(dimension->shapeInfo()));

    auto lc = sd::LaunchContext::defaultContext();

    executeVulkanLegacyReduce3(lc, opNum, vulkanLegacyTensor(x), extraParams, vulkanLegacyTensor(y), vulkanLegacyTensor(z),
                               dim, dimensionLength);

    x->registerSpecialUse({z}, {x, y});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execReduce3All(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y, OpaqueNDArray z, OpaqueNDArray dimension, void *extraParams) {
  try {
    x->prepareSpecialUse({z}, {x, y, dimension});
    x->preparePrimaryUse({}, {dimension});

    auto dimensionPtr = dimension != nullptr ? reinterpret_cast<sd::LongType *>(dimension->buffer()) : nullptr;
    sd::LongType dimensionLength = static_cast<sd::LongType>(shape::length(dimension->shapeInfo()));

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyReduce3(lc, opNum, vulkanLegacyTensor(x), extraParams, vulkanLegacyTensor(y), vulkanLegacyTensor(z),
                               dimensionPtr, dimensionLength);

    x->registerSpecialUse({z}, {x, y});
  } catch (std::exception &e) {

    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execTransformSame(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) {
  try {
    x->prepareSpecialUse({z}, {x});

    auto tadShapeInfo = reinterpret_cast<sd::LongType *>(extraPointers != nullptr ? extraPointers[0] : nullptr);
    auto tadOffsets = reinterpret_cast<sd::LongType *>(extraPointers != nullptr ? extraPointers[1] : nullptr);

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyTransform(lc, VulkanLegacyOpFamily::TRANSFORM_SAME, opNum, vulkanLegacyTensor(x), vulkanLegacyTensor(z),
                                 extraParams, tadShapeInfo, tadOffsets);

    x->registerSpecialUse({z}, {x});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execTransformBool(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) {
  try {
    x->prepareSpecialUse({z}, {x});

    auto tadShapeInfo = reinterpret_cast<sd::LongType *>(extraPointers != nullptr ? extraPointers[0] : nullptr);
    auto tadOffsets = reinterpret_cast<sd::LongType *>(extraPointers != nullptr ? extraPointers[1] : nullptr);

    bool xEmpty = shape::isEmptyConst(x->shapeInfo());
    bool zEmpty = shape::isEmptyConst(z->shapeInfo());

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyTransform(lc, VulkanLegacyOpFamily::TRANSFORM_BOOL, opNum, vulkanLegacyTensor(x), vulkanLegacyTensor(z),
                                 extraParams);

    x->registerSpecialUse({z}, {x});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execTransformAny(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) {
  try {
    x->prepareSpecialUse({z}, {x});
    auto lc = sd::LaunchContext::defaultContext();

    executeVulkanLegacyTransform(lc, VulkanLegacyOpFamily::TRANSFORM_ANY, opNum, vulkanLegacyTensor(x), vulkanLegacyTensor(z),
                                 extraParams);

    x->registerSpecialUse({z}, {x});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execTransformStrict(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) {
  try {
    x->prepareSpecialUse({z}, {x});

    auto tadShapeInfo = reinterpret_cast<sd::LongType *>(extraPointers != nullptr ? extraPointers[10] : nullptr);
    auto tadOffsets = reinterpret_cast<sd::LongType *>(extraPointers != nullptr ? extraPointers[11] : nullptr);

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyTransform(lc, VulkanLegacyOpFamily::TRANSFORM_STRICT, opNum, vulkanLegacyTensor(x), vulkanLegacyTensor(z),
                                 extraParams);

    x->registerSpecialUse({z}, {x});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

////////////////////////////////////////////////////////////////////////
void execTransformFloat(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) {
  try {
    x->prepareSpecialUse({z}, {x});

    auto tadShapeInfo = reinterpret_cast<sd::LongType *>(extraPointers != nullptr ? extraPointers[10] : nullptr);
    auto tadOffsets = reinterpret_cast<sd::LongType *>(extraPointers != nullptr ? extraPointers[11] : nullptr);

    auto lc = sd::LaunchContext::defaultContext();
    executeVulkanLegacyTransform(lc, VulkanLegacyOpFamily::TRANSFORM_FLOAT, opNum, vulkanLegacyTensor(x), vulkanLegacyTensor(z),
                                 extraParams);

    x->registerSpecialUse({z}, {x});
  } catch (std::exception &e) {
    sd::LaunchContext::defaultContext()->errorReference()->setErrorCode(1);
    sd::LaunchContext::defaultContext()->errorReference()->setErrorMessage(e.what());
  }
}

