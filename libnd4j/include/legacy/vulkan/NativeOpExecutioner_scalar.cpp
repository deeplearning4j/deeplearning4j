/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <array/ArrayOptions.h>
#include <array/NDArray.h>
#include <array/ScalarOperandTypes.h>
#include <execution/vulkan/VulkanExecutionStream.h>
#include <graph/vulkan/VulkanMemoryPool.h>
#include <helpers/ConstantShapeHelper.h>
#include <legacy/NativeOpExecutioner.h>
#include <legacy/vulkan/VulkanLegacyExecutor.h>
#include <ops/ops.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace sd {
namespace {

graph::VulkanLegacyTensor inputTensor(const void* hostData, const void* deviceData,
                                      const sd::LongType* hostShapeInfo,
                                      const sd::LongType* deviceShapeInfo) {
  return {const_cast<void*>(hostData), const_cast<void*>(deviceData),
          hostShapeInfo, deviceShapeInfo};
}

graph::VulkanLegacyTensor outputTensor(void* hostData, void* deviceData,
                                       const sd::LongType* hostShapeInfo,
                                       const sd::LongType* deviceShapeInfo) {
  return {hostData, deviceData, hostShapeInfo, deviceShapeInfo};
}

void validateDerivedTadPair(const sd::LongType* tadShapeInfo,
                            const sd::LongType* tadOffsets,
                            const char* operand) {
  if ((tadShapeInfo == nullptr) != (tadOffsets == nullptr)) {
    std::string message =
        "Vulkan legacy scalar received incomplete derived TAD metadata for ";
    message += operand;
    THROW_EXCEPTION(message.c_str());
  }
  // TAD shape/offset buffers are derived backend indexing caches. The Vulkan
  // path reconstructs operation indexing from canonical operand shapes and
  // semantic dimensions, so these buffers are not transported or dereferenced.
}

void executeScalar(
    sd::LaunchContext* launchContext, int family,
    int opNum, const void* hX, const sd::LongType* hXShapeInfo,
    const void* dX, const sd::LongType* dXShapeInfo, void* hZ,
    const sd::LongType* hZShapeInfo, void* dZ,
    const sd::LongType* dZShapeInfo, const void* hScalars,
    const sd::LongType* hScalarShapeInfo, const void* dScalars,
    const sd::LongType* dScalarShapeInfo, void* extraParameters,
    const sd::LongType* dimensions, sd::LongType dimensionLength,
    const sd::LongType* tadShapeInfo, const sd::LongType* tadOffsets,
    const sd::LongType* tadShapeInfoZ, const sd::LongType* tadOffsetsZ) {
  graph::executeVulkanLegacyScalar(
      launchContext, family, opNum,
      inputTensor(hX, dX, hXShapeInfo, dXShapeInfo),
      inputTensor(hScalars, dScalars, hScalarShapeInfo, dScalarShapeInfo),
      outputTensor(hZ, dZ, hZShapeInfo, dZShapeInfo), extraParameters,
      dimensions, dimensionLength, tadShapeInfo, tadOffsets, tadShapeInfoZ,
      tadOffsetsZ);
}

}  // namespace

namespace graph {

void executeVulkanLegacyScalar(
    sd::LaunchContext* launchContext, int family, int opNum,
    const VulkanLegacyTensor& x, const VulkanLegacyTensor& scalars,
    const VulkanLegacyTensor& z, void* extraParameters,
    const sd::LongType* dimensions, sd::LongType dimensionLength,
    const sd::LongType* tadShapeInfo, const sd::LongType* tadOffsets,
    const sd::LongType* tadShapeInfoZ, const sd::LongType* tadOffsetsZ) {
  validateDerivedTadPair(tadShapeInfo, tadOffsets, "input");
  validateDerivedTadPair(tadShapeInfoZ, tadOffsetsZ, "output");
  if (dimensionLength < 0) {
    THROW_EXCEPTION("Vulkan legacy scalar received a negative dimension length");
  }

  // Fast eager fill path for dense scalar::CopyPws (e.g. NDArray::assign(0.0) /
  // assign(-1e9) during session setup and KV/state resets): uses hardware
  // vkCmdFillBuffer directly instead of recording & compiling a one-shot
  // VulkanSegmentRecorder + VulkanReplayHandle per call.
  if (family == LEGACY_SCALAR && opNum == sd::scalar::CopyPws && dimensionLength == 0 &&
      z.hostShapeInfo != nullptr && scalars.hostShapeInfo != nullptr &&
      !shape::isEmptyConst(z.hostShapeInfo) && !shape::isEmptyConst(scalars.hostShapeInfo) &&
      shape::length(scalars.hostShapeInfo) == 1) {
    const sd::DataType zDtype = sd::ArrayOptions::dataType(z.hostShapeInfo);
    const sd::DataType sDtype = sd::ArrayOptions::dataType(scalars.hostShapeInfo);
    const sd::LongType zLen = shape::length(z.hostShapeInfo);
    auto isContiguousAnyOrder = [](const sd::LongType* shapeInfo) -> bool {
      const int r = shape::rank(shapeInfo);
      if (r <= 0) return true;
      const sd::LongType* shp = shape::shapeOf(shapeInfo);
      const sd::LongType* str = shape::stride(shapeInfo);
      bool cOk = true;
      sd::LongType expected = 1;
      for (int d = r - 1; d >= 0; --d) {
        if (shp[d] > 1 && str[d] != expected) {
          cOk = false;
          break;
        }
        expected *= shp[d];
      }
      if (cOk) return true;
      expected = 1;
      for (int d = 0; d < r; ++d) {
        if (shp[d] > 1 && str[d] != expected) return false;
        expected *= shp[d];
      }
      return true;
    };
    const size_t elemBytes = sd::DataTypeUtils::sizeOf(zDtype);
    if (zDtype == sDtype && zLen > 0 && elemBytes > 0 && elemBytes <= 8 &&
        isContiguousAnyOrder(z.hostShapeInfo)) {
      const uint8_t* scalarBytes = nullptr;
      if (scalars.array != nullptr) {
        auto* sArr = const_cast<sd::NDArray*>(scalars.array);
        auto* sDb = sArr->dataBuffer();
        if (sDb != nullptr && sDb->isPrimaryActual() && sDb->primary() != nullptr) {
          const sd::LongType sElemOff = sArr->offset() + scalars.relativeElementOffset;
          if (sElemOff >= 0 &&
              static_cast<size_t>(sElemOff + 1) * elemBytes <= static_cast<size_t>(sDb->getLenInBytes())) {
            scalarBytes = static_cast<const uint8_t*>(sDb->primary()) + static_cast<size_t>(sElemOff) * elemBytes;
          }
        }
      } else if (scalars.hostData != nullptr && scalars.relativeElementOffset == 0) {
        scalarBytes = static_cast<const uint8_t*>(scalars.hostData);
      }

      if (scalarBytes != nullptr) {
        bool havePattern = false;
        uint32_t wordPattern = 0;
        if (elemBytes == 1) {
          wordPattern = static_cast<uint32_t>(scalarBytes[0]) * 0x01010101u;
          havePattern = true;
        } else if (elemBytes == 2) {
          uint16_t v16 = 0;
          std::memcpy(&v16, scalarBytes, 2);
          wordPattern = static_cast<uint32_t>(v16) | (static_cast<uint32_t>(v16) << 16u);
          havePattern = true;
        } else if (elemBytes == 4) {
          std::memcpy(&wordPattern, scalarBytes, 4);
          havePattern = true;
        } else if (elemBytes == 8) {
          uint32_t lo = 0;
          uint32_t hi = 0;
          std::memcpy(&lo, scalarBytes, 4);
          std::memcpy(&hi, scalarBytes + 4, 4);
          if (lo == hi) {
            wordPattern = lo;
            havePattern = true;
          }
        }

        if (havePattern) {
          void* dstDevice = nullptr;
          sd::LongType zElemOff = z.relativeElementOffset;
          auto* zArr = const_cast<sd::NDArray*>(z.array);
          if (zArr != nullptr) {
            auto* zDb = zArr->dataBuffer();
            if (zDb != nullptr) {
              if (zDb->special() == nullptr) zDb->allocateSpecial();
              dstDevice = zDb->special();
              zElemOff += zArr->offset();
            }
          } else {
            dstDevice = z.deviceData;
          }
          const VkDeviceSize dstByteOffset =
              zElemOff >= 0 ? static_cast<VkDeviceSize>(zElemOff) * elemBytes : 0;
          const VkDeviceSize fillBytes = static_cast<VkDeviceSize>(zLen) * elemBytes;
          if (dstDevice != nullptr && zElemOff >= 0 && (dstByteOffset & 3u) == 0 && (fillBytes & 3u) == 0) {
            VulkanAllocRecord dstRec{};
            if (VulkanMemoryPool::getInstance().queryRecord(dstDevice, dstRec)) {
              auto* stream = VulkanExecutionStream::currentOrDefault(dstRec.deviceId);
              if (stream != nullptr && stream->isActive() &&
                  stream->enqueueFillU32(dstDevice, wordPattern, fillBytes, dstByteOffset)) {
                if (zArr != nullptr && zArr->dataBuffer() != nullptr) {
                  zArr->dataBuffer()->writeSpecial();
                }
                return;
              }
            }
          }
        }
      }
    }
  }

  // Along dimensions, scalars[r] applies to TAD r of x. The scalars are one
  // dense C-order value per TAD, so viewing them at x's rank -- unit extents on
  // the TAD dimensions, x's extents elsewhere -- covers the same elements and
  // turns the operation into an ordinary broadcast of that view against x,
  // which the tuple's row program reads directly. If the caller passed a
  // strided or F-order scalars view, materialize a contiguous C-order copy so
  // the broadcast view reads scalars in their logical C order.
  auto isContiguousCOrder = [](const sd::LongType* shapeInfo) -> bool {
    const int r = shape::rank(shapeInfo);
    if (r <= 0) return true;
    const sd::LongType* shp = shape::shapeOf(shapeInfo);
    const sd::LongType* str = shape::stride(shapeInfo);
    sd::LongType expectedStride = 1;
    for (int d = r - 1; d >= 0; --d) {
      if (shp[d] > 1 && str[d] != expectedStride) return false;
      expectedStride *= shp[d];
    }
    return true;
  };
  VulkanLegacyTensor effectiveScalars = scalars;
  sd::NDArray* denseScalars = nullptr;
  if (dimensionLength > 0) {
    if (sd::scalar_operands::validateAlongDimension("Vulkan legacy scalar", x.hostShapeInfo,
                                                    scalars.hostShapeInfo, z.hostShapeInfo, dimensions,
                                                    dimensionLength) == 0) {
      return;
    }
    const int rank = shape::rank(x.hostShapeInfo);
    std::vector<sd::LongType> broadcastShape(shape::shapeOf(x.hostShapeInfo),
                                             shape::shapeOf(x.hostShapeInfo) + rank);
    for (sd::LongType index = 0; index < dimensionLength; ++index) {
      broadcastShape[dimensions[index] < 0 ? dimensions[index] + rank : dimensions[index]] = 1;
    }
    auto* view = sd::ConstantShapeHelper::getInstance().bufferForShapeInfo(
        sd::ArrayOptions::dataType(scalars.hostShapeInfo), 'c', broadcastShape);
    if (scalars.array != nullptr && !isContiguousCOrder(scalars.hostShapeInfo)) {
      denseScalars = new sd::NDArray(const_cast<sd::NDArray*>(scalars.array)->dup('c'));
      effectiveScalars = vulkanLegacyTensor(denseScalars, view->primary(), view->special());
    } else {
      effectiveScalars.hostShapeInfo = view->primary();
      effectiveScalars.deviceShapeInfo = view->special();
    }
  }

  VulkanLegacyInvocation invocation(family, opNum);
  invocation.inputs.emplace_back(x);
  invocation.inputs.emplace_back(effectiveScalars);
  invocation.outputs.emplace_back(z);
  // extraParams is allocated by the caller to match X's dtype (the Scalar
  // family's "y" operand is a genuine NDArray here, not an extraParams slot).
  appendVulkanLegacyFloatingArguments(
      family, opNum, extraParameters,
      sd::ArrayOptions::dataType(x.hostShapeInfo), invocation);
  try {
    requireVulkanLegacyExecution(launchContext, invocation);
  } catch (...) {
    delete denseScalars;
    throw;
  }
  delete denseScalars;
}

}  // namespace graph

void NativeOpExecutioner::execScalar(
    sd::LaunchContext* lc, int opNum, const void* hX,
    const sd::LongType* hXShapeInfo, const void* dX,
    const sd::LongType* dXShapeInfo, void* hZ,
    const sd::LongType* hZShapeInfo, void* dZ,
    const sd::LongType* dZShapeInfo, const void* hScalar,
    const sd::LongType* hScalarShapeInfo, const void* dScalar,
    const sd::LongType* dScalarShapeInfo, void* extraParams,
    bool allowParallelism) {
  (void)allowParallelism;
  executeScalar(
      lc, graph::LEGACY_SCALAR, opNum, hX, hXShapeInfo, dX,
      dXShapeInfo, hZ, hZShapeInfo, dZ, dZShapeInfo, hScalar,
      hScalarShapeInfo, dScalar, dScalarShapeInfo, extraParams, nullptr, 0,
      nullptr, nullptr, nullptr, nullptr);
}

void NativeOpExecutioner::execScalarBool(
    sd::LaunchContext* lc, int opNum, const void* hX,
    const sd::LongType* hXShapeInfo, const void* dX,
    const sd::LongType* dXShapeInfo, void* hZ,
    const sd::LongType* hZShapeInfo, void* dZ,
    const sd::LongType* dZShapeInfo, const void* hScalar,
    const sd::LongType* hScalarShapeInfo, const void* dScalar,
    const sd::LongType* dScalarShapeInfo, void* extraParams,
    bool allowParallelism) {
  (void)allowParallelism;
  executeScalar(
      lc, graph::LEGACY_SCALAR_BOOL, opNum, hX, hXShapeInfo,
      dX, dXShapeInfo, hZ, hZShapeInfo, dZ, dZShapeInfo, hScalar,
      hScalarShapeInfo, dScalar, dScalarShapeInfo, extraParams, nullptr, 0,
      nullptr, nullptr, nullptr, nullptr);
}

void NativeOpExecutioner::execScalarInt(
    sd::LaunchContext* lc, int opNum, const void* hX,
    const sd::LongType* hXShapeInfo, const void* dX,
    const sd::LongType* dXShapeInfo, void* hZ,
    const sd::LongType* hZShapeInfo, void* dZ,
    const sd::LongType* dZShapeInfo, const void* hScalar,
    const sd::LongType* hScalarShapeInfo, const void* dScalar,
    const sd::LongType* dScalarShapeInfo, void* extraParams,
    bool allowParallelism) {
  (void)allowParallelism;
  executeScalar(
      lc, graph::LEGACY_SCALAR_INT, opNum, hX, hXShapeInfo, dX,
      dXShapeInfo, hZ, hZShapeInfo, dZ, dZShapeInfo, hScalar,
      hScalarShapeInfo, dScalar, dScalarShapeInfo, extraParams, nullptr, 0,
      nullptr, nullptr, nullptr, nullptr);
}

void NativeOpExecutioner::execScalar(
    sd::LaunchContext* lc, int opNum, const void* hX,
    const sd::LongType* hXShapeInfo, const void* dX,
    const sd::LongType* dXShapeInfo, void* extraParams, void* hZ,
    const sd::LongType* hZShapeInfo, void* dZ,
    const sd::LongType* dZShapeInfo, const void* hScalars,
    const sd::LongType* hScalarShapeInfo, const void* dScalars,
    const sd::LongType* dScalarShapeInfo, sd::LongType* dimension,
    sd::LongType dimensionLength, const sd::LongType* tadShapeInfo,
    const sd::LongType* tadOffsets, const sd::LongType* tadShapeInfoZ,
    const sd::LongType* tadOffsetsZ) {
  executeScalar(
      lc, graph::LEGACY_SCALAR, opNum, hX, hXShapeInfo, dX,
      dXShapeInfo, hZ, hZShapeInfo, dZ, dZShapeInfo, hScalars,
      hScalarShapeInfo, dScalars, dScalarShapeInfo, extraParams, dimension,
      dimensionLength, tadShapeInfo, tadOffsets, tadShapeInfoZ, tadOffsetsZ);
}

void NativeOpExecutioner::execScalarBool(
    sd::LaunchContext* lc, int opNum, const void* hX,
    const sd::LongType* hXShapeInfo, const void* dX,
    const sd::LongType* dXShapeInfo, void* extraParams, void* hZ,
    const sd::LongType* hZShapeInfo, void* dZ,
    const sd::LongType* dZShapeInfo, const void* hScalars,
    const sd::LongType* hScalarShapeInfo, const void* dScalars,
    const sd::LongType* dScalarShapeInfo, sd::LongType* dimension,
    sd::LongType dimensionLength, const sd::LongType* tadShapeInfo,
    const sd::LongType* tadOffsets, const sd::LongType* tadShapeInfoZ,
    const sd::LongType* tadOffsetsZ) {
  executeScalar(
      lc, graph::LEGACY_SCALAR_BOOL, opNum, hX, hXShapeInfo,
      dX, dXShapeInfo, hZ, hZShapeInfo, dZ, dZShapeInfo, hScalars,
      hScalarShapeInfo, dScalars, dScalarShapeInfo, extraParams, dimension,
      dimensionLength, tadShapeInfo, tadOffsets, tadShapeInfoZ, tadOffsetsZ);
}

namespace {
void executeScalar(sd::LaunchContext* lc, int family,
    int opNum, const sd::LegacyTensorArg& x, const sd::LegacyTensorArg& z,
    const sd::LegacyTensorArg& scalars, void* extraParams,
    const sd::LongType* dimension, sd::LongType dimensionLength,
    const sd::LongType* tadShapeInfo, const sd::LongType* tadOffsets,
    const sd::LongType* tadShapeInfoZ, const sd::LongType* tadOffsetsZ) {
  // Descriptor-style entry points share the pointer-style path, so extraParams
  // reaches the kernel through the same typed translation.
  graph::executeVulkanLegacyScalar(
      lc, family, opNum, graph::VulkanLegacyTensor::fromArg(x),
      graph::VulkanLegacyTensor::fromArg(scalars),
      graph::VulkanLegacyTensor::fromArg(z), extraParams, dimension,
      dimensionLength, tadShapeInfo, tadOffsets, tadShapeInfoZ, tadOffsetsZ);
}
}  // namespace

#define SD_VULKAN_SCALAR_SIMPLE(NAME, FAMILY) \
void NativeOpExecutioner::NAME(sd::LaunchContext* lc, int opNum, \
    const sd::LegacyTensorArg& x, const sd::LegacyTensorArg& z, \
    const sd::LegacyTensorArg& scalar, void* extraParams, bool allowParallelism) { \
  (void)allowParallelism; \
  executeScalar(lc, graph::LEGACY_##FAMILY, opNum, x, z, scalar, extraParams, \
                nullptr, 0, nullptr, nullptr, nullptr, nullptr); \
}
#define SD_VULKAN_SCALAR(NAME, FAMILY) \
SD_VULKAN_SCALAR_SIMPLE(NAME, FAMILY) \
void NativeOpExecutioner::NAME(sd::LaunchContext* lc, int opNum, \
    const sd::LegacyTensorArg& x, void* extraParams, const sd::LegacyTensorArg& z, \
    const sd::LegacyTensorArg& scalars, sd::LongType* dimension, sd::LongType dimensionLength, \
    const sd::LongType* tadShapeInfo, const sd::LongType* tadOffsets, \
    const sd::LongType* tadShapeInfoZ, const sd::LongType* tadOffsetsZ) { \
  executeScalar(lc, graph::LEGACY_##FAMILY, opNum, x, z, scalars, extraParams, \
                dimension, dimensionLength, tadShapeInfo, tadOffsets, tadShapeInfoZ, tadOffsetsZ); \
}
SD_VULKAN_SCALAR(execScalar, SCALAR)
SD_VULKAN_SCALAR(execScalarBool, SCALAR_BOOL)
SD_VULKAN_SCALAR_SIMPLE(execScalarInt, SCALAR_INT)
#undef SD_VULKAN_SCALAR
#undef SD_VULKAN_SCALAR_SIMPLE

}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
