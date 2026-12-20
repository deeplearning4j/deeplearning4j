/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 * This program is made available under the Apache License, Version 2.0.
 ******************************************************************************/
#include "onednnIndexReadPrimitives.h"
#include "mkldnnUtils.h"
#include <array/DataTypeUtils.h>
#include <execution/Threads.h>
#include <graph/kernelspec/IndexReadRegionMapping.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/OneDnnNumerics.h>
#include <system/type_boilerplate.h>
#include <cstring>

namespace sd {
namespace ops {
namespace platforms {
namespace {
using kernelspec::IndexReadProgram;
using kernelspec::ResolvedProgramCall;

int sliceRank(const IndexReadProgram& p) {
  return static_cast<int>(p.tableShape.size()) - (p.tupleDepth > 0 ? p.tupleDepth : p.axis + 1);
}

// An indexed read copies storage bits, not numeric values. A trailing byte
// axis lets oneDNN's u8 reorder preserve every declared element dtype, including
// INT64/UINT64/DOUBLE and NaN payloads, without a numeric conversion or ISA gate.
dnnl::memory::desc sliceDescriptor(NDArray* array, int tailRank, bool dense = false) {
  const LongType bytes = DataTypeUtils::sizeOfElement(array->dataType());
  dnnl::memory::dims shape, strides;
  for (int j = array->rankOf() - tailRank; j < array->rankOf(); ++j) {
    shape.push_back(array->sizeAt(j));
    strides.push_back(array->stridesOf()[j] * bytes);
  }
  shape.push_back(bytes);
  strides.push_back(1);
  if (dense) {
    LongType stride = 1;
    for (size_t j = shape.size(); j-- > 0;) { strides[j] = stride; stride *= shape[j]; }
  }
  return dnnl::memory::desc(shape, dnnl::memory::data_type::u8, strides);
}

LongType elementOffset(NDArray* array, const std::vector<LongType>& coordinates) {
  LongType offset = 0;
  for (size_t j = 0; j < coordinates.size(); ++j) offset += coordinates[j] * array->stridesOf()[j];
  return offset;
}

bool isDenseTrailingSlice_(NDArray* array, int tailRank) {
  const int rank = array->rankOf();
  if (tailRank < 0 || tailRank > rank) return false;
  LongType expectedStride = 1;
  for (int j = rank - 1; j >= rank - tailRank; --j) {
    const LongType extent = array->sizeAt(j);
    if (extent <= 0) return false;
    if (extent > 1 && array->stridesOf()[j] != expectedStride) return false;
    expectedStride *= extent;
  }
  return true;
}

bool isDenseCOrder_(NDArray* array) {
  const int rank = array->rankOf();
  LongType expectedStride = 1;
  for (int j = rank - 1; j >= 0; --j) {
    const LongType extent = array->sizeAt(j);
    if (extent <= 0) return false;
    if (extent > 1 && array->stridesOf()[j] != expectedStride) return false;
    expectedStride *= extent;
  }
  return true;
}

// Whether every id (literal or tensor) lies inside its table extent, read in logical C order.
template <typename IndexT>
bool indexedReorderIdsValid(const IndexReadProgram& p, const std::vector<NDArray*>& inputs) {
  const int idInput = p.binding.movement.indexOperand;
  NDArray* indices = idInput < 0 ? nullptr : inputs.at(idInput);
  const IndexT* ids = indices == nullptr ? nullptr : indices->bufferAsT<IndexT>();
  if (!p.literalIndicesPresent && p.tupleDepth == 0 && !p.clampOutOfRange && p.binding.dataInputs.size() == 1 &&
      indices != nullptr && isDenseCOrder_(indices) && p.axis >= 0 &&
      p.axis < static_cast<int>(p.tableShape.size())) {
    const LongType limit = p.tableShape[p.axis];
    const LongType n = indices->lengthOf();
    for (LongType i = 0; i < n; ++i) {
      const LongType v = static_cast<LongType>(ids[i]);
      if (v < 0 || v >= limit) return false;
    }
    return true;
  }
  std::vector<LongType> indexCoordinates;
  const auto read = [&](LongType logical) {
    kernelspec::indexReadCoordinates(logical, p.indexOperandShape, indexCoordinates);
    return static_cast<LongType>(ids[elementOffset(indices, indexCoordinates)]);
  };
  return kernelspec::indexReadIndicesValid(p, read);
}

template <typename IndexT>
Status indexedReorder(const ResolvedProgramCall& call, const IndexReadProgram& p,
                      const std::vector<NDArray*>& inputs, NDArray* output) {
  if (output->isEmpty()) return Status::OK;
  const int idInput = p.binding.movement.indexOperand;
  NDArray* indices = idInput < 0 ? nullptr : inputs.at(idInput);
  const IndexT* ids = indices == nullptr ? nullptr : indices->bufferAsT<IndexT>();
  const bool checkIds = kernelspec::callInts(call, "check_indices").at(0) != 0;
  const int tailRank = sliceRank(p);
  const LongType bytes = DataTypeUtils::sizeOfElement(output->dataType());

  bool allSlicesDense = isDenseTrailingSlice_(output, tailRank);
  for (int ordinal : p.binding.dataInputs) {
    if (!allSlicesDense) break;
    allSlicesDense = isDenseTrailingSlice_(inputs.at(ordinal), tailRank);
  }

  // Fast Path A: single-table dense C-order gather (unclamped, tupleDepth==0), both tensor indices
  // and literal iArg indices (e.g. ONNX Gather extracting real/imag channels from STFT [1,T,F,2]).
  // Copies contiguous slices directly with typed strided loops or memcpy/memset (parallelized when > 64KB),
  // avoiding per-slice visitIndexReadSlices/dnnl::reorder overhead while remaining 100% storage-bit-exact
  // for every dtype (including NaN payloads, FP8, INT64, BOOL).
  const bool fastPathAIndicesReady =
      (!p.literalIndicesPresent && indices != nullptr) || (p.literalIndicesPresent && !p.literalIndices.empty());
  if (allSlicesDense && p.binding.dataInputs.size() == 1 && p.tupleDepth == 0 && !p.clampOutOfRange &&
      fastPathAIndicesReady && p.axis >= 0 && p.axis < static_cast<int>(p.tableShape.size())) {
    NDArray* source = inputs.at(p.binding.dataInputs.at(0));
    if (source->rankOf() == static_cast<int>(p.tableShape.size()) && isDenseCOrder_(source) &&
        isDenseCOrder_(output)) {
      const LongType axis = p.axis;
      LongType outerSize = 1;
      for (LongType d = 0; d < axis; ++d) outerSize *= p.tableShape[d];
      const LongType axisSize = p.tableShape[axis];
      LongType innerElems = 1;
      for (size_t d = static_cast<size_t>(axis + 1); d < p.tableShape.size(); ++d) innerElems *= p.tableShape[d];
      const LongType numIndices =
          p.literalIndicesPresent ? static_cast<LongType>(p.literalIndices.size()) : indices->lengthOf();
      if (outerSize > 0 && axisSize > 0 && innerElems > 0 &&
          outerSize * axisSize * innerElems == source->lengthOf() &&
          outerSize * numIndices * innerElems == output->lengthOf()) {
        LongType idxStack[64];
        std::vector<LongType> idxHeap;
        LongType* idxBuf = idxStack;
        if (numIndices > 64) {
          idxHeap.resize(static_cast<size_t>(numIndices));
          idxBuf = idxHeap.data();
        }
        bool anyBad = false;
        if (p.literalIndicesPresent) {
          for (LongType i = 0; i < numIndices; ++i) {
            const LongType v = p.literalIndices[static_cast<size_t>(i)];
            idxBuf[i] = v;
            if (v < 0 || v >= axisSize) anyBad = true;
          }
        } else if (isDenseCOrder_(indices)) {
          for (LongType i = 0; i < numIndices; ++i) {
            const LongType v = static_cast<LongType>(ids[i]);
            idxBuf[i] = v;
            if (v < 0 || v >= axisSize) anyBad = true;
          }
        } else {
          std::vector<LongType> indexCoordinates;
          for (LongType i = 0; i < numIndices; ++i) {
            kernelspec::indexReadCoordinates(i, p.indexOperandShape, indexCoordinates);
            const LongType v = static_cast<LongType>(ids[elementOffset(indices, indexCoordinates)]);
            idxBuf[i] = v;
            if (v < 0 || v >= axisSize) anyBad = true;
          }
        }
        if (checkIds && anyBad)
          THROW_EXCEPTION("oneDNN indexed reorder ran on an unadmitted call: a checked id lies outside its table");

        const auto* srcBytes = static_cast<const uint8_t*>(source->buffer());
        auto* dstBytes = static_cast<uint8_t*>(output->buffer());
        const size_t innerBytes = static_cast<size_t>(innerElems) * static_cast<size_t>(bytes);
        const size_t totalOutBytes = static_cast<size_t>(outerSize) * static_cast<size_t>(numIndices) * innerBytes;

        // Specialized typed strided extract when gathering a single index along the last axis
        // (e.g. STFT real/imag [1, T, F, 2] -> [1, T, F]): avoids per-element memcpy overhead.
        if (outerSize > 1 && numIndices == 1 && innerElems == 1 &&
            (bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8)) {
          const LongType idx = idxBuf[0];
          if (idx < 0 || idx >= axisSize) {
            std::memset(dstBytes, 0, totalOutBytes);
            return Status::OK;
          }
          auto runTypedStrided = [&](auto tag) {
            using RawT = decltype(tag);
            const auto* srcT = reinterpret_cast<const RawT*>(srcBytes) + idx;
            auto* dstT = reinterpret_cast<RawT*>(dstBytes);
            auto copyChunk = [&](LongType oStart, LongType oStop) {
              for (LongType o = oStart; o < oStop; ++o) {
                dstT[o] = srcT[o * axisSize];
              }
            };
            if (totalOutBytes <= 65536) {
              copyChunk(0, outerSize);
            } else {
              auto func = PRAGMA_THREADS_FOR { copyChunk(start, stop); };
              samediff::Threads::parallel_tad(func, 0, outerSize);
            }
          };
          if (bytes == 4) {
            runTypedStrided(uint32_t{});
          } else if (bytes == 8) {
            runTypedStrided(uint64_t{});
          } else if (bytes == 2) {
            runTypedStrided(uint16_t{});
          } else {
            runTypedStrided(uint8_t{});
          }
          return Status::OK;
        }

        if (outerSize == 1) {
          auto copyRange = [&](LongType start, LongType stop) {
            for (LongType i = start; i < stop; ++i) {
              const LongType idx = idxBuf[i];
              uint8_t* dst = dstBytes + static_cast<size_t>(i) * innerBytes;
              if (idx >= 0 && idx < axisSize) {
                std::memcpy(dst, srcBytes + static_cast<size_t>(idx) * innerBytes, innerBytes);
              } else {
                std::memset(dst, 0, innerBytes);
              }
            }
          };
          if (numIndices <= 1 || totalOutBytes <= 65536) {
            copyRange(0, numIndices);
          } else {
            auto func = PRAGMA_THREADS_FOR { copyRange(start, stop); };
            samediff::Threads::parallel_tad(func, 0, numIndices);
          }
          return Status::OK;
        }

        const size_t inOuterStride = static_cast<size_t>(axisSize) * innerBytes;
        const size_t outOuterStride = static_cast<size_t>(numIndices) * innerBytes;
        auto copyOuter = [&](LongType oStart, LongType oStop) {
          for (LongType o = oStart; o < oStop; ++o) {
            const uint8_t* inSlice = srcBytes + static_cast<size_t>(o) * inOuterStride;
            uint8_t* outSlice = dstBytes + static_cast<size_t>(o) * outOuterStride;
            for (LongType j = 0; j < numIndices; ++j) {
              const LongType idx = idxBuf[j];
              uint8_t* dst = outSlice + static_cast<size_t>(j) * innerBytes;
              if (idx >= 0 && idx < axisSize) {
                std::memcpy(dst, inSlice + static_cast<size_t>(idx) * innerBytes, innerBytes);
              } else {
                std::memset(dst, 0, innerBytes);
              }
            }
          }
        };
        if (totalOutBytes <= 65536) {
          copyOuter(0, outerSize);
        } else if (outerSize >= 8 || outerSize >= numIndices) {
          auto func = PRAGMA_THREADS_FOR { copyOuter(start, stop); };
          samediff::Threads::parallel_tad(func, 0, outerSize);
        } else {
          const LongType totalSlices = outerSize * numIndices;
          auto func = PRAGMA_THREADS_FOR {
            for (LongType flat = start; flat < stop; ++flat) {
              const LongType o = flat / numIndices;
              const LongType j = flat % numIndices;
              const LongType idx = idxBuf[j];
              uint8_t* dst = dstBytes + static_cast<size_t>(o) * outOuterStride + static_cast<size_t>(j) * innerBytes;
              if (idx >= 0 && idx < axisSize) {
                std::memcpy(dst,
                            srcBytes + static_cast<size_t>(o) * inOuterStride + static_cast<size_t>(idx) * innerBytes,
                            innerBytes);
              } else {
                std::memset(dst, 0, innerBytes);
              }
            }
          };
          samediff::Threads::parallel_tad(func, 0, totalSlices);
        }
        return Status::OK;
      }
    }
  }

  // Fast Path A2: single-table, single-index gather along the LAST axis of a STRIDED (e.g. permuted)
  // source tensor into a dense C-order output (e.g. Kokoro STFT -> permute [1,11,T,2] -> gather axis=3).
  if (allSlicesDense && p.binding.dataInputs.size() == 1 && p.tupleDepth == 0 && !p.clampOutOfRange &&
      fastPathAIndicesReady && p.axis >= 0 && p.axis == static_cast<int>(p.tableShape.size()) - 1 &&
      (bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8)) {
    NDArray* source = inputs.at(p.binding.dataInputs.at(0));
    const int srcRank = source->rankOf();
    const LongType numIndices =
        p.literalIndicesPresent ? static_cast<LongType>(p.literalIndices.size()) : indices->lengthOf();
    if (numIndices == 1 && srcRank == static_cast<int>(p.tableShape.size()) && srcRank >= 2 && srcRank <= 8 &&
        isDenseCOrder_(output)) {
      const LongType axisSize = p.tableShape[static_cast<size_t>(p.axis)];
      LongType idx = 0;
      if (p.literalIndicesPresent) {
        idx = p.literalIndices[0];
      } else if (isDenseCOrder_(indices)) {
        idx = static_cast<LongType>(ids[0]);
      } else {
        std::vector<LongType> indexCoordinates;
        kernelspec::indexReadCoordinates(0, p.indexOperandShape, indexCoordinates);
        idx = static_cast<LongType>(ids[elementOffset(indices, indexCoordinates)]);
      }
      if (checkIds && (idx < 0 || idx >= axisSize))
        THROW_EXCEPTION("oneDNN indexed reorder ran on an unadmitted call: a checked id lies outside its table");

      LongType outerDims[8];
      LongType outerStrides[8];
      int effRank = 0;
      LongType totalOut = 1;
      for (int d = 0; d < p.axis; ++d) {
        const LongType sz = p.tableShape[static_cast<size_t>(d)];
        if (sz > 1) {
          outerDims[effRank] = sz;
          outerStrides[effRank] = source->stridesOf()[d];
          ++effRank;
        }
        totalOut *= sz;
      }
      if (totalOut == output->lengthOf() && totalOut > 0) {
        auto* dstBytes = static_cast<uint8_t*>(output->buffer());
        const size_t totalOutBytes = static_cast<size_t>(totalOut) * static_cast<size_t>(bytes);
        if (idx < 0 || idx >= axisSize) {
          std::memset(dstBytes, 0, totalOutBytes);
          return Status::OK;
        }
        const LongType axisOffset = idx * source->stridesOf()[p.axis];
        const auto* srcBytes = static_cast<const uint8_t*>(source->buffer());
        auto runStridedExtract = [&](auto tag) {
          using RawT = decltype(tag);
          const auto* srcT = reinterpret_cast<const RawT*>(srcBytes) + axisOffset;
          auto* dstT = reinterpret_cast<RawT*>(dstBytes);
          if (effRank == 0) {
            dstT[0] = srcT[0];
          } else if (effRank == 1) {
            const LongType d0 = outerDims[0];
            const LongType s0 = outerStrides[0];
            auto copy1 = [&](LongType a, LongType b) {
              for (LongType i = a; i < b; ++i) dstT[i] = srcT[i * s0];
            };
            if (totalOutBytes <= 65536) {
              copy1(0, d0);
            } else {
              auto func = PRAGMA_THREADS_FOR { copy1(start, stop); };
              samediff::Threads::parallel_tad(func, 0, d0);
            }
          } else if (effRank == 2) {
            const LongType d0 = outerDims[0];
            const LongType d1 = outerDims[1];
            const LongType s0 = outerStrides[0];
            const LongType s1 = outerStrides[1];
            auto copy2Rows = [&](LongType rStart, LongType rStop) {
              for (LongType i0 = rStart; i0 < rStop; ++i0) {
                const RawT* rowIn = srcT + i0 * s0;
                RawT* rowOut = dstT + i0 * d1;
                for (LongType i1 = 0; i1 < d1; ++i1) rowOut[i1] = rowIn[i1 * s1];
              }
            };
            if (totalOutBytes <= 65536) {
              copy2Rows(0, d0);
            } else if (d0 >= 8) {
              auto func = PRAGMA_THREADS_FOR { copy2Rows(start, stop); };
              samediff::Threads::parallel_tad(func, 0, d0);
            } else {
              auto func = PRAGMA_THREADS_FOR {
                for (LongType flat = start; flat < stop; ++flat) {
                  const LongType i0 = flat / d1;
                  const LongType i1 = flat % d1;
                  dstT[flat] = srcT[i0 * s0 + i1 * s1];
                }
              };
              samediff::Threads::parallel_tad(func, 0, totalOut);
            }
          } else {
            auto copyGen = [&](LongType a, LongType b) {
              for (LongType flat = a; flat < b; ++flat) {
                LongType rem = flat;
                LongType off = 0;
                for (int d = effRank - 1; d >= 0; --d) {
                  const LongType c = rem % outerDims[d];
                  rem /= outerDims[d];
                  off += c * outerStrides[d];
                }
                dstT[flat] = srcT[off];
              }
            };
            if (totalOutBytes <= 65536) {
              copyGen(0, totalOut);
            } else {
              auto func = PRAGMA_THREADS_FOR { copyGen(start, stop); };
              samediff::Threads::parallel_tad(func, 0, totalOut);
            }
          }
        };
        if (bytes == 4) {
          runStridedExtract(uint32_t{});
        } else if (bytes == 8) {
          runStridedExtract(uint64_t{});
        } else if (bytes == 2) {
          runStridedExtract(uint16_t{});
        } else {
          runStridedExtract(uint8_t{});
        }
        return Status::OK;
      }
    }
  }

  std::vector<LongType> indexCoordinates;
  const auto read = [&](LongType logical) {
    kernelspec::indexReadCoordinates(logical, p.indexOperandShape, indexCoordinates);
    return static_cast<LongType>(ids[elementOffset(indices, indexCoordinates)]);
  };
  // capability() declines a checked call with an out-of-range id, so native reports it with its own
  // "please check elements of indices-array" text. Reaching here with one is an unadmitted call.
  if (checkIds && !kernelspec::indexReadIndicesValid(p, read))
    THROW_EXCEPTION("oneDNN indexed reorder ran on an unadmitted call: a checked id lies outside its table");

  LongType sliceBytes = bytes;
  for (int j = output->rankOf() - tailRank; j < output->rankOf(); ++j) sliceBytes *= output->sizeAt(j);
  auto* target = static_cast<uint8_t*>(output->buffer());

  // Fast Path B: general INDEX_READ/1 (gather_nd, literal indices, clamped, multi-table, non-C outer)
  // with contiguous trailing slices: copy each slice directly without per-slice dnnl::reorder overhead.
  if (allSlicesDense) {
    const size_t copyBytes = static_cast<size_t>(sliceBytes);
    kernelspec::visitIndexReadSlices(
        p, read,
        [&](int table, bool valid, const std::vector<LongType>& sourceCoordinates,
            const std::vector<LongType>& outputCoordinates, int) {
          uint8_t* dst = target + elementOffset(output, outputCoordinates) * bytes;
          if (valid) {
            NDArray* source = inputs.at(p.binding.dataInputs.at(table));
            const auto* base = static_cast<const uint8_t*>(source->buffer());
            std::memcpy(dst, base + elementOffset(source, sourceCoordinates) * bytes, copyBytes);
          } else {
            std::memset(dst, 0, copyBytes);
          }
        });
    return Status::OK;
  }

  auto engine = onednnUtils::getEngine(output->getContext()->engine());
  dnnl::stream& stream = onednnUtils::threadStream();
  const auto destination = sliceDescriptor(output, tailRank);
  const auto zeroDescriptor = sliceDescriptor(output, tailRank, true);
  std::vector<uint8_t> zeros(static_cast<size_t>(sliceBytes), 0);
  std::vector<dnnl::memory::desc> sources;
  std::vector<dnnl::reorder> copies;
  for (int ordinal : p.binding.dataInputs) {
    sources.push_back(sliceDescriptor(inputs.at(ordinal), tailRank));
    copies.emplace_back(
        dnnl::reorder::primitive_desc(engine, sources.back(), engine, destination, kernelspec::oneDnnStrictAttr()));
  }
  const dnnl::reorder zeroCopy(
      dnnl::reorder::primitive_desc(engine, zeroDescriptor, engine, destination, kernelspec::oneDnnStrictAttr()));
  kernelspec::visitIndexReadSlices(p, read,
      [&](int table, bool valid, const std::vector<LongType>& sourceCoordinates,
          const std::vector<LongType>& outputCoordinates, int) {
        dnnl::memory dst(destination, engine, target + elementOffset(output, outputCoordinates) * bytes);
        if (valid) {
          NDArray* source = inputs.at(p.binding.dataInputs.at(table));
          auto* base = static_cast<uint8_t*>(source->buffer());
          dnnl::memory src(sources.at(table), engine, base + elementOffset(source, sourceCoordinates) * bytes);
          copies.at(table).execute(stream, src, dst);
        } else {
          dnnl::memory src(zeroDescriptor, engine, zeros.data());
          zeroCopy.execute(stream, src, dst);
        }
      });
  stream.wait();
  return Status::OK;
}

// The INDEX_READ/1 program of `call`, decoded once per call through its DelegationCallState.
const IndexReadProgram& indexReadProgram(const ResolvedProgramCall& call, kernelspec::DelegationCallState& state) {
  return state.region<IndexReadProgram>(
      call, [](const ResolvedProgramCall& c) { return kernelspec::decodeIndexReadRegion(c); });
}

class OneDnnIndexReadPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "oneDnnIndexedReorder"; }
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping&) const override {
    return kernelspec::indexReadRegionAttributes();
  }
  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const IndexReadProgram& p = indexReadProgram(call, state);
    const int idInput = p.binding.movement.indexOperand;
    if (outputs.size() != 1 || outputs[0] == nullptr || inputs.empty())
      return "INDEX_READ/1 needs its tables and one output";
    if (!kernelspec::elementTypeInfo(outputs[0]->dataType()).known())
      return "indexed reorder requires fixed-width numeric or BOOL element storage";
    if (idInput >= 0 && (idInput >= static_cast<int>(inputs.size()) || inputs[idInput] == nullptr ||
                        !kernelspec::elementTypeInfo(inputs[idInput]->dataType()).isInteger()))
      return "INDEX_READ/1 requires integral ids";
    for (NDArray* array : inputs)
      if (array == nullptr) return "INDEX_READ/1 has an unbound operand";
    for (int ordinal : p.binding.dataInputs) {
      NDArray* table = inputs.at(ordinal);
      if (table->dataType() != outputs[0]->dataType()) return "indexed reorder storage dtypes differ";
    }
    // A checked call with an id outside its table is native's to reject: the generic op owns the
    // "please check elements of indices-array, total number of wrong elements is N" diagnostic
    // (gather.cpp, gatherNd.cpp), which a bare vendor status would lose.
    if (kernelspec::callInts(call, "check_indices").at(0) != 0) {
      bool valid = true;
      if (p.literalIndicesPresent || idInput < 0) {
        valid = indexedReorderIdsValid<LongType>(p, inputs);
      } else {
        NDArray* ids = inputs[idInput];
        NDArray::preparePrimaryUse({}, {ids});
        BUILD_SINGLE_SELECTOR(ids->dataType(), valid = indexedReorderIdsValid, (p, inputs), SD_INTEGER_TYPES);
        NDArray::registerPrimaryUse({}, {ids});
      }
      if (!valid) return "a checked id lies outside its table; native validates and reports it";
    }
    if (outputs[0]->isEmpty()) return "";
    const int tailRank = sliceRank(p);
    if (tailRank + 1 > DNNL_MAX_NDIMS)
      return "oneDNN byte reorder slice rank exceeds DNNL_MAX_NDIMS";
    for (NDArray* array : inputs)
      if (array->dataBuffer() == outputs[0]->dataBuffer()) return "indexed reorder cannot alias an input";
    // oneDNN descriptors express positive strided slices. Prefix and id strides
    // may be negative; those coordinates are resolved by the shared scheduler.
    for (NDArray* array : inputs) {
      if (array == (idInput >= 0 ? inputs[idInput] : nullptr)) continue;
      for (int j = array->rankOf() - tailRank; j < array->rankOf(); ++j)
        if (array->stridesOf()[j] <= 0 && array->sizeAt(j) > 1)
          return "oneDNN indexed reorder requires positive trailing slice strides";
    }
    for (int j = outputs[0]->rankOf() - tailRank; j < outputs[0]->rankOf(); ++j)
      if (outputs[0]->stridesOf()[j] <= 0 && outputs[0]->sizeAt(j) > 1)
        return "oneDNN indexed reorder requires positive output slice strides";
    bool allSlicesDense = isDenseTrailingSlice_(outputs[0], tailRank);
    for (int ordinal : p.binding.dataInputs) {
      if (!allSlicesDense) break;
      allSlicesDense = isDenseTrailingSlice_(inputs.at(ordinal), tailRank);
    }
    if (allSlicesDense) return "";
    try {
      auto engine = onednnUtils::getEngine(outputs[0]->getContext()->engine());
      const auto destination = sliceDescriptor(outputs[0], tailRank);
      for (int ordinal : p.binding.dataInputs)
        dnnl::reorder::primitive_desc(engine, sliceDescriptor(inputs.at(ordinal), tailRank), engine, destination,
                                      kernelspec::oneDnnStrictAttr());
      dnnl::reorder::primitive_desc(engine, sliceDescriptor(outputs[0], tailRank, true), engine, destination,
                                    kernelspec::oneDnnStrictAttr());
    } catch (const dnnl::error& e) {
      return std::string("oneDNN cannot build indexed slice reorder: ") + e.what();
    }
    return "";
  }
  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
             const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    // The program capability() decoded for this call.
    const IndexReadProgram& p = indexReadProgram(call, state);
    NDArray::preparePrimaryUse(outputs, inputs);
    Status status;
    if (p.literalIndicesPresent) status = indexedReorder<LongType>(call, p, inputs, outputs.at(0));
    else {
      // Dispatch the id storage independently of the bit-preserving data copy.
      status = dispatchIds(call, p, inputs, outputs.at(0));
    }
    if (status == Status::OK) NDArray::registerPrimaryUse(outputs, inputs);
    return status;
  }
 private:
  static Status dispatchIds(const ResolvedProgramCall& call, const IndexReadProgram& p,
                             const std::vector<NDArray*>& inputs, NDArray* output) {
    BUILD_SINGLE_SELECTOR(inputs.at(p.binding.movement.indexOperand)->dataType(), return indexedReorder,
                          (call, p, inputs, output), SD_INTEGER_TYPES);
  }
};
}  // namespace

kernelspec::VendorPrimitive& oneDnnIndexReadPrimitive() {
  static OneDnnIndexReadPrimitive primitive;
  return primitive;
}
}  // namespace platforms
}  // namespace ops
}  // namespace sd
