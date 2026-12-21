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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 20.04.2018
//

#include <ops/declarable/helpers/fp8_storage_views.h>
#include <ops/declarable/helpers/transforms.h>
#include <ops/specials.h>
#include <system/Environment.h>
#include <system/selective_rendering.h>
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <thread>
#if NOT_EXCLUDED(OP_concat)
namespace sd {
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
}  // namespace detail
#endif
namespace ops {
namespace helpers {
//////////////////////////////////////////////////////////////////////////
namespace {

template <typename Fn>
static void concatByteRunSpinOrDirect_(sd::LongType workItems, size_t totalBytes, Fn&& fn) {
  if (workItems <= 1 || totalBytes <= 65536) {
    if (workItems > 0) fn(0, workItems);
    return;
  }
#if defined(SD_BACKEND_TYPE_CPU) && !defined(SD_CUDA) && !defined(SD_VULKAN)
  int physMax = std::min(16, std::max(1, sd::Environment::getInstance().maxMasterThreads()));
#if defined(__aarch64__)
  static const bool kSmallArmCluster = (std::thread::hardware_concurrency() <= 4);
  if (kSmallArmCluster) physMax = std::min(physMax, 2);
#endif
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    sd::LongType total;
    int workers;
  };
  auto spinFn = +[](int tid, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->total / c->workers;
    const sd::LongType rem = c->total % c->workers;
    const sd::LongType st = tid * base + (tid < rem ? tid : rem);
    const sd::LongType en = st + base + (tid < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalBytes <= 1048576) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 32768))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 65536))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
#endif
  fn(0, workItems);
}

// Fast byte-level CPU concat for C-order dense output when:
// (A) outer dims == 1 and all inputs are dense C-order: parallelizes across byte chunks over all
//     spin-pool cores instead of capping workers to numOfInArrs (e.g. 2 in Kokoro/Piper).
// (B) general outer dims and/or non-dense sliced/permuted view inputs whose inner slice [axis+1..]
//     is contiguous C-order: copies full contiguous rows via memcpy instead of per-element INDEX2COORDS.
static bool tryRunFastCpuConcat_(const std::vector<NDArray*>& inArrs, NDArray& output, int axis) {
  const DataType outDt = output.dataType();
  if (DataTypeUtils::isS(outDt) || output.ordering() != 'c' || !shape::isDenseRowMajor(output.shapeInfo())) {
    return false;
  }
  const int outRank = output.rankOf();
  if (axis < 0 || axis >= outRank || outRank > SD_MAX_RANK) return false;
  const size_t elemBytes = output.sizeOfT();
  if (elemBytes == 0) return false;

  constexpr int kStackMax = 16;
  NDArray* stackArrs[kStackMax];
  std::vector<NDArray*> heapArrs;
  int numSurv = 0;
  for (NDArray* a : inArrs) {
    if (a == nullptr || a->isEmpty() || a->lengthOf() <= 0 || a->buffer() == nullptr) continue;
    if (numSurv < kStackMax) {
      stackArrs[numSurv++] = a;
    } else {
      if (heapArrs.empty()) heapArrs.assign(stackArrs, stackArrs + kStackMax);
      heapArrs.push_back(a);
      ++numSurv;
    }
  }
  if (numSurv < 2) return false;
  NDArray* const* surv = heapArrs.empty() ? stackArrs : heapArrs.data();

  const LongType* zShape = output.shapeOf();
  const DataBuffer* outDb = output.dataBuffer();
  LongType outerElems = 1;
  for (int d = 0; d < axis; ++d) outerElems *= zShape[d];
  LongType innerElems = 1;
  for (int d = axis + 1; d < outRank; ++d) innerElems *= zShape[d];
  const size_t innerBytes = static_cast<size_t>(innerElems) * elemBytes;
  const LongType outAxisDim = zShape[axis];
  const size_t totalBytes = static_cast<size_t>(output.lengthOf()) * elemBytes;

  LongType axisSum = 0;
  bool allDenseC = true;
  bool allInnerContig = true;
  for (int k = 0; k < numSurv; ++k) {
    NDArray* a = surv[k];
    if (a->dataType() != outDt || a->rankOf() != outRank || a->dataBuffer() == nullptr ||
        a->dataBuffer() == outDb || a->dataBuffer()->primary() == nullptr) {
      return false;
    }
    const LongType* aShape = a->shapeOf();
    const LongType* aStride = a->stridesOf();
    for (int d = 0; d < outRank; ++d) {
      if (d == axis) continue;
      if (aShape[d] != zShape[d]) return false;
    }
    axisSum += aShape[axis];
    if (a->ordering() != 'c' || !shape::isDenseRowMajor(a->shapeInfo())) {
      allDenseC = false;
    }
    LongType expStride = 1;
    for (int d = outRank - 1; d > axis; --d) {
      if (aShape[d] > 1 && aStride[d] != expStride) {
        allInnerContig = false;
        break;
      }
      expStride *= aShape[d];
    }
    if (!allInnerContig) return false;
  }
  if (axisSum != outAxisDim) return false;

  auto* dstBase = static_cast<uint8_t*>(output.bufferWithOffset(0));

  // Case A: outerElems == 1 and all inputs dense C-order -> byte-chunk parallel memcpy.
  if (outerElems == 1 && allDenseC) {
    size_t stackPrefix[kStackMax + 1];
    const uint8_t* stackSrc[kStackMax];
    std::vector<size_t> heapPrefix;
    std::vector<const uint8_t*> heapSrc;
    size_t* prefix = stackPrefix;
    const uint8_t** srcs = stackSrc;
    if (numSurv > kStackMax) {
      heapPrefix.resize(static_cast<size_t>(numSurv) + 1);
      heapSrc.resize(static_cast<size_t>(numSurv));
      prefix = heapPrefix.data();
      srcs = heapSrc.data();
    }
    prefix[0] = 0;
    for (int k = 0; k < numSurv; ++k) {
      srcs[k] = static_cast<const uint8_t*>(surv[k]->bufferWithOffset(0));
      prefix[k + 1] = prefix[k] + static_cast<size_t>(surv[k]->lengthOf()) * elemBytes;
    }
    if (totalBytes <= 65536) {
      for (int k = 0; k < numSurv; ++k) {
        std::memcpy(dstBase + prefix[k], srcs[k], prefix[k + 1] - prefix[k]);
      }
      return true;
    }
    constexpr size_t kChunk = 16384;
    const LongType numChunks = static_cast<LongType>((totalBytes + kChunk - 1) / kChunk);
    concatByteRunSpinOrDirect_(numChunks, totalBytes, [&](LongType cStart, LongType cStop) {
      const size_t bStart = static_cast<size_t>(cStart) * kChunk;
      const size_t bEnd = std::min<size_t>(totalBytes, static_cast<size_t>(cStop) * kChunk);
      size_t pos = bStart;
      int k = 0;
      while (k + 1 < numSurv && prefix[k + 1] <= pos) ++k;
      while (pos < bEnd && k < numSurv) {
        const size_t segEnd = std::min<size_t>(bEnd, prefix[k + 1]);
        const size_t n = segEnd - pos;
        if (n > 0) {
          std::memcpy(dstBase + pos, srcs[k] + (pos - prefix[k]), n);
        }
        pos = segEnd;
        if (pos >= prefix[k + 1]) ++k;
      }
    });
    return true;
  }

  // Case B: contiguous inner slice [axis+1 .. rank-1], supporting strided/sliced/permuted views!
  struct InDesc {
    const uint8_t* base;
    LongType axisDim;
    ptrdiff_t axisStrideBytes;
    size_t outAxisOffBytes;
    bool axisContig;
    ptrdiff_t outerStrideBytes[SD_MAX_RANK];
  };
  InDesc stackDesc[kStackMax];
  std::vector<InDesc> heapDesc;
  InDesc* descs = stackDesc;
  if (numSurv > kStackMax) {
    heapDesc.resize(static_cast<size_t>(numSurv));
    descs = heapDesc.data();
  }
  LongType outerDims[SD_MAX_RANK];
  int nOuterDims = 0;
  int outerAxisMap[SD_MAX_RANK];
  for (int d = 0; d < axis; ++d) {
    if (zShape[d] > 1) {
      outerDims[nOuterDims] = zShape[d];
      outerAxisMap[nOuterDims] = d;
      ++nOuterDims;
    }
  }
  size_t outAccBytes = 0;
  for (int k = 0; k < numSurv; ++k) {
    NDArray* a = surv[k];
    InDesc& id = descs[k];
    id.base = static_cast<const uint8_t*>(a->bufferWithOffset(0));
    id.axisDim = a->sizeAt(axis);
    const LongType aAxisStride = a->strideAt(axis);
    id.axisStrideBytes = static_cast<ptrdiff_t>(aAxisStride) * static_cast<ptrdiff_t>(elemBytes);
    id.outAxisOffBytes = outAccBytes;
    id.axisContig = (id.axisDim == 1 || aAxisStride == innerElems);
    for (int od = 0; od < nOuterDims; ++od) {
      id.outerStrideBytes[od] =
          static_cast<ptrdiff_t>(a->strideAt(outerAxisMap[od])) * static_cast<ptrdiff_t>(elemBytes);
    }
    outAccBytes += static_cast<size_t>(id.axisDim) * innerBytes;
  }

  if (outerElems == 1) {
    // Non-dense outerElems == 1 (at least one input has non-contiguous stride along axis, e.g. view/flip).
    concatByteRunSpinOrDirect_(outAxisDim, totalBytes, [&](LongType aStart, LongType aStop) {
      LongType aPos = aStart;
      int k = 0;
      LongType kStart = 0;
      while (k < numSurv && kStart + descs[k].axisDim <= aPos) {
        kStart += descs[k].axisDim;
        ++k;
      }
      while (aPos < aStop && k < numSurv) {
        const InDesc& id = descs[k];
        const LongType localStart = aPos - kStart;
        const LongType localEnd = std::min<LongType>(id.axisDim, aStop - kStart);
        uint8_t* dst = dstBase + static_cast<size_t>(aPos) * innerBytes;
        if (id.axisContig) {
          const size_t nBytes = static_cast<size_t>(localEnd - localStart) * innerBytes;
          std::memcpy(dst, id.base + static_cast<size_t>(localStart) * innerBytes, nBytes);
        } else {
          const uint8_t* src = id.base + static_cast<ptrdiff_t>(localStart) * id.axisStrideBytes;
          for (LongType j = localStart; j < localEnd; ++j, dst += innerBytes, src += id.axisStrideBytes) {
            std::memcpy(dst, src, innerBytes);
          }
        }
        aPos = kStart + localEnd;
        if (localEnd >= id.axisDim) {
          kStart += id.axisDim;
          ++k;
        }
      }
    });
    return true;
  }

  const size_t outOuterRowBytes = static_cast<size_t>(outAxisDim) * innerBytes;
  concatByteRunSpinOrDirect_(outerElems, totalBytes, [&](LongType oStart, LongType oStop) {
    if (nOuterDims == 1) {
      for (LongType o = oStart; o < oStop; ++o) {
        uint8_t* dstRow = dstBase + static_cast<size_t>(o) * outOuterRowBytes;
        for (int k = 0; k < numSurv; ++k) {
          const InDesc& id = descs[k];
          const uint8_t* src = id.base + static_cast<ptrdiff_t>(o) * id.outerStrideBytes[0];
          uint8_t* dst = dstRow + id.outAxisOffBytes;
          if (id.axisContig) {
            std::memcpy(dst, src, static_cast<size_t>(id.axisDim) * innerBytes);
          } else {
            for (LongType a = 0; a < id.axisDim; ++a, dst += innerBytes, src += id.axisStrideBytes) {
              std::memcpy(dst, src, innerBytes);
            }
          }
        }
      }
      return;
    }
    LongType coords[SD_MAX_RANK];
    LongType tmp = oStart;
    for (int od = nOuterDims - 1; od >= 0; --od) {
      coords[od] = tmp % outerDims[od];
      tmp /= outerDims[od];
    }
    for (LongType o = oStart; o < oStop; ++o) {
      uint8_t* dstRow = dstBase + static_cast<size_t>(o) * outOuterRowBytes;
      for (int k = 0; k < numSurv; ++k) {
        const InDesc& id = descs[k];
        ptrdiff_t srcOff = 0;
        for (int od = 0; od < nOuterDims; ++od) {
          srcOff += static_cast<ptrdiff_t>(coords[od]) * id.outerStrideBytes[od];
        }
        const uint8_t* src = id.base + srcOff;
        uint8_t* dst = dstRow + id.outAxisOffBytes;
        if (id.axisContig) {
          std::memcpy(dst, src, static_cast<size_t>(id.axisDim) * innerBytes);
        } else {
          for (LongType a = 0; a < id.axisDim; ++a, dst += innerBytes, src += id.axisStrideBytes) {
            std::memcpy(dst, src, innerBytes);
          }
        }
      }
      for (int od = nOuterDims - 1; od >= 0; --od) {
        if (++coords[od] < outerDims[od]) break;
        coords[od] = 0;
      }
    }
  });
  return true;
}

}  // namespace

template <typename T>
static void concat_(const std::vector<NDArray*>& inArrs, NDArray& output, const int axis) {
  sd::SpecialMethods<T>::concatCpuGeneric(inArrs, output, axis);
}

void concat(sd::LaunchContext* context, const std::vector<NDArray*>& inArrs, NDArray& output, const int axis) {
  // Handle case where there are no input arrays
  if (inArrs.empty()) {
    return;
  }

  // Handle case where output is empty - check both isEmpty() flag AND length
  // Arrays with shape like [0,1] might not have ARRAY_EMPTY flag but still have no data
  if (output.isEmpty() || output.lengthOf() == 0) {
    return;
  }

  // Also check if output buffer is null (defensive check)
  if (output.getDataBuffer() == nullptr) {
    return;
  }

  if (tryRunFastCpuConcat_(inArrs, output, axis)) {
    return;
  }

#if defined(HAS_FLOAT8) && defined(HAS_UINT8)
  // FP8 is outside SD_COMMON_TYPES, and concat moves elements without reading their values. Every input
  // carries the output's dtype (the concat op casts into it first), and the UINT8 instantiation runs over
  // UINT8 views of the same buffers (fp8_storage_views.h), so every path copies bytes: the memcpy cases, the
  // strided general case, and the single-survivor and single-input NDArray::assign, which dispatch on the
  // views' UINT8 dtype. Running the UINT8 instantiation over the FP8 arrays themselves left that assign at
  // FLOAT8, which canonicalizes NaN payloads.
  const DataType outType = output.dataType();
  if (isFp8Storage(outType)) {
    requireFp8Storage("helpers::concat", inArrs, outType);
    Fp8StorageViews inputs(inArrs);
    Fp8StorageViews outputs({&output});
    concat_<uint8_t>(inputs.arrays, *outputs.arrays[0], axis);
    return;
  }
#endif

  BUILD_SINGLE_SELECTOR(output.dataType(), concat_, (inArrs, output, axis), SD_COMMON_TYPES);
}

BUILD_SINGLE_TEMPLATE( void concat_,
                      (const std::vector<NDArray*>& inArrs, NDArray& output, const int axis), SD_COMMON_TYPES);
}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif