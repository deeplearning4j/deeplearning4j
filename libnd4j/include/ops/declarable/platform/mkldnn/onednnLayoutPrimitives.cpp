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

#include "onednnLayoutPrimitives.h"
#include "onednnLayoutCopyFacts.h"

#include <array/ArrayOptions.h>
#include <array/DataTypeUtils.h>
#include <execution/Threads.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/OneDnnElements.h>
#include <graph/kernelspec/OneDnnNumerics.h>
#include <graph/kernelspec/VendorAdmission.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <graph/kernelspec/VendorTensorLayoutSlot.h>
#include <helpers/MKLDNNStream.h>
#include <helpers/shape.h>
#include <system/Environment.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mkldnnUtils.h"

using namespace dnnl;

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace platforms {

namespace {

template <typename Fn>
static void layoutCopyRunSpin_(sd::LongType workItems, size_t totalBytes, Fn&& fn) {
  if (workItems <= 1 || totalBytes <= 65536) {
    if (workItems > 0) fn(0, workItems);
    return;
  }
  const sd::LongType envMax =
      std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::Environment::getInstance().maxMasterThreads()));
  const sd::LongType physMax = std::min<sd::LongType>(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    sd::LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->total / c->workers;
    const sd::LongType rem = c->total % c->workers;
    const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  const int workers = static_cast<int>(std::min<sd::LongType>(
      {workItems, physMax, totalBytes <= 1048576 ? 8LL : physMax,
       std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 32768))}));
  if (workers > 1) {
    SpinCtx ctx{&fn, workItems, workers};
    const bool ok = (workers <= 8) ? sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)
                                   : sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx);
    if (ok) return;
  }
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(func, 0, workItems, 1, std::min<sd::LongType>(workItems, physMax));
}

using kernelspec::callInts;
using kernelspec::LayoutExpansion;
using kernelspec::ResolvedProgramCall;
using kernelspec::VendorPrimitive;

bool isPermuteLike(LayoutExpansion expansion) {
  return expansion == LayoutExpansion::PERMUTE || expansion == LayoutExpansion::TRANSPOSE;
}
bool isConcatLike(LayoutExpansion expansion) { return expansion == LayoutExpansion::CONCAT; }
constexpr size_t kMaxConcatInputs = 3072;

bool isSplitLike(LayoutExpansion expansion) {
  return expansion == LayoutExpansion::SPLIT || expansion == LayoutExpansion::SPLIT_V ||
         expansion == LayoutExpansion::UNSTACK;
}

// The exact pre-existing dense-row-major requirement reshape.cpp's
// PLATFORM_CHECK(squeeze/flatten/flatten_2d, ENGINE_ONEDNN) already enforced
// (shape::isDenseRowMajor on BOTH operands) -- C-order only, narrower than
// DelegationBackend.h's denseInDeclaredOrder() (C-or-F), because the flat
// 1-D dnnl::reorder below assumes C-order element sequencing.
bool denseRowMajorPair(NDArray* input, NDArray* output) {
  return shape::isDenseRowMajor(input->shapeInfo()) && shape::isDenseRowMajor(output->shapeInfo());
}

// A layout copy moves each element's bytes (the byte carrier, LayoutCopyForm), so its one type fact is that the
// element is a fixed-width element the framework stores (ElementTypeTable.h's known() records: BOOL, both FP8
// formats, HALF, BFLOAT16, FLOAT32, DOUBLE and every 8/16/32/64-bit integer), held by the source and every
// destination alike. oneDNN's own memory table (OneDnnElements.h) is not consulted: no registered row describes an
// element to oneDNN at its own type. Which storages a row serves is its registration's (onednnOps.cpp).
bool layoutCopyStorage(DataType type) { return kernelspec::elementTypeInfo(type).known(); }

std::string copyTypeRejection(const char* what, DataType type, const std::vector<NDArray*>& outputs) {
  if (!layoutCopyStorage(type))
    return std::string(what) + ": no fixed-width element for " + DataTypeUtils::asString(type);
  for (NDArray* out : outputs)
    if (out != nullptr && out->dataType() != type)
      return std::string(what) + " copies one element type; an output holds " +
             DataTypeUtils::asString(out->dataType()) + " beside " + DataTypeUtils::asString(type);
  return "";
}

// How a layout copy describes its operands to oneDNN, and where it records what oneDNN chose for each primitive.
// The registered rows use the default: the byte carrier, nothing recorded. A layout copy computes nothing, but a
// reorder of an element at its own oneDNN type is arithmetic: simple_reorder computes
// src_scale * (x - src_zp) * dst_scale + dst_zp in f32, and jit_uni_reorder's transpose kernel holds every element in
// f32, while u8 -> u8 returns every byte value unchanged on every reorder implementation. The own-type description
// (byteCarrier = false) is kept only for oneDnnLayoutCopyFactsReport(), which records what oneDNN does with it.
struct LayoutCopyForm {
  // Describe every operand as dnnl u8 bytes (carrierCopy; concatCopy: byteCarrierDesc): the element's bytes, moved
  // as bytes, for any storage type.
  bool byteCarrier = true;
  // When set, one "<step>:<impl>[<src md>-><dst md>]" per primitive the copy runs is appended (';'-separated).
  std::string* trace = nullptr;
};

// One dnnl::reorder from `source` to `target` under the strict attribute, the primitive every LAYOUT/1 copy runs.
// The primitive descriptor is the one dnnl::reorder(source, target, attr) builds, made explicit so the
// implementation oneDNN chose can be recorded.
void layoutReorder(dnnl::memory& source, dnnl::memory& target, dnnl::stream& stream, const LayoutCopyForm& form,
                   const char* step) {
  dnnl::reorder::primitive_desc pd(source, target, kernelspec::oneDnnStrictAttr());
  if (form.trace != nullptr)
    onednnUtils::appendOneDnnTraceStep(*form.trace, step, pd.impl_info_str(),
                                       onednnUtils::oneDnnMdText(source.get_desc()), target.get_desc());
  dnnl::reorder(pd).execute(stream, source, target);
}

// The byte carrier of `layout` (LayoutCopyForm::byteCarrier): u8, the layout's axes at strides scaled by the
// element width, then one innermost axis of extent width and stride 1. A rank-0 layout is its one element's bytes.
dnnl::memory::desc byteCarrierDesc(const kernelspec::VendorTensorLayout& layout) {
  const auto width = static_cast<dnnl::memory::dim>(DataTypeUtils::sizeOfElement(layout.type));
  dnnl::memory::dims dims;
  dnnl::memory::dims strides;
  for (int d = 0; d < layout.rank; ++d) {
    dims.push_back(layout.dims[d]);
    strides.push_back(layout.vendorStrides[d] * width);
  }
  dims.push_back(width);
  strides.push_back(1);
  return dnnl::memory::desc(dims, dnnl::memory::data_type::u8, strides);
}

// One axis of a carrier copy: its extent and the source's and the target's element strides along it.
struct CarrierAxis {
  LongType extent;
  LongType sourceStride;
  LongType targetStride;
};

// Copies the elements `axes` (outermost first) address from `source` to `target` as bytes: dnnl::reorder of u8 whose
// dims are the axes plus the elements' own bytes and whose strides are the element strides times `width`. The
// description is made as small as the two operands allow, so every rank is described within DNNL_MAX_NDIMS:
//  - an extent-1 axis addresses nothing and is dropped; an extent-0 axis leaves nothing to copy;
//  - adjacent axes one stride walks in both operands are one axis;
//  - when the innermost axis is unit-stride in both operands its elements are one run of bytes, so the byte axis is
//    folded into it (extent * width at stride 1); otherwise the bytes are one more innermost axis (width, stride 1);
//  - a description still above DNNL_MAX_NDIMS takes its smallest axis out as a loop: one copy per index of it, each
//    from base + index * stride * width, which addresses the same elements.
// A rank-0 copy (every axis dropped) is the one element's bytes.
// General bit-exact byte-copy for non-overlapping strided views (any non-negative strides, any dtype width).
// Eliminates per-call dnnl::reorder::primitive_desc / dnnl::concat::primitive_desc JIT overhead on small-to-medium
// TTS split / split_v / unstack / slice / strided concat tensors while preserving exact element bytes.
static bool tryDirectCarrierByteCopy(const uint8_t* source, uint8_t* target, const std::vector<CarrierAxis>& merged,
                                     bool folded, LongType width) {
  if (source == nullptr || target == nullptr || width <= 0) return false;
  if (merged.size() > 12) return false;
  size_t totalElems = 1;
  uint64_t maxSrcOff = 0;
  uint64_t maxDstOff = 0;
  for (const CarrierAxis& ax : merged) {
    if (ax.extent <= 0) return true;
    if (ax.sourceStride < 0 || ax.targetStride < 0) return false;
    totalElems *= static_cast<size_t>(ax.extent);
    maxSrcOff += static_cast<uint64_t>(ax.extent - 1) * static_cast<uint64_t>(ax.sourceStride) *
                 static_cast<uint64_t>(width);
    maxDstOff += static_cast<uint64_t>(ax.extent - 1) * static_cast<uint64_t>(ax.targetStride) *
                 static_cast<uint64_t>(width);
  }
  const uintptr_t srcBegin = reinterpret_cast<uintptr_t>(source);
  const uintptr_t dstBegin = reinterpret_cast<uintptr_t>(target);
  const uintptr_t srcEnd = srcBegin + static_cast<uintptr_t>(maxSrcOff) + static_cast<uintptr_t>(width);
  const uintptr_t dstEnd = dstBegin + static_cast<uintptr_t>(maxDstOff) + static_cast<uintptr_t>(width);
  if (srcEnd < srcBegin || dstEnd < dstBegin) return false;
  if (!(srcEnd <= dstBegin || dstEnd <= srcBegin)) return false;

  const size_t elemW = static_cast<size_t>(width);
  const size_t totalBytes = totalElems * elemW;
  if (merged.empty()) {
    std::memcpy(target, source, elemW);
    return true;
  }
  if (folded) {
    const size_t stripBytes = static_cast<size_t>(merged.back().extent) * elemW;
    if (merged.size() == 1) {
      if (stripBytes <= 65536) {
        std::memcpy(target, source, stripBytes);
      } else {
        layoutCopyRunSpin_(static_cast<sd::LongType>(stripBytes), stripBytes,
                           [&](sd::LongType b0, sd::LongType b1) {
                             std::memcpy(target + b0, source + b0, static_cast<size_t>(b1 - b0));
                           });
      }
      return true;
    }
    const int outerRank = static_cast<int>(merged.size()) - 1;
    sd::LongType outerShape[12];
    sd::LongType srcByteStrides[12];
    sd::LongType dstByteStrides[12];
    sd::LongType outerCount = 1;
    for (int d = 0; d < outerRank; ++d) {
      outerShape[d] = merged[static_cast<size_t>(d)].extent;
      srcByteStrides[d] = merged[static_cast<size_t>(d)].sourceStride * width;
      dstByteStrides[d] = merged[static_cast<size_t>(d)].targetStride * width;
      outerCount *= outerShape[d];
    }
    layoutCopyRunSpin_(outerCount, totalBytes, [&](sd::LongType rStart, sd::LongType rEnd) {
      sd::LongType coords[12];
      sd::LongType rem = rStart;
      sd::LongType sOff = 0;
      sd::LongType dOff = 0;
      for (int d = outerRank - 1; d >= 0; --d) {
        const sd::LongType q = rem / outerShape[d];
        const sd::LongType c = rem - q * outerShape[d];
        coords[d] = c;
        sOff += c * srcByteStrides[d];
        dOff += c * dstByteStrides[d];
        rem = q;
      }
      for (sd::LongType r = rStart; r < rEnd; ++r) {
        std::memcpy(target + dOff, source + sOff, stripBytes);
        if (r + 1 < rEnd) {
          for (int d = outerRank - 1; d >= 0; --d) {
            ++coords[d];
            sOff += srcByteStrides[d];
            dOff += dstByteStrides[d];
            if (coords[d] < outerShape[d]) break;
            sOff -= outerShape[d] * srcByteStrides[d];
            dOff -= outerShape[d] * dstByteStrides[d];
            coords[d] = 0;
          }
        }
      }
    });
    return true;
  }

  // Non-folded innermost axis: copy element-by-element with typed fast paths for 1/2/4/8-byte elements.
  const sd::LongType innerCount = merged.back().extent;
  const sd::LongType innerSrcStep = merged.back().sourceStride * width;
  const sd::LongType innerDstStep = merged.back().targetStride * width;
  auto copyInner = [&](const uint8_t* sPtr, uint8_t* dPtr, sd::LongType n) {
    if (elemW == 4) {
      for (sd::LongType i = 0; i < n; ++i) {
        uint32_t v;
        std::memcpy(&v, sPtr + i * innerSrcStep, 4);
        std::memcpy(dPtr + i * innerDstStep, &v, 4);
      }
    } else if (elemW == 8) {
      for (sd::LongType i = 0; i < n; ++i) {
        uint64_t v;
        std::memcpy(&v, sPtr + i * innerSrcStep, 8);
        std::memcpy(dPtr + i * innerDstStep, &v, 8);
      }
    } else if (elemW == 2) {
      for (sd::LongType i = 0; i < n; ++i) {
        uint16_t v;
        std::memcpy(&v, sPtr + i * innerSrcStep, 2);
        std::memcpy(dPtr + i * innerDstStep, &v, 2);
      }
    } else if (elemW == 1) {
      for (sd::LongType i = 0; i < n; ++i) {
        dPtr[i * innerDstStep] = sPtr[i * innerSrcStep];
      }
    } else {
      for (sd::LongType i = 0; i < n; ++i) {
        std::memcpy(dPtr + i * innerDstStep, sPtr + i * innerSrcStep, elemW);
      }
    }
  };
  if (merged.size() == 1) {
    layoutCopyRunSpin_(innerCount, totalBytes, [&](sd::LongType i0, sd::LongType i1) {
      copyInner(source + i0 * innerSrcStep, target + i0 * innerDstStep, i1 - i0);
    });
    return true;
  }
  const int outerRank = static_cast<int>(merged.size()) - 1;
  sd::LongType outerShape[12];
  sd::LongType srcByteStrides[12];
  sd::LongType dstByteStrides[12];
  sd::LongType outerCount = 1;
  for (int d = 0; d < outerRank; ++d) {
    outerShape[d] = merged[static_cast<size_t>(d)].extent;
    srcByteStrides[d] = merged[static_cast<size_t>(d)].sourceStride * width;
    dstByteStrides[d] = merged[static_cast<size_t>(d)].targetStride * width;
    outerCount *= outerShape[d];
  }
  layoutCopyRunSpin_(outerCount, totalBytes, [&](sd::LongType rStart, sd::LongType rEnd) {
    sd::LongType coords[12];
    sd::LongType rem = rStart;
    sd::LongType sOff = 0;
    sd::LongType dOff = 0;
    for (int d = outerRank - 1; d >= 0; --d) {
      const sd::LongType q = rem / outerShape[d];
      const sd::LongType c = rem - q * outerShape[d];
      coords[d] = c;
      sOff += c * srcByteStrides[d];
      dOff += c * dstByteStrides[d];
      rem = q;
    }
    for (sd::LongType r = rStart; r < rEnd; ++r) {
      copyInner(source + sOff, target + dOff, innerCount);
      if (r + 1 < rEnd) {
        for (int d = outerRank - 1; d >= 0; --d) {
          ++coords[d];
          sOff += srcByteStrides[d];
          dOff += dstByteStrides[d];
          if (coords[d] < outerShape[d]) break;
          sOff -= outerShape[d] * srcByteStrides[d];
          dOff -= outerShape[d] * dstByteStrides[d];
          coords[d] = 0;
        }
      }
    }
  });
  return true;
}

void carrierCopy(uint8_t* source, uint8_t* target, const std::vector<CarrierAxis>& axes, LongType width,
                 dnnl::stream& stream, const LayoutCopyForm& form, const char* step) {
  std::vector<CarrierAxis> merged;
  for (const CarrierAxis& axis : axes) {
    if (axis.extent == 0) return;
    if (axis.extent == 1) continue;
    if (!merged.empty()) {
      CarrierAxis& outer = merged.back();
      if (outer.sourceStride == axis.sourceStride * axis.extent &&
          outer.targetStride == axis.targetStride * axis.extent) {
        outer = {outer.extent * axis.extent, axis.sourceStride, axis.targetStride};
        continue;
      }
    }
    merged.push_back(axis);
  }
  const bool folded = !merged.empty() && merged.back().sourceStride == 1 && merged.back().targetStride == 1;
  if (form.trace == nullptr && tryDirectCarrierByteCopy(source, target, merged, folded, width)) {
    return;
  }
  // oneDNN's memory_desc_init_by_strides rejects strided descriptors whose sorted bounding boxes overlap
  // (stride[outer] < extent[inner] * stride[inner]), even when the sampled element offsets are disjoint
  // (e.g. slicing a length-5 innermost axis at stride 3, extent 2: offsets 0 and 3 < 5, yet 2*3 = 6 > 5).
  auto findStrideOverlapAxis = [&](bool checkTarget) -> int {
    const size_t n = merged.size();
    if (n <= 1) return -1;
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    auto strideOf = [&](size_t idx) -> LongType {
      return checkTarget ? merged[idx].targetStride : merged[idx].sourceStride;
    };
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      const LongType sa = strideOf(a);
      const LongType sb = strideOf(b);
      if (sa != sb) return sa < sb;
      return merged[a].extent < merged[b].extent;
    });
    for (size_t i = 1; i < n; ++i) {
      const size_t inner = order[i - 1];
      const size_t outer = order[i];
      if (strideOf(outer) < merged[inner].extent * strideOf(inner)) {
        const bool innerFolded = folded && inner == n - 1;
        const bool outerFolded = folded && outer == n - 1;
        if (!outerFolded && (innerFolded || merged[outer].extent <= merged[inner].extent))
          return static_cast<int>(outer);
        return static_cast<int>(inner);
      }
    }
    return -1;
  };
  int peelAxis = -1;
  if (merged.size() + (folded ? 0 : 1) > static_cast<size_t>(DNNL_MAX_NDIMS)) {
    // Never the folded innermost axis: taking it out would unfold the bytes and leave the rank where it was.
    const size_t candidates = folded ? merged.size() - 1 : merged.size();
    size_t loop = 0;
    for (size_t d = 1; d < candidates; ++d)
      if (merged[d].extent < merged[loop].extent) loop = d;
    peelAxis = static_cast<int>(loop);
  } else {
    peelAxis = findStrideOverlapAxis(false);
    if (peelAxis < 0) peelAxis = findStrideOverlapAxis(true);
  }
  if (peelAxis >= 0) {
    const CarrierAxis taken = merged[static_cast<size_t>(peelAxis)];
    merged.erase(merged.begin() + static_cast<std::ptrdiff_t>(peelAxis));
    for (LongType i = 0; i < taken.extent; ++i)
      carrierCopy(source + i * taken.sourceStride * width, target + i * taken.targetStride * width, merged, width,
                  stream, form, step);
    return;
  }
  dnnl::memory::dims dims;
  dnnl::memory::dims sourceStrides;
  dnnl::memory::dims targetStrides;
  for (const CarrierAxis& axis : merged) {
    dims.push_back(axis.extent);
    sourceStrides.push_back(axis.sourceStride * width);
    targetStrides.push_back(axis.targetStride * width);
  }
  if (folded) {
    dims.back() *= width;
    sourceStrides.back() = 1;
    targetStrides.back() = 1;
  } else {
    dims.push_back(width);
    sourceStrides.push_back(1);
    targetStrides.push_back(1);
  }
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  dnnl::memory sourceMemory(dnnl::memory::desc(dims, dnnl::memory::data_type::u8, sourceStrides), engine, source);
  dnnl::memory targetMemory(dnnl::memory::desc(dims, dnnl::memory::data_type::u8, targetStrides), engine, target);
  layoutReorder(sourceMemory, targetMemory, stream, form, step);
}

// A flat C-order copy, correct only for a dense row-major pair (denseRowMajorPair above): one run of
// length * width bytes under the byte carrier (carrierCopy), or a 1-D reorder at the operands' own element type.
void flatCopy(NDArray* input, NDArray* output, const LayoutCopyForm& form = LayoutCopyForm()) {
  const onednnUtils::ElementwiseTeamScope team(input->lengthOf());
  dnnl::stream& stream = onednnUtils::threadStream();
  if (form.byteCarrier) {
    const auto width = static_cast<LongType>(DataTypeUtils::sizeOfElement(input->dataType()));
    carrierCopy(static_cast<uint8_t*>(input->buffer()), static_cast<uint8_t*>(output->buffer()),
                {{input->lengthOf(), 1, 1}}, width, stream, form, "reorder");
    stream.wait();
    return;
  }

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  dnnl::memory::dims flatDims = {static_cast<dnnl::memory::dim>(input->lengthOf())};
  const dnnl::memory::desc flat_md(flatDims, onednnUtils::storageType(input->dataType()),
                                   dnnl::memory::format_tag::a);
  dnnl::memory in_mem(flat_md, engine, input->buffer());
  dnnl::memory out_mem(flat_md, engine, output->buffer());
  layoutReorder(in_mem, out_mem, stream, form, "reorder");
  stream.wait();
}

// transpose.cpp's existing transposeMKLDNN, unchanged: oneDNN's reorder
// primitive mis-materializes a non-contiguous permuted VIEW (the SmolDocling
// patch-embed regression -- DelegationBackend.h's denseInDeclaredOrder() doc
// comment has the exact numbers), so this bypasses oneDNN entirely and always
// materializes through the same permuted-view + stride-aware assign the
// generic transpose op (generic/shape/transpose.cpp) uses -- correct for any
// input, contiguous or view, and any permutation.
void permuteCopy(NDArray* input, NDArray* output, const std::vector<LongType>& permutation) {
  std::vector<LongType> perm(permutation);
  NDArray* permuted = input->permute(perm, false, false);
  // Fast 0-ULP bit-exact contiguous-strip memcpy for dense C-order output when the permuted view
  // has a contiguous trailing strip >= 64 bytes (e.g. Vision pixel-shuffle {0,1,3,2,4,5} with
  // inner dim 768 = 3 KB, or BSHD<->BHSD {0,2,1,3} with headDim 64-256).
  const int pRank = permuted->rankOf();
  if (!permuted->isS() && !output->isS() && permuted->dataType() == output->dataType() &&
      output->ordering() == 'c' && shape::strideDescendingCAscendingF(output->shapeInfo()) &&
      pRank >= 2 && pRank <= 12 && permuted->lengthOf() > 0 &&
      permuted->lengthOf() == output->lengthOf()) {
    const size_t elemBytes = static_cast<size_t>(DataTypeUtils::sizeOfElement(permuted->dataType()));
    const auto* inBytes = reinterpret_cast<const uint8_t*>(permuted->bufferWithOffset(0));
    auto* outBytes = reinterpret_cast<uint8_t*>(output->bufferWithOffset(0));
    if (elemBytes > 0 && inBytes != nullptr && outBytes != nullptr && inBytes != outBytes) {
      LongType innerElems = 1;
      int splitAxis = pRank;
      for (int d = pRank - 1; d >= 0; --d) {
        const LongType sz = permuted->sizeAt(d);
        if (sz <= 1) {
          splitAxis = d;
          continue;
        }
        if (permuted->strideAt(d) == innerElems) {
          innerElems *= sz;
          splitAxis = d;
        } else {
          break;
        }
      }
      const size_t stripBytes = static_cast<size_t>(innerElems) * elemBytes;
      if (stripBytes >= 64) {
        const LongType totalElems = permuted->lengthOf();
        const LongType outerCount = totalElems / innerElems;
        if (outerCount <= 1) {
          std::memcpy(outBytes, inBytes, static_cast<size_t>(totalElems) * elemBytes);
          output->tickWriteHost();
          delete permuted;
          return;
        }
        LongType outerShape[12];
        LongType outerSrcByteStrides[12];
        int outerRank = 0;
        for (int d = 0; d < splitAxis; ++d) {
          const LongType sz = permuted->sizeAt(d);
          if (sz > 1) {
            outerShape[outerRank] = sz;
            outerSrcByteStrides[outerRank] = permuted->strideAt(d) * static_cast<LongType>(elemBytes);
            ++outerRank;
          }
        }
        auto copyRange = [&](LongType rStart, LongType rStop) {
          LongType coords[12];
          LongType rem = rStart;
          LongType srcOff = 0;
          for (int d = outerRank - 1; d >= 0; --d) {
            const LongType q = rem / outerShape[d];
            const LongType c = rem - q * outerShape[d];
            coords[d] = c;
            srcOff += c * outerSrcByteStrides[d];
            rem = q;
          }
          for (LongType r = rStart; r < rStop; ++r) {
            std::memcpy(outBytes + static_cast<size_t>(r) * stripBytes, inBytes + srcOff, stripBytes);
            if (r + 1 < rStop) {
              for (int d = outerRank - 1; d >= 0; --d) {
                ++coords[d];
                srcOff += outerSrcByteStrides[d];
                if (coords[d] < outerShape[d]) break;
                srcOff -= outerShape[d] * outerSrcByteStrides[d];
                coords[d] = 0;
              }
            }
          }
        };
        const size_t totalBytes = static_cast<size_t>(totalElems) * elemBytes;
        layoutCopyRunSpin_(outerCount, totalBytes, copyRange);
        output->tickWriteHost();
        delete permuted;
        return;
      }
    }
  }
  output->assign(permuted);
  delete permuted;
}

// CONCAT: ports concat.cpp's concatMKLDNN verbatim. oneDNN's own strided
// memory descriptor (onednnUtils::setBlockStrides) already tolerates an
// arbitrary-stride operand here -- unlike TRANSPOSE's dnnl::reorder, which
// does not (the SmolDocling regression) -- so CONCAT never needs a
// dense-operand admission rule; concat.cpp's own PLATFORM_CHECK never had one
// either.
void concatCopy(const std::vector<NDArray*>& nonEmpty, NDArray& output, int axis,
                const LayoutCopyForm& form = LayoutCopyForm()) {
  // The registered rows run the byte carrier: every operand is u8 bytes with one more innermost axis (CONCAT's
  // output rank is < 7, so the description stays within DNNL_MAX_NDIMS), and `axis` names the same logical axis.
  // The own-type form (oneDNN's storage table, OneDnnElements.h) is the facts report's.
  if (axis < 0) axis += output.rankOf();

  // Fast bit-exact byte-copy path for concat without diagnostic tracing:
  // avoids per-call dnnl::concat::primitive_desc construction (~100 us overhead on small TTS tensors).
  if (form.trace == nullptr && output.rankOf() > 0 && axis >= 0 && axis < output.rankOf() &&
      output.buffer() != nullptr) {
    const size_t elemBytes = DataTypeUtils::sizeOfElement(output.dataType());
    const bool outDenseRM = shape::isDenseRowMajor(output.shapeInfo());
    bool canFastDenseConcat = outDenseRM && (elemBytes > 0);
    bool canGeneralStridedConcat = (elemBytes > 0) && (output.rankOf() <= 12);
    for (NDArray* src : nonEmpty) {
      if (src == nullptr || src->buffer() == nullptr || src->buffer() == output.buffer() ||
          DataTypeUtils::sizeOfElement(src->dataType()) != elemBytes) {
        canFastDenseConcat = false;
        canGeneralStridedConcat = false;
        break;
      }
      if (src->rankOf() > 0 && !shape::isDenseRowMajor(src->shapeInfo())) {
        canFastDenseConcat = false;
      }
      if (src->rankOf() != 0 && src->rankOf() != output.rankOf()) {
        canGeneralStridedConcat = false;
      }
    }
    if (canFastDenseConcat) {
      sd::LongType outerSize = 1;
      for (int d = 0; d < axis; ++d) outerSize *= output.sizeAt(d);
      sd::LongType innerElems = 1;
      for (int d = axis + 1; d < output.rankOf(); ++d) innerElems *= output.sizeAt(d);
      const size_t innerBytes = static_cast<size_t>(innerElems) * elemBytes;
      const size_t outAxisBytes = static_cast<size_t>(output.sizeAt(axis)) * innerBytes;
      auto* outBytes = static_cast<uint8_t*>(output.buffer());
      const size_t totalBytes = static_cast<size_t>(output.lengthOf()) * elemBytes;
      if (outerSize == 1) {
        size_t byteOff = 0;
        for (NDArray* src : nonEmpty) {
          const size_t srcBytes = static_cast<size_t>(src->lengthOf()) * elemBytes;
          if (srcBytes > 0) std::memcpy(outBytes + byteOff, src->buffer(), srcBytes);
          byteOff += srcBytes;
        }
        return;
      }
      const size_t nSrc = nonEmpty.size();
      const uint8_t* srcPtrStack[32];
      size_t srcChunkStack[32];
      size_t dstOffStack[32];
      std::vector<const uint8_t*> srcPtrHeap;
      std::vector<size_t> srcChunkHeap;
      std::vector<size_t> dstOffHeap;
      const uint8_t** srcPtrs = srcPtrStack;
      size_t* srcChunks = srcChunkStack;
      size_t* dstOffs = dstOffStack;
      if (nSrc > 32) {
        srcPtrHeap.resize(nSrc);
        srcChunkHeap.resize(nSrc);
        dstOffHeap.resize(nSrc);
        srcPtrs = srcPtrHeap.data();
        srcChunks = srcChunkHeap.data();
        dstOffs = dstOffHeap.data();
      }
      size_t curOff = 0;
      for (size_t i = 0; i < nSrc; ++i) {
        srcPtrs[i] = static_cast<const uint8_t*>(nonEmpty[i]->buffer());
        const sd::LongType ext = (nonEmpty[i]->rankOf() == 0) ? 1 : nonEmpty[i]->sizeAt(axis);
        srcChunks[i] = static_cast<size_t>(ext) * innerBytes;
        dstOffs[i] = curOff;
        curOff += srcChunks[i];
      }
      layoutCopyRunSpin_(outerSize, totalBytes, [&](sd::LongType rStart, sd::LongType rEnd) {
        for (sd::LongType r = rStart; r < rEnd; ++r) {
          uint8_t* dstRow = outBytes + static_cast<size_t>(r) * outAxisBytes;
          for (size_t i = 0; i < nSrc; ++i) {
            const size_t chunk = srcChunks[i];
            if (chunk > 0) std::memcpy(dstRow + dstOffs[i], srcPtrs[i] + static_cast<size_t>(r) * chunk, chunk);
          }
        }
      });
      return;
    }
    if (canGeneralStridedConcat) {
      const LongType width = static_cast<LongType>(elemBytes);
      auto* outBytes = static_cast<uint8_t*>(output.buffer());
      const int outRank = output.rankOf();
      const LongType outAxisStride = output.strideAt(axis);
      // Pre-check that no source overlaps the output's byte span before mutating output.
      uint64_t outMaxOff = 0;
      bool validOutStrides = (outAxisStride >= 0);
      for (int d = 0; d < outRank && validOutStrides; ++d) {
        if (output.strideAt(d) < 0) {
          validOutStrides = false;
          break;
        }
        if (output.sizeAt(d) > 1) {
          outMaxOff += static_cast<uint64_t>(output.sizeAt(d) - 1) * static_cast<uint64_t>(output.strideAt(d)) *
                       static_cast<uint64_t>(width);
        }
      }
      const uintptr_t outBegin = reinterpret_cast<uintptr_t>(outBytes);
      const uintptr_t outEnd = outBegin + static_cast<uintptr_t>(outMaxOff) + static_cast<uintptr_t>(width);
      bool allNonOverlap = validOutStrides && (outEnd >= outBegin);
      for (NDArray* src : nonEmpty) {
        if (!allNonOverlap) break;
        if (src->lengthOf() == 0) continue;
        uint64_t srcMaxOff = 0;
        for (int d = 0; d < src->rankOf(); ++d) {
          if (src->strideAt(d) < 0) {
            allNonOverlap = false;
            break;
          }
          if (src->sizeAt(d) > 1) {
            srcMaxOff += static_cast<uint64_t>(src->sizeAt(d) - 1) * static_cast<uint64_t>(src->strideAt(d)) *
                         static_cast<uint64_t>(width);
          }
        }
        const uintptr_t sBegin = reinterpret_cast<uintptr_t>(src->buffer());
        const uintptr_t sEnd = sBegin + static_cast<uintptr_t>(srcMaxOff) + static_cast<uintptr_t>(width);
        if (sEnd < sBegin || !(sEnd <= outBegin || outEnd <= sBegin)) {
          allNonOverlap = false;
        }
      }
      if (allNonOverlap) {
        LongType axisOff = 0;
        for (NDArray* src : nonEmpty) {
          const LongType ext = (src->rankOf() == 0) ? 1 : src->sizeAt(axis);
          if (src->lengthOf() > 0) {
            std::vector<CarrierAxis> merged;
            for (int d = 0; d < outRank; ++d) {
              const LongType dim = (src->rankOf() == 0) ? 1 : src->sizeAt(d);
              const LongType sStr = (src->rankOf() == 0) ? 1 : src->strideAt(d);
              const LongType dStr = output.strideAt(d);
              if (dim <= 1) continue;
              if (!merged.empty()) {
                CarrierAxis& outer = merged.back();
                if (outer.sourceStride == sStr * dim && outer.targetStride == dStr * dim) {
                  outer = {outer.extent * dim, sStr, dStr};
                  continue;
                }
              }
              merged.push_back({dim, sStr, dStr});
            }
            const bool folded = !merged.empty() && merged.back().sourceStride == 1 && merged.back().targetStride == 1;
            tryDirectCarrierByteCopy(static_cast<const uint8_t*>(src->buffer()),
                                     outBytes + axisOff * outAxisStride * width, merged, folded, width);
          }
          axisOff += ext;
        }
        return;
      }
    }
  }
  const bool carrier = form.byteCarrier;
  const dnnl::memory::data_type type =
      carrier ? dnnl::memory::data_type::u8 : onednnUtils::storageType(output.dataType());

  std::vector<dnnl::memory::desc> x_user_md(nonEmpty.size()), x_mkl_md(nonEmpty.size());
  for (size_t i = 0; i < nonEmpty.size(); ++i) {
    if (carrier) {
      if (nonEmpty[i]->rankOf() == 0) {
        // Generic concat promotes rank-0 scalars to length-1 vectors along axis 0.
        const auto width = static_cast<dnnl::memory::dim>(DataTypeUtils::sizeOfElement(nonEmpty[i]->dataType()));
        x_user_md[i] = x_mkl_md[i] = dnnl::memory::desc({1, width}, dnnl::memory::data_type::u8, {width, 1});
      } else {
        x_user_md[i] = x_mkl_md[i] = byteCarrierDesc(kernelspec::vendorTensorLayoutOf(*nonEmpty[i]));
      }
      continue;
    }
    if (nonEmpty[i]->rankOf() == 0) {
      x_user_md[i] = x_mkl_md[i] = dnnl::memory::desc({1}, type, dnnl::memory::format_tag::a);
      continue;
    }
    dnnl::memory::dims dims = *nonEmpty[i]->getShapeAsFlatVector();
    x_user_md[i] = x_mkl_md[i] = dnnl::memory::desc(dims, type, onednnUtils::getFormat(*nonEmpty[i]));
    onednnUtils::setBlockStrides(*nonEmpty[i], x_user_md[i]);
  }

  dnnl::memory::dims dims = *output.getShapeAsFlatVector();
  if (carrier) dims.push_back(static_cast<dnnl::memory::dim>(DataTypeUtils::sizeOfElement(output.dataType())));
  dnnl::memory::desc z_mkl_md = dnnl::memory::desc(dims, type, dnnl::memory::format_tag::any);
  dnnl::memory::desc z_user_md;
  if (carrier) {
    z_user_md = byteCarrierDesc(kernelspec::vendorTensorLayoutOf(output));
  } else {
    z_user_md = dnnl::memory::desc(dims, type, onednnUtils::getFormat(output));
    onednnUtils::setBlockStrides(output, z_user_md);
  }

  std::unordered_map<int, dnnl::memory> args;
  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  dnnl::concat::primitive_desc op_prim_desc(engine, z_mkl_md, axis, x_mkl_md, kernelspec::oneDnnStrictAttr());
  const onednnUtils::ElementwiseTeamScope team(output.lengthOf());
  dnnl::stream& stream = onednnUtils::threadStream();

  // A traced copy records loadDataToMklStream's staging reorders ("load") with the rest.
  std::string sources;
  for (size_t i = 0; i < nonEmpty.size(); ++i) {
    onednnUtils::loadDataToMklStream(*nonEmpty[i], engine, stream, x_user_md[i], op_prim_desc.src_desc(i),
                                     args[DNNL_ARG_MULTIPLE_SRC + i], form.trace);
    if (form.trace != nullptr) sources += (i == 0 ? "" : "+") + onednnUtils::oneDnnMdText(op_prim_desc.src_desc(i));
  }
  auto z_user_mem = onednnUtils::loadDataToMklStream(output, engine, stream, z_user_md, op_prim_desc.dst_desc(),
                                                      args[DNNL_ARG_DST], form.trace);
  if (form.trace != nullptr)
    onednnUtils::appendOneDnnTraceStep(*form.trace, "concat", op_prim_desc.impl_info_str(), sources,
                                       op_prim_desc.dst_desc());
  dnnl::concat(op_prim_desc).execute(stream, args);
  if (op_prim_desc.dst_desc() != z_user_mem.get_desc())
    layoutReorder(args[DNNL_ARG_DST], z_user_mem, stream, form, "concat_destination");
  stream.wait();
}

// SPLIT/SPLIT_V/UNSTACK: ports split.cpp's splitMemoryDesc/splitMKLDNN
// verbatim, including its existing densify-before-reorder fix for a
// non-contiguous VIEW input (dup('c')). The Lead's explicit instruction
// (ADR-0159 2026-10-30 third follow-up) was to express this through
// DelegationBackend's existing central densify step rather than invent a new
// one; this inlines the exact shape::strideDescendingCAscendingF check
// denseC() wraps (DelegationBackend.cpp), called directly rather than through
// an OperandBinding chain because split_v's zero-extent outputs need an
// exception (splitOutputsAdmitted below) no adapter's own call site carries.
dnnl::memory::desc splitMemoryDesc(NDArray& arr) {
  dnnl::memory::dims dims;
  onednnUtils::getDims(&arr, arr.rankOf(), dims);
  dnnl::memory::desc md(dims, onednnUtils::storageType(arr.dataType()), onednnUtils::getFormat(arr));
  onednnUtils::setBlockStrides(arr, md);
  return md;
}

// `removesAxis` is UNSTACK: each output is the input's extent-1 slice at `axis` with that axis
// dropped, so it has one dimension fewer than the input and its own dims name neither the extent
// nor the slice. The slice is cut at the input's rank (submemory_desc takes dims and offsets of
// the parent's rank) and then described at the output's rank by dropping the extent-1 axis
// (desc::reshape keeps every other axis' stride and the slice's offset), which gives the reorder
// a source and a destination of equal dims.
void splitCopy(NDArray* input, const std::vector<NDArray*>& outputs, int axis, bool removesAxis,
               const LayoutCopyForm& form = LayoutCopyForm()) {
  if (axis < 0) axis += input->rankOf();

  // Fast bit-exact byte-copy path for dense C-order split/split_v/unstack without diagnostic tracing:
  // avoids per-output dnnl::reorder::primitive_desc construction (~139 us overhead per split on small TTS tensors).
  if (form.trace == nullptr && input != nullptr && input->rankOf() > 0 && axis >= 0 && axis < input->rankOf() &&
      shape::isDenseRowMajor(input->shapeInfo()) && input->buffer() != nullptr) {
    const size_t elemBytes = DataTypeUtils::sizeOfElement(input->dataType());
    bool canFastSplit = (elemBytes > 0);
    for (NDArray* out : outputs) {
      if (out == nullptr) {
        canFastSplit = false;
        break;
      }
      if (out->lengthOf() == 0) continue;
      if (out->buffer() == nullptr || out->buffer() == input->buffer() ||
          DataTypeUtils::sizeOfElement(out->dataType()) != elemBytes) {
        canFastSplit = false;
        break;
      }
      if (out->rankOf() > 0 && !shape::isDenseRowMajor(out->shapeInfo())) {
        canFastSplit = false;
        break;
      }
    }
    if (canFastSplit) {
      sd::LongType outerSize = 1;
      for (int d = 0; d < axis; ++d) outerSize *= input->sizeAt(d);
      sd::LongType innerElems = 1;
      for (int d = axis + 1; d < input->rankOf(); ++d) innerElems *= input->sizeAt(d);
      const size_t innerBytes = static_cast<size_t>(innerElems) * elemBytes;
      const size_t inAxisBytes = static_cast<size_t>(input->sizeAt(axis)) * innerBytes;
      const auto* inBytes = static_cast<const uint8_t*>(input->buffer());
      const size_t totalBytes = static_cast<size_t>(input->lengthOf()) * elemBytes;
      if (outerSize == 1) {
        size_t byteOff = 0;
        for (NDArray* out : outputs) {
          const sd::LongType ext = removesAxis ? 1 : out->sizeAt(axis);
          const size_t chunkBytes = static_cast<size_t>(ext) * innerBytes;
          if (out->lengthOf() > 0 && chunkBytes > 0) {
            std::memcpy(out->buffer(), inBytes + byteOff, chunkBytes);
          }
          byteOff += chunkBytes;
        }
        return;
      }
      const size_t nOut = outputs.size();
      uint8_t* dstPtrStack[32];
      size_t dstChunkStack[32];
      size_t srcOffStack[32];
      std::vector<uint8_t*> dstPtrHeap;
      std::vector<size_t> dstChunkHeap;
      std::vector<size_t> srcOffHeap;
      uint8_t** dstPtrs = dstPtrStack;
      size_t* dstChunks = dstChunkStack;
      size_t* srcOffs = srcOffStack;
      if (nOut > 32) {
        dstPtrHeap.resize(nOut);
        dstChunkHeap.resize(nOut);
        srcOffHeap.resize(nOut);
        dstPtrs = dstPtrHeap.data();
        dstChunks = dstChunkHeap.data();
        srcOffs = srcOffHeap.data();
      }
      size_t curOff = 0;
      for (size_t i = 0; i < nOut; ++i) {
        const sd::LongType ext = removesAxis ? 1 : outputs[i]->sizeAt(axis);
        const size_t chunk = static_cast<size_t>(ext) * innerBytes;
        dstPtrs[i] = (outputs[i]->lengthOf() > 0) ? static_cast<uint8_t*>(outputs[i]->buffer()) : nullptr;
        dstChunks[i] = chunk;
        srcOffs[i] = curOff;
        curOff += chunk;
      }
      layoutCopyRunSpin_(outerSize, totalBytes, [&](sd::LongType rStart, sd::LongType rEnd) {
        for (sd::LongType r = rStart; r < rEnd; ++r) {
          const uint8_t* srcRow = inBytes + static_cast<size_t>(r) * inAxisBytes;
          for (size_t i = 0; i < nOut; ++i) {
            const size_t chunk = dstChunks[i];
            if (dstPtrs[i] != nullptr && chunk > 0) {
              std::memcpy(dstPtrs[i] + static_cast<size_t>(r) * chunk, srcRow + srcOffs[i], chunk);
            }
          }
        }
      });
      return;
    }
  }

  const onednnUtils::ElementwiseTeamScope team(input->lengthOf());
  dnnl::stream& stream = onednnUtils::threadStream();
  if (form.byteCarrier) {
    // Output axis j reads input axis j (UNSTACK: the input axes other than `axis`, so a vector's outputs are rank-0
    // elements), and output i starts on `axis` where output i - 1 ended. carrierCopy reads the input at its own
    // strides, so a non-contiguous input is copied where it is, never densified first.
    const auto width = static_cast<LongType>(DataTypeUtils::sizeOfElement(input->dataType()));
    LongType offset = 0;
    for (NDArray* out : outputs) {
      std::vector<CarrierAxis> axes;
      for (int j = 0; j < out->rankOf(); ++j) {
        const int inputAxis = removesAxis && j >= axis ? j + 1 : j;
        axes.push_back({out->sizeAt(j), input->strideAt(inputAxis), out->strideAt(j)});
      }
      carrierCopy(static_cast<uint8_t*>(input->buffer()) + offset * input->strideAt(axis) * width,
                  static_cast<uint8_t*>(out->buffer()), axes, width, stream, form, "reorder");
      offset += removesAxis ? 1 : out->sizeAt(axis);
    }
    stream.wait();
    return;
  }

  NDArray* in = input;
  NDArray* inContig = nullptr;
  if (!shape::strideDescendingCAscendingF(input->shapeInfo())) {
    inContig = input->dup('c');
    in = inContig;
  }

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  const dnnl::memory::desc input_md = splitMemoryDesc(*in);

  LongType offset = 0;
  for (size_t i = 0; i < outputs.size(); i++) {
    NDArray* out = outputs[i];
    const LongType extent = removesAxis ? 1 : out->sizeAt(axis);
    if (out->lengthOf() == 0) {
      offset += extent;
      continue;
    }
    dnnl::memory::dims outDims;
    onednnUtils::getDims(out, out->rankOf(), outDims);
    dnnl::memory::dims sliceDims = outDims;
    if (removesAxis) sliceDims.insert(sliceDims.begin() + axis, 1);
    dnnl::memory::dims offsets(in->rankOf(), 0);
    offsets[axis] = offset;
    dnnl::memory::desc slice_md = input_md.submemory_desc(sliceDims, offsets);
    if (removesAxis) slice_md = slice_md.reshape(outDims);
    dnnl::memory submem(slice_md, engine, in->buffer());
    dnnl::memory out_mem(splitMemoryDesc(*out), engine, out->buffer());
    layoutReorder(submem, out_mem, stream, form, "reorder");
    offset += extent;
  }
  stream.wait();

  if (inContig != nullptr) delete inContig;
}

// Every output reordered through splitMemoryDesc describes a dense C- or F-order array exactly;
// a zero-length output (split_v's allowed empty part) has no element to check. Element types are
// copyTypeRejection's.
bool splitOutputsDense(const std::vector<NDArray*>& outputs) {
  for (NDArray* out : outputs)
    if (out->lengthOf() != 0 && !shape::strideDescendingCAscendingF(out->shapeInfo())) return false;
  return true;
}

// SLICE: the window LayoutContract resolved is a strided view of the input. Output coordinate i
// on output axis slice_output_axis[d] reads input coordinate slice_begin[d] + i * slice_stride[d]
// of input axis d, so the view steps slice_stride[d] input strides along that axis and starts
// sum_d slice_begin[d] * inputStride[d] elements past the input's first element. An input axis
// the window shrinks away (slice_output_axis -1) only moves that start; an output axis no input
// axis lands on (a new axis) holds one element. `shapeInfo` describes the view at the output's
// own rank and dims, so one dnnl::reorder copies it into the output.
struct SliceWindow {
  std::vector<LongType> shapeInfo;
  LongType offset = 0;
  std::string rejection;
};

SliceWindow sliceWindow(NDArray& input, NDArray& output, const std::vector<LongType>& begin,
                        const std::vector<LongType>& stride, const std::vector<LongType>& outputAxis) {
  SliceWindow window;
  const size_t rank = static_cast<size_t>(input.rankOf());
  const int outRank = output.rankOf();
  if (begin.size() != rank || stride.size() != rank || outputAxis.size() != rank) {
    window.rejection = "SLICE needs one begin, stride and output axis per input axis";
    return window;
  }
  window.shapeInfo.assign(shape::shapeInfoLength(outRank), 0);
  LongType* info = window.shapeInfo.data();
  info[0] = outRank;
  std::vector<bool> landed(static_cast<size_t>(outRank), false);
  for (size_t d = 0; d < rank; ++d) {
    const LongType inputStride = input.strideAt(static_cast<int>(d));
    window.offset += begin[d] * inputStride;
    const LongType axis = outputAxis[d];
    if (axis < 0) continue;
    if (axis >= outRank || landed[static_cast<size_t>(axis)]) {
      window.rejection = "SLICE lands an input axis on an output axis the output does not have, or has twice";
      return window;
    }
    landed[static_cast<size_t>(axis)] = true;
    shape::shapeOf(info)[axis] = output.sizeAt(static_cast<int>(axis));
    shape::stride(info)[axis] = stride[d] * inputStride;
  }
  for (int axis = 0; axis < outRank; ++axis) {
    if (landed[static_cast<size_t>(axis)]) continue;
    if (output.sizeAt(axis) != 1) {
      window.rejection = "SLICE output holds more than one element on an axis no input axis lands on";
      return window;
    }
    shape::shapeOf(info)[axis] = 1;
    shape::stride(info)[axis] = 1;
  }
  shape::setOrder(info, 'c');
  ArrayOptions::setDataType(info, input.dataType());
  return window;
}

// What the byte carrier copies of a slice operand: any fixed-width element (layoutCopyStorage), at non-negative
// explicit strides (a reversed window, slice_stride < 0, is the generic op's), at any rank (carrierCopy describes
// every rank within DNNL_MAX_NDIMS). A rank-0 operand is its one element.
kernelspec::VendorOperandRule sliceOperandRule() {
  kernelspec::VendorOperandRule rule;
  rule.vendor = "oneDNN SLICE";
  rule.storageMapped = &layoutCopyStorage;
  return rule;
}

// The explicit-stride descriptor of `layout`'s elements, from the one central description of a
// view (VendorTensorLayout::vendorStrides: size-1 axes normalized).
dnnl::memory::desc stridedDesc(const kernelspec::VendorTensorLayout& layout) {
  const dnnl::memory::data_type type = onednnUtils::storageType(layout.type);
  if (layout.rank == 0) return dnnl::memory::desc({1}, type, dnnl::memory::format_tag::a);
  return dnnl::memory::desc(dnnl::memory::dims(layout.dims.begin(), layout.dims.end()), type,
                            dnnl::memory::dims(layout.vendorStrides.begin(), layout.vendorStrides.end()));
}

void sliceCopy(NDArray* input, NDArray* output, const SliceWindow& window,
               const LayoutCopyForm& form = LayoutCopyForm()) {
  dnnl::stream& stream = onednnUtils::threadStream();

  const kernelspec::VendorTensorLayout windowLayout =
      kernelspec::VendorTensorLayout::fromShapeInfo(window.shapeInfo.data());
  const kernelspec::VendorTensorLayout outputLayout = kernelspec::vendorTensorLayoutOf(*output);
  const onednnUtils::ElementwiseTeamScope team(output->lengthOf());
  if (form.byteCarrier) {
    // The window and the output have the same rank and dims (sliceWindow); each axis pairs their strides.
    std::vector<CarrierAxis> axes;
    for (int d = 0; d < windowLayout.rank; ++d)
      axes.push_back({windowLayout.dims[d], windowLayout.strides[d], outputLayout.strides[d]});
    carrierCopy(static_cast<uint8_t*>(input->bufferWithOffset(window.offset)), static_cast<uint8_t*>(output->buffer()),
                axes, static_cast<LongType>(DataTypeUtils::sizeOfElement(output->dataType())), stream, form, "reorder");
  } else {
    auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
    dnnl::memory source(stridedDesc(windowLayout), engine, input->bufferWithOffset(window.offset));
    dnnl::memory target(stridedDesc(outputLayout), engine, output->buffer());
    layoutReorder(source, target, stream, form, "reorder");
  }
  stream.wait();
}

class OneDnnLayoutPrimitive final : public VendorPrimitive {
 public:
  const char* name() const override { return "oneDnnLayout"; }

  // "expansion" always (a LayoutRegionMapping constraint); then "axis" for CONCAT/SPLIT-like
  // rows, "permutation" for PERMUTE-like rows and the resolved window for SLICE rows, chosen by
  // the row's own expansion constraint.
  std::vector<const char*> attributeReads(const kernelspec::ProgramApiMapping& mapping) const override {
    std::vector<const char*> reads = {"expansion"};
    for (const auto& constraint : mapping.constraints) {
      if (constraint.name != "expansion" || constraint.integers.empty()) continue;
      const auto expansion = static_cast<LayoutExpansion>(constraint.integers[0]);
      if (isConcatLike(expansion) || isSplitLike(expansion)) {
        reads.push_back("axis");
      } else if (isPermuteLike(expansion)) {
        reads.push_back("permutation");
      } else if (expansion == LayoutExpansion::RESHAPE) {
        reads.push_back("fortran_order_flatten");
      } else if (expansion == LayoutExpansion::SLICE) {
        reads.push_back("slice_begin");
        reads.push_back("slice_stride");
        reads.push_back("slice_output_axis");
      }
    }
    return reads;
  }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs) const override {
    const auto expansion = static_cast<LayoutExpansion>(callInts(call, "expansion").at(0));
    if (isConcatLike(expansion)) {
      if (outputs.empty() || outputs.at(0) == nullptr) return "CONCAT has no output";
      NDArray* output = outputs.at(0);
      if (output->rankOf() >= 7) return "CONCAT output rank must be < 7";
      // concat.cpp's own PLATFORM_CHECK bound on the source count of one dnnl::concat primitive.
      if (inputs.size() > kMaxConcatInputs) return "CONCAT takes at most 3072 inputs";
      if (!output->isEmpty() && output->rankOf() > 0) {
        const kernelspec::VendorTensorLayout outLayout = kernelspec::vendorTensorLayoutOf(*output);
        if (outLayout.hasNegativeStride()) return "CONCAT output has a negative stride";
        if (outLayout.hasZeroStride()) return "CONCAT output has a zero stride on a size>1 axis";
      }
      for (NDArray* input : inputs) {
        if (input != nullptr && !input->isEmpty()) {
          if (input->dataType() != output->dataType())
            return "CONCAT requires every non-empty input to share the output's dtype";
          if (input->rankOf() > 0) {
            const kernelspec::VendorTensorLayout inLayout = kernelspec::vendorTensorLayoutOf(*input);
            if (inLayout.hasNegativeStride()) return "CONCAT input has a negative stride";
            if (inLayout.hasZeroStride()) return "CONCAT input has a zero stride on a size>1 axis";
          }
        }
      }
      return copyTypeRejection("CONCAT", output->dataType(), {});
    }
    if (isSplitLike(expansion)) {
      if (inputs.empty() || inputs.at(0) == nullptr) return "SPLIT has no data input";
      NDArray* input = inputs.at(0);
      if (input->isEmpty()) return "SPLIT input must not be empty";
      // carrierCopy describes every rank, and a rank-0 output (UNSTACK of a vector) as its one element's bytes.
      if (input->rankOf() <= 0) return "SPLIT input must have an axis to split";
      const kernelspec::VendorTensorLayout inLayout = kernelspec::vendorTensorLayoutOf(*input);
      if (inLayout.hasNegativeStride()) return "SPLIT input has a negative stride";
      if (inLayout.hasZeroStride()) return "SPLIT input has a zero stride on a size>1 axis";
      for (NDArray* out : outputs)
        if (out == nullptr) return "SPLIT has an unbound output";
      const std::string types = copyTypeRejection("SPLIT", input->dataType(), outputs);
      if (!types.empty()) return types;
      if (!splitOutputsDense(outputs)) return "SPLIT requires dense (or zero-length) outputs";
      return "";
    }
    if (isPermuteLike(expansion)) return "";
    if (expansion == LayoutExpansion::SLICE) {
      if (inputs.size() != 1 || inputs[0] == nullptr || outputs.size() != 1 || outputs[0] == nullptr)
        return "SLICE needs one input and one output";
      NDArray* input = inputs[0];
      NDArray* output = outputs[0];
      const std::string types = copyTypeRejection("SLICE", input->dataType(), outputs);
      if (!types.empty()) return types;
      if (output->lengthOf() == 0) return "";  // an empty window has no element to describe or copy
      const SliceWindow window = sliceWindow(*input, *output, callInts(call, "slice_begin"),
                                             callInts(call, "slice_stride"), callInts(call, "slice_output_axis"));
      if (!window.rejection.empty()) return window.rejection;
      const kernelspec::VendorOperandRule rule = sliceOperandRule();
      std::string why = kernelspec::vendorLayoutRejection(
          rule, kernelspec::VendorTensorLayout::fromShapeInfo(window.shapeInfo.data()));
      if (!why.empty()) return std::string(rule.vendor) + ": the window " + why;
      why = kernelspec::vendorLayoutRejection(rule, kernelspec::vendorTensorLayoutOf(*output));
      if (!why.empty()) return std::string(rule.vendor) + ": the output " + why;
      return "";
    }
    // The flat copy walks both buffers in C order: a Fortran-order flatten (flatten's iArg 'f',
    // LayoutContract::fortranOrderFlatten) reads its input column-major and is the generic op's.
    if (callInts(call, "fortran_order_flatten").at(0) != 0)
      return "oneDNN LAYOUT flat-copy is C-order; a Fortran-order flatten runs native";
    if (!denseRowMajorPair(inputs.at(0), outputs.at(0)))
      return "oneDNN LAYOUT flat-copy requires a dense row-major input and output";
    return copyTypeRejection("LAYOUT flat-copy", inputs.at(0)->dataType(), outputs);
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs) override {
    const auto expansion = static_cast<LayoutExpansion>(callInts(call, "expansion").at(0));
    if (isConcatLike(expansion)) {
      NDArray* output = outputs.at(0);
      std::vector<NDArray*> nonEmpty;
      for (NDArray* input : inputs) {
        if (input != nullptr && !input->isEmpty()) nonEmpty.push_back(input);
      }
      if (nonEmpty.empty()) return Status::OK;  // every input empty; output is already empty by shape contract.
      if (nonEmpty.size() == 1) {
        output->assign(nonEmpty[0]);
        return Status::OK;
      }
      concatCopy(nonEmpty, *output, static_cast<int>(callInts(call, "axis").at(0)));
      return Status::OK;
    }
    if (isSplitLike(expansion)) {
      splitCopy(inputs.at(0), outputs, static_cast<int>(callInts(call, "axis").at(0)),
                expansion == LayoutExpansion::UNSTACK);
      return Status::OK;
    }

    NDArray* input = inputs.at(0);
    NDArray* output = outputs.at(0);
    // DSP view path: output is already a view sharing input's buffer with the
    // transformed shape info set -- no data movement needed (the same early
    // return every replaced hand file had).
    if (input->dataBuffer() == output->dataBuffer()) return Status::OK;

    if (isPermuteLike(expansion)) {
      permuteCopy(input, output, callInts(call, "permutation"));
    } else if (expansion == LayoutExpansion::SLICE) {
      if (output->lengthOf() != 0)
        sliceCopy(input, output,
                  sliceWindow(*input, *output, callInts(call, "slice_begin"), callInts(call, "slice_stride"),
                              callInts(call, "slice_output_axis")));
    } else {
      flatCopy(input, output);
    }
    return Status::OK;
  }
};

// ─── LAYOUT/1 copy facts (measurement) ─────────────────────────────────────────────────────────────────────────
// Whether each copy this primitive runs returns every bit pattern of its storage type unchanged, measured on this
// build and host by running the primitive's own flatCopy / sliceCopy / concatCopy / splitCopy (and the permute rows'
// native permuteCopy) over special values, at each operand's own oneDNN element where the storage table names one
// and through the byte carrier. A layout copy computes nothing, so anything but the same bits is a defect. This
// records the facts and admits nothing (which storages a row serves is onednnOps.cpp's registration).

// The probe's bit patterns for `type`, as words whose low sizeof(element) bytes are the element (little-endian: this
// build's oneDNN is x86-only). Floating types: +/-0, the smallest and largest denormal of each sign, a quiet NaN,
// signalling NaNs with payloads, a negative quiet and a negative signalling payload NaN, +/-Inf, +/-max finite and 1.
// Integers: 0, +/-1, the extremes, and the values above 2^24 (32-bit) and 2^53 (64-bit) that a pass through f32 or
// f64 rounds. 8-bit types (INT8, UINT8 and both FP8 formats): every value, in an order where neighbours differ.
std::vector<uint64_t> layoutProbeWords(DataType type) {
  switch (type) {
    case DataType::FLOAT32:
      return {0x00000000ull, 0x80000000ull, 0x00000001ull, 0x80000001ull, 0x007FFFFFull, 0x807FFFFFull,
              0x7FC00000ull, 0x7FA00001ull, 0x7F800001ull, 0xFFC00001ull, 0xFF800001ull, 0x7F800000ull,
              0xFF800000ull, 0x7F7FFFFFull, 0xFF7FFFFFull, 0x3F800000ull};
    case DataType::HALF:
      return {0x0000ull, 0x8000ull, 0x0001ull, 0x8001ull, 0x03FFull, 0x83FFull, 0x7E00ull, 0x7D55ull,
              0x7C01ull, 0xFE01ull, 0xFC01ull, 0x7C00ull, 0xFC00ull, 0x7BFFull, 0xFBFFull, 0x3C00ull};
    case DataType::BFLOAT16:
      return {0x0000ull, 0x8000ull, 0x0001ull, 0x8001ull, 0x007Full, 0x807Full, 0x7FC0ull, 0x7FA5ull,
              0x7F81ull, 0xFFC1ull, 0xFF81ull, 0x7F80ull, 0xFF80ull, 0x7F7Full, 0xFF7Full, 0x3F80ull};
    case DataType::DOUBLE:
      return {0x0ull,
              0x8000000000000000ull,
              0x1ull,
              0x8000000000000001ull,
              0x000FFFFFFFFFFFFFull,
              0x800FFFFFFFFFFFFFull,
              0x7FF8000000000000ull,
              0x7FF4000000000001ull,
              0x7FF0000000000001ull,
              0xFFF8000000000001ull,
              0xFFF0000000000001ull,
              0x7FF0000000000000ull,
              0xFFF0000000000000ull,
              0x7FEFFFFFFFFFFFFFull,
              0xFFEFFFFFFFFFFFFFull,
              0x3FF0000000000000ull};
    case DataType::INT32:
      return {0x0ull,        0x1ull,        0xFFFFFFFFull, 0x01000001ull, 0xFEFFFFFFull, 0x7FFFFFFFull,
              0x80000000ull, 0x01000003ull, 0x7FFFFFC1ull, 0x80000001ull, 0x7F800001ull, 0x5ull};
    case DataType::UINT32:
      return {0x0ull, 0x1ull, 0xFFFFFFFFull, 0x01000001ull, 0x80000000ull, 0xFFFFFF7Full, 0x7FFFFFFFull};
    case DataType::INT64:
      return {0x0ull,
              0x1ull,
              0xFFFFFFFFFFFFFFFFull,
              0x0020000000000001ull,
              0xFFDFFFFFFFFFFFFFull,
              0x7FFFFFFFFFFFFFFFull,
              0x8000000000000000ull,
              0x7FF0000000000001ull,
              0x01000001ull};
    case DataType::UINT64:
      return {0x0ull, 0x1ull, 0xFFFFFFFFFFFFFFFFull, 0x0020000000000001ull, 0x8000000000000000ull,
              0x7FF0000000000001ull};
    case DataType::INT16:
    case DataType::UINT16:
      return {0x0000ull, 0x0001ull, 0xFFFFull, 0x7FFFull, 0x8000ull, 0x7C01ull, 0x00FFull, 0x0100ull};
    case DataType::BOOL:
      return {0x0ull, 0x1ull};
    default: {  // INT8, UINT8, FLOAT8, FLOAT8_E5M2: all 256 byte values (37 is odd, so v * 37 + 128 permutes them)
      std::vector<uint64_t> words(256);
      for (uint64_t v = 0; v < 256; ++v) words[v] = (v * 37 + 128) & 0xFFull;
      return words;
    }
  }
}

const DataType kLayoutProbeTypes[] = {DataType::FLOAT32, DataType::HALF,   DataType::BFLOAT16, DataType::DOUBLE,
                                      DataType::FLOAT8,  DataType::FLOAT8_E5M2,
                                      DataType::INT8,    DataType::UINT8,  DataType::INT16,    DataType::UINT16,
                                      DataType::INT32,   DataType::UINT32, DataType::INT64,    DataType::UINT64,
                                      DataType::BOOL};

// A strided element view for the bit comparison: its first element's bytes, then dims and element strides.
struct ProbeView {
  const uint8_t* base = nullptr;
  std::vector<LongType> dims;
  std::vector<LongType> strides;
};

ProbeView probeViewOf(NDArray& array) {
  ProbeView view;
  view.base = static_cast<const uint8_t*>(array.buffer());
  for (int d = 0; d < array.rankOf(); ++d) {
    view.dims.push_back(array.sizeAt(d));
    view.strides.push_back(array.strideAt(d));
  }
  return view;
}

// `view` narrowed to [start, start + extent) on `axis`.
ProbeView probeSubView(ProbeView view, int axis, LongType start, LongType extent, size_t width) {
  view.base += start * view.strides[axis] * static_cast<LongType>(width);
  view.dims[axis] = extent;
  return view;
}

// "" when every element of `actual` holds the bytes of the element at the same coordinate of `expected`, else the
// first that does not, by C-order position: elementN:0x<expected>->0x<actual>.
std::string probeFirstDifference(const ProbeView& expected, const ProbeView& actual, size_t width) {
  if (expected.dims != actual.dims) return "dims_differ";
  LongType length = 1;
  for (LongType d : actual.dims) length *= d;
  std::vector<LongType> coord(actual.dims.size(), 0);
  for (LongType n = 0; n < length; ++n) {
    LongType e = 0;
    LongType a = 0;
    for (size_t d = 0; d < coord.size(); ++d) {
      e += coord[d] * expected.strides[d];
      a += coord[d] * actual.strides[d];
    }
    const uint8_t* expectedBytes = expected.base + e * static_cast<LongType>(width);
    const uint8_t* actualBytes = actual.base + a * static_cast<LongType>(width);
    if (std::memcmp(expectedBytes, actualBytes, width) != 0) {
      uint64_t expectedWord = 0;
      uint64_t actualWord = 0;
      std::memcpy(&expectedWord, expectedBytes, width);
      std::memcpy(&actualWord, actualBytes, width);
      char text[96];
      snprintf(text, sizeof(text), "element%lld:0x%llx->0x%llx", static_cast<long long>(n),
               static_cast<unsigned long long>(expectedWord), static_cast<unsigned long long>(actualWord));
      return text;
    }
    for (size_t d = coord.size(); d-- > 0;) {
      if (++coord[d] < actual.dims[d]) break;
      coord[d] = 0;
    }
  }
  return "";
}

// Writes the probe words cyclically, `phase` words in, into a freshly allocated dense array.
void fillProbe(NDArray& array, const std::vector<uint64_t>& words, size_t phase) {
  const size_t width = DataTypeUtils::sizeOfElement(array.dataType());
  auto* base = static_cast<uint8_t*>(array.buffer());
  for (LongType i = 0; i < array.lengthOf(); ++i) {
    const uint64_t word = words[(static_cast<size_t>(i) + phase) % words.size()];
    std::memcpy(base + i * static_cast<LongType>(width), &word, width);
  }
}

// Fills a dense output with 0xA5 bytes, so an element the copy never wrote shows as changed.
void poisonProbe(NDArray& array) {
  std::memset(array.buffer(), 0xA5,
              static_cast<size_t>(array.lengthOf()) * DataTypeUtils::sizeOfElement(array.dataType()));
}

std::string probeToken(std::string text) {
  for (char& c : text)
    if (c == ' ' || c == '\n' || c == '\t') c = '_';
  return text;
}

std::string probeFlat(DataType type, const LayoutCopyForm& form, const std::vector<uint64_t>& words, size_t width) {
  std::vector<LongType> inShape = {5, 8};
  std::vector<LongType> outShape = {40};
  NDArray input('c', inShape, type);
  NDArray output('c', outShape, type);
  fillProbe(input, words, 0);
  poisonProbe(output);
  flatCopy(&input, &output, form);
  ProbeView expected = probeViewOf(input);
  expected.dims = {40};
  expected.strides = {1};
  return probeFirstDifference(expected, probeViewOf(output), width);
}

// Copies the window (begin, stride on every input axis, each landing on the same output axis) of `input` into a
// fresh C-order output of `outShape` and compares it with the window read straight from the input.
std::string probeSlice(DataType type, const LayoutCopyForm& form, size_t width, NDArray& input,
                       std::vector<LongType> outShape, const std::vector<LongType>& begin,
                       const std::vector<LongType>& stride) {
  NDArray output('c', outShape, type);
  poisonProbe(output);
  std::vector<LongType> axes(begin.size());
  for (size_t d = 0; d < axes.size(); ++d) axes[d] = static_cast<LongType>(d);
  const SliceWindow window = sliceWindow(input, output, begin, stride, axes);
  if (!window.rejection.empty()) return "window_rejected:" + probeToken(window.rejection);
  sliceCopy(&input, &output, window, form);
  const kernelspec::VendorTensorLayout windowLayout =
      kernelspec::VendorTensorLayout::fromShapeInfo(window.shapeInfo.data());
  ProbeView expected;
  expected.base = static_cast<const uint8_t*>(input.buffer()) + window.offset * static_cast<LongType>(width);
  expected.dims = windowLayout.dims;
  expected.strides = windowLayout.strides;
  return probeFirstDifference(expected, probeViewOf(output), width);
}

std::string probeSlicePlain(DataType type, const LayoutCopyForm& form, const std::vector<uint64_t>& words,
                            size_t width) {
  std::vector<LongType> shape = {6, 10};
  NDArray input('c', shape, type);
  fillProbe(input, words, 0);
  return probeSlice(type, form, width, input, {4, 6}, {1, 2}, {1, 1});
}

std::string probeSliceStrided(DataType type, const LayoutCopyForm& form, const std::vector<uint64_t>& words,
                              size_t width) {
  std::vector<LongType> shape = {6, 10};
  NDArray input('c', shape, type);
  fillProbe(input, words, 0);
  return probeSlice(type, form, width, input, {3, 3}, {0, 1}, {2, 3});
}

// The whole of a transposed 16x16 view into a C-order output: source strides (1, 16) against destination (16, 1),
// the tile shape jit_uni_reorder's 8x8 transpose kernel serves.
std::string probeSliceTransposed(DataType type, const LayoutCopyForm& form, const std::vector<uint64_t>& words,
                                 size_t width) {
  std::vector<LongType> shape = {16, 16};
  NDArray base('c', shape, type);
  fillProbe(base, words, 0);
  std::vector<LongType> permutation = {1, 0};
  NDArray* view = base.permute(permutation, false, false);
  std::string difference;
  try {
    difference = probeSlice(type, form, width, *view, {16, 16}, {0, 0}, {1, 1});
  } catch (...) {
    delete view;
    throw;
  }
  delete view;
  return difference;
}

// A rank-DNNL_MAX_NDIMS window nothing collapses: every axis of extent 2, no two axes mergeable (input extents 3,
// innermost 5), and the innermost stepping 3 input elements, so the byte carrier cannot fold its byte axis in and
// copies with one axis taken out as a loop (carrierCopy); the own-type form describes it at DNNL_MAX_NDIMS.
std::string probeSliceRankMax(DataType type, const LayoutCopyForm& form, const std::vector<uint64_t>& words,
                              size_t width) {
  const size_t rank = static_cast<size_t>(DNNL_MAX_NDIMS);
  std::vector<LongType> shape(rank, 3);
  shape[rank - 1] = 5;
  NDArray input('c', shape, type);
  fillProbe(input, words, 0);
  std::vector<LongType> outShape(rank, 2);
  std::vector<LongType> begin(rank, 0);
  std::vector<LongType> stride(rank, 1);
  stride[rank - 1] = 3;
  return probeSlice(type, form, width, input, outShape, begin, stride);
}

// Concatenates `inputs` on `axis` into a fresh C-order output of `outShape` and compares each input with its span.
std::string probeConcat(DataType type, const LayoutCopyForm& form, size_t width, const std::vector<NDArray*>& inputs,
                        std::vector<LongType> outShape, int axis) {
  NDArray output('c', outShape, type);
  poisonProbe(output);
  concatCopy(inputs, output, axis, form);
  LongType start = 0;
  for (size_t j = 0; j < inputs.size(); ++j) {
    const LongType extent = inputs[j]->sizeAt(axis);
    const std::string difference = probeFirstDifference(
        probeViewOf(*inputs[j]), probeSubView(probeViewOf(output), axis, start, extent, width), width);
    if (!difference.empty()) return "input" + std::to_string(j) + "_" + difference;
    start += extent;
  }
  return "";
}

std::string probeConcatAxis0(DataType type, const LayoutCopyForm& form, const std::vector<uint64_t>& words,
                             size_t width) {
  std::vector<LongType> shapeA = {3, 8};
  std::vector<LongType> shapeB = {5, 8};
  NDArray a('c', shapeA, type);
  NDArray b('c', shapeB, type);
  fillProbe(a, words, 0);
  fillProbe(b, words, 5);
  return probeConcat(type, form, width, {&a, &b}, {8, 8}, 0);
}

std::string probeConcatLast(DataType type, const LayoutCopyForm& form, const std::vector<uint64_t>& words,
                            size_t width) {
  std::vector<LongType> shapeA = {8, 3};
  std::vector<LongType> shapeB = {8, 5};
  NDArray a('c', shapeA, type);
  NDArray b('c', shapeB, type);
  fillProbe(a, words, 0);
  fillProbe(b, words, 5);
  return probeConcat(type, form, width, {&a, &b}, {8, 8}, 1);
}

// Two transposed 16x16 views concatenated on axis 0 into C order: every source is a transposed tile.
std::string probeConcatTransposed(DataType type, const LayoutCopyForm& form, const std::vector<uint64_t>& words,
                                  size_t width) {
  std::vector<LongType> shape = {16, 16};
  NDArray baseA('c', shape, type);
  NDArray baseB('c', shape, type);
  fillProbe(baseA, words, 0);
  fillProbe(baseB, words, 7);
  std::vector<LongType> permutation = {1, 0};
  NDArray* a = baseA.permute(permutation, false, false);
  NDArray* b = baseB.permute(permutation, false, false);
  std::string difference;
  try {
    difference = probeConcat(type, form, width, {a, b}, {32, 16}, 0);
  } catch (...) {
    delete a;
    delete b;
    throw;
  }
  delete a;
  delete b;
  return difference;
}

// Splits the dense C-order `input` on `axis` into `outputs` and compares each output with its span of the input
// (with `axis` dropped for UNSTACK).
std::string probeSplit(const LayoutCopyForm& form, size_t width, NDArray& input, const std::vector<NDArray*>& outputs,
                       int axis, bool removesAxis) {
  for (NDArray* out : outputs) poisonProbe(*out);
  splitCopy(&input, outputs, axis, removesAxis, form);
  LongType start = 0;
  for (size_t j = 0; j < outputs.size(); ++j) {
    const LongType extent = removesAxis ? 1 : outputs[j]->sizeAt(axis);
    ProbeView expected = probeSubView(probeViewOf(input), axis, start, extent, width);
    if (removesAxis) {
      expected.dims.erase(expected.dims.begin() + axis);
      expected.strides.erase(expected.strides.begin() + axis);
    }
    const std::string difference = probeFirstDifference(expected, probeViewOf(*outputs[j]), width);
    if (!difference.empty()) return "output" + std::to_string(j) + "_" + difference;
    start += extent;
  }
  return "";
}

std::string probeSplitAxis0(DataType type, const LayoutCopyForm& form, const std::vector<uint64_t>& words,
                            size_t width) {
  std::vector<LongType> inShape = {12, 8};
  std::vector<LongType> shapeA = {5, 8};
  std::vector<LongType> shapeB = {7, 8};
  NDArray input('c', inShape, type);
  NDArray a('c', shapeA, type);
  NDArray b('c', shapeB, type);
  fillProbe(input, words, 0);
  return probeSplit(form, width, input, {&a, &b}, 0, false);
}

std::string probeSplitAxis1(DataType type, const LayoutCopyForm& form, const std::vector<uint64_t>& words,
                            size_t width) {
  std::vector<LongType> inShape = {8, 12};
  std::vector<LongType> shapeA = {8, 5};
  std::vector<LongType> shapeB = {8, 7};
  NDArray input('c', inShape, type);
  NDArray a('c', shapeA, type);
  NDArray b('c', shapeB, type);
  fillProbe(input, words, 0);
  return probeSplit(form, width, input, {&a, &b}, 1, false);
}

std::string probeUnstack(DataType type, const LayoutCopyForm& form, const std::vector<uint64_t>& words, size_t width) {
  std::vector<LongType> inShape = {4, 9};
  std::vector<LongType> outShape = {9};
  NDArray input('c', inShape, type);
  NDArray o0('c', outShape, type);
  NDArray o1('c', outShape, type);
  NDArray o2('c', outShape, type);
  NDArray o3('c', outShape, type);
  fillProbe(input, words, 0);
  return probeSplit(form, width, input, {&o0, &o1, &o2, &o3}, 0, true);
}

// A C-order input split into F-order outputs: each reorder writes a transposed 16x16 tile.
std::string probeSplitTransposed(DataType type, const LayoutCopyForm& form, const std::vector<uint64_t>& words,
                                 size_t width) {
  std::vector<LongType> inShape = {16, 32};
  std::vector<LongType> outShape = {16, 16};
  NDArray input('c', inShape, type);
  NDArray a('f', outShape, type);
  NDArray b('f', outShape, type);
  fillProbe(input, words, 0);
  return probeSplit(form, width, input, {&a, &b}, 1, false);
}

// A rank-DNNL_MAX_NDIMS C-order input split on axis 0 into F-order outputs, every output axis of extent 2: source
// and destination strides run in opposite orders, so nothing merges or folds and the byte carrier copies with one
// axis taken out as a loop (carrierCopy).
std::string probeSplitRankMax(DataType type, const LayoutCopyForm& form, const std::vector<uint64_t>& words,
                              size_t width) {
  const size_t rank = static_cast<size_t>(DNNL_MAX_NDIMS);
  std::vector<LongType> outShape(rank, 2);
  std::vector<LongType> inShape = outShape;
  inShape[0] = 4;
  NDArray input('c', inShape, type);
  NDArray a('f', outShape, type);
  NDArray b('f', outShape, type);
  fillProbe(input, words, 0);
  return probeSplit(form, width, input, {&a, &b}, 0, false);
}

// The permute rows copy natively (permuteCopy); recorded beside the oneDNN copies for completeness.
std::string probePermute(DataType type, const LayoutCopyForm& form, const std::vector<uint64_t>& words, size_t width) {
  std::vector<LongType> shape = {16, 16};
  NDArray input('c', shape, type);
  NDArray output('c', shape, type);
  fillProbe(input, words, 0);
  poisonProbe(output);
  permuteCopy(&input, &output, {1, 0});
  if (form.trace != nullptr) *form.trace = "permute:native_assign";
  ProbeView expected = probeViewOf(input);
  std::swap(expected.dims[0], expected.dims[1]);
  std::swap(expected.strides[0], expected.strides[1]);
  return probeFirstDifference(expected, probeViewOf(output), width);
}

struct LayoutProbeCase {
  const char* form;
  std::string (*body)(DataType, const LayoutCopyForm&, const std::vector<uint64_t>&, size_t);
  bool nativeOnly;  // the permute rows: a native copy, no oneDNN description to vary
};

const LayoutProbeCase kLayoutProbeCases[] = {
    {"flat", &probeFlat, false},
    {"slice_plain", &probeSlicePlain, false},
    {"slice_strided", &probeSliceStrided, false},
    {"slice_transposed", &probeSliceTransposed, false},
    {"slice_rank_max", &probeSliceRankMax, false},
    {"concat_axis0", &probeConcatAxis0, false},
    {"concat_last", &probeConcatLast, false},
    {"concat_transposed", &probeConcatTransposed, false},
    {"split_axis0", &probeSplitAxis0, false},
    {"split_axis1", &probeSplitAxis1, false},
    {"unstack", &probeUnstack, false},
    {"split_transposed", &probeSplitTransposed, false},
    {"split_rank_max", &probeSplitRankMax, false},
    {"permute", &probePermute, true},
};

std::string buildLayoutCopyFacts() {
  std::string report;
  for (const DataType type : kLayoutProbeTypes) {
    const std::vector<uint64_t> words = layoutProbeWords(type);
    const size_t width = DataTypeUtils::sizeOfElement(type);
    for (const LayoutProbeCase& probe : kLayoutProbeCases) {
      for (const bool carrier : {false, true}) {
        if (carrier && probe.nativeOnly) continue;
        std::string line = std::string("ONEDNN_LAYOUT_COPY form=") + probe.form + " type=" +
                           DataTypeUtils::asString(type) + " carrier=" + (carrier ? "1" : "0");
        if (!carrier && !probe.nativeOnly && !kernelspec::oneDnnMemoryStorageMapped(type)) {
          report += line + " exact=NA steps=none first=no_native_element\n";
          continue;
        }
        std::string trace;
        LayoutCopyForm form;
        form.byteCarrier = carrier;
        form.trace = &trace;
        std::string difference;
        std::string error;
        try {
          difference = probe.body(type, form, words, width);
        } catch (const std::exception& e) {
          error = e.what();
        }
        line += std::string(" exact=") + (error.empty() && difference.empty() ? "1" : "0");
        line += " steps=" + (trace.empty() ? std::string("none") : probeToken(trace));
        line += " first=" + (!error.empty()          ? "threw:" + probeToken(error)
                             : difference.empty() ? std::string("none")
                                                  : difference);
        report += line + "\n";
      }
    }
  }
  return report;
}

}  // namespace

kernelspec::VendorPrimitive& oneDnnLayoutPrimitive() {
  static OneDnnLayoutPrimitive primitive;
  return primitive;
}

std::string oneDnnLayoutCopyFactsReport() {
  static std::once_flag once;
  static std::string report;
  std::call_once(once, [] { report = buildLayoutCopyFacts(); });
  return report;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
