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
// ADR-0159 Section 3a: the oneDNN CONVOLUTION/1 VendorPrimitive -- plain
// im2col+GEMM convolution (CONV_IM2COL_GEMM(_BP)), grouped/depthwise
// convolution (DEPTHWISE_IM2COL_GEMM(_BP)) and GEMM+col2im deconvolution
// (DECONV_GEMM_COL2IM(_BP)), forward and backward, at spatial rank 1-3,
// ported (numerics, padding, dilation, weight-format handling) from
// conv2d.cpp / conv3d.cpp / depthwiseConv2d.cpp / deconv2d.cpp /
// deconv3d.cpp / deconv2d_tf.cpp. The region's own geometry (kernel/
// strides/dilations/pads/spatial extents/roles) comes from
// kernelspec::decodeWindowRegion; this file never re-derives it from iArgs.
//
// RESOLVED (was "not yet load-bearing"): windowRegionMapping (RowDispatch.cpp
// ~1652-1658) builds the "types" constraint's 3rd (compute) slot from
// `computeL` (== tuple.compute) for every non-pool (CONVOLUTION) tuple, and
// the shared attribute trailer (RowDispatch.cpp:703-704) states "compute_type"
// from the SAME `computeL`, so both constraints already agree by construction
// for anything this file registers. The live side agrees too:
// ConvolutionContract.cpp's describeConvolutionContract assigns
// `c.accumulatorType = matmulGemmAccumulator(inputType, weightType, outputType)`
// for every non-pooling expansion (CONV_IM2COL_GEMM/DEPTHWISE_IM2COL_GEMM/
// DECONV_GEMM_COL2IM and their _BP/SEPARABLE_* forms -- ConvolutionContract.cpp
// line ~472), and RowDispatchSelect.cpp's bindTypes (called at
// RowDispatchSelect.cpp:805 as `bindTypes(d, d.convolution.accumulatorType,
// d.convolution.outputType)`) only falls back from its `compute` argument to
// `storage` when that argument is UNKNOWN/INHERIT -- never the case here now.
// So every row below that declares `compute` as the same accumulator
// `matmulGemmAccumulator` would compute for its storage (kAccumulator ==
// FLOAT32 for every floating storage this file registers, including HALF/
// BFLOAT16) resolves. (POOL/1 tuples never had this concern: windowRegionMapping
// hardcodes `unknown` for types[2] when tuple.pool is true, and the WINDOW
// branch of dispatchProgramMetadata states its own "compute_type" attribute
// explicitly -- RowDispatch.cpp:515.) These rows are load-bearing wherever no
// hand file shadows them; registerDerivedDelegationHelpers (DerivedDelegationHelper.cpp)
// still skips registering a derived helper whenever a hand-written one is
// already registered for that (row, engine), so the hand files below stay
// shadowing until each one is fully superseded and deleted.
//
// Depthwise forward (DEPTHWISE_IM2COL_GEMM) and deconvolution forward
// (DECONV_GEMM_COL2IM) keep their hand files for a second, independent
// reason: their PLATFORM_CHECKs additionally admit INT8/UINT8 x INT8 ->
// {UINT8, INT8, INT32, FLOAT32} quantized operand combinations. Of those,
// only the -> FLOAT32 combination is registered below (the quantized contract,
// QuantizedConvolutionContract.h: an int32 accumulator converted once to
// FLOAT32, which is oneDNN's own s32 accumulation and f32 destination; each
// quantized tuple states that accumulator as its compute type); the ISA-gated
// BFLOAT16 widening and this quantized ->FLOAT32
// combination are both registered as additional rows on the SAME primitive
// (it still tracks one storage type per call plus the two role-level
// overrides windowRegionMapping's inputType/weightType/inputStorages add, not
// genuinely independent per-operand dtypes). The -> {UINT8, INT8, INT32}
// requantized combinations stay hand-written only: their accumulator is not
// native FLOAT32 (matmulGemmAccumulator falls through to INT64 for a
// non-floating output), while oneDNN itself only ever accumulates s32 for
// them -- the same accumulator mismatch OneDnnMatmulPrimitive::mixedRejection
// declines for matmul. capability() bounds the per-output contraction length
// (kernel volume, times the per-group input-channel count for a non-grouped
// family) so no s32 partial sum can overflow, exactly as mixedRejection does
// for matmul's K. The quantized rows exist, and capability() admits them, only
// where the byte product is exact (kernelspec::oneDnnInt8ProductExact, VNNI).
//
// depthwise_conv2d_bp.cpp (no quantized combination; FLOAT32/BFLOAT16 only)
// and deconv2d_bp.cpp/deconv3d_bp.cpp (FLOAT32/BFLOAT16 only; no quantized
// combination either) all additionally admit per-operand-independent
// FLOAT32/BFLOAT16 mixing (each of x/weights/bias/gradO/gradI/gradW/gradB
// independently FLOAT32 OR BFLOAT16, no cross-operand equality enforced) that
// a single storage/compute dtype per windowRegionMapping tuple cannot
// express; only the uniform-FLOAT32 / uniform-BFLOAT16 subset is registered
// below for them, and the hand files stay for that mixed subset.
//

#include <config.h>
#include <system/op_boilerplate.h>
#include <array/NDArray.h>
#include <execution/Threads.h>
#include <graph/DspDiagnosticsCore.h>
#include <graph/FrozenConstantBufferRegistry.h>
#include <graph/kernelspec/ConvolutionPadding.h>
#include <graph/kernelspec/RowDispatch.h>
#include <system/Environment.h>

#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
#include "onednnConvolution.h"
#include "mkldnnUtils.h"
#include <graph/kernelspec/OneDnnElements.h>
#include <graph/kernelspec/OneDnnNumerics.h>
#include <graph/kernelspec/QuantizedConvolutionContract.h>
#include <helpers/MKLDNNStream.h>
#if DNNL_CPU_RUNTIME == DNNL_RUNTIME_THREADPOOL
#include <oneapi/dnnl/dnnl_threadpool.h>
#endif
#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL
#include <dnnl_threadpool.hpp>
#endif
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <list>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "OneDnnFastConv1d.h"
#include "OneDnnFastSgemm.h"

#if defined(__aarch64__) || (defined(HAVE_ONEDNN) && HAVE_ONEDNN && (DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL))
#define SD_FAST_CONV1D_HAS_ST_SGEMM 1
#else
#define SD_FAST_CONV1D_HAS_ST_SGEMM 0
#endif

#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
using namespace dnnl;
#endif

namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
size_t cpuLastLevelCacheBytes();
}  // namespace detail
namespace ops {
#if NOT_EXCLUDED(OP_depthwise_conv2d) || NOT_EXCLUDED(OP_sconv2d)
namespace helpers {
SD_LIB_HIDDEN bool tryRunCpuDirectDepthwiseConv2dF32(
    NDArray* input, NDArray* weights, NDArray* bias, NDArray* output,
    LongType kH, LongType kW, LongType sH, LongType sW,
    LongType pH, LongType pW, LongType dH, LongType dW,
    int paddingMode, int isNCHW, int wFormat);
}  // namespace helpers
#endif
namespace platforms {

namespace {

using kernelspec::ResolvedProgramCall;
using kernelspec::WindowRegion;
using kernelspec::WindowWeights;

#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
// Which physical oneDNN composition a call picks: PLAIN -> dnnl::convolution_*
// (CONV_IM2COL_GEMM(_BP) or any expansion this file has no separate
// composition for), DEPTHWISE -> the same convolution_* primitives with a
// grouped (goihw-style) weight tensor (DEPTHWISE_IM2COL_GEMM(_BP)), DECONV ->
// dnnl::deconvolution_* (DECONV_GEMM_COL2IM(_BP)). Decoded (ADR-0159) from the
// region's own central `expansion` field (WindowRegion, RowDispatch.h -- the
// same ConvolutionExpansion tag windowRegionMapping's row constraints,
// KernelSpec.h and ConvolutionContract.h already use) instead of a prefix
// match on the row's entry string.
enum class ConvKind { PLAIN, DEPTHWISE, DECONV };

ConvKind kindOfExpansion(kernelspec::ConvolutionExpansion expansion) {
  using kernelspec::ConvolutionExpansion;
  switch (expansion) {
    case ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM:
    case ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM_BP:
      return ConvKind::DEPTHWISE;
    case ConvolutionExpansion::DECONV_GEMM_COL2IM:
    case ConvolutionExpansion::DECONV_GEMM_COL2IM_BP:
      return ConvKind::DECONV;
    default:
      return ConvKind::PLAIN;
  }
}

//////////////////////////////////////////////////////////////////////////
// Shared geometry (ADR-0159): the same xDims/wDims/zDims/strides/dilation/
// padding feed the forward primitive AND both backward primitives, exactly
// as conv2d.cpp's forward/backward functions built them once and reused
// them. Generalized over spatial rank 1-3 the same way onednnPrimitives.cpp's
// poolGeometry generalizes pooling.
LongType channelExtent(NDArray* array, bool channelsFirst) {
  return channelsFirst ? array->sizeAt(1) : array->sizeAt(array->rankOf() - 1);
}

// ADR-0159 B6 item 5: forwards to onednnUtils::onednnDataFormatTag (mkldnnUtils.cpp),
// THE one oneDNN layout table -- no longer a second copy of it.
dnnl::memory::format_tag dataFormatTag(int spatial, bool channelsFirst) {
  return onednnUtils::onednnDataFormatTag(spatial, channelsFirst);
}

dnnl::memory::format_tag weightFormatTag(int spatial) {
  switch (spatial) {
    case 1:
      return dnnl::memory::format_tag::oiw;
    case 3:
      return dnnl::memory::format_tag::oidhw;
    default:
      return dnnl::memory::format_tag::oihw;
  }
}

// permut[onednnDim] = arrayDim for a channels-last (NX...C) array, exactly
// the convention onednnUtils::setBlockStrides expects (conv2d.cpp's
// nhwcPermut / conv3d.cpp's analogous ndhwc permutation, generalized).
std::vector<int> channelsLastPermut(int spatial) {
  std::vector<int> permut(static_cast<size_t>(spatial) + 2);
  permut[0] = 0;
  permut[1] = spatial + 1;
  for (int i = 0; i < spatial; ++i) permut[static_cast<size_t>(2 + i)] = 1 + i;
  return permut;
}

struct ConvGeometry {
  dnnl::memory::dims xDims, wDims, zDims, strides, dilation, padding, paddingR;
  dnnl::memory::format_tag dataFormat = dnnl::memory::format_tag::any;
  std::vector<int> dataPermut;  // empty when channels-first
  // Non-grouped (PLAIN/DECONV): the OIX/IOX permutation from windowWeights,
  // applied via onednnUtils::setBlockStrides (empty = already OIX/IOX).
  std::vector<int> weightPermut;
  // Grouped (DEPTHWISE) only: explicit strides for the goihw-style 5D/6D
  // weight tensor (a unit "I/g" axis inserted after the two channel slots,
  // depthwiseConv2d.cpp's own w_strides trick, generalized over rank).
  bool grouped = false;
  dnnl::memory::dims weightStrides;
};

dnnl::memory::desc convDataUserDesc(NDArray& array, const dnnl::memory::dims& dims, dnnl::memory::data_type type,
                                    const ConvGeometry& g) {
  dnnl::memory::desc md(dims, type, g.dataFormat);
  onednnUtils::setBlockStrides(array, md, g.dataPermut);
  return md;
}

// `xLike`/`outLike` carry the input-side/output-side shape: for a forward
// row these are x/output; for a backward row with no real data operand
// (the deconv2d_tf-shaped data-gradient-only row) xLike is gradI itself
// (its shape the framework already allocated correctly) and outLike is
// gradO. `deconv` swaps which side the oneDNN padding-consistency relation
// treats as the smaller one (conv2d.cpp vs deconv2d.cpp's own comments);
// `grouped` builds the goihw-style weight tensor depthwiseConv2d.cpp needs
// instead of the plain OIX/IOX permutation conv2d.cpp/deconv2d.cpp use.
ConvGeometry buildConvGeometry(NDArray* xLike, NDArray* outLike, NDArray* weights, const WindowRegion& region,
                               bool deconv, bool grouped) {
  ConvGeometry g;
  g.grouped = grouped;
  const int spatial = region.spatial;
  const bool channelsFirst = region.channelsFirst;
  g.xDims = {xLike->sizeAt(0), channelExtent(xLike, channelsFirst)};
  g.zDims = {outLike->sizeAt(0), channelExtent(outLike, channelsFirst)};
  for (int i = 0; i < spatial; ++i) {
    const LongType k = region.kernel[i], s = region.strides[i], d = region.dilations[i], p = region.padsBegin[i];
    const LongType inExtent = region.spatialInput[i];
    const LongType outExtent = region.spatialOutput[i];
    g.xDims.push_back(inExtent);
    g.zDims.push_back(outExtent);
    g.strides.push_back(s);
    g.dilation.push_back(d - 1);
    g.padding.push_back(p);
    // Conv/depthwise: dst (output) is the smaller side. Deconv: src (input)
    // is the smaller side. Both read kernelspec::convolutionTrailingPad with `in`/`out`
    // assigned to whichever side is "smaller" -- the one oneDNN padding-consistency relation
    // (padding_l + padding_r == (smaller-1)*stride + effectiveKernel - bigger), derived from
    // the SAME padBegin oneDNN is given as padding_l (conv2d.cpp's comment on why a separate
    // SAME-style half-pad override breaks this relation for CAUSAL+dilation).
    g.paddingR.push_back(deconv ? kernelspec::convolutionTrailingPad(outExtent, inExtent, p, k, s, d)
                                : kernelspec::convolutionTrailingPad(inExtent, outExtent, p, k, s, d));
  }
  g.dataFormat = dataFormatTag(spatial, channelsFirst);
  g.dataPermut = channelsFirst ? std::vector<int>() : channelsLastPermut(spatial);

  std::vector<LongType> weightShape(static_cast<size_t>(weights->rankOf()));
  for (int i = 0; i < weights->rankOf(); ++i) weightShape[static_cast<size_t>(i)] = weights->sizeAt(i);
  const WindowWeights ww = kernelspec::windowWeights(region, weightShape, grouped);
  if (!ww.reason.empty()) THROW_EXCEPTION(("oneDNN convolution: " + ww.reason).c_str());
  std::vector<int> permut(ww.permutation.begin(), ww.permutation.end());
  const auto wExtent = [&](size_t i) {
    return weightShape[static_cast<size_t>(permut.empty() ? static_cast<int64_t>(i) : permut[i])];
  };
  if (grouped) {
    // [leadExtent(=groups), trailExtent(=mC), 1, kernel...] (goihw/godhwi):
    // depthwiseConv2d.cpp's own w_strides trick, generalized over rank.
    g.wDims = {wExtent(0), wExtent(1), 1};
    g.weightStrides = {weights->strideAt(permut.empty() ? 0 : permut[0]),
                       weights->strideAt(permut.empty() ? 1 : permut[1]), 0};
    for (int i = 0; i < spatial; ++i) {
      g.wDims.push_back(wExtent(static_cast<size_t>(2 + i)));
      g.weightStrides.push_back(weights->strideAt(permut.empty() ? 2 + i : permut[static_cast<size_t>(2 + i)]));
    }
  } else {
    // windowWeights' format-1 order is [iC, oC, kernel...] for a deconvolution (the transposed
    // role, ConvolutionWeightAxes.h) but dnnl::deconvolution_* weights are {OC, IC, kernel...} of
    // the deconvolution itself (the same oihw tag as a convolution), so the two channel slots swap
    // here -- deconv2dMKLDNN's own {oC, iC, kH, kW} dims. Without it the IC slot disagrees with the
    // source's channel count and every primitive descriptor creation fails.
    if (deconv) {
      if (permut.empty()) {
        permut.resize(static_cast<size_t>(spatial) + 2);
        for (size_t i = 0; i < permut.size(); ++i) permut[i] = static_cast<int>(i);
      }
      std::swap(permut[0], permut[1]);
    }
    g.weightPermut = permut;
    g.wDims = {wExtent(0), wExtent(1)};
    for (int i = 0; i < spatial; ++i) g.wDims.push_back(wExtent(static_cast<size_t>(2 + i)));
  }
  return g;
}

dnnl::memory::desc convWeightUserDesc(NDArray& weights, const ConvGeometry& g, dnnl::memory::data_type type,
                                      int spatial) {
  if (g.grouped) return dnnl::memory::desc(g.wDims, type, g.weightStrides);
  dnnl::memory::desc md(g.wDims, type, weightFormatTag(spatial));
  onednnUtils::setBlockStrides(weights, md, g.weightPermut);
  return md;
}
#endif  // defined(HAVE_ONEDNN) && HAVE_ONEDNN

//////////////////////////////////////////////////////////////////////////
// Fast 4-way unrolled 64-bit content hash for dense contiguous weight tensors.
// Allows caching oneDNN's blocked weights_desc() memory across calls without
// ever serving stale packed weights if the caller mutates weights in-place.
bool oneDnnConvIsDenseC(NDArray* array) {
  return array != nullptr && !array->hasPaddedBuffer() && shape::isDenseRowMajor(array->shapeInfo());
}

// True when `array`'s elements biject onto the contiguous range
// [array->buffer(), array->buffer() + array->lengthOf() * array->sizeOfT()),
// covering both dense C-order tensors and zero-copy permuted views of dense buffers
// (e.g. ONNX ConvInteger/Conv2D weight permutations).
bool oneDnnConvIsDenseContiguousOrPermuted(NDArray* array) {
  if (array == nullptr || array->hasPaddedBuffer() || array->lengthOf() <= 0) return false;
  if (shape::isDenseRowMajor(array->shapeInfo())) return true;
  const int rank = array->rankOf();
  if (rank <= 0 || rank > SD_MAX_RANK) return false;
  struct Axis {
    LongType shape;
    LongType stride;
  };
  Axis axes[SD_MAX_RANK];
  int nAxes = 0;
  for (int d = 0; d < rank; ++d) {
    const LongType s = array->sizeAt(d);
    if (s <= 1) continue;
    const LongType st = array->strideAt(d);
    if (st <= 0) return false;
    axes[nAxes++] = Axis{s, st};
  }
  if (nAxes == 0) return true;
  std::sort(axes, axes + nAxes, [](const Axis& a, const Axis& b) { return a.stride < b.stride; });
  LongType expected = 1;
  for (int i = 0; i < nAxes; ++i) {
    if (axes[i].stride != expected) return false;
    expected *= axes[i].shape;
  }
  return expected == array->lengthOf();
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static inline bool oneDnnConvCpuHasAvx2() {
#if defined(__AVX2__)
  return true;
#else
  static const bool has = __builtin_cpu_supports("avx2");
  return has;
#endif
}

static inline bool oneDnnConvCpuHasAvx2Fma() {
#if defined(__AVX2__) && defined(__FMA__)
  return true;
#else
  static const bool has = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return has;
#endif
}

static __attribute__((target("avx2"))) uint64_t oneDnnConvHashChunkAvx2_(const uint8_t* p, size_t bytes,
                                                                         uint64_t seed) {
  uint64_t h0 = 0x9e3779b97f4a7c15ULL ^ seed ^ static_cast<uint64_t>(bytes);
  uint64_t h1 = 0xbf58476d1ce4e5b9ULL ^ (seed * 0x9e3779b185ebca87ULL);
  uint64_t h2 = 0x94d049bb133111ebULL;
  uint64_t h3 = 0x517cc1b727220a95ULL;
  size_t i = 0;
  if (bytes >= 128) {
    const __m256i m0 = _mm256_set1_epi32(static_cast<int>(0x85ebca6bU));
    const __m256i m1 = _mm256_set1_epi32(static_cast<int>(0xc2b2ae35U));
    const __m256i m2 = _mm256_set1_epi32(static_cast<int>(0x27d4eb2fU));
    const __m256i m3 = _mm256_set1_epi32(static_cast<int>(0x165667b1U));
    __m256i v0 = _mm256_set1_epi64x(static_cast<long long>(h0));
    __m256i v1 = _mm256_set1_epi64x(static_cast<long long>(h1));
    __m256i v2 = _mm256_set1_epi64x(static_cast<long long>(h2));
    __m256i v3 = _mm256_set1_epi64x(static_cast<long long>(h3));
    for (; i + 128 <= bytes; i += 128) {
      __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
      __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 32));
      __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 64));
      __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 96));
      v0 = _mm256_mullo_epi32(_mm256_xor_si256(_mm256_shuffle_epi32(v0, _MM_SHUFFLE(2, 3, 0, 1)), d0), m0);
      v1 = _mm256_mullo_epi32(_mm256_xor_si256(_mm256_shuffle_epi32(v1, _MM_SHUFFLE(2, 3, 0, 1)), d1), m1);
      v2 = _mm256_mullo_epi32(_mm256_xor_si256(_mm256_shuffle_epi32(v2, _MM_SHUFFLE(2, 3, 0, 1)), d2), m2);
      v3 = _mm256_mullo_epi32(_mm256_xor_si256(_mm256_shuffle_epi32(v3, _MM_SHUFFLE(2, 3, 0, 1)), d3), m3);
    }
    alignas(32) uint64_t lanes[16];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes + 0), v0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes + 4), v1);
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes + 8), v2);
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes + 12), v3);
    for (int k = 0; k < 4; ++k) {
      h0 = (h0 ^ lanes[0 + k]) * 0x9e3779b185ebca87ULL;
      h1 = (h1 ^ lanes[4 + k]) * 0xc2b2ae3d27d4eb4fULL;
      h2 = (h2 ^ lanes[8 + k]) * 0x165667b19e3779f9ULL;
      h3 = (h3 ^ lanes[12 + k]) * 0x85ebca77c2b2ae63ULL;
    }
  }
  for (; i + 8 <= bytes; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    h0 = (h0 ^ w) * 0x9e3779b185ebca87ULL;
  }
  for (; i < bytes; ++i) {
    h1 = (h1 ^ static_cast<uint64_t>(p[i])) * 0xc2b2ae3d27d4eb4fULL;
  }
  uint64_t h = h0 ^ (h1 * 0x94d049bb133111ebULL) ^ (h2 * 0xbf58476d1ce4e5b9ULL) ^ (h3 * 0x517cc1b727220a95ULL);
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 27;
  h *= 0x94d049bb133111ebULL;
  h ^= h >> 31;
  return h;
}
#endif

static inline uint64_t oneDnnConvHashChunk(const uint8_t* p, size_t bytes, uint64_t seed) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (bytes >= 128 && oneDnnConvCpuHasAvx2()) {
    return oneDnnConvHashChunkAvx2_(p, bytes, seed);
  }
#endif
  uint64_t h0 = 0x9e3779b97f4a7c15ULL ^ seed ^ static_cast<uint64_t>(bytes);
  uint64_t h1 = 0xbf58476d1ce4e5b9ULL ^ (seed * 0x9e3779b185ebca87ULL);
  uint64_t h2 = 0x94d049bb133111ebULL;
  uint64_t h3 = 0x517cc1b727220a95ULL;
  size_t i = 0;
  for (; i + 32 <= bytes; i += 32) {
    uint64_t w0, w1, w2, w3;
    std::memcpy(&w0, p + i, 8);
    std::memcpy(&w1, p + i + 8, 8);
    std::memcpy(&w2, p + i + 16, 8);
    std::memcpy(&w3, p + i + 24, 8);
    h0 = (h0 ^ w0) * 0x9e3779b185ebca87ULL;
    h1 = (h1 ^ w1) * 0xc2b2ae3d27d4eb4fULL;
    h2 = (h2 ^ w2) * 0x165667b19e3779f9ULL;
    h3 = (h3 ^ w3) * 0x85ebca77c2b2ae63ULL;
  }
  for (; i + 8 <= bytes; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    h0 = (h0 ^ w) * 0x9e3779b185ebca87ULL;
  }
  for (; i < bytes; ++i) {
    h1 = (h1 ^ static_cast<uint64_t>(p[i])) * 0xc2b2ae3d27d4eb4fULL;
  }
  uint64_t h = h0 ^ (h1 * 0x94d049bb133111ebULL) ^ (h2 * 0xbf58476d1ce4e5b9ULL) ^ (h3 * 0x517cc1b727220a95ULL);
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 27;
  h *= 0x94d049bb133111ebULL;
  h ^= h >> 31;
  return h;
}

uint64_t oneDnnConvFastHash64(const void* data, size_t bytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  if (bytes >= 128ULL * 1024ULL) {
    const int maxWide = std::max(1, std::min(12, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int nChunks = static_cast<int>(std::min<size_t>(static_cast<size_t>(maxWide), bytes / (64ULL * 1024ULL)));
    if (nChunks >= 2) {
      struct HashCtx {
        const uint8_t* base;
        size_t totalBytes;
        int nChunks;
        uint64_t out[16];
      } ctx{p, bytes, nChunks, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};
      auto taskFn = [](int tid, void* vctx) {
        auto* c = static_cast<HashCtx*>(vctx);
        const size_t rawChunk = (c->totalBytes + static_cast<size_t>(c->nChunks) - 1u) / static_cast<size_t>(c->nChunks);
        const size_t alignedChunk = (rawChunk + 127u) & ~size_t(127u);
        const size_t start = static_cast<size_t>(tid) * alignedChunk;
        if (start >= c->totalBytes) {
          c->out[tid] = static_cast<uint64_t>(tid) * 0x9e3779b97f4a7c15ULL;
          return;
        }
        const size_t end = (tid + 1 == c->nChunks) ? c->totalBytes : std::min(c->totalBytes, start + alignedChunk);
        c->out[tid] = oneDnnConvHashChunk(c->base + start, end - start, static_cast<uint64_t>(tid) + 1ULL);
      };
      if (sd::detail::tryRunCpuWideSpinTasks(nChunks, taskFn, &ctx)) {
        uint64_t acc = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(bytes);
        for (int k = 0; k < nChunks; ++k) {
          acc = (acc ^ ctx.out[k]) * 0x94d049bb133111ebULL;
          acc ^= acc >> 29;
        }
        return acc;
      }
    }
  }
  return oneDnnConvHashChunk(p, bytes, 0ULL);
}

#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
// Thread-local 64-byte-aligned reusable scratch buffers for src/dst reorders.
// Shared across all cached ForwardArtifact entries so dynamic sequence lengths
// (e.g. Piper VITS / HiFi-GAN vocoder) never retain per-shape activation buffers.
struct OneDnnConvScratchBuffer {
  static constexpr size_t kMaxRetainedBytes = 32ULL * 1024ULL * 1024ULL;
  std::vector<uint8_t> retained;

  void* acquire(size_t bytes, std::vector<uint8_t>& transient) {
    const size_t need = bytes + 64u;
    std::vector<uint8_t>* target = &retained;
    if (bytes > kMaxRetainedBytes) {
      transient.resize(need);
      target = &transient;
    } else if (retained.size() < need) {
      retained.resize(need);
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(target->data());
    return reinterpret_cast<void*>((addr + 63u) & ~uintptr_t(63u));
  }
};

struct OneDnnConvThreadScratch {
  OneDnnConvScratchBuffer src;
  OneDnnConvScratchBuffer dst;
  OneDnnConvScratchBuffer nonDenseWeights;
  OneDnnConvScratchBuffer scratchpad;
};

OneDnnConvThreadScratch& oneDnnConvThreadScratch() {
  static thread_local OneDnnConvThreadScratch scratch;
  return scratch;
}

// Thread-local byte-bounded LRU cache of packed weights keyed by (weightPtr, wDesc).
// Shared across all dynamic input/output spatial lengths (e.g. HiFi-GAN vocoder frames)
// so constant model weights are packed ONCE per layer regardless of dynamic length T,
// while strictly capping total retained weight bytes and re-packing on in-place mutation.
class OneDnnPackedWeightCache {
 public:
  static constexpr size_t kMaxBytes = 384ULL * 1024ULL * 1024ULL;
  static constexpr size_t kMaxEntries = 512;

  OneDnnPackedWeightCache() {
    _purgeEpoch = sd::graph::weightCachePurgeEpoch();
    sd::graph::ThreadLocalWeightCacheHooks hooks;
    hooks.ctx = this;
    hooks.clearAll = &clearAllThunk;
    sd::graph::registerThreadLocalWeightCache(hooks);
  }

  ~OneDnnPackedWeightCache() {
    sd::graph::unregisterThreadLocalWeightCache(this);
  }

  void clear() {
    _lru.clear();
    _byPtr.clear();
    _totalBytes = 0;
    _purgeEpoch = sd::graph::weightCachePurgeEpoch();
  }

  struct Entry {
    const void* weightPtr = nullptr;
    dnnl::memory::desc wUser;
    dnnl::memory::desc wDesc;
    size_t userBytes = 0;
    uint64_t userHash = 0;
    uint64_t contentGen = 0;
    bool isConstant = false;
    size_t packedBytes = 0;
    dnnl::memory packedMem;
  };

  dnnl::memory& getOrPack(const void* weightPtr, const DataBuffer* wBuf, const dnnl::memory::desc& wUser,
                          const dnnl::memory::desc& wDesc, size_t userBytes, const dnnl::engine& engine,
                          const dnnl::stream& stream, dnnl::memory& wUserMem, const dnnl::reorder& wReorder,
                          size_t wReorderScratchBytes, dnnl::memory& wReorderScratchMem,
                          OneDnnConvScratchBuffer& scratchBuf) {
    const uint64_t curEpoch = sd::graph::weightCachePurgeEpoch();
    if (_purgeEpoch != curEpoch) {
      clear();
      _purgeEpoch = curEpoch;
    }
    auto execReorder = [&](dnnl::memory& dstMem) {
      std::vector<uint8_t> transientSp;
      dnnl_exec_arg_t wArgs[3];
      int nWArgs = 0;
      wArgs[nWArgs++] = {DNNL_ARG_FROM, wUserMem.get()};
      wArgs[nWArgs++] = {DNNL_ARG_TO, dstMem.get()};
      if (wReorderScratchBytes > 0) {
        wReorderScratchMem.set_data_handle(scratchBuf.acquire(wReorderScratchBytes, transientSp));
        wArgs[nWArgs++] = {DNNL_ARG_SCRATCHPAD, wReorderScratchMem.get()};
      }
      const dnnl_status_t st = dnnl_primitive_execute(wReorder.get(), stream.get(), nWArgs, wArgs);
      if (st != dnnl_success) throw dnnl::error(st, "could not reorder convolution weights");
    };
    bool isSealedFrozen = false;
    const bool isConst =
        (wBuf != nullptr &&
         (wBuf->isConstant ||
          (isSealedFrozen = sd::graph::isSealedFrozenConstantBuffer(wBuf, wBuf->contentGeneration()))));
    const uint64_t contentGen = (wBuf != nullptr) ? wBuf->contentGeneration() : 0ULL;
    auto mapIt = _byPtr.find(weightPtr);
    if (mapIt != _byPtr.end()) {
      for (auto it : mapIt->second) {
        if (it->wDesc == wDesc && it->wUser == wUser) {
          if (it != _lru.begin()) _lru.splice(_lru.begin(), _lru, it);
          if (isConst && (it->isConstant || isSealedFrozen) && it->contentGen == contentGen &&
              it->userBytes == userBytes) {
            it->isConstant = true;
            return it->packedMem;
          }
          const uint64_t userHash = oneDnnConvFastHash64(weightPtr, userBytes);
          if (it->userBytes != userBytes || it->userHash != userHash) {
            execReorder(it->packedMem);
            it->userBytes = userBytes;
            it->userHash = userHash;
          }
          it->isConstant = isConst;
          it->contentGen = contentGen;
          return it->packedMem;
        }
      }
    }
    const uint64_t userHash = isConst ? 0ULL : oneDnnConvFastHash64(weightPtr, userBytes);
    const size_t packedBytes = wDesc.get_size();
    dnnl::memory packedMem(wDesc, engine);
    execReorder(packedMem);

    while (!_lru.empty() && (_totalBytes + packedBytes > kMaxBytes || _lru.size() >= kMaxEntries)) {
      evictBack();
    }
    _lru.push_front(Entry{weightPtr, wUser, wDesc, userBytes, userHash, contentGen, isConst, packedBytes,
                          std::move(packedMem)});
    _byPtr[weightPtr].push_back(_lru.begin());
    _totalBytes += packedBytes;
    return _lru.front().packedMem;
  }

 private:
  static void clearAllThunk(void* ctx) {
    static_cast<OneDnnPackedWeightCache*>(ctx)->clear();
  }

  void evictBack() {
    auto lastIt = std::prev(_lru.end());
    _totalBytes -= lastIt->packedBytes;
    auto mapIt = _byPtr.find(lastIt->weightPtr);
    if (mapIt != _byPtr.end()) {
      auto& vec = mapIt->second;
      for (size_t i = 0; i < vec.size(); ++i) {
        if (vec[i] == lastIt) {
          vec[i] = vec.back();
          vec.pop_back();
          break;
        }
      }
      if (vec.empty()) _byPtr.erase(mapIt);
    }
    _lru.erase(lastIt);
  }

  std::list<Entry> _lru;
  std::unordered_map<const void*, std::vector<std::list<Entry>::iterator>> _byPtr;
  size_t _totalBytes = 0;
  uint64_t _purgeEpoch = 0;
};

OneDnnPackedWeightCache& oneDnnConvPackedWeightCache() {
  static thread_local OneDnnPackedWeightCache cache;
  return cache;
}
#endif  // defined(HAVE_ONEDNN) && HAVE_ONEDNN

//////////////////////////////////////////////////////////////////////////
// Fast 1D strided FP32 deconvolution via oneDNN's own dnnl_sgemm + tiled
// write-only col2im.
//
// Why this exists inside OneDnnConvolutionPrimitive (rather than calling
// dnnl::deconvolution_forward for strided 1D FP32 deconvs):
// Upstream oneDNN 3.8.1's brgemm_convolution_bwd_strided_t has two compounding
// bugs whenever sW > 1 and oW % sW == 0 has a large prime factor (e.g. Kokoro
// iSTFT oW = 72620 = 20 * 3631, oW = 71420 = 20 * 3571, Piper HiFi-GAN
// oW = 150016 = 512 * 293):
//   1) jit_brgemm_conv_bwd_utils.cpp enforces `iw % spb == 0` when
//      `has_uneven_iw == false`, collapsing `iw_block` down to 20 (M=4) and
//      exploding `nb_iw` to 3,631.
//   2) jit_brgemm_conv_bwd_strided.cpp checks `if (kw_f == jcp.kw && kw_s == 0) break;`
//      instead of `kw_s == sw`, so for sw = 1..sW-1 the loop NEVER breaks and
//      walks all `nb_iw` blocks twice in pd_t::init and twice in create_kernels
//      (~271 ms primitive creation + ~26.4 ms execution for a 0.06 GFLOP op).
// Running oneDNN's own row-major SGEMM (`dnnl_threadpool_interop_sgemm` /
// `dnnl_sgemm`) with zero-copy tiled input (`ldb = iW`), hash-verified packed
// weights, and disjoint write-only col2im stays 100% inside the oneDNN helper
// with 0 ms cold start and ~0.4-0.6 ms total runtime regardless of oW.
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static __attribute__((target("avx2"))) void deconvPackTransposeRowsAvx2_(
    const float* __restrict src, float* __restrict out, LongType iC, LongType colRows,
    LongType rBegin, LongType rFinish) {
  LongType r0 = rBegin;
  for (; r0 + 8 <= rFinish; r0 += 8) {
    LongType c0 = 0;
    for (; c0 + 8 <= iC; c0 += 8) {
      const __m256 a0 = _mm256_loadu_ps(src + (c0 + 0) * colRows + r0);
      const __m256 a1 = _mm256_loadu_ps(src + (c0 + 1) * colRows + r0);
      const __m256 a2 = _mm256_loadu_ps(src + (c0 + 2) * colRows + r0);
      const __m256 a3 = _mm256_loadu_ps(src + (c0 + 3) * colRows + r0);
      const __m256 a4 = _mm256_loadu_ps(src + (c0 + 4) * colRows + r0);
      const __m256 a5 = _mm256_loadu_ps(src + (c0 + 5) * colRows + r0);
      const __m256 a6 = _mm256_loadu_ps(src + (c0 + 6) * colRows + r0);
      const __m256 a7 = _mm256_loadu_ps(src + (c0 + 7) * colRows + r0);
      const __m256 t0 = _mm256_unpacklo_ps(a0, a1);
      const __m256 t1 = _mm256_unpackhi_ps(a0, a1);
      const __m256 t2 = _mm256_unpacklo_ps(a2, a3);
      const __m256 t3 = _mm256_unpackhi_ps(a2, a3);
      const __m256 t4 = _mm256_unpacklo_ps(a4, a5);
      const __m256 t5 = _mm256_unpackhi_ps(a4, a5);
      const __m256 t6 = _mm256_unpacklo_ps(a6, a7);
      const __m256 t7 = _mm256_unpackhi_ps(a6, a7);
      const __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
      _mm256_storeu_ps(out + (r0 + 0) * iC + c0, _mm256_permute2f128_ps(s0, s4, 0x20));
      _mm256_storeu_ps(out + (r0 + 1) * iC + c0, _mm256_permute2f128_ps(s1, s5, 0x20));
      _mm256_storeu_ps(out + (r0 + 2) * iC + c0, _mm256_permute2f128_ps(s2, s6, 0x20));
      _mm256_storeu_ps(out + (r0 + 3) * iC + c0, _mm256_permute2f128_ps(s3, s7, 0x20));
      _mm256_storeu_ps(out + (r0 + 4) * iC + c0, _mm256_permute2f128_ps(s0, s4, 0x31));
      _mm256_storeu_ps(out + (r0 + 5) * iC + c0, _mm256_permute2f128_ps(s1, s5, 0x31));
      _mm256_storeu_ps(out + (r0 + 6) * iC + c0, _mm256_permute2f128_ps(s2, s6, 0x31));
      _mm256_storeu_ps(out + (r0 + 7) * iC + c0, _mm256_permute2f128_ps(s3, s7, 0x31));
    }
    for (LongType r = r0; r < r0 + 8; ++r) {
      float* dp = out + r * iC;
      for (LongType c = c0; c < iC; ++c) dp[c] = src[c * colRows + r];
    }
  }
  for (LongType r = r0; r < rFinish; ++r) {
    float* dp = out + r * iC;
    for (LongType c = 0; c < iC; ++c) dp[c] = src[c * colRows + r];
  }
}
#elif defined(__aarch64__)
static inline void deconvPackTransposeRowsNeon_(
    const float* __restrict src, float* __restrict out, LongType iC, LongType colRows,
    LongType rBegin, LongType rFinish) {
  LongType r0 = rBegin;
  for (; r0 + 4 <= rFinish; r0 += 4) {
    LongType c0 = 0;
    for (; c0 + 4 <= iC; c0 += 4) {
      const float32x4_t a0 = vld1q_f32(src + (c0 + 0) * colRows + r0);
      const float32x4_t a1 = vld1q_f32(src + (c0 + 1) * colRows + r0);
      const float32x4_t a2 = vld1q_f32(src + (c0 + 2) * colRows + r0);
      const float32x4_t a3 = vld1q_f32(src + (c0 + 3) * colRows + r0);
      const float32x4_t t0 = vtrn1q_f32(a0, a1);
      const float32x4_t t1 = vtrn2q_f32(a0, a1);
      const float32x4_t t2 = vtrn1q_f32(a2, a3);
      const float32x4_t t3 = vtrn2q_f32(a2, a3);
      const float32x4_t o0 = vcombine_f32(vget_low_f32(t0), vget_low_f32(t2));
      const float32x4_t o1 = vcombine_f32(vget_low_f32(t1), vget_low_f32(t3));
      const float32x4_t o2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
      const float32x4_t o3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
      vst1q_f32(out + (r0 + 0) * iC + c0, o0);
      vst1q_f32(out + (r0 + 1) * iC + c0, o1);
      vst1q_f32(out + (r0 + 2) * iC + c0, o2);
      vst1q_f32(out + (r0 + 3) * iC + c0, o3);
    }
    for (LongType r = r0; r < r0 + 4; ++r) {
      float* dp = out + r * iC;
      for (LongType c = c0; c < iC; ++c) dp[c] = src[c * colRows + r];
    }
  }
  for (LongType r = r0; r < rFinish; ++r) {
    float* dp = out + r * iC;
    for (LongType c = 0; c < iC; ++c) dp[c] = src[c * colRows + r];
  }
}
#endif

class OneDnnDeconv1dPackedWeightCache {
 public:
  static constexpr size_t kMaxBytes = 128ULL * 1024ULL * 1024ULL;
  static constexpr size_t kMaxEntries = 128;

  OneDnnDeconv1dPackedWeightCache() {
    _purgeEpoch = sd::graph::weightCachePurgeEpoch();
    sd::graph::ThreadLocalWeightCacheHooks hooks;
    hooks.ctx = this;
    hooks.clearAll = &clearAllThunk;
    sd::graph::registerThreadLocalWeightCache(hooks);
  }

  struct Entry {
    const void* weightPtr = nullptr;
    LongType iC = 0;
    LongType oC = 0;
    LongType kW = 0;
    LongType sIc = 0;
    LongType sOc = 0;
    LongType sKw = 0;
    size_t userBytes = 0;
    uint64_t userHash = 0;
    uint64_t contentGen = 0;
    bool isConstant = false;
    float* packedData = nullptr;  // [oC * kW, iC] row-major, uninitialized parallel first-touch
    size_t packedElems = 0;
    size_t packedBytes = 0;
  };

  void clear() {
    for (auto& e : _lru) {
      delete[] e.packedData;
      e.packedData = nullptr;
      e.packedElems = 0;
      e.packedBytes = 0;
    }
    _lru.clear();
    _byPtr.clear();
    _totalBytes = 0;
    _purgeEpoch = sd::graph::weightCachePurgeEpoch();
  }

  ~OneDnnDeconv1dPackedWeightCache() {
    sd::graph::unregisterThreadLocalWeightCache(this);
    clear();
  }

  const float* getOrPackStrided(const float* wPtr, const DataBuffer* wBuf, LongType iC, LongType oC, LongType kW,
                                LongType sIc, LongType sOc, LongType sKw) {
    const uint64_t curEpoch = sd::graph::weightCachePurgeEpoch();
    if (_purgeEpoch != curEpoch) {
      clear();
      _purgeEpoch = curEpoch;
    }
    const size_t elems = static_cast<size_t>(iC) * static_cast<size_t>(oC) * static_cast<size_t>(kW);
    const size_t userBytes = elems * sizeof(float);
    bool isSealedFrozen = false;
    const bool isConst =
        (wBuf != nullptr &&
         (wBuf->isConstant ||
          (isSealedFrozen = sd::graph::isSealedFrozenConstantBuffer(wBuf, wBuf->contentGeneration()))));
    const uint64_t contentGen = (wBuf != nullptr) ? wBuf->contentGeneration() : 0ULL;
    auto mapIt = _byPtr.find(wPtr);
    if (mapIt != _byPtr.end()) {
      for (auto it : mapIt->second) {
        if (it->iC == iC && it->oC == oC && it->kW == kW && it->sIc == sIc && it->sOc == sOc && it->sKw == sKw) {
          if (it != _lru.begin()) _lru.splice(_lru.begin(), _lru, it);
          if (isConst && (it->isConstant || isSealedFrozen) && it->contentGen == contentGen &&
              it->userBytes == userBytes && it->packedData != nullptr) {
            it->isConstant = true;
            return it->packedData;
          }
          const uint64_t userHash = isConst ? it->userHash : oneDnnConvFastHash64(wPtr, userBytes);
          const bool hashChanged = (!isConst && (it->userBytes != userBytes || it->userHash != userHash));
          if (it->packedData == nullptr || hashChanged) {
            _totalBytes -= it->packedBytes;
            if (it->packedData == nullptr || it->packedElems != elems) {
              delete[] it->packedData;
              it->packedData = new float[elems];
              it->packedElems = elems;
            }
            packWeightsStridedInto(wPtr, iC, oC, kW, sIc, sOc, sKw, it->packedData);
            it->packedBytes = userBytes;
            _totalBytes += it->packedBytes;
            it->userBytes = userBytes;
            if (!isConst) it->userHash = userHash;
          }
          it->isConstant = isConst;
          it->contentGen = contentGen;
          return it->packedData;
        }
      }
    }
    const uint64_t userHash = isConst ? 0ULL : oneDnnConvFastHash64(wPtr, userBytes);
    float* packed = new float[elems];
    packWeightsStridedInto(wPtr, iC, oC, kW, sIc, sOc, sKw, packed);
    while (!_lru.empty() && (_totalBytes + userBytes > kMaxBytes || _lru.size() >= kMaxEntries)) {
      evictBack();
    }
    _lru.push_front(Entry{wPtr, iC, oC, kW, sIc, sOc, sKw, userBytes, userHash, contentGen, isConst, packed, elems,
                          userBytes});
    _byPtr[wPtr].push_back(_lru.begin());
    _totalBytes += userBytes;
    return _lru.front().packedData;
  }

  static void packWeightsStridedInto(const float* src, LongType iC, LongType oC, LongType kW, LongType sIc,
                                     LongType sOc, LongType sKw, float* out) {
    const LongType colRows = oC * kW;
    const size_t totalElems = static_cast<size_t>(colRows) * static_cast<size_t>(iC);
    if (sIc == 1) {
      const size_t rowBytes = static_cast<size_t>(iC) * sizeof(float);
      auto runOcCopy = [&](LongType ocBegin, LongType ocEnd) {
        for (LongType oc = ocBegin; oc < ocEnd; ++oc) {
          for (LongType kw = 0; kw < kW; ++kw) {
            std::memcpy(out + (oc * kW + kw) * iC, src + oc * sOc + kw * sKw, rowBytes);
          }
        }
      };
      if (oC >= 8 && totalElems >= 65536u) {
        const int maxWide = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
        const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
        const int maxT = std::min(maxWide, envMax);
        const int nTasks = static_cast<int>(std::min<LongType>(maxT, std::max<LongType>(1, oC / 4)));
        if (nTasks >= 2) {
          struct CopyCtx {
            decltype(runOcCopy)* fn;
            LongType oC;
            int nTasks;
          } ctx{&runOcCopy, oC, nTasks};
          auto taskFn = [](int tid, void* vctx) {
            auto* c = static_cast<CopyCtx*>(vctx);
            const LongType b = (static_cast<LongType>(tid) * c->oC) / c->nTasks;
            const LongType e = (static_cast<LongType>(tid + 1) * c->oC) / c->nTasks;
            if (b < e) (*(c->fn))(b, e);
          };
          if (sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx)) return;
        }
      }
      runOcCopy(0, oC);
    } else if (sKw == 1 && sOc == kW && sIc == colRows) {
      // Wave 127 CPU: Parallel first-touch SIMD-blocked transpose from contiguous [iC, oC*kW] -> [oC*kW, iC].
      // Eliminates single-threaded std::vector zero-init page faults (~3.5 ms on 10.5 MB Kokoro ups0)
      // and accelerates 8x8 AVX2 / 4x4 NEON transpose across all cores.
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
      const bool useAvx2 = oneDnnConvCpuHasAvx2();
#endif
      auto runRowTiles = [&](LongType rBegin, LongType rFinish) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (useAvx2) {
          deconvPackTransposeRowsAvx2_(src, out, iC, colRows, rBegin, rFinish);
          return;
        }
#elif defined(__aarch64__)
        deconvPackTransposeRowsNeon_(src, out, iC, colRows, rBegin, rFinish);
        return;
#endif
        constexpr LongType kTile = 8;
        for (LongType r0 = rBegin; r0 < rFinish; r0 += kTile) {
          const LongType rEnd = std::min(rFinish, r0 + kTile);
          for (LongType c0 = 0; c0 < iC; c0 += kTile) {
            const LongType cEnd = std::min(iC, c0 + kTile);
            for (LongType r = r0; r < rEnd; ++r) {
              float* dp = out + r * iC;
              for (LongType c = c0; c < cEnd; ++c) {
                dp[c] = src[c * colRows + r];
              }
            }
          }
        }
      };
      if (colRows >= 64 && totalElems >= 65536u) {
        const int maxWide = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
        const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
        const int maxT = std::min(maxWide, envMax);
        const int nTasks = static_cast<int>(std::min<LongType>(maxT, std::max<LongType>(1, colRows / 64)));
        if (nTasks >= 2) {
          struct PackCtx {
            decltype(runRowTiles)* fn;
            LongType colRows;
            int nTasks;
          } ctx{&runRowTiles, colRows, nTasks};
          auto taskFn = [](int tid, void* vctx) {
            auto* c = static_cast<PackCtx*>(vctx);
            const LongType rb =
                (tid == 0) ? 0 : (((static_cast<LongType>(tid) * c->colRows) / c->nTasks) & ~static_cast<LongType>(7));
            const LongType re = (tid + 1 == c->nTasks)
                                    ? c->colRows
                                    : (((static_cast<LongType>(tid + 1) * c->colRows) / c->nTasks) &
                                       ~static_cast<LongType>(7));
            if (rb < re) (*(c->fn))(rb, re);
          };
          if (sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx)) return;
        }
      }
      runRowTiles(0, colRows);
    } else {
      auto runOcStrided = [&](LongType ocBegin, LongType ocEnd) {
        for (LongType oc = ocBegin; oc < ocEnd; ++oc) {
          for (LongType kw = 0; kw < kW; ++kw) {
            float* dstRow = out + (oc * kW + kw) * iC;
            const float* srcBase = src + oc * sOc + kw * sKw;
            for (LongType ic = 0; ic < iC; ++ic) {
              dstRow[ic] = srcBase[ic * sIc];
            }
          }
        }
      };
      if (oC >= 8 && totalElems >= 65536u) {
        const int maxWide = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
        const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
        const int maxT = std::min(maxWide, envMax);
        const int nTasks = static_cast<int>(std::min<LongType>(maxT, std::max<LongType>(1, oC / 4)));
        if (nTasks >= 2) {
          struct StridedCtx {
            decltype(runOcStrided)* fn;
            LongType oC;
            int nTasks;
          } ctx{&runOcStrided, oC, nTasks};
          auto taskFn = [](int tid, void* vctx) {
            auto* c = static_cast<StridedCtx*>(vctx);
            const LongType b = (static_cast<LongType>(tid) * c->oC) / c->nTasks;
            const LongType e = (static_cast<LongType>(tid + 1) * c->oC) / c->nTasks;
            if (b < e) (*(c->fn))(b, e);
          };
          if (sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx)) return;
        }
      }
      runOcStrided(0, oC);
    }
  }

  static void packWeightsStrided(const float* src, LongType iC, LongType oC, LongType kW, LongType sIc, LongType sOc,
                                 LongType sKw, std::vector<float>& dst) {
    packWeightsStridedInto(src, iC, oC, kW, sIc, sOc, sKw, dst.data());
  }

 private:
  static void clearAllThunk(void* ctx) {
    static_cast<OneDnnDeconv1dPackedWeightCache*>(ctx)->clear();
  }

  void evictBack() {
    auto lastIt = std::prev(_lru.end());
    _totalBytes -= lastIt->packedBytes;
    delete[] lastIt->packedData;
    lastIt->packedData = nullptr;
    lastIt->packedElems = 0;
    lastIt->packedBytes = 0;
    auto mapIt = _byPtr.find(lastIt->weightPtr);
    if (mapIt != _byPtr.end()) {
      auto& vec = mapIt->second;
      for (size_t i = 0; i < vec.size(); ++i) {
        if (vec[i] == lastIt) {
          vec[i] = vec.back();
          vec.pop_back();
          break;
        }
      }
      if (vec.empty()) _byPtr.erase(mapIt);
    }
    _lru.erase(lastIt);
  }

  std::list<Entry> _lru;
  std::unordered_map<const void*, std::vector<std::list<Entry>::iterator>> _byPtr;
  size_t _totalBytes = 0;
  uint64_t _purgeEpoch = 0;
};

OneDnnDeconv1dPackedWeightCache& oneDnnDeconv1dWeightCache() {
  static thread_local OneDnnDeconv1dPackedWeightCache cache;
  return cache;
}

template <typename Fn>
void oneDnnDeconv1dParallel(LongType totalRows, LongType totalWork, Fn&& fn) {
  if (totalRows <= 0) return;
#if defined(__aarch64__)
  constexpr LongType kInlineThreshold = 65536;
#else
  constexpr LongType kInlineThreshold = 8192;
#endif
  if (totalRows <= 1 || totalWork <= kInlineThreshold) {
    fn(0, totalRows);
    return;
  }
  const LongType envMax =
      std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
  const LongType physMax = std::min<LongType>(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType totalRows;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->totalRows / c->numTasks;
    const LongType rem = c->totalRows % c->numTasks;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalWork <= 131072) {
    const int numTasks = static_cast<int>(std::min<LongType>({totalRows, physMax, 8}));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, totalRows, numTasks};
      if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  } else {
    const int numTasks = static_cast<int>(std::min<LongType>(totalRows, physMax));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, totalRows, numTasks};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_tad(work, 0, totalRows, 1, std::min<LongType>(totalRows, physMax));
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static __attribute__((target("avx2"))) void oneDnnDeconv1dWriteInteriorR2Avx2_(
    float* __restrict outRow, const float* __restrict colCh, LongType tw, LongType iw0, LongType sW, LongType pW,
    LongType jBegin, LongType jEnd, bool fuseBias, float bVal) {
  LongType j = jBegin;
  const __m256 vZero = _mm256_setzero_ps();
  const __m256 vBias = _mm256_set1_ps(bVal);
  auto storePair64 = [](float* dst, __m128 v, bool hiHalf) {
    const __m128i vi = _mm_castps_si128(v);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), hiHalf ? _mm_srli_si128(vi, 8) : vi);
  };
  if (sW == 2) {
    for (; j + 8 <= jEnd; j += 8) {
      __m256 a0 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 0 * tw + j)),
                                _mm256_loadu_ps(colCh + 2 * tw + j - 1));
      __m256 a1 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 1 * tw + j)),
                                _mm256_loadu_ps(colCh + 3 * tw + j - 1));
      if (fuseBias) {
        a0 = _mm256_add_ps(a0, vBias);
        a1 = _mm256_add_ps(a1, vBias);
      }
      const __m256 u0 = _mm256_unpacklo_ps(a0, a1);
      const __m256 u1 = _mm256_unpackhi_ps(a0, a1);
      float* dst = outRow + (iw0 + j) * 2 - pW;
      _mm256_storeu_ps(dst + 0, _mm256_permute2f128_ps(u0, u1, 0x20));
      _mm256_storeu_ps(dst + 8, _mm256_permute2f128_ps(u0, u1, 0x31));
    }
  } else if (sW == 4) {
    for (; j + 8 <= jEnd; j += 8) {
      __m256 a0 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 0 * tw + j)),
                                _mm256_loadu_ps(colCh + 4 * tw + j - 1));
      __m256 a1 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 1 * tw + j)),
                                _mm256_loadu_ps(colCh + 5 * tw + j - 1));
      __m256 a2 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 2 * tw + j)),
                                _mm256_loadu_ps(colCh + 6 * tw + j - 1));
      __m256 a3 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 3 * tw + j)),
                                _mm256_loadu_ps(colCh + 7 * tw + j - 1));
      if (fuseBias) {
        a0 = _mm256_add_ps(a0, vBias);
        a1 = _mm256_add_ps(a1, vBias);
        a2 = _mm256_add_ps(a2, vBias);
        a3 = _mm256_add_ps(a3, vBias);
      }
      const __m256 t0 = _mm256_unpacklo_ps(a0, a1);
      const __m256 t1 = _mm256_unpackhi_ps(a0, a1);
      const __m256 t2 = _mm256_unpacklo_ps(a2, a3);
      const __m256 t3 = _mm256_unpackhi_ps(a2, a3);
      const __m256 r0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 r1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 r2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 r3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
      float* dst = outRow + (iw0 + j) * 4 - pW;
      _mm256_storeu_ps(dst + 0, _mm256_permute2f128_ps(r0, r1, 0x20));
      _mm256_storeu_ps(dst + 8, _mm256_permute2f128_ps(r2, r3, 0x20));
      _mm256_storeu_ps(dst + 16, _mm256_permute2f128_ps(r0, r1, 0x31));
      _mm256_storeu_ps(dst + 24, _mm256_permute2f128_ps(r2, r3, 0x31));
    }
  } else if (sW == 6) {
    for (; j + 8 <= jEnd; j += 8) {
      __m256 a0 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 0 * tw + j)),
                                _mm256_loadu_ps(colCh + 6 * tw + j - 1));
      __m256 a1 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 1 * tw + j)),
                                _mm256_loadu_ps(colCh + 7 * tw + j - 1));
      __m256 a2 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 2 * tw + j)),
                                _mm256_loadu_ps(colCh + 8 * tw + j - 1));
      __m256 a3 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 3 * tw + j)),
                                _mm256_loadu_ps(colCh + 9 * tw + j - 1));
      __m256 a4 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 4 * tw + j)),
                                _mm256_loadu_ps(colCh + 10 * tw + j - 1));
      __m256 a5 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 5 * tw + j)),
                                _mm256_loadu_ps(colCh + 11 * tw + j - 1));
      if (fuseBias) {
        a0 = _mm256_add_ps(a0, vBias);
        a1 = _mm256_add_ps(a1, vBias);
        a2 = _mm256_add_ps(a2, vBias);
        a3 = _mm256_add_ps(a3, vBias);
        a4 = _mm256_add_ps(a4, vBias);
        a5 = _mm256_add_ps(a5, vBias);
      }
      const __m256 t0 = _mm256_unpacklo_ps(a0, a1);
      const __m256 t1 = _mm256_unpackhi_ps(a0, a1);
      const __m256 t2 = _mm256_unpacklo_ps(a2, a3);
      const __m256 t3 = _mm256_unpackhi_ps(a2, a3);
      const __m256 r0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 r1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 r2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 r3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 p0 = _mm256_unpacklo_ps(a4, a5);
      const __m256 p1 = _mm256_unpackhi_ps(a4, a5);
      const __m128 p0lo = _mm256_castps256_ps128(p0);
      const __m128 p1lo = _mm256_castps256_ps128(p1);
      const __m128 p0hi = _mm256_extractf128_ps(p0, 1);
      const __m128 p1hi = _mm256_extractf128_ps(p1, 1);
      float* dst = outRow + (iw0 + j) * 6 - pW;
      _mm_storeu_ps(dst + 0, _mm256_castps256_ps128(r0));
      storePair64(dst + 4, p0lo, false);
      _mm_storeu_ps(dst + 6, _mm256_castps256_ps128(r1));
      storePair64(dst + 10, p0lo, true);
      _mm_storeu_ps(dst + 12, _mm256_castps256_ps128(r2));
      storePair64(dst + 16, p1lo, false);
      _mm_storeu_ps(dst + 18, _mm256_castps256_ps128(r3));
      storePair64(dst + 22, p1lo, true);
      _mm_storeu_ps(dst + 24, _mm256_extractf128_ps(r0, 1));
      storePair64(dst + 28, p0hi, false);
      _mm_storeu_ps(dst + 30, _mm256_extractf128_ps(r1, 1));
      storePair64(dst + 34, p0hi, true);
      _mm_storeu_ps(dst + 36, _mm256_extractf128_ps(r2, 1));
      storePair64(dst + 40, p1hi, false);
      _mm_storeu_ps(dst + 42, _mm256_extractf128_ps(r3, 1));
      storePair64(dst + 46, p1hi, true);
    }
  } else if (sW == 8) {
    for (; j + 8 <= jEnd; j += 8) {
      __m256 a0 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 0 * tw + j)),
                                _mm256_loadu_ps(colCh + 8 * tw + j - 1));
      __m256 a1 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 1 * tw + j)),
                                _mm256_loadu_ps(colCh + 9 * tw + j - 1));
      __m256 a2 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 2 * tw + j)),
                                _mm256_loadu_ps(colCh + 10 * tw + j - 1));
      __m256 a3 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 3 * tw + j)),
                                _mm256_loadu_ps(colCh + 11 * tw + j - 1));
      __m256 a4 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 4 * tw + j)),
                                _mm256_loadu_ps(colCh + 12 * tw + j - 1));
      __m256 a5 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 5 * tw + j)),
                                _mm256_loadu_ps(colCh + 13 * tw + j - 1));
      __m256 a6 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 6 * tw + j)),
                                _mm256_loadu_ps(colCh + 14 * tw + j - 1));
      __m256 a7 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 7 * tw + j)),
                                _mm256_loadu_ps(colCh + 15 * tw + j - 1));
      if (fuseBias) {
        a0 = _mm256_add_ps(a0, vBias);
        a1 = _mm256_add_ps(a1, vBias);
        a2 = _mm256_add_ps(a2, vBias);
        a3 = _mm256_add_ps(a3, vBias);
        a4 = _mm256_add_ps(a4, vBias);
        a5 = _mm256_add_ps(a5, vBias);
        a6 = _mm256_add_ps(a6, vBias);
        a7 = _mm256_add_ps(a7, vBias);
      }
      const __m256 lt0 = _mm256_unpacklo_ps(a0, a1);
      const __m256 lt1 = _mm256_unpackhi_ps(a0, a1);
      const __m256 lt2 = _mm256_unpacklo_ps(a2, a3);
      const __m256 lt3 = _mm256_unpackhi_ps(a2, a3);
      const __m256 lr0 = _mm256_shuffle_ps(lt0, lt2, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 lr1 = _mm256_shuffle_ps(lt0, lt2, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 lr2 = _mm256_shuffle_ps(lt1, lt3, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 lr3 = _mm256_shuffle_ps(lt1, lt3, _MM_SHUFFLE(3, 2, 3, 2));

      const __m256 ht0 = _mm256_unpacklo_ps(a4, a5);
      const __m256 ht1 = _mm256_unpackhi_ps(a4, a5);
      const __m256 ht2 = _mm256_unpacklo_ps(a6, a7);
      const __m256 ht3 = _mm256_unpackhi_ps(a6, a7);
      const __m256 hr0 = _mm256_shuffle_ps(ht0, ht2, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 hr1 = _mm256_shuffle_ps(ht0, ht2, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 hr2 = _mm256_shuffle_ps(ht1, ht3, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 hr3 = _mm256_shuffle_ps(ht1, ht3, _MM_SHUFFLE(3, 2, 3, 2));

      float* dst = outRow + (iw0 + j) * 8 - pW;
      _mm256_storeu_ps(dst + 0, _mm256_permute2f128_ps(lr0, hr0, 0x20));
      _mm256_storeu_ps(dst + 8, _mm256_permute2f128_ps(lr1, hr1, 0x20));
      _mm256_storeu_ps(dst + 16, _mm256_permute2f128_ps(lr2, hr2, 0x20));
      _mm256_storeu_ps(dst + 24, _mm256_permute2f128_ps(lr3, hr3, 0x20));
      _mm256_storeu_ps(dst + 32, _mm256_permute2f128_ps(lr0, hr0, 0x31));
      _mm256_storeu_ps(dst + 40, _mm256_permute2f128_ps(lr1, hr1, 0x31));
      _mm256_storeu_ps(dst + 48, _mm256_permute2f128_ps(lr2, hr2, 0x31));
      _mm256_storeu_ps(dst + 56, _mm256_permute2f128_ps(lr3, hr3, 0x31));
    }
  } else if (sW == 10) {
    for (; j + 8 <= jEnd; j += 8) {
      __m256 a0 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 0 * tw + j)),
                                _mm256_loadu_ps(colCh + 10 * tw + j - 1));
      __m256 a1 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 1 * tw + j)),
                                _mm256_loadu_ps(colCh + 11 * tw + j - 1));
      __m256 a2 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 2 * tw + j)),
                                _mm256_loadu_ps(colCh + 12 * tw + j - 1));
      __m256 a3 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 3 * tw + j)),
                                _mm256_loadu_ps(colCh + 13 * tw + j - 1));
      __m256 a4 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 4 * tw + j)),
                                _mm256_loadu_ps(colCh + 14 * tw + j - 1));
      __m256 a5 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 5 * tw + j)),
                                _mm256_loadu_ps(colCh + 15 * tw + j - 1));
      __m256 a6 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 6 * tw + j)),
                                _mm256_loadu_ps(colCh + 16 * tw + j - 1));
      __m256 a7 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 7 * tw + j)),
                                _mm256_loadu_ps(colCh + 17 * tw + j - 1));
      __m256 a8 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 8 * tw + j)),
                                _mm256_loadu_ps(colCh + 18 * tw + j - 1));
      __m256 a9 = _mm256_add_ps(_mm256_add_ps(vZero, _mm256_loadu_ps(colCh + 9 * tw + j)),
                                _mm256_loadu_ps(colCh + 19 * tw + j - 1));
      if (fuseBias) {
        a0 = _mm256_add_ps(a0, vBias);
        a1 = _mm256_add_ps(a1, vBias);
        a2 = _mm256_add_ps(a2, vBias);
        a3 = _mm256_add_ps(a3, vBias);
        a4 = _mm256_add_ps(a4, vBias);
        a5 = _mm256_add_ps(a5, vBias);
        a6 = _mm256_add_ps(a6, vBias);
        a7 = _mm256_add_ps(a7, vBias);
        a8 = _mm256_add_ps(a8, vBias);
        a9 = _mm256_add_ps(a9, vBias);
      }
      const __m256 lt0 = _mm256_unpacklo_ps(a0, a1);
      const __m256 lt1 = _mm256_unpackhi_ps(a0, a1);
      const __m256 lt2 = _mm256_unpacklo_ps(a2, a3);
      const __m256 lt3 = _mm256_unpackhi_ps(a2, a3);
      const __m256 lr0 = _mm256_shuffle_ps(lt0, lt2, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 lr1 = _mm256_shuffle_ps(lt0, lt2, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 lr2 = _mm256_shuffle_ps(lt1, lt3, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 lr3 = _mm256_shuffle_ps(lt1, lt3, _MM_SHUFFLE(3, 2, 3, 2));

      const __m256 ht0 = _mm256_unpacklo_ps(a4, a5);
      const __m256 ht1 = _mm256_unpackhi_ps(a4, a5);
      const __m256 ht2 = _mm256_unpacklo_ps(a6, a7);
      const __m256 ht3 = _mm256_unpackhi_ps(a6, a7);
      const __m256 hr0 = _mm256_shuffle_ps(ht0, ht2, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 hr1 = _mm256_shuffle_ps(ht0, ht2, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 hr2 = _mm256_shuffle_ps(ht1, ht3, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 hr3 = _mm256_shuffle_ps(ht1, ht3, _MM_SHUFFLE(3, 2, 3, 2));

      const __m256 p0 = _mm256_unpacklo_ps(a8, a9);
      const __m256 p1 = _mm256_unpackhi_ps(a8, a9);
      const __m128 p0lo = _mm256_castps256_ps128(p0);
      const __m128 p1lo = _mm256_castps256_ps128(p1);
      const __m128 p0hi = _mm256_extractf128_ps(p0, 1);
      const __m128 p1hi = _mm256_extractf128_ps(p1, 1);

      float* dst = outRow + (iw0 + j) * 10 - pW;
      _mm256_storeu_ps(dst + 0, _mm256_permute2f128_ps(lr0, hr0, 0x20));
      storePair64(dst + 8, p0lo, false);
      _mm256_storeu_ps(dst + 10, _mm256_permute2f128_ps(lr1, hr1, 0x20));
      storePair64(dst + 18, p0lo, true);
      _mm256_storeu_ps(dst + 20, _mm256_permute2f128_ps(lr2, hr2, 0x20));
      storePair64(dst + 28, p1lo, false);
      _mm256_storeu_ps(dst + 30, _mm256_permute2f128_ps(lr3, hr3, 0x20));
      storePair64(dst + 38, p1lo, true);
      _mm256_storeu_ps(dst + 40, _mm256_permute2f128_ps(lr0, hr0, 0x31));
      storePair64(dst + 48, p0hi, false);
      _mm256_storeu_ps(dst + 50, _mm256_permute2f128_ps(lr1, hr1, 0x31));
      storePair64(dst + 58, p0hi, true);
      _mm256_storeu_ps(dst + 60, _mm256_permute2f128_ps(lr2, hr2, 0x31));
      storePair64(dst + 68, p1hi, false);
      _mm256_storeu_ps(dst + 70, _mm256_permute2f128_ps(lr3, hr3, 0x31));
      storePair64(dst + 78, p1hi, true);
    }
  }
  for (; j < jEnd; ++j) {
    float* dst = outRow + (iw0 + j) * sW - pW;
    if (fuseBias) {
      for (LongType r = 0; r < sW; ++r) {
        dst[r] = ((0.0f + colCh[r * tw + j]) + colCh[(r + sW) * tw + (j - 1)]) + bVal;
      }
    } else {
      for (LongType r = 0; r < sW; ++r) {
        dst[r] = (0.0f + colCh[r * tw + j]) + colCh[(r + sW) * tw + (j - 1)];
      }
    }
  }
}
#endif

static inline void oneDnnDeconv1dWriteInteriorR2(float* __restrict outRow, const float* __restrict colCh, LongType tw,
                                                 LongType iw0, LongType sW, LongType pW, LongType jBegin, LongType jEnd,
                                                 bool fuseBias, float bVal) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if ((sW == 2 || sW == 4 || sW == 6 || sW == 8 || sW == 10) && (jEnd - jBegin) >= 8 && oneDnnConvCpuHasAvx2()) {
    oneDnnDeconv1dWriteInteriorR2Avx2_(outRow, colCh, tw, iw0, sW, pW, jBegin, jEnd, fuseBias, bVal);
    return;
  }
#endif
  LongType j = jBegin;
#if defined(__aarch64__)
  if (sW == 2 || sW == 4 || sW == 6 || sW == 8 || sW == 10) {
    const float32x4_t vBias = vdupq_n_f32(bVal);
    auto transpose4x4 = [](float32x4_t r0, float32x4_t r1, float32x4_t r2, float32x4_t r3,
                           float32x4_t& c0, float32x4_t& c1, float32x4_t& c2, float32x4_t& c3) {
      const float32x4_t t0 = vtrn1q_f32(r0, r1);
      const float32x4_t t1 = vtrn2q_f32(r0, r1);
      const float32x4_t t2 = vtrn1q_f32(r2, r3);
      const float32x4_t t3 = vtrn2q_f32(r2, r3);
      c0 = vcombine_f32(vget_low_f32(t0), vget_low_f32(t2));
      c1 = vcombine_f32(vget_low_f32(t1), vget_low_f32(t3));
      c2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
      c3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
    };
    if (sW == 2) {
      for (; j + 4 <= jEnd; j += 4) {
        float32x4_t a0 = vaddq_f32(vld1q_f32(colCh + 0 * tw + j), vld1q_f32(colCh + 2 * tw + j - 1));
        float32x4_t a1 = vaddq_f32(vld1q_f32(colCh + 1 * tw + j), vld1q_f32(colCh + 3 * tw + j - 1));
        if (fuseBias) {
          a0 = vaddq_f32(a0, vBias);
          a1 = vaddq_f32(a1, vBias);
        }
        float32x4x2_t pair = {{a0, a1}};
        vst2q_f32(outRow + (iw0 + j) * 2 - pW, pair);
      }
    } else if (sW == 4) {
      for (; j + 4 <= jEnd; j += 4) {
        float32x4_t a0 = vaddq_f32(vld1q_f32(colCh + 0 * tw + j), vld1q_f32(colCh + 4 * tw + j - 1));
        float32x4_t a1 = vaddq_f32(vld1q_f32(colCh + 1 * tw + j), vld1q_f32(colCh + 5 * tw + j - 1));
        float32x4_t a2 = vaddq_f32(vld1q_f32(colCh + 2 * tw + j), vld1q_f32(colCh + 6 * tw + j - 1));
        float32x4_t a3 = vaddq_f32(vld1q_f32(colCh + 3 * tw + j), vld1q_f32(colCh + 7 * tw + j - 1));
        if (fuseBias) {
          a0 = vaddq_f32(a0, vBias);
          a1 = vaddq_f32(a1, vBias);
          a2 = vaddq_f32(a2, vBias);
          a3 = vaddq_f32(a3, vBias);
        }
        float32x4_t o0, o1, o2, o3;
        transpose4x4(a0, a1, a2, a3, o0, o1, o2, o3);
        float* dst = outRow + (iw0 + j) * 4 - pW;
        vst1q_f32(dst + 0, o0);
        vst1q_f32(dst + 4, o1);
        vst1q_f32(dst + 8, o2);
        vst1q_f32(dst + 12, o3);
      }
    } else if (sW == 6) {
      for (; j + 4 <= jEnd; j += 4) {
        float32x4_t a0 = vaddq_f32(vld1q_f32(colCh + 0 * tw + j), vld1q_f32(colCh + 6 * tw + j - 1));
        float32x4_t a1 = vaddq_f32(vld1q_f32(colCh + 1 * tw + j), vld1q_f32(colCh + 7 * tw + j - 1));
        float32x4_t a2 = vaddq_f32(vld1q_f32(colCh + 2 * tw + j), vld1q_f32(colCh + 8 * tw + j - 1));
        float32x4_t a3 = vaddq_f32(vld1q_f32(colCh + 3 * tw + j), vld1q_f32(colCh + 9 * tw + j - 1));
        float32x4_t a4 = vaddq_f32(vld1q_f32(colCh + 4 * tw + j), vld1q_f32(colCh + 10 * tw + j - 1));
        float32x4_t a5 = vaddq_f32(vld1q_f32(colCh + 5 * tw + j), vld1q_f32(colCh + 11 * tw + j - 1));
        if (fuseBias) {
          a0 = vaddq_f32(a0, vBias);
          a1 = vaddq_f32(a1, vBias);
          a2 = vaddq_f32(a2, vBias);
          a3 = vaddq_f32(a3, vBias);
          a4 = vaddq_f32(a4, vBias);
          a5 = vaddq_f32(a5, vBias);
        }
        float32x4_t o0, o1, o2, o3;
        transpose4x4(a0, a1, a2, a3, o0, o1, o2, o3);
        const float32x4_t p0 = vzip1q_f32(a4, a5);
        const float32x4_t p1 = vzip2q_f32(a4, a5);
        float* dst = outRow + (iw0 + j) * 6 - pW;
        vst1q_f32(dst + 0, o0);
        vst1_f32(dst + 4, vget_low_f32(p0));
        vst1q_f32(dst + 6, o1);
        vst1_f32(dst + 10, vget_high_f32(p0));
        vst1q_f32(dst + 12, o2);
        vst1_f32(dst + 16, vget_low_f32(p1));
        vst1q_f32(dst + 18, o3);
        vst1_f32(dst + 22, vget_high_f32(p1));
      }
    } else if (sW == 8) {
      for (; j + 4 <= jEnd; j += 4) {
        float32x4_t a0 = vaddq_f32(vld1q_f32(colCh + 0 * tw + j), vld1q_f32(colCh + 8 * tw + j - 1));
        float32x4_t a1 = vaddq_f32(vld1q_f32(colCh + 1 * tw + j), vld1q_f32(colCh + 9 * tw + j - 1));
        float32x4_t a2 = vaddq_f32(vld1q_f32(colCh + 2 * tw + j), vld1q_f32(colCh + 10 * tw + j - 1));
        float32x4_t a3 = vaddq_f32(vld1q_f32(colCh + 3 * tw + j), vld1q_f32(colCh + 11 * tw + j - 1));
        float32x4_t a4 = vaddq_f32(vld1q_f32(colCh + 4 * tw + j), vld1q_f32(colCh + 12 * tw + j - 1));
        float32x4_t a5 = vaddq_f32(vld1q_f32(colCh + 5 * tw + j), vld1q_f32(colCh + 13 * tw + j - 1));
        float32x4_t a6 = vaddq_f32(vld1q_f32(colCh + 6 * tw + j), vld1q_f32(colCh + 14 * tw + j - 1));
        float32x4_t a7 = vaddq_f32(vld1q_f32(colCh + 7 * tw + j), vld1q_f32(colCh + 15 * tw + j - 1));
        if (fuseBias) {
          a0 = vaddq_f32(a0, vBias);
          a1 = vaddq_f32(a1, vBias);
          a2 = vaddq_f32(a2, vBias);
          a3 = vaddq_f32(a3, vBias);
          a4 = vaddq_f32(a4, vBias);
          a5 = vaddq_f32(a5, vBias);
          a6 = vaddq_f32(a6, vBias);
          a7 = vaddq_f32(a7, vBias);
        }
        float32x4_t lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
        transpose4x4(a0, a1, a2, a3, lo0, lo1, lo2, lo3);
        transpose4x4(a4, a5, a6, a7, hi0, hi1, hi2, hi3);
        float* dst = outRow + (iw0 + j) * 8 - pW;
        vst1q_f32(dst + 0, lo0);
        vst1q_f32(dst + 4, hi0);
        vst1q_f32(dst + 8, lo1);
        vst1q_f32(dst + 12, hi1);
        vst1q_f32(dst + 16, lo2);
        vst1q_f32(dst + 20, hi2);
        vst1q_f32(dst + 24, lo3);
        vst1q_f32(dst + 28, hi3);
      }
    } else {
      for (; j + 4 <= jEnd; j += 4) {
        float32x4_t a0 = vaddq_f32(vld1q_f32(colCh + 0 * tw + j), vld1q_f32(colCh + 10 * tw + j - 1));
        float32x4_t a1 = vaddq_f32(vld1q_f32(colCh + 1 * tw + j), vld1q_f32(colCh + 11 * tw + j - 1));
        float32x4_t a2 = vaddq_f32(vld1q_f32(colCh + 2 * tw + j), vld1q_f32(colCh + 12 * tw + j - 1));
        float32x4_t a3 = vaddq_f32(vld1q_f32(colCh + 3 * tw + j), vld1q_f32(colCh + 13 * tw + j - 1));
        float32x4_t a4 = vaddq_f32(vld1q_f32(colCh + 4 * tw + j), vld1q_f32(colCh + 14 * tw + j - 1));
        float32x4_t a5 = vaddq_f32(vld1q_f32(colCh + 5 * tw + j), vld1q_f32(colCh + 15 * tw + j - 1));
        float32x4_t a6 = vaddq_f32(vld1q_f32(colCh + 6 * tw + j), vld1q_f32(colCh + 16 * tw + j - 1));
        float32x4_t a7 = vaddq_f32(vld1q_f32(colCh + 7 * tw + j), vld1q_f32(colCh + 17 * tw + j - 1));
        float32x4_t a8 = vaddq_f32(vld1q_f32(colCh + 8 * tw + j), vld1q_f32(colCh + 18 * tw + j - 1));
        float32x4_t a9 = vaddq_f32(vld1q_f32(colCh + 9 * tw + j), vld1q_f32(colCh + 19 * tw + j - 1));
        if (fuseBias) {
          a0 = vaddq_f32(a0, vBias);
          a1 = vaddq_f32(a1, vBias);
          a2 = vaddq_f32(a2, vBias);
          a3 = vaddq_f32(a3, vBias);
          a4 = vaddq_f32(a4, vBias);
          a5 = vaddq_f32(a5, vBias);
          a6 = vaddq_f32(a6, vBias);
          a7 = vaddq_f32(a7, vBias);
          a8 = vaddq_f32(a8, vBias);
          a9 = vaddq_f32(a9, vBias);
        }
        float32x4_t lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
        transpose4x4(a0, a1, a2, a3, lo0, lo1, lo2, lo3);
        transpose4x4(a4, a5, a6, a7, hi0, hi1, hi2, hi3);
        const float32x4_t p0 = vzip1q_f32(a8, a9);
        const float32x4_t p1 = vzip2q_f32(a8, a9);
        float* dst = outRow + (iw0 + j) * 10 - pW;
        vst1q_f32(dst + 0, lo0);
        vst1q_f32(dst + 4, hi0);
        vst1_f32(dst + 8, vget_low_f32(p0));
        vst1q_f32(dst + 10, lo1);
        vst1q_f32(dst + 14, hi1);
        vst1_f32(dst + 18, vget_high_f32(p0));
        vst1q_f32(dst + 20, lo2);
        vst1q_f32(dst + 24, hi2);
        vst1_f32(dst + 28, vget_low_f32(p1));
        vst1q_f32(dst + 30, lo3);
        vst1q_f32(dst + 34, hi3);
        vst1_f32(dst + 38, vget_high_f32(p1));
      }
    }
  }
#endif
  for (; j < jEnd; ++j) {
    float* dst = outRow + (iw0 + j) * sW - pW;
    if (fuseBias) {
      for (LongType r = 0; r < sW; ++r) {
        dst[r] = ((0.0f + colCh[r * tw + j]) + colCh[(r + sW) * tw + (j - 1)]) + bVal;
      }
    } else {
      for (LongType r = 0; r < sW; ++r) {
        dst[r] = (0.0f + colCh[r * tw + j]) + colCh[(r + sW) * tw + (j - 1)];
      }
    }
  }
}

static void applyInputLeakyReluSliceF32(const float* src, float* dst, LongType len, float alpha);

bool tryRunOneDnnFast1dDeconvF32(const WindowRegion& region, NDArray* x, NDArray* w, NDArray* bias, NDArray* z,
                                 NDArray* leakyZ = nullptr, float leakyAlpha = 0.01f) {
  if (!region.channelsFirst) return false;
  if (region.spatial != 1 && region.spatial != 2) return false;
  if (region.spatial == 2) {
    if (region.spatialInput[0] != 1 || region.spatialOutput[0] != 1 || region.kernel[0] != 1 ||
        region.strides[0] != 1 || region.padsBegin[0] != 0 || region.dilations[0] != 1) {
      return false;
    }
  }
  const int ax = region.spatial - 1;
  const LongType kW = region.kernel[ax];
  const LongType sW = region.strides[ax];
  const LongType pW = region.padsBegin[ax];
  const LongType dW = region.dilations[ax];
  const LongType iW = region.spatialInput[ax];
  const LongType oW = region.spatialOutput[ax];
  if (dW != 1 || sW <= 1 || kW < 1 || pW < 0 || iW < 1 || oW < 1) return false;
  if (region.weightLayout < 0 || region.weightLayout > 2) return false;
  if (x->dataType() != DataType::FLOAT32 || w->dataType() != DataType::FLOAT32 || z->dataType() != DataType::FLOAT32) {
    return false;
  }
  if (bias != nullptr && bias->dataType() != DataType::FLOAT32) return false;
  if (!oneDnnConvIsDenseC(x) || w == nullptr || w->hasPaddedBuffer() || !oneDnnConvIsDenseC(z)) return false;
  if (bias != nullptr && !oneDnnConvIsDenseC(bias)) return false;

  const LongType bS = x->sizeAt(0);
  const LongType iC = x->sizeAt(1);
  const LongType oC = z->sizeAt(1);
  if (bS < 1 || iC < 1 || oC < 1) return false;
  if (x->lengthOf() != bS * iC * iW || w->lengthOf() != iC * oC * kW || z->lengthOf() != bS * oC * oW) return false;
  if (bias != nullptr && bias->lengthOf() != oC) return false;
  if (leakyZ != nullptr) {
    if (leakyZ->dataType() != DataType::FLOAT32 || !oneDnnConvIsDenseC(leakyZ) ||
        leakyZ->lengthOf() != bS * oC * oW || leakyZ->buffer() == z->buffer() ||
        leakyZ->buffer() == x->buffer() || leakyZ->buffer() == w->buffer() ||
        (bias != nullptr && leakyZ->buffer() == bias->buffer())) {
      return false;
    }
  }

  // Resolve weight axis indices and strides (handles both dense wFormat 0/1/2 AND
  // permuted views such as ONNX ConvTranspose_weightsPerm = permute([iC,oC,1,kW], {2,3,1,0})).
  int axKw = 0, axOc = 0, axIc = 0;
  if (region.spatial == 2) {
    if (w->rankOf() != 4) return false;
    if (region.weightLayout == 0) {
      axKw = 1; axOc = 2; axIc = 3;
    } else if (region.weightLayout == 1) {
      axIc = 0; axOc = 1; axKw = 3;
    } else {
      axIc = 0; axKw = 2; axOc = 3;
    }
  } else {
    if (w->rankOf() != 3) return false;
    if (region.weightLayout == 0) {
      axKw = 0; axOc = 1; axIc = 2;
    } else if (region.weightLayout == 1) {
      axIc = 0; axOc = 1; axKw = 2;
    } else {
      axIc = 0; axKw = 1; axOc = 2;
    }
  }
  if (w->sizeAt(axKw) != kW || w->sizeAt(axOc) != oC || w->sizeAt(axIc) != iC) return false;
  const LongType sKw = w->strideAt(axKw);
  const LongType sOc = w->strideAt(axOc);
  const LongType sIc = w->strideAt(axIc);
  if (sKw < 0 || sOc < 0 || sIc < 0) return false;

  const float* inBase = static_cast<const float*>(x->bufferWithOffset(0));
  const float* wRaw = static_cast<const float*>(w->bufferWithOffset(0));
  const float* biasPtr = bias != nullptr ? static_cast<const float*>(bias->bufferWithOffset(0)) : nullptr;
  float* outBase = static_cast<float*>(z->bufferWithOffset(0));
  float* leakyOutBase = leakyZ != nullptr ? static_cast<float*>(leakyZ->bufferWithOffset(0)) : nullptr;
  const bool fuseBias = (biasPtr != nullptr);

  const LongType colRows = oC * kW;
  char transA = 'N';
  const float* wPtrA = nullptr;
  LongType lda = iC;
  std::vector<float> transientPackedW;
  const bool isContigIcOcKw = (kW == 1 || sKw == 1) && (oC == 1 || sOc == kW) && (iC == 1 || sIc == oC * kW);
  const bool isContigOcKwIc = (iC == 1 || sIc == 1) && (kW == 1 || sKw == iC) && (oC == 1 || sOc == kW * iC);
  if (isContigOcKwIc) {
    // Already contiguous [oC * kW, iC] row-major in memory: zero-copy transA='N'!
    transA = 'N';
    wPtrA = wRaw;
    lda = iC;
  } else if (isContigIcOcKw) {
    // Contiguous [iC, oC * kW] row-major (ONNX ConvTranspose): when weights are constant and large
    // enough that transA='T' lda = oC*kW (2048/4096/5120) causes 4K-aliasing and strided A-packing,
    // pre-transpose once into cached [oC * kW, iC] row-major (transA='N', lda=iC).
    const DataBuffer* wBuf = w->dataBuffer();
    const bool wIsConst =
        (wBuf != nullptr &&
         (wBuf->isConstant || sd::graph::isSealedFrozenConstantBuffer(wBuf, wBuf->contentGeneration())));
    const size_t wBytes = static_cast<size_t>(iC) * static_cast<size_t>(colRows) * sizeof(float);
    if (wIsConst && colRows >= 512 && iC >= 64 && wBytes <= 16ULL * 1024ULL * 1024ULL) {
      transA = 'N';
      lda = iC;
      wPtrA = oneDnnDeconv1dWeightCache().getOrPackStrided(wRaw, wBuf, iC, oC, kW, sIc, sOc, sKw);
    } else {
      transA = 'T';
      wPtrA = wRaw;
      lda = colRows;
    }
  } else {
    transA = 'N';
    lda = iC;
    const LongType maxOff = (iC - 1) * sIc + (oC - 1) * sOc + (kW - 1) * sKw;
    const LongType totalElems = iC * oC * kW;
    if (maxOff == totalElems - 1) {
      wPtrA = oneDnnDeconv1dWeightCache().getOrPackStrided(wRaw, w->dataBuffer(), iC, oC, kW, sIc, sOc, sKw);
    } else {
      transientPackedW.resize(static_cast<size_t>(totalElems));
      OneDnnDeconv1dPackedWeightCache::packWeightsStrided(wRaw, iC, oC, kW, sIc, sOc, sKw, transientPackedW);
      wPtrA = transientPackedW.data();
    }
  }

  const bool useWriteOnlyCol2im = (kW >= sW && (kW % sW) == 0);
  const LongType R = useWriteOnlyCol2im ? (kW / sW) : 0;

  const LongType inBatchStride = iC * iW;
  const LongType outBatchStride = oC * oW;

#if SD_FAST_CONV1D_HAS_ST_SGEMM
  // Single-barrier L2-tiled zero-futex spin-pool path for write-only upsampling deconv1d
  // (all HiFi-GAN & ISTFTNet upsamplers: kW == R * sW, e.g. k=20/s=10, k=12/s=6, k=16/s=8, k=8/s=4).
  // Eliminates the 4 MB DRAM colPtr round-trip, memset(outBatch, 0), second barrier, and
  // 32-thread futex tp wakeup by keeping each worker's colBuf L2-hot between sgemm and col2im.
  if (useWriteOnlyCol2im) {
    const LongType numQ = (oW + pW + sW - 1) / sW;
    if (numQ >= 1) {
      const int maxWide = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
      const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
      const int maxThreads = std::min(maxWide, envMax);
      const uint64_t deconvMacs =
          static_cast<uint64_t>(colRows) * static_cast<uint64_t>(iC) * static_cast<uint64_t>(iW);
      const size_t weightBytes =
          static_cast<size_t>(colRows) * static_cast<size_t>(iC) * sizeof(float);
      // Split along oC when weights exceed L2 (>256 KB) and oC >= 64 (e.g. Kokoro ups0 10.5 MB
      // & ups1 1.57 MB, Piper ups0/ups1) so every worker reads a disjoint slice of W once instead
      // of 12 cores redundantly re-reading the entire weight matrix. Split along q when weights
      // fit in L2 or oC < 64 (e.g. Piper piper-150016 oC=32 W=128 KB, Kokoro iSTFT oC=1).
      const bool splitByOc = (oC >= 64 && weightBytes > 256ULL * 1024ULL);
      const size_t llcBytesDeconv = sd::detail::cpuLastLevelCacheBytes();
      int nOcTiles = 1;
      int nQTiles = 1;
      if (deconvMacs >= 65536ULL) {
        if (splitByOc && llcBytesDeconv > 2ULL * 1024ULL * 1024ULL && maxThreads >= 4 && numQ >= 256) {
          // 2D (nOcTiles x nQTiles) tiling on large-LLC CPUs (e.g. Kokoro ups1 oC=128 numQ=1260,
          // Piper ups1 oC=128 numQ=1856 -> 2x8): cuts redundant B-packing 4x-8x vs 16x1 splitByOc
          // while widening SGEMM M = ocLen*kW for stronger B-panel amortization.
          const int maxOcTiles = std::min(maxThreads, static_cast<int>(std::max<LongType>(1, oC / 16)));
          int bestOc = 1;
          int bestQ = 1;
          int bestScore = -1;
          for (int oct = maxOcTiles; oct >= 2; --oct) {
            const int maxQtByThreads = maxThreads / oct;
            const int maxQtByWidth = static_cast<int>(numQ / 64);
            const int qt = std::min(maxQtByThreads, maxQtByWidth);
            if (qt < 1) continue;
            const int tot = oct * qt;
            const bool aligned8 = (oC % (static_cast<LongType>(oct) * 8) == 0);
            const int score = tot * 1024 + (aligned8 ? 256 : 0) + (maxOcTiles - oct);
            if (score > bestScore) {
              bestScore = score;
              bestOc = oct;
              bestQ = qt;
            }
          }
          if (bestScore >= 0) {
            nOcTiles = bestOc;
            nQTiles = bestQ;
          } else {
            nOcTiles = std::max(1, std::min(maxThreads, static_cast<int>(std::max<LongType>(1, oC / 4))));
          }
        } else if (splitByOc) {
          nOcTiles = std::max(1, std::min(maxThreads, static_cast<int>(std::max<LongType>(1, oC / 4))));
        } else {
          nQTiles = std::max(1, std::min(maxThreads, static_cast<int>(std::max<LongType>(1, numQ / 8))));
        }
      }
      const int nTasks = nOcTiles * nQTiles;
      const size_t kTargetDeconvL2Bytes =
          (nOcTiles > 1 && nQTiles > 1 && llcBytesDeconv >= 8ULL * 1024ULL * 1024ULL)
              ? (256ULL * 1024ULL)
              : std::min<size_t>(160ULL * 1024ULL,
                                 std::max<size_t>(32ULL * 1024ULL,
                                                  ((llcBytesDeconv * 3u) / 8u) / static_cast<size_t>(nTasks)));

      for (LongType b = 0; b < bS; ++b) {
        const float* inBatch = inBase + b * inBatchStride;
        float* outBatch = outBase + b * outBatchStride;
        float* leakyOutBatch = leakyOutBase != nullptr ? (leakyOutBase + b * outBatchStride) : nullptr;
        std::atomic<bool> failed{false};

        auto runSubRange = [&](LongType ocBegin, LongType ocEnd, LongType qBegin, LongType qEnd) {
          const LongType ocLen = ocEnd - ocBegin;
          const LongType qSpan = qEnd - qBegin;
          if (ocLen <= 0 || qSpan <= 0) return;
          const LongType subColRows = ocLen * kW;
          const size_t subColRowBytes = static_cast<size_t>(subColRows) * sizeof(float);
          const LongType rawTq =
              static_cast<LongType>(kTargetDeconvL2Bytes / std::max<size_t>(1u, subColRowBytes));
          const LongType tq = std::max<LongType>(16, std::min<LongType>(256, rawTq));
          const LongType nSub = (qSpan <= (tq * 5) / 4) ? 1 : ((qSpan + tq - 1) / tq);
          const LongType balTq = std::max<LongType>(1, (qSpan + nSub - 1) / nSub);

          static thread_local std::vector<float> s_colBuf;
          const size_t maxColElems = static_cast<size_t>(subColRows) * static_cast<size_t>(balTq + R);
          if (s_colBuf.size() < maxColElems) s_colBuf.resize(maxColElems);
          float* colBuf = s_colBuf.data();

          const float* wSlice =
              (transA == 'N') ? (wPtrA + (ocBegin * kW) * iC) : (wPtrA + (ocBegin * kW));

          for (LongType q0 = qBegin; q0 < qEnd; q0 += balTq) {
            const LongType tqCur = std::min<LongType>(balTq, qEnd - q0);
            const LongType iwStart = std::max<LongType>(0, q0 - (R - 1));
            const LongType iwEnd = std::min<LongType>(iW, q0 + tqCur);
            const LongType iwLen = iwEnd - iwStart;
            if (iwLen > 0) {
              if (!sd::detail::fastSingleThreadSgemmF32(transA, 'N', subColRows, iwLen, iC, 1.0f, wSlice, lda,
                                                        inBatch + iwStart, iW, 0.0f, colBuf, iwLen)) {
                failed.store(true, std::memory_order_relaxed);
                return;
              }
            }

            // Interior q subrange inside [q0, q0 + tqCur) where all R taps are in [0, iW)
            // and all sW outputs [q*sW - pW, q*sW + sW - pW) are in [0, oW).
            LongType qIntBegin = std::max<LongType>(q0, R - 1);
            if (pW > 0) {
              const LongType qPad = (pW + sW - 1) / sW;
              if (qPad > qIntBegin) qIntBegin = qPad;
            }
            LongType qIntEnd = std::min<LongType>(q0 + tqCur, iW);
            const LongType qOutLimit = (oW + pW) / sW;
            if (qOutLimit < qIntEnd) qIntEnd = qOutLimit;
            const bool hasInt = (qIntBegin < qIntEnd && iwLen > 0);

            auto writeBoundaryQ = [&](float* outRow, const float* colCh, float bVal, LongType qStart, LongType qStop) {
              for (LongType q = qStart; q < qStop; ++q) {
                for (LongType r = 0; r < sW; ++r) {
                  const LongType o = q * sW + r - pW;
                  if (o < 0 || o >= oW) continue;
                  float acc = 0.0f;
                  if (iwLen > 0) {
                    for (LongType t = 0; t < R; ++t) {
                      const LongType iw = q - t;
                      if (iw >= 0 && iw < iW) {
                        acc += colCh[(r + t * sW) * iwLen + (iw - iwStart)];
                      }
                    }
                  }
                  if (fuseBias) acc += bVal;
                  outRow[o] = acc;
                }
              }
            };

            const LongType oTileLo = std::max<LongType>(0, q0 * sW - pW);
            const LongType oTileHi = std::min<LongType>(oW, (q0 + tqCur) * sW - pW);
            for (LongType ocLocal = 0; ocLocal < ocLen; ++ocLocal) {
              const LongType oc = ocBegin + ocLocal;
              float* outRow = outBatch + oc * oW;
              const float* colCh = colBuf + ocLocal * kW * iwLen;
              const float bVal = fuseBias ? biasPtr[oc] : 0.0f;
              if (!hasInt) {
                writeBoundaryQ(outRow, colCh, bVal, q0, q0 + tqCur);
              } else {
                if (q0 < qIntBegin) writeBoundaryQ(outRow, colCh, bVal, q0, qIntBegin);
                const LongType jStart = qIntBegin - iwStart;
                const LongType jStop = qIntEnd - iwStart;
                if (R == 1) {
                  for (LongType j = jStart; j < jStop; ++j) {
                    float* dst = outRow + (iwStart + j) * sW - pW;
                    if (fuseBias) {
                      for (LongType r = 0; r < sW; ++r) dst[r] = (0.0f + colCh[r * iwLen + j]) + bVal;
                    } else {
                      for (LongType r = 0; r < sW; ++r) dst[r] = 0.0f + colCh[r * iwLen + j];
                    }
                  }
                } else if (R == 2) {
                  oneDnnDeconv1dWriteInteriorR2(outRow, colCh, iwLen, iwStart, sW, pW, jStart, jStop, fuseBias, bVal);
                } else if (R == 4) {
                  for (LongType j = jStart; j < jStop; ++j) {
                    float* dst = outRow + (iwStart + j) * sW - pW;
                    for (LongType r = 0; r < sW; ++r) {
                      float acc = (((0.0f + colCh[r * iwLen + j]) + colCh[(r + sW) * iwLen + (j - 1)]) +
                                   colCh[(r + 2 * sW) * iwLen + (j - 2)]) +
                                  colCh[(r + 3 * sW) * iwLen + (j - 3)];
                      if (fuseBias) acc += bVal;
                      dst[r] = acc;
                    }
                  }
                } else {
                  for (LongType j = jStart; j < jStop; ++j) {
                    float* dst = outRow + (iwStart + j) * sW - pW;
                    for (LongType r = 0; r < sW; ++r) {
                      float acc = 0.0f;
                      for (LongType t = 0; t < R; ++t) acc += colCh[(r + t * sW) * iwLen + (j - t)];
                      if (fuseBias) acc += bVal;
                      dst[r] = acc;
                    }
                  }
                }
                if (qIntEnd < q0 + tqCur) writeBoundaryQ(outRow, colCh, bVal, qIntEnd, q0 + tqCur);
              }
              if (leakyOutBatch != nullptr && oTileLo < oTileHi) {
                applyInputLeakyReluSliceF32(outRow + oTileLo, leakyOutBatch + oc * oW + oTileLo, oTileHi - oTileLo,
                                            leakyAlpha);
              }
            }
          }
        };

        bool ranPar = false;
        if (nTasks > 1) {
          struct DeconvCtx {
            decltype(runSubRange)* fn;
            LongType oC;
            LongType numQ;
            int nOcTiles;
            int nQTiles;
          } ctx{&runSubRange, oC, numQ, nOcTiles, nQTiles};
          auto taskFn = [](int tid, void* vctx) {
            auto* c = static_cast<DeconvCtx*>(vctx);
            const int ocTid = tid / c->nQTiles;
            const int qTid = tid % c->nQTiles;
            const LongType ocb = (static_cast<LongType>(ocTid) * c->oC) / c->nOcTiles;
            const LongType oce = (static_cast<LongType>(ocTid + 1) * c->oC) / c->nOcTiles;
            const LongType qb = (static_cast<LongType>(qTid) * c->numQ) / c->nQTiles;
            const LongType qe = (static_cast<LongType>(qTid + 1) * c->numQ) / c->nQTiles;
            if (ocb < oce && qb < qe) (*(c->fn))(ocb, oce, qb, qe);
          };
          ranPar = sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx);
        }
        if (!ranPar) runSubRange(0, oC, 0, numQ);
        if (failed.load(std::memory_order_relaxed)) {
          THROW_EXCEPTION("could not execute fast 1D deconv L2-tiled SGEMM");
        }
      }
      return true;
    }
  }
#endif

#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
  if (leakyZ != nullptr) return false;

  constexpr size_t kTargetColBytes = 4ULL * 1024ULL * 1024ULL;
  const size_t colRowBytes = static_cast<size_t>(colRows) * sizeof(float);
  const LongType maxTileW =
      std::max<LongType>(1, static_cast<LongType>(kTargetColBytes / std::max<size_t>(1, colRowBytes)));
  const LongType tileW = std::min<LongType>(iW, maxTileW);
  const size_t colTileBytes = static_cast<size_t>(colRows) * static_cast<size_t>(tileW) * sizeof(float);

  auto& scratch = oneDnnConvThreadScratch();
  std::vector<uint8_t> transientCol;
  float* colPtr = static_cast<float*>(scratch.src.acquire(colTileBytes, transientCol));

#if DNNL_CPU_RUNTIME == DNNL_RUNTIME_THREADPOOL
  dnnl::stream& stream = onednnUtils::threadStream();
  void* tp = nullptr;
  const bool hasTp =
      (dnnl_threadpool_interop_stream_get_threadpool(stream.get(), &tp) == dnnl_success && tp != nullptr);
#endif

  struct TileBounds {
    LongType iw0;
    LongType tw;
    LongType jIntBegin;
    LongType jIntEnd;
    LongType oIntBegin;
    LongType oIntEnd;
  };
  std::vector<TileBounds> tiles;
  std::vector<std::pair<LongType, LongType>> seams;
  tiles.reserve(static_cast<size_t>((iW + tileW - 1) / tileW));
  for (LongType iw0 = 0; iw0 < iW; iw0 += tileW) {
    const LongType tw = std::min<LongType>(tileW, iW - iw0);
    TileBounds tb{iw0, tw, 0, 0, 0, 0};
    if (useWriteOnlyCol2im) {
      LongType jMin = R - 1;
      if (pW > iw0 * sW) {
        const LongType jPad = (pW - iw0 * sW + sW - 1) / sW;
        if (jPad > jMin) jMin = jPad;
      }
      LongType jMax = (oW + pW) / sW - iw0;
      if (jMax > tw) jMax = tw;
      if (jMin < jMax) {
        tb.jIntBegin = jMin;
        tb.jIntEnd = jMax;
        tb.oIntBegin = (iw0 + jMin) * sW - pW;
        tb.oIntEnd = (iw0 + jMax) * sW - pW;
      }
    }
    tiles.push_back(tb);
  }
  if (useWriteOnlyCol2im) {
    LongType cur = 0;
    for (const auto& tb : tiles) {
      if (tb.oIntBegin < tb.oIntEnd) {
        if (cur < tb.oIntBegin) seams.emplace_back(cur, tb.oIntBegin);
        cur = tb.oIntEnd;
      }
    }
    if (cur < oW) seams.emplace_back(cur, oW);
  }

  for (LongType b = 0; b < bS; ++b) {
    const float* inBatch = inBase + b * inBatchStride;
    float* outBatch = outBase + b * outBatchStride;

    if (!useWriteOnlyCol2im) {
      std::memset(outBatch, 0, static_cast<size_t>(outBatchStride) * sizeof(float));
    } else if (!seams.empty()) {
      for (LongType oc = 0; oc < oC; ++oc) {
        float* outRow = outBatch + oc * oW;
        for (const auto& s : seams) {
          std::memset(outRow + s.first, 0, static_cast<size_t>(s.second - s.first) * sizeof(float));
        }
      }
    }

    for (const auto& tb : tiles) {
      const LongType iw0 = tb.iw0;
      const LongType tw = tb.tw;
      const float* bPtr = inBatch + iw0;

      dnnl_status_t gemmSt = dnnl_success;
#if DNNL_CPU_RUNTIME == DNNL_RUNTIME_THREADPOOL
      if (hasTp) {
        gemmSt = dnnl_threadpool_interop_sgemm(
            transA, 'N', static_cast<dnnl_dim_t>(colRows), static_cast<dnnl_dim_t>(tw), static_cast<dnnl_dim_t>(iC),
            1.0f, wPtrA, static_cast<dnnl_dim_t>(lda), bPtr, static_cast<dnnl_dim_t>(iW), 0.0f, colPtr, static_cast<dnnl_dim_t>(tw), tp);
      } else {
        gemmSt = dnnl_sgemm(transA, 'N', static_cast<dnnl_dim_t>(colRows), static_cast<dnnl_dim_t>(tw),
                            static_cast<dnnl_dim_t>(iC), 1.0f, wPtrA, static_cast<dnnl_dim_t>(lda), bPtr, static_cast<dnnl_dim_t>(iW), 0.0f,
                            colPtr, static_cast<dnnl_dim_t>(tw));
      }
#else
      gemmSt = dnnl_sgemm(transA, 'N', static_cast<dnnl_dim_t>(colRows), static_cast<dnnl_dim_t>(tw),
                          static_cast<dnnl_dim_t>(iC), 1.0f, wPtrA, static_cast<dnnl_dim_t>(lda), bPtr, static_cast<dnnl_dim_t>(iW), 0.0f,
                          colPtr, static_cast<dnnl_dim_t>(tw));
#endif
      if (gemmSt != dnnl_success) throw dnnl::error(gemmSt, "could not execute oneDNN 1D deconv SGEMM");

      const LongType totalWork = oC * kW * tw * 2;
      if (useWriteOnlyCol2im) {
        const bool hasInterior = (tb.jIntBegin < tb.jIntEnd);
        auto writeInteriorRange = [&](float* outRow, const float* colCh, float bVal, LongType jStart, LongType jStop) {
          if (R == 1) {
            for (LongType j = jStart; j < jStop; ++j) {
              float* dst = outRow + (iw0 + j) * sW - pW;
              if (fuseBias) {
                for (LongType r = 0; r < sW; ++r) dst[r] = (0.0f + colCh[r * tw + j]) + bVal;
              } else {
                for (LongType r = 0; r < sW; ++r) dst[r] = 0.0f + colCh[r * tw + j];
              }
            }
          } else if (R == 2) {
            oneDnnDeconv1dWriteInteriorR2(outRow, colCh, tw, iw0, sW, pW, jStart, jStop, fuseBias, bVal);
          } else if (R == 4) {
            for (LongType j = jStart; j < jStop; ++j) {
              float* dst = outRow + (iw0 + j) * sW - pW;
              for (LongType r = 0; r < sW; ++r) {
                float acc = (((0.0f + colCh[r * tw + j]) + colCh[(r + sW) * tw + (j - 1)]) +
                             colCh[(r + 2 * sW) * tw + (j - 2)]) +
                            colCh[(r + 3 * sW) * tw + (j - 3)];
                if (fuseBias) acc += bVal;
                dst[r] = acc;
              }
            }
          } else {
            for (LongType j = jStart; j < jStop; ++j) {
              float* dst = outRow + (iw0 + j) * sW - pW;
              for (LongType r = 0; r < sW; ++r) {
                float acc = 0.0f;
                for (LongType t = 0; t < R; ++t) acc += colCh[(r + t * sW) * tw + (j - t)];
                if (fuseBias) acc += bVal;
                dst[r] = acc;
              }
            }
          }
        };
        auto writeSeams = [&](float* outRow, const float* colCh) {
          for (LongType kw = 0; kw < kW; ++kw) {
            const float* colRow = colCh + kw * tw;
            const LongType baseO = kw - pW + iw0 * sW;
            LongType jStart = baseO >= 0 ? 0 : (-baseO + sW - 1) / sW;
            LongType jEnd = (oW - 1 - baseO) < 0 ? 0 : (oW - 1 - baseO) / sW + 1;
            if (jStart < 0) jStart = 0;
            if (jStart > tw) jStart = tw;
            if (jEnd < jStart) jEnd = jStart;
            if (jEnd > tw) jEnd = tw;
            if (!hasInterior) {
              for (LongType j = jStart; j < jEnd; ++j) outRow[baseO + j * sW] += colRow[j];
            } else {
              LongType jSkipBegin = (tb.oIntBegin <= baseO) ? 0 : (tb.oIntBegin - baseO + sW - 1) / sW;
              LongType jSkipEnd = (tb.oIntEnd <= baseO) ? 0 : (tb.oIntEnd - baseO + sW - 1) / sW;
              if (jSkipBegin < jStart) jSkipBegin = jStart;
              if (jSkipBegin > jEnd) jSkipBegin = jEnd;
              if (jSkipEnd < jSkipBegin) jSkipEnd = jSkipBegin;
              if (jSkipEnd > jEnd) jSkipEnd = jEnd;
              for (LongType j = jStart; j < jSkipBegin; ++j) outRow[baseO + j * sW] += colRow[j];
              for (LongType j = jSkipEnd; j < jEnd; ++j) outRow[baseO + j * sW] += colRow[j];
            }
          }
        };
        if (oC >= 8) {
          oneDnnDeconv1dParallel(oC, totalWork, [&](LongType ocStart, LongType ocEnd) {
            for (LongType oc = ocStart; oc < ocEnd; ++oc) {
              float* outRow = outBatch + oc * oW;
              const float* colCh = colPtr + oc * kW * tw;
              const float bVal = fuseBias ? biasPtr[oc] : 0.0f;
              if (hasInterior) writeInteriorRange(outRow, colCh, bVal, tb.jIntBegin, tb.jIntEnd);
              writeSeams(outRow, colCh);
            }
          });
        } else {
          const LongType jLen = hasInterior ? (tb.jIntEnd - tb.jIntBegin) : 0;
          for (LongType oc = 0; oc < oC; ++oc) {
            float* outRow = outBatch + oc * oW;
            const float* colCh = colPtr + oc * kW * tw;
            const float bVal = fuseBias ? biasPtr[oc] : 0.0f;
            if (hasInterior) {
              oneDnnDeconv1dParallel(jLen, jLen * kW * 2, [&](LongType offStart, LongType offEnd) {
                writeInteriorRange(outRow, colCh, bVal, tb.jIntBegin + offStart, tb.jIntBegin + offEnd);
              });
            }
            writeSeams(outRow, colCh);
          }
        }
      } else {
        oneDnnDeconv1dParallel(oC, totalWork, [&](LongType ocStart, LongType ocEnd) {
          for (LongType oc = ocStart; oc < ocEnd; ++oc) {
            float* outRow = outBatch + oc * oW;
            const float* colCh = colPtr + oc * kW * tw;
            for (LongType kw = 0; kw < kW; ++kw) {
              const float* colRow = colCh + kw * tw;
              const LongType baseO = kw - pW + iw0 * sW;
              LongType jStart = baseO >= 0 ? 0 : (-baseO + sW - 1) / sW;
              LongType jEnd = (oW - 1 - baseO) < 0 ? 0 : (oW - 1 - baseO) / sW + 1;
              if (jStart < 0) jStart = 0;
              if (jStart > tw) jStart = tw;
              if (jEnd < jStart) jEnd = jStart;
              if (jEnd > tw) jEnd = tw;
              for (LongType j = jStart; j < jEnd; ++j) outRow[baseO + j * sW] += colRow[j];
            }
          }
        });
      }
    }

    if (fuseBias) {
      if (useWriteOnlyCol2im) {
        if (!seams.empty()) {
          for (LongType oc = 0; oc < oC; ++oc) {
            float* outRow = outBatch + oc * oW;
            const float bVal = biasPtr[oc];
            for (const auto& s : seams) {
              for (LongType o = s.first; o < s.second; ++o) outRow[o] += bVal;
            }
          }
        }
      } else {
        oneDnnDeconv1dParallel(oC, outBatchStride, [&](LongType ocStart, LongType ocEnd) {
          for (LongType oc = ocStart; oc < ocEnd; ++oc) {
            float* outRow = outBatch + oc * oW;
            const float bVal = biasPtr[oc];
            PRAGMA_OMP_SIMD
            for (LongType o = 0; o < oW; ++o) outRow[o] += bVal;
          }
        });
      }
    }
  }
  return true;
#else
  (void)transientPackedW;
  return false;
#endif  // defined(HAVE_ONEDNN) && HAVE_ONEDNN
}

// Fast pointwise (kW == 1, sW == 1, dW == 1, pW == 0) 1D FLOAT32 NCW convolution via
// zero-copy weight views + direct dnnl_sgemm: eliminates per-T primitive_desc JIT builds
// on dynamic TTS lengths and ncw <-> nCw8c activation reorders with zero im2col copy.
// (kW > 1 stays on oneDNN's jit_avx2_conv which avoids the kW-fold im2col traffic.)
#if defined(__aarch64__)
constexpr LongType kConv1dMicroMR = 8;
constexpr LongType kConv1dDirect4MR = 4;
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
constexpr LongType kConv1dDirect4MR = 4;
#endif

// Thread-local length-independent packed weight cache for 1D stride-1 FP32 NCW
// convolution taps: packs arbitrary strided [oC, iC, kW] weights into [kW, oC, iC]
// contiguous [oC, iC] row-major tap matrices (or [kW, ceil(oC/MR), iC, MR] SIMD
// micro-panels for zero-pack Path 3 SGEMM) once per layer across all dynamic W.
class OneDnnConv1dTapWeightCache {
 public:
  static constexpr size_t kMaxBytes = 384ULL * 1024ULL * 1024ULL;
  static constexpr size_t kMaxEntries = 512;

  OneDnnConv1dTapWeightCache() {
    _purgeEpoch = sd::graph::weightCachePurgeEpoch();
    sd::graph::ThreadLocalWeightCacheHooks hooks;
    hooks.ctx = this;
    hooks.clearAll = &clearAllThunk;
    sd::graph::registerThreadLocalWeightCache(hooks);
  }

  struct Entry {
    const void* wPtr = nullptr;
    LongType iC = 0, oC = 0, kW = 0;
    LongType sOc = 0, sIc = 0, sKw = 0;
    size_t userBytes = 0;
    size_t microBytes = 0;
    uint64_t userHash = 0;
    uint64_t contentGen = 0;
    bool isConstant = false;
    float* packedData = nullptr;
    size_t packedElems = 0;
    float* microData = nullptr;
    size_t microElems = 0;
#if defined(__aarch64__)
    size_t direct4Bytes = 0;
    float* direct4Data = nullptr;
    size_t direct4Elems = 0;
#endif
  };

  void clear() {
    for (auto& e : _lru) {
      freeEntryBuffers(e);
    }
    _lru.clear();
    _byPtr.clear();
    _totalBytes = 0;
    _purgeEpoch = sd::graph::weightCachePurgeEpoch();
  }

  ~OneDnnConv1dTapWeightCache() {
    sd::graph::unregisterThreadLocalWeightCache(this);
    clear();
  }

  // Parallel L1-tiled tap transpose: eliminates single-threaded zero-init memset and
  // avoids kW-way power-of-2 L1d cache-set conflict thrashing on large [oC, iC, kW] weights
  // (e.g. Kokoro resblocks.2 / noise_res.0 oC=256, iC=256, kW=11: tapSize=256 KB).
  static void packTapsInto(const float* src, LongType iC, LongType oC, LongType kW, LongType sOc, LongType sIc,
                           LongType sKw, float* out) {
    const size_t tapSize = static_cast<size_t>(oC) * static_cast<size_t>(iC);
    const size_t total = static_cast<size_t>(kW) * tapSize;
    auto runOcRange = [&](LongType ocBegin, LongType ocEnd) {
      if (kW <= 16) {
        constexpr LongType kIcStrip = 64;
        float tile[16][kIcStrip];
        for (LongType oc = ocBegin; oc < ocEnd; ++oc) {
          const float* ocBase = src + oc * sOc;
          const size_t ocRowOff = static_cast<size_t>(oc) * static_cast<size_t>(iC);
          for (LongType ic0 = 0; ic0 < iC; ic0 += kIcStrip) {
            const LongType icLen = std::min<LongType>(kIcStrip, iC - ic0);
            if (sKw == 1) {
              for (LongType j = 0; j < icLen; ++j) {
                const float* icBase = ocBase + (ic0 + j) * sIc;
                for (LongType k = 0; k < kW; ++k) {
                  tile[k][j] = icBase[k];
                }
              }
            } else {
              for (LongType j = 0; j < icLen; ++j) {
                const float* icBase = ocBase + (ic0 + j) * sIc;
                for (LongType k = 0; k < kW; ++k) {
                  tile[k][j] = icBase[k * sKw];
                }
              }
            }
            const size_t copyBytes = static_cast<size_t>(icLen) * sizeof(float);
            const size_t rowColOff = ocRowOff + static_cast<size_t>(ic0);
            for (LongType k = 0; k < kW; ++k) {
              std::memcpy(out + static_cast<size_t>(k) * tapSize + rowColOff, tile[k], copyBytes);
            }
          }
        }
      } else {
        for (LongType k = 0; k < kW; ++k) {
          float* tapOut = out + static_cast<size_t>(k) * tapSize;
          const LongType kOff = k * sKw;
          for (LongType oc = ocBegin; oc < ocEnd; ++oc) {
            const float* ocBase = src + oc * sOc + kOff;
            float* dstRow = tapOut + static_cast<size_t>(oc) * static_cast<size_t>(iC);
            for (LongType ic = 0; ic < iC; ++ic) {
              dstRow[ic] = ocBase[ic * sIc];
            }
          }
        }
      }
    };

    if (total >= 32768u && oC >= 16) {
      const int maxWide = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
      const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
      const int maxT = std::min(maxWide, envMax);
      const int nTasks = static_cast<int>(std::min<LongType>(
          maxT, std::min<LongType>(oC / 8, static_cast<LongType>(total / 16384u))));
      if (nTasks >= 2) {
        struct PackCtx {
          decltype(runOcRange)* fn;
          LongType oC;
          int nTasks;
        } ctx{&runOcRange, oC, nTasks};
        auto taskFn = [](int tid, void* vctx) {
          auto* c = static_cast<PackCtx*>(vctx);
          const LongType b = (static_cast<LongType>(tid) * c->oC) / c->nTasks;
          const LongType e = (static_cast<LongType>(tid + 1) * c->oC) / c->nTasks;
          if (b < e) (*(c->fn))(b, e);
        };
        if (sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx)) return;
      }
    }
    runOcRange(0, oC);
  }

  static void packTaps(const float* src, LongType iC, LongType oC, LongType kW, LongType sOc, LongType sIc,
                       LongType sKw, std::vector<float>& dst) {
    const size_t total = static_cast<size_t>(kW) * static_cast<size_t>(oC) * static_cast<size_t>(iC);
    dst.resize(total);
    packTapsInto(src, iC, oC, kW, sOc, sIc, sKw, dst.data());
  }

  static float* allocAndPackTaps(const float* src, LongType iC, LongType oC, LongType kW, LongType sOc, LongType sIc,
                                 LongType sKw, size_t& outElems) {
    outElems = static_cast<size_t>(kW) * static_cast<size_t>(oC) * static_cast<size_t>(iC);
    float* buf = new float[outElems];
    packTapsInto(src, iC, oC, kW, sOc, sIc, sKw, buf);
    return buf;
  }

#if defined(__aarch64__)
  static size_t packedMicroElems(LongType iC, LongType oC, LongType kW) {
    const LongType nPanels = (oC + kConv1dMicroMR - 1) / kConv1dMicroMR;
    return static_cast<size_t>(kW) * static_cast<size_t>(nPanels) * static_cast<size_t>(iC) *
           static_cast<size_t>(kConv1dMicroMR);
  }

  static void packTapsMicroInto(const float* src, LongType iC, LongType oC, LongType kW, LongType sOc, LongType sIc,
                                LongType sKw, float* out) {
    const LongType nPanels = (oC + kConv1dMicroMR - 1) / kConv1dMicroMR;
    const size_t panelElems = static_cast<size_t>(iC) * static_cast<size_t>(kConv1dMicroMR);
    const size_t tapElems = static_cast<size_t>(nPanels) * panelElems;
    const size_t total = static_cast<size_t>(kW) * tapElems;
    auto runPanelRange = [&](LongType pBegin, LongType pEnd) {
      for (LongType k = 0; k < kW; ++k) {
        float* tapOut = out + static_cast<size_t>(k) * tapElems;
        const LongType kOff = k * sKw;
        for (LongType p = pBegin; p < pEnd; ++p) {
          const LongType ocBase = p * kConv1dMicroMR;
          const LongType mr = std::min<LongType>(kConv1dMicroMR, oC - ocBase);
          float* pOut = tapOut + static_cast<size_t>(p) * panelElems;
          for (LongType ic = 0; ic < iC; ++ic) {
            float* kOut = pOut + static_cast<size_t>(ic) * kConv1dMicroMR;
            const LongType icOff = ic * sIc + kOff;
            for (LongType r = 0; r < mr; ++r) {
              kOut[r] = src[(ocBase + r) * sOc + icOff];
            }
            for (LongType r = mr; r < kConv1dMicroMR; ++r) {
              kOut[r] = 0.0f;
            }
          }
        }
      }
    };
    if (total >= 32768u && nPanels >= 4) {
      const int maxWide = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
      const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
      const int maxT = std::min(maxWide, envMax);
      const int nTasks = static_cast<int>(std::min<LongType>(maxT, nPanels / 2));
      if (nTasks >= 2) {
        struct PackMicroCtx {
          decltype(runPanelRange)* fn;
          LongType nPanels;
          int nTasks;
        } ctx{&runPanelRange, nPanels, nTasks};
        auto taskFn = [](int tid, void* vctx) {
          auto* c = static_cast<PackMicroCtx*>(vctx);
          const LongType b = (static_cast<LongType>(tid) * c->nPanels) / c->nTasks;
          const LongType e = (static_cast<LongType>(tid + 1) * c->nPanels) / c->nTasks;
          if (b < e) (*(c->fn))(b, e);
        };
        if (sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx)) return;
      }
    }
    runPanelRange(0, nPanels);
  }
#endif
#if defined(__aarch64__) || ((defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64)))
  static size_t packedDirect4Elems(LongType iC, LongType oC, LongType kW) {
    const LongType nPanels = (oC + kConv1dDirect4MR - 1) / kConv1dDirect4MR;
    return static_cast<size_t>(nPanels) * static_cast<size_t>(iC) * static_cast<size_t>(kW) *
           static_cast<size_t>(kConv1dDirect4MR);
  }

#if defined(__aarch64__)
  static void packDirect4RowsNeon_(const float* __restrict r0, const float* __restrict r1,
                                   const float* __restrict r2, const float* __restrict r3, LongType K,
                                   float* __restrict out) {
    LongType k = 0;
    for (; k + 4 <= K; k += 4) {
      float32x4x4_t v;
      v.val[0] = vld1q_f32(r0 + k);
      v.val[1] = vld1q_f32(r1 + k);
      v.val[2] = vld1q_f32(r2 + k);
      v.val[3] = vld1q_f32(r3 + k);
      vst4q_f32(out + k * 4, v);
    }
    for (; k < K; ++k) {
      out[k * 4 + 0] = r0[k];
      out[k * 4 + 1] = r1[k];
      out[k * 4 + 2] = r2[k];
      out[k * 4 + 3] = r3[k];
    }
  }
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static __attribute__((target("avx2,fma"))) void packDirect4RowsAvx2_(
      const float* __restrict r0, const float* __restrict r1, const float* __restrict r2,
      const float* __restrict r3, LongType K, float* __restrict out) {
    LongType k = 0;
    for (; k + 8 <= K; k += 8) {
      const __m256 a0 = _mm256_loadu_ps(r0 + k);
      const __m256 a1 = _mm256_loadu_ps(r1 + k);
      const __m256 a2 = _mm256_loadu_ps(r2 + k);
      const __m256 a3 = _mm256_loadu_ps(r3 + k);
      const __m256 t0 = _mm256_unpacklo_ps(a0, a1);
      const __m256 t1 = _mm256_unpackhi_ps(a0, a1);
      const __m256 t2 = _mm256_unpacklo_ps(a2, a3);
      const __m256 t3 = _mm256_unpackhi_ps(a2, a3);
      const __m256 q0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 q1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 q2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 q3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
      _mm256_storeu_ps(out + k * 4 + 0, _mm256_permute2f128_ps(q0, q1, 0x20));
      _mm256_storeu_ps(out + k * 4 + 8, _mm256_permute2f128_ps(q2, q3, 0x20));
      _mm256_storeu_ps(out + k * 4 + 16, _mm256_permute2f128_ps(q0, q1, 0x31));
      _mm256_storeu_ps(out + k * 4 + 24, _mm256_permute2f128_ps(q2, q3, 0x31));
    }
    for (; k < K; ++k) {
      out[k * 4 + 0] = r0[k];
      out[k * 4 + 1] = r1[k];
      out[k * 4 + 2] = r2[k];
      out[k * 4 + 3] = r3[k];
    }
  }
#endif

  // Pack [oC, iC, kW] weights into [panel = ceil(oC/4)][iC][kW][4] for zero-B-pack direct conv1d (AVX2+FMA 4x24 & NEON 4x16).
  // Uses caller-owned uninitialized buffer so all spin-pool workers first-touch their pages in parallel (zero 1T memset).
  static void packTapsDirect4Into(const float* src, LongType iC, LongType oC, LongType kW, LongType sOc, LongType sIc,
                                  LongType sKw, float* out) {
    const LongType nPanels = (oC + kConv1dDirect4MR - 1) / kConv1dDirect4MR;
    const size_t panelElems = static_cast<size_t>(iC) * static_cast<size_t>(kW) * static_cast<size_t>(kConv1dDirect4MR);
    const size_t total = static_cast<size_t>(nPanels) * panelElems;
    const bool contigRows = (kW == 1 || sKw == 1) && (iC == 1 || sIc == kW);
    const LongType flatK = iC * kW;
#if !defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    const bool hasAvx2 = oneDnnConvCpuHasAvx2Fma();
#endif
    auto runPanelRange = [&](LongType pBegin, LongType pEnd) {
      for (LongType p = pBegin; p < pEnd; ++p) {
        const LongType ocBase = p * kConv1dDirect4MR;
        const LongType mr = std::min<LongType>(kConv1dDirect4MR, oC - ocBase);
        float* pOut = out + static_cast<size_t>(p) * panelElems;
        if (mr == 4 && contigRows) {
          const float* r0 = src + (ocBase + 0) * sOc;
          const float* r1 = src + (ocBase + 1) * sOc;
          const float* r2 = src + (ocBase + 2) * sOc;
          const float* r3 = src + (ocBase + 3) * sOc;
#if defined(__aarch64__)
          packDirect4RowsNeon_(r0, r1, r2, r3, flatK, pOut);
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
          if (hasAvx2) {
            packDirect4RowsAvx2_(r0, r1, r2, r3, flatK, pOut);
          } else {
            for (LongType k = 0; k < flatK; ++k) {
              pOut[0] = r0[k];
              pOut[1] = r1[k];
              pOut[2] = r2[k];
              pOut[3] = r3[k];
              pOut += 4;
            }
          }
#else
          for (LongType k = 0; k < flatK; ++k) {
            pOut[0] = r0[k];
            pOut[1] = r1[k];
            pOut[2] = r2[k];
            pOut[3] = r3[k];
            pOut += 4;
          }
#endif
        } else if (mr == 4 && (kW == 1 || sKw == 1)) {
          const float* r0 = src + (ocBase + 0) * sOc;
          const float* r1 = src + (ocBase + 1) * sOc;
          const float* r2 = src + (ocBase + 2) * sOc;
          const float* r3 = src + (ocBase + 3) * sOc;
          for (LongType ic = 0; ic < iC; ++ic) {
            const LongType icOff = ic * sIc;
            const float* s0 = r0 + icOff;
            const float* s1 = r1 + icOff;
            const float* s2 = r2 + icOff;
            const float* s3 = r3 + icOff;
            for (LongType k = 0; k < kW; ++k) {
              pOut[0] = s0[k];
              pOut[1] = s1[k];
              pOut[2] = s2[k];
              pOut[3] = s3[k];
              pOut += 4;
            }
          }
        } else {
          for (LongType ic = 0; ic < iC; ++ic) {
            const LongType icOff = ic * sIc;
            for (LongType k = 0; k < kW; ++k) {
              const LongType off = icOff + k * sKw;
              for (LongType r = 0; r < mr; ++r) {
                pOut[r] = src[(ocBase + r) * sOc + off];
              }
              for (LongType r = mr; r < kConv1dDirect4MR; ++r) {
                pOut[r] = 0.0f;
              }
              pOut += 4;
            }
          }
        }
      }
    };
    if (total >= 32768u && nPanels >= 4) {
      const int maxWide = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
      const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
      const int maxT = std::min(maxWide, envMax);
      const int nTasks = static_cast<int>(std::min<LongType>(maxT, nPanels / 2));
      if (nTasks >= 2) {
        struct PackDirect4Ctx {
          decltype(runPanelRange)* fn;
          LongType nPanels;
          int nTasks;
        } ctx{&runPanelRange, nPanels, nTasks};
        auto taskFn = [](int tid, void* vctx) {
          auto* c = static_cast<PackDirect4Ctx*>(vctx);
          const LongType b = (static_cast<LongType>(tid) * c->nPanels) / c->nTasks;
          const LongType e = (static_cast<LongType>(tid + 1) * c->nPanels) / c->nTasks;
          if (b < e) (*(c->fn))(b, e);
        };
        if (sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx)) return;
      }
    }
    runPanelRange(0, nPanels);
  }
#endif

  const float* getOrPack(const float* wPtr, const DataBuffer* wBuf, LongType iC, LongType oC, LongType kW,
                         LongType sOc, LongType sIc, LongType sKw) {
    checkPurgeEpoch();
    const size_t userBytes =
        static_cast<size_t>(kW) * static_cast<size_t>(oC) * static_cast<size_t>(iC) * sizeof(float);
    bool isSealedFrozen = false;
    const bool isConst =
        (wBuf != nullptr &&
         (wBuf->isConstant ||
          (isSealedFrozen = sd::graph::isSealedFrozenConstantBuffer(wBuf, wBuf->contentGeneration()))));
    const uint64_t contentGen = (wBuf != nullptr) ? wBuf->contentGeneration() : 0ULL;
    auto mapIt = _byPtr.find(wPtr);
    if (mapIt != _byPtr.end()) {
      for (auto it : mapIt->second) {
        if (it->iC == iC && it->oC == oC && it->kW == kW && it->sOc == sOc && it->sIc == sIc && it->sKw == sKw) {
          if (it != _lru.begin()) _lru.splice(_lru.begin(), _lru, it);
          if (isConst && (it->isConstant || isSealedFrozen) && it->contentGen == contentGen &&
              it->userBytes == userBytes && it->packedData != nullptr) {
            it->isConstant = true;
            return it->packedData;
          }
          const uint64_t userHash = oneDnnConvFastHash64(wPtr, userBytes);
          if (it->packedData == nullptr || it->userBytes != userBytes || it->userHash != userHash) {
            const size_t oldSz = it->packedElems * sizeof(float);
            const size_t needElems =
                static_cast<size_t>(kW) * static_cast<size_t>(oC) * static_cast<size_t>(iC);
            if (it->packedData == nullptr || it->packedElems != needElems) {
              delete[] it->packedData;
              it->packedData = new float[needElems];
              it->packedElems = needElems;
            }
            packTapsInto(wPtr, iC, oC, kW, sOc, sIc, sKw, it->packedData);
            const size_t newSz = it->packedElems * sizeof(float);
            _totalBytes = _totalBytes - oldSz + newSz;
            if (it->userBytes != userBytes || it->userHash != userHash) {
              _totalBytes -= it->microBytes;
              delete[] it->microData;
              it->microData = nullptr;
              it->microElems = 0;
              it->microBytes = 0;
#if defined(__aarch64__)
              _totalBytes -= it->direct4Bytes;
              delete[] it->direct4Data;
              it->direct4Data = nullptr;
              it->direct4Elems = 0;
              it->direct4Bytes = 0;
#endif
            }
            it->userBytes = userBytes;
            it->userHash = userHash;
          }
          it->isConstant = isConst;
          it->contentGen = contentGen;
          return it->packedData;
        }
      }
    }
    const uint64_t userHash = isConst ? 0ULL : oneDnnConvFastHash64(wPtr, userBytes);
    size_t packedElems = 0;
    float* packedData = allocAndPackTaps(wPtr, iC, oC, kW, sOc, sIc, sKw, packedElems);
    while (!_lru.empty() && (_totalBytes + userBytes > kMaxBytes || _lru.size() >= kMaxEntries)) {
      evictBack();
    }
#if defined(__aarch64__)
    _lru.push_front(Entry{wPtr, iC, oC, kW, sOc, sIc, sKw, userBytes, 0u, userHash, contentGen, isConst,
                          packedData, packedElems, nullptr, 0u, 0u, nullptr, 0u});
#else
    _lru.push_front(Entry{wPtr, iC, oC, kW, sOc, sIc, sKw, userBytes, 0u, userHash, contentGen, isConst,
                          packedData, packedElems, nullptr, 0u});
#endif
    _byPtr[wPtr].push_back(_lru.begin());
    _totalBytes += userBytes;
    return _lru.front().packedData;
  }

#if defined(__aarch64__)
  const float* getOrPackMicro(const float* wPtr, const DataBuffer* wBuf, LongType iC, LongType oC, LongType kW,
                              LongType sOc, LongType sIc, LongType sKw) {
    checkPurgeEpoch();
    const size_t userBytes =
        static_cast<size_t>(kW) * static_cast<size_t>(oC) * static_cast<size_t>(iC) * sizeof(float);
    bool isSealedFrozen = false;
    const bool isConst =
        (wBuf != nullptr &&
         (wBuf->isConstant ||
          (isSealedFrozen = sd::graph::isSealedFrozenConstantBuffer(wBuf, wBuf->contentGeneration()))));
    const uint64_t contentGen = (wBuf != nullptr) ? wBuf->contentGeneration() : 0ULL;
    auto mapIt = _byPtr.find(wPtr);
    if (mapIt != _byPtr.end()) {
      for (auto it : mapIt->second) {
        if (it->iC == iC && it->oC == oC && it->kW == kW && it->sOc == sOc && it->sIc == sIc && it->sKw == sKw) {
          if (it != _lru.begin()) _lru.splice(_lru.begin(), _lru, it);
          if (isConst && (it->isConstant || isSealedFrozen) && it->contentGen == contentGen &&
              it->userBytes == userBytes && it->microData != nullptr) {
            it->isConstant = true;
            return it->microData;
          }
          const uint64_t userHash = isConst ? it->userHash : oneDnnConvFastHash64(wPtr, userBytes);
          const bool hashChanged = (!isConst && (it->userBytes != userBytes || it->userHash != userHash));
          if (it->microData == nullptr || hashChanged) {
            if (hashChanged && it->packedData != nullptr) {
              _totalBytes -= it->packedElems * sizeof(float);
              delete[] it->packedData;
              it->packedData = nullptr;
              it->packedElems = 0;
            }
            if (hashChanged && it->direct4Data != nullptr) {
              _totalBytes -= it->direct4Bytes;
              delete[] it->direct4Data;
              it->direct4Data = nullptr;
              it->direct4Elems = 0;
              it->direct4Bytes = 0;
            }
            _totalBytes -= it->microBytes;
            const size_t needElems = packedMicroElems(iC, oC, kW);
            if (it->microData == nullptr || it->microElems != needElems) {
              delete[] it->microData;
              it->microData = new float[needElems];
              it->microElems = needElems;
            }
            packTapsMicroInto(wPtr, iC, oC, kW, sOc, sIc, sKw, it->microData);
            it->microBytes = needElems * sizeof(float);
            _totalBytes += it->microBytes;
            it->userBytes = userBytes;
            if (!isConst) it->userHash = userHash;
          }
          it->isConstant = isConst;
          it->contentGen = contentGen;
          return it->microData;
        }
      }
    }
    const uint64_t userHash = isConst ? 0ULL : oneDnnConvFastHash64(wPtr, userBytes);
    const size_t needElems = packedMicroElems(iC, oC, kW);
    float* microData = new float[needElems];
    packTapsMicroInto(wPtr, iC, oC, kW, sOc, sIc, sKw, microData);
    const size_t microBytes = needElems * sizeof(float);
    while (!_lru.empty() && (_totalBytes + microBytes > kMaxBytes || _lru.size() >= kMaxEntries)) {
      evictBack();
    }
    _lru.push_front(Entry{wPtr, iC, oC, kW, sOc, sIc, sKw, userBytes, microBytes, userHash, contentGen, isConst,
                          nullptr, 0u, microData, needElems, 0u, nullptr, 0u});
    _byPtr[wPtr].push_back(_lru.begin());
    _totalBytes += microBytes;
    return _lru.front().microData;
  }
#endif
#if defined(__aarch64__) || ((defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64)))
  const float* getOrPackDirect4(const float* wPtr, const DataBuffer* wBuf, LongType iC, LongType oC, LongType kW,
                                LongType sOc, LongType sIc, LongType sKw) {
    checkPurgeEpoch();
    const size_t userBytes =
        static_cast<size_t>(kW) * static_cast<size_t>(oC) * static_cast<size_t>(iC) * sizeof(float);
    bool isSealedFrozen = false;
    const bool isConst =
        (wBuf != nullptr &&
         (wBuf->isConstant ||
          (isSealedFrozen = sd::graph::isSealedFrozenConstantBuffer(wBuf, wBuf->contentGeneration()))));
    const uint64_t contentGen = (wBuf != nullptr) ? wBuf->contentGeneration() : 0ULL;
    auto mapIt = _byPtr.find(wPtr);
    if (mapIt != _byPtr.end()) {
      for (auto it : mapIt->second) {
        if (it->iC == iC && it->oC == oC && it->kW == kW && it->sOc == sOc && it->sIc == sIc && it->sKw == sKw) {
          if (it != _lru.begin()) _lru.splice(_lru.begin(), _lru, it);
#if defined(__aarch64__)
          float*& dataRef = it->direct4Data;
          size_t& elemsRef = it->direct4Elems;
          size_t& bytesRef = it->direct4Bytes;
#else
          float*& dataRef = it->microData;
          size_t& elemsRef = it->microElems;
          size_t& bytesRef = it->microBytes;
#endif
          if (isConst && (it->isConstant || isSealedFrozen) && it->contentGen == contentGen &&
              it->userBytes == userBytes && dataRef != nullptr) {
            it->isConstant = true;
            return dataRef;
          }
          const uint64_t userHash = isConst ? it->userHash : oneDnnConvFastHash64(wPtr, userBytes);
          const bool hashChanged = (!isConst && (it->userBytes != userBytes || it->userHash != userHash));
          if (dataRef == nullptr || hashChanged) {
            if (hashChanged && it->packedData != nullptr) {
              _totalBytes -= it->packedElems * sizeof(float);
              delete[] it->packedData;
              it->packedData = nullptr;
              it->packedElems = 0;
            }
#if defined(__aarch64__)
            if (hashChanged && it->microData != nullptr) {
              _totalBytes -= it->microBytes;
              delete[] it->microData;
              it->microData = nullptr;
              it->microElems = 0;
              it->microBytes = 0;
            }
#endif
            _totalBytes -= bytesRef;
            const size_t needElems = packedDirect4Elems(iC, oC, kW);
            if (dataRef == nullptr || elemsRef != needElems) {
              delete[] dataRef;
              dataRef = new float[needElems];
              elemsRef = needElems;
            }
            packTapsDirect4Into(wPtr, iC, oC, kW, sOc, sIc, sKw, dataRef);
            bytesRef = needElems * sizeof(float);
            _totalBytes += bytesRef;
            it->userBytes = userBytes;
            if (!isConst) it->userHash = userHash;
          }
          it->isConstant = isConst;
          it->contentGen = contentGen;
          return dataRef;
        }
      }
    }
    const uint64_t userHash = isConst ? 0ULL : oneDnnConvFastHash64(wPtr, userBytes);
    const size_t needElems = packedDirect4Elems(iC, oC, kW);
    float* packed = new float[needElems];
    packTapsDirect4Into(wPtr, iC, oC, kW, sOc, sIc, sKw, packed);
    const size_t packedBytes = needElems * sizeof(float);
    while (!_lru.empty() && (_totalBytes + packedBytes > kMaxBytes || _lru.size() >= kMaxEntries)) {
      evictBack();
    }
#if defined(__aarch64__)
    _lru.push_front(Entry{wPtr, iC, oC, kW, sOc, sIc, sKw, userBytes, 0u, userHash, contentGen, isConst,
                          nullptr, 0u, nullptr, 0u, packedBytes, packed, needElems});
    _byPtr[wPtr].push_back(_lru.begin());
    _totalBytes += packedBytes;
    return _lru.front().direct4Data;
#else
    _lru.push_front(Entry{wPtr, iC, oC, kW, sOc, sIc, sKw, userBytes, packedBytes, userHash, contentGen, isConst,
                          nullptr, 0u, packed, needElems});
    _byPtr[wPtr].push_back(_lru.begin());
    _totalBytes += packedBytes;
    return _lru.front().microData;
#endif
  }
#endif

 private:
  static void clearAllThunk(void* ctx) {
    static_cast<OneDnnConv1dTapWeightCache*>(ctx)->clear();
  }

  void checkPurgeEpoch() {
    const uint64_t curEpoch = sd::graph::weightCachePurgeEpoch();
    if (_purgeEpoch != curEpoch) {
      clear();
      _purgeEpoch = curEpoch;
    }
  }

  static size_t entryOwnedBytes(const Entry& e) {
#if defined(__aarch64__)
    return e.packedElems * sizeof(float) + e.microBytes + e.direct4Bytes;
#else
    return e.packedElems * sizeof(float) + e.microBytes;
#endif
  }

  static void freeEntryBuffers(Entry& e) {
    delete[] e.packedData;
    e.packedData = nullptr;
    e.packedElems = 0;
    delete[] e.microData;
    e.microData = nullptr;
    e.microElems = 0;
    e.microBytes = 0;
#if defined(__aarch64__)
    delete[] e.direct4Data;
    e.direct4Data = nullptr;
    e.direct4Elems = 0;
    e.direct4Bytes = 0;
#endif
  }

  void evictBack() {
    auto lastIt = std::prev(_lru.end());
    const size_t eb = entryOwnedBytes(*lastIt);
    _totalBytes = (_totalBytes >= eb) ? (_totalBytes - eb) : 0;
    freeEntryBuffers(*lastIt);
    auto mapIt = _byPtr.find(lastIt->wPtr);
    if (mapIt != _byPtr.end()) {
      auto& vec = mapIt->second;
      for (size_t i = 0; i < vec.size(); ++i) {
        if (vec[i] == lastIt) {
          vec[i] = vec.back();
          vec.pop_back();
          break;
        }
      }
      if (vec.empty()) _byPtr.erase(mapIt);
    }
    _lru.erase(lastIt);
  }

  std::list<Entry> _lru;
  std::unordered_map<const void*, std::vector<std::list<Entry>::iterator>> _byPtr;
  size_t _totalBytes = 0;
  uint64_t _purgeEpoch = 0;
};

OneDnnConv1dTapWeightCache& oneDnnConv1dTapWeightCache() {
  static thread_local OneDnnConv1dTapWeightCache cache;
  return cache;
}

#if defined(__aarch64__)
static void conv1dPackedASgemmNeon_(LongType M, LongType N, LongType K, const float* __restrict packedTapA,
                                    LongType panelStart, LongType panelCount, const float* __restrict B, LongType ldb,
                                    float beta, float* __restrict C, LongType ldc) {
  constexpr LongType kKC = 256;
  alignas(64) float bStrip[kKC * 12];
  const size_t panelStride = static_cast<size_t>(K) * 8u;
  for (LongType pc = 0; pc < K; pc += kKC) {
    const LongType kc = std::min<LongType>(kKC, K - pc);
    const float curBeta = (pc == 0) ? beta : 1.0f;
    for (LongType j = 0; j < N; j += 12) {
      const LongType nr = std::min<LongType>(12, N - j);
      sd::detail::arm64_sgemm::packBMicro12(B + pc * ldb + j, ldb, kc, nr, /*transB=*/false, bStrip);
      for (LongType p = 0; p < panelCount; ++p) {
        const LongType row0 = p * 8;
        const LongType mr = std::min<LongType>(8, M - row0);
        const float* ap =
            packedTapA + static_cast<size_t>(panelStart + p) * panelStride + static_cast<size_t>(pc) * 8u;
        sd::detail::arm64_sgemm::microKernel8x12(kc, ap, bStrip, C + row0 * ldc + j, ldc, mr, nr, 1.0f, curBeta);
      }
    }
  }
}

// Wave 101: Zero-B-packing direct ARM64 NEON 4x16 multi-tap conv1d microkernel.
// Keeps 16 NEON accumulators (4 oC x 16 oW) + 4 B regs + 1 A reg = 21/32 V-regs (zero spills,
// 5 loads per 16 FMAs = 3.2 FMAs/load via vfmaq_laneq_f32), eliminating kW-fold im2col/B-packing on Pi 4B.
template <int StaticKW, bool Accum>
static void conv1dDirect4x16Neon_(const float* __restrict wPanel, const float* __restrict inAtJ, LongType inStride,
                                  LongType iC, LongType kW, LongType dW, float* __restrict c4, LongType cStride,
                                  LongType j) {
  float* r0 = c4 + 0 * cStride + j;
  float* r1 = c4 + 1 * cStride + j;
  float* r2 = c4 + 2 * cStride + j;
  float* r3 = c4 + 3 * cStride + j;
  float32x4_t c00 = Accum ? vld1q_f32(r0) : vdupq_n_f32(0.0f);
  float32x4_t c01 = Accum ? vld1q_f32(r0 + 4) : vdupq_n_f32(0.0f);
  float32x4_t c02 = Accum ? vld1q_f32(r0 + 8) : vdupq_n_f32(0.0f);
  float32x4_t c03 = Accum ? vld1q_f32(r0 + 12) : vdupq_n_f32(0.0f);
  float32x4_t c10 = Accum ? vld1q_f32(r1) : vdupq_n_f32(0.0f);
  float32x4_t c11 = Accum ? vld1q_f32(r1 + 4) : vdupq_n_f32(0.0f);
  float32x4_t c12 = Accum ? vld1q_f32(r1 + 8) : vdupq_n_f32(0.0f);
  float32x4_t c13 = Accum ? vld1q_f32(r1 + 12) : vdupq_n_f32(0.0f);
  float32x4_t c20 = Accum ? vld1q_f32(r2) : vdupq_n_f32(0.0f);
  float32x4_t c21 = Accum ? vld1q_f32(r2 + 4) : vdupq_n_f32(0.0f);
  float32x4_t c22 = Accum ? vld1q_f32(r2 + 8) : vdupq_n_f32(0.0f);
  float32x4_t c23 = Accum ? vld1q_f32(r2 + 12) : vdupq_n_f32(0.0f);
  float32x4_t c30 = Accum ? vld1q_f32(r3) : vdupq_n_f32(0.0f);
  float32x4_t c31 = Accum ? vld1q_f32(r3 + 4) : vdupq_n_f32(0.0f);
  float32x4_t c32 = Accum ? vld1q_f32(r3 + 8) : vdupq_n_f32(0.0f);
  float32x4_t c33 = Accum ? vld1q_f32(r3 + 12) : vdupq_n_f32(0.0f);
  const LongType kCount = (StaticKW > 0) ? StaticKW : kW;
  const float* wp = wPanel;
  const float* inRow = inAtJ;
  for (LongType ic = 0; ic < iC; ++ic) {
    const float* xp = inRow;
    for (LongType k = 0; k < kCount; ++k) {
      const float32x4_t b0 = vld1q_f32(xp);
      const float32x4_t b1 = vld1q_f32(xp + 4);
      const float32x4_t b2 = vld1q_f32(xp + 8);
      const float32x4_t b3 = vld1q_f32(xp + 12);
      const float32x4_t va = vld1q_f32(wp);
      c00 = vfmaq_laneq_f32(c00, b0, va, 0);
      c01 = vfmaq_laneq_f32(c01, b1, va, 0);
      c02 = vfmaq_laneq_f32(c02, b2, va, 0);
      c03 = vfmaq_laneq_f32(c03, b3, va, 0);
      c10 = vfmaq_laneq_f32(c10, b0, va, 1);
      c11 = vfmaq_laneq_f32(c11, b1, va, 1);
      c12 = vfmaq_laneq_f32(c12, b2, va, 1);
      c13 = vfmaq_laneq_f32(c13, b3, va, 1);
      c20 = vfmaq_laneq_f32(c20, b0, va, 2);
      c21 = vfmaq_laneq_f32(c21, b1, va, 2);
      c22 = vfmaq_laneq_f32(c22, b2, va, 2);
      c23 = vfmaq_laneq_f32(c23, b3, va, 2);
      c30 = vfmaq_laneq_f32(c30, b0, va, 3);
      c31 = vfmaq_laneq_f32(c31, b1, va, 3);
      c32 = vfmaq_laneq_f32(c32, b2, va, 3);
      c33 = vfmaq_laneq_f32(c33, b3, va, 3);
      xp += dW;
      wp += 4;
    }
    inRow += inStride;
  }
  vst1q_f32(r0, c00); vst1q_f32(r0 + 4, c01); vst1q_f32(r0 + 8, c02); vst1q_f32(r0 + 12, c03);
  vst1q_f32(r1, c10); vst1q_f32(r1 + 4, c11); vst1q_f32(r1 + 8, c12); vst1q_f32(r1 + 12, c13);
  vst1q_f32(r2, c20); vst1q_f32(r2 + 4, c21); vst1q_f32(r2 + 8, c22); vst1q_f32(r2 + 12, c23);
  vst1q_f32(r3, c30); vst1q_f32(r3 + 4, c31); vst1q_f32(r3 + 8, c32); vst1q_f32(r3 + 12, c33);
}

template <bool Accum>
static void conv1dDirect4x8Neon_(const float* __restrict wPanel, const float* __restrict inAtJ, LongType inStride,
                                 LongType iC, LongType kW, LongType dW, float* __restrict c4, LongType cStride,
                                 LongType j) {
  float* r0 = c4 + 0 * cStride + j;
  float* r1 = c4 + 1 * cStride + j;
  float* r2 = c4 + 2 * cStride + j;
  float* r3 = c4 + 3 * cStride + j;
  float32x4_t c00 = Accum ? vld1q_f32(r0) : vdupq_n_f32(0.0f);
  float32x4_t c01 = Accum ? vld1q_f32(r0 + 4) : vdupq_n_f32(0.0f);
  float32x4_t c10 = Accum ? vld1q_f32(r1) : vdupq_n_f32(0.0f);
  float32x4_t c11 = Accum ? vld1q_f32(r1 + 4) : vdupq_n_f32(0.0f);
  float32x4_t c20 = Accum ? vld1q_f32(r2) : vdupq_n_f32(0.0f);
  float32x4_t c21 = Accum ? vld1q_f32(r2 + 4) : vdupq_n_f32(0.0f);
  float32x4_t c30 = Accum ? vld1q_f32(r3) : vdupq_n_f32(0.0f);
  float32x4_t c31 = Accum ? vld1q_f32(r3 + 4) : vdupq_n_f32(0.0f);
  const float* wp = wPanel;
  const float* inRow = inAtJ;
  for (LongType ic = 0; ic < iC; ++ic) {
    const float* xp = inRow;
    for (LongType k = 0; k < kW; ++k) {
      const float32x4_t b0 = vld1q_f32(xp);
      const float32x4_t b1 = vld1q_f32(xp + 4);
      const float32x4_t va = vld1q_f32(wp);
      c00 = vfmaq_laneq_f32(c00, b0, va, 0); c01 = vfmaq_laneq_f32(c01, b1, va, 0);
      c10 = vfmaq_laneq_f32(c10, b0, va, 1); c11 = vfmaq_laneq_f32(c11, b1, va, 1);
      c20 = vfmaq_laneq_f32(c20, b0, va, 2); c21 = vfmaq_laneq_f32(c21, b1, va, 2);
      c30 = vfmaq_laneq_f32(c30, b0, va, 3); c31 = vfmaq_laneq_f32(c31, b1, va, 3);
      xp += dW;
      wp += 4;
    }
    inRow += inStride;
  }
  vst1q_f32(r0, c00); vst1q_f32(r0 + 4, c01);
  vst1q_f32(r1, c10); vst1q_f32(r1 + 4, c11);
  vst1q_f32(r2, c20); vst1q_f32(r2 + 4, c21);
  vst1q_f32(r3, c30); vst1q_f32(r3 + 4, c31);
}

template <bool Accum>
static void conv1dDirect4x4Neon_(const float* __restrict wPanel, const float* __restrict inAtJ, LongType inStride,
                                 LongType iC, LongType kW, LongType dW, float* __restrict c4, LongType cStride,
                                 LongType j) {
  float* r0 = c4 + 0 * cStride + j;
  float* r1 = c4 + 1 * cStride + j;
  float* r2 = c4 + 2 * cStride + j;
  float* r3 = c4 + 3 * cStride + j;
  float32x4_t c0 = Accum ? vld1q_f32(r0) : vdupq_n_f32(0.0f);
  float32x4_t c1 = Accum ? vld1q_f32(r1) : vdupq_n_f32(0.0f);
  float32x4_t c2 = Accum ? vld1q_f32(r2) : vdupq_n_f32(0.0f);
  float32x4_t c3 = Accum ? vld1q_f32(r3) : vdupq_n_f32(0.0f);
  const float* wp = wPanel;
  const float* inRow = inAtJ;
  for (LongType ic = 0; ic < iC; ++ic) {
    const float* xp = inRow;
    for (LongType k = 0; k < kW; ++k) {
      const float32x4_t b0 = vld1q_f32(xp);
      const float32x4_t va = vld1q_f32(wp);
      c0 = vfmaq_laneq_f32(c0, b0, va, 0);
      c1 = vfmaq_laneq_f32(c1, b0, va, 1);
      c2 = vfmaq_laneq_f32(c2, b0, va, 2);
      c3 = vfmaq_laneq_f32(c3, b0, va, 3);
      xp += dW;
      wp += 4;
    }
    inRow += inStride;
  }
  vst1q_f32(r0, c0);
  vst1q_f32(r1, c1);
  vst1q_f32(r2, c2);
  vst1q_f32(r3, c3);
}

static void conv1dDirectTile4xNeon_(const float* __restrict wPanel, const float* __restrict inTile, LongType inStride,
                                    LongType iC, LongType kW, LongType dW, LongType tw, float* __restrict c4,
                                    LongType cStride, bool accum = false) {
  LongType j = 0;
  if (!accum) {
    if (kW == 1) {
      for (; j + 16 <= tw; j += 16) conv1dDirect4x16Neon_<1, false>(wPanel, inTile + j, inStride, iC, 1, dW, c4, cStride, j);
    } else if (kW == 3) {
      for (; j + 16 <= tw; j += 16) conv1dDirect4x16Neon_<3, false>(wPanel, inTile + j, inStride, iC, 3, dW, c4, cStride, j);
    } else if (kW == 5) {
      for (; j + 16 <= tw; j += 16) conv1dDirect4x16Neon_<5, false>(wPanel, inTile + j, inStride, iC, 5, dW, c4, cStride, j);
    } else if (kW == 7) {
      for (; j + 16 <= tw; j += 16) conv1dDirect4x16Neon_<7, false>(wPanel, inTile + j, inStride, iC, 7, dW, c4, cStride, j);
    } else if (kW == 11) {
      for (; j + 16 <= tw; j += 16) conv1dDirect4x16Neon_<11, false>(wPanel, inTile + j, inStride, iC, 11, dW, c4, cStride, j);
    } else {
      for (; j + 16 <= tw; j += 16) conv1dDirect4x16Neon_<0, false>(wPanel, inTile + j, inStride, iC, kW, dW, c4, cStride, j);
    }
    if (j + 8 <= tw) {
      conv1dDirect4x8Neon_<false>(wPanel, inTile + j, inStride, iC, kW, dW, c4, cStride, j);
      j += 8;
    }
    const LongType remNeon = tw - j;
    if (remNeon >= 5) {
      // Wave 125 CPU: padded 4x8 tail (5..7 cols) in 1 vectorized pass (inTile has >= 7 zero tail floats).
      alignas(16) float tmp4x8[4 * 8];
      conv1dDirect4x8Neon_<false>(wPanel, inTile + j, inStride, iC, kW, dW, tmp4x8, 8, 0);
      for (int r = 0; r < 4; ++r) {
        std::memcpy(c4 + static_cast<LongType>(r) * cStride + j, tmp4x8 + r * 8,
                    static_cast<size_t>(remNeon) * sizeof(float));
      }
      j = tw;
    } else if (remNeon == 4) {
      conv1dDirect4x4Neon_<false>(wPanel, inTile + j, inStride, iC, kW, dW, c4, cStride, j);
      j = tw;
    } else if (remNeon > 0) {
      alignas(16) float tmp4x4[4 * 4];
      conv1dDirect4x4Neon_<false>(wPanel, inTile + j, inStride, iC, kW, dW, tmp4x4, 4, 0);
      for (int r = 0; r < 4; ++r) {
        std::memcpy(c4 + static_cast<LongType>(r) * cStride + j, tmp4x4 + r * 4,
                    static_cast<size_t>(remNeon) * sizeof(float));
      }
      j = tw;
    }
  } else {
    if (kW == 1) {
      for (; j + 16 <= tw; j += 16) conv1dDirect4x16Neon_<1, true>(wPanel, inTile + j, inStride, iC, 1, dW, c4, cStride, j);
    } else if (kW == 3) {
      for (; j + 16 <= tw; j += 16) conv1dDirect4x16Neon_<3, true>(wPanel, inTile + j, inStride, iC, 3, dW, c4, cStride, j);
    } else if (kW == 5) {
      for (; j + 16 <= tw; j += 16) conv1dDirect4x16Neon_<5, true>(wPanel, inTile + j, inStride, iC, 5, dW, c4, cStride, j);
    } else if (kW == 7) {
      for (; j + 16 <= tw; j += 16) conv1dDirect4x16Neon_<7, true>(wPanel, inTile + j, inStride, iC, 7, dW, c4, cStride, j);
    } else if (kW == 11) {
      for (; j + 16 <= tw; j += 16) conv1dDirect4x16Neon_<11, true>(wPanel, inTile + j, inStride, iC, 11, dW, c4, cStride, j);
    } else {
      for (; j + 16 <= tw; j += 16) conv1dDirect4x16Neon_<0, true>(wPanel, inTile + j, inStride, iC, kW, dW, c4, cStride, j);
    }
    if (j + 8 <= tw) {
      conv1dDirect4x8Neon_<true>(wPanel, inTile + j, inStride, iC, kW, dW, c4, cStride, j);
      j += 8;
    }
    const LongType remNeon = tw - j;
    if (remNeon >= 5) {
      alignas(16) float tmp4x8[4 * 8];
      conv1dDirect4x8Neon_<false>(wPanel, inTile + j, inStride, iC, kW, dW, tmp4x8, 8, 0);
      for (int r = 0; r < 4; ++r) {
        float* dst = c4 + static_cast<LongType>(r) * cStride + j;
        const float* src = tmp4x8 + r * 8;
        for (LongType c = 0; c < remNeon; ++c) dst[c] += src[c];
      }
      j = tw;
    } else if (remNeon == 4) {
      conv1dDirect4x4Neon_<true>(wPanel, inTile + j, inStride, iC, kW, dW, c4, cStride, j);
      j = tw;
    } else if (remNeon > 0) {
      alignas(16) float tmp4x4[4 * 4];
      conv1dDirect4x4Neon_<false>(wPanel, inTile + j, inStride, iC, kW, dW, tmp4x4, 4, 0);
      for (int r = 0; r < 4; ++r) {
        float* dst = c4 + static_cast<LongType>(r) * cStride + j;
        const float* src = tmp4x4 + r * 4;
        for (LongType c = 0; c < remNeon; ++c) dst[c] += src[c];
      }
      j = tw;
    }
  }
  for (; j < tw; ++j) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    const float* wp = wPanel;
    const float* inRow = inTile + j;
    for (LongType ic = 0; ic < iC; ++ic) {
      const float* xp = inRow;
      for (LongType k = 0; k < kW; ++k) {
        acc = vfmaq_n_f32(acc, vld1q_f32(wp), *xp);
        xp += dW;
        wp += 4;
      }
      inRow += inStride;
    }
    alignas(16) float tmp[4];
    vst1q_f32(tmp, acc);
    if (accum) {
      c4[0 * cStride + j] += tmp[0];
      c4[1 * cStride + j] += tmp[1];
      c4[2 * cStride + j] += tmp[2];
      c4[3 * cStride + j] += tmp[3];
    } else {
      c4[0 * cStride + j] = tmp[0];
      c4[1 * cStride + j] = tmp[1];
      c4[2 * cStride + j] = tmp[2];
      c4[3 * cStride + j] = tmp[3];
    }
  }
}
#endif

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
// Wave 95 + Wave 123: Zero-B-packing direct AVX2+FMA 4x24 multi-tap conv1d microkernel.
// Keeps 12 YMM accumulators (4 output channels x 24 output width positions) resident in registers
// across ALL iC * kW taps (12 acc + 3 B + 1 A = 16 YMM, zero spills, 7 loads per 12 FMAs),
// eliminating kW-fold B-packing and kW-fold cPanel read-modify-writes in Path 2/3 wide conv1d.
template <int StaticKW, bool Accum>
static __attribute__((target("avx2,fma"))) void conv1dDirect4x24Avx2Fma_(
    const float* __restrict wPanel, const float* __restrict inAtJ, LongType inStride, LongType iC, LongType kW,
    LongType dW, float* __restrict c4, LongType cStride, LongType j) {
  float* r0 = c4 + 0 * cStride + j;
  float* r1 = c4 + 1 * cStride + j;
  float* r2 = c4 + 2 * cStride + j;
  float* r3 = c4 + 3 * cStride + j;
  __m256 c00 = Accum ? _mm256_loadu_ps(r0) : _mm256_setzero_ps();
  __m256 c01 = Accum ? _mm256_loadu_ps(r0 + 8) : _mm256_setzero_ps();
  __m256 c02 = Accum ? _mm256_loadu_ps(r0 + 16) : _mm256_setzero_ps();
  __m256 c10 = Accum ? _mm256_loadu_ps(r1) : _mm256_setzero_ps();
  __m256 c11 = Accum ? _mm256_loadu_ps(r1 + 8) : _mm256_setzero_ps();
  __m256 c12 = Accum ? _mm256_loadu_ps(r1 + 16) : _mm256_setzero_ps();
  __m256 c20 = Accum ? _mm256_loadu_ps(r2) : _mm256_setzero_ps();
  __m256 c21 = Accum ? _mm256_loadu_ps(r2 + 8) : _mm256_setzero_ps();
  __m256 c22 = Accum ? _mm256_loadu_ps(r2 + 16) : _mm256_setzero_ps();
  __m256 c30 = Accum ? _mm256_loadu_ps(r3) : _mm256_setzero_ps();
  __m256 c31 = Accum ? _mm256_loadu_ps(r3 + 8) : _mm256_setzero_ps();
  __m256 c32 = Accum ? _mm256_loadu_ps(r3 + 16) : _mm256_setzero_ps();
  const LongType kCount = (StaticKW > 0) ? StaticKW : kW;
  const float* wp = wPanel;
  const float* inRow = inAtJ;
  for (LongType ic = 0; ic < iC; ++ic) {
    const float* xp = inRow;
    for (LongType k = 0; k < kCount; ++k) {
      const __m256 b0 = _mm256_loadu_ps(xp);
      const __m256 b1 = _mm256_loadu_ps(xp + 8);
      const __m256 b2 = _mm256_loadu_ps(xp + 16);
      __m256 a = _mm256_broadcast_ss(wp + 0);
      c00 = _mm256_fmadd_ps(a, b0, c00);
      c01 = _mm256_fmadd_ps(a, b1, c01);
      c02 = _mm256_fmadd_ps(a, b2, c02);
      a = _mm256_broadcast_ss(wp + 1);
      c10 = _mm256_fmadd_ps(a, b0, c10);
      c11 = _mm256_fmadd_ps(a, b1, c11);
      c12 = _mm256_fmadd_ps(a, b2, c12);
      a = _mm256_broadcast_ss(wp + 2);
      c20 = _mm256_fmadd_ps(a, b0, c20);
      c21 = _mm256_fmadd_ps(a, b1, c21);
      c22 = _mm256_fmadd_ps(a, b2, c22);
      a = _mm256_broadcast_ss(wp + 3);
      c30 = _mm256_fmadd_ps(a, b0, c30);
      c31 = _mm256_fmadd_ps(a, b1, c31);
      c32 = _mm256_fmadd_ps(a, b2, c32);
      xp += dW;
      wp += 4;
    }
    inRow += inStride;
  }
  _mm256_storeu_ps(r0, c00);
  _mm256_storeu_ps(r0 + 8, c01);
  _mm256_storeu_ps(r0 + 16, c02);
  _mm256_storeu_ps(r1, c10);
  _mm256_storeu_ps(r1 + 8, c11);
  _mm256_storeu_ps(r1 + 16, c12);
  _mm256_storeu_ps(r2, c20);
  _mm256_storeu_ps(r2 + 8, c21);
  _mm256_storeu_ps(r2 + 16, c22);
  _mm256_storeu_ps(r3, c30);
  _mm256_storeu_ps(r3 + 8, c31);
  _mm256_storeu_ps(r3 + 16, c32);
}

template <int StaticKW, bool Accum>
static __attribute__((target("avx2,fma"))) void conv1dDirect4x16Avx2Fma_(
    const float* __restrict wPanel, const float* __restrict inAtJ, LongType inStride, LongType iC, LongType kW,
    LongType dW, float* __restrict c4, LongType cStride, LongType j) {
  float* r0 = c4 + 0 * cStride + j;
  float* r1 = c4 + 1 * cStride + j;
  float* r2 = c4 + 2 * cStride + j;
  float* r3 = c4 + 3 * cStride + j;
  __m256 c00 = Accum ? _mm256_loadu_ps(r0) : _mm256_setzero_ps();
  __m256 c01 = Accum ? _mm256_loadu_ps(r0 + 8) : _mm256_setzero_ps();
  __m256 c10 = Accum ? _mm256_loadu_ps(r1) : _mm256_setzero_ps();
  __m256 c11 = Accum ? _mm256_loadu_ps(r1 + 8) : _mm256_setzero_ps();
  __m256 c20 = Accum ? _mm256_loadu_ps(r2) : _mm256_setzero_ps();
  __m256 c21 = Accum ? _mm256_loadu_ps(r2 + 8) : _mm256_setzero_ps();
  __m256 c30 = Accum ? _mm256_loadu_ps(r3) : _mm256_setzero_ps();
  __m256 c31 = Accum ? _mm256_loadu_ps(r3 + 8) : _mm256_setzero_ps();
  const LongType kCount = (StaticKW > 0) ? StaticKW : kW;
  const float* wp = wPanel;
  const float* inRow = inAtJ;
  for (LongType ic = 0; ic < iC; ++ic) {
    const float* xp = inRow;
    for (LongType k = 0; k < kCount; ++k) {
      const __m256 b0 = _mm256_loadu_ps(xp);
      const __m256 b1 = _mm256_loadu_ps(xp + 8);
      __m256 a = _mm256_broadcast_ss(wp + 0);
      c00 = _mm256_fmadd_ps(a, b0, c00);
      c01 = _mm256_fmadd_ps(a, b1, c01);
      a = _mm256_broadcast_ss(wp + 1);
      c10 = _mm256_fmadd_ps(a, b0, c10);
      c11 = _mm256_fmadd_ps(a, b1, c11);
      a = _mm256_broadcast_ss(wp + 2);
      c20 = _mm256_fmadd_ps(a, b0, c20);
      c21 = _mm256_fmadd_ps(a, b1, c21);
      a = _mm256_broadcast_ss(wp + 3);
      c30 = _mm256_fmadd_ps(a, b0, c30);
      c31 = _mm256_fmadd_ps(a, b1, c31);
      xp += dW;
      wp += 4;
    }
    inRow += inStride;
  }
  _mm256_storeu_ps(r0, c00);
  _mm256_storeu_ps(r0 + 8, c01);
  _mm256_storeu_ps(r1, c10);
  _mm256_storeu_ps(r1 + 8, c11);
  _mm256_storeu_ps(r2, c20);
  _mm256_storeu_ps(r2 + 8, c21);
  _mm256_storeu_ps(r3, c30);
  _mm256_storeu_ps(r3 + 8, c31);
}

template <bool Accum>
static __attribute__((target("avx2,fma"))) void conv1dDirect4x16Avx2FmaDispatch_(
    const float* __restrict wPanel, const float* __restrict inAtJ, LongType inStride, LongType iC, LongType kW,
    LongType dW, float* __restrict c4, LongType cStride, LongType j) {
  if (kW == 1) {
    conv1dDirect4x16Avx2Fma_<1, Accum>(wPanel, inAtJ, inStride, iC, 1, dW, c4, cStride, j);
  } else if (kW == 3) {
    conv1dDirect4x16Avx2Fma_<3, Accum>(wPanel, inAtJ, inStride, iC, 3, dW, c4, cStride, j);
  } else if (kW == 5) {
    conv1dDirect4x16Avx2Fma_<5, Accum>(wPanel, inAtJ, inStride, iC, 5, dW, c4, cStride, j);
  } else if (kW == 7) {
    conv1dDirect4x16Avx2Fma_<7, Accum>(wPanel, inAtJ, inStride, iC, 7, dW, c4, cStride, j);
  } else if (kW == 11) {
    conv1dDirect4x16Avx2Fma_<11, Accum>(wPanel, inAtJ, inStride, iC, 11, dW, c4, cStride, j);
  } else {
    conv1dDirect4x16Avx2Fma_<0, Accum>(wPanel, inAtJ, inStride, iC, kW, dW, c4, cStride, j);
  }
}

template <bool Accum>
static __attribute__((target("avx2,fma"))) void conv1dDirect4x8Avx2Fma_(
    const float* __restrict wPanel, const float* __restrict inAtJ, LongType inStride, LongType iC, LongType kW,
    LongType dW, float* __restrict c4, LongType cStride, LongType j) {
  float* r0 = c4 + 0 * cStride + j;
  float* r1 = c4 + 1 * cStride + j;
  float* r2 = c4 + 2 * cStride + j;
  float* r3 = c4 + 3 * cStride + j;
  __m256 c0 = Accum ? _mm256_loadu_ps(r0) : _mm256_setzero_ps();
  __m256 c1 = Accum ? _mm256_loadu_ps(r1) : _mm256_setzero_ps();
  __m256 c2 = Accum ? _mm256_loadu_ps(r2) : _mm256_setzero_ps();
  __m256 c3 = Accum ? _mm256_loadu_ps(r3) : _mm256_setzero_ps();
  const float* wp = wPanel;
  const float* inRow = inAtJ;
  for (LongType ic = 0; ic < iC; ++ic) {
    const float* xp = inRow;
    for (LongType k = 0; k < kW; ++k) {
      const __m256 b0 = _mm256_loadu_ps(xp);
      c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp + 0), b0, c0);
      c1 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp + 1), b0, c1);
      c2 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp + 2), b0, c2);
      c3 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp + 3), b0, c3);
      xp += dW;
      wp += 4;
    }
    inRow += inStride;
  }
  _mm256_storeu_ps(r0, c0);
  _mm256_storeu_ps(r1, c1);
  _mm256_storeu_ps(r2, c2);
  _mm256_storeu_ps(r3, c3);
}

static __attribute__((target("avx2,fma"))) void conv1dDirectTile4xAvx2Fma_(
    const float* __restrict wPanel, const float* __restrict inTile, LongType inStride, LongType iC, LongType kW,
    LongType dW, LongType tw, float* __restrict c4, LongType cStride, bool accum = false) {
  LongType j = 0;
  if (!accum) {
    if (kW == 1) {
      for (; j + 24 <= tw; j += 24) conv1dDirect4x24Avx2Fma_<1, false>(wPanel, inTile + j, inStride, iC, 1, dW, c4, cStride, j);
    } else if (kW == 3) {
      for (; j + 24 <= tw; j += 24) conv1dDirect4x24Avx2Fma_<3, false>(wPanel, inTile + j, inStride, iC, 3, dW, c4, cStride, j);
    } else if (kW == 5) {
      for (; j + 24 <= tw; j += 24) conv1dDirect4x24Avx2Fma_<5, false>(wPanel, inTile + j, inStride, iC, 5, dW, c4, cStride, j);
    } else if (kW == 7) {
      for (; j + 24 <= tw; j += 24) conv1dDirect4x24Avx2Fma_<7, false>(wPanel, inTile + j, inStride, iC, 7, dW, c4, cStride, j);
    } else if (kW == 11) {
      for (; j + 24 <= tw; j += 24) conv1dDirect4x24Avx2Fma_<11, false>(wPanel, inTile + j, inStride, iC, 11, dW, c4, cStride, j);
    } else {
      for (; j + 24 <= tw; j += 24) conv1dDirect4x24Avx2Fma_<0, false>(wPanel, inTile + j, inStride, iC, kW, dW, c4, cStride, j);
    }
    if (j + 16 <= tw) {
      conv1dDirect4x16Avx2FmaDispatch_<false>(wPanel, inTile + j, inStride, iC, kW, dW, c4, cStride, j);
      j += 16;
    }
    const LongType remAvx = tw - j;
    if (remAvx >= 9) {
      // Wave 125 CPU: padded 4x16 tail (9..15 cols, e.g. Kokoro oW=63 -> 24+24+15) in 1 AVX2 pass
      // instead of 4x8 + 1..7 scalar 4x1 passes (inTile is guaranteed >= 7 zero tail floats past needLen).
      alignas(32) float tmp4x16[4 * 16];
      conv1dDirect4x16Avx2FmaDispatch_<false>(wPanel, inTile + j, inStride, iC, kW, dW, tmp4x16, 16, 0);
      for (int r = 0; r < 4; ++r) {
        std::memcpy(c4 + static_cast<LongType>(r) * cStride + j, tmp4x16 + r * 16,
                    static_cast<size_t>(remAvx) * sizeof(float));
      }
      j = tw;
    } else if (remAvx == 8) {
      conv1dDirect4x8Avx2Fma_<false>(wPanel, inTile + j, inStride, iC, kW, dW, c4, cStride, j);
      j = tw;
    } else if (remAvx > 0) {
      // Padded 4x8 tail (1..7 cols, e.g. oW=126 -> 5*24+6) in 1 AVX2 pass.
      alignas(32) float tmp4x8[4 * 8];
      conv1dDirect4x8Avx2Fma_<false>(wPanel, inTile + j, inStride, iC, kW, dW, tmp4x8, 8, 0);
      for (int r = 0; r < 4; ++r) {
        std::memcpy(c4 + static_cast<LongType>(r) * cStride + j, tmp4x8 + r * 8,
                    static_cast<size_t>(remAvx) * sizeof(float));
      }
      j = tw;
    }
  } else {
    if (kW == 1) {
      for (; j + 24 <= tw; j += 24) conv1dDirect4x24Avx2Fma_<1, true>(wPanel, inTile + j, inStride, iC, 1, dW, c4, cStride, j);
    } else if (kW == 3) {
      for (; j + 24 <= tw; j += 24) conv1dDirect4x24Avx2Fma_<3, true>(wPanel, inTile + j, inStride, iC, 3, dW, c4, cStride, j);
    } else if (kW == 5) {
      for (; j + 24 <= tw; j += 24) conv1dDirect4x24Avx2Fma_<5, true>(wPanel, inTile + j, inStride, iC, 5, dW, c4, cStride, j);
    } else if (kW == 7) {
      for (; j + 24 <= tw; j += 24) conv1dDirect4x24Avx2Fma_<7, true>(wPanel, inTile + j, inStride, iC, 7, dW, c4, cStride, j);
    } else if (kW == 11) {
      for (; j + 24 <= tw; j += 24) conv1dDirect4x24Avx2Fma_<11, true>(wPanel, inTile + j, inStride, iC, 11, dW, c4, cStride, j);
    } else {
      for (; j + 24 <= tw; j += 24) conv1dDirect4x24Avx2Fma_<0, true>(wPanel, inTile + j, inStride, iC, kW, dW, c4, cStride, j);
    }
    if (j + 16 <= tw) {
      conv1dDirect4x16Avx2FmaDispatch_<true>(wPanel, inTile + j, inStride, iC, kW, dW, c4, cStride, j);
      j += 16;
    }
    const LongType remAvx = tw - j;
    if (remAvx >= 9) {
      alignas(32) float tmp4x16[4 * 16];
      conv1dDirect4x16Avx2FmaDispatch_<false>(wPanel, inTile + j, inStride, iC, kW, dW, tmp4x16, 16, 0);
      for (int r = 0; r < 4; ++r) {
        float* dst = c4 + static_cast<LongType>(r) * cStride + j;
        const float* src = tmp4x16 + r * 16;
        for (LongType c = 0; c < remAvx; ++c) dst[c] += src[c];
      }
      j = tw;
    } else if (remAvx == 8) {
      conv1dDirect4x8Avx2Fma_<true>(wPanel, inTile + j, inStride, iC, kW, dW, c4, cStride, j);
      j = tw;
    } else if (remAvx > 0) {
      alignas(32) float tmp4x8[4 * 8];
      conv1dDirect4x8Avx2Fma_<false>(wPanel, inTile + j, inStride, iC, kW, dW, tmp4x8, 8, 0);
      for (int r = 0; r < 4; ++r) {
        float* dst = c4 + static_cast<LongType>(r) * cStride + j;
        const float* src = tmp4x8 + r * 8;
        for (LongType c = 0; c < remAvx; ++c) dst[c] += src[c];
      }
      j = tw;
    }
  }
  for (; j < tw; ++j) {
    __m128 acc = _mm_setzero_ps();
    const float* wp = wPanel;
    const float* inRow = inTile + j;
    for (LongType ic = 0; ic < iC; ++ic) {
      const float* xp = inRow;
      for (LongType k = 0; k < kW; ++k) {
        acc = _mm_fmadd_ps(_mm_loadu_ps(wp), _mm_set1_ps(*xp), acc);
        xp += dW;
        wp += 4;
      }
      inRow += inStride;
    }
    alignas(16) float tmp[4];
    _mm_store_ps(tmp, acc);
    if (accum) {
      c4[0 * cStride + j] += tmp[0];
      c4[1 * cStride + j] += tmp[1];
      c4[2 * cStride + j] += tmp[2];
      c4[3 * cStride + j] += tmp[3];
    } else {
      c4[0 * cStride + j] = tmp[0];
      c4[1 * cStride + j] = tmp[1];
      c4[2 * cStride + j] = tmp[2];
      c4[3 * cStride + j] = tmp[3];
    }
  }
}
#endif

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
template <bool HasBias, bool HasRes1, bool HasRes2, bool HasRes3, int ScaleMode, bool HasLeaky>
static __attribute__((target("avx2"))) void conv1dEpilogueRowAvx2F32_(
    const float* src, float* dst, const float* res1, const float* res2, const float* res3,
    float bv, float scaleVal, float leakyAlpha, LongType tw) {
  const __m256 vBias = _mm256_set1_ps(bv);
  const __m256 vScale = _mm256_set1_ps(scaleVal);
  const __m256 vZero = _mm256_setzero_ps();
  const __m256 vAlpha = _mm256_set1_ps(leakyAlpha);
  LongType j = 0;
  for (; j + 16 <= tw; j += 16) {
    __m256 v0 = _mm256_loadu_ps(src + j);
    __m256 v1 = _mm256_loadu_ps(src + j + 8);
    if constexpr (HasBias) {
      v0 = _mm256_add_ps(v0, vBias);
      v1 = _mm256_add_ps(v1, vBias);
    }
    if constexpr (HasRes1) {
      v0 = _mm256_add_ps(v0, _mm256_loadu_ps(res1 + j));
      v1 = _mm256_add_ps(v1, _mm256_loadu_ps(res1 + j + 8));
    }
    if constexpr (HasRes2) {
      v0 = _mm256_add_ps(v0, _mm256_loadu_ps(res2 + j));
      v1 = _mm256_add_ps(v1, _mm256_loadu_ps(res2 + j + 8));
    }
    if constexpr (HasRes3) {
      v0 = _mm256_add_ps(v0, _mm256_loadu_ps(res3 + j));
      v1 = _mm256_add_ps(v1, _mm256_loadu_ps(res3 + j + 8));
    }
    if constexpr (ScaleMode == 1) {
      v0 = _mm256_mul_ps(v0, vScale);
      v1 = _mm256_mul_ps(v1, vScale);
    } else if constexpr (ScaleMode == 2) {
      v0 = _mm256_div_ps(v0, vScale);
      v1 = _mm256_div_ps(v1, vScale);
    }
    if constexpr (HasLeaky) {
      if (leakyAlpha == 0.0f) {
        v0 = _mm256_blendv_ps(v0, vZero, _mm256_cmp_ps(v0, vZero, _CMP_LT_OQ));
        v1 = _mm256_blendv_ps(v1, vZero, _mm256_cmp_ps(v1, vZero, _CMP_LT_OQ));
      } else {
        v0 = _mm256_blendv_ps(v0, _mm256_mul_ps(v0, vAlpha), _mm256_cmp_ps(v0, vZero, _CMP_LT_OQ));
        v1 = _mm256_blendv_ps(v1, _mm256_mul_ps(v1, vAlpha), _mm256_cmp_ps(v1, vZero, _CMP_LT_OQ));
      }
    }
    _mm256_storeu_ps(dst + j, v0);
    _mm256_storeu_ps(dst + j + 8, v1);
  }
  for (; j + 8 <= tw; j += 8) {
    __m256 v = _mm256_loadu_ps(src + j);
    if constexpr (HasBias) v = _mm256_add_ps(v, vBias);
    if constexpr (HasRes1) v = _mm256_add_ps(v, _mm256_loadu_ps(res1 + j));
    if constexpr (HasRes2) v = _mm256_add_ps(v, _mm256_loadu_ps(res2 + j));
    if constexpr (HasRes3) v = _mm256_add_ps(v, _mm256_loadu_ps(res3 + j));
    if constexpr (ScaleMode == 1) v = _mm256_mul_ps(v, vScale);
    else if constexpr (ScaleMode == 2) v = _mm256_div_ps(v, vScale);
    if constexpr (HasLeaky) {
      v = (leakyAlpha == 0.0f)
              ? _mm256_blendv_ps(v, vZero, _mm256_cmp_ps(v, vZero, _CMP_LT_OQ))
              : _mm256_blendv_ps(v, _mm256_mul_ps(v, vAlpha), _mm256_cmp_ps(v, vZero, _CMP_LT_OQ));
    }
    _mm256_storeu_ps(dst + j, v);
  }
  for (; j < tw; ++j) {
    float v = src[j];
    if constexpr (HasBias) v += bv;
    if constexpr (HasRes1) v += res1[j];
    if constexpr (HasRes2) v += res2[j];
    if constexpr (HasRes3) v += res3[j];
    if constexpr (ScaleMode == 1) v *= scaleVal;
    else if constexpr (ScaleMode == 2) v /= scaleVal;
    if constexpr (HasLeaky) {
      if (v < 0.0f) v = (leakyAlpha == 0.0f) ? 0.0f : (v * leakyAlpha);
    }
    dst[j] = v;
  }
}
#elif defined(__aarch64__)
template <bool HasBias, bool HasRes1, bool HasRes2, bool HasRes3, int ScaleMode, bool HasLeaky>
static inline void conv1dEpilogueRowNeonF32_(
    const float* src, float* dst, const float* res1, const float* res2, const float* res3,
    float bv, float scaleVal, float leakyAlpha, LongType tw) {
  const float32x4_t vBias = vdupq_n_f32(bv);
  const float32x4_t vScale = vdupq_n_f32(scaleVal);
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  const float32x4_t vAlpha = vdupq_n_f32(leakyAlpha);
  LongType j = 0;
  for (; j + 8 <= tw; j += 8) {
    float32x4_t v0 = vld1q_f32(src + j);
    float32x4_t v1 = vld1q_f32(src + j + 4);
    if constexpr (HasBias) {
      v0 = vaddq_f32(v0, vBias);
      v1 = vaddq_f32(v1, vBias);
    }
    if constexpr (HasRes1) {
      v0 = vaddq_f32(v0, vld1q_f32(res1 + j));
      v1 = vaddq_f32(v1, vld1q_f32(res1 + j + 4));
    }
    if constexpr (HasRes2) {
      v0 = vaddq_f32(v0, vld1q_f32(res2 + j));
      v1 = vaddq_f32(v1, vld1q_f32(res2 + j + 4));
    }
    if constexpr (HasRes3) {
      v0 = vaddq_f32(v0, vld1q_f32(res3 + j));
      v1 = vaddq_f32(v1, vld1q_f32(res3 + j + 4));
    }
    if constexpr (ScaleMode == 1) {
      v0 = vmulq_f32(v0, vScale);
      v1 = vmulq_f32(v1, vScale);
    } else if constexpr (ScaleMode == 2) {
      v0 = vdivq_f32(v0, vScale);
      v1 = vdivq_f32(v1, vScale);
    }
    if constexpr (HasLeaky) {
      if (leakyAlpha == 0.0f) {
        v0 = vbslq_f32(vcltq_f32(v0, vZero), vZero, v0);
        v1 = vbslq_f32(vcltq_f32(v1, vZero), vZero, v1);
      } else {
        v0 = vbslq_f32(vcltq_f32(v0, vZero), vmulq_f32(v0, vAlpha), v0);
        v1 = vbslq_f32(vcltq_f32(v1, vZero), vmulq_f32(v1, vAlpha), v1);
      }
    }
    vst1q_f32(dst + j, v0);
    vst1q_f32(dst + j + 4, v1);
  }
  for (; j + 4 <= tw; j += 4) {
    float32x4_t v = vld1q_f32(src + j);
    if constexpr (HasBias) v = vaddq_f32(v, vBias);
    if constexpr (HasRes1) v = vaddq_f32(v, vld1q_f32(res1 + j));
    if constexpr (HasRes2) v = vaddq_f32(v, vld1q_f32(res2 + j));
    if constexpr (HasRes3) v = vaddq_f32(v, vld1q_f32(res3 + j));
    if constexpr (ScaleMode == 1) v = vmulq_f32(v, vScale);
    else if constexpr (ScaleMode == 2) v = vdivq_f32(v, vScale);
    if constexpr (HasLeaky) {
      v = (leakyAlpha == 0.0f) ? vbslq_f32(vcltq_f32(v, vZero), vZero, v)
                               : vbslq_f32(vcltq_f32(v, vZero), vmulq_f32(v, vAlpha), v);
    }
    vst1q_f32(dst + j, v);
  }
  for (; j < tw; ++j) {
    float v = src[j];
    if constexpr (HasBias) v += bv;
    if constexpr (HasRes1) v += res1[j];
    if constexpr (HasRes2) v += res2[j];
    if constexpr (HasRes3) v += res3[j];
    if constexpr (ScaleMode == 1) v *= scaleVal;
    else if constexpr (ScaleMode == 2) v /= scaleVal;
    if constexpr (HasLeaky) {
      if (v < 0.0f) v = (leakyAlpha == 0.0f) ? 0.0f : (v * leakyAlpha);
    }
    dst[j] = v;
  }
}
#endif

template <bool HasBias, bool HasRes1, bool HasRes2, bool HasRes3, int ScaleMode, bool HasLeaky>
static inline void conv1dEpilogueTileSpecF32_(const float* srcPanel, LongType srcRowStride, float* outBatch,
                                              const float* biasPtr, const float* resBatch1, const float* resBatch2,
                                              const float* resBatch3, LongType oW, LongType ocBegin, LongType ocEnd,
                                              LongType t0, LongType tw, float scaleVal, float leakyAlpha) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  const bool useAvx2 = oneDnnConvCpuHasAvx2();
#endif
  for (LongType oc = ocBegin; oc < ocEnd; ++oc) {
    float* dstRow = outBatch + oc * oW + t0;
    const float* srcRow = (srcPanel != nullptr) ? (srcPanel + (oc - ocBegin) * srcRowStride) : dstRow;
    const float bv = HasBias ? biasPtr[oc] : 0.0f;
    const float* r1 = HasRes1 ? (resBatch1 + oc * oW + t0) : nullptr;
    const float* r2 = HasRes2 ? (resBatch2 + oc * oW + t0) : nullptr;
    const float* r3 = HasRes3 ? (resBatch3 + oc * oW + t0) : nullptr;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (useAvx2) {
      conv1dEpilogueRowAvx2F32_<HasBias, HasRes1, HasRes2, HasRes3, ScaleMode, HasLeaky>(
          srcRow, dstRow, r1, r2, r3, bv, scaleVal, leakyAlpha, tw);
      continue;
    }
#elif defined(__aarch64__)
    conv1dEpilogueRowNeonF32_<HasBias, HasRes1, HasRes2, HasRes3, ScaleMode, HasLeaky>(
        srcRow, dstRow, r1, r2, r3, bv, scaleVal, leakyAlpha, tw);
    continue;
#endif
    PRAGMA_OMP_SIMD
    for (LongType j = 0; j < tw; ++j) {
      float v = srcRow[j];
      if constexpr (HasBias) v += bv;
      if constexpr (HasRes1) v += r1[j];
      if constexpr (HasRes2) v += r2[j];
      if constexpr (HasRes3) v += r3[j];
      if constexpr (ScaleMode == 1) v *= scaleVal;
      else if constexpr (ScaleMode == 2) v /= scaleVal;
      if constexpr (HasLeaky) {
        if (v < 0.0f) v = (leakyAlpha == 0.0f) ? 0.0f : (v * leakyAlpha);
      }
      dstRow[j] = v;
    }
  }
}

static void conv1dEpilogueTileDispatchF32_(const float* srcPanel, LongType srcRowStride, float* outBatch,
                                           const float* biasPtr, const float* resBatch1, LongType oW, LongType ocBegin,
                                           LongType ocEnd, LongType t0, LongType tw, bool applyLeakyRelu,
                                           float leakyAlpha, int postScaleMode, float postScaleVal,
                                           const float* resBatch2, const float* resBatch3) {
  const bool hasBias = (biasPtr != nullptr);
  const bool hasRes1 = (resBatch1 != nullptr);
  const bool hasRes2 = (resBatch2 != nullptr);
  const bool hasRes3 = (resBatch3 != nullptr);
  if (!hasBias && !hasRes1 && !hasRes2 && !hasRes3 && postScaleMode == 0 && !applyLeakyRelu) {
    if (srcPanel != nullptr) {
      for (LongType oc = ocBegin; oc < ocEnd; ++oc) {
        std::memcpy(outBatch + oc * oW + t0, srcPanel + (oc - ocBegin) * srcRowStride,
                    static_cast<size_t>(tw) * sizeof(float));
      }
    }
    return;
  }
  // Fast AVX2/NEON specialization for the overwhelmingly common TTS vocoder & encoder patterns.
  if (postScaleMode == 0 && !applyLeakyRelu) {
    if (!hasRes2 && !hasRes3) {
      if (hasBias && hasRes1) {
        conv1dEpilogueTileSpecF32_<true, true, false, false, 0, false>(
            srcPanel, srcRowStride, outBatch, biasPtr, resBatch1, nullptr, nullptr, oW, ocBegin, ocEnd, t0, tw, 1.0f, 0.0f);
        return;
      }
      if (hasBias && !hasRes1) {
        conv1dEpilogueTileSpecF32_<true, false, false, false, 0, false>(
            srcPanel, srcRowStride, outBatch, biasPtr, nullptr, nullptr, nullptr, oW, ocBegin, ocEnd, t0, tw, 1.0f, 0.0f);
        return;
      }
      if (!hasBias && hasRes1) {
        conv1dEpilogueTileSpecF32_<false, true, false, false, 0, false>(
            srcPanel, srcRowStride, outBatch, nullptr, resBatch1, nullptr, nullptr, oW, ocBegin, ocEnd, t0, tw, 1.0f, 0.0f);
        return;
      }
    } else if (hasBias && hasRes1 && hasRes2 && !hasRes3) {
      conv1dEpilogueTileSpecF32_<true, true, true, false, 0, false>(
          srcPanel, srcRowStride, outBatch, biasPtr, resBatch1, resBatch2, nullptr, oW, ocBegin, ocEnd, t0, tw, 1.0f, 0.0f);
      return;
    } else if (hasBias && hasRes1 && hasRes2 && hasRes3) {
      conv1dEpilogueTileSpecF32_<true, true, true, true, 0, false>(
          srcPanel, srcRowStride, outBatch, biasPtr, resBatch1, resBatch2, resBatch3, oW, ocBegin, ocEnd, t0, tw, 1.0f, 0.0f);
      return;
    }
  } else if (postScaleMode == 0 && applyLeakyRelu && !hasRes2 && !hasRes3) {
    if (hasBias && hasRes1) {
      conv1dEpilogueTileSpecF32_<true, true, false, false, 0, true>(
          srcPanel, srcRowStride, outBatch, biasPtr, resBatch1, nullptr, nullptr, oW, ocBegin, ocEnd, t0, tw, 1.0f, leakyAlpha);
      return;
    }
    if (hasBias && !hasRes1) {
      conv1dEpilogueTileSpecF32_<true, false, false, false, 0, true>(
          srcPanel, srcRowStride, outBatch, biasPtr, nullptr, nullptr, nullptr, oW, ocBegin, ocEnd, t0, tw, 1.0f, leakyAlpha);
      return;
    }
    if (!hasBias && hasRes1) {
      conv1dEpilogueTileSpecF32_<false, true, false, false, 0, true>(
          srcPanel, srcRowStride, outBatch, nullptr, resBatch1, nullptr, nullptr, oW, ocBegin, ocEnd, t0, tw, 1.0f, leakyAlpha);
      return;
    }
    conv1dEpilogueTileSpecF32_<false, false, false, false, 0, true>(
        srcPanel, srcRowStride, outBatch, nullptr, nullptr, nullptr, nullptr, oW, ocBegin, ocEnd, t0, tw, 1.0f, leakyAlpha);
    return;
  } else if (hasBias && hasRes1 && hasRes2 && !hasRes3 && postScaleMode == 2 && applyLeakyRelu) {
    conv1dEpilogueTileSpecF32_<true, true, true, false, 2, true>(
        srcPanel, srcRowStride, outBatch, biasPtr, resBatch1, resBatch2, nullptr, oW, ocBegin, ocEnd, t0, tw, postScaleVal, leakyAlpha);
    return;
  } else if (hasBias && hasRes1 && hasRes2 && !hasRes3 && postScaleMode == 2 && !applyLeakyRelu) {
    conv1dEpilogueTileSpecF32_<true, true, true, false, 2, false>(
        srcPanel, srcRowStride, outBatch, biasPtr, resBatch1, resBatch2, nullptr, oW, ocBegin, ocEnd, t0, tw, postScaleVal, 0.0f);
    return;
  } else if (hasBias && hasRes1 && hasRes2 && hasRes3 && postScaleMode == 2 && applyLeakyRelu) {
    conv1dEpilogueTileSpecF32_<true, true, true, true, 2, true>(
        srcPanel, srcRowStride, outBatch, biasPtr, resBatch1, resBatch2, resBatch3, oW, ocBegin, ocEnd, t0, tw, postScaleVal, leakyAlpha);
    return;
  } else if (hasBias && hasRes1 && hasRes2 && hasRes3 && postScaleMode == 1 && applyLeakyRelu) {
    conv1dEpilogueTileSpecF32_<true, true, true, true, 1, true>(
        srcPanel, srcRowStride, outBatch, biasPtr, resBatch1, resBatch2, resBatch3, oW, ocBegin, ocEnd, t0, tw, postScaleVal, leakyAlpha);
    return;
  } else if (hasBias && hasRes1 && !hasRes2 && !hasRes3 && postScaleMode == 2 && applyLeakyRelu) {
    conv1dEpilogueTileSpecF32_<true, true, false, false, 2, true>(
        srcPanel, srcRowStride, outBatch, biasPtr, resBatch1, nullptr, nullptr, oW, ocBegin, ocEnd, t0, tw, postScaleVal, leakyAlpha);
    return;
  } else if (hasBias && hasRes1 && !hasRes2 && !hasRes3 && postScaleMode == 2 && !applyLeakyRelu) {
    conv1dEpilogueTileSpecF32_<true, true, false, false, 2, false>(
        srcPanel, srcRowStride, outBatch, biasPtr, resBatch1, nullptr, nullptr, oW, ocBegin, ocEnd, t0, tw, postScaleVal, 0.0f);
    return;
  } else if (hasBias && hasRes1 && !hasRes2 && !hasRes3 && postScaleMode == 1 && !applyLeakyRelu) {
    conv1dEpilogueTileSpecF32_<true, true, false, false, 1, false>(
        srcPanel, srcRowStride, outBatch, biasPtr, resBatch1, nullptr, nullptr, oW, ocBegin, ocEnd, t0, tw, postScaleVal, 0.0f);
    return;
  }

  // General fallback for all remaining combinations (still exact & SIMD-friendly).
  for (LongType oc = ocBegin; oc < ocEnd; ++oc) {
    float* dstRow = outBatch + oc * oW + t0;
    const float* srcRow = (srcPanel != nullptr) ? (srcPanel + (oc - ocBegin) * srcRowStride) : dstRow;
    const float bv = hasBias ? biasPtr[oc] : 0.0f;
    const float* r1 = hasRes1 ? (resBatch1 + oc * oW + t0) : nullptr;
    const float* r2 = hasRes2 ? (resBatch2 + oc * oW + t0) : nullptr;
    const float* r3 = hasRes3 ? (resBatch3 + oc * oW + t0) : nullptr;
    PRAGMA_OMP_SIMD
    for (LongType j = 0; j < tw; ++j) {
      float v = hasBias ? (srcRow[j] + bv) : srcRow[j];
      if (r1 != nullptr) v += r1[j];
      if (r2 != nullptr) v += r2[j];
      if (r3 != nullptr) v += r3[j];
      if (postScaleMode == 1) v *= postScaleVal;
      else if (postScaleMode == 2) v /= postScaleVal;
      if (applyLeakyRelu && v < 0.0f) v = (leakyAlpha == 0.0f) ? 0.0f : (v * leakyAlpha);
      dstRow[j] = v;
    }
  }
}

static inline void applyBiasAndResidualTileF32(float* outBatch, const float* biasPtr, const float* resBatch,
                                               LongType oW, LongType ocBegin, LongType ocEnd, LongType t0,
                                               LongType tw, bool applyLeakyRelu = false, float leakyAlpha = 0.0f,
                                               int postScaleMode = 0, float postScaleVal = 1.0f,
                                               const float* resBatch2 = nullptr, const float* resBatch3 = nullptr) {
  conv1dEpilogueTileDispatchF32_(nullptr, 0, outBatch, biasPtr, resBatch, oW, ocBegin, ocEnd, t0, tw,
                                 applyLeakyRelu, leakyAlpha, postScaleMode, postScaleVal, resBatch2, resBatch3);
}

static inline void resolveConv1dWeightAxes(int weightLayout, int& axOc, int& axIc, int& axKw) {
  if (weightLayout == 0) {
    axKw = 0;
    axIc = 1;
    axOc = 2;
  } else if (weightLayout == 1) {
    axOc = 0;
    axIc = 1;
    axKw = 2;
  } else {
    axOc = 0;
    axKw = 1;
    axIc = 2;
  }
}

// Wave 131 CPU: Constant-weight dense-NCW pointwise (kW=1, sW=1, dW=1, pW=0) conv1ds eligible for Path 2A's
// cached-weight, zero-B-pack direct 4x24 AVX2+FMA / 4x16 NEON engine (e.g. Piper Flow [192,445]->[384,445] k=1,
// Piper Encoder dense k=1, Kokoro [1090/514,63]->[1024,63] k=1). Keeps NWC views, small-oC (<16), and dynamic
// weights on fastSingleThreadSgemmF32.
static inline bool oneDnnConvPreferDirectPointwiseF32_(NDArray* w, LongType iC, LongType oC, LongType iW, LongType oW,
                                                       LongType kW, LongType sW, LongType pW, LongType dW,
                                                       bool xDenseNwcView, bool applyInputLeakyRelu) {
#if SD_FAST_CONV1D_HAS_ST_SGEMM && \
    (defined(__aarch64__) || ((defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))))
  if (applyInputLeakyRelu || xDenseNwcView || kW != 1 || sW != 1 || dW != 1 || pW != 0 || iW != oW) return false;
  if (iC < 16 || iC > 1280 || oC < 16 || oC > 1024 || oW < 48) return false;
  const uint64_t macs = static_cast<uint64_t>(oC) * static_cast<uint64_t>(iC) * static_cast<uint64_t>(oW);
  if (macs < 262144ULL) return false;
#if !defined(__aarch64__)
  if (!oneDnnConvCpuHasAvx2Fma()) return false;
#endif
  const DataBuffer* wBuf = w->dataBuffer();
  const bool wIsConst =
      (wBuf != nullptr &&
       (wBuf->isConstant || sd::graph::isSealedFrozenConstantBuffer(wBuf, wBuf->contentGeneration())));
  return wIsConst && oneDnnConvIsDenseContiguousOrPermuted(w);
#else
  (void)w;
  (void)iC;
  (void)oC;
  (void)iW;
  (void)oW;
  (void)kW;
  (void)sW;
  (void)pW;
  (void)dW;
  (void)xDenseNwcView;
  (void)applyInputLeakyRelu;
  return false;
#endif
}

bool tryRunOneDnnFast1dConvPointwiseF32Core(NDArray* x, NDArray* w, NDArray* bias, NDArray* residual, NDArray* z,
                                            LongType kW, LongType sW, LongType pW, LongType dW, bool channelsFirst,
                                            int weightLayout, bool applyLeakyRelu = false, float leakyAlpha = 0.0f,
                                            int postScaleMode = 0, float postScaleVal = 1.0f,
                                            NDArray* residual2 = nullptr, NDArray* residual3 = nullptr) {
  if (!channelsFirst || weightLayout < 0 || weightLayout > 2) return false;
  if (kW != 1 || sW != 1 || dW != 1 || pW != 0) return false;
  if (x == nullptr || w == nullptr || z == nullptr) return false;
  if (x->rankOf() != 3 || z->rankOf() != 3 || w->rankOf() != 3) return false;
  const LongType iW = x->sizeAt(2);
  const LongType oW = z->sizeAt(2);
  if (iW != oW || iW < 1) return false;
  if (x->dataType() != DataType::FLOAT32 || w->dataType() != DataType::FLOAT32 || z->dataType() != DataType::FLOAT32) {
    return false;
  }
  if (bias != nullptr && bias->dataType() != DataType::FLOAT32) return false;
  if (residual != nullptr &&
      (residual->dataType() != DataType::FLOAT32 || !oneDnnConvIsDenseC(residual) || !residual->isSameShape(z) ||
       residual->buffer() == z->buffer())) {
    return false;
  }
  if (residual2 != nullptr &&
      (residual2->dataType() != DataType::FLOAT32 || !oneDnnConvIsDenseC(residual2) || !residual2->isSameShape(z) ||
       residual2->buffer() == z->buffer())) {
    return false;
  }
  if (residual3 != nullptr &&
      (residual3->dataType() != DataType::FLOAT32 || !oneDnnConvIsDenseC(residual3) || !residual3->isSameShape(z) ||
       residual3->buffer() == z->buffer())) {
    return false;
  }
  const LongType bS = x->sizeAt(0);
  const LongType iC = x->sizeAt(1);
  const LongType oC = z->sizeAt(1);
  if (bS < 1 || iC < 1 || oC < 1 || z->sizeAt(0) != bS) return false;
  if (x->lengthOf() != bS * iC * iW || z->lengthOf() != bS * oC * oW) return false;
  if (bias != nullptr && bias->lengthOf() != oC) return false;

  const bool xDenseNcw = oneDnnConvIsDenseC(x);
  // Zero-copy NWC-permuted view (e.g. Piper encoder LayerNorm [B, W, C] -> permute(0, 2, 1) -> [B, C, W]
  // with strides [C*W, 1, C]): B_logical[iC, oW] is col-major = row-major [oW, iC], handled directly via transB='T'.
  const bool xDenseNwcView = !xDenseNcw && !x->hasPaddedBuffer() &&
                             (iC == 1 || x->strideAt(1) == 1) &&
                             (iW == 1 || x->strideAt(2) == iC) &&
                             (bS == 1 || x->strideAt(0) == iC * iW);
  if ((!xDenseNcw && !xDenseNwcView) || w->hasPaddedBuffer() || !oneDnnConvIsDenseC(z)) return false;
  if (bias != nullptr && !oneDnnConvIsDenseC(bias)) return false;
  if (x->buffer() == z->buffer()) return false;
  if (oneDnnConvPreferDirectPointwiseF32_(w, iC, oC, iW, oW, kW, sW, pW, dW, xDenseNwcView, false)) {
    return false;  // Hand off to Path 2A zero-B-pack cached-weight direct 4x24 AVX2 / 4x16 NEON.
  }
  const char transB = xDenseNwcView ? 'T' : 'N';
  const LongType ldb = xDenseNwcView ? iC : iW;
  const LongType inColStep = xDenseNwcView ? iC : 1;

  int axOc = 0, axIc = 1, axKw = 2;
  resolveConv1dWeightAxes(weightLayout, axOc, axIc, axKw);
  if (w->sizeAt(axOc) != oC || w->sizeAt(axIc) != iC || w->sizeAt(axKw) != 1) return false;
  if (w->lengthOf() != oC * iC) return false;

  const LongType sOc = w->strideAt(axOc);
  const LongType sIc = w->strideAt(axIc);
  const LongType sKw = w->strideAt(axKw);
  if (sOc < 0 || sIc < 0 || sKw < 0) return false;

  const float* wRaw = static_cast<const float*>(w->bufferWithOffset(0));
  const bool isRowMajorOcIc = (iC == 1 || sIc == 1) && (oC == 1 || sOc == iC);
  const bool isColMajorOcIc = (oC == 1 || sOc == 1) && (iC == 1 || sIc == oC);
  char transA = 'N';
  LongType lda = iC;
  const float* wPtrA = nullptr;
  std::vector<float> transientPackedW;
  if (isRowMajorOcIc) {
    transA = 'N';
    lda = iC;
    wPtrA = wRaw;
  } else if (isColMajorOcIc) {
    transA = 'T';
    lda = oC;
    wPtrA = wRaw;
  } else if (oneDnnConvIsDenseContiguousOrPermuted(w)) {
    transA = 'N';
    lda = iC;
    wPtrA = oneDnnConv1dTapWeightCache().getOrPack(wRaw, w->dataBuffer(), iC, oC, 1, sOc, sIc, sKw);
  } else {
    transA = 'N';
    lda = iC;
    OneDnnConv1dTapWeightCache::packTaps(wRaw, iC, oC, 1, sOc, sIc, sKw, transientPackedW);
    wPtrA = transientPackedW.data();
  }

  const float* inBase = static_cast<const float*>(x->bufferWithOffset(0));
  const float* biasPtr = bias != nullptr ? static_cast<const float*>(bias->bufferWithOffset(0)) : nullptr;
  const float* resBase = residual != nullptr ? static_cast<const float*>(residual->bufferWithOffset(0)) : nullptr;
  const float* resBase2 = residual2 != nullptr ? static_cast<const float*>(residual2->bufferWithOffset(0)) : nullptr;
  const float* resBase3 = residual3 != nullptr ? static_cast<const float*>(residual3->bufferWithOffset(0)) : nullptr;
  float* outBase = static_cast<float*>(z->bufferWithOffset(0));

  const LongType inBatchStride = iC * iW;
  const LongType outBatchStride = oC * oW;

#if SD_FAST_CONV1D_HAS_ST_SGEMM
  const int maxWide = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int maxThreads = std::min(maxWide, envMax);
  const uint64_t macs =
      static_cast<uint64_t>(oC) * static_cast<uint64_t>(iC) * static_cast<uint64_t>(oW);
  const bool splitWidth = (oW >= 1024) || (oW >= 256 && oC < 128);
  int nOcTiles = 1;
  int nWTiles = 1;
  if (macs >= 65536ULL) {
    if (splitWidth) {
      nWTiles = std::max(1, std::min(maxThreads, static_cast<int>(std::max<LongType>(1, oW / 64))));
    } else {
      nOcTiles = std::max(1, std::min(maxThreads, static_cast<int>(std::max<LongType>(1, oC / 16))));
      // 2D (oC x oW) tiling when oW >= 96 and input B >= 128 KB: maximizes thread utilization
      // (e.g. Piper [1,192,256]->[1,192,256] 12x1 -> 4x4=16T) and cuts redundant B-packing by wt-fold
      // while increasing M-reuse per packed B-panel (e.g. Kokoro [1,1090,126]->[1,512,126] 16x1 -> 8x2).
      const size_t inBytes = static_cast<size_t>(iC) * static_cast<size_t>(oW) * sizeof(float);
      if (maxThreads >= 4 && oW >= 96 && oC >= 64 && macs >= 262144ULL && inBytes >= 131072ULL) {
        const int maxWTiles = static_cast<int>(std::min<LongType>(4, (oW + 15) / 64));
        int bestWTiles = 1;
        int bestOcTiles = nOcTiles;
        int bestTotal = nOcTiles;
        for (int wt = 2; wt <= maxWTiles; ++wt) {
          if (wt > maxThreads) break;
          const int maxOcByThreads = maxThreads / wt;
          const int maxOcByMinRows = static_cast<int>(std::max<LongType>(1, oC / 32));
          const int oct = std::max(1, std::min(maxOcByThreads, maxOcByMinRows));
          const int tot = oct * wt;
          if (tot > bestTotal || (tot == bestTotal && oct < bestOcTiles)) {
            bestTotal = tot;
            bestWTiles = wt;
            bestOcTiles = oct;
          }
        }
        nWTiles = bestWTiles;
        nOcTiles = bestOcTiles;
      }
    }
  }
  const int nTasks = nOcTiles * nWTiles;

  for (LongType b = 0; b < bS; ++b) {
    const float* inBatch = inBase + b * inBatchStride;
    const float* resBatch = resBase != nullptr ? (resBase + b * outBatchStride) : nullptr;
    const float* resBatch2 = resBase2 != nullptr ? (resBase2 + b * outBatchStride) : nullptr;
    const float* resBatch3 = resBase3 != nullptr ? (resBase3 + b * outBatchStride) : nullptr;
    float* outBatch = outBase + b * outBatchStride;
    std::atomic<bool> failed{false};

    auto runTileRange = [&](LongType ocBegin, LongType ocEnd, LongType wBegin, LongType wEnd) {
      const LongType ocLen = ocEnd - ocBegin;
      const LongType wLen = wEnd - wBegin;
      const float* wSlice = (transA == 'N') ? (wPtrA + ocBegin * iC) : (wPtrA + ocBegin);
      if (!sd::detail::fastSingleThreadSgemmF32(transA, transB, ocLen, wLen, iC, 1.0f, wSlice, lda,
                                                inBatch + wBegin * inColStep, ldb, 0.0f,
                                                outBatch + ocBegin * oW + wBegin, oW)) {
        failed.store(true, std::memory_order_relaxed);
        return;
      }
      applyBiasAndResidualTileF32(outBatch, biasPtr, resBatch, oW, ocBegin, ocEnd, wBegin, wLen, applyLeakyRelu,
                                  leakyAlpha, postScaleMode, postScaleVal, resBatch2, resBatch3);
    };

    bool ranParallel = false;
    if (nTasks > 1) {
      struct PwTileCtx {
        decltype(runTileRange)* fn;
        LongType oC;
        LongType oW;
        int nOcTiles;
        int nWTiles;
      } ctx{&runTileRange, oC, oW, nOcTiles, nWTiles};
      auto taskFn = [](int tid, void* vctx) {
        auto* c = static_cast<PwTileCtx*>(vctx);
        const int ocTid = tid / c->nWTiles;
        const int wTid = tid % c->nWTiles;
        const LongType cb = (static_cast<LongType>(ocTid) * c->oC) / c->nOcTiles;
        const LongType ce = (static_cast<LongType>(ocTid + 1) * c->oC) / c->nOcTiles;
        const LongType nBlocks16 = (c->oW + 15) / 16;
        const LongType wb =
            (wTid == 0) ? 0
                        : ((c->nWTiles <= 4 && nBlocks16 >= c->nWTiles)
                               ? std::min<LongType>(c->oW, ((static_cast<LongType>(wTid) * nBlocks16) / c->nWTiles) * 16)
                               : ((static_cast<LongType>(wTid) * c->oW) / c->nWTiles));
        const LongType we =
            (wTid + 1 == c->nWTiles)
                ? c->oW
                : ((c->nWTiles <= 4 && nBlocks16 >= c->nWTiles)
                       ? std::min<LongType>(c->oW, ((static_cast<LongType>(wTid + 1) * nBlocks16) / c->nWTiles) * 16)
                       : ((static_cast<LongType>(wTid + 1) * c->oW) / c->nWTiles));
        if (cb < ce && wb < we) (*(c->fn))(cb, ce, wb, we);
      };
      ranParallel = (macs >= 8000000ULL) ? sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx)
                                         : sd::detail::tryRunCpuDecodeSpinTasks(nTasks, taskFn, &ctx);
    }
    if (!ranParallel) {
      runTileRange(0, oC, 0, oW);
    }
    if (failed.load(std::memory_order_relaxed)) {
      THROW_EXCEPTION("could not execute fast 1D pointwise conv SGEMM");
    }
  }
#elif defined(HAVE_ONEDNN) && HAVE_ONEDNN
  for (LongType b = 0; b < bS; ++b) {
    const float* inBatch = inBase + b * inBatchStride;
    const float* resBatch = resBase != nullptr ? (resBase + b * outBatchStride) : nullptr;
    const float* resBatch2 = resBase2 != nullptr ? (resBase2 + b * outBatchStride) : nullptr;
    const float* resBatch3 = resBase3 != nullptr ? (resBase3 + b * outBatchStride) : nullptr;
    float* outBatch = outBase + b * outBatchStride;
    const dnnl_status_t gemmSt =
        dnnl_sgemm(transA, transB, static_cast<dnnl_dim_t>(oC), static_cast<dnnl_dim_t>(oW),
                   static_cast<dnnl_dim_t>(iC), 1.0f, wPtrA, static_cast<dnnl_dim_t>(lda), inBatch, static_cast<dnnl_dim_t>(ldb), 0.0f,
                   outBatch, static_cast<dnnl_dim_t>(oW));
    if (gemmSt != dnnl_success) throw dnnl::error(gemmSt, "could not execute oneDNN 1D pointwise conv SGEMM");
    if (biasPtr != nullptr || resBatch != nullptr || resBatch2 != nullptr || resBatch3 != nullptr ||
        applyLeakyRelu || postScaleMode != 0) {
      oneDnnDeconv1dParallel(oC, outBatchStride, [&](LongType ocStart, LongType ocEnd) {
        applyBiasAndResidualTileF32(outBatch, biasPtr, resBatch, oW, ocStart, ocEnd, 0, oW, applyLeakyRelu, leakyAlpha,
                                    postScaleMode, postScaleVal, resBatch2, resBatch3);
      });
    }
  }
#else
  (void)inBase;
  (void)biasPtr;
  (void)resBase;
  (void)resBase2;
  (void)resBase3;
  (void)outBase;
  (void)wPtrA;
  (void)lda;
  (void)ldb;
  (void)inColStep;
  (void)inBatchStride;
  (void)outBatchStride;
  return false;
#endif
  return true;
}

#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
bool tryRunOneDnnFast1dConvF32(const WindowRegion& region, NDArray* x, NDArray* w, NDArray* bias, NDArray* z) {
  if (!region.channelsFirst || region.spatial != 1) return false;
  return tryRunOneDnnFast1dConvPointwiseF32Core(x, w, bias, /*residual=*/nullptr, z, region.kernel[0],
                                                region.strides[0], region.padsBegin[0], region.dilations[0],
                                                region.channelsFirst, region.weightLayout);
}
#endif

#if SD_FAST_CONV1D_HAS_ST_SGEMM
// Zero-reorder, zero-JIT spin-pool SGEMM for 1D FP32 NCW stride-1 convolutions
// (Piper VITS / WaveNet flow + HiFi-GAN vocoder and Kokoro decoder / ISTFTNet vocoder):
// - Short/medium width (8 <= oW < 512, oC >= 64): zero-pack [oC, iC*kW] im2col + oC-parallel single SGEMM
//   (eliminates 350-400 us weight hashing + ncw<->nwc reorders + TBB wakeup on Kokoro decoder & Piper WaveNet).
// - Small-channel wide dilated (iC <= 64, oC <= 64, kW >= 3, oW >= 2048): L2-tiled contiguous im2col +
//   single beta=0 SGEMM per tile (eliminates 64-page L1 dTLB thrashing & kW-fold C read-modify-writes on Piper).
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static __attribute__((target("avx2"))) void applyInputLeakyReluSliceAvx2F32(
    const float* src, float* dst, LongType len, float alpha) {
  const __m256 vZero = _mm256_setzero_ps();
  const __m256 vAlpha = _mm256_set1_ps(alpha);
  LongType j = 0;
  for (; j + 32 <= len; j += 32) {
    const __m256 x0 = _mm256_loadu_ps(src + j);
    const __m256 x1 = _mm256_loadu_ps(src + j + 8);
    const __m256 x2 = _mm256_loadu_ps(src + j + 16);
    const __m256 x3 = _mm256_loadu_ps(src + j + 24);
    _mm256_storeu_ps(dst + j, _mm256_blendv_ps(x0, _mm256_mul_ps(x0, vAlpha), _mm256_cmp_ps(x0, vZero, _CMP_LT_OQ)));
    _mm256_storeu_ps(dst + j + 8, _mm256_blendv_ps(x1, _mm256_mul_ps(x1, vAlpha), _mm256_cmp_ps(x1, vZero, _CMP_LT_OQ)));
    _mm256_storeu_ps(dst + j + 16, _mm256_blendv_ps(x2, _mm256_mul_ps(x2, vAlpha), _mm256_cmp_ps(x2, vZero, _CMP_LT_OQ)));
    _mm256_storeu_ps(dst + j + 24, _mm256_blendv_ps(x3, _mm256_mul_ps(x3, vAlpha), _mm256_cmp_ps(x3, vZero, _CMP_LT_OQ)));
  }
  for (; j + 8 <= len; j += 8) {
    const __m256 xv = _mm256_loadu_ps(src + j);
    _mm256_storeu_ps(dst + j, _mm256_blendv_ps(xv, _mm256_mul_ps(xv, vAlpha), _mm256_cmp_ps(xv, vZero, _CMP_LT_OQ)));
  }
  for (; j < len; ++j) {
    const float v = src[j];
    dst[j] = (v < 0.0f) ? (v * alpha) : v;
  }
}
#elif defined(__aarch64__)
static inline void applyInputLeakyReluSliceNeonF32(
    const float* src, float* dst, LongType len, float alpha) {
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  const float32x4_t vAlpha = vdupq_n_f32(alpha);
  LongType j = 0;
  for (; j + 16 <= len; j += 16) {
    const float32x4_t x0 = vld1q_f32(src + j);
    const float32x4_t x1 = vld1q_f32(src + j + 4);
    const float32x4_t x2 = vld1q_f32(src + j + 8);
    const float32x4_t x3 = vld1q_f32(src + j + 12);
    vst1q_f32(dst + j, vbslq_f32(vcltq_f32(x0, vZero), vmulq_f32(x0, vAlpha), x0));
    vst1q_f32(dst + j + 4, vbslq_f32(vcltq_f32(x1, vZero), vmulq_f32(x1, vAlpha), x1));
    vst1q_f32(dst + j + 8, vbslq_f32(vcltq_f32(x2, vZero), vmulq_f32(x2, vAlpha), x2));
    vst1q_f32(dst + j + 12, vbslq_f32(vcltq_f32(x3, vZero), vmulq_f32(x3, vAlpha), x3));
  }
  for (; j + 4 <= len; j += 4) {
    const float32x4_t xv = vld1q_f32(src + j);
    vst1q_f32(dst + j, vbslq_f32(vcltq_f32(xv, vZero), vmulq_f32(xv, vAlpha), xv));
  }
  for (; j < len; ++j) {
    const float v = src[j];
    dst[j] = (v < 0.0f) ? (v * alpha) : v;
  }
}
#endif

static void applyInputLeakyReluSliceF32(const float* src, float* dst, LongType len, float alpha) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  static const bool useAvx2 = __builtin_cpu_supports("avx2");
  if (useAvx2) {
    applyInputLeakyReluSliceAvx2F32(src, dst, len, alpha);
    return;
  }
#elif defined(__aarch64__)
  applyInputLeakyReluSliceNeonF32(src, dst, len, alpha);
  return;
#endif
  PRAGMA_OMP_SIMD
  for (LongType j = 0; j < len; ++j) {
    const float v = src[j];
    dst[j] = (v < 0.0f) ? (v * alpha) : v;
  }
}

static void scatterPanelWithBiasResidualLeakyF32(const float* __restrict cPanel, float* __restrict outBatch,
                                                 const float* __restrict biasPtr, const float* __restrict resBatch,
                                                 LongType oW, LongType ocBegin, LongType ocEnd, LongType t0,
                                                 LongType tw, bool applyLeakyRelu, float leakyAlpha,
                                                 int postScaleMode = 0, float postScaleVal = 1.0f,
                                                 const float* __restrict resBatch2 = nullptr,
                                                 const float* __restrict resBatch3 = nullptr) {
  conv1dEpilogueTileDispatchF32_(cPanel, tw, outBatch, biasPtr, resBatch, oW, ocBegin, ocEnd, t0, tw,
                                 applyLeakyRelu, leakyAlpha, postScaleMode, postScaleVal, resBatch2, resBatch3);
}

// - Wide high-channel (oW >= 512): L2-tiled kW-tap SGEMM across oW.
// All 3 paths fuse bias + optional residual add directly inside the L1/L2-hot tile epilogue;
// Paths 2 & 3 also support an optional L1/L2-hot input LeakyReLU prologue.
bool tryRunOneDnnFast1dConvS1F32Core(NDArray* x, NDArray* w, NDArray* bias, NDArray* residual, NDArray* z,
                                     LongType kW, LongType sW, LongType pW, LongType dW, bool channelsFirst,
                                     int weightLayout, bool applyLeakyRelu = false, float leakyAlpha = 0.0f,
                                     bool applyInputLeakyRelu = false, float inputLeakyAlpha = 0.0f,
                                     int postScaleMode = 0, float postScaleVal = 1.0f,
                                     NDArray* residual2 = nullptr, NDArray* residual3 = nullptr) {
  if (!channelsFirst || weightLayout < 0 || weightLayout > 2) return false;
  if (x == nullptr || w == nullptr || z == nullptr) return false;
  if (x->rankOf() != 3 || z->rankOf() != 3 || w->rankOf() != 3) return false;
  const LongType iW = x->sizeAt(2);
  const LongType oW = z->sizeAt(2);
  if (sW < 1 || kW < 1 || kW > 15 || dW < 1 || pW < 0 || iW < 1 || oW < 8) return false;
  if (x->dataType() != DataType::FLOAT32 || w->dataType() != DataType::FLOAT32 || z->dataType() != DataType::FLOAT32) {
    return false;
  }
  if (bias != nullptr && bias->dataType() != DataType::FLOAT32) return false;
  if (residual != nullptr &&
      (residual->dataType() != DataType::FLOAT32 || !oneDnnConvIsDenseC(residual) || !residual->isSameShape(z) ||
       residual->buffer() == z->buffer())) {
    return false;
  }
  if (residual2 != nullptr &&
      (residual2->dataType() != DataType::FLOAT32 || !oneDnnConvIsDenseC(residual2) || !residual2->isSameShape(z) ||
       residual2->buffer() == z->buffer())) {
    return false;
  }
  if (residual3 != nullptr &&
      (residual3->dataType() != DataType::FLOAT32 || !oneDnnConvIsDenseC(residual3) || !residual3->isSameShape(z) ||
       residual3->buffer() == z->buffer())) {
    return false;
  }
  const bool xDenseC = oneDnnConvIsDenseC(x);
  bool xDenseNwcView = false;
  if (!xDenseC && x->rankOf() == 3 && !x->hasPaddedBuffer()) {
    const LongType* xSt = x->stridesOf();
    const LongType bS0 = x->sizeAt(0);
    const LongType iC0 = x->sizeAt(1);
    const LongType iW0 = x->sizeAt(2);
    xDenseNwcView = (xSt[1] == 1 && (iW0 == 1 || xSt[2] == iC0) && (bS0 == 1 || xSt[0] == iC0 * iW0));
  }
  if ((!xDenseC && !xDenseNwcView) || w->hasPaddedBuffer() || !oneDnnConvIsDenseC(z)) return false;
  if (bias != nullptr && !oneDnnConvIsDenseC(bias)) return false;
  if (x->buffer() == z->buffer()) return false;

  const LongType bS = x->sizeAt(0);
  const LongType iC = x->sizeAt(1);
  const LongType oC = z->sizeAt(1);
  if (bS < 1 || iC < 1 || oC < 1 || iC > 2048 || oC > 2048 || z->sizeAt(0) != bS) return false;
  if (x->lengthOf() != bS * iC * iW || z->lengthOf() != bS * oC * oW) return false;
  if (bias != nullptr && bias->lengthOf() != oC) return false;

  int axOc = 0, axIc = 1, axKw = 2;
  resolveConv1dWeightAxes(weightLayout, axOc, axIc, axKw);
  if (w->sizeAt(axOc) != oC || w->sizeAt(axIc) != iC || w->sizeAt(axKw) != kW) return false;
  if (w->lengthOf() != oC * iC * kW) return false;

  const LongType sOc = w->strideAt(axOc);
  const LongType sIc = w->strideAt(axIc);
  const LongType sKw = w->strideAt(axKw);
  if (sOc < 0 || sIc < 0 || sKw < 0) return false;

  const LongType Kfull = iC * kW;
  const bool isContigOcIcKw =
      (kW == 1 || sKw == 1) && (iC == 1 || sIc == kW) && (oC == 1 || sOc == Kfull);

  const int maxWide = std::max(1, sd::detail::cpuWideSpinPoolMaxThreads());
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int maxThreads = std::min(maxWide, envMax);

  const uint64_t macs =
      static_cast<uint64_t>(oC) * static_cast<uint64_t>(iC) * static_cast<uint64_t>(kW) * static_cast<uint64_t>(oW);
  const size_t im2colBytes = static_cast<size_t>(Kfull) * static_cast<size_t>(oW) * sizeof(float);
  // Prefer oC-parallel single-SGEMM im2col whenever oW is below 512 OR when oW cannot saturate
  // all wide-pool threads in Path 3 (oW / 64 < maxThreads) with contiguous [oC,iC,kW] weights
  // and <= 4 MB im2col scratch (e.g. Piper WaveNet Flow oW=526 on 16-core x86_64: 16T vs 8T).
  // On 4-core Pi 4B (maxThreads=4), maxThreads*64=256 < 512 so oW>=512 stays on zero-im2col Path 3.
  // Strided downsampling conv1d (sW > 1, e.g. Kokoro's k=12 s=6 iC=22 oC=256 oW=1260..1620
  // and k=3 s=2 iC=1 oC=1): route exclusively through zero-pack im2col + single SGEMM when
  // weights are contiguous [oC, iC, kW] and im2col fits within 4 MB, eliminating all brg_conv_fwd
  // JIT builds and ncw<->nwc reorders.
  if (applyInputLeakyRelu && (sW != 1 || xDenseNwcView || (kW - 1) * dW > 512)) {
    return false;
  }
  const bool stridedIm2ColPath =
      !applyInputLeakyRelu && (sW > 1) && isContigOcIcKw && im2colBytes <= 4ULL * 1024ULL * 1024ULL && oW <= 4096;
#if defined(__aarch64__) || ((defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64)))
  const DataBuffer* wBufDirect = w->dataBuffer();
  const bool wIsConstDirect =
      (wBufDirect != nullptr &&
       (wBufDirect->isConstant ||
        sd::graph::isSealedFrozenConstantBuffer(wBufDirect, wBufDirect->contentGeneration())));
  const size_t llcBytesRoute = sd::detail::cpuLastLevelCacheBytes();
  // Wave 125 + Wave 139 CPU: Route constant-weight medium-width stride-1 conv1ds (oW in [48, 1024),
  // e.g. Piper Flow [192,457]->[384,457] k=5, Piper FFN [192,256]<->[768,256] k=3, Kokoro decoder
  // [1024/1090,63]->[1024,63] k=3 & [512/1090,126]->[512,126] k=3) through Path 2A's ic-blocked
  // zero-im2col, zero-A/B-pack direct 4x24 AVX2+FMA / 4x16 NEON multi-tap kernel (including ARM64
  // small-LLC Pi 4B using shared-L2 oC-first tiling).
  const bool preferDirectMediumConv1d =
      !applyInputLeakyRelu && (sW == 1) && !xDenseNwcView && wIsConstDirect &&
#if !defined(__aarch64__)
      (llcBytesRoute > 2ULL * 1024ULL * 1024ULL) &&
      oneDnnConvCpuHasAvx2Fma() &&
#endif
      (kW >= 3 && kW <= 15) && (iC >= 16 && iC <= 1280) && (oC >= 64 && oC <= 1024) &&
      (oW >= 48 && oW < 1024) && (macs >= 2097152ULL) &&
      oneDnnConvIsDenseContiguousOrPermuted(w);
#else
  const bool preferDirectMediumConv1d = false;
#endif
  const bool preferDirectPointwiseConv1d =
      oneDnnConvPreferDirectPointwiseF32_(w, iC, oC, iW, oW, kW, sW, pW, dW, xDenseNwcView, applyInputLeakyRelu);
  if (kW == 1 && !preferDirectPointwiseConv1d) return false;
  const bool preferZeroPackChannelParallel =
      !applyInputLeakyRelu && !preferDirectMediumConv1d && !preferDirectPointwiseConv1d &&
      (stridedIm2ColPath ||
       ((sW == 1) && isContigOcIcKw && oW <= 1024 && oC >= 64 && macs >= 262144ULL &&
        im2colBytes <= 4ULL * 1024ULL * 1024ULL &&
        (xDenseNwcView || oW < 512 || oW < static_cast<LongType>(maxThreads) * 64)));
  const bool widePath =
      preferDirectPointwiseConv1d || preferDirectMediumConv1d ||
      (sW == 1 && !xDenseNwcView && !preferZeroPackChannelParallel && oW >= 512 && iC <= 512 && oC <= 512);
  const bool channelParallelPath =
      !applyInputLeakyRelu && (kW > 1) &&
      (preferZeroPackChannelParallel ||
       (sW == 1 && !xDenseNwcView && !widePath && oW <= 1024 && oC >= 64 && macs >= 262144ULL));
  if (!widePath && !channelParallelPath) return false;

  const float* wRaw = static_cast<const float*>(w->bufferWithOffset(0));
  const float* inBase = static_cast<const float*>(x->bufferWithOffset(0));
  const float* biasPtr = bias != nullptr ? static_cast<const float*>(bias->bufferWithOffset(0)) : nullptr;
  const float* resBase = residual != nullptr ? static_cast<const float*>(residual->bufferWithOffset(0)) : nullptr;
  const float* resBase2 = residual2 != nullptr ? static_cast<const float*>(residual2->bufferWithOffset(0)) : nullptr;
  const float* resBase3 = residual3 != nullptr ? static_cast<const float*>(residual3->bufferWithOffset(0)) : nullptr;
  float* outBase = static_cast<float*>(z->bufferWithOffset(0));

  const LongType inBatchStride = iC * iW;
  const LongType outBatchStride = oC * oW;

  // Path 1: Short/medium width, high channel count (Kokoro decoder & Piper WaveNet flow).
  // When weights are ONNX contiguous [oC, iC, kW], im2col + oC-parallel single SGEMM reads wRaw
  // zero-copy with ZERO weight packing and ZERO weight hashing!
  if (channelParallelPath) {
    // Pad multiples of 64 floats (256B/512B/1KB/2KB/4KB, e.g. Piper oW=256) by +16 floats (64B)
    // to eliminate L1D 4K-aliasing without inflating small odd widths (e.g. Kokoro oW=63: +27% bloat).
    const LongType im2colStride = ((oW & 63) == 0) ? (oW + 16) : oW;
    const size_t im2colElems = static_cast<size_t>(Kfull) * static_cast<size_t>(im2colStride);
    const bool useZeroPackIm2Col =
        isContigOcIcKw && (im2colElems * sizeof(float) <= 4ULL * 1024ULL * 1024ULL);
    if (useZeroPackIm2Col) {
      // 2D (oC x oW) tiling whenever oW >= 96 and im2col >= 512 KB: maximizes thread utilization and,
      // at equal thread count, prefers larger wt (smaller oct) to cut redundant B-packing by wt-fold
      // and raise M-reuse per packed B-panel (Kokoro [1,1090,126]->[1,512,126]: 16x1 -> 8x2;
      // Piper [1,192,256]->[1,768,256]: 16x1 -> 4x4; Piper [1,768,256]->[1,192,256]: 12x1 -> 4x4).
      const size_t im2colBytesPath1 = im2colElems * sizeof(float);
      int nWTiles = 1;
      int nOcTiles = std::max(1, std::min(maxThreads, static_cast<int>(std::max<LongType>(1, oC / 16))));
      if (maxThreads >= 4 && oW >= 96 && im2colBytesPath1 >= 512ULL * 1024ULL) {
        const int maxWTiles = static_cast<int>(std::min<LongType>(4, (oW + 15) / 64));
        int bestWTiles = 1;
        int bestOcTiles = nOcTiles;
        int bestTotal = nOcTiles;
        for (int wt = 2; wt <= maxWTiles; ++wt) {
          if (wt > maxThreads) break;
          const int maxOcByThreads = maxThreads / wt;
          const int maxOcByMinRows = static_cast<int>(std::max<LongType>(1, oC / 32));
          const int oct = std::max(1, std::min(maxOcByThreads, maxOcByMinRows));
          const int tot = oct * wt;
          if (tot > bestTotal || (tot == bestTotal && oct < bestOcTiles)) {
            bestTotal = tot;
            bestWTiles = wt;
            bestOcTiles = oct;
          }
        }
        nWTiles = bestWTiles;
        nOcTiles = bestOcTiles;
      }
      const int nGemmTasks = nOcTiles * nWTiles;

      // Wave 104 CPU: When sW == 1, dense NCW input, 2D tiled (nWTiles >= 2), and Kfull <= 1536 on
      // large-LLC CPUs (e.g. Piper [1,192,447]->[1,384,447] k=5 & [1,192,256]->[1,768,256] k=3),
      // build a private thread_local L2-resident bPanel + cPanel inside each SGEMM worker instead of
      // a two-barrier global bIm2Col pass: eliminates spin barrier #1, cross-CCX L3 coherence snoops,
      // and double outBatch writes while keeping bPanel + cPanel + packed A/B inside 512 KB private L2.
      const size_t llcBytesPath1 = sd::detail::cpuLastLevelCacheBytes();
      const bool useFusedLocalIm2Col =
          (sW == 1) && !xDenseNwcView && (nWTiles >= 2) && (Kfull <= 1536) &&
          (llcBytesPath1 > 2ULL * 1024ULL * 1024ULL);

      if (useFusedLocalIm2Col) {
        const LongType maxSpan = (kW - 1) * dW;
        constexpr LongType kMaxLocalSubW = 64;
        for (LongType b = 0; b < bS; ++b) {
          const float* inBatch = inBase + b * inBatchStride;
          const float* resBatch = resBase != nullptr ? (resBase + b * outBatchStride) : nullptr;
          const float* resBatch2 = resBase2 != nullptr ? (resBase2 + b * outBatchStride) : nullptr;
          const float* resBatch3 = resBase3 != nullptr ? (resBase3 + b * outBatchStride) : nullptr;
          float* outBatch = outBase + b * outBatchStride;
          std::atomic<bool> failed{false};

          auto runFusedTileRange = [&](LongType ocBegin, LongType ocEnd, LongType wBegin, LongType wEnd) {
            const LongType ocLen = ocEnd - ocBegin;
            const LongType wSpan = wEnd - wBegin;
            if (ocLen <= 0 || wSpan <= 0) return;
            static thread_local std::vector<float> s_localB;
            static thread_local std::vector<float> s_localC;
            const LongType nSub = (wSpan <= kMaxLocalSubW) ? 1 : ((wSpan + kMaxLocalSubW - 1) / kMaxLocalSubW);
            const LongType balSubW = std::max<LongType>(1, (wSpan + nSub - 1) / nSub);
            const float* wSlice = wRaw + ocBegin * Kfull;

            for (LongType t0 = wBegin; t0 < wEnd; t0 += balSubW) {
              const LongType tw = std::min<LongType>(balSubW, wEnd - t0);
              // 32B AVX2-aligned odd multiple of 8 floats: keeps tw=56 compact at 56 (215 KB vs 307 KB)
              // with a 128-row L1D set period (zero 4K-aliasing).
              LongType bStride = (tw + 7) & ~static_cast<LongType>(7);
              if ((bStride & 31) == 0) bStride += 8;
              const size_t bNeed = static_cast<size_t>(Kfull) * static_cast<size_t>(bStride);
              const size_t cNeed = static_cast<size_t>(ocLen) * static_cast<size_t>(tw);
              if (s_localB.size() < bNeed) s_localB.resize(bNeed);
              if (s_localC.size() < cNeed) s_localC.resize(cNeed);
              float* bPanel = s_localB.data();
              float* cPanel = s_localC.data();

              const bool interiorTile = (t0 >= pW) && (t0 + tw + maxSpan - pW <= iW);
              const size_t twBytes = static_cast<size_t>(tw) * sizeof(float);
              if (interiorTile) {
                for (LongType ic = 0; ic < iC; ++ic) {
                  const float* baseSrc = inBatch + ic * iW + (t0 - pW);
                  float* dstIc = bPanel + (ic * kW) * bStride;
                  for (LongType k = 0; k < kW; ++k) {
                    std::memcpy(dstIc + k * bStride, baseSrc + k * dW, twBytes);
                  }
                }
              } else {
                for (LongType ic = 0; ic < iC; ++ic) {
                  const float* inRow = inBatch + ic * iW;
                  for (LongType k = 0; k < kW; ++k) {
                    float* dstRow = bPanel + (ic * kW + k) * bStride;
                    const LongType shift = k * dW - pW;
                    const LongType cBegin = std::max<LongType>(t0, -shift);
                    const LongType cEnd = std::min<LongType>(t0 + tw, iW - shift);
                    if (cBegin >= cEnd) {
                      std::memset(dstRow, 0, twBytes);
                    } else {
                      const LongType lead = cBegin - t0;
                      const LongType len = cEnd - cBegin;
                      const LongType trail = (t0 + tw) - cEnd;
                      if (lead > 0) std::memset(dstRow, 0, static_cast<size_t>(lead) * sizeof(float));
                      std::memcpy(dstRow + lead, inRow + (cBegin + shift), static_cast<size_t>(len) * sizeof(float));
                      if (trail > 0) std::memset(dstRow + lead + len, 0, static_cast<size_t>(trail) * sizeof(float));
                    }
                  }
                }
              }

              if (!sd::detail::fastSingleThreadSgemmF32('N', 'N', ocLen, tw, Kfull, 1.0f, wSlice, Kfull,
                                                        bPanel, bStride, 0.0f, cPanel, tw)) {
                failed.store(true, std::memory_order_relaxed);
                return;
              }
              scatterPanelWithBiasResidualLeakyF32(cPanel, outBatch, biasPtr, resBatch, oW, ocBegin, ocEnd, t0, tw,
                                                   applyLeakyRelu, leakyAlpha, postScaleMode, postScaleVal, resBatch2,
                                                   resBatch3);
            }
          };

          bool ranPar = false;
          if (nGemmTasks > 1) {
            struct FusedGemmCtx {
              decltype(runFusedTileRange)* fn;
              LongType oC;
              LongType oW;
              int nOcTiles;
              int nWTiles;
            } gctx{&runFusedTileRange, oC, oW, nOcTiles, nWTiles};
            auto gemmFn = [](int tid, void* vctx) {
              auto* c = static_cast<FusedGemmCtx*>(vctx);
              const int ocTid = tid / c->nWTiles;
              const int wTid = tid % c->nWTiles;
              const LongType cb = (static_cast<LongType>(ocTid) * c->oC) / c->nOcTiles;
              const LongType ce = (static_cast<LongType>(ocTid + 1) * c->oC) / c->nOcTiles;
              const LongType nBlocks16 = (c->oW + 15) / 16;
              const LongType wb =
                  (wTid == 0) ? 0
                              : ((nBlocks16 >= c->nWTiles)
                                     ? std::min<LongType>(c->oW, ((static_cast<LongType>(wTid) * nBlocks16) / c->nWTiles) * 16)
                                     : ((static_cast<LongType>(wTid) * c->oW) / c->nWTiles));
              const LongType we =
                  (wTid + 1 == c->nWTiles)
                      ? c->oW
                      : ((nBlocks16 >= c->nWTiles)
                             ? std::min<LongType>(c->oW, ((static_cast<LongType>(wTid + 1) * nBlocks16) / c->nWTiles) * 16)
                             : ((static_cast<LongType>(wTid + 1) * c->oW) / c->nWTiles));
              if (cb < ce && wb < we) (*(c->fn))(cb, ce, wb, we);
            };
            ranPar = sd::detail::tryRunCpuWideSpinTasks(nGemmTasks, gemmFn, &gctx);
          }
          if (!ranPar) runFusedTileRange(0, oC, 0, oW);
          if (failed.load(std::memory_order_relaxed)) {
            THROW_EXCEPTION("could not execute fast 1D stride-1 fused-im2col conv SGEMM");
          }
        }
        return true;
      }

      static thread_local std::vector<float> s_im2colBuf;
      if (s_im2colBuf.size() < im2colElems) s_im2colBuf.resize(im2colElems);
      float* bIm2Col = s_im2colBuf.data();
      const int nIm2ColTasks = std::max(1, std::min(maxThreads, static_cast<int>(std::max<LongType>(1, iC / 16))));

      for (LongType b = 0; b < bS; ++b) {
        const float* inBatch = inBase + b * inBatchStride;
        const float* resBatch = resBase != nullptr ? (resBase + b * outBatchStride) : nullptr;
        const float* resBatch2 = resBase2 != nullptr ? (resBase2 + b * outBatchStride) : nullptr;
        const float* resBatch3 = resBase3 != nullptr ? (resBase3 + b * outBatchStride) : nullptr;
        float* outBatch = outBase + b * outBatchStride;

        auto fillIm2ColRange = [&](LongType icBegin, LongType icEnd) {
          for (LongType ic = icBegin; ic < icEnd; ++ic) {
            const float* inRow = inBatch + ic * iW;
            for (LongType k = 0; k < kW; ++k) {
              float* dstRow = bIm2Col + (ic * kW + k) * im2colStride;
              const LongType shift = k * dW - pW;
              const LongType cBegin =
                  (sW == 1) ? std::max<LongType>(0, -shift) : (shift >= 0 ? 0 : ((-shift + sW - 1) / sW));
              const LongType cEnd =
                  (sW == 1)
                      ? std::min<LongType>(oW, iW - shift)
                      : ((iW - 1 - shift < 0) ? 0 : std::min<LongType>(oW, (iW - 1 - shift) / sW + 1));
              if (cBegin >= cEnd) {
                std::memset(dstRow, 0, static_cast<size_t>(oW) * sizeof(float));
              } else {
                if (cBegin > 0) std::memset(dstRow, 0, static_cast<size_t>(cBegin) * sizeof(float));
                if (!xDenseNwcView && sW == 1) {
                  std::memcpy(dstRow + cBegin, inRow + (cBegin + shift),
                              static_cast<size_t>(cEnd - cBegin) * sizeof(float));
                } else if (!xDenseNwcView) {
                  for (LongType c = cBegin; c < cEnd; ++c) {
                    dstRow[c] = inRow[c * sW + shift];
                  }
                } else {
                  const float* nwcCol = inBatch + ic;
                  for (LongType c = cBegin; c < cEnd; ++c) {
                    dstRow[c] = nwcCol[(c * sW + shift) * iC];
                  }
                }
                if (cEnd < oW) std::memset(dstRow + cEnd, 0, static_cast<size_t>(oW - cEnd) * sizeof(float));
              }
            }
          }
        };

        bool filledPar = false;
        if (nIm2ColTasks > 1 && im2colElems >= 32768u) {
          struct FillCtx {
            decltype(fillIm2ColRange)* fn;
            LongType iC;
            int nTasks;
          } fctx{&fillIm2ColRange, iC, nIm2ColTasks};
          auto fillFn = [](int tid, void* vctx) {
            auto* c = static_cast<FillCtx*>(vctx);
            const LongType ib = (static_cast<LongType>(tid) * c->iC) / c->nTasks;
            const LongType ie = (static_cast<LongType>(tid + 1) * c->iC) / c->nTasks;
            if (ib < ie) (*(c->fn))(ib, ie);
          };
          filledPar = sd::detail::tryRunCpuWideSpinTasks(nIm2ColTasks, fillFn, &fctx);
        }
        if (!filledPar) fillIm2ColRange(0, iC);

        std::atomic<bool> failed{false};
        auto runTileRange = [&](LongType ocBegin, LongType ocEnd, LongType wBegin, LongType wEnd) {
          const LongType ocLen = ocEnd - ocBegin;
          const LongType wLen = wEnd - wBegin;
          if (!sd::detail::fastSingleThreadSgemmF32('N', 'N', ocLen, wLen, Kfull, 1.0f, wRaw + ocBegin * Kfull, Kfull,
                                                    bIm2Col + wBegin, im2colStride, 0.0f,
                                                    outBatch + ocBegin * oW + wBegin, oW)) {
            failed.store(true, std::memory_order_relaxed);
            return;
          }
          applyBiasAndResidualTileF32(outBatch, biasPtr, resBatch, oW, ocBegin, ocEnd, wBegin, wLen, applyLeakyRelu,
                                      leakyAlpha, postScaleMode, postScaleVal, resBatch2, resBatch3);
        };

        bool ranPar = false;
        if (nGemmTasks > 1) {
          struct GemmCtx {
            decltype(runTileRange)* fn;
            LongType oC;
            LongType oW;
            int nOcTiles;
            int nWTiles;
          } gctx{&runTileRange, oC, oW, nOcTiles, nWTiles};
          auto gemmFn = [](int tid, void* vctx) {
            auto* c = static_cast<GemmCtx*>(vctx);
            const int ocTid = tid / c->nWTiles;
            const int wTid = tid % c->nWTiles;
            const LongType cb = (static_cast<LongType>(ocTid) * c->oC) / c->nOcTiles;
            const LongType ce = (static_cast<LongType>(ocTid + 1) * c->oC) / c->nOcTiles;
            const LongType nBlocks16 = (c->oW + 15) / 16;
            const LongType wb =
                (wTid == 0) ? 0
                            : ((nBlocks16 >= c->nWTiles)
                                   ? std::min<LongType>(c->oW, ((static_cast<LongType>(wTid) * nBlocks16) / c->nWTiles) * 16)
                                   : ((static_cast<LongType>(wTid) * c->oW) / c->nWTiles));
            const LongType we =
                (wTid + 1 == c->nWTiles)
                    ? c->oW
                    : ((nBlocks16 >= c->nWTiles)
                           ? std::min<LongType>(c->oW, ((static_cast<LongType>(wTid + 1) * nBlocks16) / c->nWTiles) * 16)
                           : ((static_cast<LongType>(wTid + 1) * c->oW) / c->nWTiles));
            if (cb < ce && wb < we) (*(c->fn))(cb, ce, wb, we);
          };
          ranPar = sd::detail::tryRunCpuWideSpinTasks(nGemmTasks, gemmFn, &gctx);
        }
        if (!ranPar) runTileRange(0, oC, 0, oW);
        if (failed.load(std::memory_order_relaxed)) {
          THROW_EXCEPTION("could not execute fast 1D stride-1 im2col conv SGEMM");
        }
      }
      return true;
    }

    // Fallback for non-[oC,iC,kW] weights on short/medium width: oC-parallel kW-tap SGEMM.
    const LongType tapStride = oC * iC;
    const bool isTapRowMajor = (iC == 1 || sIc == 1) && (oC == 1 || sOc == iC) && (kW == 1 || sKw == tapStride);
    const bool isTapColMajor = (oC == 1 || sOc == 1) && (iC == 1 || sIc == oC) && (kW == 1 || sKw == tapStride);
    char transA = 'N';
    LongType lda = iC;
    const float* wPtrA = nullptr;
    std::vector<float> transientPackedW;
    if (isTapRowMajor) {
      wPtrA = wRaw;
    } else if (isTapColMajor) {
      transA = 'T';
      lda = oC;
      wPtrA = wRaw;
    } else if (oneDnnConvIsDenseContiguousOrPermuted(w)) {
      wPtrA = oneDnnConv1dTapWeightCache().getOrPack(wRaw, w->dataBuffer(), iC, oC, kW, sOc, sIc, sKw);
    } else {
      OneDnnConv1dTapWeightCache::packTaps(wRaw, iC, oC, kW, sOc, sIc, sKw, transientPackedW);
      wPtrA = transientPackedW.data();
    }
    const int nTasks = std::max(1, std::min(maxThreads, static_cast<int>(std::max<LongType>(1, oC / 16))));
    for (LongType b = 0; b < bS; ++b) {
      const float* inBatch = inBase + b * inBatchStride;
      const float* resBatch = resBase != nullptr ? (resBase + b * outBatchStride) : nullptr;
      const float* resBatch2 = resBase2 != nullptr ? (resBase2 + b * outBatchStride) : nullptr;
      const float* resBatch3 = resBase3 != nullptr ? (resBase3 + b * outBatchStride) : nullptr;
      float* outBatch = outBase + b * outBatchStride;
      std::atomic<bool> failed{false};
      auto runOcRange = [&](LongType ocBegin, LongType ocEnd) {
        const LongType ocLen = ocEnd - ocBegin;
        const LongType shift0 = -pW;
        const LongType k0Begin = std::max<LongType>(0, -shift0);
        const LongType k0End = std::min<LongType>(oW, iW - shift0);
        const bool fullTap0 = (k0Begin == 0 && k0End == oW);
        if (!fullTap0) {
          for (LongType oc = ocBegin; oc < ocEnd; ++oc) {
            float* dstRow = outBatch + oc * oW;
            const float bv = biasPtr != nullptr ? biasPtr[oc] : 0.0f;
            if (resBatch != nullptr) {
              const float* resRow = resBatch + oc * oW;
              PRAGMA_OMP_SIMD
              for (LongType j = 0; j < oW; ++j) dstRow[j] = resRow[j] + bv;
            } else if (biasPtr != nullptr) {
              PRAGMA_OMP_SIMD
              for (LongType j = 0; j < oW; ++j) dstRow[j] = bv;
            } else {
              std::memset(dstRow, 0, static_cast<size_t>(oW) * sizeof(float));
            }
          }
        }
        for (LongType k = 0; k < kW; ++k) {
          const LongType shift = k * dW - pW;
          const LongType cBegin = std::max<LongType>(0, -shift);
          const LongType cEnd = std::min<LongType>(oW, iW - shift);
          const LongType len = cEnd - cBegin;
          if (len <= 0) continue;
          const float beta = (k == 0 && fullTap0) ? 0.0f : 1.0f;
          const float* wTap = wPtrA + k * tapStride;
          const float* wSlice = (transA == 'N') ? (wTap + ocBegin * iC) : (wTap + ocBegin);
          if (!sd::detail::fastSingleThreadSgemmF32(transA, 'N', ocLen, len, iC, 1.0f, wSlice, lda,
                                                    inBatch + (cBegin + shift), iW, beta,
                                                    outBatch + ocBegin * oW + cBegin, oW)) {
            failed.store(true, std::memory_order_relaxed);
            return;
          }
        }
        if (fullTap0) {
          applyBiasAndResidualTileF32(outBatch, biasPtr, resBatch, oW, ocBegin, ocEnd, 0, oW, applyLeakyRelu,
                                      leakyAlpha, postScaleMode, postScaleVal, resBatch2, resBatch3);
        } else if (applyLeakyRelu || postScaleMode != 0 || resBatch2 != nullptr || resBatch3 != nullptr) {
          applyBiasAndResidualTileF32(outBatch, nullptr, resBatch2, oW, ocBegin, ocEnd, 0, oW, applyLeakyRelu,
                                      leakyAlpha, postScaleMode, postScaleVal, resBatch3);
        }
      };
      bool ranPar = false;
      if (nTasks > 1) {
        struct OcCtx {
          decltype(runOcRange)* fn;
          LongType oC;
          int nTasks;
        } ctx{&runOcRange, oC, nTasks};
        auto taskFn = [](int tid, void* vctx) {
          auto* c = static_cast<OcCtx*>(vctx);
          const LongType cb = (static_cast<LongType>(tid) * c->oC) / c->nTasks;
          const LongType ce = (static_cast<LongType>(tid + 1) * c->oC) / c->nTasks;
          if (cb < ce) (*(c->fn))(cb, ce);
        };
        ranPar = sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx);
      }
      if (!ranPar) runOcRange(0, oC);
      if (failed.load(std::memory_order_relaxed)) {
        THROW_EXCEPTION("could not execute fast 1D stride-1 channel-parallel conv SGEMM");
      }
    }
    return true;
  }

  // Path 2A (Wave 95 + Wave 101 + Wave 123): Zero-B-packing direct AVX2+FMA 4x24 / ARM64 NEON 4x16
  // multi-tap conv1d on wide stride-1 shapes:
  // - Small-channel (iC <= 64, oC <= 64, oW >= 2048: Piper [1,64,14592/28672] & [1,32,58368/114688] k=3/5/7):
  //   1-pass L1D-resident (fits on both desktop CPUs and Pi 4B's 1 MB shared L2).
  // - Medium-channel on desktop/server CPUs with LLC > 2 MB (iC <= 256, oC <= 256, oW >= 1024:
  //   Kokoro [1,128,7561] k=3/7/11, Kokoro [1,256,1260] k=3/7/11, Piper [1,128,3576] k=5/7):
  //   L1D/L2-blocked icBlock tiling eliminates kW-fold SGEMM A-packing, B-packing, and cPanel RMW.
#if defined(__aarch64__) || ((defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64)))
  const size_t llcBytesDirect = sd::detail::cpuLastLevelCacheBytes();
  const bool directSmallShape = (iC <= 64 && oC <= 64 && oW >= 2048);
#if defined(__aarch64__)
  // Wave 139 CPU (ARM64 Pi 4B): enable zero-im2col, zero-B-pack direct 4x16 NEON conv1d for
  // 128/256-ch HiFi-GAN & Kokoro vocoder layers on small shared L2 using oC-first tiling below.
  const bool directMediumShape = (iC <= 256 && oC <= 256 && oW >= 512);
#else
  const bool directMediumShape =
      (llcBytesDirect > 2ULL * 1024ULL * 1024ULL) && (iC <= 256 && oC <= 256 && oW >= 1024);
#endif
  if ((directSmallShape || directMediumShape || preferDirectMediumConv1d || preferDirectPointwiseConv1d) &&
      (kW == 1 || (kW >= 3 && kW <= 15)) && oC >= 16 && iC >= 16 &&
#if !defined(__aarch64__)
      oneDnnConvCpuHasAvx2Fma() &&
#endif
      oneDnnConvIsDenseContiguousOrPermuted(w)) {
    const float* wMicroPtr =
        oneDnnConv1dTapWeightCache().getOrPackDirect4(wRaw, w->dataBuffer(), iC, oC, kW, sOc, sIc, sKw);
    const LongType nPanels = (oC + kConv1dDirect4MR - 1) / kConv1dDirect4MR;
    const size_t panelElems =
        static_cast<size_t>(iC) * static_cast<size_t>(kW) * static_cast<size_t>(kConv1dDirect4MR);
    const size_t llcBytes = llcBytesDirect;
    const LongType maxSpan = (kW - 1) * dW;
    int nOcTiles = 1;
    int nWTiles = std::max(1, std::min(maxThreads, static_cast<int>(std::max<LongType>(1, oW / 64))));
    if (llcBytes > 2ULL * 1024ULL * 1024ULL && maxThreads >= 4 && nPanels >= 8) {
      if (oW < 1024) {
        // Wave 125 CPU: Medium-width 2D (oC x oW) tiling for oW in [48, 1024).
        // Maximize active workers, prefer even panel splits, prefer 1-pass L2-resident weights when
        // X_strip fits in 24 KB L1D, and tie-break by smaller oct (larger wt) to minimize redundant
        // inTile copies and maximize X_strip reuse across output panels.
        const int maxOcTiles = std::min(maxThreads, static_cast<int>(nPanels / 4));
        const int maxWtByWidth = static_cast<int>(std::max<LongType>(1, oW / 60));
#if defined(__aarch64__)
        const size_t l1MinBytes =
            static_cast<size_t>(iC) * static_cast<size_t>(16 + maxSpan + kW * kConv1dDirect4MR) * sizeof(float);
#else
        const size_t l1MinBytes =
            static_cast<size_t>(iC) * static_cast<size_t>(24 + maxSpan + kW * kConv1dDirect4MR) * sizeof(float);
#endif
        const bool xFitsL1 = (l1MinBytes <= 28ULL * 1024ULL);
        int bestOc = 1;
        int bestW = 1;
        int bestScore = -1;
        for (int oct = maxOcTiles; oct >= 1; --oct) {
          const int maxWtByThreads = maxThreads / oct;
          const int wt = std::min(maxWtByThreads, maxWtByWidth);
          if (wt < 1) continue;
          const int tot = oct * wt;
          const bool evenPanels = (nPanels % oct == 0);
          const LongType ocPerT = ((nPanels + oct - 1) / oct) * kConv1dDirect4MR;
          const size_t wBytesOct =
              static_cast<size_t>(ocPerT) * static_cast<size_t>(iC) * static_cast<size_t>(kW) * sizeof(float);
          const bool fits1Pass = xFitsL1 && (wBytesOct <= 256ULL * 1024ULL);
          const int score = tot * 16384 + (evenPanels ? 2048 : 0) + (fits1Pass ? 1024 : 0) + (maxOcTiles - oct);
          if (score > bestScore) {
            bestScore = score;
            bestOc = oct;
            bestW = wt;
          }
        }
        nOcTiles = bestOc;
        nWTiles = bestW;
      } else {
        const bool preferOcL2Split = (oC >= 128);
        const int maxOcTiles = preferOcL2Split
                                   ? std::min(maxThreads, static_cast<int>(oC / 64))
                                   : std::min(maxThreads, static_cast<int>(nPanels / 4));
        int bestOc = 1;
        int bestW = nWTiles;
        int bestScore = -1;
        for (int oct = maxOcTiles; oct >= 1; --oct) {
          const int maxWtByThreads = maxThreads / oct;
          const int maxWtByWidth = static_cast<int>(std::max<LongType>(1, oW / 192));
          const int wt = std::min(maxWtByThreads, maxWtByWidth);
          if (wt < 1) continue;
          const int tot = oct * wt;
          const bool evenPanels = (nPanels % oct == 0);
          // For oC <= 64 (Piper [1,32,*] & [1,64,*]): prefer LOWER oct (1x16) to minimize redundant inTile copies.
          // For oC >= 128 (Kokoro [1,128,7561] & [1,256,1260], Piper [1,128,3576]): prefer HIGHER oct up to oC/64
          // (2x8 for oC=128, 4x4 for oC=256 -> ocPerTask=64) so per-worker weights fit inside private 512 KB L2.
          const int tieBreak = preferOcL2Split ? oct : (maxOcTiles - oct);
          const int score = tot * 1024 + (evenPanels ? 256 : 0) + tieBreak;
          if (score > bestScore) {
            bestScore = score;
            bestOc = oct;
            bestW = wt;
          }
        }
        nOcTiles = bestOc;
        nWTiles = bestW;
      }
    } else if (llcBytes <= 2ULL * 1024ULL * 1024ULL && maxThreads >= 2 && nPanels >= 8 &&
               (oC >= 128 || oW < static_cast<LongType>(maxThreads) * 64)) {
      // Wave 131 + Wave 139 CPU (ARM64 Pi 4B 1 MB shared L2):
      // For oC >= 128 (or narrow oW < maxThreads * 64), split across oC panels FIRST so every
      // core owns a disjoint weight slice (zero redundant weight reads across cores, shared input
      // slice in 1 MB L2, 1 single spin barrier per conv1d). Remaining threads split oW if needed.
      const int maxOcByPanels = std::min(maxThreads, static_cast<int>(nPanels / 4));
      nOcTiles = std::max(1, maxOcByPanels);
      const int maxWByThreads = std::max(1, maxThreads / nOcTiles);
      const int maxWByWidth = static_cast<int>(std::max<LongType>(1, oW / 64));
      nWTiles = std::max(1, std::min(maxWByThreads, maxWByWidth));
    } else if (oW < static_cast<LongType>(maxThreads) * 64 && maxThreads >= 2 && nPanels >= 4) {
      // Wave 131 CPU (ARM64 Pi 4B small-LLC): when oW < maxThreads * 64 (e.g. Kokoro oW=63/126),
      // split across oC panels so all cores stay saturated instead of collapsing to nWTiles=1.
      const int maxOcByPanels = std::min(maxThreads, static_cast<int>(nPanels / 4));
      const int maxOcByThreads = std::max(1, maxThreads / std::max(1, nWTiles));
      nOcTiles = std::max(1, std::min(maxOcByPanels, maxOcByThreads));
    }
    const int totalTasks = nOcTiles * nWTiles;
    const LongType maxPanelsPerTask = (nPanels + nOcTiles - 1) / nOcTiles;
    const LongType ocPerTask = maxPanelsPerTask * kConv1dDirect4MR;
    constexpr LongType kMaxSubW = 384;
#if defined(__aarch64__)
    constexpr LongType kBaseMaxJBlock = 32;  // 2x16 NEON (for icBlock/subW sizing)
    constexpr LongType kMaxJBlock = 64;      // up to 4x16 NEON after icBlock narrowing
    const LongType jBlock = (static_cast<size_t>(iC) * static_cast<size_t>(kBaseMaxJBlock + maxSpan) * sizeof(float) +
                             panelElems * sizeof(float) > 28ULL * 1024ULL)
                                ? 16
                                : 32;
#else
    constexpr LongType kBaseMaxJBlock = 48;  // 2x24 AVX2 (for icBlock/subW sizing)
    constexpr LongType kMaxJBlock = 96;      // up to 4x24 AVX2 after icBlock narrowing
    const LongType jBlock = (static_cast<size_t>(iC) * static_cast<size_t>(kBaseMaxJBlock + maxSpan) * sizeof(float) +
                             panelElems * sizeof(float) > 28ULL * 1024ULL)
                                ? 24
                                : 48;
#endif
    const bool smallSharedLlc = (llcBytes <= 2ULL * 1024ULL * 1024ULL);
    const size_t perCoreWCapL2 =
        smallSharedLlc
            ? std::max<size_t>(64ULL * 1024ULL, ((llcBytes * 3u) / 8u) / static_cast<size_t>(std::max(1, totalTasks)))
            : (256ULL * 1024ULL);
    const size_t perCoreMaxIcL2Bytes =
        smallSharedLlc
            ? std::max<size_t>(72ULL * 1024ULL, (llcBytes / 2u) / static_cast<size_t>(std::max(1, totalTasks)))
            : (288ULL * 1024ULL);
    LongType icBlock = iC;
    const size_t fullWBytes =
        static_cast<size_t>(ocPerTask) * static_cast<size_t>(iC) * static_cast<size_t>(kW) * sizeof(float);
    if (iC > 64) {
      const size_t xRowBytes = static_cast<size_t>(jBlock + maxSpan) * sizeof(float);
      const size_t wPanelRowBytes = static_cast<size_t>(kW) * static_cast<size_t>(kConv1dDirect4MR) * sizeof(float);
      const size_t l1RowBytes = xRowBytes + wPanelRowBytes;
      const size_t wPerIcBytes = static_cast<size_t>(ocPerTask) * static_cast<size_t>(kW) * sizeof(float);
      const size_t fullXBytes = static_cast<size_t>(iC) * xRowBytes;
      const size_t fullL1Bytes = static_cast<size_t>(iC) * l1RowBytes;
      const size_t l1CombinedCap = (dW >= 4) ? (30ULL * 1024ULL) : (28ULL * 1024ULL);
      // Wave 124 + Wave 126 + Wave 139 CPU: Keep 1-pass only when X_strip <= 24 KB, X_strip + wPanel <= 28 KB
      // (preventing wPanel from evicting X_strip out of 32 KB L1D on Piper Flow 192->384 k=5, Piper FFN
      // 192->768 k=3, and Kokoro 128ch k=7), AND worker weights <= perCoreWCapL2 (shared-LLC aware on Pi 4B).
      if (fullXBytes > 24ULL * 1024ULL || fullL1Bytes > l1CombinedCap || fullWBytes > perCoreWCapL2) {
        const LongType maxIcL1X = static_cast<LongType>((24ULL * 1024ULL) / std::max<size_t>(1u, xRowBytes));
        const LongType maxIcL1XW = static_cast<LongType>(l1CombinedCap / std::max<size_t>(1u, l1RowBytes));
        const LongType maxIcL1 = std::min<LongType>(maxIcL1X, maxIcL1XW);
        const LongType maxIcL2 = static_cast<LongType>(perCoreMaxIcL2Bytes / std::max<size_t>(1u, wPerIcBytes));
        LongType lim = std::min<LongType>(iC, std::min<LongType>(maxIcL1, maxIcL2));
        if (lim >= iC) {
          icBlock = iC;
        } else if (lim >= (iC + 1) / 2) {
          icBlock = (iC + 1) / 2;
        } else {
          icBlock = std::max<LongType>(32, (lim / 32) * 32);
        }
      }
    }
    const bool multiPassIc = (icBlock < iC);
    LongType subW = jBlock * 2;
    if (!multiPassIc) {
      const size_t desktopInBudget =
          (fullWBytes < 416ULL * 1024ULL) ? std::min<size_t>(192ULL * 1024ULL, 416ULL * 1024ULL - fullWBytes)
                                          : (96ULL * 1024ULL);
      const size_t targetInBytes =
          smallSharedLlc
              ? std::max<size_t>(32ULL * 1024ULL, (llcBytes / 4u) / static_cast<size_t>(std::max(1, totalTasks)))
              : desktopInBudget;
      const LongType targetFloats = static_cast<LongType>(targetInBytes / sizeof(float));
      LongType rawSubW = (targetFloats / std::max<LongType>(1, iC)) - maxSpan;
      rawSubW = (rawSubW / jBlock) * jBlock;
#if defined(__aarch64__)
      const LongType capSubW = smallSharedLlc ? 192 : kMaxSubW;
#else
      const LongType capSubW = kMaxSubW;
#endif
      subW = std::max<LongType>(jBlock * 2, std::min<LongType>(capSubW, rawSubW));
    } else {
      // Reserve private/shared L2 slice for W_block + inTile(icBlock) + cSub(ocPerTask).
      const size_t perCoreTotalL2 =
          smallSharedLlc
              ? std::max<size_t>(128ULL * 1024ULL, ((llcBytes * 3u) / 4u) / static_cast<size_t>(std::max(1, totalTasks)))
              : (416ULL * 1024ULL);
      const size_t perCoreInMax =
          smallSharedLlc ? std::max<size_t>(48ULL * 1024ULL, perCoreTotalL2 / 2u) : (192ULL * 1024ULL);
      auto computeMpSubW = [&](LongType icb) -> LongType {
        const size_t wBlockBytes =
            static_cast<size_t>(ocPerTask) * static_cast<size_t>(icb) * static_cast<size_t>(kW) * sizeof(float);
        const size_t remL2Bytes = (wBlockBytes < perCoreTotalL2)
                                      ? std::min<size_t>(perCoreInMax, perCoreTotalL2 - wBlockBytes)
                                      : std::min<size_t>(perCoreInMax, 96ULL * 1024ULL);
        const size_t perColBytes = static_cast<size_t>(icb + ocPerTask) * sizeof(float);
        const size_t spanOverhead = static_cast<size_t>(icb) * static_cast<size_t>(maxSpan) * sizeof(float);
        const size_t availColBytes = (remL2Bytes > spanOverhead) ? (remL2Bytes - spanOverhead) : (remL2Bytes / 2u);
        LongType rawSubW = static_cast<LongType>(availColBytes / std::max<size_t>(1u, perColBytes));
        rawSubW = (rawSubW / jBlock) * jBlock;
        return std::max<LongType>(jBlock * 2, std::min<LongType>(kMaxSubW, rawSubW));
      };
      subW = computeMpSubW(icBlock);
      // Wave 128 + Wave 129 CPU: When a multi-pass wide worker splits into 2+ subtiles (e.g. Kokoro
      // [256,1260] k=3/7 d=1/3 with icBlock=96/128 -> subW < wSpan -> nSub=2, streaming weights twice
      // from L3), dropping icBlock to 64 collapses to nSub=1 (subW=360 >= 315), makes iC passes even
      // (4x64), and drops X_strip+wPanel to 10-18 KB inside L1D.
      if (llcBytes > 2ULL * 1024ULL * 1024ULL && icBlock > 64 && (iC % 64 == 0) && kW >= 3) {
        const LongType maxWPerTask = (oW + nWTiles - 1) / nWTiles;
        if (maxWPerTask > subW && maxWPerTask <= kMaxSubW) {
          const LongType subW64 = computeMpSubW(64);
          if (subW64 >= maxWPerTask) {
            icBlock = 64;
            subW = subW64;
          }
        }
      }
    }

    // Wave 133 CPU: Recompute the inner j-loop strip width (execJBlock) using the ACTUAL per-pass
    // icBlock and per-pass wPanel bytes, strictly bounded to <= 23 KB L1D (empirically verified cliff
    // on Zen 3 32 KB L1D so cPanel/outBatch/stack retain >= 9 KB headroom). Widens k=3/5/7 small-icBlock
    // shapes (Kokoro [256,1260] k=3: 24->72, Piper [64,29376] k=3: 48->72, Piper [32,117504] k=3/5/7:
    // 48->72/96) for 1.5x-3x wPanel L2 reuse and fewer epilogue TLB sweeps with zero L1D spills.
    LongType execJBlock = jBlock;
    {
      const size_t icPanelBytes =
          static_cast<size_t>(icBlock) * static_cast<size_t>(kW) * static_cast<size_t>(kConv1dDirect4MR) * sizeof(float);
#if defined(__aarch64__)
      constexpr LongType kCands[] = {64, 48, 32, 16};
      constexpr size_t kXCap = 18ULL * 1024ULL;
      constexpr size_t kTotCap = 22ULL * 1024ULL;
#else
      constexpr LongType kCands[] = {96, 72, 48, 24};
      constexpr size_t kXCap = 20ULL * 1024ULL;
      constexpr size_t kTotCap = 23ULL * 1024ULL;
#endif
      for (LongType cand : kCands) {
        if (cand <= jBlock) break;
        if (cand > subW) continue;
        const size_t xStripBytes =
            static_cast<size_t>(icBlock) * static_cast<size_t>(cand + maxSpan) * sizeof(float);
        if (xStripBytes <= kXCap && xStripBytes + icPanelBytes <= kTotCap) {
          execJBlock = cand;
          break;
        }
      }
    }

    for (LongType b = 0; b < bS; ++b) {
      const float* inBatch = inBase + b * inBatchStride;
      const float* resBatch = resBase != nullptr ? (resBase + b * outBatchStride) : nullptr;
      const float* resBatch2 = resBase2 != nullptr ? (resBase2 + b * outBatchStride) : nullptr;
      const float* resBatch3 = resBase3 != nullptr ? (resBase3 + b * outBatchStride) : nullptr;
      float* outBatch = outBase + b * outBatchStride;

      auto runDirectRange = [&](LongType pBegin, LongType pEnd, LongType wBegin, LongType wEnd) {
        const LongType wSpan = wEnd - wBegin;
        if (pBegin >= pEnd || wSpan <= 0) return;
        static thread_local std::vector<float> s_inTile;
        static thread_local std::vector<float> s_cSub;
        alignas(64) float c4[4 * kMaxJBlock];
        const LongType pCount = pEnd - pBegin;
        const LongType nSub = (wSpan + subW - 1) / subW;
        LongType balSubW = std::max<LongType>(1, (wSpan + nSub - 1) / nSub);
        if (nSub > 1) {
          balSubW = ((balSubW + jBlock - 1) / jBlock) * jBlock;
        }
        balSubW = std::min<LongType>(kMaxSubW, balSubW);
        for (LongType t0 = wBegin; t0 < wEnd; t0 += balSubW) {
          const LongType tw = std::min<LongType>(balSubW, wEnd - t0);
          const LongType needLen = tw + maxSpan;
          constexpr LongType kExtraTailZeros = 7;  // Guarantees >= 7 finite 0.0f floats past needLen for padded 4x16/4x8 tails
          const LongType padLen = needLen + kExtraTailZeros;
          LongType tileStride = (padLen + 15) & ~static_cast<LongType>(15);
          if ((tileStride & 31) == 0) tileStride += 16;  // Guarantee 64B mod 128B (zero 4K/1K/512B aliasing)

          const LongType inNeedLo = t0 - pW;
          const LongType inNeedHi = inNeedLo + needLen;
          const LongType validLo = std::max<LongType>(0, inNeedLo);
          const LongType validHi = std::min<LongType>(iW, inNeedHi);
          const LongType validLen = (validHi > validLo) ? (validHi - validLo) : 0;
          const LongType leadZeros = (validLen > 0) ? (validLo - inNeedLo) : needLen;
          const LongType rawTrailZeros = needLen - leadZeros - validLen;
          const size_t leadBytes = static_cast<size_t>(leadZeros) * sizeof(float);
          const size_t validBytes = static_cast<size_t>(validLen) * sizeof(float);
          const size_t extraTailBytes = static_cast<size_t>(kExtraTailZeros) * sizeof(float);
          const size_t trailBytes = static_cast<size_t>(rawTrailZeros + kExtraTailZeros) * sizeof(float);

          auto fillInTile = [&](float* inTileDst, LongType icStart, LongType icLen) {
            if (leadZeros == 0 && rawTrailZeros == 0) {
              if (applyInputLeakyRelu) {
                for (LongType ic = 0; ic < icLen; ++ic) {
                  float* dstRow = inTileDst + ic * tileStride;
                  applyInputLeakyReluSliceF32(inBatch + (icStart + ic) * iW + validLo, dstRow, validLen,
                                              inputLeakyAlpha);
                  std::memset(dstRow + validLen, 0, extraTailBytes);
                }
              } else {
                for (LongType ic = 0; ic < icLen; ++ic) {
                  float* dstRow = inTileDst + ic * tileStride;
                  std::memcpy(dstRow, inBatch + (icStart + ic) * iW + validLo, validBytes);
                  std::memset(dstRow + validLen, 0, extraTailBytes);
                }
              }
            } else {
              for (LongType ic = 0; ic < icLen; ++ic) {
                float* dstRow = inTileDst + ic * tileStride;
                if (leadBytes > 0) std::memset(dstRow, 0, leadBytes);
                if (validLen > 0) {
                  if (applyInputLeakyRelu) {
                    applyInputLeakyReluSliceF32(inBatch + (icStart + ic) * iW + validLo, dstRow + leadZeros, validLen,
                                                inputLeakyAlpha);
                  } else {
                    std::memcpy(dstRow + leadZeros, inBatch + (icStart + ic) * iW + validLo, validBytes);
                  }
                }
                if (trailBytes > 0) std::memset(dstRow + leadZeros + validLen, 0, trailBytes);
              }
            }
          };

          // Wave 131 v2 CPU: For kW=1 (pW=0, dW=1, iW==oW, no input LeakyReLU) on non-power-of-2 widths <= 512
          // (e.g. Piper Flow oW=445..459, Kokoro Decoder oW=63/126), read inBatch directly with ZERO inTile memcpy
          // whenever (bw & kDirectSafeMask) == 0 (100% of interior tiles, since kFineWUnit is 8 on AVX2 / 4 on NEON).
          // Only a final non-multiple-of-8/4 remainder strip copies <= 23 floats/channel for padded-tail bounds safety.
          const bool zeroCopyDirectIn =
              (kW == 1) && (pW == 0) && (dW == 1) && !applyInputLeakyRelu && (iW == oW) &&
              ((iW & 63) != 0) && (iW <= 512);
#if defined(__aarch64__)
          constexpr LongType kDirectSafeMask = 3;
#else
          constexpr LongType kDirectSafeMask = 7;
#endif
          auto fillTailStrip = [&](LongType icStart, LongType icLen, LongType colOff, LongType bw,
                                   LongType& outStride) -> const float* {
            const LongType padTail = bw + kExtraTailZeros;
            LongType tStride = (padTail + 15) & ~static_cast<LongType>(15);
            if ((tStride & 31) == 0) tStride += 16;
            const size_t tailNeed = static_cast<size_t>(icLen) * static_cast<size_t>(tStride);
            if (s_inTile.size() < tailNeed) s_inTile.resize(tailNeed);
            float* dst = s_inTile.data();
            const size_t copyBytes = static_cast<size_t>(bw) * sizeof(float);
            for (LongType ic = 0; ic < icLen; ++ic) {
              float* dstRow = dst + ic * tStride;
              std::memcpy(dstRow, inBatch + (icStart + ic) * iW + colOff, copyBytes);
              std::memset(dstRow + bw, 0, extraTailBytes);
            }
            outStride = tStride;
            return dst;
          };

          if (!multiPassIc) {
            float* inTile = nullptr;
            if (!zeroCopyDirectIn) {
              const size_t inNeed = static_cast<size_t>(iC) * static_cast<size_t>(tileStride);
              if (s_inTile.size() < inNeed) s_inTile.resize(inNeed);
              inTile = s_inTile.data();
              fillInTile(inTile, 0, iC);
            }

            // Wave 103 + Wave 106 + Wave 133 CPU: j-outer, p-inner blocking with icBlock-aware L1D
            // execJBlock keeps inTile[:, j0..j0+execJBlock+maxSpan] 100% L1D-resident across all
            // 8-16 output panels while wPanel streams from L2.
            for (LongType j0 = 0; j0 < tw; j0 += execJBlock) {
              const LongType bw = std::min<LongType>(execJBlock, tw - j0);
              const float* inPtr = nullptr;
              LongType inRowStride = tileStride;
              if (!zeroCopyDirectIn) {
                inPtr = inTile + j0;
              } else if ((bw & kDirectSafeMask) == 0) {
                inPtr = inBatch + (t0 + j0);
                inRowStride = iW;
              } else {
                inPtr = fillTailStrip(0, iC, t0 + j0, bw, inRowStride);
              }
              for (LongType p = pBegin; p < pEnd; ++p) {
                const LongType ocBase = p * kConv1dDirect4MR;
                const LongType ocEndP = std::min<LongType>(oC, ocBase + kConv1dDirect4MR);
#if defined(__aarch64__)
                conv1dDirectTile4xNeon_(wMicroPtr + static_cast<size_t>(p) * panelElems, inPtr, inRowStride, iC,
                                        kW, dW, bw, c4, bw, false);
#else
                conv1dDirectTile4xAvx2Fma_(wMicroPtr + static_cast<size_t>(p) * panelElems, inPtr, inRowStride, iC,
                                           kW, dW, bw, c4, bw, false);
#endif
                conv1dEpilogueTileDispatchF32_(c4, bw, outBatch, biasPtr, resBatch, oW, ocBase, ocEndP, t0 + j0, bw,
                                               applyLeakyRelu, leakyAlpha, postScaleMode, postScaleVal, resBatch2,
                                               resBatch3);
              }
            }
          } else {
            // Wave 123 CPU: ic-outer, j-middle, p-inner L1D/L2-blocked direct multi-tap conv1d.
            // Keeps W_block (<= 224 KB) + inTile(icBlock) + cSub(ocPerTask, tw) 100% L2-resident
            // and X_strip(icBlock, execJBlock+maxSpan) L1D-resident across all output panels.
            float* inTile = nullptr;
            if (!zeroCopyDirectIn) {
              const size_t inNeed = static_cast<size_t>(icBlock) * static_cast<size_t>(tileStride);
              if (s_inTile.size() < inNeed) s_inTile.resize(inNeed);
              inTile = s_inTile.data();
            }
            const size_t cSubNeed = static_cast<size_t>(pCount) * 4u * static_cast<size_t>(tw);
            if (s_cSub.size() < cSubNeed) s_cSub.resize(cSubNeed);
            float* cSubBase = s_cSub.data();
            const size_t kPanelStep = static_cast<size_t>(kW) * static_cast<size_t>(kConv1dDirect4MR);

            for (LongType ic0 = 0; ic0 < iC; ic0 += icBlock) {
              const LongType icLen = std::min<LongType>(icBlock, iC - ic0);
              const bool accum = (ic0 > 0);
              const bool lastIc = (ic0 + icLen >= iC);
              if (!zeroCopyDirectIn) {
                fillInTile(inTile, ic0, icLen);
              }
              const size_t wIcOff = static_cast<size_t>(ic0) * kPanelStep;

              for (LongType j0 = 0; j0 < tw; j0 += execJBlock) {
                const LongType bw = std::min<LongType>(execJBlock, tw - j0);
                const float* inPtr = nullptr;
                LongType inRowStride = tileStride;
                if (!zeroCopyDirectIn) {
                  inPtr = inTile + j0;
                } else if ((bw & kDirectSafeMask) == 0) {
                  inPtr = inBatch + ic0 * iW + (t0 + j0);
                  inRowStride = iW;
                } else {
                  inPtr = fillTailStrip(ic0, icLen, t0 + j0, bw, inRowStride);
                }
                for (LongType p = pBegin; p < pEnd; ++p) {
                  float* cPanel = cSubBase + static_cast<size_t>(p - pBegin) * (4u * static_cast<size_t>(tw)) + j0;
                  const float* wpBlock = wMicroPtr + static_cast<size_t>(p) * panelElems + wIcOff;
#if defined(__aarch64__)
                  conv1dDirectTile4xNeon_(wpBlock, inPtr, inRowStride, icLen, kW, dW, bw, cPanel, tw, accum);
#else
                  conv1dDirectTile4xAvx2Fma_(wpBlock, inPtr, inRowStride, icLen, kW, dW, bw, cPanel, tw, accum);
#endif
                  if (lastIc) {
                    const LongType ocBase = p * kConv1dDirect4MR;
                    const LongType ocEndP = std::min<LongType>(oC, ocBase + kConv1dDirect4MR);
                    conv1dEpilogueTileDispatchF32_(cPanel, tw, outBatch, biasPtr, resBatch, oW, ocBase, ocEndP, t0 + j0,
                                                   bw, applyLeakyRelu, leakyAlpha, postScaleMode, postScaleVal,
                                                   resBatch2, resBatch3);
                  }
                }
              }
            }
          }
        }
      };

      bool ranParallel = false;
      if (totalTasks > 1) {
#if defined(__aarch64__)
        constexpr LongType kFineWUnit = 4;
#else
        constexpr LongType kFineWUnit = 8;
#endif
        const LongType wUnit = (nWTiles > 1 && oW < static_cast<LongType>(nWTiles) * jBlock * 12) ? kFineWUnit : jBlock;
        struct DirectConvCtx {
          decltype(runDirectRange)* fn;
          LongType nPanels;
          LongType oW;
          LongType wUnit;
          int nOcTiles;
          int nWTiles;
        } ctx{&runDirectRange, nPanels, oW, wUnit, nOcTiles, nWTiles};
        auto taskFn = [](int tid, void* vctx) {
          auto* c = static_cast<DirectConvCtx*>(vctx);
          const int ocTid = tid / c->nWTiles;
          const int wTid = tid % c->nWTiles;
          const LongType pb = (static_cast<LongType>(ocTid) * c->nPanels) / c->nOcTiles;
          const LongType pe = (static_cast<LongType>(ocTid + 1) * c->nPanels) / c->nOcTiles;
          const LongType nUnits = (c->oW + c->wUnit - 1) / c->wUnit;
          const LongType ub = (static_cast<LongType>(wTid) * nUnits) / c->nWTiles;
          const LongType ue = (static_cast<LongType>(wTid + 1) * nUnits) / c->nWTiles;
          const LongType wb = std::min<LongType>(c->oW, ub * c->wUnit);
          const LongType we = std::min<LongType>(c->oW, ue * c->wUnit);
          if (pb < pe && wb < we) (*(c->fn))(pb, pe, wb, we);
        };
        ranParallel = sd::detail::tryRunCpuWideSpinTasks(totalTasks, taskFn, &ctx);
      }
      if (!ranParallel) runDirectRange(0, nPanels, 0, oW);
    }
    return true;
  }
#endif

  // Path 2: Small-channel wide dilated vocoder conv1d (e.g. Piper [1,32,75520] & [1,64,18880] k=3/5/7).
  // Packs each worker's L2-hot contiguous im2col tile [iC*kW, tw] and runs ONE beta=0 SGEMM into
  // an L1-hot [oC, tw] output panel, eliminating 64-page L1 dTLB thrashing and kW-fold C read-modify-writes.
  if (iC <= 64 && oC <= 64 && kW >= 3 && oW >= 2048) {
    const float* wIm2Col = nullptr;
    std::vector<float> transientIm2ColW;
    if (isContigOcIcKw) {
      wIm2Col = wRaw;
    } else {
      transientIm2ColW.resize(static_cast<size_t>(oC) * static_cast<size_t>(Kfull));
      float* dstW = transientIm2ColW.data();
      for (LongType oc = 0; oc < oC; ++oc) {
        const float* ocBase = wRaw + oc * sOc;
        for (LongType ic = 0; ic < iC; ++ic) {
          const float* icBase = ocBase + ic * sIc;
          float* outRow = dstW + oc * Kfull + ic * kW;
          for (LongType k = 0; k < kW; ++k) outRow[k] = icBase[k * sKw];
        }
      }
      wIm2Col = dstW;
    }
    const size_t llcBytes = sd::detail::cpuLastLevelCacheBytes();
    LongType tileW = (iC <= 32) ? 256 : 128;
    const int initTasks = std::max(1, std::min(maxThreads, static_cast<int>(std::max<LongType>(1, oW / tileW))));
    // Keep all active workers' im2col + output panels simultaneously inside the shared LLC
    // (critical on 4-core Pi 4B Cortex-A72 where 4 cores share a single 1 MB L2 cache with no L3;
    // on x86_64 with >=16 MB L3 this leaves tileW at 256/128 untouched).
    const size_t perColTileBytes = static_cast<size_t>(Kfull + oC) * sizeof(float);
    const size_t perThreadBudget = (llcBytes / 2u) / static_cast<size_t>(std::max(1, initTasks));
    if (perColTileBytes > 0 && perThreadBudget < perColTileBytes * static_cast<size_t>(tileW)) {
      LongType cappedW = static_cast<LongType>(perThreadBudget / perColTileBytes);
      cappedW = (cappedW / 32) * 32;
      tileW = std::max<LongType>(32, std::min<LongType>(tileW, cappedW));
    }
    const int maxByWidth = static_cast<int>(std::max<LongType>(1, oW / tileW));
    const int nTasks = std::max(1, std::min(maxThreads, maxByWidth));

    for (LongType b = 0; b < bS; ++b) {
      const float* inBatch = inBase + b * inBatchStride;
      const float* resBatch = resBase != nullptr ? (resBase + b * outBatchStride) : nullptr;
      const float* resBatch2 = resBase2 != nullptr ? (resBase2 + b * outBatchStride) : nullptr;
      const float* resBatch3 = resBase3 != nullptr ? (resBase3 + b * outBatchStride) : nullptr;
      float* outBatch = outBase + b * outBatchStride;
      std::atomic<bool> failed{false};

      auto runIm2ColRange = [&](LongType wBegin, LongType wEnd) {
        static thread_local std::vector<float> s_bPanel;
        static thread_local std::vector<float> s_cPanel;
        static thread_local std::vector<float> s_inLeakyRow;
        const size_t bNeed = static_cast<size_t>(Kfull) * static_cast<size_t>(tileW);
        const size_t cNeed = static_cast<size_t>(oC) * static_cast<size_t>(tileW);
        if (s_bPanel.size() < bNeed) s_bPanel.resize(bNeed);
        if (s_cPanel.size() < cNeed) s_cPanel.resize(cNeed);
        float* bPanel = s_bPanel.data();
        float* cPanel = s_cPanel.data();
        const LongType maxSpan = (kW - 1) * dW;

        for (LongType t0 = wBegin; t0 < wEnd; t0 += tileW) {
          const LongType tw = std::min<LongType>(tileW, wEnd - t0);
          const LongType inTileLo = applyInputLeakyRelu ? std::max<LongType>(0, t0 - pW) : 0;
          const LongType inTileHi = applyInputLeakyRelu ? std::min<LongType>(iW, t0 + tw + maxSpan - pW) : 0;
          const LongType inTileLen = applyInputLeakyRelu ? std::max<LongType>(0, inTileHi - inTileLo) : 0;
          if (applyInputLeakyRelu && s_inLeakyRow.size() < static_cast<size_t>(inTileLen)) {
            s_inLeakyRow.resize(static_cast<size_t>(inTileLen));
          }
          float* leakyRow = applyInputLeakyRelu ? s_inLeakyRow.data() : nullptr;
          const bool interiorTile = (t0 >= pW) && (t0 + tw + maxSpan - pW <= iW);
          const size_t twBytes = static_cast<size_t>(tw) * sizeof(float);
          if (interiorTile) {
            for (LongType ic = 0; ic < iC; ++ic) {
              const float* inRow = inBatch + ic * iW;
              const float* baseSrc = inRow + (t0 - pW);
              if (applyInputLeakyRelu && inTileLen > 0) {
                applyInputLeakyReluSliceF32(inRow + inTileLo, leakyRow, inTileLen, inputLeakyAlpha);
                baseSrc = leakyRow + ((t0 - pW) - inTileLo);
              }
              float* dstIc = bPanel + (ic * kW) * tw;
              for (LongType k = 0; k < kW; ++k) {
                std::memcpy(dstIc + k * tw, baseSrc + k * dW, twBytes);
              }
            }
          } else {
            for (LongType ic = 0; ic < iC; ++ic) {
              const float* inRow = inBatch + ic * iW;
              if (applyInputLeakyRelu && inTileLen > 0) {
                applyInputLeakyReluSliceF32(inRow + inTileLo, leakyRow, inTileLen, inputLeakyAlpha);
              }
              for (LongType k = 0; k < kW; ++k) {
                float* dstRow = bPanel + (ic * kW + k) * tw;
                const LongType shift = k * dW - pW;
                const LongType cBegin = std::max<LongType>(t0, -shift);
                const LongType cEnd = std::min<LongType>(t0 + tw, iW - shift);
                if (cBegin >= cEnd) {
                  std::memset(dstRow, 0, twBytes);
                } else {
                  const LongType lead = cBegin - t0;
                  const LongType len = cEnd - cBegin;
                  const LongType trail = (t0 + tw) - cEnd;
                  if (lead > 0) std::memset(dstRow, 0, static_cast<size_t>(lead) * sizeof(float));
                  const float* srcPtr = applyInputLeakyRelu
                                            ? (leakyRow + ((cBegin + shift) - inTileLo))
                                            : (inRow + (cBegin + shift));
                  std::memcpy(dstRow + lead, srcPtr, static_cast<size_t>(len) * sizeof(float));
                  if (trail > 0) std::memset(dstRow + lead + len, 0, static_cast<size_t>(trail) * sizeof(float));
                }
              }
            }
          }
          if (!sd::detail::fastSingleThreadSgemmF32('N', 'N', oC, tw, Kfull, 1.0f, wIm2Col, Kfull, bPanel, tw, 0.0f,
                                                    cPanel, tw)) {
            failed.store(true, std::memory_order_relaxed);
            return;
          }
          scatterPanelWithBiasResidualLeakyF32(cPanel, outBatch, biasPtr, resBatch, oW, 0, oC, t0, tw,
                                               applyLeakyRelu, leakyAlpha, postScaleMode, postScaleVal, resBatch2, resBatch3);
        }
      };

      bool ranParallel = false;
      if (nTasks > 1) {
        struct Im2ColWCtx {
          decltype(runIm2ColRange)* fn;
          LongType oW;
          int nTasks;
        } ctx{&runIm2ColRange, oW, nTasks};
        auto taskFn = [](int tid, void* vctx) {
          auto* c = static_cast<Im2ColWCtx*>(vctx);
          const LongType wb = (static_cast<LongType>(tid) * c->oW) / c->nTasks;
          const LongType we = (static_cast<LongType>(tid + 1) * c->oW) / c->nTasks;
          if (wb < we) (*(c->fn))(wb, we);
        };
        ranParallel = sd::detail::tryRunCpuWideSpinTasks(nTasks, taskFn, &ctx);
      }
      if (!ranParallel) runIm2ColRange(0, oW);
      if (failed.load(std::memory_order_relaxed)) {
        THROW_EXCEPTION("could not execute fast 1D stride-1 small-channel im2col conv SGEMM");
      }
    }
    return true;
  }

  // Path 3: Wide high-channel L2-tiled kW-tap SGEMM across oW (Kokoro [1,128,7561] & [1,256,1260]).
  const LongType tapStride = oC * iC;
  const bool isTapRowMajor = (iC == 1 || sIc == 1) && (oC == 1 || sOc == iC) && (kW == 1 || sKw == tapStride);
  const bool isTapColMajor = (oC == 1 || sOc == 1) && (iC == 1 || sIc == oC) && (kW == 1 || sKw == tapStride);

#if defined(__aarch64__)
  const bool usePackedMicroA = oneDnnConvIsDenseContiguousOrPermuted(w) && (oC >= 32) && (iC >= 32);
  const LongType nMicroPanels = (oC + kConv1dMicroMR - 1) / kConv1dMicroMR;
  const size_t microTapStride =
      static_cast<size_t>(nMicroPanels) * static_cast<size_t>(iC) * static_cast<size_t>(kConv1dMicroMR);
  const float* wMicroPtr = nullptr;
#endif

  char transA = 'N';
  LongType lda = iC;
  const float* wPtrA = nullptr;
  std::vector<float> transientPackedW;
#if defined(__aarch64__)
  if (usePackedMicroA) {
    wMicroPtr = oneDnnConv1dTapWeightCache().getOrPackMicro(wRaw, w->dataBuffer(), iC, oC, kW, sOc, sIc, sKw);
  } else
#endif
  if (isTapRowMajor) {
    transA = 'N';
    lda = iC;
    wPtrA = wRaw;
  } else if (isTapColMajor) {
    transA = 'T';
    lda = oC;
    wPtrA = wRaw;
  } else if (oneDnnConvIsDenseContiguousOrPermuted(w)) {
    wPtrA = oneDnnConv1dTapWeightCache().getOrPack(wRaw, w->dataBuffer(), iC, oC, kW, sOc, sIc, sKw);
  } else {
    OneDnnConv1dTapWeightCache::packTaps(wRaw, iC, oC, kW, sOc, sIc, sKw, transientPackedW);
    wPtrA = transientPackedW.data();
  }

  const int maxByWidth = static_cast<int>(std::max<LongType>(1, oW / 64));
  const int nTasks = std::max(1, std::min(maxThreads, maxByWidth));

  // Target ~192 KB active (in + out) working set per worker tile on private-L2/large-L3 CPUs,
  // capped by (shared LLC / 2) / nTasks so all active workers fit simultaneously inside a small
  // shared L2 (e.g. Raspberry Pi 4B's 1 MB shared L2 across 4 Cortex-A72 cores) without thrashing.
  const size_t llcBytes = sd::detail::cpuLastLevelCacheBytes();
  const size_t totalWeightBytes =
      static_cast<size_t>(oC) * static_cast<size_t>(iC) * static_cast<size_t>(kW) * sizeof(float);
  const bool useSmallLlcOcParallel = (llcBytes <= 2ULL * 1024ULL * 1024ULL) && (oC >= 128) && (kW >= 3) &&
                                     (totalWeightBytes > llcBytes / 2u) && (maxThreads > 1);

  if (useSmallLlcOcParallel) {
    // Small shared LLC (e.g. Raspberry Pi 4B 1 MB shared L2) with weights exceeding LLC/2 (e.g.
    // Piper cori-high 512-ch HiFi-GAN resblocks iC=512, oC=512, kW=11, W=11.5 MB):
    // Wave 139: Hoist the oC-parallel spin dispatch OUTSIDE the t0 chunk loop whenever the
    // leaky-activated input fits within 4 MB (or input leaky is unused), collapsing 2*ceil(oW/256)
    // spin barriers down to 1 (or 2) while keeping each worker's cPanel L2-warm.
    const int nOcTasks = std::max(1, std::min(maxThreads, static_cast<int>(std::max<LongType>(1, oC / 32))));
    const LongType chunkW = (iC <= 128 && oC <= 128) ? 512 : 256;
    const LongType maxSpan = (kW - 1) * dW;
    static thread_local std::vector<float> s_sharedInLeaky;
    const size_t fullInElems = static_cast<size_t>(iC) * static_cast<size_t>(iW);
    const bool singleBarrierOcLoop = !applyInputLeakyRelu || (fullInElems <= 1048576u);

    for (LongType b = 0; b < bS; ++b) {
      const float* inBatch = inBase + b * inBatchStride;
      const float* resBatch = resBase != nullptr ? (resBase + b * outBatchStride) : nullptr;
      const float* resBatch2 = resBase2 != nullptr ? (resBase2 + b * outBatchStride) : nullptr;
      const float* resBatch3 = resBase3 != nullptr ? (resBase3 + b * outBatchStride) : nullptr;
      float* outBatch = outBase + b * outBatchStride;
      std::atomic<bool> failed{false};

      if (singleBarrierOcLoop) {
        const float* effInBatch = inBatch;
        if (applyInputLeakyRelu && fullInElems > 0) {
          if (s_sharedInLeaky.size() < fullInElems) s_sharedInLeaky.resize(fullInElems);
          float* dstFull = s_sharedInLeaky.data();
          auto fillLeakyFull = [&](LongType icBegin, LongType icEnd) {
            for (LongType ic = icBegin; ic < icEnd; ++ic) {
              applyInputLeakyReluSliceF32(inBatch + ic * iW, dstFull + ic * iW, iW, inputLeakyAlpha);
            }
          };
          bool leakyPar = false;
          if (nOcTasks > 1 && fullInElems >= 32768u) {
            struct LeakyFullCtx {
              decltype(fillLeakyFull)* fn;
              LongType iC;
              int nTasks;
            } lctx{&fillLeakyFull, iC, nOcTasks};
            auto lfn = [](int tid, void* vctx) {
              auto* c = static_cast<LeakyFullCtx*>(vctx);
              const LongType ib = (static_cast<LongType>(tid) * c->iC) / c->nTasks;
              const LongType ie = (static_cast<LongType>(tid + 1) * c->iC) / c->nTasks;
              if (ib < ie) (*(c->fn))(ib, ie);
            };
            leakyPar = sd::detail::tryRunCpuWideSpinTasks(nOcTasks, lfn, &lctx);
          }
          if (!leakyPar) fillLeakyFull(0, iC);
          effInBatch = dstFull;
        }

        auto runOcAllChunks = [&](LongType ocBegin, LongType ocEnd) {
          const LongType ocLen = ocEnd - ocBegin;
          static thread_local std::vector<float> s_ocCPanel;
          const size_t cMaxNeed = static_cast<size_t>(ocLen) * static_cast<size_t>(std::min<LongType>(chunkW, oW));
          if (s_ocCPanel.size() < cMaxNeed) s_ocCPanel.resize(cMaxNeed);
          float* cPanel = s_ocCPanel.data();
          const LongType shift0 = -pW;
          for (LongType t0 = 0; t0 < oW; t0 += chunkW) {
            const LongType tw = std::min<LongType>(chunkW, oW - t0);
            const LongType k0Begin = std::max<LongType>(t0, -shift0);
            const LongType k0End = std::min<LongType>(t0 + tw, iW - shift0);
            const bool fullTap0 = (k0Begin == t0 && k0End == t0 + tw);
            if (!fullTap0) {
              std::memset(cPanel, 0, static_cast<size_t>(ocLen) * static_cast<size_t>(tw) * sizeof(float));
            }
            for (LongType k = 0; k < kW; ++k) {
              const LongType shift = k * dW - pW;
              const LongType cBegin = std::max<LongType>(t0, -shift);
              const LongType cEnd = std::min<LongType>(t0 + tw, iW - shift);
              const LongType len = cEnd - cBegin;
              if (len <= 0) continue;
              const float beta = (k == 0 && fullTap0) ? 0.0f : 1.0f;
              const float* inSlice = effInBatch + (cBegin + shift);
#if defined(__aarch64__)
              if (usePackedMicroA) {
                const float* wTapMicro = wMicroPtr + static_cast<size_t>(k) * microTapStride;
                const LongType pStart = ocBegin / kConv1dMicroMR;
                const LongType pCnt = (ocLen + kConv1dMicroMR - 1) / kConv1dMicroMR;
                conv1dPackedASgemmNeon_(ocLen, len, iC, wTapMicro, pStart, pCnt, inSlice, iW, beta,
                                        cPanel + (cBegin - t0), tw);
              } else
#endif
              {
                const float* wTap = wPtrA + k * tapStride;
                const float* wSlice = (transA == 'N') ? (wTap + ocBegin * iC) : (wTap + ocBegin);
                if (!sd::detail::fastSingleThreadSgemmF32(transA, 'N', ocLen, len, iC, 1.0f, wSlice, lda, inSlice,
                                                          iW, beta, cPanel + (cBegin - t0), tw)) {
                  failed.store(true, std::memory_order_relaxed);
                  return;
                }
              }
            }
            scatterPanelWithBiasResidualLeakyF32(cPanel, outBatch, biasPtr, resBatch, oW, ocBegin, ocEnd, t0, tw,
                                                 applyLeakyRelu, leakyAlpha, postScaleMode, postScaleVal, resBatch2,
                                                 resBatch3);
          }
        };

        bool ranPar = false;
        if (nOcTasks > 1) {
          struct OcAllCtx {
            decltype(runOcAllChunks)* fn;
            LongType oC;
#if defined(__aarch64__)
            LongType nPanels;
            bool alignPanels;
#endif
            int nTasks;
          } ctx{&runOcAllChunks, oC,
#if defined(__aarch64__)
                nMicroPanels, usePackedMicroA,
#endif
                nOcTasks};
          auto taskFn = [](int tid, void* vctx) {
            auto* c = static_cast<OcAllCtx*>(vctx);
            LongType cb = 0, ce = 0;
#if defined(__aarch64__)
            if (c->alignPanels) {
              const LongType p0 = (static_cast<LongType>(tid) * c->nPanels) / c->nTasks;
              const LongType p1 = (static_cast<LongType>(tid + 1) * c->nPanels) / c->nTasks;
              cb = std::min(c->oC, p0 * kConv1dMicroMR);
              ce = std::min(c->oC, p1 * kConv1dMicroMR);
            } else
#endif
            {
              cb = (static_cast<LongType>(tid) * c->oC) / c->nTasks;
              ce = (static_cast<LongType>(tid + 1) * c->oC) / c->nTasks;
            }
            if (cb < ce) (*(c->fn))(cb, ce);
          };
          ranPar = sd::detail::tryRunCpuWideSpinTasks(nOcTasks, taskFn, &ctx);
        }
        if (!ranPar) runOcAllChunks(0, oC);
        if (failed.load(std::memory_order_relaxed)) {
          THROW_EXCEPTION("could not execute fast 1D stride-1 LLC-blocked conv SGEMM");
        }
        continue;
      }

      for (LongType t0 = 0; t0 < oW; t0 += chunkW) {
        const LongType tw = std::min<LongType>(chunkW, oW - t0);
        const LongType inTileLo = applyInputLeakyRelu ? std::max<LongType>(0, t0 - pW) : 0;
        const LongType inTileHi = applyInputLeakyRelu ? std::min<LongType>(iW, t0 + tw + maxSpan - pW) : 0;
        const LongType inTileLen = applyInputLeakyRelu ? std::max<LongType>(0, inTileHi - inTileLo) : 0;
        const float* tileInBase = inBatch;
        LongType tileInStride = iW;
        if (applyInputLeakyRelu && inTileLen > 0) {
          const size_t need = static_cast<size_t>(iC) * static_cast<size_t>(inTileLen);
          if (s_sharedInLeaky.size() < need) s_sharedInLeaky.resize(need);
          float* dstTile = s_sharedInLeaky.data();
          auto fillLeaky = [&](LongType icBegin, LongType icEnd) {
            for (LongType ic = icBegin; ic < icEnd; ++ic) {
              applyInputLeakyReluSliceF32(inBatch + ic * iW + inTileLo, dstTile + ic * inTileLen, inTileLen,
                                          inputLeakyAlpha);
            }
          };
          bool leakyPar = false;
          if (nOcTasks > 1 && need >= 32768u) {
            struct LeakyCtx {
              decltype(fillLeaky)* fn;
              LongType iC;
              int nTasks;
            } lctx{&fillLeaky, iC, nOcTasks};
            auto lfn = [](int tid, void* vctx) {
              auto* c = static_cast<LeakyCtx*>(vctx);
              const LongType ib = (static_cast<LongType>(tid) * c->iC) / c->nTasks;
              const LongType ie = (static_cast<LongType>(tid + 1) * c->iC) / c->nTasks;
              if (ib < ie) (*(c->fn))(ib, ie);
            };
            leakyPar = sd::detail::tryRunCpuWideSpinTasks(nOcTasks, lfn, &lctx);
          }
          if (!leakyPar) fillLeaky(0, iC);
          tileInBase = dstTile;
          tileInStride = inTileLen;
        }

        const LongType shift0 = -pW;
        const LongType k0Begin = std::max<LongType>(t0, -shift0);
        const LongType k0End = std::min<LongType>(t0 + tw, iW - shift0);
        const bool fullTap0 = (k0Begin == t0 && k0End == t0 + tw);

        auto runOcChunk = [&](LongType ocBegin, LongType ocEnd) {
          const LongType ocLen = ocEnd - ocBegin;
          static thread_local std::vector<float> s_ocCPanel;
          const size_t cNeed = static_cast<size_t>(ocLen) * static_cast<size_t>(tw);
          if (s_ocCPanel.size() < cNeed) s_ocCPanel.resize(cNeed);
          float* cPanel = s_ocCPanel.data();
          if (!fullTap0) {
            std::memset(cPanel, 0, cNeed * sizeof(float));
          }
          for (LongType k = 0; k < kW; ++k) {
            const LongType shift = k * dW - pW;
            const LongType cBegin = std::max<LongType>(t0, -shift);
            const LongType cEnd = std::min<LongType>(t0 + tw, iW - shift);
            const LongType len = cEnd - cBegin;
            if (len <= 0) continue;
            const float beta = (k == 0 && fullTap0) ? 0.0f : 1.0f;
            const float* inSlice = applyInputLeakyRelu ? (tileInBase + ((cBegin + shift) - inTileLo))
                                                       : (inBatch + (cBegin + shift));
#if defined(__aarch64__)
            if (usePackedMicroA) {
              const float* wTapMicro = wMicroPtr + static_cast<size_t>(k) * microTapStride;
              const LongType pStart = ocBegin / kConv1dMicroMR;
              const LongType pCnt = (ocLen + kConv1dMicroMR - 1) / kConv1dMicroMR;
              conv1dPackedASgemmNeon_(ocLen, len, iC, wTapMicro, pStart, pCnt, inSlice, tileInStride, beta,
                                      cPanel + (cBegin - t0), tw);
            } else
#endif
            {
              const float* wTap = wPtrA + k * tapStride;
              const float* wSlice = (transA == 'N') ? (wTap + ocBegin * iC) : (wTap + ocBegin);
              if (!sd::detail::fastSingleThreadSgemmF32(transA, 'N', ocLen, len, iC, 1.0f, wSlice, lda, inSlice,
                                                        tileInStride, beta, cPanel + (cBegin - t0), tw)) {
                failed.store(true, std::memory_order_relaxed);
                return;
              }
            }
          }
          scatterPanelWithBiasResidualLeakyF32(cPanel, outBatch, biasPtr, resBatch, oW, ocBegin, ocEnd, t0, tw,
                                               applyLeakyRelu, leakyAlpha, postScaleMode, postScaleVal, resBatch2, resBatch3);
        };

        bool ranPar = false;
        if (nOcTasks > 1) {
          struct OcChunkCtx {
            decltype(runOcChunk)* fn;
            LongType oC;
#if defined(__aarch64__)
            LongType nPanels;
            bool alignPanels;
#endif
            int nTasks;
          } ctx{&runOcChunk, oC,
#if defined(__aarch64__)
                nMicroPanels, usePackedMicroA,
#endif
                nOcTasks};
          auto taskFn = [](int tid, void* vctx) {
            auto* c = static_cast<OcChunkCtx*>(vctx);
            LongType cb = 0, ce = 0;
#if defined(__aarch64__)
            if (c->alignPanels) {
              const LongType p0 = (static_cast<LongType>(tid) * c->nPanels) / c->nTasks;
              const LongType p1 = (static_cast<LongType>(tid + 1) * c->nPanels) / c->nTasks;
              cb = std::min(c->oC, p0 * kConv1dMicroMR);
              ce = std::min(c->oC, p1 * kConv1dMicroMR);
            } else
#endif
            {
              cb = (static_cast<LongType>(tid) * c->oC) / c->nTasks;
              ce = (static_cast<LongType>(tid + 1) * c->oC) / c->nTasks;
            }
            if (cb < ce) (*(c->fn))(cb, ce);
          };
          ranPar = sd::detail::tryRunCpuWideSpinTasks(nOcTasks, taskFn, &ctx);
        }
        if (!ranPar) runOcChunk(0, oC);
        if (failed.load(std::memory_order_relaxed)) {
          THROW_EXCEPTION("could not execute fast 1D stride-1 LLC-blocked conv SGEMM");
        }
      }
    }
    return true;
  }

  // Wave 81 + Wave 95 + Wave 106: On desktop/server CPUs with large LLC (> 2 MB, excludes Pi 4B's 1 MB shared L2),
  // use 2D (nOcTiles x nWTiles) tiling with ocLen >= 64 (oC / 64 maxOcTiles) and min width tile 128:
  // Kokoro [1,256,1260] -> 2x8 (ocLen=128, tw=160, nSub=1: cuts B-packing 2x, doubles M amortization, and drops
  // per-core L2 working set from 788 KB spill to ~426-530 KB vs 4x4!),
  // [1,128,7561] -> 2x8 (ocLen=64, 16-aligned tw=944/960, 16-aligned balSubW=320/304: zero false sharing & clean tails).
  int nOcTiles = 1;
  int nWTiles = nTasks;
  if (llcBytes > 2ULL * 1024ULL * 1024ULL && kW >= 3 && oC >= 128 && iC >= 32 && maxThreads >= 4) {
    const int maxOcTiles = std::min(maxThreads, static_cast<int>(oC / 64));
    int bestOc = 1;
    int bestW = nTasks;
    int bestScore = -1;
    for (int oct = maxOcTiles; oct >= 2; --oct) {
      const int maxWtByThreads = maxThreads / oct;
      const int maxWtByWidth = static_cast<int>(oW / 128);
      const int wt = std::min(maxWtByThreads, maxWtByWidth);
      if (wt < 1) continue;
      const int tot = oct * wt;
      if (tot < nTasks) continue;
      const bool aligned16 = (oC % (static_cast<LongType>(oct) * 16) == 0);
      // Prefer full thread utilization, 16-row-aligned ocLen>=64, and lower oct (less redundant B-packing).
      const int score = tot * 1024 + (aligned16 ? 256 : 0) + (maxOcTiles - oct);
      if (score > bestScore) {
        bestScore = score;
        bestOc = oct;
        bestW = wt;
      }
    }
    nOcTiles = bestOc;
    nWTiles = bestW;
  }
  const int totalTasks = nOcTiles * nWTiles;
  const LongType ocPerTask = (oC + nOcTiles - 1) / nOcTiles;

  const size_t llcBudgetBytes =
      (llcBytes <= 2ULL * 1024ULL * 1024ULL && totalWeightBytes < (llcBytes * 3u) / 4u)
          ? std::max<size_t>(llcBytes / 4u, (llcBytes * 3u) / 4u - totalWeightBytes)
          : (llcBytes / 2u);
  const size_t targetL2Bytes = (nOcTiles > 1)
      ? ((llcBytes >= 8ULL * 1024ULL * 1024ULL) ? (384ULL * 1024ULL) : (256ULL * 1024ULL))
      : std::min<size_t>(192ULL * 1024ULL,
                         std::max<size_t>(32ULL * 1024ULL, llcBudgetBytes / static_cast<size_t>(totalTasks)));
  // Account for s_inLeakyTile (+iC) and s_cPanel (+ocPerTask) so 4T workers on small shared LLCs
  // (e.g. Raspberry Pi 4B 1 MB shared L2) do not spill out of L2 and anti-scale vs 2T.
  const size_t activeCols = static_cast<size_t>(iC) * (applyInputLeakyRelu ? 2u : 1u) +
                            static_cast<size_t>(ocPerTask) * (kW >= 3 ? 2u : 1u);
  const size_t colPairBytes = activeCols * sizeof(float);
  LongType rawSubTileW = static_cast<LongType>(targetL2Bytes / std::max<size_t>(1u, colPairBytes));
  rawSubTileW = (rawSubTileW / 32) * 32;
  const LongType subTileW = std::max<LongType>(64, std::min<LongType>(1024, rawSubTileW));

  for (LongType b = 0; b < bS; ++b) {
    const float* inBatch = inBase + b * inBatchStride;
    const float* resBatch = resBase != nullptr ? (resBase + b * outBatchStride) : nullptr;
    const float* resBatch2 = resBase2 != nullptr ? (resBase2 + b * outBatchStride) : nullptr;
    const float* resBatch3 = resBase3 != nullptr ? (resBase3 + b * outBatchStride) : nullptr;
    float* outBatch = outBase + b * outBatchStride;
    std::atomic<bool> failed{false};

    auto runRange = [&](LongType ocBegin, LongType ocEnd, LongType wBegin, LongType wEnd) {
      const LongType ocLen = ocEnd - ocBegin;
      const LongType wSpan = wEnd - wBegin;
      if (ocLen <= 0 || wSpan <= 0) return;
      static thread_local std::vector<float> s_inLeakyTile;
      static thread_local std::vector<float> s_cPanel;
      const LongType maxSpan = (kW - 1) * dW;
      // Balance subtiles evenly across wSpan and align to 16 floats (64B) when nSub > 1 so SGEMM & scatterPanel
      // never emit odd-width remainder loops on interior subtiles (e.g. Kokoro 944 -> 320/320/304 vs 315/315/315).
      const LongType nSub = (wSpan <= (subTileW * 5) / 4) ? 1 : ((wSpan + subTileW - 1) / subTileW);
      LongType balSubW = std::max<LongType>(1, (wSpan + nSub - 1) / nSub);
      if (nSub > 1) {
        balSubW = std::min<LongType>(wSpan, ((balSubW + 15) & ~static_cast<LongType>(15)));
      }
      const bool useCPanel =
          (kW >= 3) && (static_cast<size_t>(ocLen) * static_cast<size_t>(balSubW) * sizeof(float) <= 192ULL * 1024ULL);
      for (LongType t0 = wBegin; t0 < wEnd; t0 += balSubW) {
        const LongType tw = std::min<LongType>(balSubW, wEnd - t0);
        const LongType inTileLo = applyInputLeakyRelu ? std::max<LongType>(0, t0 - pW) : 0;
        const LongType inTileHi = applyInputLeakyRelu ? std::min<LongType>(iW, t0 + tw + maxSpan - pW) : 0;
        const LongType inTileLen = applyInputLeakyRelu ? std::max<LongType>(0, inTileHi - inTileLo) : 0;
        const float* tileInBase = inBatch;
        LongType tileInStride = iW;
        if (applyInputLeakyRelu && inTileLen > 0) {
          const size_t need = static_cast<size_t>(iC) * static_cast<size_t>(inTileLen);
          if (s_inLeakyTile.size() < need) s_inLeakyTile.resize(need);
          float* dstTile = s_inLeakyTile.data();
          for (LongType ic = 0; ic < iC; ++ic) {
            applyInputLeakyReluSliceF32(inBatch + ic * iW + inTileLo, dstTile + ic * inTileLen, inTileLen,
                                        inputLeakyAlpha);
          }
          tileInBase = dstTile;
          tileInStride = inTileLen;
        }
        const LongType shift0 = -pW;
        const LongType k0Begin = std::max<LongType>(t0, -shift0);
        const LongType k0End = std::min<LongType>(t0 + tw, iW - shift0);
        const bool fullTap0 = (k0Begin == t0 && k0End == t0 + tw);
        if (useCPanel) {
          const size_t cNeed = static_cast<size_t>(ocLen) * static_cast<size_t>(tw);
          if (s_cPanel.size() < cNeed) s_cPanel.resize(cNeed);
          float* cPanel = s_cPanel.data();
          if (!fullTap0) {
            std::memset(cPanel, 0, cNeed * sizeof(float));
          }
          for (LongType k = 0; k < kW; ++k) {
            const LongType shift = k * dW - pW;
            const LongType cBegin = std::max<LongType>(t0, -shift);
            const LongType cEnd = std::min<LongType>(t0 + tw, iW - shift);
            const LongType len = cEnd - cBegin;
            if (len <= 0) continue;
            const float beta = (k == 0 && fullTap0) ? 0.0f : 1.0f;
            const float* inSlice = applyInputLeakyRelu ? (tileInBase + ((cBegin + shift) - inTileLo))
                                                       : (inBatch + (cBegin + shift));
#if defined(__aarch64__)
            if (usePackedMicroA) {
              const float* wTapMicro = wMicroPtr + static_cast<size_t>(k) * microTapStride;
              const LongType pStart = ocBegin / kConv1dMicroMR;
              const LongType pCnt = (ocLen + kConv1dMicroMR - 1) / kConv1dMicroMR;
              conv1dPackedASgemmNeon_(ocLen, len, iC, wTapMicro, pStart, pCnt, inSlice, tileInStride, beta,
                                      cPanel + (cBegin - t0), tw);
            } else
#endif
            {
              const float* wTap = wPtrA + k * tapStride;
              const float* wSlice = (transA == 'N') ? (wTap + ocBegin * iC) : (wTap + ocBegin);
              if (!sd::detail::fastSingleThreadSgemmF32(transA, 'N', ocLen, len, iC, 1.0f, wSlice, lda, inSlice,
                                                        tileInStride, beta, cPanel + (cBegin - t0), tw)) {
                failed.store(true, std::memory_order_relaxed);
                return;
              }
            }
          }
          scatterPanelWithBiasResidualLeakyF32(cPanel, outBatch, biasPtr, resBatch, oW, ocBegin, ocEnd, t0, tw,
                                               applyLeakyRelu, leakyAlpha, postScaleMode, postScaleVal, resBatch2, resBatch3);
        } else {
          if (!fullTap0) {
            for (LongType oc = ocBegin; oc < ocEnd; ++oc) {
              float* dstRow = outBatch + oc * oW + t0;
              const float bv = biasPtr != nullptr ? biasPtr[oc] : 0.0f;
              if (resBatch != nullptr) {
                const float* resRow = resBatch + oc * oW + t0;
                if (biasPtr != nullptr) {
                  PRAGMA_OMP_SIMD
                  for (LongType j = 0; j < tw; ++j) dstRow[j] = resRow[j] + bv;
                } else {
                  std::memcpy(dstRow, resRow, static_cast<size_t>(tw) * sizeof(float));
                }
              } else if (biasPtr != nullptr) {
                PRAGMA_OMP_SIMD
                for (LongType j = 0; j < tw; ++j) dstRow[j] = bv;
              } else {
                std::memset(dstRow, 0, static_cast<size_t>(tw) * sizeof(float));
              }
            }
          }
          for (LongType k = 0; k < kW; ++k) {
            const LongType shift = k * dW - pW;
            const LongType cBegin = std::max<LongType>(t0, -shift);
            const LongType cEnd = std::min<LongType>(t0 + tw, iW - shift);
            const LongType len = cEnd - cBegin;
            if (len <= 0) continue;
            const float beta = (k == 0 && fullTap0) ? 0.0f : 1.0f;
            const float* inSlice = applyInputLeakyRelu ? (tileInBase + ((cBegin + shift) - inTileLo))
                                                       : (inBatch + (cBegin + shift));
            float* outSlice = outBatch + ocBegin * oW + cBegin;
#if defined(__aarch64__)
            if (usePackedMicroA) {
              const float* wTapMicro = wMicroPtr + static_cast<size_t>(k) * microTapStride;
              const LongType pStart = ocBegin / kConv1dMicroMR;
              const LongType pCnt = (ocLen + kConv1dMicroMR - 1) / kConv1dMicroMR;
              conv1dPackedASgemmNeon_(ocLen, len, iC, wTapMicro, pStart, pCnt, inSlice, tileInStride, beta, outSlice, oW);
            } else
#endif
            {
              const float* wTap = wPtrA + k * tapStride;
              const float* wSlice = (transA == 'N') ? (wTap + ocBegin * iC) : (wTap + ocBegin);
              if (!sd::detail::fastSingleThreadSgemmF32(transA, 'N', ocLen, len, iC, 1.0f, wSlice, lda, inSlice,
                                                        tileInStride, beta, outSlice, oW)) {
                failed.store(true, std::memory_order_relaxed);
                return;
              }
            }
          }
          if (fullTap0) {
            applyBiasAndResidualTileF32(outBatch, biasPtr, resBatch, oW, ocBegin, ocEnd, t0, tw, applyLeakyRelu, leakyAlpha,
                                        postScaleMode, postScaleVal, resBatch2, resBatch3);
          } else if (applyLeakyRelu || postScaleMode != 0 || resBatch2 != nullptr || resBatch3 != nullptr) {
            applyBiasAndResidualTileF32(outBatch, nullptr, resBatch2, oW, ocBegin, ocEnd, t0, tw, applyLeakyRelu, leakyAlpha,
                                        postScaleMode, postScaleVal, resBatch3);
          }
        }
      }
    };

    bool ranParallel = false;
    if (totalTasks > 1) {
      struct ConvS1Ctx {
        decltype(runRange)* fn;
        LongType oC;
        LongType oW;
#if defined(__aarch64__)
        LongType nPanels;
        bool alignPanels;
#endif
        int nOcTiles;
        int nWTiles;
      } ctx{&runRange, oC, oW,
#if defined(__aarch64__)
            nMicroPanels, usePackedMicroA,
#endif
            nOcTiles, nWTiles};
      auto taskFn = [](int tid, void* vctx) {
        auto* c = static_cast<ConvS1Ctx*>(vctx);
        const int ocTid = tid / c->nWTiles;
        const int wTid = tid % c->nWTiles;
        LongType cb = 0, ce = c->oC;
        if (c->nOcTiles > 1) {
#if defined(__aarch64__)
          if (c->alignPanels) {
            const LongType p0 = (static_cast<LongType>(ocTid) * c->nPanels) / c->nOcTiles;
            const LongType p1 = (static_cast<LongType>(ocTid + 1) * c->nPanels) / c->nOcTiles;
            cb = std::min(c->oC, p0 * kConv1dMicroMR);
            ce = std::min(c->oC, p1 * kConv1dMicroMR);
          } else
#endif
          {
            cb = (static_cast<LongType>(ocTid) * c->oC) / c->nOcTiles;
            ce = (static_cast<LongType>(ocTid + 1) * c->oC) / c->nOcTiles;
          }
        }
        const LongType nBlocks16 = (c->oW + 15) / 16;
        const LongType b0 = (static_cast<LongType>(wTid) * nBlocks16) / c->nWTiles;
        const LongType b1 = (static_cast<LongType>(wTid + 1) * nBlocks16) / c->nWTiles;
        const LongType wb = std::min<LongType>(c->oW, b0 * 16);
        const LongType we = std::min<LongType>(c->oW, b1 * 16);
        if (cb < ce && wb < we) (*(c->fn))(cb, ce, wb, we);
      };
      ranParallel = sd::detail::tryRunCpuWideSpinTasks(totalTasks, taskFn, &ctx);
    }
    if (!ranParallel) {
      runRange(0, oC, 0, oW);
    }
    if (failed.load(std::memory_order_relaxed)) {
      THROW_EXCEPTION("could not execute fast 1D stride-1 tiled conv SGEMM");
    }
  }
  return true;
}

#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
bool tryRunOneDnnFast1dConvS1F32(const WindowRegion& region, NDArray* x, NDArray* w, NDArray* bias, NDArray* z) {
  if (!region.channelsFirst || region.spatial != 1) return false;
  return tryRunOneDnnFast1dConvS1F32Core(x, w, bias, /*residual=*/nullptr, z, region.kernel[0], region.strides[0],
                                         region.padsBegin[0], region.dilations[0], region.channelsFirst,
                                         region.weightLayout);
}
#endif
#endif  // SD_FAST_CONV1D_HAS_ST_SGEMM
}  // namespace

#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
namespace {
// dnnl::convolution_forward or dnnl::deconvolution_forward, ported from
// conv2dMKLDNN / depthwiseConv2dMKLDNN / deconv2dMKLDNN's forward halves.
struct ForwardArtifact {
  dnnl::memory::desc xUser, wUser, zUser;
  dnnl::memory::desc srcDesc, wDesc, dstDesc;
  bool deconv = false;
  dnnl::convolution_forward::primitive_desc convPd;
  dnnl::convolution_forward convPrimitive;
  dnnl::deconvolution_forward::primitive_desc deconvPd;
  dnnl::deconvolution_forward deconvPrimitive;
  bool hasBias = false;

  // Lightweight descriptor-only memory handles (no owned activation buffers) and
  // pre-built reorders. Activation scratch and user-mode primitive scratchpad come
  // from oneDnnConvThreadScratch() (preventing per-primitive concurrent_scratchpad_t
  // retention under DNNL_ENABLE_CONCURRENT_EXEC=ON) and packed weights come from
  // oneDnnConvPackedWeightCache().
  dnnl::memory xUserMem, wUserMem, zUserMem, biasMem;
  size_t convScratchBytes = 0;
  dnnl::memory convScratchMem;
  bool needSrcReorder = false;
  size_t srcScratchBytes = 0;
  dnnl::memory srcScratchMem;
  dnnl::reorder srcReorder;
  size_t srcReorderScratchBytes = 0;
  dnnl::memory srcReorderScratchMem;
  bool needWeightsReorder = false;
  size_t wScratchBytes = 0;
  dnnl::memory wScratchMem;
  dnnl::reorder wReorder;
  size_t wReorderScratchBytes = 0;
  dnnl::memory wReorderScratchMem;
  bool needDstReorder = false;
  size_t dstScratchBytes = 0;
  dnnl::memory dstScratchMem;
  dnnl::reorder dstReorder;
  size_t dstReorderScratchBytes = 0;
  dnnl::memory dstReorderScratchMem;
  std::string implInfo;
};

ForwardArtifact buildForward(NDArray* x, NDArray* w, NDArray* z, const WindowRegion& region, ConvKind kind,
                             NDArray* bias) {
  ForwardArtifact built;
  built.deconv = kind == ConvKind::DECONV;
  const ConvGeometry g = buildConvGeometry(x, z, w, region, built.deconv, kind == ConvKind::DEPTHWISE);
  // One element type per operand: every uniform row has x == w == z == bias, but the quantized
  // INT8/UINT8 x INT8 -> FLOAT32 rows (appendOneDnnConvolutionOps) read u8/s8 data, s8 weights
  // and an f32 bias/output -- a single x-derived type described all four as u8/s8 and dnnl
  // rejected (or misread) the weights, bias and destination.
  const auto xType = onednnUtils::storageType(x->dataType());
  const auto wType = onednnUtils::storageType(w->dataType());
  const auto zType = onednnUtils::storageType(z->dataType());
  built.xUser = convDataUserDesc(*x, g.xDims, xType, g);
  built.zUser = convDataUserDesc(*z, g.zDims, zType, g);
  built.wUser = convWeightUserDesc(*w, g, wType, region.spatial);
  dnnl::memory::desc wMkl(g.wDims, wType, dnnl::memory::format_tag::any);

  built.hasBias = bias != nullptr;
  dnnl::memory::desc bMkl;
  if (built.hasBias)
    bMkl = dnnl::memory::desc({g.zDims[1]}, onednnUtils::storageType(bias->dataType()), dnnl::memory::format_tag::x);

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  const dnnl::memory::desc xAny(g.xDims, xType, dnnl::memory::format_tag::any);
  const dnnl::memory::desc zAny(g.zDims, zType, dnnl::memory::format_tag::any);
  dnnl::primitive_attr userScratchAttr = kernelspec::oneDnnStrictAttr();
  userScratchAttr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
  if (built.deconv) {
    built.deconvPd = dnnl::deconvolution_forward::primitive_desc(
        engine, dnnl::prop_kind::forward_inference, dnnl::algorithm::deconvolution_direct, xAny, wMkl, bMkl, zAny,
        g.strides, g.dilation, g.padding, g.paddingR, userScratchAttr);
    built.deconvPrimitive = dnnl::deconvolution_forward(built.deconvPd);
    const auto spDesc = built.deconvPd.scratchpad_desc();
    built.convScratchBytes = spDesc.get_size();
    if (built.convScratchBytes > 0) built.convScratchMem = dnnl::memory(spDesc, engine, DNNL_MEMORY_NONE);
    built.implInfo = built.deconvPd.impl_info_str();
  } else {
    built.convPd = dnnl::convolution_forward::primitive_desc(engine, dnnl::prop_kind::forward_inference,
                                                             dnnl::algorithm::convolution_auto, xAny, wMkl, bMkl,
                                                             zAny, g.strides, g.dilation, g.padding, g.paddingR,
                                                             userScratchAttr);
    built.convPrimitive = dnnl::convolution_forward(built.convPd);
    const auto spDesc = built.convPd.scratchpad_desc();
    built.convScratchBytes = spDesc.get_size();
    if (built.convScratchBytes > 0) built.convScratchMem = dnnl::memory(spDesc, engine, DNNL_MEMORY_NONE);
    built.implInfo = built.convPd.impl_info_str();
  }

  built.srcDesc = built.deconv ? built.deconvPd.src_desc() : built.convPd.src_desc();
  built.wDesc = built.deconv ? built.deconvPd.weights_desc() : built.convPd.weights_desc();
  built.dstDesc = built.deconv ? built.deconvPd.dst_desc() : built.convPd.dst_desc();
  built.xUserMem = dnnl::memory(built.xUser, engine, DNNL_MEMORY_NONE);
  built.wUserMem = dnnl::memory(built.wUser, engine, DNNL_MEMORY_NONE);
  built.zUserMem = dnnl::memory(built.zUser, engine, DNNL_MEMORY_NONE);
  if (built.hasBias) {
    const dnnl::memory::desc bDesc = built.deconv ? built.deconvPd.bias_desc() : built.convPd.bias_desc();
    built.biasMem = dnnl::memory(bDesc, engine, DNNL_MEMORY_NONE);
  }
  built.needSrcReorder = (built.srcDesc != built.xUser);
  if (built.needSrcReorder) {
    built.srcScratchBytes = built.srcDesc.get_size();
    built.srcScratchMem = dnnl::memory(built.srcDesc, engine, DNNL_MEMORY_NONE);
    dnnl::reorder::primitive_desc srcPd(engine, built.xUser, engine, built.srcDesc, userScratchAttr);
    built.srcReorder = dnnl::reorder(srcPd);
    const auto spDesc = srcPd.scratchpad_desc();
    built.srcReorderScratchBytes = spDesc.get_size();
    if (built.srcReorderScratchBytes > 0) built.srcReorderScratchMem = dnnl::memory(spDesc, engine, DNNL_MEMORY_NONE);
  }
  built.needWeightsReorder = (built.wDesc != built.wUser);
  if (built.needWeightsReorder) {
    built.wScratchBytes = built.wDesc.get_size();
    built.wScratchMem = dnnl::memory(built.wDesc, engine, DNNL_MEMORY_NONE);
    dnnl::reorder::primitive_desc wPd(engine, built.wUser, engine, built.wDesc, userScratchAttr);
    built.wReorder = dnnl::reorder(wPd);
    const auto spDesc = wPd.scratchpad_desc();
    built.wReorderScratchBytes = spDesc.get_size();
    if (built.wReorderScratchBytes > 0) built.wReorderScratchMem = dnnl::memory(spDesc, engine, DNNL_MEMORY_NONE);
  }
  built.needDstReorder = (built.dstDesc != built.zUser);
  if (built.needDstReorder) {
    built.dstScratchBytes = built.dstDesc.get_size();
    built.dstScratchMem = dnnl::memory(built.dstDesc, engine, DNNL_MEMORY_NONE);
    dnnl::reorder::primitive_desc dstPd(engine, built.dstDesc, engine, built.zUser, userScratchAttr);
    built.dstReorder = dnnl::reorder(dstPd);
    const auto spDesc = dstPd.scratchpad_desc();
    built.dstReorderScratchBytes = spDesc.get_size();
    if (built.dstReorderScratchBytes > 0) built.dstReorderScratchMem = dnnl::memory(spDesc, engine, DNNL_MEMORY_NONE);
  }
  return built;
}

//////////////////////////////////////////////////////////////////////////
// Backward (CONV_IM2COL_GEMM_BP / DEPTHWISE_IM2COL_GEMM_BP /
// DECONV_GEMM_COL2IM_BP): dnnl::convolution_backward_data/_weights or
// dnnl::deconvolution_backward_data/_weights, ported from conv2dBpMKLDNN /
// depthwiseConv2dBpMKLDNN / deconv2dBpMKLDNN. `x` may be nullptr for the
// deconv2d_tf-shaped data-gradient-only row (no weight/bias gradient output
// either); `xLike` (never null) supplies the shared geometry in that case
// (gradI's own, already-allocated shape).
struct BackwardArtifact {
  dnnl::memory::desc xUser, gradIUser, wUser, gradOUser, gradWUser;
  bool deconv = false;

  dnnl::convolution_forward::primitive_desc convHintPd;
  dnnl::convolution_backward_data::primitive_desc convDataPd;
  dnnl::convolution_backward_data convDataPrimitive;
  dnnl::convolution_backward_weights::primitive_desc convWeightsPd;
  dnnl::convolution_backward_weights convWeightsPrimitive;

  dnnl::deconvolution_forward::primitive_desc deconvHintPd;
  dnnl::deconvolution_backward_data::primitive_desc deconvDataPd;
  dnnl::deconvolution_backward_data deconvDataPrimitive;
  dnnl::deconvolution_backward_weights::primitive_desc deconvWeightsPd;
  dnnl::deconvolution_backward_weights deconvWeightsPrimitive;

  bool hasDataGrad = false;
  bool hasWeightGrad = false;
};

BackwardArtifact buildBackward(NDArray* x, NDArray* xLike, NDArray* w, NDArray* gradO, NDArray* gradI,
                               NDArray* gradW, NDArray* gradB, const WindowRegion& region, ConvKind kind) {
  BackwardArtifact built;
  built.deconv = kind == ConvKind::DECONV;
  const ConvGeometry g = buildConvGeometry(xLike, gradO, w, region, built.deconv, kind == ConvKind::DEPTHWISE);
  const auto gradOType = onednnUtils::storageType(gradO->dataType());
  built.gradOUser = convDataUserDesc(*gradO, g.zDims, gradOType, g);
  built.wUser = convWeightUserDesc(*w, g, gradOType, region.spatial);
  dnnl::memory::desc wMkl(g.wDims, gradOType, dnnl::memory::format_tag::any);

  dnnl::memory::desc gradBMkl;
  if (gradB != nullptr) gradBMkl = dnnl::memory::desc({g.zDims[1]}, onednnUtils::storageType(gradB->dataType()),
                                                      dnnl::memory::format_tag::x);

  auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
  const dnnl::memory::desc xAny(g.xDims, gradOType, dnnl::memory::format_tag::any);
  const dnnl::memory::desc zAny(g.zDims, gradOType, dnnl::memory::format_tag::any);

  if (built.deconv) {
    // deconv2d_bp.cpp/deconv3d_bp.cpp's own forward hint uses forward_inference
    // (unlike conv2d_bp.cpp's forward_training); preserved exactly here.
    built.deconvHintPd = dnnl::deconvolution_forward::primitive_desc(
        engine, dnnl::prop_kind::forward_inference, dnnl::algorithm::deconvolution_direct, xAny, wMkl, gradBMkl, zAny,
        g.strides, g.dilation, g.padding, g.paddingR, kernelspec::oneDnnStrictAttr());
  } else {
    built.convHintPd = dnnl::convolution_forward::primitive_desc(engine, dnnl::prop_kind::forward_training,
                                                                  dnnl::algorithm::convolution_auto, xAny, wMkl,
                                                                  gradBMkl, zAny, g.strides, g.dilation, g.padding,
                                                                  g.paddingR, kernelspec::oneDnnStrictAttr());
  }

  if (gradI != nullptr) {
    built.gradIUser = convDataUserDesc(*gradI, g.xDims, onednnUtils::storageType(gradI->dataType()), g);
    if (built.deconv) {
      built.deconvDataPd = dnnl::deconvolution_backward_data::primitive_desc(
          engine, dnnl::algorithm::deconvolution_direct, xAny, wMkl, zAny, g.strides, g.dilation, g.padding,
          g.paddingR, built.deconvHintPd, kernelspec::oneDnnStrictAttr());
      built.deconvDataPrimitive = dnnl::deconvolution_backward_data(built.deconvDataPd);
    } else {
      built.convDataPd = dnnl::convolution_backward_data::primitive_desc(engine, dnnl::algorithm::convolution_auto,
                                                                          xAny, wMkl, zAny, g.strides, g.dilation,
                                                                          g.padding, g.paddingR, built.convHintPd,
                                                                          kernelspec::oneDnnStrictAttr());
      built.convDataPrimitive = dnnl::convolution_backward_data(built.convDataPd);
    }
    built.hasDataGrad = true;
  }
  if (gradW != nullptr) {
    built.xUser = convDataUserDesc(*x, g.xDims, onednnUtils::storageType(x->dataType()), g);
    const auto gradWType = onednnUtils::storageType(gradW->dataType());
    dnnl::memory::desc gradWMkl(g.wDims, gradWType, dnnl::memory::format_tag::any);
    built.gradWUser = convWeightUserDesc(*gradW, g, gradWType, region.spatial);
    if (built.deconv) {
      built.deconvWeightsPd = dnnl::deconvolution_backward_weights::primitive_desc(
          engine, dnnl::algorithm::deconvolution_direct, xAny, gradWMkl, gradBMkl, zAny, g.strides, g.dilation,
          g.padding, g.paddingR, built.deconvHintPd, kernelspec::oneDnnStrictAttr());
      built.deconvWeightsPrimitive = dnnl::deconvolution_backward_weights(built.deconvWeightsPd);
    } else {
      built.convWeightsPd = dnnl::convolution_backward_weights::primitive_desc(
          engine, dnnl::algorithm::convolution_auto, xAny, gradWMkl, gradBMkl, zAny, g.strides, g.dilation,
          g.padding, g.paddingR, built.convHintPd, kernelspec::oneDnnStrictAttr());
      built.convWeightsPrimitive = dnnl::convolution_backward_weights(built.convWeightsPd);
    }
    built.hasWeightGrad = true;
  }
  return built;
}

}  // namespace

//////////////////////////////////////////////////////////////////////////
// The window region of `call`, decoded once per call through its DelegationCallState.
static const WindowRegion& convolutionRegion(const ResolvedProgramCall& call,
                                             kernelspec::DelegationCallState& state) {
  return state.region<WindowRegion>(call,
                                    [](const ResolvedProgramCall& c) { return kernelspec::decodeWindowRegion(c); });
}

class OneDnnConvolutionPrimitive final : public kernelspec::StatefulVendorPrimitive {
 public:
  const char* name() const override { return "oneDNN convolution"; }

  std::string capability(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
                         const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) const override {
    const WindowRegion& region = convolutionRegion(call, state);
    if (!region.ok()) return region.reason;
    if (region.spatial < 1 || region.spatial > 3) return "oneDNN convolution supports spatial rank 1-3 only";
    if (region.roles[1] < 0 || static_cast<size_t>(region.roles[1]) >= inputs.size())
      return "the convolution region names no weights operand";
    NDArray* w = inputs.at(static_cast<size_t>(region.roles[1]));
    if (w == nullptr || w->isEmpty()) return "oneDNN convolution weights operand is empty";
    // The ISA gate is on the floating type the primitive computes in. For the uniform rows that is
    // the weights' own storage; INT8 weights reach this primitive only through the quantized
    // INT8/UINT8 x INT8 -> FLOAT32 rows, whose s8 product accumulates in s32 (supported on every
    // x64 ISA oneDNN runs on) and is dequantized into the FLOAT32 destination -- gating on INT8
    // itself (never an ISA-computed float type) declined every quantized call, so those rows were
    // dead and native (which has no mixed u8/s8 kernel) failed instead.
    const DataType isaType =
        w->dataType() == DataType::INT8 && !outputs.empty() && outputs[0] != nullptr ? outputs[0]->dataType()
                                                                                       : w->dataType();
    if (!kernelspec::oneDnnIsaComputes(isaType, kernelspec::OneDnnTypeCheck::DATA_TYPE))
      return "oneDNN convolution storage type has no ISA support";

    const auto in = [&](LongType idx) -> NDArray* {
      return idx >= 0 && static_cast<size_t>(idx) < inputs.size() ? inputs.at(static_cast<size_t>(idx)) : nullptr;
    };
    const auto out = [&](LongType idx) -> NDArray* {
      return idx >= 0 && static_cast<size_t>(idx) < outputs.size() ? outputs.at(static_cast<size_t>(idx)) : nullptr;
    };
    NDArray* x = in(region.roles[0]);
    NDArray* gradO = in(region.extended[1]);
    NDArray* gradI = out(region.extended[2]);
    NDArray* gradW = out(region.extended[3]);

    if (region.forwardOnly()) {
      if (x == nullptr || x->isEmpty()) return "oneDNN convolution has no data input";
      if (outputs.empty() || outputs[0] == nullptr || outputs[0]->isEmpty())
        return "oneDNN convolution has no output";
    } else {
      if (gradO == nullptr || gradO->isEmpty()) return "oneDNN convolution backward has no upstream gradient";
      if (gradI == nullptr && gradW == nullptr)
        return "oneDNN convolution backward names no gradient output";
      if (gradW != nullptr && (x == nullptr || x->isEmpty()))
        return "oneDNN convolution's weight gradient needs the original data input";
    }

    const ConvKind kind = kindOfExpansion(region.expansion);
    std::vector<LongType> weightShape(static_cast<size_t>(w->rankOf()));
    for (int i = 0; i < w->rankOf(); ++i) weightShape[static_cast<size_t>(i)] = w->sizeAt(i);
    const WindowWeights ww = kernelspec::windowWeights(region, weightShape, kind == ConvKind::DEPTHWISE);
    if (!ww.reason.empty()) return ww.reason;

    // The quantized INT8/UINT8 x INT8 -> FLOAT32 rows below (x is only ever reachable here
    // through one of THOSE rows: no other registration in this file sets the weight storage
    // to INT8). oneDNN's int8 convolution/deconvolution accumulates the quantized pair in s32
    // and saturates, exactly like OneDnnMatmulPrimitive::mixedRejection's u8/s8 x s8 pair; the
    // per-output contraction length (kernel volume, times the per-group input-channel count for
    // a non-grouped family -- depthwise's groups == iC, so each group contracts over the kernel
    // window alone) must stay low enough that no partial s32 sum can overflow (|x*y| <= 128*128
    // per step).
    if (w->dataType() == DataType::INT8 && x != nullptr) {
      if (!kernelspec::oneDnnInt8ProductExact())
        return "oneDNN convolution: without VNNI this CPU's u8/s8 x s8 product saturates at 16 bits";
      const LongType groupChannels = kind == ConvKind::DEPTHWISE ? 1 : channelExtent(x, region.channelsFirst);
      LongType extent = groupChannels;
      for (int i = 0; i < region.spatial; ++i) extent *= region.kernel[i];
      if (extent > std::numeric_limits<int32_t>::max() / (128 * 128))
        return "oneDNN convolution: s32 accumulation over " + std::to_string(extent) + " terms can saturate";
    }
    return "";
  }

  Status run(const ResolvedProgramCall& call, const std::vector<NDArray*>& inputs,
            const std::vector<NDArray*>& outputs, kernelspec::DelegationCallState& state) override {
    // The region capability() decoded for this call.
    const WindowRegion& region = convolutionRegion(call, state);
    const ConvKind kind = kindOfExpansion(region.expansion);
    const auto in =[&](LongType idx) -> NDArray* { return idx >= 0 ? inputs.at(static_cast<size_t>(idx)) : nullptr; };
    const auto out = [&](LongType idx) -> NDArray* {
      return idx >= 0 ? outputs.at(static_cast<size_t>(idx)) : nullptr;
    };
    NDArray* x = in(region.roles[0]);
    NDArray* w = in(region.roles[1]);
    NDArray* ownBias = in(region.roles[2]);

    if (region.forwardOnly()) return runForward(call, region, kind, x, w, ownBias, outputs.at(0));

    NDArray* gradO = in(region.extended[1]);
    NDArray* gradI = out(region.extended[2]);
    NDArray* gradW = out(region.extended[3]);
    NDArray* gradB = out(region.extended[5]);
    return runBackward(call, region, kind, x, w, gradO, gradI, gradW, gradB);
  }

  Status runForward(const ResolvedProgramCall& call, const WindowRegion& region, ConvKind kind, NDArray* x,
                    NDArray* w, NDArray* bias, NDArray* z) {
    const bool diagConv1d = (region.spatial == 1 && sd::graph::dspDiagEnabled(sd::graph::DSP_DIAG_TIMING) &&
                             sd::graph::dspDiagLevel() == sd::graph::DSP_LEVEL_FULL);
    const auto tStart = diagConv1d ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (kind == ConvKind::DECONV && tryRunOneDnnFast1dDeconvF32(region, x, w, bias, z)) {
      if (diagConv1d) {
        const double totalUs =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tStart).count();
        DSP_DIAG(TIMING,
                 "onednn_conv1d_detail kind=deconv in=[%lld,%lld,%lld] out=[%lld,%lld,%lld] k=%lld s=%lld d=%lld "
                 "p=%lld impl=fast_deconv1d_sgemm needR=(0,0,0) wConst=%d total_us=%.1f",
                 static_cast<long long>(x->sizeAt(0)), static_cast<long long>(channelExtent(x, region.channelsFirst)),
                 static_cast<long long>(region.spatialInput[0]), static_cast<long long>(z->sizeAt(0)),
                 static_cast<long long>(channelExtent(z, region.channelsFirst)),
                 static_cast<long long>(region.spatialOutput[0]), static_cast<long long>(region.kernel[0]),
                 static_cast<long long>(region.strides[0]), static_cast<long long>(region.dilations[0]),
                 static_cast<long long>(region.padsBegin[0]),
                 (w->dataBuffer() != nullptr && w->dataBuffer()->isConstant) ? 1 : 0, totalUs);
      }
      return Status::OK;
    }
    if (kind == ConvKind::PLAIN && tryRunOneDnnFast1dConvF32(region, x, w, bias, z)) {
      if (diagConv1d) {
        const double totalUs =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tStart).count();
        DSP_DIAG(TIMING,
                 "onednn_conv1d_detail kind=plain in=[%lld,%lld,%lld] out=[%lld,%lld,%lld] k=%lld s=%lld d=%lld "
                 "p=%lld impl=fast_pointwise_sgemm needR=(0,0,0) wConst=%d total_us=%.1f",
                 static_cast<long long>(x->sizeAt(0)), static_cast<long long>(channelExtent(x, region.channelsFirst)),
                 static_cast<long long>(region.spatialInput[0]), static_cast<long long>(z->sizeAt(0)),
                 static_cast<long long>(channelExtent(z, region.channelsFirst)),
                 static_cast<long long>(region.spatialOutput[0]), static_cast<long long>(region.kernel[0]),
                 static_cast<long long>(region.strides[0]), static_cast<long long>(region.dilations[0]),
                 static_cast<long long>(region.padsBegin[0]),
                 (w->dataBuffer() != nullptr && w->dataBuffer()->isConstant) ? 1 : 0, totalUs);
      }
      return Status::OK;
    }
#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL
    if (kind == ConvKind::PLAIN && tryRunOneDnnFast1dConvS1F32(region, x, w, bias, z)) {
      if (diagConv1d) {
        const double totalUs =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tStart).count();
        DSP_DIAG(TIMING,
                 "onednn_conv1d_detail kind=plain in=[%lld,%lld,%lld] out=[%lld,%lld,%lld] k=%lld s=%lld d=%lld "
                 "p=%lld impl=fast_conv1d_s1_sgemm needR=(0,0,0) wConst=%d total_us=%.1f",
                 static_cast<long long>(x->sizeAt(0)), static_cast<long long>(channelExtent(x, region.channelsFirst)),
                 static_cast<long long>(region.spatialInput[0]), static_cast<long long>(z->sizeAt(0)),
                 static_cast<long long>(channelExtent(z, region.channelsFirst)),
                 static_cast<long long>(region.spatialOutput[0]), static_cast<long long>(region.kernel[0]),
                 static_cast<long long>(region.strides[0]), static_cast<long long>(region.dilations[0]),
                 static_cast<long long>(region.padsBegin[0]),
                 (w->dataBuffer() != nullptr && w->dataBuffer()->isConstant) ? 1 : 0, totalUs);
      }
      return Status::OK;
    }
#endif
#if NOT_EXCLUDED(OP_depthwise_conv2d) || NOT_EXCLUDED(OP_sconv2d)
    // Wave 122 CPU: Direct AVX2/NEON spin-pool depthwise conv2d fast path before building a
    // grouped oneDNN primitive (e.g. Kokoro slot 1915 [1,1090,1,128] on shape-change / warmup:
    // 12.33 ms -> 0.035 ms, ~350x faster).
    if (kind == ConvKind::DEPTHWISE && region.spatial == 2 &&
        x != nullptr && w != nullptr && z != nullptr &&
        x->dataType() == DataType::FLOAT32 && z->dataType() == DataType::FLOAT32 &&
        (w->dataType() == DataType::FLOAT32 || w->dataType() == DataType::HALF ||
         w->dataType() == DataType::BFLOAT16) &&
        (bias == nullptr || bias->dataType() == DataType::FLOAT32) &&
        x->dataBuffer() != z->dataBuffer() && w->dataBuffer() != z->dataBuffer() &&
        (bias == nullptr || bias->dataBuffer() != z->dataBuffer()) &&
        region.weightLayout >= 0 && region.weightLayout <= 2 &&
        region.padsBegin[0] >= 0 && region.padsBegin[1] >= 0 &&
        sd::ops::helpers::tryRunCpuDirectDepthwiseConv2dF32(
            x, w, bias, z,
            region.kernel[0], region.kernel[1],
            region.strides[0], region.strides[1],
            region.padsBegin[0], region.padsBegin[1],
            region.dilations[0], region.dilations[1],
            /*paddingMode=*/0, region.channelsFirst ? 1 : 0, region.weightLayout)) {
      return Status::OK;
    }
#endif
    ForwardArtifact& artifact =
        _forward.getOrBuild(call, [&]() { return buildForward(x, w, z, region, kind, bias); });
    const auto tAfterBuild = diagConv1d ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
    dnnl::stream& stream = onednnUtils::threadStream();
    auto& scratch = oneDnnConvThreadScratch();
    std::vector<uint8_t> transientSrc, transientDst, transientW, transientSp;

    artifact.xUserMem.set_data_handle(x->buffer());
    artifact.zUserMem.set_data_handle(z->buffer());
    if (artifact.needSrcReorder) {
      artifact.srcScratchMem.set_data_handle(scratch.src.acquire(artifact.srcScratchBytes, transientSrc));
      dnnl_exec_arg_t srcArgs[3];
      int nSrcArgs = 0;
      srcArgs[nSrcArgs++] = {DNNL_ARG_FROM, artifact.xUserMem.get()};
      srcArgs[nSrcArgs++] = {DNNL_ARG_TO, artifact.srcScratchMem.get()};
      if (artifact.srcReorderScratchBytes > 0) {
        artifact.srcReorderScratchMem.set_data_handle(
            scratch.scratchpad.acquire(artifact.srcReorderScratchBytes, transientSp));
        srcArgs[nSrcArgs++] = {DNNL_ARG_SCRATCHPAD, artifact.srcReorderScratchMem.get()};
      }
      const dnnl_status_t st = dnnl_primitive_execute(artifact.srcReorder.get(), stream.get(), nSrcArgs, srcArgs);
      if (st != dnnl_success) throw dnnl::error(st, "could not reorder convolution src");
    }
    const auto tAfterSrc = diagConv1d ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    dnnl_memory_t weightsHandle = nullptr;
    if (artifact.needWeightsReorder) {
      artifact.wUserMem.set_data_handle(w->buffer());
      if (oneDnnConvIsDenseContiguousOrPermuted(w)) {
        const size_t wBytes = static_cast<size_t>(w->lengthOf()) * w->sizeOfT();
        dnnl::memory& packed = oneDnnConvPackedWeightCache().getOrPack(
            w->buffer(), w->dataBuffer(), artifact.wUser, artifact.wDesc, wBytes, engine, stream, artifact.wUserMem,
            artifact.wReorder, artifact.wReorderScratchBytes, artifact.wReorderScratchMem, scratch.scratchpad);
        weightsHandle = packed.get();
      } else {
        artifact.wScratchMem.set_data_handle(scratch.nonDenseWeights.acquire(artifact.wScratchBytes, transientW));
        dnnl_exec_arg_t wArgs[3];
        int nWArgs = 0;
        wArgs[nWArgs++] = {DNNL_ARG_FROM, artifact.wUserMem.get()};
        wArgs[nWArgs++] = {DNNL_ARG_TO, artifact.wScratchMem.get()};
        if (artifact.wReorderScratchBytes > 0) {
          artifact.wReorderScratchMem.set_data_handle(
              scratch.scratchpad.acquire(artifact.wReorderScratchBytes, transientSp));
          wArgs[nWArgs++] = {DNNL_ARG_SCRATCHPAD, artifact.wReorderScratchMem.get()};
        }
        const dnnl_status_t st = dnnl_primitive_execute(artifact.wReorder.get(), stream.get(), nWArgs, wArgs);
        if (st != dnnl_success) throw dnnl::error(st, "could not reorder convolution weights");
        weightsHandle = artifact.wScratchMem.get();
      }
    } else {
      artifact.wUserMem.set_data_handle(w->buffer());
      weightsHandle = artifact.wUserMem.get();
    }
    const auto tAfterW = diagConv1d ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    if (artifact.needDstReorder) {
      artifact.dstScratchMem.set_data_handle(scratch.dst.acquire(artifact.dstScratchBytes, transientDst));
    }

    dnnl_exec_arg_t execArgs[5];
    int nArgs = 0;
    execArgs[nArgs++] = {DNNL_ARG_SRC, (artifact.needSrcReorder ? artifact.srcScratchMem : artifact.xUserMem).get()};
    execArgs[nArgs++] = {DNNL_ARG_WEIGHTS, weightsHandle};
    execArgs[nArgs++] = {DNNL_ARG_DST, (artifact.needDstReorder ? artifact.dstScratchMem : artifact.zUserMem).get()};
    if (artifact.hasBias && bias != nullptr) {
      artifact.biasMem.set_data_handle(const_cast<void*>(bias->buffer()));
      execArgs[nArgs++] = {DNNL_ARG_BIAS, artifact.biasMem.get()};
    }
    if (artifact.convScratchBytes > 0) {
      artifact.convScratchMem.set_data_handle(scratch.scratchpad.acquire(artifact.convScratchBytes, transientSp));
      execArgs[nArgs++] = {DNNL_ARG_SCRATCHPAD, artifact.convScratchMem.get()};
    }

    const dnnl_primitive_t prim = artifact.deconv ? artifact.deconvPrimitive.get() : artifact.convPrimitive.get();
    const dnnl_status_t convSt = dnnl_primitive_execute(prim, stream.get(), nArgs, execArgs);
    if (convSt != dnnl_success) throw dnnl::error(convSt, "could not execute convolution primitive");
    const auto tAfterConv = diagConv1d ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    if (artifact.needDstReorder) {
      dnnl_exec_arg_t dstArgs[3];
      int nDstArgs = 0;
      dstArgs[nDstArgs++] = {DNNL_ARG_FROM, artifact.dstScratchMem.get()};
      dstArgs[nDstArgs++] = {DNNL_ARG_TO, artifact.zUserMem.get()};
      if (artifact.dstReorderScratchBytes > 0) {
        artifact.dstReorderScratchMem.set_data_handle(
            scratch.scratchpad.acquire(artifact.dstReorderScratchBytes, transientSp));
        dstArgs[nDstArgs++] = {DNNL_ARG_SCRATCHPAD, artifact.dstReorderScratchMem.get()};
      }
      const dnnl_status_t dstSt = dnnl_primitive_execute(artifact.dstReorder.get(), stream.get(), nDstArgs, dstArgs);
      if (dstSt != dnnl_success) throw dnnl::error(dstSt, "could not reorder convolution dst");
    }
    stream.wait();
    if (diagConv1d) {
      const auto tEnd = std::chrono::steady_clock::now();
      const double buildUs = std::chrono::duration<double, std::micro>(tAfterBuild - tStart).count();
      const double srcUs = std::chrono::duration<double, std::micro>(tAfterSrc - tAfterBuild).count();
      const double wUs = std::chrono::duration<double, std::micro>(tAfterW - tAfterSrc).count();
      const double convUs = std::chrono::duration<double, std::micro>(tAfterConv - tAfterW).count();
      const double dstUs = std::chrono::duration<double, std::micro>(tEnd - tAfterConv).count();
      const double totalUs = std::chrono::duration<double, std::micro>(tEnd - tStart).count();
      DSP_DIAG(TIMING,
               "onednn_conv1d_detail kind=%s in=[%lld,%lld,%lld] out=[%lld,%lld,%lld] k=%lld s=%lld d=%lld p=%lld "
               "impl=%s needR=(%d,%d,%d) wConst=%d total_us=%.1f (build=%.1f srcR=%.1f wPack=%.1f conv=%.1f dstR=%.1f)",
               kind == ConvKind::DECONV ? "deconv" : (kind == ConvKind::DEPTHWISE ? "dw" : "plain"),
               static_cast<long long>(x->sizeAt(0)), static_cast<long long>(channelExtent(x, region.channelsFirst)),
               static_cast<long long>(region.spatialInput[0]), static_cast<long long>(z->sizeAt(0)),
               static_cast<long long>(channelExtent(z, region.channelsFirst)),
               static_cast<long long>(region.spatialOutput[0]), static_cast<long long>(region.kernel[0]),
               static_cast<long long>(region.strides[0]), static_cast<long long>(region.dilations[0]),
               static_cast<long long>(region.padsBegin[0]), artifact.implInfo.c_str(),
               artifact.needSrcReorder ? 1 : 0, artifact.needWeightsReorder ? 1 : 0, artifact.needDstReorder ? 1 : 0,
               (w->dataBuffer() != nullptr &&
                (w->dataBuffer()->isConstant ||
                 sd::graph::isSealedFrozenConstantBuffer(w->dataBuffer(), w->dataBuffer()->contentGeneration())))
                   ? 1
                   : 0,
               totalUs, buildUs, srcUs, wUs,
               convUs, dstUs);
    }
    return Status::OK;
  }

  Status runBackward(const ResolvedProgramCall& call, const WindowRegion& region, ConvKind kind, NDArray* x,
                     NDArray* w, NDArray* gradO, NDArray* gradI, NDArray* gradW, NDArray* gradB) {
    NDArray* xLike = x != nullptr ? x : gradI;
    auto engine = onednnUtils::getEngine(LaunchContext::defaultContext()->engine());
    BackwardArtifact& artifact = _backward.getOrBuild(
        call, [&]() { return buildBackward(x, xLike, w, gradO, gradI, gradW, gradB, region, kind); });

    dnnl::stream& stream = onednnUtils::threadStream();
    std::unordered_map<int, dnnl::memory> args;

    // A descriptor is read only from the primitive its flag built. A data-gradient-only call
    // (deconv2d_tf, conv2d_input_bp: gradI and no gradW) builds no weight-gradient primitive, and
    // an unbuilt primitive_desc is an empty dnnl handle whose accessors throw "object is not
    // initialized": reading all four unconditionally failed every such call.
    dnnl::memory::desc wWeightsDesc, gradODataDesc, xSrcDesc, gradOWeightsDesc;
    if (artifact.hasDataGrad) {
      wWeightsDesc = artifact.deconv ? artifact.deconvDataPd.weights_desc() : artifact.convDataPd.weights_desc();
      gradODataDesc = artifact.deconv ? artifact.deconvDataPd.diff_dst_desc() : artifact.convDataPd.diff_dst_desc();
    }
    if (artifact.hasWeightGrad) {
      xSrcDesc = artifact.deconv ? artifact.deconvWeightsPd.src_desc() : artifact.convWeightsPd.src_desc();
      gradOWeightsDesc =
          artifact.deconv ? artifact.deconvWeightsPd.diff_dst_desc() : artifact.convWeightsPd.diff_dst_desc();
    }

    if (artifact.hasWeightGrad)
      onednnUtils::loadDataToMklStream(*x, engine, stream, artifact.xUser, xSrcDesc, args[DNNL_ARG_SRC]);
    if (artifact.hasDataGrad)
      onednnUtils::loadDataToMklStream(*w, engine, stream, artifact.wUser, wWeightsDesc, args[DNNL_ARG_WEIGHTS]);

    // gradO may need a different reorder target per primitive (their
    // preferred internal formats can differ), exactly as conv2dBpMKLDNN's
    // dual gradO_mkl_memW/gradO_mkl_memD reorder.
    auto gradOUserMem = dnnl::memory(artifact.gradOUser, engine, const_cast<void*>(gradO->buffer()));
    dnnl::memory gradOForData, gradOForWeights;
    if (artifact.hasDataGrad) {
      const bool reorder = gradODataDesc != gradOUserMem.get_desc();
      gradOForData = reorder ? dnnl::memory(gradODataDesc, engine) : gradOUserMem;
      if (reorder)
        dnnl::reorder(gradOUserMem, gradOForData, kernelspec::oneDnnStrictAttr())
            .execute(stream, gradOUserMem, gradOForData);
    }
    if (artifact.hasWeightGrad) {
      const bool reorder = gradOWeightsDesc != gradOUserMem.get_desc();
      gradOForWeights = reorder ? dnnl::memory(gradOWeightsDesc, engine) : gradOUserMem;
      if (reorder)
        dnnl::reorder(gradOUserMem, gradOForWeights, kernelspec::oneDnnStrictAttr())
            .execute(stream, gradOUserMem, gradOForWeights);
    }

    if (artifact.hasDataGrad) {
      args[DNNL_ARG_DIFF_DST] = gradOForData;
      const dnnl::memory::desc gradIDesc =
          artifact.deconv ? artifact.deconvDataPd.diff_src_desc() : artifact.convDataPd.diff_src_desc();
      auto gradIUserMem =
          onednnUtils::loadDataToMklStream(*gradI, engine, stream, artifact.gradIUser, gradIDesc, args[DNNL_ARG_DIFF_SRC]);
      if (artifact.deconv)
        artifact.deconvDataPrimitive.execute(stream, args);
      else
        artifact.convDataPrimitive.execute(stream, args);
      if (gradIDesc != gradIUserMem.get_desc())
        dnnl::reorder(args[DNNL_ARG_DIFF_SRC], gradIUserMem, kernelspec::oneDnnStrictAttr())
            .execute(stream, args[DNNL_ARG_DIFF_SRC], gradIUserMem);
    }

    if (artifact.hasWeightGrad) {
      args[DNNL_ARG_DIFF_DST] = gradOForWeights;
      const dnnl::memory::desc gradWDesc =
          artifact.deconv ? artifact.deconvWeightsPd.diff_weights_desc() : artifact.convWeightsPd.diff_weights_desc();
      auto gradWUserMem = onednnUtils::loadDataToMklStream(*gradW, engine, stream, artifact.gradWUser, gradWDesc,
                                                           args[DNNL_ARG_DIFF_WEIGHTS]);
      if (gradB != nullptr) {
        const dnnl::memory::desc gradBDesc =
            artifact.deconv ? artifact.deconvWeightsPd.diff_bias_desc() : artifact.convWeightsPd.diff_bias_desc();
        args[DNNL_ARG_DIFF_BIAS] = dnnl::memory(gradBDesc, engine, gradB->buffer());
      }
      if (artifact.deconv)
        artifact.deconvWeightsPrimitive.execute(stream, args);
      else
        artifact.convWeightsPrimitive.execute(stream, args);
      if (gradWDesc != gradWUserMem.get_desc())
        dnnl::reorder(args[DNNL_ARG_DIFF_WEIGHTS], gradWUserMem, kernelspec::oneDnnStrictAttr())
            .execute(stream, args[DNNL_ARG_DIFF_WEIGHTS], gradWUserMem);
    }

    stream.wait();
    return Status::OK;
  }

  kernelspec::DelegationArtifactCache<ForwardArtifact> _forward{256};
  kernelspec::DelegationArtifactCache<BackwardArtifact> _backward{64};
};

kernelspec::VendorPrimitive& oneDnnConvolutionPrimitive() {
  static OneDnnConvolutionPrimitive primitive;
  return primitive;
}

//////////////////////////////////////////////////////////////////////////
void appendOneDnnConvolutionOps(std::vector<kernelspec::DelegatedOp>& ops) {
  using Expansion = kernelspec::ConvolutionExpansion;
  using Tuple = kernelspec::WindowRegionTuple;
  kernelspec::VendorPrimitive& primitive = oneDnnConvolutionPrimitive();
  // Every storage below accumulates in FLOAT32, which is native's im2col / col2im GEMM accumulator for float
  // storage (kernelspec::matmulGemmAccumulator, the conv region's `types` accumulator and compute_type) and
  // oneDNN's own for f32 / f16 / bf16 convolution.
  constexpr DataType kAccumulator = DataType::FLOAT32;

  // conv2d/conv2d_bp/conv3dnew/conv3dnew_bp's admitted set (FLOAT32/HALF/
  // BFLOAT16, input storage == weight storage == output storage). conv3dnew's
  // own hand PLATFORM_CHECK only asserted FLOAT32 (ONEDNNStream::isSupported),
  // but the SAME dnnl::convolution_forward/backward_* primitive genuinely
  // supports HALF/BFLOAT16 at spatial rank 3 identically to rank 2, so this is
  // a deliberate, dnnl-proven capability widening, not a relaxed check. HALF/
  // BFLOAT16 are claimed only where kernelspec::oneDnnIsaHalfTypes admits
  // them: the primitive's own capability() (above) declines a type
  // oneDnnIsaComputes does not compute, so registering it unconditionally
  // would claim a type the same check always declines on this host.
  // DATA_TYPE: ref_convolution / gemm_convolution_utils run has_data_type_support for forward,
  // backward-data and backward-weights alike.
  for (DataType type : kernelspec::oneDnnIsaHalfTypes({DataType::FLOAT32}, kernelspec::OneDnnTypeCheck::DATA_TYPE)) {
    ops.push_back(kernelspec::delegate(
        kernelspec::windowRegionMapping(
            kOneDnnConvolutionApi,
            Tuple{Expansion::CONV_IM2COL_GEMM, "Conv2DForwardBias", 3, 1, false, false, false, 0, 0, type, kAccumulator}),
        primitive));
    ops.push_back(kernelspec::delegate(
        kernelspec::windowRegionMapping(
            kOneDnnConvolutionApi,
            Tuple{Expansion::CONV_IM2COL_GEMM, "Conv2DForward", 2, 1, false, false, false, 0, 0, type, kAccumulator}),
        primitive));
    ops.push_back(kernelspec::delegate(
        kernelspec::windowRegionMapping(
            kOneDnnConvolutionApi,
            Tuple{Expansion::CONV_IM2COL_GEMM_BP, "Conv2DBackwardBias", 4, 3, false, false, true, 0, 0, type, kAccumulator}),
        primitive));
    ops.push_back(kernelspec::delegate(
        kernelspec::windowRegionMapping(
            kOneDnnConvolutionApi,
            Tuple{Expansion::CONV_IM2COL_GEMM_BP, "Conv2DBackward", 3, 2, false, false, true, 0, 0, type, kAccumulator}),
        primitive));
  }

  // deconv2d_tf's admitted set (FLOAT32/BFLOAT16 only, no HALF): native runs
  // it as conv2dBP's data gradient alone (no weight/bias gradient), input
  // 0 is the gradIShape vector (never touched; gradI's own already-resolved
  // shape supplies the geometry -- ConvolutionBindings::outputShape). BFLOAT16
  // is claimed only where kernelspec::oneDnnIsaHalfTypes admits it, same
  // reasoning as the loop above.
  //
  // The region states every operand's own storage (input_storage_<i>), and
  // windowRegionMapping constrains each to `type` unless the tuple says
  // otherwise. Operand 0 is an index vector, never `type`: left unstated, the
  // constraint asked for a floating shape vector and the entry resolved no
  // call (both rows it is written for stayed native). One entry per index
  // type a caller builds the vector in -- INT32 (TF's input_sizes, the rows'
  // own sample) and INT64 (what a shape op produces here).
  for (DataType type : kernelspec::oneDnnIsaHalfTypes({DataType::FLOAT32}, kernelspec::OneDnnTypeCheck::DATA_TYPE, {DataType::BFLOAT16})) {
    for (DataType shapeType : {DataType::INT32, DataType::INT64}) {
      Tuple dataBackward{Expansion::CONV_IM2COL_GEMM_BP, "Conv2DDataBackward", 3, 1, false, false, true, 0, 0, type,
                         kAccumulator};
      dataBackward.inputStorages = {shapeType};
      ops.push_back(
          kernelspec::delegate(kernelspec::windowRegionMapping(kOneDnnConvolutionApi, dataBackward), primitive));
    }
  }

  // depthwiseConv2d.cpp's uniform-dtype subset (FLOAT32-all, BFLOAT16-all).
  // depthwise_conv2d_bp has no quantized combination (FLOAT32/BFLOAT16 only),
  // but admits them per-operand-independently -- see the mixed-subset loop
  // below for why only the uniform BP rows are registered here. BFLOAT16 is
  // claimed only where kernelspec::oneDnnIsaHalfTypes admits it.
  for (DataType type : kernelspec::oneDnnIsaHalfTypes({DataType::FLOAT32}, kernelspec::OneDnnTypeCheck::DATA_TYPE, {DataType::BFLOAT16})) {
    ops.push_back(kernelspec::delegate(
        kernelspec::windowRegionMapping(
            kOneDnnConvolutionApi,
            Tuple{Expansion::DEPTHWISE_IM2COL_GEMM, "DepthwiseForwardBias", 3, 1, false, false, false, 0, 0, type,
                 kAccumulator}),
        primitive));
    ops.push_back(kernelspec::delegate(
        kernelspec::windowRegionMapping(
            kOneDnnConvolutionApi,
            Tuple{Expansion::DEPTHWISE_IM2COL_GEMM, "DepthwiseForward", 2, 1, false, false, false, 0, 0, type, kAccumulator}),
        primitive));
    ops.push_back(kernelspec::delegate(
        kernelspec::windowRegionMapping(
            kOneDnnConvolutionApi,
            Tuple{Expansion::DEPTHWISE_IM2COL_GEMM_BP, "DepthwiseBackwardBias", 4, 3, false, false, true, 0, 0, type,
                 kAccumulator}),
        primitive));
    ops.push_back(kernelspec::delegate(
        kernelspec::windowRegionMapping(
            kOneDnnConvolutionApi,
            Tuple{Expansion::DEPTHWISE_IM2COL_GEMM_BP, "DepthwiseBackward", 3, 2, false, false, true, 0, 0, type,
                 kAccumulator}),
        primitive));
  }

  // depthwise_conv2d_bp's dnnl-expressible mixed subset: oneDNN's bf16
  // training pattern -- forward-path tensors (x, weights, gradOutput) stay
  // BFLOAT16 while the gradient accumulators (gradInput, gradWeights[,
  // gradBias]) are promoted to FLOAT32, the same "bf16 forward tensors, f32
  // gradient accumulation" split dnnl::convolution_backward_data /
  // convolution_backward_weights both support for every bf16 training
  // recipe (oneDNN's bf16/Low-Precision data-type support: a backward
  // primitive's diff_src/diff_weights may be f32 while its shared
  // src/weights/diff_dst family stays bf16). This is the ONE cross-operand
  // mix a single dnnl primitive descriptor can express; depthwise_conv2d_bp's
  // hand PLATFORM_CHECK instead admits x/weights/gradO independently as F32
  // OR BF16 with no cross-operand equality enforced at all -- a
  // combinatorially wider matrix (8 input x 4 output combinations for this
  // 3-in/2-out shape) no single dnnl primitive descriptor can express as one
  // data-type pairing. capability() declines every other combination below
  // and depthwiseConv2d.cpp's bp CHECK stays, unmodified, for them. BFLOAT16
  // is claimed only where kernelspec::oneDnnIsaComputes admits it -- the same
  // predicate every other BFLOAT16 claim in this function reads.
  if (kernelspec::oneDnnIsaComputes(DataType::BFLOAT16, kernelspec::OneDnnTypeCheck::DATA_TYPE)) {
    Tuple depthwiseMixedBpBias{Expansion::DEPTHWISE_IM2COL_GEMM_BP, "DepthwiseBackwardBias", 4, 3, false, false,
                               true, 0, 0, DataType::FLOAT32, DataType::FLOAT32};
    depthwiseMixedBpBias.inputStorages = {DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16};
    depthwiseMixedBpBias.outputStorages = {DataType::FLOAT32, DataType::FLOAT32, DataType::FLOAT32};
    ops.push_back(kernelspec::delegate(kernelspec::windowRegionMapping(kOneDnnConvolutionApi, depthwiseMixedBpBias),
                                       primitive));

    Tuple depthwiseMixedBp{Expansion::DEPTHWISE_IM2COL_GEMM_BP, "DepthwiseBackward", 3, 2, false, false, true, 0, 0,
                           DataType::FLOAT32, DataType::FLOAT32};
    depthwiseMixedBp.inputStorages = {DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16};
    depthwiseMixedBp.outputStorages = {DataType::FLOAT32, DataType::FLOAT32};
    ops.push_back(
        kernelspec::delegate(kernelspec::windowRegionMapping(kOneDnnConvolutionApi, depthwiseMixedBp), primitive));
  }

  // deconv2d.cpp/deconv3d.cpp forward's uniform-FLOAT32 subset, PLUS a
  // dnnl-proven BFLOAT16 widening (deconv2dMKLDNN/deconv3dMKLDNN's dnnl calls
  // are type-generic; the hand PLATFORM_CHECK simply never asserted BFLOAT16
  // for the forward direction). BFLOAT16 is claimed only where
  // kernelspec::oneDnnIsaHalfTypes admits it.
  for (DataType type : kernelspec::oneDnnIsaHalfTypes({DataType::FLOAT32}, kernelspec::OneDnnTypeCheck::DATA_TYPE, {DataType::BFLOAT16})) {
    ops.push_back(kernelspec::delegate(
        kernelspec::windowRegionMapping(
            kOneDnnConvolutionApi,
            Tuple{Expansion::DECONV_GEMM_COL2IM, "DeconvForwardBias", 3, 1, false, false, false, 0, 0, type, kAccumulator}),
        primitive));
    ops.push_back(kernelspec::delegate(
        kernelspec::windowRegionMapping(
            kOneDnnConvolutionApi,
            Tuple{Expansion::DECONV_GEMM_COL2IM, "DeconvForward", 2, 1, false, false, false, 0, 0, type, kAccumulator}),
        primitive));
  }

  // The quantized contract (QuantizedConvolutionContract.h): UINT8 or INT8 data x INT8 weights, an int32
  // accumulator converted once to FLOAT32, then a FLOAT32 bias. It is oneDNN's own int8 convolution (s32
  // accumulation, f32 destination) for each forward 2D expansion the contract defines that this primitive
  // builds: plain, depthwise and deconvolution. `storage` is the output's FLOAT32 (and the bias default);
  // `inputType` / `weightType` state the data and weight roles of the "types" attribute and `inputStorages`
  // the storage of operand 0 (x) and operand 1 (weights). `compute` is the contract's accumulator, read
  // from the decode the region's describer reads: stated here as FLOAT32 it matched no quantized region,
  // so every quantized call ran the generic op.
  //
  // Registered only where oneDNN's byte product is exact (kernelspec::oneDnnInt8ProductExact: VNNI).
  // Without it the convolution saturates each pair of byte products at 16 bits (UINT8 data 255 x weight
  // 127 over two taps reads 32767, not 64770) and halves the weights of INT8 data (a weight of 1 or -1
  // becomes 0, leaving the bias alone); the generic op's int32 accumulation is the row there.
  struct QuantizedForward {
    Expansion expansion;
    const char* biasEntry;
    const char* entry;
  };
  const QuantizedForward quantizedForwards[] = {
      {Expansion::CONV_IM2COL_GEMM, "Conv2DForwardBias", "Conv2DForward"},
      {Expansion::DEPTHWISE_IM2COL_GEMM, "DepthwiseForwardBias", "DepthwiseForward"},
      {Expansion::DECONV_GEMM_COL2IM, "DeconvForwardBias", "DeconvForward"}};
  if (kernelspec::oneDnnInt8ProductExact()) {
    for (const QuantizedForward& forward : quantizedForwards) {
      for (DataType xType : {DataType::UINT8, DataType::INT8}) {
        const kernelspec::QuantizedConvolutionAccumulation quantized = kernelspec::describeQuantizedConvolution(
            forward.entry, forward.expansion, 1, 1, 1, xType, DataType::INT8, DataType::FLOAT32, DataType::UNKNOWN,
            DataType::FLOAT32);
        if (!quantized.quantized || !quantized.supported()) continue;
        for (const bool bias : {true, false}) {
          Tuple tuple{forward.expansion, bias ? forward.biasEntry : forward.entry, bias ? 3 : 2, 1, false, false,
                      false, 0, 0, quantized.outputType, quantized.accumulatorType};
          tuple.inputType = xType;
          tuple.weightType = DataType::INT8;
          tuple.inputStorages = {xType, DataType::INT8};
          ops.push_back(
              kernelspec::delegate(kernelspec::windowRegionMapping(kOneDnnConvolutionApi, tuple), primitive));
        }
      }
    }
  }

  // deconv2d_bp.cpp/deconv3d_bp.cpp's uniform-dtype subset only (no quantized
  // combination either): their hand PLATFORM_CHECKs admit EACH operand
  // (x/weights/gradO/gradI/gradW/gradB) independently FLOAT32 OR BFLOAT16
  // with no cross-operand equality enforced -- a mix this single
  // storage/compute dtype per tuple cannot express (the same reason
  // depthwise_conv2d_bp's uniform-only loop above gives). The hand files stay
  // for that mixed subset. BFLOAT16 is claimed only where
  // kernelspec::oneDnnIsaHalfTypes admits it.
  for (DataType type : kernelspec::oneDnnIsaHalfTypes({DataType::FLOAT32}, kernelspec::OneDnnTypeCheck::DATA_TYPE, {DataType::BFLOAT16})) {
    ops.push_back(kernelspec::delegate(
        kernelspec::windowRegionMapping(
            kOneDnnConvolutionApi,
            Tuple{Expansion::DECONV_GEMM_COL2IM_BP, "DeconvBackwardBias", 4, 3, false, false, true, 0, 0, type,
                 kAccumulator}),
        primitive));
    ops.push_back(kernelspec::delegate(
        kernelspec::windowRegionMapping(
            kOneDnnConvolutionApi,
            Tuple{Expansion::DECONV_GEMM_COL2IM_BP, "DeconvBackward", 3, 2, false, false, true, 0, 0, type, kAccumulator}),
        primitive));
  }

  // deconv2d_bp.cpp/deconv3d_bp.cpp's dnnl-expressible mixed subset: the SAME
  // bf16-forward/f32-accumulate split as depthwise_conv2d_bp's mixed rows
  // above (dnnl::deconvolution_backward_data/_weights share
  // convolution_backward_data/_weights' data-type rules). The hand files'
  // own per-operand-independent F32/BF16 admission is, again, wider than any
  // single dnnl primitive descriptor can express; capability() declines
  // every other combination and deconv2d.cpp/deconv3d.cpp's bp CHECKs stay,
  // unmodified, for them. BFLOAT16 is claimed only where
  // kernelspec::oneDnnIsaComputes admits it -- the same predicate every other
  // BFLOAT16 claim in this function reads.
  if (kernelspec::oneDnnIsaComputes(DataType::BFLOAT16, kernelspec::OneDnnTypeCheck::DATA_TYPE)) {
    Tuple deconvMixedBpBias{Expansion::DECONV_GEMM_COL2IM_BP, "DeconvBackwardBias", 4, 3, false, false, true, 0, 0,
                            DataType::FLOAT32, DataType::FLOAT32};
    deconvMixedBpBias.inputStorages = {DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16};
    deconvMixedBpBias.outputStorages = {DataType::FLOAT32, DataType::FLOAT32, DataType::FLOAT32};
    ops.push_back(
        kernelspec::delegate(kernelspec::windowRegionMapping(kOneDnnConvolutionApi, deconvMixedBpBias), primitive));

    Tuple deconvMixedBp{Expansion::DECONV_GEMM_COL2IM_BP, "DeconvBackward", 3, 2, false, false, true, 0, 0,
                        DataType::FLOAT32, DataType::FLOAT32};
    deconvMixedBp.inputStorages = {DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16};
    deconvMixedBp.outputStorages = {DataType::FLOAT32, DataType::FLOAT32};
    ops.push_back(kernelspec::delegate(kernelspec::windowRegionMapping(kOneDnnConvolutionApi, deconvMixedBp),
                                       primitive));
  }
}
#endif  // defined(HAVE_ONEDNN) && HAVE_ONEDNN

bool tryRunOneDnnFast1dConvWithPostAdd3ScaleF32(NDArray* x, NDArray* w, NDArray* bias, NDArray* residual,
                                               NDArray* residual2, NDArray* residual3, NDArray* z,
                                               LongType kW, LongType sW, LongType pW, LongType dW, bool channelsFirst,
                                               int weightLayout, bool applyLeakyRelu, float leakyReluAlpha,
                                               bool applyInputLeakyRelu, float inputLeakyAlpha,
                                               int postScaleMode, float postScaleVal) {
  if (kW == 1) {
    if (applyInputLeakyRelu) return false;
    if (tryRunOneDnnFast1dConvPointwiseF32Core(x, w, bias, residual, z, kW, sW, pW, dW, channelsFirst, weightLayout,
                                               applyLeakyRelu, leakyReluAlpha, postScaleMode, postScaleVal,
                                               residual2, residual3)) {
      return true;
    }
  }
#if SD_FAST_CONV1D_HAS_ST_SGEMM
  return tryRunOneDnnFast1dConvS1F32Core(x, w, bias, residual, z, kW, sW, pW, dW, channelsFirst, weightLayout,
                                         applyLeakyRelu, leakyReluAlpha, applyInputLeakyRelu, inputLeakyAlpha,
                                         postScaleMode, postScaleVal, residual2, residual3);
#else
  (void)x;
  (void)w;
  (void)bias;
  (void)residual;
  (void)residual2;
  (void)residual3;
  (void)z;
  (void)sW;
  (void)pW;
  (void)dW;
  (void)channelsFirst;
  (void)weightLayout;
  (void)applyLeakyRelu;
  (void)leakyReluAlpha;
  (void)applyInputLeakyRelu;
  (void)inputLeakyAlpha;
  (void)postScaleMode;
  (void)postScaleVal;
  return false;
#endif
}

bool tryRunOneDnnFast1dConvWithPostAdd2ScaleF32(NDArray* x, NDArray* w, NDArray* bias, NDArray* residual,
                                               NDArray* residual2, NDArray* z,
                                               LongType kW, LongType sW, LongType pW, LongType dW, bool channelsFirst,
                                               int weightLayout, bool applyLeakyRelu, float leakyReluAlpha,
                                               bool applyInputLeakyRelu, float inputLeakyAlpha,
                                               int postScaleMode, float postScaleVal) {
  return tryRunOneDnnFast1dConvWithPostAdd3ScaleF32(x, w, bias, residual, residual2, /*residual3=*/nullptr, z,
                                                    kW, sW, pW, dW, channelsFirst, weightLayout, applyLeakyRelu,
                                                    leakyReluAlpha, applyInputLeakyRelu, inputLeakyAlpha,
                                                    postScaleMode, postScaleVal);
}

bool tryRunOneDnnFast1dConvWithPostScaleF32(NDArray* x, NDArray* w, NDArray* bias, NDArray* residual, NDArray* z,
                                           LongType kW, LongType sW, LongType pW, LongType dW, bool channelsFirst,
                                           int weightLayout, bool applyLeakyRelu, float leakyReluAlpha,
                                           bool applyInputLeakyRelu, float inputLeakyAlpha,
                                           int postScaleMode, float postScaleVal) {
  return tryRunOneDnnFast1dConvWithPostAdd2ScaleF32(x, w, bias, residual, /*residual2=*/nullptr, z, kW, sW, pW, dW,
                                                    channelsFirst, weightLayout, applyLeakyRelu, leakyReluAlpha,
                                                    applyInputLeakyRelu, inputLeakyAlpha, postScaleMode, postScaleVal);
}

bool tryRunOneDnnFast1dConvWithEpilogueF32(NDArray* x, NDArray* w, NDArray* bias, NDArray* residual, NDArray* z,
                                           LongType kW, LongType sW, LongType pW, LongType dW, bool channelsFirst,
                                           int weightLayout, bool applyLeakyRelu, float leakyReluAlpha,
                                           bool applyInputLeakyRelu, float inputLeakyAlpha) {
  return tryRunOneDnnFast1dConvWithPostScaleF32(x, w, bias, residual, z, kW, sW, pW, dW, channelsFirst, weightLayout,
                                                applyLeakyRelu, leakyReluAlpha, applyInputLeakyRelu, inputLeakyAlpha,
                                                0, 1.0f);
}

bool tryRunOneDnnFast1dDeconvWithLeakyOutF32(NDArray* x, NDArray* w, NDArray* bias, NDArray* z,
                                             NDArray* leakyZ, float leakyAlpha,
                                             LongType kW, LongType sW, LongType pW, LongType dW,
                                             LongType iW, LongType oW, int weightLayout) {
  WindowRegion region{};
  region.spatial = 2;
  region.channelsFirst = true;
  region.weightLayout = weightLayout;
  region.spatialInput = {1, iW};
  region.spatialOutput = {1, oW};
  region.kernel = {1, kW};
  region.strides = {1, sW};
  region.padsBegin = {0, pW};
  region.padsEnd = {0, pW};
  region.dilations = {1, dW};
  return tryRunOneDnnFast1dDeconvF32(region, x, w, bias, z, leakyZ, leakyAlpha);
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
