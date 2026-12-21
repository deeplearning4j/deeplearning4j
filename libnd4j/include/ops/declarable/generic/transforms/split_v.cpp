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
//  @author raver119@gmail.com
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_split_v)

#include <helpers/StringMovement.h>
#include <helpers/shape.h>
#include <ops/declarable/headers/parity_ops.h>
#include <system/Environment.h>

#include <algorithm>
#include <cstring>
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif
#endif

namespace sd {
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
}  // namespace detail
#endif
namespace ops {
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
namespace {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static bool splitVHasAvx2_() {
  static const bool supported = __builtin_cpu_supports("avx2");
  return supported;
}

static __attribute__((target("avx2"))) void splitVTranspose2dSliceAvx2F32_(
    const float* tBase, float* zBase,
    sd::LongType rStart, sd::LongType rStop, sd::LongType cols, sd::LongType tColStride) {
  sd::LongType r = rStart;
  for (; r + 8 <= rStop; r += 8) {
    sd::LongType c = 0;
    for (; c + 8 <= cols; c += 8) {
      const float* tp = tBase + c * tColStride + r;
      __m256 r0 = _mm256_loadu_ps(tp + 0 * tColStride);
      __m256 r1 = _mm256_loadu_ps(tp + 1 * tColStride);
      __m256 r2 = _mm256_loadu_ps(tp + 2 * tColStride);
      __m256 r3 = _mm256_loadu_ps(tp + 3 * tColStride);
      __m256 r4 = _mm256_loadu_ps(tp + 4 * tColStride);
      __m256 r5 = _mm256_loadu_ps(tp + 5 * tColStride);
      __m256 r6 = _mm256_loadu_ps(tp + 6 * tColStride);
      __m256 r7 = _mm256_loadu_ps(tp + 7 * tColStride);
      __m256 t0 = _mm256_unpacklo_ps(r0, r1);
      __m256 t1 = _mm256_unpackhi_ps(r0, r1);
      __m256 t2 = _mm256_unpacklo_ps(r2, r3);
      __m256 t3 = _mm256_unpackhi_ps(r2, r3);
      __m256 t4 = _mm256_unpacklo_ps(r4, r5);
      __m256 t5 = _mm256_unpackhi_ps(r4, r5);
      __m256 t6 = _mm256_unpacklo_ps(r6, r7);
      __m256 t7 = _mm256_unpackhi_ps(r6, r7);
      __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
      __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
      __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
      __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
      __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
      __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
      __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
      __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
      float* zp = zBase + r * cols + c;
      _mm256_storeu_ps(zp + 0 * cols, _mm256_permute2f128_ps(s0, s4, 0x20));
      _mm256_storeu_ps(zp + 1 * cols, _mm256_permute2f128_ps(s1, s5, 0x20));
      _mm256_storeu_ps(zp + 2 * cols, _mm256_permute2f128_ps(s2, s6, 0x20));
      _mm256_storeu_ps(zp + 3 * cols, _mm256_permute2f128_ps(s3, s7, 0x20));
      _mm256_storeu_ps(zp + 4 * cols, _mm256_permute2f128_ps(s0, s4, 0x31));
      _mm256_storeu_ps(zp + 5 * cols, _mm256_permute2f128_ps(s1, s5, 0x31));
      _mm256_storeu_ps(zp + 6 * cols, _mm256_permute2f128_ps(s2, s6, 0x31));
      _mm256_storeu_ps(zp + 7 * cols, _mm256_permute2f128_ps(s3, s7, 0x31));
    }
    for (; c < cols; ++c) {
      const float* tp = tBase + c * tColStride + r;
      for (sd::LongType k = 0; k < 8; ++k) zBase[(r + k) * cols + c] = tp[k];
    }
  }
  for (; r < rStop; ++r) {
    float* zp = zBase + r * cols;
    for (sd::LongType c = 0; c < cols; ++c) zp[c] = tBase[c * tColStride + r];
  }
}
#elif defined(__aarch64__)
static void splitVTranspose2dSliceNeonF32_(
    const float* tBase, float* zBase,
    sd::LongType rStart, sd::LongType rStop, sd::LongType cols, sd::LongType tColStride) {
  sd::LongType r = rStart;
  for (; r + 4 <= rStop; r += 4) {
    sd::LongType c = 0;
    for (; c + 4 <= cols; c += 4) {
      const float* tp = tBase + c * tColStride + r;
      float32x4_t r0 = vld1q_f32(tp + 0 * tColStride);
      float32x4_t r1 = vld1q_f32(tp + 1 * tColStride);
      float32x4_t r2 = vld1q_f32(tp + 2 * tColStride);
      float32x4_t r3 = vld1q_f32(tp + 3 * tColStride);
      float32x4x2_t a01 = vtrnq_f32(r0, r1);
      float32x4x2_t a23 = vtrnq_f32(r2, r3);
      float* zp = zBase + r * cols + c;
      vst1q_f32(zp + 0 * cols, vcombine_f32(vget_low_f32(a01.val[0]), vget_low_f32(a23.val[0])));
      vst1q_f32(zp + 1 * cols, vcombine_f32(vget_low_f32(a01.val[1]), vget_low_f32(a23.val[1])));
      vst1q_f32(zp + 2 * cols, vcombine_f32(vget_high_f32(a01.val[0]), vget_high_f32(a23.val[0])));
      vst1q_f32(zp + 3 * cols, vcombine_f32(vget_high_f32(a01.val[1]), vget_high_f32(a23.val[1])));
    }
    for (; c < cols; ++c) {
      const float* tp = tBase + c * tColStride + r;
      for (sd::LongType k = 0; k < 4; ++k) zBase[(r + k) * cols + c] = tp[k];
    }
  }
  for (; r < rStop; ++r) {
    float* zp = zBase + r * cols;
    for (sd::LongType c = 0; c < cols; ++c) zp[c] = tBase[c * tColStride + r];
  }
}
#endif
}  // namespace
#endif
CUSTOM_OP_IMPL(split_v, 2, -1, false, 0, -2) {
  auto input = INPUT_VARIABLE(0);
  auto sizes = INPUT_VARIABLE(1);

  int axis = 0;

  if (block.getIArguments()->size() > 0) {
    axis = INT_ARG(0);
  } else if (block.width() > 2) {
    auto _a = INPUT_VARIABLE(2);
    axis = _a->e<int>(0);
  }

  if (axis < 0) axis += input->rankOf();

  // Handle empty input arrays — outputs are already empty from shape function
  if (input->isEmpty()) {
    return sd::Status::OK;
  }

  // Shape-fn UB audit: this op has no "-1 means infer the remainder" sentinel --
  // every size is taken at face value and chunk indices are advanced by it unconditionally. A
  // sizes vector that does not sum to the full axis extent used to walk `pos`/`indices` past the
  // input's own axis bound with no check, producing an out-of-range sub-array view. Required the
  // real contract explicitly instead of trusting caller-supplied sizes.
  {
    sd::LongType sizesSum = 0;
    for (sd::LongType e = 0; e < sizes->lengthOf(); e++) sizesSum += sizes->e<sd::LongType>(e);
    REQUIRE_TRUE(sizesSum == input->sizeAt(axis), 0,
                 "SplitV: sizes must sum to the full extent of axis %i (%i), but got sum %i instead",
                 axis, input->sizeAt(axis), sizesSum);
  }

  if (input->isS() || OUTPUT_VARIABLE(0)->isS()) {
    // Strings move element by element (helpers/StringMovement.h): part e's element at coordinates c is the input's at
    // c shifted along the axis by the sizes before e.
    const int rank = input->rankOf();
    const sd::LongType* inShape = shape::shapeOf(input->shapeInfo());
    std::vector<sd::LongType> extents(inShape, inShape + rank);
    NDArray::preparePrimaryUse({}, {sizes});
    std::vector<sd::LongType> partSizes(static_cast<size_t>(sizes->lengthOf()));
    for (sd::LongType e = 0; e < sizes->lengthOf(); e++) partSizes[static_cast<size_t>(e)] = sizes->e<sd::LongType>(e);
    NDArray::registerPrimaryUse({}, {sizes});
    sd::LongType start = 0;
    sd::LongType coords[SD_MAX_RANK];
    for (sd::LongType e = 0; e < static_cast<sd::LongType>(partSizes.size()); e++) {
      extents[axis] = partSizes[static_cast<size_t>(e)];
      auto output = OUTPUT_VARIABLE(e);
      sd::LongType count = 1;
      for (int d = 0; d < rank; ++d) count *= extents[d];
      REQUIRE_TRUE(output->lengthOf() == count, 0, "SplitV: part %lld holds %lld strings, but its output %lld",
                   static_cast<long long>(e), static_cast<long long>(count), static_cast<long long>(output->lengthOf()));
      if (count > 0) {
        std::vector<sd::LongType> map(static_cast<size_t>(count));
        for (sd::LongType o = 0; o < count; ++o) {
          strings::cCoordsOf(o, rank, extents.data(), coords);
          coords[axis] += start;
          map[static_cast<size_t>(o)] = strings::cIndexOf(rank, inShape, coords);
        }
        strings::writeMapped("split_v (strings)", *input, *output, map);
      }
      start += partSizes[static_cast<size_t>(e)];
    }
    return sd::Status::OK;
  }

  const sd::LongType numChunks = sizes->lengthOf();
  std::vector<sd::LongType> chunkSizes(static_cast<size_t>(numChunks));
  for (sd::LongType e = 0; e < numChunks; e++) chunkSizes[static_cast<size_t>(e)] = sizes->e<sd::LongType>(e);

#if !defined(SD_CUDA) && !defined(SD_VULKAN)
  // Fast path: dense C-order raw-byte split directly into dense C-order outputs.
  // Eliminates per-chunk sub-array heap allocation, shapeInfo construction, and generic assign.
  const bool inDenseC = shape::strideDescendingCAscendingF(input->shapeInfo()) &&
                        (input->rankOf() <= 1 || input->ordering() == 'c');
  if (inDenseC && input->buffer() != nullptr && numChunks > 0) {
    bool allOutputsFast = true;
    std::vector<NDArray*> inList = {input};
    std::vector<NDArray*> outList;
    outList.reserve(static_cast<size_t>(numChunks));
    for (sd::LongType e = 0; e < numChunks; ++e) {
      auto output = OUTPUT_VARIABLE(e);
      REQUIRE_TRUE(output->dataType() == input->dataType(), 0,
                   "SplitV: all outputs must have same data type as input");
      if (chunkSizes[static_cast<size_t>(e)] == 0 || output->isEmpty() || output->lengthOf() == 0) continue;
      const bool outDenseC = shape::strideDescendingCAscendingF(output->shapeInfo()) &&
                             (output->rankOf() <= 1 || output->ordering() == 'c');
      if (!outDenseC || output->buffer() == nullptr || output->dataBuffer() == input->dataBuffer()) {
        allOutputsFast = false;
        break;
      }
      outList.push_back(output);
    }
    if (allOutputsFast) {
      if (outList.empty()) return sd::Status::OK;
      sd::LongType outer = 1;
      for (int d = 0; d < axis; ++d) outer *= input->sizeAt(d);
      const sd::LongType axisLen = input->sizeAt(axis);
      sd::LongType inner = 1;
      for (int d = axis + 1; d < input->rankOf(); ++d) inner *= input->sizeAt(d);
      const size_t elemBytes = input->sizeOfT();
      const size_t innerBytes = static_cast<size_t>(inner) * elemBytes;
      const size_t inOuterBytes = static_cast<size_t>(axisLen) * innerBytes;

      NDArray::preparePrimaryUse(outList, inList);
      const auto* inBase = static_cast<const uint8_t*>(input->bufferWithOffset(0));
      if (outer == 1) {
        sd::LongType pos = 0;
        for (sd::LongType e = 0; e < numChunks; ++e) {
          const sd::LongType c_size = chunkSizes[static_cast<size_t>(e)];
          if (c_size > 0) {
            auto output = OUTPUT_VARIABLE(e);
            auto* outBase = static_cast<uint8_t*>(output->bufferWithOffset(0));
            std::memcpy(outBase, inBase + static_cast<size_t>(pos) * innerBytes,
                        static_cast<size_t>(c_size) * innerBytes);
          }
          pos += c_size;
        }
      } else {
        sd::LongType pos = 0;
        for (sd::LongType e = 0; e < numChunks; ++e) {
          const sd::LongType c_size = chunkSizes[static_cast<size_t>(e)];
          if (c_size > 0) {
            auto output = OUTPUT_VARIABLE(e);
            auto* outBase = static_cast<uint8_t*>(output->bufferWithOffset(0));
            const size_t chunkBytes = static_cast<size_t>(c_size) * innerBytes;
            const size_t posBytes = static_cast<size_t>(pos) * innerBytes;
            for (sd::LongType o = 0; o < outer; ++o) {
              std::memcpy(outBase + static_cast<size_t>(o) * chunkBytes,
                          inBase + static_cast<size_t>(o) * inOuterBytes + posBytes, chunkBytes);
            }
          }
          pos += c_size;
        }
      }
      NDArray::registerPrimaryUse(outList, inList);
      return sd::Status::OK;
    }
  }

#if ((defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))) || defined(__aarch64__)
  // Fast AVX2 8x8 / NEON 4x4 register-tiled transpose-split when input is a 2D-inner transposed FP32
  // view [..., rows, cols] with strides (..., 1, tColStride) split along axis == rank - 2 into dense C
  // outputs (e.g. Piper enc_p slot=3988 & dp.flows slot=1267 permute(0,2,1) -> split_v along channels).
  if (!inDenseC && input->dataType() == DataType::FLOAT32 && !input->hasPaddedBuffer() &&
      input->buffer() != nullptr && numChunks > 0 && input->rankOf() >= 2 && axis == input->rankOf() - 2) {
    const int rank = input->rankOf();
    const sd::LongType* inStride = input->stridesOf();
    const sd::LongType rowsTotal = input->sizeAt(rank - 2);
    const sd::LongType cols = input->sizeAt(rank - 1);
    const sd::LongType tColStride = inStride[rank - 1];
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    const bool simdOk = splitVHasAvx2_();
#else
    const bool simdOk = true;
#endif
    if (simdOk && rowsTotal >= 8 && cols >= 8 && inStride[rank - 2] == 1 && tColStride >= rowsTotal) {
      bool allOutDense = true;
      std::vector<NDArray*> inList = {input};
      std::vector<NDArray*> outList;
      outList.reserve(static_cast<size_t>(numChunks));
      for (sd::LongType e = 0; e < numChunks; ++e) {
        auto output = OUTPUT_VARIABLE(e);
        REQUIRE_TRUE(output->dataType() == input->dataType(), 0,
                     "SplitV: all outputs must have same data type as input");
        if (chunkSizes[static_cast<size_t>(e)] == 0 || output->isEmpty() || output->lengthOf() == 0) continue;
        const bool outDenseC = shape::strideDescendingCAscendingF(output->shapeInfo()) &&
                               (output->rankOf() <= 1 || output->ordering() == 'c');
        if (!outDenseC || output->buffer() == nullptr || output->dataBuffer() == input->dataBuffer()) {
          allOutDense = false;
          break;
        }
        outList.push_back(output);
      }
      if (allOutDense) {
        if (outList.empty()) return sd::Status::OK;
        sd::LongType outer = 1;
        for (int d = 0; d < rank - 2; ++d) outer *= input->sizeAt(d);
        NDArray::preparePrimaryUse(outList, inList);
        const auto* inBase = static_cast<const float*>(input->bufferWithOffset(0));
        auto runTransposeSlice = [&](const float* tS, float* zS, sd::LongType r0, sd::LongType r1) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
          splitVTranspose2dSliceAvx2F32_(tS, zS, r0, r1, cols, tColStride);
#else
          splitVTranspose2dSliceNeonF32_(tS, zS, r0, r1, cols, tColStride);
#endif
        };
        if (outer == 1) {
          sd::LongType pos = 0;
          for (sd::LongType e = 0; e < numChunks; ++e) {
            const sd::LongType cSize = chunkSizes[static_cast<size_t>(e)];
            if (cSize > 0) {
              auto output = OUTPUT_VARIABLE(e);
              auto* outBase = static_cast<float*>(output->bufferWithOffset(0));
              const float* chunkIn = inBase + pos;
              const sd::LongType chunkElems = cSize * cols;
              const sd::LongType rowBlocks = (cSize + 7) / 8;
              const int maxEnv = std::max(1, sd::Environment::getInstance().maxMasterThreads());
              const int maxW = std::min(maxEnv, sd::detail::cpuWideSpinPoolMaxThreads());
              const int nW = (chunkElems >= 16384 && rowBlocks >= 2)
                                 ? static_cast<int>(std::min<sd::LongType>({rowBlocks, static_cast<sd::LongType>(maxW),
                                                                            std::max<sd::LongType>(1, chunkElems / 8192)}))
                                 : 1;
              bool ranSpin = false;
              if (nW >= 2) {
                struct SplitTransCtx {
                  decltype(&runTransposeSlice) fn;
                  const float* tS;
                  float* zS;
                  sd::LongType cSize;
                  int workers;
                } sctx{&runTransposeSlice, chunkIn, outBase, cSize, nW};
                auto taskFn = +[](int tid, void* raw) {
                  auto* c = static_cast<SplitTransCtx*>(raw);
                  const sd::LongType blk = (c->cSize + 7) / 8;
                  const sd::LongType b0 = (static_cast<sd::LongType>(tid) * blk) / c->workers;
                  const sd::LongType b1 = (static_cast<sd::LongType>(tid + 1) * blk) / c->workers;
                  const sd::LongType r0 = std::min<sd::LongType>(c->cSize, b0 * 8);
                  const sd::LongType r1 = std::min<sd::LongType>(c->cSize, b1 * 8);
                  if (r0 < r1) (*c->fn)(c->tS, c->zS, r0, r1);
                };
                ranSpin = (nW <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                              ? sd::detail::tryRunCpuDecodeSpinTasks(nW, taskFn, &sctx)
                              : (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                                 sd::detail::tryRunCpuWideSpinTasks(nW, taskFn, &sctx));
              }
              if (!ranSpin) runTransposeSlice(chunkIn, outBase, 0, cSize);
            }
            pos += cSize;
          }
        } else {
          const int batchRank = rank - 2;
          const sd::LongType* inDims = shape::shapeOf(input->shapeInfo());
          sd::LongType coords[SD_MAX_RANK];
          sd::LongType pos = 0;
          for (sd::LongType e = 0; e < numChunks; ++e) {
            const sd::LongType cSize = chunkSizes[static_cast<size_t>(e)];
            if (cSize > 0) {
              auto output = OUTPUT_VARIABLE(e);
              auto* outBase = static_cast<float*>(output->bufferWithOffset(0));
              const sd::LongType outSliceElems = cSize * cols;
              for (sd::LongType o = 0; o < outer; ++o) {
                INDEX2COORDS(o, batchRank, inDims, coords);
                sd::LongType inOff = pos;
                for (int d = 0; d < batchRank; ++d) inOff += coords[d] * inStride[d];
                runTransposeSlice(inBase + inOff, outBase + o * outSliceElems, 0, cSize);
              }
            }
            pos += cSize;
          }
        }
        NDArray::registerPrimaryUse(outList, inList);
        return sd::Status::OK;
      }
    }
  }
#endif

  // Fast row-memcpy split for non-dense views whose trailing dims after `axis` are contiguous C-order
  // (including negative-stride channel flips like Piper slot=3987 strided_slice(-1) -> slot=3988 split_v).
  if (!inDenseC && input->buffer() != nullptr && !input->hasPaddedBuffer() &&
      !input->isS() && numChunks > 0 && axis >= 0 && axis < input->rankOf()) {
    const int rank = input->rankOf();
    const sd::LongType* inDims = shape::shapeOf(input->shapeInfo());
    const sd::LongType* inStride = input->stridesOf();
    sd::LongType inner = 1;
    bool innerContig = true;
    for (int d = rank - 1; d > axis; --d) {
      if (inDims[d] > 1 && inStride[d] != inner) {
        innerContig = false;
        break;
      }
      inner *= inDims[d];
    }
    if (innerContig && inner > 0) {
      bool allOutDense = true;
      std::vector<NDArray*> inList = {input};
      std::vector<NDArray*> outList;
      outList.reserve(static_cast<size_t>(numChunks));
      for (sd::LongType e = 0; e < numChunks; ++e) {
        auto output = OUTPUT_VARIABLE(e);
        REQUIRE_TRUE(output->dataType() == input->dataType(), 0,
                     "SplitV: all outputs must have same data type as input");
        if (chunkSizes[static_cast<size_t>(e)] == 0 || output->isEmpty() || output->lengthOf() == 0) continue;
        const bool outDenseC = shape::strideDescendingCAscendingF(output->shapeInfo()) &&
                               (output->rankOf() <= 1 || output->ordering() == 'c');
        if (!outDenseC || output->buffer() == nullptr || output->dataBuffer() == input->dataBuffer()) {
          allOutDense = false;
          break;
        }
        outList.push_back(output);
      }
      if (allOutDense) {
        if (outList.empty()) return sd::Status::OK;
        sd::LongType outer = 1;
        for (int d = 0; d < axis; ++d) outer *= inDims[d];
        const size_t elemBytes = input->sizeOfT();
        const size_t innerBytes = static_cast<size_t>(inner) * elemBytes;
        const std::ptrdiff_t axisStepBytes =
            static_cast<std::ptrdiff_t>(inStride[axis]) * static_cast<std::ptrdiff_t>(elemBytes);
        NDArray::preparePrimaryUse(outList, inList);
        const auto* inBase = static_cast<const uint8_t*>(input->bufferWithOffset(0));
        if (outer == 1) {
          sd::LongType pos = 0;
          for (sd::LongType e = 0; e < numChunks; ++e) {
            const sd::LongType cSize = chunkSizes[static_cast<size_t>(e)];
            if (cSize > 0) {
              auto output = OUTPUT_VARIABLE(e);
              auto* outBase = static_cast<uint8_t*>(output->bufferWithOffset(0));
              const size_t totalBytes = static_cast<size_t>(cSize) * innerBytes;
              const int maxEnv = std::max(1, sd::Environment::getInstance().maxMasterThreads());
              const int maxW = std::min(maxEnv, sd::detail::cpuWideSpinPoolMaxThreads());
              const int nW = (totalBytes >= 65536 && cSize >= 16)
                                 ? static_cast<int>(std::min<sd::LongType>(
                                       {cSize / 8, static_cast<sd::LongType>(maxW),
                                        static_cast<sd::LongType>(totalBytes / 32768)}))
                                 : 1;
              bool ranSpin = false;
              if (nW >= 2) {
                struct SplitRowCtx {
                  const uint8_t* inBase;
                  uint8_t* outBase;
                  sd::LongType pos;
                  sd::LongType cSize;
                  size_t innerBytes;
                  std::ptrdiff_t axisStepBytes;
                  int workers;
                } rctx{inBase, outBase, pos, cSize, innerBytes, axisStepBytes, nW};
                auto taskFn = +[](int tid, void* raw) {
                  const auto* c = static_cast<const SplitRowCtx*>(raw);
                  const sd::LongType r0 = (static_cast<sd::LongType>(tid) * c->cSize) / c->workers;
                  const sd::LongType r1 = (static_cast<sd::LongType>(tid + 1) * c->cSize) / c->workers;
                  for (sd::LongType r = r0; r < r1; ++r) {
                    std::memcpy(c->outBase + static_cast<size_t>(r) * c->innerBytes,
                                c->inBase + static_cast<std::ptrdiff_t>(c->pos + r) * c->axisStepBytes,
                                c->innerBytes);
                  }
                };
                ranSpin = (nW <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                              ? sd::detail::tryRunCpuDecodeSpinTasks(nW, taskFn, &rctx)
                              : (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                                 sd::detail::tryRunCpuWideSpinTasks(nW, taskFn, &rctx));
              }
              if (!ranSpin) {
                for (sd::LongType r = 0; r < cSize; ++r) {
                  std::memcpy(outBase + static_cast<size_t>(r) * innerBytes,
                              inBase + static_cast<std::ptrdiff_t>(pos + r) * axisStepBytes, innerBytes);
                }
              }
            }
            pos += cSize;
          }
        } else {
          sd::LongType coords[SD_MAX_RANK];
          sd::LongType pos = 0;
          for (sd::LongType e = 0; e < numChunks; ++e) {
            const sd::LongType cSize = chunkSizes[static_cast<size_t>(e)];
            if (cSize > 0) {
              auto output = OUTPUT_VARIABLE(e);
              auto* outBase = static_cast<uint8_t*>(output->bufferWithOffset(0));
              const size_t chunkSliceBytes = static_cast<size_t>(cSize) * innerBytes;
              for (sd::LongType o = 0; o < outer; ++o) {
                INDEX2COORDS(o, axis, inDims, coords);
                std::ptrdiff_t outerOffElems = 0;
                for (int d = 0; d < axis; ++d) outerOffElems += static_cast<std::ptrdiff_t>(coords[d] * inStride[d]);
                const uint8_t* inSlice = inBase + outerOffElems * static_cast<std::ptrdiff_t>(elemBytes);
                uint8_t* outSlice = outBase + static_cast<size_t>(o) * chunkSliceBytes;
                for (sd::LongType r = 0; r < cSize; ++r) {
                  std::memcpy(outSlice + static_cast<size_t>(r) * innerBytes,
                              inSlice + static_cast<std::ptrdiff_t>(pos + r) * axisStepBytes, innerBytes);
                }
              }
            }
            pos += cSize;
          }
        }
        NDArray::registerPrimaryUse(outList, inList);
        return sd::Status::OK;
      }
    }
  }
#endif

  std::vector<sd::LongType> axisVec = {axis};

  sd::LongType pos = 0;
  std::vector<sd::LongType> indices(2 * input->rankOf());

  for (sd::LongType e = 0; e < numChunks; e++) {
    sd::LongType c_size = chunkSizes[static_cast<size_t>(e)];

    for (int d = 0; d < input->rankOf(); d++) {
      if (d == axis)
        indices[2 * d + 1] = (indices[2 * d] = pos) + c_size;
      else
        indices[2 * d] = indices[2 * d + 1] = 0;
    }

    auto output = OUTPUT_VARIABLE(e);
    REQUIRE_TRUE(output->dataType() == input->dataType(), 0, "SplitV: all outputs must have same data type as input");

    auto sub = (*input)(indices);

    output->assign(sub);

    delete sub;
    pos += c_size;
  }

  return sd::Status::OK;
}

DECLARE_TYPES(split_v) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  getOpDescriptor()
      // Each chunk is a same-type assign, so BOOL splits like any other storage type
      ->setAllowedInputTypes(0, {ALL_INTS, ALL_FLOATS, BOOL, ALL_STRINGS})
      ->setAllowedInputTypes(1, {ALL_INTS})
      ->setAllowedInputTypes(2, {ALL_INTS})
      ->setAllowedOutputTypes({ALL_INTS, ALL_FLOATS, BOOL, ALL_STRINGS});
  getOpDescriptor()
      ->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_SPLIT_V |
                  OP_TRAIT_VALUE_DEPENDENT_SHAPE)
      // Sizes are always tensor-valued. An axis iArg replaces input 2 ONLY,
      // never the sizes at input 1 (both the body and shape function do this).
      ->setShapeValueInputs({1})
      ->addShapeValueInputs({2}, 3, 1)
      ->setNumberOfStructuralIArgs(1);
}

DECLARE_SHAPE_FN(split_v) {
  auto input = inputShape->at(0);
  // auto sizes = inputShape->at(1);

  auto shapeList = SHAPELIST();
  int rank = shape::rank(input);

  // 0 is just default axis
  int axis = 0;

  if (block.getIArguments()->size() > 0)
    axis = INT_ARG(0);
  else if (block.width() > 2) {
    auto _a = INPUT_VARIABLE(2);
    axis = _a->e<int>(0);
  }

  if (axis < 0) axis += shape::rank(input);

  // this op assumes we have sizes defined
  auto sizes = INPUT_VARIABLE(1);

  auto length = shape::length(inputShape->at(1));

  // Shape-fn UB audit: same sizesSum contract as the op body above, checked here too
  // so a bad sizes vector fails at shape-inference time with a clear message instead of
  // producing shapes the op body will then walk out of bounds on.
  {
    sd::LongType sizesSum = 0;
    for (sd::LongType e = 0; e < length; e++) sizesSum += sizes->e<sd::LongType>(e);
    REQUIRE_TRUE(sizesSum == shape::sizeAt(input, axis), 0,
                 "SplitV: sizes must sum to the full extent of axis %i (%i), but got sum %i instead",
                 axis, shape::sizeAt(input, axis), sizesSum);
  }

  for (sd::LongType e = 0; e < length; e++) {
    sd::LongType c_size = sizes->e<sd::LongType>(e);

    std::vector<sd::LongType> shape(rank);

    for (sd::LongType d = 0; d < rank; d++) {
      if (d != axis)
        shape[d] = shape::sizeAt(input, d);
      else
        shape[d] = c_size;
    }

    auto newShape =
        ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(input), shape::order(input), shape);
    shapeList->push_back(newShape);
  }

  return shapeList;
}
}  // namespace ops
}  // namespace sd

#endif
