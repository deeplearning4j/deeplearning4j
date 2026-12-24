//
// Shared body of the reshape-family ops (reshape_no_copy, reshapeas).
//

#include <helpers/reshapeCopy.h>
#include <helpers/StringStorage.h>
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <system/Environment.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#if !defined(SD_CUDA) && !defined(SD_VULKAN)
namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
}  // namespace sd
#endif

namespace sd {
namespace ops {
namespace helpers {

namespace {
// True when `a` and `b` resolve to the same host or device allocation, whether they share one
// DataBuffer handle or two handles over the same memory (a view rebuild does the latter).
bool sharesStorage(NDArray* a, NDArray* b) {
  if (a == b) return true;
  DataBuffer* first = a->dataBuffer();
  DataBuffer* second = b->dataBuffer();
  if (first == second) return true;
  if (first == nullptr || second == nullptr) return false;
  void* firstPrimary = first->primary();
  void* secondPrimary = second->primary();
  if (firstPrimary != nullptr && firstPrimary == secondPrimary) return true;
  void* firstSpecial = first->special();
  void* secondSpecial = second->special();
  return firstSpecial != nullptr && firstSpecial == secondSpecial;
}

// Output C-order element o takes the input element at o's position in the F-order traversal: o's coordinates in the
// output shape give its F-linear index, and that index's coordinates in the input shape give the input element, whose
// C-order index is its storage slot (ADR 0198). The strings are written straight into the output's storage: a string
// permute is a copy, never a view, so the reversed-axes assign below would write a temporary and leave the output
// untouched.
void writeStringsInFOrder(NDArray* input, NDArray* output) {
  const char* op = "reshape (strings, 'f' order)";
  if (!input->isS() || !output->isS())
    THROW_EXCEPTION("reshape (strings, 'f' order): strings and numbers do not convert into each other");
  const int inRank = input->rankOf();
  const int outRank = output->rankOf();
  const LongType* inShape = input->shapeOf();
  const LongType* outShape = output->shapeOf();
  const LongType count = output->lengthOf();
  std::vector<LongType> outFWeight(outRank > 0 ? outRank : 1, 1);
  for (int d = 1; d < outRank; ++d) outFWeight[d] = outFWeight[d - 1] * outShape[d - 1];
  std::vector<LongType> inCWeight(inRank > 0 ? inRank : 1, 1);
  for (int d = inRank - 2; d >= 0; --d) inCWeight[d] = inCWeight[d + 1] * inShape[d + 1];
  std::vector<LongType> sourceSlot(static_cast<size_t>(count));
  for (LongType o = 0; o < count; ++o) {
    LongType rest = o;
    LongType position = 0;
    for (int d = outRank - 1; d >= 0; --d) {
      position += (rest % outShape[d]) * outFWeight[d];
      rest /= outShape[d];
    }
    LongType slot = 0;
    for (int d = 0; d < inRank; ++d) {
      slot += (position % inShape[d]) * inCWeight[d];
      position /= inShape[d];
    }
    sourceSlot[static_cast<size_t>(o)] = slot;
  }
  NDArray::preparePrimaryUse({output}, {input});
  strings::TranscodedStrings transcoded;
  const strings::StoredStrings stored = strings::stringsFor(op, *input, *output, transcoded);
  strings::writeStrings(op, *output, count, [&](LongType o) {
    const LongType slot = sourceSlot[static_cast<size_t>(o)];
    return std::make_pair(stored.at(slot), stored.bytes(slot));
  });
  NDArray::registerPrimaryUse({output}, {input});
}
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static __attribute__((target("avx2"))) void transpose2dStrip4B_Avx2_(
    const float* srcBase, float* dstBase, LongType rows, LongType cols, LongType colStride,
    LongType rStart, LongType rStop) {
  LongType r = rStart;
  for (; r + 8 <= rStop; r += 8) {
    LongType c = 0;
    for (; c + 8 <= cols; c += 8) {
      const float* s = srcBase + r + c * colStride;
      const __m256 r0 = _mm256_loadu_ps(s + 0 * colStride);
      const __m256 r1 = _mm256_loadu_ps(s + 1 * colStride);
      const __m256 r2 = _mm256_loadu_ps(s + 2 * colStride);
      const __m256 r3 = _mm256_loadu_ps(s + 3 * colStride);
      const __m256 r4 = _mm256_loadu_ps(s + 4 * colStride);
      const __m256 r5 = _mm256_loadu_ps(s + 5 * colStride);
      const __m256 r6 = _mm256_loadu_ps(s + 6 * colStride);
      const __m256 r7 = _mm256_loadu_ps(s + 7 * colStride);
      const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
      const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
      const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
      const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
      const __m256 t4 = _mm256_unpacklo_ps(r4, r5);
      const __m256 t5 = _mm256_unpackhi_ps(r4, r5);
      const __m256 t6 = _mm256_unpacklo_ps(r6, r7);
      const __m256 t7 = _mm256_unpackhi_ps(r6, r7);
      const __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
      const __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
      const __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
      float* d = dstBase + r * cols + c;
      _mm256_storeu_ps(d + 0 * cols, _mm256_permute2f128_ps(s0, s4, 0x20));
      _mm256_storeu_ps(d + 1 * cols, _mm256_permute2f128_ps(s1, s5, 0x20));
      _mm256_storeu_ps(d + 2 * cols, _mm256_permute2f128_ps(s2, s6, 0x20));
      _mm256_storeu_ps(d + 3 * cols, _mm256_permute2f128_ps(s3, s7, 0x20));
      _mm256_storeu_ps(d + 4 * cols, _mm256_permute2f128_ps(s0, s4, 0x31));
      _mm256_storeu_ps(d + 5 * cols, _mm256_permute2f128_ps(s1, s5, 0x31));
      _mm256_storeu_ps(d + 6 * cols, _mm256_permute2f128_ps(s2, s6, 0x31));
      _mm256_storeu_ps(d + 7 * cols, _mm256_permute2f128_ps(s3, s7, 0x31));
    }
    for (LongType rr = r; rr < r + 8; ++rr) {
      float* dRow = dstBase + rr * cols;
      for (LongType j = c; j < cols; ++j) dRow[j] = srcBase[rr + j * colStride];
    }
  }
  for (; r < rStop; ++r) {
    float* dRow = dstBase + r * cols;
    for (LongType j = 0; j < cols; ++j) dRow[j] = srcBase[r + j * colStride];
  }
  (void)rows;
}
#elif defined(__aarch64__)
static void transpose2dStrip4B_Neon_(
    const float* srcBase, float* dstBase, LongType rows, LongType cols, LongType colStride,
    LongType rStart, LongType rStop) {
  LongType r = rStart;
  for (; r + 4 <= rStop; r += 4) {
    LongType c = 0;
    for (; c + 4 <= cols; c += 4) {
      const float* s = srcBase + r + c * colStride;
      const float32x4_t r0 = vld1q_f32(s + 0 * colStride);
      const float32x4_t r1 = vld1q_f32(s + 1 * colStride);
      const float32x4_t r2 = vld1q_f32(s + 2 * colStride);
      const float32x4_t r3 = vld1q_f32(s + 3 * colStride);
      const float32x4_t t0 = vtrn1q_f32(r0, r1);
      const float32x4_t t1 = vtrn2q_f32(r0, r1);
      const float32x4_t t2 = vtrn1q_f32(r2, r3);
      const float32x4_t t3 = vtrn2q_f32(r2, r3);
      float* d = dstBase + r * cols + c;
      vst1q_f32(d + 0 * cols, vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)));
      vst1q_f32(d + 1 * cols, vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)));
      vst1q_f32(d + 2 * cols, vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)));
      vst1q_f32(d + 3 * cols, vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)));
    }
    for (LongType rr = r; rr < r + 4; ++rr) {
      float* dRow = dstBase + rr * cols;
      for (LongType j = c; j < cols; ++j) dRow[j] = srcBase[rr + j * colStride];
    }
  }
  for (; r < rStop; ++r) {
    float* dRow = dstBase + r * cols;
    for (LongType j = 0; j < cols; ++j) dRow[j] = srcBase[r + j * colStride];
  }
  (void)rows;
}
#endif

// Fast 0-ULP bit-exact CPU copy for logical C-order reshape/materialization from a strided view
// with either a contiguous trailing suffix OR a batched 2D transposed inner matrix (e.g. attention
// permute([B, H, T, D], [0, 1, 3, 2]) -> reshape_no_copy([B, H*D, T])) into a dense C-order output.
bool tryFastCpuStripCopyC_(NDArray* input, NDArray* output) {
  if (input->isS() || output->isS() || input->dataType() != output->dataType()) return false;
  if (output->ordering() != 'c' || !shape::strideDescendingCAscendingF(output->shapeInfo())) return false;
  const int inRank = input->rankOf();
  if (inRank <= 0 || inRank > 12) return false;
  const LongType totalElems = input->lengthOf();
  if (totalElems <= 0 || output->lengthOf() != totalElems) return false;
  const size_t elemBytes = static_cast<size_t>(DataTypeUtils::sizeOfElement(input->dataType()));
  if (elemBytes == 0) return false;

  const auto* inBytes = reinterpret_cast<const uint8_t*>(input->bufferWithOffset(0));
  auto* outBytes = reinterpret_cast<uint8_t*>(output->bufferWithOffset(0));
  if (inBytes == nullptr || outBytes == nullptr || inBytes == outBytes) return false;

  // Batched 2D transposed inner matrix fast path (e.g. [..., rows, cols] with stride[rank-2]==1 && stride[rank-1]>1):
  // replaces scalar INDEX2COORDS/COORDS2INDEX assign() with 8x8 AVX2 / 4x4 NEON tiled transpose.
  if (elemBytes == sizeof(float) && inRank >= 2) {
    const LongType rows = input->sizeAt(inRank - 2);
    const LongType cols = input->sizeAt(inRank - 1);
    const LongType rowStride = input->strideAt(inRank - 2);
    const LongType colStride = input->strideAt(inRank - 1);
    if (rows >= 8 && cols >= 8 && rowStride == 1 && colStride > 1) {
      LongType batchShape[12];
      LongType batchSrcStrides[12];
      int batchRank = 0;
      LongType totalBatches = 1;
      bool stridesOk = true;
      for (int d = 0; d < inRank - 2; ++d) {
        const LongType sz = input->sizeAt(d);
        if (sz > 1) {
          const LongType st = input->strideAt(d);
          if (st < 0) { stridesOk = false; break; }
          batchShape[batchRank] = sz;
          batchSrcStrides[batchRank] = st;
          ++batchRank;
          totalBatches *= sz;
        }
      }
      if (stridesOk && totalBatches * rows * cols == totalElems) {
        NDArray::preparePrimaryUse({output}, {input});
        const auto* srcF = reinterpret_cast<const float*>(inBytes);
        auto* dstF = reinterpret_cast<float*>(outBytes);
        const LongType matElems = rows * cols;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        static const bool useAvx2 = __builtin_cpu_supports("avx2");
        const LongType stripH = useAvx2 ? 8 : 4;
#else
        const LongType stripH = 4;
#endif
        const LongType stripsPerBatch = (rows + stripH - 1) / stripH;
        const LongType totalStrips = totalBatches * stripsPerBatch;
        auto runStripRange = [&](LongType sBegin, LongType sEnd) {
          for (LongType idx = sBegin; idx < sEnd; ++idx) {
            const LongType b = idx / stripsPerBatch;
            const LongType st = idx - b * stripsPerBatch;
            const LongType r0 = st * stripH;
            const LongType r1 = std::min(r0 + stripH, rows);
            LongType srcBatchOff = 0;
            if (batchRank == 1) {
              srcBatchOff = b * batchSrcStrides[0];
            } else if (batchRank > 1) {
              LongType rem = b;
              for (int d = batchRank - 1; d >= 0; --d) {
                const LongType c = rem % batchShape[d];
                rem /= batchShape[d];
                srcBatchOff += c * batchSrcStrides[d];
              }
            }
            const float* sb = srcF + srcBatchOff;
            float* db = dstF + b * matElems;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
            if (useAvx2) {
              transpose2dStrip4B_Avx2_(sb, db, rows, cols, colStride, r0, r1);
              continue;
            }
#elif defined(__aarch64__)
            transpose2dStrip4B_Neon_(sb, db, rows, cols, colStride, r0, r1);
            continue;
#endif
            for (LongType r = r0; r < r1; ++r) {
              float* dRow = db + r * cols;
              for (LongType j = 0; j < cols; ++j) dRow[j] = sb[r + j * colStride];
            }
          }
        };
        const size_t totalBytes = static_cast<size_t>(totalElems) * sizeof(float);
        if (totalBytes <= 32768 || totalStrips <= 1) {
          runStripRange(0, totalStrips);
        } else {
          const LongType maxThreads = std::min<LongType>(
              16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
          const LongType cap = (totalBytes <= 1048576) ? std::min<LongType>(8, maxThreads) : maxThreads;
          const LongType workers = std::min<LongType>({cap, totalStrips, std::max<LongType>(2, totalElems / 4096)});
          bool ranSpin = false;
          if (workers > 1) {
            struct TrCtx {
              decltype(&runStripRange) fn;
              LongType total;
              int workers;
            } ctx{&runStripRange, totalStrips, static_cast<int>(workers)};
            auto spinFn = +[](int tid, void* raw) {
              const auto* c = static_cast<const TrCtx*>(raw);
              const LongType base = c->total / c->workers;
              const LongType rem = c->total % c->workers;
              const LongType st = tid * base + (tid < rem ? tid : rem);
              const LongType en = st + base + (tid < rem ? 1 : 0);
              if (st < en) (*c->fn)(st, en);
            };
            ranSpin = (totalBytes <= 1048576)
                          ? sd::detail::tryRunCpuDecodeSpinTasks(static_cast<int>(workers), spinFn, &ctx)
                          : sd::detail::tryRunCpuWideSpinTasks(static_cast<int>(workers), spinFn, &ctx);
          }
          if (!ranSpin) runStripRange(0, totalStrips);
        }
        NDArray::registerPrimaryUse({output}, {input});
        return true;
      }
    }
  }

  // Find longest contiguous trailing suffix of input (stride[d] == expected).
  LongType innerElems = 1;
  int splitAxis = inRank;
  for (int d = inRank - 1; d >= 0; --d) {
    const LongType sz = input->sizeAt(d);
    if (sz <= 1) {
      splitAxis = d;
      continue;
    }
    if (input->strideAt(d) == innerElems) {
      innerElems *= sz;
      splitAxis = d;
    } else {
      break;
    }
  }
  const size_t stripBytes = static_cast<size_t>(innerElems) * elemBytes;
  if (stripBytes == 0) return false;

  const LongType outerCount = totalElems / innerElems;
  const size_t totalBytes = static_cast<size_t>(totalElems) * elemBytes;
  if (outerCount <= 1) {
    if (stripBytes < 64) return false;
    NDArray::preparePrimaryUse({output}, {input});
    if (totalBytes <= 65536) {
      std::memcpy(outBytes, inBytes, totalBytes);
    } else {
      const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
      const int physCap = std::min(16, envMax);
      const int maxW = (totalBytes <= 1048576) ? std::min(8, physCap) : physCap;
      const int workers = std::max(1, std::min(maxW, static_cast<int>(totalBytes / 65536)));
      struct MemcpyCtx {
        uint8_t* dst;
        const uint8_t* src;
        size_t totalBytes;
        int workers;
      } ctx{outBytes, inBytes, totalBytes, workers};
      auto spinFn = +[](int tid, void* raw) {
        const auto* c = static_cast<const MemcpyCtx*>(raw);
        const size_t st = (c->totalBytes * static_cast<size_t>(tid)) / static_cast<size_t>(c->workers);
        const size_t en = (c->totalBytes * static_cast<size_t>(tid + 1)) / static_cast<size_t>(c->workers);
        if (st < en) std::memcpy(c->dst + st, c->src + st, en - st);
      };
      const bool ran = (workers > 1) && ((totalBytes <= 1048576)
                                             ? sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)
                                             : sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx));
      if (!ran) std::memcpy(outBytes, inBytes, totalBytes);
    }
    NDArray::registerPrimaryUse({output}, {input});
    return true;
  }

  LongType outerShape[12];
  LongType outerSrcByteStrides[12];
  int outerRank = 0;
  for (int d = 0; d < splitAxis; ++d) {
    const LongType sz = input->sizeAt(d);
    if (sz > 1) {
      outerShape[outerRank] = sz;
      outerSrcByteStrides[outerRank] = input->strideAt(d) * static_cast<LongType>(elemBytes);
      ++outerRank;
    }
  }
  if ((outerRank == 2 && stripBytes < 16) || (outerRank >= 3 && stripBytes < 64)) return false;

  NDArray::preparePrimaryUse({output}, {input});
  auto copyRange = [&](LongType rStart, LongType rStop) {
    if (outerRank == 1) {
      const LongType s0 = outerSrcByteStrides[0];
      for (LongType r = rStart; r < rStop; ++r) {
        std::memcpy(outBytes + static_cast<size_t>(r) * stripBytes, inBytes + r * s0, stripBytes);
      }
      return;
    }
    if (outerRank == 2) {
      const LongType d1 = outerShape[1];
      const LongType s0 = outerSrcByteStrides[0];
      const LongType s1 = outerSrcByteStrides[1];
      for (LongType r = rStart; r < rStop; ++r) {
        const LongType i0 = r / d1;
        const LongType i1 = r - i0 * d1;
        std::memcpy(outBytes + static_cast<size_t>(r) * stripBytes, inBytes + i0 * s0 + i1 * s1, stripBytes);
      }
      return;
    }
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

  if (totalBytes <= 65536 || outerCount <= 1) {
    copyRange(0, outerCount);
  } else {
    const LongType maxThreads = std::min<LongType>(
        16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
    const LongType cap = (totalBytes <= 1048576) ? std::min<LongType>(8, maxThreads) : maxThreads;
    const LongType numThreads = std::min<LongType>(cap, outerCount);
    bool ranSpin = false;
    if (numThreads > 1) {
      struct StripCtx {
        decltype(&copyRange) fn;
        LongType outerCount;
        int workers;
      } ctx{&copyRange, outerCount, static_cast<int>(numThreads)};
      auto spinFn = +[](int tid, void* raw) {
        const auto* c = static_cast<const StripCtx*>(raw);
        const LongType base = c->outerCount / c->workers;
        const LongType rem = c->outerCount % c->workers;
        const LongType st = tid * base + (tid < rem ? tid : rem);
        const LongType en = st + base + (tid < rem ? 1 : 0);
        if (st < en) (*c->fn)(st, en);
      };
      ranSpin = (totalBytes <= 1048576)
                    ? sd::detail::tryRunCpuDecodeSpinTasks(static_cast<int>(numThreads), spinFn, &ctx)
                    : sd::detail::tryRunCpuWideSpinTasks(static_cast<int>(numThreads), spinFn, &ctx);
    }
    if (!ranSpin) {
      auto func = PRAGMA_THREADS_FOR { copyRange(start, stop); };
      samediff::Threads::parallel_tad(func, 0, outerCount, 1, numThreads);
    }
  }
  NDArray::registerPrimaryUse({output}, {input});
  return true;
}
#endif
}  // namespace
void writeReshapedElements(NDArray* input, NDArray* output, char order) {
  if (input->isEmpty() || input->lengthOf() == 0 || output->isEmpty() || output->lengthOf() == 0) {
    return;
  }

  // The shape function has no access to the data buffer, so the decision belongs here, and the
  // only condition that makes the op a no-op is aliasing the input's own memory: the shape
  // function's no-alloc branch reaches this point through ARRAY_COPY_OFFSET_INPUT_0 without
  // setting ARRAY_NEEDS_COPY, so that flag alone cannot identify the view case. Copying from an
  // array onto itself is not a valid traversal on any backend.
  if (sharesStorage(input, output)) {
    return;
  }

  if (order != 'f') {
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
    if (tryFastCpuStripCopyC_(input, output)) return;
#endif
    output->assign(input);
    return;
  }

  if (input->isS() || output->isS()) {
    writeStringsInFOrder(input, output);
    return;
  }

  // assign() traverses logical C coordinates. Reversing both operands'
  // axes makes that traversal logical F without allocating payload storage
  // or duplicating the stride-aware CPU/CUDA/Vulkan copy infrastructure.
  NDArray* source = input;
  NDArray* destination = output;
  try {
    if (input->rankOf() > 1) {
      std::vector<LongType> axes(input->rankOf());
      for (int d = 0; d < input->rankOf(); ++d) axes[d] = input->rankOf() - 1 - d;
      source = input->permute(axes, false, false);
    }
    if (output->rankOf() > 1) {
      std::vector<LongType> axes(output->rankOf());
      for (int d = 0; d < output->rankOf(); ++d) axes[d] = output->rankOf() - 1 - d;
      destination = output->permute(axes, false, false);
    }
    destination->assign(source);
  } catch (...) {
    if (source != input) delete source;
    if (destination != output) delete destination;
    throw;
  }
  if (source != input) delete source;
  if (destination != output) delete destination;
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
