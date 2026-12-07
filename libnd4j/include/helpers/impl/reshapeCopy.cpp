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
// Fast 0-ULP bit-exact CPU copy for logical C-order reshape/materialization from a strided view
// with a contiguous trailing suffix (e.g. permuted Vision pixel-shuffle views with inner dim 768)
// into a dense C-order numeric output: replaces per-element coordinate arithmetic with row memcpy.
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
  if (stripBytes < 64) return false;

  const LongType outerCount = totalElems / innerElems;
  const size_t totalBytes = static_cast<size_t>(totalElems) * elemBytes;
  if (outerCount <= 1) {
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
