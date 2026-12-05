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
//  Shared implementation of the CUDA segment ops (segment_{sum,mean,max,min,prod},
//  unsorted_segment_{sum,mean,max,min,prod,sqrt_n} and their backprops). The arithmetic is the one of
//  segment_semantics.h (the CPU helpers run the same policies); this file adds the kernels:
//
//    sorted ids    gather. The ids are one run per segment (validated), so every output element is reduced by one
//                  thread in row order (deterministic, bit-identical to the CPU for rows x columns inputs), and a
//                  vector input is reduced by one block per segment with a fixed shared-memory tree (deterministic
//                  for a given launch).
//    unsorted ids  scatter into a [classes, columns] accumulator of the policy's accumulator type with atomics that
//                  do not go through templatemath.h (native atomicAdd where it exists, a compare-and-swap loop on
//                  the bit pattern otherwise, for HALF/BFLOAT16 in FLOAT), then one kernel finishes every segment
//                  (mean: one division; empty segments get their value).
//    backprop      one kernel over the elements of the input.
//
//  Every kernel strides over its work with 64 bit indices, so the launch dimensions of LaunchDims.cu
//  (segmentDims, segmentTad, segmentBpDims, segmentBpTad, getFillUpSegmentsDims) only cap the grid. All arrays are read
//  through their own shapes and strides (SegMat), so any rank, order, offset or stepped view is correct; the ids of any
//  integer dtype / rank are first read into one dense int64 sequence (segmentReadIds). A segment id outside the range of
//  classes is dropped by every kernel (the ops reject such ids up front; during a graph capture nothing can be read
//  back, and nothing indexes with them).
//
#ifndef LIBND4J_SEGMENT_OPS_CUH
#define LIBND4J_SEGMENT_OPS_CUH

#include <array/NDArray.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <ops/declarable/helpers/segment.h>
#include <ops/declarable/helpers/segment_common.h>
#include <ops/declarable/helpers/segment_semantics.h>
#include <system/selective_rendering.h>

#include <string.h>

#include <string>
#include <type_traits>

namespace sd {
namespace ops {
namespace helpers {
namespace segment_ops {

using segment_sem::SegMat;

// the sorted linear kernel reduces in a static shared array of this many partials: its launches use at most this
// many threads, a power of two (LaunchDims.cu: segmentDims)
static constexpr int kSegmentTreeThreads = 256;

static SD_INLINE void checkLaunch(cudaStream_t* stream, const char* what) {
  if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode(what);
}

static SD_INLINE SegMat segMat(NDArray* array) {
  return segment_sem::makeSegMat(array->shapeInfo(), array->specialShapeInfo());
}

// ============================================================================ //
// Atomics (device). Native where CUDA has them, a compare-and-swap loop on the bit pattern otherwise; the operand is
// always the accumulator type, which is at least 32 bits wide, so no sub-word atomics are involved.
// ============================================================================ //
template <typename To, typename From>
static SD_DEVICE SD_INLINE To bitCast(const From& from) {
  static_assert(sizeof(To) == sizeof(From), "bitCast needs equally sized types");
  To to;
  memcpy(&to, &from, sizeof(To));
  return to;
}

// The fold step of an UNORDERED site (atomics arrive in any order): a first-NaN policy on a floating accumulator folds
// the non-NaN values only (the NaN is carried as a row index by the caller, see unsortedScatterKernel); every other
// policy folds with its combine.
template <typename Op, typename A>
static SD_DEVICE SD_INLINE void combineIn(A& acc, A v) {
  if constexpr (segment_sem::SegFirstNan<Op>::value && std::is_floating_point<A>::value) {
    Op::template combineValues<A>(acc, v);
  } else {
    Op::template combine<A>(acc, v);
  }
}

template <typename Op, typename A, typename U>
static SD_DEVICE SD_INLINE void atomicCasCombine(A* address, A value) {
  U* word = reinterpret_cast<U*>(address);
  U old = *word;
  U assumed;
  do {
    assumed = old;
    A updated = bitCast<A>(assumed);
    combineIn<Op, A>(updated, value);
    const U wanted = bitCast<U>(updated);
    if (wanted == assumed) break;  // the value is already in (a max of a smaller value, a product by one)
    old = atomicCAS(word, assumed, wanted);
  } while (assumed != old);
}

template <typename Op, typename A>
static SD_DEVICE SD_INLINE void atomicCombine(A* address, A value) {
  if constexpr (Op::kIsAdd) {
    if constexpr (std::is_same<A, float>::value) {
      atomicAdd(address, value);
    } else if constexpr (std::is_same<A, double>::value) {
      atomicAdd(address, value);
    } else if constexpr (sizeof(A) == 4) {
      atomicAdd(reinterpret_cast<unsigned int*>(address), static_cast<unsigned int>(value));
    } else {
      atomicAdd(reinterpret_cast<unsigned long long*>(address), static_cast<unsigned long long>(value));
    }
  } else if constexpr (sizeof(A) == 4) {
    atomicCasCombine<Op, A, unsigned int>(address, value);
  } else {
    atomicCasCombine<Op, A, unsigned long long>(address, value);
  }
}

// ============================================================================ //
// Forward kernels
// ============================================================================ //

// Sorted ids, vector (one value per row): one block per segment (grid-stride over the segments), a fixed
// shared-memory tree. blockDim.x is a power of two <= kSegmentTreeThreads.
template <typename Op, typename X, typename Z>
static SD_KERNEL void sortedLinearKernel(const X* x, LongType xStride, const LongType* begin, const LongType* end,
                                         LongType numClasses, Z* z, LongType zStride) {
  using A = typename Op::template AccOf<X, Z>::type;
  constexpr bool kFirstNan = segment_sem::SegFirstNan<Op>::value && std::is_floating_point<A>::value;
  __shared__ A partial[kSegmentTreeThreads];
  // First-NaN policy (ADR-0182): the strided per-thread partials are NOT in row order, so the first NaN is carried as a
  // ROW index and min-merged (commutative: exact under any tree shape); one 8-byte row per thread = 2 KB of static
  // shared memory sized from the same constant as the partials; one (unused) entry when the policy has no first-NaN form.
  __shared__ unsigned long long nanRow[kFirstNan ? kSegmentTreeThreads : 1];
  for (LongType s = blockIdx.x; s < numClasses; s += gridDim.x) {
    const LongType first = begin[s];
    const LongType last = end[s];
    A acc = Op::template identity<A>();
    unsigned long long firstNan = segment_sem::kNoNanRow;
    for (LongType r = first + threadIdx.x; r < last; r += blockDim.x) {
      const A v = static_cast<A>(x[r * xStride]);
      if constexpr (kFirstNan) {
        // this thread's rows ascend, so the first NaN it meets is the smallest row it holds
        if (v != v) {
          if (firstNan == segment_sem::kNoNanRow) firstNan = static_cast<unsigned long long>(r);
        } else {
          Op::template combineValues<A>(acc, v);
        }
      } else {
        Op::template combine<A>(acc, v);
      }
    }
    partial[threadIdx.x] = acc;
    if constexpr (kFirstNan) nanRow[threadIdx.x] = firstNan;
    __syncthreads();
    for (unsigned int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
      if (threadIdx.x < offset) {
        if constexpr (kFirstNan) {
          Op::template combineValues<A>(partial[threadIdx.x], partial[threadIdx.x + offset]);
          const unsigned long long other = nanRow[threadIdx.x + offset];
          if (other < nanRow[threadIdx.x]) nanRow[threadIdx.x] = other;
        } else {
          Op::template combine<A>(partial[threadIdx.x], partial[threadIdx.x + offset]);
        }
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      const LongType rows = last - first;
      if constexpr (kFirstNan) {
        static_assert(std::is_same<X, Z>::value, "first-NaN policies are same-type (segment_max / segment_min)");
        if (nanRow[0] != segment_sem::kNoNanRow) {
          // the ORIGINAL element through the accumulator type: the identity for FLOAT / DOUBLE (A == Z, exact bits), the
          // type's canonical NaN for HALF / BFLOAT16, equal to the ordered sites
          z[s * zStride] = static_cast<Z>(static_cast<A>(x[static_cast<LongType>(nanRow[0]) * xStride]));
        } else {
          z[s * zStride] =
              rows > 0 ? static_cast<Z>(Op::template finalize<A>(partial[0], rows)) : Op::template emptySorted<Z>();
        }
      } else {
        z[s * zStride] =
            rows > 0 ? static_cast<Z>(Op::template finalize<A>(partial[0], rows)) : Op::template emptySorted<Z>();
      }
    }
    __syncthreads();  // the partials (and nanRow) are reused by the next segment of this block
  }
}

// Sorted ids, rows x columns: one thread per output element reduces the rows of its segment in order.
template <typename Op, typename X, typename Z>
static SD_KERNEL void sortedMatrixKernel(const X* x, SegMat xm, const LongType* begin, const LongType* end,
                                         LongType numClasses, LongType K, Z* z, SegMat zm) {
  using A = typename Op::template AccOf<X, Z>::type;
  const LongType total = numClasses * K;
  for (LongType g = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; g < total;
       g += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const LongType s = g / K;
    const LongType e = g - s * K;
    const LongType first = begin[s];
    const LongType rows = end[s] - first;
    const LongType xc = xm.colOffset(e);
    A acc = Op::template identity<A>();
    for (LongType r = first; r < first + rows; ++r) Op::template combine<A>(acc, static_cast<A>(x[r * xm.rowStride + xc]));
    z[s * zm.rowStride + zm.colOffset(e)] =
        rows > 0 ? static_cast<Z>(Op::template finalize<A>(acc, rows)) : Op::template emptySorted<Z>();
  }
}

template <typename Op, typename A>
static SD_KERNEL void fillIdentityKernel(A* data, LongType length) {
  const A value = Op::template identity<A>();
  for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < length;
       i += static_cast<LongType>(gridDim.x) * blockDim.x)
    data[i] = value;
}

// Unsorted ids: every element of the first n rows is combined into its segment's accumulator. A first-NaN policy
// (ADR-0182) splits a NaN from the values BEFORE any atomic: the smallest NaN ROW of the segment-column is kept in nanRow
// (a 64-bit atomicMin: commutative, so exact under any arrival order); nanRow is nullptr for every other policy.
template <typename Op, typename X, typename A>
static SD_KERNEL void unsortedScatterKernel(const X* x, SegMat xm, const LongType* ids, LongType n,
                                            LongType numClasses, LongType K, A* acc, unsigned long long* nanRow) {
  constexpr bool kFirstNan = segment_sem::SegFirstNan<Op>::value && std::is_floating_point<A>::value;
  const LongType total = n * K;
  for (LongType g = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; g < total;
       g += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const LongType r = g / K;
    const LongType e = g - r * K;
    const LongType s = ids[r];
    if (s < 0 || s >= numClasses) continue;
    const A v = static_cast<A>(x[r * xm.rowStride + xm.colOffset(e)]);
    if constexpr (kFirstNan) {
      if (v != v) {
        atomicMin(nanRow + s * K + e, static_cast<unsigned long long>(r));
        continue;
      }
    }
    atomicCombine<Op, A>(acc + s * K + e, v);
  }
}

// Unsorted ids: one thread per output element finishes its segment (an empty one gets the op's value for it). A first-NaN
// policy writes the ORIGINAL element of the recorded first-NaN row, through the accumulator type (exact bits for
// FLOAT / DOUBLE, the canonical NaN for HALF / BFLOAT16); nanRow is nullptr for every other policy.
template <typename Op, typename X, typename A, typename Z>
static SD_KERNEL void unsortedFinalizeKernel(const A* acc, const unsigned long long* counts, LongType numClasses,
                                             LongType K, Z* z, SegMat zm, const X* x, SegMat xm,
                                             const unsigned long long* nanRow) {
  constexpr bool kFirstNan = segment_sem::SegFirstNan<Op>::value && std::is_floating_point<A>::value;
  const LongType total = numClasses * K;
  for (LongType g = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; g < total;
       g += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const LongType s = g / K;
    const LongType e = g - s * K;
    if constexpr (kFirstNan) {
      static_assert(std::is_same<X, Z>::value, "first-NaN policies are same-type (segment_max / segment_min)");
      const unsigned long long nr = nanRow[g];
      if (nr != segment_sem::kNoNanRow) {
        z[s * zm.rowStride + zm.colOffset(e)] =
            static_cast<Z>(static_cast<A>(x[static_cast<LongType>(nr) * xm.rowStride + xm.colOffset(e)]));
        continue;
      }
    }
    Z out;
    if constexpr (Op::kNeedsCount) {
      const LongType count = static_cast<LongType>(counts[s]);
      out = count > 0 ? static_cast<Z>(Op::template finalize<A>(acc[g], count)) : Op::template emptyUnsorted<Z>();
    } else {
      out = static_cast<Z>(Op::template finalize<A>(acc[g], 0));
    }
    z[s * zm.rowStride + zm.colOffset(e)] = out;
  }
}

// ============================================================================ //
// Backprop kernel: element g (row g / K, column g % K) of the gradient w.r.t. the input
// ============================================================================ //
template <typename Grad, typename T>
static SD_KERNEL void backpropKernel(const T* x, SegMat xm, const T* gradOut, SegMat gm, const T* fwd,
                                     const unsigned long long* counts, const LongType* zeros,
                                     const unsigned long long* nanRows, const LongType* ids,
                                     LongType n, LongType numClasses, LongType K, T* z, SegMat zm) {
  const LongType total = n * K;
  for (LongType g = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; g < total;
       g += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const LongType r = g / K;
    const LongType e = g - r * K;
    const LongType s = ids[r];
    T out = static_cast<T>(0);
    if (s >= 0 && s < numClasses) {
      const T go = gradOut[s * gm.rowStride + gm.colOffset(e)];
      T xv = static_cast<T>(0);
      T fv = static_cast<T>(0);
      LongType count = 0;
      LongType zeroCount = 0;
      if constexpr (Grad::kNeedsForward) {
        xv = x[r * xm.rowStride + xm.colOffset(e)];
        fv = fwd[s * K + e];
      }
      if constexpr (Grad::kNeedsCount) count = static_cast<LongType>(counts[s]);
      if constexpr (Grad::kNeedsZeros) zeroCount = zeros[s * K + e];
      if constexpr (segment_sem::SegNeedsSelection<Grad>::value) {
        // a NaN extremum's gradient goes to the FIRST NaN element only (the forward's row); an integral input has no NaN
        // and no recorded row (nanRows == nullptr), `selected` is unused there because fwd is never NaN
        const bool selected = nanRows != nullptr && nanRows[s * K + e] == static_cast<unsigned long long>(r);
        out = Grad::template apply<T>(go, xv, fv, count, zeroCount, selected);
      } else {
        out = Grad::template apply<T>(go, xv, fv, count, zeroCount);
      }
    }
    z[r * zm.rowStride + zm.colOffset(e)] = out;
  }
}

// ============================================================================ //
// Host
// ============================================================================ //

// sorted ids: output [C, ...] from input [n, ...]
template <typename Op, typename X, typename Z>
static void sortedForward_(LaunchContext* context, NDArray* input, NDArray* indices, NDArray* output) {
  const LongType C = output->sizeAt(0);
  const SegMat xm = segMat(input);
  const SegMat zm = segMat(output);
  const LongType K = zm.inner;
  if (C == 0 || K == 0) return;
  auto stream = context->getCudaStream();
  const LongType n = indices->lengthOf();

  PointersManager manager(context, "segmentSortedForward");
  auto* ids = reinterpret_cast<LongType*>(manager.allocateDevMem(static_cast<size_t>(n) * sizeof(LongType)));
  auto* begin = reinterpret_cast<LongType*>(manager.allocateDevMem(static_cast<size_t>(C) * sizeof(LongType)));
  auto* end = reinterpret_cast<LongType*>(manager.allocateDevMem(static_cast<size_t>(C) * sizeof(LongType)));
  segmentReadIds(context, indices, ids);
  segmentBuildRanges(context, ids, n, C, begin, end);

  const X* x = reinterpret_cast<const X*>(input->specialBuffer());
  Z* z = reinterpret_cast<Z*>(output->specialBuffer());
  if (K == 1) {
    dim3 dims = segmentDims(C, n);
    sortedLinearKernel<Op, X, Z><<<dims.x, dims.y, dims.z, *stream>>>(x, xm.rowStride, begin, end, C, z, zm.rowStride);
    checkLaunch(stream, "sortedLinearKernel failed");
  } else {
    dim3 dims = segmentTad(C * K);
    sortedMatrixKernel<Op, X, Z><<<dims.x, dims.y, dims.z, *stream>>>(x, xm, begin, end, C, K, z, zm);
    checkLaunch(stream, "sortedMatrixKernel failed");
  }
}

// unsorted ids: accumulates the first n rows of x into [C, K] and writes the finished segments to z
// A first-NaN policy (ADR-0182) allocates a [C, K] array of first-NaN ROWS (kNoNanRow = none) beside the accumulator, from
// the same PointersManager (freed with it); nanRowOut, when given, receives its device pointer (nullptr for any other
// policy) so the gradient can select the same row. cudaMemsetAsync is stream-ordered (no synchronizing API).
template <typename Op, typename X, typename Z>
static void unsortedForwardInto(LaunchContext* context, PointersManager& manager, const X* x, const SegMat& xm,
                                const LongType* ids, LongType n, LongType C, LongType K, Z* z, const SegMat& zm,
                                unsigned long long** nanRowOut = nullptr) {
  using A = typename Op::template AccOf<X, Z>::type;
  constexpr bool kFirstNan = segment_sem::SegFirstNan<Op>::value && std::is_floating_point<A>::value;
  if (nanRowOut != nullptr) *nanRowOut = nullptr;
  if (C == 0 || K == 0) return;
  auto stream = context->getCudaStream();
  auto* acc = reinterpret_cast<A*>(manager.allocateDevMem(static_cast<size_t>(C * K) * sizeof(A)));
  unsigned long long* counts = nullptr;
  if constexpr (Op::kNeedsCount) {
    counts = reinterpret_cast<unsigned long long*>(manager.allocateDevMem(static_cast<size_t>(C) * sizeof(unsigned long long)));
    segmentCountIds(context, ids, n, C, counts);
  }
  unsigned long long* nanRow = nullptr;
  if constexpr (kFirstNan) {
    nanRow = reinterpret_cast<unsigned long long*>(
        manager.allocateDevMem(static_cast<size_t>(C * K) * sizeof(unsigned long long)));
    cudaMemsetAsync(nanRow, 0xFF, static_cast<size_t>(C * K) * sizeof(unsigned long long), *stream);
    checkLaunch(stream, "nanRow init failed");
    if (nanRowOut != nullptr) *nanRowOut = nanRow;
  }
  dim3 flat = segmentTad(C * K);
  fillIdentityKernel<Op, A><<<flat.x, flat.y, flat.z, *stream>>>(acc, C * K);
  checkLaunch(stream, "fillIdentityKernel failed");
  if (n > 0) {
    dim3 dims = segmentBpTad(n, n * K);
    unsortedScatterKernel<Op, X, A><<<dims.x, dims.y, dims.z, *stream>>>(x, xm, ids, n, C, K, acc, nanRow);
    checkLaunch(stream, "unsortedScatterKernel failed");
  }
  unsortedFinalizeKernel<Op, X, A, Z><<<flat.x, flat.y, flat.z, *stream>>>(acc, counts, C, K, z, zm, x, xm, nanRow);
  checkLaunch(stream, "unsortedFinalizeKernel failed");
}

template <typename Op, typename X, typename Z>
static void unsortedForward_(LaunchContext* context, NDArray* input, NDArray* indices, LongType numOfClasses,
                             NDArray* output) {
  const SegMat xm = segMat(input);
  const SegMat zm = segMat(output);
  const LongType K = zm.inner;
  // the classes are the rows of the output (the op's shape function made them numOfClasses)
  const LongType C = output->sizeAt(0);
  if (C == 0 || K == 0) return;
  // an id list longer than the rows of x has no row to read (the op validates the lengths)
  LongType n = indices->lengthOf();
  if (n > input->sizeAt(0)) n = input->sizeAt(0);

  PointersManager manager(context, "segmentUnsortedForward");
  auto* ids = reinterpret_cast<LongType*>(manager.allocateDevMem(static_cast<size_t>(indices->lengthOf()) * sizeof(LongType)));
  segmentReadIds(context, indices, ids);
  unsortedForwardInto<Op, X, Z>(context, manager, reinterpret_cast<const X*>(input->specialBuffer()), xm, ids, n, C, K,
                                reinterpret_cast<Z*>(output->specialBuffer()), zm);
}

// backprop: output (gradient w.r.t. the rows of the input) from gradOut ([C, ...], the gradient of the segments)
template <typename Op, typename Grad, typename T>
static Status backprop_(LaunchContext* context, NDArray* input, NDArray* indices, NDArray* gradOut, NDArray* output) {
  const LongType C = gradOut->sizeAt(0);
  const SegMat xm = segMat(input);
  const SegMat gm = segMat(gradOut);
  const SegMat zm = segMat(output);
  const LongType K = zm.inner;
  const LongType n = indices->lengthOf();
  if (n == 0 || K == 0) return Status::OK;
  auto stream = context->getCudaStream();

  PointersManager manager(context, "segmentBackprop");
  auto* ids = reinterpret_cast<LongType*>(manager.allocateDevMem(static_cast<size_t>(n) * sizeof(LongType)));
  segmentReadIds(context, indices, ids);
  unsigned long long* counts = nullptr;
  if constexpr (Grad::kNeedsCount) {
    if (C > 0) {
      counts = reinterpret_cast<unsigned long long*>(manager.allocateDevMem(static_cast<size_t>(C) * sizeof(unsigned long long)));
      segmentCountIds(context, ids, n, C, counts);
    }
  }
  const T* x = nullptr;
  T* fwd = nullptr;
  LongType* zeros = nullptr;
  unsigned long long* nanRows = nullptr;
  if constexpr (Grad::kNeedsForward) {
    // the forward result of every segment, recomputed from the input (dense [C, K]); a first-NaN policy also hands back
    // the first-NaN row of every segment-column, which the gradient of a NaN extremum selects (ADR-0182)
    x = reinterpret_cast<const T*>(input->specialBuffer());
    if (C > 0) {
      fwd = reinterpret_cast<T*>(manager.allocateDevMem(static_cast<size_t>(C * K) * sizeof(T)));
      unsortedForwardInto<Op, T, T>(context, manager, x, xm, ids, n, C, K, fwd, segment_sem::denseSegMat(K), &nanRows);
      if constexpr (Grad::kNeedsZeros) {
        // the zeros of every segment's column (dense [C, K]): a product's gradient cannot divide by a zero element
        zeros = reinterpret_cast<LongType*>(manager.allocateDevMem(static_cast<size_t>(C * K) * sizeof(LongType)));
        unsortedForwardInto<segment_sem::SegZeroCount, T, LongType>(context, manager, x, xm, ids, n, C, K, zeros,
                                                                    segment_sem::denseSegMat(K));
      }
    }
  }
  dim3 dims = segmentBpDims(C * K, n * K);
  backpropKernel<Grad, T><<<dims.x, dims.y, dims.z, *stream>>>(
      x, xm, reinterpret_cast<const T*>(gradOut->specialBuffer()), gm, fwd, counts, zeros, nanRows, ids, n, C, K,
      reinterpret_cast<T*>(output->specialBuffer()), zm);
  checkLaunch(stream, "backpropKernel failed");
  return Status::OK;
}

}  // namespace segment_ops
}  // namespace helpers
}  // namespace ops
}  // namespace sd

// ============================================================================ //
// Instantiation macros: a segment_<op>.cu is a thin TU using them.
//   SEGMENT_OP_SAME_TYPE(NAME, OP)        segment<NAME>Functor + unsortedSegment<NAME>Functor, output type == input
//                                         type (sum, prod, max, min)
//   SEGMENT_OP_FLOAT_OUT(NAME, OP)        segment<NAME>Functor + unsortedSegment<NAME>Functor, floating output of any
//                                         numeric input (mean)
//   SEGMENT_OP_BACKPROP_NUMERIC / _FLOAT  segment<NAME>FunctorBP + unsortedSegment<NAME>FunctorBP
// (the type lists are spelled out in each macro: a list passed as a macro argument is expanded before the selector
// sees it)
// ============================================================================ //

#define SEGMENT_OP_SAME_TYPE(NAME, OP)                                                                                \
  namespace sd {                                                                                                      \
  namespace ops {                                                                                                     \
  namespace helpers {                                                                                                 \
  namespace segment_ops {                                                                                             \
  template <typename T>                                                                                               \
  static void sorted##NAME##_(LaunchContext* c, NDArray* in, NDArray* idx, NDArray* out) {                            \
    sortedForward_<segment_sem::OP, T, T>(c, in, idx, out);                                                           \
  }                                                                                                                   \
  template <typename T>                                                                                               \
  static void unsorted##NAME##_(LaunchContext* c, NDArray* in, NDArray* idx, LongType n, NDArray* out) {              \
    unsortedForward_<segment_sem::OP, T, T>(c, in, idx, n, out);                                                      \
  }                                                                                                                   \
  }                                                                                                                   \
  void segment##NAME##Functor(LaunchContext* context, NDArray* input, NDArray* indices, NDArray* output) {          \
    NDArray::prepareSpecialUse({output}, {input, indices});                                                          \
    BUILD_SINGLE_SELECTOR(input->dataType(), segment_ops::sorted##NAME##_, (context, input, indices, output),        \
                          SD_NUMERIC_TYPES);                                                                          \
    NDArray::registerSpecialUse({output}, {input, indices});                                                         \
  }                                                                                                                   \
  void unsortedSegment##NAME##Functor(LaunchContext* context, NDArray* input, NDArray* indices,                      \
                                      LongType numOfClasses, NDArray* output) {                                      \
    NDArray::prepareSpecialUse({output}, {input, indices});                                                          \
    BUILD_SINGLE_SELECTOR(input->dataType(), segment_ops::unsorted##NAME##_,                                         \
                          (context, input, indices, numOfClasses, output), SD_NUMERIC_TYPES);                         \
    NDArray::registerSpecialUse({output}, {input, indices});                                                         \
  }                                                                                                                   \
  }                                                                                                                   \
  }                                                                                                                   \
  }

#define SEGMENT_OP_FLOAT_OUT(NAME, OP)                                                                                \
  namespace sd {                                                                                                      \
  namespace ops {                                                                                                     \
  namespace helpers {                                                                                                 \
  namespace segment_ops {                                                                                             \
  template <typename X, typename Z>                                                                                   \
  static void sorted##NAME##_(LaunchContext* c, NDArray* in, NDArray* idx, NDArray* out) {                            \
    sortedForward_<segment_sem::OP, X, Z>(c, in, idx, out);                                                           \
  }                                                                                                                   \
  template <typename X, typename Z>                                                                                   \
  static void unsorted##NAME##_(LaunchContext* c, NDArray* in, NDArray* idx, LongType n, NDArray* out) {              \
    unsortedForward_<segment_sem::OP, X, Z>(c, in, idx, n, out);                                                      \
  }                                                                                                                   \
  }                                                                                                                   \
  void segment##NAME##Functor(LaunchContext* context, NDArray* input, NDArray* indices, NDArray* output) {          \
    NDArray::prepareSpecialUse({output}, {input, indices});                                                          \
    BUILD_DOUBLE_SELECTOR(input->dataType(), output->dataType(), segment_ops::sorted##NAME##_,                       \
                          (context, input, indices, output), SD_NUMERIC_TYPES, SD_FLOAT_TYPES);                       \
    NDArray::registerSpecialUse({output}, {input, indices});                                                         \
  }                                                                                                                   \
  void unsortedSegment##NAME##Functor(LaunchContext* context, NDArray* input, NDArray* indices,                      \
                                      LongType numOfClasses, NDArray* output) {                                      \
    NDArray::prepareSpecialUse({output}, {input, indices});                                                          \
    BUILD_DOUBLE_SELECTOR(input->dataType(), output->dataType(), segment_ops::unsorted##NAME##_,                     \
                          (context, input, indices, numOfClasses, output), SD_NUMERIC_TYPES, SD_FLOAT_TYPES);         \
    NDArray::registerSpecialUse({output}, {input, indices});                                                         \
  }                                                                                                                   \
  }                                                                                                                   \
  }                                                                                                                   \
  }

#define SEGMENT_OP_BACKPROP_NUMERIC(NAME, OP, GRAD)                                                                   \
  namespace sd {                                                                                                      \
  namespace ops {                                                                                                     \
  namespace helpers {                                                                                                 \
  namespace segment_ops {                                                                                             \
  template <typename T>                                                                                               \
  static Status bp##NAME##_(LaunchContext* c, NDArray* in, NDArray* idx, NDArray* go, NDArray* out) {                 \
    return backprop_<segment_sem::OP, segment_sem::GRAD, T>(c, in, idx, go, out);                                     \
  }                                                                                                                   \
  }                                                                                                                   \
  Status segment##NAME##FunctorBP(LaunchContext* context, NDArray* input, NDArray* indices, NDArray* gradOut,        \
                                  NDArray* output) {                                                                  \
    NDArray::prepareSpecialUse({output}, {input, indices, gradOut});                                                 \
    BUILD_SINGLE_SELECTOR(output->dataType(), segment_ops::bp##NAME##_, (context, input, indices, gradOut, output),  \
                          SD_NUMERIC_TYPES);                                                                          \
    NDArray::registerSpecialUse({output}, {input, indices, gradOut});                                                \
    return Status::OK;                                                                                                \
  }                                                                                                                   \
  Status unsortedSegment##NAME##FunctorBP(LaunchContext* context, NDArray* input, NDArray* indices,                  \
                                          NDArray* gradOut, LongType numOfClasses, NDArray* output) {                \
    NDArray::prepareSpecialUse({output}, {input, indices, gradOut});                                                 \
    BUILD_SINGLE_SELECTOR(output->dataType(), segment_ops::bp##NAME##_, (context, input, indices, gradOut, output),  \
                          SD_NUMERIC_TYPES);                                                                          \
    NDArray::registerSpecialUse({output}, {input, indices, gradOut});                                                \
    return Status::OK;                                                                                                \
  }                                                                                                                   \
  }                                                                                                                   \
  }                                                                                                                   \
  }

#define SEGMENT_OP_BACKPROP_FLOAT(NAME, OP, GRAD)                                                                     \
  namespace sd {                                                                                                      \
  namespace ops {                                                                                                     \
  namespace helpers {                                                                                                 \
  namespace segment_ops {                                                                                             \
  template <typename T>                                                                                               \
  static Status bp##NAME##_(LaunchContext* c, NDArray* in, NDArray* idx, NDArray* go, NDArray* out) {                 \
    return backprop_<segment_sem::OP, segment_sem::GRAD, T>(c, in, idx, go, out);                                     \
  }                                                                                                                   \
  }                                                                                                                   \
  Status segment##NAME##FunctorBP(LaunchContext* context, NDArray* input, NDArray* indices, NDArray* gradOut,        \
                                  NDArray* output) {                                                                  \
    NDArray::prepareSpecialUse({output}, {input, indices, gradOut});                                                 \
    BUILD_SINGLE_SELECTOR(output->dataType(), segment_ops::bp##NAME##_, (context, input, indices, gradOut, output),  \
                          SD_FLOAT_TYPES);                                                                            \
    NDArray::registerSpecialUse({output}, {input, indices, gradOut});                                                \
    return Status::OK;                                                                                                \
  }                                                                                                                   \
  Status unsortedSegment##NAME##FunctorBP(LaunchContext* context, NDArray* input, NDArray* indices,                  \
                                          NDArray* gradOut, LongType numOfClasses, NDArray* output) {                \
    NDArray::prepareSpecialUse({output}, {input, indices, gradOut});                                                 \
    BUILD_SINGLE_SELECTOR(output->dataType(), segment_ops::bp##NAME##_, (context, input, indices, gradOut, output),  \
                          SD_FLOAT_TYPES);                                                                            \
    NDArray::registerSpecialUse({output}, {input, indices, gradOut});                                                \
    return Status::OK;                                                                                                \
  }                                                                                                                   \
  }                                                                                                                   \
  }                                                                                                                   \
  }

#endif  // LIBND4J_SEGMENT_OPS_CUH
