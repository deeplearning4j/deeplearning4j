/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
//  @author GS <sgazeos@gmail.com>
//
#include <execution/Threads.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/segment.h>
#include <helpers/ConstantTadHelper.h>

#include <limits>
#include <type_traits>
#include <vector>

// Helper to pre-fetch indices from an NDArray into a std::vector<sd::LongType>.
// This avoids O(n^2) sync overhead from repeated ->e<>() calls AND is type-safe
// (indices may be INT32 or INT64).
static std::vector<sd::LongType> prefetchIndices(sd::NDArray* indices) {
  sd::LongType len = indices->lengthOf();
  std::vector<sd::LongType> vec(len);
  for (sd::LongType i = 0; i < len; i++) vec[i] = indices->e<sd::LongType>(i);
  return vec;
}

#if NOT_EXCLUDED(OP_segment)
namespace sd {
namespace ops {
namespace helpers {

// -------------------------------------------------------------------------------------------------------------- //
// Segment reductions and their backprop: one fold and one gradient scaffold for every op, sorted and unsorted,
// any rank and any layout.
//
// Row r of an operand is operand[r, ...]; its elements sit at r * rowStride + inner[j], both taken from the
// operand's own shape and strides (bufferAsT<T>() already points at a view's base), so F-order arrays and
// strided or offset views behave exactly like contiguous ones. Both directions compute in the output type T, as
// the CUDA segment_ops.cuh policies do; an operand holding another type is cast to T first. Both fully write
// their output, so the result never depends on what the output held before the call.
// -------------------------------------------------------------------------------------------------------------- //
struct SegmentRows {
  sd::LongType rowStride = 0;
  std::vector<sd::LongType> inner;
};

static SegmentRows segmentRows(NDArray* array) {
  SegmentRows rows;
  const sd::LongType* shapeInfo = array->shapeInfo();
  const sd::LongType rank = shape::rank(shapeInfo);
  if (rank == 0) {
    rows.inner.assign(1, 0);
    return rows;
  }
  rows.rowStride = shape::stride(shapeInfo)[0];
  const sd::LongType innerRank = rank - 1;
  const sd::LongType* innerShape = shape::shapeOf(shapeInfo) + 1;
  const sd::LongType* innerStride = shape::stride(shapeInfo) + 1;
  sd::LongType innerLength = 1;
  for (sd::LongType d = 0; d < innerRank; d++) innerLength *= innerShape[d];
  rows.inner.resize(innerLength);
  sd::LongType coords[SD_MAX_RANK];
  for (sd::LongType linearIndex = 0; linearIndex < innerLength; linearIndex++) {
    INDEX2COORDS(linearIndex, innerRank, innerShape, coords);
    COORDS2INDEX(innerRank, innerStride, coords, rows.inner[linearIndex]);
  }
  return rows;
}

static sd::LongType segmentRowCount(NDArray* array) { return array->rankOf() == 0 ? 1 : array->sizeAt(0); }

// True when the indices hold one segment id per input row and segmented is
// [at least numOfClasses rows, input.shape[1:]...].
static bool segmentShapesAgree(NDArray* input, NDArray* indices, NDArray* segmented, sd::LongType numOfClasses) {
  if (indices->lengthOf() != segmentRowCount(input) || segmentRowCount(segmented) < numOfClasses) return false;
  const int innerRank = input->rankOf() > 0 ? input->rankOf() - 1 : 0;
  if ((segmented->rankOf() > 0 ? segmented->rankOf() - 1 : 0) != innerRank) return false;
  for (int d = 1; d <= innerRank; d++) {
    if (segmented->sizeAt(d) != input->sizeAt(d)) return false;
  }
  return true;
}

// Input rows grouped by segment: segment s owns rows order[begin[s]] .. order[begin[s + 1] - 1], ascending.
struct SegmentMembers {
  std::vector<sd::LongType> begin;
  std::vector<sd::LongType> order;
};

static bool segmentIdInRange(sd::LongType id, sd::LongType numOfClasses) { return id >= 0 && id < numOfClasses; }

static SegmentMembers segmentMembers(NDArray* indices, sd::LongType numOfClasses) {
  const std::vector<sd::LongType> ids = prefetchIndices(indices);
  SegmentMembers members;
  members.begin.assign(numOfClasses + 1, 0);
  for (const sd::LongType id : ids) {
    if (!segmentIdInRange(id, numOfClasses)) {
      THROW_EXCEPTION("segment reduction: a segment id is outside [0, number of segments)");
      continue;
    }
    members.begin[id + 1]++;
  }
  for (sd::LongType s = 0; s < numOfClasses; s++) members.begin[s + 1] += members.begin[s];
  std::vector<sd::LongType> next(members.begin.begin(), members.begin.end() - 1);
  members.order.resize(members.begin[numOfClasses]);
  for (size_t row = 0; row < ids.size(); row++) {
    if (segmentIdInRange(ids[row], numOfClasses)) members.order[next[ids[row]]++] = static_cast<sd::LongType>(row);
  }
  return members;
}

// The array itself when it already holds type, else a cast copy the caller deletes.
static NDArray* segmentOperandAs(NDArray* array, sd::DataType type) {
  return array->dataType() == type ? array : array->cast(type);
}

// -------------------------------------------------------------------------------------------------------------- //
// Forward. Members fold in ascending input-row order, and a segment with no members holds the op's empty value.
// Empty values follow TF: sorted max/min/sum/mean hold 0 and prod 1; unsorted max holds the lowest value of T,
// unsorted min the highest, unsorted sum/mean/sqrt_n 0 and unsorted prod 1.
// -------------------------------------------------------------------------------------------------------------- //
struct SegmentMaxFold {
  static constexpr bool kFinalize = false;
  template <typename T>
  static T emptyValue(bool sorted) {
    if (sorted) return static_cast<T>(0);
    if constexpr (std::is_integral<T>::value)
      return std::numeric_limits<T>::lowest();
    else
      return -DataTypeUtils::max<T>();
  }
  template <typename T>
  static void combine(T& acc, T v) { acc = sd::math::sd_max(acc, v); }
  template <typename T>
  static T finalize(T acc, sd::LongType) { return acc; }
};

struct SegmentMinFold {
  static constexpr bool kFinalize = false;
  template <typename T>
  static T emptyValue(bool sorted) { return sorted ? static_cast<T>(0) : DataTypeUtils::max<T>(); }
  template <typename T>
  static void combine(T& acc, T v) { acc = sd::math::sd_min(acc, v); }
  template <typename T>
  static T finalize(T acc, sd::LongType) { return acc; }
};

struct SegmentSumFold {
  static constexpr bool kFinalize = false;
  template <typename T>
  static T emptyValue(bool) { return static_cast<T>(0); }
  template <typename T>
  static void combine(T& acc, T v) { acc += v; }
  template <typename T>
  static T finalize(T acc, sd::LongType) { return acc; }
};

struct SegmentProdFold {
  static constexpr bool kFinalize = false;
  template <typename T>
  static T emptyValue(bool) { return static_cast<T>(1); }
  template <typename T>
  static void combine(T& acc, T v) { acc *= v; }
  template <typename T>
  static T finalize(T acc, sd::LongType) { return acc; }
};

struct SegmentMeanFold {
  static constexpr bool kFinalize = true;
  template <typename T>
  static T emptyValue(bool) { return static_cast<T>(0); }
  template <typename T>
  static void combine(T& acc, T v) { acc += v; }
  template <typename T>
  static T finalize(T acc, sd::LongType count) { return acc / static_cast<T>(count); }
};

struct SegmentSqrtNFold {
  static constexpr bool kFinalize = true;
  template <typename T>
  static T emptyValue(bool) { return static_cast<T>(0); }
  template <typename T>
  static void combine(T& acc, T v) { acc += v; }
  template <typename T>
  static T finalize(T acc, sd::LongType count) {
    return acc / static_cast<T>(sd::math::sd_sqrt<double, double>(static_cast<double>(count)));
  }
};

template <typename T, typename Fold>
static void foldSegments(NDArray* input, NDArray* indices, sd::LongType numOfClasses, NDArray* output, bool sorted) {
  if (!segmentShapesAgree(input, indices, output, numOfClasses)) {
    THROW_EXCEPTION("segment reduction: indices must hold one segment id per input row and the output must be "
                    "[number of segments, input.shape[1:]...]");
    return;
  }
  const SegmentMembers members = segmentMembers(indices, numOfClasses);
  NDArray* source = segmentOperandAs(input, output->dataType());
  const SegmentRows inRows = segmentRows(source);
  const SegmentRows outRows = segmentRows(output);

  NDArray::preparePrimaryUse({output}, {source});
  const T* x = source->bufferAsT<T>();
  T* z = output->bufferAsT<T>();
  const T emptyValue = Fold::template emptyValue<T>(sorted);
  const sd::LongType innerLength = static_cast<sd::LongType>(outRows.inner.size());
  const sd::LongType* xInner = inRows.inner.data();
  const sd::LongType* zInner = outRows.inner.data();
  const sd::LongType* begin = members.begin.data();
  const sd::LongType* order = members.order.data();

  auto func = PRAGMA_THREADS_FOR {
    for (auto segment = start; segment < stop; segment++) {
      T* zRow = z + segment * outRows.rowStride;
      const sd::LongType first = begin[segment];
      const sd::LongType last = begin[segment + 1];
      if (first == last) {
        for (sd::LongType j = 0; j < innerLength; j++) zRow[zInner[j]] = emptyValue;
        continue;
      }
      const T* xRow = x + order[first] * inRows.rowStride;
      for (sd::LongType j = 0; j < innerLength; j++) zRow[zInner[j]] = xRow[xInner[j]];
      for (sd::LongType k = first + 1; k < last; k++) {
        xRow = x + order[k] * inRows.rowStride;
        for (sd::LongType j = 0; j < innerLength; j++) Fold::combine(zRow[zInner[j]], xRow[xInner[j]]);
      }
      if (Fold::kFinalize) {
        for (sd::LongType j = 0; j < innerLength; j++)
          zRow[zInner[j]] = Fold::template finalize<T>(zRow[zInner[j]], last - first);
      }
    }
  };
  samediff::Threads::parallel_tad(func, 0, numOfClasses);
  NDArray::registerPrimaryUse({output}, {source});
  if (source != input) delete source;
}

// -------------------------------------------------------------------------------------------------------------- //
// Backprop. Every member row of segment s receives its op's gradient of gradOut[s, ...]. The policies are the CPU
// twins of the CUDA segment_ops.cuh GradOp policies:
//   max/min - an element equal to its segment's extremum receives the segment gradient, every other element 0;
//   prod    - g * (prod / x), with TF's zero handling: a segment holding one zero passes g * (product of the other
//             members) to that zero and 0 to the rest, a segment holding more zeros passes 0 to every member;
//   sum     - g;   mean - g / count;   sqrt_n - g / sqrt(count).
// A policy sees one column of a segment at a time: element j of every member row.
// -------------------------------------------------------------------------------------------------------------- //
template <typename T>
struct SegmentColumn {
  const T* x;
  T* z;
  sd::LongType xRowStride;
  sd::LongType zRowStride;
  const sd::LongType* rows;
  sd::LongType count;
  T in(sd::LongType k) const { return x[rows[k] * xRowStride]; }
  T& out(sd::LongType k) const { return z[rows[k] * zRowStride]; }
};

template <typename Fold>
struct SegmentExtremumGrad {
  static constexpr bool kReadsInput = true;
  template <typename T>
  static void apply(const SegmentColumn<T>& column, T g) {
    T extremum = column.in(0);
    for (sd::LongType k = 1; k < column.count; k++) Fold::combine(extremum, column.in(k));
    for (sd::LongType k = 0; k < column.count; k++)
      column.out(k) = column.in(k) == extremum ? g : static_cast<T>(0);
  }
};

struct SegmentProdGrad {
  static constexpr bool kReadsInput = true;
  template <typename T>
  static void apply(const SegmentColumn<T>& column, T g) {
    const T zero = static_cast<T>(0);
    sd::LongType zeros = 0;
    T nonZeroProd = static_cast<T>(1);
    for (sd::LongType k = 0; k < column.count; k++) {
      const T v = column.in(k);
      if (v == zero)
        zeros++;
      else
        nonZeroProd *= v;
    }
    for (sd::LongType k = 0; k < column.count; k++) {
      const T v = column.in(k);
      if (zeros == 0)
        column.out(k) = g * (nonZeroProd / v);
      else
        column.out(k) = zeros == 1 && v == zero ? g * nonZeroProd : zero;
    }
  }
};

struct SegmentSumGrad {
  static constexpr bool kReadsInput = false;
  template <typename T>
  static void apply(const SegmentColumn<T>& column, T g) {
    for (sd::LongType k = 0; k < column.count; k++) column.out(k) = g;
  }
};

struct SegmentMeanGrad {
  static constexpr bool kReadsInput = false;
  template <typename T>
  static void apply(const SegmentColumn<T>& column, T g) {
    const T scaled = g / static_cast<T>(column.count);
    for (sd::LongType k = 0; k < column.count; k++) column.out(k) = scaled;
  }
};

struct SegmentSqrtNGrad {
  static constexpr bool kReadsInput = false;
  template <typename T>
  static void apply(const SegmentColumn<T>& column, T g) {
    const T scaled = g / static_cast<T>(sd::math::sd_sqrt<double, double>(static_cast<double>(column.count)));
    for (sd::LongType k = 0; k < column.count; k++) column.out(k) = scaled;
  }
};

template <typename T, typename Grad>
static void segmentBackprop(NDArray* input, NDArray* indices, NDArray* gradOut, sd::LongType numOfClasses,
                            NDArray* output) {
  if (!segmentShapesAgree(input, indices, gradOut, numOfClasses) || !output->isSameShape(input)) {
    THROW_EXCEPTION("segment backprop: indices must hold one segment id per input row, gradOut must be "
                    "[number of segments, input.shape[1:]...] and the output must have the input's shape");
    return;
  }
  const SegmentMembers members = segmentMembers(indices, numOfClasses);
  NDArray* source = Grad::kReadsInput ? segmentOperandAs(input, output->dataType()) : input;
  NDArray* grad = segmentOperandAs(gradOut, output->dataType());
  const SegmentRows inRows = segmentRows(source);
  const SegmentRows gradRows = segmentRows(grad);
  const SegmentRows outRows = segmentRows(output);

  NDArray::preparePrimaryUse({output}, {source, grad});
  const T* x = Grad::kReadsInput ? source->bufferAsT<T>() : nullptr;
  const T* g = grad->bufferAsT<T>();
  T* z = output->bufferAsT<T>();
  const sd::LongType innerLength = static_cast<sd::LongType>(outRows.inner.size());
  const sd::LongType* xInner = inRows.inner.data();
  const sd::LongType* gInner = gradRows.inner.data();
  const sd::LongType* zInner = outRows.inner.data();
  const sd::LongType* begin = members.begin.data();
  const sd::LongType* order = members.order.data();

  // Each input row belongs to exactly one segment, so segments write disjoint output rows.
  auto func = PRAGMA_THREADS_FOR {
    for (auto segment = start; segment < stop; segment++) {
      const sd::LongType first = begin[segment];
      const sd::LongType count = begin[segment + 1] - first;
      if (count == 0) continue;
      const T* gRow = g + segment * gradRows.rowStride;
      for (sd::LongType j = 0; j < innerLength; j++) {
        const SegmentColumn<T> column{x == nullptr ? nullptr : x + xInner[j], z + zInner[j], inRows.rowStride,
                                      outRows.rowStride, order + first, count};
        Grad::apply(column, gRow[gInner[j]]);
      }
    }
  };
  samediff::Threads::parallel_tad(func, 0, numOfClasses);
  NDArray::registerPrimaryUse({output}, {source, grad});
  if (source != input) delete source;
  if (grad != gradOut) delete grad;
}

// -------------------------------------------------------------------------------------------------------------- //
// Sorted segment ops
// -------------------------------------------------------------------------------------------------------------- //
template <typename T>
static void segmentMaxFunctor_(NDArray* input, NDArray* indices, NDArray* output) {
  foldSegments<T, SegmentMaxFold>(input, indices, segmentRowCount(output), output, true);
}

template <typename T>
static void segmentMinFunctor_(NDArray* input, NDArray* indices, NDArray* output) {
  foldSegments<T, SegmentMinFold>(input, indices, segmentRowCount(output), output, true);
}

template <typename T>
static void segmentMeanFunctor_(NDArray* input, NDArray* indices, NDArray* output) {
  foldSegments<T, SegmentMeanFold>(input, indices, segmentRowCount(output), output, true);
}

template <typename T>
static void segmentSumFunctor_(NDArray* input, NDArray* indices, NDArray* output) {
  foldSegments<T, SegmentSumFold>(input, indices, segmentRowCount(output), output, true);
}

template <typename T>
static void segmentProdFunctor_(NDArray* input, NDArray* indices, NDArray* output) {
  foldSegments<T, SegmentProdFold>(input, indices, segmentRowCount(output), output, true);
}

void segmentMaxFunctor(sd::LaunchContext* context, NDArray* input, NDArray* indices, NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), segmentMaxFunctor_, (input, indices, output), SD_NUMERIC_TYPES);
}

void segmentMinFunctor(sd::LaunchContext* context, NDArray* input, NDArray* indices, NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), segmentMinFunctor_, (input, indices, output), SD_NUMERIC_TYPES);
}

void segmentMeanFunctor(sd::LaunchContext* context, NDArray* input, NDArray* indices, NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), segmentMeanFunctor_, (input, indices, output), SD_NUMERIC_TYPES);
}

void segmentSumFunctor(sd::LaunchContext* context, NDArray* input, NDArray* indices, NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), segmentSumFunctor_, (input, indices, output), SD_NUMERIC_TYPES);
}

void segmentProdFunctor(sd::LaunchContext* context, NDArray* input, NDArray* indices, NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), segmentProdFunctor_, (input, indices, output), SD_NUMERIC_TYPES);
}

bool segmentIndicesValidate(sd::LaunchContext* context, NDArray* indices, NDArray& expected, NDArray& output) {
  auto val = indices->e(0);
  for (sd::LongType e = 1; e < indices->lengthOf(); e++) {
    output = indices->e(e);
    if (val.e<sd::LongType>(0) > output.e<sd::LongType>(0)) return false;
    val = indices->e(e);
  }

  return true;
}

BUILD_SINGLE_TEMPLATE( void segmentProdFunctor_, (NDArray * input, NDArray* indices, NDArray* output),
                       SD_NUMERIC_TYPES);
BUILD_SINGLE_TEMPLATE( void segmentSumFunctor_, (NDArray * input, NDArray* indices, NDArray* output),
                       SD_NUMERIC_TYPES);
BUILD_SINGLE_TEMPLATE( void segmentMeanFunctor_, (NDArray * input, NDArray* indices, NDArray* output),
                       SD_NUMERIC_TYPES);
BUILD_SINGLE_TEMPLATE( void segmentMinFunctor_, (NDArray * input, NDArray* indices, NDArray* output),
                       SD_NUMERIC_TYPES);
BUILD_SINGLE_TEMPLATE( void segmentMaxFunctor_, (NDArray * input, NDArray* indices, NDArray* output),
                       SD_NUMERIC_TYPES);
// -------------------------------------------------------------------------------------------------------------- //
// Unsorted segment ops
// -------------------------------------------------------------------------------------------------------------- //

bool unsortedSegmentIndicesValidate(sd::LaunchContext* context, NDArray* indices, sd::LongType expected,
                                    sd::LongType& output) {
  sd::LongType val = indices->e<sd::LongType>(0);

  sd::LongType maxInd = indices->argMax();
  if (indices->e<sd::LongType>(maxInd) >= expected) {
    output = val;
    return false;
  }
  output = expected;
  return true;
}

template <typename T>
static void unsortedSegmentMaxFunctor_(NDArray* input, NDArray* indices, sd::LongType numOfClasses, NDArray* output) {
  foldSegments<T, SegmentMaxFold>(input, indices, numOfClasses, output, false);
}
void unsortedSegmentMaxFunctor(sd::LaunchContext* context, NDArray* input, NDArray* indices, sd::LongType numOfClasses,
                               NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), unsortedSegmentMaxFunctor_, (input, indices, numOfClasses, output),
                        SD_NUMERIC_TYPES);
}
BUILD_SINGLE_TEMPLATE( void unsortedSegmentMaxFunctor_,
                       (NDArray * input, NDArray* indices, sd::LongType numOfClasses, NDArray* output),
                       SD_NUMERIC_TYPES);

template <typename T>
static void unsortedSegmentMinFunctor_(NDArray* input, NDArray* indices, sd::LongType numOfClasses, NDArray* output) {
  foldSegments<T, SegmentMinFold>(input, indices, numOfClasses, output, false);
}
void unsortedSegmentMinFunctor(sd::LaunchContext* context, NDArray* input, NDArray* indices, sd::LongType numOfClasses,
                               NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), unsortedSegmentMinFunctor_, (input, indices, numOfClasses, output),
                        SD_NUMERIC_TYPES);
}

BUILD_SINGLE_TEMPLATE( void unsortedSegmentMinFunctor_,
                       (NDArray * input, NDArray* indices, sd::LongType numOfClasses, NDArray* output),
                       SD_NUMERIC_TYPES);

template <typename T>
static void unsortedSegmentMeanFunctor_(NDArray* input, NDArray* indices, sd::LongType numOfClasses, NDArray* output) {
  foldSegments<T, SegmentMeanFold>(input, indices, numOfClasses, output, false);
}

void unsortedSegmentMeanFunctor(sd::LaunchContext* context, NDArray* input, NDArray* indices, sd::LongType numOfClasses,
                                NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), unsortedSegmentMeanFunctor_, (input, indices, numOfClasses, output),
                        SD_FLOAT_TYPES);
}
BUILD_SINGLE_TEMPLATE( void unsortedSegmentMeanFunctor_,
                       (NDArray * input, NDArray* indices, sd::LongType numOfClasses, NDArray* output),
                       SD_FLOAT_TYPES);

template <typename T>
static void unsortedSegmentSumFunctor_(NDArray* input, NDArray* indices, sd::LongType numOfClasses, NDArray* output) {
  foldSegments<T, SegmentSumFold>(input, indices, numOfClasses, output, false);
}

void unsortedSegmentSumFunctor(sd::LaunchContext* context, NDArray* input, NDArray* indices, sd::LongType numOfClasses,
                               NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), unsortedSegmentSumFunctor_, (input, indices, numOfClasses, output),
                        SD_NUMERIC_TYPES);
}
BUILD_SINGLE_TEMPLATE( void unsortedSegmentSumFunctor_,
                       (NDArray * input, NDArray* indices, sd::LongType numOfClasses, NDArray* output),
                       SD_NUMERIC_TYPES);

template <typename T>
static void unsortedSegmentProdFunctor_(NDArray* input, NDArray* indices, sd::LongType numOfClasses, NDArray* output) {
  foldSegments<T, SegmentProdFold>(input, indices, numOfClasses, output, false);
}

void unsortedSegmentProdFunctor(sd::LaunchContext* context, NDArray* input, NDArray* indices, sd::LongType numOfClasses,
                                NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), unsortedSegmentProdFunctor_, (input, indices, numOfClasses, output),
                        SD_NUMERIC_TYPES);
}
BUILD_SINGLE_TEMPLATE( void unsortedSegmentProdFunctor_,
                       (NDArray * input, NDArray* indices, sd::LongType numOfClasses, NDArray* output),
                       SD_NUMERIC_TYPES);

template <typename T>
static void unsortedSegmentSqrtNFunctor_(NDArray* input, NDArray* indices, sd::LongType numOfClasses,
                                         NDArray* output) {
  foldSegments<T, SegmentSqrtNFold>(input, indices, numOfClasses, output, false);
}

void unsortedSegmentSqrtNFunctor(sd::LaunchContext* context, NDArray* input, NDArray* indices,
                                 sd::LongType numOfClasses, NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), unsortedSegmentSqrtNFunctor_, (input, indices, numOfClasses, output),
                        SD_FLOAT_TYPES);
}
BUILD_SINGLE_TEMPLATE( void unsortedSegmentSqrtNFunctor_,
                       (NDArray * input, NDArray* indices, sd::LongType numOfClasses, NDArray* output),
                       SD_FLOAT_TYPES);

// -------------------------------------------------------------------------------------------------------------- //
// Backpropagate ops helpers. A sorted op's segment count is gradOut's row count.
// -------------------------------------------------------------------------------------------------------------- //
template <typename T>
static void segmentMaxBackprop_(NDArray* input, NDArray* indices, NDArray* gradOut, sd::LongType numOfClasses,
                                NDArray* output) {
  segmentBackprop<T, SegmentExtremumGrad<SegmentMaxFold>>(input, indices, gradOut, numOfClasses, output);
}

template <typename T>
static void segmentMinBackprop_(NDArray* input, NDArray* indices, NDArray* gradOut, sd::LongType numOfClasses,
                                NDArray* output) {
  segmentBackprop<T, SegmentExtremumGrad<SegmentMinFold>>(input, indices, gradOut, numOfClasses, output);
}

template <typename T>
static void segmentProdBackprop_(NDArray* input, NDArray* indices, NDArray* gradOut, sd::LongType numOfClasses,
                                 NDArray* output) {
  segmentBackprop<T, SegmentProdGrad>(input, indices, gradOut, numOfClasses, output);
}

template <typename T>
static void segmentSumBackprop_(NDArray* input, NDArray* indices, NDArray* gradOut, sd::LongType numOfClasses,
                                NDArray* output) {
  segmentBackprop<T, SegmentSumGrad>(input, indices, gradOut, numOfClasses, output);
}

template <typename T>
static void segmentMeanBackprop_(NDArray* input, NDArray* indices, NDArray* gradOut, sd::LongType numOfClasses,
                                 NDArray* output) {
  segmentBackprop<T, SegmentMeanGrad>(input, indices, gradOut, numOfClasses, output);
}

template <typename T>
static void segmentSqrtNBackprop_(NDArray* input, NDArray* indices, NDArray* gradOut, sd::LongType numOfClasses,
                                  NDArray* output) {
  segmentBackprop<T, SegmentSqrtNGrad>(input, indices, gradOut, numOfClasses, output);
}

BUILD_SINGLE_TEMPLATE( void segmentMaxBackprop_,
                       (NDArray * input, NDArray* indices, NDArray* gradOut, sd::LongType numOfClasses,
                           NDArray* output),
                       SD_NUMERIC_TYPES);
BUILD_SINGLE_TEMPLATE( void segmentMinBackprop_,
                       (NDArray * input, NDArray* indices, NDArray* gradOut, sd::LongType numOfClasses,
                           NDArray* output),
                       SD_NUMERIC_TYPES);
BUILD_SINGLE_TEMPLATE( void segmentProdBackprop_,
                       (NDArray * input, NDArray* indices, NDArray* gradOut, sd::LongType numOfClasses,
                           NDArray* output),
                       SD_FLOAT_TYPES);
BUILD_SINGLE_TEMPLATE( void segmentSumBackprop_,
                       (NDArray * input, NDArray* indices, NDArray* gradOut, sd::LongType numOfClasses,
                           NDArray* output),
                       SD_FLOAT_TYPES);
BUILD_SINGLE_TEMPLATE( void segmentMeanBackprop_,
                       (NDArray * input, NDArray* indices, NDArray* gradOut, sd::LongType numOfClasses,
                           NDArray* output),
                       SD_FLOAT_TYPES);
BUILD_SINGLE_TEMPLATE( void segmentSqrtNBackprop_,
                       (NDArray * input, NDArray* indices, NDArray* gradOut, sd::LongType numOfClasses,
                           NDArray* output),
                       SD_FLOAT_TYPES);

sd::Status segmentMaxFunctorBP(sd::LaunchContext* context, NDArray* input, NDArray* indices, NDArray* gradOut,
                               NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), segmentMaxBackprop_,
                        (input, indices, gradOut, segmentRowCount(gradOut), output), SD_NUMERIC_TYPES);
  return sd::Status::OK;
}

sd::Status segmentMinFunctorBP(sd::LaunchContext* context, NDArray* input, NDArray* indices, NDArray* gradOut,
                               NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), segmentMinBackprop_,
                        (input, indices, gradOut, segmentRowCount(gradOut), output), SD_NUMERIC_TYPES);
  return sd::Status::OK;
}

sd::Status segmentMeanFunctorBP(sd::LaunchContext* context, NDArray* input, NDArray* indices, NDArray* gradOut,
                                NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), segmentMeanBackprop_,
                        (input, indices, gradOut, segmentRowCount(gradOut), output), SD_FLOAT_TYPES);
  return sd::Status::OK;
}

sd::Status segmentSumFunctorBP(sd::LaunchContext* context, NDArray* input, NDArray* indices, NDArray* gradOut,
                               NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), segmentSumBackprop_,
                        (input, indices, gradOut, segmentRowCount(gradOut), output), SD_FLOAT_TYPES);
  return sd::Status::OK;
}

sd::Status segmentProdFunctorBP(sd::LaunchContext* context, NDArray* input, NDArray* indices, NDArray* gradOut,
                                NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), segmentProdBackprop_,
                        (input, indices, gradOut, segmentRowCount(gradOut), output), SD_FLOAT_TYPES);
  return sd::Status::OK;
}

sd::Status unsortedSegmentMaxFunctorBP(sd::LaunchContext* context, NDArray* input, NDArray* indices, NDArray* gradOut,
                                       sd::LongType numOfClasses, NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), segmentMaxBackprop_, (input, indices, gradOut, numOfClasses, output),
                        SD_NUMERIC_TYPES);
  return sd::Status::OK;
}

sd::Status unsortedSegmentMinFunctorBP(sd::LaunchContext* context, NDArray* input, NDArray* indices, NDArray* gradOut,
                                       sd::LongType numOfClasses, NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), segmentMinBackprop_, (input, indices, gradOut, numOfClasses, output),
                        SD_NUMERIC_TYPES);
  return sd::Status::OK;
}

sd::Status unsortedSegmentMeanFunctorBP(sd::LaunchContext* context, NDArray* input, NDArray* indices, NDArray* gradOut,
                                        sd::LongType numOfClasses, NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), segmentMeanBackprop_, (input, indices, gradOut, numOfClasses, output),
                        SD_FLOAT_TYPES);
  return sd::Status::OK;
}

sd::Status unsortedSegmentSumFunctorBP(sd::LaunchContext* context, NDArray* input, NDArray* indices, NDArray* gradOut,
                                       sd::LongType numOfClasses, NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), segmentSumBackprop_, (input, indices, gradOut, numOfClasses, output),
                        SD_FLOAT_TYPES);
  return sd::Status::OK;
}

sd::Status unsortedSegmentProdFunctorBP(sd::LaunchContext* context, NDArray* input, NDArray* indices, NDArray* gradOut,
                                        sd::LongType numOfClasses, NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), segmentProdBackprop_, (input, indices, gradOut, numOfClasses, output),
                        SD_FLOAT_TYPES);
  return sd::Status::OK;
}

sd::Status unsortedSegmentSqrtNFunctorBP(sd::LaunchContext* context, NDArray* input, NDArray* indices, NDArray* gradOut,
                                         sd::LongType numOfClasses, NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), segmentSqrtNBackprop_, (input, indices, gradOut, numOfClasses, output),
                        SD_FLOAT_TYPES);
  return sd::Status::OK;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
