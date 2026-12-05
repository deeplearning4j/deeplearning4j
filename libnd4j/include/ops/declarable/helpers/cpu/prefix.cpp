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
// Prefix scan (cumsum / cumprod). Same contract as helpers/cuda/prefix.cu: scalar::Add or
// scalar::Multiply only; input X and output Z independent; accumulation in AccT =
// simdOps::AggregateType<Z> (FLOAT for HALF/BFLOAT16, Z otherwise), each X element converted into
// it by native's conversion rule (sd_cast: a float into an integer saturates, NaN -> 0), with one
// cast at the store; an empty `dims` list scans the whole array; x may alias z (each element is
// read before it is written).
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_cumsum) || NOT_EXCLUDED(OP_cumprod)

#include <helpers/shape.h>
#include <math/WrappingArithmetic.h>
#include <ops/declarable/helpers/prefix.h>
#include <ops/ops.h>
#include <types/saturating_cast.h>

namespace sd {
namespace ops {
namespace helpers {
template <typename X, typename Z>
static void prefix_(scalar::Ops op, const void* vx, sd::LongType const* xShapeInfo, void* vz,
                    sd::LongType const* zShapeInfo, bool exclusive, bool reverse) {
  // AggregateType<Z> in its wrapping arithmetic (math/WrappingArithmetic.h): an integer scan wraps modulo 2^32 / 2^64 in
  // the unsigned twin, never as a signed overflow, and each store narrows to Z as before. Float types are unchanged.
  // Each X element enters the accumulator through native's conversion (sd_cast into AggregateType<Z>): the scan is
  // Z's, whatever the input type, and an X == Z call converts exactly as the plain cast did.
  using AggT = typename simdOps::AggregateType<Z>::type;
  using AccT = sd::WrappingArithmeticOf<AggT>;
  const auto x = reinterpret_cast<const X*>(vx);
  auto z = reinterpret_cast<Z*>(vz);
  auto length = shape::length(xShapeInfo);

  AccT prevSum = op == scalar::Add ? static_cast<AccT>(0) : static_cast<AccT>(1);
  AccT sum = prevSum;

  LongType xCoords[SD_MAX_RANK];
  LongType zCoords[SD_MAX_RANK];
  LongType xOffset;
  LongType zOffset;

  sd::LongType xRank = shape::rank(xShapeInfo);
  sd::LongType zRank = shape::rank(zShapeInfo);
  sd::LongType *xShape = shape::shapeOf(xShapeInfo);
  sd::LongType *xStride = shape::stride(xShapeInfo);
  sd::LongType *zShape = shape::shapeOf(zShapeInfo);
  sd::LongType *zStride = shape::stride(zShapeInfo);


  if (reverse) {
    for (sd::LongType e = length - 1; e >= 0; --e) {
      INDEX2COORDS(e, xRank, xShape, xCoords);
      COORDS2INDEX(xRank, xStride, xCoords, xOffset);
      INDEX2COORDS(e, zRank, zShape, zCoords);
      COORDS2INDEX(zRank, zStride, zCoords, zOffset);

      const AccT value = static_cast<AccT>(sd::sd_cast<X, AggT>(x[xOffset]));
      sum = op == scalar::Add ? simdOps::Add<AccT, AccT, AccT>::op(sum, value)
                              : simdOps::Multiply<AccT, AccT, AccT>::op(sum, value);

      if (!exclusive) prevSum = sum;

      z[zOffset] = static_cast<Z>(prevSum);
      prevSum = sum;
    }
  } else {
    for (sd::LongType e = 0; e < length; e++) {
      INDEX2COORDS(e, xRank, xShape, xCoords);
      COORDS2INDEX(xRank, xStride, xCoords, xOffset);
      INDEX2COORDS(e, zRank, zShape, zCoords);
      COORDS2INDEX(zRank, zStride, zCoords, zOffset);

      const AccT value = static_cast<AccT>(sd::sd_cast<X, AggT>(x[xOffset]));
      sum = op == scalar::Add ? simdOps::Add<AccT, AccT, AccT>::op(sum, value)
                              : simdOps::Multiply<AccT, AccT, AccT>::op(sum, value);

      if (!exclusive) prevSum = sum;

      z[zOffset] = static_cast<Z>(prevSum);
      prevSum = sum;
    }
  }
}
template <typename X, typename Z>
static void prefix_(scalar::Ops op, NDArray* x, NDArray* z, const std::vector<LongType>& dims, bool exclusive,
                    bool reverse) {
  auto xTads = x->allTensorsAlongDimension(dims);
  auto zTads = z->allTensorsAlongDimension(dims);
  auto t = xTads.size();

  for (int e = 0; e < t; e++) {
    auto tx = xTads.at(e);
    auto tz = zTads.at(e);

    prefix_<X, Z>(op, tx->buffer(), tx->shapeInfo(), tz->buffer(), tz->shapeInfo(), exclusive, reverse);
  }
};

template <typename X, typename Z>
static void prefix_(scalar::Ops op, NDArray* x, NDArray* z, bool exclusive, bool reverse) {
  prefix_<X, Z>(op, x->buffer(), x->shapeInfo(), z->buffer(), z->shapeInfo(), exclusive, reverse);
};

// Raw-index logical offset into one operand of a cumprodBpScan line (see prefix_ above for
// the same INDEX2COORDS/COORDS2INDEX pattern; split out here since cumprodBpScan_ addresses
// three independent operands -- x, g, z -- at two different logical positions per step).
static SD_INLINE LongType cumprodBpOffset(LongType e, sd::LongType rank, const sd::LongType* shape,
                                          const sd::LongType* stride) {
  LongType coords[SD_MAX_RANK];
  LongType offset;
  INDEX2COORDS(e, rank, shape, coords);
  COORDS2INDEX(rank, stride, coords, offset);
  return offset;
}

// See prefix.h: cumprodBpScan computes cumprod_bp's gradient without ever dividing by x, by
// running the recurrence S[last]=g'[last], S[k]=g'[k]+x[next]*S[next] backward over the SAME
// scan order the forward op used. Walking that scan order backward means walking raw indices
// in the OPPOSITE direction of `reverse` (reverse=false scans raw indices low->high, so this
// loop walks high->low; reverse=true scans high->low, so this loop walks low->high); "next"
// is therefore the raw index this loop visited one iteration ago, which is why the running
// accumulator `sNext` (seeded by the first iteration, where there is no next) is enough --
// no separate pass or buffer is needed.
template <typename T>
static void cumprodBpScan_(const void* vx, const sd::LongType* xShapeInfo, const void* vg,
                           const sd::LongType* gShapeInfo, void* vz, const sd::LongType* zShapeInfo, bool exclusive,
                           bool reverse) {
  // The recurrence runs in AggregateType<T>'s wrapping arithmetic, as prefix_ does.
  using AccT = sd::WrappingArithmeticOf<typename simdOps::AggregateType<T>::type>;
  const auto x = reinterpret_cast<const T*>(vx);
  const auto g = reinterpret_cast<const T*>(vg);
  auto z = reinterpret_cast<T*>(vz);
  auto length = shape::length(xShapeInfo);

  sd::LongType xRank = shape::rank(xShapeInfo), gRank = shape::rank(gShapeInfo), zRank = shape::rank(zShapeInfo);
  sd::LongType *xShape = shape::shapeOf(xShapeInfo), *xStride = shape::stride(xShapeInfo);
  sd::LongType *gShape = shape::shapeOf(gShapeInfo), *gStride = shape::stride(gShapeInfo);
  sd::LongType *zShape = shape::shapeOf(zShapeInfo), *zStride = shape::stride(zShapeInfo);

  AccT sNext = static_cast<AccT>(0);
  bool haveNext = false;

  const LongType step = reverse ? 1 : -1;
  const LongType start = reverse ? 0 : length - 1;
  const LongType stop = reverse ? length : -1;  // exclusive bound, `e != stop` below

  for (LongType e = start; e != stop; e += step) {
    // haveNext (from the previous iteration) is exactly "nextE is a valid index": the very
    // first iteration (e == start) is the only one where nextE falls outside [0, length), and
    // every later iteration's nextE is the e some earlier iteration already visited.
    const LongType nextE = e - step;
    AccT gPrime;
    if (!exclusive) {
      gPrime = static_cast<AccT>(g[cumprodBpOffset(e, gRank, gShape, gStride)]);
    } else {
      gPrime = haveNext ? static_cast<AccT>(g[cumprodBpOffset(nextE, gRank, gShape, gStride)])
                        : static_cast<AccT>(0);
    }

    AccT sHere = gPrime;
    if (haveNext) {
      const AccT xNext = static_cast<AccT>(x[cumprodBpOffset(nextE, xRank, xShape, xStride)]);
      sHere = simdOps::Add<AccT, AccT, AccT>::op(gPrime, simdOps::Multiply<AccT, AccT, AccT>::op(xNext, sNext));
    }

    z[cumprodBpOffset(e, zRank, zShape, zStride)] = static_cast<T>(sHere);
    sNext = sHere;
    haveNext = true;
  }
}

template <typename T>
static void cumprodBpScan_(NDArray* x, NDArray* g, NDArray* z, const std::vector<LongType>& dims, bool exclusive,
                           bool reverse) {
  auto xTads = x->allTensorsAlongDimension(dims);
  auto gTads = g->allTensorsAlongDimension(dims);
  auto zTads = z->allTensorsAlongDimension(dims);
  auto t = xTads.size();

  for (int e = 0; e < t; e++) {
    auto tx = xTads.at(e);
    auto tg = gTads.at(e);
    auto tz = zTads.at(e);

    cumprodBpScan_<T>(tx->buffer(), tx->shapeInfo(), tg->buffer(), tg->shapeInfo(), tz->buffer(), tz->shapeInfo(),
                      exclusive, reverse);
  }
};

template <typename T>
static void cumprodBpScan_(NDArray* x, NDArray* g, NDArray* z, bool exclusive, bool reverse) {
  cumprodBpScan_<T>(x->buffer(), x->shapeInfo(), g->buffer(), g->shapeInfo(), z->buffer(), z->shapeInfo(), exclusive,
                    reverse);
};

static void cumprodBpScanValidate(NDArray* x, NDArray* g, NDArray* z) {
  if (x->dataType() != z->dataType() || g->dataType() != z->dataType())
    THROW_EXCEPTION("cumprodBpScan: x, gradOut and output must share one storage dtype");
  if (x->lengthOf() != z->lengthOf() || g->lengthOf() != z->lengthOf())
    THROW_EXCEPTION("cumprodBpScan: x, gradOut and output must have equal lengths");
}

void cumprodBpScan(sd::LaunchContext* context, NDArray* x, NDArray* g, NDArray* z, bool exclusive, bool reverse) {
  cumprodBpScanValidate(x, g, z);
  if (x->lengthOf() == 0) return;
  BUILD_SINGLE_SELECTOR(x->dataType(), cumprodBpScan_, (x, g, z, exclusive, reverse), SD_COMMON_TYPES);
}

void cumprodBpScan(sd::LaunchContext* context, NDArray* x, NDArray* g, NDArray* z,
                   const std::vector<sd::LongType>& dims, bool exclusive, bool reverse) {
  if (dims.empty() || x->rankOf() == 0) {
    cumprodBpScan(context, x, g, z, exclusive, reverse);
    return;
  }
  cumprodBpScanValidate(x, g, z);
  if (x->lengthOf() == 0) return;
  BUILD_SINGLE_SELECTOR(x->dataType(), cumprodBpScan_, (x, g, z, dims, exclusive, reverse), SD_COMMON_TYPES);
}

BUILD_SINGLE_TEMPLATE(void cumprodBpScan_,
                      (const void* vx, sd::LongType const* xShapeInfo, const void* vg,
                       sd::LongType const* gShapeInfo, void* vz, sd::LongType const* zShapeInfo, bool exclusive,
                       bool reverse),
                      SD_COMMON_TYPES);
BUILD_SINGLE_TEMPLATE(void cumprodBpScan_,
                      (NDArray* x, NDArray* g, NDArray* z, const std::vector<sd::LongType>& dims, bool exclusive,
                          bool reverse),
                      SD_COMMON_TYPES);
BUILD_SINGLE_TEMPLATE(void cumprodBpScan_,
                      (NDArray* x, NDArray* g, NDArray* z, bool exclusive, bool reverse), SD_COMMON_TYPES);

// The input and output types are independent: prefix_ converts each input element into the output's accumulator.
static void prefixValidate(scalar::Ops op, NDArray* x, NDArray* z) {
  if (op != scalar::Add && op != scalar::Multiply)
    THROW_EXCEPTION("prefix (cumsum/cumprod): only scalar::Add and scalar::Multiply scans are supported");
  if (x->lengthOf() != z->lengthOf())
    THROW_EXCEPTION("prefix (cumsum/cumprod): input and output lengths must be equal");
}

void prefix(sd::LaunchContext* context, scalar::Ops op, NDArray* x, NDArray* z, bool exclusive, bool reverse) {
  prefixValidate(op, x, z);
  if (x->lengthOf() == 0) return;
  BUILD_DOUBLE_SELECTOR(x->dataType(), z->dataType(), prefix_, (op, x, z, exclusive, reverse), SD_COMMON_TYPES,
                        SD_COMMON_TYPES);
}

void prefix(sd::LaunchContext* context, scalar::Ops op, NDArray* x, NDArray* z, const std::vector<sd::LongType>& dims,
            bool exclusive, bool reverse) {
  // No dimensions (or a scalar input): one scan over the whole array, as the whole-array overload.
  if (dims.empty() || x->rankOf() == 0) {
    prefix(context, op, x, z, exclusive, reverse);
    return;
  }
  prefixValidate(op, x, z);
  if (x->lengthOf() == 0) return;
  BUILD_DOUBLE_SELECTOR(x->dataType(), z->dataType(), prefix_, (op, x, z, dims, exclusive, reverse),
                        SD_COMMON_TYPES, SD_COMMON_TYPES);
}

BUILD_DOUBLE_TEMPLATE(void prefix_,
                      (scalar::Ops op, const void* vx, sd::LongType const* xShapeInfo, void* vz,
                       sd::LongType const* zShapeInfo, bool exclusive, bool reverse),
                      SD_COMMON_TYPES, SD_COMMON_TYPES);
BUILD_DOUBLE_TEMPLATE(void prefix_,
                      (scalar::Ops op, NDArray* x, NDArray* z, const std::vector<sd::LongType>& dims, bool exclusive,
                       bool reverse),
                      SD_COMMON_TYPES, SD_COMMON_TYPES);
BUILD_DOUBLE_TEMPLATE(void prefix_, (scalar::Ops op, NDArray* x, NDArray* z, bool exclusive, bool reverse),
                      SD_COMMON_TYPES, SD_COMMON_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
