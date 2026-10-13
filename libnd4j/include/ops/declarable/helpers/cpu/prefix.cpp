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
// scalar::Multiply only; accumulation in AccT = simdOps::AggregateType<T> (FLOAT for
// HALF/BFLOAT16, T otherwise) with one cast at the store; an empty `dims` list scans the whole
// array; x may alias z (each element is read before it is written).
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_cumsum) || NOT_EXCLUDED(OP_cumprod)

#include <helpers/shape.h>
#include <ops/declarable/helpers/prefix.h>
#include <ops/ops.h>

namespace sd {
namespace ops {
namespace helpers {
template <typename T>
static void prefix_(scalar::Ops op, const void* vx, sd::LongType const* xShapeInfo, void* vz,
                    sd::LongType const* zShapeInfo, bool exclusive, bool reverse) {
  using AccT = typename simdOps::AggregateType<T>::type;
  const auto x = reinterpret_cast<const T*>(vx);
  auto z = reinterpret_cast<T*>(vz);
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

      const AccT value = static_cast<AccT>(x[xOffset]);
      sum = op == scalar::Add ? simdOps::Add<AccT, AccT, AccT>::op(sum, value)
                              : simdOps::Multiply<AccT, AccT, AccT>::op(sum, value);

      if (!exclusive) prevSum = sum;

      z[zOffset] = static_cast<T>(prevSum);
      prevSum = sum;
    }
  } else {
    for (sd::LongType e = 0; e < length; e++) {
      INDEX2COORDS(e, xRank, xShape, xCoords);
      COORDS2INDEX(xRank, xStride, xCoords, xOffset);
      INDEX2COORDS(e, zRank, zShape, zCoords);
      COORDS2INDEX(zRank, zStride, zCoords, zOffset);

      const AccT value = static_cast<AccT>(x[xOffset]);
      sum = op == scalar::Add ? simdOps::Add<AccT, AccT, AccT>::op(sum, value)
                              : simdOps::Multiply<AccT, AccT, AccT>::op(sum, value);

      if (!exclusive) prevSum = sum;

      z[zOffset] = static_cast<T>(prevSum);
      prevSum = sum;
    }
  }
}
template <typename T>
static void prefix_(scalar::Ops op, NDArray* x, NDArray* z, const std::vector<LongType>& dims, bool exclusive,
                    bool reverse) {
  auto xTads = x->allTensorsAlongDimension(dims);
  auto zTads = z->allTensorsAlongDimension(dims);
  auto t = xTads.size();

  for (int e = 0; e < t; e++) {
    auto tx = xTads.at(e);
    auto tz = zTads.at(e);

    prefix_<T>(op, tx->buffer(), tx->shapeInfo(), tz->buffer(), tz->shapeInfo(), exclusive, reverse);
  }
};

template <typename T>
static void prefix_(scalar::Ops op, NDArray* x, NDArray* z, bool exclusive, bool reverse) {
  prefix_<T>(op, x->buffer(), x->shapeInfo(), z->buffer(), z->shapeInfo(), exclusive, reverse);
};

static void prefixValidate(scalar::Ops op, NDArray* x, NDArray* z) {
  if (op != scalar::Add && op != scalar::Multiply)
    THROW_EXCEPTION("prefix (cumsum/cumprod): only scalar::Add and scalar::Multiply scans are supported");
  if (x->dataType() != z->dataType())
    THROW_EXCEPTION("prefix (cumsum/cumprod): input and output data types must be equal");
  if (x->lengthOf() != z->lengthOf())
    THROW_EXCEPTION("prefix (cumsum/cumprod): input and output lengths must be equal");
}

void prefix(sd::LaunchContext* context, scalar::Ops op, NDArray* x, NDArray* z, bool exclusive, bool reverse) {
  prefixValidate(op, x, z);
  if (x->lengthOf() == 0) return;
  BUILD_SINGLE_SELECTOR(x->dataType(), prefix_, (op, x, z, exclusive, reverse), SD_COMMON_TYPES);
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
  BUILD_SINGLE_SELECTOR(x->dataType(), prefix_, (op, x, z, dims, exclusive, reverse), SD_COMMON_TYPES);
}

BUILD_SINGLE_TEMPLATE( void prefix_,
                      (scalar::Ops op, const void* vx, sd::LongType const* xShapeInfo, void* vz,
                          sd::LongType const* zShapeInfo, bool exclusive, bool reverse),
                      SD_COMMON_TYPES);
BUILD_SINGLE_TEMPLATE( void prefix_,
                      (scalar::Ops op, NDArray* x, NDArray* z, const std::vector<sd::LongType>& dims, bool exclusive,
                          bool reverse),
                      SD_COMMON_TYPES);
BUILD_SINGLE_TEMPLATE( void prefix_,
                      (scalar::Ops op, NDArray* x, NDArray* z, bool exclusive, bool reverse), SD_COMMON_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
