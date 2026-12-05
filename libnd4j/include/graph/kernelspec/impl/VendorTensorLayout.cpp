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

#include <array/ArrayOptions.h>
#include <array/DataTypeUtils.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <helpers/shape.h>
#include <helpers/ShapeUtils.h>

#include <cstdlib>
#include <limits>

namespace sd {
namespace kernelspec {

namespace {

LongType magnitude(LongType value) { return value < 0 ? -value : value; }

constexpr LongType kLongMax = std::numeric_limits<LongType>::max();
constexpr LongType kLongMin = std::numeric_limits<LongType>::min();

// `a` + `b`, checked.
bool checkedAdd(LongType a, LongType b, LongType& result) {
  if (b > 0 && a > kLongMax - b) return false;
  if (b < 0 && a < kLongMin - b) return false;
  result = a + b;
  return true;
}

// `a` - `b`, checked; written without negating `b` (UB when `b` ==
// numeric_limits<LongType>::min()).
bool checkedSubtract(LongType a, LongType b, LongType& result) {
  if (b >= 0) {
    if (a < kLongMin + b) return false;
  } else {
    if (a > kLongMax + b) return false;
  }
  result = a - b;
  return true;
}

// The size-1-axis rule (VendorTensorLayout.h): a size-1 axis takes the value
// the dense chain of the array's order implies at its position. Real strides
// of every size>1 axis are kept as they are.
void normalizeSizeOneStrides(VendorTensorLayout& layout) {
  layout.vendorStrides = layout.strides;
  const int rank = layout.rank;
  if (layout.order == 'f') {
    for (int i = 0; i < rank; ++i)
      if (layout.dims[i] == 1) layout.vendorStrides[i] = i == 0 ? 1 : layout.vendorStrides[i - 1] * layout.dims[i - 1];
  } else {
    for (int i = rank - 1; i >= 0; --i)
      if (layout.dims[i] == 1)
        layout.vendorStrides[i] = i == rank - 1 ? 1 : layout.vendorStrides[i + 1] * layout.dims[i + 1];
  }
}

}  // namespace

StridedSpan stridedSpanOf(const std::vector<LongType>& shape, const std::vector<LongType>& strides) {
  StridedSpan span;
  if (shape.empty()) return span;  // {0, 0, true}: an empty shape addresses nothing.
  if (shape.size() != strides.size()) {
    span.valid = false;
    return span;
  }
  // The one strided-reach computation (ShapeUtils::stridedReach): the size-1-axis rule
  // (VendorTensorLayout.h) and zero strides contribute nothing; an overflow is invalid.
  span.valid = ShapeUtils::stridedReach(static_cast<int>(shape.size()), shape.data(), strides.data(), span.low,
                                        span.high);
  return span;
}

VendorTensorLayout VendorTensorLayout::fromShapeInfo(const LongType* shapeInfo) {
  VendorTensorLayout layout;
  if (shapeInfo == nullptr) return layout;
  auto* info = const_cast<LongType*>(shapeInfo);
  layout.type = ArrayOptions::dataType(info);
  layout.order = shape::order(info);
  layout.rank = static_cast<int>(shape::rank(info));
  layout.empty = shape::isEmptyConst(info);
  layout.elementBytes = layout.type == DataType::UNKNOWN ? 0 : DataTypeUtils::sizeOfElement(layout.type);
  const LongType* shapeOf = shape::shapeOf(info);
  const LongType* strideOf = shape::stride(info);
  layout.dims.assign(shapeOf, shapeOf + layout.rank);
  layout.strides.assign(strideOf, strideOf + layout.rank);
  layout.length = 1;
  for (int i = 0; i < layout.rank; ++i) layout.length *= layout.dims[i];
  if (layout.empty) layout.length = 0;
  normalizeSizeOneStrides(layout);
  if (layout.length == 0) {
    layout.extent = 0;
  } else {
    // extent = high - low + 1 (stridedSpanOf's checked span over the real,
    // not vendor-normalized, strides -- the size-1-axis rule ignores their
    // stride either way). Fail closed on overflow: every extent consumer
    // (byteStridesFit) compares against a limit, so an unrepresentable span
    // must read as "exceeds it," never as a wrapped, falsely small value.
    const StridedSpan reach = stridedSpanOf(layout.dims, layout.strides);
    LongType spread = 0;
    if (!reach.valid || !checkedSubtract(reach.high, reach.low, spread) || !checkedAdd(spread, 1, layout.extent))
      layout.extent = kLongMax;
  }
  return layout;
}

bool VendorTensorLayout::isDense(char denseOrder) const {
  LongType expected = 1;
  if (denseOrder == 'f') {
    for (int i = 0; i < rank; ++i) {
      if (dims[i] == 1) continue;
      if (strides[i] != expected) return false;
      expected *= dims[i];
    }
  } else {
    for (int i = rank - 1; i >= 0; --i) {
      if (dims[i] == 1) continue;
      if (strides[i] != expected) return false;
      expected *= dims[i];
    }
  }
  return true;
}

bool VendorTensorLayout::hasZeroStride() const {
  for (int i = 0; i < rank; ++i)
    if (dims[i] > 1 && strides[i] == 0) return true;
  return false;
}

bool VendorTensorLayout::hasNegativeStride() const {
  for (int i = 0; i < rank; ++i)
    if (dims[i] > 1 && strides[i] < 0) return true;
  return false;
}

bool VendorTensorLayout::unitInnerStrideC() const {
  for (int i = rank - 1; i >= 0; --i)
    if (dims[i] > 1) return strides[i] == 1;
  return true;
}

bool VendorTensorLayout::stridesFitInt32() const {
  constexpr LongType kMax = std::numeric_limits<int32_t>::max();
  for (int i = 0; i < rank; ++i)
    if (dims[i] > kMax || magnitude(vendorStrides[i]) > kMax) return false;
  return true;
}

bool VendorTensorLayout::byteStridesFit(uint64_t limit) const {
  for (int i = 0; i < rank; ++i) {
    if (static_cast<uint64_t>(dims[i]) > limit) return false;
    const uint64_t stride = static_cast<uint64_t>(magnitude(vendorStrides[i]));
    if (elementBytes != 0 && stride > limit / elementBytes) return false;
  }
  return static_cast<uint64_t>(extent) <= (elementBytes == 0 ? limit : limit / elementBytes);
}

}  // namespace kernelspec
}  // namespace sd
