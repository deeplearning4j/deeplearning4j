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

#ifndef LIBND4J_KERNELSPEC_VENDORTENSORLAYOUT_H
#define LIBND4J_KERNELSPEC_VENDORTENSORLAYOUT_H

#include <array/DataType.h>
#include <system/common.h>

#include <cstddef>
#include <cstdint>
#include <vector>

// The one description of how an NDArray's elements sit in memory, as every
// vendor delegation helper (oneDNN, ACL, Accelerate, cuDNN, MIOpen, MPS) needs
// it to build its own tensor descriptor. Computed once from the shape info;
// host only, no vendor SDK.
//
// Addressing. Element (c0 .. cR-1) lives at
//   base + sum_i c_i * strides[i]      (elements)
// where `base` is NDArray::buffer() / specialBuffer() -- ALREADY shifted by the
// view offset. A helper that hands buffer() to a vendor therefore describes the
// tensor with first-element offset 0; `elementOffset` (the view offset from
// the allocation base, NDArray::offset()) is only for a vendor that imports
// the allocation base itself (ACL's padded-buffer import). Never add both.
//
// THE SIZE-1-AXIS RULE (stated once, for every vendor). An axis of size 1 is
// only ever addressed with coordinate 0, so its stride never contributes to
// any address: two layouts that differ only in size-1-axis strides address
// exactly the same bytes. Every predicate below therefore IGNORES the stride
// of a size-1 axis (a size-1 axis may carry any stride, including 0 or a
// value that does not continue the dense chain). This is the native-correct
// rule: the native kernels address views through INDEX2COORDS/COORDS2INDEX,
// where a size-1 axis contributes 0 regardless of its stride, so a vendor
// that rejected such a view would decline a layout native reads identically.
// Vendors differ only in what they ACCEPT in a descriptor (cuDNN, oneDNN,
// Accelerate and MPS take any value; MIOpen and ACL assume the dense chain on
// every axis), so the strides a helper hands to a vendor are `vendorStrides`:
// the real strides with every size-1 axis rewritten to the value the dense
// chain of its order implies at that position (C order: product of the inner
// sizes times the inner stride; innermost size-1 axis: 1). A vendor
// descriptor built from vendorStrides is valid for every vendor and addresses
// the same bytes as the real strides.
//
// Zero strides (a size>1 axis with stride 0, i.e. a broadcast view) and
// negative strides are representable here but are declined by admission
// (VendorAdmission.h) unless a rule explicitly permits them for inputs: a
// vendor writing through a zero-stride output races on one element, and no
// vendor helper here takes negative strides.

namespace sd {
namespace kernelspec {

// The checked low/high element reach of one shape/strides pair alone (ADR-0141
// "One strided element address"): element (c0 .. cR-1), c_i in [0, shape[i]),
// addresses base + sum_i c_i * strides[i]; `low` is that sum's minimum (every
// negative-stride axis at its top coordinate), `high` its maximum (every
// non-negative-stride axis at its top coordinate). A size-1 axis never
// contributes (the VendorTensorLayout.h size-1-axis rule): its stride is
// ignored regardless of value. Both the CPU-MLIR lane's argumentBase hook
// (constant(-low), CpuKernelExprLane.cpp) and FusedKernelAbi's host-side
// pointer bias (minimum, FusedKernelAbi.cpp) read the SAME `low` from this one
// computation instead of two private sums that could drift apart.
struct StridedSpan {
  LongType low = 0;
  LongType high = 0;
  // false when any per-axis multiply or running accumulation would overflow
  // a LongType; `low` / `high` are then 0 and must not be read.
  bool valid = true;
};

// Checked: an empty `shape` (or a `shape` whose size differs from `strides`)
// answers {0, 0, true} / {0, 0, false} respectively; every size-1 axis is
// ignored; overflow anywhere answers valid = false.
StridedSpan stridedSpanOf(const std::vector<LongType>& shape, const std::vector<LongType>& strides);

struct VendorTensorLayout {
  DataType type = DataType::UNKNOWN;
  char order = 'c';                 // the ordering flag (descriptive only; predicates read strides)
  int rank = 0;
  std::vector<LongType> dims;       // logical sizes, outermost first
  std::vector<LongType> strides;    // element strides as stored in the shape info
  std::vector<LongType> vendorStrides;  // strides with size-1 axes normalized (see the rule above)
  LongType elementOffset = 0;       // view offset (elements) from the allocation base; NDArray::buffer() already applies it
  LongType length = 0;              // number of logical elements
  // Elements spanned from the lowest to the highest addressed element, plus
  // one: 1 + sum over size>1 axes of (dim - 1) * |stride|. 0 when empty. A
  // dense tensor has extent == length; a stepped view has extent > length; a
  // broadcast view has extent < length.
  LongType extent = 0;
  size_t elementBytes = 0;
  bool empty = false;

  // From a bound NDArray: vendorTensorLayoutOf (VendorTensorLayoutSlot.h).
  // From a shape info alone (elementOffset 0).
  static VendorTensorLayout fromShapeInfo(const LongType* shapeInfo);

  size_t extentBytes() const { return static_cast<size_t>(extent) * elementBytes; }

  // Canonical dense strides for `order` ('c' or 'f') over every size>1 axis.
  bool isDense(char denseOrder) const;
  bool isDenseC() const { return isDense('c'); }
  bool isDenseF() const { return isDense('f'); }
  // Dense in the array's own ordering flag.
  bool isDenseOwnOrder() const { return isDense(order); }
  // Dense in either order (a gap-free buffer whose linear walk is a C or an F
  // traversal; only for element-wise maps where traversal order is irrelevant
  // and every operand shares it).
  bool isDenseAnyOrder() const { return isDenseC() || isDenseF(); }

  // A size>1 axis with stride 0.
  bool hasZeroStride() const;
  // A size>1 axis with a negative stride.
  bool hasNegativeStride() const;
  // The innermost size>1 axis in C order (the last logical axis that is not
  // size 1) has element stride 1; vacuously true when every axis is size 1.
  // ACL and vector-load vendors need this (their X dimension is contiguous).
  bool unitInnerStrideC() const;
  // Every dim and every vendorStride fits a signed 32-bit int (cuDNN, MIOpen
  // and MPS descriptors take int).
  bool stridesFitInt32() const;
  // The largest |vendorStride| * elementBytes and every dim fit `limit`
  // (ACL's Strides / TensorShape hold uint32 bytes / elements).
  bool byteStridesFit(uint64_t limit) const;
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_VENDORTENSORLAYOUT_H
