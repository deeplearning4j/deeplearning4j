/* ****************************************************************************
 *
 * Copyright (c) 2026 Contributors
 *
 * SPDX-License-Identifier: Apache-2.0
 * ****************************************************************************/

#ifndef LIBND4J_ARRAY_BYTE_OVERLAP_H
#define LIBND4J_ARRAY_BYTE_OVERLAP_H

// How the bytes two arrays address relate (ADR-0141 "A written input and an output"). The one rule native helpers
// (gated_delta_rule's stateIn / stateOut storage contract), every compiled lane's eager bind refusal and the DSP seal
// check (graph/WrittenInputOverlap.h) ask. Every read is a field read -- DataBuffer::primary / special,
// NDArray::offset, the shape info -- so it never syncs, never touches a device and may run inside a graph capture.

#include <array/DataBuffer.h>
#include <array/NDArray.h>
#include <system/common.h>

#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace sd {

enum class ArrayByteOverlap : uint8_t {
  DISJOINT = 0,  // no byte in common (spans apart, or every element of each in a residue the other never holds)
  IN_PLACE,      // the same view: one allocation, one first element, one shape, one byte stride per axis of extent > 1,
                 // one element width
  MAY_OVERLAP    // anything else whose spans meet
};

inline const char* arrayByteOverlapName(ArrayByteOverlap overlap) {
  switch (overlap) {
    case ArrayByteOverlap::DISJOINT: return "DISJOINT";
    case ArrayByteOverlap::IN_PLACE: return "IN_PLACE";
    case ArrayByteOverlap::MAY_OVERLAP: return "MAY_OVERLAP";
  }
  return "UNKNOWN";
}

namespace array_byte_overlap {

// One array's bytes in one address space, every position relative to the buffer's own pointer there.
struct ByteLayout {
  uintptr_t root = 0;                 // the buffer's pointer in the compared space (its allocation identity)
  intptr_t first = 0;                 // byte position of the all-zero coordinate
  intptr_t lo = 0;                    // lowest byte the view addresses
  intptr_t hi = 0;                    // one past the highest
  intptr_t width = 0;                 // bytes per element (a string array: its whole buffer, one element)
  std::vector<LongType> extents;      // every axis
  std::vector<intptr_t> byteStrides;  // every axis, in bytes; 0 on an axis of extent <= 1
};

inline ByteLayout layoutOf(NDArray* array, bool primarySpace) {
  ByteLayout layout;
  DataBuffer* buffer = array->dataBuffer();
  layout.root = reinterpret_cast<uintptr_t>(primarySpace ? buffer->primary() : buffer->special());
  if (array->isS()) {
    // A string array's offsets and payload share one buffer: its whole length is the span.
    layout.width = static_cast<intptr_t>(buffer->getLenInBytes());
    layout.hi = layout.width;
    return layout;
  }
  layout.width = static_cast<intptr_t>(array->sizeOfT());
  // NDArray::offset() counts elements (NDArray::buffer() is primary + offset * sizeOfT()).
  layout.first = static_cast<intptr_t>(array->offset()) * layout.width;
  layout.lo = layout.first;
  layout.hi = layout.first + layout.width;
  const int rank = array->rankOf();
  const LongType* shape = array->shapeOf();
  const LongType* strides = array->stridesOf();
  for (int axis = 0; axis < rank; ++axis) {
    const intptr_t stride = static_cast<intptr_t>(strides[axis]) * layout.width;
    layout.extents.push_back(shape[axis]);
    // A size-1 axis is only ever addressed at coordinate 0: its stride is incidental, so two views differing only
    // there are the same view.
    layout.byteStrides.push_back(shape[axis] > 1 ? stride : 0);
    if (shape[axis] <= 1) continue;
    const intptr_t reach = static_cast<intptr_t>(shape[axis] - 1) * stride;
    if (reach < 0) layout.lo += reach;
    else layout.hi += reach;
  }
  return layout;
}

inline intptr_t strideGcd(const ByteLayout& a, const ByteLayout& b) {
  intptr_t g = 0;
  for (const ByteLayout* layout : {&a, &b})
    for (size_t axis = 0; axis < layout->extents.size(); ++axis)
      if (layout->extents[axis] > 1) g = std::gcd(g, std::abs(layout->byteStrides[axis]));
  return g;
}

}  // namespace array_byte_overlap

// The relation of `a`'s bytes to `b`'s, compared in the address space both hold, the host one first. There a buffer
// pointer is the allocation's identity; on the host and under CUDA it is also an address, so arrays over two pointers
// are compared by their absolute spans (a Java view handed to native over its own shifted pointer is found inside the
// allocation it views). A Vulkan special pointer is an identity only (never arithmetic: DataBuffer::specialAtOffset
// ignores the offset), so special-only arrays over two identities are two allocations. Arrays holding no common space
// are two allocations. Within one span:
//   the same view                                    IN_PLACE
//   g = gcd of the byte strides of every axis of extent > 1, over both arrays; d = (firstB - firstA) mod g:
//   g > 0, widthA <= d and d + widthB <= g           DISJOINT -- every element of A starts at firstA (mod g) and holds
//                                                    residues [0, widthA), every element of B holds [d, d + widthB),
//                                                    and the two never meet (a FLOAT buffer's even and odd columns:
//                                                    g = 8, d = 4)
//   anything else                                    MAY_OVERLAP
// The residue test is sufficient, not necessary: a disjoint pair it cannot prove (two interleavings of different
// periods) is MAY_OVERLAP. An empty array addresses no byte.
inline ArrayByteOverlap classifyArrayByteOverlap(NDArray* a, NDArray* b) {
  using array_byte_overlap::ByteLayout;
  if (a == nullptr || b == nullptr || a->isEmpty() || b->isEmpty()) return ArrayByteOverlap::DISJOINT;
  DataBuffer* bufferA = a->dataBuffer();
  DataBuffer* bufferB = b->dataBuffer();
  if (bufferA == nullptr || bufferB == nullptr) return ArrayByteOverlap::DISJOINT;
  bool primarySpace = false;
  if (bufferA->primary() != nullptr && bufferB->primary() != nullptr) primarySpace = true;
  else if (bufferA->special() == nullptr || bufferB->special() == nullptr) return ArrayByteOverlap::DISJOINT;
  const ByteLayout la = array_byte_overlap::layoutOf(a, primarySpace);
  ByteLayout lb = array_byte_overlap::layoutOf(b, primarySpace);
#if defined(SD_VULKAN)
  const bool addressed = primarySpace;
#else
  const bool addressed = true;
#endif
  if (la.root != lb.root) {
    if (!addressed) return ArrayByteOverlap::DISJOINT;
    // One frame: B's positions relative to A's root.
    const intptr_t shift = static_cast<intptr_t>(lb.root - la.root);
    lb.first += shift;
    lb.lo += shift;
    lb.hi += shift;
  }
  if (la.hi <= lb.lo || lb.hi <= la.lo) return ArrayByteOverlap::DISJOINT;
  if (a->isS() != b->isS()) return ArrayByteOverlap::MAY_OVERLAP;
  if (la.first == lb.first && la.width == lb.width && la.extents == lb.extents && la.byteStrides == lb.byteStrides)
    return ArrayByteOverlap::IN_PLACE;
  if (a->isS()) return ArrayByteOverlap::MAY_OVERLAP;
  const intptr_t g = array_byte_overlap::strideGcd(la, lb);
  if (g <= 0) return ArrayByteOverlap::MAY_OVERLAP;
  intptr_t d = (lb.first - la.first) % g;
  if (d < 0) d += g;
  return la.width <= d && d + lb.width <= g ? ArrayByteOverlap::DISJOINT : ArrayByteOverlap::MAY_OVERLAP;
}

// One array's identity for a refusal message: its buffer pointers, element offset, shape and strides.
inline std::string describeOverlapOperand(NDArray* array) {
  std::ostringstream text;
  DataBuffer* buffer = array == nullptr ? nullptr : array->dataBuffer();
  text << "buffer{primary=" << (buffer == nullptr ? nullptr : buffer->primary())
       << " special=" << (buffer == nullptr ? nullptr : buffer->special()) << "}";
  if (array != nullptr && !array->isEmpty()) {
    text << " offset=" << array->offset() << " shape=[";
    for (int axis = 0; axis < array->rankOf(); ++axis) text << (axis == 0 ? "" : ",") << array->shapeOf()[axis];
    text << "] strides=[";
    for (int axis = 0; axis < array->rankOf(); ++axis) text << (axis == 0 ? "" : ",") << array->stridesOf()[axis];
    text << "]";
  }
  return text.str();
}

}  // namespace sd

#endif  // LIBND4J_ARRAY_BYTE_OVERLAP_H
