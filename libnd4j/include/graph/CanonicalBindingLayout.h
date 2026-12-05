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
// ADR-0194 R4 (rulings 62cfec07 Q1-Q3, 0156b929): the ONE identity projection of a bound
// argument's layout.
//
// Emission never reads it. kernelspec::compilationSlotDescriptor stays the emission descriptor,
// with real extents (a Vulkan carrier and every lane's text are built from it). Keys and binding
// checks read a layout only through this projection, under the BakedExtentDeclaration the compiled
// artifact recorded: what its emitter ACTUALLY baked (Q3). A compile that records nothing is
// every().
//
// Under every() the projection is the identity on every word but the element-wise stride (below), so
// every other word of a key or binding check is compared exactly. Under a smaller declaration, per
// (row, axis):
//  - a baked extent stays itself. An unbaked extent becomes its class 0, 1 or kCanonicalExtentMany:
//    the only facts an artifact that reads the extent from the runtime shape table may specialise
//    on (addition 1: anything finer -- divisibility, vector width, alignment, tile fit, unrolled
//    trips -- is recorded as baked);
//  - a baked stride stays itself; an unbaked stride becomes kCanonicalUnbakedStride;
//  - the element-wise-stride word is never identity: it is always kCanonicalUnbakedEws, under every
//    declaration including every() (INC-8937b0e9d3c2). No emitter reads it, and it is not a function
//    of the extents and strides: one layout carries 1 or -1 depending on how its array was built
//    (proc-505: equal shape, strides, order and extra word, ews 1 vs -1), so keying it only split
//    one artifact into two compiles;
//  - rank, the extra (dtype and flags) word and the order word always stay themselves.
//
// Rows are the compiled artifact's own argument list: argMappings for MLIR CPU and Hexagon,
// JitCompiledKernel::argMap for NVRTC/PTX, and CompiledKernel::argSlotMapping for Triton.
// bakedExtentsOnto re-indexes a record onto another binding list (a segment's cross inputs, for the
// plan's range key).
//
// Disk tiers keyed on the emitted text (JIT .src, Triton TTIR, Vulkan SPIR-V and pipeline,
// OpenVINO model, NNAPI token) need no projection: an emitted-content key IS the projection (ruling
// 0156b929 (A)). An AOT-imported artifact carries its record as the identity record's
// kBakedExtentsRecordField (ruling (B)); an absent field is every().
//

#ifndef LIBND4J_GRAPH_CANONICAL_BINDING_LAYOUT_H
#define LIBND4J_GRAPH_CANONICAL_BINDING_LAYOUT_H

#include <graph/GraphBackend.h>
#include <system/common.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace sd {
namespace graph {

// Sentinels no real shapeInfo word takes.
constexpr LongType kCanonicalExtentMany = std::numeric_limits<LongType>::min();
constexpr LongType kCanonicalUnbakedStride = std::numeric_limits<LongType>::min() + 1;
constexpr LongType kCanonicalUnbakedEws = std::numeric_limits<LongType>::min() + 2;

// A row no plan binding names (a runtime-state or status-record argument, or an output row a
// re-index onto inputs must never match).
constexpr int kNoPlanBinding = std::numeric_limits<int>::min();

// The identity-record field holding encodeBakedExtents (outside kernelspec::kArtifactIdentityKeys).
constexpr const char* kBakedExtentsRecordField = "baked";

/** `extent` itself when baked, else its class: 0, 1 or kCanonicalExtentMany. */
SD_INLINE LongType canonicalExtent(LongType extent, bool baked) {
  if (baked) return extent;
  return extent == 0 || extent == 1 ? extent : kCanonicalExtentMany;
}

/** `stride` itself when baked, else kCanonicalUnbakedStride. */
SD_INLINE LongType canonicalStride(LongType stride, bool baked) {
  return baked ? stride : kCanonicalUnbakedStride;
}

/**
 * The projected words of `shapeInfo` as row `row` of `baked`: shape::shapeInfoLength(rank) words in
 * shapeInfo's own order. Under every() they are shapeInfo's words, the element-wise stride as
 * kCanonicalUnbakedEws.
 */
SD_LIB_HIDDEN std::vector<LongType> canonicalBindingLayout(const LongType* shapeInfo,
                                                           const BakedExtentDeclaration& baked, size_t row);

/**
 * True when `compiled` and `live` (two shapeInfo buffers) project to the same words as row `row` of
 * `baked`. Under every() this is an exact compare of every word but the element-wise stride, with
 * no allocation.
 */
SD_LIB_HIDDEN bool sameCanonicalBindingLayout(const LongType* compiled, const LongType* live,
                                              const BakedExtentDeclaration& baked, size_t row);

/**
 * True when the logical extents `compiled` and `live` project to the same classes as row `row` of
 * `baked`, for lanes whose strides are runtime arguments (NVRTC/PTX JitDims). Under every() this is
 * `compiled == live`.
 */
SD_LIB_HIDDEN bool sameCanonicalExtents(const std::vector<LongType>& compiled, const std::vector<LongType>& live,
                                        const BakedExtentDeclaration& baked, size_t row);

/**
 * Whether the rows of `baked` that plan binding `binding` names (`rowBindings[row]`, the
 * ArgMapping::sourceIndex encoding: < 0 external input -(i + 1), >= 0 output slot) bake `bits`
 * (BakedExtentDeclaration::kExtent / kStride) on `axis`. A binding several rows name bakes what any
 * of them bakes. An entry the record omits -- an axis past a named row, or a binding no row names --
 * is BakedExtentDeclaration::unrecordedBaked: baked in a real record (a check never serves what no
 * record covers), not baked under none() (no artifact).
 */
SD_LIB_HIDDEN bool bindingBakes(const BakedExtentDeclaration& baked, const std::vector<int>& rowBindings, int binding,
                                size_t axis, uint8_t bits);

/**
 * `baked` (rows named by `rowBindings`) re-indexed onto `targets`, another binding list such as a
 * segment's cross inputs in computeSegmentShapeKey's order, by bindingBakes on every axis up to
 * SD_MAX_RANK. every() stays every().
 */
SD_LIB_HIDDEN BakedExtentDeclaration bakedExtentsOnto(const BakedExtentDeclaration& baked,
                                                      const std::vector<int>& rowBindings,
                                                      const std::vector<int>& targets);

/** What either declaration bakes (rows and axes aligned); every() when either is every(). */
SD_LIB_HIDDEN BakedExtentDeclaration unionBakedExtents(const BakedExtentDeclaration& a,
                                                       const BakedExtentDeclaration& b);

/**
 * The identity-record text of `baked` (ruling (B)): "every", or the rows separated by ';', each row
 * one lower-case hex digit (its kExtent | kStride mask) per axis, an empty row for a rank-0 argument.
 */
SD_LIB_HIDDEN std::string encodeBakedExtents(const BakedExtentDeclaration& baked);

/**
 * Empty on success with `baked` set; otherwise why `text` is not encodeBakedExtents output (fail
 * closed: a record nothing can read never narrows anything). A decoded "rows=" record is a real
 * record (unrecordedBaked): an artifact's record is never none().
 */
SD_LIB_HIDDEN std::string decodeBakedExtents(const std::string& text, BakedExtentDeclaration* baked);

/**
 * The record an AOT artifact's identity record carries (kBakedExtentsRecordField). every() when the
 * field is absent; otherwise decodeBakedExtents, and a declaration that is not every() must hold
 * exactly `rows` rows (the artifact's argument count). Empty on success.
 */
SD_LIB_HIDDEN std::string recordedBakedExtents(const std::map<std::string, std::string>& record, size_t rows,
                                               BakedExtentDeclaration* baked);

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_CANONICAL_BINDING_LAYOUT_H
