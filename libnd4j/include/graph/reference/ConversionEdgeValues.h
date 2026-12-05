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

#ifndef LIBND4J_GRAPH_REFERENCE_CONVERSIONEDGEVALUES_H
#define LIBND4J_GRAPH_REFERENCE_CONVERSIONEDGEVALUES_H

#include <array/DataType.h>

#include <cstdint>
#include <vector>

// The source values a conversion cell (from, to) is sampled at: one curated
// set, defined in KernelPrimitiveConformance.cpp, read by both users.
//   - Tier 2c's CONVERSION_CELL block (native "cast" against the reference
//     lane, KernelPrimitiveConformance.cpp), which establishes the reference
//     lane as the oracle at these values;
//   - the per-lane CONVERT matrix (KernelPrimitiveLaneProbe.cpp), which runs
//     every registered production lane against that oracle at the same values.
// A lane's conversion is built from a shared composition over the lane's own
// convert and constant primitives (ConversionCompositions.h); what a lane
// assumes of those primitives holds or fails at the type edges, not at
// ordinary values. Measured: OpenVINO's FLOAT32 -> UINT32 store was wrong for
// every value of 2^31 or more and matched every ordinary sample.
namespace sd {
namespace kernelspec {
namespace reference {

// An integer or BOOL source: min, max and the curated literals `from` holds.
// A UINT64 value of 2^63 or more is its int64_t bit reinterpretation, the
// convention NDArray::p<int64_t> takes for that storage.
std::vector<int64_t> conversionCellIntegerEdges(DataType from);

// A float source: NaN, the infinities, the extremes, the zeros, the smallest
// subnormal, the round-half cases, and the values the destination adds (a
// narrower float's round-to-even midpoints; a saturating integer target's
// bounds, the first values outside them and, for an unsigned target, the
// start of its upper half).
std::vector<double> conversionCellFloatEdges(DataType from, DataType to);

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_REFERENCE_CONVERSIONEDGEVALUES_H
