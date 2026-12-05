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

#ifndef LIBND4J_STRINGMOVEMENT_H
#define LIBND4J_STRINGMOVEMENT_H

#include <array/NDArray.h>

#include <vector>

namespace sd {
namespace strings {

// The one primitive every op that moves strings goes through. String storage (helpers/StringStorage.h) is an offset
// header plus payload, dense 'c' at offset 0 (ADR 0198): an element's slot is its C-order index, so an op moves strings
// by naming, for each C-order element of its output, the C-order element of a source it takes (an index map over
// shapes), and writeMapped rewrites the output's storage once.

// Output element o's source: element `index` (C order) of source `source`, or the fill string when source < 0.
struct SourceElement {
  int source = -1;
  LongType index = 0;
};

// Writes output C element o as element map[o].index of sources[map[o].source] (the fill's first string when
// map[o].source < 0, the empty string without a fill), every operand re-encoded in the output's string dtype.
// - Coherence: NDArray::preparePrimaryUse / registerPrimaryUse around the read and the write, nothing else.
// - A source sharing the output's storage (an in-place call) is read from a snapshot taken before the write.
// - Every entry is checked before the output is rewritten: a bad map leaves the output untouched.
// - A numeric output, source or fill THROWs by name: strings and numbers do not convert into each other.
// `op` names the caller in errors.
SD_LIB_HIDDEN void writeMapped(const char* op, const std::vector<NDArray*>& sources, NDArray& output,
                               const std::vector<SourceElement>& map, NDArray* fill = nullptr);

// One source: output C element o is source C element map[o].
SD_LIB_HIDDEN void writeMapped(const char* op, NDArray& source, NDArray& output, const std::vector<LongType>& map);

// The C-order coordinates of element `index` in an array of `rank` extents `shape`.
SD_LIB_HIDDEN void cCoordsOf(LongType index, int rank, const LongType* shape, LongType* coords);

// The C-order index of `coords` in an array of `rank` extents `shape`.
SD_LIB_HIDDEN LongType cIndexOf(int rank, const LongType* shape, const LongType* coords);

}  // namespace strings
}  // namespace sd

#endif  // LIBND4J_STRINGMOVEMENT_H
