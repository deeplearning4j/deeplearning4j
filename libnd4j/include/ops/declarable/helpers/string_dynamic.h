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

#ifndef LIBND4J_STRING_DYNAMIC_H
#define LIBND4J_STRING_DYNAMIC_H
#include <array/NDArray.h>
#include <ops/declarable/helpers/helpers.h>

namespace sd {
namespace ops {
namespace helpers {

// dynamic_partition / dynamic_stitch of string arrays (UTF8, UTF16, UTF32). A string element has its own byte length,
// so the fixed-width helpers (helpers/dynamic.h) cannot move it: these re-encode each output's storage on the host,
// where every chip keeps string arrays (helpers/StringStorage.h), moving each string's bytes exactly and transcoding
// a source in another string dtype than its output.
//
// partitionStrings: the data has the shape of the indices followed by the dimensions of a slice; output p takes, in
// order, the slices whose index is p. An index outside [0, outputs.size()) names no partition; null and zero-length
// outputs are skipped.
SD_LIB_HIDDEN void partitionStrings(NDArray& input, NDArray& indices, const std::vector<NDArray*>& outputs);

// stitchStrings: every input has the shape of its indices followed by the dimensions of a row of the output; row r
// takes the slice of the last input (and, within it, the last position) whose index is r. A row no index names is
// the empty string.
SD_LIB_HIDDEN void stitchStrings(const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& indices,
                                 NDArray& output);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_STRING_DYNAMIC_H
