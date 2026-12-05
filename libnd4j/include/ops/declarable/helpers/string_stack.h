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

#ifndef LIBND4J_STRING_STACK_H
#define LIBND4J_STRING_STACK_H
#include <array/NDArray.h>
#include <ops/declarable/helpers/helpers.h>

namespace sd {
namespace ops {
namespace helpers {

// stack / parallel_stack / unstack of string arrays (UTF8, UTF16, UTF32). A string array stores an offset header of
// length + 1 LongType entries followed by the payload, dense at offset 0, its header slot i holding the element at
// C-order logical index i (ShapeUtils' string layout contract). Its elements have their own byte lengths, so the
// fixed-width stack/unstack kernels cannot move them: these helpers re-encode the output storage on the host, where
// every chip keeps string arrays, moving each string's bytes exactly. An input or output in another string dtype is
// transcoded element by element (NDArray::e<std::string / std::u16string / std::u32string>).
SD_LIB_HIDDEN void stackStrings(const std::vector<NDArray*>& inArrs, NDArray& output, int dim);
SD_LIB_HIDDEN void unstackStrings(NDArray& input, const std::vector<NDArray*>& outArrs, int dim);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_STRING_STACK_H
