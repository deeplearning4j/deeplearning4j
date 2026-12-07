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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 20.04.2018
//

#include <helpers/Loops.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/transforms.h>

#include <cstdint>
#include <vector>
#if NOT_EXCLUDED(OP_invert_permutation)
namespace sd {
namespace ops {
namespace helpers {

////////////////////////////////////////////////////////////////////////
void invertPermutation(sd::LaunchContext* context, NDArray& input, NDArray& output) {
  const sd::LongType length = input.lengthOf();
  if (length <= 0) return;

  // O(N) duplicate tracker replaces std::set<int> (O(N log N) per-node heap allocs).
  // Range is checked before duplicate insertion: an out-of-range element always throws on its first
  // occurrence (never reaching a duplicate), preserving identical exception behavior on every input.
  std::vector<uint8_t> seen(static_cast<size_t>(length), 0);
  const bool inDense = shape::strideDescendingCAscendingF(input.shapeInfo()) &&
                       (input.rankOf() <= 1 || input.ordering() == 'c');
  const bool outDense = shape::strideDescendingCAscendingF(output.shapeInfo()) &&
                        (output.rankOf() <= 1 || output.ordering() == 'c');

  if (inDense && outDense && input.dataType() == DataType::INT32 && output.dataType() == DataType::INT32) {
    const int* inBuf = input.bufferAsT<int>();
    int* outBuf = output.bufferAsT<int>();
    for (sd::LongType i = 0; i < length; ++i) {
      const int elem = inBuf[i];
      if (elem < 0 || elem >= length)
        THROW_EXCEPTION(
            "helpers::invertPermutation function: element of input array is out of range (0, length-1) !");
      if (seen[static_cast<size_t>(elem)])
        THROW_EXCEPTION("helpers::invertPermutation function: input array contains duplicates !");
      seen[static_cast<size_t>(elem)] = 1;
      outBuf[elem] = static_cast<int>(i);
    }
    return;
  }

  if (inDense && outDense && input.dataType() == DataType::INT64 && output.dataType() == DataType::INT64) {
    const sd::LongType* inBuf = input.bufferAsT<sd::LongType>();
    sd::LongType* outBuf = output.bufferAsT<sd::LongType>();
    for (sd::LongType i = 0; i < length; ++i) {
      const sd::LongType elem = inBuf[i];
      if (elem < 0 || elem >= length)
        THROW_EXCEPTION(
            "helpers::invertPermutation function: element of input array is out of range (0, length-1) !");
      if (seen[static_cast<size_t>(elem)])
        THROW_EXCEPTION("helpers::invertPermutation function: input array contains duplicates !");
      seen[static_cast<size_t>(elem)] = 1;
      outBuf[elem] = i;
    }
    return;
  }

  for (sd::LongType i = 0; i < length; ++i) {
    const sd::LongType elem = input.e<sd::LongType>(i);
    if (elem < 0 || elem >= length)
      THROW_EXCEPTION(
          "helpers::invertPermutation function: element of input array is out of range (0, length-1) !");
    if (seen[static_cast<size_t>(elem)])
      THROW_EXCEPTION("helpers::invertPermutation function: input array contains duplicates !");
    seen[static_cast<size_t>(elem)] = 1;
    output.p<sd::LongType>(elem, i);
  }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif