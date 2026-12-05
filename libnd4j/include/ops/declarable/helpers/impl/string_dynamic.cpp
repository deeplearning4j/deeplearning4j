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

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_dynamic_partition) || NOT_EXCLUDED(OP_dynamic_stitch)

#include <array/DataTypeUtils.h>
#include <helpers/StringMovement.h>
#include <ops/declarable/helpers/string_dynamic.h>

#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

void partitionStrings(NDArray& input, NDArray& indices, const std::vector<NDArray*>& outputs) {
  const char* op = "dynamic_partition (strings)";
  const LongType numSlices = indices.lengthOf();
  if (numSlices == 0 || input.lengthOf() == 0) return;
  // The data's C-order elements [s * sliceLength, (s + 1) * sliceLength) are slice s, the slice of index element s.
  const LongType sliceLength = input.lengthOf() / numSlices;
  const LongType numPartitions = static_cast<LongType>(outputs.size());

  std::vector<NDArray*> written;
  for (NDArray* output : outputs)
    if (output != nullptr && output->lengthOf() > 0) written.push_back(output);
  NDArray::preparePrimaryUse(written, {&input, &indices});

  std::vector<std::vector<LongType>> slicesOf(static_cast<size_t>(numPartitions));
  for (LongType s = 0; s < numSlices; ++s) {
    const LongType partition = indices.e<LongType>(s);
    if (partition < 0 || partition >= numPartitions) continue;
    slicesOf[static_cast<size_t>(partition)].push_back(s);
  }
  for (LongType p = 0; p < numPartitions; ++p) {
    NDArray* output = outputs[static_cast<size_t>(p)];
    if (output == nullptr || output->lengthOf() == 0) continue;
    const std::vector<LongType>& slices = slicesOf[static_cast<size_t>(p)];
    std::vector<LongType> map(slices.size() * static_cast<size_t>(sliceLength));
    for (size_t j = 0; j < map.size(); ++j) {
      const LongType at = static_cast<LongType>(j);
      map[j] = slices[static_cast<size_t>(at / sliceLength)] * sliceLength + at % sliceLength;
    }
    strings::writeMapped(op, input, *output, map);
  }
  NDArray::registerPrimaryUse(written, {&input, &indices});
}

void stitchStrings(const std::vector<NDArray*>& inputs, const std::vector<NDArray*>& indices, NDArray& output) {
  const char* op = "dynamic_stitch (strings)";
  const LongType numRows = output.rankOf() == 0 ? 1 : output.sizeAt(0);
  if (output.lengthOf() == 0 || numRows == 0) return;
  // The dimensions of an input beyond its indices' own are the dimensions of a row of the output.
  const LongType sliceLength = output.lengthOf() / numRows;
  const size_t numOfData = inputs.size();

  std::vector<NDArray*> readArrays(inputs.begin(), inputs.end());
  readArrays.insert(readArrays.end(), indices.begin(), indices.end());
  NDArray::preparePrimaryUse({&output}, readArrays);

  // The winning slice of every row: the input and the slice in it (-1 when no index names the row).
  std::vector<LongType> winnerInput(static_cast<size_t>(numRows), -1);
  std::vector<LongType> winnerSlice(static_cast<size_t>(numRows), -1);
  for (size_t e = 0; e < numOfData; ++e) {
    NDArray* data = inputs[e];
    NDArray* index = indices[e];
    if (data->lengthOf() != index->lengthOf() * sliceLength) {
      const std::string message = std::string(op) + ": input " + std::to_string(e) + " has " +
                                  std::to_string(data->lengthOf()) + " strings, but " +
                                  std::to_string(index->lengthOf()) + " indices of slices of " +
                                  std::to_string(sliceLength) + " strings need " +
                                  std::to_string(index->lengthOf() * sliceLength);
      THROW_EXCEPTION(message.c_str());
    }
    for (LongType j = 0; j < index->lengthOf(); ++j) {
      const LongType row = index->e<LongType>(j);
      if (row < 0 || row >= numRows) {
        const std::string message = std::string(op) + ": index " + std::to_string(row) + " of input " +
                                    std::to_string(e) + " names no row of the " + std::to_string(numRows) +
                                    "-row output";
        THROW_EXCEPTION(message.c_str());
      }
      winnerInput[static_cast<size_t>(row)] = static_cast<LongType>(e);
      winnerSlice[static_cast<size_t>(row)] = j;
    }
  }

  // A row no index names holds empty strings (a source-less entry).
  std::vector<strings::SourceElement> map(static_cast<size_t>(output.lengthOf()));
  for (LongType o = 0; o < output.lengthOf(); ++o) {
    const LongType row = o / sliceLength;
    const LongType winner = winnerInput[static_cast<size_t>(row)];
    if (winner < 0) continue;
    map[static_cast<size_t>(o)].source = static_cast<int>(winner);
    map[static_cast<size_t>(o)].index = winnerSlice[static_cast<size_t>(row)] * sliceLength + o % sliceLength;
  }
  strings::writeMapped(op, inputs, output, map);
  NDArray::registerPrimaryUse({&output}, readArrays);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
