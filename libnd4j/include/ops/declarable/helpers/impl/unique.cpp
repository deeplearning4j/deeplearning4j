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
//  @author sgazeos@gmail.com
//
#include <system/common.h>
#include <system/op_boilerplate.h>

#if NOT_EXCLUDED(OP_unique)

#include <execution/Threads.h>
#include <graph/Variable.h>
#include <ops/declarable/helpers/unique.h>

#include <string>

namespace sd {
namespace ops {
namespace helpers {

template <typename T>
static LongType uniqueCount_(NDArray* input) {
  LongType count = 0;

  std::vector<T> values;
  auto inputBuf = input->bufferAsT<T>();

  for (LongType e = 0; e < input->lengthOf(); e++) {
    T v = inputBuf[e];
    if (std::find(values.begin(), values.end(), v) == values.end()) {
      values.push_back(v);
      count++;
    }
  }
  return count;
}

LongType uniqueCount(LaunchContext* context, NDArray* input) {
  BUILD_SINGLE_SELECTOR(input->dataType(), return uniqueCount_, (input), SD_COMMON_TYPES);
  return 0;
}

BUILD_SINGLE_TEMPLATE( sd::LongType uniqueCount_, (NDArray * input), SD_COMMON_TYPES);

template <typename T>
static Status uniqueFunctor_(NDArray* input, NDArray* values, NDArray* indices, NDArray* counts) {
  std::vector<T> valuesVector;
  SD_MAP_IMPL<T, int> indicesMap;
  SD_MAP_IMPL<T, int> countsMap;

  auto inputBuf = input->bufferAsT<T>();
  for (LongType e = 0; e < input->lengthOf(); e++) {
    T v = inputBuf[e];
    if (std::find(valuesVector.begin(), valuesVector.end(), v) == valuesVector.end()) {
      valuesVector.push_back(v);
      indicesMap[v] = e;
      countsMap[v] = 1;
    } else {
      countsMap[v]++;
    }
  }

  // Direct buffer writes for values and counts
  auto valuesBuf = values->bufferAsT<T>();
  for (LongType e = 0; e < values->lengthOf(); e++) {
    valuesBuf[e] = static_cast<T>(valuesVector[e]);
  }
  values->tickWriteHost();
  values->syncToDevice();

  if (counts != nullptr) {
    for (LongType e = 0; e < counts->lengthOf(); e++) {
      counts->p(e, static_cast<LongType>(countsMap[valuesVector[e]]));
    }
  }

  // Write indices - use p() for type safety (indices may be INT32 or INT64)
  for (LongType e = 0; e < indices->lengthOf(); e++) {
    auto posI = std::find(valuesVector.begin(), valuesVector.end(), inputBuf[e]);
    auto dist = std::distance(valuesVector.begin(), posI);
    indices->p(e, LongType(dist));
  }

  return Status::OK;
}

Status uniqueFunctor(LaunchContext* context, NDArray* input, NDArray* values, NDArray* indices,
                         NDArray* counts) {
  input->syncToHost();
  values->syncToHost();
  indices->syncToHost();

  if (counts != nullptr) counts->syncToHost();

  BUILD_SINGLE_SELECTOR(input->dataType(), return uniqueFunctor_, (input, values, indices, counts), SD_COMMON_TYPES);

  input->syncToDevice();
  values->syncToDevice();
  indices->syncToDevice();

  if (counts != nullptr) counts->syncToDevice();

  const std::string message =
      "uniqueFunctor: unsupported input dtype " +
      std::to_string(static_cast<int>(input->dataType()));
  safeSetErrorContext(static_cast<int>(Status::KERNEL_FAILURE), message.c_str());
  return Status::KERNEL_FAILURE;
}

BUILD_SINGLE_TEMPLATE( sd::Status uniqueFunctor_,
                      (NDArray * input, NDArray* values, NDArray* indices, NDArray* counts), SD_COMMON_TYPES);
}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif