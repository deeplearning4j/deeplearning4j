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
#include <array/NDArrayFactory.h>
#include <graph/Variable.h>
#include <ops/declarable/helpers/unique.h>

#include <string>

namespace sd {
namespace ops {
namespace helpers {

// Offset of C-logical element e through the array's own strides; unique
// flattens its input in C order whatever the storage order or view.
static LongType logicalOffset(NDArray* array, LongType e) {
  const int rank = array->rankOf();
  const LongType* dims = array->shapeOf();
  const LongType* strides = array->stridesOf();
  LongType coords[SD_MAX_RANK], offset;
  INDEX2COORDS(e, rank, dims, coords);
  COORDS2INDEX(rank, strides, coords, offset);
  return offset;
}

template <typename T>
static LongType uniqueCount_(NDArray* input) {
  LongType count = 0;

  std::vector<T> values;
  auto inputBuf = input->bufferAsT<T>();

  for (LongType e = 0; e < input->lengthOf(); e++) {
    T v = inputBuf[logicalOffset(input, e)];
    if (std::find(values.begin(), values.end(), v) == values.end()) {
      values.push_back(v);
      count++;
    }
  }
  return count;
}

LongType uniqueCount(LaunchContext* context, NDArray* input) {
  // The shape function reads the input on the host; on CUDA its current value
  // may live only on the device.
  NDArray::preparePrimaryUse({}, {input});
  LongType count = 0;
  BUILD_SINGLE_SELECTOR(input->dataType(), count = uniqueCount_, (input), SD_COMMON_TYPES);
  NDArray::registerPrimaryUse({}, {input});
  return count;
}

BUILD_SINGLE_TEMPLATE( sd::LongType uniqueCount_, (NDArray * input), SD_COMMON_TYPES);

template <typename T>
static void uniqueFunctor_(NDArray* input, NDArray* values, std::vector<LongType>& indexOf,
                           std::vector<LongType>& countOf) {
  std::vector<T> valuesVector;
  SD_MAP_IMPL<T, int> indicesMap;
  SD_MAP_IMPL<T, int> countsMap;

  auto inputBuf = input->bufferAsT<T>();
  for (LongType e = 0; e < input->lengthOf(); e++) {
    T v = inputBuf[logicalOffset(input, e)];
    if (std::find(valuesVector.begin(), valuesVector.end(), v) == valuesVector.end()) {
      valuesVector.push_back(v);
      indicesMap[v] = e;
      countsMap[v] = 1;
    } else {
      countsMap[v]++;
    }
  }

  // The values are written in the caller's host window; per-value counts and each element's value position are
  // returned for the caller to assign once that window is closed (they may have any integer dtype).
  auto valuesBuf = values->bufferAsT<T>();
  for (LongType e = 0; e < values->lengthOf(); e++) {
    valuesBuf[logicalOffset(values, e)] = static_cast<T>(valuesVector[e]);
  }

  countOf.resize(static_cast<size_t>(values->lengthOf()));
  for (LongType e = 0; e < values->lengthOf(); e++) {
    countOf[static_cast<size_t>(e)] = static_cast<LongType>(countsMap[valuesVector[e]]);
  }

  indexOf.resize(static_cast<size_t>(input->lengthOf()));
  for (LongType e = 0; e < input->lengthOf(); e++) {
    auto posI = std::find(valuesVector.begin(), valuesVector.end(), inputBuf[logicalOffset(input, e)]);
    indexOf[static_cast<size_t>(e)] = static_cast<LongType>(std::distance(valuesVector.begin(), posI));
  }
}

// INT64 host values into an integer output of any width, through assign (which converts and keeps it coherent).
static void assignLongs(NDArray& target, const std::vector<LongType>& values, LaunchContext* context) {
  if (values.empty()) return;
  NDArray* source =
      NDArrayFactory::create<LongType>(values, context != nullptr ? context : LaunchContext::defaultContext());
  target.assign(source);
  delete source;
}

Status uniqueFunctor(LaunchContext* context, NDArray* input, NDArray* values, NDArray* indices,
                         NDArray* counts) {
  // Coherence through the framework only: the input is read and the values written on the host inside one
  // preparePrimaryUse / registerPrimaryUse window; indices and counts are assigned after it, never by per-element
  // p() (which synchronizes every element).
  std::vector<LongType> indexOf;
  std::vector<LongType> countOf;
  NDArray::preparePrimaryUse({values}, {input});
  BUILD_SINGLE_SELECTOR(input->dataType(), uniqueFunctor_, (input, values, indexOf, countOf), SD_COMMON_TYPES);
  NDArray::registerPrimaryUse({values}, {input});
  assignLongs(*indices, indexOf, context);
  if (counts != nullptr) assignLongs(*counts, countOf, context);
  return Status::OK;
}

BUILD_SINGLE_TEMPLATE( void uniqueFunctor_,
                      (NDArray * input, NDArray* values, std::vector<sd::LongType>& indexOf,
                       std::vector<sd::LongType>& countOf),
                      SD_COMMON_TYPES);
}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif