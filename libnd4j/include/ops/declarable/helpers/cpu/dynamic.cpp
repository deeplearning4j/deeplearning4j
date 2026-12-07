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
// Created by george on 05.04.18.
//
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/dynamic.h>
#include <ops/declarable/helpers/fp8_storage_views.h>
#include <system/Environment.h>

#include <algorithm>
#include <cstring>

namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
void runDynamicRange_(LongType n, LongType itemElems, Fn&& fn) {
  if (n <= 0) return;
  if (n == 1 || n * itemElems <= 8192) {
    fn(0, n);
    return;
  }
  const int maxT = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physCap = std::min(16, maxT);
  const LongType minChunk = std::max<LongType>(1, 8192 / std::max<LongType>(1, itemElems));
  const LongType byChunk = std::max<LongType>(1, (n + minChunk - 1) / minChunk);
  const int workers = static_cast<int>(std::min<LongType>(physCap, byChunk));
  if (workers <= 1) {
    fn(0, n);
    return;
  }
  struct Ctx {
    LongType n;
    int workers;
    Fn* fn;
  };
  Ctx ctx{n, workers, &fn};
  auto task = [](int tid, void* raw) {
    const auto* c = static_cast<const Ctx*>(raw);
    const LongType s = (static_cast<LongType>(tid) * c->n) / c->workers;
    const LongType e = (static_cast<LongType>(tid + 1) * c->n) / c->workers;
    if (s < e) (*c->fn)(s, e);
  };
  const bool ran = (workers <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                       ? sd::detail::tryRunCpuDecodeSpinTasks(workers, task, &ctx)
                       : (workers <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                          sd::detail::tryRunCpuWideSpinTasks(workers, task, &ctx));
  if (!ran) {
    auto fallback = PRAGMA_THREADS_FOR {
      for (LongType tid = start; tid < stop; ++tid) {
        task(static_cast<int>(tid), &ctx);
      }
    };
    samediff::Threads::parallel_tad(fallback, 0, workers);
  }
}
}  // namespace

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// An index array selects, for every one of its elements, a slice of the data: the data has the shape of the indices
// followed by the dimensions of a slice (dynamic_partition, dynamic_stitch). The loops below address the data in the
// logical (C) order of its elements: element t of the data belongs to index t / sliceLength and is element
// t % sliceLength of that slice. Every operand is read and written through its own shape and strides, so views of
// any layout work, and the elements of all slices are spread over the threads.

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// The partition of every element of the indices, and its position in the partition: the number of earlier elements
// (in the logical order of the indices) of the same partition. Elements of an index outside [0, numPartitions)
// belong to no partition (-1).
static void partitionPositions(NDArray* indices, LongType numPartitions, std::vector<LongType>& partitions,
                               std::vector<LongType>& positions) {
  const LongType length = indices->lengthOf();
  partitions.assign(length, -1);
  positions.assign(length, -1);
  std::vector<LongType> counters(numPartitions, 0);
  if (shape::isDenseRowMajor(indices->shapeInfo())) {
    if (indices->dataType() == DataType::INT32) {
      const auto* idx = indices->bufferAsT<int32_t>();
      for (LongType e = 0; e < length; ++e) {
        const LongType partition = static_cast<LongType>(idx[e]);
        if (partition < 0 || partition >= numPartitions) continue;
        partitions[e] = partition;
        positions[e] = counters[partition]++;
      }
      return;
    }
    if (indices->dataType() == DataType::INT64) {
      const auto* idx = indices->bufferAsT<LongType>();
      for (LongType e = 0; e < length; ++e) {
        const LongType partition = idx[e];
        if (partition < 0 || partition >= numPartitions) continue;
        partitions[e] = partition;
        positions[e] = counters[partition]++;
      }
      return;
    }
  }
  for (LongType e = 0; e < length; e++) {
    const LongType partition = indices->e<LongType>(e);
    if (partition < 0 || partition >= numPartitions) continue;
    partitions[e] = partition;
    positions[e] = counters[partition]++;
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename T>
static void _dynamicPartitionFunctor(NDArray* input, NDArray* indices, std::vector<NDArray*>& outputList) {
  const LongType numPartitions = outputList.size();
  const LongType length = indices->lengthOf();
  const LongType total = input->lengthOf();
  if (numPartitions == 0 || length == 0 || total == 0) return;

  // the dimensions of the input beyond the indices' own are moved with their slice
  const LongType sliceLength = total / length;

  std::vector<LongType> partitions, positions;
  partitionPositions(indices, numPartitions, partitions, positions);

  // A null output is a partition this pass does not write (dynamicPartitionFunctor moves one output dtype per pass);
  // its slices still count in every position.
  std::vector<NDArray*> written;
  bool allDenseC = shape::isDenseRowMajor(input->shapeInfo());
  for (NDArray* output : outputList) {
    if (output != nullptr) {
      written.push_back(output);
      if (output->lengthOf() > 0 && !shape::isDenseRowMajor(output->shapeInfo())) allDenseC = false;
    }
  }
  NDArray::preparePrimaryUse(written, {indices, input});

  const T* x = input->bufferAsT<T>();
  std::vector<T*> z(numPartitions, nullptr);
  for (LongType p = 0; p < numPartitions; p++) {
    NDArray* output = outputList[p];
    if (output != nullptr && output->lengthOf() > 0) z[p] = output->bufferAsT<T>();
  }

  if (allDenseC) {
    const size_t sliceBytes = static_cast<size_t>(sliceLength) * sizeof(T);
    const LongType* partPtr = partitions.data();
    const LongType* posPtr = positions.data();
    T* const* zPtr = z.data();
    runDynamicRange_(length, sliceLength, [&](LongType e0, LongType e1) {
      for (LongType e = e0; e < e1; ++e) {
        const LongType partition = partPtr[e];
        if (partition < 0 || zPtr[partition] == nullptr) continue;
        std::memcpy(zPtr[partition] + posPtr[e] * sliceLength, x + e * sliceLength, sliceBytes);
      }
    });
    NDArray::registerPrimaryUse(written, {indices, input});
    return;
  }

  const LongType xRank = input->rankOf();
  const LongType* xShape = input->shapeOf();
  const LongType* xStrides = input->stridesOf();

  std::vector<LongType> zRanks(numPartitions, 0);
  std::vector<const LongType*> zShapes(numPartitions, nullptr);
  std::vector<const LongType*> zStrides(numPartitions, nullptr);
  for (LongType p = 0; p < numPartitions; p++) {
    NDArray* output = outputList[p];
    if (output == nullptr) continue;
    zRanks[p] = output->rankOf();
    zShapes[p] = output->shapeOf();
    zStrides[p] = output->stridesOf();
  }

  runDynamicRange_(total, 1, [&](LongType start, LongType stop) {
    LongType coords[SD_MAX_RANK] = {};
    for (LongType t = start; t < stop; t++) {
      const LongType e = t / sliceLength;
      const LongType partition = partitions[e];
      if (partition < 0 || z[partition] == nullptr) continue;

      LongType xOffset = 0;
      INDEX2COORDS(t, xRank, xShape, coords);
      COORDS2INDEX(xRank, xStrides, coords, xOffset);

      const LongType zRank = zRanks[partition];
      const LongType* zShape = zShapes[partition];
      const LongType* zStride = zStrides[partition];
      LongType zOffset = 0;
      INDEX2COORDS(positions[e] * sliceLength + (t - e * sliceLength), zRank, zShape, coords);
      COORDS2INDEX(zRank, zStride, coords, zOffset);

      z[partition][zOffset] = x[xOffset];
    }
  });

  NDArray::registerPrimaryUse(written, {indices, input});
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// dynamic_stitch: a slice of an input goes to the row of the output that its index names. When an index appears more
// than once the slice of the last input wins, and within an input the later slice. A row that no index names is zero.
template <typename T>
static Status _dynamicStitchFunctor(std::vector<NDArray*> const& inputs, std::vector<NDArray*> const& indices,
                                    NDArray* output) {
  const LongType numOfData = inputs.size();
  const LongType numRows = output->rankOf() == 0 ? 1 : output->sizeAt(0);
  if (output->lengthOf() == 0 || numRows == 0) return Status::OK;

  // the dimensions of an input beyond its indices' own are the dimensions of a row of the output
  const LongType sliceLength = output->lengthOf() / numRows;

  // the winning slice of every row: the input and the slice in it (-1 when no index names the row)
  std::vector<LongType> winnerInput(numRows, -1);
  std::vector<LongType> winnerSlice(numRows, -1);
  for (LongType e = 0; e < numOfData; e++) {
    NDArray* data = inputs[e];
    NDArray* index = indices[e];
    if (data->lengthOf() != index->lengthOf() * sliceLength) {
      sd_printf("dynamic_stitch: input %lld has %lld elements, but %lld indices of slices of %lld elements need %lld\n",
                (long long)e, (long long)data->lengthOf(), (long long)index->lengthOf(), (long long)sliceLength,
                (long long)(index->lengthOf() * sliceLength));
      return Status::VALIDATION;
    }
    for (LongType j = 0; j < index->lengthOf(); j++) {
      const LongType row = index->e<LongType>(j);
      if (row < 0) {
        sd_printf("dynamic_stitch: Index value should be non-negative. But %lld was given\n", (long long)row);
        return Status::VALIDATION;
      }
      if (row >= numRows) {
        sd_printf("dynamic_stitch: Index should be less than %lld. But %lld was given\n", (long long)numRows,
                  (long long)row);
        return Status::VALIDATION;
      }
      winnerInput[row] = e;
      winnerSlice[row] = j;
    }
  }

  std::vector<NDArray*> readArrays(inputs.begin(), inputs.end());
  NDArray::preparePrimaryUse({output}, readArrays);

  std::vector<const T*> x(numOfData);
  bool allDenseC = shape::isDenseRowMajor(output->shapeInfo());
  for (LongType e = 0; e < numOfData; e++) {
    x[e] = inputs[e]->lengthOf() > 0 ? inputs[e]->bufferAsT<T>() : nullptr;
    if (inputs[e]->lengthOf() > 0 && !shape::isDenseRowMajor(inputs[e]->shapeInfo())) allDenseC = false;
  }
  T* z = output->bufferAsT<T>();

  if (allDenseC) {
    const size_t sliceBytes = static_cast<size_t>(sliceLength) * sizeof(T);
    const LongType* winInPtr = winnerInput.data();
    const LongType* winSlPtr = winnerSlice.data();
    const T* const* xPtr = x.data();
    runDynamicRange_(numRows, sliceLength, [&](LongType r0, LongType r1) {
      for (LongType row = r0; row < r1; ++row) {
        const LongType e = winInPtr[row];
        T* dst = z + row * sliceLength;
        if (e < 0) {
          std::fill_n(dst, sliceLength, static_cast<T>(0));
        } else {
          std::memcpy(dst, xPtr[e] + winSlPtr[row] * sliceLength, sliceBytes);
        }
      }
    });
    NDArray::registerPrimaryUse({output}, readArrays);
    return Status::OK;
  }

  std::vector<LongType> xRanks(numOfData);
  std::vector<const LongType*> xShapes(numOfData);
  std::vector<const LongType*> xStrides(numOfData);
  for (LongType e = 0; e < numOfData; e++) {
    xRanks[e] = inputs[e]->rankOf();
    xShapes[e] = inputs[e]->shapeOf();
    xStrides[e] = inputs[e]->stridesOf();
  }
  const LongType zRank = output->rankOf();
  const LongType* zShape = output->shapeOf();
  const LongType* zStrides = output->stridesOf();

  runDynamicRange_(output->lengthOf(), 1, [&](LongType start, LongType stop) {
    LongType coords[SD_MAX_RANK] = {};
    for (LongType t = start; t < stop; t++) {
      const LongType row = t / sliceLength;
      const LongType e = winnerInput[row];

      LongType zOffset = 0;
      INDEX2COORDS(t, zRank, zShape, coords);
      COORDS2INDEX(zRank, zStrides, coords, zOffset);

      // a row that no index names is zero (the output is not initialized)
      if (e < 0) {
        z[zOffset] = static_cast<T>(0);
        continue;
      }

      LongType xOffset = 0;
      INDEX2COORDS(winnerSlice[row] * sliceLength + (t - row * sliceLength), xRanks[e], xShapes[e], coords);
      COORDS2INDEX(xRanks[e], xStrides[e], coords, xOffset);

      z[zOffset] = x[e][xOffset];
    }
  });

  NDArray::registerPrimaryUse({output}, readArrays);
  return Status::OK;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// gradient of dynamic_partition: a slice of the input's gradient is the slice of its partition's gradient at the
// position of the slice in the partition. The partitions drop the slices of an index outside [0, numPartitions), so
// those slices get a zero gradient.
template <typename T>
static void _dynamicPartitionFunctorBP(NDArray* input, NDArray* indices,
                                       std::vector<NDArray*> const& inputGradientList,
                                       std::vector<NDArray*>& outputList) {
  // outputList[0] is the gradient of the input: it has the input's shape
  NDArray* gradInput = outputList.at(0);
  const LongType numPartitions = inputGradientList.size();
  const LongType length = indices->lengthOf();
  const LongType total = gradInput->lengthOf();
  if (length == 0 || total == 0) return;

  const LongType sliceLength = total / length;

  std::vector<LongType> partitions, positions;
  partitionPositions(indices, numPartitions, partitions, positions);

  std::vector<NDArray*> readArrays(inputGradientList.begin(), inputGradientList.end());
  readArrays.push_back(indices);
  NDArray::preparePrimaryUse(outputList, readArrays);

  T* gi = gradInput->bufferAsT<T>();
  std::vector<const T*> go(numPartitions);
  bool allDenseC = shape::isDenseRowMajor(gradInput->shapeInfo());
  for (LongType p = 0; p < numPartitions; p++) {
    NDArray* gradient = inputGradientList[p];
    go[p] = gradient->lengthOf() > 0 ? gradient->bufferAsT<T>() : nullptr;
    if (gradient->lengthOf() > 0 && !shape::isDenseRowMajor(gradient->shapeInfo())) allDenseC = false;
  }

  if (allDenseC) {
    const size_t sliceBytes = static_cast<size_t>(sliceLength) * sizeof(T);
    const LongType* partPtr = partitions.data();
    const LongType* posPtr = positions.data();
    const T* const* goPtr = go.data();
    runDynamicRange_(length, sliceLength, [&](LongType e0, LongType e1) {
      for (LongType e = e0; e < e1; ++e) {
        const LongType partition = partPtr[e];
        T* dst = gi + e * sliceLength;
        if (partition < 0) {
          std::fill_n(dst, sliceLength, static_cast<T>(0));
        } else {
          std::memcpy(dst, goPtr[partition] + posPtr[e] * sliceLength, sliceBytes);
        }
      }
    });
    NDArray::registerPrimaryUse(outputList, readArrays);
    return;
  }

  const LongType giRank = gradInput->rankOf();
  const LongType* giShape = gradInput->shapeOf();
  const LongType* giStrides = gradInput->stridesOf();

  std::vector<LongType> goRanks(numPartitions);
  std::vector<const LongType*> goShapes(numPartitions);
  std::vector<const LongType*> goStrides(numPartitions);
  for (LongType p = 0; p < numPartitions; p++) {
    NDArray* gradient = inputGradientList[p];
    goRanks[p] = gradient->rankOf();
    goShapes[p] = gradient->shapeOf();
    goStrides[p] = gradient->stridesOf();
  }

  runDynamicRange_(total, 1, [&](LongType start, LongType stop) {
    LongType coords[SD_MAX_RANK] = {};
    for (LongType t = start; t < stop; t++) {
      const LongType e = t / sliceLength;
      const LongType partition = partitions[e];

      LongType giOffset = 0;
      INDEX2COORDS(t, giRank, giShape, coords);
      COORDS2INDEX(giRank, giStrides, coords, giOffset);

      if (partition < 0) {
        gi[giOffset] = static_cast<T>(0);
        continue;
      }

      const LongType goRank = goRanks[partition];
      const LongType* goShape = goShapes[partition];
      const LongType* goStride = goStrides[partition];
      LongType goOffset = 0;
      INDEX2COORDS(positions[e] * sliceLength + (t - e * sliceLength), goRank, goShape, coords);
      COORDS2INDEX(goRank, goStride, coords, goOffset);

      gi[giOffset] = go[partition][goOffset];
    }
  });

  NDArray::registerPrimaryUse(outputList, readArrays);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// The functors move elements, so every copy below runs over arrays of one dtype: an array of another dtype than its
// destination is first converted into the destination's dtype (NDArray::cast, the numeric Assign conversion), never
// read as the destination's bytes. An FP8 copy runs the UINT8 instantiation over UINT8 views of the same buffers
// (fp8_storage_views.h: bit-exact, NaN payloads included); SD_COMMON_TYPES holds every other storage type, BOOL
// included.
static void partitionStorage(NDArray* source, NDArray* indices, std::vector<NDArray*>& outputs) {
#if defined(HAS_FLOAT8) && defined(HAS_UINT8)
  if (isFp8Storage(source->dataType())) {
    Fp8StorageViews inputs({source});
    Fp8StorageViews views(outputs);
    partitionStorage(inputs.arrays[0], indices, views.arrays);
    return;
  }
#endif
  BUILD_SINGLE_SELECTOR(source->dataType(), _dynamicPartitionFunctor, (source, indices, outputs), SD_COMMON_TYPES);
}

void dynamicPartitionFunctor(LaunchContext* context, NDArray* input, NDArray* indices,
                             std::vector<NDArray*>& outputList) {
  // dynamic_partition is not same-mode: one pass per distinct output dtype, from the input in that dtype, writing the
  // partitions of that dtype only.
  std::vector<DataType> types;
  for (NDArray* output : outputList) {
    if (output == nullptr || output->lengthOf() == 0) continue;
    if (std::find(types.begin(), types.end(), output->dataType()) == types.end()) types.push_back(output->dataType());
  }
  for (DataType type : types) {
    std::vector<NDArray*> group(outputList.size(), nullptr);
    for (size_t p = 0; p < outputList.size(); ++p) {
      NDArray* output = outputList[p];
      if (output != nullptr && output->lengthOf() > 0 && output->dataType() == type) group[p] = output;
    }
    NDArray* converted = input->dataType() == type ? nullptr : input->cast(type);
    partitionStorage(converted != nullptr ? converted : input, indices, group);
    delete converted;
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static Status stitchStorage(std::vector<NDArray*> const& inputs, std::vector<NDArray*> const& indices,
                            NDArray* output) {
#if defined(HAS_FLOAT8) && defined(HAS_UINT8)
  if (isFp8Storage(output->dataType())) {
    Fp8StorageViews data(inputs);
    Fp8StorageViews outputs({output});
    return stitchStorage(data.arrays, indices, outputs.arrays[0]);
  }
#endif
  BUILD_SINGLE_SELECTOR(output->dataType(), return _dynamicStitchFunctor, (inputs, indices, output), SD_COMMON_TYPES);
}

Status dynamicStitchFunctor(LaunchContext* context, std::vector<NDArray*> const& inputs,
                            std::vector<NDArray*> const& indices, NDArray* output) {
  // Every non-empty data input in the output's dtype (the shape fn takes it from data input 0; any other may differ).
  std::vector<NDArray*> data(inputs.begin(), inputs.end());
  std::vector<NDArray*> converted;
  for (NDArray*& array : data) {
    if (array->lengthOf() == 0 || array->dataType() == output->dataType()) continue;
    array = array->cast(output->dataType());
    converted.push_back(array);
  }
  const Status status = stitchStorage(data, indices, output);
  for (NDArray* array : converted) delete array;
  return status;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// dynamic_partition_bp is same-mode (the op REQUIREs every gradient in the data's dtype).
void dynamicPartitionFunctorBP(LaunchContext* context, NDArray* input, NDArray* indices,
                               std::vector<NDArray*> const& inputGradientList, std::vector<NDArray*>& outputList) {
#if defined(HAS_FLOAT8) && defined(HAS_UINT8)
  if (isFp8Storage(outputList.at(0)->dataType())) {
    Fp8StorageViews gradients(inputGradientList);
    Fp8StorageViews outputs(outputList);
    dynamicPartitionFunctorBP(context, input, indices, gradients.arrays, outputs.arrays);
    return;
  }
#endif
  auto xType = outputList.at(0)->dataType();

  BUILD_SINGLE_SELECTOR(xType, _dynamicPartitionFunctorBP, (input, indices, inputGradientList, outputList),
                        SD_COMMON_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
