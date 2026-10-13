/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/platform_boilerplate.h>

#include "armcomputeUtils.h"

#include <cstdint>
#include <limits>

namespace sd {
namespace ops {
namespace platforms {

//////////////////////////////////////////////////////////////////////////
PLATFORM_IMPL(embedding_lookup, ENGINE_ARM) {
  auto input = INPUT_VARIABLE(0);  // Embedding table
  auto indices = INPUT_VARIABLE(1);
  auto output = OUTPUT_VARIABLE(0);

  // This is essentially a gather operation on axis 0
  auto inInfo = getArmTensorInfo(*input, Arm_DataLayout::UNKNOWN);
  auto outInfo = getArmTensorInfo(*output, Arm_DataLayout::UNKNOWN);

  // Indices need to be S32
  Arm_TensorShape indicesShape;
  indicesShape.set_num_dimensions(indices->rankOf());
  for (int i = 0; i < indices->rankOf(); i++) {
    indicesShape[indices->rankOf() - 1 - i] = indices->sizeAt(i);
  }
  Arm_TensorInfo indicesInfo(indicesShape, 1, arm_compute::DataType::S32);

  Arm_Tensor inTensor, indicesTensor, outTensor;
  inTensor.allocator()->init(inInfo);
  indicesTensor.allocator()->init(indicesInfo);
  outTensor.allocator()->init(outInfo);

  // ARM Compute axis 0 is the last axis in our ordering
  unsigned int armAxis = input->rankOf() - 1;

  arm_compute::NEGather gather;
  gather.configure(&inTensor, &indicesTensor, &outTensor, armAxis);

  // Import input
  if (!input->hasPaddedBuffer() && !inTensor.info()->has_padding()) {
    inTensor.allocator()->import_memory(input->buffer());
  } else {
    inTensor.allocator()->allocate();
    copyToTensor(*input, inTensor);
  }

  // Copy indices into ACL's S32 staging tensor, applying the gather-family index
  // contract on the way: every row id is clamped into [0, rows - 1] (negative ids
  // are NOT wrapped). NEGather itself writes zeros for an out-of-range index, so
  // the clamp must happen here to match the native gather/embedding_lookup
  // result. The indices are host-resident CPU memory and the staging copy already
  // exists, so the clamp adds no extra pass or synchronization. PLATFORM_CHECK
  // guarantees rows > 0 and rows <= INT32_MAX, so the clamped id fits in S32.
  indicesTensor.allocator()->allocate();
  auto idxPtr = reinterpret_cast<int32_t*>(indicesTensor.buffer());
  const sd::LongType rows = input->sizeAt(0);
  for (sd::LongType i = 0; i < indices->lengthOf(); i++) {
    sd::LongType rowId = indices->e<sd::LongType>(i);
    if (rowId < 0) rowId = 0;
    if (rowId >= rows) rowId = rows - 1;
    idxPtr[i] = static_cast<int32_t>(rowId);
  }

  // Import output
  bool copyOutput = false;
  if (!output->hasPaddedBuffer() && !outTensor.info()->has_padding()) {
    outTensor.allocator()->import_memory(output->buffer());
  } else {
    outTensor.allocator()->allocate();
    copyOutput = true;
  }

  gather.run();

  if (copyOutput) {
    copyFromTensor(outTensor, *output);
  }

  return sd::Status::OK;
}

//////////////////////////////////////////////////////////////////////////
PLATFORM_CHECK(embedding_lookup, ENGINE_ARM) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  Requirements req("ARMCOMPUTE EMBEDDING_LOOKUP OP");
  // Only the single-table mode (params, ids) maps onto NEGather. With more than
  // two inputs, input 1 is a partition table, not the id vector, so the
  // multi-partition mode must stay on the native op. Row ids are clamped into
  // [0, rows - 1] and staged as S32, so the table needs at least one row and at
  // most INT32_MAX rows.
  req.expectTrue(block.width() == 2, "only the single-table (params, ids) mode is supported") &&
      req.expectEq(makeInfoVariable(input->dataType(), TYPE_MSG_INPUT), DataType::FLOAT32) &&
      req.expectEq(makeInfoVariable(output->dataType(), TYPE_MSG_OUTPUT), DataType::FLOAT32) &&
      req.expectLessEq(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT), arm_compute::MAX_DIMS) &&
      req.expectGreater(makeInfoVariable(input->rankOf(), RANK_MSG_INPUT), 0) &&
      req.expectEq(makeInfoVariable(input->ordering(), ORDERING_MSG_INPUT), 'c') &&
      req.expectEq(makeInfoVariable(output->ordering(), ORDERING_MSG_OUTPUT), 'c') &&
      req.expectTrue(INPUT_VARIABLE(1)->isZ(), "indices must be an integer type") &&
      req.expectTrue(INPUT_VARIABLE(1)->rankOf() > 0 && !INPUT_VARIABLE(1)->isEmpty(),
                     "indices must be a non-empty tensor of rank > 0") &&
      req.expectTrue(!input->isEmpty() && input->sizeAt(0) > 0 &&
                         input->sizeAt(0) <= static_cast<sd::LongType>(std::numeric_limits<int32_t>::max()),
                     "table must have between 1 and INT32_MAX rows");
  if (req) {
    // Let ACL reject index ranks / output shapes its NEGather build cannot
    // express before PLATFORM_IMPL calls configure().
    auto indices = INPUT_VARIABLE(1);
    Arm_TensorShape indicesShape;
    indicesShape.set_num_dimensions(indices->rankOf());
    for (int i = 0; i < indices->rankOf(); i++) {
      indicesShape[indices->rankOf() - 1 - i] = indices->sizeAt(i);
    }
    Arm_TensorInfo indicesInfo(indicesShape, 1, arm_compute::DataType::S32);
    auto inInfo = getArmTensorInfo(*input, Arm_DataLayout::UNKNOWN);
    auto outInfo = getArmTensorInfo(*output, Arm_DataLayout::UNKNOWN);
    const unsigned int armAxis = input->rankOf() - 1;
    req.expectTrue(static_cast<bool>(arm_compute::NEGather::validate(&inInfo, &indicesInfo, &outInfo, armAxis)),
                   "NEGather::validate");
  }
  req.logTheSuccess();
  return req;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd
