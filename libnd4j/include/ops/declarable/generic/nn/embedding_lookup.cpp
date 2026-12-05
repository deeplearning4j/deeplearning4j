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
// Created by GS <sgazeos@gmail.com>
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_embedding_lookup)

#include <helpers/MmulHelper.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/headers/transforms.h>

#include <numeric>
#include <vector>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
// Index contract (ADR 0128; shared by the whole gather family on every backend): an out-of-range
// id (negative, or >= rows) produces a ZERO embedding row -- it is never clamped to the nearest
// valid row. Negative ids are NOT wrapped. Ids are never validated by a host scan that would
// require reading device memory.
//
// Single-table mode (params, ids): rows = params.sizeAt(0); output shape is
// ids.shape ++ params.shape[1:] (gather along axis 0). The zero-fill is applied by
// the gather helper; gather's optional eager index check (B_ARG(0)) is turned
// off because it reads the ids on the host (a device->host copy on CUDA) and
// rejects ids the zero-fill contract defines.
//
// Multi-partition mode (p_0, ..., p_{P-1}, ids), P >= 2: every partition is ONE
// embedding entry (a whole tensor of the common partition shape), so the
// logical table is stack(p_0..p_{P-1}) with P rows and the output shape is
// ids.shape ++ p_0.shape. Under TF's partition strategies with one row per
// partition, 'mod' (partition = id % P, row = id / P) and 'div' (contiguous
// blocks of one row) both reduce to partition = id for every in-range id, so
// partition_mode does not change the selection and the global id range is
// [0, P - 1]; out-of-range global ids zero-fill their output row.
CUSTOM_OP_IMPL(embedding_lookup, 2, 1, false, 0, 1) {
  auto input = INPUT_VARIABLE(0);    // lookup param
  auto indices = INPUT_VARIABLE(1);  // indices, as is
  auto output = OUTPUT_VARIABLE(0);  //

  // The ids are always the last input; they follow the gather index contract (integer dtypes only,
  // value = static_cast<LongType>(stored value), zero-filled when out of range per ADR 0128) on
  // every path and backend.
  auto ids = INPUT_VARIABLE(block.width() - 1);
  REQUIRE_TRUE(DataTypeUtils::isZ(ids->dataType()), 0,
               "embedding_lookup: ids must have an integer data type, but got %s",
               DataTypeUtils::asString(ids->dataType()).c_str());

  if (block.width() > 2) {  // multiple input
    const sd::LongType numPartitions = static_cast<sd::LongType>(block.width()) - 1;
    indices = INPUT_VARIABLE(numPartitions);
    for (sd::LongType p = 1; p < numPartitions; ++p) {
      auto partition = INPUT_VARIABLE(p);
      REQUIRE_TRUE(partition->isSameShape(input) && partition->dataType() == input->dataType(), 0,
                   "embedding_lookup: every partition must have the shape and data type of partition 0, "
                   "but partition %lld differs",
                   p);
    }

    if (indices->isEmpty() || indices->lengthOf() == 0 || output->isEmpty() || output->lengthOf() == 0)
      return sd::Status::OK;

    if (indices->isActualOnHostSide() && input->rankOf() > 0) {
      // Ids are already host-visible (always on CPU; on CUDA only when the host
      // copy is current), so selecting partitions on the host adds no sync.
      std::vector<sd::LongType> dims(input->rankOf());
      sd::LongType i = output->rankOf() - input->rankOf();
      for (auto& v : dims) {
        v = i++;
      }

      ResultSet outputView = output->allTensorsAlongDimension(dims);
      for (sd::LongType e = 0; e < indices->lengthOf(); ++e) {
        const sd::LongType partitionId = indices->e<sd::LongType>(e);
        // ADR 0128: an out-of-range id zero-fills this output row -- it is never clamped onto
        // partition 0 or the last partition.
        if (partitionId < 0 || partitionId >= numPartitions) {
          outputView.at(e)->nullify();
        } else {
          outputView.at(e)->assign(INPUT_VARIABLE(partitionId));
        }
      }
    } else {
      // Ids live on the device: never read them back. Materialize the logical
      // P-row table and gather from it; the gather helper zero-fills every id
      // outside [0, P - 1] on the device.
      std::vector<NDArray*> partitions(numPartitions);
      for (sd::LongType p = 0; p < numPartitions; ++p) partitions[p] = INPUT_VARIABLE(p);

      std::vector<sd::LongType> stackedShape;
      stackedShape.reserve(input->rankOf() + 1);
      stackedShape.push_back(numPartitions);
      for (sd::LongType d = 0; d < input->rankOf(); ++d) stackedShape.push_back(input->sizeAt(d));
      // The gather below reads the stacked table asynchronously on the op's stream: it is made on the heap and retired
      // through MmulHelper::deleteTemporary, where the destructor of a stack array would free it under that read.
      NDArray* stacked = new NDArray('c', stackedShape, input->dataType(), block.launchContext());

      sd::ops::stack stackOp;
      const auto stackStatus = stackOp.execute(partitions, {stacked}, {}, {0}, {});
      if (stackStatus != sd::Status::OK) MmulHelper::deleteTemporary(stacked);
      REQUIRE_TRUE(stackStatus == sd::Status::OK, 0, "embedding_lookup: stacking the partitions failed.");

      sd::ops::gather gatherOp;
      const auto gatherStatus = gatherOp.execute({stacked, indices}, {output}, {}, {0}, {false});
      MmulHelper::deleteTemporary(stacked);
      REQUIRE_TRUE(gatherStatus == sd::Status::OK, 0, "embedding_lookup: gather over the stacked partitions failed.");
    }
  } else {
    int indexRank = indices->rankOf();
    REQUIRE_TRUE(indexRank > 0, 0,
                 "embedded_lookup: input array of indexes can't be single scalar, the requirement is: rank > 0 !");
    REQUIRE_TRUE(input->rankOf() > 0, 0, "embedding_lookup: params must have rank > 0.");

    if (indices->isEmpty() || indices->lengthOf() == 0 || output->isEmpty() || output->lengthOf() == 0)
      return sd::Status::OK;

    // Gather along axis 0 directly into the framework-allocated output. B_ARG
    // false disables gather's eager host index scan; the gather kernel zero-fills
    // out-of-range ids (ADR 0128).
    sd::ops::gather op;
    const auto status = op.execute({input, indices}, {output}, {}, {0}, {false});
    REQUIRE_TRUE(status == sd::Status::OK, 0, "embedding_lookup: gather along axis 0 failed.");
  }
  return sd::Status::OK;
}

DECLARE_TYPES(embedding_lookup) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  // An FP8 call gathers rows without reading values: a bit-exact storage copy (OpDescriptor.h Fp8Legalization). The
  // ids are the last input in both forms, (params, ids) and (partition 0..P-1, ids): an INDEX input (ADR-0166 "Input
  // roles", ADR-0128), so FP8 ids reach the body as FLOAT32 and meet the integer-ids REQUIRE, as they do without
  // legalization.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::STORAGE_COPY);
  getOpDescriptor()->addInputRole(InputRole::INDEX, {-1}, 2);
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_GATHER);
  getOpDescriptor()->setAllowedInputTypes(sd::DataType::ANY)->setAllowedOutputTypes(sd::DataType::ANY);
}

DECLARE_SHAPE_FN(embedding_lookup) {
  auto inShapeInfo = inputShape->at(0);
  const sd::LongType inRank = shape::rank(inShapeInfo);
  const auto dtype = ArrayOptions::dataType(inShapeInfo);

  // Output = ids.shape ++ row shape. A row is params.shape[1:] in single-table
  // mode (gather along axis 0) and the whole partition shape in multi-partition
  // mode (each partition is one entry of the logical table).
  const bool multiPartition = inputShape->size() > 2u;
  auto indicesShapeInfo = inputShape->at(inputShape->size() - 1);
  const sd::LongType indicesRank = shape::rank(indicesShapeInfo);

  std::vector<sd::LongType> outShape;
  outShape.reserve(indicesRank + inRank);
  for (sd::LongType e = 0; e < indicesRank; e++) outShape.push_back(shape::sizeAt(indicesShapeInfo, e));
  for (sd::LongType e = multiPartition ? 0 : 1; e < inRank; e++) outShape.push_back(shape::sizeAt(inShapeInfo, e));

  if (outShape.empty()) return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(dtype));

  for (const auto dim : outShape) {
    if (dim == 0) return SHAPELIST(ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(dtype, outShape));
  }

  auto outShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(dtype, shape::order(inShapeInfo), outShape);
  return SHAPELIST(outShapeInfo);
}

}  // namespace ops
}  // namespace sd

#endif
