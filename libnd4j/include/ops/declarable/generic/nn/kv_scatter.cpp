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

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_kv_scatter)

#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/kv_scatter.h>
#include <graph/DspDeviceDispatch.h>

namespace sd {
namespace ops {

// kv_scatter: copies present[..., lastPos, :] -> output[..., cachePos, :]
//
// Input 0: static_kv  [batch, heads, maxKvLen, dim]
// Input 1: present_kv [batch, heads, seqLen, dim]
// IArg 0: cachePos
// Output 0: same shape as input 0
CUSTOM_OP_IMPL(kv_scatter, 2, 1, false, 0, 1) {
  auto cachePos = INT_ARG(0);
  auto numInputs = block.width();

  if (numInputs == 2) {
    // Single-pair mode: input 0 = static buffer, input 1 = present
    auto staticBuf = INPUT_VARIABLE(0);
    auto present = INPUT_VARIABLE(1);
    auto output = OUTPUT_VARIABLE(0);

    REQUIRE_TRUE(present->rankOf() == 4, 0,
                 "kv_scatter: present must be rank 4, got %d", present->rankOf());
    REQUIRE_TRUE(output->rankOf() == 4, 0,
                 "kv_scatter: output must be rank 4, got %d", output->rankOf());
    REQUIRE_TRUE(present->sizeAt(0) == output->sizeAt(0), 0,
                 "kv_scatter: batch mismatch");
    REQUIRE_TRUE(present->sizeAt(1) == output->sizeAt(1), 0,
                 "kv_scatter: heads mismatch");
    REQUIRE_TRUE(present->sizeAt(3) == output->sizeAt(3), 0,
                 "kv_scatter: dim mismatch");
    REQUIRE_TRUE(cachePos >= 0 && cachePos < output->sizeAt(2), 0,
                 "kv_scatter: cachePos %lld out of range [0, %lld)",
                 (long long)cachePos, (long long)output->sizeAt(2));

    // Output is declared a view of input 0 (ARRAY_COPY_OFFSET_INPUT_0), but
    // that is a shape-stage hint consumed only by the paths that honor it;
    // callers that allocate output independently would otherwise see a
    // buffer never populated with the static buffer's content outside the
    // cachePos column. Make the op self-contained like kv_cache_update's
    // updateCache lambda: copy the static buffer into output first, then
    // overwrite the cachePos column. NDArray::assign always performs a full
    // copy (no self-assign short-circuit), so only call it when output does
    // not already alias staticBuf; on the normal decode path (output IS
    // staticBuf's view) this skips an O(static buffer) copy every step.
    const bool outputAliasesStatic = output->dataBuffer() == staticBuf->dataBuffer() &&
                                      output->offset() == staticBuf->offset();
    if (!outputAliasesStatic) {
      output->assign(staticBuf);
    }
    helpers::kvScatter(present, output, cachePos, block.launchContext());
  } else {
    // Batched mode: inputs are (static0, present0, static1, present1, ...)
    REQUIRE_TRUE(numInputs >= 4 && numInputs % 2 == 0, 0,
                 "kv_scatter batched: need even number of inputs >= 4, got %d", numInputs);

    int numPairs = numInputs / 2;
    std::vector<helpers::KvScatterEntry> entries(numPairs);
    DataType dtype = INPUT_VARIABLE(0)->dataType();

    for (int i = 0; i < numPairs; i++) {
      auto staticBuf = INPUT_VARIABLE(2 * i);
      auto present = INPUT_VARIABLE(2 * i + 1);

      REQUIRE_TRUE(present->rankOf() == 4 && staticBuf->rankOf() == 4, 0,
                   "kv_scatter batched: pair %d must be rank 4", i);

      NDArray::prepareSpecialUse({staticBuf}, {present});

      entries[i].srcPtr = sd::graph::dspBuffer(present);
      entries[i].dstPtr = sd::graph::dspBuffer(staticBuf);
      entries[i].heads = present->sizeAt(1);
      entries[i].srcSeqLen = present->sizeAt(2);
      entries[i].dstSeqLen = staticBuf->sizeAt(2);
      entries[i].dim = present->sizeAt(3);
      entries[i].lastPos = present->sizeAt(2) - 1;
      entries[i].cachePos = cachePos;
    }

    helpers::kvScatterBatched(entries.data(), numPairs, dtype, block.launchContext());

    for (int i = 0; i < numPairs; i++) {
      auto staticBuf = INPUT_VARIABLE(2 * i);
      auto present = INPUT_VARIABLE(2 * i + 1);
      NDArray::registerSpecialUse({staticBuf}, {present});
    }

    // Output 0 is static 0 after the scatter, as in single-pair mode: the shape
    // function declares it a view of input 0 and the row's program writes it
    // from pair 0 (KvCacheStageHooks.h runScatter). The plan and native-only
    // execution allocate it as a new array (ADR-0131), which the scatter above
    // never touches, so that caller gets the copy single-pair mode makes.
    auto firstStatic = INPUT_VARIABLE(0);
    auto output = OUTPUT_VARIABLE(0);
    const bool outputAliasesStatic = output->dataBuffer() == firstStatic->dataBuffer() &&
                                      output->offset() == firstStatic->offset();
    if (!outputAliasesStatic) {
      output->assign(firstStatic);
    }
  }

  return sd::Status::OK;
}

DECLARE_TYPES(kv_scatter) {
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS})->setSameMode(true);
  // Every static input (group position 0 of each (static, present) pair) is
  // written in place: batched mode scatters into it directly and single-pair
  // mode writes output 0, which aliases input 0 (ARRAY_COPY_OFFSET_INPUT_0).
  getOpDescriptor()->setInPlaceWrittenInputs({0}, 2, 2);
  getOpDescriptor()->setIdempotentInPlaceWrittenInputs({0}, 2, 2);
}

DECLARE_SHAPE_FN(kv_scatter) {
  // Output shares input 0's buffer — set ARRAY_COPY_OFFSET_INPUT_0 so Java
  // creates the output as a view of input[0] (the static KV cache buffer).
  auto inShape = inputShape->at(0);
  auto rank = shape::rank(inShape);
  auto dtype = ArrayOptions::dataType(inShape);

  auto newShapeInfo = new LongType[shape::shapeInfoLength(rank) + SD_SHAPE_ALLOC_PADDING];
  memcpy(newShapeInfo, inShape, shape::shapeInfoByteLength(rank));
  ArrayOptions::resetFlags(newShapeInfo);
  ArrayOptions::setDataType(newShapeInfo, dtype);
  ArrayOptions::togglePropertyBit(newShapeInfo, ARRAY_COPY_OFFSET_INPUT_0);

  auto result = ConstantShapeHelper::getInstance().createFromExisting(newShapeInfo);
  delete[] newShapeInfo;
  return SHAPELIST(result);
}

}  // namespace ops
}  // namespace sd

#endif

#if NOT_EXCLUDED(OP_kv_scatter_dynamic)

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/kv_scatter.h>

#include <vector>

namespace sd {
namespace ops {

// kv_scatter_dynamic: checked scatter at a device-resident cache position
// (see headers/nn.h). Inputs are (static_i, present_i, position) groups; the
// position array is shared by every group.
CUSTOM_OP_IMPL(kv_scatter_dynamic, 3, 1, false, 0, 1) {
  const auto mode = INT_ARG(0);
  const int numInputs = static_cast<int>(block.width());
  auto status = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(numInputs >= 3 && numInputs % 3 == 0, 0,
               "kv_scatter_dynamic: needs (static, present, position) groups, got %d inputs", numInputs);
  REQUIRE_TRUE(status->dataType() == DataType::FLOAT32 &&
                   status->lengthOf() == helpers::KV_SCATTER_STATUS_WORDS,
               0, "kv_scatter_dynamic: output 0 must be the FLOAT32 [%d] status record",
               helpers::KV_SCATTER_STATUS_WORDS);

  auto position = INPUT_VARIABLE(2);
  REQUIRE_TRUE(position->dataType() == DataType::INT64 && position->lengthOf() == 1, 0,
               "kv_scatter_dynamic: position must be one INT64 element");
  const int groups = numInputs / 3;
  for (int g = 1; g < groups; ++g) {
    auto groupPosition = INPUT_VARIABLE(3 * g + 2);
    REQUIRE_TRUE(groupPosition->dataBuffer() == position->dataBuffer() &&
                     groupPosition->offset() == position->offset(),
                 0, "kv_scatter_dynamic: group %d must pass the shared position array", g);
  }

  if (mode == 1) {
    REQUIRE_TRUE(groups == 1, 0, "kv_scatter_dynamic advance takes exactly one group, got %d", groups);
    helpers::kvScatterAdvance(position, block.launchContext());
    return Status::OK;
  }
  if (mode == 2) {
    // Mode 2: BSHD window scatter along axis 1 (rank 3 [B, S, kvH] or rank 4 [B, S, kvH, D]).
    position->syncToHost();
    const LongType pos = position->e<LongType>(0);
    for (int g = 0; g < groups; ++g) {
      auto staticBuf = INPUT_VARIABLE(3 * g);
      auto present = INPUT_VARIABLE(3 * g + 1);
      const int rank = staticBuf->rankOf();
      REQUIRE_TRUE((rank == 3 || rank == 4) && present->rankOf() == rank, 0,
                   "kv_scatter_dynamic mode 2: group %d operands must have matching rank 3 or 4", g);
      for (int ax = 0; ax < rank; ++ax) {
        if (ax != 1) {
          REQUIRE_TRUE(present->sizeAt(ax) == staticBuf->sizeAt(ax), 0,
                       "kv_scatter_dynamic mode 2: group %d non-sequence dimension mismatch", g);
        }
      }
      const LongType winLen = present->sizeAt(1);
      const LongType cap = staticBuf->sizeAt(1);
      if (winLen > 0 && pos >= 0 && pos + winLen <= cap) {
        std::vector<LongType> idx;
        idx.reserve(static_cast<size_t>(rank) * 2);
        for (int ax = 0; ax < rank; ++ax) {
          if (ax == 1) {
            idx.push_back(pos);
            idx.push_back(pos + winLen);
          } else {
            idx.push_back(0);
            idx.push_back(staticBuf->sizeAt(ax));
          }
        }
        NDArray* slice = (*staticBuf)(idx, true);
        if (present->dataType() == staticBuf->dataType()) {
          slice->assign(present);
        } else {
          NDArray* castPresent = present->cast(staticBuf->dataType());
          slice->assign(castPresent);
          MmulHelper::deleteTemporary(castPresent);
        }
        delete slice;
      }
    }
    return Status::OK;
  }
  REQUIRE_TRUE(mode == 0, 0, "kv_scatter_dynamic: mode must be 0 (scatter), 1 (advance), or 2 (BSHD window), got %lld",
               (long long)mode);

  std::vector<NDArray*> statics(static_cast<size_t>(groups));
  std::vector<NDArray*> presents(static_cast<size_t>(groups));
  for (int g = 0; g < groups; ++g) {
    auto staticBuf = INPUT_VARIABLE(3 * g);
    auto present = INPUT_VARIABLE(3 * g + 1);
    REQUIRE_TRUE(staticBuf->rankOf() == 4 && present->rankOf() == 4, 0,
                 "kv_scatter_dynamic: group %d operands must be rank 4", g);
    REQUIRE_TRUE(present->sizeAt(0) == staticBuf->sizeAt(0) && present->sizeAt(1) == staticBuf->sizeAt(1) &&
                     present->sizeAt(3) == staticBuf->sizeAt(3) && present->sizeAt(2) >= 1,
                 0, "kv_scatter_dynamic: group %d batch/heads/dim mismatch", g);
    statics[static_cast<size_t>(g)] = staticBuf;
    presents[static_cast<size_t>(g)] = present;
  }
  // The scatter is pure data movement (the CPU/CUDA/Vulkan helpers copy by raw byte width, not by a
  // float-only template list), so any storage dtype is admitted, and the cache's own dtype is the store
  // type: a present buffer of another type converts into it once here (convert-at-store, as assign does),
  // after every group has validated, rather than having the byte copy reinterpret it. Same-type groups
  // (the decode path) pass through untouched. The converted copies are retired behind the helper's
  // stream (MmulHelper::deleteTemporary), not freed under a kernel still reading them.
  std::vector<NDArray*> converted;
  for (int g = 0; g < groups; ++g) {
    NDArray* present = presents[static_cast<size_t>(g)];
    const DataType cacheType = statics[static_cast<size_t>(g)]->dataType();
    if (present->dataType() == cacheType) continue;
    NDArray* stored = present->cast(cacheType);
    converted.push_back(stored);
    presents[static_cast<size_t>(g)] = stored;
  }
  helpers::kvScatterDynamic(position, status, statics.data(), presents.data(), groups, block.launchContext());
  for (NDArray* arr : converted) MmulHelper::deleteTemporary(arr);
  return Status::OK;
}

DECLARE_TYPES(kv_scatter_dynamic) {
  // RETAINED_OUTPUT: the status record keeps its first failure; a scatter
  // that succeeds and an advance write nothing to it.
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_RETAINED_OUTPUT);
  getOpDescriptor()->setAllowedInputTypes(DataType::ANY)->setAllowedOutputTypes({DataType::FLOAT32});
  // Group position 0 (the static cache) is written by a scatter, group
  // position 2 (the shared position scalar) by an advance.
  getOpDescriptor()->setInPlaceWrittenInputs({0, 2}, 3, 3);
  // Only the static cache write (position 0) is an idempotent overwrite; the
  // position scalar (position 2) advances in place and must still be snapshotted.
  getOpDescriptor()->setIdempotentInPlaceWrittenInputs({0}, 3, 3);
}

DECLARE_SHAPE_FN(kv_scatter_dynamic) {
  return SHAPELIST(ConstantShapeHelper::getInstance().vectorShapeInfo(helpers::KV_SCATTER_STATUS_WORDS,
                                                                      DataType::FLOAT32));
}

}  // namespace ops
}  // namespace sd

#endif
