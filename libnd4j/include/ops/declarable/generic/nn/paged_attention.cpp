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

#if NOT_EXCLUDED(OP_paged_attention_forward)

#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/paged_attention.h>

namespace sd {
namespace ops {

// ──────────────────────────────────────────────────────────────────────────
// paged_attention_forward
//
// Computes scaled dot-product attention with K/V gathered from a block pool
// via page table indirection. Optimized for decode (query seqLen = 1).
//
// Input 0: query          [batch, 1, numHeads, headDim]
// Input 1: keyBlockPool   [numBlocks, blockSize, numKvHeads, headDim]
// Input 2: valueBlockPool [numBlocks, blockSize, numKvHeads, headDim]
// Input 3: pageTables     [batch, maxBlocksPerSeq] int32
// Input 4: contextLens    [batch] int32
//
// IArgs: 0=blockSize, 1=numHeads, 2=numKvHeads, 3=headDim
// TArgs: 0=scale (0 = auto)
//
// Output 0: [batch, 1, numHeads, headDim]
// ──────────────────────────────────────────────────────────────────────────
CUSTOM_OP_IMPL(paged_attention_forward, 5, 1, false, 1, 4) {
  auto query          = INPUT_VARIABLE(0);
  auto keyBlockPool   = INPUT_VARIABLE(1);
  auto valueBlockPool = INPUT_VARIABLE(2);
  auto pageTables     = INPUT_VARIABLE(3);
  auto contextLens    = INPUT_VARIABLE(4);
  auto output         = OUTPUT_VARIABLE(0);

  int blockSize  = INT_ARG(0);
  int numHeads   = INT_ARG(1);
  int numKvHeads = INT_ARG(2);
  int headDim    = INT_ARG(3);
  double scale    = static_cast<double>(T_ARG(0));

  REQUIRE_TRUE(query->rankOf() == 4, 0,
               "paged_attention_forward: query must be rank 4, got %d", query->rankOf());
  REQUIRE_TRUE(keyBlockPool->rankOf() == 4, 0,
               "paged_attention_forward: keyBlockPool must be rank 4, got %d", keyBlockPool->rankOf());
  REQUIRE_TRUE(valueBlockPool->rankOf() == 4, 0,
               "paged_attention_forward: valueBlockPool must be rank 4, got %d", valueBlockPool->rankOf());
  REQUIRE_TRUE(pageTables->rankOf() == 2, 0,
               "paged_attention_forward: pageTables must be rank 2, got %d", pageTables->rankOf());
  REQUIRE_TRUE(contextLens->rankOf() == 1, 0,
               "paged_attention_forward: contextLens must be rank 1, got %d", contextLens->rankOf());
  REQUIRE_TRUE(blockSize > 0, 0,
               "paged_attention_forward: blockSize must be > 0, got %d", blockSize);

  // The helpers address the pools as [numBlocks, blockSize, numKvHeads, headDim] (the CUDA kernel with
  // flat offsets built from the iArgs), one query row per sequence, and the page table / context lengths
  // by batch row. Every extent they read must therefore be the one the iArgs promise; a pool whose
  // block, head or dim extent differs, or metadata with fewer rows than the batch, is read out of bounds.
  // A zero iArg falls back to the query's extent exactly as the helpers do.
  const LongType effHeads = numHeads > 0 ? static_cast<LongType>(numHeads) : query->sizeAt(2);
  const LongType effHeadDim = headDim > 0 ? static_cast<LongType>(headDim) : query->sizeAt(3);
  const LongType effKvHeads = numKvHeads > 0 ? static_cast<LongType>(numKvHeads) : effHeads;
  REQUIRE_TRUE(query->sizeAt(1) == 1, 0,
               "paged_attention_forward: query must be a single decode position [batch, 1, numHeads, headDim], got seqLen %lld",
               query->sizeAt(1));
  REQUIRE_TRUE(query->sizeAt(2) == effHeads && query->sizeAt(3) == effHeadDim, 0,
               "paged_attention_forward: query [..., %lld, %lld] must match numHeads (%lld) and headDim (%lld)",
               query->sizeAt(2), query->sizeAt(3), effHeads, effHeadDim);
  REQUIRE_TRUE(keyBlockPool->sizeAt(1) == blockSize && keyBlockPool->sizeAt(2) == effKvHeads &&
                   keyBlockPool->sizeAt(3) == effHeadDim,
               0,
               "paged_attention_forward: keyBlockPool must be [numBlocks, blockSize=%d, numKvHeads=%lld, headDim=%lld], "
               "got [%lld, %lld, %lld, %lld]",
               blockSize, effKvHeads, effHeadDim, keyBlockPool->sizeAt(0), keyBlockPool->sizeAt(1),
               keyBlockPool->sizeAt(2), keyBlockPool->sizeAt(3));
  REQUIRE_TRUE(valueBlockPool->sizeAt(0) == keyBlockPool->sizeAt(0) && valueBlockPool->sizeAt(1) == keyBlockPool->sizeAt(1) &&
                   valueBlockPool->sizeAt(2) == keyBlockPool->sizeAt(2) && valueBlockPool->sizeAt(3) == keyBlockPool->sizeAt(3),
               0, "paged_attention_forward: key and value pools must share [numBlocks, blockSize, numKvHeads, headDim]");
  REQUIRE_TRUE(pageTables->sizeAt(0) >= query->sizeAt(0) && contextLens->sizeAt(0) >= query->sizeAt(0), 0,
               "paged_attention_forward: pageTables rows (%lld) and contextLens (%lld) must cover the batch (%lld)",
               pageTables->sizeAt(0), contextLens->sizeAt(0), query->sizeAt(0));

  helpers::PagedAttentionConfig config;
  config.blockSize  = blockSize;
  config.numHeads   = numHeads;
  config.numKvHeads = numKvHeads;
  config.headDim    = headDim;
  config.scale      = scale;
  config.isCausal   = true;

  helpers::pagedAttentionForward(query, keyBlockPool, valueBlockPool,
                                  pageTables, contextLens, output,
                                  config, block.launchContext());

  return sd::Status::OK;
}

DECLARE_TYPES(paged_attention_forward) {
  getOpDescriptor()->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})
      ->setAllowedInputTypes(1, {ALL_FLOATS})
      ->setAllowedInputTypes(2, {ALL_FLOATS})
      ->setAllowedInputTypes(3, {INT32})
      ->setAllowedInputTypes(4, {INT32})
      ->setAllowedOutputTypes(0, {ALL_FLOATS});
}

DECLARE_SHAPE_FN(paged_attention_forward) {
  // Output shape = same as query: [batch, 1, numHeads, headDim]
  auto queryShape = inputShape->at(0);
  auto rank = shape::rank(queryShape);
  std::vector<sd::LongType> outShape(rank);
  for (int i = 0; i < rank; i++) {
    outShape[i] = shape::sizeAt(queryShape, static_cast<sd::LongType>(i));
  }
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
      ArrayOptions::dataType(queryShape), shape::order(queryShape), outShape));
}

}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_paged_attention_forward)


#if NOT_EXCLUDED(OP_paged_kv_append)

#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/paged_attention.h>

namespace sd {
namespace ops {

// ──────────────────────────────────────────────────────────────────────────
// paged_kv_append
//
// Appends new KV entries to a paged block pool via page table indirection.
//
// Input 0: keyBlockPool   [numBlocks, blockSize, numKvHeads, headDim] (modified where output 0 aliases it)
// Input 1: valueBlockPool [numBlocks, blockSize, numKvHeads, headDim] (modified)
// Input 2: newKeys        [batch, newLen, numKvHeads, headDim]
// Input 3: newValues      [batch, newLen, numKvHeads, headDim]
// Input 4: pageTables     [batch, maxBlocksPerSeq] int32
// Input 5: contextLens    [batch] int32 (lengths BEFORE append)
//
// IArgs: 0=blockSize
//
// Output 0: keyBlockPool with the new keys appended, declared a view of input 0
// (the key pool itself where the output aliases it, else a new array holding a
// copy of it)
// ──────────────────────────────────────────────────────────────────────────
CUSTOM_OP_IMPL(paged_kv_append, 6, 1, false, 0, 1) {
  auto keyBlockPool   = INPUT_VARIABLE(0);
  auto valueBlockPool = INPUT_VARIABLE(1);
  auto newKeys        = INPUT_VARIABLE(2);
  auto newValues      = INPUT_VARIABLE(3);
  auto pageTables     = INPUT_VARIABLE(4);
  auto contextLens    = INPUT_VARIABLE(5);
  auto output         = OUTPUT_VARIABLE(0);

  int blockSize = INT_ARG(0);

  REQUIRE_TRUE(keyBlockPool->rankOf() == 4, 0,
               "paged_kv_append: keyBlockPool must be rank 4, got %d", keyBlockPool->rankOf());
  REQUIRE_TRUE(valueBlockPool->rankOf() == 4, 0,
               "paged_kv_append: valueBlockPool must be rank 4, got %d", valueBlockPool->rankOf());
  REQUIRE_TRUE(newKeys->rankOf() == 4, 0,
               "paged_kv_append: newKeys must be rank 4, got %d", newKeys->rankOf());
  REQUIRE_TRUE(newValues->rankOf() == 4, 0,
               "paged_kv_append: newValues must be rank 4, got %d", newValues->rankOf());
  REQUIRE_TRUE(pageTables->rankOf() == 2 && contextLens->rankOf() == 1, 0,
               "paged_kv_append: pageTables must be rank 2 and contextLens rank 1");
  REQUIRE_TRUE(blockSize > 0, 0,
               "paged_kv_append: blockSize must be > 0, got %d", blockSize);
  REQUIRE_TRUE(keyBlockPool->sizeAt(1) == blockSize &&
                   valueBlockPool->sizeAt(0) == keyBlockPool->sizeAt(0) &&
                   valueBlockPool->sizeAt(1) == keyBlockPool->sizeAt(1) &&
                   valueBlockPool->sizeAt(2) == keyBlockPool->sizeAt(2) &&
                   valueBlockPool->sizeAt(3) == keyBlockPool->sizeAt(3),
               0, "paged_kv_append: key and value pools must share [blocks, blockSize, heads, dim]");
  REQUIRE_TRUE(newValues->sizeAt(0) == newKeys->sizeAt(0) && newValues->sizeAt(1) == newKeys->sizeAt(1) &&
                   newValues->sizeAt(2) == newKeys->sizeAt(2) && newValues->sizeAt(3) == newKeys->sizeAt(3),
               0, "paged_kv_append: newValues must match newKeys shape");
  REQUIRE_TRUE(newKeys->sizeAt(2) == keyBlockPool->sizeAt(2) &&
                   newKeys->sizeAt(3) == keyBlockPool->sizeAt(3) &&
                   pageTables->sizeAt(0) == newKeys->sizeAt(0) &&
                   contextLens->sizeAt(0) == newKeys->sizeAt(0),
               0, "paged_kv_append: batch/head/dim extents must match pools and metadata");

  // Output is declared a view of input 0 (ARRAY_COPY_OFFSET_INPUT_0). Where
  // the output is created over input 0 from that flag it aliases keyBlockPool;
  // the DSP plan and native-only execution instead allocate it as a new dense
  // array (ADR-0131), which nothing pre-fills (OP_TRAIT_FULLY_WRITING).
  // NDArray::assign has no self-assign short-circuit, so copy exactly when the
  // output is not already the key pool. Every compiled lane's central program
  // (PagedKvAppendStageHooks.h) makes the same copy as its carry stage.
  const bool outputAliasesKeyPool = output->dataBuffer() == keyBlockPool->dataBuffer() &&
                                     output->offset() == keyBlockPool->offset();
  if (!outputAliasesKeyPool) {
    output->assign(keyBlockPool);
  }

  helpers::pagedKvCacheAppend(output, valueBlockPool,
                               newKeys, newValues,
                               pageTables, contextLens,
                               blockSize, block.launchContext());

  // Both pools are documented "modified in-place" (DECLARE_TYPES below,
  // PagedKvAppend.java). valueBlockPool has no separate output, so the
  // append above is always its one true buffer, written directly -
  // unconditionally in-place. keyBlockPool is not a separate sink: its updated
  // content is output 0, which is the key pool itself where the output aliases
  // it and the copy made above where it does not (DSP plan, native-only), in
  // which case input 0 keeps its pre-append content. Input 0 is deliberately
  // not declared via setInPlaceWrittenInputs, which DECLARE_TYPES below does
  // not (and must not) do.

  return sd::Status::OK;
}

DECLARE_TYPES(paged_kv_append) {
  // The INT32 block table and slot metadata (inputs 4, 5) are INDEX inputs (ADR-0166 "Input roles").
  getOpDescriptor()->addInputRole(InputRole::INDEX, {4, 5}, 6, 6);
  // Output is declared a view of input 0 (see DECLARE_SHAPE_FN:
  // ARRAY_COPY_OFFSET_INPUT_0). Shape derives from input shape + iArgs only —
  // NOT value-dependent. Tagging it value-dependent causes SHAPES_FROZEN
  // LIFECYCLE_ERROR false positives in DSP shape-prepass/replay when input
  // shapes change.
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})
      ->setAllowedInputTypes(1, {ALL_FLOATS})
      ->setAllowedInputTypes(2, {ALL_FLOATS})
      ->setAllowedInputTypes(3, {ALL_FLOATS})
      ->setAllowedInputTypes(4, {INT32})
      ->setAllowedInputTypes(5, {INT32})
      ->setAllowedOutputTypes(0, {ALL_FLOATS})
      // Output 0 is the updated key pool (declared a view of input 0). The
      // value pool is a separate indexed side effect and must be visible to
      // DSP alias/replay ownership tracking.
      ->setInPlaceWrittenInputs({1}, 6)
      ->setIdempotentInPlaceWrittenInputs({1}, 6);
}

DECLARE_SHAPE_FN(paged_kv_append) {
  // Output has the key pool's shape and is declared a view of input 0
  // (keyBlockPool).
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

#endif  // NOT_EXCLUDED(OP_paged_kv_append)
