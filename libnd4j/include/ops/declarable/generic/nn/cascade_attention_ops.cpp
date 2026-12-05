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
#if NOT_EXCLUDED(OP_cascade_attention)

#include <math/templatemath.h>
#include <ops/declarable/headers/llm.h>
#include <ops/declarable/helpers/cascade_attention.h>

namespace sd {
namespace ops {

/**
 * Cascade Attention — chunked attention for long-context KV cache.
 *
 * Splits KV into chunks, computes per-chunk attention, merges with log-sum-exp.
 *
 * Inputs:
 *   0: query  [batch, heads, queryLen, headDim]
 *   1: key    [batch, heads, kvLen, headDim]
 *   2: value  [batch, heads, kvLen, headDim]
 *
 * Output:
 *   0: attention output [batch, heads, queryLen, headDim]
 *
 * Int args:
 *   0: chunkSize (default: 512)
 *
 * Float args:
 *   0: scale; absent or 0 means 1/sqrt(headDim)
 *
 * Empty inputs (the op declares EMPTY_EXECUTE in headers/llm.h, so the framework never skips it): an empty
 * KV cache (kvLen == 0) attends to nothing, so the helper writes a zero row for every query position, as the
 * FULLY_WRITING trait promises; an empty query has an empty output and nothing to write.
 */
CUSTOM_OP_IMPL(cascade_attention, 3, 1, false, 0, 0) {
    auto query = INPUT_VARIABLE(0);
    auto key = INPUT_VARIABLE(1);
    auto value = INPUT_VARIABLE(2);
    auto output = OUTPUT_VARIABLE(0);

    REQUIRE_TRUE(query->rankOf() == 4, 0,
                 "cascade_attention: query must be rank 4 [batch, heads, queryLen, headDim], got %lld",
                 (long long)query->rankOf());
    REQUIRE_TRUE(key->rankOf() == 4, 0,
                 "cascade_attention: key must be rank 4, got %lld",
                 (long long)key->rankOf());
    REQUIRE_TRUE(value->rankOf() == 4, 0,
                 "cascade_attention: value must be rank 4, got %lld",
                 (long long)value->rankOf());

    int chunkSize = block.getIArguments()->size() > 0 ? INT_ARG(0) : 512;
    REQUIRE_TRUE(chunkSize > 0, 0, "cascade_attention: chunkSize must be positive, got %d", chunkSize);

    // The helpers walk key/value with the query's batch, head and headDim extents (and the key's kvLen over
    // the value): any smaller extent is read out of bounds.
    REQUIRE_TRUE(key->sizeAt(0) == query->sizeAt(0) && key->sizeAt(1) == query->sizeAt(1) &&
                     key->sizeAt(3) == query->sizeAt(3),
                 0,
                 "cascade_attention: key [%lld, %lld, kvLen, %lld] must match the query batch/heads/headDim [%lld, %lld, queryLen, %lld]",
                 key->sizeAt(0), key->sizeAt(1), key->sizeAt(3), query->sizeAt(0), query->sizeAt(1), query->sizeAt(3));
    REQUIRE_TRUE(value->sizeAt(0) == key->sizeAt(0) && value->sizeAt(1) == key->sizeAt(1) &&
                     value->sizeAt(2) == key->sizeAt(2) && value->sizeAt(3) == key->sizeAt(3),
                 0, "cascade_attention: value must have the key's shape [batch, heads, kvLen, headDim]");

    // An empty query (a zero batch, head, queryLen or headDim extent) has an empty output: nothing to write.
    // The framework no longer skips an op that declares EMPTY_EXECUTE, so the body owns this case.
    if (output->isEmpty()) return sd::Status::OK;

    auto headDim = query->sizeAt(3);
    // scale: absent or 0 means auto = 1/sqrt(headDim), as two_way_cross_attention and every sibling attention op
    // read it (an explicit 0 used to be taken literally and gave every score 0, a uniform softmax).
    double scale = block.getTArguments()->size() > 0 ? T_ARG(0) : 0.0;
    if (scale == 0.0) {
        scale = 1.0 / sd::math::sd_sqrt<double, double>(static_cast<double>(headDim));
    }

    helpers::cascadeAttention(block.launchContext(), query, key, value, output, chunkSize, scale);

    return sd::Status::OK;
}

DECLARE_TYPES(cascade_attention) {
  getOpDescriptor()->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
    getOpDescriptor()->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(cascade_attention) {
    // Output shape = query shape
    auto inShape = inputShape->at(0);
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inShape)->primary());
}

}  // namespace ops
}  // namespace sd

#endif
