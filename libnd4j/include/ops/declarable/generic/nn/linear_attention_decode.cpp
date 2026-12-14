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

//
// linear_attention_decode — single-token decode step for linear attention.
//
// Implements the recurrent form of linear attention:
//   state_new = exp(-decay[h]) * state_old + k ⊗ v   (rank-1 outer-product update)
//   output    = q @ state_new                          (matrix-vector product)
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_linear_attention_decode)

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/llm.h>
#include <ops/declarable/helpers/linear_attention_decode.h>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(linear_attention_decode, 5, 1, false, 0, 0) {
    auto query      = INPUT_VARIABLE(0);  // [batch, 1, numHeads, headDimK]
    auto key        = INPUT_VARIABLE(1);  // [batch, 1, numHeads, headDimK]
    auto value      = INPUT_VARIABLE(2);  // [batch, 1, numHeads, headDimV]
    auto decayRates = INPUT_VARIABLE(3);  // [numHeads]
    auto state      = INPUT_VARIABLE(4);  // [batch, numHeads, headDimV, headDimK]
    auto output     = OUTPUT_VARIABLE(0); // [batch, 1, numHeads, headDimV]

    REQUIRE_TRUE(query->rankOf() == 4, 0,
                 "linear_attention_decode: query must be rank 4 [batch, 1, numHeads, headDimK], got %lld",
                 (long long)query->rankOf());
    REQUIRE_TRUE(key->rankOf() == 4, 0,
                 "linear_attention_decode: key must be rank 4, got %lld",
                 (long long)key->rankOf());
    REQUIRE_TRUE(value->rankOf() == 4, 0,
                 "linear_attention_decode: value must be rank 4, got %lld",
                 (long long)value->rankOf());
    REQUIRE_TRUE(decayRates->rankOf() == 1, 0,
                 "linear_attention_decode: decayRates must be rank 1 [numHeads], got %lld",
                 (long long)decayRates->rankOf());
    REQUIRE_TRUE(state->rankOf() == 4, 0,
                 "linear_attention_decode: state must be rank 4 [batch, numHeads, headDimV, headDimK], got %lld",
                 (long long)state->rankOf());
    REQUIRE_TRUE(query->sizeAt(1) == 1, 0,
                 "linear_attention_decode: seqLen dimension must be 1 for decode, got %lld",
                 (long long)query->sizeAt(1));

    // The helpers walk every operand with the query's batch / numHeads / headDimK and the value's headDimV, and
    // rewrite the state in place: an operand with smaller extents is read, and the state written, past its end.
    const sd::LongType batch = query->sizeAt(0);
    const sd::LongType numHeads = query->sizeAt(2);
    const sd::LongType headDimK = query->sizeAt(3);
    const sd::LongType headDimV = value->sizeAt(3);
    REQUIRE_TRUE(key->sizeAt(0) == batch && key->sizeAt(1) == 1 && key->sizeAt(2) == numHeads &&
                     key->sizeAt(3) == headDimK,
                 0, "linear_attention_decode: key must be [batch, 1, numHeads, headDimK] = [%lld, 1, %lld, %lld] as the "
                    "query, got %s",
                 (long long)batch, (long long)numHeads, (long long)headDimK, ShapeUtils::shapeAsString(key).c_str());
    REQUIRE_TRUE(value->sizeAt(0) == batch && value->sizeAt(1) == 1 && value->sizeAt(2) == numHeads, 0,
                 "linear_attention_decode: value must be [batch, 1, numHeads, headDimV] = [%lld, 1, %lld, headDimV] as "
                 "the query, got %s",
                 (long long)batch, (long long)numHeads, ShapeUtils::shapeAsString(value).c_str());
    REQUIRE_TRUE(decayRates->sizeAt(0) == numHeads, 0,
                 "linear_attention_decode: decayRates must be [numHeads] = [%lld], got %s", (long long)numHeads,
                 ShapeUtils::shapeAsString(decayRates).c_str());
    REQUIRE_TRUE(state->sizeAt(0) == batch && state->sizeAt(1) == numHeads && state->sizeAt(2) == headDimV &&
                     state->sizeAt(3) == headDimK,
                 0, "linear_attention_decode: state must be [batch, numHeads, headDimV, headDimK] = [%lld, %lld, %lld, "
                    "%lld], got %s",
                 (long long)batch, (long long)numHeads, (long long)headDimV, (long long)headDimK,
                 ShapeUtils::shapeAsString(state).c_str());
    REQUIRE_TRUE(output->sizeAt(0) == batch && output->sizeAt(1) == 1 && output->sizeAt(2) == numHeads &&
                     output->sizeAt(3) == headDimV,
                 0, "linear_attention_decode: output must be [batch, 1, numHeads, headDimV] = [%lld, 1, %lld, %lld], "
                    "got %s",
                 (long long)batch, (long long)numHeads, (long long)headDimV, ShapeUtils::shapeAsString(output).c_str());

    // The helpers keep query, key, value and the output in one storage type (the state and the decay rates keep their
    // own) and reject anything else, while the descriptor admits any float type for each operand: key and value of
    // another type are converted to the query's, and an output of another type is produced in it and converted.
    const DataType queryType = query->dataType();
    std::vector<NDArray*> owned;
    auto asQueryType = [&](NDArray* arr) -> NDArray* {
        if (arr->dataType() == queryType) return arr;
        NDArray* converted = arr->cast(queryType);
        owned.push_back(converted);
        return converted;
    };
    NDArray* keyOfQueryType = asQueryType(key);
    NDArray* valueOfQueryType = asQueryType(value);
    NDArray* result = output;
    if (output->dataType() != queryType) {
        std::vector<sd::LongType> resultShape = {batch, 1, numHeads, headDimV};
        result = new NDArray('c', resultShape, queryType, block.launchContext());
        owned.push_back(result);
    }

    helpers::linearAttentionDecode(block.launchContext(), query, keyOfQueryType, valueOfQueryType, decayRates, state,
                                   result);
    if (result != output) output->assign(result);
    // The converted key / value and the dense result are read by the helper (and the assign above) asynchronously on
    // the op's stream: retire them on it with MmulHelper::deleteTemporary instead of returning the storage to the
    // pool with a plain delete that nothing orders after that work.
    for (auto arr : owned) MmulHelper::deleteTemporary(arr);

    return sd::Status::OK;
}

DECLARE_TYPES(linear_attention_decode) {
  getOpDescriptor()->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()
        ->setAllowedInputTypes({ALL_FLOATS})
        ->setAllowedOutputTypes({ALL_FLOATS})
        ->setInPlaceWrittenInputs({4}, 5);
}

DECLARE_SHAPE_FN(linear_attention_decode) {
    auto queryShape = inputShape->at(0);  // [batch, 1, numHeads, headDimK]
    auto valueShape = inputShape->at(2);  // [batch, 1, numHeads, headDimV]

    auto batch    = shape::sizeAt(queryShape, 0);
    auto numHeads = shape::sizeAt(queryShape, 2);
    auto headDimV = shape::sizeAt(valueShape, 3);

    auto outputShape = ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(queryShape), 'c', {batch, 1, numHeads, headDimV});

    return SHAPELIST(outputShape);
}

}  // namespace ops
}  // namespace sd

#endif
