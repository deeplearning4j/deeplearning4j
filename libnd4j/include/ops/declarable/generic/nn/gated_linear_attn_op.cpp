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
// @author Eclipse Deeplearning4j
//

#include <system/op_boilerplate.h>

#include <helpers/ConstantShapeHelper.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/llm.h>
#include <ops/declarable/helpers/gated_linear_attn.h>

#include <cmath>

namespace sd {
namespace ops {

#if NOT_EXCLUDED(OP_gated_linear_attn)
// The helpers (CPU and CUDA) address q, k, v, the gate and the output through one flat index over dense C-order
// [B,T,H,S] buffers of q's type, so an operand that is a strided view or F-ordered must be repacked first.
static bool glaIsDenseC(NDArray* arr) {
    LongType expected = 1;
    for (int d = arr->rankOf() - 1; d >= 0; d--) {
        if (arr->sizeAt(d) != 1 && arr->strideAt(d) != expected) return false;
        expected *= arr->sizeAt(d);
    }
    return true;
}

CUSTOM_OP_IMPL(gated_linear_attn, 3, 1, false, -2, 0) {
    auto q = INPUT_VARIABLE(0);
    auto k = INPUT_VARIABLE(1);
    auto v = INPUT_VARIABLE(2);
    NDArray* gate = block.width() > 3 ? INPUT_VARIABLE(3) : nullptr;
    auto output = OUTPUT_VARIABLE(0);

    REQUIRE_TRUE(q->rankOf() == 4, 0, "gated_linear_attn: q must be rank 4 [B,T,H,S], got %i", q->rankOf());
    REQUIRE_TRUE(k->isSameShape(q) && v->isSameShape(q), 0,
                 "gated_linear_attn: q, k, v must all be [B,T,H,S]");
    REQUIRE_TRUE(gate == nullptr || gate->isSameShape(q), 0,
                 "gated_linear_attn: gate (if present) must be [B,T,H,S]");
    if (q->isEmpty()) return Status::OK;

    const LongType S = q->sizeAt(3);
    const double scale = block.getTArguments()->size() > 0 ? T_ARG(0) : 1.0 / std::sqrt((double)S);

    // Every array this op allocates (the recurrent state, the dense copies of the operands, a dense result) is owned
    // by `owned` and retired once, at the end, by MmulHelper::deleteTemporary: the helper reads and writes them
    // asynchronously on the op's stream, so a plain delete (or a stack array's destructor) would hand their storage
    // back to the pool while that work is still queued.
    std::vector<NDArray*> owned;

    // GLA starts from zero recurrent state (matches ggml_gated_linear_attn).
    std::vector<LongType> stateShape = {q->sizeAt(0), q->sizeAt(2), S, S};
    NDArray* state = new NDArray('c', stateShape, q->dataType(), block.launchContext());
    owned.push_back(state);
    state->nullify();

    // The helpers read k, v and the gate, and write the output, as dense buffers of q's type T, while the descriptor
    // admits every float type for each operand and the output: an operand of another type is read with the wrong
    // element width (past the end when narrower), and a view is read from the wrong elements. Each such operand is
    // converted to a dense copy of type T first; a result that cannot be written directly is computed densely in T and
    // then converted into the output.
    const DataType qType = q->dataType();
    auto asDenseQType = [&](NDArray* arr) -> NDArray* {
        if (arr == nullptr || (arr->dataType() == qType && glaIsDenseC(arr))) return arr;
        NDArray* copy = arr->dataType() == qType ? arr->dup('c') : arr->cast(qType);
        if (!glaIsDenseC(copy)) {
            NDArray* repacked = copy->dup('c');
            MmulHelper::deleteTemporary(copy);
            copy = repacked;
        }
        owned.push_back(copy);
        return copy;
    };
    NDArray* qDense = asDenseQType(q);
    NDArray* kDense = asDenseQType(k);
    NDArray* vDense = asDenseQType(v);
    NDArray* gateDense = asDenseQType(gate);

    NDArray* result = output;
    if (output->dataType() != qType || !glaIsDenseC(output)) {
        std::vector<LongType> resultShape = {q->sizeAt(0), q->sizeAt(1), q->sizeAt(2), S};
        result = new NDArray('c', resultShape, qType, block.launchContext());
        owned.push_back(result);
    }

    helpers::gatedLinearAttn(block.launchContext(), qDense, kDense, vDense, gateDense, state, result, scale);
    if (result != output) output->assign(result);
    for (auto arr : owned) MmulHelper::deleteTemporary(arr);
    return Status::OK;
}
DECLARE_TYPES(gated_linear_attn) {
    getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS})->setAllowedOutputTypes({ALL_FLOATS})
        ->addTraits(OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING);
}
DECLARE_SHAPE_FN(gated_linear_attn) {
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inputShape->at(0))->primary());
}
#endif

}  // namespace ops
}  // namespace sd
