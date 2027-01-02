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

#include <system/op_boilerplate.h>
#include <execution/ExpertStreamStore.h>
#include <helpers/ConstantShapeHelper.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/headers/llm.h>

#include <vector>

namespace sd {
namespace ops {

/**
 * moe_stream_ffn — SSD/tiered-cache streaming routed Mixture-of-Experts FFN.
 *
 * Streams routed experts on demand from an ExpertStreamStore (3-tier discrete GPU:
 * VRAM <- pinned Host RAM <- NVMe io_uring/O_DIRECT, or 2-tier unified/CPU: RAM <- NVMe)
 * and executes directly through moeIndexedFfnExtended with hit/miss compute/IO overlap
 * and automatic wave splitting for wide prefill.
 *
 * Inputs:
 *   0: x            [batch, seq, D_in] or [tokens, D_in] floating
 *   1: topkIdx      [batch, seq, K] or [tokens, K] INT32/INT64
 *   2: topkWeights  [batch, seq, K] or [tokens, K] floating
 *   3: routerProbs  (optional) [batch, seq, E] or [tokens, E] floating (used only when CAR is enabled)
 *
 * Integer args (iArgs):
 *   0: storeId      int64 handle registered in ExpertStreamStore::registerStore()
 *   1: layerIdx     MoE layer index registered in that store
 *   2: actKind      0=clamped_sq_relu, 1=sq_relu, 2=silu, 3=swiglu (default 3)
 *   3: floatOutput  0=preserve x dtype, 1=FLOAT32 output (default 0)
 *   4: allowCar     0=strict exact routing, 1=allow decode-only bounded CAR if enabled on store (default 1)
 *
 * Floating args (tArgs):
 *   0: clampScale   (optional, default 0.0)
 *
 * Output:
 *   0: output       same shape as x, dtype FLOAT32 if floatOutput==1 else x->dataType()
 */
#if NOT_EXCLUDED(OP_moe_stream_ffn)
CUSTOM_OP_IMPL(moe_stream_ffn, 3, 1, false, -2, 2) {
    REQUIRE_TRUE(block.width() == 3 || block.width() == 4, 0,
                 "moe_stream_ffn: expected 3 inputs (x, topkIdx, topkWeights) or 4 (+ routerProbs), got %d",
                 block.width());
    REQUIRE_TRUE(block.numI() >= 2, 0,
                 "moe_stream_ffn: requires at least 2 iArgs [storeId, layerIdx], got %d",
                 static_cast<int>(block.numI()));

    auto xIn = INPUT_VARIABLE(0);
    auto idxIn = INPUT_VARIABLE(1);
    auto wgtIn = INPUT_VARIABLE(2);
    auto probsIn = block.width() >= 4 ? INPUT_VARIABLE(3) : nullptr;
    auto out = OUTPUT_VARIABLE(0);

    const LongType storeId = INT_ARG(0);
    const int layerIdx = static_cast<int>(INT_ARG(1));
    const int actKind = block.numI() > 2 ? static_cast<int>(INT_ARG(2)) : 3;
    const int floatOut = block.numI() > 3 ? static_cast<int>(INT_ARG(3)) : 0;
    const bool allowCar = block.numI() > 4 ? (INT_ARG(4) != 0) : true;
    const float clampScale = block.numT() > 0 ? static_cast<float>(T_ARG(0)) : 0.0f;

    REQUIRE_TRUE(actKind >= 0 && actKind <= 3, 0,
                 "moe_stream_ffn: actKind must be in [0, 3], got %d", actKind);
    REQUIRE_TRUE(floatOut == 0 || floatOut == 1, 0,
                 "moe_stream_ffn: floatOutput must be 0 or 1, got %d", floatOut);
    REQUIRE_TRUE(xIn->isR() && xIn->rankOf() >= 2, 0,
                 "moe_stream_ffn: x must be floating rank >= 2, got rank %i", xIn->rankOf());
    REQUIRE_TRUE(idxIn->rankOf() == xIn->rankOf() && wgtIn->rankOf() == xIn->rankOf(), 0,
                 "moe_stream_ffn: topkIdx and topkWeights must match x rank (%i)", xIn->rankOf());
    REQUIRE_TRUE(idxIn->dataType() == DataType::INT32 || idxIn->dataType() == DataType::INT64, 0,
                 "moe_stream_ffn: topkIdx must be INT32 or INT64");
    REQUIRE_TRUE(wgtIn->isR(), 0, "moe_stream_ffn: topkWeights must be floating");
    REQUIRE_TRUE(wgtIn->sizeAt(-1) == idxIn->sizeAt(-1), 0,
                 "moe_stream_ffn: topkWeights K dim mismatch");
    for (int d = 0; d < xIn->rankOf() - 1; ++d) {
        REQUIRE_TRUE(idxIn->sizeAt(d) == xIn->sizeAt(d) && wgtIn->sizeAt(d) == xIn->sizeAt(d), 0,
                     "moe_stream_ffn: leading dimensions of topkIdx/topkWeights must match x");
    }

    auto store = execution::ExpertStreamStore::lookupStore(storeId);
    REQUIRE_TRUE(store != nullptr, 0,
                 "moe_stream_ffn: unknown or closed ExpertStreamStore id=%lld",
                 static_cast<long long>(storeId));

    return store->executeLayer(block.launchContext(), layerIdx, xIn, idxIn, wgtIn, probsIn,
                               out, actKind, clampScale, allowCar);
}

DECLARE_TYPES(moe_stream_ffn) {
    // moe_stream_ffn reads routed expert indices back to the host to probe ExpertStreamStore
    // and issue NVMe io_uring/O_DIRECT reads + dynamic CUDA launches, so it MUST NOT be merged
    // into a CUDA graph capture segment.
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {INT32, INT64})
        ->setAllowedInputTypes(2, {ALL_FLOATS})
        ->setAllowedInputTypes(3, {ALL_FLOATS})
        ->setAllowedOutputTypes({ALL_FLOATS})
        ->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_HOST_READBACK);
}

DECLARE_SHAPE_FN(moe_stream_ffn) {
    auto xShape = inputShape->at(0);
    const int rank = shape::rank(xShape);
    REQUIRE_TRUE(rank >= 2, 0, "moe_stream_ffn: x must have rank >= 2");
    const int floatOut = block.numI() > 3 ? static_cast<int>(INT_ARG(3)) : 0;
    const DataType outType = (floatOut == 1) ? DataType::FLOAT32 : ArrayOptions::dataType(xShape);
    std::vector<LongType> outDims(static_cast<size_t>(rank));
    for (int d = 0; d < rank; ++d) {
        outDims[static_cast<size_t>(d)] = shape::sizeAt(xShape, d);
    }
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(outType, 'c', outDims));
}
#endif  // NOT_EXCLUDED(OP_moe_stream_ffn)

}  // namespace ops
}  // namespace sd
