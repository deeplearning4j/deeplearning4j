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
// @author Adam Gibson
//
// multi_lora_matmul - Batched LoRA GEMM with per-row adapter selection
//
// For multi-LoRA serving: each row in the batch can use a different LoRA adapter.
// Y[i] = X[i] @ W + alpha * X[i] @ A[adapter[i]] @ B[adapter[i]]
//
// CUTLASS grouped GEMM handles the variable-adapter batching efficiently.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_multi_lora_matmul)

#include <system/common.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/headers/llm.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/helpers/gather.h>
#include <ops/declarable/helpers/where.h>

namespace sd {
namespace ops {

// Executes the exact node sequence of kMultiLoraMatmulGraph
// (libnd4j/include/graph/kernelspec/impl/RowGraph.cpp:1035-1110) so that this native
// path and the RowGraph replay call the same batched-GEMM primitives (MmulHelper::matmul
// on rank-3 operands -> MmulHelper::tryBlasStridedBatched) instead of native issuing its
// own per-row M==1 GEMMs, which hit a different cuBLAS row-vector fast path
// (MmulHelper.cu's mmulMxM rowVectorFastPath) than the replay's strided-batched call for
// the identical contraction -- see /tmp/multi-lora-lokr-findings.md Q1.
CUSTOM_OP_IMPL(multi_lora_matmul, 5, 1, false, 0, 0) {
    auto input = INPUT_VARIABLE(0);          // [batch, in_features]
    auto baseWeight = INPUT_VARIABLE(1);     // [in_features, out_features]
    auto loraAWeights = INPUT_VARIABLE(2);   // [num_adapters, in_features, rank]
    auto loraBWeights = INPUT_VARIABLE(3);   // [num_adapters, rank, out_features]
    auto adapterIds = INPUT_VARIABLE(4);     // [batch] INT64 adapter ID per row
    auto output = OUTPUT_VARIABLE(0);        // [batch, out_features]

    const double alpha = T_ARG_OR(0, 1.0);        // LoRA scaling factor

    auto batch = input->sizeAt(0);
    auto inFeatures = input->sizeAt(1);
    auto outFeatures = baseWeight->sizeAt(1);
    auto numAdapters = loraAWeights->sizeAt(0);
    auto rank = loraAWeights->sizeAt(2);

    // Node 0: base = input @ baseWeight (RowGraph.cpp:1041-1047). Rank-2 x rank-2, so
    // MmulHelper::matmul would also route here through its own internal mmul()/mmulMxM
    // dispatch -- same call either way, kept as the existing entry point.
    MmulHelper::mmul(input, baseWeight, output, 1.0f, 0.0f);

    // No adapter can ever be valid (adapterId >= numAdapters always holds), so every row's
    // "select" would read base -- output already holds exactly that. Short-circuit instead of
    // feeding a zero-length dim-0 into helpers::gather below, which (unlike the gather op's
    // own CUSTOM_OP_IMPL wrapper) does not itself guard an empty input.
    if (batch == 0 || numAdapters == 0) return sd::Status::OK;

    auto ctx = block.launchContext();
    const auto dtype = output->dataType();

    // Node 1: aRows = gather(loraAWeights, adapterIds, axis=0) -> [B,in,r] (RowGraph.cpp:1048-1054).
    auto aRows = NDArrayFactory::create('c', std::vector<sd::LongType>{batch, inFeatures, rank}, dtype, ctx);
    helpers::gather(ctx, loraAWeights, adapterIds, aRows, {(sd::LongType)0});

    // Node 2: bRows = gather(loraBWeights, adapterIds, axis=0) -> [B,r,out] (RowGraph.cpp:1055-1061).
    auto bRows = NDArrayFactory::create('c', std::vector<sd::LongType>{batch, rank, outFeatures}, dtype, ctx);
    helpers::gather(ctx, loraBWeights, adapterIds, bRows, {(sd::LongType)0});

    // Node 3: xRows = reshape(input, [B,1,in]) -- a view aliasing input, never a copy for
    // the contiguous input this op requires (RowGraph.cpp:1062-1069).
    std::vector<sd::LongType> xRowsShape = {batch, 1, inFeatures};
    auto xRows = input->reshape('c', xRowsShape, false);

    // Node 4: inter = xRows @ aRows, batched rank-3 matmul -> MmulHelper::tryBlasStridedBatched
    // (RowGraph.cpp:1070-1076).
    auto intermediate = NDArrayFactory::create('c', std::vector<sd::LongType>{batch, 1, rank}, dtype, ctx);
    MmulHelper::matmul(xRows, aRows, intermediate, false, false, 1.0, 0.0);

    // Node 5: loraRows = inter @ bRows, batched rank-3 matmul (RowGraph.cpp:1077-1083).
    auto loraRows = NDArrayFactory::create('c', std::vector<sd::LongType>{batch, 1, outFeatures}, dtype, ctx);
    MmulHelper::matmul(intermediate, bRows, loraRows, false, false, 1.0, 0.0);

    // Node 6: lora = reshape(loraRows, [B,out]) -- view aliasing node 5 (RowGraph.cpp:1084-1090).
    std::vector<sd::LongType> loraShape = {batch, outFeatures};
    auto lora = loraRows->reshape('c', loraShape, false);

    // Node 7: scaled = lora * alpha (RowGraph.cpp:1091-1092). Alpha is applied HERE as its
    // own mul_scalar, after the second matmul -- NOT folded into either matmul's alpha, to
    // match the RowGraph's own node order.
    auto scaled = NDArrayFactory::create('c', loraShape, dtype, ctx);
    lora->applyScalar(scalar::Multiply, alpha, scaled);

    // Node 8: combined = base + scaled (RowGraph.cpp:1093-1094). output currently holds
    // "base" from node 0 above.
    auto combined = NDArrayFactory::create('c', loraShape, dtype, ctx);
    output->applyPairwiseTransform(pairwise::Add, scaled, combined);

    // Nodes 9-11: adapterOnes = ones_as(reduce_sum(reduce_sum(loraAWeights, axis=2), axis=1))
    // (RowGraph.cpp:1095-1102). The two reduce_sum calls only derive the [numAdapters] shape;
    // ones_as (generic/tensor/ones_as.cpp) unconditionally overwrites every element to 1
    // regardless of the reduced values, so building a [numAdapters]-shaped ones tensor
    // directly produces the identical result without the discarded reduction work.
    auto adapterOnes = NDArrayFactory::create('c', std::vector<sd::LongType>{numAdapters}, dtype, ctx);
    int one = 1;
    adapterOnes->assign(one);

    // Node 12: valid = gather(adapterOnes, adapterIds, axis=0) -> [B]; gather zero-fills an
    // out-of-range adapterId's slice, so valid is 1 for an in-range id and 0 otherwise
    // (RowGraph.cpp:1103-1105, ADR-0128).
    auto valid = NDArrayFactory::create('c', std::vector<sd::LongType>{batch}, dtype, ctx);
    helpers::gather(ctx, adapterOnes, adapterIds, valid, {(sd::LongType)0});

    // Node 13 (real output 0): output = select(valid, combined, base) (RowGraph.cpp:1106-1107).
    // output still holds "base" here, so y and z both alias output: a per-row select is safe
    // to write back in place (the invalid-row branch rewrites output[row] with its own
    // unchanged value).
    helpers::_whereElementWise(ctx, *valid, *combined, *output, *output, true);

    // The matmuls, gathers and selects above read these temporaries asynchronously on the op's stream: each is
    // retired behind that work by MmulHelper::deleteTemporary instead of a plain delete. A view (xRows, lora)
    // only loses its object and goes before the array whose storage it shares.
    MmulHelper::deleteTemporary(aRows);
    MmulHelper::deleteTemporary(bRows);
    MmulHelper::deleteTemporary(xRows);
    MmulHelper::deleteTemporary(intermediate);
    MmulHelper::deleteTemporary(lora);
    MmulHelper::deleteTemporary(loraRows);
    MmulHelper::deleteTemporary(scaled);
    MmulHelper::deleteTemporary(combined);
    MmulHelper::deleteTemporary(adapterOnes);
    MmulHelper::deleteTemporary(valid);

    return sd::Status::OK;
}

DECLARE_TYPES(multi_lora_matmul) {
  getOpDescriptor()->addTraits(OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})    // input
        ->setAllowedInputTypes(1, {ALL_FLOATS})    // base weight
        ->setAllowedInputTypes(2, {ALL_FLOATS})    // lora A
        ->setAllowedInputTypes(3, {ALL_FLOATS})    // lora B
        // adapter IDs: every dtype of the gather index contract (generic/transforms/gather.cpp:255, ALL_INTS); the ids
        // are gather indices, so they take exactly what gather declares for its indices.
        ->setAllowedInputTypes(4, {ALL_INTS})
        ->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(multi_lora_matmul) {
    auto inShape = inputShape->at(0);
    auto weightShape = inputShape->at(1);

    auto batch = shape::sizeAt(inShape, 0);
    auto outFeatures = shape::sizeAt(weightShape, 1);

    auto outputShape = ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(inShape), 'c', {batch, outFeatures});

    return SHAPELIST(outputShape);
}

}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_multi_lora_matmul)

// ─────────────────────────────────────────────────────────────────────────────
// multi_lora_matmul_bp — Backward pass for multi_lora_matmul.
//
// Forward recap:
//   Y[b] = X[b] @ W  +  alpha * X[b] @ A[id[b]] @ B[id[b]]
//
//   inputs[0] = X           [batch, in_features]
//   inputs[1] = W           [in_features, out_features]  (frozen in QLoRA context)
//   inputs[2] = loraAWeights[num_adapters, in_features, rank]
//   inputs[3] = loraBWeights[num_adapters, rank, out_features]
//   inputs[4] = adapterIds  [batch]  INT32/INT64
//   inputs[5] = gradOut     [batch, out_features]
//
// Outputs (3):
//   0: dX            [batch, in_features]    — gradient w.r.t. input
//   1: dLoraAWeights [num_adapters, in_features, rank]
//   2: dLoraBWeights [num_adapters, rank, out_features]
//
// (No gradient for W or adapterIds — W is frozen, adapterIds is discrete.)
// ─────────────────────────────────────────────────────────────────────────────
#if NOT_EXCLUDED(OP_multi_lora_matmul_bp)

#include <system/common.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/headers/llm.h>
#include <array/NDArrayFactory.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/helpers/gather.h>
#include <ops/declarable/helpers/scatter.h>
#include <ops/declarable/helpers/where.h>

namespace sd {
namespace ops {

// Executes the exact node sequence of kMultiLoraMatmulBackwardGraph
// (libnd4j/include/graph/kernelspec/impl/RowGraph.cpp:1133-1209); see the forward op's
// comment above and /tmp/multi-lora-lokr-findings.md Q1/Q2 for why a per-row loop of
// M==1/N==1 GEMMs diverges from the replay's batched rank-3 matmuls.
CUSTOM_OP_IMPL(multi_lora_matmul_bp, 6, 3, false, 0, 0) {
    auto input       = INPUT_VARIABLE(0);  // [batch, in_features]
    auto baseWeight  = INPUT_VARIABLE(1);  // [in_features, out_features]
    auto loraAWeights = INPUT_VARIABLE(2); // [num_adapters, in_features, rank]
    auto loraBWeights = INPUT_VARIABLE(3); // [num_adapters, rank, out_features]
    auto adapterIds  = INPUT_VARIABLE(4);  // [batch] INT32/INT64
    auto gradOut     = INPUT_VARIABLE(5);  // [batch, out_features]

    auto dX          = OUTPUT_VARIABLE(0); // [batch, in_features]
    auto dLoraA      = OUTPUT_VARIABLE(1); // [num_adapters, in_features, rank]
    auto dLoraB      = OUTPUT_VARIABLE(2); // [num_adapters, rank, out_features]

    const double alpha = T_ARG_OR(0, 1.0);

    if (input->isEmpty() || gradOut->isEmpty()) {
        return sd::Status::OK;
    }

    auto batch       = input->sizeAt(0);
    auto inFeatures  = input->sizeAt(1);
    auto outFeatures = baseWeight->sizeAt(1);
    auto numAdapters = loraAWeights->sizeAt(0);
    auto rank        = loraAWeights->sizeAt(2);

    // Nodes 13/17 (zeros_as): the scatter_add seed for each adapter gradient
    // (RowGraph.cpp:1179-1180, 1189-1190).
    double zeroD = 0.0;
    dLoraA->assign(zeroD);
    dLoraB->assign(zeroD);

    auto ctx = block.launchContext();
    const auto dtype = dX->dataType();

    // Node 0: dXBase = gradOut @ baseWeight^T (RowGraph.cpp:1139-1141). transY=true lets
    // MmulHelper::matmul permute+dup baseWeight itself -- the same path the "matmul" row
    // takes -- instead of native pre-transposing it with NDArray::transpose().
    auto dXBase = NDArrayFactory::create('c', std::vector<sd::LongType>{batch, inFeatures}, dtype, ctx);
    MmulHelper::matmul(gradOut, baseWeight, dXBase, false, true, 1.0, 0.0);

    // No adapter can ever be valid, so dX is dXBase and dLoraA/dLoraB stay at the zeros_as
    // seed assigned above. Short-circuit instead of feeding a zero-length dim-0 into
    // helpers::gather below (see the forward op's matching guard).
    if (numAdapters == 0) {
        dX->assign(dXBase);
        MmulHelper::deleteTemporary(dXBase);
        return sd::Status::OK;
    }

    // Node 1: aRows = gather(loraAWeights, adapterIds, axis=0) -> [B,in,r] (RowGraph.cpp:1142-1144).
    auto aRows = NDArrayFactory::create('c', std::vector<sd::LongType>{batch, inFeatures, rank}, dtype, ctx);
    helpers::gather(ctx, loraAWeights, adapterIds, aRows, {(sd::LongType)0});

    // Node 2: bRows = gather(loraBWeights, adapterIds, axis=0) -> [B,r,out] (RowGraph.cpp:1145-1147).
    auto bRows = NDArrayFactory::create('c', std::vector<sd::LongType>{batch, rank, outFeatures}, dtype, ctx);
    helpers::gather(ctx, loraBWeights, adapterIds, bRows, {(sd::LongType)0});

    // Node 3: gRows = reshape(gradOut, [B,1,out]) -- view (RowGraph.cpp:1148-1152).
    std::vector<sd::LongType> gRowsShape = {batch, 1, outFeatures};
    auto gRows = gradOut->reshape('c', gRowsShape, false);

    // Node 4: xRows = reshape(input, [B,1,in]) -- view (RowGraph.cpp:1153-1157).
    std::vector<sd::LongType> xRowsShape = {batch, 1, inFeatures};
    auto xRows = input->reshape('c', xRowsShape, false);

    // Node 5: step1 = gRows @ bRows^T, batched (RowGraph.cpp:1158-1160). Computed once and
    // reused at nodes 6 and 15 below, exactly as the graph's DAG shares node 5.
    auto step1 = NDArrayFactory::create('c', std::vector<sd::LongType>{batch, 1, rank}, dtype, ctx);
    MmulHelper::matmul(gRows, bRows, step1, false, true, 1.0, 0.0);

    // Node 6: dXLoraRows = step1 @ aRows^T, batched (RowGraph.cpp:1161-1163).
    auto dXLoraRows = NDArrayFactory::create('c', std::vector<sd::LongType>{batch, 1, inFeatures}, dtype, ctx);
    MmulHelper::matmul(step1, aRows, dXLoraRows, false, true, 1.0, 0.0);

    // Node 7: dXLora = reshape(dXLoraRows, [B,in]) -- view aliasing node 6 (RowGraph.cpp:1164-1166).
    std::vector<sd::LongType> dxShape = {batch, inFeatures};
    auto dXLora = dXLoraRows->reshape('c', dxShape, false);

    // Node 8: dXLoraScaled = dXLora * alpha (RowGraph.cpp:1167-1168). Alpha lands HERE, not
    // folded into node 6's matmul.
    auto dXLoraScaled = NDArrayFactory::create('c', dxShape, dtype, ctx);
    dXLora->applyScalar(scalar::Multiply, alpha, dXLoraScaled);

    // Node 9: dXCombined = dXBase + dXLoraScaled (RowGraph.cpp:1169-1170).
    auto dXCombined = NDArrayFactory::create('c', dxShape, dtype, ctx);
    dXBase->applyPairwiseTransform(pairwise::Add, dXLoraScaled, dXCombined);

    // Node 10: inter = xRows @ aRows, batched (RowGraph.cpp:1171-1173).
    auto inter = NDArrayFactory::create('c', std::vector<sd::LongType>{batch, 1, rank}, dtype, ctx);
    MmulHelper::matmul(xRows, aRows, inter, false, false, 1.0, 0.0);

    // Node 11: dBRows = inter^T @ gRows, batched (RowGraph.cpp:1174-1176).
    auto dBRows = NDArrayFactory::create('c', std::vector<sd::LongType>{batch, rank, outFeatures}, dtype, ctx);
    MmulHelper::matmul(inter, gRows, dBRows, true, false, 1.0, 0.0);

    // Node 12: dBRowsScaled = dBRows * alpha (RowGraph.cpp:1177-1178). Alpha lands HERE, not
    // folded into node 11's matmul.
    auto dBRowsScaled = NDArrayFactory::create('c', std::vector<sd::LongType>{batch, rank, outFeatures}, dtype, ctx);
    dBRows->applyScalar(scalar::Multiply, alpha, dBRowsScaled);

    // Node 14 (real output 2): dLoraBWeights = scatter_add(dBSeed, adapterIds, dBRowsScaled),
    // lock=false, checkIndices=false (RowGraph.cpp:1179-1183). dLoraB was zeroed above as the
    // dBSeed; scatter_add's own owner-computes accumulation order sums colliding adapter ids
    // in index order and skips an out-of-range id, exactly as calling the same helper here
    // reproduces bit-for-bit.
    helpers::scatter(ctx, pairwise::Add, *adapterIds, *dBRowsScaled, *dLoraB, false);

    // Node 15: dARows = xRows^T @ step1, batched (RowGraph.cpp:1184-1186).
    auto dARows = NDArrayFactory::create('c', std::vector<sd::LongType>{batch, inFeatures, rank}, dtype, ctx);
    MmulHelper::matmul(xRows, step1, dARows, true, false, 1.0, 0.0);

    // Node 16: dARowsScaled = dARows * alpha (RowGraph.cpp:1187-1188).
    auto dARowsScaled = NDArrayFactory::create('c', std::vector<sd::LongType>{batch, inFeatures, rank}, dtype, ctx);
    dARows->applyScalar(scalar::Multiply, alpha, dARowsScaled);

    // Node 18 (real output 1): dLoraAWeights = scatter_add(dASeed, adapterIds, dARowsScaled),
    // lock=false, checkIndices=false (RowGraph.cpp:1189-1193). dLoraA was zeroed above as the
    // dASeed.
    helpers::scatter(ctx, pairwise::Add, *adapterIds, *dARowsScaled, *dLoraA, false);

    // Nodes 19-21: adapterOnes = ones_as(reduce_sum(reduce_sum(loraAWeights, 2), 1))
    // (RowGraph.cpp:1194-1201) -- as in the forward op, only the [numAdapters] shape from
    // the two reduce_sum calls is used; ones_as overwrites every value to 1 regardless, so
    // building a [numAdapters]-shaped ones tensor directly is the identical result.
    auto adapterOnes = NDArrayFactory::create('c', std::vector<sd::LongType>{numAdapters}, dtype, ctx);
    int one = 1;
    adapterOnes->assign(one);

    // Node 22: valid = gather(adapterOnes, adapterIds, axis=0) -> [B] (RowGraph.cpp:1202-1204).
    auto valid = NDArrayFactory::create('c', std::vector<sd::LongType>{batch}, dtype, ctx);
    helpers::gather(ctx, adapterOnes, adapterIds, valid, {(sd::LongType)0});

    // Node 23 (real output 0): dX = select(valid, dXCombined, dXBase) (RowGraph.cpp:1205-1206).
    helpers::_whereElementWise(ctx, *valid, *dXCombined, *dXBase, *dX, true);

    // Retired behind the asynchronous matmuls, gathers, scatters and selects that read them (see the forward op); the
    // views (gRows, xRows, dXLora) go before the arrays whose storage they share.
    MmulHelper::deleteTemporary(aRows);
    MmulHelper::deleteTemporary(bRows);
    MmulHelper::deleteTemporary(gRows);
    MmulHelper::deleteTemporary(xRows);
    MmulHelper::deleteTemporary(step1);
    MmulHelper::deleteTemporary(dXLora);
    MmulHelper::deleteTemporary(dXLoraRows);
    MmulHelper::deleteTemporary(dXLoraScaled);
    MmulHelper::deleteTemporary(dXCombined);
    MmulHelper::deleteTemporary(inter);
    MmulHelper::deleteTemporary(dBRows);
    MmulHelper::deleteTemporary(dBRowsScaled);
    MmulHelper::deleteTemporary(dARows);
    MmulHelper::deleteTemporary(dARowsScaled);
    MmulHelper::deleteTemporary(adapterOnes);
    MmulHelper::deleteTemporary(valid);
    MmulHelper::deleteTemporary(dXBase);

    return sd::Status::OK;
}

DECLARE_SHAPE_FN(multi_lora_matmul_bp) {
    // Outputs: dX, dLoraAWeights, dLoraBWeights
    return SHAPELIST(
        CONSTANT(inputShape->at(0)),   // dX: same as input
        CONSTANT(inputShape->at(2)),   // dLoraA: same as loraAWeights
        CONSTANT(inputShape->at(3))    // dLoraB: same as loraBWeights
    );
}

DECLARE_TYPES(multi_lora_matmul_bp) {
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})    // input
        ->setAllowedInputTypes(1, {ALL_FLOATS})    // base weight
        ->setAllowedInputTypes(2, {ALL_FLOATS})    // loraAWeights
        ->setAllowedInputTypes(3, {ALL_FLOATS})    // loraBWeights
        // adapterIds: every dtype of the gather index contract (generic/transforms/gather.cpp:255, ALL_INTS); the ids
        // are gather and scatter_add indices, so they take exactly what gather declares for its indices.
        ->setAllowedInputTypes(4, {ALL_INTS})
        ->setAllowedInputTypes(5, {ALL_FLOATS})    // gradOut
        ->setAllowedOutputTypes({ALL_FLOATS})
        ->addTraits(OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}

}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_multi_lora_matmul_bp)
