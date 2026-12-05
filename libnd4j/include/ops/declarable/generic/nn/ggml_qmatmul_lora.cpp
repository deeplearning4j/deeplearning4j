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
// ggml_qmatmul_lora   — Fused quantized base matmul + LoRA delta (forward).
// ggml_qmatmul_lora_bp — Backward pass for the above.
//
// Forward:
//   out = ggml_qmatmul(A, W) + scaling * ((A @ loraAᵀ) @ loraBᵀ)
//
//   where:
//     A      : activations [M,K] or [B,S,K], FLOAT32, HALF, BFLOAT16 or DOUBLE; the LoRA delta and
//              its intermediates are stored in A's dtype
//     out    : written in the dtype outputDtype (iArg 3, a GgmlDequantOutputType code) selects
//     W      : packed INT8 GGML weight [N,K] (frozen): exactly N * (K / elementsPerBlock) * bytesPerBlock
//              bytes, the length ggml_qmatmul REQUIREs (helpers::ggmlQMatMulWeightsMismatch is the one rule)
//     loraA  : [rank, K]   (trainable)
//     loraB  : [N, rank]   (trainable)
//     scaling: scalar tArg(0)
//
// Backward:
//   dA      = gradOut @ dequant(W)               (base path, no transpose)
//           + scaling * (gradOut @ loraB) @ loraA (lora path)
//   dLoraA  = scaling * (gradOut @ loraB)ᵀ @ A
//   dLoraB  = scaling * gradOutᵀ @ (A @ loraAᵀ)
//   (packed weight is frozen — no dW output)
//
// @author generated for deeplearning4j
//

#include <system/op_boilerplate.h>
#include <array/NDArrayFactory.h>

// ─────────────────────────────────────────────────────────────────────────────
// Forward: ggml_qmatmul_lora
// ─────────────────────────────────────────────────────────────────────────────
#if NOT_EXCLUDED(OP_ggml_qmatmul_lora)

#include <system/common.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/headers/llm.h>
#include <ops/declarable/helpers/ggml_qmatmul.h>
#include <ops/declarable/helpers/ggml_dequantize.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>

namespace sd {
namespace ops {

namespace {

// output += delta. The delta is stored in the activations' dtype and the output in the dtype the
// outputDtype iArg selected. Equal dtypes add in place; otherwise the sum is formed in the
// DOUBLE_OR_FLOAT32 accumulator of the two storages and converted once into the output's dtype.
void addLoraDelta(NDArray* output, NDArray* delta) {
    if (output->dataType() == delta->dataType()) {
        *output += *delta;
        return;
    }
    const sd::DataType sumType = kernelspec::doubleOrFloat32Accumulator({output->dataType(), delta->dataType()});
    NDArray* sum = output->dataType() == sumType ? output : output->cast(sumType);
    NDArray* wide = delta->dataType() == sumType ? delta : delta->cast(sumType);
    *sum += *wide;
    // The widened copies own their storage and the add / assign above read them asynchronously on the op's stream:
    // retire them on that stream (MmulHelper::deleteTemporary) instead of a plain delete.
    if (sum != output) {
        output->assign(sum);
        MmulHelper::deleteTemporary(sum);
    }
    if (wide != delta) MmulHelper::deleteTemporary(wide);
}

}  // namespace

CUSTOM_OP_IMPL(ggml_qmatmul_lora, 4, 1, false, 1, 4) {
    auto activations   = INPUT_VARIABLE(0);  // [M,K] or [B,S,K]
    auto packedWeights = INPUT_VARIABLE(1);  // INT8, rank-1
    auto loraA         = INPUT_VARIABLE(2);  // [rank, K]
    auto loraB         = INPUT_VARIABLE(3);  // [N, rank]
    auto output        = OUTPUT_VARIABLE(0); // [M,N] or [B,S,N]

    double scaling  = T_ARG(0);
    // quantType, N and K are int64 iArgs: the weights rule below judges them at that width, and only a format it
    // accepted narrows to the int the kernels take.
    const sd::LongType quantTypeArg = INT_ARG(0);
    auto N          = static_cast<sd::LongType>(INT_ARG(1));
    auto K          = static_cast<sd::LongType>(INT_ARG(2));
    const sd::LongType outputDtype = INT_ARG(3);

    if (activations->isEmpty()) {
        return sd::Status::OK;
    }

    // ── Validate ─────────────────────────────────────────────────────────────
    // ggmlQMatMul (step 1) reads exactly N * (K / elementsPerBlock) * bytesPerBlock bytes of the packed weights and
    // bounds nothing itself, so a shorter buffer is read past its end. The rule is ggml_qmatmul's own -- one function
    // (helpers/ggml_qmatmul.h) that the lanes' operand-extent rules call as well: a supported format, a K that is
    // whole blocks and exactly that many packed bytes. Every in-tree caller that builds this op (the QLoRA op tests,
    // the dtype and lane parity tests, the KernelSpec sample row) already passes exactly that many bytes, so the
    // equality rejects no call the repository makes.
    const std::string weights = helpers::ggmlQMatMulWeightsMismatch(quantTypeArg, N, K, packedWeights->lengthOf());
    REQUIRE_TRUE(weights.empty(), 0, "ggml_qmatmul_lora: %s", weights.c_str());
    const int quantType = static_cast<int>(quantTypeArg);

    int actRank = activations->rankOf();
    REQUIRE_TRUE(actRank == 2 || actRank == 3, 0,
        "ggml_qmatmul_lora: activations must be rank 2 or 3, got %d", actRank);

    auto rank = loraA->sizeAt(0);  // LoRA rank

    const sd::DataType outputType = helpers::ggmlOutputDataType(outputDtype);
    REQUIRE_TRUE(outputType != sd::DataType::UNKNOWN, 0,
        "ggml_qmatmul_lora: outputDtype must be a GgmlDequantOutputType code (0=FLOAT32, 1=HALF, 2=BFLOAT16, 3=DOUBLE), got %lld",
        (long long)outputDtype);
    REQUIRE_TRUE(output->dataType() == outputType, 0,
        "ggml_qmatmul_lora: output dtype %s does not match outputDtype %lld",
        DataTypeUtils::asString(output->dataType()).c_str(), (long long)outputDtype);

    // ── Step 1: base output via quantized matmul helper ──────────────────────
    helpers::ggmlQMatMul(block.launchContext(),
                         activations, packedWeights, output,
                         quantType, N, K);

    // ── Step 2: LoRA delta ───────────────────────────────────────────────────
    // Flatten [B,S,K] → [M2d,K] for rank-3
    bool rank3 = (actRank == 3);
    sd::LongType B = 1, S = 1;
    if (rank3) {
        B = activations->sizeAt(0);
        S = activations->sizeAt(1);
    }
    sd::LongType M2d = rank3 ? (B * S) : activations->sizeAt(0);

    // The LoRA delta and its intermediates are stored in the activations' own dtype.
    const sd::DataType floatDt = activations->dataType();

    NDArray* act2d  = nullptr;
    bool reshapedAct = false;
    if (rank3) {
        std::vector<sd::LongType> s = {M2d, K};
        act2d = activations->reshape('c', s);
        reshapedAct = true;
    } else {
        act2d = activations;
    }

    // temp1 = act2d[M2d,K] @ loraAᵀ[K,rank] = [M2d, rank]
    auto temp1 = NDArrayFactory::create('c', std::vector<sd::LongType>{M2d, rank},
                                        floatDt, block.launchContext());
    {
        sd::ops::matmul mmulOp;
        std::vector<sd::LongType> iArgs = {0, 1};  // transposeB=true
        std::vector<NDArray*> inputs  = {act2d, loraA};
        std::vector<NDArray*> outputs = {temp1};
        mmulOp.execute(inputs, outputs, {}, iArgs, {});
    }

    // loraOut2d = temp1[M2d,rank] @ loraBᵀ[rank,N] = [M2d, N]
    // loraB is [N, rank], so transposeB=true gives [M2d,N]
    auto loraOut2d = NDArrayFactory::create('c', std::vector<sd::LongType>{M2d, N},
                                            floatDt, block.launchContext());
    {
        sd::ops::matmul mmulOp;
        std::vector<sd::LongType> iArgs = {0, 1};  // transposeB=true
        std::vector<NDArray*> inputs  = {temp1, loraB};
        std::vector<NDArray*> outputs = {loraOut2d};
        mmulOp.execute(inputs, outputs, {}, iArgs, {});
    }

    // Scale and add: output += scaling * loraOut (with rank-3 reshape if needed)
    loraOut2d->applyScalar(scalar::Multiply, scaling, loraOut2d);

    if (rank3) {
        std::vector<sd::LongType> outFullShape = {B, S, N};
        auto loraOut3d = loraOut2d->reshape('c', outFullShape);
        addLoraDelta(output, loraOut3d);
        // loraOut3d and act2d are reshape copies with a buffer of their own, read asynchronously by the add above
        // and the matmul before it: retire them on the op's stream instead of a plain delete.
        MmulHelper::deleteTemporary(loraOut3d);
        MmulHelper::deleteTemporary(act2d);
    } else {
        addLoraDelta(output, loraOut2d);
    }

    MmulHelper::deleteTemporary(temp1);
    MmulHelper::deleteTemporary(loraOut2d);

    return sd::Status::OK;
}

DECLARE_SHAPE_FN(ggml_qmatmul_lora) {
    auto actShape = inputShape->at(0);
    int  actRank  = shape::rank(actShape);
    auto N        = static_cast<sd::LongType>(INT_ARG(1));
    const sd::LongType outputDtype = INT_ARG(3);
    const sd::DataType outDt = helpers::ggmlOutputDataType(outputDtype);
    REQUIRE_TRUE(outDt != sd::DataType::UNKNOWN, 0,
        "ggml_qmatmul_lora: outputDtype must be a GgmlDequantOutputType code (0=FLOAT32, 1=HALF, 2=BFLOAT16, 3=DOUBLE), got %lld",
        (long long)outputDtype);

    std::vector<sd::LongType> outShape;
    if (actRank == 2) {
        outShape = {shape::sizeAt(actShape, 0), N};
    } else {
        outShape = {shape::sizeAt(actShape, 0), shape::sizeAt(actShape, 1), N};
    }
    return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(outDt, 'c', outShape));
}

DECLARE_TYPES(ggml_qmatmul_lora) {
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})        // activations
        ->setAllowedInputTypes(1, {INT8})              // packed weights
        ->setAllowedInputTypes(2, {ALL_FLOATS})        // loraA
        ->setAllowedInputTypes(3, {ALL_FLOATS})        // loraB
        ->setAllowedOutputTypes({ALL_FLOATS})
        ->addTraits(OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING);
}

}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_ggml_qmatmul_lora)

// ─────────────────────────────────────────────────────────────────────────────
// Backward: ggml_qmatmul_lora_bp
// ─────────────────────────────────────────────────────────────────────────────
#if NOT_EXCLUDED(OP_ggml_qmatmul_lora_bp)

#include <system/common.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/headers/llm.h>
#include <ops/declarable/helpers/ggml_qmatmul.h>
#include <ops/declarable/helpers/ggml_dequantize.h>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(ggml_qmatmul_lora_bp, 5, 3, false, 1, 3) {
    auto activations   = INPUT_VARIABLE(0);  // [M,K] or [B,S,K]
    auto packedWeights = INPUT_VARIABLE(1);  // INT8 frozen
    auto loraA         = INPUT_VARIABLE(2);  // [rank, K]
    auto loraB         = INPUT_VARIABLE(3);  // [N, rank]
    auto gradOut       = INPUT_VARIABLE(4);  // [M,N] or [B,S,N]

    auto dA         = OUTPUT_VARIABLE(0);  // same shape as activations
    auto dLoraA     = OUTPUT_VARIABLE(1);  // same shape as loraA [rank,K]
    auto dLoraB     = OUTPUT_VARIABLE(2);  // same shape as loraB [N,rank]

    double scaling  = T_ARG(0);
    // quantType, N and K are int64 iArgs: the forward op's weights rule (helpers/ggml_qmatmul.h) judges quantType at
    // that width, and only a format it accepted narrows to the int the kernels take -- a narrowed-then-validated
    // 2^32 + 4 would read as Q8_0 and run where native's rule rejects it.
    const sd::LongType quantTypeArg = INT_ARG(0);
    auto N          = static_cast<sd::LongType>(INT_ARG(1));
    auto K          = static_cast<sd::LongType>(INT_ARG(2));
    const std::string bpWeights =
        helpers::ggmlQMatMulWeightsMismatch(quantTypeArg, N, K, packedWeights->lengthOf());
    REQUIRE_TRUE(bpWeights.empty(), 0, "ggml_qmatmul_lora_bp: %s", bpWeights.c_str());
    const int quantType = static_cast<int>(quantTypeArg);

    if (activations->isEmpty() || gradOut->isEmpty()) {
        return sd::Status::OK;
    }

    int actRank = activations->rankOf();
    REQUIRE_TRUE(actRank == 2 || actRank == 3, 0,
        "ggml_qmatmul_lora_bp: activations must be rank 2 or 3, got %d", actRank);

    // The dequantized weight and every intermediate are stored in the activations' own dtype.
    const sd::DataType floatDt = activations->dataType();

    auto rank = loraA->sizeAt(0);

    // ── Flatten rank-3 ────────────────────────────────────────────────────────
    bool rank3 = (actRank == 3);
    sd::LongType B = 1, S = 1;
    if (rank3) {
        B = activations->sizeAt(0);
        S = activations->sizeAt(1);
    }
    sd::LongType M2d = rank3 ? (B * S) : activations->sizeAt(0);

    NDArray* act2d     = nullptr;
    NDArray* gradOut2d = nullptr;
    bool reshapedAct   = false;
    bool reshapedGO    = false;

    if (rank3) {
        std::vector<sd::LongType> s2 = {M2d, K};
        act2d = activations->reshape('c', s2);
        reshapedAct = true;
        std::vector<sd::LongType> sg = {M2d, N};
        gradOut2d = gradOut->reshape('c', sg);
        reshapedGO = true;
    } else {
        act2d     = activations;
        gradOut2d = gradOut;
    }

    // ── Part 1: dA from base path = gradOut @ dequant(W) ─────────────────────
    // Dequantize W: packed → Wf [N, K]
    auto Wf = NDArrayFactory::create('c', std::vector<sd::LongType>{N, K},
                                     floatDt, block.launchContext());
    helpers::ggmlDequantize(block.launchContext(), packedWeights, Wf, quantType);

    // dA_base[M2d,K] = gradOut2d[M2d,N] @ Wf[N,K]  (no transpose)
    auto dA2d = NDArrayFactory::create('c', std::vector<sd::LongType>{M2d, K},
                                       floatDt, block.launchContext());
    {
        sd::ops::matmul mmulOp;
        std::vector<NDArray*> inputs  = {gradOut2d, Wf};
        std::vector<NDArray*> outputs = {dA2d};
        mmulOp.execute(inputs, outputs);
    }
    // The matmul above reads Wf asynchronously on the op's stream: retire it on that stream instead of a plain delete.
    MmulHelper::deleteTemporary(Wf);

    // ── Part 2: LoRA gradients ────────────────────────────────────────────────
    // temp = gradOut2d[M2d,N] @ loraB[N,rank]  (no transpose) → [M2d, rank]
    auto temp = NDArrayFactory::create('c', std::vector<sd::LongType>{M2d, rank},
                                       floatDt, block.launchContext());
    {
        sd::ops::matmul mmulOp;
        std::vector<NDArray*> inputs  = {gradOut2d, loraB};
        std::vector<NDArray*> outputs = {temp};
        mmulOp.execute(inputs, outputs);
    }

    // dA_lora[M2d,K] = temp[M2d,rank] @ loraA[rank,K]  (no transpose) → [M2d,K]
    auto dA_lora = NDArrayFactory::create('c', std::vector<sd::LongType>{M2d, K},
                                           floatDt, block.launchContext());
    {
        sd::ops::matmul mmulOp;
        std::vector<NDArray*> inputs  = {temp, loraA};
        std::vector<NDArray*> outputs = {dA_lora};
        mmulOp.execute(inputs, outputs);
    }
    dA_lora->applyScalar(scalar::Multiply, scaling, dA_lora);

    // dA_total = dA_base + dA_lora
    *dA2d += *dA_lora;
    MmulHelper::deleteTemporary(dA_lora);

    // dLoraB[N,rank] = scaling * gradOut2dᵀ[N,M2d] @ act_loraOut[M2d,rank]
    // where act_loraOut = act2d @ loraAᵀ  → [M2d, rank]
    auto actLoraOut = NDArrayFactory::create('c', std::vector<sd::LongType>{M2d, rank},
                                              floatDt, block.launchContext());
    {
        sd::ops::matmul mmulOp;
        std::vector<sd::LongType> iArgs = {0, 1};  // transposeB=true
        std::vector<NDArray*> inputs  = {act2d, loraA};
        std::vector<NDArray*> outputs = {actLoraOut};
        mmulOp.execute(inputs, outputs, {}, iArgs, {});
    }

    {
        // dLoraB[N,rank] = gradOut2dᵀ[N,M2d] @ actLoraOut[M2d,rank]
        auto gradOut2dT = gradOut2d->transpose();
        sd::ops::matmul mmulOp;
        std::vector<NDArray*> inputs  = {gradOut2dT, actLoraOut};
        std::vector<NDArray*> outputs = {dLoraB};
        mmulOp.execute(inputs, outputs);
        delete gradOut2dT;
    }
    dLoraB->applyScalar(scalar::Multiply, scaling, dLoraB);

    MmulHelper::deleteTemporary(actLoraOut);

    // dLoraA[rank,K] = scaling * tempᵀ[rank,M2d] @ act2d[M2d,K]
    {
        auto tempT = temp->transpose();
        sd::ops::matmul mmulOp;
        std::vector<NDArray*> inputs  = {tempT, act2d};
        std::vector<NDArray*> outputs = {dLoraA};
        mmulOp.execute(inputs, outputs);
        delete tempT;
    }
    dLoraA->applyScalar(scalar::Multiply, scaling, dLoraA);

    MmulHelper::deleteTemporary(temp);

    // ── Assign dA back (reshape if rank-3) ────────────────────────────────────
    if (rank3) {
        std::vector<sd::LongType> fullShape = {B, S, K};
        auto dA3d = dA2d->reshape('c', fullShape);
        dA->assign(dA3d);
        // dA3d, act2d and gradOut2d are reshape copies with a buffer of their own that the assign and the matmuls
        // above read asynchronously on the op's stream: retire them on it instead of a plain delete.
        MmulHelper::deleteTemporary(dA3d);
        MmulHelper::deleteTemporary(act2d);
        MmulHelper::deleteTemporary(gradOut2d);
    } else {
        dA->assign(dA2d);
    }

    MmulHelper::deleteTemporary(dA2d);

    return sd::Status::OK;
}

DECLARE_SHAPE_FN(ggml_qmatmul_lora_bp) {
    // Outputs: dA (same as activations), dLoraA (same as loraA), dLoraB (same as loraB)
    return SHAPELIST(
        CONSTANT(inputShape->at(0)),  // activations shape
        CONSTANT(inputShape->at(2)),  // loraA shape
        CONSTANT(inputShape->at(3))   // loraB shape
    );
}

DECLARE_TYPES(ggml_qmatmul_lora_bp) {
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})      // activations
        ->setAllowedInputTypes(1, {INT8})              // packed weights
        ->setAllowedInputTypes(2, {ALL_FLOATS})        // loraA
        ->setAllowedInputTypes(3, {ALL_FLOATS})        // loraB
        ->setAllowedInputTypes(4, {ALL_FLOATS})        // gradOut
        ->setAllowedOutputTypes({ALL_FLOATS})
        // HOST_READBACK: the bp dequantizes the weights via ggmlDequantize (host path for
        // quant formats without a CUDA kernel).
        ->addTraits(OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD | OP_TRAIT_HOST_READBACK);
}

}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_ggml_qmatmul_lora_bp)
