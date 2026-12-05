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
// unpad_input: removes padding tokens from a batch using attention_mask.
// pad_input:   scatters unpadded tokens back to padded positions.
// pad_input_bp: backward pass for pad_input (gather from padded grad to unpadded).
//

#include <system/op_boilerplate.h>
#include <array/NDArrayFactory.h>
#include <cstring>

#if NOT_EXCLUDED(OP_unpad_input) || NOT_EXCLUDED(OP_pad_input) || NOT_EXCLUDED(OP_pad_input_bp)

#include <ops/declarable/headers/llm.h>
#include <helpers/ShapeUtils.h>
#include <execution/Threads.h>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
// unpad_input
// Removes padding tokens from a batch of sequences using attention_mask.
//
// Inputs:
//   0: hidden_states [batch, max_seq_len, hidden_dim] — padded input (any float)
//   1: attention_mask [batch, max_seq_len] — nonzero=real token, 0=pad (BOOL, INT32 or INT64)
//
// Outputs:
//   0: unpadded   [total_tokens, hidden_dim] — concatenated real tokens
//   1: indices    [total_tokens] INT64 — flat index into the padded batch
//   2: cu_seqlens [batch+1] INT64 — cumulative sequence lengths (starts with 0)
//   3: max_seqlen_in_batch — INT64 scalar
//
#if NOT_EXCLUDED(OP_unpad_input)
CUSTOM_OP_IMPL(unpad_input, 2, 4, false, 0, 0) {
    auto hiddenStates  = INPUT_VARIABLE(0);   // [batch, max_seq_len, hidden_dim]
    auto attentionMask = INPUT_VARIABLE(1);   // [batch, max_seq_len]

    auto unpadded      = OUTPUT_VARIABLE(0);  // [total_tokens, hidden_dim]
    auto indices       = OUTPUT_VARIABLE(1);  // [total_tokens] INT64
    auto cuSeqlens     = OUTPUT_VARIABLE(2);  // [batch+1] INT64
    auto maxSeqlen     = OUTPUT_VARIABLE(3);  // scalar INT64

    REQUIRE_TRUE(hiddenStates->rankOf() == 3, 0,
        "unpad_input: hidden_states must be rank 3, got %d", hiddenStates->rankOf());
    REQUIRE_TRUE(attentionMask->rankOf() == 2, 0,
        "unpad_input: attention_mask must be rank 2, got %d", attentionMask->rankOf());

    const LongType batch      = hiddenStates->sizeAt(0);
    const LongType maxSeqLen  = hiddenStates->sizeAt(1);
    const LongType hiddenDim  = hiddenStates->sizeAt(2);

    REQUIRE_TRUE(attentionMask->sizeAt(0) == batch, 0,
        "unpad_input: attention_mask batch (%lld) != hidden_states batch (%lld)",
        (long long)attentionMask->sizeAt(0), (long long)batch);
    REQUIRE_TRUE(attentionMask->sizeAt(1) == maxSeqLen, 0,
        "unpad_input: attention_mask seq_len (%lld) != hidden_states seq_len (%lld)",
        (long long)attentionMask->sizeAt(1), (long long)maxSeqLen);
    REQUIRE_TRUE(unpadded->dataType() == hiddenStates->dataType(), 0,
        "unpad_input: unpadded and hidden_states data types differ");
    REQUIRE_TRUE(unpadded->rankOf() == 2 && unpadded->sizeAt(0) == batch * maxSeqLen &&
                     unpadded->sizeAt(1) == hiddenDim, 0,
        "unpad_input: unpadded must be [%lld, %lld]",
        (long long)(batch * maxSeqLen), (long long)hiddenDim);
    REQUIRE_TRUE(indices->dataType() == DataType::INT64 && indices->rankOf() == 1 &&
                     indices->lengthOf() == batch * maxSeqLen, 0,
        "unpad_input: indices must be INT64 [%lld]", (long long)(batch * maxSeqLen));
    REQUIRE_TRUE(cuSeqlens->dataType() == DataType::INT64 && cuSeqlens->rankOf() == 1 &&
                     cuSeqlens->lengthOf() == batch + 1, 0,
        "unpad_input: cu_seqlens must be INT64 [%lld]", (long long)(batch + 1));
    REQUIRE_TRUE(maxSeqlen->dataType() == DataType::INT64 && maxSeqlen->lengthOf() == 1, 0,
        "unpad_input: max_seqlen must be an INT64 scalar");

    // Host implementation in every artifact that runs it eagerly (the CUDA
    // artifact compiles this TU with the host compiler). The primary-use
    // bracket copies only when the device copy is newer and marks the outputs
    // host-written; it is a no-op on CPU. Every output element is written
    // below (OP_TRAIT_FULLY_WRITING), so no writable synchronization is needed.
    NDArray::preparePrimaryUse({unpadded, indices, cuSeqlens, maxSeqlen}, {hiddenStates, attentionMask});

    // ----------------------------------------------------------------
    // Pass 1: count real tokens per sequence and total, find max_seqlen
    // ----------------------------------------------------------------
    std::vector<LongType> seqLens(batch, 0);
    LongType totalTokens = 0;
    LongType maxSeqLenVal = 0;

    for (LongType b = 0; b < batch; ++b) {
        LongType count = 0;
        for (LongType s = 0; s < maxSeqLen; ++s) {
            // attentionMask may be BOOL, INT32 or INT64 (e<LongType> converts every one)
            LongType maskVal = attentionMask->e<LongType>(b * maxSeqLen + s);
            if (maskVal != 0) count++;
        }
        seqLens[b] = count;
        totalTokens += count;
        if (count > maxSeqLenVal) maxSeqLenVal = count;
    }

    // ----------------------------------------------------------------
    // Write cu_seqlens: prefix sum [0, seqLens[0], seqLens[0]+seqLens[1], ...]
    // ----------------------------------------------------------------
    // View-safe addressing: every operand is mapped through its own strides
    // relative to its (already view-shifted) buffer.
    LongType* cuSeqPtr = cuSeqlens->bufferAsT<LongType>();
    const LongType cuSeqStride = cuSeqlens->strideAt(0);
    LongType runningTokens = 0;
    cuSeqPtr[0] = 0;
    for (LongType b = 0; b < batch; ++b) {
        runningTokens += seqLens[b];
        cuSeqPtr[(b + 1) * cuSeqStride] = runningTokens;
    }

    // ----------------------------------------------------------------
    // Write max_seqlen scalar
    // ----------------------------------------------------------------
    maxSeqlen->bufferAsT<LongType>()[0] = maxSeqLenVal;

    // ----------------------------------------------------------------
    // Pass 2: copy real token rows and record flat indices.
    // ----------------------------------------------------------------
    LongType* idxPtr = indices->bufferAsT<LongType>();
    const LongType idxStride = indices->strideAt(0);
    const LongType typeBytes = static_cast<LongType>(hiddenStates->sizeOfT());
    const LongType rowBytes  = hiddenDim * typeBytes;

    const LongType strideB    = hiddenStates->strideAt(0);
    const LongType strideS    = hiddenStates->strideAt(1);
    const LongType strideH    = hiddenStates->strideAt(2);
    const LongType strideOut  = unpadded->strideAt(0);
    const LongType strideOutH = unpadded->strideAt(1);
    // A row of hiddenDim elements is one contiguous span iff its stride is 1.
    const bool contiguousRows = strideH == 1 && strideOutH == 1;

    auto srcBuf = reinterpret_cast<const char*>(hiddenStates->buffer());
    auto dstBuf = reinterpret_cast<char*>(unpadded->buffer());

    auto copyRow = [&](const char* src, char* dst) {
        if (contiguousRows) {
            std::memcpy(dst, src, rowBytes);
        } else {
            for (LongType h = 0; h < hiddenDim; ++h) {
                std::memcpy(dst + h * strideOutH * typeBytes, src + h * strideH * typeBytes, typeBytes);
            }
        }
    };

    LongType outRow = 0;

    for (LongType b = 0; b < batch; ++b) {
        for (LongType s = 0; s < maxSeqLen; ++s) {
            LongType maskVal = attentionMask->e<LongType>(b * maxSeqLen + s);
            if (maskVal != 0) {
                // flat index into hidden_states: b * max_seq_len + s
                idxPtr[outRow * idxStride] = b * maxSeqLen + s;
                copyRow(srcBuf + (b * strideB + s * strideS) * typeBytes,
                        dstBuf + (outRow * strideOut) * typeBytes);
                ++outRow;
            }
        }
    }

    // The outputs carry the worst-case [batch * max_seq_len] extent; only the
    // first cu_seqlens[batch] rows are real (callers trim to that count). The
    // tail is written deterministically: zero rows and flat index 0 (an
    // all-zero bit pattern is +0 for every float type).
    for (LongType row = outRow; row < batch * maxSeqLen; ++row) {
        idxPtr[row * idxStride] = 0;
        char* dst = dstBuf + (row * strideOut) * typeBytes;
        if (contiguousRows) {
            std::memset(dst, 0, rowBytes);
        } else {
            for (LongType h = 0; h < hiddenDim; ++h) std::memset(dst + h * strideOutH * typeBytes, 0, typeBytes);
        }
    }

    NDArray::registerPrimaryUse({unpadded, indices, cuSeqlens, maxSeqlen}, {hiddenStates, attentionMask});
    return Status::OK;
}

DECLARE_SHAPE_FN(unpad_input) {
    auto hiddenShape = inputShape->at(0);  // [batch, max_seq_len, hidden_dim]
    auto maskShape   = inputShape->at(1);  // [batch, max_seq_len]

    const LongType batch     = shape::sizeAt(hiddenShape, static_cast<LongType>(0));
    const LongType maxSeqLen = shape::sizeAt(hiddenShape, static_cast<LongType>(1));
    const LongType hiddenDim = shape::sizeAt(hiddenShape, static_cast<LongType>(2));
    const auto dtype = ArrayOptions::dataType(hiddenShape);

    // total_tokens is data-dependent; use an upper-bound shape [batch*max_seq_len, hidden_dim]
    // The actual contents are written in execute; shape is worst-case.
    const LongType maxTotal = batch * maxSeqLen;

    // output 0: unpadded [total_tokens, hidden_dim] — worst-case shape
    auto unpaddedShape = ConstantShapeHelper::getInstance().createShapeInfo(
        dtype, 'c', {maxTotal, hiddenDim});

    // output 1: indices [total_tokens] INT64
    auto indicesShape = ConstantShapeHelper::getInstance().createShapeInfo(
        DataType::INT64, 'c', {maxTotal});

    // output 2: cu_seqlens [batch+1] INT64
    auto cuSeqlensShape = ConstantShapeHelper::getInstance().createShapeInfo(
        DataType::INT64, 'c', {batch + 1});

    // output 3: max_seqlen scalar INT64
    auto maxSeqlenShape = ConstantShapeHelper::getInstance().createShapeInfo(
        DataType::INT64, 'c', {1});

    return SHAPELIST(unpaddedShape, indicesShape, cuSeqlensShape, maxSeqlenShape);
}

DECLARE_TYPES(unpad_input) {
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_DATA_DEPENDENT);
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {DataType::BOOL, DataType::INT32, DataType::INT64})
        ->setAllowedOutputTypes(0, {ALL_FLOATS})
        ->setAllowedOutputTypes(1, {DataType::INT64})
        ->setAllowedOutputTypes(2, {DataType::INT64})
        ->setAllowedOutputTypes(3, {DataType::INT64});
}
#endif  // OP_unpad_input

//////////////////////////////////////////////////////////////////////////
// pad_input
// Reverses unpad_input: scatters unpadded tokens back to padded positions.
//
// Inputs:
//   0: unpadded   [total_tokens, hidden_dim]
//   1: indices    [total_tokens] INT64 — from unpad_input output 1
//   2: batch_size INT64 scalar
//   3: max_seq_len INT64 scalar
//
// Outputs:
//   0: padded [batch, max_seq_len, hidden_dim] — zero-filled, real tokens placed back
//
#if NOT_EXCLUDED(OP_pad_input)
CUSTOM_OP_IMPL(pad_input, 4, 1, false, 0, 0) {
    auto unpadded   = INPUT_VARIABLE(0);  // [total_tokens, hidden_dim]
    auto indices    = INPUT_VARIABLE(1);  // [total_tokens] INT64
    auto batchSize  = INPUT_VARIABLE(2);  // scalar
    auto maxSeqLen  = INPUT_VARIABLE(3);  // scalar

    auto padded = OUTPUT_VARIABLE(0);     // [batch, max_seq_len, hidden_dim]

    REQUIRE_TRUE(unpadded->rankOf() == 2, 0,
        "pad_input: unpadded must be rank 2, got %d", unpadded->rankOf());
    REQUIRE_TRUE(indices->rankOf() == 1, 0,
        "pad_input: indices must be rank 1, got %d", indices->rankOf());

    const LongType totalTokens = unpadded->sizeAt(0);
    const LongType hiddenDim   = unpadded->sizeAt(1);
    const LongType batch       = batchSize->e<LongType>(0);
    const LongType maxSeq      = maxSeqLen->e<LongType>(0);
    const LongType paddedRows  = batch * maxSeq;

    REQUIRE_TRUE(batch >= 0 && maxSeq >= 0, 0,
        "pad_input: batch_size (%lld) and max_seq_len (%lld) must be non-negative",
        (long long)batch, (long long)maxSeq);
    REQUIRE_TRUE(indices->dataType() == DataType::INT64, 0,
        "pad_input: indices must use INT64 storage");
    REQUIRE_TRUE(indices->lengthOf() == totalTokens, 0,
        "pad_input: indices length (%lld) != unpadded rows (%lld)",
        (long long)indices->lengthOf(), (long long)totalTokens);
    REQUIRE_TRUE(padded->dataType() == unpadded->dataType(), 0,
        "pad_input: padded and unpadded data types differ");
    REQUIRE_TRUE(padded->rankOf() == 3 && padded->sizeAt(0) == batch && padded->sizeAt(1) == maxSeq &&
                     padded->sizeAt(2) == hiddenDim, 0,
        "pad_input: padded must be [%lld, %lld, %lld]",
        (long long)batch, (long long)maxSeq, (long long)hiddenDim);
    // Out-of-range flat indices are clamped into [0, batch * max_seq_len - 1],
    // the same rule pad_input_bp applies to its gather, so the pair stays
    // adjoint and a bad index can never write outside `padded`. The clamp needs
    // at least one padded row.
    REQUIRE_TRUE(totalTokens == 0 || hiddenDim == 0 || paddedRows > 0, 0,
        "pad_input: cannot scatter %lld tokens into an empty padded output",
        (long long)totalTokens);
    if (padded->lengthOf() == 0) return Status::OK;

    // Host implementation in every artifact that runs it eagerly (the CUDA
    // artifact compiles this TU with the host compiler). The primary-use
    // bracket copies only when the device copy is newer and marks the output
    // host-written; it is a no-op on CPU. The zero fill happens on the host
    // below, so the output's stale device contents never need a copy back.
    NDArray::preparePrimaryUse({padded}, {unpadded, indices});

    const LongType* idxPtr    = indices->bufferAsT<LongType>();
    const LongType typeBytes  = static_cast<LongType>(unpadded->sizeOfT());
    const LongType rowBytes   = hiddenDim * typeBytes;

    // View-safe addressing: every operand is mapped through its own strides
    // relative to its (already view-shifted) buffer.
    const LongType indexStride  = indices->strideAt(0);
    const LongType unpadStrideT = unpadded->strideAt(0);
    const LongType unpadStrideH = unpadded->strideAt(1);
    const LongType padStrideB   = padded->strideAt(0);
    const LongType padStrideS   = padded->strideAt(1);
    const LongType padStrideH   = padded->strideAt(2);
    // A row of hiddenDim elements is one contiguous span iff its stride is 1.
    const bool contiguousRows = padStrideH == 1 && unpadStrideH == 1;

    auto srcBuf = reinterpret_cast<const char*>(unpadded->buffer());
    auto dstBuf = reinterpret_cast<char*>(padded->buffer());

    // Zero-fill every padded row (an all-zero bit pattern is +0 for every float type).
    auto zeroRows = PRAGMA_THREADS_FOR {
        for (auto row = start; row < stop; ++row) {
            char* dst = dstBuf + ((row / maxSeq) * padStrideB + (row % maxSeq) * padStrideS) * typeBytes;
            if (padStrideH == 1) {
                std::memset(dst, 0, rowBytes);
            } else {
                for (LongType h = 0; h < hiddenDim; ++h) std::memset(dst + h * padStrideH * typeBytes, 0, typeBytes);
            }
        }
    };
    samediff::Threads::parallel_tad(zeroRows, 0, paddedRows);

    // Scatter. Distinct in-range indices (what unpad_input produces) write
    // distinct rows; duplicate indices write the same row with no ordering
    // guarantee between them.
    auto scatterRows = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop; ++i) {
        const LongType rawRow = idxPtr[i * indexStride];  // b * maxSeq + s
        const LongType paddedRow =
            rawRow < 0 ? 0 : (rawRow >= paddedRows ? paddedRows - 1 : rawRow);
        const LongType b = paddedRow / maxSeq;
        const LongType s = paddedRow % maxSeq;
        const char* src = srcBuf + (i * unpadStrideT) * typeBytes;
        char*       dst = dstBuf + (b * padStrideB + s * padStrideS) * typeBytes;
        if (contiguousRows) {
            std::memcpy(dst, src, rowBytes);
        } else {
            for (LongType h = 0; h < hiddenDim; ++h) {
                std::memcpy(dst + h * padStrideH * typeBytes,
                            src + h * unpadStrideH * typeBytes, typeBytes);
            }
        }
    }
    };
    samediff::Threads::parallel_tad(scatterRows, 0, totalTokens);

    NDArray::registerPrimaryUse({padded}, {unpadded, indices});
    return Status::OK;
}

DECLARE_SHAPE_FN(pad_input) {
    auto unpaddedShape = inputShape->at(0);  // [total_tokens, hidden_dim]
    auto batchArr      = INPUT_VARIABLE(2);
    auto maxSeqArr     = INPUT_VARIABLE(3);

    const LongType batch      = batchArr->e<LongType>(0);
    const LongType maxSeq     = maxSeqArr->e<LongType>(0);
    const LongType hiddenDim  = shape::sizeAt(unpaddedShape, static_cast<LongType>(1));
    const auto dtype = ArrayOptions::dataType(unpaddedShape);

    auto paddedShape = ConstantShapeHelper::getInstance().createShapeInfo(
        dtype, 'c', {batch, maxSeq, hiddenDim});

    return SHAPELIST(paddedShape);
}

DECLARE_TYPES(pad_input) {
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {DataType::INT64})
        ->setAllowedInputTypes(2, {DataType::INT64})
        ->setAllowedInputTypes(3, {DataType::INT64})
        ->setAllowedOutputTypes(0, {ALL_FLOATS});
  // Shape fn reads batch_size (input 2) and max_seq_len (input 3) values.
  getOpDescriptor()->setShapeValueInputs({2, 3});
}

//////////////////////////////////////////////////////////////////////////
// pad_input_bp
// Backward pass for pad_input: gather gradients from padded positions to
// unpadded positions (the reverse of the scatter in pad_input).
//
// Inputs:
//   0: grad_padded [batch, max_seq_len, hidden_dim]
//   1: indices     [total_tokens] INT64
//
// Outputs:
//   0: grad_unpadded [total_tokens, hidden_dim]
//
CUSTOM_OP_IMPL(pad_input_bp, 2, 1, false, 0, 0) {
    auto gradPadded   = INPUT_VARIABLE(0);  // [batch, max_seq_len, hidden_dim]
    auto indices      = INPUT_VARIABLE(1);  // [total_tokens] INT64
    auto gradUnpadded = OUTPUT_VARIABLE(0); // [total_tokens, hidden_dim]

    REQUIRE_TRUE(gradPadded->rankOf() == 3, 0,
        "pad_input_bp: grad_padded must be rank 3, got %d", gradPadded->rankOf());
    REQUIRE_TRUE(indices->rankOf() == 1, 0,
        "pad_input_bp: indices must be rank 1, got %d", indices->rankOf());

    const LongType totalTokens = indices->lengthOf();
    const LongType batch       = gradPadded->sizeAt(0);
    const LongType maxSeq      = gradPadded->sizeAt(1);
    const LongType hiddenDim   = gradPadded->sizeAt(2);
    const LongType paddedRows  = batch * maxSeq;

    REQUIRE_TRUE(indices->dataType() == DataType::INT64, 0,
        "pad_input_bp: indices must use INT64 storage");
    REQUIRE_TRUE(gradUnpadded->dataType() == gradPadded->dataType(), 0,
        "pad_input_bp: grad_unpadded and grad_padded data types differ");
    REQUIRE_TRUE(gradUnpadded->rankOf() == 2 && gradUnpadded->sizeAt(0) == totalTokens &&
                     gradUnpadded->sizeAt(1) == hiddenDim, 0,
        "pad_input_bp: grad_unpadded must be [%lld, %lld]",
        (long long)totalTokens, (long long)hiddenDim);
    // Out-of-range flat indices are clamped into [0, batch * max_seq_len - 1]
    // (gather-family contract); the clamp needs at least one padded row.
    REQUIRE_TRUE(totalTokens == 0 || hiddenDim == 0 || paddedRows > 0, 0,
        "pad_input_bp: cannot gather %lld tokens from an empty grad_padded",
        (long long)totalTokens);
    if (totalTokens == 0 || hiddenDim == 0) return Status::OK;

    // Host implementation in every artifact that runs it eagerly (the CUDA
    // artifact compiles this TU with the host compiler). The primary-use
    // bracket copies only when the device copy is newer and marks the output
    // host-written; it is a no-op on CPU.
    NDArray::preparePrimaryUse({gradUnpadded}, {gradPadded, indices});

    const LongType* idxPtr   = indices->bufferAsT<LongType>();
    const LongType typeBytes = static_cast<LongType>(gradPadded->sizeOfT());
    const LongType rowBytes  = hiddenDim * typeBytes;

    // View-safe addressing: every operand is mapped through its own strides
    // relative to its (already view-shifted) buffer.
    const LongType indexStride   = indices->strideAt(0);
    const LongType padStrideB    = gradPadded->strideAt(0);
    const LongType padStrideS    = gradPadded->strideAt(1);
    const LongType padStrideH    = gradPadded->strideAt(2);
    const LongType unpadStrideT  = gradUnpadded->strideAt(0);
    const LongType unpadStrideH  = gradUnpadded->strideAt(1);
    // A row of hiddenDim elements is one contiguous span iff its stride is 1.
    const bool contiguousRows = padStrideH == 1 && unpadStrideH == 1;

    auto srcBuf = reinterpret_cast<const char*>(gradPadded->buffer());
    auto dstBuf = reinterpret_cast<char*>(gradUnpadded->buffer());

    // Gather: for each token i, copy from grad_padded at flat position indices[i]
    auto gatherRows = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop; ++i) {
        const LongType rawRow = idxPtr[i * indexStride];  // b * maxSeq + s
        const LongType paddedRow =
            rawRow < 0 ? 0 : (rawRow >= paddedRows ? paddedRows - 1 : rawRow);
        const LongType b = paddedRow / maxSeq;
        const LongType s = paddedRow % maxSeq;
        const char* src = srcBuf + (b * padStrideB + s * padStrideS) * typeBytes;
        char*       dst = dstBuf + (i * unpadStrideT) * typeBytes;
        if (contiguousRows) {
            std::memcpy(dst, src, rowBytes);
        } else {
            for (LongType h = 0; h < hiddenDim; ++h) {
                std::memcpy(dst + h * unpadStrideH * typeBytes,
                            src + h * padStrideH * typeBytes, typeBytes);
            }
        }
    }
    };
    samediff::Threads::parallel_tad(gatherRows, 0, totalTokens);

    NDArray::registerPrimaryUse({gradUnpadded}, {gradPadded, indices});
    return Status::OK;
}

DECLARE_SHAPE_FN(pad_input_bp) {
    // Output shape: [total_tokens, hidden_dim]
    // total_tokens = indices.length, hidden_dim = gradPadded.sizeAt(2)
    auto gradPaddedShape = inputShape->at(0);
    auto indicesShape    = inputShape->at(1);

    const LongType totalTokens = shape::sizeAt(indicesShape, static_cast<LongType>(0));
    const LongType hiddenDim   = shape::sizeAt(gradPaddedShape, static_cast<LongType>(2));
    const auto dtype = ArrayOptions::dataType(gradPaddedShape);

    auto outShape = ConstantShapeHelper::getInstance().createShapeInfo(
        dtype, 'c', {totalTokens, hiddenDim});

    return SHAPELIST(outShape);
}

DECLARE_TYPES(pad_input_bp) {
  // Shape fn reads only shape::sizeAt() on grad_padded/indices (metadata); it never reads a value.
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_FLOATS})
        ->setAllowedInputTypes(1, {DataType::INT64})
        ->setAllowedOutputTypes(0, {ALL_FLOATS});
  getOpDescriptor()->setShapeValueInputs({});
}
#endif  // OP_pad_input

}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED guards
