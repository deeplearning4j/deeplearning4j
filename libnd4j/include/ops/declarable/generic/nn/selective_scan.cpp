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
// selective_scan - Mamba selective state space scan
//
// Implements the selective scan (S6) operation from the Mamba architecture.
// For each time step t:
//   h_t = A_t * h_{t-1} + B_t * x_t
//   y_t = C_t * h_t + D * x_t
//
// Where A, B, C are input-dependent (selective), enabling content-based reasoning.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_selective_scan)

#include <system/common.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/headers/llm.h>

namespace sd {
namespace ops {

template <typename T>
static sd::Status selective_scan_impl(NDArray* x, NDArray* A, NDArray* B, NDArray* C, NDArray* D,
                                      NDArray* output, NDArray* h0) {
    auto batch = x->sizeAt(0);
    auto seqLen = x->sizeAt(1);
    auto dim = x->sizeAt(2);
    auto stateDim = A->sizeAt(2);

    // The scan runs in x's type T. The descriptor admits every float type for each operand and for the output, so A, B,
    // C, D, the initial state and the output may carry another one, while their buffers are read and written as T
    // below (for a narrower type that runs past the end of the buffer). Each operand of another type is converted
    // to T first, and a result of another type is produced in T and then converted into the output.
    const DataType scanType = DataTypeUtils::fromT<T>();
    std::vector<NDArray*> converted;
    auto asScanType = [&](NDArray* arr) -> NDArray* {
        if (arr == nullptr || arr->dataType() == scanType) return arr;
        NDArray* castArr = arr->cast(scanType);
        converted.push_back(castArr);
        return castArr;
    };
    A = asScanType(A);
    B = asScanType(B);
    C = asScanType(C);
    D = asScanType(D);
    h0 = asScanType(h0);

    NDArray* result = output;
    NDArray* scanOutput = nullptr;
    if (output->dataType() != scanType) {
        std::vector<sd::LongType> outShape = {batch, seqLen, dim};
        scanOutput = new NDArray('c', outShape, scanType, output->getContext());
        result = scanOutput;
    }

    // sequential scan on the host
    // h: [batch, dim, state_dim]
    NDArray* h = NDArrayFactory::create<T>('c', {batch, dim, stateDim});
    if (h0 != nullptr) {
        h->assign(h0);
    }

    // Make the host copies current ONCE before the loop (the CUDA backend may hold the latest data on the device);
    // h is in both lists: it was just written by assign()
    NDArray::preparePrimaryUse({result, h}, {x, A, B, C, D, h0, h});

    // Get typed buffers for direct access — eliminates O(n^2) sync from p()/e() in loops
    const T* xBuf = x->bufferAsT<T>();
    const T* aBuf = A->bufferAsT<T>();
    const T* bBuf = B->bufferAsT<T>();
    const T* cBuf = C->bufferAsT<T>();
    const T* dBuf = D->bufferAsT<T>();
    T* hBuf = h->bufferAsT<T>();
    T* outBuf = result->bufferAsT<T>();

    // Cache strides for offset computation — inputs may be non-contiguous (views)
    // x, A, B, C are rank-3: [batch, seq_len, dim/state_dim]
    const auto xStride0 = x->strideAt(0);  const auto xStride1 = x->strideAt(1);  const auto xStride2 = x->strideAt(2);
    const auto aStride0 = A->strideAt(0);  const auto aStride1 = A->strideAt(1);  const auto aStride2 = A->strideAt(2);
    const auto bStride0 = B->strideAt(0);  const auto bStride1 = B->strideAt(1);  const auto bStride2 = B->strideAt(2);
    const auto cStride0 = C->strideAt(0);  const auto cStride1 = C->strideAt(1);  const auto cStride2 = C->strideAt(2);
    // D is rank-1: [dim]
    const auto dStride0 = D->strideAt(0);
    // h is locally created 'c' order rank-3: [batch, dim, state_dim]
    const auto hStride0 = h->strideAt(0);  const auto hStride1 = h->strideAt(1);  const auto hStride2 = h->strideAt(2);
    // output is rank-3: [batch, seq_len, dim]
    const auto oStride0 = result->strideAt(0);  const auto oStride1 = result->strideAt(1);  const auto oStride2 = result->strideAt(2);

    for (sd::LongType t = 0; t < seqLen; ++t) {
        for (sd::LongType b_idx = 0; b_idx < batch; ++b_idx) {
            for (sd::LongType d = 0; d < dim; ++d) {
                T x_val = xBuf[b_idx * xStride0 + t * xStride1 + d * xStride2];
                T y_val = static_cast<T>(0);

                for (sd::LongType s = 0; s < stateDim; ++s) {
                    T a_val = aBuf[b_idx * aStride0 + t * aStride1 + s * aStride2];
                    T b_val = bBuf[b_idx * bStride0 + t * bStride1 + s * bStride2];
                    T c_val = cBuf[b_idx * cStride0 + t * cStride1 + s * cStride2];

                    // State update: h = A * h + B * x
                    sd::LongType hOffset = b_idx * hStride0 + d * hStride1 + s * hStride2;
                    T h_prev = hBuf[hOffset];
                    T h_new = a_val * h_prev + b_val * x_val;
                    hBuf[hOffset] = h_new;

                    // Output contribution: y += C * h
                    y_val += c_val * h_new;
                }

                // Skip connection: y += D * x
                y_val += dBuf[d * dStride0] * x_val;

                outBuf[b_idx * oStride0 + t * oStride1 + d * oStride2] = y_val;
            }
        }
    }

    // the result was written on the host: the device copy is brought up to date by the next device use
    NDArray::registerPrimaryUse({result}, {x, A, B, C, D, h0});

    // a result of another type than the scan's is converted into the output
    if (scanOutput != nullptr) {
        output->assign(scanOutput);
    }

    // Everything below owns its storage, and the assign above (like the casts that made the converted operands) is a
    // device operation still reading it asynchronously on the op's stream: retire it with
    // MmulHelper::deleteTemporary instead of a plain delete that nothing orders after that work.
    MmulHelper::deleteTemporary(h);
    MmulHelper::deleteTemporary(scanOutput);
    for (auto castArr : converted) MmulHelper::deleteTemporary(castArr);

    return sd::Status::OK;
}

CUSTOM_OP_IMPL(selective_scan, 5, 1, false, 0, 0) {
    auto x = INPUT_VARIABLE(0);       // [batch, seq_len, dim]
    auto A = INPUT_VARIABLE(1);       // [batch, seq_len, state_dim] discretized A
    auto B = INPUT_VARIABLE(2);       // [batch, seq_len, state_dim] discretized B
    auto C = INPUT_VARIABLE(3);       // [batch, seq_len, state_dim] output projection
    auto D = INPUT_VARIABLE(4);       // [dim] skip connection (feed-through)
    auto output = OUTPUT_VARIABLE(0); // [batch, seq_len, dim]

    // Optional: initial hidden state
    NDArray* h0 = block.width() > 5 ? INPUT_VARIABLE(5) : nullptr;

    // the scan indexes every operand by x's [batch, seq_len, dim] and A's state_dim
    REQUIRE_TRUE(x->rankOf() == 3, 0, "selective_scan: x must be rank 3 [batch, seq_len, dim], but got rank %i",
                 x->rankOf());
    REQUIRE_TRUE(A->rankOf() == 3 && B->rankOf() == 3 && C->rankOf() == 3, 0,
                 "selective_scan: A, B and C must be rank 3 [batch, seq_len, state_dim], but got ranks %i, %i, %i",
                 A->rankOf(), B->rankOf(), C->rankOf());
    const sd::LongType scanBatch = x->sizeAt(0);
    const sd::LongType scanSeqLen = x->sizeAt(1);
    const sd::LongType scanDim = x->sizeAt(2);
    const sd::LongType scanStateDim = A->sizeAt(2);
    REQUIRE_TRUE(A->sizeAt(0) == scanBatch && A->sizeAt(1) == scanSeqLen, 0,
                 "selective_scan: A must be [batch, seq_len, state_dim] with batch = %lld and seq_len = %lld as in x, "
                 "but got %s",
                 (long long)scanBatch, (long long)scanSeqLen, ShapeUtils::shapeAsString(A).c_str());
    REQUIRE_TRUE(B->isSameShape(A) && C->isSameShape(A), 0,
                 "selective_scan: B and C must have the shape of A, %s, but got %s and %s",
                 ShapeUtils::shapeAsString(A).c_str(), ShapeUtils::shapeAsString(B).c_str(),
                 ShapeUtils::shapeAsString(C).c_str());
    REQUIRE_TRUE(D->rankOf() == 1 && D->sizeAt(0) == scanDim, 0,
                 "selective_scan: D must be a vector [dim] with dim = %lld as in x, but got %s", (long long)scanDim,
                 ShapeUtils::shapeAsString(D).c_str());
    if (h0 != nullptr) {
        const std::vector<sd::LongType> expectedH0 = {scanBatch, scanDim, scanStateDim};
        REQUIRE_TRUE(h0->isSameShape(expectedH0), 0,
                     "selective_scan: the initial state must be [batch, dim, state_dim] = %s, but got %s",
                     ShapeUtils::shapeAsString(expectedH0).c_str(), ShapeUtils::shapeAsString(h0).c_str());
    }
    REQUIRE_TRUE(output->isSameShape(x), 0, "selective_scan: the output must have the shape of x, %s, but got %s",
                 ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(output).c_str());

    auto xType = x->dataType();
    BUILD_SINGLE_SELECTOR(xType, return selective_scan_impl, (x, A, B, C, D, output, h0), SD_FLOAT_TYPES);
}

DECLARE_TYPES(selective_scan) {
    getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING);
    getOpDescriptor()
        ->setAllowedInputTypes({ALL_FLOATS})
        ->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(selective_scan) {
    auto xShape = inputShape->at(0);

    // dims 0..2 are read below
    REQUIRE_TRUE(shape::rank(xShape) == 3, 0, "selective_scan: x must be rank 3 [batch, seq_len, dim], but got rank %i",
                 (int)shape::rank(xShape));

    auto batch = shape::sizeAt(xShape, 0);
    auto seqLen = shape::sizeAt(xShape, 1);
    auto dim = shape::sizeAt(xShape, 2);

    auto outputShape = ConstantShapeHelper::getInstance().createShapeInfo(
        ArrayOptions::dataType(xShape), 'c', {batch, seqLen, dim});

    return SHAPELIST(outputShape);
}

}  // namespace ops
}  // namespace sd

#endif
