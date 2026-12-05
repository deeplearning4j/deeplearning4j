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
// CPU implementation of ggml_qmatmul.
//
// Strategy: correctness-first.
//   For each output row n, decode one block of K/blockSize packed bytes into a
//   small stack-allocated float buffer, then dot it with the matching K elements
//   of the activation row.  samediff::Threads::parallel_tad over N.
//
// The block decode is the one ggml_dequantize uses (GgmlBlockDecodeTemplates.h), so the
// dequantize path is an exact reference for the decoded weights.
//
// The activation and output storages are template parameters <X, Z> dispatched over
// SD_FLOAT_TYPES; the arithmetic type is kernelspec::DoubleOrFloat32AccT<X, Z>.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_ggml_qmatmul)

#include <ops/declarable/helpers/ggml_qmatmul.h>
#include <ops/declarable/helpers/ggml_dequantize.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/GgmlBlockDecodeTemplates.h>
#include <system/openmp_pragmas.h>
#include <execution/Threads.h>
#include <types/float16.h>
#include <helpers/ShapeUtils.h>
#include <helpers/MmulHelper.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <array/NDArray.h>

#include <cstring>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

// The dequantization op and fused matmul instantiate the same block program.
static void dequantBlock(const uint8_t* block, float* dst, int format) {
    kernelspec::ggml::ScalarAccess access{block};
    for (int e = 0; e < kernelspec::ggml::blockElements(format); ++e)
        dst[e] = static_cast<float>(kernelspec::ggml::decode(access, format, e));
}

// ─── main CPU entry point ─────────────────────────────────────────────────────
// ggmlQMatMulBytesPerBlock and ggmlQMatMulElemsPerBlock are defined inline
// in ggml_qmatmul.h to be visible in both CPU and CUDA translation units.
// X: activation storage, Z: output storage. AccT is the DOUBLE_OR_FLOAT32 accumulator of the two
// storages (float, or double when either is double), the accumulator cuda/ggml_qmatmul.cu folds in too.
// Each product is formed and summed in AccT from the decoded weight and the activation, and the sum is
// converted to Z once.
template <typename X, typename Z>
static void qmatmul_(sd::NDArray* activations,
                     sd::NDArray* packedWeights,
                     sd::NDArray* output,
                     int quantType,
                     sd::LongType N,
                     sd::LongType K) {
    using AccT = kernelspec::DoubleOrFloat32AccT<X, Z>;

    const int bpb = ggmlQMatMulBytesPerBlock(quantType);
    const int epb = ggmlQMatMulElemsPerBlock(quantType);

    // Collapse leading dims into M
    sd::LongType M = 1;
    const int rank = activations->rankOf();
    for (int i = 0; i < rank - 1; ++i) M *= activations->sizeAt(i);

    const sd::LongType numBlocks = K / epb;  // blocks per weight row

    const uint8_t* wBytes = reinterpret_cast<const uint8_t*>(packedWeights->buffer());
    const X* act = activations->bufferAsT<X>();
    Z* out = output->bufferAsT<Z>();

    auto weightRows = PRAGMA_THREADS_FOR {
    for (auto n = start; n < stop; ++n) {
        const uint8_t* wRow = wBytes + n * numBlocks * bpb;

        // One dequantized block at a time; a block holds at most 256 elements (ggml::blockElements: 32 or 256)
        float wBlock[256];

        for (sd::LongType m = 0; m < M; ++m) {
            AccT acc = static_cast<AccT>(0);
            const sd::LongType aRowBase = m * K;

            for (sd::LongType b = 0; b < numBlocks; ++b) {
                // GgmlQuantType values are the decode format numbers
                dequantBlock(wRow + b * bpb, wBlock, quantType);

                // Dot product with activation slice [aRowBase + b*epb .. b*epb+epb)
                const sd::LongType kBase = b * epb;
                for (int e = 0; e < epb; ++e) {
                    const AccT av = static_cast<AccT>(act[aRowBase + kBase + e]);
                    acc += av * static_cast<AccT>(wBlock[e]);
                }
            }

            out[m * N + n] = static_cast<Z>(acc);
        }
    }
    };
    samediff::Threads::parallel_tad(weightRows, 0, N);
}

// An operand's logical C-order stream as one dense buffer: the array itself when its layout is dense in C order
// (VendorTensorLayout::isDenseC; a size-1 axis may carry any stride), otherwise a fresh C-order copy (NDArray::dup('c')
// assigns at the same logical coordinates). The caller retires a copy with MmulHelper::deleteTemporary.
static NDArray* qmatmulDenseOperand(NDArray* arr) {
    return kernelspec::VendorTensorLayout::fromShapeInfo(arr->shapeInfo()).isDenseC() ? arr : arr->dup('c');
}

// Where the products are written: the output itself when it is dense in C order, otherwise a fresh dense C-order array
// of its shape and dtype that the caller assigns into the output (NDArray::assign honours the output's strides).
static NDArray* qmatmulDenseTarget(NDArray* output) {
    if (kernelspec::VendorTensorLayout::fromShapeInfo(output->shapeInfo()).isDenseC()) return output;
    std::vector<LongType> shape(output->shapeOf(), output->shapeOf() + output->rankOf());
    return new NDArray('c', shape, output->dataType(), output->getContext());
}

void ggmlQMatMul(sd::LaunchContext* /*context*/,
                 sd::NDArray* activations,
                 sd::NDArray* packedWeights,
                 sd::NDArray* output,
                 int quantType,
                 sd::LongType N,
                 sd::LongType K) {
    if (ggmlQMatMulBytesPerBlock(quantType) < 0 || ggmlQMatMulElemsPerBlock(quantType) < 0) {
        THROW_EXCEPTION("ggml_qmatmul CPU: unsupported quantType");
    }
    if (ggmlOutputDtypeCode(activations->dataType()) < 0 || ggmlOutputDtypeCode(output->dataType()) < 0) {
        THROW_EXCEPTION("ggml_qmatmul CPU: activations and output must be FLOAT32/HALF/BFLOAT16/DOUBLE");
    }

    // qmatmul_ reads the activations as act[m * K + k] and the packed weights from their first byte, and writes
    // out[m * N + n]: dense C-order buffers. Each operand is taken as its LOGICAL C-order stream whatever its layout (a
    // stepped, offset or permuted view, an F-order array) -- itself when dense, else its dense C-order copy -- and a
    // result that cannot be written directly is computed densely and assigned into the output.
    NDArray* act = qmatmulDenseOperand(activations);
    NDArray* weights = qmatmulDenseOperand(packedWeights);
    NDArray* result = qmatmulDenseTarget(output);
    BUILD_DOUBLE_SELECTOR(act->dataType(), result->dataType(), qmatmul_,
                          (act, weights, result, quantType, N, K), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    if (result != output) {
        output->assign(result);
        MmulHelper::deleteTemporary(result);
    }
    if (act != activations) MmulHelper::deleteTemporary(act);
    if (weights != packedWeights) MmulHelper::deleteTemporary(weights);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_ggml_qmatmul)
