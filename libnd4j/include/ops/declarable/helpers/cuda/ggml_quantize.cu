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

#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <ops/declarable/helpers/ggml_quantize.h>

#include <cuda_fp16.h>

#include <vector>

namespace sd {
namespace ops {
namespace helpers {

static constexpr int QK = 32;
static constexpr int Q4_0_BYTES = 18;
static constexpr int Q8_0_BYTES = 34;

// One thread per 32-element block.
SD_KERNEL void quantizeQ4_0Kernel(const float* __restrict__ x, uint8_t* __restrict__ out, LongType numBlocks) {
    const LongType b = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= numBlocks) return;

    const float* xb = x + b * QK;
    uint8_t* ob = out + b * Q4_0_BYTES;

    float amax = 0.0f, maxValue = 0.0f;
    for (int j = 0; j < QK; j++) {
        const float v = xb[j];
        const float a = fabsf(v);
        if (a > amax) { amax = a; maxValue = v; }
    }
    const float d = maxValue / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;

    const half hd = __float2half(d);
    reinterpret_cast<half*>(ob)[0] = hd;
    uint8_t* qs = ob + 2;
    for (int j = 0; j < QK / 2; j++) {
        const float x0 = xb[j * 2] * id;
        const float x1 = xb[j * 2 + 1] * id;
        int xi0 = sd::sd_cast<float, int>(x0 + 8.5f);
        int xi1 = sd::sd_cast<float, int>(x1 + 8.5f);
        xi0 = min(15, max(0, xi0));
        xi1 = min(15, max(0, xi1));
        qs[j] = static_cast<uint8_t>(xi0 | (xi1 << 4));
    }
}

SD_KERNEL void quantizeQ8_0Kernel(const float* __restrict__ x, uint8_t* __restrict__ out, LongType numBlocks) {
    const LongType b = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= numBlocks) return;

    const float* xb = x + b * QK;
    uint8_t* ob = out + b * Q8_0_BYTES;

    float amax = 0.0f;
    for (int j = 0; j < QK; j++) amax = fmaxf(amax, fabsf(xb[j]));
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;

    const half hd = __float2half(d);
    reinterpret_cast<half*>(ob)[0] = hd;
    int8_t* qs = reinterpret_cast<int8_t*>(ob + 2);
    for (int j = 0; j < QK; j++) {
        // Round half away from zero, as the CPU kernel (std::lround) and the ggml reference do: __float2int_rn rounds
        // ties to even, so a block whose scaled value lands on k + 0.5 (an exact half) stored a different code here.
        int q = static_cast<int>(lroundf(xb[j] * id));
        q = min(127, max(-128, q));
        qs[j] = static_cast<int8_t>(q);
    }
}

// The input's logical C-order stream as one dense buffer: the input itself when its layout is dense in C order
// (VendorTensorLayout::isDenseC; a size-1 axis may carry any stride), otherwise a fresh C-order copy (NDArray::dup('c')
// assigns at the same logical coordinates, on the array's stream). The caller retires a copy with
// MmulHelper::deleteTemporary.
static NDArray* quantizeInputStream(NDArray* input) {
    return kernelspec::VendorTensorLayout::fromShapeInfo(input->shapeInfo()).isDenseC() ? input : input->dup('c');
}

// Where the packed bytes are written: the output itself when it is dense in C order, otherwise a fresh dense C-order
// array of its shape and dtype that the caller assigns into the output (NDArray::assign honours the output's strides).
static NDArray* quantizeOutputTarget(NDArray* output) {
    if (kernelspec::VendorTensorLayout::fromShapeInfo(output->shapeInfo()).isDenseC()) return output;
    std::vector<LongType> shape(output->shapeOf(), output->shapeOf() + output->rankOf());
    return new NDArray('c', shape, output->dataType(), output->getContext());
}

void ggmlQuantize(LaunchContext* context, NDArray* input, NDArray* output, int quantType) {
    // Everything that can throw runs before the bracket opens. Geometry: registry key "ggml_quantize" (GRID unused -- one
    // thread per 32-element block, no stride, so the grid is exactly ceil(numBlocks / BLOCK); BLOCK = threads per block;
    // SHARED = unused dynamic bytes).
    if (quantType != 0 && quantType != 4) {
        THROW_EXCEPTION("ggmlQuantize: unsupported quantType (only Q4_0=0 and Q8_0=4 supported)");
    }
    if (input->dataType() != DataType::FLOAT32) {
        THROW_EXCEPTION("ggmlQuantize: the input must be FLOAT32 (quantizeImpl converts every other float dtype)");
    }
    const LongType n = input->lengthOf();
    const LongType numBlocks = n / QK;
    if (output->lengthOf() != numBlocks * (quantType == 0 ? Q4_0_BYTES : Q8_0_BYTES)) {
        THROW_EXCEPTION("ggmlQuantize: the output must hold exactly one packed block per 32 input elements");
    }
    const dim3 dims = getGridStrideLaunchDims("ggml_quantize", numBlocks);

    // Each block is 32 consecutive elements of the input's LOGICAL C-order stream, whatever its layout (a stepped,
    // offset or permuted view, an F-order array): the kernels read one dense buffer, so a layout that is not one is read
    // through its dense C-order copy, and the packed bytes go to a dense target likewise.
    NDArray* xDense = quantizeInputStream(input);
    NDArray* packed = quantizeOutputTarget(output);

    NDArray::prepareSpecialUse({packed}, {xDense});

    const auto* x = reinterpret_cast<const float*>(xDense->specialBuffer());
    auto* out = reinterpret_cast<uint8_t*>(packed->specialBuffer());

    auto* stream = context->getCudaStream();
    const int threads = static_cast<int>(dims.y);
    const int grid = static_cast<int>((numBlocks + threads - 1) / threads);

    if (quantType == 0) {
        quantizeQ4_0Kernel<<<grid, threads, dims.z, *stream>>>(x, out, numBlocks);
    } else {
        quantizeQ8_0Kernel<<<grid, threads, dims.z, *stream>>>(x, out, numBlocks);
    }
    DebugHelper::checkGlobalErrorCode("ggml_quantize kernel failed");

    NDArray::registerSpecialUse({packed}, {xDense});
    if (packed != output) {
        output->assign(packed);
        MmulHelper::deleteTemporary(packed);
    }
    if (xDense != input) MmulHelper::deleteTemporary(xDense);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
