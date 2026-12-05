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
// CUDA implementation of per-layer KL divergence for adaptive quantization.
//
// One CUDA block per row. Each block:
//   1. Loads the row, divides by temperature, reduces for max (stable softmax).
//   2. Computes log-softmax for reference and quantized logits.
//   3. Accumulates KL contribution per element.
//   4. Reduces the KL sum for this row and writes to a per-row buffer.
// A final reduction kernel averages over rows.
//

#include <ops/declarable/helpers/kl_divergence_per_layer.h>
#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <math/templatemath.h>
#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <cfloat>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>

namespace sd {
namespace ops {
namespace helpers {

static constexpr int KL_WARP_SIZE = 32;

// Named geometry for a one-block-per-item kernel: x = grid cap, y = block, z = shared-memory floor (LaunchDims.h).
// The kernel does not stride over blocks and block-reduces, so an environment-overridden axis it cannot honour is
// rejected here (fail closed, never clamped) -- before any prepareSpecialUse bracket opens.
static dim3 namedBlockDims(const char* key, LongType blocks, int minBlock, int maxBlock, int quantum) {
  const dim3 named = getLaunchDims(key);
  const int block = static_cast<int>(named.y);
  if (block < minBlock || block > maxBlock || block % quantum != 0)
    THROW_EXCEPTION((std::string(key) + ": block " + std::to_string(block) + " must be a multiple of " +
                     std::to_string(quantum) + " in [" + std::to_string(minBlock) + ", " + std::to_string(maxBlock) +
                     "]").c_str());
  if (static_cast<int>(named.z) < 0 || named.z > 48u * 1024u)
    THROW_EXCEPTION((std::string(key) + ": shared-memory floor " + std::to_string(static_cast<int>(named.z)) +
                     " must be in [0, 49152]").c_str());
  if (blocks > static_cast<LongType>(named.x))
    THROW_EXCEPTION((std::string(key) + ": grid cap " + std::to_string(named.x) + " does not cover " +
                     std::to_string(blocks) + " blocks; the kernel maps one block per item and does not stride")
                        .c_str());
  return dim3(static_cast<unsigned int>(blocks), named.y, named.z);
}

// Accumulator/scratch type: always double (CPU parity, coordinator ruling d4a2da8f). The CPU helper computes each
// row's log-softmax and KL in double and folds the row sums serially in row order, so the CUDA kernels do the same
// -- one stated fold order, never a FLOAT32 accumulation that rounded a float call's loss differently.
template <typename T>
struct AccType { using type = double; };

// ─────────────────────────────────────────────────────────────────────────────
// Kernel: per-row log-softmax + KL divergence accumulation
// Thread 0 of each block computes its row serially in double, in element order -- the CPU helper's exact fold
// (logSoftmaxRow's max via the first element, the exp sums in column order, the KL term sum in column order) -- so
// the row loss is bit-identical to CPU whatever the block geometry; the block's other threads idle.
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
SD_KERNEL void klPerRowKernel(
    const T* __restrict__ ref,
    const T* __restrict__ quant,
    double* __restrict__ rowKL,
    const LongType numRows,
    const LongType dim,
    const double temperature) {

    const LongType r = blockIdx.x;
    if (r >= numRows || threadIdx.x != 0) return;

    const LongType rowOffset = r * dim;

    // Numerically-stable log-softmax (cpu/kl_divergence_per_layer.cpp logSoftmaxRow): the max via the first element.
    double refMax = static_cast<double>(ref[rowOffset]) / temperature;
    for (LongType c = 1; c < dim; ++c) {
        const double v = static_cast<double>(ref[rowOffset + c]) / temperature;
        if (v > refMax) refMax = v;
    }
    double refLogSum = 0.0;
    for (LongType c = 0; c < dim; ++c) {
        const double v = static_cast<double>(ref[rowOffset + c]) / temperature - refMax;
        refLogSum += sd::math::sd_exp<double, double>(v);
    }
    refLogSum = sd::math::sd_log<double, double>(refLogSum);

    double qMax = static_cast<double>(quant[rowOffset]) / temperature;
    for (LongType c = 1; c < dim; ++c) {
        const double v = static_cast<double>(quant[rowOffset + c]) / temperature;
        if (v > qMax) qMax = v;
    }
    double qLogSum = 0.0;
    for (LongType c = 0; c < dim; ++c) {
        const double v = static_cast<double>(quant[rowOffset + c]) / temperature - qMax;
        qLogSum += sd::math::sd_exp<double, double>(v);
    }
    qLogSum = sd::math::sd_log<double, double>(qLogSum);

    // KL(P||Q) = sum_c P[c] * (log P[c] - log Q[c]), summed serially in column order as the CPU helper does.
    double kl = 0.0;
    for (LongType c = 0; c < dim; ++c) {
        const double logP = static_cast<double>(ref[rowOffset + c]) / temperature - refMax - refLogSum;
        const double logQ = static_cast<double>(quant[rowOffset + c]) / temperature - qMax - qLogSum;
        const double p = sd::math::sd_exp<double, double>(logP);
        if (p > 1e-12) {
            kl += p * (logP - logQ);
        }
    }
    rowKL[r] = kl;
}

// ─────────────────────────────────────────────────────────────────────────────
// Kernel: reduce per-row KL to a single mean scalar
// Thread 0 sums the rows serially in row order and divides by the row count in double -- the CPU helper's fold
// (totalKL += rowKL[r] for r in 0..numRows-1, then / numRows), so the mean is bit-identical to CPU.
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
SD_KERNEL void klMeanKernel(
    const double* __restrict__ rowKL,
    T* __restrict__ output,
    const LongType numRows) {

    if (threadIdx.x != 0) return;

    double sum = 0.0;
    for (LongType i = 0; i < numRows; ++i)
        sum += rowKL[i];

    if (numRows > 0)
        output[0] = static_cast<T>(sum / static_cast<double>(numRows));
    else
        output[0] = static_cast<T>(0.0);
}

// ─────────────────────────────────────────────────────────────────────────────
// Typed launcher
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
static void klLauncher(const cudaStream_t* stream,
                        const void* vRef, const void* vQuant,
                        void* vOutput, void* vRowKL,
                        LongType numRows, LongType dim, double temperature, dim3 rowDims, dim3 meanDims) {
    auto ref    = reinterpret_cast<const T*>(vRef);
    auto quant  = reinterpret_cast<const T*>(vQuant);
    auto output = reinterpret_cast<T*>(vOutput);
    auto rowKL  = reinterpret_cast<double*>(vRowKL);

    int blockDim = static_cast<int>(rowDims.y);
    if (dim < blockDim) {
        blockDim = ((dim + KL_WARP_SIZE - 1) / KL_WARP_SIZE) * KL_WARP_SIZE;
        if (blockDim < KL_WARP_SIZE) blockDim = KL_WARP_SIZE;
    }
    // The per-row kernel folds serially on thread 0: no block reduction, no shared memory; the named floor stays
    // validated by namedBlockDims and is honored as the launch's dynamic-smem request.
    size_t smSize = static_cast<size_t>(rowDims.z);

    klPerRowKernel<T><<<rowDims.x, blockDim, smSize, *stream>>>(
        ref, quant, rowKL, numRows, dim, temperature);
    DebugHelper::checkGlobalErrorCode("klPerRowKernel failed");

    // Single-warp kernel: thread 0 folds the rows serially in row order (the named block is validated to be exactly 32).
    klMeanKernel<T><<<meanDims.x, meanDims.y, meanDims.z, *stream>>>(rowKL, output, numRows);
    DebugHelper::checkGlobalErrorCode("klMeanKernel failed");
}

BUILD_SINGLE_TEMPLATE(void klLauncher,
                      (const cudaStream_t* stream,
                       const void* vRef, const void* vQuant,
                       void* vOutput, void* vRowKL,
                       LongType numRows, LongType dim, double temperature, dim3 rowDims, dim3 meanDims),
                      SD_FLOAT_TYPES);

static bool isContiguousC(NDArray* a) {
    if (a == nullptr || a->lengthOf() == 0) return true;
    if (a->offset() != 0) return false;
    const int r = a->rankOf();
    if (r == 0) return true;
    LongType expected = 1;
    for (int d = r - 1; d >= 0; --d) {
        const LongType s = a->sizeAt(d);
        if (s > 1 && a->strideAt(d) != expected) return false;
        expected *= s;
    }
    return true;
}

static NDArray* allocDenseC(NDArray* out, LaunchContext* context) {
    if (out->rankOf() == 0) return new NDArray(out->dataType(), context);
    std::vector<LongType> dims(static_cast<size_t>(out->rankOf()));
    for (int d = 0; d < out->rankOf(); ++d) dims[static_cast<size_t>(d)] = out->sizeAt(d);
    return NDArrayFactory::create('c', dims, out->dataType(), context);
}

// ─────────────────────────────────────────────────────────────────────────────
// Public entry point
// ─────────────────────────────────────────────────────────────────────────────
void klDivergencePerLayer(NDArray* referenceLogits,
                           NDArray* quantizedLogits,
                           NDArray* output,
                           double temperature,
                           LaunchContext* context) {
    LongType dim     = referenceLogits->sizeAt(referenceLogits->rankOf() - 1);
    LongType numRows = referenceLogits->lengthOf() / dim;
    if (temperature <= 0.0) temperature = 1.0;

    auto stream = context->getCudaStream();

    // Named geometry is validated before rowKL is allocated and before the bracket opens.
    const dim3 rowDims = namedBlockDims("kl_divergence_per_layer", numRows, KL_WARP_SIZE, 1024, KL_WARP_SIZE);
    const dim3 meanDims =
        namedBlockDims("single_warp_fold", 1, KL_WARP_SIZE, KL_WARP_SIZE, KL_WARP_SIZE);

    NDArray* refC = isContiguousC(referenceLogits) ? referenceLogits : referenceLogits->dup('c');
    NDArray* quantC = isContiguousC(quantizedLogits) ? quantizedLogits : quantizedLogits->dup('c');
    const bool outNeedsCopy = !isContiguousC(output);
    NDArray* outC = outNeedsCopy ? allocDenseC(output, context) : output;

    // The row losses are always DOUBLE (CPU parity, ruling d4a2da8f): both kernels fold in double, and the mean's
    // single rounding into the output type lands on the store -- exactly the CPU helper's.
    auto rowKL = NDArrayFactory::create('c', {numRows}, DataType::DOUBLE, context);

    // rowKL is written by klPerRowKernel and read by klMeanKernel: it belongs in both lists' registration.
    NDArray::prepareSpecialUse({outC, rowKL}, {refC, quantC});

    BUILD_SINGLE_SELECTOR(refC->dataType(), klLauncher,
                          (stream,
                           refC->specialBuffer(), quantC->specialBuffer(),
                           outC->specialBuffer(), rowKL->specialBuffer(),
                           numRows, dim, temperature, rowDims, meanDims),
                          SD_FLOAT_TYPES);

    NDArray::registerSpecialUse({outC, rowKL}, {refC, quantC});

    if (outNeedsCopy) {
        output->assign(outC);
        MmulHelper::deleteTemporary(outC);
    }
    if (refC != referenceLogits) MmulHelper::deleteTemporary(refC);
    if (quantC != quantizedLogits) MmulHelper::deleteTemporary(quantC);
    MmulHelper::deleteTemporary(rowKL);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
