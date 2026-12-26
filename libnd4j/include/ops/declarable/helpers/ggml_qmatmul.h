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
// ggml_qmatmul.h — Runtime quantized matmul: activations x GGML-packed weights
//
// out[m,n] = sum_k A[m,k] * dequant(W[n,k])
//
// The weight blocks decode to float through the one shared GGML block decode. Activations and output
// are any floating storage (SD_FLOAT_TYPES); the products are formed in
// kernelspec::DoubleOrFloat32AccT<activation storage, output storage> (FLOAT32 unless the activation
// or output storage is DOUBLE). The CUDA kernels accumulate in that type, the CPU helper sums the
// products in double, and the sum is converted once to the output storage.
//
// Supported quantization formats: every GGML block format ggml_dequantize decodes (GgmlQuantType 0..22). The block
// geometry is GgmlBlockDecodeTemplates.h's one table. The CUDA helper keeps dedicated kernels for Q8_0, Q4_K and Q6_K
// and runs every other format through a generic kernel with the same reduction association: the warp kernel for the
// 32-element formats, the block kernel for the 256-element ones.
//
// @author generated for deeplearning4j
//

#ifndef LIBND4J_GGML_QMATMUL_H
#define LIBND4J_GGML_QMATMUL_H

#include <graph/kernelspec/GgmlBlockDecodeTemplates.h>
#include <ops/declarable/helpers/helpers.h>

#include <limits>
#include <string>

namespace sd {
namespace ops {
namespace helpers {

// ggmlQMatMul —
//   activations  : any floating storage (SD_FLOAT_TYPES), rank-2 [M,K] or rank-3 [B,S,K] (treated as [B*S,K])
//   packedWeights: INT8 (raw GGML bytes), rank-1  [N * (K/blockSize) * bytesPerBlock]
//   output       : any floating storage (SD_FLOAT_TYPES), same rank as activations with K replaced by N;
//                  its dtype is the one the op's outputDtype iArg selected (GgmlDequantOutputType,
//                  ggml_dequantize.h)
//   quantType    : GgmlQuantType enum value (from ggml_dequantize.h)
//   N            : number of output rows in the weight matrix
//   K            : inner dimension (must be divisible by blockSize for quantType)
//
// The entry point reads exactly N * (K/blockSize) * bytesPerBlock bytes of packedWeights and bounds nothing itself:
// its callers (ggml_qmatmul, ggml_qmatmul_lora) first REQUIRE ggmlQMatMulWeightsMismatch (below) to be "".
//
SD_LIB_HIDDEN void ggmlQMatMul(sd::LaunchContext* context,
                                sd::NDArray* activations,
                                sd::NDArray* packedWeights,
                                sd::NDArray* output,
                                int quantType,
                                sd::LongType N,
                                sd::LongType K);

enum class GgmlPendingActMulKind : int {
    NONE = 0,
    SILU_AND_MUL = 1,
    GELU_TANH_AND_MUL = 2
};

// Thread-local fused activation-mul prologue offer for the immediately following ggml_qmatmul
// Blackwell MXFP8 prefill call. When accepted, ggml_qmatmul computes act(gate)*up directly in
// registers inside ggmlActMulQuantizeToMxfp8Kernel, eliminating both the DRAM write and DRAM
// read of the intermediate [M, K] buffer. If not accepted (or if any other op runs first),
// ggmlFlushPendingActMulPrologue() materializes deferredOutput so semantics remain bit-exact.
SD_LIB_HIDDEN bool ggmlCanOfferActMulMxfp8Prologue(sd::LaunchContext* context,
                                                   sd::NDArray* gate,
                                                   sd::NDArray* up,
                                                   sd::NDArray* deferredOutput,
                                                   GgmlPendingActMulKind kind);
SD_LIB_HIDDEN void ggmlSetPendingActMulPrologue(sd::LaunchContext* context,
                                                sd::NDArray* gate,
                                                sd::NDArray* up,
                                                sd::NDArray* deferredOutput,
                                                GgmlPendingActMulKind kind);
SD_LIB_HIDDEN void ggmlFlushPendingActMulPrologue();
SD_LIB_HIDDEN bool ggmlHasPendingActMulPrologue();
SD_LIB_HIDDEN void ggmlFlushPendingActMulIfUnsafeForSlot(sd::NDArray* const* inputs,
                                                         int numInputs,
                                                         sd::NDArray* const* outputs,
                                                         int numOutputs);

// The bytes of one packed block of GGML format `quantType`: GgmlBlockDecodeTemplates.h's one geometry table, the table
// ggml_dequantize, the central block-decode program and both fused kernels read. -1 for a value that names no format.
// Defined inline (not SD_LIB_HIDDEN) to avoid duplicate-symbol link errors between the CPU (.cpp) and CUDA (.cu)
// translation units.
static SD_INLINE int ggmlQMatMulBytesPerBlock(int quantType) {
    return kernelspec::ggml::blockBytes(quantType);
}

// The elements of one packed block of GGML format `quantType` (32 or 256), from the same table; -1 for a value that
// names no format. ggml::blockElements alone answers every int, so the byte table names the format first.
static SD_INLINE int ggmlQMatMulElemsPerBlock(int quantType) {
    return kernelspec::ggml::blockBytes(quantType) > 0 ? kernelspec::ggml::blockElements(quantType) : -1;
}

// ggmlQMatMulWeightsMismatch — the ONE rule for the packed weights of the fused quantized-matmul forward ops.
//
// ggml_qmatmul and ggml_qmatmul_lora (generic/nn) REQUIRE it before ggmlQMatMul reads a byte, and the lanes' operand
// extent rules (graph/kernelspec/impl/RowGraph.cpp: ggmlQmatmulExtent, ggmlQmatmulLoraExtent) decline the calls it
// rejects by calling this same function, so native and the rule that keeps a lane off the calls native raises on
// cannot drift.
//
// The weights are the logical [N, K] matrix in the GGML block layout: N rows of K / elementsPerBlock blocks of
// bytesPerBlock bytes, so the buffer holds exactly N * (K / elementsPerBlock) * bytesPerBlock bytes -- the bytes
// ggmlQMatMul reads, on CPU and CUDA alike. A shorter buffer is read past its end; a longer one is the weight of other
// dimensions than the call names, which the kernels would read as its prefix.
//
// quantType, N and K are the call's int64 iArgs and are judged at that width: narrowing the quantType to the int the
// kernels take first would turn 2^32 + 4 into Q8_0, and a negative N or K, or a product beyond LongType (which an
// unchecked N * (K / elementsPerBlock) * bytesPerBlock wraps), names no length at all.
//
// Defined inline (not SD_LIB_HIDDEN) like the two geometry accessors above: the CPU (.cpp), CUDA (.cu) and graph
// translation units each take their own copy, and a selectively excluded op leaves no definition to link against.
//
// Returns "" when the call is one the kernels serve, otherwise the reason it is not.
static SD_INLINE std::string ggmlQMatMulWeightsMismatch(sd::LongType quantType, sd::LongType N, sd::LongType K,
                                                       sd::LongType packedLength) {
    const bool narrowsLosslessly = quantType >= std::numeric_limits<int>::min() &&
                                   quantType <= std::numeric_limits<int>::max();
    const int bytesPerBlock = narrowsLosslessly ? ggmlQMatMulBytesPerBlock(static_cast<int>(quantType)) : -1;
    const int elementsPerBlock = narrowsLosslessly ? ggmlQMatMulElemsPerBlock(static_cast<int>(quantType)) : -1;
    if (bytesPerBlock <= 0 || elementsPerBlock <= 0)
        return "quantType " + std::to_string(quantType) +
               " is not a GGML block format the fused op decodes (0..22)";
    if (K % elementsPerBlock != 0)
        return "K = " + std::to_string(K) + " is not a multiple of the " + std::to_string(elementsPerBlock) +
               "-element block of quantType " + std::to_string(quantType);
    const sd::LongType blocksPerRow = K / elementsPerBlock;
    const sd::LongType largest = std::numeric_limits<sd::LongType>::max();
    if (N < 0 || blocksPerRow < 0 || blocksPerRow > largest / bytesPerBlock ||
        (blocksPerRow != 0 && N > largest / (blocksPerRow * bytesPerBlock)))
        return "N = " + std::to_string(N) + ", K = " + std::to_string(K) + " name no packed length";
    const sd::LongType packedBytes = N * blocksPerRow * bytesPerBlock;
    if (packedLength != packedBytes)
        return "packedWeights length " + std::to_string(packedLength) + " != expected " + std::to_string(packedBytes) +
               " (N=" + std::to_string(N) + " K=" + std::to_string(K) + " bpb=" + std::to_string(bytesPerBlock) +
               " epb=" + std::to_string(elementsPerBlock) + ")";
    return "";
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_GGML_QMATMUL_H
