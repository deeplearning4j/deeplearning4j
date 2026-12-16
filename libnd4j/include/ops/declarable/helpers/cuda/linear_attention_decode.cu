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
// linear_attention_decode.cu — single-token decode step for linear attention.
//
// Implements the recurrent decode step of linear attention:
//
//   decay    = exp(-decayRates[h])               (per-head scalar)
//   state    = decay * state + k ⊗ v             (rank-1 outer-product update, in-place)
//   output   = q @ state                          (matrix-vector product)
//
// Optimization patterns drawn from cuLA (la_decode.py):
//   1. State is tiled in the V-dimension; each block handles one (batch, head) pair.
//   2. Warp butterfly shuffle reduction accumulates the q·state[v,:] dot product.
//   3. The per-head decay uses sd::math::sd_exp, the same clamped exponential as
//      the eager CPU helper: decay rates are unbounded, so the approximate
//      __expf intrinsic (error grows with |x|) would not match eager.
//   4. Query, key, value and output share one float storage T. The recurrent state S and the
//      decay rates D are read and written in their own storage. The arithmetic runs in the
//      DOUBLE_OR_FLOAT32 accumulator over T, S and D (kernelspec/AccumulatorPolicyTypes.h) --
//      the accumulator cpu/linear_attention_decode.cpp takes. A state element is rounded to S
//      once, when it is stored; the dot product with the query reads the accumulator value and
//      the output is rounded to T once. No scratch conversion of the state is made.
//   5. __launch_bounds__ hints to the compiler for register allocation.
//
// Layout (every operand is addressed through its strides):
//   query / key      : [batch, 1, numHeads, headDimK]
//   value            : [batch, 1, numHeads, headDimV]
//   decayRates       : [numHeads]
//   state (in/out)   : [batch, numHeads, headDimV, headDimK]
//   output           : [batch, 1, numHeads, headDimV]
//

#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <array/NDArray.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <math/templatemath.h>
#include <system/type_boilerplate.h>
#include <types/float16.h>
#include <ops/declarable/helpers/linear_attention_decode.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>

namespace sd {
namespace ops {
namespace helpers {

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

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

// Warp size — fixed by the CUDA hardware.
static constexpr int LA_WARP_SIZE = 32;

// Block size used for the decode kernel.
// 128 threads: two warps per block, each covering a contiguous K-tile.
// Chosen to allow high occupancy for the K-dimension inner loop.
static constexpr int LA_BLOCK_SIZE = 128;

// ---------------------------------------------------------------------------
// Warp/block sum reductions come from device_primitives.cuh
// (sd::device::warpReduceSum / sd::device::blockReduceSum).
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Main decode kernel
//
// Grid:  (batch * numHeads)  — one block per (batch, head) pair.
// Block: LA_BLOCK_SIZE threads.
//
// Each block:
//   1. Reads the per-head decay scalar and computes decay = exp(-decayRates[h]).
//   2. Iterates over the V-dimension: for each v-row of the state matrix,
//      a) updates state[v, :] = decay * state[v, :] + v_val * k[:]
//      b) accumulates output[v] += q[:] · state[v, :] via warp-reduce.
//   3. Writes output[v] to the output buffer.
//
// Shared memory layout (total = LA_BLOCK_SIZE/LA_WARP_SIZE accumulators):
//   AccT reductionBuf[numWarps]  — warp-leader partial sums for block reduce.
//
// No explicit shared memory for q/k/v vectors — they fit in registers for
// typical head dimensions (64-128) when threads are strided over the K-dim.
// ---------------------------------------------------------------------------
template <typename T, typename S, typename D>
SD_KERNEL __launch_bounds__(LA_BLOCK_SIZE, 2) void linearAttentionDecodeKernel(
    const T*    __restrict__ query,       // [batch, 1, numHeads, headDimK]
    const T*    __restrict__ key,         // [batch, 1, numHeads, headDimK]
    const T*    __restrict__ value,       // [batch, 1, numHeads, headDimV]
    const D*    __restrict__ decayRates,  // [numHeads]
    S*          __restrict__ state,       // [batch, numHeads, headDimV, headDimK], in-place
    T*          __restrict__ output,      // [batch, 1, numHeads, headDimV]
    // Dimension sizes
    const LongType batch,
    const LongType numHeads,
    const LongType headDimK,
    const LongType headDimV,
    // query strides [batch, seq=1, heads, headDimK]
    const LongType qS0, const LongType qS1, const LongType qS2, const LongType qS3,
    // key strides [batch, seq=1, heads, headDimK]
    const LongType kS0, const LongType kS1, const LongType kS2, const LongType kS3,
    // value strides [batch, seq=1, heads, headDimV]
    const LongType vS0, const LongType vS1, const LongType vS2, const LongType vS3,
    // output strides [batch, seq=1, heads, headDimV]
    const LongType oS0, const LongType oS1, const LongType oS2, const LongType oS3,
    // state strides [batch, heads, headDimV, headDimK]
    const LongType sS0, const LongType sS1, const LongType sS2, const LongType sS3,
    // decayRates stride [numHeads]
    const LongType dS0) {

    // -----------------------------------------------------------------
    // Map block to (batch, head) pair.
    // -----------------------------------------------------------------
    const LongType bh = static_cast<LongType>(blockIdx.x);
    if (bh >= batch * numHeads) return;

    const LongType b = bh / numHeads;
    const LongType h = bh % numHeads;

    using AccT = kernelspec::DoubleOrFloat32AccT<T, S, D>;

    // -----------------------------------------------------------------
    // Per-head decay scalar: decay = exp(-decayRates[h]).
    // decayRates are unbounded, so this is sd_exp (clamped to [-88, 88]),
    // matching linear_attention_decode.cpp; it runs once per block, so the
    // accurate path costs nothing measurable.
    // -----------------------------------------------------------------
    const AccT decay = sd::math::sd_exp<AccT, AccT>(-static_cast<AccT>(decayRates[h * dS0]));

    // -----------------------------------------------------------------
    // Shared memory for warp-leader partial sums during block reduction.
    // -----------------------------------------------------------------
    extern __shared__ char sharedMemBuf[];
    AccT* sharedMem = reinterpret_cast<AccT*>(sharedMemBuf);

    // -----------------------------------------------------------------
    // Base pointers for this (batch, head) pair.
    // -----------------------------------------------------------------
    // query: shape [batch, 1, numHeads, headDimK], seq dimension = 0
    const T* qBase = query + b * qS0 + 0 * qS1 + h * qS2;  // + dk * qS3
    // key: same layout as query
    const T* kBase = key   + b * kS0 + 0 * kS1 + h * kS2;  // + dk * kS3
    // value: shape [batch, 1, numHeads, headDimV]
    const T* vBase = value + b * vS0 + 0 * vS1 + h * vS2;  // + dv * vS3
    // state: shape [batch, numHeads, headDimV, headDimK]
    S*       sBase = state + b * sS0 + h * sS1;            // + dv * sS2 + dk * sS3
    // output: shape [batch, 1, numHeads, headDimV]
    T*       oBase = output + b * oS0 + 0 * oS1 + h * oS2;  // + dv * oS3

    // -----------------------------------------------------------------
    // Fast path for headDimK <= 256: each warp caches q[:] and k[:] once
    // in registers (eliminating headDimV redundant global reads of Q/K)
    // and warps process independent dv rows in parallel using pure
    // register warpReduceSum (eliminating 2*headDimV block barriers).
    // -----------------------------------------------------------------
    if (headDimK <= 256) {
        const int lane = static_cast<int>(threadIdx.x & (LA_WARP_SIZE - 1));
        const int warpId = static_cast<int>(threadIdx.x >> 5);
        const int numWarps = static_cast<int>(blockDim.x >> 5);

        AccT qReg[8];
        AccT kReg[8];
        int regCount = 0;
        for (LongType dk = lane; dk < headDimK; dk += LA_WARP_SIZE) {
            qReg[regCount] = static_cast<AccT>(qBase[dk * qS3]);
            kReg[regCount] = static_cast<AccT>(kBase[dk * kS3]);
            ++regCount;
        }

        for (LongType dv = warpId; dv < headDimV; dv += numWarps) {
            const AccT v_val = static_cast<AccT>(vBase[dv * vS3]);
            S* sRow = sBase + dv * sS2;
            AccT dot = static_cast<AccT>(0);

            int c = 0;
            for (LongType dk = lane; dk < headDimK; dk += LA_WARP_SIZE, ++c) {
                const AccT s_new = decay * static_cast<AccT>(sRow[dk * sS3]) + v_val * kReg[c];
                sRow[dk * sS3] = static_cast<S>(s_new);
                dot += qReg[c] * s_new;
            }

            dot = sd::device::warpReduceSum<AccT>(dot);
            if (lane == 0) {
                oBase[dv * oS3] = static_cast<T>(dot);
            }
        }
        return;
    }

    // -----------------------------------------------------------------
    // General path for headDimK > 256: block-wide reduction per v-row.
    // -----------------------------------------------------------------
    for (LongType dv = 0; dv < headDimV; ++dv) {
        const AccT v_val = static_cast<AccT>(vBase[dv * vS3]);

        // Pointer to state row [dv, :] — headDimK elements at stride sS3.
        S* sRow = sBase + dv * sS2;

        // Accumulate the dot product q · state[dv, :] in AccT.
        // Threads are strided over the K-dimension.
        AccT dot = static_cast<AccT>(0);

        for (LongType dk = static_cast<LongType>(threadIdx.x);
             dk < headDimK;
             dk += static_cast<LongType>(blockDim.x)) {

            const AccT k_val = static_cast<AccT>(kBase[dk * kS3]);
            const AccT q_val = static_cast<AccT>(qBase[dk * qS3]);

            // State update (in-place): decay * s + v * k
            const AccT s_new = decay * static_cast<AccT>(sRow[dk * sS3]) + v_val * k_val;
            sRow[dk * sS3] = static_cast<S>(s_new);

            // Accumulate q · s_new into the dot product in AccT.
            dot += q_val * s_new;
        }

        // Block-wide reduction of dot products from all threads.
        dot = sd::device::blockReduceSum(dot, sharedMem);

        // Thread 0 writes the output for this v-row.
        if (threadIdx.x == 0) {
            oBase[dv * oS3] = static_cast<T>(dot);
        }

        // Ensure all threads have finished the state update for this v-row
        // before the next iteration reads back updated values.
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Type-dispatching launcher.
// Allocates no temporary memory — state is updated in-place in its own storage.
// ---------------------------------------------------------------------------
template <typename T, typename S, typename D>
static void launchLinearAttentionDecode_(
    NDArray* query,
    NDArray* key,
    NDArray* value,
    NDArray* decayRates,
    NDArray* state,
    NDArray* output,
    cudaStream_t stream,
    dim3 dims) {

    using AccT = kernelspec::DoubleOrFloat32AccT<T, S, D>;

    // query layout: [batch, 1, numHeads, headDimK]; value layout: [batch, 1, numHeads, headDimV]
    const LongType batch    = query->sizeAt(0);
    const LongType numHeads = query->sizeAt(2);
    const LongType headDimK = query->sizeAt(3);
    const LongType headDimV = value->sizeAt(3);

    // Shared memory: one AccT per warp for block-level reduction; the named z is a floor on it.
    const int numWarps    = (static_cast<int>(dims.y) + LA_WARP_SIZE - 1) / LA_WARP_SIZE;
    const unsigned sharedBytes = std::max<unsigned>(numWarps * static_cast<unsigned>(sizeof(AccT)), dims.z);

    linearAttentionDecodeKernel<T, S, D><<<dims.x, dims.y, sharedBytes, stream>>>(
        reinterpret_cast<const T*>(query->specialBuffer()),
        reinterpret_cast<const T*>(key->specialBuffer()),
        reinterpret_cast<const T*>(value->specialBuffer()),
        reinterpret_cast<const D*>(decayRates->specialBuffer()),
        reinterpret_cast<S*>(state->specialBuffer()),
        reinterpret_cast<T*>(output->specialBuffer()),
        batch, numHeads, headDimK, headDimV,
        query->strideAt(0), query->strideAt(1), query->strideAt(2), query->strideAt(3),
        key->strideAt(0),   key->strideAt(1),   key->strideAt(2),   key->strideAt(3),
        value->strideAt(0), value->strideAt(1), value->strideAt(2), value->strideAt(3),
        output->strideAt(0), output->strideAt(1), output->strideAt(2), output->strideAt(3),
        state->strideAt(0), state->strideAt(1), state->strideAt(2), state->strideAt(3),
        decayRates->strideAt(0));

    DebugHelper::checkGlobalErrorCode("linearAttentionDecodeKernel failed");
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------
void linearAttentionDecode(
    LaunchContext* context,
    NDArray* query,
    NDArray* key,
    NDArray* value,
    NDArray* decayRates,
    NDArray* state,
    NDArray* output) {

    if (key->dataType() != query->dataType() || value->dataType() != query->dataType() ||
        output->dataType() != query->dataType()) {
        THROW_EXCEPTION("linearAttentionDecode (CUDA): query, key, value and output must share one data type");
    }

    // Validated before the bracket opens (a block that is not a multiple of 32 breaks blockReduceSum; > 128 breaks
    // __launch_bounds__).
    const dim3 dims = namedBlockDims("linear_attention_decode", query->sizeAt(0) * query->sizeAt(2), 32, LA_BLOCK_SIZE, LA_WARP_SIZE);

    // state is read-modify-write: the kernel reads the prior state and stores the updated one. A write-only listing never
    // uploads a host-written state; it is in BOTH lists (precedent lightning_attention.cu:465).
    NDArray::prepareSpecialUse({output, state}, {query, key, value, decayRates, state});

    auto stream = context->getCudaStream();

    BUILD_TRIPLE_SELECTOR(query->dataType(), state->dataType(), decayRates->dataType(),
                          launchLinearAttentionDecode_,
                          (query, key, value, decayRates, state, output, *stream, dims),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);

    DebugHelper::checkErrorCode(stream, "linearAttentionDecode failed");

    NDArray::registerSpecialUse({output, state}, {query, key, value, decayRates, state});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
