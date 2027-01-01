/* ******************************************************************************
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
// Automatic op fusion pass for NativeDynamicShapePlan.
// Detects fusible patterns in the execution plan and replaces multi-op
// sequences with single fused kernels that eliminate intermediate buffers
// and kernel launch overhead.
//

#ifndef LIBND4J_FUSION_PASS_H
#define LIBND4J_FUSION_PASS_H

#include <system/common.h>
#include <climits>
#include <vector>
#include <string>

namespace sd {
namespace graph {

// Forward declaration
struct NativeSlot;

/**
 * Describes a detected fusible pattern in the execution plan.
 */
struct FusionCandidate {
    int startSlot;              // First slot in the fusible sequence
    int endSlot;                // Last slot (inclusive)

    enum FusionType {
        ELEMENTWISE_CHAIN,      // Consecutive unary/binary elementwise ops
        BIAS_ACTIVATION,        // add(bias) -> activation (relu/sigmoid/tanh/gelu)
        MATMUL_BIAS_ACTIVATION, // matmul [-> add(bias)] [-> add(residual)] [-> activation] [-> add(residual)]
        CONVOLUTION_BIAS_ACTIVATION, // the same chain after a forward convolution
        NORM_ACTIVATION,        // forward batchnorm -> activation only (no bias, no residual member)
        PARALLEL_MATMUL,        // horizontal matmuls sharing the same left operand (Q/K/V, SwiGLU gate/up), cycle-checked
    };

    FusionType type;
    std::vector<int> slotIndices;   // All slots consumed by this fusion
    int chainLength;                // Number of ops in the chain
    // Producer epilogue chains: the kernelspec::EpilogueMember role of
    // slotIndices[i + 1] (BIAS / RESIDUAL / ACTIVATION), as detected.
    std::vector<int> epilogueRoles;
    // PARALLEL_MATMUL (TVM PRs #21313, #21407, #21408): optional downstream
    // concat slot that reassembles all branch outputs along the trailing axis.
    int trailingConcatSlot = -1;
    // True when every branch output is consumed solely by trailingConcatSlot
    // (not a requested output, no other consumers), allowing split elision.
    bool elideBranchOutputs = false;
};

/**
 * Fusion pass that analyzes and transforms execution plans.
 *
 * The pass runs during plan compilation and identifies multi-op sequences
 * that can be replaced with single fused kernels. This eliminates:
 * - Intermediate buffer allocations (O(N) -> O(1) for chain of N ops)
 * - Kernel launch overhead (one launch instead of N)
 * - Global memory round-trips (data stays in registers/L1)
 */
class SD_LIB_EXPORT FusionPass {
public:
    /**
     * Analyze a plan and return all detected fusion candidates.
     *
     * @param slots Array of NativeSlot describing each op
     * @param numSlots Number of slots in the plan
     * @param externalInputRanks Optional ranks for external inputs (size = numExternalInputs).
     *                           Used by MATMUL_BIAS_ACTIVATION fusion to validate that the
     *                           bias operand is a 1D vector. Pass empty vector if unknown
     *                           (some MATMUL_BIAS_ACTIVATION candidates will be skipped).
     * @return Vector of fusion candidates, sorted by startSlot
     */
    static std::vector<FusionCandidate> detectFusions(
        NativeSlot* slots, int numSlots,
        const std::vector<int>& externalInputRanks = {},
        const int* requestedOutputSlots = nullptr, int numRequestedOutputs = 0);

    /**
     * Apply detected fusions by marking slots for in-place execution.
     *
     * For ELEMENTWISE_CHAIN: Each elementwise op after the first reuses the previous
     * op's output buffer when it is that output's only consumer. Runs of members with
     * an eager-equivalent fused kernel code become fused-chain heads and tails.
     *
     * For BIAS_ACTIVATION: The activation op reuses the add op's output buffer.
     *
     * Every slot's fused-chain metadata is rebuilt from the candidates, so a chain
     * formed by an earlier call never outlives this one.
     *
     * @param slots Array of NativeSlot (modified in place)
     * @param numSlots Number of slots
     * @param candidates Fusion candidates from detectFusions()
     * @param requestedOutputSlots Flat output indices the caller reads (may be null);
     *                             each counts as one more consumer
     * @param numRequestedOutputs Length of requestedOutputSlots
     * @return Number of fusions successfully applied
     */
    static int applyFusions(
        NativeSlot* slots, int numSlots,
        const std::vector<FusionCandidate>& candidates,
        const int* requestedOutputSlots = nullptr, int numRequestedOutputs = 0);

    /**
     * Maximum chain length for element-wise in-place buffer chaining.
     * No practical limit — each op is still a separate kernel launch,
     * so chain length only affects buffer reuse (no register pressure).
     */
    static constexpr int MAX_CHAIN_LENGTH = INT_MAX;

    /**
     * Sentinel value for fusedChainSecondaryInputSources entries that have
     * no secondary input (i.e., unary ops in a fused chain).
     * Distinct from negative source indices which encode external inputs
     * as -(extIdx+1).
     */
    static constexpr int FUSED_NO_SECONDARY_SOURCE = INT32_MIN;
};

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_FUSION_PASS_H
