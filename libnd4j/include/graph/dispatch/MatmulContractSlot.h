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

// The live side of MatmulContract.h: the checks that read a plan's NativeSlot
// or SlotArgs, and the ones that read bound arrays. The contract itself is a
// value.

#ifndef LIBND4J_KERNELSPEC_MATMULCONTRACTSLOT_H
#define LIBND4J_KERNELSPEC_MATMULCONTRACTSLOT_H

#include <array/NDArray.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/MatmulContract.h>

#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// An operand-list contract's alpha and beta (MatmulContract::listPairs), read
// from the alphaInput / betaInput arrays of `inputs` (op input order) exactly
// as native batched_gemm reads them: an empty array is the BLAS default
// (alpha 1, beta 0), a single value applies to every pair, otherwise the
// pair's own value. matmulListScalarsReason is non-empty when either array
// holds another count (native rejects it) or the contract is no operand list.
std::string matmulListScalarsReason(const MatmulContract& contract, const std::vector<NDArray*>& inputs);
double matmulListAlpha(const MatmulContract& contract, const std::vector<NDArray*>& inputs, int pair);
double matmulListBeta(const MatmulContract& contract, const std::vector<NDArray*>& inputs, int pair);

// matmulReadsPriorOutput (MatmulContract.h) over a live plan slot: the same
// row and arguments (matmulGemmFlags' one decode).
bool matmulReadsPriorOutput(const graph::NativeSlot& slot);

// The args-only form of the two checks matmulArgumentsReason's SlotArgs
// actually depends on (SERIAL_FMA, beta), for a caller that only carries a
// SlotArgs and cannot reach the owning NativeSlot -- e.g. a backend's
// hand-catalog argsPrecheck hook, which runs ahead of lowering with no slot
// access by design. Unlike the NativeSlot overloads, this does not
// short-circuit on metaMatmulExpansion(slot) != GEMM, so it is only correct
// for a caller that registers it exclusively against a native matmul slot
// (every current caller).
std::string matmulArgumentsReason(const graph::SlotArgs& args,
                                  MatmulLaneCapabilities capabilities = MatmulLaneCapabilities::NONE);

// Whether (x, y, z) -- the SERIAL_FMA GEMM's operands, `tx`/`ty` exactly as
// matmulSerialElement reads them -- qualifies for the SERIAL_FMA tiled
// schedule (kMatmulSerialTile*, MatmulContract.h), vs. the general
// one-output-per-lane schedule every SERIAL_FMA contract always supports
// regardless of this predicate.
// Requires: a FLOAT32 output (moved verbatim from the original native-only
// predicate -- SERIAL_FMA's own dtype gate is matmulSerialStorageSupported,
// but the tiled schedule specifically has only ever been proven against
// FLOAT32's AggregateType; widening it to another accumulator dtype is a
// separate, not-yet-done change, not something this move silently grants);
// 2D or batch-of-1 3D operands; A's effective rows contiguous in K; B laid
// out [K, N] with strides [1, K]; and C's rows or columns disjoint and
// contiguous in one axis (the tiled schedule's per-lane output store
// assumes this). On success, fills `layout` and returns true; otherwise
// leaves `layout` unspecified and returns false, so the caller falls back
// to the general schedule exactly as before this predicate had a shared
// home. Native CUDA (MmulHelper.cu) and Vulkan's recorder-side planner
// (VulkanSegmentRecorder.cpp) must call this exact function so the
// tiled-vs-general decision can never diverge between backends.
bool matmulSerialTileLayout(NDArray* x, NDArray* y, NDArray* z, bool tx, bool ty,
                            MatmulSerialTileLayout& layout);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_MATMULCONTRACTSLOT_H
