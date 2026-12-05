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

#ifndef LIBND4J_MLX_KERNEL_EXPR_LANE_H
#define LIBND4J_MLX_KERNEL_EXPR_LANE_H

#include <config.h>

#if HAVE_MLX

#include <array/DataType.h>
#include <graph/NativeDynamicShapePlan.h>
namespace mlx { namespace core { struct Stream; } }

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec { struct RowDispatch; }
namespace graph {

// One output of a generated slot: the storage dtype and shape of the
// framework array it fills.
struct MlxKernelExprOutput {
  DataType type = DataType::UNKNOWN;
  std::vector<LongType> shape;
};

// What a slot's program writes into its input operands and reads back of its outputs
// (kernelspec::LaneInputWrite: storeInputTensor + loadOutputTensor). A whole-tensor lane writes an
// in-place-written input ONCE, as its whole updated tensor: `writtenInputs` returns it, keyed by the
// kernel input ordinal, for the caller to publish into that input's array. A program that reads an
// output it has not written yet (an in-place record) reads `priorOutput`: the content the output's
// array held before the slot, asked only for an output the program reads.
struct MlxKernelExprIo {
  std::vector<std::pair<int, std::shared_ptr<void>>> writtenInputs;
  std::function<std::shared_ptr<void>(int output)> priorOutput;
};

bool mlxHasStorageType(DataType type);
// Exact storage conversion used by row-forwarded CAST/IDENTITY as well as MAP.
std::shared_ptr<void> emitMlxForward(const std::shared_ptr<void>& value, DataType outputType,
                                    const std::vector<LongType>& outputShape, const mlx::core::Stream& stream);
// `generator` is the staged copy the region draws from when MLX evaluates it
// (MlxIRBuilder::MlxGraph::staging, kernelspec::RuntimeStateStaging), or null
// for a slot that draws nothing. It must outlive the returned values' evaluation.
std::vector<std::shared_ptr<void>> emitMlxNativeSupplier(const NativeSlot& slot,
    const std::vector<std::shared_ptr<void>>& inputs, const std::vector<MlxKernelExprOutput>& outputs,
    RandomGenerator* generator, const mlx::core::Stream& stream, std::string& reason);

// Realize a centrally bound dispatch over lazy SDK input values. Shape,
// order, controls and output storage come from dispatchSlot, never a second
// local MAP plan. The explicit stream owns every emitted primitive. Returns
// one value per output, or a rejection before starting execution. `inputs`
// covers the dispatch kernel's inputs: the slot's tensor inputs, then one
// value per RUNTIME_STATE operand (dispatch.runtimeState) in that order.
// `io` (optional) receives the inputs the program wrote in place and supplies the prior content of an
// output it reads before writing (MlxKernelExprIo); a caller without one gets a program that does
// neither admitted-and-emitted exactly as before, and a program that needs one fails closed.
std::vector<std::shared_ptr<void>> emitMlxKernelExprSlot(const NativeSlot& slot,
                                                         const kernelspec::RowDispatch& dispatch,
                                                         const std::vector<std::shared_ptr<void>>& inputs,
                                                         const std::vector<MlxKernelExprOutput>& outputs,
                                                         const mlx::core::Stream& stream, std::string& reason,
                                                         MlxKernelExprIo* io = nullptr);
// ADR-0141: the slot's one MLX admission, central admitDispatch over this
// lane's tables -- the same answer emitMlxKernelExprSlot emits from.
std::string mlxDispatchRejection(const kernelspec::RowDispatch& dispatch);

}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLX

#endif  // LIBND4J_MLX_KERNEL_EXPR_LANE_H
