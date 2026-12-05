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

// The live side of MatmulContract (ADR-0192 wave 3): the checks that read a plan's NativeSlot or SlotArgs, and the
// ones that read bound arrays. Each forwards to the value form in graph/kernelspec.

#include <graph/dispatch/MatmulContractSlot.h>
#include <graph/dispatch/MatmulGemmFlagsSlot.h>
#include <graph/kernelspec/MetaOpTable.h>

#include <algorithm>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

// generic/blas/batched_gemm.cpp + helpers/cpu/batched_gemm.cpp: an empty
// scalar array is the BLAS default, one value is broadcast to every pair.
double operandListScalar(const std::vector<NDArray*>& inputs, int input, int pair, double defaultValue,
                         const char* role) {
  if (input < 0 || static_cast<size_t>(input) >= inputs.size() || inputs[static_cast<size_t>(input)] == nullptr) {
    const std::string message = std::string("MatmulContract: operand-list ") + role + " input is not bound";
    THROW_EXCEPTION(message.c_str());
  }
  NDArray* values = inputs[static_cast<size_t>(input)];
  const LongType count = values->lengthOf();
  if (count == 0) return defaultValue;
  return values->e<double>(count == 1 ? 0 : static_cast<LongType>(pair));
}

}  // namespace

std::string matmulArgumentsReason(const graph::SlotArgs& args, MatmulLaneCapabilities capabilities) {
  return matmulArgumentsReason(args.iArgs, args.numIArgs, args.tArgs, args.numTArgs, capabilities);
}

bool matmulGemmFlags(const graph::NativeSlot& slot, MatmulGemmFlags& flags) {
  return matmulGemmFlags(metaOpRow(slot), slot.args.iArgs, slot.args.numIArgs, slot.args.tArgs, slot.args.numTArgs,
                         flags);
}

bool matmulReadsPriorOutput(const graph::NativeSlot& slot) {
  MatmulGemmFlags flags;
  const bool decoded = matmulGemmFlags(slot, flags);
  return matmulGemmFlagsReadPriorOutput(decoded, flags);
}

std::string matmulListScalarsReason(const MatmulContract& contract, const std::vector<NDArray*>& inputs) {
  if (!contract.arguments.operandLists || contract.alphaInput < 0 || contract.betaInput < 0)
    return "the contract is no operand list";
  const LongType pairs = contract.listPairs();
  for (int input : {contract.alphaInput, contract.betaInput}) {
    if (static_cast<size_t>(input) >= inputs.size() || inputs[static_cast<size_t>(input)] == nullptr)
      return "an operand-list scalar input is not bound";
    const LongType count = inputs[static_cast<size_t>(input)]->lengthOf();
    if (count > 1 && count != pairs)
      return std::string(input == contract.alphaInput ? "alpha" : "beta") +
             " must hold one value or one value per pair (" + std::to_string(pairs) + "), got " +
             std::to_string(count);
  }
  return std::string();
}

double matmulListAlpha(const MatmulContract& contract, const std::vector<NDArray*>& inputs, int pair) {
  return operandListScalar(inputs, contract.alphaInput, pair, 1.0, "alpha");
}

double matmulListBeta(const MatmulContract& contract, const std::vector<NDArray*>& inputs, int pair) {
  return operandListScalar(inputs, contract.betaInput, pair, 0.0, "beta");
}

// Moved verbatim from the native-only static serialTileLayout that used to
// live in helpers/cuda/MmulHelper.cu (SERIAL_FMA tiled schedule
// parity): same checks, same order, same early-return shape -- only the
// names changed (serialTileLayout -> matmulSerialTileLayout, SerialTileLayout
// -> MatmulSerialTileLayout) so Vulkan's recorder-side planner can call the
// exact same predicate MmulHelper.cu now delegates to, instead of a second,
// independently-maintained copy that could silently drift from native's.
bool matmulSerialTileLayout(NDArray* x, NDArray* y, NDArray* z, bool tx, bool ty,
                            MatmulSerialTileLayout& layout) {
  if (z->dataType() != DataType::FLOAT32) return false;
  const int xr = x->rankOf(), yr = y->rankOf(), zr = z->rankOf();
  if ((xr != 2 && xr != 3) || (yr != 2 && yr != 3) || zr != std::max(xr, yr)) return false;
  if ((xr == 3 && x->sizeAt(0) != 1) || (yr == 3 && y->sizeAt(0) != 1) ||
      (zr == 3 && z->sizeAt(0) != 1)) return false;
  const int xm = xr - (tx ? 1 : 2), xk = xr - (tx ? 2 : 1);
  const int yk = yr - (ty ? 1 : 2), yn = yr - (ty ? 2 : 1);
  layout = {x->sizeAt(xm), y->sizeAt(yn), x->sizeAt(xk),
            shape::stride(x->shapeInfo())[xm], shape::stride(z->shapeInfo())[zr - 2],
            shape::stride(z->shapeInfo())[zr - 1]};
  if (layout.m <= 0 || layout.n <= 0 || layout.k <= 0 || y->sizeAt(yk) != layout.k ||
      z->sizeAt(zr - 2) != layout.m || z->sizeAt(zr - 1) != layout.n) return false;
  // Effective A rows have contiguous K; B is [K,N] with strides [1,K].
  // Shifted view bases are supported, including padded A rows and output rows/columns.
  if (shape::stride(x->shapeInfo())[xk] != 1 || layout.aRow < layout.k ||
      shape::stride(y->shapeInfo())[yk] != 1 || shape::stride(y->shapeInfo())[yn] != layout.k)
    return false;
  // Explicitly prove disjoint output rows or columns. Other output views retain
  // the general coordinate/stride kernel, rather than assuming contiguity.
  return (layout.cCol == 1 && layout.cRow >= layout.n) ||
         (layout.cRow == 1 && layout.cCol >= layout.m);
}

}  // namespace kernelspec
}  // namespace sd
