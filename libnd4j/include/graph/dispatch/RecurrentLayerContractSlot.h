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

// The live side of RecurrentLayerContract.h: the decodes over a plan slot's
// graph::SlotArgs and the describers of a vendor helper's own eager call
// (graph::Context). The contracts themselves are values.

#ifndef LIBND4J_KERNELSPEC_RECURRENTLAYERCONTRACTSLOT_H
#define LIBND4J_KERNELSPEC_RECURRENTLAYERCONTRACTSLOT_H

#include <array/NDArray.h>
#include <graph/Context.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/RecurrentLayerContract.h>

#include <vector>

namespace sd {
namespace kernelspec {

LstmLayerContract decodeLstmLayerContract(const graph::SlotArgs& args, int numInputs);

// A vendor helper's own lstmLayer call: `block` bound under `opHash` (the helper's hash()), decoded, and its
// required operands (x, Wx, Wr) checked bound. Outputs are named by index (hOutput/hLOutput/cLOutput) for the
// helper's own OUTPUT_VARIABLE.
LstmLayerContract describeEagerLstmLayerContract(LongType opHash, graph::Context& block);

GruContract decodeGruContract(const graph::SlotArgs& args, int numInputs);

// A vendor helper's own gru call: `block` bound under `opHash` (the helper's hash()), decoded, and its required
// operands (x, hI, Wx, Wh, b) checked bound.
GruContract describeEagerGruContract(LongType opHash, graph::Context& block);

// A vendor helper's own gruCell call: `block` bound under `opHash` with its kNumOutputs outputs (in op order) and
// the shapes validated.
GruCellContract describeEagerGruCellContract(LongType opHash, graph::Context& block,
                                             const std::vector<NDArray*>& outputs);

ElmanRnnContract decodeElmanRnnContract(ElmanRnnKind kind, const graph::SlotArgs& args,
                                        const std::vector<int>& inputRanks);

// A vendor helper's own static_rnn / dynamic_rnn call (the kind is the registered op's own name), its required
// operands (x, Wx, Wh, b) checked bound.
ElmanRnnContract describeEagerElmanRnnContract(LongType opHash, graph::Context& block);

SpatialTransformerContract decodeSpatialTransformerContract(SpatialTransformerKind kind, const graph::SlotArgs& args,
                                                            int numInputs);

// A vendor helper's own affine_grid / grid_sample call (the kind is the registered op's own name), both inputs
// checked bound.
SpatialTransformerContract describeEagerSpatialTransformerContract(LongType opHash, graph::Context& block);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_RECURRENTLAYERCONTRACTSLOT_H
