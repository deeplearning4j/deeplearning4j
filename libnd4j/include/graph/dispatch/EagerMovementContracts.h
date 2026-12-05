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

#ifndef LIBND4J_KERNELSPEC_EAGERMOVEMENTCONTRACTS_H
#define LIBND4J_KERNELSPEC_EAGERMOVEMENTCONTRACTS_H

#include <array/NDArray.h>
#include <graph/Context.h>
#include <graph/kernelspec/ConstantGenerationContract.h>
#include <graph/kernelspec/IndexReadProgram.h>
#include <graph/kernelspec/MovementContracts.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/ScanContract.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <system/common.h>

#include <string>
#include <vector>

// The translated arguments of the remaining eager data-movement / scan /
// multi-output-reduction / one-hot families for a delegated vendor helper
// (ACL, ...), completing EagerTranslation.h (reduce, layout) and
// EagerDispatch.h (matmul, attention, norm, convolution). Every eager entry
// binds the call through the one central EagerInvocation (EagerDispatch.h:
// identity from the helper's descriptor hash, frozen iArgs/tArgs/bArgs/dArgs,
// SOURCE_CONSTANT inputs) and runs the SAME describer a DSP plan slot runs
// for that row, so a helper reads its axes / exclusive / reverse / depth /
// on-off values / gather axis / block size / layout from these results and
// never re-reads INT_ARG/T_ARG/B_ARG itself. A non-supported() result carries
// the central decline reason; the helper declines and the row runs native.
namespace sd {
namespace kernelspec {

// describeReduceOutputContract for output `output` of the call (moments-style
// multi-output REDUCTION rows; output 0 of an ordinary row is
// describeReduceContract). `outputs` is every output of the call in order.
ReduceContract describeEagerReduceOutputContract(LongType opHash, graph::Context& block,
                                                 const std::vector<NDArray*>& outputs, int output);

// describeOneHotContract over the call: depth, the axis normalized into the
// output's rank, on/off values in the native op's priority order (tensor
// inputs over tArgs over the 1/0 defaults). Check ok().
OneHotContract describeEagerOneHotContract(LongType opHash, graph::Context& block, NDArray* output);

// describeIndexReadProgram over the call (the gather family): the table and
// index operands (binding), the gather axis resolved from the row's own
// convention -- the axis tensor (indexReadShapeAxis) when the call wires one,
// else iArg 0, else 0 -- and normalized against the table rank, exactly as
// planKernelExprMap's index-read path resolves it.
IndexReadProgram describeEagerIndexReadProgram(LongType opHash, graph::Context& block, NDArray* output);

// describeBlockRearrangeContract (MovementContracts.h) for a vendor helper's
// own call: `block` bound under the helper's descriptor hash (its hash()),
// `output` its output 0.
BlockRearrangeContract describeEagerBlockRearrangeContract(LongType opHash, graph::Context& block, NDArray* output);

// describeSequenceReverseContract (MovementContracts.h) for the call.
SequenceReverseContract describeEagerSequenceReverseContract(LongType opHash, graph::Context& block,
                                                             NDArray* output);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_EAGERMOVEMENTCONTRACTS_H
