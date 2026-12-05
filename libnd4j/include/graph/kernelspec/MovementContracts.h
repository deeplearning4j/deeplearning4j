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

#ifndef LIBND4J_KERNELSPEC_MOVEMENTCONTRACTS_H
#define LIBND4J_KERNELSPEC_MOVEMENTCONTRACTS_H

#include <graph/kernelspec/SlotDescriptor.h>
#include <system/common.h>

#include <string>

// The value contracts of the block-rearrangement and reverse_sequence rows,
// decoded from a SlotDescriptor. A compiled plan slot and an eager helper call
// (graph/dispatch/EagerMovementContracts.h, which binds the call and then runs
// these same describers) read one ABI.
namespace sd {
namespace kernelspec {

// ---------------------------------------------------------------------------
// Block rearrangement (space_to_depth / depth_to_space / space_to_batch /
// batch_to_space).
// ---------------------------------------------------------------------------

// The block size and channel layout of a block-rearrangement row, read at the
// ordinals the row itself declares (KernelSpec::iArgDefaults): the structural
// iArg at ordinal 0 is the block size; a row that also declares an "isNHWC"
// iArg selects its layout by that argument (native depth_to_space.cpp /
// space_to_depth.cpp: `INT_ARG(1) == 1`), every other row is channels-last
// only (space_to_batch.cpp / batch_to_space.cpp read [bS, H, W, C]). The row's
// declared defaults are harness construction values, never substituted for an
// argument the invocation does not bind: a missing argument declines.
struct BlockRearrangeContract {
  std::string reason;
  LongType blockSize = 0;
  // NHWC (true) or NCHW (false).
  bool channelsLast = true;
  // True when the layout came from the row's own layout argument rather than
  // the row's fixed channels-last convention.
  bool layoutFromArgument = false;
  bool supported() const { return reason.empty(); }
};

// Decodes slotRow(slot) against slot.iArgs: block size at the row's own
// iArgDefaults ordinal 0, layout at the row's own "isNHWC" iArg when the row
// declares one. Eager and DSP calls share this one decode.
BlockRearrangeContract describeBlockRearrangeContract(const SlotDescriptor& slot);

// ---------------------------------------------------------------------------
// reverse_sequence
// ---------------------------------------------------------------------------

// reverseSequence.cpp's own decode: seqDim = iArg 0 (required), batchDim =
// iArg 1 (default 0), each within [-rank, rank) of a rank > 1 input, wrapped by
// the input rank, and distinct. The rank is slot.inputs[0].shape.size().
// `reason` carries the native rejection.
struct SequenceReverseContract {
  std::string reason;
  int seqDim = 0;
  int batchDim = 0;
  bool supported() const { return reason.empty(); }
};

SequenceReverseContract describeSequenceReverseContract(const SlotDescriptor& slot);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_MOVEMENTCONTRACTS_H
