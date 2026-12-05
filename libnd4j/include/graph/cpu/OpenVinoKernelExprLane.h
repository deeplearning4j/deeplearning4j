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

#ifndef LIBND4J_OPENVINO_KERNEL_EXPR_LANE_H
#define LIBND4J_OPENVINO_KERNEL_EXPR_LANE_H

#include <config.h>

#if HAVE_OPENVINO

#include <array/DataType.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/LayoutContract.h>
#include <graph/kernelspec/NormContract.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/RowDispatch.h>

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {

std::vector<kernelspec::DeviceApi> openVinoAvailableApis();
// The central dispatcher's answer for `dispatch` over this lane's tables
// (kernelspec::admitDispatch): empty when the slot is an island of this lane,
// otherwise the verdict that says why not. Operand storage (the table's
// holds* declarations) is its first check and every stage's own types bind
// inside it (ADR-0141), so a compute type the plugin does not run is a
// rejection like any other: the slot is not an island of this lane, and its
// segment's native range runs it.
kernelspec::RouteVerdict openVinoDispatchRejection(const kernelspec::RowDispatch& dispatch);
// The operand ordinals of `dispatch` the lane reads as guard-normalized INT32
// controls (LaneTableTraits::guardNormalizedInt32Controls): matrix_band_part's
// tensor bounds. The backend binds each as an INT32 scalar island input that
// runIsland feeds from the array's host value (negative -> -1, otherwise the
// value), after the plan has checked the row's runtime guards. Ascending,
// distinct; empty for a row with none.
std::vector<int> openVinoGuardNormalizedControls(const kernelspec::RowDispatch& dispatch);
// Whether output `output` of an admitted MATMUL `dispatch` is held only as
// its wide value (the lane table's holdsRoundedOutput): emitted in that wide
// type, it must end its island, and runIsland rounds it into storage. Always
// false for a non-MATMUL dispatch: a MAP body's one narrow to its declared
// output storage (MapTemplates.h) already is that single rounding, so the
// lane's graph node is never left wide for anything else to round later.
bool openVinoOutputIsRounded(const kernelspec::RowDispatch& dispatch, size_t output);
// One slot as emitOpenVinoDispatch emitted it, for sweepOpenVinoIsland: its
// plan slot, its op name, the values it reads and the outputs the island keeps
// (ov::Output<ov::Node> values held as shared_ptr<void>), and whether a vendor
// fusion rule restated it as the library's op.
struct OpenVinoSlotEmission {
  int slot = -1;
  std::string name;
  std::vector<std::shared_ptr<void>> boundary;
  std::vector<std::shared_ptr<void>> outputs;
  bool vendorFused = false;
};

// Emits an admitted central dispatch over `inputs` (ov::Output<ov::Node>
// values held as shared_ptr<void>): one value per slot output. Every family,
// elementwise MAP bodies, index reads and attention included, is the one
// central program the lane's tables translate, followed by the lane's vendor
// fusion rules (applyOpenVinoFusionRules). Throws when the build cannot emit
// it: the backend admits a slot only when it can (an index read over a dynamic
// operand, whose positions are built from the framework shapes at build, is
// never admitted). `emission` receives what sweepOpenVinoIsland reads of the
// slot (its `slot` is the caller's).
std::vector<std::shared_ptr<void>> emitOpenVinoDispatch(const kernelspec::RowDispatch& dispatch,
                                                        const std::vector<std::shared_ptr<void>>& inputs,
                                                        OpenVinoSlotEmission& emission);

// Places an island's Snippets register-pressure cuts and fusion groups once,
// after every Result exists (ADR-0141 "The register sweep runs once per
// island"): per slot in island order, the cut sweep on the slot's own graph,
// then its fusion group, checked against the Subgraphs the patched tokenizer
// builds over the island. `roots` are the model's get_ordered_ops roots, its
// Results then its Parameters (ov::Output<ov::Node> values of those nodes held
// as shared_ptr<void>). Returns plan slot -> register-pressure cuts for every
// slot it cut.
std::unordered_map<int, int> sweepOpenVinoIsland(const std::vector<OpenVinoSlotEmission>& slots,
                                                 const std::vector<std::shared_ptr<void>>& roots);

// Re-types one island value (an ov::Output<ov::Node> held as shared_ptr<void>) to the element
// type OpenVINO stores `target` in, over the same bytes (ADR-0141 "A storage-view operand"): the
// one primitive an island applies wherever a value held at one type is read, or written, at
// another -- a plain operand meeting a storage view (the same-width signed integer of its
// storage) or the reverse. Returns
//  - `value` itself when it already has that element type;
//  - otherwise a new value holding exactly the bits `value` holds: the lane's StorageBitcastOp for
//    every float or integer pair of equal storage width (HALF / BFLOAT16 / FLOAT32 / DOUBLE and the
//    integers of their width, a UINT32 target reached through its i32 bits as the lane's own
//    bitcast does), a Constant's own bytes as a Constant of `target`'s element type (the plugin
//    folds no f16 / bf16 input), and BOOL into an 8-bit integer as a Convert, which is exact
//    because BOOL storage holds only 0 or 1 (ElementTypeTable.h);
//  - an empty pointer with `reason` set when the pair has no bit-exact primitive: a type
//    OpenVINO holds no element for, unequal storage widths (asserted here, never assumed: the
//    equal width a view guarantees is kernelspec::operandBindsLive), an 8-bit integer into BOOL
//    (Convert and NotEqual both map every nonzero byte to 1, and a StorageBitcastOp would leave
//    a declared boolean output the plugin's boolean -> u8 precision pass cannot re-type), or a
//    16-bit integer produced by a Select.
// No numeric conversion ever stands in for the retype.
std::shared_ptr<void> openVinoStorageRetype(const std::shared_ptr<void>& value, DataType target,
                                            std::string& reason);

// The ov::Extensions (each held as shared_ptr<void>) that register, on an
// ov::Core, every custom op this lane can place in a model: the dl4j_expr
// dtype-carrier primitives (StorageBitcast, StorageSelect, StorageTruth).
// Registered before any compile, so a model cache entry holding any of them
// deserializes. The CPU plugin rebuilds an imported model through the IR
// reader, which knows OpenVINO's own opsets and the extensions registered on
// the core and nothing else, and OpenVINO's load_model_from_cache answers a
// failed import by deleting the entry and compiling again: a model holding an
// unregistered op misses the cache and rewrites its entry on every compile.
std::vector<std::shared_ptr<void>> openVinoLaneOpExtensions();

}  // namespace graph
}  // namespace sd

#endif  // HAVE_OPENVINO

#endif  // LIBND4J_OPENVINO_KERNEL_EXPR_LANE_H
