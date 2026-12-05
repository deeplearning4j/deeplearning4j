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

#ifndef LIBND4J_ONEDNN_BOUNDARY_UNITS_H
#define LIBND4J_ONEDNN_BOUNDARY_UNITS_H

#include <config.h>

#if HAVE_ONEDNN

#include <oneapi/dnnl/dnnl_graph.hpp>

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace sd {
namespace graph {

// The units a oneDNN Graph lane emission hands the backend beside its dg::op list: the one partition-boundary
// mechanism of the lane (tensor views and host passes). OneDnnGraphKernelExprLane.cpp fills them while it emits a
// slot; OneDnnGraphBackend.cpp binds the views, schedules the passes with the partitions and runs them.

// A second logical tensor over another tensor's storage: a u8 [..., w] byte view of a w-byte tensor, or an f32 view
// of a u8 [..., 4] tensor. `sourceId` names a slot tensor (an external input or a slot output) or a lane
// intermediate; the backend binds the view to that tensor's buffer, never to storage of its own.
//   * A view an op READS is a graph input with no producer, so the partition reading it starts at a boundary; it runs
//     after the unit that produces the source.
//   * A view an op WRITES writes the source's bytes; every reader of the source runs after that op. The source itself
//     is written by no op, so the write through the view is the only producer of its value.
// The view's dims and strides describe the source's storage in the view's type.
struct OneDnnTensorView {
  dnnl::graph::logical_tensor view;
  size_t sourceId = 0;
};

// What a host pass sees when it runs: one host pointer and one compiled logical tensor (dims and strides, which the
// pass must honour) per id it named, in the order it named them.
struct OneDnnHostPassIo {
  std::vector<void*> reads;
  std::vector<void*> writes;
  std::vector<dnnl::graph::logical_tensor> readTensors;
  std::vector<dnnl::graph::logical_tensor> writeTensors;
};

// A native step scheduled between partitions like a partition, run on EVERY execution of the compiled segment (plan
// replays included: a CPU plan re-enters OneDnnGraphBackend::executeSegment on every call), never at compile time.
// `reads` and `writes` are tensor ids (slot tensors, lane intermediates or views); an id may be in both (an in-place
// fix-up). Every lane value the pass reads or writes is read by graph ops only through views (oneDnnMaterialized,
// oneDnnPassResult), so a value an op produces is that partition's output and is written before the pass runs;
// emitOneDnnDispatch keeps such values out of every fusion rule and refuses an emission in which an op reads one
// directly (oneDnnCheckBoundaryUnits). `results` are the views the lane hands every later reader of a written tensor
// (oneDnnPassResult): the pass produces them, so each reader runs after the pass. The backend waits on its stream
// before a pass runs.
struct OneDnnHostPass {
  std::vector<size_t> reads;
  std::vector<size_t> writes;
  std::vector<size_t> results;
  std::function<void(const OneDnnHostPassIo&)> run;
  std::string label;
};

struct OneDnnBoundaryUnits {
  std::vector<OneDnnTensorView> views;
  std::vector<OneDnnHostPass> passes;
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_ONEDNN

#endif  // LIBND4J_ONEDNN_BOUNDARY_UNITS_H
