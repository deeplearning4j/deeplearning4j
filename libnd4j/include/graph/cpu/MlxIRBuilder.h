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
#ifndef LIBND4J_MLX_IR_BUILDER_H
#define LIBND4J_MLX_IR_BUILDER_H
#include <config.h>
#if HAVE_MLX
#include <array/NDArray.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/SegmentAnalysisTypes.h>
#include <graph/dispatch/RuntimeStateStaging.h>
#include <graph/kernelspec/RowDispatch.h>
namespace sd { namespace kernelspec { struct DeviceProfile; } }
// Keep the MLX C++20 SDK out of framework headers compiled as C++17.
namespace mlx { namespace core { struct Stream; } }
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
namespace sd {
namespace graph {
// Builds a lazy MLX graph from KernelSpec programs and decoded shared contracts.
// Op names are diagnostic metadata, never an emission or admission key.
class MlxIRBuilder {
 public:
  MlxIRBuilder() = default;
  ~MlxIRBuilder() = default;
  static SegmentAnalysis analyzeSegment(NativeSlot* slots, int startSlot, int endSlot, int totalSlots,
                                        NDArray** externalInputs, int numExternalInputs,
                                        NDArray** outputSlots, int totalOutputSlots,
                                        const mlx::core::Stream& stream, const kernelspec::DeviceProfile& device);
  struct MlxGraph {
    std::unordered_map<int, std::shared_ptr<void>> outputArrays;
    // The inputs a slot wrote in place (kernelspec::LaneInputWrite: dot_product_attention_v2's KV caches), by plan source:
    // the whole updated tensor, at the array's own dtype and shape. Only a source no slot of the range produces is here
    // (an external input, or an output of an earlier range); one a slot of the range produces is that output's value in
    // outputArrays. executeSegment publishes each into its array after the outputs (the in-place write native performs on
    // that buffer); a later slot of the segment that reads the source reads this value.
    std::unordered_map<int, std::shared_ptr<void>> writtenInputs;
    std::unordered_map<int, std::string> suppliedSlots;
    // The plan generators this build draws from, each staged as one copy in
    // segment order through the shared kernelspec::RuntimeStateStaging
    // policy (RuntimeStateStaging.h): a generated draw binds the central
    // runtimeStateBytes of the copy and advances it (advanceRuntimeState); a
    // native-supplied draw advances the same copy when MLX evaluates it.
    // executeSegment calls staging.commit() to publish every copy to its
    // live generator only after a successful copyback. Node-based, so a
    // copy's address survives moving the graph.
    kernelspec::RuntimeStateStaging staging;
    // Staged generators a native-supplied draw advances at evaluation: their
    // state is not known at build time, so no later generated draw reads them.
    std::unordered_set<RandomGenerator*> evaluationDrawn;
    bool valid = false;
  };
  // Bridge arrays kept across executions of one compiled segment. An MLX
  // array copies its source buffer when constructed, so without this every
  // execution copies every plan constant (a model's frozen weights) again.
  // An external source every member of the range reads as SOURCE_CONSTANT
  // cannot change for the plan's life (the OpenVINO lane's inputIsImmutable
  // rule, the TPU replay handle's retained inputs), so its copy is made once
  // and reused while the source is still the same array, buffer, shape and
  // content. Owned by the backend's compiled artifact; used only under that
  // artifact's execution lock.
  struct RetainedInputs {
    struct Entry {
      std::shared_ptr<void> value;
      const NDArray* array = nullptr;
      const void* hostBuffer = nullptr;
      const LongType* shapeInfo = nullptr;
      uint64_t contentGeneration = 0;
      LongType lastWriteTick = 0;
    };
    // Plan source indices (negative: external inputs) eligible for retention.
    std::unordered_set<int> immutableSources;
    std::unordered_map<int, Entry> entries;
  };
  // The external sources of [startSlot, endSlot] that every reader in the
  // range wires as SOURCE_CONSTANT. A slot output (source >= 0) is rewritten
  // every execution, and one reader wiring the source as a variable or a
  // placeholder keeps it out.
  static std::unordered_set<int> immutableExternalSources(NativeSlot* slots, int startSlot, int endSlot);
  // `retained` is null for a trial build (compileSegment); executeSegment
  // passes its compiled artifact's set. `generatedDispatches`, when non-null,
  // receives the central dispatch of every slot this build generated a program
  // for (every slot but a native supply), in slot order: compileSegment's trial
  // build alone passes it, for the members whose COMPILED / EXECUTED evidence
  // the compiled segment publishes (EmissionEvidence.h). executeSegment's
  // per-run build collects nothing.
  MlxGraph buildGraph(NativeSlot* slots, int startSlot, int endSlot, int totalSlots,
                      NDArray** externalInputs, int numExternalInputs,
                      NDArray** outputSlots, int totalOutputSlots, const mlx::core::Stream& stream,
                      const kernelspec::DeviceProfile& device, RetainedInputs* retained = nullptr,
                      std::vector<kernelspec::RowDispatch>* generatedDispatches = nullptr);
  static std::unordered_set<int> computeExternallyVisibleOutputs(
      NativeSlot* slots, int startSlot, int endSlot, int totalSlots,
      NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots, int totalOutputSlots);
  static std::shared_ptr<void> ndArrayToMlxArray(NDArray* arr, const mlx::core::Stream& stream);
  static void mlxArrayToNDArray(const std::shared_ptr<void>& mlxArr, NDArray* output,
                               const mlx::core::Stream& stream);
  static bool matchesOutputContract(const std::shared_ptr<void>& mlxArr, NDArray* output,
                                    std::string* reason);
};
}  // namespace graph
}  // namespace sd
#endif
#endif
