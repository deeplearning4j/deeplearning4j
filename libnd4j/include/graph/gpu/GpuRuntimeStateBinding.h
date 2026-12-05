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

//
// The one GPU binding of a central RUNTIME_STATE operand (ADR-0126,
// RowDispatch.h section 2b), shared by every CUDA graph lane that launches a
// stateful draw (NVRTC, PTX, Triton). No lane resolves a random stream source,
// derives a node, or sequences a generator lease on its own.
//
// The binding is resolved at compile time from the dispatch's central fields
// only (RowDispatch::runtimeState, randomStateSource, randomSeedArgument,
// randomSeedValue, randomStreamSource, randomDrawCount). The words each source
// produces at launch equal kernelspec::runtimeStateGenerator's
// (RowDispatchRuntimeState.cpp):
//   LIVE     the plan-bound generator's device copy, as it stands;
//   RESET    the plan-bound generator after kernelspec::applyRandomSeedArgument
//            (seed), which persists exactly as native's per-execution reset;
//   DERIVED  a binding-owned RandomGenerator(root, node), never persisted; when
//            nodeLive its node is the plan-bound generator's current device
//            node, re-derived on the device every launch.
// After the launches that read it, the plan-bound generator advances by
// advanceSteps (kernelspec::runtimeStateAdvanceSteps; zero only releases the
// lease, since rewindH(0) is not an identity).
//
// Every per-launch step is stream work on the launch stream: the registry
// lease (graph/RandomGeneratorDeviceState.h), the device node derivation and
// the advance. An active capture therefore records all of them and every
// replay draws fresh state; nothing is staged from the host at replay and
// nothing synchronizes. Host-only declarations: callable from C++ host TUs.
//

#ifndef LIBND4J_GPU_RUNTIME_STATE_BINDING_H
#define LIBND4J_GPU_RUNTIME_STATE_BINDING_H

#include <graph/RandomGenerator.h>
#include <graph/RandomGeneratorDeviceState.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/dispatch/KernelLaneCoverage.h>

#include <cstdint>
#include <string>

namespace sd {
namespace graph {

// A dispatch's resolved RUNTIME_STATE binding. Plain data: `derived` is owned
// by whoever called gpuPrepareRuntimeStateBinding and is freed only by
// gpuReleaseRuntimeStateBinding (device copies a captured graph bakes stay
// with the registry until that graph is destroyed).
struct GpuRuntimeValueStorage;
struct GpuRuntimeStateBinding {
  using Source = kernelspec::RowDispatch::RandomStateSource;
  Source source = Source::NONE;
  int64_t seed = 0;         // RESET: the seed argument applied before every launch
  LongType root = 0;        // DERIVED: the local stream's root seed
  LongType node = 0;        // DERIVED: the seeded node (unused when nodeLive)
  bool nodeLive = false;    // DERIVED: node taken from the plan-bound generator
  // Steps the plan-bound generator advances after the launches that read the
  // state. Resolved to kernelspec::runtimeStateAdvanceSteps; a lane that splits
  // one dispatch over several launches sets it to zero on all but the last.
  uint64_t advanceSteps = 0;
  RandomGenerator* derived = nullptr;  // DERIVED only, after prepare
  int generatorIndex = -1;
  kernelspec::RowDispatch descriptor;  // immutable schema, never a Context/slot/IArgs pointer
  GpuRuntimeValueStorage* values = nullptr;  // scalar storage, one compiled owner
};

// ADR-0194 R1: GPU device storage for a fused range's unified SHAPE_TABLE
// (DispatchKernel::RuntimeStateSource::rangeShapeTable()). Prepared once at
// compile time from the range's members + DispatchKernel, refreshed on every
// launch/replay from each member's live invocation IArgs via stream-ordered
// by-value driver writes (never synchronizes, never captures a host pointer),
// and retired with its owning compiled module via CapturedModuleRegistry.
struct GpuRangeShapeTableBinding {
  std::vector<kernelspec::RowDispatch> members;
  kernelspec::DispatchKernel kernel;
  std::vector<int> memberSlots;
  GpuRuntimeValueStorage* storage = nullptr;
};

// The semantic protocol is artifact-neutral: randomBindingWords(dispatch)
// resolves generator words for CUDA and Vulkan alike. Runtime STEP_SEED and
// GENERATED_OFFSET bytes come from the central runtimeStateBytes(dispatch,
// index, generator, liveIArgs) contract; neither is a generator substitute.
// Only the device lease/prepare implementation below is CUDA-specific.

#ifdef SD_CUDA

// Artifact-local production receipts. No registry or per-op backend callback:
// the immutable descriptors are those the central dispatcher actually emitted.
// Completion is event-queried, never inferred from source/admission/capture.
struct GpuArtifactEvidence {
  std::string engine, artifact;
  std::vector<kernelspec::RowDispatch> members;
  void* completion = nullptr;
  bool submitted = false, executed = false, reused = false;
};
void gpuArtifactCompiled(GpuArtifactEvidence& evidence, const char* engine,
                          const std::vector<kernelspec::RowDispatch>& members);
void gpuArtifactCacheReused(GpuArtifactEvidence& evidence);
void gpuArtifactLaunched(GpuArtifactEvidence& evidence, void* stream);
void gpuArtifactPoll(GpuArtifactEvidence& evidence);
void gpuArtifactRelease(GpuArtifactEvidence& evidence, void* capturedModule = nullptr);
void gpuArtifactRelease(GpuArtifactEvidence& evidence, const std::vector<void*>& capturedModules);

// Resolves `dispatch`'s RUNTIME_STATE binding into `out` (reset first). A
// dispatch with no runtime state operand and no random stream yields
// Source::NONE. Any field combination the central dispatcher never produces
// fails closed. Retains immutable descriptor metadata only. A prepared binding must be released before
// resolving it again. Empty, or why the binding is invalid.
std::string gpuResolveRuntimeStateBinding(const kernelspec::RowDispatch& dispatch, GpuRuntimeStateBinding& out);

// DERIVED: creates the binding's own generator and its device copy on
// `deviceId`. Compile/prepare time only, outside any capture (a capture never
// allocates). No-op for the other sources and when already prepared. Empty, or
// why preparation failed. Scalar operands receive separate stable device storage;
// they never construct, lease or advance a generator.
std::string gpuPrepareRuntimeStateBinding(GpuRuntimeStateBinding& binding, int deviceId);

// Retires scalar storage after all captured module handles drain, and releases
// the DERIVED generator through its existing capture-aware registry. Idempotent.
void gpuReleaseRuntimeStateBinding(GpuRuntimeStateBinding& binding, void* capturedModule = nullptr);
// Resolve CURRENT invocation IArgs on every call, independently of pointer
// generations. Uploads are stream-ordered by-value driver writes (no borrowed
// host source), never captured host snapshots. nullptr generator is valid for
// scalar-only descriptors; generator operands continue through the lease API.
std::string gpuRefreshRuntimeStateValues(GpuRuntimeStateBinding& binding,
                                         const std::vector<LongType>& liveIArgs, void* stream);
// The same with the CURRENT plan slot's tArgs (SlotArgs::runtimeTArgs): the only
// form that stages a BOUND_WORDS operand (ADR-0194); the form above throws for one.
std::string gpuRefreshRuntimeStateValues(GpuRuntimeStateBinding& binding, const std::vector<LongType>& liveIArgs,
                                         const std::vector<double>& liveTArgs, void* stream);
void* gpuRuntimeStateDevice(const GpuRuntimeStateBinding& binding, size_t stateIndex, void* generatorDevice);
std::string gpuRuntimeStateValuesUsed(const GpuRuntimeStateBinding& binding, void* stream);

// Unified range SHAPE_TABLE lifecycle (ADR-0194 R1), mirroring the scalar
// RUNTIME_STATE channel above for NVRTC, PTX, and Triton GPU.
std::string gpuPrepareRangeShapeTable(GpuRangeShapeTableBinding& binding,
                                      const std::vector<kernelspec::RowDispatch>& members,
                                      const kernelspec::DispatchKernel& kernel,
                                      const std::vector<int>& memberSlots, int deviceId);
void gpuReleaseRangeShapeTable(GpuRangeShapeTableBinding& binding, void* capturedModule = nullptr);
std::string gpuRefreshRangeShapeTable(GpuRangeShapeTableBinding& binding,
                                      const std::vector<std::vector<LongType>>& liveIArgs, void* stream);
void* gpuRangeShapeTableDevice(const GpuRangeShapeTableBinding& binding);
std::string gpuRangeShapeTableUsed(const GpuRangeShapeTableBinding& binding, void* stream);

// The per-launch lease/advance sequence of one stateful dispatch:
//   GpuRuntimeStateLaunch state;
//   reason = state.acquire(binding, plan slot's runtimeRandomGenerator, stream);
//   ...launch every kernel reading state.device() on `stream`...
//   reason = state.complete();
// A sequence that never reaches complete() (a failed launch) releases its
// leases in the destructor without advancing.
class GpuRuntimeStateLaunch {
 public:
  GpuRuntimeStateLaunch() = default;
  ~GpuRuntimeStateLaunch();
  GpuRuntimeStateLaunch(const GpuRuntimeStateLaunch&) = delete;
  GpuRuntimeStateLaunch& operator=(const GpuRuntimeStateLaunch&) = delete;

  // Leases the state `binding` names on `stream` (a cudaStream_t as void*):
  // `live` is the plan-bound generator of the dispatch's slot. RESET applies the
  // seed first; DERIVED with nodeLive derives the node on the device. Once per
  // object. Empty, or why the state could not be leased.
  std::string acquire(const GpuRuntimeStateBinding& binding, RandomGenerator* live, void* stream);

  // The device generator the kernel's UINT32[4] RUNTIME_STATE argument reads
  // (root lo/hi, node lo/hi, dense); null before a successful acquire.
  void* device() const { return device_; }

  // After every launch reading device(): advances the plan-bound generator by
  // the binding's advanceSteps (zero: release only) and releases the derived
  // lease, on the acquire stream. Empty, or why the advance failed.
  std::string complete();

 private:
  void releaseUncompleted();

  RandomGenerator* live_ = nullptr;
  RandomStateLease liveLease_;
  RandomGenerator* derived_ = nullptr;
  RandomStateLease derivedLease_;
  void* stream_ = nullptr;
  void* device_ = nullptr;
  uint64_t advanceSteps_ = 0;
  bool acquired_ = false;
  const GpuRuntimeStateBinding* binding_ = nullptr;
};

#endif  // SD_CUDA

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GPU_RUNTIME_STATE_BINDING_H
