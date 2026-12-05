# 0137 - Lowering Plan Compiler and Emitter Interfaces

**Status:** Proposed — plan for review, no implementation (2026-10-11)

**Date:** 2026-10-11

## Reading note on tree state

At the time of writing, `git status --short` reports roughly 1,606 modified files, essentially
the entire `libnd4j/include/graph/` tree, under concurrent edit by two other agents fixing the
Phase 0 defect catalog in ADR-0135. Every citation in this document was read directly from the
live tree on 2026-10-11 by this agent or by parallel read-only research agents dispatched by it,
and cross-checked where possible. Several file:line citations in ADR-0135 itself have already
drifted relative to the current tree; Section 8 lists every drift found. Treat every citation
below the same way: a snapshot, not a promise — re-grep the function name before acting on a line
number. No code was changed to produce this document. No builds or tests were run (none were
needed or permitted for a design-only pass).

ADR-0136 ("Triton Lane Preservation and Performance Contract") does not exist in the tree as of
this writing. Where this document makes claims about Triton, they are grounded in direct reads
of the current Triton source (cited inline) and are descriptive, not prescriptive — per the
explicit instruction behind this work, Triton's existing binding/view/replay mechanism is
"mostly working" and is the *reference implementation* other backends converge toward, not
something this ADR proposes rewriting.

## Context

ADR-0135 proposed a staged lowering pipeline (S0 frontend snapshot → S1 middle-end semantics →
S2 target scheduling → S3 per-IR-family emission → S4 codegen → link/load → R1 bind → R2
capture/replay) to stop five to seven backends from independently re-deriving the same op
semantics. It is correct in direction but mostly prose: no concrete C++ types, no verified
integration points, no per-backend keep/delete list, no test plan, no incremental path. This ADR
supplies all of that, grounded in direct reads of the current code rather than in ADR-0135's own
(partially drifted) citations.

The motivating complaint is concrete and verified: Vulkan's op lowering is **301 catalog entries**
(247 descriptor-hash + 54 legacy family/opNum, `VulkanKernelEmitterCatalog.cpp`) funneling into
**~90 unary + ~45 binary + ~10-15 reduction** hand-written MLIR-emission switch arms spread across
`VulkanOpLowerings.cpp` (`unaryCallbackFor` at `:3904`, `binaryCallbackFor` at `:5162`,
`reductionCallbacksFor` at `:6096-6103`) — on the order of 2,500 lines that largely duplicate math
already expressed once in `sd::ops::helpers` and, for a handful of ops, a second time in
`kernelspec::ExprGraph` (`KernelExpr.h`). Triton has the same shape of duplication
(`TritonIRBuilder_module.cpp`'s three `KernelSectionType` emitter switches). CPU-MLIR, OpenVINO,
and TPU/StableHLO have smaller versions of the same problem. **TPU is the one backend that already
does what this ADR proposes generalizing**: `StableHloGraphLowering.cpp:197-234` interprets
`kernelspec::ExprGraph` directly instead of re-deriving math — it is the existing reference
implementation for the EXPR/REDUCE half of the shared IR this ADR formalizes, in the same way
Triton's arg-table refresh is the reference implementation for R1/R2 binding.

This ADR's organizing discovery is that **most of the "new" vocabulary ADR-0135 proposes already
exists in the tree**, just scattered and backend-local:

- `kernelspec::ExprGraph`/`ExprNode`/`ExprOp` (`KernelExpr.h`) is already exactly the scalar-expression
  AST the shared IR's `EXPR` op-kind needs.
- `kernelspec::ReductionTripleSpec` (`KernelSpec.h:84-89`) is already exactly the `{init, combine,
  finalize}` triple the shared IR's `REDUCE` op-kind needs — and Vulkan's own
  `reductionCallbacksFor` independently reinvented the identical triple shape.
- `graph::ViewRecipe`/`ViewRecipeChain` (`graph/gpu/ViewRecipe.h`, despite living under `gpu/`) is
  already backend-neutral: its only real consumer is the generic native-ordered-range replay path,
  not Triton specifically.
- `SegmentExecOutcome` (`PENDING`/`DIRECT_COMPILED`/`GRAPH_REPLAY`/`COMPILE_FAILED`/`OOM_DEFERRED`/
  `ZERO_KERNEL_SBS`/`NOT_FUSIBLE`) together with `SegmentPhase`'s sealed sub-kinds
  (`DspSegmentLifecycle.h`) is already almost exactly the `ReplayClass` taxonomy ADR-0135 proposes
  naming `DIRECT`/`ARG_REFRESH`/`BYTE_COPY`/`REBUILD`/`BACKEND_HANDLE`.
- `IslandCapturePolicy::partition()` (`IslandCapturePolicy.h:226-228`) is already a fully-general,
  backend-neutral gap/island partitioner with three calibrated profiles (CUDA/ROCm/Metal) — and has
  **zero production callers for any backend**, not just HIP as ADR-0135 claims.
- `GraphBackendResolver::lowerSegment`/`aggregatePlanningPolicy` (`GraphBackendResolver.h`) is
  already the single generic admission/lowering cascade every backend goes through.

The job of this ADR is therefore less "invent a compiler" and more "name, consolidate, and extend
the compiler pieces that already exist but have never been assembled into one pipeline."

## Decision

Adopt the eight-part design below. Sections 1-6 are the design; Section 7 is a short list of
decisions left to the user; Section 8 is a set of proposed edits to ADR-0135 itself, kept here
rather than applied to that document directly.

---

### 1. Type design

#### 1.1 S0 — `SegmentSnapshot`

The compiler's frontend input is not new data; it is a named, non-owning view over the exact
parameter list `GraphBackendResolver::lowerSegment` already takes (`GraphBackendResolver.h:145-151`),
plus the capture/gap annotation from `IslandCapturePolicy::IslandRange` (`IslandCapturePolicy.h:52-58`).
Giving it a name turns an 11-argument call into one typed value every pass can read.

```cpp
// libnd4j/include/graph/lowering/SegmentSnapshot.h  (NEW)
namespace sd { namespace graph {

struct SegmentSnapshot {
  const NativeSlot* slots;              // borrowed; owned by the DSP plan, see NativeDynamicShapePlan.h:515
  int start;                             // inclusive step index
  int end;                               // exclusive step index; convert native inclusive end once
  NDArray** externalInputs;              // borrowed
  int numExternalInputs;
  NDArray** outputSlots;                 // borrowed
  int totalOutputSlots;
  LongType shapeKey;                     // from computeSegmentShapeKey(), NativeDynamicShapePlan_segments.cpp:640
  int totalSlots;
  const int* requestedOutputSlotIndices;
  int numRequestedOutputs;
  bool isCapturableRange;                // from IslandCapturePolicy::IslandRange::capture
};

}}  // namespace sd::graph
```

**Range contract:** `SegmentSnapshot` is half-open `[start, end)`. Native
`GraphSegmentDef` endpoints are inclusive, so its adapter supplies `endSlot + 1`
with bounds checked against `totalSlots`; `IslandCapturePolicy::IslandRange` is
already half-open. Convert only at the adapter boundary. Single-slot and final-slot
fixtures must pin this distinction. Output-slot identities still come from wiring,
not these step indexes.

**Ownership:** stack-lifetime only, built fresh by the caller of `lowerSegment` for one compile
attempt, never stored. It never deletes anything it points to.

#### 1.2 LIR — the shared mid-level IR

Op kinds `EXPR`/`REDUCE`/`STRUCTURAL`/`VIEW`/`OPAQUE` map directly onto types that already exist
or are introduced in lock-step here:

| LIR op kind | Payload type | Status |
|---|---|---|
| `EXPR` | `kernelspec::ExprGraph` | **Exists** — `KernelExpr.h:130-160` |
| `REDUCE` | `kernelspec::ReductionTripleSpec` | **Exists** — `KernelSpec.h:84-89` |
| `STRUCTURAL` | `kernelspec::RecipeSpec` | **New** — §1.3 |
| `VIEW` | `graph::ViewRecipe` | **Exists**, needs a header move — `graph/gpu/ViewRecipe.h` |
| `OPAQUE` | none (native-call placeholder) | N/A — always lowers through the existing native/native-ordered-range path |

```cpp
// libnd4j/include/graph/lowering/Lir.h  (NEW)
namespace sd { namespace graph {

enum class LirOpKind : uint8_t { EXPR, REDUCE, STRUCTURAL, VIEW, OPAQUE };

// A dimension is either a literal extent or a symbolic one resolved at bind
// time (S0/R1), mirroring how NativeSlot/BufferPointerSnapshot already
// distinguish static vs. dynamic output size (DspAnalysisUtils.h's
// computeDynamicOutputSizeTaintedSlots, hasDynamicOutputSize()).
struct DimSymbol {
  bool isDynamic;
  LongType literal;     // valid when !isDynamic
  int dynamicSlot;      // valid when isDynamic — which NativeSlot supplies the extent at bind time
};

struct LirValue {
  int id;                        // dense SSA-style id within one LirModule
  DataType dtype;
  int rank;                       // -1 = unknown until bind
  DimSymbol shape[SD_MAX_RANK];
};

struct LirOp {
  LirOpKind kind;
  std::string canonicalOpName;          // resolves to the registered op's own addTraits()
  LongType descriptorHash;              // same identity key as KernelSpec/RecipeSpec (OpDescriptor::getHash())
  std::vector<int> operands;            // LirValue ids
  std::vector<int> results;             // LirValue ids

  // Exactly one of these is non-null, selected by `kind`. All are BORROWED
  // from process- or plan-lifetime owners (see the ownership table, §1.8) —
  // LIR never copies an ExprGraph, RecipeSpec, or ViewRecipe.
  const kernelspec::ExprGraph* exprBody = nullptr;             // EXPR
  const kernelspec::ReductionTripleSpec* reduceBody = nullptr; // REDUCE
  const kernelspec::RecipeSpec* structuralRecipe = nullptr;    // STRUCTURAL
  const ViewRecipe* viewRecipe = nullptr;                      // VIEW

  std::vector<Attribute> attrs;         // scalar/tArg/iArg attributes the recipe/body doesn't carry
};

struct LirModule {
  std::vector<LirValue> values;
  std::vector<LirOp> ops;               // topologically ordered, like ExprGraph::nodes()
  std::vector<int> moduleInputs;        // LirValue ids bound to SegmentSnapshot external inputs
  std::vector<int> moduleOutputs;       // LirValue ids bound to SegmentSnapshot output slots

  std::string dump() const;             // text form, modeled on ExprGraph::toString() (KernelExpr.h:153)
};

}}  // namespace sd::graph
```

**Ownership:** `LirModule` is arena-owned per compile attempt (built by S1, consumed by S2/S3,
discarded whether the attempt succeeds or is rejected). It is never persisted across executions
and never shared across threads. Its `ops[i].exprBody`/`reduceBody` point into the
`KernelSpecRegistry` singleton (process lifetime); `structuralRecipe` points into the new
`RecipeSpecRegistry` singleton (process lifetime, §1.3); `viewRecipe` points into the plan's own
`ViewRecipeChain` (plan lifetime, reset on unfreeze, exactly like today).

Promoting `ViewRecipe.h` out of `graph/gpu/` into `graph/lowering/` (or leaving it beside
`RecipeSpec.h` under `graph/kernelspec/`) is a header move, not a redesign — its only real
consumer today is the generic native-ordered-range replay path (confirmed by direct read: Triton
uses `specialBuffer()`-baked pointers for its own view handling and does not consume
`ViewRecipe`), so the type was already backend-neutral in practice.

#### 1.3 `RecipeSpec`/`RecipeImpl` — the structural-kernel analog of `KernelSpec`

`KernelSpec` deliberately excludes matmul/attention/normalization/data-movement
(`KernelSpec.h:43-46`: "structural categories... stay hand-written recipes and are deliberately
absent"). `RecipeSpec` fills that gap using the same registry shape as `KernelSpecRegistry`
(`KernelSpec.h:112-132`: `map<string,T>` + `aliasToName` + `hashToName`, plus `add()`/`find()`/
`all()`/`size()`), so authoring and lookup feel identical to `KernelSpec` for anyone who already
knows that API.

```cpp
// libnd4j/include/graph/kernelspec/RecipeSpec.h  (NEW — sibling of KernelSpec.h, same directory)
namespace sd { namespace kernelspec {

enum class RecipeFamily : uint8_t { MATMUL, ATTENTION, NORMALIZATION, CONVOLUTION, DATA_MOVEMENT };

struct OperandRole {
  std::string name;        // e.g. "Q", "K", "V", "bias", "mask", "A", "B", "mean", "var"
  int inputIndex;          // which op input fills this role
  bool optional;
};

struct RecipeSpec {
  std::string name;
  std::vector<std::string> aliases;
  LongType descriptorHash = 0;
  RecipeFamily family;
  uint64_t traits = 0;                  // same addTraits()-subset contract as KernelSpec
  uint32_t dtypes = KDT_F32;
  std::vector<OperandRole> operands;

  // Reuses the EXISTING epilogue mechanism (SlotFlags::ltEpilogueType /
  // ltEpilogueBiasSourceIdx, NativeDynamicShapePlan.h:403-411) instead of
  // inventing a second formula. Zero means no epilogue; otherwise resolve the existing
  // expression through its canonical descriptor identity (approved decision 1).
  LongType epilogueDescriptorHash = 0;

  std::vector<std::string> handWrittenOverride;  // same override-beats-emitter precedence as KernelSpec
  std::string notes;

  std::string validate() const;
};

class RecipeSpecRegistry {
 public:
  static RecipeSpecRegistry& getInstance();   // plain magic-static, mirrors KernelSpecRegistry exactly — see §1.5
  bool add(const RecipeSpec& spec, std::string* error = nullptr);
  const RecipeSpec* find(const std::string& nameOrAlias) const;
  const RecipeSpec* find(LongType descriptorHash) const;
  std::vector<const RecipeSpec*> all() const;
  size_t size() const;
 private:
  RecipeSpecRegistry() = default;
  struct Impl;
  Impl& impl() const;
};

}}  // namespace sd::kernelspec
```

Synchronization: `RecipeSpecRegistry` copies `KernelSpecRegistry`'s existing pattern exactly —
plain function-local-static `getInstance()`/`impl()` (`KernelSpec.cpp:111-119`) guarding a
mutex-protected `Impl` (`mutable std::mutex mutex` + 3 maps, every accessor locked,
`KernelSpec.cpp:104-195`). This is deliberate, not an inherited gap. An earlier draft of this
section claimed `KernelSpecRegistry`'s plain statics were unsafe "because of
`-fno-threadsafe-statics`" and that `RecipeSpecRegistry` should use `std::call_once` instead; that
claim does not survive a direct read of the build config. `-fno-threadsafe-statics` is not set
anywhere in this build and is explicitly forbidden (`libnd4j/cmake/CompilerFlags.cmake:27-33` and
`:301-308`: adding it "causes TypeID ODR violations with MLIR... breaking MLIR's
`hasTrait<IsIsolatedFromAbove>()` pointer comparison and causing 100% Triton kernel compilation
failure"). C++11 magic-static init is therefore already race-free here, with or without a
`call_once` wrapper. `OpCategoryTable.h:75-76` and Triton's `getOpTable()`
(`TritonIRBuilder.cpp:327-328`) both wrap a one-shot derived-table build in `call_once` citing this
same now-incorrect premise — harmless, but solving a different problem (caching a read-only
*derived* table) than `KernelSpecRegistry`/`RecipeSpecRegistry` have (a registry whose `add()` can
run at any time, which needs its mutex regardless of the magic-static question). Full inventory
and verdicts in the rewritten §1.5.

#### 1.4 Middle-end pass manager

```cpp
// libnd4j/include/graph/lowering/LirPassManager.h  (NEW)
namespace sd { namespace graph {

class LirPass {
 public:
  virtual ~LirPass() = default;
  virtual const char* name() const = 0;
  virtual bool run(LirModule& module, const TargetInfo& target) = 0;  // true = module changed
};

class LirPassManager {
 public:
  void addPass(LirPass* pass);  // non-owning, registered once at process init, same pattern as KernelSpec registration
  bool runToFixpoint(LirModule& module, const TargetInfo& target, int maxIters = 8);
};

}}  // namespace sd::graph
```

Passes, and what each does with code that already exists rather than new logic:

- **canonicalize** — dead-value elimination on `LirModule::values`/`ops` (new, trivial).
- **decompose** — inline composite `Expr` helpers (`sdExpm1`, `mish`, `softplus`, `hardSigmoid`,
  `KernelExpr.h:219-253`, which already document their own expansions) into primitive `ExprOp`
  nodes when the target can't fuse the composite form. The expansions are not invented here; they
  already exist as named helpers.
- **view-fold** — merge consecutive `VIEW` ops into one `ViewRecipeChain` entry; `ViewRecipeChain`
  already supports chains (`ViewRecipe.h:128-134`, "Multiple view ops can chain together").
- **escape analysis** — classify which `LirValue`s cross a `Unit` boundary (must bind to a real
  output slot) versus which stay SSA-internal and fusable; this is new logic, but it consumes the
  same liveness data `DspBufferColorMap`/`SlotLivenessData` already compute
  (`DspBufferColorMap.h:48-64`), not a second liveness pass.
- **alias-legality** — reject a `STRUCTURAL`/`VIEW` op whose output would alias a slot the
  existing rules already forbid coloring or reusing: `VIEW_OF_SLOT` parents, `FROZEN_CONSTANT`
  slots, and requested outputs (`SlotBufferOwnership.h:39` `BufferOwnership` enum;
  `DspBufferColorMap.h:83-88`'s documented safety rules). This pass is a legality *check* against
  existing invariants, not a new aliasing model.

#### 1.5 `TargetInfo` + build-time `LegalizationTable`, and the registry-synchronization inventory

`ModeContract` (`ModeContract.h:35-55`) already encodes per-execution-mode policy
(`requiresCompilation`/`usesGraphCapture`/`allowsFallback`/`isSlotBySlot`/...), and
`GraphBackendPlanningPolicy` (`GraphBackend.h:107-145`) already encodes per-backend
admission/lifecycle requirements. `TargetInfo` is deliberately smaller: it describes only
IR-family/dtype/recipe-family capability for the legalization table's row key, and composes with
the other two rather than duplicating them.

**Decision 2 (§7): generate `LegalizationTable` at build time, not process init, and treat
registry synchronization as a design question with a correct answer per registry — not a single
blanket fix.** The two parts below ground that in direct reads of how op-codegen, CMake backend
admission, and every lowering-related registry/catalog actually work today.

**Ground truth on `-fno-threadsafe-statics` (corrects this document's own earlier draft).** The
flag is not set anywhere in this build and is explicitly forbidden:
`libnd4j/cmake/CompilerFlags.cmake:27-33` and `:301-308` both carry a "do NOT add
`-fno-threadsafe-statics`" note, with the reason — it gives this build's own `.o` files
BSS-local (`b`) static-local symbols while MLIR's own `.a` files (built without the flag) get
unique-global (`u`) symbols, so the two "coexist... at different addresses, breaking MLIR's
`hasTrait<IsIsolatedFromAbove>()` pointer comparison and causing 100% Triton kernel compilation
failure." C++11 magic-static initialization (the `__cxa_guard_acquire`/`__cxa_guard_release`
futex-based guard GCC/Clang emit for every function-local `static` with a dynamic initializer) is
therefore already thread-safe here, independent of any `call_once` wrapper. The comments claiming
otherwise (`OpCategoryTable.h:75-76`, `TritonIRBuilder.cpp:327-328`, and — per a parallel
research pass — `TritonIRBuilder_internal.h:100`, not independently re-verified by this agent in
this pass) are stale; this matches ADR-0135's own Phase 1 integration facts, which already flags
the same staleness.

**Registry/catalog synchronization inventory (every lowering-related one found, with a verdict):**

| Registry/catalog | Today's primitive | Verdict |
|---|---|---|
| `KernelSpecRegistry` (`KernelSpec.cpp:111-195`) | plain magic-static `getInstance()`/`impl()` + mutex-guarded `Impl` (3 maps, every accessor locked) | **Keep as-is.** Supports runtime `add()`; the mutex guards real mutation, not lazy init. Not a bug — see ground truth above. |
| `RecipeSpecRegistry` (new, §1.3) | same pattern | **Mirror `KernelSpecRegistry` exactly.** No `call_once` — this corrects the current draft's I2 and §1.3. |
| `LegalizationTable` (this section) | (prior draft) process-init lazy singleton | **Move to build-time generated constant data.** Design below. |
| `OpCategoryTable::getOpCategoryTable()` (`OpCategoryTable.h:74-79`) | `std::call_once`-guarded one-shot derived cache | Keep `call_once` for now (harmless, not a correctness bug). Same build-time-data candidacy as `LegalizationTable` once the Phase 2+ generator exists — not Phase 1 scope, since its input (op name → category) isn't per-build-backend-varying the way `LegalizationTable` is. |
| Triton `getOpTable()` (`TritonIRBuilder.cpp:326-333`, building from `buildOpTable()` at `:73`) | same shape as `OpCategoryTable` | Same verdict as `OpCategoryTable`. |
| `OneDnnGraphEmitterCatalog` (`OneDnnGraphEmitterCatalog.cpp:269` region) | same shape | Same verdict. |
| `VulkanKernelEmitterCatalog::buildCatalog()`/`buildLegacyCatalog()`/`catalogIndex()` (`VulkanKernelEmitterCatalog.cpp:480-481,2801-2802,3354-3355`) | lock-free magic-static lambda init, **no** `call_once` anywhere in the file | **Keep as-is.** Already safe (same magic-static guarantee) and already effectively constant data after first touch — the closest existing precedent in the tree to the `LegalizationTable` end state, short of being literal link-time data. |
| `TritonTargetDispatch`'s `compileMtx`/`mlirRegistryMtx`/`mlirTranslationMtx`/`loadModuleMtx` (`:742-743,1134-1135,1319-1320,1554-1555`) + `llvmInitFlag` once_flag (`:1419-1420`) | real mutexes/once_flag over mutable, non-reentrant, process-lifetime LLVM/MLIR global toolchain state | **Keep, unrelated.** These guard every compile call's interaction with shared LLVM/MLIR global state, not a one-time table build. Out of scope for this cleanup. |
| `HexagonRuntimeManager`/`PjrtClientManager`/`VulkanDeviceManager`/`ReplayCacheManager`/`OpTimingTracker`/`DspDiagnostics` `getInstance()` | `call_once` + additional fine-grained mutexes over genuinely mutable runtime state (connections, caches, counters, event buffers) | **Keep, unrelated.** Not lowering tables; each guards live runtime state that changes throughout a process's life, not a derived table computed once from static inputs. |

**Build-time `LegalizationTable` generation, concretely.** "From op-codegen plus per-build backend
metadata" breaks into two independently-verified halves that a new generator crosses:

- **Backend-admission metadata already exists; it is not a new artifact.** CMake backend
  `option()`s (`libnd4j/cmake/Options.cmake:16-20,52`: `SD_CPU`/`SD_CUDA`/`SD_TPU`/`SD_HEXAGON`/
  `SD_VULKAN`/`SD_MLX`) and helper flags (`HELPERS_mlir`/`HELPERS_onednn`/`HELPERS_nnapi`) already
  flow into `libnd4j/cmake/PostBuild.cmake:90-175`, which reads `include/config.h.in`
  (`:1-27`) and writes `HAVE_ONEDNN`/`HAVE_ARMCOMPUTE`/`HAVE_CUDNN`/`HAVE_OPENBLAS`/
  `HAVE_FLATBUFFERS`/`HAVE_TRITON`/`HAVE_MLIR`/`HAVE_MLX`/`HAVE_NNAPI`/`HAVE_CUTLASS`/
  `HAVE_OPENVINO` as real `#define`s into the generated `config.h` — the exact mechanism
  `VulkanKernelEmitterCatalog.h:22`'s `#if defined(HAVE_VULKAN) && HAVE_VULKAN` and every other
  backend file's admission guard already consume. "Per-build backend metadata" for
  `LegalizationTable` purposes is this same set of preprocessor facts, not a new CMake-generated
  manifest — no backend-admission summary file exists today (confirmed: no `configure_file` call
  anywhere outside `PostBuild.cmake`/`SplitHeavyInstantiations.cmake`/`TemplateProcessing.cmake`,
  and none of the latter two touch backend admission), and none needs to be invented.
- **op-codegen cannot be the backend-admission generation site.** `codegen/op-codegen`'s Kotlin
  `Op`/`Mixin` DSL (`Op.kt:51-67,121-186`) has zero category/trait/kernel/backend fields (confirmed
  by grep — zero matches), and `codegen/libnd4j-gen`'s `ParseOpFile`/`ArgDescriptorParserUtils`
  pipeline (writing `op-ir.proto`, `ArgDescriptorParserUtils.java:48`) runs as a standalone,
  manually-invoked Maven step (`generate.sh`) with **no `pom.xml` execution binding it to any
  Maven phase** — and it completes, when run at all, before CMake ever configures the native
  build. It structurally cannot see which backends *this* CMake configuration admitted. Closing
  that gap (authoring `KernelSpec`/`RecipeSpec` data in the op-codegen DSL instead of hand-written
  C++ `KernelSpecBuilder` calls) is ADR-0116 Phase 3's job, not this generator's — "from
  op-codegen" describes where the *op side* of the data will eventually originate once that lands,
  not where the *backend-admission side* originates (that is, and stays, CMake/`config.h` facts).
- **The generator is introduced and executed at build time in Phase 1 (I13).** The approved
  decision permits no process-init stand-in, even for observation. Production consumes immutable
  generated rows from the first increment that exposes `LegalizationTable`; Phase 2 changes its
  admission consumers, not when generation occurs. The generator consumes explicit immutable
  snapshots of the authored contracts and this build's admitted backend facts:

  ```cpp
  // libnd4j/include/graph/lowering/TargetInfo.h  (NEW)
  namespace sd { namespace graph {

  enum class LirIrFamily : uint8_t {
    MLIR_GPU_TTIR, MLIR_SPIRV, MLIR_LLVM, STABLEHLO, C_SOURCE_NVRTC_PTX, VENDOR_GRAPH_API, NATIVE_ONLY
  };

  enum class ReplayClass : uint8_t {           // see §1.7 — this is NOT a new taxonomy, see note there
    DIRECT_COMPILED, GRAPH_REPLAY, BACKEND_REPLAY_HANDLE, NATIVE_GAP
  };

  struct TargetInfo {
    std::string backendName;        // matches GraphBackend::name()
    LirIrFamily irFamily;
    uint32_t dtypeMask;              // KernelDTypeMask-compatible
    bool supportsStridedOperands;    // non-contiguous VIEW operands without materialization
    bool supportsReduction;
    bool supportsRecipeFamily[5];    // indexed by RecipeFamily
    ReplayClass replayClass;
  };

  enum class LegalizeAction : uint8_t { LEGAL, PROMOTE, EXPAND, CUSTOM, GAP, REJECT };

  struct LegalizationEntry {
    LongType descriptorHash;
    const char* backendName;         // static generated string storage at runtime, no row constructors
    LegalizeAction action;
    uint32_t promotedDtypeMask;       // meaningful only for PROMOTE
  };

  // Pure generation over snapshots: no registry singleton lookup or runtime startup work.
  // Snapshot acquisition and artifact I/O belong to the build-generation driver.
  std::vector<LegalizationEntry> generateLegalizationTable(
      const std::vector<KernelSpec>& kernelSpecs, const std::vector<RecipeSpec>& recipeSpecs,
      const std::vector<TargetInfo>& admittedTargets);

  class LegalizationTable {
   public:
    // I13 onward: backed only by immutable LegalizationTable_generated.cpp data.
    // No construction-time registry traversal, target enumeration or Cartesian-product sweep.
    // The build driver supplies the same admitted HAVE_*/SD_* facts as the native artifact;
    // canonical Maven invokes the generation dependency through normal CMake build wiring.
    // This build-generation wiring is an explicit exception to the observe-only phase's
    // otherwise unchanged CMake/runtime admission rules. Phase 2 activates admission consumers.
    static const LegalizationTable& getInstance();
    LegalizeAction actionFor(LongType descriptorHash, const std::string& backendName) const;
  };

  }}  // namespace sd::graph
  ```

  Each `TargetInfo` row is admitted into the list `generateLegalizationTable()` receives by the
  same `#if defined(HAVE_X) && HAVE_X` guard its backend's other files already use — no new
  admission mechanism, no new metadata format.

**Consistency test.** Extend `KernelSpecCatalogConsistencyTest`'s existing issue shape
(`KernelSpecConsistency.h:34-39`, `KernelSpecCatalogIssue{specName, lookupName, kind, detail}`)
with a leg that regenerates expected rows from explicit live contract snapshots **inside the
validation test only**, then compares them with the actual build-generated artifact. I14 must
catch stale/missing rows, alias loss and disagreement with this build's backend facts from its
first delivery. Comparing two calls to the generator is a separate determinism assertion, not
artifact-freshness evidence. All tests belong in `platform-tests`; production startup never runs
this validation traversal.

#### 1.6 Emitter declaration: one DSL, N independent backend translators

`KernelSpec` + `RecipeSpec`/`RecipeImpl` + `TargetInfo` is still the abstraction for emitter
*declarations* (unchanged from ADR-0135 §0.4.1; §1.3 makes `RecipeSpec` concrete, §1.5 ties
`TargetInfo` to `ModeContract`/`GraphBackendPlanningPolicy`). **Decision 3 (§7) changes what
consumes a declaration to produce a kernel.** The single, shared op *definition* is the ADR-0116
kernel-expression DSL — `kernelspec::ExprGraph`/`ExprOp` (`KernelExpr.h`) for `EXPR`, plus
`ReductionTripleSpec`'s `{init, combine, finalize}` triple for `REDUCE`, and `RecipeSpec` (§1.3)
for `STRUCTURAL`. Each backend owns exactly one translator from that shared DSL into its **own**
emitter dialect. There is no shared imperative interpreter class with per-backend hook structs.

This supersedes `KernelExprMlirEmitter.h`'s `emitKernelExpr()` + `MlirEmitPolicy` design
(ADR-0116 Layer 2) as the general model for every lane. `StableHloKernelExprEmitter`
(`graph/tpu/StableHloKernelExprEmitter.{h,cpp}`) is the existing reference pattern instead: a
standalone class with zero op-name/formula knowledge, mapping `ExprOp` nodes to its own target
syntax (`unaryOpcode()`/`binaryOpcode()`/`compareDirection()` free functions, raw StableHLO MLIR
*text*, not `mlir::OpBuilder`), explicitly rejecting any node it cannot map (`ERF` — "StableHLO
has no portable erf primitive"). Every new backend translator copies this shape: its own class,
its own target syntax, its own total-or-reject legality check — never a hook registered on a
shared class.

**Each lane's emitter DSL, concretely, from code:**

| Lane | Emitter DSL | Mechanism |
|---|---|---|
| Triton | TTIR (`tt.*` dialect) | `mlir::OpBuilder`, via Triton's existing category-emitter functions (`TritonIRBuilder.cpp`, `buildOpTable()` admission). **Reference lane — not reshaped.** Sections/arg tables/runtime stay exactly as implemented. |
| Vulkan | linalg + arith MLIR dialect | `mlir::OpBuilder`. Today's hand-written instances of this translator are `unaryCallbackFor`/`binaryCallbackFor`/`reductionCallbacksFor` (`VulkanOpLowerings.cpp:3904,5162,6096-6103`) — Phase 2+ replaces their per-op lambda *bodies* with one generic `ExprGraph` walk, still Vulkan-owned code. |
| CPU-MLIR | arith/math/scf/memref MLIR dialect | `mlir::OpBuilder`, flat `memref<?xf32>` skeleton (`CpuIRBuilder.cpp`, `#if HAVE_MLIR`, dialects included at `:29-42`: `Arith`/`Func`/`MemRef`/`SCF`, optional `Math` via `__has_include`). Dialect-adjacent to Vulkan's but an independently-owned translator. |
| StableHLO | raw StableHLO MLIR text | String/text building, **not** `mlir::OpBuilder` (`StableHloKernelExprEmitter.cpp`). Already implemented — the reference pattern above. |
| NVRTC/PTX | generated CUDA C source text | Per-op C-source templating (`JitGraphBackendCommon.h`/`.cu`). A third, non-MLIR, non-StableHLO-text DSL. |
| MLX | MLX C++ API (lazy `mlx::core::array` graph) | Direct calls into `<mlx/mlx.h>` (`MlxIRBuilder.cpp`) — no MLIR dialect, no text form at all. |
| Metal | none (no kernel-math emitter) | `MetalReplayHandle`/ICB is capture/replay plumbing only (`recordComputeCommand` binds an already-compiled `MTLComputePipelineState`; it does not generate kernel math). Metal-targeted math comes from MLX or hand-written `ops/declarable/platform/mps/*.mm`. Metal is a `Schedule`/`ReplayClass` participant (§1.7), not an eighth emitter-DSL lane. |
| OpenVINO / oneDNN Graph | each backend's own graph-construction API (`ov::Node` graph building; oneDNN Graph op/tensor descriptors) | Unchanged hand-written admission + construction code in Phase 1; not touched by this decision yet. |

**Translation contract, uniform across every translator regardless of target DSL:**

1. **Total-or-reject legality per node, never partial.** A translator walks `ExprGraph::nodes()`
   once; the first node it cannot map rejects the whole graph — `StableHloKernelExprEmitter`'s
   `ERF` rejection is the existing precedent. No per-node best-effort fallback (that would be the
   banned silent-fallback pattern).
2. **Dtype promotion happens once, before translation.** Per `KernelExpr.h:34-37`: "All INPUT
   values are assumed pre-promoted to one common float compute type by the caller." Every
   translator receives already-promoted operands, plus the declared storage dtype separately for
   `STORAGE_ROUND`; no translator re-derives a promotion rule, mirroring the category-emitters'
   existing `promoteToFloat`/`commonFloatType` convention that comment explicitly cites.
3. **Strided/view operands are resolved before an `EXPR`/`REDUCE` LIR op reaches a translator.**
   `ViewRecipe`/`ViewRecipeChain` (§1.2) does that resolution. A translator that needs flat/
   contiguous data (CPU-MLIR's `memref<?xf32>`) gets one by construction; a translator whose
   target natively supports strided access (Triton's TTIR, which already captures
   permute/transpose strides via `computeViewStridesFromOp`) may consume stride metadata directly
   — a target-capability difference (`TargetInfo::supportsStridedOperands`, §1.5), not a DSL
   contract change.
4. **Reductions translate `{init, combine, finalize}` as three separate calls, never fused into
   one.** Every translator implements the same three-entry-point shape `ReductionTripleSpec`
   already defines (`KernelSpec.h:84-89`); Vulkan's `reductionCallbacksFor` is today's
   hand-written instance of exactly this shape and the reference to generalize.
5. **Empty-input rules: UNVERIFIED as an `ExprGraph`-level convention.** A direct search of
   `libnd4j/include/graph/kernelspec` for `EMPTY_SKIP`/`isEmpty()`/`OP_TRAIT_ALLOW_EMPTY` found no
   matches — no empty-input trait or node kind exists at this layer today. Each translator
   inherits whatever empty-input contract its backend's admission check already enforces upstream
   (e.g. Hexagon's `resolveKernelBuffers` fails hard on any unresolved buffer, `.cpp:97-142`;
   Vulkan's fail-closed whole-segment rejection, `vulkan/NativeDynamicShapePlan.cpp:889-895,
   1132-1155`). This document does not invent a new empty-input rule at the `ExprGraph` level; a
   future increment that needs one must add it to `KernelExpr.h`'s semantics contract explicitly
   — a scoped, reviewed header change — not assume translators agree on an implicit convention.

**Parity proof is per lane, because the target DSL is per lane:**

- Triton: byte-identical TTIR text (§5's existing "Byte-identical Triton output check" gate,
  unchanged).
- Vulkan / CPU-MLIR: byte-identical serialized MLIR module text (both target `mlir::OpBuilder`,
  so the same comparison technique as Triton applies).
- StableHLO: byte-identical HLO text (I11's existing exit criterion, unchanged).
- NVRTC/PTX: byte-identical generated C source text.
- MLX: **no text form exists to diff** — `MlxIRBuilder.cpp` builds live `mx::array` graph objects,
  not a serializable IR (confirmed by direct read). Parity is proven by numerical differential
  testing against the hand-written path instead (§5's existing `Compare{EXACT_LONG, EXACT_FLOAT,
  TOLERANCE}` pattern), never a text diff. Flagged explicitly so no future increment assumes MLX
  has a text-diff gate it cannot structurally have.
- In every case, a hand-written per-op case is deleted only after *that lane's* parity gate passes
  for *that specific op* — never a bulk deletion once "most" ops pass, per AGENTS.md read together
  with ADR-0113's actual two bullets (§8 edit 9, already correct in this document).

#### 1.7 `Schedule`/`Unit` grouping and replay classes

A `Unit` is the thing that actually gets compiled and replayed. It is a 1:1 rename of today's
`GraphSegment`, not a new concept:

```cpp
// libnd4j/include/graph/lowering/Schedule.h  (NEW)
namespace sd { namespace graph {

struct Unit {
  int startSlot, endSlot;         // matches GraphSegment::def.startSlot/endSlot
  bool isCapturable;               // from IslandCapturePolicy::IslandRange::capture
  ReplayClass replayClass;
  DriftRecovery driftRecovery;     // ADR-0139 §4; NONE unless replayClass == GRAPH_REPLAY
  std::string compiledByBackend;   // matches GraphSegmentExec::compiledByBackend
};

struct Schedule {
  std::vector<Unit> units;         // covers [0, totalSlots) with no gaps/overlaps,
                                    // exactly like IslandCapturePolicy::partition()'s contract
};

}}  // namespace sd::graph
```

**Important framing note, not a new design:** `ReplayClass`'s four values are a renaming of the
taxonomy that already exists as `SegmentExecOutcome`
(`PENDING`/`DIRECT_COMPILED`/`GRAPH_REPLAY`/`COMPILE_FAILED`/`OOM_DEFERRED`/`ZERO_KERNEL_SBS`/
`NOT_FUSIBLE`) and the sealed sub-kinds in `DspSegmentLifecycle.h`
(`markDirectGraphBackendCompiled`, `markCaptured`, `markBackendReplayHandleSealed`,
`markFunctionalReplaySealed`, `markZeroKernel`, `markNotFusible`, `markEmulatedSealed`). The
mapping:

| `ReplayClass` | Existing mechanism | Reference backend |
|---|---|---|
| `DIRECT_COMPILED` | `markDirectGraphBackendCompiled` — rebind + dispatch each call, no capture | MLIR-CPU, MLX, NNAPI, OpenVINO (confirmed: MLX's `executeSegment` rebuilds from live `externalInputs` every call, `MlxGraphBackend.cpp:277-279`) |
| `GRAPH_REPLAY` | `markCaptured` — one capture, many replays | Triton, Vulkan, CUDA Graphs, NVRTC/PTX |
| `BACKEND_REPLAY_HANDLE` | `markBackendReplayHandleSealed` | TPU (`TpuReplayHandle.cpp`), Hexagon |
| `NATIVE_GAP` | not a `Unit` at all; `IslandRange{capture=false}` | the eager native-slot path, including `ViewRecipe` zero-copy installs |

`markFunctionalReplaySealed`/`markZeroKernel`/`markNotFusible`/`markEmulatedSealed` are terminal
`GRAPH_REPLAY`-attempt outcomes that settle permanently into a non-capturing steady state (a
segment that is provably not fusible, or whose capture produced zero GPU nodes) — they are
admission-time/first-capture-time decisions baked in once, not a runtime bypass, and are therefore
not instances of the banned "silent fallback" pattern.

**Metal `Schedule` wiring (Phase 1, decision 4 — supersedes the earlier recommendation to defer
it).** Grounded in a dedicated read of `MetalReplayHandle.{h,mm}`, `IslandCapturePolicy.h`'s
`forMetal()`, and the MLX backend's relationship to Metal, done for this decision.

**Superseded (2026-11-07, ADR-0141's lane-retirement entry; ADR-0139 §8/§12 Open Question 2,
resolved: delete).** `MetalReplayHandle.{h,mm}` and the `kEngineMetal` KernelSpec lane that fed
its pipeline cache (`MetalPipelineLowering.{cpp,h}`) are deleted — there is no ICB-replay
producer left for this subsection's "Phase 1, types-only" plan to wire `Schedule`'s builder to.
`GraphExecutionMode::GEM_METAL` now shares `GEM_MLX`'s `ModeContract`
(`requiresCompilation`/`needsJitBackend`, not `usesGraphCapture`) and resolves to
`MlxGraphBackend`, so it needs no `Schedule`/`forMetal()` increment at all — it is placed by the
same compiled-backend admission path `GEM_TPU`/`GEM_HEXAGON`/`GEM_NNAPI`/`GEM_OPENVINO`/
`GEM_ARM_HYBRID` already use. The rest of this subsection (I15 below, and §6's I15 row) is kept as
the historical record of the design it superseded; do not implement it as written.

- `MetalReplayHandle` (`graph/metal/MetalReplayHandle.h:54,151-156`, `.mm`, `#ifdef SD_METAL`) is a
  complete, already-implemented `GraphReplayHandle` subclass around `MTLIndirectCommandBuffer`:
  `initMetal()`/`createICB()` (`.mm:69-165`), `beginCapture()`/`recordComputeCommand()`/
  `endCapture()`/`finalize()` (`.mm:204-285`), `replay()` (`.mm:287-366`, synchronous
  `commit`+`waitUntilCompleted`). Its `ReplayClass` is `GRAPH_REPLAY` (one capture, many replays) —
  it joins Triton/Vulkan/CUDA Graphs/NVRTC-PTX in that row of the mapping table above, not a fifth
  category.
- `IslandCapturePolicy::forMetal()` (`IslandCapturePolicy.h:174-182`) already has the right
  partition profile: a 64-node cap matching ICB's `maxCommandCount`, excludes host-callback and
  dynamic-index (ICB bakes `MTLBuffer` addresses at record time), but **keeps attention captured**
  (MLX fuses `scaled_dot_product_attention` as one op, so there is no reason to force it eager).
  Phase 1 only needs `Schedule`'s builder to accept a profile parameter and pass `forMetal()` for
  `GEM_METAL` (`ModeContract.h` case 12, `usesGraphCapture=true`) the same way it would pass
  `forCuda()`/`forRocm()` for their modes — no new partition logic.
- **The actual Phase 1 gap:** `MetalReplayHandle` and `IslandCapturePolicy` are both fully
  implemented and completely unwired — confirmed zero production callers for either (only
  `IslandCapturePolicyTests.cpp`; the only `MetalReplayHandle`-constructing call site is the
  explicit two-arg `GraphReplayFactory::create(ReplayBackend::METAL, deviceId)`, and every real
  caller in the tree passes `CUDA`/`VULKAN` or uses `createFunctional()`). More specifically,
  `GraphReplayFactory.cpp:175` sets `matrix.metal.handleAvailable = true`, but
  **`metal.recorderAvailable` is never set `true` anywhere in the repo** — so
  `ReplayBackendCapability::executable()` (`handleAvailable && recorderAvailable`,
  `GraphReplayHandle.h:85`) is permanently `false` for Metal, meaning the auto-selecting
  single-arg `GraphReplayFactory::create(int deviceId)` can never choose it today, by a design gap
  rather than by policy.
- **Phase 1 scope — types only, observe-only, same posture as every other Phase 1 increment:**
  give `Schedule`'s construction path a `GEM_METAL`/`forMetal()` case so the type design is
  provably complete for Metal before anything else builds on `Schedule`, plus a
  `#ifdef SD_METAL`-gated C++ construction test (same synthetic-`NativeSlot`-array pattern as
  `IslandCapturePolicyTests.cpp`) proving `Schedule::build(..., forMetal())` partitions correctly.
  Flipping `metal.recorderAvailable` to `true` and wiring the auto-select path is explicitly **not**
  Phase 1 scope — that is a real-execution-path (admission) change, which belongs with the rest of
  admission in ADR-0135 Phase 2, the same boundary every other backend observes in this document.
- **Build/validation constraints, verified directly:** `SD_METAL`/`HAVE_MPS` and `HAVE_MLX` are
  unconditionally gated behind `APPLE` (`Dependencies.cmake` `setup_mps()`:1596-1599,
  `setup_mlx()`:3323-3327; MLX additionally requires `arm64|aarch64`) — neither builds on a Linux
  dev machine regardless of flags passed, so the gated construction test compiles to nothing here
  and must run on macOS CI. Reuse the existing gating mechanism, do not invent one: `@Tag(
  TagNames.METAL)` (`TagNames.java:71`) + the opt-in `test-metal` Maven profile
  (`platform-tests/pom.xml:1457-1480`), exactly as `MetalBackendSmokeTest.java` already does for
  the Java side; JUnit 5 `Assumptions.assumeTrue(System.getProperty("os.name","").contains("Mac"))`
  for any mixed-mode test that must compile on Linux but only execute on macOS, exactly as
  `NvrtcEagerMathParityTest.java:291-292` already does for `GraphExecutionMode.MLX`. A CI workflow
  name (`run-mlx-smoke-tests.yml`) is referenced in `MetalBackendSmokeTest.java`'s own class doc
  but does not exist anywhere in this repo (`.github/workflows/*mlx*`/`*metal*` both glob to
  nothing) — flagged as a pre-existing documentation/CI gap this design does not fix; no workflow
  file is touched by this ADR.
- MLX needs no analogous Phase 1 work: its `ReplayClass` is already `DIRECT_COMPILED`
  (`MlxGraphBackend.cpp:277-279` rebuilds the graph from live `externalInputs` on every
  `executeSegment` call — re-confirmed this session, no capture/replay object exists), which the
  mapping table above already states correctly. MLX and Metal are independent code paths today —
  `MlxIRBuilder.cpp` never includes `MetalReplayHandle.h` (confirmed by grep) — MLX dispatches
  real Metal GPU kernels via `mlx::core::eval()` without ever touching the ICB-replay mechanism,
  so wiring Metal's `Schedule` entry does not change or depend on MLX's.

**Drift-recovery sub-protocol, within `GRAPH_REPLAY` only** — three flavors, cheapest first. They
are the non-`NONE` values of the `DriftRecovery` enum that ADR-0139 §4 declares next to `ReplayClass`
in `TargetInfo.h`. There is one definition of each enum; the backend declares a default, and each
`Unit` carries the resolved value.

1. **`ARG_REFRESH`** — patch pinned pointer-table rows in place. Triton's reference
   implementation: `TritonGraphBackend::refreshArgTablesForReplay`
   (`TritonGraphBackend_kernel.cu:1520-1850+`), gated by the backend-agnostic generation-counter
   pair `argTableGeneration`/`capturedArgGeneration` (`NativeDynamicShapePlan.h:1352-1376`,
   `needsArgRefresh()`/`markArgsStale()`/`markArgsCurrent()`).
2. **`BYTE_COPY`** — copy fresh bytes into the already-captured buffer, preserving its address.
   Vulkan's reference implementation: `VulkanSegmentRecorder::bindingStaleReason`
   (`VulkanSegmentRecorder.cpp:21675-21718`) and `tryRebindDriftedInput` (`:21759+`).
3. **`REBUILD`** — full recapture when address identity cannot be preserved. Reference
   implementation: `replayMonolithicGraph`/`rebuildSegmentAfterPreLaunchReplayDrift`
   (`impl/NativeDynamicShapePlan_cudagraph.cu:4012/757/764/780`).

A backend attempts `ARG_REFRESH` or `BYTE_COPY` first and falls through to `REBUILD` only when
address identity can't be preserved — this is a backend-owned recovery ladder *within one Unit's
assigned backend*. It never crosses from one backend to another. `ModeContract::allowsFallback`
stays `false` for every execution mode that promises capture (`CUDA_GRAPHS`/`TRITON`/`NVRTC_JIT`/
`PTX_JIT`/`VULKAN`/`MLX`/`TPU`/`HEXAGON`/`OPENVINO`/`ONEDNN`, confirmed by direct read of
`ModeContract.h`'s `forMode()` switch) and is only `true` for modes that are non-capturing by
design (`SLOT_BY_SLOT`, `AUTO`, `ARM_HYBRID`, `EMULATED_REPLAY`, the `PORTABLE_REPLAY`-shaped case
at `:180-190`, `SHAPE_INFERENCE_ONLY`, and the deprecated-`TVM`/default case). This confirms the
"no fallback" rule is enforced structurally by `ModeContract`, not merely by convention — this
design must not weaken that.

#### 1.8 Ownership, lifetime, and thread-safety table

| Type | Owner | Lifetime | Thread-safety |
|---|---|---|---|
| `SegmentSnapshot` | caller's stack | one compile attempt | not shared |
| `LirModule` | arena, built by S1 | one compile attempt; discarded after a `CompiledUnit` or a `REJECT` | not shared |
| `ExprGraph`/`ReductionTripleSpec` (`EXPR`/`REDUCE` bodies) | `KernelSpecRegistry` singleton | process lifetime | read-only after `registerBuiltinKernelSpecs()`; safe to share |
| `RecipeSpec` (`STRUCTURAL`) | `RecipeSpecRegistry` singleton (new) | process lifetime | same as above |
| `ViewRecipe`/`ViewRecipeChain` (`VIEW`) | the `NativeDynamicShapePlan` instance | plan lifetime, reset on unfreeze | one plan = one thread per `NativePlanCache::Key.threadId` (`NativePlanCache.h:~79`) — never shared across threads |
| `TargetInfo` | `GraphBackend`-owned singleton per backend | process lifetime | read-only |
| `LegalizationTable` | immutable generated artifact view | process lifetime | Constructor-free static rows from I13 onward; lock-free reads, no process-init generation or registry traversal. Regeneration/diffing is build/test-only. |
| `CompiledUnit`/`Artifact` | `ArtifactStore` (3-tier, §1.10) | Tier 0 = plan; Tier 1/2 = process + disk, content/device-identity keyed | Tier 1/2 are the only cross-thread-shared caches; Tier 0 stays per-plan like `NativePlanCache::Key.threadId` today |
| `Schedule`/`Unit` | the plan's `GraphSegment` array | plan lifetime, rebuilt on `resegmentForFreeze` | per-plan |
| `BindingTable` (R1) | one per `Unit` | `Unit` lifetime; invalidated by `markArgsStale()`/`invalidateSegmentCaptures` | per-plan, per-thread |

#### 1.9 Lifecycle integration, using the verified current state machine

The authoritative state machine is **not** the flat `PlanPhase`
(`SLOT_BY_SLOT`/`SHAPES_FROZEN`/`REPLAYING`) ADR-0135 and this task's own brief describe as
primary — that enum (`NativeDynamicShapePlan.h:237-241`) is a derived legacy-compatibility
projection (`getPlanPhase()`, `.h:2985-2987`) used only by the `DSP_REQUIRE_PLAN_PHASE_*` macros
(`DspPhaseUtils.h:82-148`). The real state machine is `PlanLifecycle`
(`DspGraphTypes.h:586-737`), with `GraphNodePhase{BUILDING, SEALED, FAILED}` (`:77-81`) and a
nested `BuildStage{SLOT_BY_SLOT, SHAPES_FROZEN, REPLAY_BLOCKED}` meaningful only while
`phase==BUILDING`; "REPLAYING" is represented as `phase==SEALED` (`isReplaying() ==
isSealed()`, `:617`), not as a `BuildStage` value.

Mapped onto this ADR's stages:

- **warmup** = `phase==BUILDING, stage==SLOT_BY_SLOT`, segment-level `SegmentPhase::needsWarmup()`.
- **freeze** = `PlanLifecycle::freezeShapes()` (`:631`), plan-level `SLOT_BY_SLOT→SHAPES_FROZEN`.
- **compile/capture** = segment-level `SegmentLifecycle::markWarmupDone`→`markCompiled`
  (`BUILDING:WARMUP→COMPILING→CAPTURING`).
- **seal** = `PlanLifecycle::seal()` (`:640`, requires `pointersStableCount>=2`) at the plan level,
  together with one of `markCaptured`/`markDirectGraphBackendCompiled`/
  `markBackendReplayHandleSealed` at the segment level.
- **replay** = `phase==SEALED` at the plan level; the per-`Unit` `ReplayClass` (§1.7) at the
  segment level.
- **drift / informal "deopt"** = `PlanLifecycle::unseal()` (`:667`, `SEALED→SHAPES_FROZEN` on
  pointer drift) at the plan level, or the narrower segment-only
  `SegmentLifecycle::invalidateSegmentCaptures` (`DspSegmentLifecycle.h:455-502`, preserves the
  plan-wide seal for sibling Units) / `invalidateForRebuild` (`:516-576`, also resets
  `executeCount_` and frozen-constant detection) at the segment level.

**Correction to this task's own brief:** "deopt" and "unseal" are not ADR-0061 vocabulary — ADR-0061
contains zero occurrences of either term; it describes a per-segment `ExecutionPhase` enum
(`WARMUP`/`COMPILING`/`COMPILED`/`REPLAYING`/`SLOT_BY_SLOT`) that appears to be superseded by the
`PlanLifecycle`/`SegmentPhase` model above (the current header's own comments contrast "Old:
NEEDS_WARMUP, NEEDS_COMPILE..." against "New: phase=BUILDING + subPhase=..."). "Unseal" **is** a
real, current method name (`PlanLifecycle::unseal()`, `DspGraphTypes.h:667`); "deopt" is not a
literal identifier anywhere in the tree. This document uses "deopt" only as an informal label for
the `unseal()`/`invalidateForRebuild()` drift path and ties every type above directly to
`PlanLifecycle`/`SegmentPhase`, never to an enum that doesn't exist.

#### 1.10 File locations and CMake admission

New headers/impls:

- `libnd4j/include/graph/lowering/{SegmentSnapshot.h, Lir.h, LirPassManager.h, TargetInfo.h, Schedule.h}`
  with implementations under `libnd4j/include/graph/lowering/impl/` — mirroring `graph/kernelspec/`'s
  own header/`impl/` split.
- `libnd4j/include/graph/kernelspec/RecipeSpec.h` + `impl/RecipeSpec.cpp` — alongside the existing
  `KernelSpec.h`/`impl/KernelSpec.cpp`, since it is a sibling spec type, not a pipeline stage.
- `ViewRecipe.h` moves from `graph/gpu/` to `graph/lowering/` (or stays beside `RecipeSpec.h` under
  `graph/kernelspec/`) — a header move, see §6 (I12).

**CMake admission: none required.** `MainBuildFlow.cmake:188`'s
`file(GLOB_RECURSE GRAPH_SOURCES ./include/graph/*.cpp)` already recursively globs every `.cpp`
under `include/graph/`, confirmed by direct read. The only CMake action ever needed is to make sure
`graph/lowering/` and the `RecipeSpec`/`ViewRecipe` files are **not** added to any of the
per-backend `GRAPH_SOURCES` exclusion lists the same file also contains (Vulkan/GPU/Triton/
MLIR-CPU/NNAPI/MLX/OpenVINO conditionally exclude their own backend sources from the build when
disabled) — these new files are backend-neutral and must build in every configuration.

---

### 2. Integration points with existing code

File:line + function name, organized by subsystem. All read directly on 2026-10-11.

#### C++ DSP core

- `NativePlanCompiler::compile()` — declared `NativePlanCompiler.h:67`, defined
  `impl/NativePlanCompiler.cpp:149`. In-place aliasing pass inline at `:882-985` (disable
  post-pass `:967-984`).
- `buildSegments(bool captureMemoryBudgetReady)` — **defined in `NativeDynamicShapePlan.cpp:9980`**,
  not in `NativeDynamicShapePlan_segments.cpp` as ADR-0135 assumed (see §8 edit 3). Calls
  `dsp::computeDynamicOutputSizeTaintedSlots` (`DspAnalysisUtils.h:354-390`) at `:10008`.
- `resegmentForFreeze(bool)` — `NativeDynamicShapePlan.cpp:9936-9961`.
- `phaseFreeze()` — `:5504`. Runs `FusionPass::detectFusions`/`applyFusions` (`:5512-5544`),
  precommit-calibration in-place disabling (`:5548-5564`), `resegmentForFreeze(true)` (`:5645`),
  `planLifecycle_.freezeShapes()` (`:5656`), ends with `planLifecycle_.invalidateCompilation(...)`
  (`:5693`).
- `phaseCompile()`/`compileAndSealSegments()` — `:6296`/`:6316-6460`. Calls
  `GraphBackendResolver::lowerSegment(...)` at `:6369-6373`; a prerequisite-blocked result demotes
  the segment to `SelectedBackend::DEVICE_REPLAY` (not a failure); a genuine lowering failure
  hard-fails via `REQUIRE_TRUE(false, ...)` at `:6447-6455`. Seals via
  `planLifecycle_.sealCompilation()` at `:6458`.
- `detectFrozenConstants()` — **defined in `impl/NativeDynamicShapePlan_slotexec.cpp:1606`** (not
  in the main `.cpp`, see §8 edit 4), guarded by
  `if (planLifecycle_.isSlotBySlot() || executeCount_<1 || frozenConstantDetectionDone_) return;`
  (`:1619`).
- `computeSegmentShapeKey(...)` — `impl/NativeDynamicShapePlan_segments.cpp:640`.
- Compilation audit / `isNativeHandled` classification — `_segments.cpp:1479-1543`; the hard-fail
  throw is `DSP_THROW_SEG(COMPILE, ... "VALIDATION FAILURE: ...")` at `:1531` — a different
  mechanism from the non-throwing `recordMidExecutionCompile()` counter in
  `NativeDynamicShapePlan.cpp:6462-6465`, which logs the literal tag `"COMPILE_VIOLATION"` (see §8
  edit 5).
- `allowsFallback → EMULATED_REPLAY` dispatch — `_segments.cpp:1246-1259`, gated by
  `ModeContract::forMode(graphExecutionMode_).allowsFallback` (confirmed per-mode table, §1.7).
- `GraphBackend.h:214-393` — the abstract interface every lowering backend implements.
  `GraphBackendPlanningPolicy` at `:107-145`; `GraphBackendExecutionPolicy` at `:154-162`;
  `GraphBackendCompilationReadiness` at `:173-183`.
- `GraphBackendResolver.h` (full file, 256 lines) — `resolve`/`resolveSegment`/`resolveSlot`/
  `lowerSegment`/`aggregatePlanningPolicy`/`aggregateExecutionPolicy`. This is the single generic
  admission/lowering cascade every backend already goes through; `TargetInfo`/`LegalizationTable`
  (§1.5) are additive inputs to `isResolvable`/`canResolveSegment`, not a replacement for this
  class.
- `DspSegmentLifecycle.h` (full file, 678 lines) — the `SegmentLifecycle` namespace already **is**
  the `Unit`/`ReplayClass` state machine (§1.7): `initSegmentPhase`, `markWarmupDone`,
  `markCompiled`, `markCaptured`, `markDirectGraphBackendCompiled`, `markBackendReplayHandleSealed`,
  `markFunctionalReplaySealed`, `markEmulatedSealed`, `markZeroKernel`, `markNotFusible`,
  `invalidateSegmentCaptures`, `invalidateForRebuild`, `evictSegmentCapture`.
- `DspGraphTypes.h` — `GraphNodePhase` (`:77-81`); `PlanLifecycle` + `BuildStage` (`:586-737`,
  `freezeShapes` `:631`, `seal` `:640`, `blockReplay` `:650`, `unfreeze` `:658`, `unseal` `:667`,
  `sealCompilation`/`invalidateCompilation` `:697-700`).
- `IslandCapturePolicy::partition()` — declared `IslandCapturePolicy.h:226-228`, defined
  `impl/IslandCapturePolicy.cpp:72`. Three profiles: `forCuda()` (`:116`, permissive, `1<<20` node
  cap, 128 MiB hint), `forRocm()` (`:143`, 128-node cap, excludes attention/host-callback/
  dynamic-index, 64 MiB hint, modeled on vLLM's PIECEWISE hipGraph strategy), `forMetal()` (`:174`,
  64-node cap tied to `MTLIndirectCommandBuffer`'s `maxCommandCount`, excludes
  host-callback/dynamic-index but **keeps attention captured** since MLX fuses it natively).
  **Confirmed zero production callers for any backend** — only `IslandCapturePolicyTests.cpp`
  calls it; fully unwired (see §8 edit 6).
- `DspBufferColorMap.h` — `compute()`/`apply()`/`eject()`/`validate()`/`reset()` plus a *separate*
  warmup-time incremental coloring path (`beginWarmup`/`warmupEligible`/`reuseWarmup`/
  `recordWarmup`/`noteWarmupRead`/`forgetReplacedMaster`) — two coloring mechanisms, not one.
- `SlotBufferOwnership.h` — `BufferOwnership` enum, exactly 6 values (`:39`:
  `UNSET`/`SLOT_OWNED`/`VIEW_OF_SLOT`/`VIEW_OF_WEIGHT`/`WEIGHT`/`WORKSPACE` — no
  `WORKSPACE_BORROWED` variant exists yet); `BufferPointerSnapshot` + its 12-invariant `validate()`
  at `:228-340`.
- `NativePlanCache::Key` — `:64-97` (`threadId` field, confirms thread-isolated plan instances are
  deliberate; `planContentHash` is an FNV-1a over full serialized plan bytes, added to fix an
  observed cross-test collision). `PlanDefinition` is a **separate header**
  (`PlanDefinition.h:57`), ref-counted, `Builder`-constructed — the exact ownership pattern
  anything meant to be cross-thread-shareable (Tier 1/2 `ArtifactStore` entries) should follow.
- `ViewRecipe`/`ViewRecipeChain` — `graph/gpu/ViewRecipe.h` (misfiled directory, see §1.2/§6 I12).
- `FusionPass::commitFusedRun` — `impl/FusionPass.cpp:1057-1076`; writes only `fusedChain`
  metadata, never touches `wiring`/`args`/`ident` on any slot. Consumed by two platform backends
  **outside** DSP core: `cpu/OneDnnGraphBackend.cpp:269`, `cpu/OpenVinoGraphBackend.cpp:3947` — any
  `FusedChain`-equivalent LIR type must stay binary-compatible with these two external readers.

#### Java

- `DynamicShapePlan.java` (1282 lines) — `slots`/`releaseAtStep`/`opContextPool`/external-input
  parallel arrays/`LoopRegion`/dependency graph for async execution.
- `DynamicShapePlanCompiler.compile()` — `:137`, returns `null` on control-flow/invoke/tensor-array
  (caller falls back to the standard `InferenceSession` path — pre-admission routing, not a DSP
  "fallback" in the banned sense). `opTraitsOf` → `OpTraitCache.traitsOf`
  (`OpTraitCache.java:48-55`) → `NativeOps.getOpTraits` JNI (`NativeOps.java:202`) → each op's own
  `addTraits()`.
- `DynamicShapePlanExecutor.java` — no distinct per-phase methods exist. `initialize()` (`:935`),
  `execute()` (`:4081`, the sole entry point for every phase including warmup), `setShapesFrozen`
  (`:2183`, throws on `false` — "illegal", `:2168-2182`), `getLifecycleSnapshot()` (`:2254`, "the
  only Java-to-native lifecycle state boundary"), `getPlanPhase()` (`:2291`),
  `arePointersStable()` (`:2301`, `snapshot.getPointersStableCount()>=2`), `resetForNextPage()`
  (`:2338`/`:2354`, the only sanctioned unfreeze path).
- `PlanPhase.java` — `SLOT_BY_SLOT(0)`/`SHAPES_FROZEN(1)`/`REPLAYING(2)`/`REPLAY_BLOCKED(3)`/
  `@Deprecated POINTERS_STABLE(2)` (aliases `REPLAYING`'s code, kept for back-compat).
- `GraphExecutionMode.java` — 21 constants, codes 0-20. `HIP_GRAPHS(9)` is `@Deprecated` at
  `:108-115` ("no build lowers this mode... fails closed"). `fromNativeCode()` maps unknown codes
  to `AUTO` (`:290-295`).
- `DspPlanAssertions.java` (2000+ lines, ~80+ static assertion methods, no instance state) — the
  shared cross-test assertion vocabulary. `assertPointersStable` (`:591/595`) is the live
  equivalent of the architecture doc's "POINTERS_STABLE" concept; the enum constant of that name
  is deprecated, the assertion is not.
- `GraphBackendPlanningPolicy`/`aggregatePlanningPolicy` — **pure C++, confirmed zero Java
  surface** (`**/GraphBackendPlanningPolicy*.java` glob returns nothing). Any Java-facing
  `LoweringPolicy` split this ADR implies is new surface, not a refactor.
- `GraphOptimizer.java` never calls `setGraphExecutionMode`. The **only** production caller is
  `BenchmarkConfigApplier.java:66` resetting to `AUTO` (`SameDiff.setGraphExecutionMode`,
  `SameDiff.java:5033-5036`) — confirms AGENTS.md's claim exactly.
- No Java `KernelSpecRegistry`/`OpCategoryTable` mirror exists; the only Java-visible surface is
  the pass/fail JNI hook `kernelSpecCatalogIssueCount()` (`NativeOps.java:3596-3606`,
  default-throwing).
- `NativePlanCacheOwner.java`/`NativePlanCacheRegistry.java` manage cache lifetime/ownership
  (phantom-reachability reclaim, device-lifecycle drop-all) — not the shape-key lookup itself,
  which is purely native.

#### Emitters

- **Triton** — `TritonKernelArg` (`gpu/TritonIRBuilder_types.h:177-197`); pinned arg-table
  (`CompiledKernel::argSlotMapping`/`cachedArgTableHostPinned`/`Device`,
  `gpu/TritonGraphBackend.h:349,380-407`, consolidated table `:459-479`);
  `refreshArgTablesForReplay` (`gpu/TritonGraphBackend_kernel.cu:1520-1850+`);
  `publishArgumentPointers` (`:1223-1248`); the backend-agnostic gate
  `needsArgRefresh()`/`markArgsStale()`/`markArgsCurrent()` (`NativeDynamicShapePlan.h:1352-1376`),
  wired at `impl/NativeDynamicShapePlan_cudagraph.cu:4027-4046`; `copyConsolidatedArgTableToDevice`
  (`gpu/TritonGraphBackend.h:146-150`); `prepareSpecialUse`/`registerSpecialUse` call sites
  (`TritonGraphBackend_kernel.cu:248-250/993-995`, `TritonGraphBackend_execute.cu:550/1537`);
  offset-baking in `NDArray::specialBuffer()` (`array/cuda/NDArray_core.cu:106-128`); view strides
  captured separately via `computeViewStridesFromOp` (`TritonIRBuilder_module.cpp:1087-1099+`, only
  permute/transpose need it — `reshape_no_copy` is explicitly excluded); `identifySections`
  (`TritonIRBuilder_sections.cpp:83-87`, heuristic `:78-81`, walk `:341-903` — already the shared
  "cost model" ADR-0135 proposes elevating); `buildOpTable` (`TritonIRBuilder.cpp:73-333`,
  `std::call_once`); `TritonTargetDispatch::compile`'s toolchain-global mutex
  (`TritonTargetDispatch.cpp:742-743`, plus 3 more scoped mutexes for dialect
  registry/translation/module-load); `nd4j.triton.sectionFusion` wiring
  (`ND4JSystemProperties.java:1036` → `Environment.h:366-367` →
  `TritonGraphBackend_compile.cu:614` → `SectionTypeConfig.h:100-119`).
- **Vulkan** — two separate catalogs: descriptor-hash (`catalogIndex()`/`findVulkanKernelEmitter`,
  `VulkanKernelEmitterCatalog.cpp:3354-3360/3515-3519`) and legacy family+opNum
  (`VulkanLegacyOpKeyHash`, `VulkanLegacyOpCatalog.h:53-71`, `findVulkanLegacyKernelEmitter`
  `:3526-3532`). `VulkanKernelEmitterInfo` (`VulkanKernelEmitterCatalog.h:1051-1078`) is already
  "almost the full shape of a KernelSpec." `unaryCallbackFor`/`binaryCallbackFor`
  (`VulkanOpLowerings.cpp:3904/5162`); `reductionCallbacksFor` (`:6096-6103`, already the
  `{init, combine, finalize}` triple). `VulkanSegmentRecorder` lifecycle
  (`opIsRecordable→recordOp→prepareReplayInputs→replay→markReplayOutputs`,
  `VulkanSegmentRecorder.h:57-71`), with MLIR lowering + SPIR-V compile happening inline during
  command-buffer recording (`vulkan/NativeDynamicShapePlan.cpp:1162-1206`) — a future "compile at
  seal" phase would need to split this out. `bindingStaleReason`/`tryRebindDriftedInput`
  (`VulkanSegmentRecorder.cpp:21675-21718/:21759+`) = the `BYTE_COPY` reference implementation.
  Push constants (frozen, re-issued verbatim on replay, `VulkanReplayHandle.cpp:640-644`) and the
  runtime-params storage buffer (genuinely repacked before every replay,
  `allocateRuntimeParamsBinding`/`prepareParameterBinding`, `VulkanSegmentRecorder.cpp:14496,
  22009-22034`) are **both already implemented** (see §8 edit 2). `VulkanSpirvDiskCache` (Tier 1,
  `VulkanSpirvDiskCache.h:33-68`, FNV-1a over ABI-literal + target env + `pushConstantBytes` + full
  MLIR module text, `.cpp:289-291/496-498`) and the driver pipeline-cache blob (Tier 2,
  `VulkanDeviceContext.cpp:81-89`, keyed by `driverVersion`+`pipelineCacheUUID`). Fail-closed
  whole-segment rejection (`vulkan/NativeDynamicShapePlan.cpp:889-895/1132-1155`). Scale: 247 +
  54 = 301 catalog entries feeding ~90 unary + ~45 binary + ~10-15 reduction callback arms.
- **MLIR-CPU** — `CpuIRBuilder.cpp:2065` (flat `memref<?xf32>`); `MlirCpuGraphBackend.cpp:307-313`
  (bind the addressed span including offset/F-order/negative-stride); cache-hit compare
  `:60-73/:163-166`. Eager `MLIREngine.cpp` `rsqrt` is at `:1709-1713` today (`1/sqrt(x)`, explicit
  "not `math.rsqrt`" comment — ADR-0135's `:1776` citation is stale, see §8 edit 12).
  `compileToSPIRV` is already fully removed (zero occurrences). `buildVulkanPipeline` (`:1147`, 3
  callers `:751/811/858`) is the shared MLIR→SPIR-V exit used by both CPU-eager and Vulkan.
  (Superseded 2026-11-24: Vulkan and Level Zero now lower through `SpirvPassPipeline`. ADR-0191 phase 7 deleted
  `buildVulkanPipeline` and `buildGPUPipeline` from `MLIREngine` once they had no callers.)
- **NVRTC/PTX** — `jitCanFuseSegment` (`JitGraphBackendCommon.h:196`/`.cu:183`);
  `jitValidateFloatTensorBindings` (`.cu:340-384`); `JitDims` (one `long long[JIT_MAX_RANK]` field
  reused for both shape and stride, `.h:100-103`); genuine per-device CUBIN-load probe
  (`NvrtcGraphBackend.cu:68-70`); `replayMonolithicGraph` (`impl/NativeDynamicShapePlan_cudagraph.cu:4012`)
  = the `REBUILD` reference implementation.
- **TPU/PJRT** — `StableHloGraphLowering::canLowerSlot` (`:204-235`), `KernelSpec` consumption at
  `:197`, explicit reduction rejection at `:228` — **the only production `KernelSpec` consumer in
  the tree today**, and the model for what every other EXPR/REDUCE consumer should look like.
  `PjrtClientManager.cpp` performs real `dlopen`/`dlsym` against `libtpu.so`/
  `pjrt_c_api_gpu_plugin.so`/`libpjrt_c_api_cpu_dynamic.so` and stages host buffers via
  `PJRT_Client_BufferFromHostBuffer_Args` (~`:511`). `TpuReplayHandle.cpp`
  (`beginCapture`/`endCapture`, `:41-60+`) = the `BACKEND_REPLAY_HANDLE` reference implementation.
  Gated `#ifdef SD_TPU`, default-OFF but buildable (`Options.cmake:18`) — a real, live lane, unlike
  HIP. (Note: `platform/pjrt/*` does not exist as a path; the real location is `graph/tpu/`, see §8
  edit 13.)
- **OpenVINO/oneDNN Graph** — name-set admission + `isOvSingleOpWorthCompiling` gate
  (`canFuseSegment`, `.cpp:~1090-1122`) *(2026-11-16: `isOvSingleOpWorthCompiling` no longer
  exists. The single-op rule is now `kernelspec::dispatchProfitabilityRejection`
  (`RowDispatchStages.cpp`), reached via `laneRangeAdmissionRejection`. Its ADR-0142
  member-count floor covers only HOST_CHUNKS lanes, so OpenVINO rejects only a range whose
  every member is a native region.)*; `computeIslandTopologyHash` (`.h:186`, def `.cpp:1131`,
  call site `.cpp:3820` — both line numbers drifted from ADR-0135, see §8 edit 12); batchnorm
  (`:1997-2076`)/reduction (`:2079-2093`)/gelu (`:1661-1662`)/round (`:1679-1683`,
  `HALF_AWAY_FROM_ZERO`)/conv-kernel-size-from-weights (`:348-361,:3096-3098`).
- **MLX** — `MlxGraphBackend.cpp`: per-segment artifact storage (`seg.setCompiledGraphBackendArtifact`,
  `:235`); `executeSegment` rebuilds the graph from live `externalInputs` every call (`:277-279`,
  comment `:272-275`: "an MLX array copies its source buffer when constructed") — this **is** the
  `DIRECT_COMPILED` reference implementation, already correct. Runs real Metal GPU kernels via
  `mlx::core::eval()` (`MlxGraphBackend.cpp:59-73`, `MlxIRBuilder.h:49-51`) but never includes or
  calls `MetalReplayHandle` (confirmed by grep) — independent of the Metal lane below.
- **Metal** — `graph/metal/MetalReplayHandle.{h,mm}` (`#ifdef SD_METAL`): ICB capture/replay only,
  no kernel-math emission (§1.6). `GraphReplayFactory.cpp:175` sets `handleAvailable=true` but
  never sets `recorderAvailable=true`, so `ReplayBackendCapability::executable()`
  (`GraphReplayHandle.h:85`) is permanently false and auto-selection can never pick it; the only
  construction path is the explicit two-arg `GraphReplayFactory::create(ReplayBackend::METAL,
  deviceId)` (`GraphReplayFactory.cpp:242-249`), which has zero production callers today. Phase 1
  scope is `Schedule`-construction only, see §1.7.
- **Hexagon** — superseded by ADR-0141 §7.3 item 4 (2026-10-17): an adapter over the CPU-MLIR
  module. `CpuIRBuilder` admits and emits, and `graph/FusedKernelAbi.h` binds the arguments.
  `resolveKernelBuffers`, `hasRuntimeIrContract` and the `isHexagonMappable` whitelist are
  deleted.
- **NNAPI** — `graph/cpu/NnapiGraphBackend.cpp` (not a `*NNAPI*GraphBackend*`-named file, see §8
  edit 14), `#if HAVE_NNAPI`, real `android/NeuralNetworks.h` binding; `nnapiOpKey` admission table
  (`:66-77`); explicit tArg-rejection example (`:2176-2178`).
- **HIP** — `graph/hip/` directory confirmed **empty** (zero files, not merely unused). `SD_HIP` is
  not a CMake macro anywhere. `GEM_HIP_GRAPHS=9` reserved and fails closed at four independent
  layers (`NativeDynamicShapePlan.h:102`, `GraphReplayFactory.cpp:221-222`, `ModeContract.h` case
  9/default, `dsp_runtime_c.h:83` + language bindings). `IslandCapturePolicy.h` stays as the shared
  capture partitioner — confirmed zero production callers for **any** backend, not just HIP.

op-codegen: `KernelSpecPilots.cpp` hand-authors 17 raw `KernelSpecBuilder("opname")` string
literals with **zero op-codegen awareness of KernelSpec** (confirmed by grep). This is a standing
violation of the project's "new ops must use op-codegen" rule; §6's increments must not perpetuate
it for `RecipeSpec`.

---

### 3. Per-backend mapping table

| Backend | Stays (backend-owned) | Replaced by shared LIR/KernelSpec/RecipeSpec | Target-specific data vs. shared code |
|---|---|---|---|
| **Triton** | Arg-table mechanics, `refreshArgTablesForReplay`/`publishArgumentPointers` (R1/R2 `ARG_REFRESH` reference, kept verbatim per the standing Phase-5 instruction), `identifySections` cost model, `TritonTargetDispatch` compile/mutex machinery, `buildOpTable` admission | The `ELEMENTWISE`/`REDUCTION`/`NORMALIZATION` arms of the `KernelSectionType` emitter switch in `TritonIRBuilder_module.cpp` for ops `KernelSpecCatalogConsistencyTest` certifies covered — becomes LIR `EXPR`/`REDUCE` consumption via Triton's own TTIR translator (§1.6). `MATMUL`/`FUSED_ATTENTION` arms stay hand-written, described by `RecipeSpec` | Strides/dtype/grid-block dims = `TargetInfo`/`BindingTable` data; TTIR emission for covered ops = Triton's own translator, LIR-driven but not shared with any other backend |
| **Vulkan** | `VulkanSegmentRecorder` capture lifecycle, `bindingStaleReason`/`tryRebindDriftedInput` (R2 `BYTE_COPY` reference), push-constant/runtime-param mechanisms, Tier 1/2 disk caches, fail-closed admission | `unaryCallbackFor`/`binaryCallbackFor`/`reductionCallbacksFor` (~2,500 lines, 301 catalog entries) for KernelSpec-covered ops — each backend's own `ExprGraph`-walking translator into its target MLIR dialect (§1.6); Vulkan's targets linalg+arith, structurally parallel to but not shared code with CPU-MLIR's. Legacy family/opNum catalog stays only for ops KernelSpec coverage hasn't reached | `VulkanKernelRecipe` dtype/layout masks = target data; the MLIR lambda *bodies* are exactly the duplicated code a generic per-backend `ExprGraph` walk removes |
| **MLIR-CPU** | `MlirCpuGraphBackend` cache-hit/layout-bind logic, `CpuIRBuilder` flat-memref skeleton | any op-specific MLIR emission duplicating Vulkan's (today minimal — CPU-MLIR is thin) | its own `ExprGraph`-walking translator targeting arith/math/scf/memref, independently owned (§1.6), not Vulkan's interpreter instance |
| **NVRTC/PTX** | Admission/dtype checks, C-source templating, `replayMonolithicGraph` (R2 `REBUILD` reference) | per-op C-source generation for `EXPR`/`REDUCE`-covered ops only — NVRTC/PTX never gets `RecipeSpec` coverage; matmul/attention stay native/cuBLAS | `JitDims` = target data; generated C body = NVRTC/PTX's own text-emitting translator, LIR-driven but independent of the MLIR-dialect lanes (§1.6) |
| **TPU/PJRT** | `PjrtClientManager` binding, `TpuReplayHandle` (R2 `BACKEND_HANDLE` reference), non-KernelSpec HLO builders (matmul/conv become `RecipeSpec`-driven later) | nothing — `StableHloKernelExprEmitter` already interprets `ExprGraph` directly; it **is** the reference translator pattern this ADR generalizes (§1.6), not a target for deletion | HLO compute dtype = target data |
| **OpenVINO/oneDNN** | name-set admission, host-staged buffer binding, island-topology-hash caching | batchnorm/round/gelu/reduction OV-graph-API sequences for KernelSpec-covered ops | OV construction calls generated by OpenVINO's own translator into its graph-construction API, once that translator exists (§1.6); conv/pooling stay hand-written (`RecipeSpec CONVOLUTION` candidate, not Phase 1) |
| **MLX** | per-call graph rebuild-from-live-inputs (R1 `DIRECT_COMPILED` reference) | nothing significant — already thin | — |
| **Metal** | `MetalReplayHandle`'s ICB capture/replay (`GRAPH_REPLAY` reference, §1.7), `IslandCapturePolicy::forMetal()`'s partition profile — both fully implemented, Phase 1 only wires `Schedule` to use them, see §1.7 | nothing — Metal has no kernel-math emitter at all (§1.6); math comes from MLX or hand-written `ops/declarable/platform/mps/*.mm` | ICB `maxCommandCount`/node-cap = target data (`TargetInfo`); macOS-only build/test, see §1.7 |
| **Hexagon** | whitelist admission, fail-hard `resolveKernelBuffers` | nothing yet (only `relu`/`relu6` admitted) | — |
| **NNAPI** | opcode-table admission, tArg-rejection contracts | nothing yet | — |
| **HIP** | `IslandCapturePolicy::forRocm()` (kept, unwired, future shared partitioner) | n/a — already fully removed | — |

---

### 4. DSP-node mapping

- **Gaps** = `IslandRange{capture=false}` (`IslandCapturePolicy.h:52-58`) → `Schedule`'s
  `NATIVE_GAP` `Unit` kind → executed eagerly every call through the existing native-slot path,
  including `ViewRecipe`-backed zero-copy view installs (contract: `SHAPES_FROZEN` captures and
  validates the recipe; `REPLAYING` installs the view without a kernel launch; a hard error if a
  view op would ever materialize instead) and the existing gap-stream unification
  (`tl_dspGapStream`, per project architecture notes).
- **Islands** = `IslandRange{capture=true}` → `Schedule`'s `DIRECT_COMPILED`/`GRAPH_REPLAY`/
  `BACKEND_REPLAY_HANDLE` `Unit` kinds, 1:1 with today's `GraphSegment`
  (`seg.def.startSlot`/`endSlot`, produced by `buildSegments()`).
- **Joined/merged segments** = `resegmentForFreeze(true)`'s capture-memory-budget consolidation
  (`NativeDynamicShapePlan.cpp:9936-9961`) re-running `buildSegments()` with a wider budget — this
  maps to re-running `IslandCapturePolicy::partition()` with a larger
  `profile.maxIslandBytesHint`/`maxIslandNodes`, not a separate merge mechanism.
- **Where deopt/guard-failure returns control:**
  - *Segment-only* (one `Unit`): `SegmentLifecycle::invalidateSegmentCaptures`
    (`DspSegmentLifecycle.h:455-502`) — preserves the plan-wide seal for every sibling `Unit`.
    Used for address/pointer drift that doesn't change shapes.
  - *Plan-wide* (every `Unit`): `PlanLifecycle::unseal()` (`DspGraphTypes.h:667`) +
    `SegmentLifecycle::invalidateForRebuild` (`:516-576`, also resets `executeCount_` and frozen-
    constant detection). Used for shape-key drift (`computeSegmentShapeKey` mismatch).

The `BindingTable`/guard-check design (R1) must default to the segment-only path and escalate to
plan-wide `unseal()` only on a genuine shape-key mismatch — never on address drift alone, since
`ARG_REFRESH`/`BYTE_COPY` already exist precisely to avoid that escalation.

---

### 5. Compiler-style test design

Grounded directly in a full inventory of the current `platform-tests` DSP suite (every class name
below confirmed present on disk at the cited line, one exception flagged explicitly).

- **Golden LIR dumps** — `LirModule::dump()` (§1.2), modeled on `ExprGraph::toString()`
  (`KernelExpr.h:153`). **No structural golden-dump test exists anywhere in the DSP packages
  today** — "golden" currently means only *token-sequence* goldens
  (`TestSlotBySlotPrefill.testSlotBySlotGoldenReusePrompt`, `:422-453`, asserts
  `tokens[0]==557`) or *chat-template text* goldens, neither structural. The one real precedent for
  a fixed-layout array-literal comparison is `TestMtpPrefixTrailerContracts.testGoldenLayoutG1C1`
  (`:62-78`, hard-codes `double[] expected = {MAGIC, 2, 1, 1, ...}` and asserts element-by-element)
  — a new `LirGoldenDumpTest` should copy *that* style (literal expected-array comparison), not
  invent a new golden-file mechanism, and should live as a C++ gtest under
  `libnd4j/tests_cpu/layers_tests/` (LIR has no Java surface in Phase 1), following
  `IslandCapturePolicyTests.cpp`'s pattern of exercising static methods against a synthetic
  `NativeSlot` array with no live plan. Copy only that pattern. `IslandCapturePolicyTests.cpp`
  itself pastes the implementation inline (:132-188) instead of linking
  `impl/IslandCapturePolicy.cpp`, so it does not test production code (ADR-0139 §4). New tests
  link the real implementation.
- **Pass unit tests** — one gtest per `LirPass` (`CanonicalizePassTest`, `ViewFoldPassTest`,
  `EscapeAnalysisPassTest`, `AliasLegalityPassTest`), same synthetic-slot-array pattern.
- **Legalization-table consistency** — extend `KernelSpecCatalogConsistencyTest`
  (`.../nd4j/autodiff/samediff/KernelSpecCatalogConsistencyTest.java:27`), which today covers
  **only** the `OpCategoryTable` leg (`KernelSpecConsistency.h:27-28` itself documents that the
  Triton `buildOpTable` and Vulkan catalog legs "land when those tables expose enumeration"). Add
  exactly those two legs, plus a `RecipeSpecRegistry`-vs-structural-backends leg and a
  `CpuIRBuilder`/MLX leg, using the existing `KernelSpecCatalogIssue{specName, lookupName, kind,
  detail}` shape (`KernelSpecConsistency.h:34-39`) rather than a new issue-reporting type.
- **Parameterized-test convention** — match one of the three patterns already in use rather than
  inventing a fourth: (a) `@MethodSource` returning a typed case object with an expected-value
  function and a `Compare` enum (`TritonOrderedReductionCorrectnessTest.java:104-192`,
  `ReductionCase{name, graph, expected, compare}`); (b) `@EnumSource(GraphExecutionMode.class,
  names={...})` (`DspFrozenConstantInvariantTest.java:98-101`,
  `DspConcurrentPlanSharingTest.java:992-995`); (c) `@MethodSource` returning a `BenchmarkConfig`
  (`TestDspValidation.java:397-401`). New lowering-pipeline parameterized tests (e.g. "this op
  lowers identically under LIR vs. the legacy hand-written path, for every `ReplayClass`") fit
  pattern (b) directly — parameterize on `GraphExecutionMode`/backend, not on a new axis.
- **Differential testing vs. the `SLOT_BY_SLOT` oracle and native reference** — three existing
  precedents at increasing scope, all good templates: op-level bit-exact comparison against a
  plain eager `INDArray` oracle via a `Compare{EXACT_LONG, EXACT_FLOAT, TOLERANCE}` enum
  (`TritonOrderedReductionCorrectnessTest.assertCompiledMatchesNative`, `:192-231`); graph-level
  comparison against a `SLOT_BY_SLOT` reference with named, *documented* tolerance pairs
  (`DspBufferAliasAccuracyTest.java:74-103` — `EXACT_TOL`/`TRITON_TOL`/`JIT_TOL`, the last one's
  value explained by a comment deriving it from measured cuBLAS tensor-core residuals — new
  `ReplayClass`-level tolerances should be documented the same way, not just asserted); end-to-end
  token-match-rate comparison (`TestDspValidation.testOutputAccuracy`, `:397-466`, `matchRate =
  matches/minLen`, threshold 90% normally / 15% for TF32 configs). Reuse `DspPlanAssertions`
  (`assertNoPhaseContractViolations`/`assertPointersStable`/`assertNoCaptureFailures`/
  `assertFullyReplaying`/`assertPhaseReached`/`assertNoSegmentFailures`/`assertNoFallbacks`, all
  confirmed present and in active use, e.g. `DspGapCaptureExclusionContractTest.java:224-225`,
  `DspLifecycleValidationTest.java:1075-1077`, `TestDspPipelineFacets.java:146-147`).
- **`TestDspConfigurationMatrix` — restored in Phase 0.** AGENTS.md's "Key Regression Test
  Classes" table and `run-dsp-matrix.sh` (`TEST_CLASS="TestDspConfigurationMatrix"`, method
  `testConfiguration`, `:50-66`) both reference this class as the home of the 8-config matrix
  (`SLOT_BY_SLOT_baseline`, `SLOT_BY_SLOT_batchedGemm`, `AUTO_defaults`, `AUTO_frozen`,
  `TRITON_sectionFusion`, `TRITON_compileAll`, `TRITON_frozen_batchedGemm`, `CUDA_GRAPHS_frozen`).
  When this ADR was drafted the class did not exist, so `run-dsp-matrix.sh` could not run. Phase 0
  restored it at `platform-tests/.../autodiff/samediff/TestDspConfigurationMatrix.java`; its first
  CPU run (milestone b83130d7) ran all 8 configs, with the 4 GPU-only configs skipped by design.
  The CUDA run (8/8, 0 skipped) is a Phase 0 gate. Phase 1's new `ReplayClass` coverage plugs into
  this class rather than a new one.
- **Byte-identical Triton output check** — a before/after golden-TTIR-text diff, gated strictly on
  ops `KernelSpecCatalogConsistencyTest` already certifies as KernelSpec-covered (never run against
  an op that isn't covered yet — that would just be comparing two different hand-written paths).
- **Per-backend replay tests** — extend `VulkanKernelEmitterStrictReplayTest`
  (`.../nd4j/backends/VulkanKernelEmitterStrictReplayTest.java:91`) and the OpenVINO analog
  `DspOpenVinoAccuracyTest` (`org.nd4j.autodiff.samediff.dsp.DspOpenVinoAccuracyTest.java:76`,
  which already asserts actual OV compilation occurred, not just a pass-through — the right model
  for "prove LIR actually drove this backend, not a silent legacy fallback") to any op whose
  lowering becomes LIR-driven. New lowering tests join the **existing** mandatory DSP core batch —
  all 11 classes confirmed present: `DspHandleDataModelTest` (`:42`), `DspBufferAliasAccuracyTest`
  (`:89`), `DspHandleTest` (`:55`), `DspLifecycleExhaustiveTest` (`:59`),
  `DspLifecycleValidationTest` (`:119`), `DspFrozenConstantInvariantTest` (`:78`),
  `DspExtInputStalenessTest` (`:55`), `DspSlotLifecycleAuditTest` (`:126`),
  `DspConcurrentPlanSharingTest` (`:55`, `testOutputBufferIsolation` at `:995`),
  `DspCompositeReplayTest` (`:79`), `TestDspShapePrePass` (`:57`) — per AGENTS.md's Required DSP
  Regression Gate, last known green at 1,590 tests / 0 failures. New tests join that suite's
  `-Dtest=` list; they are never run standalone, per the existing "broader batch catches
  cross-test contamination" rule.

---

### 6. Phase 1 increments: mapping onto ADR-0135's I1–I12

**Numbering authority (reconciled 2026-10-11).** ADR-0135's "Phase 1
increments" table is the single source of increment numbers and exit
criteria. Phase 1 agents and milestones use those numbers. The first draft
of this section had its own I1–I12 with different contents, which would have
collided. That draft is kept below only as the type-level detail behind
each ADR-0135 increment. Same two tracks: **KernelSpec track = ADR-0135
I1–I7 + I12**, **LIR track = ADR-0135 I8–I11**. Every increment keeps the
tree compiling and is observe-only.

| ADR-0135 increment | Type-level content from this ADR | Draft row(s) below |
|---|---|---|
| I1 contract fields | `ScalarParamSpec::required`, `KernelAccType`, legacy alias (§1.1). The one sanctioned header touch is `KernelSpec.h`. | draft I1 |
| I2 new `ExprOp`s | No new types. | — |
| I3 legacy families + 47 FUSED codes | No new types. | — |
| I4 CPU-MLIR + MLX legs | `CpuIRBuilder`/MLX leg. | draft I6 |
| I5 Triton/NVRTC/PTX legs | Triton `buildOpTable` leg. | draft I4 |
| I6 Vulkan leg + `VulkanRecipeScalarDefaults.h` | Catalog `all()` enumeration accessor. | draft I5 |
| I7 `RecipeSpecRegistry` + recipe leg | `RecipeSpec`/`RecipeImpl`/registry mirroring `KernelSpecRegistry`'s existing plain-magic-static + mutex-guarded-`Impl` pattern exactly — no `call_once` (§1.3, §1.5 corrects the earlier draft here), the matmul pilot on the LT-epilogue fields, and the recipe leg. | draft I2, I3, I7 |
| I8 LIR core + observe/SEAL hooks | `LirModule`/`LirOp`/`LirValue`/`LirOpKind`, with EXPR/REDUCE delegating to `ExprGraph`/`ReductionTripleSpec` and STRUCTURAL/VIEW/OPAQUE payloads (§1.2). Move `ViewRecipe.h` to `graph/lowering/` here, because the VIEW payload needs it. | draft I8, I9, I12 |
| I9 middle-end passes | `LirPassManager` (§1.2). Draft I10 covered only canonicalize; ADR-0135 I9 needs all five passes. | draft I10 |
| I10 guard-set keys + disagreement counters | Guard keys are a strict superset of Triton's FNV1a disk-key inputs and never include plan-lifetime terms (ADR-0136 §D.1). | — |
| I11 entry-point hooks | No new types. | — |
| I12 `SpecOpParityTest` | No new types. | — |
| **I13 (new — build-time `LegalizationTable` artifact)** | Pure snapshot-based generator + `TargetInfo`/`LegalizeAction`/POD `LegalizationEntry` (§1.5), driven by authored op contracts and existing admitted-build `HAVE_*`/`SD_*` facts. Wire generation into the canonical build and emit immutable rows. Runtime observation reads that artifact; there is no process-init generation. | draft I13 |
| **I14 (new — `LegalizationTable` consistency leg)** | Extend `KernelSpecCatalogConsistencyTest` with the generated-vs-live diff leg (§1.5). | draft I14 |
| **I15 (new — Metal `Schedule` construction path)** | `Schedule`'s builder gains a `forMetal()`-profile case (§1.7); `#ifdef SD_METAL`-gated gtest construction test. | draft I15 |

**Proposed for ADR-0135 (§8 edit 18):** rows I13-I15 are new relative to ADR-0135's own I1-I12
table, which is the numbering authority. They did not exist when that table was drafted, because
decisions 2 and 4 (§7) postdate it.

**Moved out of Phase 1:** draft I11 (StableHLO builds and interprets a 1-op
`LirModule`). It is the first real *consumer* of LIR, and Phase 1 is
observe-only, so it becomes the first step of ADR-0135 Phase 3. Its exit
criterion carries over unchanged: byte-identical HLO and an unchanged
TPU/PJRT suite.

#### Draft increment list (superseded numbering; content referenced above)

| # | Track | Work item | Exit criteria |
|---|---|---|---|
| **I1** | KernelSpec | Extend `KernelSpec.h`: add `required` to `ScalarParamSpec`, an explicit `AccT`/accumulator-policy concept to `KernelSpec` (closing the gap found — none exists today), a legacy-alias key for ops whose Java `opName` differs from the C++ name. One sanctioned header touch (`KernelSpec.h`), accepted deliberately. | Compiles; `KernelSpecCatalogConsistencyTest` still green; new fields default to current implicit behavior (zero behavior change). |
| **I2** | KernelSpec | Add `RecipeSpec.h`/`.cpp` + `RecipeSpecRegistry` (§1.3), using `std::call_once` from day one. Zero consumers. | Compiles; new `RecipeSpecRegistryTest` (register/find/duplicate-rejection) passes. |
| **I3** | KernelSpec | Author one `RecipeSpec` pilot for `matmul`, reusing the existing LT-epilogue fields (`SlotFlags::ltEpilogueType`/`ltEpilogueBiasSourceIdx`, `NativeDynamicShapePlan.h:403-411`) as the epilogue hook. | `RecipeSpecMatmulPilotTest` validates the spec structurally; zero runtime wiring. |
| **I4** | KernelSpec | Add the Triton `buildOpTable` leg to `KernelSpecCatalogConsistencyTest`. | Passes, or documents genuine gaps explicitly (no silent skip). |
| **I5** | KernelSpec | Add the Vulkan descriptor-hash catalog leg (requires a small `all()`-style enumeration accessor on `VulkanKernelEmitterCatalog`, not a behavior change). | Same as I4. |
| **I6** | KernelSpec | Add the `CpuIRBuilder`/MLX leg. | Same as I4. |
| **I7** | KernelSpec | Add the `RecipeSpecRegistry` leg — cross-check `RecipeSpec` names against the 5 structural backends' hand-written op lists (read-only enumeration). | Same as I4. |
| **I8** | LIR | Add `LirModule`/`LirOp`/`LirValue`/`LirOpKind` (§1.2), with `EXPR`/`REDUCE` delegating to the *existing* `ExprGraph`/`ReductionTripleSpec` — no new math. | Compiles; `LirModuleConstructionTest` builds a trivial 2-op module from a `KernelSpec` pilot and dumps it. |
| **I9** | LIR | Wire `STRUCTURAL`/`VIEW`/`OPAQUE` payloads to `RecipeSpec` (I2/I3) and `ViewRecipe` (I12). | Compiles; the construction test extends to all 5 op kinds. |
| **I10** | LIR | Add `LirPassManager` + one pass only (canonicalize/dead-value elimination — lowest risk). | `LirCanonicalizePassTest`; zero behavior change, since nothing yet consumes `LirModule` output in a real compile path. |
| **I11** | LIR | Wire exactly **one** real consumer: refactor `StableHloGraphLowering`'s direct `ExprGraph` interpretation (`StableHloGraphLowering.cpp:197-234`) to build a 1-op `LirModule` wrapping the same `ExprGraph` and interpret that instead — a transparent refactor, not a new code path. | Full TPU/PJRT test suite unchanged (byte-identical HLO output). This is the first real integration point and the lowest-risk one: single existing consumer, already-correct reference semantics, and it is what makes the Section 5 differential/golden tests meaningful for the first time against a live backend. |
| **I12** | KernelSpec | Move `ViewRecipe.h` from `graph/gpu/` to `graph/lowering/` (or beside `RecipeSpec.h`), updating its one real consumer's include path. | Compiles; zero behavior change; confirms the type was already backend-neutral. |
| **I13** | Build-time | Add the pure snapshot-based generator and `TargetInfo.h` types (§1.5); execute through canonical build dependencies and compile immutable generated rows. Runtime `actionFor()` has no admission consumers yet and never generates the table. | `platform-tests` verifies deterministic artifact regeneration, admitted-target coverage and zero runtime generation. CPU/CUDA plus backend-specific CI builds exercise the actual artifact dependency. |
| **I14** | Build-time | Add the artifact-vs-live-contract diff leg to `KernelSpecCatalogConsistencyTest` (§1.5). Regeneration is test-only; compare with the actual I13 build artifact. | Missing/stale rows, lost aliases and backend-fact disagreements fail in Phase 1. Same-call determinism alone is not a freshness gate. |
| **I15** | Metal | `Schedule`'s construction path gains a `forMetal()`-profile case (§1.7); `metal.recorderAvailable` stays `false` (no admission change). | Compiles everywhere (no-op off Apple). `#ifdef SD_METAL`-gated gtest construction test, mirroring `IslandCapturePolicyTests.cpp`'s synthetic-slot pattern but linking the real `impl/IslandCapturePolicy.cpp` rather than an inline copy, passes on macOS CI (`test-metal` Maven profile / `@Tag(TagNames.METAL)` for the Java-visible assertions it feeds). Zero behavior change on Linux/CUDA. |

---

### 7. Open decisions — DECIDED 2026-10-11

User decisions, which supersede the recommendations this document originally made:

1. **`RecipeSpec` epilogue → cross-reference by `descriptorHash`.** Accepted as recommended; no
   change from §1.3.
2. **`LegalizationTable` → build time, not process init.** Process-init cost scales with ops ×
   backends and is paid on every startup. Generate the table at build time, from op-codegen plus
   per-build backend metadata — the backends/targets this build actually admitted through CMake.
   Also clean up the registry synchronization. Designed in the rewritten §1.5.
3. **Shared emitter → an emitter DSL translated per backend, not a shared interpreter class.** The
   single op definition is the ADR-0116 kernel-expression DSL; each backend owns its own
   translator into its own emitter dialect. Designed in the rewritten §1.6.
4. **Metal/MLX `Schedule` wiring → in Phase 1.** Requires the dedicated read of
   `MTLIndirectCommandBuffer`/`MetalReplayHandle`, done for this revision. Designed in §1.7's new
   Metal subsection; validation venue is macOS CI.
5. **Unify plan lifecycle and array/buffer ownership across all lowering backends, not just op
   definitions.** Designed in ADR-0139; this document's types (§1.2, §1.7, §1.8, §1.9) are written
   as consumers of that model, not a competing one.

Items 2-4 replace §1.5, §1.6, §1.7, and §6 wherever the original recommendation below conflicts.
Item 5 is owned by ADR-0139; this document only adds hand-off points (§1.8, §1.9, and the
"Relationship to other ADRs" section below). Item 1 required no change.

**What was originally recommended, and why the decision differs — kept short, for the record:**

- **Item 2** originally recommended process-init computation, partly justified by treating
  `KernelSpecRegistry`'s plain function-local statics as an unsafe pattern needing a `call_once`
  fix. That justification does not hold: `-fno-threadsafe-statics` is not set in this build and is
  explicitly forbidden (`CompilerFlags.cmake:27-33,301-308`), so no such bug exists (§1.5's
  corrected inventory). The decision to move to build-time generation stands independent of that
  — it was motivated by startup cost scaling with the build's ops × backends product, not by a
  synchronization defect.
- **Item 3** originally recommended one shared C++ interpreter class with per-IR-family emit
  hooks (`KernelExprMlirEmitter.h`'s existing `MlirEmitPolicy` shape), reasoning that independent
  interpreters would "just relocate today's duplication." The decision is that per-backend
  ownership of the translation step is the point: duplication across backends is removed by
  sharing the *DSL* (one `ExprGraph` per op), not by sharing *interpreter code* (§1.6).
- **Item 4** originally recommended deferring Metal/MLX because this document's first pass had
  not read `MetalReplayHandle`/`IslandCapturePolicy::forMetal()`. That read is done (§1.7);
  deferring further was no longer justified once the research existed.

---

### 8. Proposed edits to ADR-0135

**Applied to ADR-0135 on 2026-10-11** (Phase 0 status, §0.6, §11, §12 and the
citation-corrections paragraph after the Phase 0 table). Item 15's AGENTS.md
correction is still pending: the matrix-restoration agent is recreating the
class, and AGENTS.md is edited only with the user's approval.

1. **§Phase 5 (ARG_REFRESH/BYTE_COPY framing):** add an explicit citation of the backend-agnostic
   generation-counter gate (`NativeDynamicShapePlan.h:1352-1376`,
   `needsArgRefresh`/`markArgsStale`/`markArgsCurrent`) that sits underneath both Triton's
   `ARG_REFRESH` and Vulkan's `BYTE_COPY` — the current text describes them as independent
   backend-local mechanisms without naming the shared primitive they both sit on.
2. **Push-constants/runtime-params "Phase 7" framing:** reclassify. Both the frozen push-constant
   path (`VulkanReplayHandle.cpp:640-644`) and the genuinely-dynamic runtime-params storage buffer
   (`VulkanSegmentRecorder.cpp:22009-22034`) are implemented today, not future work. They are
   existing primitives to formalize into `BindingTable`, not a gap to fill.
3. **`buildSegments()` location:** cited against `NativeDynamicShapePlan_segments.cpp`; it is
   actually defined in `NativeDynamicShapePlan.cpp:9980`.
4. **`detectFrozenConstants()` location:** actually defined in
   `NativeDynamicShapePlan_slotexec.cpp:1606`, not where currently cited.
5. **`COMPILE_VIOLATION`/validation-failure conflation:** these are two distinct mechanisms — the
   segment-audit hard-fail (`NativeDynamicShapePlan_segments.cpp:1531`, tag string
   `"VALIDATION FAILURE"`) and the separate, non-throwing `recordMidExecutionCompile()` counter
   (`NativeDynamicShapePlan.cpp:6462-6465`, tag string `"COMPILE_VIOLATION"`). Split into two named
   mechanisms in the text.
6. **"IslandCapturePolicy's only caller is a HIP scaffold":** false as of this reading — there is
   **no** non-test caller for *any* backend, CUDA included. Correct to "fully unwired, zero
   production callers."
7. **`ARG_REFRESH`/`BYTE_COPY`/`REBUILD`/`BACKEND_HANDLE`/`DIRECT` presented as new:** present them
   explicitly as a renaming/formalization of the existing `SegmentExecOutcome` enum and
   `SegmentPhase` sealed sub-kinds (`DspSegmentLifecycle.h`), to avoid implying a second, competing
   taxonomy is being introduced alongside the first.
8. **ADR-0115 tier count:** any "two tiers" language for the Vulkan disk cache should read three
   (Tier 0 = DSP plan bytes, backend-agnostic; Tier 1 = `VulkanSpirvDiskCache`, content-addressed;
   Tier 2 = `VkPipelineCache` blob, device-identity-keyed), per ADR-0115's actual text.
9. **"No emitter or kernel is removed, ever" attribution:** this phrasing is ADR-0116's paraphrase
   of two separate ADR-0113 bullets ("No backend is removed... source-collapse, not a capability
   cut" and "No hand-optimized kernel is deleted."). Cite the two real bullets when quoting
   ADR-0113 directly.
10. **"Deopt" terminology:** not present in ADR-0061 or current code. Add a footnote wherever used
    that it is this design's informal label for `PlanLifecycle::unseal()`/
    `SegmentLifecycle::invalidateForRebuild()`, not a literal enum value.
11. **`MLIREngine::compileToSPIRV` Phase-0 status:** the status table marks this "declared in
    `MLIREngine.h`, goes with next header batch." It is already fully removed (zero occurrences).
    Mark this item Done.
12. **Drifted file:line citations to batch-correct:** `MLIREngine.cpp` rsqrt (`:1776` →
    `:1709-1713`); NVRTC admission/dtype-check (`:189`/`:320` → `:285`/`:417`); OpenVINO
    `computeIslandTopologyHash` definition/call site (`:1093-1160`/`:3764` → `:1131`/`:3820`);
    OpenVINO gelu/round (`:1412`/`:1430-1433` → `:1661-1662`/`:1679-1683`); Hexagon
    `resolveKernelBuffers` (`:381-421` → `:97-142`); Vulkan `ROUND` (`:3798`/`:5444` →
    `:3982-3986`); Vulkan `VkDeviceAddress` baking (`:20795-20818` → `:20872-20899`).
13. **`platform/pjrt/*` path:** does not exist. The real PJRT code is at
    `graph/tpu/PjrtClientManager.{h,cpp}` and `external/pjrt/pjrt_c_api.h`.
14. **`*NNAPI*GraphBackend*` naming:** the real file is `graph/cpu/NnapiGraphBackend.{h,cpp}`.
15. **`TestDspConfigurationMatrix` — resolved.** This class was missing when this ADR was drafted.
    Phase 0 restored it, so `run-dsp-matrix.sh`'s `TestDspConfigurationMatrix#testConfiguration`
    target and AGENTS.md's "Key Regression Test Classes" row are both accurate again. ADR-0135's
    Phase 0 text has been updated to match. No further edit is needed.
16. **§0.4.1/§0.7 "one `ExprGraph` interpreter per IR family" framing (decision 3):** replace with
    "N independent backend-owned translators from one shared `ExprGraph` DSL" — there is no shared
    interpreter class; see the rewritten ADR-0137 §1.6 for the per-lane DSL table and translation
    contract.
17. **Per-backend "moves as follows" bullets' interpreter language (decision 3):** correct the
    Triton/Vulkan bullets' "the MLIR-family interpreter... byte-identical" and "deleted after
    parity" phrasing to name each backend's own translator (TTIR for Triton, linalg+arith for
    Vulkan/CPU-MLIR) rather than implying a single shared class both backends plug into.
18. **Phase 1 increments table — add I13/I14/I15 (decisions 2 and 4):** this document's §6 now
    includes three new increments (build-time `LegalizationTable` generator-function groundwork;
    its `KernelSpecCatalogConsistencyTest` diff leg; `Schedule`'s `forMetal()` construction path).
    ADR-0135's own increment table is the numbering authority and needs matching rows added, with
    the exit-criteria wording used in ADR-0137 §6's draft increment list.
19. **`LegalizationTable` generation timing (§0.4, read earlier in this ADR's drafting, not
    re-verified against the current tree in this revision):** if that section's prose leaves the
    generation timing unspecified or implies process-init, make it explicit that generation is
    build-time (ADR-0137 §1.5), with process-init retained only as Phase 1's observe-only
    stand-in for the not-yet-built generator binary.
20. **`-fno-threadsafe-statics` downstream implications — no ADR-0135 change needed, recorded for
    traceability.** ADR-0135's own Phase 1 integration facts section already correctly states the
    flag is unset and that `OpCategoryTable.h`/`TritonIRBuilder.cpp`'s comments claiming otherwise
    are stale. This was independently re-confirmed this session via direct read of
    `CompilerFlags.cmake:27-33,301-308`. This item records that an earlier draft of ADR-0137 §1.3
    had briefly disagreed with ADR-0135 on this exact point (claiming `KernelSpecRegistry` needed
    a `call_once` fix) and has since been corrected (§1.3, §1.5) — ADR-0135 was right the first
    time.

---

## Consequences

- Phase 1 (§6) adds types and tests only; no execution path changes, so the risk profile of
  adopting this ADR is the same as any other header-plus-test addition — the only sanctioned
  header edit is `KernelSpec.h` in I1.
- `RecipeSpec` is new surface with no runtime consumer until a Phase 2+ increment wires a real
  backend to it; its value in Phase 1 is purely as a typed description layer other work (matmul
  epilogue fusion, structural-op legalization) can build on without re-deriving operand-role
  conventions per backend.
- Promoting `ViewRecipe` out of `graph/gpu/` and formalizing `IslandCapturePolicy` as the
  `Schedule` builder's stage-1 boundary pass gives two currently-unwired primitives a real caller
  for the first time. (Caveat, ADR-0139 §4: `IslandCapturePolicyTests.cpp` tests an inline copy
  rather than the production implementation, so `IslandCapturePolicy`'s test coverage must be
  re-pointed before this claim holds for it.) — this is the highest-leverage, lowest-risk part of the whole
  plan, since both types already pass their existing unit tests under the shapes this ADR assigns
  them.
- Naming `ReplayClass` after the existing `SegmentExecOutcome`/`SegmentPhase` vocabulary (rather
  than inventing parallel terms) means every future diagnostic, benchmark report, and test
  assertion can keep using today's `DSP_DIAG`/`DspPlanAssertions` vocabulary unchanged.
- The TPU backend (`StableHloGraphLowering`) goes from "the one backend that happens to already
  work this way" to "the reference implementation and first real LIR consumer" (I11) — this is
  deliberately the least risky place to prove the shared IR round-trips correctly before any
  performance-sensitive backend (Triton, Vulkan) is touched.
- Correcting the `-fno-threadsafe-statics` premise (§1.3, §1.5) removes a previously-asserted
  justification for `RecipeSpecRegistry`'s synchronization choice without changing the choice
  itself — the `KernelSpecRegistry` pattern it copies was already correct.
- Decision 3 means Phase 2+ Triton/Vulkan/CPU-MLIR/NVRTC-PTX/OpenVINO legs each own their
  translator's code and tests; no new shared interpreter class, policy struct, or hook table is
  introduced anywhere in this plan.
- Decision 4 means Metal's `Schedule` participation is typed and tested (gated, macOS-only) in
  Phase 1 rather than discovered as a gap when a later phase tries to build on `Schedule`; it does
  not change Metal's `recorderAvailable=false` admission gap, which stays closed until Phase 2.

## Relationship to other ADRs

- **Formalizes ADR-0135** ("Staged Lowering Pipeline and DSP Plan Integration") into concrete
  types, verified integration points, and a concretized increment plan. Proposed corrections to
  ADR-0135 are listed in §8 rather than applied to that document.
- **Builds on ADR-0116** ("Kernel Expression DSL for the Emitter Lane") — `KernelExpr`'s
  `ExprGraph` becomes LIR's `EXPR`/`REDUCE` payload type unchanged; this ADR does not modify
  `KernelExpr.h`.
- **Extends ADR-0113** ("Single-Source Op Definition and System-Wide Source Collapse") — `RecipeSpec`
  is the structural-kernel counterpart to the elementwise/reduction collapse ADR-0113 already
  covers via `KernelSpec`; no backend and no hand-optimized kernel is removed by this ADR, per
  ADR-0113's own two bullets (§8 edit 9).
- **Depends on ADR-0115** ("Vulkan SPIR-V and Pipeline Disk Cache") for the Tier 1/Tier 2
  `ArtifactStore` model generalized in §1.8/§1.10.
- **Does not modify ADR-0117** ("Triton AMD Lowering for ZLUDA-AMD DSP Dispatch") — AMD HSACO
  linking stays exactly as implemented; it is out of scope for a lowering-pipeline design and
  remains pending real-hardware burn-in independent of this work.
- **Supersedes ADR-0061's `ExecutionPhase` prose where it conflicts with the current
  `PlanLifecycle`/`SegmentPhase` state machine** (`DspGraphTypes.h`, `DspSegmentLifecycle.h`) — this
  ADR treats the latter as authoritative per §1.9.
- **Assumes, without asserting, a future ADR-0136** ("Triton Lane Preservation and Performance
  Contract") covering Triton-specific performance regressions; this document's Triton claims are
  limited to its existing, verified binding/view/replay mechanism (§1.7, §2), which it treats as a
  reference implementation to extract, not to rewrite.
- **Assumes ADR-0138 carries ADR-0135's Phase 2-7 increment plan in full depth** — this document's
  §6 covers Phase 1 only; referenced by name, not duplicated here.
- **Hands off plan-lifecycle and array/buffer ownership modeling to ADR-0139** — every owning type
  this document defines (`LirModule`, `RecipeSpec`/`RecipeSpecRegistry`, `ViewRecipe`, `Schedule`/
  `Unit`, the ownership table in §1.8) is written as a consumer of ADR-0139's single ownership/
  lifecycle model, not a second one. The concrete hand-off points are the anchors §1.8/§1.9
  already cite directly: `GraphSegment` (`NativeDynamicShapePlan.h`), the `ArtifactStore` three
  tiers (§1.10, depends on ADR-0115), and `PlanLifecycle`/`SegmentPhase` (`DspGraphTypes.h`,
  `DspSegmentLifecycle.h`) — ADR-0139 is the single place these get a unified ownership-enum and
  lifetime/coherence rule set; this document does not define a competing one.
