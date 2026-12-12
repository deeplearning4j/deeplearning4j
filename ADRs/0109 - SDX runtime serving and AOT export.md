# ADR 0109: SDX runtime, serving and AOT export

## Status

Consolidated 2026-12-11 from the ADRs listed below. Each section states the former status of the ADR
it came from. The pre-consolidation originals are in git history at commit aafc8b26e8
(`git show "aafc8b26e8:ADRs/<original file name>"`).

## Consolidated ADRs

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0073 | DSP Self-Contained Runtime SDK and SDZ Deployment | Accepted |
| ADR-0074 | SDX Runtime Serving Protocol (REST + gRPC) | Accepted |
| ADR-0109 | Multi-Platform AOT Export of the Java LLM Stack (SDX) | Implemented (linux-x86_64 cpu first; other platforms wired progressively). |
| ADR-0114 | Op Definition Resolver and AOT Generation — Specification | Deferred — north-star concept, parked for later revisit (2026-07-13). |

## Reading guide

The self-contained runtime SDK, its serving protocol, multi-platform AOT export, and the op definition
resolver that AOT generation uses.

## 1. DSP Self-Contained Runtime SDK and SDZ Deployment (ADR-0073)

**Former status:** Accepted. M1, M3 and the source-SDZ target cache are implemented; M2 and M4 remain. Supersedes `DSP_SELF_CONTAINED_DEPLOYMENT_RFC.md`, `DSP_ARCHITECTURE_OVERVIEW.md`, `DSP_CPU_BACKEND_READINESS.md` and `libnd4j/include/dsp/runtime/README.md`.

Deployment lacked a native ABI free of Java graph construction, direct `.sdz`/`.sdnb` loading and uniform backend policy. The decision is a C runtime SDK with SDZ-first loading; `.sdz` is the only public model contract.

### Model input (ADR-0073 section 1)

- The runtime loads `.sdz` and `.sdnb` directly. `sdxLoadBundle(...)` also accepts legacy `.dspb`; new tooling never produces DSPB.
- Enriched SDZ files embed private target objects under `META-INF/sdx-cache/`. The accelerator runtime never compiles target metadata and never falls back on-device.

### C ABI and execution (ADR-0073 sections 2, 3, 8)

- Header `libnd4j/include/dsp/runtime/dsp_runtime_c.h`: opaque handles, fixed `SDX_RUNTIME_ABI_VERSION`, `struct_size` checks, no STL types.
- `sdxRun` binds one tensor per external input (constants, variables, placeholders), positionally in plan order.
- The runtime wraps `loadModelFromFile`, `compileModelPlan`, `setPlanGraphExecutionMode` and `executeDynamicShapePlan`, so C and C++ share one engine.
- `sdx_execution_report_t` reports applied backend, status, fallback marker, duration, plan phase (0 SLOT_BY_SLOT/warmup, 1 SHAPES_FROZEN, 2 REPLAYING, 3 REPLAY_BLOCKED) and execution count.

### Backend policy and GPU tensors (ADR-0073 sections 4, 5)

- `AUTO` order: macOS/iOS arm64 `MLX -> oneDNN -> ACL -> NNAPI -> ARM_HYBRID -> MLIR CPU -> slot`; Android arm64 `NNAPI -> ACL -> ARM_HYBRID -> MLIR CPU -> slot`; Linux/Windows NVIDIA `TRITON -> NVRTC -> PTX -> CUDA graphs/slot`; Linux AMD `TRITON (AMD) -> fallback`; Intel CPU `oneDNN Graph -> MLIR CPU -> slot`; Intel GPU `TRITON (Intel) -> fallback`.
- Forced modes are strict (`strict_backend`) or fallback-allowed. Each `sdxRun` takes one `device_id` for all GPU tensors and rejects mixed CUDA and AMD tensors.

### Packaging (ADR-0073 sections 6, 7, 7a)

- `DEFLATE` entries need `HAVE_ZLIB`; without it, load fails with an explicit error. ZIP64 loads; the reader is in-memory.
- `-DSD_BUILD_SDX_STANDALONE=ON` (Maven `-Dlibnd4j.sdx.standalone=ON`) builds a JVM-free `libsdx_cpu.so` / `libsdx_cuda.so` exporting only `sdx*` symbols. Default builds keep it OFF.
- Staging emits `.aar` (Android) and `.xcframework` (Apple, when `xcodebuild` is available).

### Plan and target cache (ADR-0073 sections 9, 10)

- Plan bytes persist under `~/.kompile/cache/dsp/dsp_plan_cache/`.
- A change in compiler version, command fingerprint, target profile, quantization, tokenizer, generation config or cache-key property creates a new target object. Applications never parse a provider extension.
- Tensor G3 Q4 calibration is generated after SDZ identity and final operation names exist. The accelerator accepts only that metadata and fails closed when it is absent or invalid.

**Implementation state:** M1 implemented (C ABI, SDZ/SDNB loading, lifecycle, SDK staging). M3 mostly implemented; enabling standalone in release CI remains. M4 partial: `SdxCApiEndToEndTest` runs the C ABI against a real `.sdz`. Enriched SDZ embedding is implemented.
**Open work:** M2 segment-level capability checks and richer fallback reasons (`used_fallback` is a boolean today); M4 forced-mode conformance matrix across backends; the AMD path depends on GPU runtime plumbing in the build and deploy environment.

## 2. SDX Runtime Serving Protocol (REST + gRPC) (ADR-0074)

**Former status:** Accepted.

Serving must keep dtype and shape semantics from `dsp_runtime_c.h`. The runtime ABI needs caller-provided outputs, so requests carry output specs. The decision is a dual protocol over one execution core.

### gRPC as the primary typed protocol (ADR-0074 decision 1)

- Contract `libnd4j/include/dsp/runtime/bindings/python/sdx_serving.proto`; tensors carry `bytes data`, `repeated int64 shape` and `int32 dtype`.
- `RunRequest` requires `TensorSpec` outputs. `ExecutionReport` mirrors `sdx_execution_report_t`. The default max message size must exceed the 4 MiB gRPC default.

### REST with binary NPZ and JSON control (ADR-0074 decision 2)

- `POST /v1/models/{model_id}:run-npz` takes and returns NPZ. Headers: `X-SDX-Input-Order`, `X-SDX-Output-Specs`, `X-SDX-Execution-Report` (JSON).
- `POST /v1/models/{model_id}:run` takes JSON/base64 tensors for small or debugging workloads.

### Single execution core (ADR-0074 decision 3)

- Both transports share `sdx_tensor_transport.py` and `sdx_sdk_runner.py`, with one load, create, execute, unload lifecycle.
- Tradeoffs: outputs are required per run; NPZ needs NumPy-compatible clients; gRPC clients manage message size.

**Implementation state:** the source lists implementing files under `libnd4j/include/dsp/runtime/bindings/python/` and states no milestone status.

## 3. Multi-Platform AOT Export of the Java LLM Stack (SDX) (ADR-0109)

**Former status:** Implemented (linux-x86_64 cpu first; other platforms wired progressively).

The JVM-free C runtime covers graph execution only. samediff-llm generation, GGUF import and tokenizers stay JVM-only. The decision is to AOT-compile that stack with GraalVM native-image and ship it per platform as an SDX release asset. The decision text names `sdx-llm-aot-<platform>-<variant>.zip`; the packaging section names `sdx-aot-<version>-<javacpp.platform>-<variant>-aot.zip`.

### Artifacts and platform matrix (ADR-0109 decision)

- Module `nd4j/sdx-aot` (profile `sdx-aot`, `-Pnative`) yields `bin/sdx-llm` (`generate`, `import` GGUF to SDZ, `tokenize`, `info`) and `lib/libsdx_llm.{so,dylib,dll}`, which exports the `sdxLlm*` ABI in `nd4j/sdx-aot/include/sdx_llm_c.h`.
- Both wrap `SdxLlmCore`. Options cross the ABI as JSON parsed with the Jackson tree API only.
- Targets: linux-x86_64, linux-arm64, windows-x86_64, macos-x86_64, macos-arm64. CUDA (`-Psdx-aot-cuda`) is phase 2 and untested. Android and iOS are out of scope.

### Native Image configuration (ADR-0109 decision)

- Resource bundling goes through `resource-config.json` only; `-H:IncludeResources` in properties files was observed not to apply.
- Native libraries are side-loaded: `-H:ExcludeResources=.*\.(so|so\..*|dylib|dll|a|lib)$` keeps them out of the image. `SdxNativeLibs.bootstrap()` resolves `SDX_NATIVE_LIB_DIR`, then `<binary-dir>/lib`, `<binary-dir>/../lib` and `~/.javacpp/cache`.
- Every reflectively reached class must be listed in its owning module's native-image metadata. `SameDiff.dup()` shards need nd4j-api `serialization-config.json`.

### Build and packaging (ADR-0109 decision)

- `-Pnative` is the single AOT switch; `-Pcuda` composes for the CUDA variant.
- The toolchain MUST be a distro gcc. A linuxbrew gcc makes the CUDA driver fail to dlopen `libnvidia-ptxjitcompiler.so.1` (error 221). Override with `-Djavacpp.platform.compiler=/usr/bin/x86_64-redhat-linux-gcc`.
- AOT zips are separate release assets, not folded into SDK zips.

**Implementation state:** implemented for linux-x86_64 cpu. Side-loading cut each image from 1.4 GB to 252 MB. The CI smoke test covers CLI startup only.
**Open work:** a model-based `generate` smoke test with a small GGUF fixture; CUDA images after CPU validation; other platform workflows adopt the AOT step; `ATTACH_THREAD` (v2); kompile image-tuning flags not yet evaluated; new reflectively reached classes must land in module metadata.
**Rejected alternatives:** embedding natives in the image (1.4 GB per image); folding AOT zips into SDK zips.

## 4. Op Definition Resolver and AOT Generation — Specification (ADR-0114)

**Former status:** Deferred on 2026-07-13 as a north-star concept, kept as a buildable blueprint. The committed direction is build-time generation with AOT materialization. Related to ADR-0113.

Each op × engine cell needs exactly one provider. The spec defines a pure resolver and an AOT generator built from one op-spec. Precedence (generic fallback plus per-backend override) is already implemented by `KernelDispatchHelper`.

### Op-spec and present-set (Sections 1-3)

- `OpSpec` is the single source. `opNum` is authored, never generated or renumbered (serialized-model ABI).
- `compute` is `Functor`, `Composition` or `TraitOnly`; `TraitOnly` must have a mappable trait.
- Present-set: `EnabledEngines` from build flags (`HAVE_TRITON`, `HAVE_CUDNN`, `HAVE_MKLDNN`, `HAVE_MLIR`, `HAVE_MLX`, `HELPERS_*`, chip), plus `ArtifactIndex`. Runtime `supportsOp` is deferred.
- Discovery proposes, the spec confirms. The build fails on drift between declared and present artifacts.

### Resolution (Section 4)

- Each cell gets exactly one provider: `HAND_OVERRIDE`, `TRAIT_EMITTER`, `GENERIC_ENGINE`, `COMPOSITION` or `ABSENT(reason)`.
- Precedence is fixed: `HAND_OVERRIDE` > `TRAIT_EMITTER` > `GENERIC_ENGINE`/`COMPOSITION` > `ABSENT`.
- `genericHostable` is true only for `CPU` and `CUDA`.
- An op is COVERED when every floor engine has a non-`ABSENT` provider. A floor gap is a build error unless the op is flagged `partial`.

### Pipeline and artifacts (Sections 5-6)

The pipeline runs at build time in `buildnativeoperations.sh`, reusing op-codegen `generate.sh`. It loads, indexes, resolves, checks invariants, emits sorted by `opNum`, and writes a file only when its content changes. Outputs are registration and type-instantiation TUs, `resolution-manifest.json`, and an obligation report.

### Invariants (Section 7)

I1 determinism; I2 totality; I3 floor coverage; I4 build equals runtime, asserted by test; I5 `opNum` stability; I6 the resolver never narrows types; I7 fixed precedence; I8 every `ABSENT` carries a reason and manifest diffs gate CI.

### Observe-only bootstrap (Section 10)

Phase 0 is report-only: it emits the manifest and obligation report, with no registrations and no op edits. Where the manifest disagrees with the tree, the model is wrong and the spec is fixed. `emit` is enabled only after the manifest matches CPU and CUDA builds, first for one elementwise pilot family, compared byte-for-byte with the hand-written registrations.

**Implementation state:** Design only. No op is migrated and no existing file is changed.

**Open work:** discovery-versus-declaration policy per lane; engines beyond CPU and CUDA that are `genericHostable`; composition materialization; `opNum` allocation authority and append-only registry; runtime JIT boundary in `DynamicShapePlanCompiler::compile()`; variant and dynamic-shape ops (`OP_TRAIT_VALUE_DEPENDENT_SHAPE`); manifest-diff gate policy; a data-movement emitter category.

**Rejected alternatives:** "Compiler-IR versus template-library" as an either-or fork, which the source calls false (libnd4j runs a hybrid). Runtime JIT as the committed generation path; it is the fast lane, constrained by I4.

## Legacy anchor index

Source code cites the ADRs consolidated here by number only; no anchored citations exist.
