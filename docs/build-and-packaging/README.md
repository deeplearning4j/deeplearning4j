# Build, packaging and platform support developer reference

Detail for [ADR 0183](../../ADRs/0183%20-%20Build%20packaging%20and%20platform%20support.md). Read the ADR first: it states the idea, the main decisions and how they are
implemented. These files hold what a developer needs when working inside the area: the rules and invariants,
the contracts, the named types and files, the per-case decisions, the implementation state and the open work.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0183 | Native link and runtime-packaging contracts | Implemented in the working tree (2026-11-18); not configured, built or run. |
| ADR-0121 | Native BLAS API package ownership | Implemented in source; remote build and Javadoc qualification pending. |
| ADR-0120 | Canonical full Maven repository assembly | Implemented; full GitHub Actions qualification and release approval pending. |
| ADR-0007 | Nd4j Classifiers | Accepted |
| ADR-0091 | LlamaCpp, OneDNN, and cuDNN Backend Classifiers | Partially superseded by ADR-0112 (LlamaCpp Platform Removal and Native Parity). |
| ADR-0124 | CUDA compute profiles | Accepted (2026-09-30). |
| ADR-0041 | CUDA Architecture Target Reduction | Proposed. |
| ADR-0046 | CUDA Macro Standardization | Proposed |
| ADR-0042 | Android NDK Migration from r21d to r27d | Proposed |
| ADR-0045 | Android Cross-Compilation Toolchain Modernization | Proposed |
| ADR-0099 | GraalVM Native Image Support | Implemented |
| ADR-0016 | Java 9+ Support | Discussion |
| ADR-0038 | Namespace Migration from org.deeplearning4j to org.eclipse.deeplearning4j | Superseded by ADR-0036 (in this document). |
| ADR-0036 | Migrate Project Namespaces to org.eclipse.deeplearning4j using OpenRewrite | Proposed |

## Native link and runtime-packaging contracts (ADR-0183)

**Former status:** Implemented in the working tree (2026-11-18); not configured, built or run. Not amended: ADR-0135 does not cover linking.

Five defects hid one another: a directory-scanning partial link, contract scripts run by nothing, PATH patchelf in tests versus a pinned download in production, contains-matches for RUNPATH and identity, and an SDX ZLUDA target staged without patchelf. The decision makes each one exact and single-sourced.

### Decision 1. PartialLinking uses the normal link's object list

- `sd_create_library_with_partial_linking` (`libnd4j/cmake/PartialLinking.cmake`) writes `objects.rsp` from `$<TARGET_OBJECTS:...>` via `file(GENERATE)`. The link script reads only that file, fails when it is missing or empty, and never scans `CMakeFiles/<object library>.dir`.
- Object order becomes `$<TARGET_OBJECTS>` source order. This changes only the `SD_GCC_FUNCTRACE` + `SD_CUDA` build.

### Decision 2. Contract scripts run through the platform-tests harness

- `CmakeScriptContractTest` runs each `libnd4j/cmake/tests/*ContractTest.cmake` with `cmake -P` and its registered arguments. A case passes only on exit code 0 and the marker `message(STATUS "... contract passed")`; an early `return()` fails.
- A missing tool fails and never skips. `everyContractScriptHasACase` requires the script files on disk to equal the case list.

### Decision 3. Packaging tools resolve through the pinned production path, never PATH

- `libnd4j/cmake/PatchelfResolution.cmake` is the one definition. Order: explicit executable, then `DL4J_ZLUDA_PATCHELF`, then the SHA256-verified pinned download. A source that is set but wrong fails and never falls through.
- `dl4j_patchelf_select_source` is the only place the order is written. `dl4j_patchelf_pinned_host` and `dl4j_elf_packaging_host()` (`ElfPackagingHost.cmake`) are each defined once.
- Linux x86_64 registers both patchelf contracts; Linux aarch64 only with an explicit patchelf; macOS and Windows never. `SharedRuntimeAliasContractTest.cmake` has no skip branch.
- Every `zluda-amd` producer (`CudaConfiguration.cmake`, `BuildSDX.cmake`) passes `-DPATCHELF_EXECUTABLE`; SDX never resolves patchelf itself.
- A contract never substitutes a host tool for a pinned production tool.

### Decision 4. RUNPATH and identity checks are exact

- DT_RUNPATH must be exactly `$ORIGIN`, and `patchelf --print-rpath` uses `STREQUAL "$ORIGIN"`. Identity checks stay exact. A check that passes for a superset of the intended value is a contract defect.

**Implementation state:** Implemented in the working tree; not configured, built or run. The first `CmakeScriptContractTest` run is the proof.

**Open work:** Add the response file as a file-level `DEPENDS`, since objects recompiled after the `.so` exists do not relink. The fixture (`-DSD_LINKER=bfd`, plain objects) does not cover CUDA link libraries or `SD_GCC_FUNCTRACE` flags.

**Rejected alternatives:** a `find | sort` directory scan; `find_program` for patchelf in tests; skipping the `zluda-amd` branch; contains-matches.

## Native BLAS API package ownership (ADR-0121)

**Former status:** Implemented in source; remote build and Javadoc qualification pending.

Split packages across JPMS modules broke central Javadoc. Each package now has one module owner, reached by moving classes, with no old-name exports or forwarding classes.

### Native BLAS API relocation

- `BaseNativeNDArrayFactory`, `LongPointerWrapper`, `PointerPointerWrapper`, `ResultWrapperAbstraction`, `Nd4jBlas`, `NativeLapack` and `NativeOpsGPUInfoProvider` move unchanged from `nd4j-native-api` to `nd4j-api`.
- Only `nd4j.api` exports `org.nd4j.nativeblas`; `nd4j.cpu.api` requires `nd4j.api` transitively.

### Device and cache packages (changes public binary names)

| Class | Previous package | API-owned package |
| --- | --- | --- |
| `DefaultDeviceIDProvider`, `DeviceIDProvider` | `org.nd4j.jita.constant` | `org.nd4j.linalg.api.concurrency` |
| `ConstantProtector` | `org.nd4j.jita.constant` | `org.nd4j.linalg.cache` |
| `ProtectedCachedShapeInfoProvider` | `org.nd4j.jita.constant` | `org.nd4j.linalg.api.ndarray` |
| `CachedShapeInfoProvider` | `org.nd4j.linalg.jcublas` | `org.nd4j.linalg.api.ndarray` |

Consumers must migrate; no compatibility shim is added.

### Backend entrypoints

- `JCublasBackend` moves to `org.nd4j.linalg.jcublas.backend` in `nd4j-cuda`.
- `CpuBackend`, `CpuEnvironment` and `CpuStatisticsProvider` all move to `org.nd4j.linalg.cpu.nativecpu.backend` in `nd4j-native`. Moving only `CpuBackend` would leave the split.

**Implementation state:** Implemented in source; static validation only. Build, JPMS/Javadoc, native-image and backend execution qualification remain remote.

**Rejected alternatives:** exporting old packages or keeping forwarding classes; moving only `CpuBackend`; a delombok pipeline.

## Canonical full Maven repository assembly (ADR-0120)

**Former status:** Implemented; full GitHub Actions qualification and release approval pending.

A release is an explicit, complete, attested Maven assembly in namespace `org.eclipse.deeplearning4j`. It never silently chooses conflicting metadata, uses cached snapshots to hide missing components, or publishes automatically.

- Selection is `workflow=all` from the canonical provider plan (66 variants). Partial selection is rejected.
- Source is pinned to a full commit SHA. The exact worker set must match source, version, run identity, plan digests, completion receipts and attestations.
- Assembly uses a fresh, uncached Maven local repository. The default Java reactor from the same source replaces bootstrap parents. Platform aggregators build without native profiles or `--also-make`.
- Main artifacts, parent closure, POM metadata and sources/javadoc are required for non-SNAPSHOT components.
- Metadata generation is separate from signing; `dryRun=true` neither signs nor uploads. Staging uses Central `USER_MANAGED` with `autoPublish` false. No workflow requests automatic release.
- Release Javadoc comes from normal sources, without a delombok pipeline, package exclusions or suppression.

**Implementation state:** Implemented; GitHub Actions qualification pending. Consumer resolution is evaluated on the Linux assembly host only.

**Open work:** Matrix and consumer evidence, signing/key validation, namespace authorization and a signed-bundle size check. Bundles of 1 GB or more are rejected. Staging must reach Central `VALIDATED`, then human publication approval.

**Rejected alternatives:** selected-worker publication as a substitute for full assembly; a union of worker repositories as the reactor source.

## Nd4j Classifiers (ADR-0007)

**Former status:** Accepted.

JavaCPP platform extensions name a configuration as compiled type, software linked against, and version (for example `dnnl-2.2` and `avx256-dnnl-2.2`). Extensions are optional (`-Djavacpp.platform.extension=-avx512`), so users keep two artifact ids, `nd4j-native` and `nd4j-cuda`. Disadvantage: the scheme could be deprecated as libnd4j evolves.

**Rejected alternatives:** a separate artifact id per configuration.

## LlamaCpp, OneDNN, and cuDNN Backend Classifiers (ADR-0091)

**Former status:** Partially superseded by ADR-0112. The OneDNN and cuDNN classifier scheme remains in effect.

Optional native capabilities are classifier-based extension profiles that follow the `avx2`/`avx512` pattern.

- `nd4j-native` ships `linux-x86_64-onednn`: `-c cpu -e onednn` sets `-DHELPERS_onednn=ON`; `-Dlibnd4j.extension=onednn` selects the profile.
- `nd4j-cuda` ships `linux-x86_64-cudnn`: `-c cuda -e cudnn` sets `-DHELPERS_cudnn=ON`; `-Dlibnd4j.extension=cudnn` selects the profile.
- The llama.cpp classifiers were removed by ADR-0112.

**Implementation state:** The OneDNN and cuDNN scheme is in effect; the llama.cpp part is removed.

**Open work:** Future considerations only: runtime backend auto-detection and combined classifiers such as `onednn-avx512`.

## LlamaCpp Platform Removal and Native Parity (ADR-0112)

**Former status:** Accepted. Supersedes the llamacpp scope of ADR-0091.

The `ops/declarable/platform/llamacpp/` helper (59 files, about 119 op names behind `HAVE_LLAMACPP`) had no CI build and nonstandard or buggy implementations. It is removed only after every op it solely provided has a native CPU and CUDA implementation.

- Of 36 candidate names, 14 needed new native ops (for example `moe_gate`, `quantize_q4_0`, `rwkv_wkv6`). The rest were already native, aliases or compositions of existing primitives.
- Nonstandard llamacpp ops are replaced by the standard, documented definition.
- Removed: the `llamacpp` jar classifier, `HELPERS_llamacpp`/`HAVE_LLAMACPP`, `setup_llamacpp()`, `ENGINE_LLAMACPP`, and the Java `KernelManager.LLAMA_CPP` and `KernelSelectionConfig.LLAMACPP` members.

**Implementation state:** Removals and native implementations are recorded as done; coverage is verified by CPU and CUDA regression tests.

**Open work:** None stated.

**Rejected alternatives:** keeping the helper as a faithful reference; replicating llamacpp bugs; removing it before sole-provided ops had native CPU and CUDA implementations.

## CUDA compute profiles (ADR-0124)

**Former status:** Accepted (2026-09-30). Amends ADR 0041.

Without `libnd4j.compute`, the build produced `sm_86` SASS plus `compute_86` PTX, so newer GPUs JIT-compiled the
264 MB library at load. The release shards' `8.6 9.0` list built SASS only, so artifacts had no code for 8.0, 10.x
or 12.x. The decision adds `dev` and `release` profiles, resolved per CUDA configuration.

### Target selection (ADR-0124)
`libnd4j.compute` (`-cc`) and `libnd4j.compute.profile` (`SD_COMPUTE_PROFILE`) choose targets. `resolve_cuda_architectures`
in `CudaConfiguration.cmake` applies them in this order:

1. **Explicit.** `libnd4j.compute` builds SASS for exactly those targets, with no PTX, and overrides the profile.
   Each target must appear in `nvcc --list-gpu-code`, or configure stops.
2. **`dev`** (default when `libnd4j.compute` is empty). SASS for each GPU on the build machine, no PTX. With no
   visible GPU, or when cross-compiling, it builds `sm_86` SASS plus `compute_86` PTX.
3. **`release`.** SASS for each `SD_CUDA_RELEASE_ARCHITECTURES` target (`80 86 90 100 120`) the toolkit can
   generate, plus PTX for the newest: CUDA 13.1 and 12.9 give `sm_80 sm_86 sm_90 sm_100 sm_120` and `compute_120`;
   CUDA 12.6 gives `sm_80 sm_86 sm_90` and `compute_90`.

`auto` and `native` map to `dev`; `all` maps to `release`. ZLUDA keeps `resolve_zluda_ptx_architectures`, and
`SD_GCC_FUNCTRACE` builds pin `sm_86`.

### Release builds (ADR-0124)
- Each CUDA release shard declares exactly one of `-Dlibnd4j.compute=<targets>` or
  `-Dlibnd4j.compute.profile=release`. `cuda_architecture_contract` in `release/aws/build-platform.py` rejects any
  other combination and never accepts `dev`.
- The Linux arm64 CUDA 13.1 shard keeps `-Dlibnd4j.compute=12.1` for DGX Spark, because `dev` would fall back to
  `sm_86` when cross-compiling.

### Build cost and artifacts (ADR-0124)
- Changing the profile or target list changes every CUDA translation unit's flags, so ccache misses on all of them.
  Builds that share a ccache should pin `libnd4j.compute`.
- A release build compiles five SASS targets and one PTX target. The single-target `libnd4j.so` measures 264 MB.
- Turing (7.5) and older stay outside the release targets. Jetson Thor (compute 11.0) is not covered, because
  `sm_100` SASS and `compute_120` PTX do not run on it.

**Open work:** Release binary sizes are unmeasured. Jetson Thor needs its own arm64 classifier.

### Legacy citation redirect (ADR-0124 §F.1)

`docs/REMOTE_CONFLICT_REVIEW_RESULTS.md` cites "ADR-0123 Phase 0 #11 (confirmed in ADR-0124 §F.1)" for the
removal of the six `graph/hip/*` files. ADR-0124 has no section F. The matching text is ADR-0135 Phase 0 #11
and ADR-0136 §F.1 (HIP graph replay under ZLUDA and AMD), now in ADR 0141 and ADR 0071.

## CUDA Architecture Target Reduction (ADR-0041)

**Former status:** Proposed. Amended by ADR 0124 (September 2026).

Nine compute capabilities (5.0 to 9.0) made full CUDA builds take over four hours and libraries about 800 MB per
platform. The decision reduces the generic x86_64 CUDA classifier to `COMPUTE_CAPABILITIES="8.6 9.0"`, dropping every
architecture older than Ampere as a hard cutoff. The Linux ARM64 CUDA 13.1 classifier targets DGX Spark `sm_121`.

**Supersedes (amendment):** the fixed `8.6 9.0` list for x86_64 and Windows, replaced by ADR 0124's `release`
profile. Blackwell (10.x and 12.x) is added, and 8.0 is supported again. The source corrects the GPU examples: A100
is 8.0, and RTX 40, L4 and L40 are 8.9. 8.6 SASS does not run on 8.0, and 9.0 SASS does not run on 8.9.

## CUDA Macro Standardization (ADR-0046)

**Former status:** Proposed.

CUDA conditional compilation mixed `__CUDACC__` with `__CUDABLAS__`, a name that suggests CUBLAS but detects general
CUDA compilation. The decision standardizes on the `SD_` prefix.

### Macro rules (ADR-0046)
1. Replace every `__CUDABLAS__` with `SD_CUDA`.
2. Use `__CUDACC__` only for direct compiler detection in common headers.
3. In `common.h`, under `__CUDACC__`, define `SD_CUDA`, `SD_HOST`, `SD_DEVICE`, `SD_KERNEL` and `SD_HOST_DEVICE`.

**Open work:** The source's plan is to add the macros, replace `__CUDABLAS__` mechanically, review `__CUDACC__` uses
by hand, and validate CUDA and CPU builds.

## Android NDK Migration from r21d to r27d (ADR-0042)

**Former status:** Proposed.

The project builds with NDK r21d (LLVM 9). The decision moves all Android builds to r27d (LLVM 18), because the NDK
has removed GNU binutils and GDB, and LLD is the only linker. The minimum API rises from 16 to 21, and 32-bit Windows
host support is removed.

### Toolchain changes (ADR-0042)
- Use Clang's integrated assembler, remove `-fno-integrated-as`, and use `llvm-ar` and `llvm-strip`.
- Update every `CMAKE_TOOLCHAIN_FILE` path, remove the GDB configurations, and set the minimum API to 21.

About 2 to 3% of Android devices (KitKat and older) lose support, with no migration path.

**Open work:** Two weeks of CI on r27d against both NDKs, one week to switch primary builds, and one week to remove
r21d. The source does not state progress.

## Android Cross-Compilation Toolchain Modernization (ADR-0045)

**Former status:** Proposed.

`android-x86_64.cmake` depends on environment variables, has no validation and assumes one NDK layout. The decision
hardens `android-arm.cmake`, `android-arm64.cmake`, `android-x86.cmake` and `android-x86_64.cmake`.

### Toolchain rules (ADR-0045)
1. **NDK path.** Use `CMAKE_ANDROID_NDK` if defined, else the first defined of `ANDROID_NDK_ROOT`,
   `ANDROID_NDK_HOME`, `ANDROID_NDK`. Otherwise stop with `FATAL_ERROR`.
2. **Validation.** Stop with `FATAL_ERROR` when the NDK path, `NDK_TOOLCHAIN_PATH`, `CMAKE_SYSROOT` or
   `CMAKE_C_COMPILER` does not exist.
3. **Explicit LLVM tools.** Use the clang and clang++ compilers for `ANDROID_NATIVE_API_LEVEL`, plus `llvm-ar`,
   `llvm-strip` and `llvm-ranlib` from `NDK_TOOLCHAIN_PATH/bin`, not environment variables or PATH.
4. **API level.** `ANDROID_NATIVE_API_LEVEL` comes from `ANDROID_VERSION` if set, otherwise 21.
5. **Linker flags.** Add `-Wl,--build-id=sha1`, `--no-rosegment`, `--fatal-warnings`, `--gc-sections` and
   `--no-undefined` to `CMAKE_SHARED_LINKER_FLAGS`.

**Open work:** Test with the NDK in several locations, keep GitHub Actions passing, check the error messages with
deliberate misconfiguration, and test on Linux, macOS and Windows hosts.

## GraalVM Native Image Support (ADR-0099)

**Former status:** Implemented.

ND4J's reflection (the SameDiff op registry and `DifferentialFunction` hierarchy) and JNI bindings (JavaCPP) need
explicit configuration for GraalVM Native Image. The decision provides `META-INF/native-image/` configuration for
nd4j-api, nd4j-native and nd4j-cuda.

### Per-module configuration (ADR-0099)
- **nd4j-api:** `reflect-config.json` covers `DifferentialFunction` and `SameDiff`. `native-image.properties` defers
  `org.nd4j` and `org.bytedeco` to runtime init.
- **nd4j-native:** adds JNI (`-H:+JNI`) and defers the JavaCPP chain. `jni-config.json` covers `NativeOps` and
  `NativeOpsHolder`. `resource-config.json` bundles native libraries for six platforms.
- **nd4j-cuda:** a parallel configuration for `CudaMemoryManager`, `CudaAffinityManager` and `Nd4jCuda`.

Only `org.nd4j.shade.protobuf.*` initializes at build time. Every new reflectively accessed class must be added to
the configuration, and executables are built per platform.

## Java 9+ Support (ADR-0016)

**Former status:** Discussion.

Java 17 LTS requires module metadata, so the project must support Java 9+ modules with `module-info.java`.

### Module metadata (ADR-0016)
1. Every module gets moditect plugin metadata. Each `module.name` is declared once in the root POM and inherited.
   The plugin is optional by default and invoked selectively.
2. Build steps invoke the plugin, and GitHub workflows generate the metadata before publishing.
3. Each maven jar plugin invocation needs a unique module name for classifier jars, which avoids duplicate-name errors.
4. Package splits are corrected so modules expose the right packages. Some internal classes, mainly preset names, moved.

The source records that this enables JPMS and OSGi integration and keeps Java 8 compatibility. It breaks backward
compatibility and may introduce bugs through renaming.

## Namespace Migration from org.deeplearning4j to org.eclipse.deeplearning4j (ADR-0038)

**Former status:** Superseded by ADR 0036 (`0036 - Namespace refactoring.md`). The source does not restate ADR 0036's
rules; the rules below are the earlier text.

The OSSRH shutdown threatens the Maven artifacts under `org.deeplearning4j`, `org.nd4j` and `org.datavec`.

### Two-phase release (ADR-0038)
- **Phase 1:** release 1.0.0-M3 under the existing packages. Only the Maven groupIds change to
  `org.eclipse.deeplearning4j`.
- **Phase 2:** release 1.0.0 with the full package migration by OpenRewrite, plus a migration guide and tooling.

### Package mappings (ADR-0038)
| Former prefix | New prefix |
|---|---|
| `org.nd4j.*` | `org.eclipse.deeplearning4j.nd4j.*` |
| `org.deeplearning4j.*` | `org.eclipse.deeplearning4j.dl4j.*` |
| `org.datavec.*` | `org.eclipse.deeplearning4j.datavec.*` |
| `org.deeplearning4j.ui.*` | `org.eclipse.deeplearning4j.ui.*` |
| `org.nd4j.linalg.jcublas.*` | `org.eclipse.deeplearning4j.nd4j.backend.cuda.*` |
| `org.nd4j.nativeblas.*` | `org.eclipse.deeplearning4j.nd4j.nativeops.*` |
| `org.nd4j.onnxruntime.*` | `org.eclipse.deeplearning4j.bindings.onnx.runtime.*` |

Generated protobuf and flatbuffers code stays unchanged at first.

**Rejected alternatives:** Compatibility packages (dual maintenance). Waiting for 2.0 (the OSSRH timeline forces action).
**Open work:** Phase 2 and its tooling. The source does not state progress.

## Migrate Project Namespaces to org.eclipse.deeplearning4j using OpenRewrite (ADR-0036)

**Former status:** Proposed. Supersedes ADR 0038 (earlier namespace proposal).

Packages are split across `org.nd4j`, `org.deeplearning4j` and `org.datavec`. The decision is to move them
under `org.eclipse.deeplearning4j` with OpenRewrite `org.openrewrite.java.ChangePackage` rules, in two
phases: a milestone release with the old names, then the renamespacing.

### Recipe step 1: specific moves

Specific rules run first; `org.deeplearning4j.ui` must run before the general `org.deeplearning4j` rule.

| Old package | New package under the root |
|---|---|
| `org.deeplearning4j.ui` | `.ui` |
| `org.nd4j.linalg.jcublas`, `org.nd4j.jita` | `.nd4j.backend.cuda` |
| `org.nd4j.linalg.cpu.nativecpu` | `.nd4j.backend.cpu` |
| `org.nd4j.presets.{cuda,cpu,minimal}` | `.nd4j.backend.{cuda,cpu,minimal}.presets` |
| `org.nd4j.presets`, `org.nd4j.linalg.minimal` | `.nd4j.backend.common.presets`, `.nd4j.backend.minimal` |
| `org.nd4j.nativeblas` | `.nd4j.nativeops.common` |
| `org.nd4j.python4j` | `.bindings.python.api` |

Runtime wrappers `org.nd4j.onnxruntime`, `org.nd4j.tensorflow.conversion`, `org.nd4j.tensorflowlite` and
`org.nd4j.tvm` go to `.bindings.{onnx,tensorflow,tensorflowlite,tvm}.runtime`. Contrib rules map the
benchmark, version-updater and log-analyzer packages to `.contrib.*`; `org.nd4j.descriptor` and
`org.nd4j.codegen` map to `.codegen.descriptor` and `.codegen.op`.

### Recipe step 2: general re-basing

`org.nd4j` maps to `.nd4j`, `org.deeplearning4j` to `.dl4jcore`, `org.datavec` to `.datavec`; these run last.

### Recipe step 3: exclusions

Generated binding specifications (`com.google.flatbuffers`, `onnx`, `tensorflow`) are excluded from
automated changes due to high risk; change their generator configurations instead.

### Recipe step 4: cleanup

Cleanup recipes (`OrganizeImports`, `RemoveUnusedImports`, `AutoFormat`) run separately after migration.

### Consequences

Advantages: one root namespace. Risks: breakage from reflection and non-Java references, a full test run,
and merge conflicts.

**Implementation state:** Proposed; no step is stated as applied.
**Open work:** Team discussion to confirm the structure. Phase 2 consolidation may need `MoveClass`,
`MovePackage` or custom recipes. `fileMatcher` may be needed to scope contrib and codegen rules.
**Rejected alternatives:** Automated renaming of generated binding specifications.

## Keeping this current

A change to a rule goes in the section that states it. State the current rule, not the history. A change to
the idea or to a main decision also goes in the ADR. When a code comment cites a decision, cite a heading
that exists here or in the ADR.

## Legacy anchor index

Source code cites the former ADRs by number and often by an anchor. Each anchor cited from code is listed
here with the heading that holds its content. A row without a file is a redirect to another ADR.

| Legacy anchor | Citations | File | Heading |
|---|---|---|---|
| ADR-0112 T2 | 10 |  | Vulkan Java layer and kernels, not this document: see ADR 0110 |
| ADR-0112 §1 | 6 |  | Vulkan Java layer and kernels, not this document: see ADR 0110 |
| ADR-0124 §F.1 | 1 | [README.md](README.md) | Legacy citation redirect (ADR-0124 §F.1) |
