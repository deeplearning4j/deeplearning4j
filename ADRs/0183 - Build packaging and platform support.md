# ADR 0183: Build, packaging and platform support

## Status

Mixed; each area below states its own. The native link and packaging contracts are implemented in the working tree,
but they are not yet configured, built or run. The canonical Maven repository assembly and the GraalVM native image
configuration are implemented. The CUDA `release` profile is accepted. The Android toolchain, CUDA macro, Java 9+ and
namespace migration decisions are proposed or under discussion.

This ADR states the idea, how it is implemented and the main decision of each area. The detail is in the developer
reference, [`docs/build-and-packaging/`](../docs/build-and-packaging/README.md). Consolidated 2026-12-11 from 15 former
ADRs; the originals are in git history (`git show "aafc8b26e8:ADRs/<original file name>"`).

## Context

Native libraries were linked and packaged by scripts that were checked in different ways, and their defects hid one
another. A partial link scanned a directory, contract scripts were run by nothing, tests used a patchelf from PATH while
production used a pinned download, and RUNPATH and identity checks matched by substring. A CUDA build without a compute
setting compiled one architecture plus PTX, and the release list built SASS only. Maven artifacts, package names and
Android toolchains each need one decided form, because the OSSRH shutdown threatens the Maven artifacts under the current
groups and the NDK in use is old. GraalVM and Java 9+ need explicit reflection and module metadata.

## Decision: the idea

1. **The native link and packaging contracts are exact and single-sourced.** The link reads one object list written from
   the build, contract scripts run under the platform tests, and packaging tools resolve through one pinned path, never
   PATH (ADR-0183).
2. **Each native API package has one owner module.** Classes move to the module that owns the package, with no old-name
   exports and no forwarding classes (ADR-0121).
3. **A release is one complete, attested Maven assembly.** Selection is full, the source is pinned to a commit, and no
   workflow publishes automatically (ADR-0120).
4. **Optional native capabilities are classifiers.** OneDNN and cuDNN follow the avx2 and avx512 extension pattern. The
   llama.cpp classifier and helper were removed (ADR-0007, ADR-0091, ADR-0112).
5. **CUDA targets come from an explicit list or a profile.** An explicit list builds SASS only. The `dev` profile builds
   the GPUs on the build machine. The `release` profile builds SASS for five targets and PTX for the newest (ADR-0124,
   ADR-0041).
6. **CUDA conditional compilation uses the `SD_` prefix.** `SD_CUDA` replaces `__CUDABLAS__`, and `__CUDACC__` stays only
   for direct compiler detection (ADR-0046).
7. **Platform builds carry explicit toolchains and metadata.** Android builds move to NDK r27d with validated toolchain
   files, and GraalVM native images carry reflection and JNI configuration (ADR-0042, ADR-0045, ADR-0099).
8. **Modules follow Java 9+ and one root namespace.** Modules get moditect metadata, and packages move to
   `org.eclipse.deeplearning4j` with OpenRewrite in two phases (ADR-0016, ADR-0038, ADR-0036).

## How it is implemented

| Piece | What it is | Where |
|---|---|---|
| Partial link | Writes `objects.rsp` from `$<TARGET_OBJECTS>`; the link script reads only that file | `libnd4j/cmake/PartialLinking.cmake` |
| Patchelf resolution | One order: explicit executable, then `DL4J_ZLUDA_PATCHELF`, then a SHA256-verified pinned download | `libnd4j/cmake/PatchelfResolution.cmake`, `libnd4j/cmake/ElfPackagingHost.cmake` |
| SDX packaging | Every zluda-amd producer passes `-DPATCHELF_EXECUTABLE`; SDX never resolves patchelf itself | `libnd4j/cmake/BuildSDX.cmake` |
| Contract tests | Run each contract script with `cmake -P`; a missing tool fails and never skips | `CmakeScriptContractTest` in `platform-tests/src/test/java/org/eclipse/deeplearning4j/nd4j/libnd4j/CmakeScriptContractTest.java`; `libnd4j/cmake/tests/SharedRuntimeAliasContractTest.cmake` |
| CUDA architecture resolution | `resolve_cuda_architectures` applies explicit, `dev` and `release` in that order | `libnd4j/cmake/CudaConfiguration.cmake` |
| Release architecture contract | Rejects any release shard that does not declare exactly one compute setting | `release/aws/build-platform.py` (`cuda_architecture_contract`) |
| Native image configuration | Reflection, JNI and resource configuration for the three native-image modules | `src/main/resources/META-INF/native-image/` in `nd4j-api`, `nd4j-native` and `nd4j-cuda` |
| Classifier build flags | `-DHELPERS_onednn=ON` and `-DHELPERS_cudnn=ON` select the optional helper profiles | Build flags (`-c`, `-e`, `-Dlibnd4j.extension`); no file |

## The areas

### 1. Native link and packaging contracts, Maven repository assembly, classifiers

Former ADRs: 0183, 0121, 0120, 0007, 0091, 0112. Detail: [README.md](../docs/build-and-packaging/README.md).

- ADR-0183 makes the link, the contract tests and the patchelf resolution exact, with one definition of each.
- ADR-0121 moves the native BLAS API classes to the module that owns each package, because split packages broke Javadoc.
- ADR-0120 defines a release as a full Maven assembly in `org.eclipse.deeplearning4j`, attested and staged, never
  published automatically.
- ADR-0007 names JavaCPP platform extensions as classifiers, so users keep the two artifact ids `nd4j-native` and
  `nd4j-cuda`.
- ADR-0091 adds the OneDNN and cuDNN classifiers. ADR-0112 partially supersedes it and removes the llama.cpp classifier.
- ADR-0112 removes the llama.cpp helper once every op it solely provided has native CPU and CUDA implementations.

State: ADR-0183 is implemented in the working tree and is not configured, built or run. ADR-0121 is implemented in source,
with remote build and Javadoc qualification pending. ADR-0120 is implemented, with GitHub Actions qualification and
release approval pending. ADR-0007 is accepted. ADR-0091 is partially superseded, and its OneDNN and cuDNN scheme remains
in effect. ADR-0112 is accepted, and its removals and native implementations are recorded as done.

### 2. CUDA compute profiles, architecture targets and macros

Former ADRs: 0124, 0041, 0046. Detail: [README.md](../docs/build-and-packaging/README.md).

- ADR-0124 adds `dev` and `release` profiles beside the explicit `libnd4j.compute` list. Without a setting, the build
  produced `sm_86` SASS plus `compute_86` PTX, so newer GPUs JIT-compiled the library at load.
- ADR-0041 proposed reducing the generic x86_64 list to 8.6 and 9.0. ADR-0124 amends it: Blackwell is added and 8.0 is
  supported again.
- ADR-0046 proposes the `SD_` macro prefix in place of `__CUDABLAS__`, defined in `common.h` under `__CUDACC__`.

State: ADR-0124 is accepted (2026-09-30). ADR-0041 is proposed and amended by ADR 0124. ADR-0046 is proposed, and the
source states a plan for it, not progress.

### 3. Android NDK, GraalVM native image, Java 9+, namespace migration

Former ADRs: 0042, 0045, 0099, 0016, 0038, 0036. Detail: [README.md](../docs/build-and-packaging/README.md).

- ADR-0042 proposes moving Android builds from NDK r21d to r27d, with minimum API 21 and LLVM tools.
- ADR-0045 proposes hardening the four Android toolchain files: a validated NDK path, explicit LLVM tools and fixed linker
  flags.
- ADR-0099 adds `META-INF/native-image` configuration to nd4j-api, nd4j-native and nd4j-cuda.
- ADR-0016 proposes Java 9+ module metadata with moditect, with each module name declared once in the root POM.
- ADR-0038 proposed a two-phase namespace move. ADR-0036 supersedes it and proposes an OpenRewrite migration to
  `org.eclipse.deeplearning4j`, also in two phases.

State: ADR-0099 is implemented. ADR-0042 and ADR-0045 are proposed. The source does not state progress for ADR-0042.
ADR-0016 is at the discussion stage. ADR-0038 is superseded by ADR-0036 and kept for the record. ADR-0036 is proposed, and
no step is stated as applied.

## Related ADRs

ADR 0010 covers testing and CI. ADR 0166 covers selective rendering of template types, which shapes binary size and build
time. ADR 0109 covers the SDX runtime and AOT export.

## Code citations

Source code cites the former ADRs by number and anchor, for example `ADR-0124 §F.1`. The headings that carry those anchors
are in the developer reference, and [its index](../docs/build-and-packaging/README.md#legacy-anchor-index) lists every cited
anchor with its file and heading. A citation of ADR-0112 that concerns the Vulkan Java layer belongs to ADR 0110.
