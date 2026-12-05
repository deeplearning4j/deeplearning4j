---
name: dl4j-build
display_name: DL4J Local Maven Builds
description: "Build DL4J Java and native backend modules locally with Maven. Explains backend profiles, targeted reactor selection, CUDA versioned artifact IDs, and the JavaCPP hook to buildnativeoperations.sh; keeps CI worker orchestration out of the developer workflow."
---

# DL4J Local Maven Builds

Build DL4J Java and native backend modules locally with Maven. Explains backend profiles, targeted reactor selection, CUDA versioned artifact IDs, and the JavaCPP hook to buildnativeoperations.sh; keeps CI worker orchestration out of the developer workflow.

# DL4J Local Maven Builds

Build the requested Deeplearning4j modules using the local Maven workflow. The user wants: $ARGUMENTS

## Development build rules

- Work from `/home/agibsonccc/Documents/GitHub/deeplearning4j` and invoke Maven as `/home/agibsonccc/dev-apps/mvn/bin/mvn` (do not claim Maven is unavailable or substitute an arbitrary `mvn`).
- Choose one backend profile appropriate to the requested target. A Maven profile (`-P...`) activates profile configuration and may add modules to the reactor; `-pl` separately limits which reactor projects are built.
- Prefer a narrow, explicit `-pl` list and `install` when downstream work needs the freshly built artifact in the local Maven repository. Use `-am` only when selected projects need upstream reactor dependencies built too.
- For native builds, include the root `-Pnative` profile when selecting `libnd4j`: the current root `pom.xml` adds `libnd4j` to the reactor through that profile. Combine it with the backend profile, e.g. `-Pnative,cpu` or `-Pnative,cuda`.
- Do not use Maven `clean` for an iterative native build. It removes `libnd4j/blasbuild`, including managed Triton/LLVM dependencies and useful build state. Never clear ccache or change `-Dlibnd4j.compute` unless explicitly directed; either can force a broad, expensive rebuild.
- Do not run `make`, `buildnativeoperations.sh`, or CI orchestration directly as a substitute for the Maven build. `-DskipTests` skips tests; it does not skip the compile-phase native build.
- Capture the complete build output with `set -o pipefail` and `tee`. Native builds are resource-intensive: check the shared process/GPU lane first and do not overlap native builds or heavy GPU tests.

## How Maven selects projects

Run Maven from the repository root. In `-pl`, plain paths are relative module paths, while `:<artifactId>` selects a project by its current Maven artifactId. The entries are comma-separated. Examples:

- `-pl libnd4j,:nd4j-native,:nd4j-cpu-backend-common`
- `-pl libnd4j,:nd4j-cuda-12.9-backend-common,:nd4j-cuda-12.9`

The colon form is not a version selector: it must match the `<artifactId>` currently declared by the selected POM. Check that POM and the active profiles when module selection fails; do not assume artifact names from an older CUDA version.

## Common native profiles

The profile declarations are distributed across the root POM and `nd4j/nd4j-backends/nd4j-backend-impls/pom.xml`:

| Profile | Main effect |
|---|---|
| `native` | Adds root `libnd4j` to the reactor; use when the build owns a libnd4j native build. |
| `cpu` | Adds CPU backend modules (`nd4j-native`, its preset/platform packaging, and CPU backend common). |
| `cuda` | Adds CUDA backend common, backend, preset, and platform modules. Their artifactIds are CUDA-versioned. |
| `vulkan`, `metal`, `tpu`, `hexagon`, `zluda` | Add their respective backend module sets; inspect the matching profile in the current POM and choose the exact artifactIds before constructing `-pl`. |
| `sdx`, `sdx-native` | Add SDX model/preset and native wrapper modules respectively; activate only when those modules are part of the requested build. |
| `cpu-managed` | Adds CPU Java modules without the normal CPU platform distribution module; intended for managed/cross-target packaging rather than a regular CPU native build. |

Use one backend profile for a normal backend build. Do not activate unrelated backend profiles just to make a project visible; narrow with `-pl` and confirm the module list from the current POM.

## Local native build examples

These examples target the current checkout's CPU and CUDA modules. The root `native` profile is included so `libnd4j` is actually part of the reactor. They intentionally use `install`, not `clean install`.

CPU:

```bash
cd /home/agibsonccc/Documents/GitHub/deeplearning4j
set -o pipefail
CMAKE_ARGUMENTS="-DCMAKE_C_COMPILER_LAUNCHER:FILEPATH=/home/agibsonccc/miniconda3/bin/ccache \
-DCMAKE_CXX_COMPILER_LAUNCHER:FILEPATH=/home/agibsonccc/miniconda3/bin/ccache \
-DSD_EXPECTED_COMPILER_CACHE:FILEPATH=/home/agibsonccc/miniconda3/bin/ccache" \
SD_REQUIRE_COMPILER_CACHE=ON \
DL4J_COMPILER_CACHE=/home/agibsonccc/miniconda3/bin/ccache \
/home/agibsonccc/dev-apps/mvn/bin/mvn -Pnative,cpu \
  -Dlibnd4j.buildthreads=12 -Dlibnd4j.log=libnd4j-build.log \
  -pl libnd4j,:nd4j-cpu-backend-common,:nd4j-native \
  install -DskipTests 2>&1 | tee cpu-build-output.log
```

CUDA (update `12.9` in selectors to the exact current artifact version if the checkout has been retargeted):

```bash
cd /home/agibsonccc/Documents/GitHub/deeplearning4j
set -o pipefail
CMAKE_ARGUMENTS="-DCMAKE_C_COMPILER_LAUNCHER:FILEPATH=/home/agibsonccc/miniconda3/bin/ccache \
-DCMAKE_CXX_COMPILER_LAUNCHER:FILEPATH=/home/agibsonccc/miniconda3/bin/ccache \
-DSD_EXPECTED_COMPILER_CACHE:FILEPATH=/home/agibsonccc/miniconda3/bin/ccache" \
SD_REQUIRE_COMPILER_CACHE=ON \
DL4J_COMPILER_CACHE=/home/agibsonccc/miniconda3/bin/ccache \
/home/agibsonccc/dev-apps/mvn/bin/mvn -Pnative,cuda \
  -Dlibnd4j.triton=ON -Dlibnd4j.chip=cuda \
  -Dlibnd4j.buildthreads=12 -Dlibnd4j.log=libnd4j-build.log \
  -pl libnd4j,:nd4j-cuda-12.9-backend-common,:nd4j-cuda-12.9 \
  install -DskipTests 2>&1 | tee cuda-build-output.log
```

On this workstation, keep the compiler-cache settings aligned exactly as shown (or use the current repository AGENTS.md values if the cache location has changed). The Maven libnd4j log is under `libnd4j/blasbuild/<backend>/` when `-Dlibnd4j.log` is enabled; the `tee` file contains Maven and native build output.

For a Java-only module, omit `-Pnative` and backend profiles unless its dependencies require them. Example:

```bash
/home/agibsonccc/dev-apps/mvn/bin/mvn -pl :<current-artifactId> -am install -DskipTests
```

If changing a dependency module in the same checkout, ensure it is also built/installed or use `-am` when appropriate; otherwise a dependent build can pick up an older locally installed snapshot.

## CUDA version switching and artifact IDs

`./change-cuda-versions.sh <supported-version>` is a repository-wide version retargeting operation, not a routine way to select a CUDA build. It updates POM/workflow/release-plan references, including versioned artifact/module names (`nd4j-cuda-12.9` → `nd4j-cuda-13.1`, with `-backend-common`, `-preset`, and `-platform` suffixes preserved), CUDA/cuDNN versions, and the JavaCPP preset CUDA version. The valid CUDA versions are listed by the script; the mapping also chooses the corresponding cuDNN and JavaCPP preset versions.

After intentionally changing versions, use the new current artifactIds in every `-pl :...` selector and inspect the diff before building. Do not run this script merely because you want to compile the checkout's already-selected CUDA backend.

## JavaCPP: the only build-path detail needed

JavaCPP helps build the native bindings. In the libnd4j Maven configuration, the JavaCPP plugin's relevant job is to invoke `buildnativeoperations.sh`. Let Maven drive that step by selecting `libnd4j` and the required bindings/backend projects; no JavaCPP internals or standalone script invocation are needed.

## Local workflow versus CI

Use direct Maven commands above for local development. GitHub Actions and `release/` scripts are useful references for which backend profiles and modules a lane needs, but their matrix setup, Python worker/release orchestration, and CI-specific flags are not the local build entrypoint. Do not reproduce a CI Python worker command for an ordinary developer build.

For tests, do not invoke `mvn test` from the repository root. Follow the current repository AGENTS.md test procedure in `platform-tests`, and install the corresponding freshly built artifacts before running platform-tests so its classpath does not resolve stale local snapshots.