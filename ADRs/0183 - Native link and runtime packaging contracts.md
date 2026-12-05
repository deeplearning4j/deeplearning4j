# ADR 0183: Native link and runtime-packaging contracts

## Status

Implemented in the working tree (2026-11-18); nothing has been configured, built or run. Incident
INC-bd6eaf41435a (contract scripts that were registered and never executed). Related, not amended: ADR-0135
(staged lowering) does not cover linking; no existing ADR covers `PartialLinking.cmake` or the shared-runtime
packaging scripts. The first `CmakeScriptContractTest` run is the proof; until it has run, every statement below
about what "passes" is a design claim.

## Context

Five things went wrong together, and each one hid the others.

**1. The partial link scans a directory instead of using the target's object list.**
`sd_create_library_with_partial_linking` (`libnd4j/cmake/PartialLinking.cmake`, used when `SD_GCC_FUNCTRACE AND
SD_CUDA`) wrote a bash link script that ran `find "$OBJ_DIR" -name '*.o' | sort` over
`CMakeFiles/<object library>.dir` and linked whatever it found. The normal link is
`add_library(<lib> SHARED $<TARGET_OBJECTS:<object library>>)`, which links exactly the objects of the target's
current sources. An orphaned generated chunk, an object left by a deleted source, or a stray nested `.o` was linked
by the first and never by the second. On the CPU build tree there were six such orphans
(`broadcast_int_instantiation_template_1_direct_{6..11}.cpp` objects). The two links disagreed silently.

**2. The contract scripts are not run by anything.** `libnd4j/cmake/tests/` holds `*ContractTest.cmake` scripts.
Some are registered with `add_test` in `libnd4j/CMakeLists.txt`, inside `if(SD_BUILD_TESTS)`. `SD_BUILD_TESTS` is OFF
in every `libnd4j/blasbuild/*/CMakeCache.txt`, no `CTestTestfile.cmake` exists under any build directory, and no
workflow, script or Maven profile invokes `ctest`. `release/aws/test_release.py` greps the registration text and
executes nothing. Two scripts (`ExternalProjectCompatibilityContractTest.cmake`,
`SdxFeatureAutoSelectionContractTest.cmake`) are not registered at all. Several scripts print nothing on success,
and some start with an early `return()` that also exits 0, so an exit code alone cannot tell a pass from a skip.

**3. patchelf is resolved from PATH in the test and from a pinned download in production.** Production takes
`DL4J_ZLUDA_PATCHELF` or the pinned 0.18.0 release asset verified by SHA256, then run-checks it against
`^patchelf [0-9]`; it never uses PATH. The test registration used `find_program(SD_TEST_PATCHELF_EXECUTABLE NAMES
patchelf)` and `SharedRuntimeAliasContractTest.cmake` treated an empty result as permission to skip the whole
`zluda-amd` branch, which is the branch that exercises `StageSharedRuntime.cmake`'s `--set-rpath` and
`--replace-needed`. On the development host patchelf is not installed (`NOTFOUND` in
`blasbuild/zluda-miopen/CMakeCache.txt`), so that branch had never run there.

**4. Identity and RUNPATH checks were contains-matches.** The `readelf -d` check used
`[(]RUNPATH[)][^\n]*[$]ORIGIN`, which also passes `$ORIGIN:/bad/path` and `/bad:$ORIGIN`.

**5. The standalone SDX target of a ZLUDA build was staged without patchelf.** `BuildSDX.cmake` selects
`-DRUNTIME_POLICY=zluda-amd` for `SD_ZLUDA` but, unlike `CudaConfiguration.cmake`, passed no
`-DPATCHELF_EXECUTABLE`, so on Linux `StageSharedRuntime.cmake` reached `_set_zluda_origin_runpath`, which
FATAL_ERRORs. No contract looked at the SDX argv.

## Decision

### 1. PartialLinking consumes the same `$<TARGET_OBJECTS>` expression as the normal link

`sd_create_library_with_partial_linking` writes the object library's explicit list with
`file(GENERATE OUTPUT "${LINK_DIR}/objects.rsp" CONTENT "\"$<JOIN:$<TARGET_OBJECTS:${OBJECT_LIB_NAME}>,\"\n\">\"\n")`
(a plain `file(WRITE)` cannot evaluate a generator expression). The generated bash link script only reads that
response file: it fails when the file is missing or empty, counts entries from it, sums sizes from the listed files,
and never scans `CMakeFiles/<object library>.dir`. The now-dead `OBJ_DIR` is removed so a scan cannot be re-added
unnoticed. The partial and normal links therefore consume one expression from one target.

Behaviour change, recorded deliberately: partial-link object order moves from sorted-path order (the old
`find | sort`) to `$<TARGET_OBJECTS>` source order, which is the order the normal link already uses. Link order can
change static-initialisation order across translation units, and only in the `SD_GCC_FUNCTRACE + SD_CUDA` build;
after this change that build matches the normal one.

Out of scope here, not changed: the dependency of the final output on `${LIB_NAME}_collect_objects` is an ordering
dependency only, so objects recompiled after the `.so` exists do not by themselves trigger a relink. Listing the
response file or `$<TARGET_OBJECTS>` as a file-level `DEPENDS` is the follow-up.

### 2. Every `*ContractTest.cmake` runs through the platform-tests harness, with a coverage guard and success markers

`platform-tests/.../nd4j/libnd4j/CmakeScriptContractTest` runs each script as `cmake -P <script>` with exactly the
`-D` arguments its `add_test` entry passes (or, for the unregistered scripts, the arguments the script requires).
It asserts exit code 0 **and** the script's success marker. The `add_test` entries in `libnd4j/CMakeLists.txt` are
kept (`test_release.py` depends on their text and they document the arguments), but they are **not** the execution
path. The harness:

- fails (never skips) when a required tool cannot be resolved, naming the property to set;
- carries `everyContractScriptHasACase`: the set of `libnd4j/cmake/tests/*ContractTest.cmake` files on disk must equal
  the harness's case list, so a new script cannot be added and stay unexecuted again;
- requires a one-line success marker in every script's output. Scripts that printed nothing gain a final
  `message(STATUS "... contract passed")`; an early `return()` exits 0 without the marker and fails the case;
- lists the old `patchelf is unavailable` text as a forbidden marker, as a regression guard;
- is backend independent: it loads no Nd4j backend, is in no backend or smoke group, and carries
  `TagNames.BACKEND_FREE` so the test wrappers accept a stage with no backend line.

New scripts are added to the case list in the same change.

### 3. Packaging tools resolve through the pinned production path, never PATH

patchelf, as the production tool under test, is resolved by one shared definition,
`libnd4j/cmake/PatchelfResolution.cmake`, in this order and no other:

1. an explicit executable (a `-D` property: `SD_TEST_PATCHELF` for the CMake registrations,
   `org.nd4j.cmake.contract.patchelf` for the harness);
2. the `DL4J_ZLUDA_PATCHELF` environment variable (the variable release workers attest);
3. the pinned, SHA256-verified download below a caller-supplied dependency root.

A source that is set but wrong fails; it never falls through to the next one. The result is run-checked against
`DL4J_PATCHELF_VERSION_PATTERN`. The upstream URL, version, asset, SHA256 and that pattern each occur exactly once in
`libnd4j`, and so does the resolution **order**: `dl4j_patchelf_select_source` is the only place the order is written
and `$ENV{DL4J_ZLUDA_PATCHELF}` is read in exactly one place, there. It answers `explicit`, `environment`, `pinned` or
nothing, without downloading or running anything. Production (`ZludaConfiguration.cmake::resolve_zluda_host_tools`)
and the harness act on the answer through `dl4j_resolve_patchelf`; the CMake test registration asks the answer
through `dl4j_patchelf_contracts_registered`. `setup_zluda_patchelf_download` is deleted (the download is
`dl4j_patchelf_download` in `PatchelfResolution.cmake`) and `ZludaConfiguration.cmake::zluda_require_host_tool`, still
used for the linker, is a thin wrapper over `dl4j_require_host_tool`. The harness reaches the resolver through
`cmake -P libnd4j/cmake/ResolvePatchelf.cmake`. The dependency root is a parameter because `CMAKE_BINARY_DIR` in `-P`
mode is the working directory. `SharedRuntimeAliasContractTest.cmake` requires `TEST_PATCHELF` and always selects the
`zluda-amd` policy; there is no skip branch.

**The pinned asset is a Linux x86_64 binary, so "can the pinned patchelf be used" is a property of the build host and
is written once**: `dl4j_patchelf_pinned_host` (host OS Linux and CPU `x86_64|amd64|AMD64`). The download's host
check and `dl4j_patchelf_select_source` both call it, so the registration of the patchelf contracts and the download
cannot disagree. The registration condition is therefore: an explicit `-DSD_TEST_PATCHELF`, or `DL4J_ZLUDA_PATCHELF`,
or a pinned-capable host, and an ELF packaging host. Linux x86_64 registers `shared_runtime_alias_contract` and
`sdx_zluda_patchelf_contract`; Linux aarch64 registers them only with an explicit patchelf and otherwise skips the
registration without failing the configure; macOS and Windows never register, even with one.
`PatchelfSourceSelectionContractTest.cmake` executes these rows by naming the build host.

**Whether the packaging of a given *target* edits ELF files with patchelf (and so requires one) is a different
question, about the target platform, and is answered once**: `dl4j_elf_packaging_host()` in
`libnd4j/cmake/ElfPackagingHost.cmake` (`UNIX AND NOT APPLE`, the only place that expression is written for this
purpose). `StageSharedRuntime.cmake` (the RUNPATH and `--replace-needed` block of the `zluda-amd` policy),
`CudaConfiguration.cmake` (the patchelf requirement) and `BuildSDX.cmake` (the SDX requirement) call it instead of
restating the condition, and none of them calls a patchelf resolver function. It is a separate tiny file because
`StageSharedRuntime.cmake` runs in `cmake -P` script mode at build time and needs this one function, not the download
and resolution machinery. ZLUDA configures on Linux x86_64 and Windows x86_64 only; the `zluda-amd` policy name is also
selected for Windows ZLUDA builds, but Windows resolves no patchelf and never reaches the ELF block, so no Windows
patchelf asset exists or is needed.

### 3a. Every producer of the `zluda-amd` policy forwards the resolved patchelf

There are two producers: `CudaConfiguration.cmake::configure_cuda_linking` (nd4jcuda) and
`BuildSDX.cmake::configure_sdx_triton_linking` (the standalone SDX target). The second passed
`-DRUNTIME_POLICY=zluda-amd` without `-DPATCHELF_EXECUTABLE`. SDX now forwards the executable `setup_zluda()` resolved
(`ZLUDA_PATCHELF`, a directory-scope variable that every function called from there sees), with the same
configure-time requirement as nd4jcuda; it never resolves patchelf itself.
`SdxZludaPatchelfContractTest.cmake` runs the real `configure_sdx_triton_linking` in a child project, records the
evaluated POST_BUILD argv, runs that argv through `StageSharedRuntime.cmake` with a fixture closure and the real
patchelf (it must succeed and leave `$ORIGIN` RUNPATHs), and runs the pre-fix argv as a negative control (it must fail
with the patchelf FATAL). A `test_release.py` test and a `CmakeScriptContractTest` case fail if a third producer of
the policy appears that does not forward the executable.

The platform-tests harness reads the same variable from the surefire fork's environment, wired the way the pom wires
every other fork variable: `-Ddl4j.zluda.patchelf=<path>` feeding `<DL4J_ZLUDA_PATCHELF>` in
`<environmentVariables>` (empty default means "unset"). The explicit `-Dorg.nd4j.cmake.contract.patchelf=<path>`
property needs no wiring: surefire forwards Maven user properties to the fork as system properties.

The same rule applies to any packaging tool that production resolves from a pinned source: a contract does not
substitute a host tool for it.

### 4. RUNPATH and identity checks are exact matches

The `readelf -d` check is `[(]RUNPATH[)][ \t]+Library runpath: \[[$]ORIGIN\]`, i.e. the DT_RUNPATH entry is exactly
`$ORIGIN`; `patchelf --print-rpath` is compared with `STREQUAL "$ORIGIN"`, as before. Identity checks (the canonical
SONAME in `DT_NEEDED`, the manifest entries) stay exact list or bracketed matches. A check that can pass for a
superset of the intended value is a defect in the contract.

## Consequences

- `SharedRuntimeAliasContractTest` can now fail on a clean machine that has no patchelf and no network: it fails
  loudly at resolution, which is the intended outcome, not a skip.
- Configuring libnd4j with `SD_BUILD_TESTS=ON` on a Linux x86_64 build host resolves patchelf at configure time
  (download on first use) unless `-DSD_TEST_PATCHELF` or `DL4J_ZLUDA_PATCHELF` is given. On a host that can neither use
  the pinned asset nor has an explicit patchelf (Linux aarch64, macOS, Windows) the two patchelf contracts are **not
  registered and the configure does not fail**; a Linux aarch64 developer who wants them sets `-DSD_TEST_PATCHELF` or
  `DL4J_ZLUDA_PATCHELF`.
- Production on an ELF target whose build host cannot use the pinned asset still fails loudly at `setup_zluda()`
  unless `DL4J_ZLUDA_PATCHELF` is set; that is the existing contract and is unchanged.
- The pre-existing scripts plus the new ones (chunk pruning, partial linking, patchelf source selection, SDX ZLUDA
  patchelf) become executed tests. Whether each existing script passes today is unknown (none has ever run); the first
  harness run will show it.
- `release/aws/test_release.py` reads the pin from `PatchelfResolution.cmake` instead of `Dependencies.cmake`, asserts
  that `resolve_zluda_host_tools` only calls `dl4j_resolve_patchelf` (the order and the env read live in
  `dl4j_patchelf_select_source`, ordered explicit, environment, pinned host), and gains tests that the pin, the
  environment read and the pinned-host predicate each have one definition, and that every producer of the
  `zluda-amd` policy forwards the resolved patchelf.
- Accepted limitation: the partial-link fixture builds with `-DSD_LINKER=bfd` and plain C++ objects, so it proves the
  object list, not the CUDA link libraries, `mold`/`lld` selection or `SD_GCC_FUNCTRACE`'s `-ldw -lelf -lbfd`.

## Validation (deltas only)

- `CmakeScriptContractTest` (all cases, then individually via `-Dtest.cases.match=^<case id>`), run from
  `platform-tests` with `-Dbackend.artifactId=` set and output through `tee`. No full registration gate and no broad
  suite. Because `platform-tests/pom.xml` changed, run `bash tools/agent-workflow/pt_test_compile.sh <backend> <tag>`
  alone first.
- The `release/aws/test_release.py` tests that read these files:
  `test_linux_zluda_host_tools_follow_the_attested_contract`,
  `test_patchelf_resolution_and_pinned_host_have_one_definition` and
  `test_every_zluda_amd_staging_producer_passes_the_resolved_patchelf`.
- `PatchelfSourceSelectionContractTest.cmake` (Linux x86_64 registers; Linux aarch64 without patchelf does not
  register and does not fail; aarch64 with an explicit or environment patchelf registers; Darwin/Windows do not) and
  `SdxZludaPatchelfContractTest.cmake` (red against the pre-fix `BuildSDX.cmake`: the recorded argv lacks
  `-DPATCHELF_EXECUTABLE`; green after), each as its own harness case.
- Red then green for contract 1: against a `PartialLinking.cmake` that scans the object directory,
  `partial_linking_object_list_contract` must fail with "Partial linking linked a stray object"; against the
  `$<TARGET_OBJECTS>` response file it must pass.
