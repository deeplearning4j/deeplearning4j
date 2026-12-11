# Agent workflow tooling

Extracted from the 2026-10 emitter-consolidation campaign (kompile session
c6a7a362, "Unify Vulkan, MLIR, and Triton IR Emitter Lowering", Oct 10–21).
That session ran ~60 dispatches at ~9 concurrent workers with ONE native
build slot and no worker builds/tests. These are the mechanisms that made
that work, promoted from /tmp scripts into the repo.

## The core idea: workers syntax-check; coordinators validate linked artifacts

Workers never build. A worker checks frontend syntax/sema of every touched file
with the kompile `lsp` tool, `lsp action=check`: the language server that owns the
file (clangd for C/C++/CUDA, jdtls for Java, another server elsewhere) analyses it
against the project's recorded compile commands, with no object file, no link and
no ccache interaction. This decouples writers from the single build slot.
**Syntax/semantic-only or provisional coverage is not linked validation**: it
cannot prove build inclusion, symbol resolution, registration, runtime
correctness, or performance. Java `test-compile` is likewise not a runtime
test. Only coordinator build + gate + tests validate the resulting artifacts.

### The check tool

```text
lsp action=check file_paths=[<every touched file>] [backend=[cpu,cuda,...]] [compile_db=["NAME=PATH"]]
    [overlay=<dir> overlay_root=<dir>] [timeout_ms=180000] [settle_ms=1500] [max_dependents=3] [jobs=N]
```

| Argument | Use for |
|---|---|
| `file_paths=[...]` | **Every touched file**, in any language that has a language server. |
| `backend=[...]` | Required databases: each is checked and must give every file a verdict (`NOT_APPLICABLE` on a required backend fails). Without it only the `defaultBackends` of `.kompile/lsp-check.json` are checked. |
| `compile_db=["NAME=PATH"]` | Adds or overrides one database for the call (a build directory or a `compile_commands.json`). |
| `overlay=<dir>` `overlay_root=<dir>` | Staged edits, checked as unsaved buffers (see "Overlay staging"). |
| `timeout_ms` `settle_ms` `max_dependents` | Per-check limit, how long to wait for diagnostics to settle, and how many directly-including sources check a header (defaults 180000, 1500, 3; `max_dependents=0` means all). |
| `jobs` | Concurrent file checks (default: half the CPUs, at most 8). |

Each file gets one verdict line per backend and checking context, then one `FILE`
line with the per-file outcome, then the overall verdict:

```text
VERDICT backend=<name> file=<path> status=PASS|FAIL|NOT_CHECKED|NOT_APPLICABLE context=EXACT|INCLUDER|INFERRED|PROJECT [via=<includer>] [reason=...] [errors=N warnings=M] [overlay] [(detail)]
  error <file>:<line>:<col> [tag] <message>
FILE <path> PASS|FAIL (<problems>)
OVERALL PASS|FAIL
```

`overlay` is a flag on a verdict that read a staged buffer, not a context. The
`error` lines list the first compile errors of a `FAIL`. The tool result is flagged
as an error when `OVERALL` is `FAIL`.

### Invariants (these were all real bugs during the campaign)

1. **A file nothing checked is a FAILURE, not a pass.** `OVERALL PASS` needs every
   file to have at least one `PASS` and no `FAIL` or `NOT_CHECKED` (its `FILE` line
   reads `FAIL (zero checks ran)` otherwise). Agents repeatedly treated "no TU
   matched" as green; the tool fails closed on it.
2. **`OVERALL` is the verdict.** A `NOT_CHECKED` verdict is a failed check, not a
   compile error, and it proves nothing about the source either way:
   - `TIMEOUT`: re-run with a larger `timeout_ms`. Heavy CUDA template TUs
     exceed the 180s default.
   - `CHANGED_DURING_CHECK`: the file changed while it was being checked (another
     agent edited it); re-run once it settles.
   - `SERVER_ERROR`, `INTERRUPTED`, `BUSY` (another check holds that server): re-run.
   - `OVERLAY_TOO_LARGE`: more staged files than the server holds open; check the
     overlay in smaller batches.
   - `NO_SERVER`: the language server binary is missing; the tool prints an install
     hint.
   - `NO_DATABASE`: a database you required is not configured or has no build on
     disk; build it, or pass `compile_db=["NAME=PATH"]`.
   - `MISSING_FILE`: the path does not exist.
3. **Headers have no compile row of their own.** A header is checked through up to
   `max_dependents` source files in that database that directly `#include` it
   (`INCLUDER`, `via=` names each source). A header no source includes directly is
   checked alone with clangd's interpolated command (`INFERRED`). Batch header
   edits — each one triggers a wide rebuild. A new source that is not in the
   database yet is `INFERRED` from its same-directory siblings: provisional, not
   proof that CMake will compile it.
4. **Ownership comes from the database.** `EXACT` means the file has its own compile
   row, whatever its directory name suggests. A database that compiles nothing in a
   file's directory (and has no includer for it) reports `NOT_APPLICABLE` there
   (`helpers/cuda` under `cpu`): correct unless that backend was required, and a file
   that no database checked still fails.
5. **nvcc rows are checked by clang's CUDA frontend.** nvcc compile rows are
   translated to clang CUDA flags for clangd: that is clang's frontend, not
   cicc/ptxas, so device-codegen errors still need the coordinator's real build.
6. **A `PASS` covers what the database's configuration compiles.** Code the recorded
   defines preprocess away (an `#if HAVE_ARMCOMPUTE` block with the macro 0) is not
   analysed; name a database that enables it, e.g. `backend=[android-tensor-g3]`.

### The check contract

C/C++/CUDA files run one clangd per compile database. The databases come from
`<repo>/.kompile/lsp-check.json`: `compileDatabases` maps a name to a build
directory or a `compile_commands.json`, relative to the repo root, and
`defaultBackends` lists the names checked when `backend` is not given. Every
other database is checked only when named in `backend`. Here:

| Database | Path | Checked by default |
|---|---|---|
| `cpu` | `libnd4j/blasbuild/cpu` | yes |
| `cuda` | `libnd4j/blasbuild/cuda` | yes |
| `tpu` | `libnd4j/blasbuild/tpu` | yes |
| `vulkan` | `libnd4j/blasbuild/vulkan/linux-x86_64` | yes |
| `cuda-cudnn` | `libnd4j/blasbuild/cuda-cudnn` | yes |
| `zluda-miopen` | `libnd4j/blasbuild/zluda-miopen` | yes |
| `levelzero` | `libnd4j/blasbuild/levelzero` | only when named |
| `cpu-selective` | `libnd4j/blasbuild/cpu-selective` | only when named |
| `android-tensor-g3` | `libnd4j/blasbuild/android-tensor-g3` | only when named |

`backend=[...]` makes those databases AND a per-file verdict on each of them
mandatory: name every backend that compiles a touched file (group paths by their
required backends; never infer coverage from a directory name). Without it only
the default databases are assessed and the others are not certified.
`compile_db=["NAME=PATH"]` adds or overrides a database for one call. Some sources
compile only in a database outside the default set (ACL and NNAPI in
`android-tensor-g3`, Level Zero in `levelzero`, the selective-type lane in
`cpu-selective`), so those files need `backend=[...]` naming it.

A database is a build product: the `levelzero` one is written by the CMake configure
inside `bash tools/agent-workflow/native_build.sh levelzero <tag>`, once per
configure, and nothing else generates it. The Level Zero chip requires MLIR
(`libnd4j.mlir=ON` in its Maven profile; the configure aborts without `HAVE_MLIR`),
so a database configured before that rule has no `-DHAVE_MLIR`, which
`libnd4j/blasbuild/levelzero/CMakeCache.txt` shows as `HAVE_MLIR:BOOL=OFF`. Under
that database a file's MLIR-gated code is preprocessed away and its verdict does
not cover it. Regenerate it with the build command above (never `clean`); until
then replay the file through the `cpu` database with the Level Zero defines:
`ks_syntax_sibling_flags cpu <file> SpirvModuleCompiler.cpp -DHAVE_LEVELZERO=1
-I<repo>/libnd4j/blasbuild/levelzero/levelzero_install/include`.

The `context=` of a verdict says how the file was reached: `EXACT` (its own compile
row; also shown on a `NOT_APPLICABLE` or `NO_DATABASE` verdict, which reached
nothing), `INCLUDER` (a header, through a source that directly includes it),
`INFERRED` (clangd's interpolated command: a header no source includes, or a new
source judged by its directory's siblings; provisional) and `PROJECT` (a file in
another language, checked by its own project's language server). Staged buffers
(see "Overlay staging") are not a context: the verdict carries the `overlay` flag.
A default database with no build on disk is skipped with a note
(`skipped backend '<name>': no build at <path>`) rather than failing the call; name
it in `backend=[...]` and its absence is `NO_DATABASE`.

The tool result is the evidence: paste its `VERDICT` and `OVERALL` lines into the
report. A verdict describes the bytes the language server read (the file on disk,
or the overlay buffer) when the check ran. It does **not** fingerprint every
generated header or toolchain binary, prove installed-binary provenance, or prove
runtime correctness.

`coverage_summary.py LOG... [--expect-lane NAME ...]` reports distinct row/dtype
cells, not executed coverage. It rejects empty inputs, malformed/conflicting
cells and missing required lanes. `--distinct-rows` explicitly requests the
legacy overlapping row buckets. Do not merge unrelated artifact snapshots.

`edit_history.py FILE_SUBSTRING [--session ID ... | --all-sessions | --transcript PATH ...]
[--since T] [--until T] [--show N [--full]]` lists every Edit/Write and kompile
edit/write/edit_batch call recorded in this repository's Claude Code transcripts:
local time, worker `agent_name`, and `ok`/`ERR` (an `ERR` call changed nothing).
`--show N` prints that edit's old/new text. Use it to find which edit between two
builds introduced a regression, especially in untracked files (git has no history
for them) and because the kompile `diff_index` misses most subagent edits. The
default source is the most recent session; `T` is `HH:MM` or `"YYYY-MM-DD HH:MM"`.
It is read-only and never a substitute for reading the current file.

### Isolated regression fixtures

```bash
cd platform-tests
python3 -B workflow/test_agent_workflow.py -Dbackend.artifactId=nd4j-native
```

These tooling tests use fake Maven commands and temporary libnd4j trees, not
installed backend binaries or native builds, and run no compiler. They exercise
wrapper gate counts and batch exits, stale-class refusals, durable evidence, unique
logs, the source-census hook, coverage parsing, patch preflight/idempotence, and
overlay staging (seed/diff/apply states, `which-backends`). They do not replace
backend platform-tests or performance qualification.

The test-patch template derives the test root from its checkout or explicit
`--repo-root`, confines resolved paths to `platform-tests/src/test/java`,
requires unique anchors, and preflights all files (including virtual same-file
edits) before writing. Cascading edits must be combined into one patch.
Writes are atomic per file, not a cross-file transaction; hold file ownership
through application. `--help` and no arguments never apply edits.

## Overlay staging (edits while a build freezes saves)

A full native rebuild freezes saves under `libnd4j/` for 45+ minutes. Workers
stage their native edits in an overlay directory instead of the tree, check them
with `lsp action=check`, and the coordinator applies the whole batch in one save
window after a drift check. The tree stays byte-stable for the in-flight build;
ccache is untouched. One entry point for staging (2026-11-12; supersedes the
per-session `ovl_*.py` scripts in `~/.cache/`, which remain for overlays still in
flight):

```bash
python3 tools/agent-workflow/overlay_staging.py seed <overlay> [--new] <rel>...
python3 tools/agent-workflow/overlay_staging.py apply <overlay> [--check] [--adopt rel,...]
python3 tools/agent-workflow/overlay_staging.py diff <overlay>...
python3 tools/agent-workflow/overlay_staging.py which-backends <rel>...
```

`<rel>` is a path under `libnd4j/include`. Manifest `<overlay>/.seed.json` records
each seeded tree file's sha256 (and NEW files seeded with `--new`, which have no
tree counterpart). `apply --check` reports per file: `READY`, `NEW_READY`,
`NEW_CONFLICT` (the tree path appeared after the file was recorded NEW), `DRIFT`
(tree changed after seeding; merge by hand), `UNSEEDED` (no hash recorded). A plain
apply refuses unless every file is READY/NEW_READY. Adoption is explicit:
`--adopt rel,...` records the current tree hash once you have reviewed the staged
change with `diff`; it never adopts silently.

The script stages, diffs and applies; it does not check. Check the staged bytes with

```text
lsp action=check overlay=<overlay> overlay_root=libnd4j/include file_paths=[libnd4j/include/<rel>, ...]
```

which sends every file under `<overlay>` to the language server as an unsaved
buffer for `libnd4j/include/<rel>`, so staged edits are checked without touching
the tree (`backend=[...]` and the other arguments work as usual).
`which-backends <rel>...` lists every compile database under `libnd4j/blasbuild`,
at any nesting depth (`vulkan/linux-x86_64`), with its entry count and which of the
files it compiles; use it to choose `backend=[...]`. A NEW file has no compile row
of its own: its verdict is `INFERRED` from its directory's other rows, which is
provisional.

Overlay verdicts are provisional: they prove the overlay bytes pass the language
server, not the tree bytes. After `apply`, check the tree files themselves (no
overlay) and post SAVED only on `OVERALL PASS`:

```text
lsp action=check file_paths=[libnd4j/include/<rel>, ...]
```

`apply` prints that command, with the files it wrote, on its `NEXT` line.

## Build & gate chain

Use the repository wrappers, invoked with `bash` (no executable bit needed),
not per-round copies in `/tmp`. They derive the repository from their own
location, so the caller's working directory is irrelevant; test commands
always run in `platform-tests/` with an explicit backend. Advance to the
next command only after the previous one succeeds; a failed build or
test-compile must stop the chain.

```bash
bash tools/agent-workflow/native_build.sh <cpu|cpu-selective|cuda|cuda-cudnn|zluda-miopen|vulkan|levelzero|tpu> <tag> [--with-api | --types=<list>]
bash tools/agent-workflow/java_install.sh <tag> [:module ...]   # default :nd4j-common :nd4j-api
bash tools/agent-workflow/pt_test_compile.sh <backend> <tag>
bash tools/agent-workflow/run_test_batch.sh <backend> <tag> -- \
  KernelSpecCatalogConsistencyTest 'MyParameterizedTest#method*'
```

**Live-activity guard (exit 75).** The kompile lane serializes only `high` launches, and plain cpu batches,
`kompile.footprint=small` batches and `pt_test_compile.sh` are `low` (`.kompile/resource-policy.json`). So the
three wrappers that write or read shared state check the process table themselves before they start
(`workflow_guard.sh`). On a conflict they print the conflicting processes and exit **75** before anything ran.
Relaunch once those processes exit. The conflicts:

| Wrapper | Refuses while |
|---|---|
| `pt_test_compile.sh` | any test run (a wrapper, or `mvn` in `platform-tests`) or another test compile is alive, or a native build is installing jars for its backend |
| `native_build.sh <chip>` | a test run or test compile is alive on a backend whose classpath the chip replaces: cpu/levelzero/tpu cover `nd4j-native`, `nd4j-levelzero` and `nd4j-tpu` (shared `nd4j-cpu-backend-common`); cuda/cuda-cudnn/zluda-miopen cover `nd4j-cuda-12.9` and `nd4j-zluda-12.9`; vulkan covers `nd4j-vulkan`; `--with-api` covers every backend; cpu-selective installs nothing |
| `run_test_batch.sh` | a test compile is alive, or a native build is replacing its backend's jars |

A run whose backend can't be read (a bare `mvn` without `-Dbackend.artifactId`) conflicts with everything.
Native builds of different chips never conflict with each other: each has its own `blasbuild/<chip>`, and
`buildnativeoperations.sh` locks it. The check runs once, at start. Self-test:
`bash tools/agent-workflow/test_workflow_guard.sh`.

The batch runs `kernelspec_gate.sh [backend] [tag] [expected-count]` first;
the standalone gate defaults to `nd4j-native`, `adhoc`, and **3** expected
tests (`kernelSpecsMatchOpTable` + `laneCoverageTablesBuild` +
`referenceLaneAgreesWithNative`) with zero skips. The third makes the gate
measure values: a reference cell that is MISMATCH, MODE_DIVERGENCE,
CONTRACT_VIOLATION, LANE_THREW or NATIVE_THREW (a cell that compared nothing),
or an UNFAITHFUL/REPLAY_FAILED RowGraph, fails the gate. It reads the same
native catalog report the first two built, so it adds no sweep. Zero executed tests, a count mismatch, missing test summary, any
test errors/failures, or a Maven/tee failure rejects the gate. Every gate
run -- pass or fail -- also records into the coverage ledger; see below.
`kernelspec_registration_gate.sh [backend] [tag]` runs the registration half
alone (`catalogRegistrationHasNoIssues`: no lane emission, no coverage sweep,
about two seconds of test time against the gate's ten minutes on CPU). Run it
first after a native build to catch a bad row early. It records nothing and
does not replace the gate: only the sweep finds an emission defect.

**Gate reuse.** The gate takes about sixteen minutes on CPU, and every batch of every session used to run it
again even when nothing it reads had changed. `kernelspec_gate.sh` states its inputs and keeps each pass under
`~/.cache/dl4j-kernelspec-gate/` (`DL4J_GATE_REUSE_DIR`): a gate that already passed for identical inputs is
reported from that record (`GATE_REUSED=<key>`, with the earlier run's `gate.passed-run.log` and
`catalog-report.txt` copied into the log directory) and exits 0 without starting Maven. A record has two parts and
both must match.

*The key* names the static inputs and no jar. By content: `KernelSpecCatalogConsistencyTest.java`, everything under
`platform-tests/src/test/resources/` (goldens and other test resources), the JUnit extensions the gate JVM
auto-detects (`tests/extensions/`, `OpCoverageLedgerExtension.java`), `platform-tests/pom.xml`, the parent `pom.xml`
and `.mvn/`, `kernelspec_gate.sh` and `workflow_common.sh`. As text: the backend, classifier, test profile,
expected count and every `--define` property except the *location* `dl4j.test.results.dir`. Jars always resolve from
`~/.m2/repository`; `maven.repo.local` is refused like every other per-batch location.

*The classpath record* (`<key>.classpath`) is what the passing run's own test JVM had, read from that run's surefire
report (`<gate log dir>/surefire-reports/TEST-...KernelSpecCatalogConsistencyTest.xml`): for every classpath jar its
sha256 (jars under `org/eclipse/deeplearning4j/`) or size and modification time (others), the sha256 of the installed
`.pom` of every project artifact on it, and the size and modification time of every native library JavaCPP extracted
from those jars. A gate reuses the record only when every line is unchanged, so installing a jar that is not on this
gate's classpath (another backend, an unrelated module) ends nothing, while any change to a jar the gate JVM was
started with ends the reuse. The CUDA gate runs multi-backend, so its classpath carries `nd4j-native` too. The
extracted-library lines are checked in the JavaCPP cache (`~/.javacpp/cache`): where that cache holds no
extraction of a jar, JavaCPP extracts it from the verified jar, which is no change; where it holds one, it must equal
the record; and a cache that holds the extraction of a jar the record never saw extracted ends the reuse.

It fails closed: a pass is kept only when the inputs read before the run equal the inputs read after it, the surefire
report is this run's own clean 3-test report for this backend, every classpath entry is an existing jar or the
module's own `classes`/`test-classes`, no classpath jar changed after the run began, and the record verifies again after
everything else. No report, no record; records older than a day are refused (devices and drivers are not inputs);
inputs that cannot be stated mean the gate runs. A reused gate runs no test, so it records nothing in the coverage
ledger and compiles no test source. `DL4J_GATE_REUSE=0` forces a real run.
`kernelspec_gate.sh <backend> <tag> 3 --inputs` prints the static inputs, `GATE_KEY=` and `GATE_RECORD=reusable (...)`
or `GATE_RECORD=not reusable: <reason>` without running anything. The batch passes its gate no `--define`.

*Concurrent gates.* Gates may run at the same time in the same record directory. Every file of a record is
written as a temp file in that directory and renamed into place, `.pass` last, and `.pass` names the sha256 of the
other four files. A lookup copies the five files once into a private snapshot and trusts it only if each copy matches
the sha256 `.pass` names, so it sees one complete record or none (`no complete record ... being replaced`), never a
mixture; files of two interleaved writers fail that check and are not reused. Temp files of a killed gate older than
a day are removed on the next publication.

The batch invokes each supplied selector in a separate stage and retains a
nonzero exit even with `--continue-on-failure`. Optional
`--benchmark-selector SELECTOR` stages run only after every correctness
stage succeeds. See [batch conventions](verification_batch_conventions.md).

- `--with-api` is the **only** accepted native-build option, and only for
  `cpu`: it adds `:nd4j-api` to the reactor, which also builds the libnd4j
  source-tree zip that nd4j-api's cpu profile depends on. Without it the zip is
  skipped; install a changed nd4j-api with `java_install.sh`. Backend flags,
  preset/bindings module sets, 12 build threads (`make -j12`; an explicit `-j`
  bypasses buildnativeoperations.sh's RAM-based job cap), Triton ON and the
  compiler-cache contract are fixed. The cache binary is `DL4J_COMPILER_CACHE`
  (default `$HOME/miniconda3/bin/ccache`), passed to CMake as `CCACHE_PROGRAM`
  and wrapped in `blasbuild/<chip>/smart_ccache.sh`; configure fails if the
  wrapper invokes any other binary. No native-build invocation runs tests.
- **The wrappers take no locks.** Admission, queueing and capacity belong to the kompile harness
  (`.kompile/resource-policy.json`, `edit_coordinator action=query_activities`). Do not take a lock, write chain or
  waiter scripts around the wrappers, or wait for other sessions' processes to disappear.
- **Shared target, cache and repository.** Every wrapper uses the one `platform-tests/target`, JavaCPP's default
  cache `~/.javacpp/cache` (JavaCPP locks its own extraction) and the one local Maven repository `~/.m2/repository`;
  a `--define` of `platform.tests.buildDirectory`, `org.bytedeco.javacpp.cachedir` or `maven.repo.local*` is refused,
  so no wrapper makes a per-batch copy of the compiled classes, of the extracted native libraries or of the installed
  jars. Sharing `target/` is safe because a test stage runs `mvn surefire:test` only, never the
  lifecycle (which re-runs delombok and the compiler into `target/` under other batches' forks); its reports go to
  `<log dir>/surefire-reports`. The gate child of a batch gets no `--define`.
- **Test wrappers never compile.** `run_test_batch.sh`, `kernelspec_gate.sh` and `kernelspec_registration_gate.sh`
  refuse to start (exit 2, `platform-tests classes are stale ...`, no Maven run) when the files under
  `platform-tests/src`, the poms or the installed nd4j/dl4j jars (backends, presets, backend-common and libnd4j
  excepted: a native build never makes the test classes stale) differ from the stamp
  `platform-tests/target/.workflow-test-classes` the last `pt_test_compile.sh` wrote. A compile inside a batch rewrote
  `target/test-classes` while another batch's Surefire scanned it, and that batch silently ran 0 tests; two stale
  batches also both compiled into the same tree. So whoever installs a jar or saves platform-tests runs
  `pt_test_compile.sh <backend> <tag>` as its own launch, alone, and posts "classes current" before any batch starts.
  A current batch prints `platform-tests classes are current; no compile`. The `platform-tests/src` part of the
  stamp is the files' **content** (relative path + sha256, ~0.2 s for the tree), not their mtime: a touch, a save
  without a change, or a revert to identical bytes keeps the classes current, and only a real edit makes them stale.
  A stamp written before content hashing (path, size, mtime) is still accepted while it matches; the next
  `pt_test_compile.sh` rewrites it. Self-test: `bash tools/agent-workflow/test_content_stamp.sh`.
- **Private evidence.** Every batch and gate starts its test JVMs with
  `-Ddl4j.test.results.dir=<its WORKFLOW_LOG_DIR>/test-results` and passes the same directory to its coverage tallies
  as `--run-dir` (see "Coverage ledger"), so a tally never holds a concurrent batch's evidence. It refuses a `--define`
  of `dl4j.test.results.dir` of its own. Only `run_test_batch.sh --delta` keeps `~/.dl4j/test-results`, which it reads.
- When replacing wrapper files, replace them by rename, never in place: bash reads a running script from its file.
- **Wrappers are immune to in-place edits while they run.** Bash reads a running script from its file at a byte offset,
  and the kompile `edit` tool writes in place (same inode), so before 2026-11-14 an edit to a wrapper that a queued batch
  had open made that batch run garbage (`run_test_batch.sh: line 53: ,: command not found`).
  Every top-level wrapper therefore wraps its whole body in one `{ ... exit "$?"; }` group, which bash parses completely
  before running anything; an edit then reaches only wrappers launched afterwards. New wrappers must do the same.
  `workflow_common.sh` is only `source`d, which reads the whole file first. Wrappers start each other with
  `bash <path>`, never by executing the file (this directory is not tracked by git, so execute bits are not recorded).
  Proof and tests: `~/.cache/c658a921-awimmune/REPORT.md`.
- `java_install.sh` is the wrapper form of a Java-only
  `mvn install -DskipTests -pl <modules>`. It refuses native modules (`:libnd4j`,
  presets, backend-common, backends); those go through `native_build.sh`.
  A module that a Maven profile adds to the reactor gets that profile: `:nd4j-common-tests`
  (the test-result store and the JUnit extensions) is in the reactor only under `-Pplatform-tests`
  (`nd4j/pom.xml`), so `java_install.sh <tag> :nd4j-common-tests` passes it.
- The **KernelSpec registration gate is opt-in** in `run_test_batch.sh`: pass `--gate`
  (`--delta` implies it). Run only the selectors that cover the change; run the gate only
  when the user explicitly asks for it. When the gate runs, a gate failure
  always stops the batch, including when continue-on-failure was requested.
- Do NOT rebuild nd4j-api in the same window an agent is running
  op-codegen. Codegen order (three failed passes taught this):
  `install nd4j-api -> regenerate namespace -> reinstall nd4j-api`, with a
  diffstat check that generated files only gained expected entries.

### Selective-datatype lane (`cpu-selective`, INC-6d39a6852ec3)

Every other lane defines every `HAS_*` datatype macro, so `#if defined(HAS_X)` / `#ifndef HAS_X` code is never
compiled with the macro off. `native_build.sh cpu-selective <tag> [--types=<list>]` builds libnd4j for the CPU
with `-Dlibnd4j.datatypes=<list>` and the `cpu` chip's other flags. The default list is `bool;int32;int64;float32`.

- **Own directory.** `libnd4j/blasbuild/cpu-selective` has its own `CMakeCache.txt`, `smart_ccache.sh`,
  `.ccache_hashes`, build lock and `compile_commands.json`. `blasbuild/cpu` is neither read nor written. Never
  `clean`. The compiler-cache contract is unchanged. Its first run is a full native build (new ccache keys).
- **Native-only, never installed.** The reactor is `-pl libnd4j` and the Maven goal is `compile`: libnd4j's native
  build is bound to compile, so no package, install or deploy phase runs and nothing reaches `~/.m2`. A selective
  artifact that tests consumed would silently narrow every type they exercise. The wrapper refuses any
  install/deploy/package/verify goal for this chip, and `workflow_backend` refuses `cpu-selective` as a test
  backend.
- **Reads its own result back.** Pass or fail, the wrapper copies `flags.make`, `include/config.h`, the
  `CMakeCache.txt` `SRCORE_*` lines and `type_availability.resolved` into `<log dir>/selective-evidence`
  (`SELECTIVE_EVIDENCE=`). It then exits nonzero unless the build's own resolved type record
  (`type_availability.resolved`, from `cmake/TypeAvailability.cmake`) says `MODE=SELECTIVE` with
  `REQUESTED=<list>`, `flags.make`'s `-DHAS_*` set equals the record's `HAS`, and `SD_SELECTIVE_TYPES` is 1 in both
  `flags.make` and `config.h`. Until the type-availability unit lands, the record is absent and the lane is RED by
  design. That recorded red is the unit's "before".
- **Recorded before state (2026-11-18, INC-6947e2d81ad8): the lane does not reach the read-back; it fails to
  COMPILE.** NDArray's scalar API is gated by `HAS_DOUBLE`, so code that hands a `double` carrier scalar to an
  NDArray (`p<double>`, `operator+`/`operator*=` with a double, `assign(double)`) cannot compile in the default
  `bool;int32;int64;float32` build. First failing sites per run: `graph/kernelspec/impl/DelegatedComposition.cpp:341`,
  `DelegationCompletion.cpp:144`, `DerivedDelegationHelper.cpp:603` (c6a7-before-2), then `RowDispatchDescribe.cpp:355`,
  then `ops/declarable/generic/blas/matmul.cpp:60/:382` (c6a7-before-5). The fix is the carrier-type scalar overloads
  in the type-availability unit (a carrier axis in the one type table); the completeness proof is the lane
  AFTER-run, not site enumeration. The lane's default list is never widened to include `double` to make it compile.
- It runs only through `native_build.sh`, which classes it as a native build. It is serialized, admitted, and
  never concurrent with another native build.

### Environment and log paths

| Knob | Contract |
|---|---|
| `MVN` | Absolute executable file; defaults to `$HOME/dev-apps/mvn/bin/mvn`. Empty/relative/non-executable values fail; never falls back to PATH. |
| `DL4J_COMPILER_CACHE` | Native build only: absolute executable file; defaults to `$HOME/miniconda3/bin/ccache`. All three CMake launcher/expected-cache flags and `SD_REQUIRE_COMPILER_CACHE=ON` use this same binary. Whitespace/glob characters are rejected because the existing downstream `CMAKE_ARGUMENTS` interface splits words. |
| `DL4J_GATE_REUSE` / `DL4J_GATE_REUSE_DIR` | `DL4J_GATE_REUSE=0` forces a real gate run; `DL4J_GATE_REUSE_DIR` moves the record directory (see "Concurrent gates"). |
| `WORKFLOW_LOG_ROOT` | Existing writable absolute directory, default `${TMPDIR:-/tmp}`. Each invocation creates its own `mktemp -d` child and prints `WORKFLOW_LOG_DIR=...`; no fixed log names shared across rounds. |
| `WORKFLOW_DELTA_STATE_DIR` | Only for `run_test_batch.sh --delta`: an absolute one-line path that is, or can be created as, a writable directory (checked before anything runs); default `$HOME/.dl4j/rowparity-baseline`. Each backend keeps its baseline catalog report in `<dir>/<backend>/catalog-report.txt` (see "Row-parity delta"). |

Backend aliases `cpu`/`native`, `cuda`, and `vulkan` map to `nd4j-native`,
`nd4j-cuda-12.9`, and `nd4j-vulkan`. Explicit `nd4j-*` artifact IDs are also
accepted. Vulkan test wrappers use `-Ptest-vulkan`. Test-compile defaults to
CUDA; the standalone registration gate defaults to CPU. Supply a backend
explicitly in coordinator commands. Tags accept letters/digits plus `_.-`
and must start with a letter/digit. Executable overrides are paths, not
shell command strings. Do not change compute targets, clear compiler caches,
or add backend/cache fallback flags to recover a failed run.

Logs are complete tee captures: `build.log`, `test-compile.log`, `gate.log`,
or numbered batch logs plus `stages.tsv` (stage, status, selector, log, backend).
A child gate also prints its own unique log directory into `00-gate.log`.
Retain these paths in reports; read the tee logs, not surefire report files.
Lock contention/invalid inputs exit 2; other failed stages exit nonzero.

### Backend-free stages

Every test stage must show the backend its JVM initialized (`Loaded [..] backend`,
`Primary: ..` or `Single backend mode: ..`). A class that never touches ND4J (a source pin that
only walks libnd4j) shows none, so it carries `@Tag(TagNames.BACKEND_FREE)` (`nd4j-common-tests`),
placed directly on the class. `workflow_test_stage` reads that tag from the compiled class under
`platform-tests/target/test-classes` (`class_tags.py`; the classes are the log's `Running <class>`
lines) and takes the tag value from `TagNames.java`. A stage is all tagged or all untagged: a mix
fails, naming both lists. A tagged stage must log NO backend line (the line fails it, naming the
class that was running) and `stages.tsv` records `none` in its backend column; every other test
stage records the requested backend. A tag inherited from a superclass or reached through a
meta-annotation is not read, so such a class stays on the backend-line check. A `--define` that
initializes ND4J for every class (`nd4j.coverage.dir`, `nd4j.debug`, `nd4j.verbose`) makes a tagged
stage fail; run the pins in a batch without it.

### Row-parity delta

A full `KernelSpecLaneRowParityTest` sweep takes hours per lane and re-runs pairs
whose recorded results are current. `rowparity_delta.py` names the `(lane, row)`
pairs that need a run, from three inputs: the catalog report the gate wrote
(`COVERAGE` and `COVERAGE_CALL_FORM` lines), the report of the last complete run
(the baseline) and the per-case results store
`~/.dl4j/test-results/results-<date>.jsonl` that `TestResultRecorderExtension`
appends to. A pair is the lane and row of a case display name
`LANE/row/DTYPE/VERDICT`; the row may contain a slash (`scalar/Op`), and an
engine without a `LaneUnderTest` lane (`hexagon`, `levelzero`, `metal`) is named
by the engine itself. A pair is a candidate when the current report has the lane serve the
row: the class runs a case for every cell the lane admits (`CENTRAL_TYPED_ADMISSION`, or `EMIT`
as older reports spell it; `coverage_tables.ADMIT` is the one admitted set every reader imports)
and for every `SUPPLY` cell (the slot's native op run as a native region). `SUPPLY` is never
admitted, so the counts keep a pair served only that way (`supplied`) apart from an admitted
one (`admitted`). A candidate needs a run when:

| Reason | Meaning |
|---|---|
| `failing` | a case of the pair has `FAIL`/`ERROR` as its newest result. Only records within `--run-window-hours` (default 3) of the pair's newest record count: a case display name changes with its dtype or verdict token, and the old name's last `FAIL` would otherwise outlive the fix. |
| `untested` | no result was recorded for the pair on this backend. |
| `changed` | the pair's cells (dtype, verdict, the cause of a decline, call forms) differ between the baseline and the current report, and the pair's newest result is older than the current report: a run after the report already describes its census. Not evaluated without a baseline. |

`SKIP` records (cases the case filter disabled) carry no result and are
ignored: a pair whose cases only ever ran as `SKIP` is `untested`, and a newer
`SKIP` never hides an earlier `FAIL`. `ABORT` counts as tested.

The age of the current report is its file modification time. A reused gate pass
hands the wrapper a fresh copy of the recorded report, so a `changed` pair that
already ran since that gate is run once more.

```bash
python3 tools/agent-workflow/rowparity_delta.py --backend nd4j-native \
  --current <gate log dir>/catalog-report.txt [--previous <baseline report>] \
  [--results-dir DIR] [--since-days N] [--run-window-hours H] [--lanes L1,L2] \
  [--json OUT] [RESULTS.jsonl ...]
```

`--backend` is the artifactId the results were recorded under. Results come from
every `results-*.jsonl` of `--results-dir` (default `~/.dl4j/test-results`;
`--since-days N` keeps the files dated today or up to N days before, so N=0 is
today only) plus any files named on the command line; naming files without
`--results-dir` reads only those files. The output is a count per lane, then the
values a run takes:

```text
DELTA_ROWS: bitcast,dual_rope
DELTA_MATCH: ^(ONEDNN_GRAPH/bitcast|OPENVINO/bitcast|TRITON/dual_rope|hexagon/dual_rope)/
DELTA_EMPTY=false
```

`DELTA_ROWS` is the value of `-Dkernelspec.rowParity.rows` (native sweeps only
those rows) and `DELTA_MATCH` the value of `-Dtest.cases.match` (a regex searched
in each case display name): exactly the listed pairs, not the lanes times the
rows. When nothing needs running, `DELTA_ROWS:` is empty, no `DELTA_MATCH` is
printed (an empty `test.cases.match` selects every case) and `DELTA_EMPTY=true`.
`--json OUT` writes the same result for scripts: `lanes` (counts per lane: `admitted`,
`supplied`, the three reasons, `skipped`, `run`; `admitted` + `supplied` = `skipped` + `run`),
`counts` (the same over every lane), `reasons` (rows per reason and lane), `pairs`, `rows`, `rows_csv`,
`match`, `match_bytes`, `match_oversize`, `empty`, and the inputs the numbers came
from (`backend`, `current`, `previous`, `report_time`, `run_window_hours`,
`results`, `unknown_engines`). The batch wrapper reads that file and never the
text. Exit status 0 means the delta was computed, 2 an unusable input.

`run_test_batch.sh <backend> <tag> --delta -- KernelSpecLaneRowParityTest`
applies it:

- After the gate passes it finds the gate's `catalog-report.txt` through the
  `WORKFLOW_LOG_DIR=` line of `00-gate.log` (for a reused gate pass that file is
  the copy of the recorded report), runs the tool against the baseline, and
  writes `00-delta.log` and `delta.json` into the batch log directory.
- Every selector that is exactly `KernelSpecLaneRowParityTest` (simple or
  qualified name, optionally with `#methods`) gets `-Dkernelspec.rowParity.rows`
  and `-Dtest.cases.match`; every other selector runs unchanged. The narrowed
  stages ignore `--expected-count`, because their invocation count follows the
  delta. A list or pattern that names the class is refused, and so is `--delta`
  without such a selector, `--define` of either property, and
  `--define dl4j.test.results.disabled=true` (any letter case, as Java reads it);
  all of this is validated before anything runs.
  `--define dl4j.test.results.dir=/abs/dir` makes the tool read that directory.
- Every other batch writes its results to a store below its log directory; a `--delta` batch reads and extends the
  shared `~/.dl4j/test-results`.
- An empty delta prints `DELTA_EMPTY=true` and skips each row-parity stage,
  recorded in `stages.tsv` with status `skipped-delta` and log `-`.
- The baseline is `<state dir>/<backend>/catalog-report.txt`, the state dir
  being `$WORKFLOW_DELTA_STATE_DIR` or `$HOME/.dl4j/rowparity-baseline`. The
  current report is promoted to it (`DELTA_BASELINE_PROMOTED`) only after every
  row-parity stage ran or was skipped and a second delta
  (`99-delta-after.log`, `delta-after.json`) finds no `changed` or `untested` pair
  left; `failing` pairs do not block it, the results store tracks them.
  Otherwise `DELTA_BASELINE_KEPT` says why, so an aborted run never hides a
  census change. With no baseline yet, every served pair is judged by
  `failing` and `untested` alone, and the first complete run seeds it.
- A failing delta stops the batch with exit 4 (`BATCH_FAILED=delta`). So does a
  match regex too long for one command-line argument (over 100000 bytes; the
  regex naming every served pair of the current catalog is about 85000 bytes).
  Run the class without `--delta` then.

The stdlib fixture check is `python3 tools/agent-workflow/test_rowparity_delta.py`:
synthetic reports and results in a temporary directory, and the wrapper's own
`--delta` code (option validation, the delta computation, the stage loop and the
baseline promotion) run with stand-ins for Maven and the coverage ledger. It
never starts the wrapper.

### Coverage ledger

`kernelspec_gate.sh` and `run_test_batch.sh` record automatically; nothing
else needs to be run to keep the ledger current. `coverage_ledger.py` itself
(ADR-0151) appends one JSON line per run to `.kompile/coverage/ledger.jsonl`
and rewrites a Markdown table with the delta against the previous run of
the same kind:

```bash
python3 tools/agent-workflow/coverage_ledger.py show [--backend B] [--last N]
python3 tools/agent-workflow/coverage_ledger.py diff --backend B --from N --to M
python3 tools/agent-workflow/coverage_ledger.py grad      # static gradient-coverage census
python3 tools/agent-workflow/coverage_ledger.py tests --log FILE --backend B
python3 tools/agent-workflow/coverage_ledger.py ops       # cross-backend per (row, lane) tally
```

`show`/`diff` read `ledger.jsonl` back; they never re-derive anything from a log.
Use `--kind rows|delegation|delegation-src|ops` to select a detailed view or delta.
Rows and delegation use the same backend-filtered catalog entry indexes;
`delegation-src` and `ops` index their own series and do not require `--backend`.

Every gate runs `record` (catalog, row and delegation views in one entry), then
`delegation-src` (source registration census, even on a failed gate), then `ops`
(the cross-backend tally below). Outputs: `latest-<backend>.md`,
`latest-rows-<backend>.md`, `latest-delegation-<backend>.md`,
`latest-delegation-src.md` and `latest-ops.md`.
`run_test_batch.sh` still records each correctness/benchmark stage as
`latest-tests-<backend>.md`; `grad` is the on-demand `latest-grad.md` census.

#### `ops`: per (row, lane) confirmed-working tally

Catalog/`record` admission is compile/admission-level only (a lane accepted the row
into its dispatch tables); it is not proof the lane executes the row correctly.
`ops` closes that gap by joining the latest catalog entry for *every* recorded
backend (lanes are backend-specific in practice, so this is a disjoint union, not
a merge of conflicting verdicts) against real per-case parity evidence, and
tallying each `(row, lane)` pair into exactly one state. A lane admits a row only through a
`CENTRAL_TYPED_ADMISSION` cell (or `EMIT`, the spelling older reports carry): the same admitted set
`coverage_tables.ADMIT` that every reader imports. A `SUPPLY` or `NATIVE_DEFERRED` cell is the lane
handing the row to native code, never admission and never a decline (ADR-0184 section 6), so it has
its own states and columns:

- `CONFIRMED`: the lane admits the row and a per-case parity result passed for it, with none failing.
- `ADMITTED_UNTESTED`: the lane admits the row but no per-case parity result was found for it.
- `DEFECT`: the lane admits the row but a per-case parity result failed for it, or the catalog's own cross-check lists an issue (`EMISSION_DEFECT` etc.) against one of its dtypes.
- `DECLINED`: the lane admits no dtype of the row and hands none of it to native code (the table keeps the top decline cause).
- `NATIVE_REGION`: the lane admits no dtype of the row and runs its native op as a native region (a `SUPPLY` cell).
- `NATIVE_DEFERRED`: the lane admits no dtype and every dtype is `NATIVE_DEFERRED`: a plan mechanism or an opaque-native op runs the row.
- `NOT_RUNNABLE`: every dtype declined with `PROBE_MISSING:DEVICE_PROFILE`: the lane was never probed here.

A case result recorded for a pair in either native state stays in its pass/fail counts and never
changes the state; `latest-ops.md` names every such pair with a failing case. Its delta section opens
with a note when the previous entry was recorded before recorder version 4 (which counted a `SUPPLY` or
`NATIVE_DEFERRED` cell as admitted): a pair that moved to a native state is then a change of the
admitted set, not of the catalogs.

A `(row, lane)` pair the catalog never emitted a `COVERAGE` cell for at all is
omitted rather than counted as `DECLINED` -- the lane never evaluated that row,
which is weaker than an explicit decline verdict.

Per-case evidence (pass **and** fail, attributed to a `(lane, row, dtype)` from the
test's own JUnit display name) comes primarily from
`~/.dl4j/test-results/*.jsonl`, which `TestResultRecorderExtension`
(`nd4j-common-tests`) auto-registers and appends to for *every* platform-tests
outcome, not just failures. Surefire tee logs (via `--log`, plus the latest
`tests` ledger entry's own log for each selected backend) only ever add FAIL
evidence on top of that -- a tee log's own `<<< FAILURE!`/`<<< ERROR!` lines are
the only per-case lines it ever prints, so it can never prove a pass:

```bash
python3 tools/agent-workflow/coverage_ledger.py ops \
  [--backend B ...] [--log FILE ...] \
  [--results-dir ~/.dl4j/test-results] [--results-file FILE ...] [--results-days N] \
  [--run-dir DIR]
```

`--run-dir` exists on `delegation-grid`, `primitives` and `native-sweep` too (see "Evidence selection" below).

Display-name attribution is class-specific and best-effort for two of the six
known lane-parity classes; `latest-ops.md` prints an attributed/seen count per
class every run so drift is visible immediately:

| Class | Display-name format | Confidence |
|---|---|---|
| `KernelSpecLaneRowParityTest` | `{LANE}/{row}/{dtype}[/...]` (`@ParameterizedTest(name = "{0}")` over its own `Case.toString()`) | high -- verified against real `~/.dl4j/test-results` records |
| `AttentionValueDimLaneParityTest` | `{LANE}/{row}/{dtype}/...` (`{0}/{1}/{2}/...` over `(LaneUnderTest, String row, DataType)`) | high -- verified |
| `ImageColorKernelSpecLaneParityTest` | `{LANE}/{row}/{dtype}` (same argument order) | high -- verified |
| `ConvGemmLaneParityTest` | free-text row prefix + `lane={LANE} dtype={DTYPE}` | medium -- heuristic (leading token = row), verified against real records |
| `ConvPoolBackpropLaneParityTest` | free-text row prefix + bare `{Lane} {DTYPE}` tokens, or no lane/dtype at all for its `*Skipped` assumption-failure methods | medium/none -- heuristic where tokens exist, otherwise unattributable by design |
| `VulkanConvPoolResizeTest` | plain method names (e.g. `separable`) | none -- no row/lane/dtype identity in the display name at all |
Recording is fail-closed. Any of the gate's three recorders (`record`,
`delegation-src`, `ops`) failing makes `kernelspec_gate.sh` exit **3**, even if
both registration tests passed. All three are attempted after a failed gate
too; the original gate status is printed on a recorder error.
Per-stage recording failure makes `run_test_batch.sh` append status 3 to
`stages.tsv`, stop immediately (even with `--continue-on-failure`), and exit **3**.
Without recording errors the gate retains its test status; correctness batch
failure exits 1, benchmark failure retains its stage status, and input/lane errors
exit 2. `coverage_ledger.py` exits 0 on success and 2 on input, parsing, Git,
evidence-read or persistence failure. Empty reports and missing requested gate
logs are errors, not successful empty snapshots. Each entry is one `write()` on an `O_APPEND` descriptor followed by
`fsync`, so concurrent recorders never interleave lines; readers skip a last line without its newline (an append
still in progress). Every `latest-*.md` view and the matrix are replaced by temp file and rename. Recorders take no
lock. Invalid JSONL fails on reading.

**Evidence selection.** By default a tally reads the newest `--results-days` files of the shared `~/.dl4j/test-results`
store, which does not say which batch wrote a line, plus the newest `tests` entry of each backend. Every batch and gate
(except `--delta`) passes `--run-dir <its log dir>`: the evidence is then exactly that run's own store,
`<run dir>/test-results/results-*.jsonl` (every day's file), and for `ops` only the `tests` entries whose `log` lies
below the run dir. A concurrent batch's evidence cannot enter, and its tallies describe that batch (an explicit
`--results-file` still wins). A batch's tally is therefore narrower than the cumulative one by design.

**A ledger without a catalog.** Only a gate run records a catalog entry (`record`), and `ops` and `delegation-grid`
join case evidence to it. `run_test_batch.sh` therefore passes them `--allow-no-catalog`: on a ledger that holds no
catalog entry they print `NOT_RECORDED`, append nothing and exit 0, and the batch still records its `tests` entry and
its `primitives` tally (which needs no catalog). Without the switch the same state is an error (exit 2), as before.

**Speed.** Recorders ask only for the newest entry of a kind and backend. `LedgerView` finds it with one raw pass over
`ledger.jsonl` (no decoding) and parses only candidate lines, newest first, instead of parsing the whole file (about 20 s
and 5.6 GB RSS on a 1 GB ledger). A line that is not a JSON object with a known `kind` still fails the read with
`invalid ledger entry at <path>:<n>`.

#### Entry lineage

Every catalog, source delegation, grad and tests entry carries:

- `id` and `parent_id` (previous entry of that kind/backend); legacy entries receive
  a deterministic `legacy-<sha256>` identity when read without rewriting history.
- `recorder_version`, `recorder_sha256`, `timestamp` (observation time) and
  `recorded_at` (recording/import time). Version 4 tallies a catalog entry's lanes by
  `coverage_tables.ADMIT` alone (`cells_admit`, `rows_any`, `rows_none`, `no_lane_rows`) and adds
  `cells_supply` and `cells_native_deferred`; version 3 counted a `SUPPLY` or `NATIVE_DEFERRED` cell as
  admitted. A stored entry is never rewritten: every view and delta derives the lane tallies and the no-lane
  rows from the cells the entry kept, so both versions read the same way.
- `git.sha` (HEAD), `dirty`, `dirty_files`, the complete SHA256 and 12-character
  hashes of `git status --porcelain` and the source-root diff against HEAD.
  The diff includes staged/unstaged edits plus path/content hashes for untracked
  source files. Roots are `libnd4j/include` for catalog/delegation,
  nd4j-api's `org/nd4j/linalg/api/ops` for grad, `platform-tests` for tests, and
  both `libnd4j/include` and `platform-tests` for `ops` (it reads a catalog and
  per-case test evidence). `ops` entries are not backend-specific -- like `grad`,
  their series has no `--backend` dimension.
- Producing `report` and `report_sha256`; optional `log`/`gate_log` paths and their
  SHA256s. Source censuses persist JSON evidence under `reports/<id>.json`.
- `artifact.path`, `mtime`, `sha256` from `resolve_artifact` for the selected backend
  (native for backend-independent grad). Artifact resolution is recording-time,
  not a claim that an imported old log ran that jar. No installed jar is shown
  explicitly as unresolved rather than inventing an artifact identity.

Every `latest-*.md` starts with the lineage header; `show` prints it and `diff`
prints both FROM and TO lineages. Rows and delegation share their catalog entry's
identity and provenance. Dirty diff hashes distinguish same-HEAD source changes
even when gap counts do not move. Grad deltas include per-class first/last seen,
first/last gap and first implemented observations with entry ids. A class already
implemented at the first snapshot is baseline evidence, not a measured fix.

#### Historical backfill

```bash
python3 tools/agent-workflow/coverage_ledger.py backfill \
  --tsv .kompile/coverage/lineage/historical-reports.tsv --ledger-dir /tmp/coverage-history
```

TSV columns are `path`, `mtime`, `backend`, `commit`; that exact header is optional.
The forensic export's `best_guess_commit` alias and extra named metadata columns
are accepted and retained as `backfill_metadata`. Commit estimates are explicitly
estimates in the lineage header, not verified producing commits.
Paths are absolute or repository-relative, mtime is epoch seconds or timezone-aware
ISO time, backend is an artifact id (`cpu`/`cuda` aliases accepted), and commit is
the recorded Git SHA. The entire input is parsed before any append; malformed or
unreadable rows fail loudly with TSV path and line number. Entries are ingested
chronologically with `backfilled=true` and the supplied commit, skipping exact
report SHA256 duplicates (including reports already in the ledger). Latest views
select the newest observation, not merely the last import. Historical dirty state
is not invented: it is explicitly absent; `recording_git` retains the import tree's
full lineage. Catalog logs retain COVERAGE records; catalog-only/error reports
are explicitly marked as lacking a lane measurement, not treated as zero coverage.
Persisted `dl4j.op-coverage.census` JSON contributes its embedded report and producer
fingerprint. Older grad JSON census evidence contributes per-class observations. Reading/showing
grad history recomputes first/last observations chronologically across backfills.

#### Test and fork-crash evidence

The test recorder retains all class summaries (including `[INFO]` passing classes),
counts, per-case parameterized ids, top-level causes and nested causes. A Surefire
`Crashed tests:` block produces `status=CRASHED`, fork exit code, signal name/number
and the last `BaseND4JTest - Class.method` start (completion-timing lines are not
starts). Duplicate crash blocks do not multiply classes. Unfinished class counts
remain unknown, not fabricated zeroes. Crashed/incomplete classes count as failing
classes and produce failing-case identities (`Class#CRASHED`/`Class#INCOMPLETE`)
in totals and deltas. A class omitted from a subset run is not reported newly
passing. A shared-fork stage (`run_test_batch.sh` `SHARED_FORK_CLASSES`, one JVM for
every class of the stage) passes `--shared-fork-classes`: when that JVM crashed or
timed out, each listed class it never started is `status=NOT_RUN` (`Class#NOT_RUN`,
a failing class, `totals.not_run_classes`), keyed by the qualified name of its one
source under `platform-tests/src/test/java`. Use `show --kind tests|grad` and `diff --kind tests|grad` for these series.

The real-log fixture requires two distinct historical reports plus a fork log:

```bash
python3 tools/agent-workflow/coverage_ledger_fixture.py \
  --tsv .kompile/coverage/lineage/historical-reports.tsv \
  --tests-log .kompile/process-output/c6a7a362-0479-4ce0-95e2-994b32e9b03c/proc-11468.log \
  --ledger-dir /tmp/coverage-lineage-proof
```

Row tables include build metadata, expected/admitted lane dtypes, decline causes,
production eligibility, observed generated/compiled/executed/cache stages,
NO_LANE rows, the native denominator and legacy/declarable identities without rows.
Delegation tables retain device/engine/row states, counted declines and reasons,
registration sample issues and lane route totals. Admission is not execution.
Lossless column tables intern repeated strings once per catalog entry, then use
stdlib zlib/base85 JSON encoding (`zlib-base85-json-v1`). Neither the full text
report nor a second copy of each row table is appended. Repeated cell snapshots
use the final verdict, consistent with the lane summary; observed stages remain
explicit evidence rather than being inferred from an admission.

The source census parses balanced macro/call arguments (including macro wrappers),
ignores comments and records every platform directory and conditional branch.
Concrete helper ops are cross-referenced with the latest selected catalog's rows.
Derived semantic providers select rows dynamically; exact provider/mapping
expressions and full op/row selection tables are retained separately from concrete
catalog delegation bindings. `DERIVED_PROVIDER_CANDIDATE` identifies rows the
source-derived provider examines, not rows it admits; `HAND_WRITTEN` identifies
concrete helpers, and `DERIVED` identifies a census-proven registration. Graph-only
tables use `LANE_REGISTRY_CANDIDATE`. This prevents an unavailable device's source
declaration from masquerading as runtime support.

```bash
python3 tools/agent-workflow/coverage_ledger.py show --kind rows --backend nd4j-native
python3 tools/agent-workflow/coverage_ledger.py diff --kind delegation --backend nd4j-native --from 1 --to 2
python3 tools/agent-workflow/coverage_ledger.py delegation-src --backend nd4j-native
```

All commands accept `--ledger-dir DIR`. Development and fixture replays must use
a scratch directory under `/tmp`, never the production ledger. The stdlib fixture
check is `python3 tools/agent-workflow/test_coverage_ledger.py`.

## Dispatching workers

Prompt template: `templates/dispatch_prompt_header.txt`. Fill:
`{{REPO_ROOT}}`, `{{CONTEXT_LINE}}`, `{{OWNERSHIP_MAP}}`,
`{{MODIFIED_FILES}}` (from the current git status), `{{BUILD_COMMAND}}`,
`{{TEST_COMMAND}}`, `{{SUCCESS_CRITERIA}}`, `{{SYNTAX_BACKEND_ARGS}}`, and TASKID. Ownership and modified
files must be current; the build/test fields say NONE for syntax-only workers.
`{{SYNTAX_BACKEND_ARGS}}` is the `backend=[...]` argument of the worker's
`lsp action=check` call: the compile databases this task must be checked against,
for example `backend=[cpu,cuda]`. The coordinator fills it by hand from the task's
files and its BUILD BACKENDS; there is no default, and an empty value means the
`.kompile/lsp-check.json` `defaultBackends`.
`{{WORK_LEDGER}}` lists every failing cell the worker owns, one per line, as
`backend | op | dtype | evidence` (a test selector, case display name or log line). Take it from the coverage
matrix (`libnd4j/KERNELSPEC_COVERAGE.md`, `coverage_matrix.py`), the row-parity delta, or the failing cases
of the last batch log (`-Dtest.cases.fromLog=`). Hand out a whole backend or a whole op family, never one cell:
the worker groups the ledger by root cause and fixes each cause once, at the shared layer.

Worker contract (enforced by the template + coordinator review):
- no build, no test, no mvn; `lsp action=check` only on backends the coordinator
  is NOT building this cycle (the task names its BUILD BACKENDS; the coordinator's
  build is the compile check for those). Pass every touched file in `file_paths`;
  headers are checked through their includers (`max_dependents`), which costs more
  server time, so run header-dependent checks while no build or test is active
- no sub-agents
- tests are edited directly in `platform-tests/` under edit_coordinator
  locks; no patch scripts. An edited test is not proof that it passed: the
  coordinator builds and runs the linked validation chain
- deferrals are rejected: implement the whole scoped fix and its tests, then
  report syntax-only/provisional evidence honestly
- completion gate: `python3 tools/agent-workflow/worker_gate.py <touched
  files>` must print `GATE RESULT: PASS` before the worker reports. It fails
  on Java imports that name no real class, fully qualified class names in
  Java code, and stub / deferral / task-id text on added lines
- report to `/tmp/gpt_report_<TASKID>.md`, final answer ≤ 15 lines

Stopping? Write `/tmp/handoff_<TASKID>.md`
(`templates/handoff_template.md`). Never stop mid-edit without a handoff.

## Coordinator review loop (what kept quality up)

1. Re-run `worker_gate.py` over the reported files; a failure goes back unread.
2. Read every report against the source.
3. Accept, or reject with every finding in one message and redispatch as a
   numbered successor (`convRetry -> convRetry2 -> convRetry3`). The
   rejection message cites the code that proves the deferral unnecessary.
4. Fix one-line breakages in shared files directly instead of redispatching.
5. Lint: no raw `DynamicCustomOp.builder("...")`.

## Known sharp edges (from the campaign, do not rediscover)

- Tests asserting a DECLINE lock in a gap the campaign exists to close.
  A new positive-admission test is required instead.
- A test that passes because the op fell back to native proves nothing
  about the lane. Lane tests must assert the op ran in the target lane.
- `ExecutionerType` has `NATIVE_CPU`, not `CPU` (cost a gate cycle).
- Editing a shared row table mid-build produced a link failure 40 minutes
  in (`r12`). Batch-window discipline: agents edit, THEN one build.
- Row tables are a single point of failure: stage row authoring outside the
  gate path when more than a couple of agents are inserting rows.
- Check for `ZipException`/`NoClassDefFoundError` after replacing
  nd4j-api mid-batch — a test JVM may have been mid-run.

## Row coverage matrix (`libnd4j/KERNELSPEC_COVERAGE.md`)

One checked-in, generated file shows row-level KernelSpec coverage for every backend artifact
(ADR-0168 section 8: a lane covers a row when it compiles some call of it; every count is a count
of rows, not dtype cells). `coverage_matrix.py` renders it from the latest `catalog` entry per
backend (plus the latest `delegation-src` entry) of `.kompile/coverage/ledger.jsonl`, and
`coverage_ledger.py record` regenerates it after every catalog it appends. Do not edit it by hand.
Output is deterministic, so a git diff shows only real coverage changes. A scratch `--ledger-dir`
writes `<ledger-dir>/coverage-matrix.md` and never touches the tracked file.

Matrix letters, per (artifact, lane): `I` implemented (some dtype cell is admitted: `CENTRAL_TYPED_ADMISSION`,
or `EMIT` as older censuses spell it), `R` native region only (`SUPPLY`), `N` native, `D` native-deferred,
`U` device-unverified, blank when the lane swept no cell for the row. The "Op coverage by backend" covered
counts use the same admitted set: a `SUPPLY` or `NATIVE_DEFERRED` cell is never covered. Eager vendor columns: `T` at least one dtype admitted, `d` mapped
but every dtype declines. When a census carries `COVERAGE_ROW` records they are the answer and any
difference from the cell-derived state is listed under Discrepancies.

The "Eager vendor delegation" table is headed `vendor` (the provider name, e.g. `oneDNN`) and
`engine id` (the numeric `samediff::Engine`); the matrix's eager columns read
`eager <artifact>:<vendor> (engine <id>)`.

Checkable-only lanes (today `acl` and `nnapi`: SDK-free projections of a vendor lane's tables, compiled
on every host but in no planner-visible registry) are announced by a `COVERAGE_CHECKABLE_LANE <engine>
<kind> profiles=<n>` record and then carry one `COVERAGE_CHECKABLE_CELL <engine> <row> <dtype> <verdict>
[<cause> [<detail>]]` record per swept dtype cell (spelled as a registered lane's `COVERAGE` cell, so each
verdict carries its cause and decline reason) and `COVERAGE_ROW` records that tally those cells. They write
no `COVERAGE` dtype cells, by design: readers of those cells execute the lanes they name. Such a
lane is rendered with kind `<kind> (SDK-free table projection)` in "Coverage by backend", never produces
`NO_CELLS` discrepancies, counts as present in that census for "Lanes declared in source with no census",
and appears in the Matrix once, as a `projection:<engine>` column (after the lane columns, before the
eager vendor columns) taken from the newest census that carries it. Two censuses that disagree on a
projection row's state are listed under Discrepancies (`- projection <engine> row <row>: <artifact>=<state> ...`),
and each `COVERAGE_CHECKABLE_LANE_ERROR <engine> <text>` record (the lane's walk threw) is listed as
`- <artifact> <engine>: checkable-lane walk failed: <text>`. The projection carries the lane's tables and the
vendor API mappings the real lane registers (`aclPrimitiveMappings`, `nnapiApiMappings`), so it says what
those admit on the canonical device samples, not that a host can run the lane.

"Lanes declared in source with no census" follows the "Coverage by backend" table. It lists every
engine declared in source (`kEngine<Name>` constants in
`libnd4j/include/graph/kernelspec/KernelExprEmitter.h`, joined on the suffix to the
`{kEngine<Name>, LaneKind::<KIND>}` entries of `expectedEngineLaneKind` in
`libnd4j/include/graph/kernelspec/impl/LaneKind.cpp`; no entry means `UNDECLARED`) that is not a lane in
the latest catalog of any artifact, plus engines present only in `STALE` censuses. It prints `none`
when nothing qualifies and `UNAVAILABLE: <reason>` when either source file is missing or unparseable
(`source_lanes()` never raises). This section is read from the current source tree, so the generated
file depends on the ledger and on those two source files: editing either makes `check` report a diff
until `write` is rerun.

```bash
python3 tools/agent-workflow/coverage_matrix.py write [--ledger-dir DIR] [--out FILE]
python3 tools/agent-workflow/coverage_matrix.py check [--ledger-dir DIR] [--file FILE]   # exit 1 + diff when stale
```
