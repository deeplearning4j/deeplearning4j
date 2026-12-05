# ADR 0195: Per-backend pipelines and scheduled header windows

## Status

Accepted (2026-11-25). The round coordinator adopted the pipeline order the same day. Related:
`tools/agent-workflow/workflow_guard.sh` (live-activity guard), `.kompile/resource-policy.json`, and the harness
design `kompile/docs/design/weighted-resource-admission.md` (named lanes and capacity weights).

## Context

About seven agent sessions edit one working tree and share one build and test pipeline: one `blasbuild/<chip>` per
chip, and one `~/.m2`. Throughput was limited by scheduling, not by build speed.

- **One lane for everything.** Every native build, test batch, test compile and `mvn` run was classified `high`.
  The harness has one exclusive `high` lane per OS user, so on 2026-11-25 a CUDA full rebuild held the lane for
  more than 30 minutes. Four cpu test batches and a one-minute test compile from other sessions queued behind it,
  although none of them shared an artifact with it.
- **Rounds were serial across backends.** A round applied queued drafts, then built cuda, cpu, vulkan and levelzero
  one after another. Only after that came the test compile and the batches. A broad header change (the `common.h`
  padding change that day) turned one round into four full rebuilds in a row. Agents ended their turns waiting for
  the "next round".

Cross-chip native builds do not conflict:

- each chip has its own `libnd4j/blasbuild/<chip>`;
- `buildnativeoperations.sh:2997-3026` serializes same-chip builds with a `flock` on `$BUILD_DIR/.build.lock`;
- `libnd4j/CMakeLists.txt:184-188` keeps `include_ops.h` per binary directory;
- the platform-tests stamp excludes backend jars (`tools/agent-workflow/workflow_common.sh:125-157`).

The conflicts that do exist are about what a job reads while another job writes it:

- a test run reading `platform-tests/target` while a test compile rewrites it;
- a test run reading a backend's jars while a native build of that backend installs them.

## Decision

1. **Per-backend pipelines.** The build order is cpu, cuda, vulkan, levelzero. cpu goes first because most
   verification runs on cpu. Each backend's batches start as soon as that backend's build installs. Nothing waits
   for the other backends.

2. **Scheduled header window.** Changes to widely included headers (`system/common.h`, `op_boilerplate.h` and
   similar) are collected and applied in one announced full-rebuild window. They are never folded into a working
   round. Changes to `.cpp`, `.cu` and emitter sources ride normal rounds.

3. **Admission matches real conflicts.**
   - **Policy.** `.kompile/resource-policy.json` classes `run_test_batch.sh cpu ...` (without `--gate`/`--delta`)
     and `pt_test_compile.sh` as `low`. Native builds, gated and delta batches, non-cpu batches, `java_install.sh`
     and `mvn` stay `high`.
   - **Guard.** Artifact conflicts are refused by the wrappers themselves (`workflow_guard.sh`, exit 75, nothing
     ran):
     - `pt_test_compile.sh` refuses while a test run or compile is live;
     - `native_build.sh <chip>` refuses while a test run of a backend whose classpath the chip replaces is live;
     - `run_test_batch.sh` refuses while a test compile, or a build replacing its own backend's jars, is live.
   - **Target.** The harness replaces the single lane with named lanes and capacity weights
     (`weighted-resource-admission.md`). With that, builds of different chips may overlap when RAM allows.

4. **One tree, one build per chip, one repository.** Every build and test runs from the live working tree, into
   the one `blasbuild/<chip>` and the one `~/.m2`. This repeats the existing rules against private Maven heads and
   private JavaCPP caches.

5. **Work is handed out as ledgers.** `tools/agent-workflow/templates/dispatch_prompt_header.txt` hands a worker
   every failing cell it owns, grouped by root cause, with one fix and one draft per root cause. A queued build, a
   test compile or a round is never a stopping point.

## Alternatives rejected

- **Build mirrors or source snapshots** (a copy of the tree that builds run from), **and agent-specific private
  builds** (per-session build directories, Maven repositories or JavaCPP caches). Rejected by the user on 2026-11-25.
  They duplicate build state that the shared directories already serve, and they move the problem rather than
  schedule it.
- **Keeping one exclusive lane for all heavy work.** Rejected: it serializes jobs that share nothing.
- **Marking everything `low` and relying on the RAM watchdog.** Rejected: the watchdog kills the largest job, which
  is usually the long build, and it does not know about artifact conflicts.

## Consequences

- **A cpu batch can run during a cuda, vulkan or levelzero build.** It runs on the cpu jars currently installed. A
  batch that needs this round's cpu change waits for the cpu install. The coordinator's round notices say which jars
  a batch tests.
- **The guard checks once, at start.** Work launched after the check is ordered by the harness and the launcher.
  Until named lanes exist, two low jobs can still race within the same second.
- **Platform-tests stamp.** It still hashes path, size and mtime (`workflow_common.sh:137-157`), so touching a test
  source still makes the classes stale. Fixing that belongs in the live tree, for example a content-hashed stamp. It
  is not covered by this ADR.
