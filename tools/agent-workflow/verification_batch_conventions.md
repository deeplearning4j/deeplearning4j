# Verification batches — tracked driver, per-round selectors

Use `bash tools/agent-workflow/run_test_batch.sh`, not generated `/tmp`
runner copies. Selectors are round-specific data; execution and failure
handling belong in the tracked wrapper. The driver derives the repository
from its own location and executes Maven only from `platform-tests/`.

```bash
bash tools/agent-workflow/run_test_batch.sh cuda round17 \
  --continue-on-failure -- \
  KernelSpecCatalogConsistencyTest \
  'DspConcurrentPlanSharingTest#testOutputBufferIsolation' \
  'MyParameterizedTest#method*'
```

Interface:

```text
run_test_batch.sh <backend> <tag> [--continue-on-failure]
  [--expected-count N] [--benchmark-selector SELECTOR]... -- SELECTOR...
```

Quote selectors, including `*`, `#`, commas, or Surefire regex syntax. A
quoted `-Dtest=SELECTOR` is also accepted as one selector argument. Each
selector creates a separate Maven invocation (a comma list remains one
invocation). `--expected-count N` optionally asserts the final summary's
total test count for **each correctness stage**, not a sum across stages.
If stages need different exact counts, run separate batches. Benchmarks
are optional Maven test selectors supplied by repeated
`--benchmark-selector`; use the required performance workload/token count
in that benchmark's configuration before making performance claims.

## Rules

1. ALWAYS from `platform-tests/`, ALWAYS `-Dbackend.artifactId=<backend>`,
   ALWAYS complete `2>&1 | tee` logs with pipeline status checked. The
   shared helper captures both Maven and tee exits; full disks must fail.
2. Stage order: fastest and most-fundamental first, so a systemic break
   wastes the least time:
     stage 0  mandatory registration method gate (driver-owned)
     stage 1  KernelSpecCatalogConsistencyTest (full cross-check, supplied)
     stage 2  DSP core gate (AGENTS.md batch, supplied)
     stage 3+ lane-parity tests, one lane per stage
     final    the big sweeps (LaunchSweepSemanticsTest etc.)
3. Parameterized tests: -Dtest=Class#method* (wildcard) — a bare
   #method runs ZERO tests silently.
4. The mandatory registration gate must pass exactly 1 test with zero
   skips before any supplied selector starts. A gate failure ALWAYS stops
   the batch. Correctness stages stop on failure by default; explicitly
   use `--continue-on-failure` to collect more failures. Any stage failure
   remains recorded and the batch exits nonzero even if a later stage
   passes. Missing summaries or zero executed tests fail every stage.
   Optional benchmarks NEVER run after a failed correctness stage.
5. If a stage shows THOUSANDS of errors in seconds, it is one systemic
   cause (bad registration row, missing seal(), wrong backend auto-pick).
   Find the shared error before reading anything else.

## After the batch

  1. Read `stages.tsv` and each tee log in the emitted `WORKFLOW_LOG_DIR`.
  2. Cluster failures by error message; identical-count clusters share a root.
  3. Dispatch one fixer per cluster (or fix directly if trivial).
  4. Record a test milestone (if running under kompile) with the real counts.
  5. The wrappers take no locks; the kompile harness admits and queues them
     (`edit_coordinator action=query_activities` shows running work and the
     queue). Do not run direct Maven commands instead of the tracked wrappers.

`MVN` is an absolute executable override, default
`$HOME/dev-apps/mvn/bin/mvn`. Native builds also validate
`DL4J_COMPILER_CACHE` (default `$HOME/miniconda3/bin/ccache`) while preserving
the full compiler-cache contract. `WORKFLOW_LOG_ROOT` optionally selects an
existing writable absolute log parent (default `${TMPDIR:-/tmp}`); every
wrapper uses a unique `mktemp` child directory. Backend aliases and other
environment details are in [README.md](README.md). Do not edit active
`/tmp` runners; migrate future invocations to these wrappers instead.

Syntax-only/provisional evidence and Java `test-compile` do not validate
linked native artifacts. A batch pass is meaningful only for its selected
tests against the coordinator's current installed backend build. Record
backend, commit/change scope, selectors, counts, log paths and any coverage
gaps; never present a syntax-only result or an unapplied patch as a linked
validation pass.
