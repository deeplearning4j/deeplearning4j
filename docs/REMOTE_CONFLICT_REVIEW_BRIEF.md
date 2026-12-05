# Contextual remote-conflict review — shared worker contract

This is a READ-ONLY subagent review. The parent owns all integration and state.
Do not edit code/docs, create files, register locks/agents, change todos/memories,
merge/rebase/push/update refs, build, run tests, or delegate. Safe read-only Git
history/diff/show commands are allowed for primary historical evidence. Use
Kompile read/grep/glob for file I/O/search; capture large Git output with process.
A task's dispatched prompt supplies the mandatory critical-rules block verbatim.

## Fixed endpoints and protection

- S, frozen local baseline: `7aa4bafea62a3403ec36fcf5bfa4db61b0479ea9`.
- R, remote endpoint: `3c916912a68292eaa8e8eb3213e73f800b82796c`.
- B, common ancestor: `38a0c9af22f18b44faca51e8e9e0066e1676f2ce`.
- Current branch remains `ag_new_release_updates_2`, HEAD S; no applied merge.
- All repository implementation files are protected. Current uncommitted changes
  are the auto-index `kompile.project.json`, untracked analysis reports, and these
  local-only outputs: `platform-tests/dsp-{diagnostics-active-OPTIMAL,diagnostics,
  matrix-diagnostics,timing-active-OPTIMAL,timing-constness-active-OPTIMAL,
  timing-constness,timing}.json`, `fbserde-{afterfix-gpu,with-gpu,without-gpu}.csv`,
  `fbserde-alone.time`, `gemmfix-tests.time`, `mmulmixed-afterfix.time`.
- No native/GPU build or test may overlap this analysis; none is requested.

## Evidence artifacts

Directory: `.kompile/process-output/c6a7a362-0479-4ce0-95e2-994b32e9b03c/`.

- `proc-1077.log`: actual B→R path/numstat/commit inventory (871 files).
- `proc-1078.log`: B→R native runtime/graph/array/ownership patch.
- `proc-1079.log`: B→R native ops/loops/math/types patch.
- `proc-1080.log`: B→R Java/model/API/codegen patch.
- `proc-1083.log`: B→R tests/build/ADRs/release patch.
- `proc-1087.log`: unreferenced Git merge-tree preview. **Lines 2–247 are the
  exact 246 primary conflict paths**; line 1 is a preview tree SHA, and line 248
  separates the explanatory messages. The preview did not touch index/worktree/
  refs. Exit 1 is a conflict inventory, not a test failure.

Parent overview: `docs/REMOTE_CHECKPOINT_RECONCILIATION.md`. Earlier broad reviews
are hypotheses to verify, not authority for recommendations. A worker receives
exact manifest line ranges defining primary ownership. Read those ranges in
bounded chunks and account for every assigned path. Adjacent nonconflicting code
is context/dependency, not another worker's primary conflict assignment.

## Questions for EVERY assigned conflict path

1. What original bug or performance bottleneck did B→R address? Find originating
   commits and their messages/patches, relevant invariants/callers and tests.
2. What did B→S address in the same code? The large snapshot commit combines
   changes; inspect S directly and existing validation receipts/source comments.
3. Is the conflict mechanical, equivalent independently fixed, orthogonal,
   semantically divergent, or a genuine integration incompatibility?
4. What remote performance improvement is real in the code path (allocation,
   synchronization, copies, kernel dispatch, launch geometry, vectorization)?
   Distinguish a plausible mechanism from measured throughput evidence; inspect
   relevant remote benchmark/test context without claiming it was run here.
5. Recommend a concrete combination: retain a local invariant, incorporate a
   remote change, or re-express both in one coherent implementation. Avoid blanket
   ours/theirs, fake arithmetic, type narrowing, feature disable or test weakening.
6. Give dependencies on other cohorts and precise regression checks/backends.
   Source conflicts can be harmless, and clean text merges can still be wrong.

## Required output

Return one row per primary path, including path, originating remote commit(s),
local intent/invariant, classification, specific recommendation, confidence and
validation requirement. Add detailed reasoning for semantic/high-risk rows and
cross-cohort dependencies. Explicitly list any unreviewed paths/hunks; do not
claim complete coverage when output or source reads were truncated. Group truly
identical mechanisms, but retain individual path rows for coverage auditing.
No code or output-file writes by workers. Parent will assemble the review matrix.

## Safety, skills and interpretation

- Newer USER shell mandate forbids shell tee/redirect/file I/O/search/wait loops;
  use dedicated Kompile tools and process capture. Do not use Valgrind.
- No destructive Git commands, alternate worktrees, cache destruction or force
  push. No generated-code edits, production mode forcing, capture/DSP/MLIR/oneDNN
  disabling, non-peer GPU exclusion, hardcoded FLOAT arithmetic, or looser tests.
- For native/kernel/buffer/replay reviews fully read
  `/home/agibsonccc/.claude/skills/libnd4j-math-kernels/SKILL.md` and all references
  it routes for the assigned work. Read bounded chunks if tools truncate output;
  do not claim incomplete reads complete. Code index first for current/local
  navigation; use fixed-ref Git reads for B/R definitions, not the local index as
  evidence of the remote implementation.
- S→R tree differences are not B→R remote deletion instructions. Preserve S-only
  infrastructure, catalog fields and tests unless a source-backed decision says
  otherwise. Identical intent is not proof of identical rounding/ownership.
- Native lifetime protocol in S separates address pins and object lifetime;
  notify publication retains identity, and final storage/delete occurs outside
  the registry/buffer mutex. Analyze R in its OWN original context too: its
  `releaseFrozenPin` lock placement cannot simply be combined with S's final-delete
  protocol. Do not conclude standalone-R fails just from that incompatibility.
- Preserve actual remote performance gains. For capture audit, distinguish
  emitted nodes, maintained aliases, actual fused writes and elided intermediates.
- Remote CUDA 13.1/compute-profile retarget and ADR-number collisions are explicit
  integration decisions, not profiling noise. Do not execute changed build flags.

## Baseline receipts and limits

The snapshot freezes the source lineage described by earlier recorded scoped
receipts, some originally tagged to `d505b1d` with dirty-tree notes. They are not
new test results for a merge candidate. I1 `248b3362` and I2 `befaa953` cover
catalog/metadata CPU/CUDA/Vulkan; they do not prove new DSL primitive execution or
TPU hardware. CUDA lifecycle/core/5-fault, owner release with compute-sanitizer,
real non-peer multi-GPU, CPU typed softmax/attention, and model correctness gates
were separately exercised. Prior unpinned throughput and Gemma auth skips must
not become fabricated formal performance or model qualification.

## Exact parent-only future build/test commands — DO NOT EXECUTE

Prefix each native command with:

`CMAKE_ARGUMENTS='-DCMAKE_C_COMPILER_LAUNCHER:FILEPATH=/home/agibsonccc/miniconda3/bin/ccache -DCMAKE_CXX_COMPILER_LAUNCHER:FILEPATH=/home/agibsonccc/miniconda3/bin/ccache -DSD_EXPECTED_COMPILER_CACHE:FILEPATH=/home/agibsonccc/miniconda3/bin/ccache' SD_REQUIRE_COMPILER_CACHE=ON DL4J_COMPILER_CACHE=/home/agibsonccc/miniconda3/bin/ccache`

CPU:
`/home/agibsonccc/dev-apps/mvn/bin/mvn -Pnative,cpu -Dlibnd4j.triton=ON -Dlibnd4j.buildthreads=12 -Dlibnd4j.log=libnd4j-build.log -pl libnd4j,:nd4j-native-preset,:nd4j-cpu-backend-common,:nd4j-native install -DskipTests`

CUDA:
`/home/agibsonccc/dev-apps/mvn/bin/mvn -Pnative,cuda -Dlibnd4j.triton=ON -Dlibnd4j.chip=cuda -Dlibnd4j.buildthreads=12 -Dlibnd4j.log=libnd4j-build.log -pl libnd4j,:nd4j-cuda-12.9-preset,:nd4j-cuda-12.9-backend-common,:nd4j-cuda-12.9 install -DskipTests`

Vulkan:
`/home/agibsonccc/dev-apps/mvn/bin/mvn -Pnative,vulkan -Dlibnd4j.buildthreads=12 -Dlibnd4j.log=libnd4j-build.log -pl libnd4j,:nd4j-vulkan-preset,:nd4j-vulkan install -DskipTests`

Java only:
`/home/agibsonccc/dev-apps/mvn/bin/mvn install -DskipTests -pl :nd4j-api`

Tests:
`cd /home/agibsonccc/Documents/GitHub/deeplearning4j/platform-tests && /home/agibsonccc/dev-apps/mvn/bin/mvn test -Dbackend.artifactId=<nd4j-native|nd4j-cuda-12.9|nd4j-vulkan> -Dtest=<scoped-class>`

These are current baseline commands, not authority to retarget CUDA or compute.
Workers MUST NOT run them. Success is source-backed contextual opinions for all
assigned conflicts, with honest limits, zero implementation/integration changes
and zero claimed fresh validation.
