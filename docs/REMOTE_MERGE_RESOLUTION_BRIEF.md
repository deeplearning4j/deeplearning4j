# Merge resolution — shared worker contract

The parent has started `git merge --no-commit` of R into the local branch. The
working tree contains conflict markers in the 246 primary paths. Workers resolve
the conflicts in their assigned paths by editing files. The parent owns all Git
state, builds and tests.

## Endpoints

- S (local, pre-merge HEAD): see `git rev-parse HEAD` (the merge's first parent).
  The original frozen S was `7aa4bafea62a3403ec36fcf5bfa4db61b0479ea9`; two later S
  commits only removed the Azure release path and renumbered S's ADRs 0123–0127 to
  0135–0139.
- R (remote): `3c916912a68292eaa8e8eb3213e73f800b82796c` (`MERGE_HEAD`).
- B (merge base): `38a0c9af22f18b44faca51e8e9e0066e1676f2ce`.

Read any side with `git --no-pager show <ref>:<path>`. `git diff B R -- <path>`
and `git diff B S -- <path>` show each side's intent.

## Authority, in order

1. `docs/REMOTE_CONFLICT_REVIEW_RESULTS.md`, especially "Decisions (2026-10-14)"
   and every follow-up audit section that names your files. These are final.
2. Your cohort's review artifact:
   `/home/agibsonccc/.kompile/conversations/c6a7a362-0479-4ce0-95e2-994b32e9b03c-background-<ID>/tool-results/0001-task.txt`.
   It has one row per path with a recommendation. Follow it unless a decision in
   (1) overrides it.
3. The source at B, S and R. Recommendations are hypotheses checked against code.

## What "resolved" means

- No conflict markers (`<<<<<<<`, `=======`, `>>>>>>>`) remain in the file.
- Both sides' intent is kept as the recommendation says: S invariants (lifetime,
  validation ordering, wide accumulators, capture safety, fail-closed checks) and
  R fixes and performance work (launch geometry, fewer copies/syncs, vectorization,
  new validation).
- Never blanket "ours" or "theirs" on a semantic conflict. Mechanical conflicts
  (both sides made the same change, or orthogonal edits) are combined directly.
- Clean auto-merged hunks next to a conflict can still be semantically wrong. Read
  the whole function you touch.
- Modify/delete conflicts: follow the decision. `release/azure/*` is always deleted.
- Code must compile in your head: includes, declarations, signatures and every
  caller in the files you own. If a signature changes, list every caller outside
  your files in your report so the parent can fix them.

## Hard rules

- Do not run `git add`, `git commit`, `git merge`, `git checkout`, `git restore`,
  `git stash`, `git reset` or `git clean`. Read-only Git (`show`, `diff`, `log`,
  `grep`) is fine. The parent stages files after reviewing them.
- Do not build or run tests. The parent serializes native builds.
- Edit only the files assigned to you, plus any extra files explicitly listed in
  your prompt. If another file needs a change, report it.
- No dtype narrowing, no hardcoded FLOAT arithmetic, no unconditional device sync,
  no disabling capture/DSP/Triton/oneDNN/MLIR, no fallbacks, no weaker tests, no
  smart pointers in libnd4j, no raw `__host__`/`__device__`/`#pragma omp`, no
  `ews()`, no edits to generated code.
- Native work: first read
  `/home/agibsonccc/.claude/skills/libnd4j-math-kernels/SKILL.md` and every
  reference it routes for your files (accumulation, CPU/CUDA contracts, dtype
  rendering, testing).
- Use Kompile read/grep/edit tools for file I/O. Bash only for git.

## Report

Return a table with one row per assigned path: final state (resolved / deleted /
needs parent), what was kept from S, what was taken from R, and any decision
applied. Then list: signature changes and out-of-scope callers; tests that must
be added or updated (with the file and the behavior they check); anything you
could not resolve and why. Do not claim builds or tests ran.
