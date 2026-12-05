# Handoff file — /tmp/handoff_<TASKID>.md

Write this when you must stop at a syntax-valid point (session limit,
dispatch rotation) instead of leaving invisible state.

## Completed and verified
- <file:line> — what changed, syntax-check result per backend

## Completed, syntax-checked only
- <file:line> — what changed, which checker ran

## In progress / NOT safe
- <file> — half-applied edit state, exactly what remains
- (if a compile DB does not know a new file yet, record provisional donor
  checks separately; the coordinator must verify CMake admission and linking)

## Remaining edits (exact)
1. <file> — precise change, anchor text to find
2. ...

## Test patch
- /tmp/fix<TASKID>_test.py — applied / NOT applied (coordinator applies)

## Validation command (for whoever finishes)
From {{REPO_ROOT}}, after the approved build succeeds and the lane is free:

```bash
bash tools/agent-workflow/run_test_batch.sh <backend> <unique-tag> -- '<TestClass>#<method*>'
```

Record the printed log directory, stage summary, actual test counts/skips,
syntax receipts, and exact backend/artifact identity. Use the installed Maven
path via MVN if its documented default does not apply. Never substitute an
old /tmp wrapper or treat a provisional syntax check as linked validation.

## Constraints I hit
- (files owned by other agents, missing primitives, etc. — be specific; the
  coordinator rejects handoffs whose "constraints" are actually deferrals)
