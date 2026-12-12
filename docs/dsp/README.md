# DSP developer reference

Detail for [ADR 0061](../../ADRs/0061%20-%20DSP%20execution%20engine.md). Read the ADR first: it states the idea, the main decisions and how they are
implemented. These files hold what a developer needs when working inside the area: the rules and invariants,
the contracts, the named types and files, the per-case decisions, the implementation state and the open work.

## Files

| File | Area | Former ADRs |
|---|---|---|
| [01-execution-engine.md](01-execution-engine.md) | The execution engine, plan structure and execution state | 0061, 0079, 0084, 0066 |
| [02-capture-and-replay.md](02-capture-and-replay.md) | CUDA graph capture and replay, pointer stability, replay correctness | 0089, 0082, 0080, 0081 |
| [03-buffers-persistence-and-modes.md](03-buffers-persistence-and-modes.md) | Buffer coloring, plan disk persistence and the execution-mode auction | 0094, 0093, 0103 |
| [04-graph-capabilities.md](04-graph-capabilities.md) | Graph capabilities: data-dependent extents, operand guards, list slots, branches | 0144, 0145, 0152, 0153 |

## Keeping this current

A change to a rule goes in the section that states it. State the current rule, not the history. A change to
the idea or to a main decision also goes in the ADR. When a code comment cites a decision, cite a heading
that exists here or in the ADR.

## Legacy anchor index

Source code cites the former ADRs by number and often by an anchor. Each anchor cited from code is listed
here with the file and the heading that hold its content. A row without a file is a redirect to another
ADR.

| Legacy anchor | Citations | File | Heading |
|---|---|---|---|
