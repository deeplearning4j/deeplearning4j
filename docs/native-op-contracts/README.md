# Native op contracts developer reference

Detail for [ADR 0131](../../ADRs/0131%20-%20Native%20op%20contracts.md). Read the ADR first: it states the idea, the main decisions and how they are
implemented. These files hold what a developer needs when working inside the area: the rules and invariants,
the contracts, the named types and files, the per-case decisions, the implementation state and the open work.

## Files

| File | Area | Former ADRs |
|---|---|---|
| [01-outputs-and-index-ops.md](01-outputs-and-index-ops.md) | Dense outputs, scatter and gather, segment ops, partition and stitch | 0131, 0128, 0132, 0133 |
| [02-image-pooling-conv-loss-random.md](02-image-pooling-conv-loss-random.md) | Image resize, pooling windows, einsum, convolution types, loss weights, legacy random sampling | 0134, 0181, 0149, 0172, 0173, 0130 |
| [03-strings-and-parallel-loops.md](03-strings-and-parallel-loops.md) | String storage and movement, CPU parallel loops | 0198, 0199, 0171 |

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
| ADR-0181 rule 5 | 12 | [02-image-pooling-conv-loss-random.md](02-image-pooling-conv-loss-random.md) | Max fold is seeded by the first in-range tap (ADR-0181 rule 5) |
| ADR-0181 rule 1 | 11 | [02-image-pooling-conv-loss-random.md](02-image-pooling-conv-loss-random.md) | Window in the padding is empty (ADR-0181 rule 1) |
| ADR-0181 rule 2 | 5 | [02-image-pooling-conv-loss-random.md](02-image-pooling-conv-loss-random.md) | Arithmetic type follows the pool role (ADR-0181 rule 2) |
