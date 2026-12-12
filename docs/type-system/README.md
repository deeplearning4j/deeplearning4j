# Type system developer reference

Detail for [ADR 0166](../../ADRs/0166%20-%20Type%20system.md). Read the ADR first: it states the idea, the main decisions and how they are
implemented. These files hold what a developer needs when working inside the area: the rules and invariants,
the contracts, the named types and files, the per-case decisions, the implementation state and the open work.

## Files

| File | Area | Former ADRs |
|---|---|---|
| [01-promotion-and-admission.md](01-promotion-and-admission.md) | Type promotion and central dtype admission | 0166, 0203 |
| [02-element-types-and-conversions.md](02-element-types-and-conversions.md) | Element types, conversions, scalar operands, integer and bool storage | 0154, 0165, 0140, 0174 |
| [03-selective-rendering.md](03-selective-rendering.md) | Selective rendering and template instantiation | 0039, 0047, 0031, 0030 |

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
| ADR-0166 Section 8 | 3 | [01-promotion-and-admission.md](01-promotion-and-admission.md) | One integral promotion definition (ADR-0166 Section 8) |
| ADR-0166 Decision 2 | 1 | [01-promotion-and-admission.md](01-promotion-and-admission.md) | 2. Named policies, on `DataType`/`DataTypeUtils` (ADR-0166 Decision 2) |
| ADR-0203 section 2 / ADR-0203 §2 | 71 | [01-promotion-and-admission.md](01-promotion-and-admission.md) | 2. Which inputs stage: roles and op classes (ADR-0203 section 2) |
| ADR-0203 §7 / ADR-0203 section 7 | 45 | [01-promotion-and-admission.md](01-promotion-and-admission.md) | 7. Paths that bypass `DeclarableOp::execute` (ADR-0203 §7) |
| ADR-0203 section 6 | 11 | [01-promotion-and-admission.md](01-promotion-and-admission.md) | 6. FP8 default (B) (ADR-0203 section 6) |
| ADR-0203 section 8 / ADR-0203 §8 | 11 | [01-promotion-and-admission.md](01-promotion-and-admission.md) | 8. One source per dtype fact (ADR-0203 section 8) |
| ADR-0203 section 9 | 9 | [01-promotion-and-admission.md](01-promotion-and-admission.md) | 9. Ladder precision envelope (ADR-0203 section 9) |
| ADR-0203 section 4 | 5 | [01-promotion-and-admission.md](01-promotion-and-admission.md) | 4. Outputs adapt; one refusal (ADR-0203 section 4) |
| ADR-0203 section 3 | 2 | [01-promotion-and-admission.md](01-promotion-and-admission.md) | 3. The exact join (ADR-0203 section 3) |
| ADR-0154 Rule 1 | 33 | [02-element-types-and-conversions.md](02-element-types-and-conversions.md) | Any quiet NaN equals any quiet NaN (ADR-0154 Rule 1, addendum 2026-11-28) |
| ADR-0165 Decision 1 | 14 | [02-element-types-and-conversions.md](02-element-types-and-conversions.md) | 1. One conversion node: `CONVERT(to)` (ADR-0165 Decision 1) |
| ADR-0165 step 2 | 11 | [02-element-types-and-conversions.md](02-element-types-and-conversions.md) | Migration step 2: CONVERT introduced (ADR-0165 step 2) |
| ADR-0165 Decision 4 | 3 | [02-element-types-and-conversions.md](02-element-types-and-conversions.md) | 4. One conversion conformance block (ADR-0165 Decision 4) |
| ADR-0165 step 3 | 3 | [02-element-types-and-conversions.md](02-element-types-and-conversions.md) | Migration step 3: remaining boundaries (ADR-0165 step 3) |
| ADR-0165 Decision 3 | 1 | [02-element-types-and-conversions.md](02-element-types-and-conversions.md) | 3. Native kernels convert through `sd_cast` only (ADR-0165 Decision 3) |
