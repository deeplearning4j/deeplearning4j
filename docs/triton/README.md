# Triton backend developer reference

Detail for [ADR 0071](../../ADRs/0071%20-%20Triton%20backend.md). Read the ADR first: it states the idea, the main decisions and how they are
implemented. These files hold what a developer needs when working inside the area: the rules and invariants,
the contracts, the named types and files, the per-case decisions, the implementation state and the open work.

## Files

| File | Area | Former ADRs |
|---|---|---|
| [01-backend-and-contract.md](01-backend-and-contract.md) | The Triton graph backend and its preservation and performance contract | 0071, 0136 |
| [02-pgo-amd-zluda.md](02-pgo-amd-zluda.md) | Tile-config PGO, AMD lowering, ZLUDA, and Triton-only KernelSpec rules | 0104, 0117, 0087, 0141 |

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
| ADR-0136 §A.11 | 2 | [01-backend-and-contract.md](01-backend-and-contract.md) | Bit-exact rms_norm reduction (ADR-0136 §A.11) |
| ADR-0136 §F.1 | 1 | [01-backend-and-contract.md](01-backend-and-contract.md) | F.1 HIP graph replay under ZLUDA+AMD (ADR-0136 §F.1) |
