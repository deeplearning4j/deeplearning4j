# Delegation backends developer reference

Detail for [ADR 0159](../../ADRs/0159%20-%20Delegation%20backends.md). Read the ADR first: it states the idea, the main decisions and how they are
implemented. These files hold what a developer needs when working inside the area: the rules and invariants,
the contracts, the named types and files, the per-case decisions, the implementation state and the open work.

## Files

| File | Area | Former ADRs |
|---|---|---|
| [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | Vendor op inventories and the unified builder contract | 0159 |
| [02-registration-and-certificates.md](02-registration-and-certificates.md) | Derived registration and capability certificates | 0155, 0164 |
| [03-completions-norm-and-vendor-rules.md](03-completions-norm-and-vendor-rules.md) | Completions, the NORM region, the oneDNN source contract, vendor-only rules | 0157, 0158, 0197, 0141, 0148, 0201 |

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
| ADR-0155 Section 9 | 31 | [02-registration-and-certificates.md](02-registration-and-certificates.md) | Pilot: oneDNN REDUCE and ELEMENTWISE (ADR-0155 Section 9) |
| ADR-0155 Section 5 | 24 | [02-registration-and-certificates.md](02-registration-and-certificates.md) | 5. Runtime needs and DSP segments (ADR-0155 Section 5) |
| ADR-0155 Section 1 | 13 | [02-registration-and-certificates.md](02-registration-and-certificates.md) | 1. Vendor tables are keyed on central vocabulary (ADR-0155 Section 1) |
| ADR-0155 Section 8 | 3 | [02-registration-and-certificates.md](02-registration-and-certificates.md) | 8. Verification (ADR-0155 Section 8) |
| ADR-0155 Section 3 | 2 | [02-registration-and-certificates.md](02-registration-and-certificates.md) | 3. The admission stack is fixed and central (ADR-0155 Section 3) |
| ADR-0155 Section 4 | 2 | [02-registration-and-certificates.md](02-registration-and-certificates.md) | 4. Derived registration (ADR-0155 Section 4) |
| ADR-0155 Section 6a | 1 | [02-registration-and-certificates.md](02-registration-and-certificates.md) | 6a. Shared delegation vocabulary (ADR-0155 Section 6a) |
| ADR-0155 step 2 | 1 | [02-registration-and-certificates.md](02-registration-and-certificates.md) | Argument decode is already central (ADR-0155 step 2) |
| ADR-0159 Section 5 | 60 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | 5. Gaps to close before full deletion (ADR-0159 Section 5) |
| ADR-0159 B6 / ADR-0159 Section B6 | 51 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | B6 Epilogue profile (ADR-0159 B6) |
| ADR-0159 §3w | 40 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | 3w. Exact-widening contraction boundary adapter (ADR-0159 §3w) |
| ADR-0159 Section 3a | 38 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | 3a. The backend builder is composed, never hand-written per op (ADR-0159 Section 3a) |
| ADR-0159 G18 | 37 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | TERNARY_SELECT/1, G18 part 1 (ADR-0159 G18) |
| ADR-0159 Section 3p / ADR-0159 §3p | 21 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | LINALG/1 and CTC/1 contracts (ADR-0159 Section 3p) |
| ADR-0159 G16 | 20 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | Index-reduce rows (ADR-0159 G16) |
| ADR-0159 B7 | 13 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | B7 Graph-partition profile (ADR-0159 B7) |
| ADR-0159 G6 | 13 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | Variadic operand arity (ADR-0159 G6) |
| ADR-0159 §3k | 12 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | 3k. Replay-safety gate for value-read inputs; DENSE_RECURRENCE rows (ADR-0159 §3k) |
| ADR-0159 Section 3b | 7 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | 3b. Centralized adapter primitives (ADR-0159 Section 3b) |
| ADR-0159 G5 | 5 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | Batched GEMM rows (ADR-0159 G5) |
| ADR-0159 Section 3e | 5 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | 3e. LAYOUT/1 and RESAMPLE/1 region-mapping builders; the dense-operand admission rule (ADR-0159 Section 3e) |
| ADR-0159 B5 | 4 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | B5 Runtime needs (ADR-0159 B5) |
| ADR-0159 G8 | 4 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | G8 LINALG/1 and sort ORDER/1 (ADR-0159 G8) |
| ADR-0159 Section 3j | 4 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | 3j. sconv2d composition, removed (ADR-0159 Section 3j) |
| ADR-0159 Section 3t | 4 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | 3t. ATTENTION/1 region (ADR-0159 Section 3t) |
| ADR-0159 G2 | 3 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | G2 Gradient body (ADR-0159 G2) |
| ADR-0159 §3o / ADR-0159 Section 3o | 3 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | 3o. Hand-written vendor helpers: the census (ADR-0159 §3o) |
| ADR-0159 §3q | 2 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | 3q. B7 unification (ADR-0159 §3q) |
| ADR-0159 B9 | 2 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | B9 Numerics declaration (ADR-0159 B9) |
| ADR-0159 G12 | 2 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | G12. MPS conv2d and finite inputs (ADR-0159 G12) |
| ADR-0159 §3n | 1 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | 3n. Index reductions through the REDUCE region (ADR-0159 §3n) |
| ADR-0159 G10 | 1 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | G10 xw_plus_b fold (ADR-0159 G10) |
| ADR-0159 G9 | 1 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | G9 standalone activations (ADR-0159 G9) |
| ADR-0159 Section 1 | 1 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | 1. Region vocabulary and status (ADR-0159 Section 1) |
| ADR-0159 Section 3 | 1 | [01-op-inventory-and-builder-contract.md](01-op-inventory-and-builder-contract.md) | 3. The unified backend builder contract (ADR-0159 Section 3) |
