# KernelSpec developer reference

Detail for [ADR 0141](../../ADRs/0141%20-%20KernelSpec%20IR%20and%20lowering.md), the KernelSpec ADR. Read the ADR
first: it states the model in one page and the main decisions of each area. These files hold what a developer
needs when working inside one area: the rules and invariants, the contracts, the named types and files, the
per-case decisions, the implementation state and the open work.

Backend-specific rules are not here. Each lowering backend has its own ADR (0071 Triton, 0175 NVRTC and PTX,
0110 Vulkan, 0160 Level Zero, 0185 MLX, 0085 CPU MLIR, 0072 TPU, 0098 OpenVINO, 0088 Hexagon, 0159 delegation
backends).

## Files

| File | Area | Former ADRs |
|---|---|---|
| [01-meta-emitter.md](01-meta-emitter.md) | The meta emitter, the op table and the expression DSL | 0141, 0113, 0116 |
| [02-rows-and-primitives.md](02-rows-and-primitives.md) | Rows, RowGraph and the primitive set | 0184, 0200, 0205, 0204, 0150, 0169, 0170, 0161, 0162, 0156, 0187, 0148, 0143, 0146 |
| [03-lowering-pipeline.md](03-lowering-pipeline.md) | The staged lowering pipeline and the plan lifecycle | 0135, 0137, 0138, 0139 |
| [04-admission.md](04-admission.md) | Admission | 0201 |
| [05-kernel-selection.md](05-kernel-selection.md) | Kernel selection, routing and dispatch | 0168, 0167, 0163, 0189, 0142, 0058, 0055, 0059 |
| [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | Compiled artifacts and runtime shape tables | 0191, 0194 |
| [07-coverage.md](07-coverage.md) | Coverage reporting | 0151, 0202 |

## Keeping this current

A change to a rule goes in the section that states it. State the current rule, not the history. A change to
the model or to a main decision also goes in the ADR. When a code comment cites a decision, cite a heading
that exists here or in the ADR.

## Legacy anchor index

Source code cites the former ADRs by number and often by an anchor. Each anchor cited from code is listed
here with the file and the heading that hold its content. A text search for the anchor, for example
`ADR-0184 decision 5`, also finds the heading.

| Legacy anchor | Citations | File | Heading |
|---|---|---|---|
| ADR-0141 M5 | 33 | [01-meta-emitter.md](01-meta-emitter.md) | M5 data movement, constants and ORDER contract (ADR-0141 M5) |
| ADR-0141 Phase 2 | 25 | [01-meta-emitter.md](01-meta-emitter.md) | One arbitrary-call entry point (ADR-0141 Phase 2) |
| ADR-0141 M1 | 23 | [01-meta-emitter.md](01-meta-emitter.md) | M1 scalar tier complete (ADR-0141 M1) |
| ADR-0141 M4 | 19 | [01-meta-emitter.md](01-meta-emitter.md) | M4 CONTRACT and Triton reduce geometry (ADR-0141 M4) |
| ADR-0141 §3 | 7 | [01-meta-emitter.md](01-meta-emitter.md) | 3. Tokens, in three tiers (ADR-0141 §3) |
| ADR-0141 §4 | 6 | [01-meta-emitter.md](01-meta-emitter.md) | 4. Lane token tables (ADR-0141 §4) |
| ADR-0141 §7.3 / ADR-0141 section 7.3 | 6 | [01-meta-emitter.md](01-meta-emitter.md) | oneDNN Graph and backend admission |
| ADR-0141 §1 | 4 | [01-meta-emitter.md](01-meta-emitter.md) | 1. Three things exist exactly once (ADR-0141 §1) |
| ADR-0141 M0 | 4 | [01-meta-emitter.md](01-meta-emitter.md) | M0 one op table (ADR-0141 M0) |
| ADR-0141 M3 | 3 | [01-meta-emitter.md](01-meta-emitter.md) | M3 REDUCE and NORMALIZATION (ADR-0141 M3) |
| ADR-0141 Phase 1 | 3 | [01-meta-emitter.md](01-meta-emitter.md) | Static admission (ADR-0141 Phase 1) |
| ADR-0141 W1 | 2 | [01-meta-emitter.md](01-meta-emitter.md) | Reference lane is the oracle (2026-10-29 W1, ADR-0141 W1) |
| ADR-0141 W3 | 1 | [01-meta-emitter.md](01-meta-emitter.md) | 5. FP-contraction policy (not flipped) |
| ADR-0141 §6 | 1 | [01-meta-emitter.md](01-meta-emitter.md) | Migration gates (ADR-0141 §6) |
| ADR-0141 F2 | 1 | [01-meta-emitter.md](01-meta-emitter.md) | Rank-1 and batched matmul operands on delegation lanes (ADR-0141 F2) |
| ADR-0184 decision 5 | 113 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Parity is bit-exact (ADR-0184 decision 5, ADR-0184 §5, ADR-0184 section 5) |
| ADR-0184 decision 3 | 77 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Rows compose primitives (ADR-0184 decision 3) |
| ADR-0184 D2 | 53 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Multi-result nodes (ADR-0184 D2) |
| ADR-0184 §5 / ADR-0184 section 5 | 16 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Parity is bit-exact (ADR-0184 decision 5, ADR-0184 §5, ADR-0184 section 5) |
| ADR-0184 decision 1 | 9 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Delegation is an op list (ADR-0184 decision 1, ADR-0184 §1) |
| ADR-0184 section 6 | 9 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Coverage counts what a lane executes (ADR-0184 decision 6, ADR-0184 section 6) |
| ADR-0184 decision 2 | 8 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Lowering owns backend detail (ADR-0184 decision 2) |
| ADR-0184 Q2 | 7 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Quantize composites (ADR-0184 Q2) |
| ADR-0184 decision 4 | 4 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Every lowering lane implements every primitive (ADR-0184 decision 4) |
| ADR-0184 P3 | 4 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Shape arithmetic binding `ARITH` (ADR-0184 P3) |
| ADR-0184 §1 | 2 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Delegation is an op list (ADR-0184 decision 1, ADR-0184 §1) |
| ADR-0184 P4 | 2 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Guard argument source (ADR-0184 P4) |
| ADR-0184 D4 | 1 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Quantize layouts that are not admitted (ADR-0184 D4, ADR-0184 D6) |
| ADR-0184 D6 | 1 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Quantize layouts that are not admitted (ADR-0184 D4, ADR-0184 D6) |
| ADR-0184 P1 | 1 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Central row gaps (ADR-0184 P1) |
| ADR-0184 P2 | 1 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Integer-argument scalar leaf `ARG_PARAM` (ADR-0184 P2) |
| ADR-0200 WU-0.3 | 10 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Unit WU-0.3: One admission entry point (ADR-0200 WU-0.3) |
| ADR-0200 Decision 7 | 3 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Decision 7: Types, admission and lane tests each have one author (ADR-0200 Decision 7) |
| ADR-0200 Phase 0 | 2 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Phase 0: One author for types, admission and lane tests (ADR-0200 Phase 0) |
| ADR-0200 Decision 6 | 1 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Decision 6: Invariants every unit preserves (ADR-0200 Decision 6) |
| ADR-0200 WU-0.2 | 1 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Unit WU-0.2: Delete hand type assignments and schedule type rules (ADR-0200 WU-0.2) |
| ADR-0205 Step 2 | 2 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Step 2 gate (ADR-0205 Step 2) |
| ADR-0205 Step 3 | 2 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Step 3 gate (ADR-0205 Step 3) |
| ADR-0205 Step 5 | 2 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Step 5 gate (ADR-0205 Step 5) |
| ADR-0205 Decision 2 | 1 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | 2. Slice store into a parent real output (ADR-0205 Decision 2) |
| ADR-0205 Decision 5 | 1 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | 5. STORE_AT lowering (ADR-0205 Decision 5) |
| ADR-0205 P16 | 1 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Conformance probe for the slice store (ADR-0205 P16) |
| ADR-0204 (f) | 13 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Run-time input scalars (ADR-0204 (f)) |
| ADR-0204 (a) | 9 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Out-of-range segment ids (ADR-0204 (a)) |
| ADR-0204 (2b) | 1 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Histogram and bincount composites (ADR-0204 (2b)) |
| ADR-0169 decision 2 | 11 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Body-less categories (ADR-0169 decision 2) |
| ADR-0169 decision 3 | 1 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Backprop rows are derived (ADR-0169 decision 3) |
| ADR-0161 §4 | 1 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | 4. Lane capability is declared data (ADR-0161 §4) |
| ADR-0156 Decision 1 | 13 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Decision 1: RowGraph nodes are row calls, mirroring native's order (ADR-0156 Decision 1) |
| ADR-0156 P2 | 3 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Backprop rows are derived (ADR-0169 decision 3) |
| ADR-0156 P5 | 2 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Phase P5: attention and LSTM with the `LOOP` node (ADR-0156 P5) |
| ADR-0148 Decision 3d | 2 | [02-rows-and-primitives.md](02-rows-and-primitives.md) | Runtime-loop schedule above the unroll budget (ADR-0148 Decision 3d) |
| ADR-0135 Phase 0 | 10 | [03-lowering-pipeline.md](03-lowering-pipeline.md) | Phase 0 gates and defect state (ADR-0135 Phase 0) |
| ADR-0135 I3 | 5 | [03-lowering-pipeline.md](03-lowering-pipeline.md) | Increment I3: FUSED binding specs (ADR-0135 I3) |
| ADR-0135 I1 | 1 | [03-lowering-pipeline.md](03-lowering-pipeline.md) | Increment I1: KernelSpec contract fields (ADR-0135 I1) |
| ADR-0135 I2 | 1 | [03-lowering-pipeline.md](03-lowering-pipeline.md) | Increment I2: primitive extension (ADR-0135 I2) |
| ADR-0135 S1 | 1 | [03-lowering-pipeline.md](03-lowering-pipeline.md) | 3. S1: resolving semantics (ADR-0135 S1) |
| ADR-0137 §1.6 | 1 | [03-lowering-pipeline.md](03-lowering-pipeline.md) | 0.4 Ownership per backend and testing |
| ADR-0137 §1.7 | 1 | [03-lowering-pipeline.md](03-lowering-pipeline.md) | 0.4 Ownership per backend and testing |
| ADR-0137 §7 | 1 | [03-lowering-pipeline.md](03-lowering-pipeline.md) | 7. Open decisions, decided 2026-10-11 (ADR-0137 §7) |
| ADR-0137 Decision addendum | 1 | [03-lowering-pipeline.md](03-lowering-pipeline.md) | The one row dispatcher (ADR-0137 Decision addendum) |
| ADR-0139 §8 | 13 | [03-lowering-pipeline.md](03-lowering-pipeline.md) | Mapping existing types onto the model (ADR-0139 §8) |
| ADR-0201 Decision 7 | 17 | [04-admission.md](04-admission.md) | Decision 7: Invariants from the k13 lane campaign (ADR-0201 Decision 7) |
| ADR-0201 Decision 4 | 14 | [04-admission.md](04-admission.md) | Decision 4: Delete residual correctness-by-decline gates (ADR-0201 Decision 4) |
| ADR-0201 Decision 7.9 | 6 | [04-admission.md](04-admission.md) | Decision 7.9: One native-region rule (ADR-0201 Decision 7.9) |
| ADR-0201 DWU-1.1 | 6 | [04-admission.md](04-admission.md) | Emission defects to zero (ADR-0201 DWU-1.1) |
| ADR-0201 D2 | 5 | [04-admission.md](04-admission.md) | Decision 2: Binary outcome (ADR-0201 D2) |
| ADR-0201 DWU-1.2 | 5 | [04-admission.md](04-admission.md) | Vendor domain declines (ADR-0201 DWU-1.2) |
| ADR-0201 D5 | 2 | [04-admission.md](04-admission.md) | Decision 5: Row-level coverage and positive parity (ADR-0201 D5) |
| ADR-0201 D7.1 | 2 | [04-admission.md](04-admission.md) | Decision 7.1: Fail closed on complete-lowering lanes (ADR-0201 D7.1) |
| ADR-0201 Decision 4.4 | 2 | [04-admission.md](04-admission.md) | Decision 4.4: platformHelperRejection (ADR-0201 Decision 4.4) |
| ADR-0201 Decision 7.3 | 2 | [04-admission.md](04-admission.md) | Decision 7.3: One decision for census and runtime (ADR-0201 Decision 7.3) |
| ADR-0201 Decision 11 | 1 | [04-admission.md](04-admission.md) | Decision 7.11: One type authority (ADR-0201 Decision 11) |
| ADR-0201 Decision 4.2 | 1 | [04-admission.md](04-admission.md) | Decision 4.2: FusionHazards predicates (ADR-0201 Decision 4.2) |
| ADR-0201 DWU-1.3 | 1 | [04-admission.md](04-admission.md) | Decision 7.5: DWU-1.3 gated on NaN correctness (ADR-0201 DWU-1.3) |
| ADR-0168 section 8 | 31 | [05-kernel-selection.md](05-kernel-selection.md) | 8. Acceptance and coverage (ADR-0168 section 8) |
| ADR-0168 section 3 | 2 | [05-kernel-selection.md](05-kernel-selection.md) | 3. `DispatchEpoch`: one generation for every mutable routing input (Phase 4) (ADR-0168 section 3) |
| ADR-0168 §6 | 1 | [05-kernel-selection.md](05-kernel-selection.md) | 6. Region registry and vocabulary table (Phase 7) (ADR-0168 §6) |
| ADR-0191 phase 7 | 11 | [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | Legalization and one SPIR-V pipeline (ADR-0191 phase 7) |
| ADR-0191 phase 2 | 10 | [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | Layouts and bundles (ADR-0191 phase 2) |
| ADR-0191 phase 3 | 3 | [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | One module runtime and one registry (ADR-0191 phase 3) |
| ADR-0191 §3 | 2 | [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | 3. Caches stay warm (ADR-0191 §3) |
| ADR-0194 R1 | 39 | [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | One SHAPE_TABLE per range kernel (ADR-0194 R1) |
| ADR-0194 R4 | 21 | [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | 6c. One identity projection: `canonicalBindingLayout` (ADR-0194 R4, ADR-0194 section 6c) |
| ADR-0194 section 6d | 21 | [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | 6d. One emission identity before lookup (ADR-0194 section 6d) |
| ADR-0194 section 5 | 20 | [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | 5. Lane conversion (ADR-0194 section 5) |
| ADR-0194 section 7 | 10 | [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | 7. Phases (ADR-0194 section 7) |
| ADR-0194 section 4 / ADR-0194 §4 | 9 | [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | 4. Extent-dependent decisions move to launch (ADR-0194 section 4) |
| ADR-0194 R2 | 4 | [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | Each member owns its argument words (ADR-0194 R2) |
| ADR-0194 section 6b | 4 | [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | 6b. Segment-key identity is binding identity (ADR-0194 section 6b) |
| ADR-0194 section 6e | 4 | [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | 6e. Alternative sample sets state longer calls (ADR-0194 section 6e) |
| ADR-0194 section 6g | 4 | [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | 6g. Slice-gradient windows are runtime values (ADR-0194 section 6g) |
| ADR-0194 section 6h | 3 | [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | 6h. A row-call part reads its extents from the composite's table (ADR-0194 section 6h) |
| ADR-0194 phase 4 | 2 | [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | 4. Identity cut (ADR-0194 phase 4) |
| ADR-0194 section 2 | 2 | [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | 2. Shape table (ADR-0194 section 2) |
| ADR-0194 section 6 | 2 | [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | 6. Artifact identity (ADR-0194 section 6) |
| ADR-0194 R5 | 1 | [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | The range table's words (ADR-0194 R5) |
| ADR-0194 section 6c | 1 | [06-artifacts-and-shape-tables.md](06-artifacts-and-shape-tables.md) | 6c. One identity projection: `canonicalBindingLayout` (ADR-0194 R4, ADR-0194 section 6c) |
| ADR-0151 section 3 | 44 | [07-coverage.md](07-coverage.md) | Execution ledger (ADR-0151 section 3) |
| ADR-0151 §7 / ADR-0151 section 7 | 31 | [07-coverage.md](07-coverage.md) | 7. Coverage is the declared join (ADR-0151 §7) |
| ADR-0151 section 9 | 4 | [07-coverage.md](07-coverage.md) | Decode-critical op set (ADR-0151 section 9) |
| ADR-0151 section 8 / ADR-0151 §8 | 4 | [07-coverage.md](07-coverage.md) | Coverage and correctness vocabulary (ADR-0151 section 8) |
| ADR-0202 Decision 6 | 38 | [07-coverage.md](07-coverage.md) | Decision 6: Batch-level read-only catalog report sharing (ADR-0202 Decision 6) |
| ADR-0202 Decision 2 | 21 | [07-coverage.md](07-coverage.md) | Decision 2: Scoped entry points replace the monolith (ADR-0202 Decision 2) |
| ADR-0202 CWU-4.2 | 11 | [07-coverage.md](07-coverage.md) | Phase C4: retiring `probeEmission` per lane (ADR-0202 CWU-4.2) |
| ADR-0202 CWU-1.2 | 5 | [07-coverage.md](07-coverage.md) | Key discovery (ADR-0202 CWU-1.2) |
| ADR-0202 CWU-4.1 | 5 | [07-coverage.md](07-coverage.md) | Admitting retired lanes in the cross-check (ADR-0202 CWU-4.1) |
| ADR-0202 Decision 4 | 2 | [07-coverage.md](07-coverage.md) | Decision 4: Section timing that keeps reports deterministic (ADR-0202 Decision 4) |
