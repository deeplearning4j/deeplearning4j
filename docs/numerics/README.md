# Numerics developer reference

Detail for [ADR 0179](../../ADRs/0179%20-%20Numerics.md). Read the ADR first: it states the idea, the main decisions and how they are
implemented. These files hold what a developer needs when working inside the area: the rules and invariants,
the contracts, the named types and files, the per-case decisions, the implementation state and the open work.

## Files

| File | Area | Former ADRs |
|---|---|---|
| [01-libm-leaves.md](01-libm-leaves.md) | Correctly rounded libm leaves and project-owned log2 and log10 | 0179, 0196 |
| [02-fold-order-and-nan.md](02-fold-order-and-nan.md) | Fold order and NaN-first max, min and argmax | 0180, 0182 |
| [03-lane-arithmetic-and-widening.md](03-lane-arithmetic-and-widening.md) | Two-product materialization, lane arithmetic policy and compute widening | 0147, 0177, 0178 |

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
| ADR-0179 decision 4 | 2 | [01-libm-leaves.md](01-libm-leaves.md) | Oracle (ADR-0179 decision 4) |
| ADR-0196 decision 5 | 5 | [01-libm-leaves.md](01-libm-leaves.md) | Exactness contract (ADR-0196 decision 5) |
| ADR-0196 P1 | 3 | [01-libm-leaves.md](01-libm-leaves.md) | No fused multiply-add (ADR-0196 P1) |
| ADR-0196 A1 | 1 | [01-libm-leaves.md](01-libm-leaves.md) | Amendment A1: tanh joins the project-owned leaves (ADR-0196 A1) |
| ADR-0182 INC-513fe7ccf87b | 2 | [02-fold-order-and-nan.md](02-fold-order-and-nan.md) | Incident record (ADR-0182 INC-513fe7ccf87b) |
| ADR-0178 Phase 4a | 6 | [03-lane-arithmetic-and-widening.md](03-lane-arithmetic-and-widening.md) | Option (a): soft-float binary64 (ADR-0178 Phase 4a) |
| ADR-0178 Phase 2 | 1 | [03-lane-arithmetic-and-widening.md](03-lane-arithmetic-and-widening.md) | Phase 2: one device-driven compute selection (ADR-0178 Phase 2) |
| ADR-0178 Phase 4 | 1 | [03-lane-arithmetic-and-widening.md](03-lane-arithmetic-and-widening.md) | Phase 4: DOUBLE without FP64 (ADR-0178 Phase 4) |
