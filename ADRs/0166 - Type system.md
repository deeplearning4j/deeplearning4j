# ADR 0166: Type system - promotion, conversion, element types and dtype admission

## Status

Mixed; each area below states its own. The promotion join and selective rendering are implemented. Central native
dtype admission (ADR-0203) is proposed.

This ADR states the idea, how it is implemented and the main decision of each area. The detail is in the developer
reference, [`docs/type-system/`](../docs/type-system/README.md). Consolidated 2026-12-11 from 10 former ADRs; the
originals are in git history (`git show "aafc8b26e8:ADRs/<original file name>"`).

## Context

Type rules were re-derived wherever they were needed. Promotion was the maximum of native `DataType` enum ids,
which follow declaration order and not precision, so `FLOAT32` with `BFLOAT16` gave `BFLOAT16` and `INT64` with
`UINT8` gave `UINT8`. The same decision was re-implemented in native shape functions, in Java dtype inference and
in the KernelSpec layer. Each compiled lane kept its own dtype spelling table, its own saturating casts and its
own reduction identities. Instantiating every template type combination produced binaries above 1 GB.

## Decision: the idea

1. **Promotion is a join.** The result type of two operands is their join on `DataType` over the kind lattice
   bool < integer < float, implemented once on each side of JNI. Promotion widens and never narrows either
   operand (ADR-0166).
2. **One admission for a native call.** Which inputs are staged to which compute type, what each output computes
   in, and whether the call is refused is decided by one function that every consumer calls. Outputs adapt; the
   only refusal is a string against a numeric or BOOL type. Per-op edits are rejected (ADR-0203).
3. **Type facts have one source.** The element type table, conversion compositions, integer edge behaviour and
   reduction identities live in shared headers that every lane reads (ADR-0154).
4. **Every dtype transition is one node.** A conversion is one `CONVERT(to)` node with one rule, and a lane
   implements it only through the shared composition (ADR-0165).
5. **Fixes widen.** A defect in integer or BOOL storage is fixed with the storage type's exact arithmetic, never
   by listing fewer types (ADR-0174, ADR-0140).
6. **Only valid combinations are instantiated.** Template type combinations are discovered at CMake configure
   time from semantic rules, and every platform alias of a semantic type is generated automatically (ADR-0039,
   ADR-0047).

## How it is implemented

| Piece | What it is | Where |
|---|---|---|
| The join, native | `resultType`, the accumulator policy, compile-time `promote_type` | `libnd4j/include/array/DataTypeUtils.h` |
| The join, Java | `DataType.resultType`; the pairwise pickers delegate to it | `org.nd4j.linalg.api.buffer.DataType` in nd4j-api |
| Conversions | One composition per transition, shared by every lane | `libnd4j/include/graph/kernelspec/ConversionCompositions.h` |
| Legacy functors | Exact integer and BOOL arithmetic per functor | `libnd4j/include/ops/ops.h` |
| Selective rendering | Configure-time discovery of valid type combinations and alias variants | The libnd4j CMake type system (see ADR 0183 for the build) |
| Gates | Scalar operand contract and condition-mode lane parity | `ScalarOpDtypeContractTest`, `ConditionModeLaneParityTest` in `platform-tests` |

## The areas

### 1. Promotion and dtype admission

Former ADRs: 0166, 0203. Detail: [01-promotion-and-admission.md](../docs/type-system/01-promotion-and-admission.md).

The lattice in short. Different kinds: the higher kind wins unchanged, so `HALF` with `INT64` is `HALF`. Two
floats: the narrowest float whose exponent and mantissa bits dominate both, so `HALF` with `BFLOAT16` is
`FLOAT32`. Two integers of mixed signedness: the smallest signed type with strictly more value bits than the
unsigned operand. `UINT64` with a signed integer is `DOUBLE`, matching NumPy; that inexactness is accepted. A
golden test pins the table.

ADR-0203 addresses two failure families of the native dtype sweep with one central rule: an output type the
descriptor does not list, and mixed data operands reaching a one-type kernel. The join governs compute only;
output types do not change, and a caller output that cannot hold the compute type exactly is recorded, not
refused.

State: ADR-0166 is filed as proposed with the join, the accumulator policy, the golden gate and the migration of
the inventoried sites implemented. ADR-0203 is proposed (2026-11-28) with little recorded as landed; the header it
names for the single admission function is not in the tree.

### 2. Element types, conversions, scalar operands, integer and bool storage

Former ADRs: 0154, 0165, 0140, 0174.
Detail: [02-element-types-and-conversions.md](../docs/type-system/02-element-types-and-conversions.md).

ADR-0154 moves the per-lane type rules into shared headers: the element type table, saturating conversions,
storage narrowing, integer edge behaviour (division by zero, minimum divided by minus one), reduction identity and
reduction legality. ADR-0165 withdraws the one carve-out ADR-0154 left and makes every transition an explicit
conversion node, after hand-written implicit transitions drifted and caused device defects. ADR-0140 fixes scalar
kernels that read the operand, the scalar and the result through one storage type. ADR-0174 fixes legacy functors
that were written for floating storage but instantiated for every integer type and BOOL.

State: the central primitives of ADR-0154 are in source and the CPU MLIR, StableHLO, MLX and NNAPI lanes are
migrated; other lanes are pending. ADR-0165 has steps 1 and 2 done and step 3 open. ADR-0140 is implemented.
ADR-0174 is implemented on CPU, with a CUDA build pending for part of it.

### 3. Selective rendering and template instantiation

Former ADRs: 0039, 0047, 0031, 0030. Detail: [03-selective-rendering.md](../docs/type-system/03-selective-rendering.md).

About 20 types give 8,000 three-type instantiations. ADR-0039 instantiates only the combinations that semantic
rules admit. ADR-0047 adds alias coverage: `long` and `int64_t` are one type on 64-bit Linux and two on 64-bit
Windows, so a list of exact spellings failed at link time. ADR-0031 (instantiation macros) and ADR-0030 (a second,
smaller artifact) are superseded and kept for the record.

State: ADR-0039 and ADR-0047 are implemented.

## Related ADRs

ADR 0179 (numerics: what a result's bits are once its type is fixed), ADR 0141 (rows carry typed signatures; device
type limits are legalized in lowering, never narrowed), ADR 0131 (native op contracts).

## Code citations

Source code cites the former ADRs by number and anchor, for example `ADR-0203 §7`. The headings that carry those
anchors are in the developer reference, and [its index](../docs/type-system/README.md#legacy-anchor-index) lists
every cited anchor with its file and heading.
