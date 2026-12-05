# ADR 0170: Legacy op identity derived from native tables

## Status

Proposed (2026-11-11). Related: ADR-0167 (per-op routing policy, `legacy/<FAMILY>/<opNum>` identity
keys), ADR-0168 (central dispatch graph), ADR-0169 (KernelSpec rows for every declarable op).
Nothing in the Decision section is implemented yet; the "Landed with this ADR" list is the only
code change that accompanies it.

## Context

The legacy kernel families (`loops/legacy_ops.h`: `PAIRWISE_TRANSFORM_OPS`, `SCALAR_OPS`,
`BROADCAST_OPS`, `TRANSFORM_*_OPS`, ...) are addressed by `(family, opNum)`. Three tables describe
that identity space and they disagree:

1. the **native tables** in `legacy_ops.h` (authority for what the kernels run);
2. each **Java class's own** `opType()` / `opNum()` (authority for what a Java node serializes as);
3. the hand-written switches in `LegacyOpMapper.java` (what a `(opType, opNum)` pair deserializes
   to, and what `KernelSpecLegacyIdentityParityTest` uses to turn a native census identity into a
   Java op).

`LegacyOpMapper` is a second copy of (1) and (2) maintained by hand, and it carries two numbering
generations in the same switches: native numbering, and the pre-renumbering ids kept so old
serialized graphs still load (`pairwiseOpClass` is entirely the old generation; `scalarOpClass`
and `broadcastOpClass` are mixed). Nothing checks the three tables against each other, so they
drift in three ways.

**Unresolved identities.** The parity test fails with
`LegacyOpMapper could not resolve opNum N for family F` for 3,512 admitted cases: PAIRWISE 1,601,
SCALAR 1,374, BROADCAST 188, TRANSFORM_SAME 192, TRANSFORM_STRICT 157. About 3,000 of those have
no Java legacy class at all (see the lists below), so no mapper edit can fix them: legacy
arithmetic, comparison and logical kernels are reached from Java only through declarable ops.

**Silent misroutes.** A table entry can resolve to a class whose own `(opType, opNum)` is a
different key, so the case runs and reports on the wrong op. Verified against `legacy_ops.h` and
the classes' own `opNum()`:

| Key | Mapper returns | Native op at that key | Why it is wrong |
|---|---|---|---|
| SCALAR 7 | `ScalarLessThan` | ELU | class is `SCALAR_BOOL`, own opNum 2 |
| SCALAR 8 | `ScalarGreaterThan` | ELUDerivative | `SCALAR_BOOL`, own 1 |
| SCALAR 16 | `ScalarGreaterThanOrEqual` | ReverseMod | `SCALAR_BOOL`, own 4 |
| SCALAR 9, 10, 11 | `ScalarEquals`, `ScalarLessThanOrEqual`, `ScalarNotEquals` | no native id 9-12 | pre-renumbering ids only |
| BROADCAST 7 | `EqualTo` (custom op) | Pow | not a `BaseBroadcastOp` |
| BROADCAST 8-12 | custom comparison ops | no native id 8-12 | pre-renumbering ids only |
| TRANSFORM_STRICT 2 | `LogSoftMax` (custom op) | ScaledTanh | no Java ScaledTanh class |
| TRANSFORM_SAME 15 (unary / unknown arity) | `FModOp` | Identity | `FModOp` own 15 is the *pairwise* FMod |

The SCALAR/BROADCAST rows are old-generation ids: the comparison classes now serialize as
`SCALAR_BOOL` / custom ops, so no current writer emits them under `SCALAR` / `BROADCAST`. They
were deliberately **not** removed with this ADR, because an unnamed legacy node in an older
serialized graph resolves through exactly these entries, and nothing in the repository proves no
such graph exists. Removing them turns a wrong-for-native entry into a load failure for old files.
That tradeoff is the argument for splitting the two generations (Decision 1), not for editing in
place.

Other stale entries with no native id (cannot be produced by a current writer): BROADCAST 24, 25
(`And`, `Or` are pairwise-bool classes), TRANSFORM_SAME 8 (`Min`, which is the pairwise number
reached through the unknown-arity fallback) and 20, TRANSFORM_STRICT 0 (`Abs`) and 35
(`ELU` is a custom op).

A related hazard: `BaseBroadcastBoolOp.opType()` returns `Type.BROADCAST` while its
`getOpType()` returns `Type.BROADCAST_BOOL`. FlatBuffers writes `opType()`, so the bool broadcast
classes serialize as `(BROADCAST, 0..11)`, which collides with the BROADCAST table above. Only
name-based resolution in `FlatBuffersMapper.legacyOpClass` rescues them.

**Same number, different op, per family.** Aliasing one family's resolver to another by number is
wrong: TRANSFORM_ANY 0 is `Assign` but PAIRWISE 0 is `Add`; PAIRWISE 1 is `CopyPws` while
SCALAR 1 is `Subtract`. Any fix has to be keyed by `(family, opNum)`, never by number alone.

### Per-family state after the landed fixes

"Class" = a Java class whose own `opType()`/`opNum()` equals the native key. "Declarable-only" =
resolves to a custom op (no legacy kernel run). Native ids come from `legacy_ops.h`.

**PAIRWISE** (44 ids: 0-43). Class: 1 (`CopyOp`), 4 (`PowPairwise`, TRANSFORM_ANY), 7 (`Max`),
8 (`Min`), 10 (`Axpy`), 12 (`CompareAndSet`, two-input form), 13 (`CompareAndReplace`),
14 (`RemainderOp`, TRANSFORM_ANY), 15 (`FModOp`), 24 (`RelativeError`), 25 (`BinaryRelativeError`),
26 (`BinaryMinimalRelativeError`), 34 (`AMax`), 35 (`AMin`).
**Unmapped, no Java class (30):** 0, 2, 3, 5, 6, 9, 11, 16-23, 27-33, 36-43.

**SCALAR** (49 ids: 0-8, 13-52). Class: 0-6, 13 (`ScalarMin`), 14 (`ScalarSet`),
17 (`ScalarRemainder`), 18 (`ScalarFMod`), 31 (`Pow`), 32 (`PowDerivative`), 35 (`LeakyReLU`),
36 (`LeakyReLUDerivative`), 37 (`ReplaceNans`), 38 (`LogX`), 39 (`RectifiedLinear`), 40 (`Relu6`),
41 (`Step`). Misrouted: 7, 8, 16. **Unmapped, no Java class (26):** 15, 19-30, 33, 34, 42-52.

**BROADCAST** (31 ids: 0-7, 13-23, 26-37). Class: 0-6, 13-16. Declarable-only by name:
17, 18, 19, 23, 27, 28, 29, 30. Misrouted: 7. **Unmapped (11):** 20, 21, 22, 26, 31-37.

**TRANSFORM_SAME** (16 ids: 0-7, 11, 12, 13, 15, 17, 18, 19, 21). Class: 0, 1, 3, 4, 5, 7, 11, 12,
13, 17, 18. Declarable-only: 6 (`Cube`). Misrouted: 15. **Unmapped (3):** 2, 19, 21
(`ClipByValue` is a custom op; `Copy`'s Java class `CopyOp` is numbered 1 in the pairwise table).

**TRANSFORM_STRICT** (56 ids: 2-58 except 35). Misrouted: 2. **Unmapped (7):** 3, 14, 15, 16, 17,
18, 20 (`Affine`, `ACoshDerivative`, `ASinhDerivative`, `SinhDerivative`, `LogSigmoidDerivative`,
`SpecialDerivative`, `StabilizeFP16` have no Java class). 57 and 58 (`Mish`, `MishDerivative`)
were unmapped although the classes exist; fixed. Own `opNum()` was re-read for the derivative
classes and for the elementwise classes at 19, 22-25, 27, 29-34, 36-41, 43-58; `Sigmoid` (26),
`SoftPlus` (28) and `SELU` (42) were not re-read and are left to the consistency check.

All other families (TRANSFORM_FLOAT, TRANSFORM_BOOL, TRANSFORM_ANY, REDUCE_*, REDUCE3, RANDOM,
INDEXREDUCE, SUMMARYSTATS, SCALAR_BOOL, PAIRWISE_BOOL, BROADCAST_BOOL) resolve every census id.
The `*_INT` families are routed through `LEGACY_ALIAS` already (below).

## Decision

1. **Derive the Java mapping from the classes' own identity, not a hand table.** At class-holder
   initialization, build `(opType, opNum, arity) -> class` from the legacy (non-`CustomOp`)
   `DifferentialFunction`s already registered in `DifferentialFunctionClassHolder`, using each
   class's own `opType()` / `opNum()`. Arity is part of the key because some classes number
   themselves by input count (`CompareAndSet` is 13 unary, 12 with `y`). Two classes registering
   the same key fail class-holder initialization. Prerequisite: every legacy class needs a no-arg
   constructor (`LeakyReLUDerivative` has none today). `LegacyOpMapper`'s hand switches shrink to
   one explicit, separately named table of **pre-renumbering serialized ids**, with a
   comment naming the generation, so old-graph loading is preserved and the native-numbered path
   can never fall into it. `FlatBuffersMapper` keeps name-first resolution.

2. **Extend the native `LEGACY_ALIAS` mechanism to every legacy kernel that has a declarable.**
   Today `legacyIntKernelDeclarable` (`KernelLaneCoverage.cpp`) maps the seven `*_INT` kernels to
   their bitwise declarables, the census emits cause `LEGACY_ALIAS:declarable/<name>`, and
   `resolveLegacyAliasDeclarable` in `KernelSpecLegacyIdentityParityTest` builds that declarable
   instead of failing. Generalize the table from "int kernels" to a `(family, kernel) -> declarable`
   map covering every `legacy_ops.h` kernel with a declarable equivalent, so identities with no
   Java class (the roughly 3,000 cases above) route to the declarable and are credited from its
   evidence. A kernel is aliased only when the declarable provably dispatches to that legacy loop
   (as the bitwise declarables do through `BroadcastIntOpsTuple::custom`). A declarable that merely
   computes the same math through another path does not exercise the legacy kernel; those
   identities are reported as unreached, never as covered. The alias table is read by the census,
   the routing policy and the test from one place; the Java side must not carry a copy.

3. **A consistency check that fails on disagreement.** One test in `platform-tests` enumerates the
   native census identities and the Java legacy classes and fails when:
   - a native `(family, opNum)` has neither a Java class (own identity), a `LEGACY_ALIAS` entry,
     nor a named exemption (unmapped);
   - the class resolved for a native key has a different own `(opType, opNum)` (misroute);
   - a Java legacy class's own `(opType, opNum)` is not a native key and not in the
     pre-renumbering table (stale);
   - an alias names a declarable absent from `OpRegistrator` (dangling).
   `KernelSpecLegacyIdentityParityTest` then resolves identities only through this derived
   mapping, so "could not resolve" can no longer mean "the hand table is incomplete".

## Landed with this ADR

- `TRANSFORM_STRICT` 57 / 58 -> `Mish` / `MishDerivative` (own opNum 57 / 58, `TRANSFORM_STRICT`).
- `SCALAR` 36 -> `LeakyReLUDerivative` (own opNum 36, `SCALAR`).
- `LegacyOpMapper.pairwiseTransformOpClass(int)`: native `PAIRWISE_TRANSFORM_OPS` numbers resolve
  across the pairwise-capable families by each class's own opNum, adding `PowPairwise` (4) and
  `RemainderOp` (14), which are TRANSFORM_ANY; `transformAnyOpClass` is not consulted as a whole
  because its numbering differs. The parity test's PAIRWISE lookup calls it.
- The misroute table above is documented, not changed (see Context for why).

## Consequences

- Decision 3 turns every future numbering disagreement into a named test failure at the moment it
  is introduced, instead of a silently wrong op or a 3,000-case failure wave.
- Decision 1 removes the hand-maintained copy; adding a legacy class needs no mapper edit, and the
  old-graph table becomes a closed, reviewable list.
- Decision 2 clears the ~3,000 no-class cases only to the extent aliased declarables dispatch to
  the legacy loops; the rest are honestly reported as unreached rather than hidden by an alias.
- Cost: derivation instantiates each legacy class once at startup, and the arity-keyed registry
  needs the no-arg-constructor audit. The consistency check is the more urgent half and does not
  depend on Decision 1.

## Open questions

- Which unmapped kernels have a declarable that really dispatches to the legacy loop. This needs
  a per-kernel read of the declarable bodies and is the main work in Decision 2.
- Whether `BaseBroadcastBoolOp.opType()` should return `BROADCAST_BOOL` (it would stop colliding
  with the BROADCAST table, but changes the serialized type of existing files).
