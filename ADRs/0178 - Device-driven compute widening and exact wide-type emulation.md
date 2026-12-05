# ADR 0178: Device-driven compute widening and exact wide-type emulation

## Status

Proposed (2026-11-16). Nothing implemented. It follows the user's standing dtype policy, recorded in ADR-0151 §8:
a lane admits every dtype the native op admits, and fills gaps by widening or casting, never by declining.
Narrowing is banned. Phases 1 and 2 follow from that policy. Phase 4 (DOUBLE without FP64) is decided
(user, 2026-11-16): lanes accept DOUBLE and compute it exactly, option (a) below; declining is not an outcome.

**Reframed (user contract 2026-11-11, ADR-0168 §8, ADR-0151 §7-§8; restated 2026-11-16).** A lane accepts every
cell it has a KernelSpec implementation or a delegation mapping for, at a dtype from the native op's descriptor.
Otherwise the native op runs normally. There are no decline assertions, expectation tables or dtype censuses.
Coverage (C1-C3) is the declared join from source; correctness is K1-K5. Admission verdicts and dtype cells are
diagnostics only. Under that model, a cell this ADR calls "declined" runs as the native
op, so its correctness does not depend on this ADR. Phases 1, 3 and 4 move cells from native or delegated execution
to compiled execution, exactly, so they raise C3 rather than fix correctness. Phase 2's pure refactor (the device
numeric resolution table) is unaffected. The other phases are prioritized from the declared join, not from the
decline counts below.

## Context

Mechanism C of the ADR-0151 coverage backlog covers places where a lane's row coverage is decided by a dtype
check instead of being declared. A read-only classification (`/tmp/c658-backlog/C_CLASSIFY.md`, 2026-11-16)
sorted 67 sites:

| Class | Sites | Meaning |
|---|---|---|
| OK | 26 | Already widens/casts, or is a device capability fact that the widening consumes. |
| WIDEN | 15 | Declines or supplies a dtype the device could compute through an exact wider type it holds. |
| EMULATE | 21 | No wider type exists: DOUBLE without FP64 (and oneDNN, FLOAT32-only), INT64/UINT64 without INT64, INT32/UINT32 folds above 2^24 through an f32-only vendor reduce. |
| OTHER | 5 | Not a dtype presence question: float conversion environment, the row's own dtype mask, oneDNN TypeCast limits. |

The current flow is device-blind in type selection and device-aware only in rejection:

1. `bindTypes` (`kernelspec/impl/RowDispatchSelect.cpp`) picks the compute type from storage
   (`floatAccumulatorOf(.., WIDEN_HALF_BF16)`, `integralPromotedComputeType`). The device is not consulted.
   The single exception is ADR-0177's `widenDeterminateUnderflowGraph`.
2. `bindLaneTypes` (`RowDispatch.h`) then runs `deviceTypeRejection` (`DeviceProfile.cpp`) and the lane's own
   `bindTypes`. After the walk, `unheldOperandSupply` and `dispatchDeviceRejection` (`RowDispatchStages.cpp`)
   decline `!device.computesIn(compute)`. About 13 stage hooks repeat `computesIn` / `has(INT64)` themselves.

So a device that holds an exact superset of the row's compute type still declines. Examples: oneDNN computing
BOOL or 8/16-bit integers through FLOAT32; NNAPI and ACL carrying INT8/UINT8/INT16/UINT16 storage on INT32;
NNAPI reducing narrow integers in INT32; NVRTC/PTX/StableHLO rejecting an integer node scope that Triton accepts.

Existing parts to reuse:
- `conversionIsExact` (`ElementTypeTable.h`), the exact-superset predicate;
- `kHoldableCarriers` / `holdableCarrierOf` (`HoldableCarriers.h`), used today by OpenVINO only;
- `composeIntegralPromotionGraph` and `widenDeterminateUnderflowGraph` (`KernelExprMath.h`), the precedents for
  a body rewrite keyed on the compute type;
- `foldCarrierInexactness` / `foldsThrough` (`KernelTemplates.h`), the range proof for integer folds through an
  f32 carrier.

## Decision

### Phase 1: storage carriers (data-only)
Where the device holds `holdableCarrierOf(storage)`, `unheldOperandSupply` keeps the operand on its carrier
instead of returning a precision supply. NNAPI's `nnapiLaneStorageDomain` and ACL's `aclLaneStorageDomain`
derive from `kHoldableCarriers` instead of hand-written predicates. NNAPI's `coversMonoid` /
`covers(REDUCE)` add the 8/16-bit integer storages, which accumulate in INT32. That is exact, and it is
native's own aggregate type for them. A UINT32 carrier on INT32 is bit-exact for movement and modular
arithmetic only; its compare, divide and shift-right are Phase 3 work.

### Phase 2: one device-driven compute selection
At the end of the MAP rewrite chain in `RowDispatchSelect.cpp` sits a single **device numeric resolution** step,
agreed with ADR-0177's owner (c6a7a362) on 2026-11-16. It is an ordered list of device-keyed body rewrites. Each
entry has a `gate(device, invocation)`, a `rewrite(graph, invocation, device)` and a `spellSuffix` naming the
device *facts* the gate read, never a device identity (Vulkan is one device-agnostic chip). The step owns
`activeAdmissionDevice()`, the spec interning and one re-plan per applied rewrite. Each entry re-reads the
invocation's compute type after the previous re-plan. The order is:
1. `widenForDevice`, spell suffix `widenForDevice:<from>-><to>`.
2. ADR-0177's `widenDeterminateUnderflowGraph`, unchanged. It runs second because it flags FLOAT32-scoped nodes
   by their final scope: a scope widened to DOUBLE is skipped, and a HALF compute promoted to FLOAT32 on a no-f16
   device then gets its subnormal protection too.
The restructure first lands as a pure refactor (ADR-0177's block moved into the list, with identical spell keys
and programs), validated against ADR-0177's own Vulkan delta. `widenForDevice` is added only after that.

`widenForDevice(graph, compute, device)` lives beside `widenDeterminateUnderflowGraph` in `KernelExprMath`.

Where it matters (from reading the chain, `RowDispatchSelect.cpp:455-635`):
- The chain already promotes 8/16-bit and BOOL compute to INT32 (`composeIntegralPromotionGraph`) and HALF/BF16
  compute to FLOAT32 (`bindTypes`) without asking the device. So the device-driven gap is mainly
  **INT32/UINT32 compute on a FLOAT32-only device (oneDNN Graph)**. INT32 into FLOAT32 is not exact in general,
  so the rewrite needs a per-node range proof, and it reuses ADR-0177's interval walk: an integer node whose
  interval lies within ±2^24 is exact in FLOAT32.
- Integer division becomes `trunc(a / b)`. This is exact for |a| < 2^24: a non-integer quotient is at least 1/|b|
  from an integer, and FLOAT32's error at q is below q·2^-24 < 1/|b|. Integer remainder follows from it.
- A bitwise op, a shift, or any node whose interval leaves ±2^24 keeps the row unchanged. That row then belongs to
  Phase 3 or stays a declared OTHER condition.
- **Scope after reading the lane and the walk (2026-11-16).** oneDNN Graph does not decline INT32 compute. Its table
  `supplyType`s DOUBLE, INT32, INT64, INT16, UINT16, UINT32 and UINT64 (`OneDnnGraphKernelExprLane.cpp:2380-2386`), and
  `supplyUncomputablePrecision()` runs such a slot as a native region inside the partition. So these rows are already
  accepted, and `widenForDevice` there changes a supplied region into in-graph FLOAT32 compute: fewer partition
  splits, no change in coverage. ADR-0177's interval walk gives an input node no bounds (`INPUT` falls to the
  unbounded `default`), so it can prove ±2^24 only if `widenForDevice` seeds each input's interval from its storage
  type. That proves INT8/UINT8/INT16/UINT16/BOOL storage promoted to INT32 compute, never INT32 or UINT32 storage,
  whose input range is already 2^31.
- Most of the other WIDEN sites are not device facts at all: lane storage domains (Phase 1) and lane node-scope
  tables (NVRTC/PTX/StableHLO integer scope). These are data fixes in the lane tables, not entries in this step.
- If the device does not compute in `compute`, choose the narrowest type it does compute that is an exact
  superset (`conversionIsExact`, or a `foldCarrierInexactness` range proof for folds).
- Rewrite the body for it, as `composeIntegralPromotionGraph` does, rounding each result back to its own scope
  type the way native rounds.
- Intern the rewrite under a spell key that names the device facts it depends on.

`deviceTypeRejection`, `dispatchDeviceRejection` and the stage hooks then call one
`DeviceProfile::heldComputeFor(type)` helper. After Phase 2 they become assertions: a held type always reaches
them, and a type with no held superset goes to Phase 3 or 4. Lanes keep no dtype policy of their own;
NVRTC/PTX/StableHLO accept an integer node scope by rescoping a copy, as Triton's `admitNodePolicy` already does.

Position-building tokens are index work, so they run in the central integer position region, never in a float
row's compute type. An expanded BELOW's IOTA and compare, and an expanded OFFSET's affine walk, run in place when
the bound compute is an integer that holds every span they compute; otherwise they run in the region of the lane's
own binding (`bindLaneTypes` records it, `PositionRegion::enter(type)` binds it). The index type is chosen by one
shared rule, `kernel_templates::choosePositionType`, which admission (`admitBelow`, `admitOffset`) and emission
(`Emitter::below`, `Emitter::offset`) both run: INT32, then INT64, the first whose region the lane binds and where
the span rule, the structural coverage and the lane's walk of the mapped graph (the BELOW `less` graph, the OFFSET
affine graph) all hold. A BELOW's BOOL mask, or an OFFSET's address, crosses back to the row through the existing
NARROW / WIDEN. If no candidate fits, or the lane has no recorded binding, the pre-region in-place rule decides
unchanged (its admission or its own decline), so the rule only ever widens what a lane admits.

### Phase 3: INT64/UINT64 as two 32-bit words (exact)
On a device that has INT32 but no INT64, a 64-bit integer value is a (hi, lo) pair of INT32 words:
- add and subtract with carry or borrow;
- multiply through 16-bit partial products (or `umulExtended` where the lane has it);
- compare as hi first, then lo unsigned;
- shifts across the word boundary;
- divide by restoring long division.
Every operation is bit-identical to native INT64. The same pair also carries 64-bit index and position domains
(`wholeMatmulIndexType`, the shape-constant hooks) when an extent exceeds INT32. It replaces the INT64 branch of
`deviceTypeRejection` and the hook `has(INT64)` checks.

### Phase 4: DOUBLE without FP64 (decided: accept, exact soft-float)
Double-float (an unevaluated sum of two FLOAT32 values) is **not** binary64. It has about a 48-bit significand
against 53, FLOAT32's exponent range (it overflows above about 3.4e38 and loses precision below about 1e-38), and
no binary64 rounding. It cannot reproduce native DOUBLE results, so it fails K2. An exact choice must be one of:
- **(a) Soft-float binary64 on 32-bit integer words.** Exact IEEE add/sub/mul/div/sqrt/fma with
  round-to-nearest-even. Transcendentals come from the same fdlibm algorithms native uses, run on the soft-float
  primitives. Possible on lanes with INT32 arithmetic (Vulkan without fp64, Metal, NNAPI). It costs roughly
  10-50x a hardware f64 operation. It is impossible on oneDNN Graph, which has no integer compute, so oneDNN
  DOUBLE rows stay native regions.
- **(b) Named capability gap.** The row × DOUBLE pair on that lane is a reported gap under C2: "no binary64 on
  this device". The node runs as a native region, as today, but the reason is stated in the coverage tables,
  not hidden among decline causes.
- **Known Phase 4 cases.** Since 2026-11-16, bilinear resize computes its scales, positions, weights and cascade in
  DOUBLE on every artifact (ADR-0134, user decision: one wide contract instead of CPU DOUBLE vs CUDA FLOAT32).
  Every lane accepts it: Vulkan devices without `shaderFloat64` compute its DOUBLE nodes in exact soft-float
  binary64 (VulkanSoftFloat64.cpp, a pre-SPIR-V pass on i64 words, with upstream wide-integer emulation where Int64
  is also absent). oneDNN Graph has neither f64 nor integer arithmetic, so its admission supplies the DOUBLE scope
  inside the accepted segment exactly as it supplies DOUBLE storage (OneDnnGraphKernelExprLane.cpp
  admitOneDnnNodePolicy); OpenVINO already does the same.
- **Rejected: double-float as DOUBLE.** It would admit results that differ from native, which ADR-0151's
  correctness levels do not allow.

## Consequences

- Phase 1 changes lane data tables only; it touches no shared header except the two lane-metadata headers.
  NNAPI and ACL can only be validated on an Android/ARM device, not on this host.
- Phase 2 touches `RowDispatchSelect.cpp` and `KernelExprMath.{h,cpp}` (owned by ADR-0177's change, so it must be
  coordinated with that owner) and `DeviceProfile.{h,cpp}`. The header change recompiles every kernelspec TU on
  every backend.
- Phase 3's cost is limited to the nodes whose type is 64-bit on such a device.
- After Phases 1-3, every remaining dtype decline is either a declared OTHER condition or a Phase 4 DOUBLE pair.
  That is the state ADR-0151 §8 asks for: dtypes are not a coverage dimension.
- The hook sites the classification labelled WIDEN (Token, KvCache, IndexedWrite, the ShapeConstant compares) still
  need their type derivations read. A hook that only ever asks for INT64 or DOUBLE belongs to Phase 3 or 4.

## Validation

Per phase, method-level deltas with no gate, and only for what the phase changed:
- **Phase 2/3:** `KernelSpecLaneRowParityTest#laneRowParity*` narrowed to the rows whose verdict changed (the
  KernelSpec catalog report diff names them) on CPU, CUDA and Vulkan, with VERIFIED_TEST_COUNT > 0;
  `KernelPrimitiveConformanceTest#primitiveConformanceReportHasNoMismatch` on each backend built.
- **Phase 1:** NNAPI/ACL rows need an Android or ARM runner; until one runs, Phase 1 is reported as implemented,
  not verified.
