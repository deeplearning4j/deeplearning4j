# ADR 0203: Central native dtype admission

## Status

Proposed (2026-11-28). User GO relayed by the coordinator (7df476c6). Rulings folded in: 864f4a8d (split, op
classes, one role home, bypass paths), 1a80a2de and de98926a (exact staging, PACKED, FP8 ordering).

Amends ADR-0131 (VALUE inputs), ADR-0166 (type promotion as a join, "Input roles" from Part 3a) and the FP8
legalization contract (OpDescriptor.h `Fp8Legalization`). Depends on:
- Part 3a r3 (`InputRole.h`, `OpDescriptor::addInputRole` / `inputRole` / `validateInputRoles`).
- Step 2's `admitLegalizedInputDataType`.
- b10b9bb4's per-tuple FP8 carried derivation (`Fp8LegalizedCall` evaluates `fp8LegalizationFor` on the
  concrete tuple). It lands with or before section 6 here.

## Context

The native dtype sweep (NativeDeclarableDtypeSweepTest) fails in two families that no per-op edit can close.

1. **"failed check for output"** (`DeclarableOp::validateDataTypes`, fastpath :998-1008 and the VariableSpace
   branch from :1012). A caller (Java's `calculateOutputDataTypes`, a DSP plan, a test) hands an output whose
   type the descriptor's output rule does not list, and the op refuses it. The op could compute in the type it
   would allocate and store once into the caller's buffer.
2. **Single-T "Expected [X]; Actual [X, Y]"** (legacy executioner guards: `execBroadcast`, `execTransformSame`, ...).
   Mixed-dtype DATA operands reach kernels built for one T. `ValueInputDtypeGuard` already converts operands,
   but only for the ~70 ops that opted in with `setValueInputs` / `setValueInputFn` / `OP_TRAIT_ACTIVATION`.
   Every other op meets the mixed call raw.

A third root sits beside them: an op whose selector type lists carry no FP8 path still admits FP8 operands through
`ANY`, unless it, or its class (`declareClassFp8Legalization`, broadcastable ops only), declares a legalization.

The per-op N-series patched these one op at a time (setValueInputs lists, shape-function edits, body staging).
The user rejected that shape. The admission rule must be central.

## Decision

### 1. One implementation: `admitCall`

A new header `ops/declarable/CallAdmission.h` (implementation `ops/declarable/impl/CallAdmission.cpp`) declares the
one rule:

```
AdmittedCall admitCall(const OpDescriptor& descriptor, const CallTypes& call);
```

`CallTypes` holds the call's input and output dtypes by position, the I-argument count and the B-arguments.
`AdmittedCall` holds:
- `refusal`: empty, or the single typed refusal of section 4;
- `computeType`: the exact join of section 3, or UNKNOWN when nothing stages;
- for every input, the stage target: UNKNOWN when the input is not staged;
- for every output, the compute carrier: UNKNOWN when the output is stored as-is;
- `sameTypeCall`: true when nothing stages.

Every consumer calls this one function. No consumer re-derives any part of it:

| Consumer | Today | After |
|---|---|---|
| `DeclarableOp::validateDataTypes` output check (fastpath, VariableSpace) | throws on any non-admitted output | throws only `refusal` |
| `DeclarableOp::execute` staging | `ValueInputDtypeGuard` from `valueInputComputeType` | `CallAdmissionStage` from `admitCall` |
| `Fp8LegalizationGuard` value-compute join (`minFp8ValueCompute`) | VALUE inputs | `admitCall`'s join over non-FP8 DATA inputs |
| KernelSpec oracles `op.valueInputComputeType`, `op.isValueInput`, the facts at `RuntimeOracles.cpp:177-223, 328-332` | `valueInputComputeType` / `isValueInput` | `admitCall` on the row's tuple |
| `RowDispatchSelect` converted row calls (`describeConvertedRowCall`) | the oracle above | the oracle above (unchanged call site) |
| DSP `admitSlotInputs` (`NativeDynamicShapePlan.cpp:9707-9709`) | `validateDataTypes` | `validateDataTypes` (so `admitCall`) |
| `EagerCallAdmission.h` (Java eager with `shapeFunctionOverride`) | `validateDataTypes` | `validateDataTypes` (so `admitCall`) |

`OpDescriptor::valueInputComputeType`, `isValueInput` and `hasValueInputs` stay as thin forms of `admitCall` for
their remaining callers. They are not a second rule.

### 2. Which inputs stage: roles and op classes

**Roles.** The role home is OpDescriptor's `InputRole` (Part 3a). There is no second table, flag or list.
- Only a DATA input is ever staged.
- INDEX, SHAPE and CONTROL inputs are never staged. Their consumers read them as numbers (ADR-0166 "Input roles").
- This ADR adds a fifth role, **PACKED**, in the implementation draft (ruling de98926a; 3a is not re-cut). A PACKED
  input is a quantized payload, its scales or its zero-points. The op decodes that storage itself, so it is never
  staged, converted, widened, byte-viewed as DATA or string-refused as a number. Delegation passes it through
  unchanged. b10b9bb4 owns its KernelSpec mirror (`packedWeightFormatIArg >= 0` rows and the QT dequantize
  operands). PACKED ships in the same round as DATA-default staging (hard condition).

**`setValueInputs` / `setValueInputFn` / the activation input-0 rule** are kept, not deleted. They are now
declarations that the named inputs are DATA, which `validateInputRoles` already holds: no VALUE input carries a
non-DATA role. Under the DATA default they no longer limit which inputs stage. Any other input of those ops that is
not data must carry an `addInputRole` declaration.

**Declarations this unit adds** (op-local, in each op's `DECLARE_TYPES`):
- INDEX: `fused_rope` input 1 of its two-input form (the position; the three-input form's cos/sin tables are
  DATA); `dual_rope` input 1; `fused_mrope` inputs 1-3; `fused_qk_norm_rope` input 4.
- SHAPE: `dropout_bp` and `alpha_dropout_bp` input 0 (x names the forward operand and is read only for its shape).
- PACKED: `quantized_matmul` input 1; `ggml_qmatmul` input 1; `ggml_dequantize` input 0; `fp8_dequantize`
  inputs 0 and 1 (codes and their scales).

`reduce_max_bp` / `reduce_min_bp` x is DATA (1a80a2de). Its values are compared to place the gradient. It is
protected by exactness (section 3), not by a role.

**Op classes.** Three, each an op-local fact read through `hasAnyTrait`. None is a central table.
- **VALUE_COMPUTE**: the default. DATA inputs stage to the exact join.
- **STRUCTURAL_MOVE**: a new op-local trait, `OP_TRAIT_STRUCTURAL_MOVE`. Every output element is a copy of one
  input element, or a constant fill. The op computes in each output's own type: a DATA input of another type
  converts at store, and no join is formed.
  - A single-type body realizes that store as a load: each DATA input whose type differs from its output's carrier is
    staged into that carrier before the body. A move commutes with a conversion, so the values equal a converting
    store. This is not the lossy join section 3 (a) forbids, since no join is formed; a narrowing records
    `NARROWING_STORE` (ruling 03d8e2b7).
  - `OP_TRAIT_DATA_MOVEMENT` is not this fact. The live census finds it on ops that compute: `segment_sum` /
    `segment_prod` / `segment_mean`, `scatter_add` / `scatter_mul`, `resize_bilinear` / `resize_bicubic` /
    `resize_area`, `adjust_hue`, `rgbToHsv`, `grid_sample`, `ema_update`, `deformable_conv2d`, the rope family.
  - It is declared on the pure-movement ops: reshape, flatten, squeeze, expand_dims, transpose, order, slice,
    strided_slice, concat, split, split_v, stack, unstack, parallel_stack, tear, tile, tile_to_shape, repeat,
    broadcast_to, linear_copy, reverse, reverse_sequence, roll, mirror_pad, pad (policy, below), gather, gather_nd,
    embedding_lookup, csr_edge_gather, scatter_update, scatter_nd_update, dynamic_partition, dynamic_stitch,
    batch_to_space(_nd), space_to_batch(_nd), space_to_depth, depth_to_space, matrix_diag, matrix_diag_part,
    diag, diag_part, matrix_set_diag, matrix_band_part, triu, spdiags, identity_n, stop_gradient, random_shuffle,
    random_crop, resize_nearest_neighbor, fill, and reverse_bp (it moves eps into x's type; x is a SHAPE input and
    the three-input form's axes an INDEX input; ruling 03d8e2b7).
- **BITWISE_EXACT**: a new op-local trait, `OP_TRAIT_BITWISE_EXACT`, on bitwise_and, bitwise_or, bitwise_xor,
  shift_bits, rshift_bits, cyclic_shift_bits, cyclic_rshift_bits, toggle_bits and bits_hamming_distance.
  - These ops never convert an input: a bit pattern's width is its meaning, since a cyclic shift of a
    sign-extended INT32 is not the INT32 shift.
  - Outputs still convert at store (section 4).
  - A mixed-width call reaches the body. A single-T body there is a keep-list fix.

Both traits are added to `OpTraits.h` (bits 49 and 50) in the header round. There is no `OpTraitTable` entry.

### 3. The exact join (rulings 1a80a2de, de98926a)

A DATA input is staged only by a value-preserving conversion. The join widens until it is exact for every staged
operand. **Never stage into a lossy join**: a lossy join merges distinct values and moves argmax ties.

Exact conversions: a source converts exactly into the listed targets and nothing else.

| Source | Exact targets |
|---|---|
| BOOL | every numeric type |
| UINT8 | INT16, UINT16, INT32, UINT32, INT64, UINT64, HALF, BFLOAT16, FLOAT32, DOUBLE |
| INT8 | INT16, INT32, INT64, HALF, BFLOAT16, FLOAT32, DOUBLE |
| UINT16 | INT32, UINT32, INT64, UINT64, FLOAT32, DOUBLE |
| INT16 | INT32, INT64, FLOAT32, DOUBLE |
| UINT32 | INT64, UINT64, DOUBLE |
| INT32 | INT64, DOUBLE |
| UINT64 | none wider |
| INT64 | none wider |
| FLOAT8 (e4m3), FLOAT8_E5M2 | HALF, BFLOAT16, FLOAT32, DOUBLE |
| HALF | FLOAT32, DOUBLE |
| BFLOAT16 | FLOAT32, DOUBLE |
| FLOAT32 | DOUBLE |

The join of a call is computed as follows.
- `D` = the dtypes of the call's non-null DATA inputs.
- Output 0's own type joins `D` when it is the same kind as `D`'s join (floating with floating, integer with integer;
  BOOL never joins). The op must not be `OP_TRAIT_STAGED_FLOAT_OUTPUT`, which keeps its modelled Z(T(acc)).
  This is the widen-only rule ADR-0131 holds today: a HALF dL/dx beside a FLOAT32 dL/dz computes in FLOAT32.
- The join `J` is the narrowest type that every member converts into exactly (equal types count). Ties break
  toward a floating `J` when any member is floating.
  - INT32 + FLOAT32 joins to DOUBLE, never FLOAT32.
  - INT16 + HALF joins to FLOAT32.
  - HALF + BFLOAT16 joins to FLOAT32.
  - INT8 + UINT8 joins to INT16.
- **When no exact common type exists** (an INT64 or UINT64 beside a floating member, or UINT64 beside a signed
  integer), what happens to the members that block exactness depends on the op (ruling 1f4217a2).
  - **(a) Comparing, ordering, selecting and exact-bit ops never convert them.** These are ops carrying
    `OP_TRAIT_COMPARISON`, `OP_TRAIT_LOGICAL`, `OP_TRAIT_BITWISE_EXACT` or `OP_TRAIT_STRUCTURAL_MOVE`, and the
    within-operand comparing ops: argmax/argmin, sort, top_k, unique, `reduce_max_bp` / `reduce_min_bp` x and
    the max-pooling bp argmax, and the cross-operand selecting ops mergemaxindex and mergemax_bp, whose result is
    the winning input, not its value (ruling 03d8e2b7; their bodies compare exactly, helpers/merge_exact_order.h).
    A lossy conversion there merges distinct values and moves ties. The members keep
    their own type, `J` is the exact join of the rest, and a single-T body there is a keep-list body fix.
  - **(b) Combining arithmetic ops convert them, and only them, to a DOUBLE carrier.** These are ops carrying
    `OP_TRAIT_BINARY_ELEMENTWISE`, `OP_TRAIT_TERNARY_ELEMENTWISE`, `OP_TRAIT_VARIADIC_ELEMENTWISE` or
    `OP_TRAIT_MATMUL`, and none of the four traits in (a).
    - Their arithmetic is `z = R(x) (op) R(y)`. Converting a 64-bit integer operand is that arithmetic's own
      step, not a staging artifact, and a mixed X/Y/Z kernel would round it the same way.
    - The carrier is DOUBLE: the widest floating type, and the nearest to exact for a 64-bit integer. It is never
      the narrower result type. The live ADR-0166 join gives `R(INT64, FLOAT32) = FLOAT32` and
      `R(INT64, HALF) = HALF` (DataTypeJoin.h:222-224, the kind-wins rule), so R itself is not used as the carrier.
    - The other members then take the exact join with DOUBLE, which is DOUBLE.
    - The output keeps its type (the shape function's R, or the caller's) and converts at store once (section 4).
      This unit changes no output dtype.
    - Every firing records an `INEXACT_JOIN` coverage-ledger fact and a DSP_DIAG `VERIFY` event naming the op,
      the input position and its type. The rounding of 64-bit integers to DOUBLE stays visible in the audit trail.
  - No other op converts them. An op that is in neither class keeps them in their own type (keep-list).
- A DATA input is staged to `J` only when its own type differs from `J` **and** the descriptor admits `J` at that
  input (`checkInputMatch(i, J)`). An input that declares it cannot take `J`, such as a BOOL-only condition or an
  integer-only operand, keeps its type. This is the descriptor's own contract, not an exception list.
- STRUCTURAL_MOVE ops form no join. BITWISE_EXACT ops stage nothing.

The join governs compute only. Output types stay the shape function's (op-allocated) or the caller's (provided),
so this unit changes no `calculateOutputDataTypes` contract. A mixed INT32 + FLOAT32 add computes in DOUBLE and
rounds once into its FLOAT32 output, which is more accurate than the FLOAT32 compute it replaces.

### 4. Outputs adapt; one refusal

For output `o`, the compute carrier is `C_o = pickOutputDataType(descriptor, o, J)`: the type the op would allocate
for the staged call. A STRUCTURAL_MOVE output's carrier is its own type.
- **Op-allocated outputs** (`prepareOutputs`, getZ's promoted in-place output) already carry the shape function's
  type. When that differs from `C_o` (the DOUBLE compute above), the output stages and rounds once at store.
- **Caller-provided outputs** (fastpath or VariableSpace, including same-mode ops) never fail the admission check
  for their dtype. When the type differs from `C_o`, the op computes into a `C_o` carrier and converts at store
  once into the caller's buffer (the `ValueInputStage` commit form). For a same-mode op `C_o` is `J`: the
  coordinator's lean in 864f4a8d.
  - A store that cannot hold `C_o` exactly (a caller INT output of a floating op) is the caller's type choice.
    It is recorded as a `NARROWING_STORE` coverage-ledger fact and a DSP_DIAG `VERIFY` event. Java's
    `calculateOutputDataTypes` for that op is then brought into agreement; the ledger enumerates the ops.
    Native never refuses it.
- **The one refusal** is string↔numeric: an output whose type is UTF8/UTF16/UTF32 while `C_o` is numeric or BOOL,
  or the reverse. The message is "Op: [name] output [o] is UTF8 but the op computes FLOAT32: string and numeric
  types do not convert". This is the user's single ruled non-conversion class (cast.cpp:127). It matches b10b9bb4's
  STRING_READ_AS_NUMBER on the input side.

The legalized-FP8 output rule (`LegalizedOutputAdmission.h`) is unchanged and is consulted first. An FP8 output
of a legalized call is admitted by its mode.

### 5. Staging contract

`CallAdmissionStage` replaces `ValueInputDtypeGuard` in `DeclarableOp::execute`. It wraps helper dispatch and the
native body alike, so platform helpers see the staged call.

- **Same-type calls cost nothing.** When `sameTypeCall` holds, the stage allocates nothing, touches no array and
  does not mutate the Context.
- **No allocation in a frozen replay.** Staging buffers are owned by the Context: a raw-pointer
  `AdmissionStaging` store, deleted in `~Context`. Buffers are keyed by (input or output, position, dtype, shape).
  - The first execution of a slot allocates: eager, SLOT_BY_SLOT warmup, or a control-flow slot first executing
    after freeze.
  - Later executions reuse the buffers and refresh them with `assign` on `block->launchContext()`, which a CUDA
    graph captures as device work.
  - A miss inside a capture region (`DebugHelper::inCaptureRegion()`, predicate R) throws, naming the op, the
    node and the position. The plan marks the segment failed; there is no fallback. A mixed-type plan has
    therefore staged at build or warmup, before it captures.
  - A standalone Context (Java eager) is per call and allocates per call, as today.
- **No sync APIs.** Staging uses `assign` on the op's own launch context (the DSP stream for a plan slot), whose
  own prepare/register calls are the only coherence. There is no `syncToHost`, `syncToDevice`, stream
  synchronisation or `tick*`.
- **In-place and aliasing.**
  - Identical inputs share one staged copy, so the body sees the alias it was given.
  - An input that is also an output (explicit in-place) stages once and serves as both. In an in-place call
    (`fastpath_out` empty), input 0's staged copy is the output and commits back into the caller's input 0.
  - Every input the op's write contract names (`opWrittenInputs`, asked before any swap) commits back once after
    an OK status. This also fixes today's input-0-only commit for in-place written inputs.
  - Every original pointer is restored on scope exit, on success and failure alike, so pooled and replayed
    Contexts see what they held.
- **Lent source classes.** A plan lends each input's source class (`Context::setInputSourceTypes`). For every
  swapped input, the stage lends a stage-owned copy of that array with the swapped position set to
  `SOURCE_OP_OUTPUT`, and restores the plan's array on exit. `fused_elementwise_chain`'s `lentSources` and Vulkan's
  cached-artifact keying then never key on a staged copy as a constant.
- **Composition with FP8.** `Fp8LegalizationGuard` runs first and owns every FP8 operand and output (single-rounding
  invariant). Its join is `admitCall`'s join over the non-FP8 DATA inputs, and the stage sees only its carriers.

### 6. FP8 default (B)

The default is applied by the descriptor itself, at registration, so every reader sees it:
`declaresFp8Legalization`, `fp8LegalizationFor`, the possible modes, the KernelSpec `op.fp8Legalization` oracle and
`fp8CarriedTuple`.

`declareClassFp8Legalization` (DeclarableOp.cpp:332-341) generalises from broadcastable ops to every op that
declares no legalization, names no FP8 type (`namesFp8Type`) and is not VIEW_PRODUCING, CAST or RETAINED_OUTPUT.
- `SD_COMMON_TYPES` carries no FP8, so `namesFp8Type` is the "has an FP8 path" fact. The only other FP8
  selectors are cast/convert, `modelopt_linear` and `fp8_storage_views`.
- An `OP_TRAIT_STRUCTURAL_MOVE` op takes the per-call policy {STORAGE_COPY when every DATA input and every output
  share one dtype, else WIDEN_COMPUTE}. This is stack.cpp's rule, made role-aware: INDEX, SHAPE, CONTROL and
  PACKED inputs do not count.
- Every other op takes WIDEN_COMPUTE.
- A per-op `setFp8Legalization` / `setFp8LegalizationFn` overrides the default (ACCUMULATOR ops, pad,
  scatter_update, im2col, col2im). Per-op declarations equal to the default retire.
- Ordering (1a80a2de): the movement policy is multi-mode, so it lands only with or after b10b9bb4's per-tuple
  carried derivation. Without that derivation every movement cell would drop from the carried set.

### 7. Paths that bypass `DeclarableOp::execute`

Each path calls the one implementation:
- **DSP slot execution** (`NativeDynamicShapePlan.cpp:2597`, `_slotexec_cuda.cu:154-157`, `cpu/…_cuda_stubs.cpp:780/875`,
  `vulkan/NativeDynamicShapePlan.cpp:1536`): these call `op->execute` with `shapeFunctionOverride`. Admission
  ran once per dtype tuple in `admitSlotInputs`, and the stage runs inside `execute`.
- **Java eager with override** (`EagerCallAdmission.h`): `validateDataTypes`, then `execute`.
- **`BooleanOp::execute`** (BooleanOp.cpp:99-114): runs no `validateDataTypes` and no stage today. It gains both,
  around its `validateAndExecute`.
- **`DeclarableListOp::execute`** (DeclarableListOp.cpp:109-128): gains the input admission the CONTROL unit
  ruled in (c220a1a5). List ops' NDArray inputs are not staged, since their bodies move NDArrayList elements.
- **Vulkan host-loop bypass** (`VulkanEagerExecutor.cpp:427`, `OP_TRAIT_NATIVE_HOST_LOOP`): runs
  `validateAndExecute` directly. It wraps the call in the same `CallAdmissionStage`.
- **Compiled lanes** (Triton, Vulkan catalog, oneDNN Graph, OpenVINO, ...) execute no op body. They read `admitCall`
  through the KernelSpec oracles in section 1, and delegation converts only DATA operands
  (ADR-0184 / ADR-0201, 3062e2e2).
- **Reference harnesses** (`ReferenceLaneHarness.cpp`, `KernelPrimitiveConformance.cpp`, `KernelPrimitiveLaneProbe.cpp`)
  call `op->execute`, so they see the native rule.
- **Java's legacy eager ops** (`exec(TransformOp)` and its siblings in `NativeOpExecutioner`, `CudaExecutioner` and
  `VulkanExecutioner`; `TpuExecutioner` inherits `NativeOpExecutioner`; for example `Transforms.abs`). They called the
  legacy JNI `exec*` family (`legacy/{cpu,cuda}/NativeOps_execution.*`: `execTransformSame` / `Float` / `Strict` /
  `Bool` / `Any`, `execPairwiseTransform[Bool]`, `execScalar[Bool][Tad]`, `execBroadcast[Bool]`, `execReduce*`,
  `execIndexReduce*`, `execSummaryStats*`, `execReduce3*`, `execRandom*`), which forwards to `NativeOpExecutioner`
  without a descriptor, admission, FP8 legalization or staging.
  - Evidence: N1(e) (`native/conv2d/FLOAT8`). conv2d itself ran under `FP8_LEGALIZATION WIDEN_COMPUTE` and
    succeeded. The comparator's `Transforms.abs` on the FP8 operand then threw at `NativeOpExecutioner_transform.cpp:174`
    (a single-T selector with no FP8), outside every guard.
  - Java routes every such call through one context JNI, `execLegacyOp(extraPointers, legacyOpType, opNum, context,
    rng)` (`LegacyOpExecution`). `legacyOpType` is the `LegacyOpTypeCodes.h` family code (`DynamicShapeSlot.LEGACY_*`),
    the code the DSP legacy slot already uses. Native resolves (family, opNum) to the family's `Legacy*Op` wrapper
    (`graph::newLegacySlotOp`), held once per thread per (family, opNum) and never created per call, and runs it
    through `DeclarableOp::execute`, the body `execCustomOp2` shares on each backend.
  - The context carries the legacy-slot layout the `Legacy*Op` bodies read:
    - inputs: {x}, {x, y}, or {x, scalar};
    - iArgs: the axes (summary stats: [biasCorrected, axes...]);
    - bArgs: {keepDims} for reductions, {false, allPairs} for reduce3;
    - tArgs: `op.extraArgs()` as exact doubles, at least eight and zero-padded. The JNI never reconstructs tArgs from
      a typed extraParams buffer, so no backend decodes extra-parameter dtypes.
    - Scalars along dimensions travel as an x-rank view with unit extents on the TAD axes.
    - A random op binds the caller's generator, which advances in place, and native applies the op's
      random-generation wiring (which operands it reads, how many extra arguments).
  - Coherence stays with each executioner. CPU and CUDA follow `exec(CustomOp, context)`: CUDA refreshes the Java
    pointers and native owns the write registration. Vulkan prepares the operands and marks the output
    device-written, as its custom-op path does.
  - The op-coverage ledger records each call once, in `DeclarableOp::execute`; the Java `OpCoverageLedgerBridge`
    records at these sites are removed. Java's operand pre-conversion (`ScalarKernelOperands.of`) is removed too: the
    wrapper types the operands, so an FP8 operand reaches admission.
  - The family and opNum then have a descriptor, so the FP8 default (section 6), the exact join, the staging and
    the single refusal (sections 3-5) apply through the one implementation. The KernelSpec oracle keys a legacy row
    by the same (family, opNum) descriptor.
  - Cost: a call builds one context. `LegacyOpExecutionRoutingTest#eagerLegacyLoopMicrobenchmark` measures the
    eager loop before and after on CPU and CUDA.
  - Interim, until the one implementation covers them:
    - `TRANSFORM_STRICT` keeps Java's `castTo(z)` of x on CPU and CUDA, until `admitCall` stages strict inputs.
    - A `TRANSFORM_BOOL` op given a y keeps each backend's earlier meaning: a transform of x on CPU, pairwise bool on
      CUDA and Vulkan. This is pending an audit of which ops pass y.
  - Witnesses: `LegacyOpExecutionRoutingTest` (FP8 transforms, reduce3 all pairs / broadcast / pairwise, variance
    layout, index reduce axes, seeded random), `ScalarOpDtypeContractTest` (scalars along dimensions, operand
    typing), and the sweep row `^native/conv2d/FLOAT8$`.

### 8. One source per dtype fact

Each dtype fact of a KernelSpec row has one owner (rulings 034c71ad, b19026b6, 98afaacf).
- **Admission is the descriptor.** `effectiveKernelSpecDtypes` returns `nativeDtypeMask` for a CANONICAL row, the
  op's own `DECLARE_TYPES` probed through its descriptor. The hand-mask fallback for a row whose op did not resolve
  is gone (NativeTypePolicy.cpp). The NATIVE_DTYPE_SOURCE census (proc-639) found it unreached: 1,130 rows, none
  with hash 0, an unregistered op or an empty native mask. An op excluded from a selective build admits nothing.
  LEGACY rows keep the union with their family mask, and NATIVE_FUSED rows their hand mask: neither has a
  descriptor.
- **Signatures are body claims.** A signature states storage a body is proven (or declared) to compute in. For a
  row with signatures, `KernelSpec::validate` already requires `.dtypes()` to equal the body-described union, so the
  mask is derived, not authored.
- **A signature-less row keeps `.dtypes()` as its sweep and sample set.** It is not admission: it chooses which
  dtypes the sweeps and sample calls visit. It is not zeroed (Q1, b19026b6), since `validate` refuses an empty mask.
- **FP8 is carried, not signed.** An op that names no FP8 type (`namesFp8Type`) reaches FP8 only through its
  legalization (section 6, `fp8CarriedTuple`). A signature naming `KDT_F8` / `KDT_F8_E5M2` is legitimate only for
  an op whose own type lists name FP8 (assign, cast_and_scale).

`crossCheckKernelSpecCatalogRegistration` enforces this with three typed issues, all counted by
KernelSpecCatalogConsistencyTest (`issueCount == 0`):
- `CANONICAL_NO_NATIVE_DESCRIPTOR`: a CANONICAL row with descriptor hash 0.
- `NATIVE_REFUSES_EVERY_SAMPLE`: a registered row whose native mask is empty.
- `FP8_SIGNATURE_WITHOUT_NATIVE_FP8`: a signature naming FP8 at an op whose `DECLARE_TYPES` names none.

The row-vs-native comparison (`DTYPE_NOT_DECLARED`) stays retired, because nothing is left to drift.

### 9. Ladder precision envelope (rulings b6cd3ee7, af3fc72d)

NativeDeclarableDtypeSweepTest's ladder runs each cell one dtype wider, rounds the wide result down and compares it
with native's narrow run. A bit-exact rule there demands correct rounding of the whole program in T, which no kernel
promises: the proc-640 baseline's 402 `LADDER_MISMATCH` cells were 1-3 ULP rounding-path differences (cube, adam_updater,
hardsigmoid's cancellation), not defects. The ladder therefore judges a floating mismatch by the row's own precision
envelope in T, on the `LADDER_REFERENCE` side only; lane contracts are unchanged.
- **One native entry.** `evaluateOpPrecisionEnvelopeOnReferenceLane` (NativeOpsDsp.h, implemented once in
  NativeOps_dsp_shared.cpp for cpu, cuda and vulkan; ReferenceLaneHarness.h `precisionEnvelopeOfEagerCall`) returns,
  per element of one output of one call, a centre and a radius holding both the exact real value of the row's program
  and native's reading of it in the call's types.
  - A RowGraph row: the composite error envelope's walk (ADR-0141) with the EXACT evaluator, opened to every RowGraph
    row for this entry (ruling (i)). Its centre is native's walk, and it rounds once on each side of every node, so
    it holds every faithful evaluation's distance from that walk, the exact one included. The entry reports this
    centre kind (`centreIsNativeWalk = 1`).
  - A row whose program is a MAP over its expression body: the body walked per element in DOUBLE. Each correctly
    rounded node rounds once in the MAP's compute type, a transcendental is within `kTranscendentalUlpWide` ULP of it,
    `STORAGE_ROUND` and narrowing `CONVERT` round into their type, and the store rounds into the output storage. A
    converted operand carries its exact conversion distance; a scalar in a narrow storage carries one rounding. Every
    rule bounds the distance between any two readings of its node, given its operands' radii do. A product's cross
    term is `2 e_a e_b`; a quotient and a square root take the operand interval's end nearest zero; a power takes its
    interval's span. The radius therefore bounds `|native - exact|` directly (`centreIsNativeWalk = 0`).
  - Everything else declines by name. A row with neither a body nor a RowGraph declines with "no program to
    propagate" and stays red: it is the per-op work list, never a tolerance (ruling (iii)).
- **The verdict.** The entry runs on the narrow call and on the wide one. The program is shown to be native's by each
  run lying within its own envelope (`|native - centre| <= R`), never by a bit-for-bit equality with a centre the
  envelope evaluated in DOUBLE. The exact value lies within `R_T` of native's narrow reading and within `R_wide`
  of its wide one (ruling 9a13c901). The cell therefore passes when
  `|native_T - round_T(wide)| <= R_T + R_wide + 0.5 ulp_T(round_T(wide))`.
  A RowGraph envelope's centre is native's walk, so its side adds `|native - c|`. That term is 0 whenever native's
  bits are its walk's, and it covers a fused kernel that is not bit-faithful to its RowGraph.
  ADR-0141 case-(3) elements (a radius's sign bit: a sum whose finite terms overflow, or a store whose reach meets T's
  overflow) admit a non-finite reading; every other non-finite pair agrees in value class, and an output whose every
  element is case (3) fails as carrying no evidence.
- **A decline loosens nothing.** A declined call keeps the ladder's existing comparison, the decline named in its
  failure text. Integral cells keep their `IntegerOverflow` contract (Proposal C); linear-algebra rows keep their
  `LinalgErrorBound` (Proposal E); contraction rows keep their contraction bounds.

## Scope split

Kept, as body-specific drafts (genuine body semantics that central staging cannot express):
- legacy_shuffle: per-output own type, two passes.
- kv_scatter_dynamic: in-place written cache.
- matrix_inverse: a third compute type.
- segment_sum BOOL: an accumulator type.
- where_np and WhereNumpy 0cee652822: a D_ARG output type.
- sequence_mask: a string refusal.
- broadcast_dynamic_shape: shape-value inputs.
- cumprod_bp's internal broadcast: gradOut broadcast into the compute dup inside the body; it is not an operand the
  stage sees.

N1(e) (conv2d FLOAT8) stays a diagnostic.

Dropped as subsumed: the pow_bp, layer_norm_bp, axpy, apply_sgd, batchnorm, dropout_bp, fused_layer_norm_bp and
fused_elementwise_chain staging and value-input declarations (from 1c5122285b and d92fcbb5fa), N3a's shape-function
edits (1126732474) and the N2 forward `setValueInputs` lists (f59be9aa03).

"Independent-typed DATA" (fused_layer_norm_bp gain and bias) is not a role. Every DATA input stages a compute copy
to the join, and every output, the gain and bias gradients included, converts at store once into its own type.

## Consequences

- Mixed-dtype calls of every op are admitted and computed exactly. Only string↔numeric is refused.
- Mixed calls pay one staging copy per mismatched operand, reused across executions of a plan. Same-type calls
  pay nothing.
- Mixed integer-and-float calls compute in DOUBLE where FLOAT32 would round the integer: more accurate, and slower
  on devices with weak FP64. This is the cost of the exactness ruling.
- The keep-list is the complete set of per-op dtype edits. A new op gets admission by declaring its non-DATA
  inputs' roles and, if it is a pure move or a bit op, its class trait.

## Witnesses

- NativeDeclarableDtypeSweepTest after the build: the "failed check for output" family and the single-T
  "Expected [X]; Actual [X, Y]" family go to 0 with no per-op edits outside the keep-list. Rows whose operands have
  no exact common type are listed as keep-list items, not counted as passes.
- `reduce_max_bp` with INT32 x beside a FLOAT32 gradient: the argmax tie is unchanged (x staged to DOUBLE).
  With INT64 x, x is not converted.
- `quantized_matmul` / `ggml_qmatmul` with an integer payload beside FLOAT32 activations: the payload is not
  converted.
- `fused_elementwise_chain` with a staged CONSTANT operand: the lent class seen by the helper is `SOURCE_OP_OUTPUT`,
  and the plan's array is restored.
- A DSP plan whose slot has mixed DATA dtypes: DSP_DIAG `MEMORY` shows staging allocations only before freeze, and
  CUDA_GRAPHS replay is bit-identical across 20 replays.
- A same-type call records no staging allocation.
- String↔numeric outputs and inputs are refused with the typed messages; every numeric/BOOL/FP8 pairing is admitted.
- Section 9: LadderPrecisionEnvelopeComparatorTest. A narrow reading injected at R + 2 ULP from the wide-rounded
  reference fails, even with its centre moved so the r1 centre-distance term would have accepted it. A reading at the
  bound passes; a run outside its own envelope fails as "not native's" program; a case-(3)
  element admits an infinity and an all-case-(3) output fails. The sweep's FLOAT/HALF/BFLOAT16 `LADDER_MISMATCH` cells
  either pass inside the envelope or fail naming the envelope's decline.
