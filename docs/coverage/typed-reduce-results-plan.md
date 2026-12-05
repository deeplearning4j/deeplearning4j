# Typed reduction pass results and state plan

**Status: design proposal only.** No implementation, syntax check, build, test, or backend qualification is claimed. This document was prepared while native/header work is frozen. The proposed contract change must not be implemented until the shared typed-stage and rounding proof obligations below are met.

## Problem and verified source boundaries

A reduction pass has three distinct type roles that the current descriptions do not model independently:

1. **Map/expression computation type**: the type/promotion policy under which the authored map and finalize expressions execute, including explicit storage-round boundaries.
2. **Fold accumulator type**: the type used for identity, per-element accumulation, partial scratch, merge, and fold finalization.
3. **Materialized pass-result type**: the type written when a pass result is persisted and subsequently consumed by another pass or output epilogue.

The existing `ReducePass` in `libnd4j/include/graph/kernelspec/ReduceContract.h` has `map`, `finalize`, `extras`, and `mapMaterialized`, but no per-pass accumulator or result dtype. `ReduceContract` exposes row-level `outputType` and `accumulatorType`; those are not enough to describe heterogeneous pass chains or typed pass boundaries. The loss contract currently sets `accumulatorType = outputType` in `libnd4j/include/graph/kernelspec/impl/LossReductionContract.cpp` (Core, near the `pickFloatingType` assignment).

The native SUM precedent establishes a wider fold and a narrower persisted value, not a wider loss output: `AggregateType<float16>` and `AggregateType<bfloat16>` are FLOAT32 (`libnd4j/include/ops/op_types.h`); `Sum` uses that InterType (`ops.h`, `op_macros_reduce.h`); CPU and CUDA reduction implementations accumulate using InterType and post-process to the input/output storage type (`loops/cpu/reduce/reduce_same.hpp`, `loops/cuda/reduce/reduce_same.cu`). The loss helpers call `reduceNumber(reduce::Sum, output)` and require same-type input/output (`ops/declarable/helpers/LossReduceFold.h`, CPU and CUDA implementations). Native therefore widens the fold and stores the fold result back in the loss dtype before a later native op consumes it.

The materialization boundary is semantically important. `absoluteDifference.cpp` materializes its elementwise loss and weighted array before reduction and uses a `LongType` nonzero-weight count. Its reduction result is then consumed by formulas for NONE/SUM/MEAN/WEIGHTED_SUM and by gradients. Existing shared loss graphs already encode some native pointwise rounding fences with `storageRound` (for example, `absoluteDifferenceLossProgram` and weighted pass maps in `LossReductionContract.cpp`). Widening a lane-wide compute type must not remove, relocate, or silently replace those fences. Conversely, rounding every pass or every pass input to storage would also be wrong: only the native materialization points should round.

The row-level `accumulatorType` currently reaches both lane binding and pass folding (see `RowDispatchSelect.cpp` and `RowDispatchStages.cpp`). The shared staged reduction path is in `KernelTemplates.h` (`runStreamedPasses`, `foldStep`, `finalizePass`, `appendFoldStages`). GRID partial sizing is defined by accumulator storage, and the shared state is a tuple of `FoldState<Value>` members (`ADR-0146`, `ReduceContract.h`). A pass-result type must consequently affect both produced values and any persisted cross-stage representation; changing just the final loss output dtype is not a complete fix.

## Proposed generic contract (names provisional; not implemented)

Extend the shared reduction program contract—not operation-name logic or a vendor catalog—with a per-pass typed description equivalent to:

```cpp
struct ReducePassTypes {
  DataType mapComputeType;   // expression policy for this pass's authored graphs
  DataType accumulatorType;  // identity, local partials, scratch, merge, fold finish
  DataType resultType;       // materialized value passed to later stages/outputs
};
```

Attach this descriptor to `ReducePass` (or its shared program-owned equivalent). The actual API must define whether finalize has an independent compute policy; if it does not, prove from the graph and lane node policy that `mapComputeType` plus explicit graph conversions fully determines it. Do not infer the type from operation name, tensor rank, or a particular backend.

Required execution semantics:

- The map runs under the row-authored expression and node policies. It feeds an accumulator of `accumulatorType`; native-required `storageRound` nodes remain explicit and effective.
- All partials and merges for this pass use `accumulatorType`, including GRID scratch bytes and staged merge inputs.
- `finalize` receives the accumulator and its documented typed dependencies. Its result is explicitly materialized as `resultType` at the same semantic boundary as the corresponding native op. Later pass maps, finalizers, and output epilogues bind that materialized typed value; they may not reinterpret a FLOAT32 accumulator partial as a HALF result.
- Cross-pass storage and cache keys include the types and materialization boundary that change generated code or persistent buffers. A type cast is not a substitute for identifying the native rounding point.
- `extras` and coupled states are not silently declared solved by a per-pass descriptor. Existing single-type tuple contracts must either prove all member types equal or reject the typed combination before admission.

The first design consumer is the loss-reduction pass chain: floating SUM uses the existing `floatAccumulatorOf(..., FloatAccumulatorPolicy::WIDEN_HALF_BF16)` policy while its completed pass result is materialized to the native loss storage type. Exact nonzero-weight count is a separate integer reduction: its accumulator and result must remain `INT64`/`LongType`, independent of score storage and map arithmetic. Any conversion of that count for later arithmetic must follow the native operation's actual typed semantics; it must not convert the count fold to FLOAT32 or DOUBLE, whose integer precision is insufficient for the required exact range.

This proposal does **not** assert that existing ExprGraph scalar nodes have sufficient type annotations for every map/finalize node, or that every lane can already persist a value in a type distinct from the fold accumulator. Those are explicit design and implementation gates.

## Explicitly out of scope: heterogeneous state slots and typed index reductions

A per-pass accumulator/result descriptor does not close the separate heterogeneous-state problem. In particular, a score reduction coupled to an ordinal must preserve floating score state and exact `INT64` position state in the same reduction tuple. Current GRID scratch sizing and tuple conventions are accumulator-storage based (ADR-0146); `ReduceExtra`/`FoldState<Value>` do not yet provide a proven per-slot dtype/size/offset contract. Do not cast an ordinal through a score type, even temporarily.

This is also the open issue in task #1059: `FIRST_INDEX`/`LAST_INDEX`'s predicate/input dtype must stay independent of the signed-64 ordinal, accumulator, and result. The installed `REDUCE_POSITION` leaf-copy arity fix and its 24 CPU-MLIR dtype cells are not runtime qualification. Typed pass results may help represent a standalone typed result, but they do not establish correct score-plus-index tuple folding, predicate promotion, or CPU-MLIR admission. Keep #1059 and heterogeneous tuple work open until a generic per-state-slot contract specifies each slot's type, alignment, scratch stride, merge semantics, result conversion, and each backend's admission proof.

## Minimal file/API map for a future implementation

1. **Central schema and policy**
   - `libnd4j/include/graph/kernelspec/ReduceContract.h`: per-pass type descriptor; validation invariants; clarify how map, finalize, extras, and `FoldState` consume types.
   - `libnd4j/include/graph/kernelspec/impl/ReduceContract.cpp`: shared validation / policy resolution; reuse `floatAccumulatorOf` and `WIDEN_HALF_BF16` rather than adding a competing table.
   - `libnd4j/include/graph/kernelspec/LossReductionContract.h` and `impl/LossReductionContract.cpp`: authored loss pass declarations and exact result boundaries; preserve existing pointwise `storageRound` fences and native count representation.
   - `impl/RowDispatchSelect.cpp` and `impl/RowDispatchStages.cpp`: stop using one row accumulator dtype as an implicit stand-in for expression, fold, and pass-result types; bind the typed description consistently for admission and execution.
2. **Shared execution and persistence**
   - `libnd4j/include/graph/kernelspec/KernelTemplates.h`: typed map/fold/finalize, cross-pass handoff, GRID partial buffers, and explicit result materialization. All lanes must continue using the shared arithmetic; do not add per-backend loss formulas.
   - `libnd4j/include/graph/kernelspec/KernelExpr.h` and shared expression/node-policy code: only if review proves the existing graph/node type policy cannot express the required map/finalize computation or typed materialization. Do not add casts or a new storage-round primitive speculatively.
   - Backend lane translators and buffer owners (Triton, Vulkan, CPU-MLIR, NVRTC/PTX, and any other admitted `REDUCE` consumers): update generic typed pass support or reject unsupported typed combinations at admission. ADR-0146 records NVRTC/PTX as MAP-only for reductions, so this plan must not claim they consume streamed GRID losses merely because a shared descriptor exists.
3. **Tests and build integration**
   - `platform-tests`: generic typed-reduction/result-boundary tests; loss forward and gradient parity tests; typed index tests only after the separate slot contract is approved. Use the backend-specific `-Dbackend.artifactId` on every Maven test invocation.
   - No selective-rendering or generated binding edits are proposed by this design. If implementation changes a template/header API, enumerate and run the documented dependent-TU checks and the coordinated native builds; never edit generated code.

## ABI, cache, and compatibility review required before coding

- `ReducePass`, `ReduceProgram`, and the row contracts are shared C++ header data structures. Adding fields changes their in-memory layout and recompiles every including TU; the header fan-out is a cache/build cost, not justification to omit a required type.
- Inventory every caller constructing `ReducePass`, aggregate-initialization site, shared program probe, plan/census serializer, and generated-kernel cache fingerprint. New fields need explicit backward/default semantics at all constructors. Do not assume `KernelSpec` descriptor hashes alone include resolved per-invocation types.
- A compiled artifact cache key must distinguish map compute, accumulator, result/materialization type, and per-pass stage layout. Persistent scratch allocation/replay ownership must agree with the same type and byte stride. If any serialized plan or cache record stores these contracts, version/migration behavior must be specified before implementation; no existing serialization impact has yet been proven.
- ADR-0146's current GRID tuple ABI uses one accumulator storage-size basis and documented single-output limits. Typed pass-local buffers may be implementable without heterogeneous tuple storage, but that compatibility must be demonstrated for every staged producer/consumer. Do not broaden multi-output GRID support as an incidental part of this fix.

## Backend contract and validation matrix

The shared row and shared expansion remain the semantic authority (ADR-0141/0150). Backend token tables, capabilities, and buffer implementations supply generic typed primitives only; no backend-only loss formulas, op-name special cases, fabricated support, or fallback are acceptable.

For each CPU, CUDA/Triton, and Vulkan path that claims the typed staged reduction, validate:

| Case | Required assertion |
|---|---|
| FLOAT32/FLOAT64 SUM | Existing fold order, result bits, output dtype, and cache behavior unchanged. |
| HALF/BFLOAT16 SUM | FLOAT32 fold accumulation with exact native low-precision result materialization before a dependent pass/epilogue; output remains native storage dtype. |
| Loss forward + gradient | NONE, SUM, MEAN, WEIGHTED_SUM; scalar, same-shape, and broadcast weights; F16/BF16/F32/F64 plus mixed legal operands; verify each native `storageRound` point and all three gradient outputs. |
| Nonzero-weight count | Exact signed `INT64` accumulator/result across single- and multi-stage reductions, including a count above 2^24; prove integer-to-expression conversion at the consuming formula matches native. |
| Staged/GRID cases | Multiple passes, partial block merge, empty/identity behavior where supported, cache hit/replay, scratch byte sizing/alignment, and typed producer-to-consumer handoff. |
| Typed positions (separate gate) | FIRST/LAST with I64/U64 input and F16/BF16/F32/F64 predicate sources; exact I64 ordinal and tie semantics. Do not mark complete under this pass-only plan; requires heterogeneous state-slot design. |

Every claimed lane must build and pass real backend parity; a descriptor, catalog row, syntax check, or successful admission is not runtime proof. Keep unsupported lanes explicitly rejected until their generic typed reduction implementation is complete.

## ADR impact and decision required

- **ADR-0141 (One Meta Emitter):** compatible in principle if the KernelSpec row/shared REDUCE expansion remains the sole semantic author and each lane translates the same typed pass program. Clarify REDUCE's type contract from a single accumulator attribute to expression-compute, accumulator, and materialized-result roles. No op-identity dispatch or parallel per-backend formula.
- **ADR-0146 (Parallel multi-program GRID reduction):** required compatibility review. Its shared fold, typed partial-byte sizing, tuple width, dispatch phases, and current multi-output limits must be updated only if typed pass result buffers change that ABI. Slot-heterogeneous score/ordinal support remains a separate decision.
- **ADR-0150 (Shared primitives and contracts):** supports adding typed semantics to the shared contract; row data authors the behavior, lanes implement primitives. It does not permit backend-specific dtype formula tables.
- **ADR-0154 (Central element types):** reuse its central element and reduction identity/legality policy. Add or clarify a central typed-result/materialization rule if the existing policy does not express result conversion; do not duplicate HALF/BF16 accumulator policy.
- **ADR-0159 (Delegation inventory/unified builder):** its REDUCE/1 region currently lists monoid, expansion, and accumulator attribute. Determine whether the typed pass/result contract changes delegation region projection or vendor admission before touching that ABI. No per-op mapping expansion or vendor support claim is part of this plan.

**Decision gate:** prepare a focused ADR update or new ADR before modifying shared headers. Include the precise pass/result/state ABI, scratch and cache versioning, cross-lane translation requirements, and the outstanding heterogeneous index state decision. Header fan-out makes that design review mandatory; it does not justify a narrower dtype contract or a loss-only workaround.

## Validation ownership and current status

Native/header work is currently held for the serialized parent build. This worker performed no source edits, builds, tests, syntax checks, or runtime qualification. The parent owns the eventual CUDA build followed by serialized CPU/Vulkan builds and the KernelSpec gates. Suggested validation includes loss forward/gradient parity and the existing typed-index selectors only after the slot-design work is resolved. Do not turn current CPU/CUDA/Vulkan census counts or declaration-level evidence into a numerical-support claim.