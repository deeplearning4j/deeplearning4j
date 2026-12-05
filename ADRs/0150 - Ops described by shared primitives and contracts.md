# ADR 0150: Ops described by shared primitives and contracts

## Status

Proposed (2026-10-23). Shared-row implementation in source; runtime qualification belongs to the serialized W1/W2 coordinator build and lane-parity gate.

Amended by ADR-0184 (2026-11-18, user ruling). "Lanes map, compose, supply, or reject" (`:23`) applies to lowering
lanes only. A delegation lane only translates the ops on its vendor list. This ADR's rule of no op identity in rows
stands. ADR-0184 makes it the migration target for the op-shaped `RowProgramKind` / `NormRegionKind` values.

Extends ADR-0141 (One Meta Emitter), ADR-0144 (data-dependent extents), and ADR-0145 (runtime operand guards).

Rejects `StructuralOpKind` and its identity/arity-based resolution tiers. A second enum of operation identities is a second operation table, even when its comparisons use descriptor hashes instead of strings.

Keeps ADR-0139's buffer ownership and execution lifecycle, ADR-0141's admission-equals-build rule, native dtype/rounding/index contracts, and each lane's primitive legality table.

## Context

Several KernelSpec rows used the same category/expansion tuple despite different argument conventions. Consumers reconstructed missing information from operation names, identity hashes, input counts, or integer-argument counts. Reshape-family identities were split even though the plan already supplies their resolved output shape. Other rows had no expansion despite having a well-defined shared contract.

This duplicates semantic authority: adding an operation requires teaching every lane its identity, mathematical formula, and argument encoding. An apparently successful admission can then select a different recipe during build.

## Decision

### 1. Rows declare semantics; lanes implement primitives

Operation math is authored once in KernelSpec ExprGraphs, KernelExprMath compositions, and shared contract/template algorithms. A lane maps, composes, supplies, or rejects ExprOp primitives and lowers shared contract kinds. It does not compare operation names or hashes, introduce an operation-specific enum, or copy a polynomial/series recipe.

Vendor-op tables are keyed by primitive or contract kind, never operation identity. GPU lanes preserve GPU execution. CPU lanes use the appropriate performant primitives, fusion, and chip backend. Native storage, accumulation, exceptional-value, view, and feature contracts are not weakened to make a lane easier to implement.

### 2. Argument conventions are row data

- **Shape-only views:** reshape, squeeze, expand_dims, flatten, flatten_2d, reshape_no_copy and reshapeas use one RESHAPE contract over the same data. The target is the plan's resolved output shape; no family identity discriminator is added. Byte-copy/dtype-reinterpret operations declare their distinct storage semantics rather than masquerading as view identities.
- **Contractions:** `MatmulArgSpec` declares an optional bias input, counted tensor-contraction axes, or paired operand lists. The contract binds axes, transpose/reverse flags, input ordinals, and alpha/beta inputs. Bias math is a row-authored epilogue. Wiring counts validate the declared convention; they never choose an operation.
- **Slicing:** `LayoutSliceArgs` declares begin/size or masked begin/end/stride arguments. `LayoutContract` decodes both to the same normalized source index map.
- **Indirect addressing:** embedding lookup declares a GATHER index movement, zero-filled invalid indices, and the last-input ids/optional stacked-table convention. `bindIndexMovement` resolves its operands without identity checks.
- **Coordinate compaction:** the row explicitly declares coordinate compaction. Single-input where_np is not confused with embedding lookup. Three-input Where already owns an elementwise SELECT expression; where_np's different replacement/gather form is not falsely declared as SELECT.
- **Convolution:** spatial rank, primitive pack/scatter expansions (IM2COL/COL2IM), data/kernel argument conventions, transposed convolution, and causal temporal-history semantics are shared. Stateful depthwise causal convolution declares its history/length bindings and row-authored activation, composed from the shared reproducible exponential. It is not treated as ordinary conv1d.
- **Normalization:** supplied mean/variance with optional gain/offset is a row-authored NormProgram with no reduction passes. The contract decodes feature axes, broadcast shapes, flags and epsilon once.
- **Rotary position transforms:** one RotationContract declares data/gradient, position and cached cosine/sine bindings plus the shared angle/pair ExprGraphs. FLOAT32 node policy preserves the native arithmetic even for DOUBLE storage.
- **Composed LLM stages:** normalized gated projections reuse RMS_NORM_LINEAR's prologue/pass and the shared SwiGLU equation. Conditional bias/dropout/residual MAPs use `argumentBody`; they do not advertise an unconditional `hasBody` that could silently omit a requested random-mask stage.
- **Attention:** row bindings state Q/K/V and optional mask/bias/cache/position/window inputs. The shared contract interprets layout/cache policies, not operation names.
- **Constant generation:** FILL initialization policy, arithmetic-sequence/IOTA kind, dtype limits, and shape/size/rank metadata remain owned by ConstantGenerationContract and its sibling arithmetic-sequence contract.

### 3. One structural body resolver

```
describeMap(dispatch, row)                     // RowDispatchSelect.cpp, once for every lane
kernelspec::admitDispatch(lane, table, dispatch) // RowDispatchTemplates.h, each lane's legality walk
```

The `perElementOnly` caller switch is removed. The central row dispatch routes every non-REDUCTION body row, and the fused-chain dispatcher row (composed through `describeFusedElementwiseChain`), to `describeMap`, which checks row/body existence, output count, argument binding and effective arity and declines with a typed reason. Every compiled lane admits the resulting dispatch through `admitDispatch`; the lane's ExprOp and contract tables decide legality, and a missing primitive declines with that primitive's reason. A reduction triple is not mistaken for a per-output elementwise body.

2026-11-26: the per-lane templates this section first named (`metaLaneStructuralRow`, `metaLaneLowerableRow` in MetaOpTable.h) had no caller left once every lane admitted through `admitDispatch` and were deleted.

An argument-dependent pure MAP is exposed as a stable resolved row view only after its argument policy proves that branch applies. A requested stochastic stage requires the random-generation contract instead; it cannot be mistaken for the inference-only expression.

### 4. Admission equals build

Admission and emission consume the same row and decoded contract. Unsupported primitives or argument combinations are rejected before admission with a reason. After admission, a build failure throws its reason; it never silently routes to native execution, another lane, or a disabled-feature path.

## Consequences

- New operations normally add a row, not one recipe per backend.
- Equivalent shape views share one lowering; genuinely different argument ABIs remain explicit and inspectable.
- Shared schema changes require header-dependent syntax checks across CPU, CUDA and Vulkan and the coordinated native/binding rebuild.
- Source syntax and the single-source audit are necessary but do not establish runtime or numerical qualification.
- StructuralKind files are removed only after the final live consumer migrates; no compatibility operation enum is retained.

## Validation

Worker validation is syntax-only (`tools/agent-workflow/check_syntax.py` for every touched native file) plus `kernelspec_single_source_audit.py check`; the audit baseline is not updated by a worker.

The coordinator owns the single serialized CPU/CUDA/Vulkan build slot. After those builds, run the KernelSpec registration gate for nd4j-native, nd4j-cuda-12.9 and nd4j-vulkan, then run `KernelSpecLaneRowParityTest` from platform-tests with the matching `-Dbackend.artifactId`. Full DSP correctness and performance gates remain required for the corresponding lane changes; this ADR does not waive them.
