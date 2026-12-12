# SameDiff graph API and execution developer reference

Detail for [ADR 0048](../../ADRs/0048%20-%20SameDiff%20graph%20API%20and%20execution.md). Read the ADR first: it states the idea, the main decisions and how they are
implemented. These files hold what a developer needs when working inside the area: the rules and invariants,
the contracts, the named types and files, the per-case decisions, the implementation state and the open work.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0048 | Improved SameDiff Execution Framework | Accepted |
| ADR-0100 | SameDiff Graph Optimizer | Implemented |
| ADR-0008 | Nd4j eager shape computation | Accepted |
| ADR-0062 | Java-Side Shape Inference | Implemented |
| ADR-0126 | Random state in SameDiff execution | Accepted (2026-10-02). |
| ADR-0190 | Control-flow gradients | Proposed (2026-11-23). |
| ADR-0129 | Gradients exposed by the zero-gradient check | Accepted (2026-10-03). |
| ADR-0020 | Control flow | Discussion |
| ADR-0023 | UDFs | Implemented |
| ADR-0018 | SDValue | Discussion |
| ADR-0019 | Invoke | Discussion |
| ADR-0021 | Create View | Discussion |
| ADR-0022 | Dynamic Indexing | Discussion |

## Improved SameDiff Execution Framework (ADR-0048)

**Former status:** Accepted. Proposed by Adam Gibson (September 2025).

`initSubgraph` did not converge. The decision replaces it with a cached DAG and adds loop analysis.

### Analysis components (ADR-0048 Core Architecture 1-2)

`VariableEvolutionAnalysis` assigns each variable a `VariablePattern` (`CONVERGING`, `DIVERGING`,
`OSCILLATING`, `STABLE`, `CHAOTIC`). `LoopTerminationAnalyzer` names the variables that block termination.

### DAG execution and node types (ADR-0048 Core Architecture 3-4)

`InferenceSession` caches a `ForwardExecutionDAG` per required-output set in `DAGCache`. Node types are
`VARIABLE_INIT`, `PLACEHOLDER_SET`, `OPERATION_EXEC` and `CONTROL_FLOW`; each node checks readiness before it runs.

### Control flow (ADR-0048 Control Flow Handling)

- `Merge` resolves inputs from the current frame, then `Enter` ops across frames, then dependency aliases.
- `InferenceSession.detectWhileLoopRegions` nests a loop in the innermost other loop whose Merges reach one
  of its Merges. The walk passes through nested loops and stops at the loop's own NextIteration and Exit ops.
- A nested loop's ops stay out of the parent's lists. `ControlFlowExecutor.executeWhileLoop` runs it to
  completion at its first Merge; only outermost loops are dispatched.
- `InferenceSession.loopStructuredOrder` gives `DynamicShapePlanCompiler` one block per loop (ADR-0061).

### Consequences (ADR-0048 Consequences)

The source claims 10-100x speedup for repeated runs. Costs: history memory, first-run DAG construction and
complexity. Opt-in via `sd.enableExecutionAnalysis(AnalysisLevel.FULL)`.

## SameDiff Graph Optimizer (ADR-0100)

**Former status:** Implemented. Proposed by Adam Gibson (February 2026).

Redundant ops in imported ONNX and GGML graphs block DSP CUDA graph capture and Triton segments. The decision
is a multi-pass `GraphOptimizer` run before DSP compilation.

### Architecture and passes (ADR-0100 Architecture, Pass Categories)

`GraphOptimizer` runs an `OptimizerSet` in a fixed-point loop bounded by `nd4j.optimizer.maxIterations`
(default 3). Dead code elimination runs first. Passes run in listed order because fusion depends on
simplification. `nd4j.optimizer.enabled` and `nd4j.optimizer.skip` control it.

- Simplification: `UnusedFunctionOptimizations` (first and last), `ConstantFunctionOptimizations`,
  `BroadcastEliminationOptimizations`, `ReorderingOptimizations`, `AlgebraicOptimizations`,
  `PeepholeOptimizations`, `ArithmeticChainOptimizations`, `StrengthReductionOptimizations`,
  `IdentityFunctionOptimizations`, `ConcatSplitOptimizations`, `SelectWhereOptimizations`,
  `RedundancyEliminationOptimizations`, `ShapeFunctionOptimizations`, `CommonSubexpressionElimination`.
- Fusion: `AttentionFusionOptimizations` (must precede `HorizontalFusionOptimizations`),
  `HorizontalFusionOptimizations`, `MatMulChainOptimizations`, `ActivationFusionOptimizations`,
  `NormalizationFusionOptimizations`, `GatedDeltaNetFusionOptimizations`, `LinearFusionOptimizations`.
- Backend and quantization: `RematerializationOptimizations`, `QuantizationOptimizations`,
  `CuDNNFunctionOptimizations`.

### Weight dtype policy (ADR-0100 Configuration)

`nd4j.optimizer.weightDtype` (default `fp16`) takes `fp32`, `fp16`, `bf16`, `fp8`, `fp8_e5m2`, `int8` or
`int4`. The legacy `nd4j.optimizer.fp16` and `nd4j.optimizer.bf16` apply only when it is unset. `int8` and
`int4` need an importer such as GGUF; the optimizer rejects dense FP32 weights under them rather than
silently changing precision.

### Consequences (ADR-0100 Consequences)

Imported LLaMA casts fall from 668 to 108.

## Nd4j eager shape computation (ADR-0008)

**Former status:** Accepted. Proposed by Adam Gibson (11-19-2021), discussed with Paul Dubs.

Model import needs op shapes while variables are created. The decision implements only dynamic shape
computation for import.

### Shape computation rules (ADR-0008 Decision)

1. `outputVariables()` on `SDVariable` runs `Nd4j.getExecutioner().exec(..)` and sets the shapes on each field.
2. Control-flow ops (`if`, `enter`, `while`) get dummy calls; only their output count matters.
3. Each `SameDiff` instance has an eager mode boolean that import enables as needed.
4. Each `SameDiff` instance has its own `ArrayHolder`, used once without proper sessions.

Costs: import complexity, harder debugging and per-instance state.

**Rejected alternatives:** Full eager mode with session and training support; the source says import does not need it.

## Java-Side Shape Inference (ADR-0062)

**Former status:** Implemented. Proposed by Adam Gibson (January 2025).

Each `calculateOutputShape` call paid a JNI round trip, and reshape forced CUDA device syncs of 100-1000 μs.
The decision adds Java shape functions for common ops and a per-slot shape cache in `DynamicShapePlan`.

### Two-tier shape calculation (ADR-0062 Decision)

- Tier 1: each `DynamicShapeSlot` caches output shapes under `cachedShapeKey`. Value-dependent ops also key
  on INT/LONG values.
- Tier 2: `calculateOutputShapesFromJava` returns `null` for unknown ops, which fall through to C++.
- A Java-supplied shape sets `shapeFunctionOverride=true`, so C++ skips `calculateOutputShape()` and
  `prepareOutputs()`.

### Op classes and INT/LONG sync (ADR-0062)

- Value-dependent ops (`reshape`, `squeeze`, `expand_dims`, `gather`, `strided_slice`, `pad`) read INT/LONG
  values. Shape-only ops never sync.
- Sparse or partial ops (`scatter`, `pad`, `gather`, `unique`) need pre-zeroed buffers.
- INT/LONG inputs sync only on a value-dependent cache miss, and not when they are constants, variables or
  placeholders.

JNI round trips are removed for 80%+ of shape calculations, cutting overhead from about 10 ms to 0.5 ms per
frame. Java shape functions must match C++, or outputs are silently corrupted.

## Random state in SameDiff execution (ADR-0126)

**Former status:** Accepted (2026-10-02); amended 2026-10-03, 2026-10-14, 2026-10-25, 2026-10-29 and
2026-11-15. The 2026-10-14 amendment supersedes the 2026-10-02 amendment to ADR 0089, which kept random
slots out of CUDA graph capture.

Random SameDiff ops ignored `Nd4j.getRandom().setSeed`: contexts were clock-seeded, DSP replays repeated
the capture's draws, and unseeded dropout reused one fixed mask. A random op now draws from the thread's
`Nd4j.getRandom()` generator itself, bound to the op's context for each execution and advanced in place.
Random slots stay inside CUDA graph capture, and each random value is a Philox4x32-10 block.

### One generator per thread (ADR-0126)

- `Nd4j.exec(CustomOp)` binds its context through `DefaultOpExecutioner.bindRandomGenerator` and
  `releaseRandomGenerator`. The standard session binds every `OP_TRAIT_STATEFUL` op
  (`InferenceSession.execWithThreadRandom`). A generator with no native state is copied through the
  context and back.
- A DSP plan binds the framework generator through `setPlanRandomGenerator` and
  `NativeDynamicShapePlan::bindRandomGenerator`. Every slot context binds the plan-owned
  `planRandomState_`, which `publishRandomGenerator` moves back at the outermost `execute()` exit. A plan
  with random slots that runs unbound fails at its first random slot (`requireBoundRandomGenerator`).
- An op is random only for the arguments that consume state: `OP_TRAIT_STATEFUL` narrowed by
  `OpDescriptor::setRandomStateArgumentGate`, resolved per slot by
  `NativeSlot::resolveArgumentGatedRandomState`. `dot_product_attention_v2` draws only in training with
  dropout above 0.

### Native slot regions (ADR-0126)

- `NativeSlotRegion::execute(RandomGenerator*)` binds the generator at its own call time, never at
  island-compile time. On a throw or non-OK status it restores the pre-call snapshot.
- `nativeSlotRegionRejection(slot, callerBindsRandomGenerator)` declines every `OP_TRAIT_STATEFUL` slot
  unless the caller passes `true` and resolves `slot.runtimeRandomGenerator` at its own execution point.
- MLX and ACL dereference a stable `const NativeSlot*` at execution time. A captured generator pointer
  value would go stale after a reseed.
- OpenVINO passes the state as data. A stateful `NativeSlotRegionOp` takes the 16 bytes as a trailing
  `4 x i32` input and returns the advanced bytes, because the evaluating node is never the node the
  backend built.

### Capture and rejected calls (ADR-0126)

- The plan generator owns a device-resident (root, node) state (`graph/RandomGeneratorDeviceState.h`).
  A captured kernel advances it by the host's `rewindH` steps, so each replay draws fresh samples with
  no host wait.
- `isCapturable()` excludes slots declaring `OP_TRAIT_NATIVE_HOST_LOOP` (`requiresLiveHostExecution()`):
  `get_seed`, `set_seed` and `random_crop`.
- A random op validates arguments and output before its seed or draw touches the generator, and advances
  only once the draw is launched (CUDA) or written (CPU). A throwing call, or a zero-extent output, leaves
  the generator unchanged. The call itself is guarded, because `rewindH` permutes `_nodeState` even for
  zero steps.

### Seeds (ADR-0126)

- A nonzero seed fixes the generator states (`helpers::applySeedArgument`); seed 0 uses the context
  generator.
- The dropout family (`helpers/dropout.h`) draws `RandomGenerator(DROPOUT_ROOT_SEED, node)`. For seed 0
  the node is the context generator's node state, which then advances by the element count.
- NVRTC, PTX and Triton lanes read and advance the same lease through `gpu/GpuRuntimeStateBinding.h`. A
  nonzero seed is applied before every launch (`kernelspec::applyRandomSeedArgument`).
- `set_seed` replaces both states and marks the host value written (`randomStateHostWritten`).

### Philox generator and draw layouts (ADR-0126)

- The value at an index is a Philox4x32-10 block keyed by the root state, with counter (index, node
  state). The former index hash gave correlated draws (lag-1 correlation -0.0475) that biased
  Gamma(0.5) and Poisson(0.5).
- Element e of a legacy op is a function of draws at fixed indices, identical on CPU, CUDA and Vulkan.
  Elementwise ops draw index e. Gaussian and log-normal draw the pair (e, e + m), m = ceil(n / 2).
- `randomFamilyDrawStorage` draws HALF, BFLOAT16, FLOAT and DOUBLE in themselves and other storages in
  the compute type, converting on store. Every rounded step rounds into the draw storage.

### Shuffle permutation program (ADR-0126)

- `kernelspec/PermutationTemplates.h` holds the Fisher-Yates, merge and offset math once, as
  `Lane`-templated functions. `NativePermutationLane` walks them for native CPU and CUDA; the central
  program's `PermutationWalkLane` and `PermutationTensorLane` walk them for compiled lanes.
- A permutation advances the generator by `PermutationPlan::steps()` and is limited to fewer than
  `PermutationPlan::kRowLimit` (2^40) rows.
- ACL, NNAPI and oneDNN Graph decline a permutation of two or more rows with the carried-region reason.

**Implementation state:** Accepted; the source records these rules as in force. Syntax-only checks are not
runtime or performance evidence, and the compiled-lane programs require linked cross-backend validation.

**Rejected alternatives:**
- Copying the generator into and out of every op context on every execution (only generators with no
  native state still copy).
- Clock-seeded op contexts (`RandomGenerator(0, 0)`).
- Keeping random slots out of CUDA graph capture (superseded 2026-10-14).
- A shared `Lane::loop()` for the permutation iota and gather: it would serialize the CUDA range or repeat
  the work on every CPU worker thread, so those stay hand-written in `randomShuffle.cpp` and `.cu`.

## Control-flow gradients (ADR-0190)

**Former status:** Proposed (2026-11-23). Builds on ADR 0105/0106 (`Invoke` sub-functions) and ADR 0152
(TensorArray as list-valued DSP slots).

Enter, Merge, Switch, NextIteration and LoopCond differentiated to `zerosLike`, and Exit passed its gradient
through, so the gradient through any `whileLoop` or `ifCond` was zero. The decision differentiates a while loop as
one frame and gives Switch and Merge the gradient of the branch that ran. Graphs without control flow are unchanged.
Cost: one extra forward pass plus `T + 1` copies of each loop variable.

### 1. A while loop is differentiated as one frame (ADR-0190 decision 1)

- The frame is found from its Merge ops. A loop variable's Merge reads its Enter (argument 0) and NextIteration
  (argument 1). The Switch on the merged value gives the body input (true) and the Exit input (false). The predicate
  is that Switch's argument 1. Other Enters of the frame are invariants. Loop variables are found structurally, never
  by `isConstant`.
- The region is the forward closure of the Enter outputs, stopping at the Exits. A frame absorbs every frame that
  enters a value its region computes.
- The condition and body are lifted into sub-functions of the gradient graph. A body that reads an outer value
  without an Enter is rejected, because its gradient would be lost.
- A gradient-graph loop re-runs the forward iterations from `v0` and writes `v(0) .. v(T)` to one TensorArray per
  loop variable; index 0 is always written. Lists are created with `new TensorArray(sd)`, and `B_ARG(1)` keeps the
  adopted dtype across serialization.
- A reverse loop runs `t = T-1 .. 0`, applying each body's vector-Jacobian product through `Invoke#doDiff` to the
  running gradient of `v`. Invariant contributions are summed. The seed is each Exit's gradient, or zeros.
- Gradients of initial values and invariants are registered on their Enter through
  `DifferentialFunction#accumulateInputGradients`. Nested loops are differentiated recursively.

### 2. Switch and Merge pass the selected branch's gradient (ADR-0190 decision 2)

- `Merge(a, b)`: input `i` on side `s` of a Switch on `p` gets `switch(g, p)[s]`. An input that no Switch selects gets
  zeros. Two predicates in one Merge are rejected.
- `Switch(x, p)`: `x` gets `merge(gFalse, gTrue)`. An unread output gets `zerosLike` on its own side. `p` has no
  gradient.
- `createGradFunction` no longer pre-queues control flow ops; the loss alone connects them.

### 3. Loop primitives fail closed alone (ADR-0190 decision 3)

Enter, Exit, NextIteration and LoopCond throw when differentiated outside a recognised frame.
`DifferentialFunction#accumulateInputGradients` treats a null entry as "no gradient for this input".

### 4. Loop and list storage stays fixed in a frozen DSP plan (ADR-0190 decision 4)

A loop Merge that keeps its own carried copy keeps it; a different view of that storage is rejected. A list op's dense
result is copied into the array its slot already owns while shape, type and order match.

**Implementation state:** Proposed.

**Rejected alternatives:** local rules on each loop primitive (no local rule is correct, because iteration `t` needs
that iteration's loop variables); reading forward values cached by the forward run.

## Gradients exposed by the zero-gradient check (ADR-0129)

**Former status:** Accepted (2026-10-03). Follows ADR 0128, which made `GradCheckUtil.checkGradients` treat only two
zero gradients as agreeing.

Before ADR 0128, an analytic gradient of exactly 0 passed any numerical check, hiding broken gradients such as
`replaceWhere` and CUDA `minimum_bp`.

### Ties in elementwise extrema (ADR-0129)

For `z = max(x, y)` (and `min`), `dL/dz` goes to the input that `z` takes its value from. Where `x == y`, each input
takes half. Supersedes: both inputs took the whole gradient at a tie. `maximum_bp` and `minimum_bp` share one
array-operation implementation (`helpers/impl/minimax.cpp`).

### Helpers compute with array operations on the arrays' device (ADR-0129)

A CUDA helper must not use the NDArray lambda API. It runs on the host, a later `registerSpecialUse` discards its
result, and a CUDA graph records none of its work. `apply_sgd`, `thresholdedrelu` and `weighted_cross_entropy_with_logits`
use scalar, pairwise and broadcast operations. `bufferAsT()` and `specialBuffer()` point at a view's first element,
so offsets come from the strides alone; `NDArray::getOffset(i)` is only for the unshifted base.

### Legacy op identity and restored fields (ADR-0129)

A legacy op node is rebuilt from the class registered under its recorded name, when that class is a legacy op of the
recorded type. `CompareAndReplace` and `CompareAndSet` restore their condition mode from the enum name. Every op the
gradient graph copies must restore each field that its `doDiff` reads; `CumProd`, `CumSum`, `ClipByNorm` and
`ClipByAvgNorm` implement `configureFromArguments`.

### tensormmul and dot_product_attention_v2 (ADR-0129)

`tensormmul_bp` forms each gradient as one matrix product (`dA = dC * B`, `dB = A^T * dC`). The boolean `transposeX`,
`transposeY` and `transposeZ` arguments transpose the first input, the second input and the result; the forward op
and its gradient use the same views.

`dot_product_attention_v2` mirrors Keras `Attention`; its returned weights are not query-masked. Kept weights scale by
`1 / (1 - rate)`, and the backward pass differentiates the weights and logits the forward recorded (op outputs 1 and
2). The flash recomputation runs only when those weights were not materialized, and then masks or dropout are an error.

### The gradient function follows the loss variables (ADR-0129)

`setLossVariables` or `addLossVariable` that changes the set drops the existing gradient function, which the next `fit`
or gradient calculation rebuilds for the current losses.

### Scans and clipping by norm (ADR-0129)

`cumprod_bp` is the cumulative sum of `g * y` against the scan direction, divided by `x`. For `y = x * c / a` with
`a > c`, where `a` is `|x|` or `|x| / n`, `dL/dx = (c / a) * (g - x * dot(g, x) / |x|^2)`. `ClipByAvgNormBp`
(`clipbyavgnorm_bp`) is the gradient op of `ClipByAvgNorm`.

**Implementation state:** Accepted. The source cites `ExtremumGradientTest` and `TensorMmulTransposeTest`.

**Rejected alternatives:** both inputs taking the whole gradient at a tie (the earlier behaviour).

## Control flow (ADR-0020)

**Former status:** Discussion (proposed 10 Apr 2022).

The decision adds `loopWithConditions(ControlFlow.LoopParams)`, built on Invoke: the body takes the current iteration,
the maximum iteration count and the condition as inputs. Names follow `scopeName/loopName/variableName`, and the number
of inputs and outputs must match.

## UDFs (ADR-0023)

**Former status:** Implemented (finalized 2 Feb 2023).

The decision adds a UDF op type for `FlatBuffersMapper`, a `UserDefinedCustomOp` base class, `exec` methods that the
executioners call, a SameDiff registration call and annotation scanning. A UDF class is annotated `@UserDefinedOp`, is
saved and loaded with the graph, and implements `opName()`, `doDiff` (required for training), `exec()` and
`exec(OpContext)`. Recorded disadvantage: misuse and bugs are possible.

## SDValue (ADR-0018)

**Former status:** Discussion (proposed 8 Mar 2022).

The decision adds an `SDValue` class with types LIST (`INDArray[]`), DICT (`Map<String,INDArray>`) and TENSOR
(`INDArray`), so that `TensorArray` values can pass through execution like placeholders. Proposed sequence operations
are `addItemToSequence`, `removeItemFromSequence`, `sequence`, `setItemForSequenceAtIndex` and `sequenceLength`.
Recorded disadvantages: `SDValue` cannot yet execute ops robustly; ragged tensors need separate design.

## Invoke (ADR-0019)

**Former status:** Discussion (proposed 10 Apr 2022).

Invoke runs a sub-graph as an op and returns an ExecutionResult (name to SDValue) as an op output of the parent graph.
`InvokeParams` renames parent node outputs to the sub-graph's input and output names.

## Create View (ADR-0021)

**Former status:** Discussion (proposed 27 Apr 2022); the header records finalization on 5 May 2022.

`strided_slice` returns a copy, which blocks view performance and in-place ops such as `+=`. The decision adds a
`CreateView` op that takes INT64 index ndarrays (`INTERVAL_TYPE,2,1,start,end,stride,inclusive`, `POINT_TYPE,1,1,offset`,
`ALL_TYPE,0,1`, `NEW_AXIS,1,10`) and returns an output over the same data buffer. `SpecifiedIndex` is not supported,
because it requires a copy.

## Dynamic Indexing (ADR-0022)

**Former status:** Discussion (proposed 30 Apr 2022).

Indices are resolved at execution time. An index reports `initialized()`, which is true only when it has no negative
values and a fully-initialized flag is set. A negative index is stored but not initialized; at use, it is deep-copied
and initialized relative to the array that uses it, at the Java level.

## Keeping this current

A change to a rule goes in the section that states it. State the current rule, not the history. A change to
the idea or to a main decision also goes in the ADR. When a code comment cites a decision, cite a heading
that exists here or in the ADR.

## Legacy anchor index

No anchor of these former ADRs is cited from source code.
