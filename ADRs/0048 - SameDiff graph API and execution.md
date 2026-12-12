# ADR 0048: SameDiff graph API and execution

## Status

Mixed; each area below states its own. The graph optimizer, the Java shape functions and user-defined functions are
implemented. The cached DAG, eager shape computation, random state and extremum gradient rules are accepted.
Control-flow gradients are proposed, and the value, invoke, view and index proposals are at discussion.

This ADR states the idea, how it is implemented and the main decision of each area. The detail is in the developer
reference, [`docs/samediff/`](../docs/samediff/README.md). Consolidated 2026-12-11 from 13 former ADRs; the originals
are in git history (`git show "aafc8b26e8:ADRs/<original file name>"`).

DSP means DynamicShapePlan, not digital signal processing.

## Context

`initSubgraph` did not converge. Imported graphs carried redundant ops that blocked DSP CUDA graph capture. Model import
needed op shapes while variables were created, and each `calculateOutputShape` call paid a Java Native Interface (JNI)
round trip. Random ops ignored the seed of `Nd4j.getRandom()`, so DSP replays repeated the capture's draws. The
gradient through a `whileLoop` or `ifCond` was zero, and a zero analytic gradient passed any numerical check. The API
had no user-defined function (UDF) op type, and `strided_slice` returned copies.

## Decision: the idea

1. **Graphs run from a cached DAG.** `InferenceSession` caches a directed acyclic graph (DAG) per required-output set,
   and loop analysis classifies each variable. The cache replaces `initSubgraph`. (ADR-0048)
2. **Graphs are optimized before DSP compilation.** A fixed-point `GraphOptimizer` runs ordered simplification, fusion
   and backend passes. (ADR-0100)
3. **Shapes are computed in Java where a shape function exists.** A per-slot cache removes most JNI round trips, and
   eager shape computation is limited to model import. (ADR-0062, ADR-0008)
4. **A random op draws from the thread's generator.** It advances `Nd4j.getRandom()` in place, bound to its execution
   context, and random slots stay in CUDA graph capture. (ADR-0126)
5. **A while loop is differentiated as one frame.** Switch and Merge pass the gradient of the branch that ran. The
   source records this as proposed. (ADR-0190)
6. **Extremum ties split the gradient, and zero gradients must match.** At a tie each input takes half, and a zero
   analytic gradient agrees only with a zero numerical one. (ADR-0129)
7. **User-defined functions are annotated classes saved with the graph.** A UDF implements `opName()`, `exec()` and
   `doDiff`, and training requires `doDiff`. (ADR-0023)
8. **The value, invoke, view and index proposals are at discussion.** `SDValue`, `Invoke`, `CreateView` and
   execution-time indices are the open designs. (ADR-0018, ADR-0019, ADR-0021, ADR-0022)

## How it is implemented

| Piece | What it is | Where |
|---|---|---|
| Execution DAG | Forward DAG cached per required-output set, with node types `VARIABLE_INIT`, `PLACEHOLDER_SET`, `OPERATION_EXEC`, `CONTROL_FLOW` | `InferenceSession`, `ForwardExecutionDAG`, `DAGCache` (nd4j-api) |
| Loop analysis | `VariableEvolutionAnalysis` gives each variable a `VariablePattern`; `LoopTerminationAnalyzer` names blockers | `VariableEvolutionAnalysis`, `LoopTerminationAnalyzer` (nd4j-api) |
| Graph optimizer | Fixed-point loop over an `OptimizerSet`, bounded by `nd4j.optimizer.maxIterations`; dtype from `nd4j.optimizer.weightDtype` | `GraphOptimizer`, `OptimizerSet` (nd4j-api) |
| Shape functions | Java shape functions and a per-slot cache keyed by `cachedShapeKey`; unknown ops fall through to C++ | `DynamicShapePlan`, `DynamicShapeSlot` (nd4j-api) |
| Random state | Thread generator bound to each op context; plan-owned device state for replay | `DefaultOpExecutioner` (nd4j-api), `libnd4j/include/graph/RandomGeneratorDeviceState.h`, `libnd4j/include/graph/NativeDynamicShapePlan.h` |
| Loop gradients | `DifferentialFunction#accumulateInputGradients` and `Invoke#doDiff` carry the gradient through a loop | `DifferentialFunction`, `Invoke` (nd4j-api) |
| Extremum gradients | `maximum_bp` and `minimum_bp` share one implementation; test `ExtremumGradientTest` | `libnd4j/include/ops/declarable/helpers/impl/minimax.cpp`, `ExtremumGradientTest` (platform-tests) |
| UDFs and value types | `@UserDefinedOp` on a `UserDefinedCustomOp` subclass; `SDValue` types LIST, DICT and TENSOR; `Invoke` | `UserDefinedOp`, `UserDefinedCustomOp`, `SDValue`, `Invoke` (nd4j-api) |

## The areas

### 1. Execution framework, graph optimizer, shape inference and random state

Former ADRs: 0048, 0100, 0008, 0062, 0126. Detail: [README.md](../docs/samediff/README.md).

- ADR-0048 replaces `initSubgraph` with a cached DAG and adds loop analysis. The source claims a 10-100x speedup for
  repeated runs; analysis is opt-in through `sd.enableExecutionAnalysis(AnalysisLevel.FULL)`.
- ADR-0100 adds a `GraphOptimizer` that runs before DSP compilation. Dead code elimination runs first, and fusion
  runs after simplification because it depends on it.
- ADR-0008 computes op shapes eagerly during model import, and rejects full eager mode with session and training
  support.
- ADR-0062 adds Java shape functions in two tiers. They must match the C++ shape functions, or outputs are silently
  corrupted. JNI round trips are removed for 80% or more of shape calculations.
- ADR-0126 draws random values from the thread's `Nd4j.getRandom()` generator, bound to each op context. The
  2026-10-14 amendment supersedes the 2026-10-02 amendment to ADR 0089, which kept random slots out of CUDA graphs.

State: ADR-0100 and ADR-0062 are implemented. ADR-0048, ADR-0008 and ADR-0126 are accepted. For ADR-0126 the source
says that the compiled-lane programs need linked cross-backend validation, and that syntax checks are not runtime
evidence.

### 2. Control flow and its gradients

Former ADRs: 0190, 0129, 0020. Detail: [README.md](../docs/samediff/README.md).

- ADR-0190 differentiates a while loop as one frame and gives Switch and Merge the gradient of the branch that ran.
  It costs one extra forward pass and T + 1 copies of each loop variable, where T is the iteration count.
- ADR-0129 splits the gradient equally between the two inputs at a tie in `max` or `min`, and makes the gradient
  check accept a zero analytic gradient only against a zero numerical one.
- ADR-0020 adds `loopWithConditions(ControlFlow.LoopParams)`, built on Invoke. Its body takes the current iteration,
  the maximum iteration count and the condition as inputs.

State: ADR-0190 is proposed (2026-11-23). ADR-0129 is accepted (2026-10-03). ADR-0020 is at discussion (proposed
10 Apr 2022).

### 3. API surface: UDFs, SDValue, invoke, views and dynamic indexing

Former ADRs: 0023, 0018, 0019, 0021, 0022. Detail: [README.md](../docs/samediff/README.md).

- ADR-0023 adds user-defined functions, which are saved and loaded with the graph. The recorded disadvantage is that
  misuse and bugs are possible.
- ADR-0018 proposes `SDValue` with LIST, DICT and TENSOR types, so that `TensorArray` values can pass through
  execution. The source records that `SDValue` cannot yet execute ops robustly.
- ADR-0019 proposes Invoke, which runs a sub-graph as an op of the parent graph.
- ADR-0021 proposes `CreateView`, an output over the same data buffer. `SpecifiedIndex` is not supported, because it
  requires a copy.
- ADR-0022 proposes resolving indices at execution time. A negative index is initialized relative to the array that
  uses it.

State: ADR-0023 is implemented (finalized 2 Feb 2023). ADR-0018, ADR-0019 and ADR-0022 are at discussion. ADR-0021 is
at discussion, and its header records finalization on 5 May 2022.

## Related ADRs

ADR 0061 is the DSP execution engine that runs SameDiff graphs. ADR 0001 covers model formats and import, ADR 0077
covers training and parameter-efficient fine-tuning (PEFT), and ADR 0166 covers the type system.
