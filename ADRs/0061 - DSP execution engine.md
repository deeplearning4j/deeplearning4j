# ADR 0061: DynamicShapePlan (DSP) execution engine

## Status

Mixed; each area below states its own. The engine, capture and replay, buffer coloring and plan persistence are
implemented. The execution-mode auction is a design, and two of the graph capabilities are in source but unbuilt.

This ADR states the idea, how it is implemented and the main decision of each area. The detail is in the developer
reference, [`docs/dsp/`](../docs/dsp/README.md). Consolidated 2026-12-11 from 15 former ADRs; the originals are in
git history (`git show "aafc8b26e8:ADRs/<original file name>"`).

DSP means DynamicShapePlan, not digital signal processing.

## Context

Autoregressive generation runs one SameDiff graph thousands of times. The topology is stable; the shapes change
between calls. A batch-oriented session paid on every step for shape inference over JNI, fresh allocations, device
syncs and per-op launch overhead, and per-op launch overhead dominates decode.

## Decision: the idea

1. **One optimized execution architecture.** The graph's wiring is compiled once into slot-indexed metadata and
   run by a Java or a native C++ executor. Where a plan does not apply, execution falls back deterministically to
   the standard path. The static `ExecutionPlan` and the legacy graph execution classes are deleted (ADR-0061).
2. **Plans are keyed by shape.** A per-thread, shape-keyed plan cache holds compiled plans; a disk cache of the
   serialized plan bytes sits below it, so a new JVM does not recompile (ADR-0093).
3. **A plan is cut into segments.** A segment interleaves compiled sub-kernels with native "gap" ops that the
   compiler cannot take (cuBLAS matmul, softmax, attention, concat, split). Which backend compiles a segment is
   the lowering question answered by ADR 0141 and the backend ADRs.
4. **Segments are captured once and replayed.** CUDA graphs are captured per segment, gap ops included, and
   replayed on later calls. An op that cannot be captured splits the graph (ADR-0089).
5. **Replay needs stable pointers and a frozen steady state.** Replay re-launches kernels with capture-time
   pointers, so a moved buffer or a premature frozen state reads or writes the wrong memory. One execution uses
   one stream, and the engine delivers what the caller reads (ADR-0082).
6. **One lifecycle state.** There is one phase state with derived views, per-execute state lives in a context
   object and not in thread-local variables, transitions assert their preconditions, and a ring buffer records
   the execution trace (ADR-0084).
7. **Buffers are shared, not one per slot.** Coloring shares buffers inside a plan, pooling shares them across
   plans, and passivation releases idle plans (ADR-0094).
8. **Graph capabilities are declared by the backend.** Data-dependent output extents, runtime operand guards,
   list-valued slots and if/else branches are capabilities a backend declares and the plan reads, not reasons
   for the compiler to give up on the whole graph (ADR-0144, 0145, 0152, 0153).

## How it is implemented

| Piece | What it is | Where |
|---|---|---|
| Plan compiler | Compiles a SameDiff graph into slot wiring; on by default (`org.nd4j.inference.dynamicShapePlan`) | `DynamicShapePlanCompiler` in nd4j-api (`org.nd4j.autodiff.samediff.execution`) |
| Native plan and executor | Slots, segments, capture and replay | `libnd4j/include/graph/NativeDynamicShapePlan.h`, `graph/impl/NativeDynamicShapePlan.cpp` |
| Plan cache | Per-thread, shape-keyed | `libnd4j/include/graph/NativePlanCache.h` |
| Buffer coloring | Lifetime-based sharing inside a plan | `libnd4j/include/graph/DspBufferColorMap.h` |
| Diagnostics | Categories, levels and the event ring | `libnd4j/include/graph/DspDiagnostics.h` (see ADR 0051) |
| Data-dependent extents | Shared module for outputs whose extent depends on input values | `libnd4j/include/graph/dispatch/DynamicOutputExtents.h` |
| Runtime guards | `LayoutRuntimeGuard` on the layout contract | `libnd4j/include/graph/kernelspec/LayoutContract.h` |
| Gates | Validation, capture audit, control flow and list ops | `TestDspValidation`, `DspCaptureAuditTest`, `DspIfElseControlFlowTest`, `DspTensorArrayListOpsTest` in `platform-tests` |

## The areas

### 1. The execution engine, plan structure and execution state

Former ADRs: 0061, 0079, 0084, 0066. Detail: [01-execution-engine.md](../docs/dsp/01-execution-engine.md).

ADR-0061 defines slots, conditional input writes, segments, shape keys, argument binding and launch. ADR-0079 is
a sequence of behaviour-preserving structural changes to the native plan class (struct decomposition, removal of
macro indirection, slot immutability). ADR-0084 reduces execution state to one phase machine with a per-execute
context. ADR-0066 is the session-level work for autoregressive graphs: shape, array and sync caching and
conditional pool trimming.

State: implemented. ADR-0079 has one step in progress. ADR-0066 cut SmolDocling per-step time on an RTX 4090 from
about 3400 ms to about 1284 ms.

### 2. Capture and replay

Former ADRs: 0089, 0082, 0080, 0081. Detail: [02-capture-and-replay.md](../docs/dsp/02-capture-and-replay.md).

ADR-0089 captures and replays CUDA graphs for plan segments, with gap ops recorded into the same graph. ADR-0082
patches it with the pointer-stability and frozen-state rules, cross-stream ordering, and the two amendments named
in point 5 above. ADR-0080 fixes two accuracy bugs of fused replay (a segment-wide capture flag and a wrong trait
descriptor) and makes compilation idempotent. ADR-0081 fixes view shapes built at plan compile time, where a wrong
stride corrupts data silently, and adds differential diagnostics against the standard path.

State: implemented. SmolDocling output is correct on all three replay paths.

### 3. Buffers, plan persistence and execution modes

Former ADRs: 0094, 0093, 0103. Detail: [03-buffers-persistence-and-modes.md](../docs/dsp/03-buffers-persistence-and-modes.md).

A 28-layer plan with about 1000 slots allocated one device buffer per slot although most lifetimes never overlap;
ADR-0094's three tiers remove that. ADR-0093 persists serialized plans on disk. ADR-0103 proposes measuring the
device cost of each replay unit and choosing its execution mode by auction, gated by verify-then-race, because a
static mappability table makes regressions invisible.

State: ADR-0094 and ADR-0093 are implemented. ADR-0103 is design only.

### 4. Graph capabilities

Former ADRs: 0144, 0145, 0152, 0153. Detail: [04-graph-capabilities.md](../docs/dsp/04-graph-capabilities.md).

- **Data-dependent output extents (0144).** "Not capturable into a CUDA graph" had been treated as "not compilable
  by any backend". A backend now declares the capability separately from capturability.
- **Runtime operand guards (0145).** A value check that native does at run time is described once, as a
  `LayoutRuntimeGuard`, and each lane surfaces it and fails closed before any output write.
- **List-valued slots (0152).** TensorArray and list ops get a native list-slot kind, and the compiler no longer
  declines every graph that contains one.
- **If/else (0153).** Dead-value propagation and Switch/Merge dispatch were already generic in the native
  executor; only the Java compile gate changed.

State: ADR-0152 and ADR-0153 are accepted and in source. ADR-0144 (OpenVINO and Triton; Vulkan not implemented)
and ADR-0145 are in source with syntax checks only.

## Related ADRs

ADR 0141 (KernelSpec, lowering and the plan lifecycle design), ADR 0071 (Triton, the reference compiled lane),
ADR 0065 (memory management), ADR 0096 (the LLM decode paths that drive this engine), ADR 0051 (DSP diagnostics).
Project rules that bind every change here (DSP stays enabled, no forced execution mode, no plan-cache clear
mid-inference, the DSP regression gate) are in `AGENTS.md`.
