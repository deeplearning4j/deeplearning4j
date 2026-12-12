# ADR 0051: Debugging, diagnostics and profiling

## Status

Mixed; each area below states its own. The memory trackers, the sanitizer build, the JavaCPP pointer counter, graph
execution trace collection and the native print utilities are implemented. The DSP diagnostic categories and the op
timing tracker are accepted. The Java op-log analyzer is only proposed, and the CUDA event timer is design only.

This ADR states the idea, how it is implemented and the main decision of each area. The detail is in the developer
reference, [`docs/debugging/`](../docs/debugging/README.md). Consolidated 2026-12-11 from 11 former ADRs; the originals
are in git history (`git show "aafc8b26e8:ADRs/<original file name>"`).

## Context

Leaks are hard to attribute. NDArray wrappers and their buffers have different owners, and the C++/JNI boundary hides
the allocation site. Valgrind adds 20 to 50 times overhead and is too slow for large JNI test runs, while the
sanitizers are fast but each needs its runtime preloaded before the JVM. JavaCPP pointer allocations were counted by
hand, which is slow and error-prone. DSP (DynamicShapePlan, the graph execution engine that ADR 0061 describes) hides
its replay, stream and multi-device phases from ordinary tools. Op timing only ran inside graph execution, and graph
runs could not be reproduced across the SameDiff and DL4J APIs.

## Decision: the idea

1. **Leaks are tracked per object, behind one build flag.** NDArray wrappers and the host (PRIMARY) and device (SPECIAL)
   buffers record their allocations when `SD_GCC_FUNCTRACE` is set, and the report groups leaks by file, function and
   type. Valgrind and AddressSanitizer alone were rejected. (ADR-0051)
2. **The three sanitizers share one build and runtime setup.** One Maven property selects the address, memory or leak
   sanitizer, and each sanitizer runtime is preloaded before the JVM. The earlier AddressSanitizer leak check at exit
   is superseded. (ADR-0050, ADR-0049)
3. **JavaCPP pointer counts are taken by an aspect, not by hand.** AspectJ advice around the allocate and deallocate
   calls adjusts a byte total and an instance count per pointer class. (ADR-0025)
4. **DSP diagnostics gain categories for the phases that are hard to debug.** Graph replay, stream synchronization and
   multi-device work each get a category, and `DspDebugger` gains analysis methods for them. (ADR-0078)
5. **Op timing covers every op execution.** A singleton tracker times each `DeclarableOp` execution, graph or
   standalone, into a fixed ring buffer that exports Chrome trace, CSV and hotspot reports. (ADR-0092)
6. **Graph execution traces keep metadata only.** Trace collection records the shapes and arguments of each op
   execution, and a SameDiff graph can be built from the trace. (ADR-0024)
7. **Native debugging tools are optional build flags.** Function entry and exit tracing, print utilities for loop
   indices and math, and the ppstep preprocessor debugger are each opt in. (ADR-0026, ADR-0032, ADR-0037)
8. **A Java op-log analyzer is proposed for finding regressions between versions.** The proposal stores op executions
   in an H2 database for comparison. The source states no implementation progress. (ADR-0027)

## How it is implemented

| Piece | What it is | Where |
|---|---|---|
| Lifecycle trackers | NDArray and DataBuffer leak tracking under `SD_GCC_FUNCTRACE` | `libnd4j/include/array/NDArrayLifecycleTracker.h`, `libnd4j/include/array/DataBufferLifecycleTracker.h` |
| Sanitizer build | Selects the leak, memory or address sanitizer through `SD_SANITIZERS` | `libnd4j/cmake/CompilerFlags.cmake`; `sanitizer` profile in `nd4j/nd4j-backends/nd4j-backend-impls/nd4j-native/pom.xml` |
| Pointer counter | AspectJ aspect over JavaCPP allocations | `nd4j/nd4j-profiler/src/main/java/org/nd4j/profiler/MemoryCounterAspect.java` |
| Runtime switches | Paired enable and disable functions for each tracker | `libnd4j/include/legacy/NativeOps.h`, `nd4j/nd4j-backends/nd4j-api-parent/nd4j-api/src/main/java/org/nd4j/nativeblas/NativeOps.java` |
| DSP diagnostics | Categories, levels and the event ring | `libnd4j/include/graph/DspDiagnostics.h`, mirrored in `nd4j/nd4j-backends/nd4j-api-parent/nd4j-api/src/main/java/org/nd4j/autodiff/samediff/diagnostics/DspDiagnostics.java` |
| DSP analysis | Replay, stream and device analysis methods | `nd4j/nd4j-backends/nd4j-api-parent/nd4j-api/src/main/java/org/nd4j/autodiff/samediff/execution/DspDebugger.java` |
| Op timing | Singleton tracker, ring buffer and exporters | `libnd4j/include/graph/profiling/OpTimingTracker.h`, `libnd4j/include/graph/profiling/impl/OpTimingTracker.cpp`; call site changed in `libnd4j/include/ops/declarable/impl/DeclarableOp.cpp` |
| Preprocessor debugger | ppstep, built only when `BUILD_PPSTEP=ON` | `libnd4j/cmake/Ppstep.cmake` |

## The areas

### 1. Memory debugging

Former ADRs: 0051, 0050, 0049, 0025. Detail: [README.md](../docs/debugging/README.md).

- ADR-0051 tracks NDArray wrappers and PRIMARY and SPECIAL buffers under `SD_GCC_FUNCTRACE`. It adds run-time enable
  and disable, periodic snapshot files and a ranking of leak sources across the trackers.
- ADR-0050 sets up the address, memory and leak sanitizers for JNI test runs, where Valgrind is too slow. Each one
  needs its runtime preloaded before the JVM, and the build embeds a run-time library search path.
- ADR-0049 described an AddressSanitizer leak check at exit. ADR-0050 supersedes it. The source does not say whether
  its ThreadPool shutdown change is still current.
- ADR-0025 counts JavaCPP pointer allocations with AspectJ. The code is not built with AOP by default because of its
  overhead.

State: ADR-0051, ADR-0050 and ADR-0025 are implemented. ADR-0049 is superseded. Within ADR-0051, the
snapshot, operation tracking, signal, run-time switch and analyzer components are implemented. The Java entry point
`generateComprehensiveLeakReport` is open work, and the source labels the Java `LifecycleTrackingHelper` proposed.

### 2. DSP diagnostics, op timing and execution traces

Former ADRs: 0078, 0092, 0024. Detail: [README.md](../docs/debugging/README.md).

- ADR-0078 adds the STREAM_SYNC, MULTI_DEVICE and GRAPH_REPLAY categories and the `DspDebugger` methods that analyse
  replay, stream synchronization and multi-device transfers. A replay that falls from REPLAYING back to WARMUP signals
  pointer instability.
- ADR-0092 times every op execution from `DeclarableOp::execute()`, graph or standalone. It keeps percentile
  statistics and per-phase timing in detailed mode, and it exports Chrome trace, CSV and console hotspot reports.
- ADR-0024 records the metadata of each op execution so that a SameDiff graph can be generated from the trace. Tracing
  must be done while one op runs at a time.

State: ADR-0078 is accepted, and the source records its changes as made. ADR-0092 is accepted. Its CUDA event timer
(decision 6) is design only, and the source states no separate implementation status. ADR-0024 is implemented.

### 3. Native debugging tools

Former ADRs: 0026, 0027, 0032, 0037. Detail: [README.md](../docs/debugging/README.md).

- ADR-0026 traces function entry and exit with GCC `-finstrument-functions` when `-Dlibnd4j.functrace=ON` is set. The
  trace is written to a profiler output file.
- ADR-0027 proposes a Java agent that records op executions into an H2 database, so that regressions between versions
  can be found by comparison.
- ADR-0032 provides three print utilities: loop index printing, math printing and preprocessor output. Each has its own
  Maven property and is shipped as OFF.
- ADR-0037 integrates the ppstep preprocessor debugger as an optional build, with recording and break-on-error.

State: ADR-0026 has no status field in the source. ADR-0027 is proposed, and the source states no implementation
progress. ADR-0032 and ADR-0037 are implemented. ADR-0037 lists open work, including JSON trace output, a macro
dependency graph and IDE integration. Reverse stepping and `#if` visualization are planned.

## Related ADRs

ADR 0061 (the DSP execution engine whose replay, stream and device phases these diagnostics observe), ADR 0065 (memory
management, which the lifecycle trackers and sanitizers check), and ADR 0010 (testing and CI).
