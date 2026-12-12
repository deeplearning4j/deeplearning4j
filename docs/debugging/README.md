# Debugging, diagnostics and profiling developer reference

Detail for [ADR 0051](../../ADRs/0051%20-%20Debugging%20diagnostics%20and%20profiling.md). Read the ADR first: it states the idea, the main decisions and how they are
implemented. These files hold what a developer needs when working inside the area: the rules and invariants,
the contracts, the named types and files, the per-case decisions, the implementation state and the open work.

| Former ADR | Former title | Former status |
|---|---|---|
| ADR-0051 | NDArray and DataBuffer Lifecycle Tracking for Memory Leak Detection | Implemented |
| ADR-0050 | Clang Sanitizers for JNI Memory Debugging | Implemented |
| ADR-0049 | AddressSanitizer Memory Leak Detection | Superseded by ADR-0050 (in this document). |
| ADR-0025 | JavaCPP Pointer Tracking with AspectJ | Implemented |
| ADR-0078 | DSP Diagnostic Framework Extensions | Accepted |
| ADR-0092 | Op Execution Timing Tracker | Accepted |
| ADR-0024 | Graph Execution Trace Collection and Reproduction | Implemented |
| ADR-0026 | LIbnd4j method backtraces | not stated |
| ADR-0027 | Implement ND4J Log Analyzer for Operation Execution Analysis | Proposed |
| ADR-0032 | C++ Print Debugging Utilities | Implemented |
| ADR-0037 | Integration of ppstep Preprocessor Debugger with Recording Capabilities for libnd4j | Implemented |

## NDArray and DataBuffer Lifecycle Tracking for Memory Leak Detection (ADR-0051)

**Former status:** Implemented. No amendment or supersession is stated in this part.

Leaks were hard to attribute: wrapper and buffer ownership differ, the C++/JNI boundary hides leaks, and Valgrind (20-50x overhead) and AddressSanitizer (memory only) give no NDArray context. The decision is a two-level tracker under `SD_GCC_FUNCTRACE`. `NDArrayLifecycleTracker` tracks NDArray wrappers; `DataBufferLifecycleTracker` tracks PRIMARY (host) and SPECIAL (device) buffers. Both aggregate leaks by file, function and type.

### Tracking hooks (ADR-0051)
- Each NDArray constructor calls `RECORD_NDARRAY_ALLOCATION()`; `~NDArray()` calls `recordDeallocation(this)`. Views are tracked as allocations, and `_buffer` is deleted only when `!isView()`.
- `DataBuffer::allocatePrimary()`/`deletePrimary()` and `allocateSpecial()`/`deleteSpecial()` record PRIMARY and SPECIAL events. Workspace allocations are flagged.

### Statistics and reports (ADR-0051)
JSON statistics come from `getNDArrayLifecycleStats()` and `getDataBufferLifecycleStats()`; leak reports and flamegraphs come from `generateLifecycleLeakReport` and the `generate*Flamegraph` functions. Java reaches them through `LifecycleTrackingHelper`, which the source labels proposed. Existing deallocators are unchanged.

### Configuration (ADR-0051)
Optional variables: `SD_LIFECYCLE_TRACKING` (on with functrace), `SD_TRACK_VIEWS` (true), `SD_TRACK_DELETIONS` (true), `SD_STACK_DEPTH` (32), `SD_REPORT_INTERVAL` (300 seconds), `SD_MAX_DELETION_HISTORY` (10000), `SD_LIFECYCLE_SNAPSHOT_FILES` (false), `SD_LIFECYCLE_TRACK_OPERATIONS` (false). Some usage examples spell names differently; the source does not reconcile them.

### Snapshots, operations and signals (ADR-0051 Component 9)
With `SD_LIFECYCLE_SNAPSHOT_FILES=1`, each periodic report is also written to `ndarray_snapshot_pid<PID>_<timestamp>_<seq>.txt`, so a killed process keeps earlier snapshots. With `SD_LIFECYCLE_TRACK_OPERATIONS` on, `recordAllocationWithOp` tags allocations with an operation name, and the report ranks the top 20 leaking operations by bytes. SIGINT and SIGTERM write a leak report before the signal is re-raised.

**Implementation state:** Implemented. Build with `-DSD_GCC_FUNCTRACE` or `-Dlibnd4j.functrace=ON`. Cost is 10-20 microseconds per allocation or deallocation and under 5% runtime. Linux and macOS only.

**Open work:** None stated in this part.

**Rejected alternatives:** Valgrind (too slow) and AddressSanitizer alone (no application context). AddressSanitizer stays for corruption checks.

### Runtime enable and disable (ADR-0051 Component 10)

Each tracker can be enabled or disabled at run time with paired functions such as `enableNDArrayTracking()`,
declared in `NativeOps.h` and `NativeOps.java`. Without `SD_GCC_FUNCTRACE` they are no-ops. Each tracker's
`std::atomic<bool> _tracking_enabled` gates its `recordAllocation` paths, under the global `Environment` switch
`isLifecycleTracking()`. Overhead is about 10-20 microseconds per allocation or deallocation when enabled and about
5 nanoseconds when disabled.

### Stack frame analysis (ADR-0051 Component 11)

`StackFrameAnalyzer` (`libnd4j/include/array/StackFrameAnalyzer.h`) parses Java and C++ stack traces, filters JNI
and framework frames, and prefers Java frames as the allocation source. It feeds the leak-source report and the
DOT call graph. Parsing costs about 50-100 microseconds per trace.

### Cross-tracker ranking (ADR-0051 comprehensive leak analysis)

`ComprehensiveLeakAnalyzer` (`libnd4j/generate_leak_analysis.cpp`) is a singleton that combines the five trackers
and groups leaks by source function. It ranks sources by total impact, not count.

### Migration path (ADR-0051 Phases 1-4)

Phase 1 builds with `-DSD_GCC_FUNCTRACE` and reviews baseline reports. Phase 2 fixes DataBuffer leaks before
NDArray wrappers, verified with tracking on. Phase 3 exports `LifecycleTrackingHelper.getDataBufferStats()` as
gauges. Phase 4 fails CI above a leak-count threshold.

**Implementation state:** Components 9.1 to 9.3, 10, 11 and the comprehensive analyzer are implemented. The REST
controller is an example integration.

**Open work:** the Java entry point `generateComprehensiveLeakReport`. The source lists ten future enhancements,
including DataBuffer operation tracking (NDArray only today), adaptive tracking that turns off under high overhead,
Android and Windows support, and a suppression file for known leaks.

**Rejected alternatives:** friend-class access to tracker maps (replaced by public getters); a mutex for the
tracking flag (replaced by `std::atomic<bool>` for per-allocation reads).

## Clang Sanitizers for JNI Memory Debugging (ADR-0050)

**Former status:** Implemented. Replaces ADR 0049, its named predecessor.

Valgrind is too slow for large JNI test runs. AddressSanitizer (ASAN), MemorySanitizer (MSAN) and LeakSanitizer
(LSAN) are fast, but each needs its runtime preloaded before the JVM, a run-time library search path (RPATH) and its
own options. The decision is one build and runtime setup for all three.

### 1. Build System Configuration

- `SD_SANITIZERS` in `libnd4j/cmake/CompilerFlags.cmake` takes `leak`, `memory` or `address`; the Maven property
  `libnd4j.sanitizers` sets it.
- Flags: `-fPIC -fsanitize=${SD_SANITIZERS} -fno-sanitize-recover=all -fuse-ld=gold -gline-tables-only`.
- `memory` adds `-fsanitize-ignorelist=msan_ignorelist.txt` and `-ftls-model=initial-exec`. The thread-local storage
  (TLS) model is not used for `leak` or `address`.
- With the gold linker, `-fsanitize=` adds only `-L`, which fails at run time. The build must add
  `-Wl,-rpath,${SANITIZER_LIB_PATH}` on Linux and macOS.
- Runtime libraries: `leak` and `address` link `-lclang_rt.asan-<arch>`; `memory` links `-lclang_rt.msan-<arch>` and
  `-lclang_rt.msan_cxx-<arch>`.

### 2. Maven Integration

The `sanitizer` profile in `nd4j/nd4j-backends/nd4j-backend-impls/nd4j-native/pom.xml` activates on
`libnd4j.sanitizers` and adds `-fsanitize=${libnd4j.sanitizers}` to the JavaCPP compiler options.

### 3. Runtime Configuration

- The runtime must be preloaded before the JVM: `LD_PRELOAD="<libc++.so> <sanitizer_runtime.so>"`, C++ library first.
- Build flags: `-Pcpu`, `-Dlibnd4j.sanitize=ON`, `-Dlibnd4j.sanitizers=<leak|memory|address>`,
  `-Dlibnd4j.calltrace=ON`, `-Dlibnd4j.build=debug`, `-Dlibnd4j.compiler=clang`.
- `LSAN_OPTIONS` rejects `halt_on_error`, `print_stats`, `atexit` and `exitcode`; they are ignored with a warning.
  Use `leak_check_at_exit` instead of `atexit`.

### 4. Suppressions and Verification

- `libnd4j/lsan_suppressions.txt` lists about 50 patterns. `libnd4j/msan_ignorelist.txt` excludes OpenBLAS,
  flatbuffers and JavaCPP, since MemorySanitizer requires all code to be instrumented.
- `readelf -d` must show the RPATH and `ldd` must resolve `clang_rt`. A missing runtime means the RPATH was not
  embedded.

### Consequences

- About 2-3x slowdown, against 20-50x for Valgrind. No code changes.
- `LD_PRELOAD` is required, one sanitizer runs at a time, and memory use rises about 2x (3x for MSan).

**Implementation state:** Implemented.
**Rejected alternatives:** Valgrind as the main tool, rejected as 20-50x slower.

## AddressSanitizer Memory Leak Detection (ADR-0049)

**Former status:** Superseded by ADR 0050.

ASAN leak checks at exit deadlocked JVM shutdown, and ThreadPool singleton destruction raced with exit. The ASAN
configuration below is superseded by ADR 0050. The source does not state whether the ThreadPool change is still current.

### ASAN Configuration (superseded)

`LD_PRELOAD=/usr/lib64/libasan.so.8` with `ASAN_OPTIONS` setting `alloc_dealloc_mismatch=0` (needed for JNI),
`detect_leaks=1`, `halt_on_error=0`, `exitcode=0`, `report_objects=1` and `leak_check_at_exit=1`.

### ThreadPool Shutdown

`CallableInterface.h` gains `std::atomic<bool> _shutdown;`, `shutdown()` and `isShutdown()`. The
`ThreadPool::~ThreadPool()` destructor signals every interface, joins the workers, and only then deletes queues,
interfaces and tickets. The process can still hang at exit after the leak report; the source records killing it as the
workaround.

**Implementation state:** Superseded by ADR 0050. The source records the ThreadPool change and the
`TEST_RUNNER_PREFIX="asan"` runner integration as made.
**Rejected alternatives:** Valgrind, rejected as 20-50x slower.

## JavaCPP Pointer Tracking with AspectJ (ADR-0025)

**Former status:** Implemented.

Hand tracking of JavaCPP pointer allocations is slow and error-prone. This ADR counts them with AspectJ, an
aspect-oriented programming (AOP) framework.

### MemoryCounterAspect

`MemoryCounterAspect` intercepts JavaCPP pointers with two around advice methods, `allocateMemory` and `deallocate`.
Each takes the physical-bytes difference across the operation and adjusts the counter. `MemoryCounter` keeps
`allocated` (total bytes) and `instanceCounts` (instances per pointer class).

### Weaving and Cost

AOP applies only under compile-time weaving, which needs the profiler built with the required modules (the source does
not name them). The code is not built with AOP by default because of its overhead. Drawbacks: possible missed
allocation paths, and upkeep when JavaCPP changes.

**Implementation state:** Implemented.

## DSP Diagnostic Framework Extensions (ADR-0078)

**Former status:** Accepted.

Graph replay, stream synchronization and multi-device orchestration are the DSP (DynamicShapePlan) phases that are hard
to debug. Their events shared categories with unrelated concerns, and the `DspDebugger` Java API analysed only plan
structure and single steps. This ADR adds categories and analysis methods for the three phases.

### Three New Categories

`STREAM_SYNC` (1<<14), `MULTI_DEVICE` (1<<15) and `GRAPH_REPLAY` (1<<16) are bits of `DspDiagCategory` in
`libnd4j/include/graph/DspDiagnostics.h`, mirrored in `DspDiagnostics.java`. `STREAM_SYNC` covers stream sync and event
waits, `MULTI_DEVICE` covers device selection and P2P transfers, and `GRAPH_REPLAY` covers capture, instantiation and
launch. `DSP_DIAG_ALL` moves from `0x3FFF` to `0x1FFFF`, and `DSP_DIAG_NUM_CATEGORIES` from 14 to 17. C++ emits with the
existing `DSP_DIAG` macro. The `int` JNI mask holds up to 31 categories.

### DspDebugger Analysis Methods

`DspDebugger` (attached with `DspDebugger.attach(sd)`) gains:

- `analyzeGraphReplay()`: per-segment capture and replay state.
- `trackReplayProgression(...)`: per-step phases. A REPLAYING-to-WARMUP regression signals pointer instability, which
  silently corrupts CUDA graph replay.
- `validateStreamSync(...)`: reports `NAN_DETECTED`, `INF_DETECTED`, `STALE_DATA`, `OUTPUT_REGRESSION`,
  `CLOSED_BUFFER` and `NULL_OUTPUT`.
- `analyzeMultiDevice()`: backend distribution and INT/LONG sync slots, the potential cross-device transfer points.
- `runFullDiagnostics(...)`: runs all categories at FULL and collects every report.

### Groupings, Flags and Artifacts

- A concern enables a primary category plus supporting ones: `GRAPH_REPLAY` with `SEGMENT` and `EXECUTE`;
  `STREAM_SYNC` with `EXECUTE` and `TIMING`; `MULTI_DEVICE` with `TRANSFER`, `BACKEND` and `MEMORY`.
- `run-benchmark.sh` and `run-benchmark-cpu.sh` accept `--diag-replay`, `--diag-stream`, `--diag-device`,
  `--diag-all` and `--diag-json`. `--diag-replay` cuts log volume about 10x against `--debug`.
- At FULL level, COMPILE and JIT diagnostics may keep compiler input in the JSON report. A payload is kept whole or
  omitted with a reason, never truncated. Limits: 16 records, 8 MiB per payload, 32 MiB in total. `clear()` advances
  the epoch, so an older compile cannot refill the report.

**Implementation state:** Accepted. The source records these changes as made.

## Op Execution Timing Tracker (ADR-0092)

**Former status:** Accepted.

Timing worked only in graph execution, and only when `Environment::getInstance().isProfiling()` was set and a
`FlowPath` held a `GraphProfile`. Standalone `execute(inputs, outputs)` calls were not timed, and the data had no
per-op-type aggregation, distributions or export. The decision is a singleton `OpTimingTracker` that times every op
execution from `DeclarableOp::execute()`, graph or standalone.

### Always-available timing and lock-free hot path (ADR-0092 decisions 1-2)

Timing is gated only by `tracker.isEnabled()` and works in every execution mode. Recording goes into a fixed-size ring
buffer (`RING_SIZE = 8192`). A record is one atomic increment plus a copy, with no locks.

### Phases, statistics and export (ADR-0092 decisions 3-5)

- Phases: `VALIDATION`, `SHAPE_CALC`, `MEMORY_ALLOC`, `HELPER_CHECK`, `HELPER_EXEC`, `NATIVE_EXEC`, `TOTAL`.
  Per-phase timing is active only in detailed mode.
- Statistics: Welford variance, a 24-bucket logarithmic histogram, p50/p90/p99 computed from the histogram, and
  per-thread statistics.
- Export: Chrome Trace JSON, CSV and console hotspot reports.

### Op name storage (ADR-0092 design note)

The record stores the op name as a fixed-size `char name[64]`, not a `const char*`, to prevent dangling pointers when
the op's string is reallocated, the op is destroyed before aggregation, or the memory is reused. The source's struct
listing still shows `const char* name`; the design note states the rule.

### CUDA event timer (ADR-0092 decision 6)

Future work: a `CudaEventTimer` under `SD_CUDA` that wraps `cudaEvent_t` start and stop events for accurate GPU
kernel timing. Design only.

### Enabling and reading

The C++ API is `OpTimingTracker::getInstance()` with `enable`, `enableWithTrace`, `flush`, `printHotspots`,
`exportChromeTrace`, `exportCSV` and `reset`. The Java `NativeOps` methods are `setOpTimingEnabled(enabled, detailed)`,
`setOpTimingEnabledWithTrace(1)`, `flushOpTiming`, `printOpTimingStats`, `exportOpTimingChromeTrace`,
`exportOpTimingCSV` and `resetOpTiming`. Output requires `flushOpTiming()` first.

### Consequences and mitigations

The ring buffer (about 1 MB) is always allocated. Enabled timing calls `high_resolution_clock` in the hot path, detailed
mode adds RAII phase timers, and `flush()` iterates the whole buffer under a mutex. Mitigations: `RING_SIZE` is
configurable and Chrome trace events are capped at 100,000. If more than 8192 ops run between `flush()` calls, older
entries are overwritten, so long runs must flush periodically. Warm up before profiling, because JIT and cache warm-up
skew results.

**Implementation state:** Files changed, per the source: `libnd4j/include/graph/profiling/OpTimingTracker.h`,
`libnd4j/include/graph/profiling/impl/OpTimingTracker.cpp`, `libnd4j/include/ops/declarable/impl/DeclarableOp.cpp`,
`libnd4j/include/legacy/NativeOps.h`, `libnd4j/include/legacy/impl/NativeOpsHelpers_OpTiming.cpp`, and
`nd4j/nd4j-backends/nd4j-api-parent/nd4j-api/src/main/java/org/nd4j/nativeblas/NativeOps.java`. The source does not
state a separate implementation status.

**Open work:** CUDA event timing (decision 6). The source also suggests expanding memory tracking by instrumenting
`DataBuffer` creation.

**Rejected alternatives:** External profilers (nvprof, VTune, perf): they need external tools, lack op-level semantics
and are hard to reach from Java. A sampling profiler: it loses precision on short ops. Extending `GraphProfile`: it is
too tightly coupled to graph execution.

## Graph Execution Trace Collection and Reproduction (ADR-0024)

**Former status:** Implemented.

Reproducing a graph execution across the SameDiff and DL4J APIs was hard, because both run the same libnd4j ops and
their output had to be compared by hand. The decision is to record each op execution (metadata only: input and output
shapes and arguments) in a sequential vector, from which a SameDiff graph can be generated.

### Trace collection and reproduction

- `Nd4j.toggleTrace(true)` enables tracing.
- `SameDiff.collectTrace()` builds the graph from the trace; `sd.save(...)` writes it.
- `Nd4j.purgeTrace()` clears the trace to prevent memory leaks; `Nd4j.toggleTrace(false)` disables tracing.
- Nested ops (for example im2col inside convolution) are recorded when the developer triggers a C++ scope for the
  current parent op.

### Limits

Generated graphs may lack names or other metadata. Tracing must be performed while executing one op at a time.
Developers implementing ops must notify the tracer of the current parent op.

## LIbnd4j method backtraces (ADR-0026)

**Former status:** The source states no status field; its header reads "Implemented by".

The nd4j and libnd4j code is hard to debug without tools for tracing program execution. The decision is function entry
and exit tracing with GCC's `-finstrument-functions`. It also works with CUDA when GCC is the underlying compiler.

### Enabling tracing

Build with `-Dlibnd4j.functrace=ON` under the `-Pcpu` or `-Pcuda` Maven profile. The javacpp plugin, the CMake build and
a Maven profile per nd4j backend each carry the compiler flags. The source's example commands include `clean`; this
section states only the flag and the profile.

### Compiler flags

`-Bsymbolic` (bind global references at link time), `-rdynamic` (export symbols for backtraces),
`-fno-omit-frame-pointer` and `-fno-optimize-sibling-calls` (accurate call stacks), `-finstrument-functions`, `-g`
and `-O0`.

### Output file and symbol loading

Backends call `setInstrumentOut("profilerout.txt")` on `Nd4jCpu` or `Nd4jCuda`, obtained from
`NativeOpsHolder.getInstance().getDeviceNativeOps()`. The call is kept out of `NativeOps` because it normally should not
be in any build due to overhead. `LD_PRELOAD` loads the libnd4j binary built in the build, because the libc enter and
exit functions are no-ops. `LD_DEBUG` shows which symbols load and from where.

## Implement ND4J Log Analyzer for Operation Execution Analysis (ADR-0027)

**Former status:** Proposed.

No standard tool records and stores ND4J op executions, so regressions between versions cannot be found from them. The
proposal is a Java agent that records op executions in real time into an H2 database and supports comparison and
reporting.

### Proposed features

- Records op executions into the `OpLogEvent` table and indexed source lines into `SourceCodeLine`.
- Indexes the DeepLearning4j codebase at `sourceCodeIndexerPath`.
- Utilities: `StackTraceCodeFinder` (locates source lines), `JsonComparisonReport` (compares runs or versions) and
  `JsonReport` (exports JSON).
- Injection into a running application through `javaagent`, the path to the compiled JAR.

### Accepted costs and risks

Real-time logging adds overhead, which matters on production systems. Storage volume must be managed and secured.
Non-deterministic ops can produce false regression positives. Future DL4J and ND4J versions may require upkeep.

**Implementation state:** The source records the status Proposed and states no implementation progress.

**Open work:** Seven action items: the core Java agent for op interception and logging; the H2 schema and storage;
source indexing and stack-trace analysis; JSON report generation and comparison; documentation and usage guides;
testing across DL4J applications and versions; a release plan and migration guide for users.

## C++ Print Debugging Utilities (ADR-0032)

**Former status:** Implemented.

C++ code in nd4j needs debugging output for out-of-bounds crashes and unexpected math behavior, and that output must be
switchable by configuration. The decision is three utilities, each controlled independently through a Maven property
and a CMake variable.

### Print indices (ADR-0032 utility 1)

Maven `libnd4j.printindices` (shipped as `OFF`) passes `PRINT_INDICES` to CMake and defines the `PRINT_INDICES` macro.
The utility prints loop iterations and array accesses inside `#if defined(PRINT_INDICES)` blocks.

### Print math (ADR-0032 utility 2)

Maven `libnd4j.printmath` (shipped as `OFF`) passes `PRINT_MATH` to CMake and defines `SD_GCC_FUNCTRACE` when enabled.
The `sd_print_math2` helper prints inputs and output, and `PRINT_IF_NECESSARY(func_name)` runs inside
`SD_GCC_FUNCTRACE`.

### Preprocessor output (ADR-0032 utility 3)

Maven `libnd4j.preprocess` (shipped as `OFF`) passes `SD_PREPROCESS` to CMake. When it is ON, the build script reruns
CMake with `-DSD_PREPROCESS=ON`, writes preprocessed files to the build directory and exits. This flow cannot be
combined with a normal build.

### Consequences per utility

- Print indices: finds loop-boundary bugs easily; produces large output and costs performance when on.
- Print math: gives detailed, type-safe visibility; increases binary size, adds runtime overhead when on and template
  complexity.
- Preprocessor: shows macro expansion; needs a separate build run and extra disk space.

## Integration of ppstep Preprocessor Debugger with Recording Capabilities for libnd4j (ADR-0037)

**Former status:** Implemented.

libnd4j's macro systems are hard to debug with ordinary tools. This ADR integrates the external ppstep preprocessor debugger into the libnd4j build as an optional tool, with recording and break-on-error additions.

### Build integration

- ppstep is built as a CMake ExternalProject only when `BUILD_PPSTEP=ON`, set by `buildnativeoperations.sh` from `--ppstep` (alias `--build-ppstep`). The default is OFF.
- Maven property `libnd4j.build.ppstep` (default `OFF`) is passed to `buildnativeoperations.sh` by the CPU and CUDA profiles.
- Logic lives in `cmake/Ppstep.cmake`. A build of only ppstep returns early from `CMakeLists.txt`.
- ppstep requires Boost (Wave, System, Filesystem). Build once with `-Dlibnd4j.build.ppstep=ON`; later builds omit it.

### Include path discovery

Seven CMake methods find system include paths. Comprehensive discovery was chosen because missing system headers cause cryptic ppstep errors.

### Recording

- Commands: `record <file>` (`rec`), `stoprecord` (`sr`), `status`.
- Trace entries: `[CALL]`, `[EXPANDED]`, `[RESCANNED]` (with FROM, TO, CAUSED BY) and `[PPSTEP-ERROR]`.
- State is held in `client.hpp`; command parsing is in `view.hpp`.

### Break on error

- `break error` enables and `delete error` disables the feature.
- An error with the feature enabled pauses preprocessing, prints the file and line, records a `[PPSTEP-ERROR]` line if recording, and keeps the error context. The user can `continue` or `quit`.
- Methods: `set_break_on_error`, `should_break_on_error`, `clear_error`.

**Implementation state:** Implemented.

**Open work:** JSON trace output, macro dependency graph, IDE integration, preprocessing-time profiling, regression tests from recordings, a Maven plugin, build caching, error pattern analysis. Reverse stepping and `#if` visualization are planned in the ppstep TODO.

## Keeping this current

A change to a rule goes in the section that states it. State the current rule, not the history. A change to
the idea or to a main decision also goes in the ADR. When a code comment cites a decision, cite a heading
that exists here or in the ADR.

## Legacy anchor index

No anchor of these former ADRs is cited from source code.
