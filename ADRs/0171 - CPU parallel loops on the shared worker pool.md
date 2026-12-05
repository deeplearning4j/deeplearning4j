# ADR 0171: CPU parallel loops on the shared worker pool

## Status

Implemented in the working tree (2026-11-12, CPU builds 26, 28 and 29; not committed). Extends the
"Threads" paragraph of ADR-0155 Section 5, which moved oneDNN onto `samediff::ThreadPool`. CUDA
build 6 (2026-11-12) compiled the same `execution/` sources and passed the AGENTS.md DSP regression
gate. Vulkan and TPU compile them too and have not been rebuilt or tested with this change (see
Open questions).

## Context

libnd4j had two ways to run a host loop in parallel, and one process ended up with two sets of
worker threads:

- `samediff::Threads` (`execution/Threads.h`, `impl/Threads.cpp`). Under `_OPENMP`, which the CPU
  build defines, every `parallel_*` call opened an OpenMP region with a team of
  `min(chunks, omp_get_max_threads())`. The other branch, built when OpenMP is absent, handed the
  chunks to `samediff::ThreadPool` and ran the whole call on the calling thread whenever the pool
  could not supply every thread it asked for.
- 27 source files opened OpenMP regions of their own (`PRAGMA_OMP_PARALLEL_FOR*`, tasks), outside
  `samediff::Threads`.

Since ADR-0155, oneDNN runs on `samediff::ThreadPool`. So the CPU process held libgomp's team and
the pool's workers at once, sized by different settings: the OpenMP team by libgomp's per-thread
value (16 on the JVM thread that initialised the backend, because `setOmpNumThreads` only affects
the calling thread, and the machine's 32 on every other thread), the pool by
`Environment::maxThreads`.

libgomp's workers spin after a region ends. How long they spin can only be set through the
environment (`GOMP_SPINCOUNT`, `OMP_WAIT_POLICY`), and libgomp reads the environment when it is
loaded. `CoreConfig::initFromEnvironment` sets `GOMP_SPINCOUNT=0` with `setenv`, but JavaCPP loads
libgomp before libnd4j, so the setting never took effect. Measured on this host (32 hardware
threads) with nothing set in the environment, calling legacy loops directly on arrays: every loop
of 32,768 elements or more, which is a 32-chunk region, took at least 4.7 ms and 9.5 ms at the
median, whatever the operation (`tanh`, multiply by a scalar, `sum`). The same loops took 0.03 ms
at 16,384 elements. A team as large as the machine, spinning, loses a member to any other runnable
thread and then waits a scheduler quantum at the region's barrier.

The only control that removed this was an environment variable set before the JVM starts. The
requirement for this ADR is that CPU threading works, and performs, with no environment variable.

## Decision

1. **One worker set.** `samediff::Threads` runs on `samediff::ThreadPool` on every backend. It
   opens no OpenMP region, and the `_OPENMP` branch is gone. No libnd4j source opens an OpenMP
   parallel region or task; a loop that needs threads goes through `samediff::Threads`
   (`parallel_for`, `parallel_tad`, `parallel_do`, `parallel_long`, `parallel_double`). `omp simd`
   stays: it is a directive to the compiler and involves no runtime.

2. **The caller works, and members claim chunks.** A `parallel_*` call computes its chunks as
   before (the same count, the same boundaries, the same chunk index passed to the body), then
   `runChunks` (`Threads.cpp`) runs them on the calling thread plus the workers the pool lends at
   that moment. Each member takes the next unclaimed chunk when it finishes one, so a worker that
   is slow to wake delays nothing: the others take its chunks. The call returns when every member
   has stopped. An exception thrown by a body is rethrown on the calling thread; under OpenMP it
   terminated the process.

3. **A pool-wide lending budget.** `ThreadPool::tryAcquireTeam(members, workers)` lends at most
   `teamLimit() - 1` workers in total across all calls in flight, and never blocks. A call made
   while other teams hold workers gets what is left, down to none, and then runs on its caller.
   This covers nested calls (a body that itself calls `samediff::Threads`) and several application
   threads calling at once: the number of threads running loop chunks is bounded by the limit plus
   the number of calling threads. oneDNN's adapter (`mkldnnUtils.cpp`) borrows through the same
   call, so libnd4j's loops and oneDNN share one budget, and oneDNN's team is
   `min(Environment::maxMasterThreads, teamLimit)`.

4. **One team limit for the process.** The limit starts at the pool size (`Environment::maxThreads`
   when the pool is created). `setOmpNumThreads(n)` sets it for the whole process;
   `ompGetMaxThreads()` returns it. The Java backend calls `setOmpNumThreads(cores / chips)` at
   start-up (`NativeOpsHolder.initOps`), which is 16 on this host. `setOmpNumThreads` also still
   sets libgomp's thread count, for the one library in the process that runs on it (see "Not
   changed").

5. **Idle workers sleep.** A pool worker blocks on its condition variable between tasks. Nothing
   spins, and nothing on this path reads or sets an environment variable.

6. **Chunk counts come from `Environment`.** Code that sized its chunks from
   `omp_get_max_threads()` (`OmpLaunchHelper`, `skipgram`, `cbow`, `compare_elem`, `hamming`) reads
   `Environment::maxMasterThreads`, the count `samediff::Threads` uses when a caller passes none.

## Landed with this ADR

- CPU build 26: the 27 files with their own OpenMP regions call `samediff::Threads` instead
  (`ops/declarable/helpers/cpu/`: ema_update, ggml_quantize, ggml_qmatmul, segment_gemm, flatten,
  fake_quantization, adaptive_pooling2d_bp_bp, random, decoder_masked_mha, top_k_renorm,
  token_sample, sparse_graph_batch, attention_distillation_loss, kl_divergence_per_layer,
  distillation_kl_loss, fused_mrope, turbo_quant_attention, cascade_attention, lstm,
  two_way_cross_attention, paged_attention; `ops/declarable/generic/nn/`: unpad_input,
  vision_encode_patches, simpo_loss; `ops/impl/specials_sparse.cpp`;
  `loops/impl/type_conversions.cpp`; `helpers/impl/DebugHelper.cpp`). Reductions keep one partial
  result per chunk and fold them on the calling thread.
- CPU build 28: `execution/impl/Threads.cpp` (`runChunks`, OpenMP branch removed),
  `execution/ThreadPool.h` and `impl/ThreadPool.cpp` (`tryAcquireTeam`, `teamLimit`,
  `setTeamLimit`), `legacy/cpu/NativeOps.cpp` (`setOmpNumThreads` sets the limit),
  `ops/declarable/platform/mkldnn/mkldnnUtils.cpp` (the adapter borrows through `tryAcquireTeam`).
- CPU build 29: item 6, and `ompGetMaxThreads()` returns the limit.

## Measurements

Host: 16 cores, 32 hardware threads. No environment variable set in any run. "Before" is CPU build
27 (`samediff::Threads` on OpenMP), "after" is CPU build 28.

Legacy loops called directly on a `[1, n]` float array, minimum of 301 calls, microseconds, default
threads:

| n | tanh before | tanh after | x * scalar before | x * scalar after | sum before | sum after |
|---|---|---|---|---|---|---|
| 768 | 14 | 13 | 86 | 107 | 82 | 89 |
| 4,096 | 26 | 31 | 62 | 84 | 57 | 74 |
| 16,384 | 30 | 64 | 64 | 50 | 56 | 75 |
| 32,768 | 4,729 | 101 | 4,807 | 112 | 4,751 | 80 |
| 262,144 | 5,101 | 407 | 4,866 | 101 | 4,762 | 86 |
| 1,048,576 | 5,936 | 1,431 | 4,834 | 113 | 4,834 | 136 |

With one thread (`setMaxThreads(1)`, `setMaxMasterThreads(1)`) the two builds agree within noise at
every length (tanh at 1,048,576: 12.4 ms before, 12.1 ms after).

One-op SameDiff graphs, minimum of 51 calls, microseconds, default threads (eager, then native
plan):

| op, shape | eager before | eager after | plan before | plan after |
|---|---|---|---|---|
| tanh [64, 768] | 5,578 | 555 | 5,622 | 504 |
| sigmoid [256, 1024] | 14,929 | 1,890 | 6,200 | 1,022 |
| add [256, 1024] | 6,705 | 1,751 | 1,075 | 1,058 |
| permute [256, 1024] | 15,284 | 1,624 | 5,789 | 940 |
| add [1, 768] | 937 | 905 | 899 | 888 |

A `perf` profile of the "after" build over a mixed run (add, matmul, conv2d, tanh; 36,000 samples)
has no sample in `libgomp.so`. The build-28 `libnd4jcpu.so` imports three symbols from libgomp
(`omp_get_max_threads`, `omp_get_num_threads`, `omp_set_num_threads`) and none of the `GOMP_*`
entry points a parallel region compiles to.

Correctness: 17 test classes that cover the converted files ran on builds 26 and 28 with identical
results, 643 run, 29 failures, 7 errors, 168 skipped on each, with the same counts in every class.
The 36 failures and errors predate this work (three classes: `LossGradientContractRegressionTest`,
`TestAccTypeDoublePrecisionOps`, `TestTypicalPAndXtcSampling`).

Concurrency: seven classes that call libnd4j from several application threads, or that read the
thread counts changed in build 29, ran on CPU build 30 (488 run). `DspConcurrentPlanSharingTest`
(51), `TadParallelBroadcastTests` (12), `TestArgMaxBug` (12) and `BatchNormalizationTest` (15)
passed. The three classes that did not pass fail identically on build 27 (the same counts and the
same messages), for reasons outside the worker pool:

- `CpuMlirParallelLoweringTest`: one failure of 353
  (`mlxRotationUsesRowProgramsAndBindings[3]`).
- `SameDiffConcurrencyTest#testConcurrentModelLoadingSDZ`: its 16 loader threads did not finish
  inside the test's 120 s timeout. Native stacks on both builds show the same state: the
  loader threads wait on the mutex in `NativeDynamicShapePlan::execute` while one thread runs an
  MLIR compile (`MLIREngine::compileModule`), and every pool worker is idle. On build 27 the
  process also holds 31 libgomp threads parked at their barrier; build 30 has none.
- `Word2VecRoundTest`: 18 errors, all one Java `NullPointerException` in
  `OpaqueNDArray.getOpaqueNDArrayBuffer`, reached from
  `DefaultOpExecutioner.publishInplaceDtypePromotion` when an in-place op has an empty array among
  its outputs (skipgram and cbow take empty tables). The native accessor returns no pointer for an
  empty array and the Java side dereferenced it.

DSP regression gate on CPU: the eleven classes of the DSP core batch ran in one JVM on CPU build
33 with full DSP diagnostics: 1164 run, 2 failures, 0 errors, 50 skipped. Ten classes passed. The
two failures were `DspCompositeReplayTest#test20_IslandHandleReadiness` in AUTO and TRITON mode,
which fail the same way on builds 11 to 16. The test counted only the island handles of a
composite replay schedule. A segment that a CPU backend compiles directly has no composite
schedule and so no island, and the test found nothing to count while the plan's audit reported
compiled slots. The test now tracks direct-compiled segments as well and passes in all three
modes on build 34.

## Consequences

- CPU timings taken on earlier builds are not comparable with timings from build 28 on. On this
  host most of a "before" number for a loop of 32,768 elements or more was the libgomp region.
- A parallel call that wakes sleeping workers costs about 2 microseconds per woken worker more
  than the same call on a spinning OpenMP team (tanh over 16,384 elements: 30 before, 64 after).
  Spinning workers would recover that and bring back the failure described in Context, so the
  workers sleep. One long test class, `RandomFamilyRawBitParityTest`, took 714 s on build 28
  against 584 s on build 26; other test JVMs were running during both, so the difference is not
  attributed.
- The team limit is strict and process-wide. Two application threads that call at the same moment
  share the limit; the second gets fewer workers or none for that call.
- oneDNN's team on this host is 16, the limit the Java backend sets, where builds 19 to 27 gave it
  `maxMasterThreads` = 32. conv2d over `[4, 64, 56, 56]` measured 14.3 ms before and 16.1 to
  17.7 ms after.
- Float reductions that size their chunks through `OmpLaunchHelper` on the JVM initialisation
  thread split into `maxMasterThreads` chunks where they split into 16, so a sum can differ in its
  last bits from a build before 29. Integer results are unchanged.

## Not changed

- `CoreConfig::initFromEnvironment` still sets non-overwriting defaults for `KMP_BLOCKTIME`,
  `KMP_AFFINITY` and `GOMP_SPINCOUNT` and calls `omp_set_num_threads`.
  `CoreConfigInitializationContractTest` requires that block. It no longer affects libnd4j's own
  loops. It concerns vendor OpenMP runtimes: the CPU build links MKL through `libmkl_rt`, which
  loads `libmkl_gnu_thread`, and that layer runs on libgomp.
- `execution/Threads.h` still declares the four static members the OpenMP branch used
  (`gThreadmutex`, `_nFreeThreads`, `tryAcquire`, `freeThreads`); nothing defines or uses them.
  Removing them rebuilds every file that includes the header, so it waits for the next batch of
  header changes.
- `OMP_NUM_THREADS`, `SD_MAX_THREADS` and `SD_MASTER_THREADS` are still read as optional overrides
  of the thread counts (`CoreConfig`, `NativeOpsHolder`). Nothing depends on them being set.

## Open questions

- **MKL on libgomp.** An MKL call that MKL decides to thread still opens an OpenMP region on
  libgomp, with the wait policy that cannot be set from inside the process. The profile above shows
  no libgomp time for the operations measured; which operations reach MKL with enough work to
  thread has not been surveyed. `mkl_set_threading_layer` can select MKL's sequential or TBB layer
  without an environment variable.
- **Other backends.** `Threads.cpp`, `ThreadPool.cpp` and `ThreadPool.h` compile on CUDA, Vulkan
  and TPU, where host-side loops now use the same caller-plus-borrowed-workers scheme (they
  previously ran a call entirely on its caller unless the pool could supply every thread). Syntax
  checks pass on all six build configurations. On CUDA build 6, which contains this change, the
  DSP regression gate passed: output isolation 3/0/0, `DspConcurrentPlanSharingTest` 51/0/0, the
  11-class core batch 1400 run, 0 failures, 0 errors, 2 skipped (the two opt-in fault-injection
  tests), and the six staging-fault closers 1/0/0 each. Vulkan and TPU have not been rebuilt.
- **Where the limit lives.** The team limit is a member of `ThreadPool` set through
  `setOmpNumThreads`, beside `Environment::maxThreads` (pool size) and
  `Environment::maxMasterThreads` (default chunk count). Folding it into `Environment` would give
  one place for the three counts and needs a change to `Environment.h`.
